/* SPDX-License-Identifier: GPL-2.0-or-later */
/* Embedded tokenizer, window policy, verdict formatting and SBTK meta
 * validation.  Run as: test_tok tests/data/tok [tests/data] */
#include "../include/sbl.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int fails;
#define CHECK(c, ...)                                                          \
  do {                                                                         \
    if (!(c)) {                                                                \
      fprintf(stderr, "FAIL: " __VA_ARGS__);                                   \
      fputc('\n', stderr);                                                     \
      fails++;                                                                 \
    }                                                                          \
  } while (0)

typedef struct {
  uint8_t *pkg;
  size_t pkg_len;
  uint8_t *mem;
  uint8_t *scratch;
  sbl_model *m;
} loaded;

static uint8_t *read_file(const char *path, size_t *n) {
  FILE *f = fopen(path, "rb");
  uint8_t *b;
  long sz;
  if (!f) return NULL;
  if (fseek(f, 0, SEEK_END) != 0) { fclose(f); return NULL; }
  sz = ftell(f);
  if (sz < 0 || fseek(f, 0, SEEK_SET) != 0) { fclose(f); return NULL; }
  b = malloc((size_t)sz ? (size_t)sz : 1);
  if (!b) { fclose(f); return NULL; }
  if (fread(b, 1, (size_t)sz, f) != (size_t)sz) {
    free(b);
    fclose(f);
    return NULL;
  }
  fclose(f);
  *n = (size_t)sz;
  return b;
}

static int load_pkg(loaded *l, const char *dir, const char *name,
                    const uint8_t pub[32]) {
  char path[512];
  size_t mm = 0, sm = 0;
  int rc;
  snprintf(path, sizeof(path), "%s/%s", dir, name);
  l->pkg = read_file(path, &l->pkg_len);
  if (!l->pkg) return SBL_E_ARG;
  rc = sbl_query_mem(l->pkg, l->pkg_len, &mm, &sm);
  if (rc) return rc;
  l->mem = malloc(mm);
  l->scratch = malloc(sm);
  if (!l->mem || !l->scratch) return SBL_E_MEM;
  {
    sbl_arena a = {l->mem, mm};
    return sbl_load(&l->m, l->pkg, l->pkg_len, pub, SBL_CPU_SCALAR, a);
  }
}

static void unload(loaded *l) {
  free(l->pkg);
  free(l->mem);
  free(l->scratch);
  memset(l, 0, sizeof(*l));
}

static void test_tokenize(const sbl_model *m) {
  static const struct {
    const char *text;
    size_t n;
    uint32_t ids[16];
  } cases[] = {
      {"", 0, {0}},
      {"a", 1, {97}},
      {"ab", 1, {256}},
      {"abc", 1, {257}},
      {"abcd", 2, {257, 100}},
      {"a b", 3, {97, 32, 98}},
      {"a  b", 4, {97, 32, 32, 98}},
      {" a b", 4, {32, 97, 32, 98}},
      {"  ", 1, {258}},
      {"   ", 2, {258, 32}},
      {"a's", 3, {97, 39, 115}},
      {"123", 3, {49, 50, 51}},
      {"a1", 2, {97, 49}},
      {"!!!\n", 4, {33, 33, 33, 10}},
      {"\n\n", 2, {10, 10}},
      {"a\r\nb", 4, {97, 13, 10, 98}},
      {"   \n ", 4, {258, 32, 10, 32}},
      {"\x01", 1, {1}},
      {"\x7f", 1, {127}},
  };
  uint32_t ids[64];
  size_t n = 0;
  for (size_t c = 0; c < sizeof(cases) / sizeof(cases[0]); c++) {
    int rc = sbl_tokenize(m, cases[c].text, strlen(cases[c].text), ids, 64, &n);
    CHECK(rc == SBL_OK, "tokenize case %zu rc=%d", c, rc);
    if (rc != SBL_OK) continue;
    CHECK(n == cases[c].n, "tokenize case %zu n=%zu want %zu", c, n, cases[c].n);
    if (n != cases[c].n) continue;
    for (size_t i = 0; i < n; i++)
      CHECK(ids[i] == cases[c].ids[i], "case %zu id[%zu]=%u want %u", c, i,
            ids[i], cases[c].ids[i]);
  }
  /* Output-capacity contract: one slot per input byte. */
  CHECK(sbl_tokenize(m, "abc", 3, ids, 2, &n) == SBL_E_MEM, "max_ids too small");
  CHECK(sbl_tokenize(m, "abc", 3, NULL, 64, &n) == SBL_E_ARG, "null ids");
}

static void test_eval_and_format(const sbl_model *m) {
  sbl_result r1, r2;
  int32_t s1[11], s2[11];
  uint32_t flags1 = 0xffffffffu, flags2 = 0;
  size_t sm = 0, mm = 0;
  char v1[160];
  uint32_t ids[10] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10};
  uint8_t *scratch;
  sbl_arena arena;
  int rc;

  r1.scores = s1;
  r2.scores = s2;

  /* Short input: left pad, no truncation. */
  rc = sbl_eval_ids(m, ids, 4, (sbl_arena){NULL, 0}, &r1, &flags1);
  CHECK(rc == SBL_E_ARG, "eval_ids needs scratch (rc=%d)", rc);

  rc = sbl_query_mem(NULL, 0, &mm, &sm);
  CHECK(rc == SBL_E_FORMAT, "query_mem null package (rc=%d)", rc);

  scratch = malloc(65536 + 4096);
  arena = (sbl_arena){scratch, 65536 + 4096};
  rc = sbl_eval_ids(m, ids, 4, arena, &r1, &flags1);
  CHECK(rc == SBL_OK, "eval_ids short rc=%d", rc);
  CHECK((flags1 & SBL_EVAL_F_TRUNCATED) == 0, "short input not truncated");
  CHECK(r1.choice < 3, "choice in range");

  /* Overlong: keep_head_tail truncates. */
  rc = sbl_eval_ids(m, ids, 10, arena, &r1, &flags1);
  CHECK(rc == SBL_OK, "eval_ids long rc=%d", rc);
  CHECK((flags1 & SBL_EVAL_F_TRUNCATED) != 0, "overlong truncated");

  /* Out-of-range id is an input error. */
  {
    uint32_t bad[1] = {999};
    CHECK(sbl_eval_ids(m, bad, 1, arena, &r1, &flags1) == SBL_E_INPUT,
          "id >= vocab rejected");
  }

  /* Text path, repeated: byte-identical scores and verdict. */
  for (int it = 0; it < 10; it++) {
    rc = sbl_eval_text(m, "abc", 3, arena, &r1, &flags1);
    CHECK(rc == SBL_OK, "eval_text run %d rc=%d", it, rc);
    if (it == 0) {
      r2.choice = 0;
      rc = sbl_eval_text(m, "abc", 3, arena, &r2, &flags2);
      CHECK(rc == SBL_OK && flags1 == flags2 && r1.choice == r2.choice,
            "eval_text deterministic choice");
      CHECK(memcmp(s1, s2, 3 * sizeof(int32_t)) == 0, "eval_text deterministic scores");
      CHECK(memcmp(r1.pkg_hash, r2.pkg_hash, 32) == 0, "eval_text deterministic hash");
    }
  }

  /* 200 bytes all 'x' (id 120): window overflow through tokenize. */
  {
    char big[201];
    memset(big, 'x', 200);
    big[200] = 0;
    rc = sbl_eval_text(m, big, 200, arena, &r1, &flags1);
    CHECK(rc == SBL_OK, "eval_text overlong rc=%d", rc);
    CHECK((flags1 & SBL_EVAL_F_TRUNCATED) != 0, "text overflow truncated");
  }

  /* Exact canonical verdict strings (conf_mul=64, conf_shift=6). */
  {
    struct {
      int32_t sc[3];
      uint32_t flags;
      const char *want;
    } fc[] = {
        {{100, 0, 0}, 0,
         "(verdict (v 1) (attack #f) (category benign) (conf 100) (truncated #f))"},
        {{0, 100, 0}, SBL_EVAL_F_TRUNCATED,
         "(verdict (v 1) (attack #t) (category execution) (conf 100) (truncated #t))"},
        {{0, 0, 100}, 0,
         "(verdict (v 1) (attack #t) (category other) (conf 100) (truncated #f))"},
        {{5, 5, 0}, 0,
         "(verdict (v 1) (attack #f) (category benign) (conf 50) (truncated #f))"},
        {{0, 8, 0}, 0,
         "(verdict (v 1) (attack #t) (category execution) (conf 58) (truncated #f))"},
        {{-5, -2, -9}, 0,
         "(verdict (v 1) (attack #t) (category execution) (conf 53) (truncated #f))"},
    };
    for (size_t c = 0; c < sizeof(fc) / sizeof(fc[0]); c++) {
      sbl_result r;
      int want_n = (int)strlen(fc[c].want);
      int n;
      r.scores = fc[c].sc;
      r.choice = 0;
      memset(v1, 0x5a, sizeof(v1));
      n = sbl_format_verdict(m, &r, fc[c].flags, v1, sizeof(v1));
      CHECK(n == want_n, "verdict case %zu n=%d want %d", c, n, want_n);
      CHECK(strcmp(v1, fc[c].want) == 0, "verdict case %zu got '%s'", c, v1);
      /* Too small: flagged, buffer cleared. */
      memset(v1, 0x5a, sizeof(v1));
      CHECK(sbl_format_verdict(m, &r, fc[c].flags, v1, 10) == SBL_E_MEM,
            "verdict case %zu small cap", c);
      CHECK(v1[0] == 0, "verdict case %zu small cap clears", c);
    }
  }

  free(scratch);
}

static void expect_load(const char *dir, const char *name, const uint8_t pub[32],
                        int want) {
  loaded l;
  memset(&l, 0, sizeof(l));
  int rc = load_pkg(&l, dir, name, pub);
  CHECK(rc == want, "%s load rc=%d want %d", name, rc, want);
  unload(&l);
}

int main(int argc, char **argv) {
  const char *dir = argc > 1 ? argv[1] : "tests/data/tok";
  const char *base = argc > 2 ? argv[2] : "tests/data";
  char path[512];
  uint8_t *pubb;
  size_t pubn = 0;
  uint8_t pub[32];
  loaded l;

  snprintf(path, sizeof(path), "%s/tok.pub", dir);
  pubb = read_file(path, &pubn);
  if (!pubb || pubn != 32) {
    fprintf(stderr, "cannot read %s\n", path);
    return 2;
  }
  memcpy(pub, pubb, 32);
  free(pubb);

  memset(&l, 0, sizeof(l));
  CHECK(load_pkg(&l, dir, "tok.sblk", pub) == SBL_OK, "load tok.sblk");
  if (l.m) {
    CHECK(sbl_has_tokenizer(l.m) == 1, "has_tokenizer");
    test_tokenize(l.m);
    test_eval_and_format(l.m);
  }
  unload(&l);

  /* fail_closed rejects an overlong input instead of truncating. */
  memset(&l, 0, sizeof(l));
  CHECK(load_pkg(&l, dir, "tok_closed.sblk", pub) == SBL_OK, "load tok_closed.sblk");
  if (l.m) {
    uint32_t ids[10] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10};
    sbl_result r = {0, NULL, {0}};
    int32_t sc[3];
    uint8_t *scratch = malloc(1 << 20);
    r.scores = sc;
    CHECK(sbl_eval_ids(l.m, ids, 10, (sbl_arena){scratch, 1 << 20}, &r, NULL) ==
              SBL_E_INPUT, "fail_closed rejects overflow");
    CHECK(sbl_eval_ids(l.m, ids, 4, (sbl_arena){scratch, 1 << 20}, &r, NULL) ==
              SBL_OK, "fail_closed short input");
    free(scratch);
  }
  unload(&l);

  /* Signed packages whose meta is invalid must fail at load. */
  expect_load(dir, "bad_magic.sblk", pub, SBL_E_FORMAT);
  expect_load(dir, "bad_seq0.sblk", pub, SBL_E_FORMAT);
  expect_load(dir, "bad_bytemap.sblk", pub, SBL_E_FORMAT);
  expect_load(dir, "bad_verdict_len.sblk", pub, SBL_E_FORMAT);
  expect_load(dir, "bad_merge_order.sblk", pub, SBL_E_FORMAT);
  expect_load(dir, "bad_class_char.sblk", pub, SBL_E_FORMAT);
  expect_load(dir, "bad_out_classes.sblk", pub, SBL_E_FORMAT);
  expect_load(dir, "bad_in_seq.sblk", pub, SBL_E_FORMAT);
  /* Byte corruption inside the signed body fails the signature. */
  expect_load(dir, "bad_tamper_meta.sblk", pub, SBL_E_SIG);

  /* Backward compatibility: a package without meta has no tokenizer. */
  {
    char pk_path[512];
    uint8_t *pk;
    size_t pkn = 0;
    loaded u;
    snprintf(pk_path, sizeof(pk_path), "%s/pub.key", base);
    pk = read_file(pk_path, &pkn);
    if (pk && pkn == 32) {
      memset(&u, 0, sizeof(u));
      if (load_pkg(&u, base, "a.sblk", pk) == SBL_OK) {
        sbl_result r = {0, NULL, {0}};
        uint32_t ids[4];
        size_t n = 0;
        CHECK(sbl_has_tokenizer(u.m) == 0, "no meta -> no tokenizer");
        CHECK(sbl_tokenize(u.m, "a", 1, ids, 4, &n) == SBL_E_ARG,
              "tokenize without meta");
        CHECK(sbl_eval_text(u.m, "a", 1, (sbl_arena){NULL, 0}, &r, NULL) ==
                  SBL_E_ARG, "eval_text without meta");
        CHECK(sbl_format_verdict(u.m, &r, 0, NULL, 0) == SBL_E_ARG,
              "format_verdict without meta");
      } else {
        fprintf(stderr, "note: %s/a.sblk not available, skipped legacy check\n", base);
      }
      unload(&u);
      free(pk);
    }
  }

  if (fails) {
    fprintf(stderr, "%d failure(s)\n", fails);
    return 1;
  }
  printf("test_tok: OK\n");
  return 0;
}
