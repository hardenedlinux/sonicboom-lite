/* SPDX-License-Identifier: GPL-2.0-or-later */
/* End-to-end: signed packages from tests/gen.py, scores must match the
 * Python reference bit for bit. Test code may use libc. */
#include "../include/sbl.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static const char *dir;
static int fails;

static unsigned char *slurp(const char *name, size_t *len) {
  char path[512];
  FILE *f;
  unsigned char *buf;
  long n;
  snprintf(path, sizeof path, "%s/%s", dir, name);
  f = fopen(path, "rb");
  if (!f) {
    fprintf(stderr, "cannot open %s\n", path);
    exit(2);
  }
  fseek(f, 0, SEEK_END);
  n = ftell(f);
  fseek(f, 0, SEEK_SET);
  buf = malloc((size_t)n + 1);
  if (fread(buf, 1, (size_t)n, f) != (size_t)n) exit(2);
  fclose(f);
  *len = (size_t)n;
  return buf;
}

static unsigned char pub[32];

static int load(const char *name, sbl_model **m, void **mem, size_t *scratch) {
  size_t len, mm;
  unsigned char *pkg = slurp(name, &len);
  *mem = NULL;
  int rc = sbl_query_mem(pkg, len, &mm, scratch);
  if (rc) {
    free(pkg);
    return rc;
  }
  *mem = malloc(mm);
  rc = sbl_load(m, pkg, len, pub, SBL_CPU_SCALAR, (sbl_arena){*mem, mm});
  /* The package buffer is released right away: the model must not point
   * into it. Poison it first. */
  memset(pkg, 0xa5, len);
  free(pkg);
  return rc;
}

static void check(int cond, const char *what, const char *line) {
  if (!cond) {
    fprintf(stderr, "FAIL %s: %s\n", what, line);
    fails++;
  }
}

int main(int argc, char **argv) {
  char line[4096];
  FILE *mf;
  size_t n;
  unsigned char *k;
  int cases = 0;
  dir = argc > 1 ? argv[1] : "tests/data";
  k = slurp("pub.key", &n);
  memcpy(pub, k, 32);
  free(k);
  snprintf(line, sizeof line, "%s/manifest.txt", dir);
  mf = fopen(line, "r");
  if (!mf) return 2;
  while (fgets(line, sizeof line, mf)) {
    char kind[16], pkgn[128], a1[128], a2[1024];
    char copy[4096];
    sbl_model *m;
    void *mem;
    size_t scratch;
    int rc;
    line[strcspn(line, "\n")] = 0;
    strcpy(copy, line);
    if (sscanf(line, "%15s %127s", kind, pkgn) != 2) continue;
    cases++;
    if (!strcmp(kind, "expect")) {
      int want;
      sscanf(line, "%*s %*s %d", &want);
      rc = load(pkgn, &m, &mem, &scratch);
      check(rc == want, "expected load error", copy);
      free(mem);
      continue;
    }
    rc = load(pkgn, &m, &mem, &scratch);
    check(rc == 0, "load", copy);
    if (rc) {
      free(mem);
      continue;
    }
    void *sc = malloc(scratch);
    if (!strcmp(kind, "dual")) {
      int32_t want[64], got[64];
      int nw = 0, off = 0, pos;
      char *p;
      size_t il;
      sscanf(line, "%*s %*s %127s%n", a1, &pos);
      p = line + pos;
      while (sscanf(p, "%d%n", &want[nw], &off) == 1) {
        nw++;
        p += off;
      }
      unsigned char *in = slurp(a1, &il);
      sbl_tensor t = {SBL_I8, 2, {4, 16, 1, 1}, in};
      sbl_options o = {(uint32_t)nw, NULL, NULL};
      sbl_result r = {0, got, {0}};
      rc = sbl_choose(m, &t, &o, (sbl_arena){sc, scratch}, &r);
      check(rc == 0, "choose", copy);
      check(!memcmp(got, want, sizeof(int32_t) * (size_t)nw), "scores", copy);
      /* A subset of options keeps the same scores. */
      uint32_t ids[2] = {5, 1};
      int32_t got2[2];
      sbl_options o2 = {2, ids, NULL};
      sbl_result r2 = {0, got2, {0}};
      rc = sbl_choose(m, &t, &o2, (sbl_arena){sc, scratch}, &r2);
      check(rc == 0 && got2[0] == want[5] && got2[1] == want[1], "subset", copy);
      free(in);
    } else if (!strcmp(kind, "cross") || !strcmp(kind, "runerr")) {
      sbl_tensor opts[8];
      unsigned char *bufs[8];
      int32_t want[8], got[8];
      int no = 0, nw = 0, off = 0, pos;
      char *p, *tok;
      size_t l;
      sscanf(line, "%*s %*s %127s %1023s%n", a1, a2, &pos);
      unsigned char *ctx = slurp(a1, &l);
      sbl_tensor ct = {SBL_U16, 1, {6, 1, 1, 1}, ctx};
      for (tok = strtok(a2, ","); tok; tok = strtok(NULL, ",")) {
        bufs[no] = slurp(tok, &l);
        opts[no] = (sbl_tensor){SBL_U16, 1, {5, 1, 1, 1}, bufs[no]};
        no++;
      }
      p = line + pos;
      while (sscanf(p, "%d%n", &want[nw], &off) == 1) {
        nw++;
        p += off;
      }
      sbl_options o = {(uint32_t)no, NULL, opts};
      sbl_result r = {0, got, {0}};
      rc = sbl_choose(m, &ct, &o, (sbl_arena){sc, scratch}, &r);
      if (!strcmp(kind, "cross")) {
        check(rc == 0, "choose", copy);
        check(!memcmp(got, want, sizeof(int32_t) * (size_t)no), "scores", copy);
      } else {
        check(rc == want[0], "run error", copy);
      }
      for (int i = 0; i < no; i++) free(bufs[i]);
      free(ctx);
    }
    free(sc);
    free(mem);
  }
  fclose(mf);
  printf("e2e: %d cases, %d failures\n", cases, fails);
  return fails ? 1 : 0;
}
