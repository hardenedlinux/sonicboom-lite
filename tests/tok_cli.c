/* SPDX-License-Identifier: GPL-2.0-or-later */
/* Batch tokenizer CLI for parity testing against a reference tokenizer.
 *
 *   tok_cli <package.sbm> <pub.key> < records.hex
 *
 * Each input line is one record: hex-encoded raw bytes, or "-" for empty.
 * Each output line is the token ids, space separated.  The package is loaded
 * once, so a run exercises sbl_load and sbl_tokenize only. */
#include "../include/sbl.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/types.h>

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

static int hexval(int c) {
  if (c >= '0' && c <= '9') return c - '0';
  if (c >= 'a' && c <= 'f') return c - 'a' + 10;
  if (c >= 'A' && c <= 'F') return c - 'A' + 10;
  return -1;
}

int main(int argc, char **argv) {
  uint8_t *pkg, *pubb, *out = NULL;
  size_t pkg_len = 0, pubn = 0, cap = 0;
  uint8_t pub[32];
  size_t mm = 0, sm = 0;
  sbl_arena ma, sa;
  sbl_model *m = NULL;
  char *line = NULL;
  size_t lcap = 0;
  ssize_t n;
  int rc;

  if (argc != 3) {
    fprintf(stderr, "usage: %s <package.sbm> <pub.key> < records.hex\n", argv[0]);
    return 2;
  }
  pkg = read_file(argv[1], &pkg_len);
  pubb = read_file(argv[2], &pubn);
  if (!pkg || !pubb || pubn != 32) {
    fprintf(stderr, "cannot read package/key\n");
    return 2;
  }
  memcpy(pub, pubb, 32);
  free(pubb);
  rc = sbl_query_mem(pkg, pkg_len, &mm, &sm);
  if (rc) {
    fprintf(stderr, "query_mem: %d\n", rc);
    return 2;
  }
  ma = (sbl_arena){malloc(mm), mm};
  sa = (sbl_arena){malloc(sm), sm};
  if (!ma.base || !sa.base) return 2;
  rc = sbl_load(&m, pkg, pkg_len, pub, SBL_CPU_SCALAR, ma);
  if (rc || !sbl_has_tokenizer(m)) {
    fprintf(stderr, "load: %d\n", rc);
    return 2;
  }
  free(pkg);

  while ((n = getline(&line, &lcap, stdin)) >= 0) {
    size_t len = 0;
    uint32_t *ids;
    size_t n_ids = 0;
    if (n > 0 && line[n - 1] == '\n') line[--n] = 0;
    if (n > 0 && line[n - 1] == '\r') line[--n] = 0;
    len = (n == 1 && line[0] == '-') ? 0 : (size_t)n / 2;
    if (len > cap || !out) {
      free(out);
      cap = len + 1;
      out = malloc(cap);
      if (!out) return 2;
    }
    for (size_t i = 0; i < len; i++) {
      int hi = hexval((unsigned char)line[2 * i]);
      int lo = hexval((unsigned char)line[2 * i + 1]);
      if (hi < 0 || lo < 0) {
        fprintf(stderr, "bad hex record\n");
        return 2;
      }
      out[i] = (uint8_t)((hi << 4) | lo);
    }
    ids = malloc((len ? len : 1) * sizeof(uint32_t));
    if (!ids) return 2;
    rc = sbl_tokenize(m, (const char *)out, len, ids, len ? len : 1, &n_ids);
    if (rc) {
      fprintf(stderr, "tokenize: %d\n", rc);
      return 1;
    }
    for (size_t i = 0; i < n_ids; i++)
      printf(i ? " %u" : "%u", ids[i]);
    putchar('\n');
    free(ids);
  }
  free(line);
  free(out);
  free(ma.base);
  free(sa.base);
  return 0;
}
