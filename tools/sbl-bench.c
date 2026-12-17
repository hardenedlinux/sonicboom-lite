/* SPDX-License-Identifier: GPL-2.0-or-later */
/*
 * Single-core E2E evaluation & latency benchmark for signed .sbm packages.
 * usage: sbl-bench <pkg.sbm> <pub.pk> <text_file> <scalar|avx2|avxvnni> [warmups=3] [iters=15] [seq_len=112]
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <time.h>

#include "sbl.h"

static unsigned char *read_all(const char *path, size_t *n) {
  FILE *f = fopen(path, "rb");
  unsigned char *p;
  long sz;
  if (!f) return NULL;
  if (fseek(f, 0, SEEK_END) != 0) { fclose(f); return NULL; }
  sz = ftell(f);
  if (sz < 0 || fseek(f, 0, SEEK_SET) != 0) { fclose(f); return NULL; }
  p = malloc((size_t)sz + 1u);
  if (!p) { fclose(f); return NULL; }
  if (fread(p, 1, (size_t)sz, f) != (size_t)sz) { free(p); fclose(f); return NULL; }
  fclose(f);
  *n = (size_t)sz;
  return p;
}

static int cmp_double(const void *a, const void *b) {
  double x = *(const double *)a, y = *(const double *)b;
  return (x > y) - (x < y);
}

static double pct(const double *s, size_t n, int p) {
  size_t idx;
  if (n == 0) return 0.0;
  idx = (size_t)(((size_t)p * n + 99u) / 100u);
  if (idx == 0) idx = 1;
  if (idx > n) idx = n;
  return s[idx - 1];
}

static double stat_mean(const double *s, size_t n) {
  double sum = 0.0;
  for (size_t i = 0; i < n; i++) sum += s[i];
  return n ? sum / (double)n : 0.0;
}

int main(int argc, char **argv) {
  size_t pkg_len = 0, pub_len = 0, text_len = 0;
  unsigned char *pkg, *pub, *text, *model_buf, *scratch_buf;
  size_t model_mem = 0, scratch_mem = 0;
  sbl_model *m = NULL;
  sbl_arena mm, sc;
  int warmups = 3, iters = 15, seq_len = 112;
  int rc, deterministic = 1;
  int32_t scores[32], ref_scores[32];
  char verdict[512], ref_verdict[512];
  sbl_result res;
  uint32_t flags = 0, ref_flags = 0;
  uint32_t ref_choice = 0;
  uint64_t caps = 0;
  const char *cap_name = "SBL_CPU_SCALAR";
  double *etimes, *ftimes;
  double eval_total = 0.0;
  double p50_ms;

  if (argc < 5 || argc > 8) {
    fprintf(stderr, "usage: %s <pkg.sbm> <pub.pk> <text_file> <scalar|avx2|avxvnni> [warmups] [iters] [seq_len]\n",
            argv[0]);
    return 2;
  }
  if (strcmp(argv[4], "scalar") == 0) {
    caps = 0;
    cap_name = "SBL_CPU_SCALAR";
  } else if (strcmp(argv[4], "avx2") == 0) {
    caps = SBL_CPU_AVX2;
    cap_name = "SBL_CPU_AVX2";
  } else if (strcmp(argv[4], "avxvnni") == 0) {
    caps = SBL_CPU_AVX2 | SBL_CPU_AVX_VNNI;
    cap_name = "SBL_CPU_AVX_VNNI";
  } else {
    fprintf(stderr, "unknown caps: %s\n", argv[4]);
    return 2;
  }
  if (argc >= 6) warmups = atoi(argv[5]);
  if (argc >= 7) iters = atoi(argv[6]);
  if (argc >= 8) seq_len = atoi(argv[7]);
  if (warmups < 0 || iters <= 0 || seq_len <= 0) return 2;

  pkg = read_all(argv[1], &pkg_len);
  pub = read_all(argv[2], &pub_len);
  text = read_all(argv[3], &text_len);
  if (!pkg || !pub || !text || pub_len != 32u) {
    fprintf(stderr, "cannot read package/pubkey/text\n");
    return 2;
  }
  rc = sbl_query_mem(pkg, pkg_len, &model_mem, &scratch_mem);
  if (rc != SBL_OK) {
    fprintf(stderr, "sbl_query_mem: %d\n", rc);
    return 3;
  }
  model_buf = calloc(1, model_mem);
  scratch_buf = calloc(1, scratch_mem);
  if (!model_buf || !scratch_buf) return 3;
  mm.base = model_buf; mm.size = model_mem;
  sc.base = scratch_buf; sc.size = scratch_mem;
  rc = sbl_load(&m, pkg, pkg_len, pub, caps, mm);
  if (rc != SBL_OK) {
    fprintf(stderr, "sbl_load: %d\n", rc);
    return 3;
  }
  etimes = malloc((size_t)iters * sizeof(double));
  ftimes = malloc((size_t)iters * sizeof(double));
  if (!etimes || !ftimes) return 3;
  memset(&res, 0, sizeof(res));
  res.scores = scores;

  for (int i = 0; i < warmups; i++) {
    flags = 0;
    rc = sbl_eval_text(m, (const char *)text, text_len, sc, &res, &flags);
    if (rc != SBL_OK) { fprintf(stderr, "warm eval: %d\n", rc); return 4; }
    (void)sbl_format_verdict(m, &res, flags, verdict, sizeof(verdict));
  }

  for (int i = 0; i < iters; i++) {
    struct timespec t0, t1, t2;
    double de, df;
    flags = 0;
    clock_gettime(CLOCK_MONOTONIC, &t0);
    rc = sbl_eval_text(m, (const char *)text, text_len, sc, &res, &flags);
    clock_gettime(CLOCK_MONOTONIC, &t1);
    if (rc != SBL_OK) { fprintf(stderr, "eval %d: %d\n", i, rc); return 4; }
    if (sbl_format_verdict(m, &res, flags, verdict, sizeof(verdict)) < 0) {
      fprintf(stderr, "format failed\n");
      return 4;
    }
    clock_gettime(CLOCK_MONOTONIC, &t2);
    de = (double)(t1.tv_sec - t0.tv_sec) * 1e3 +
         (double)(t1.tv_nsec - t0.tv_nsec) / 1e6;
    df = (double)(t2.tv_sec - t1.tv_sec) * 1e3 +
         (double)(t2.tv_nsec - t1.tv_nsec) / 1e6;
    etimes[i] = de;
    ftimes[i] = df;
    eval_total += de / 1e3;
    if (i == 0) {
      memcpy(ref_scores, scores, sizeof(ref_scores));
      strcpy(ref_verdict, verdict);
      ref_flags = flags;
      ref_choice = res.choice;
    } else {
      if (res.choice != ref_choice || flags != ref_flags ||
          memcmp(ref_scores, scores, 11u * sizeof(int32_t)) != 0 ||
          strcmp(ref_verdict, verdict) != 0)
        deterministic = 0;
    }
  }

  qsort(etimes, (size_t)iters, sizeof(double), cmp_double);
  qsort(ftimes, (size_t)iters, sizeof(double), cmp_double);
  p50_ms = pct(etimes, (size_t)iters, 50);

  printf("{\n");
  printf("  \"package\": \"%s\",\n", argv[1]);
  printf("  \"cpu_path\": \"%s\",\n", cap_name);
  printf("  \"sbl_cost_macs\": %llu,\n", (unsigned long long)sbl_cost(m));
  printf("  \"model_mem\": %zu,\n", model_mem);
  printf("  \"scratch_bytes\": %zu,\n", scratch_mem);
  printf("  \"warmups\": %d,\n", warmups);
  printf("  \"iters\": %d,\n", iters);
  printf("  \"seq_len\": %d,\n", seq_len);
  printf("  \"deterministic\": %s,\n", deterministic ? "true" : "false");
  printf("  \"verdict\": \"%s\",\n", ref_verdict);
  printf("  \"scores\": [%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d],\n",
         ref_scores[0], ref_scores[1], ref_scores[2], ref_scores[3],
         ref_scores[4], ref_scores[5], ref_scores[6], ref_scores[7],
         ref_scores[8], ref_scores[9], ref_scores[10]);
  printf("  \"eval_ms\": {\"p50\": %.3f, \"p95\": %.3f, \"p99\": %.3f, \"mean\": %.3f, \"min\": %.3f, \"max\": %.3f},\n",
         p50_ms, pct(etimes, (size_t)iters, 95), pct(etimes, (size_t)iters, 99),
         stat_mean(etimes, (size_t)iters), etimes[0], etimes[iters - 1]);
  printf("  \"eval_total_s\": %.3f,\n", eval_total);
  printf("  \"tok_per_s_p50\": %.2f,\n", (double)seq_len / (p50_ms / 1000.0));
  printf("  \"events_per_s_p50\": %.4f\n", 1000.0 / p50_ms);
  printf("}\n");
  free(etimes); free(ftimes); free(model_buf); free(scratch_buf);
  free(pkg); free(pub); free(text);
  return 0;
}
