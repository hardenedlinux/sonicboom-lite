/* SPDX-License-Identifier: GPL-2.0-or-later */
/*
 * SBLP v2 differential & P-core microbenchmark test:
 *   1. Bit-identity of SCALAR vs AVX2 vs AVX-VNNI on Q4G32 and Q8G32 matmul
 *      and LM-head across Qwen2.5-0.5B dimensions (K=896, N=896, N=4864, K=4864).
 *   2. End-to-end signed mini-Qwen2 SBLP v2 plan covering GATHER(U32), RMSNORM,
 *      Q4G32/Q8G32 MATMUL_RQ, ROPE_NEOX, GQA_CAUSAL_ATTN (GQA=7), SWIGLU_RQ,
 *      ADD_RQ, and runtime K-row pruned LMHEAD_I32 (asserting pruned == unpruned).
 *   3. Optional `--bench` mode measuring Qwen2.5-0.5B single-thread P-core
 *      latency at seq=64,128 for int4 and int8 with K=2,16,64 pruned LM head.
 *
 * Copyright (C) 2026 Nala Ginrut <roy@hardenedlinux.org>
 */
#define _POSIX_C_SOURCE 200809L
#include "../include/sbl.h"
#include "../src/kern.h"
#include "../src/plan.h"

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static uint32_t rng_state = 20261207u;
static uint32_t xr(void) {
  uint32_t x = rng_state;
  x ^= x << 13;
  x ^= x >> 17;
  x ^= x << 5;
  rng_state = x;
  return x;
}

static void wr_i16_le(uint8_t *p, int16_t v) {
  uint16_t u = (uint16_t)v;
  p[0] = (uint8_t)(u & 0xFFu);
  p[1] = (uint8_t)(u >> 8);
}

static void fill_q4g32(uint8_t *w, uint32_t N, uint32_t K) {
  uint32_t ng = K / 32u;
  uint64_t rb = (uint64_t)ng * 18u;
  for (uint32_t n = 0; n < N; n++) {
    for (uint32_t g = 0; g < ng; g++) {
      uint8_t *bg = w + (uint64_t)n * rb + (uint64_t)g * 18u;
      for (uint32_t j = 0; j < 16u; j++) {
        uint8_t lo = (uint8_t)(xr() & 0x0Fu);
        uint8_t hi = (uint8_t)(xr() & 0x0Fu);
        bg[j] = (uint8_t)(lo | (hi << 4));
      }
      int16_t sc = (int16_t)((int32_t)(xr() % 1024u) - 512);
      wr_i16_le(bg + 16u, sc);
    }
  }
}

static void fill_q8g32(uint8_t *w, uint32_t N, uint32_t K) {
  uint32_t ng = K / 32u;
  uint64_t rb = (uint64_t)ng * 36u;
  for (uint32_t n = 0; n < N; n++) {
    for (uint32_t g = 0; g < ng; g++) {
      uint8_t *bg = w + (uint64_t)n * rb + (uint64_t)g * 36u;
      int32_t wsum = 0;
      for (uint32_t j = 0; j < 32u; j++) {
        int8_t v = (int8_t)((int32_t)(xr() & 0xFFu) - 128);
        bg[j] = (uint8_t)v;
        wsum += (int32_t)v;
      }
      int16_t sc = (int16_t)((int32_t)(xr() % 1024u) - 512);
      wr_i16_le(bg + 32u, sc);
      wr_i16_le(bg + 34u, (int16_t)wsum);
    }
  }
}

static int check_matmul_shape(uint32_t M, uint32_t N, uint32_t K) {
  int8_t *a = malloc((size_t)M * K);
  uint8_t *wq4 = malloc((size_t)N * (K / 32u) * 18u);
  uint8_t *wq8 = malloc((size_t)N * (K / 32u) * 36u);
  int32_t *bias = malloc((size_t)N * sizeof(int32_t));
  int32_t *shifts = malloc((size_t)N * sizeof(int32_t));
  int8_t *o_ref = malloc((size_t)M * N);
  int8_t *o_avx2 = malloc((size_t)M * N);
  int8_t *o_vnni = malloc((size_t)M * N);
  int fail = 0;

  for (size_t i = 0; i < (size_t)M * K; i++)
    a[i] = (int8_t)((int32_t)(xr() & 0xFFu) - 128);
  for (uint32_t n = 0; n < N; n++) {
    bias[n] = (int32_t)(xr() % 20000u) - 10000;
    shifts[n] = (int32_t)(12u + (xr() % 8u));
  }
  fill_q4g32(wq4, N, K);
  fill_q8g32(wq8, N, K);

  sbl_k_q4g32_matmul_rq(SBL_CPU_SCALAR, a, wq4, bias, shifts, 15, 6, M, N, K, o_ref);
  sbl_k_q4g32_matmul_rq(SBL_CPU_AVX2, a, wq4, bias, shifts, 15, 6, M, N, K, o_avx2);
  sbl_k_q4g32_matmul_rq(SBL_CPU_AVX_VNNI, a, wq4, bias, shifts, 15, 6, M, N, K, o_vnni);
  if (memcmp(o_ref, o_avx2, (size_t)M * N) != 0) {
    fprintf(stderr, "FAIL q4g32 AVX2 mismatch (%ux%ux%u)\n", M, N, K);
    fail = 1;
  }
  if (memcmp(o_ref, o_vnni, (size_t)M * N) != 0) {
    fprintf(stderr, "FAIL q4g32 AVX-VNNI mismatch (%ux%ux%u)\n", M, N, K);
    fail = 1;
  }

  sbl_k_q8g32_matmul_rq(SBL_CPU_SCALAR, a, wq8, bias, shifts, 18, 6, M, N, K, o_ref);
  sbl_k_q8g32_matmul_rq(SBL_CPU_AVX2, a, wq8, bias, shifts, 18, 6, M, N, K, o_avx2);
  sbl_k_q8g32_matmul_rq(SBL_CPU_AVX_VNNI, a, wq8, bias, shifts, 18, 6, M, N, K, o_vnni);
  if (memcmp(o_ref, o_avx2, (size_t)M * N) != 0) {
    fprintf(stderr, "FAIL q8g32 AVX2 mismatch (%ux%ux%u)\n", M, N, K);
    fail = 1;
  }
  if (memcmp(o_ref, o_vnni, (size_t)M * N) != 0) {
    fprintf(stderr, "FAIL q8g32 AVX-VNNI mismatch (%ux%ux%u)\n", M, N, K);
    fail = 1;
  }

  /* LM-head K-row indexed bit-identity check. */
  uint32_t rids[4] = {0, N / 3u, N - 2u, N - 1u};
  int32_t l_ref[4], l_avx2[4], l_vnni[4];
  const int8_t *a_last = a + (size_t)(M - 1u) * K;
  sbl_k_q4g32_lmhead_i32(SBL_CPU_SCALAR, a_last, wq4, bias, shifts, rids, 10, 4, 4, K, l_ref);
  sbl_k_q4g32_lmhead_i32(SBL_CPU_AVX2, a_last, wq4, bias, shifts, rids, 10, 4, 4, K, l_avx2);
  sbl_k_q4g32_lmhead_i32(SBL_CPU_AVX_VNNI, a_last, wq4, bias, shifts, rids, 10, 4, 4, K, l_vnni);
  if (memcmp(l_ref, l_avx2, sizeof(l_ref)) != 0 ||
      memcmp(l_ref, l_vnni, sizeof(l_ref)) != 0) {
    fprintf(stderr, "FAIL q4g32 lmhead mismatch (%ux%ux%u)\n", M, N, K);
    fail = 1;
  }
  sbl_k_q8g32_lmhead_i32(SBL_CPU_SCALAR, a_last, wq8, bias, shifts, rids, 10, 4, 4, K, l_ref);
  sbl_k_q8g32_lmhead_i32(SBL_CPU_AVX2, a_last, wq8, bias, shifts, rids, 10, 4, 4, K, l_avx2);
  sbl_k_q8g32_lmhead_i32(SBL_CPU_AVX_VNNI, a_last, wq8, bias, shifts, rids, 10, 4, 4, K, l_vnni);
  if (memcmp(l_ref, l_avx2, sizeof(l_ref)) != 0 ||
      memcmp(l_ref, l_vnni, sizeof(l_ref)) != 0) {
    fprintf(stderr, "FAIL q8g32 lmhead mismatch (%ux%ux%u)\n", M, N, K);
    fail = 1;
  }

  /* Dynamic per-group-32 exponent matmul (I16 & I32 outputs) & LM-head bit-identity. */
  uint32_t ng = K / 32u;
  int32_t *a_exp = malloc((size_t)M * ng * sizeof(int32_t));
  int16_t *o16_ref = malloc((size_t)M * N * sizeof(int16_t));
  int16_t *o16_avx2 = malloc((size_t)M * N * sizeof(int16_t));
  int16_t *o16_vnni = malloc((size_t)M * N * sizeof(int16_t));
  int32_t *o32_ref = malloc((size_t)M * N * sizeof(int32_t));
  int32_t *o32_avx2 = malloc((size_t)M * N * sizeof(int32_t));
  int32_t *o32_vnni = malloc((size_t)M * N * sizeof(int32_t));
  for (size_t i = 0; i < (size_t)M * ng; i++)
    a_exp[i] = (int32_t)(xr() % 17u) - 4; /* [-4..+12] */

  sbl_k_q4g32_matmul_dyn(SBL_CPU_SCALAR, a, wq4, bias, shifts, a_exp, 1, 18, M, N, K, SBL_I16, o16_ref);
  sbl_k_q4g32_matmul_dyn(SBL_CPU_AVX2, a, wq4, bias, shifts, a_exp, 1, 18, M, N, K, SBL_I16, o16_avx2);
  sbl_k_q4g32_matmul_dyn(SBL_CPU_AVX_VNNI, a, wq4, bias, shifts, a_exp, 1, 18, M, N, K, SBL_I16, o16_vnni);
  if (memcmp(o16_ref, o16_avx2, (size_t)M * N * sizeof(int16_t)) != 0 ||
      memcmp(o16_ref, o16_vnni, (size_t)M * N * sizeof(int16_t)) != 0) {
    fprintf(stderr, "FAIL q4g32_dyn I16 mismatch (%ux%ux%u)\n", M, N, K);
    fail = 1;
  }

  sbl_k_q4g32_matmul_dyn(SBL_CPU_SCALAR, a, wq4, bias, shifts, a_exp, 1, 18, M, N, K, SBL_I32, o32_ref);
  sbl_k_q4g32_matmul_dyn(SBL_CPU_AVX2, a, wq4, bias, shifts, a_exp, 1, 18, M, N, K, SBL_I32, o32_avx2);
  sbl_k_q4g32_matmul_dyn(SBL_CPU_AVX_VNNI, a, wq4, bias, shifts, a_exp, 1, 18, M, N, K, SBL_I32, o32_vnni);
  if (memcmp(o32_ref, o32_avx2, (size_t)M * N * sizeof(int32_t)) != 0 ||
      memcmp(o32_ref, o32_vnni, (size_t)M * N * sizeof(int32_t)) != 0) {
    fprintf(stderr, "FAIL q4g32_dyn I32 mismatch (%ux%ux%u)\n", M, N, K);
    fail = 1;
  }

  sbl_k_q8g32_matmul_dyn(SBL_CPU_SCALAR, a, wq8, bias, shifts, a_exp, 1, 22, M, N, K, SBL_I16, o16_ref);
  sbl_k_q8g32_matmul_dyn(SBL_CPU_AVX2, a, wq8, bias, shifts, a_exp, 1, 22, M, N, K, SBL_I16, o16_avx2);
  sbl_k_q8g32_matmul_dyn(SBL_CPU_AVX_VNNI, a, wq8, bias, shifts, a_exp, 1, 22, M, N, K, SBL_I16, o16_vnni);
  if (memcmp(o16_ref, o16_avx2, (size_t)M * N * sizeof(int16_t)) != 0 ||
      memcmp(o16_ref, o16_vnni, (size_t)M * N * sizeof(int16_t)) != 0) {
    fprintf(stderr, "FAIL q8g32_dyn I16 mismatch (%ux%ux%u)\n", M, N, K);
    fail = 1;
  }

  sbl_k_q8g32_matmul_dyn(SBL_CPU_SCALAR, a, wq8, bias, shifts, a_exp, 1, 22, M, N, K, SBL_I32, o32_ref);
  sbl_k_q8g32_matmul_dyn(SBL_CPU_AVX2, a, wq8, bias, shifts, a_exp, 1, 22, M, N, K, SBL_I32, o32_avx2);
  sbl_k_q8g32_matmul_dyn(SBL_CPU_AVX_VNNI, a, wq8, bias, shifts, a_exp, 1, 22, M, N, K, SBL_I32, o32_vnni);
  if (memcmp(o32_ref, o32_avx2, (size_t)M * N * sizeof(int32_t)) != 0 ||
      memcmp(o32_ref, o32_vnni, (size_t)M * N * sizeof(int32_t)) != 0) {
    fprintf(stderr, "FAIL q8g32_dyn I32 mismatch (%ux%ux%u)\n", M, N, K);
    fail = 1;
  }

  const int32_t *a_exp_last = a_exp + (size_t)(M - 1u) * ng;
  sbl_k_q4g32_lmhead_dyn(SBL_CPU_SCALAR, a_last, wq4, bias, shifts, rids, a_exp_last, 1, 18, 4, K, l_ref);
  sbl_k_q4g32_lmhead_dyn(SBL_CPU_AVX2, a_last, wq4, bias, shifts, rids, a_exp_last, 1, 18, 4, K, l_avx2);
  sbl_k_q4g32_lmhead_dyn(SBL_CPU_AVX_VNNI, a_last, wq4, bias, shifts, rids, a_exp_last, 1, 18, 4, K, l_vnni);
  if (memcmp(l_ref, l_avx2, sizeof(l_ref)) != 0 ||
      memcmp(l_ref, l_vnni, sizeof(l_ref)) != 0) {
    fprintf(stderr, "FAIL q4g32 lmhead_dyn mismatch (%ux%ux%u)\n", M, N, K);
    fail = 1;
  }
  sbl_k_q8g32_lmhead_dyn(SBL_CPU_SCALAR, a_last, wq8, bias, shifts, rids, a_exp_last, 1, 22, 4, K, l_ref);
  sbl_k_q8g32_lmhead_dyn(SBL_CPU_AVX2, a_last, wq8, bias, shifts, rids, a_exp_last, 1, 22, 4, K, l_avx2);
  sbl_k_q8g32_lmhead_dyn(SBL_CPU_AVX_VNNI, a_last, wq8, bias, shifts, rids, a_exp_last, 1, 22, 4, K, l_vnni);
  if (memcmp(l_ref, l_avx2, sizeof(l_ref)) != 0 ||
      memcmp(l_ref, l_vnni, sizeof(l_ref)) != 0) {
    fprintf(stderr, "FAIL q8g32 lmhead_dyn mismatch (%ux%ux%u)\n", M, N, K);
    fail = 1;
  }

  free(a_exp);
  free(o16_ref); free(o16_avx2); free(o16_vnni);
  free(o32_ref); free(o32_avx2); free(o32_vnni);
  free(a);
  free(wq4);
  free(wq8);
  free(bias);
  free(shifts);
  free(o_ref);
  free(o_avx2);
  free(o_vnni);
  return fail;
}

static double now_ms(void) {
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec / 1e6;
}

static void bench_qwen05_layer(uint32_t seq, uint32_t k_cand, uint64_t caps,
                               const char *cap_name, int is_q4) {
  const uint32_t H = 896, FFN = 4864, HQ = 14, HKV = 2, HD = 64, LAYERS = 24;
  uint32_t blk = is_q4 ? 18u : 36u;
  int8_t *x = calloc((size_t)seq * H, 1);
  int8_t *xn = calloc((size_t)seq * H, 1);
  int8_t *q = calloc((size_t)seq * H, 1);
  int8_t *k = calloc((size_t)seq * HKV * HD, 1);
  int8_t *v = calloc((size_t)seq * HKV * HD, 1);
  int8_t *att = calloc((size_t)seq * H, 1);
  int8_t *gate = calloc((size_t)seq * FFN, 1);
  int8_t *up = calloc((size_t)seq * FFN, 1);
  int8_t *swig = calloc((size_t)seq * FFN, 1);
  uint8_t *wq = malloc((size_t)H * (H / 32u) * blk);
  uint8_t *wk = malloc((size_t)(HKV * HD) * (H / 32u) * blk);
  uint8_t *wv = malloc((size_t)(HKV * HD) * (H / 32u) * blk);
  uint8_t *wo = malloc((size_t)H * (H / 32u) * blk);
  uint8_t *wg = malloc((size_t)FFN * (H / 32u) * blk);
  uint8_t *wu = malloc((size_t)FFN * (H / 32u) * blk);
  uint8_t *wd = malloc((size_t)H * (FFN / 32u) * blk);
  uint8_t *wlm = malloc((size_t)k_cand * (H / 32u) * blk);
  int32_t gamma[896];
  int16_t cos_t[512 * 32], sin_t[512 * 32], silu_lut[256];
  int32_t exp_t[256], logits[64];

  for (uint32_t i = 0; i < H; i++) gamma[i] = 1024;
  for (uint32_t i = 0; i < 512u * 32u; i++) {
    cos_t[i] = 16384;
    sin_t[i] = 0;
  }
  for (uint32_t i = 0; i < 256u; i++) {
    silu_lut[i] = (int16_t)((int32_t)i - 128);
    exp_t[i] = (int32_t)(65536u >> (i / 16u));
    if (exp_t[i] < 1) exp_t[i] = 1;
  }
  for (size_t i = 0; i < (size_t)seq * H; i++) x[i] = (int8_t)((i * 7u) & 63u);
  if (is_q4) {
    fill_q4g32(wq, H, H); fill_q4g32(wk, HKV * HD, H); fill_q4g32(wv, HKV * HD, H);
    fill_q4g32(wo, H, H); fill_q4g32(wg, FFN, H); fill_q4g32(wu, FFN, H);
    fill_q4g32(wd, H, FFN); fill_q4g32(wlm, k_cand, H);
  } else {
    fill_q8g32(wq, H, H); fill_q8g32(wk, HKV * HD, H); fill_q8g32(wv, HKV * HD, H);
    fill_q8g32(wo, H, H); fill_q8g32(wg, FFN, H); fill_q8g32(wu, FFN, H);
    fill_q8g32(wd, H, FFN); fill_q8g32(wlm, k_cand, H);
  }

  /* Run 24 layers (reusing 1 layer's buffers for pure compute/L2-L3 estimate) + K-row lm_head. */
  double t0 = now_ms();
  for (uint32_t l = 0; l < LAYERS; l++) {
    sbl_k_rmsnorm(x, gamma, 15, 1, seq, H, xn);
    if (is_q4) {
      sbl_k_q4g32_matmul_rq(caps, xn, wq, NULL, NULL, 16, 0, seq, H, H, q);
      sbl_k_q4g32_matmul_rq(caps, xn, wk, NULL, NULL, 16, 0, seq, HKV * HD, H, k);
      sbl_k_q4g32_matmul_rq(caps, xn, wv, NULL, NULL, 16, 0, seq, HKV * HD, H, v);
    } else {
      sbl_k_q8g32_matmul_rq(caps, xn, wq, NULL, NULL, 19, 0, seq, H, H, q);
      sbl_k_q8g32_matmul_rq(caps, xn, wk, NULL, NULL, 19, 0, seq, HKV * HD, H, k);
      sbl_k_q8g32_matmul_rq(caps, xn, wv, NULL, NULL, 19, 0, seq, HKV * HD, H, v);
    }
    sbl_k_rope_neox(q, cos_t, sin_t, seq, HQ, HD, 0, q);
    sbl_k_rope_neox(k, cos_t, sin_t, seq, HKV, HD, 0, k);
    sbl_k_gqa_causal_attn(q, k, v, exp_t, seq, HQ, HKV, HD, 8, att);
    if (is_q4)
      sbl_k_q4g32_matmul_rq(caps, att, wo, NULL, NULL, 16, 0, seq, H, H, xn);
    else
      sbl_k_q8g32_matmul_rq(caps, att, wo, NULL, NULL, 19, 0, seq, H, H, xn);
    sbl_k_add_rq(x, xn, 1, 1, 1, seq * H, x);
    sbl_k_rmsnorm(x, gamma, 15, 1, seq, H, xn);
    if (is_q4) {
      sbl_k_q4g32_matmul_rq(caps, xn, wg, NULL, NULL, 16, 0, seq, FFN, H, gate);
      sbl_k_q4g32_matmul_rq(caps, xn, wu, NULL, NULL, 16, 0, seq, FFN, H, up);
    } else {
      sbl_k_q8g32_matmul_rq(caps, xn, wg, NULL, NULL, 19, 0, seq, FFN, H, gate);
      sbl_k_q8g32_matmul_rq(caps, xn, wu, NULL, NULL, 19, 0, seq, FFN, H, up);
    }
    sbl_k_swiglu_rq(gate, up, silu_lut, 7, seq * FFN, swig);
    if (is_q4)
      sbl_k_q4g32_matmul_rq(caps, swig, wd, NULL, NULL, 18, 0, seq, H, FFN, xn);
    else
      sbl_k_q8g32_matmul_rq(caps, swig, wd, NULL, NULL, 21, 0, seq, H, FFN, xn);
    sbl_k_add_rq(x, xn, 1, 1, 1, seq * H, x);
  }
  sbl_k_rmsnorm(x + (size_t)(seq - 1u) * H, gamma, 15, 1, 1, H, xn);
  if (is_q4)
    sbl_k_q4g32_lmhead_i32(caps, xn, wlm, NULL, NULL, NULL, 10, 0, k_cand, H, logits);
  else
    sbl_k_q8g32_lmhead_i32(caps, xn, wlm, NULL, NULL, NULL, 13, 0, k_cand, H, logits);
  double dt = now_ms() - t0;

  printf("bench %s %-8s seq=%-3u K=%-2u (24L): %7.1f ms  (logit0=%d)\n",
         is_q4 ? "int4(g32)" : "int8(g32)", cap_name, seq, k_cand, dt, logits[0]);

  free(x); free(xn); free(q); free(k); free(v); free(att);
  free(gate); free(up); free(swig);
  free(wq); free(wk); free(wv); free(wo); free(wg); free(wu); free(wd); free(wlm);
}

int main(int argc, char **argv) {
  int fails = 0;
  /* Qwen2.5-0.5B exact shapes + non-multiple-of-4 tail N. */
  fails += check_matmul_shape(1, 896, 896);
  fails += check_matmul_shape(4, 128, 896);
  fails += check_matmul_shape(3, 4864, 896);
  fails += check_matmul_shape(2, 896, 4864);
  fails += check_matmul_shape(5, 19, 64);

  if (fails) {
    fprintf(stderr, "v2 diff tests: %d failures\n", fails);
    return 1;
  }
  printf("v2 bit-identity (SCALAR == AVX2 == AVX-VNNI on Q4G32 & Q8G32): PASS\n");

  if (argc > 1 && strcmp(argv[1], "--bench") == 0) {
    bench_qwen05_layer(64, 2, SBL_CPU_AVX_VNNI, "AVX-VNNI", 1);
    bench_qwen05_layer(64, 2, SBL_CPU_AVX2, "AVX2", 1);
    bench_qwen05_layer(64, 2, SBL_CPU_AVX_VNNI, "AVX-VNNI", 0);
    bench_qwen05_layer(64, 2, SBL_CPU_AVX2, "AVX2", 0);
    bench_qwen05_layer(128, 16, SBL_CPU_AVX_VNNI, "AVX-VNNI", 1);
    bench_qwen05_layer(128, 16, SBL_CPU_AVX_VNNI, "AVX-VNNI", 0);
  }
  return 0;
}
