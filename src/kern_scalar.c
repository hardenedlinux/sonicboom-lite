/* SPDX-License-Identifier: GPL-2.0-or-later */
/*
 * Scalar reference operator routines. The plan verifier guarantees the
 * ranges these routines assume (see the comments in plan.h and the checks in
 * plan.c); under those ranges no expression below overflows.
 * Copyright (C) 2026 Nala Ginrut <roy@hardenedlinux.org>
 */
#include "kern.h"
#include "int.h"

void sbl_k_matmul_rq(const int8_t *a, const int8_t *w, const int32_t *bias,
                     const int32_t *mult_tab, const int32_t *shift_tab,
                     int32_t mult, int32_t shift, int32_t act, uint32_t M,
                     uint32_t N, uint32_t K, int8_t *out) {
  for (uint32_t m = 0; m < M; m++) {
    const int8_t *ar = a + (uint64_t)m * K;
    for (uint32_t n = 0; n < N; n++) {
      const int8_t *wr = w + (uint64_t)n * K;
      int32_t acc = bias ? bias[n] : 0;
      for (uint32_t k = 0; k < K; k++)
        acc += (int32_t)ar[k] * (int32_t)wr[k];
      int8_t y = sbl_requant(acc, mult_tab ? mult_tab[n] : mult,
                             shift_tab ? shift_tab[n] : shift);
      if (act == 1 && y < 0) y = 0;
      out[(uint64_t)m * N + n] = y;
    }
  }
}

void sbl_k_matmul_i32(const int8_t *a, const int8_t *w, const int32_t *bias,
                      uint32_t M, uint32_t N, uint32_t K, int32_t *out) {
  for (uint32_t m = 0; m < M; m++) {
    const int8_t *ar = a + (uint64_t)m * K;
    for (uint32_t n = 0; n < N; n++) {
      const int8_t *wr = w + (uint64_t)n * K;
      int32_t acc = bias ? bias[n] : 0;
      for (uint32_t k = 0; k < K; k++)
        acc += (int32_t)ar[k] * (int32_t)wr[k];
      out[(uint64_t)m * N + n] = acc;
    }
  }
}

void sbl_k_add_rq(const int8_t *a, const int8_t *b, int32_t ma, int32_t mb,
                  int32_t s, uint32_t n, int8_t *out) {
  for (uint32_t i = 0; i < n; i++) {
    int64_t v = (int64_t)a[i] * ma + (int64_t)b[i] * mb;
    out[i] = sbl_sat8(sbl_rshift_round(v, (unsigned)s));
  }
}

void sbl_k_lut8(const int8_t *x, const int8_t *table, uint32_t n, int8_t *out) {
  for (uint32_t i = 0; i < n; i++)
    out[i] = table[(uint8_t)((int32_t)x[i] + 128)];
}

void sbl_k_softmax(const int8_t *x, const int32_t *exp_table, uint32_t R,
                   uint32_t L, int8_t *out) {
  for (uint32_t r = 0; r < R; r++) {
    const int8_t *xr = x + (uint64_t)r * L;
    int8_t *orow = out + (uint64_t)r * L;
    int32_t mx = -128;
    uint64_t sum = 0;
    for (uint32_t i = 0; i < L; i++)
      if (xr[i] > mx) mx = xr[i];
    for (uint32_t i = 0; i < L; i++)
      sum += (uint64_t)exp_table[mx - xr[i]];
    /* exp_table[0] >= 1 (verified), so sum >= 1. */
    for (uint32_t i = 0; i < L; i++) {
      uint64_t e = (uint64_t)exp_table[mx - xr[i]];
      orow[i] = (int8_t)((e * 254u + sum) / (2u * sum));
    }
  }
}

void sbl_k_layernorm(const int8_t *x, const int32_t *gamma,
                     const int32_t *beta, int32_t shift, uint32_t R,
                     uint32_t L, int8_t *out) {
  for (uint32_t r = 0; r < R; r++) {
    const int8_t *xr = x + (uint64_t)r * L;
    int8_t *orow = out + (uint64_t)r * L;
    int64_t sum = 0;
    uint64_t ss = 0;
    for (uint32_t i = 0; i < L; i++) sum += xr[i];
    int32_t mean = (int32_t)sbl_div_round(sum, (int64_t)L);
    for (uint32_t i = 0; i < L; i++) {
      int64_t d = (int64_t)xr[i] - mean;
      ss += (uint64_t)(d * d);
    }
    uint32_t sigma_q = sbl_isqrt64((ss << 16) / L);
    for (uint32_t i = 0; i < L; i++) {
      int64_t d = (int64_t)xr[i] - mean;
      int64_t nq = sigma_q ? sbl_div_round(d * 32768, (int64_t)sigma_q) : 0;
      int64_t v = nq * gamma[i] + beta[i];
      orow[i] = sbl_sat8(sbl_rshift_round(v, (unsigned)shift));
    }
  }
}

int sbl_k_gather(const uint16_t *ids, const int8_t *table, uint32_t T,
                 uint32_t V, uint32_t D, int8_t *out) {
  for (uint32_t t = 0; t < T; t++) {
    uint32_t id = ids[t];
    if (id >= V) return -1;
    const int8_t *src = table + (uint64_t)id * D;
    int8_t *dst = out + (uint64_t)t * D;
    for (uint32_t d = 0; d < D; d++) dst[d] = src[d];
  }
  return 0;
}

void sbl_k_meanpool(const int8_t *x, uint32_t T, uint32_t D, int8_t *out) {
  for (uint32_t d = 0; d < D; d++) {
    int64_t s = 0;
    for (uint32_t t = 0; t < T; t++) s += x[(uint64_t)t * D + d];
    out[d] = sbl_sat8(sbl_div_round(s, (int64_t)T));
  }
}

void sbl_k_transpose(const int8_t *x, uint32_t R, uint32_t C, int8_t *out) {
  for (uint32_t i = 0; i < R; i++)
    for (uint32_t j = 0; j < C; j++)
      out[(uint64_t)j * R + i] = x[(uint64_t)i * C + j];
}
