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

int sbl_k_gather_u32(const uint32_t *ids, const int8_t *table, uint32_t T,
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

/* ------------------------------------------------------------------ */
/* SBLP v2: Qwen2.5-0.5B fixed-point scalar reference operators        */
/* ------------------------------------------------------------------ */

static inline int16_t rd_i16_le(const uint8_t *p) {
  uint16_t u = (uint16_t)p[0] | ((uint16_t)p[1] << 8);
  return (int16_t)u;
}

void sbl_k_rmsnorm(const int8_t *x, const int32_t *gamma, int32_t shift,
                   int32_t eps_q16, uint32_t R, uint32_t L, int8_t *out) {
  for (uint32_t r = 0; r < R; r++) {
    const int8_t *xr = x + (uint64_t)r * L;
    int8_t *orow = out + (uint64_t)r * L;
    uint64_t ss = 0;
    for (uint32_t i = 0; i < L; i++) {
      int64_t v = (int64_t)xr[i];
      ss += (uint64_t)(v * v);
    }
    uint32_t rms_q = sbl_isqrt64(((ss << 16) / L) + (uint64_t)(uint32_t)eps_q16);
    for (uint32_t i = 0; i < L; i++) {
      int64_t nq = rms_q ? sbl_div_round((int64_t)xr[i] * 32768, (int64_t)rms_q)
                         : 0;
      int64_t v = nq * (int64_t)gamma[i];
      orow[i] = sbl_sat8(sbl_rshift_round(v, (unsigned)shift));
    }
  }
}

void sbl_k_rope_neox(const int8_t *x, const int16_t *cos_tab,
                     const int16_t *sin_tab, uint32_t T, uint32_t H, uint32_t D,
                     uint32_t pos_offset, int8_t *out) {
  uint32_t half = D / 2u;
  uint32_t stride = H * D;
  for (uint32_t t = 0; t < T; t++) {
    uint32_t pos = pos_offset + t;
    const int16_t *ct = cos_tab + (uint64_t)pos * half;
    const int16_t *st = sin_tab + (uint64_t)pos * half;
    const int8_t *xt = x + (uint64_t)t * stride;
    int8_t *ot = out + (uint64_t)t * stride;
    for (uint32_t h = 0; h < H; h++) {
      const int8_t *xh = xt + (uint64_t)h * D;
      int8_t *oh = ot + (uint64_t)h * D;
      for (uint32_t i = 0; i < half; i++) {
        int64_t x0 = (int64_t)xh[i];
        int64_t x1 = (int64_t)xh[i + half];
        int64_t c = (int64_t)ct[i];
        int64_t s = (int64_t)st[i];
        oh[i] = sbl_sat8(sbl_rshift_round(x0 * c - x1 * s, 14u));
        oh[i + half] = sbl_sat8(sbl_rshift_round(x0 * s + x1 * c, 14u));
      }
    }
  }
}

void sbl_k_swiglu_rq(const int8_t *gate, const int8_t *up,
                     const int16_t *silu_lut, int32_t shift, uint32_t n,
                     int8_t *out) {
  for (uint32_t i = 0; i < n; i++) {
    int64_t sg = (int64_t)silu_lut[(uint8_t)((int32_t)gate[i] + 128)];
    int64_t v = sg * (int64_t)up[i];
    out[i] = sbl_sat8(sbl_rshift_round(v, (unsigned)shift));
  }
}

/* Causal GQA attention: outer loop over kv_head so all (Hq/Hkv) query heads
 * reuse the L1-resident K/V slices (7x KV bandwidth reduction on Qwen2.5-0.5B).
 * Uses a 64-element tile (512 B stack) and two-pass max/sum so the kernel stack
 * frame stays well under 1024 bytes for any T <= 2048 and D <= 256. */
void sbl_k_gqa_causal_attn(const int8_t *q, const int8_t *k, const int8_t *v,
                           const int32_t *exp_tab, uint32_t T, uint32_t Hq,
                           uint32_t Hkv, uint32_t D, int32_t qk_shift,
                           int8_t *out) {
  uint32_t gqa = Hq / Hkv;
  uint32_t q_stride = Hq * D;
  uint32_t kv_stride = Hkv * D;
  int64_t v_acc[64];

  for (uint32_t kvh = 0; kvh < Hkv; kvh++) {
    for (uint32_t g = 0; g < gqa; g++) {
      uint32_t qh = kvh * gqa + g;
      for (uint32_t t = 0; t < T; t++) {
        const int8_t *qt = q + (uint64_t)t * q_stride + (uint64_t)qh * D;
        int8_t *ot = out + (uint64_t)t * q_stride + (uint64_t)qh * D;
        int32_t mx = -128;

        for (uint32_t j = 0; j <= t; j++) {
          const int8_t *kj = k + (uint64_t)j * kv_stride + (uint64_t)kvh * D;
          int32_t dot = 0;
          for (uint32_t d = 0; d < D; d++)
            dot += (int32_t)qt[d] * (int32_t)kj[d];
          int8_t s = sbl_sat8(sbl_rshift_round((int64_t)dot, (unsigned)qk_shift));
          if (s > mx) mx = s;
        }

        for (uint32_t d0 = 0; d0 < D; d0 += 64u) {
          uint32_t dlen = (D - d0 < 64u) ? (D - d0) : 64u;
          uint64_t sum = 0;
          for (uint32_t d = 0; d < dlen; d++) v_acc[d] = 0;
          for (uint32_t j = 0; j <= t; j++) {
            const int8_t *kj = k + (uint64_t)j * kv_stride + (uint64_t)kvh * D;
            const int8_t *vj =
                v + (uint64_t)j * kv_stride + (uint64_t)kvh * D + d0;
            int32_t dot = 0;
            for (uint32_t d = 0; d < D; d++)
              dot += (int32_t)qt[d] * (int32_t)kj[d];
            int8_t s =
                sbl_sat8(sbl_rshift_round((int64_t)dot, (unsigned)qk_shift));
            int32_t diff = mx - (int32_t)s;
            if (diff < 0) diff = 0;
            else if (diff > 255) diff = 255;
            uint64_t e = (uint64_t)exp_tab[diff];
            sum += e;
            for (uint32_t d = 0; d < dlen; d++)
              v_acc[d] += (int64_t)e * (int64_t)vj[d];
          }
          if (sum > 0u) {
            for (uint32_t d = 0; d < dlen; d++)
              ot[d0 + d] = sbl_sat8(sbl_div_round(v_acc[d], (int64_t)sum));
          } else {
            for (uint32_t d = 0; d < dlen; d++) ot[d0 + d] = 0;
          }
        }
      }
    }
  }
}

/* Group-32 symmetric int4 (w_u4 = w_s4 + 8 in [0..15]) dot product for one
 * 32-element group. Split nibble layout: low nibble = idx 0..15, high = 16..31. */
static inline int32_t q4g32_dot_group(const int8_t *a, const uint8_t *qs,
                                      int32_t a_sum) {
  int32_t udot = 0;
  for (uint32_t j = 0; j < 16u; j++) {
    uint8_t byte = qs[j];
    int32_t w0 = (int32_t)(byte & 0x0Fu);
    int32_t w1 = (int32_t)(byte >> 4);
    udot += w0 * (int32_t)a[j] + w1 * (int32_t)a[j + 16u];
  }
  return udot - 8 * a_sum;
}

static int64_t q4g32_row_acc(const int8_t *ar, const uint8_t *wr,
                             uint32_t n_groups, int64_t init_acc) {
  int64_t acc = init_acc;
  for (uint32_t g = 0; g < n_groups; g++) {
    const int8_t *ag = ar + (uint64_t)g * 32u;
    const uint8_t *bg = wr + (uint64_t)g * 18u;
    int32_t a_sum = 0;
    for (uint32_t j = 0; j < 32u; j++) a_sum += (int32_t)ag[j];
    int32_t dot32 = q4g32_dot_group(ag, bg, a_sum);
    int32_t scale_g = (int32_t)rd_i16_le(bg + 16u);
    acc += (int64_t)dot32 * (int64_t)scale_g;
  }
  return acc;
}

static inline int64_t scale_bias(int32_t b, unsigned bsh) {
  return (int64_t)b * (1ll << bsh);
}

void sbl_k_q4g32_matmul_rq_scalar(const int8_t *a, const uint8_t *w,
                                  const int32_t *bias, const int32_t *shift_tab,
                                  int32_t shift, int32_t bias_shift, uint32_t M,
                                  uint32_t N, uint32_t K, int8_t *out) {
  uint32_t n_groups = K / 32u;
  uint64_t row_bytes = (uint64_t)n_groups * 18u;
  unsigned bsh = (unsigned)bias_shift;

  for (uint32_t m = 0; m < M; m++) {
    const int8_t *ar = a + (uint64_t)m * K;
    int8_t *orow = out + (uint64_t)m * N;
    uint32_t n = 0;
    /* 4-row register blocking: shares activation group sum across 4 output rows. */
    for (; n + 4u <= N; n += 4u) {
      const uint8_t *w0 = w + (uint64_t)(n + 0u) * row_bytes;
      const uint8_t *w1 = w + (uint64_t)(n + 1u) * row_bytes;
      const uint8_t *w2 = w + (uint64_t)(n + 2u) * row_bytes;
      const uint8_t *w3 = w + (uint64_t)(n + 3u) * row_bytes;
      int64_t acc0 = bias ? scale_bias(bias[n + 0u], bsh) : 0;
      int64_t acc1 = bias ? scale_bias(bias[n + 1u], bsh) : 0;
      int64_t acc2 = bias ? scale_bias(bias[n + 2u], bsh) : 0;
      int64_t acc3 = bias ? scale_bias(bias[n + 3u], bsh) : 0;
      for (uint32_t g = 0; g < n_groups; g++) {
        const int8_t *ag = ar + (uint64_t)g * 32u;
        int32_t a_sum = 0;
        for (uint32_t j = 0; j < 32u; j++) a_sum += (int32_t)ag[j];
        const uint8_t *b0 = w0 + (uint64_t)g * 18u;
        const uint8_t *b1 = w1 + (uint64_t)g * 18u;
        const uint8_t *b2 = w2 + (uint64_t)g * 18u;
        const uint8_t *b3 = w3 + (uint64_t)g * 18u;
        acc0 += (int64_t)q4g32_dot_group(ag, b0, a_sum) * (int64_t)rd_i16_le(b0 + 16u);
        acc1 += (int64_t)q4g32_dot_group(ag, b1, a_sum) * (int64_t)rd_i16_le(b1 + 16u);
        acc2 += (int64_t)q4g32_dot_group(ag, b2, a_sum) * (int64_t)rd_i16_le(b2 + 16u);
        acc3 += (int64_t)q4g32_dot_group(ag, b3, a_sum) * (int64_t)rd_i16_le(b3 + 16u);
      }
      orow[n + 0u] = sbl_sat8(sbl_rshift_round(acc0, (unsigned)(shift_tab ? shift_tab[n + 0u] : shift)));
      orow[n + 1u] = sbl_sat8(sbl_rshift_round(acc1, (unsigned)(shift_tab ? shift_tab[n + 1u] : shift)));
      orow[n + 2u] = sbl_sat8(sbl_rshift_round(acc2, (unsigned)(shift_tab ? shift_tab[n + 2u] : shift)));
      orow[n + 3u] = sbl_sat8(sbl_rshift_round(acc3, (unsigned)(shift_tab ? shift_tab[n + 3u] : shift)));
    }
    for (; n < N; n++) {
      int64_t init = bias ? scale_bias(bias[n], bsh) : 0;
      int64_t acc = q4g32_row_acc(ar, w + (uint64_t)n * row_bytes, n_groups, init);
      orow[n] = sbl_sat8(sbl_rshift_round(acc, (unsigned)(shift_tab ? shift_tab[n] : shift)));
    }
  }
}

static inline int32_t q8g32_dot_group(const int8_t *a, const uint8_t *qs) {
  int32_t dot = 0;
  const int8_t *w = (const int8_t *)(const void *)qs;
  for (uint32_t j = 0; j < 32u; j++) dot += (int32_t)a[j] * (int32_t)w[j];
  return dot;
}

void sbl_k_q8g32_matmul_rq_scalar(const int8_t *a, const uint8_t *w,
                                  const int32_t *bias, const int32_t *shift_tab,
                                  int32_t shift, int32_t bias_shift, uint32_t M,
                                  uint32_t N, uint32_t K, int8_t *out) {
  uint32_t n_groups = K / 32u;
  uint64_t row_bytes = (uint64_t)n_groups * 36u;
  unsigned bsh = (unsigned)bias_shift;

  for (uint32_t m = 0; m < M; m++) {
    const int8_t *ar = a + (uint64_t)m * K;
    int8_t *orow = out + (uint64_t)m * N;
    uint32_t n = 0;
    for (; n + 4u <= N; n += 4u) {
      const uint8_t *w0 = w + (uint64_t)(n + 0u) * row_bytes;
      const uint8_t *w1 = w + (uint64_t)(n + 1u) * row_bytes;
      const uint8_t *w2 = w + (uint64_t)(n + 2u) * row_bytes;
      const uint8_t *w3 = w + (uint64_t)(n + 3u) * row_bytes;
      int64_t acc0 = bias ? scale_bias(bias[n + 0u], bsh) : 0;
      int64_t acc1 = bias ? scale_bias(bias[n + 1u], bsh) : 0;
      int64_t acc2 = bias ? scale_bias(bias[n + 2u], bsh) : 0;
      int64_t acc3 = bias ? scale_bias(bias[n + 3u], bsh) : 0;
      for (uint32_t g = 0; g < n_groups; g++) {
        const int8_t *ag = ar + (uint64_t)g * 32u;
        const uint8_t *b0 = w0 + (uint64_t)g * 36u;
        const uint8_t *b1 = w1 + (uint64_t)g * 36u;
        const uint8_t *b2 = w2 + (uint64_t)g * 36u;
        const uint8_t *b3 = w3 + (uint64_t)g * 36u;
        acc0 += (int64_t)q8g32_dot_group(ag, b0) * (int64_t)rd_i16_le(b0 + 32u);
        acc1 += (int64_t)q8g32_dot_group(ag, b1) * (int64_t)rd_i16_le(b1 + 32u);
        acc2 += (int64_t)q8g32_dot_group(ag, b2) * (int64_t)rd_i16_le(b2 + 32u);
        acc3 += (int64_t)q8g32_dot_group(ag, b3) * (int64_t)rd_i16_le(b3 + 32u);
      }
      orow[n + 0u] = sbl_sat8(sbl_rshift_round(acc0, (unsigned)(shift_tab ? shift_tab[n + 0u] : shift)));
      orow[n + 1u] = sbl_sat8(sbl_rshift_round(acc1, (unsigned)(shift_tab ? shift_tab[n + 1u] : shift)));
      orow[n + 2u] = sbl_sat8(sbl_rshift_round(acc2, (unsigned)(shift_tab ? shift_tab[n + 2u] : shift)));
      orow[n + 3u] = sbl_sat8(sbl_rshift_round(acc3, (unsigned)(shift_tab ? shift_tab[n + 3u] : shift)));
    }
    for (; n < N; n++) {
      const uint8_t *wr = w + (uint64_t)n * row_bytes;
      int64_t acc = bias ? scale_bias(bias[n], bsh) : 0;
      for (uint32_t g = 0; g < n_groups; g++) {
        const uint8_t *bg = wr + (uint64_t)g * 36u;
        acc += (int64_t)q8g32_dot_group(ar + (uint64_t)g * 32u, bg) *
               (int64_t)rd_i16_le(bg + 32u);
      }
      orow[n] = sbl_sat8(sbl_rshift_round(acc, (unsigned)(shift_tab ? shift_tab[n] : shift)));
    }
  }
}

void sbl_k_q4g32_lmhead_i32_scalar(const int8_t *a_last, const uint8_t *w,
                                   const int32_t *bias,
                                   const int32_t *shift_tab,
                                   const uint32_t *row_ids, int32_t shift,
                                   int32_t bias_shift, uint32_t n_rows,
                                   uint32_t K, int32_t *out) {
  uint32_t n_groups = K / 32u;
  uint64_t row_bytes = (uint64_t)n_groups * 18u;
  unsigned bsh = (unsigned)bias_shift;

  for (uint32_t i = 0; i < n_rows; i++) {
    uint32_t r = row_ids ? row_ids[i] : i;
    int64_t init = bias ? scale_bias(bias[r], bsh) : 0;
    int64_t acc = q4g32_row_acc(a_last, w + (uint64_t)r * row_bytes, n_groups, init);
    unsigned sh = (unsigned)(shift_tab ? shift_tab[r] : shift);
    out[i] = sbl_sat32(sbl_rshift_round(acc, sh));
  }
}

void sbl_k_q8g32_lmhead_i32_scalar(const int8_t *a_last, const uint8_t *w,
                                   const int32_t *bias,
                                   const int32_t *shift_tab,
                                   const uint32_t *row_ids, int32_t shift,
                                   int32_t bias_shift, uint32_t n_rows,
                                   uint32_t K, int32_t *out) {
  uint32_t n_groups = K / 32u;
  uint64_t row_bytes = (uint64_t)n_groups * 36u;
  unsigned bsh = (unsigned)bias_shift;

  for (uint32_t i = 0; i < n_rows; i++) {
    uint32_t r = row_ids ? row_ids[i] : i;
    const uint8_t *wr = w + (uint64_t)r * row_bytes;
    int64_t acc = bias ? scale_bias(bias[r], bsh) : 0;
    for (uint32_t g = 0; g < n_groups; g++) {
      const uint8_t *bg = wr + (uint64_t)g * 36u;
      acc += (int64_t)q8g32_dot_group(a_last + (uint64_t)g * 32u, bg) *
             (int64_t)rd_i16_le(bg + 32u);
    }
    unsigned sh = (unsigned)(shift_tab ? shift_tab[r] : shift);
    out[i] = sbl_sat32(sbl_rshift_round(acc, sh));
  }
}

#if !defined(SBL_ENABLE_X86_SIMD)
int sbl_simd_caps_available(uint64_t cpu_caps) { return cpu_caps == 0ull; }

void sbl_k_q4g32_matmul_rq(uint64_t cpu_caps, const int8_t *a, const uint8_t *w,
                           const int32_t *bias, const int32_t *shift_tab,
                           int32_t shift, int32_t bias_shift, uint32_t M,
                           uint32_t N, uint32_t K, int8_t *out) {
  (void)cpu_caps;
  sbl_k_q4g32_matmul_rq_scalar(a, w, bias, shift_tab, shift, bias_shift, M, N,
                               K, out);
}

void sbl_k_q8g32_matmul_rq(uint64_t cpu_caps, const int8_t *a, const uint8_t *w,
                           const int32_t *bias, const int32_t *shift_tab,
                           int32_t shift, int32_t bias_shift, uint32_t M,
                           uint32_t N, uint32_t K, int8_t *out) {
  (void)cpu_caps;
  sbl_k_q8g32_matmul_rq_scalar(a, w, bias, shift_tab, shift, bias_shift, M, N,
                               K, out);
}

void sbl_k_q4g32_lmhead_i32(uint64_t cpu_caps, const int8_t *a_last,
                            const uint8_t *w, const int32_t *bias,
                            const int32_t *shift_tab, const uint32_t *row_ids,
                            int32_t shift, int32_t bias_shift, uint32_t n_rows,
                            uint32_t K, int32_t *out) {
  (void)cpu_caps;
  sbl_k_q4g32_lmhead_i32_scalar(a_last, w, bias, shift_tab, row_ids, shift,
                                bias_shift, n_rows, K, out);
}

void sbl_k_q8g32_lmhead_i32(uint64_t cpu_caps, const int8_t *a_last,
                            const uint8_t *w, const int32_t *bias,
                            const int32_t *shift_tab, const uint32_t *row_ids,
                            int32_t shift, int32_t bias_shift, uint32_t n_rows,
                            uint32_t K, int32_t *out) {
  (void)cpu_caps;
  sbl_k_q8g32_lmhead_i32_scalar(a_last, w, bias, shift_tab, row_ids, shift,
                                bias_shift, n_rows, K, out);
}
#endif
