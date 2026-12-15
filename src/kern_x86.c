/* SPDX-License-Identifier: GPL-2.0-or-later */
/*
 * x86-64 AVX2 and AVX-VNNI (VPDPBUSD) bit-identical ukernels for group-32
 * symmetric int4 (w_u4 = w_s4 + 8) and int8 matmul/lmhead.
 *
 * No AVX-512 instructions (compatible with Meteor Lake Core Ultra 9 185H).
 * Compiled only when SBL_ENABLE_X86_SIMD is enabled; every output byte is
 * guaranteed bit-identical to the scalar reference in kern_scalar.c.
 *
 * Copyright (C) 2026 Nala Ginrut <roy@hardenedlinux.org>
 */
#if defined(SBL_ENABLE_X86_SIMD) && defined(__x86_64__)

#include "../include/sbl.h"
#include "int.h"
#include "kern.h"

#include <immintrin.h>

static inline int16_t rd_i16_le(const uint8_t *p) {
  uint16_t u = (uint16_t)p[0] | ((uint16_t)p[1] << 8);
  return (int16_t)u;
}

static inline int64_t scale_bias(int32_t b, unsigned bsh) {
  return (int64_t)b * (1ll << bsh);
}

static inline void store_dyn_out(int64_t acc, const int32_t *bias, uint32_t n,
                                 int32_t sh, int32_t ae, uint8_t out_dt,
                                 void *orow) {
  int64_t v = sbl_shift_round(acc, sh - ae);
  if (bias) v += (int64_t)bias[n];
  if (out_dt == SBL_I16)
    ((int16_t *)orow)[n] = sbl_sat16(v);
  else if (out_dt == SBL_I32)
    ((int32_t *)orow)[n] = sbl_sat32(v);
  else
    ((int8_t *)orow)[n] = sbl_sat8(v);
}

static inline void *row_ptr_dt(void *base, uint64_t row_off, uint8_t dt) {
  if (dt == SBL_I16) return (int16_t *)base + row_off;
  if (dt == SBL_I32) return (int32_t *)base + row_off;
  return (int8_t *)base + row_off;
}

static inline int32_t row_max_exp(const int32_t *erow, uint32_t ng, int per_grp) {
  if (!erow) return 0;
  if (!per_grp) return erow[0];
  int32_t mx = erow[0];
  for (uint32_t g = 1; g < ng; g++)
    if (erow[g] > mx) mx = erow[g];
  return mx;
}

static inline int64_t grp_term_fast(int32_t dot32, int32_t scale_g,
                                    uint8_t dsh, uint64_t half) {
  int64_t p = (int64_t)dot32 * (int64_t)scale_g;
  uint64_t mask = (p < 0) ? ~0ull : 0ull;
  uint64_t ax = ((uint64_t)p ^ mask) - mask;
  uint64_t r = (ax + half) >> dsh;
  return (int64_t)((r ^ mask) - mask);
}

static inline int64_t grp_term_dsh(int32_t dot32, int32_t scale_g,
                                   uint8_t dsh) {
  if (dsh == 0u) return (int64_t)dot32 * (int64_t)scale_g;
  return grp_term_fast(dot32, scale_g, dsh, 1ull << (dsh - 1u));
}

#define SBL_TILE_CAP 8192u
#define SBL_TILE_MB 64u

static inline uint32_t calc_mb_step(uint32_t ng) {
  uint32_t step = (ng <= SBL_TILE_CAP) ? (SBL_TILE_CAP / ng) : 1u;
  if (step > SBL_TILE_MB) step = SBL_TILE_MB;
  if (step >= 4u) step &= ~3u;
  return step ? step : 1u;
}

static inline unsigned grp_dsh(const int32_t *erow, uint32_t g, int per_grp,
                               int32_t max_e) {
  if (!per_grp || !erow) return 0u;
  int64_t d = (int64_t)max_e - (int64_t)erow[g];
  if (d <= 0) return 0u;
  if (d > 62) return 62u;
  return (unsigned)d;
}

static inline void precompute_dsh(const int32_t *erow, uint32_t ng, int per_grp,
                                  int32_t max_e, uint8_t *dsh_tab,
                                  uint64_t *half_tab) {
  for (uint32_t g = 0; g < ng; g++) {
    uint8_t d = (uint8_t)grp_dsh(erow, g, per_grp, max_e);
    dsh_tab[g] = d;
    half_tab[g] = d ? (1ull << (d - 1u)) : 0ull;
  }
}

__attribute__((target("avx2"))) static inline int32_t hsum256_epi32(__m256i v) {
  __m128i lo = _mm256_castsi256_si128(v);
  __m128i hi = _mm256_extracti128_si256(v, 1);
  __m128i s = _mm_add_epi32(lo, hi);
  s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0x4E));
  s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0xB1));
  return _mm_cvtsi128_si32(s);
}

__attribute__((target("avx2"))) static inline __m256i
unpack_q4_u8(const uint8_t *qs) {
  __m128i raw = _mm_loadu_si128((const __m128i *)(const void *)qs);
  __m128i mask = _mm_set1_epi8(0x0F);
  __m128i lo = _mm_and_si128(raw, mask);
  __m128i hi = _mm_and_si128(_mm_srli_epi16(raw, 4), mask);
  return _mm256_set_m128i(hi, lo);
}

__attribute__((target("avx2"))) static inline int32_t
sum_i8_32_avx2(const int8_t *a) {
  __m128i lo = _mm_loadu_si128((const __m128i *)(const void *)a);
  __m128i hi = _mm_loadu_si128((const __m128i *)(const void *)(a + 16));
  __m256i v0 = _mm256_cvtepi8_epi16(lo);
  __m256i v1 = _mm256_cvtepi8_epi16(hi);
  __m256i ones = _mm256_set1_epi16(1);
  __m256i s = _mm256_add_epi32(_mm256_madd_epi16(v0, ones),
                               _mm256_madd_epi16(v1, ones));
  return hsum256_epi32(s);
}

/* AVX2 Q4G32 dot: w_u4 in [0..15], a in [-128..127] => max pair sum is
 * 2*15*128 = 3840 << 32767, so vpmaddubsw NEVER saturates int16. */
__attribute__((target("avx2"))) static inline int32_t
q4g32_dot_wu8_avx2(__m256i as8, __m256i wu8, int32_t a_sum) {
  __m256i p16 = _mm256_maddubs_epi16(wu8, as8);
  __m256i p32 = _mm256_madd_epi16(p16, _mm256_set1_epi16(1));
  return hsum256_epi32(p32) - 8 * a_sum;
}

__attribute__((target("avx2"))) static inline int32_t
q4g32_dot_avx2(__m256i as8, const uint8_t *qs, int32_t a_sum) {
  return q4g32_dot_wu8_avx2(as8, unpack_q4_u8(qs), a_sum);
}

__attribute__((target("avx2,avxvnni"))) static inline int32_t
q4g32_dot_wu8_vnni(__m256i as8, __m256i wu8, int32_t a_sum) {
  __m256i p32 = _mm256_dpbusd_epi32(_mm256_setzero_si256(), wu8, as8);
  return hsum256_epi32(p32) - 8 * a_sum;
}

__attribute__((target("avx2,avxvnni"))) static inline int32_t
q4g32_dot_vnni(__m256i as8, const uint8_t *qs, int32_t a_sum) {
  return q4g32_dot_wu8_vnni(as8, unpack_q4_u8(qs), a_sum);
}

/* AVX2 Q8G32 dot: widen i8->i16 and use vpmaddwd (exact i16*i16->i32, zero
 * saturation possible). */
__attribute__((target("avx2"))) static inline int32_t
q8g32_dot_w16_avx2(const int8_t *ag, __m256i wlo, __m256i whi) {
  __m256i alo = _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *)(const void *)ag));
  __m256i ahi = _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *)(const void *)(ag + 16)));
  __m256i p0 = _mm256_madd_epi16(alo, wlo);
  __m256i p1 = _mm256_madd_epi16(ahi, whi);
  return hsum256_epi32(_mm256_add_epi32(p0, p1));
}

__attribute__((target("avx2"))) static inline int32_t
q8g32_dot_avx2(__m256i a_lo16, __m256i a_hi16, const uint8_t *qs) {
  __m128i w0 = _mm_loadu_si128((const __m128i *)(const void *)qs);
  __m128i w1 = _mm_loadu_si128((const __m128i *)(const void *)(qs + 16));
  __m256i p0 = _mm256_madd_epi16(a_lo16, _mm256_cvtepi8_epi16(w0));
  __m256i p1 = _mm256_madd_epi16(a_hi16, _mm256_cvtepi8_epi16(w1));
  return hsum256_epi32(_mm256_add_epi32(p0, p1));
}

/* AVX-VNNI Q8G32 dot: a_u8 = a_s8 ^ 0x80 = a_s8 + 128; exact via precomputed
 * w_sum stored at bytes 34..35 of each 36-byte block. */
__attribute__((target("avx2,avxvnni"))) static inline int32_t
q8g32_dot_ws8_vnni(__m256i au8, __m256i ws8, int32_t w_sum_128) {
  __m256i p32 = _mm256_dpbusd_epi32(_mm256_setzero_si256(), au8, ws8);
  return hsum256_epi32(p32) - w_sum_128;
}

__attribute__((target("avx2,avxvnni"))) static inline int32_t
q8g32_dot_vnni(__m256i au8, const uint8_t *bg) {
  __m256i ws8 = _mm256_loadu_si256((const __m256i *)(const void *)bg);
  int32_t w_sum = (int32_t)rd_i16_le(bg + 34u);
  return q8g32_dot_ws8_vnni(au8, ws8, 128 * w_sum);
}

__attribute__((target("avx2"))) static void
q4g32_matmul_rq_avx2(const int8_t *a, const uint8_t *w, const int32_t *bias,
                     const int32_t *shift_tab, int32_t shift,
                     int32_t bias_shift, uint32_t M, uint32_t N, uint32_t K,
                     int8_t *out) {
  uint32_t ng = K / 32u;
  uint64_t rb = (uint64_t)ng * 18u;
  unsigned bsh = (unsigned)bias_shift;
  int32_t asums_tile[SBL_TILE_CAP];

  if (M == 0u || N == 0u || ng == 0u) return;
  if (ng > SBL_TILE_CAP) {
    sbl_k_q4g32_matmul_rq_scalar(a, w, bias, shift_tab, shift, bias_shift, M, N, K, out);
    return;
  }
  uint32_t mb_step = calc_mb_step(ng);

  for (uint32_t mb = 0u; mb < M; mb += mb_step) {
    uint32_t mb_len = (M - mb < mb_step) ? (M - mb) : mb_step;
    for (uint32_t mi = 0u; mi < mb_len; mi++) {
      const int8_t *ar = a + (uint64_t)(mb + mi) * K;
      int32_t *dst = &asums_tile[mi * ng];
      for (uint32_t g = 0u; g < ng; g++)
        dst[g] = sum_i8_32_avx2(ar + (uint64_t)g * 32u);
    }

    for (uint32_t n = 0u; n < N; n++) {
      const uint8_t *wr = w + (uint64_t)n * rb;
      int64_t b0 = bias ? scale_bias(bias[n], bsh) : 0;
      unsigned sh = (unsigned)(shift_tab ? shift_tab[n] : shift);
      uint32_t mi = 0u;
      for (; mi + 4u <= mb_len; mi += 4u) {
        const int8_t *ar0 = a + (uint64_t)(mb + mi + 0u) * K;
        const int8_t *ar1 = ar0 + K;
        const int8_t *ar2 = ar1 + K;
        const int8_t *ar3 = ar2 + K;
        const int32_t *as0 = &asums_tile[(mi + 0u) * ng];
        const int32_t *as1 = &asums_tile[(mi + 1u) * ng];
        const int32_t *as2 = &asums_tile[(mi + 2u) * ng];
        const int32_t *as3 = &asums_tile[(mi + 3u) * ng];
        int64_t acc0 = b0, acc1 = b0, acc2 = b0, acc3 = b0;
        for (uint32_t g = 0u; g < ng; g++) {
          const uint8_t *bg = wr + (uint64_t)g * 18u;
          __m256i wu8 = unpack_q4_u8(bg);
          int64_t sc = (int64_t)rd_i16_le(bg + 16u);
          uint32_t off = g * 32u;
          __m256i a0 = _mm256_loadu_si256((const __m256i *)(const void *)(ar0 + off));
          __m256i a1 = _mm256_loadu_si256((const __m256i *)(const void *)(ar1 + off));
          __m256i a2 = _mm256_loadu_si256((const __m256i *)(const void *)(ar2 + off));
          __m256i a3 = _mm256_loadu_si256((const __m256i *)(const void *)(ar3 + off));
          acc0 += (int64_t)q4g32_dot_wu8_avx2(a0, wu8, as0[g]) * sc;
          acc1 += (int64_t)q4g32_dot_wu8_avx2(a1, wu8, as1[g]) * sc;
          acc2 += (int64_t)q4g32_dot_wu8_avx2(a2, wu8, as2[g]) * sc;
          acc3 += (int64_t)q4g32_dot_wu8_avx2(a3, wu8, as3[g]) * sc;
        }
        out[(uint64_t)(mb + mi + 0u) * N + n] = sbl_sat8(sbl_rshift_round(acc0, sh));
        out[(uint64_t)(mb + mi + 1u) * N + n] = sbl_sat8(sbl_rshift_round(acc1, sh));
        out[(uint64_t)(mb + mi + 2u) * N + n] = sbl_sat8(sbl_rshift_round(acc2, sh));
        out[(uint64_t)(mb + mi + 3u) * N + n] = sbl_sat8(sbl_rshift_round(acc3, sh));
      }
      for (; mi < mb_len; mi++) {
        const int8_t *ar = a + (uint64_t)(mb + mi) * K;
        const int32_t *as = &asums_tile[mi * ng];
        int64_t acc = b0;
        for (uint32_t g = 0u; g < ng; g++) {
          const uint8_t *bg = wr + (uint64_t)g * 18u;
          __m256i a0 = _mm256_loadu_si256((const __m256i *)(const void *)(ar + (uint64_t)g * 32u));
          acc += (int64_t)q4g32_dot_avx2(a0, bg, as[g]) * (int64_t)rd_i16_le(bg + 16u);
        }
        out[(uint64_t)(mb + mi) * N + n] = sbl_sat8(sbl_rshift_round(acc, sh));
      }
    }
  }
}

__attribute__((target("avx2,avxvnni"))) static void
q4g32_matmul_rq_vnni(const int8_t *a, const uint8_t *w, const int32_t *bias,
                     const int32_t *shift_tab, int32_t shift,
                     int32_t bias_shift, uint32_t M, uint32_t N, uint32_t K,
                     int8_t *out) {
  uint32_t ng = K / 32u;
  uint64_t rb = (uint64_t)ng * 18u;
  unsigned bsh = (unsigned)bias_shift;
  int32_t asums_tile[SBL_TILE_CAP];

  if (M == 0u || N == 0u || ng == 0u) return;
  if (ng > SBL_TILE_CAP) {
    sbl_k_q4g32_matmul_rq_scalar(a, w, bias, shift_tab, shift, bias_shift, M, N, K, out);
    return;
  }
  uint32_t mb_step = calc_mb_step(ng);

  for (uint32_t mb = 0u; mb < M; mb += mb_step) {
    uint32_t mb_len = (M - mb < mb_step) ? (M - mb) : mb_step;
    for (uint32_t mi = 0u; mi < mb_len; mi++) {
      const int8_t *ar = a + (uint64_t)(mb + mi) * K;
      int32_t *dst = &asums_tile[mi * ng];
      for (uint32_t g = 0u; g < ng; g++)
        dst[g] = sum_i8_32_avx2(ar + (uint64_t)g * 32u);
    }

    for (uint32_t n = 0u; n < N; n++) {
      const uint8_t *wr = w + (uint64_t)n * rb;
      int64_t b0 = bias ? scale_bias(bias[n], bsh) : 0;
      unsigned sh = (unsigned)(shift_tab ? shift_tab[n] : shift);
      uint32_t mi = 0u;
      for (; mi + 4u <= mb_len; mi += 4u) {
        const int8_t *ar0 = a + (uint64_t)(mb + mi + 0u) * K;
        const int8_t *ar1 = ar0 + K;
        const int8_t *ar2 = ar1 + K;
        const int8_t *ar3 = ar2 + K;
        const int32_t *as0 = &asums_tile[(mi + 0u) * ng];
        const int32_t *as1 = &asums_tile[(mi + 1u) * ng];
        const int32_t *as2 = &asums_tile[(mi + 2u) * ng];
        const int32_t *as3 = &asums_tile[(mi + 3u) * ng];
        int64_t acc0 = b0, acc1 = b0, acc2 = b0, acc3 = b0;
        for (uint32_t g = 0u; g < ng; g++) {
          const uint8_t *bg = wr + (uint64_t)g * 18u;
          __m256i wu8 = unpack_q4_u8(bg);
          int64_t sc = (int64_t)rd_i16_le(bg + 16u);
          uint32_t off = g * 32u;
          __m256i a0 = _mm256_loadu_si256((const __m256i *)(const void *)(ar0 + off));
          __m256i a1 = _mm256_loadu_si256((const __m256i *)(const void *)(ar1 + off));
          __m256i a2 = _mm256_loadu_si256((const __m256i *)(const void *)(ar2 + off));
          __m256i a3 = _mm256_loadu_si256((const __m256i *)(const void *)(ar3 + off));
          acc0 += (int64_t)q4g32_dot_wu8_vnni(a0, wu8, as0[g]) * sc;
          acc1 += (int64_t)q4g32_dot_wu8_vnni(a1, wu8, as1[g]) * sc;
          acc2 += (int64_t)q4g32_dot_wu8_vnni(a2, wu8, as2[g]) * sc;
          acc3 += (int64_t)q4g32_dot_wu8_vnni(a3, wu8, as3[g]) * sc;
        }
        out[(uint64_t)(mb + mi + 0u) * N + n] = sbl_sat8(sbl_rshift_round(acc0, sh));
        out[(uint64_t)(mb + mi + 1u) * N + n] = sbl_sat8(sbl_rshift_round(acc1, sh));
        out[(uint64_t)(mb + mi + 2u) * N + n] = sbl_sat8(sbl_rshift_round(acc2, sh));
        out[(uint64_t)(mb + mi + 3u) * N + n] = sbl_sat8(sbl_rshift_round(acc3, sh));
      }
      for (; mi < mb_len; mi++) {
        const int8_t *ar = a + (uint64_t)(mb + mi) * K;
        const int32_t *as = &asums_tile[mi * ng];
        int64_t acc = b0;
        for (uint32_t g = 0u; g < ng; g++) {
          const uint8_t *bg = wr + (uint64_t)g * 18u;
          __m256i a0 = _mm256_loadu_si256((const __m256i *)(const void *)(ar + (uint64_t)g * 32u));
          acc += (int64_t)q4g32_dot_vnni(a0, bg, as[g]) * (int64_t)rd_i16_le(bg + 16u);
        }
        out[(uint64_t)(mb + mi) * N + n] = sbl_sat8(sbl_rshift_round(acc, sh));
      }
    }
  }
}

__attribute__((target("avx2"))) static void
q8g32_matmul_rq_avx2(const int8_t *a, const uint8_t *w, const int32_t *bias,
                     const int32_t *shift_tab, int32_t shift,
                     int32_t bias_shift, uint32_t M, uint32_t N, uint32_t K,
                     int8_t *out) {
  uint32_t ng = K / 32u;
  uint64_t rb = (uint64_t)ng * 36u;
  unsigned bsh = (unsigned)bias_shift;

  if (M == 0u || N == 0u || ng == 0u) return;
  uint32_t mb_step = calc_mb_step(ng);

  for (uint32_t mb = 0u; mb < M; mb += mb_step) {
    uint32_t mb_len = (M - mb < mb_step) ? (M - mb) : mb_step;
    for (uint32_t n = 0u; n < N; n++) {
      const uint8_t *wr = w + (uint64_t)n * rb;
      int64_t b0 = bias ? scale_bias(bias[n], bsh) : 0;
      unsigned sh = (unsigned)(shift_tab ? shift_tab[n] : shift);
      uint32_t mi = 0u;
      for (; mi + 4u <= mb_len; mi += 4u) {
        const int8_t *ar0 = a + (uint64_t)(mb + mi + 0u) * K;
        const int8_t *ar1 = ar0 + K;
        const int8_t *ar2 = ar1 + K;
        const int8_t *ar3 = ar2 + K;
        int64_t acc0 = b0, acc1 = b0, acc2 = b0, acc3 = b0;
        for (uint32_t g = 0u; g < ng; g++) {
          const uint8_t *bg = wr + (uint64_t)g * 36u;
          __m256i wlo = _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *)(const void *)bg));
          __m256i whi = _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *)(const void *)(bg + 16)));
          int64_t sc = (int64_t)rd_i16_le(bg + 32u);
          uint32_t off = g * 32u;
          acc0 += (int64_t)q8g32_dot_w16_avx2(ar0 + off, wlo, whi) * sc;
          acc1 += (int64_t)q8g32_dot_w16_avx2(ar1 + off, wlo, whi) * sc;
          acc2 += (int64_t)q8g32_dot_w16_avx2(ar2 + off, wlo, whi) * sc;
          acc3 += (int64_t)q8g32_dot_w16_avx2(ar3 + off, wlo, whi) * sc;
        }
        out[(uint64_t)(mb + mi + 0u) * N + n] = sbl_sat8(sbl_rshift_round(acc0, sh));
        out[(uint64_t)(mb + mi + 1u) * N + n] = sbl_sat8(sbl_rshift_round(acc1, sh));
        out[(uint64_t)(mb + mi + 2u) * N + n] = sbl_sat8(sbl_rshift_round(acc2, sh));
        out[(uint64_t)(mb + mi + 3u) * N + n] = sbl_sat8(sbl_rshift_round(acc3, sh));
      }
      for (; mi < mb_len; mi++) {
        const int8_t *ar = a + (uint64_t)(mb + mi) * K;
        int64_t acc = b0;
        for (uint32_t g = 0u; g < ng; g++) {
          const int8_t *ag = ar + (uint64_t)g * 32u;
          const uint8_t *bg = wr + (uint64_t)g * 36u;
          __m256i alo = _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *)(const void *)ag));
          __m256i ahi = _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *)(const void *)(ag + 16)));
          acc += (int64_t)q8g32_dot_avx2(alo, ahi, bg) * (int64_t)rd_i16_le(bg + 32u);
        }
        out[(uint64_t)(mb + mi) * N + n] = sbl_sat8(sbl_rshift_round(acc, sh));
      }
    }
  }
}

__attribute__((target("avx2,avxvnni"))) static void
q8g32_matmul_rq_vnni(const int8_t *a, const uint8_t *w, const int32_t *bias,
                     const int32_t *shift_tab, int32_t shift,
                     int32_t bias_shift, uint32_t M, uint32_t N, uint32_t K,
                     int8_t *out) {
  uint32_t ng = K / 32u;
  uint64_t rb = (uint64_t)ng * 36u;
  unsigned bsh = (unsigned)bias_shift;
  __m256i sign_flip = _mm256_set1_epi8((char)0x80);

  if (M == 0u || N == 0u || ng == 0u) return;
  uint32_t mb_step = calc_mb_step(ng);

  for (uint32_t mb = 0u; mb < M; mb += mb_step) {
    uint32_t mb_len = (M - mb < mb_step) ? (M - mb) : mb_step;
    for (uint32_t n = 0u; n < N; n++) {
      const uint8_t *wr = w + (uint64_t)n * rb;
      int64_t b0 = bias ? scale_bias(bias[n], bsh) : 0;
      unsigned sh = (unsigned)(shift_tab ? shift_tab[n] : shift);
      uint32_t mi = 0u;
      for (; mi + 4u <= mb_len; mi += 4u) {
        const int8_t *ar0 = a + (uint64_t)(mb + mi + 0u) * K;
        const int8_t *ar1 = ar0 + K;
        const int8_t *ar2 = ar1 + K;
        const int8_t *ar3 = ar2 + K;
        int64_t acc0 = b0, acc1 = b0, acc2 = b0, acc3 = b0;
        for (uint32_t g = 0u; g < ng; g++) {
          const uint8_t *bg = wr + (uint64_t)g * 36u;
          __m256i ws8 = _mm256_loadu_si256((const __m256i *)(const void *)bg);
          int64_t sc = (int64_t)rd_i16_le(bg + 32u);
          int32_t wsum128 = 128 * (int32_t)rd_i16_le(bg + 34u);
          uint32_t off = g * 32u;
          __m256i a0 = _mm256_xor_si256(_mm256_loadu_si256((const __m256i *)(const void *)(ar0 + off)), sign_flip);
          __m256i a1 = _mm256_xor_si256(_mm256_loadu_si256((const __m256i *)(const void *)(ar1 + off)), sign_flip);
          __m256i a2 = _mm256_xor_si256(_mm256_loadu_si256((const __m256i *)(const void *)(ar2 + off)), sign_flip);
          __m256i a3 = _mm256_xor_si256(_mm256_loadu_si256((const __m256i *)(const void *)(ar3 + off)), sign_flip);
          acc0 += (int64_t)q8g32_dot_ws8_vnni(a0, ws8, wsum128) * sc;
          acc1 += (int64_t)q8g32_dot_ws8_vnni(a1, ws8, wsum128) * sc;
          acc2 += (int64_t)q8g32_dot_ws8_vnni(a2, ws8, wsum128) * sc;
          acc3 += (int64_t)q8g32_dot_ws8_vnni(a3, ws8, wsum128) * sc;
        }
        out[(uint64_t)(mb + mi + 0u) * N + n] = sbl_sat8(sbl_rshift_round(acc0, sh));
        out[(uint64_t)(mb + mi + 1u) * N + n] = sbl_sat8(sbl_rshift_round(acc1, sh));
        out[(uint64_t)(mb + mi + 2u) * N + n] = sbl_sat8(sbl_rshift_round(acc2, sh));
        out[(uint64_t)(mb + mi + 3u) * N + n] = sbl_sat8(sbl_rshift_round(acc3, sh));
      }
      for (; mi < mb_len; mi++) {
        const int8_t *ar = a + (uint64_t)(mb + mi) * K;
        int64_t acc = b0;
        for (uint32_t g = 0u; g < ng; g++) {
          __m256i au8 = _mm256_xor_si256(
              _mm256_loadu_si256((const __m256i *)(const void *)(ar + (uint64_t)g * 32u)),
              sign_flip);
          const uint8_t *bg = wr + (uint64_t)g * 36u;
          acc += (int64_t)q8g32_dot_vnni(au8, bg) * (int64_t)rd_i16_le(bg + 32u);
        }
        out[(uint64_t)(mb + mi) * N + n] = sbl_sat8(sbl_rshift_round(acc, sh));
      }
    }
  }
}

__attribute__((target("avx2,avxvnni"))) static void
q4g32_lmhead_vnni(const int8_t *a_last, const uint8_t *w, const int32_t *bias,
                  const int32_t *shift_tab, const uint32_t *row_ids,
                  int32_t shift, int32_t bias_shift, uint32_t n_rows,
                  uint32_t K, int32_t *out) {
  uint32_t ng = K / 32u;
  uint64_t rb = (uint64_t)ng * 18u;
  unsigned bsh = (unsigned)bias_shift;
  int32_t a_sums[2048];
  for (uint32_t g = 0; g < ng; g++)
    a_sums[g] = sum_i8_32_avx2(a_last + (uint64_t)g * 32u);

  for (uint32_t i = 0; i < n_rows; i++) {
    uint32_t r = row_ids ? row_ids[i] : i;
    const uint8_t *wr = w + (uint64_t)r * rb;
    int64_t acc = bias ? scale_bias(bias[r], bsh) : 0;
    for (uint32_t g = 0; g < ng; g++) {
      __m256i as8 = _mm256_loadu_si256(
          (const __m256i *)(const void *)(a_last + (uint64_t)g * 32u));
      const uint8_t *bg = wr + (uint64_t)g * 18u;
      acc += (int64_t)q4g32_dot_vnni(as8, bg, a_sums[g]) *
             (int64_t)rd_i16_le(bg + 16u);
    }
    out[i] = sbl_sat32(sbl_rshift_round(acc, (unsigned)(shift_tab ? shift_tab[r] : shift)));
  }
}

__attribute__((target("avx2"))) static void
q4g32_lmhead_avx2(const int8_t *a_last, const uint8_t *w, const int32_t *bias,
                  const int32_t *shift_tab, const uint32_t *row_ids,
                  int32_t shift, int32_t bias_shift, uint32_t n_rows,
                  uint32_t K, int32_t *out) {
  uint32_t ng = K / 32u;
  uint64_t rb = (uint64_t)ng * 18u;
  unsigned bsh = (unsigned)bias_shift;
  int32_t a_sums[2048];
  for (uint32_t g = 0; g < ng; g++)
    a_sums[g] = sum_i8_32_avx2(a_last + (uint64_t)g * 32u);

  for (uint32_t i = 0; i < n_rows; i++) {
    uint32_t r = row_ids ? row_ids[i] : i;
    const uint8_t *wr = w + (uint64_t)r * rb;
    int64_t acc = bias ? scale_bias(bias[r], bsh) : 0;
    for (uint32_t g = 0; g < ng; g++) {
      __m256i as8 = _mm256_loadu_si256(
          (const __m256i *)(const void *)(a_last + (uint64_t)g * 32u));
      const uint8_t *bg = wr + (uint64_t)g * 18u;
      acc += (int64_t)q4g32_dot_avx2(as8, bg, a_sums[g]) *
             (int64_t)rd_i16_le(bg + 16u);
    }
    out[i] = sbl_sat32(sbl_rshift_round(acc, (unsigned)(shift_tab ? shift_tab[r] : shift)));
  }
}

__attribute__((target("avx2,avxvnni"))) static void
q8g32_lmhead_vnni(const int8_t *a_last, const uint8_t *w, const int32_t *bias,
                  const int32_t *shift_tab, const uint32_t *row_ids,
                  int32_t shift, int32_t bias_shift, uint32_t n_rows,
                  uint32_t K, int32_t *out) {
  uint32_t ng = K / 32u;
  uint64_t rb = (uint64_t)ng * 36u;
  unsigned bsh = (unsigned)bias_shift;
  __m256i sign_flip = _mm256_set1_epi8((char)0x80);

  for (uint32_t i = 0; i < n_rows; i++) {
    uint32_t r = row_ids ? row_ids[i] : i;
    const uint8_t *wr = w + (uint64_t)r * rb;
    int64_t acc = bias ? scale_bias(bias[r], bsh) : 0;
    for (uint32_t g = 0; g < ng; g++) {
      __m256i au8 = _mm256_xor_si256(
          _mm256_loadu_si256(
              (const __m256i *)(const void *)(a_last + (uint64_t)g * 32u)),
          sign_flip);
      const uint8_t *bg = wr + (uint64_t)g * 36u;
      acc += (int64_t)q8g32_dot_vnni(au8, bg) * (int64_t)rd_i16_le(bg + 32u);
    }
    out[i] = sbl_sat32(sbl_rshift_round(acc, (unsigned)(shift_tab ? shift_tab[r] : shift)));
  }
}

__attribute__((target("avx2"))) static void
q8g32_lmhead_avx2(const int8_t *a_last, const uint8_t *w, const int32_t *bias,
                  const int32_t *shift_tab, const uint32_t *row_ids,
                  int32_t shift, int32_t bias_shift, uint32_t n_rows,
                  uint32_t K, int32_t *out) {
  uint32_t ng = K / 32u;
  uint64_t rb = (uint64_t)ng * 36u;
  unsigned bsh = (unsigned)bias_shift;

  for (uint32_t i = 0; i < n_rows; i++) {
    uint32_t r = row_ids ? row_ids[i] : i;
    const uint8_t *wr = w + (uint64_t)r * rb;
    int64_t acc = bias ? scale_bias(bias[r], bsh) : 0;
    for (uint32_t g = 0; g < ng; g++) {
      const int8_t *ag = a_last + (uint64_t)g * 32u;
      __m256i alo = _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *)(const void *)ag));
      __m256i ahi = _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *)(const void *)(ag + 16)));
      const uint8_t *bg = wr + (uint64_t)g * 36u;
      acc += (int64_t)q8g32_dot_avx2(alo, ahi, bg) * (int64_t)rd_i16_le(bg + 32u);
    }
    out[i] = sbl_sat32(sbl_rshift_round(acc, (unsigned)(shift_tab ? shift_tab[r] : shift)));
  }
}

int sbl_simd_caps_available(uint64_t cpu_caps) {
  return (cpu_caps & ~(SBL_CPU_AVX2 | SBL_CPU_AVX_VNNI)) == 0ull;
}

__attribute__((target("avx2"))) static void
q4g32_matmul_dyn_avx2(const int8_t *a, const uint8_t *w, const int32_t *bias,
                      const int32_t *shift_tab, const int32_t *a_exp,
                      int a_exp_per_grp, int32_t shift, uint32_t M, uint32_t N,
                      uint32_t K, uint8_t out_dt, void *out) {
  uint32_t ng = K / 32u;
  uint64_t rb = (uint64_t)ng * 18u;
  int32_t asums_tile[SBL_TILE_CAP];
  int32_t ae_tile[SBL_TILE_MB];
  uint8_t dsh_tile[SBL_TILE_CAP];
  int per_grp = (a_exp_per_grp && a_exp) ? 1 : 0;

  if (M == 0u || N == 0u || ng == 0u) return;
  if (ng > SBL_TILE_CAP) {
    sbl_k_q4g32_matmul_dyn_scalar(a, w, bias, shift_tab, a_exp, a_exp_per_grp,
                                  shift, M, N, K, out_dt, out);
    return;
  }
  uint32_t mb_step = calc_mb_step(ng);

  for (uint32_t mb = 0u; mb < M; mb += mb_step) {
    uint32_t mb_len = (M - mb < mb_step) ? (M - mb) : mb_step;
    for (uint32_t mi = 0u; mi < mb_len; mi++) {
      const int8_t *ar = a + (uint64_t)(mb + mi) * K;
      const int32_t *erow =
          a_exp ? (a_exp + (uint64_t)(mb + mi) * (a_exp_per_grp ? ng : 1u)) : 0;
      int32_t ae = row_max_exp(erow, ng, a_exp_per_grp);
      int32_t *as_dst = &asums_tile[mi * ng];
      uint8_t *dsh_dst = &dsh_tile[mi * ng];
      ae_tile[mi] = ae;
      for (uint32_t g = 0u; g < ng; g++) {
        as_dst[g] = sum_i8_32_avx2(ar + (uint64_t)g * 32u);
        dsh_dst[g] = per_grp ? (uint8_t)grp_dsh(erow, g, 1, ae) : 0u;
      }
    }

    for (uint32_t n = 0u; n < N; n++) {
      const uint8_t *wr = w + (uint64_t)n * rb;
      int32_t sh = shift_tab ? shift_tab[n] : shift;
      uint32_t mi = 0u;
      for (; mi + 4u <= mb_len; mi += 4u) {
        const int8_t *ar0 = a + (uint64_t)(mb + mi + 0u) * K;
        const int8_t *ar1 = ar0 + K;
        const int8_t *ar2 = ar1 + K;
        const int8_t *ar3 = ar2 + K;
        const int32_t *as0 = &asums_tile[(mi + 0u) * ng];
        const int32_t *as1 = &asums_tile[(mi + 1u) * ng];
        const int32_t *as2 = &asums_tile[(mi + 2u) * ng];
        const int32_t *as3 = &asums_tile[(mi + 3u) * ng];
        const uint8_t *d0 = &dsh_tile[(mi + 0u) * ng];
        const uint8_t *d1 = &dsh_tile[(mi + 1u) * ng];
        const uint8_t *d2 = &dsh_tile[(mi + 2u) * ng];
        const uint8_t *d3 = &dsh_tile[(mi + 3u) * ng];
        int64_t acc0 = 0, acc1 = 0, acc2 = 0, acc3 = 0;
        for (uint32_t g = 0u; g < ng; g++) {
          const uint8_t *bg = wr + (uint64_t)g * 18u;
          __m256i wu8 = unpack_q4_u8(bg);
          int32_t sc = (int32_t)rd_i16_le(bg + 16u);
          uint32_t off = g * 32u;
          __m256i a0 = _mm256_loadu_si256((const __m256i *)(const void *)(ar0 + off));
          __m256i a1 = _mm256_loadu_si256((const __m256i *)(const void *)(ar1 + off));
          __m256i a2 = _mm256_loadu_si256((const __m256i *)(const void *)(ar2 + off));
          __m256i a3 = _mm256_loadu_si256((const __m256i *)(const void *)(ar3 + off));
          acc0 += grp_term_dsh(q4g32_dot_wu8_avx2(a0, wu8, as0[g]), sc, d0[g]);
          acc1 += grp_term_dsh(q4g32_dot_wu8_avx2(a1, wu8, as1[g]), sc, d1[g]);
          acc2 += grp_term_dsh(q4g32_dot_wu8_avx2(a2, wu8, as2[g]), sc, d2[g]);
          acc3 += grp_term_dsh(q4g32_dot_wu8_avx2(a3, wu8, as3[g]), sc, d3[g]);
        }
        store_dyn_out(acc0, bias, n, sh, ae_tile[mi + 0u], out_dt,
                      row_ptr_dt(out, (uint64_t)(mb + mi + 0u) * N, out_dt));
        store_dyn_out(acc1, bias, n, sh, ae_tile[mi + 1u], out_dt,
                      row_ptr_dt(out, (uint64_t)(mb + mi + 1u) * N, out_dt));
        store_dyn_out(acc2, bias, n, sh, ae_tile[mi + 2u], out_dt,
                      row_ptr_dt(out, (uint64_t)(mb + mi + 2u) * N, out_dt));
        store_dyn_out(acc3, bias, n, sh, ae_tile[mi + 3u], out_dt,
                      row_ptr_dt(out, (uint64_t)(mb + mi + 3u) * N, out_dt));
      }
      for (; mi < mb_len; mi++) {
        const int8_t *ar = a + (uint64_t)(mb + mi) * K;
        const int32_t *as = &asums_tile[mi * ng];
        const uint8_t *d0 = &dsh_tile[mi * ng];
        int64_t acc = 0;
        for (uint32_t g = 0u; g < ng; g++) {
          const uint8_t *bg = wr + (uint64_t)g * 18u;
          __m256i a0 = _mm256_loadu_si256((const __m256i *)(const void *)(ar + (uint64_t)g * 32u));
          acc += grp_term_dsh(q4g32_dot_avx2(a0, bg, as[g]), (int32_t)rd_i16_le(bg + 16u), d0[g]);
        }
        store_dyn_out(acc, bias, n, sh, ae_tile[mi], out_dt,
                      row_ptr_dt(out, (uint64_t)(mb + mi) * N, out_dt));
      }
    }
  }
}

__attribute__((target("avx2,avxvnni"))) static void
q4g32_matmul_dyn_vnni(const int8_t *a, const uint8_t *w, const int32_t *bias,
                      const int32_t *shift_tab, const int32_t *a_exp,
                      int a_exp_per_grp, int32_t shift, uint32_t M, uint32_t N,
                      uint32_t K, uint8_t out_dt, void *out) {
  uint32_t ng = K / 32u;
  uint64_t rb = (uint64_t)ng * 18u;
  int32_t asums_tile[SBL_TILE_CAP];
  int32_t ae_tile[SBL_TILE_MB];
  uint8_t dsh_tile[SBL_TILE_CAP];
  int per_grp = (a_exp_per_grp && a_exp) ? 1 : 0;

  if (M == 0u || N == 0u || ng == 0u) return;
  if (ng > SBL_TILE_CAP) {
    sbl_k_q4g32_matmul_dyn_scalar(a, w, bias, shift_tab, a_exp, a_exp_per_grp,
                                  shift, M, N, K, out_dt, out);
    return;
  }
  uint32_t mb_step = calc_mb_step(ng);

  for (uint32_t mb = 0u; mb < M; mb += mb_step) {
    uint32_t mb_len = (M - mb < mb_step) ? (M - mb) : mb_step;
    for (uint32_t mi = 0u; mi < mb_len; mi++) {
      const int8_t *ar = a + (uint64_t)(mb + mi) * K;
      const int32_t *erow =
          a_exp ? (a_exp + (uint64_t)(mb + mi) * (a_exp_per_grp ? ng : 1u)) : 0;
      int32_t ae = row_max_exp(erow, ng, a_exp_per_grp);
      int32_t *as_dst = &asums_tile[mi * ng];
      uint8_t *dsh_dst = &dsh_tile[mi * ng];
      ae_tile[mi] = ae;
      for (uint32_t g = 0u; g < ng; g++) {
        as_dst[g] = sum_i8_32_avx2(ar + (uint64_t)g * 32u);
        dsh_dst[g] = per_grp ? (uint8_t)grp_dsh(erow, g, 1, ae) : 0u;
      }
    }

    for (uint32_t n = 0u; n < N; n++) {
      const uint8_t *wr = w + (uint64_t)n * rb;
      int32_t sh = shift_tab ? shift_tab[n] : shift;
      uint32_t mi = 0u;
      for (; mi + 4u <= mb_len; mi += 4u) {
        const int8_t *ar0 = a + (uint64_t)(mb + mi + 0u) * K;
        const int8_t *ar1 = ar0 + K;
        const int8_t *ar2 = ar1 + K;
        const int8_t *ar3 = ar2 + K;
        const int32_t *as0 = &asums_tile[(mi + 0u) * ng];
        const int32_t *as1 = &asums_tile[(mi + 1u) * ng];
        const int32_t *as2 = &asums_tile[(mi + 2u) * ng];
        const int32_t *as3 = &asums_tile[(mi + 3u) * ng];
        const uint8_t *d0 = &dsh_tile[(mi + 0u) * ng];
        const uint8_t *d1 = &dsh_tile[(mi + 1u) * ng];
        const uint8_t *d2 = &dsh_tile[(mi + 2u) * ng];
        const uint8_t *d3 = &dsh_tile[(mi + 3u) * ng];
        int64_t acc0 = 0, acc1 = 0, acc2 = 0, acc3 = 0;
        for (uint32_t g = 0u; g < ng; g++) {
          const uint8_t *bg = wr + (uint64_t)g * 18u;
          __m256i wu8 = unpack_q4_u8(bg);
          int32_t sc = (int32_t)rd_i16_le(bg + 16u);
          uint32_t off = g * 32u;
          __m256i a0 = _mm256_loadu_si256((const __m256i *)(const void *)(ar0 + off));
          __m256i a1 = _mm256_loadu_si256((const __m256i *)(const void *)(ar1 + off));
          __m256i a2 = _mm256_loadu_si256((const __m256i *)(const void *)(ar2 + off));
          __m256i a3 = _mm256_loadu_si256((const __m256i *)(const void *)(ar3 + off));
          acc0 += grp_term_dsh(q4g32_dot_wu8_vnni(a0, wu8, as0[g]), sc, d0[g]);
          acc1 += grp_term_dsh(q4g32_dot_wu8_vnni(a1, wu8, as1[g]), sc, d1[g]);
          acc2 += grp_term_dsh(q4g32_dot_wu8_vnni(a2, wu8, as2[g]), sc, d2[g]);
          acc3 += grp_term_dsh(q4g32_dot_wu8_vnni(a3, wu8, as3[g]), sc, d3[g]);
        }
        store_dyn_out(acc0, bias, n, sh, ae_tile[mi + 0u], out_dt,
                      row_ptr_dt(out, (uint64_t)(mb + mi + 0u) * N, out_dt));
        store_dyn_out(acc1, bias, n, sh, ae_tile[mi + 1u], out_dt,
                      row_ptr_dt(out, (uint64_t)(mb + mi + 1u) * N, out_dt));
        store_dyn_out(acc2, bias, n, sh, ae_tile[mi + 2u], out_dt,
                      row_ptr_dt(out, (uint64_t)(mb + mi + 2u) * N, out_dt));
        store_dyn_out(acc3, bias, n, sh, ae_tile[mi + 3u], out_dt,
                      row_ptr_dt(out, (uint64_t)(mb + mi + 3u) * N, out_dt));
      }
      for (; mi < mb_len; mi++) {
        const int8_t *ar = a + (uint64_t)(mb + mi) * K;
        const int32_t *as = &asums_tile[mi * ng];
        const uint8_t *d0 = &dsh_tile[mi * ng];
        int64_t acc = 0;
        for (uint32_t g = 0u; g < ng; g++) {
          const uint8_t *bg = wr + (uint64_t)g * 18u;
          __m256i a0 = _mm256_loadu_si256((const __m256i *)(const void *)(ar + (uint64_t)g * 32u));
          acc += grp_term_dsh(q4g32_dot_vnni(a0, bg, as[g]), (int32_t)rd_i16_le(bg + 16u), d0[g]);
        }
        store_dyn_out(acc, bias, n, sh, ae_tile[mi], out_dt,
                      row_ptr_dt(out, (uint64_t)(mb + mi) * N, out_dt));
      }
    }
  }
}

__attribute__((target("avx2"))) static void
q8g32_matmul_dyn_avx2(const int8_t *a, const uint8_t *w, const int32_t *bias,
                      const int32_t *shift_tab, const int32_t *a_exp,
                      int a_exp_per_grp, int32_t shift, uint32_t M, uint32_t N,
                      uint32_t K, uint8_t out_dt, void *out) {
  uint32_t ng = K / 32u;
  uint64_t rb = (uint64_t)ng * 36u;
  int32_t ae_tile[SBL_TILE_MB];
  uint8_t dsh_tile[SBL_TILE_CAP];
  int per_grp = (a_exp_per_grp && a_exp) ? 1 : 0;

  if (M == 0u || N == 0u || ng == 0u) return;
  if (ng > SBL_TILE_CAP) {
    sbl_k_q8g32_matmul_dyn_scalar(a, w, bias, shift_tab, a_exp, a_exp_per_grp,
                                  shift, M, N, K, out_dt, out);
    return;
  }
  uint32_t mb_step = calc_mb_step(ng);

  for (uint32_t mb = 0u; mb < M; mb += mb_step) {
    uint32_t mb_len = (M - mb < mb_step) ? (M - mb) : mb_step;
    for (uint32_t mi = 0u; mi < mb_len; mi++) {
      const int32_t *erow =
          a_exp ? (a_exp + (uint64_t)(mb + mi) * (a_exp_per_grp ? ng : 1u)) : 0;
      int32_t ae = row_max_exp(erow, ng, a_exp_per_grp);
      uint8_t *dsh_dst = &dsh_tile[mi * ng];
      ae_tile[mi] = ae;
      for (uint32_t g = 0u; g < ng; g++)
        dsh_dst[g] = per_grp ? (uint8_t)grp_dsh(erow, g, 1, ae) : 0u;
    }

    for (uint32_t n = 0u; n < N; n++) {
      const uint8_t *wr = w + (uint64_t)n * rb;
      int32_t sh = shift_tab ? shift_tab[n] : shift;
      uint32_t mi = 0u;
      for (; mi + 4u <= mb_len; mi += 4u) {
        const int8_t *ar0 = a + (uint64_t)(mb + mi + 0u) * K;
        const int8_t *ar1 = ar0 + K;
        const int8_t *ar2 = ar1 + K;
        const int8_t *ar3 = ar2 + K;
        const uint8_t *d0 = &dsh_tile[(mi + 0u) * ng];
        const uint8_t *d1 = &dsh_tile[(mi + 1u) * ng];
        const uint8_t *d2 = &dsh_tile[(mi + 2u) * ng];
        const uint8_t *d3 = &dsh_tile[(mi + 3u) * ng];
        int64_t acc0 = 0, acc1 = 0, acc2 = 0, acc3 = 0;
        for (uint32_t g = 0u; g < ng; g++) {
          const uint8_t *bg = wr + (uint64_t)g * 36u;
          __m256i wlo = _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *)(const void *)bg));
          __m256i whi = _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *)(const void *)(bg + 16)));
          int32_t sc = (int32_t)rd_i16_le(bg + 32u);
          uint32_t off = g * 32u;
          acc0 += grp_term_dsh(q8g32_dot_w16_avx2(ar0 + off, wlo, whi), sc, d0[g]);
          acc1 += grp_term_dsh(q8g32_dot_w16_avx2(ar1 + off, wlo, whi), sc, d1[g]);
          acc2 += grp_term_dsh(q8g32_dot_w16_avx2(ar2 + off, wlo, whi), sc, d2[g]);
          acc3 += grp_term_dsh(q8g32_dot_w16_avx2(ar3 + off, wlo, whi), sc, d3[g]);
        }
        store_dyn_out(acc0, bias, n, sh, ae_tile[mi + 0u], out_dt,
                      row_ptr_dt(out, (uint64_t)(mb + mi + 0u) * N, out_dt));
        store_dyn_out(acc1, bias, n, sh, ae_tile[mi + 1u], out_dt,
                      row_ptr_dt(out, (uint64_t)(mb + mi + 1u) * N, out_dt));
        store_dyn_out(acc2, bias, n, sh, ae_tile[mi + 2u], out_dt,
                      row_ptr_dt(out, (uint64_t)(mb + mi + 2u) * N, out_dt));
        store_dyn_out(acc3, bias, n, sh, ae_tile[mi + 3u], out_dt,
                      row_ptr_dt(out, (uint64_t)(mb + mi + 3u) * N, out_dt));
      }
      for (; mi < mb_len; mi++) {
        const int8_t *ar = a + (uint64_t)(mb + mi) * K;
        const uint8_t *d0 = &dsh_tile[mi * ng];
        int64_t acc = 0;
        for (uint32_t g = 0u; g < ng; g++) {
          const int8_t *ag = ar + (uint64_t)g * 32u;
          const uint8_t *bg = wr + (uint64_t)g * 36u;
          __m256i alo = _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *)(const void *)ag));
          __m256i ahi = _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *)(const void *)(ag + 16)));
          acc += grp_term_dsh(q8g32_dot_avx2(alo, ahi, bg), (int32_t)rd_i16_le(bg + 32u), d0[g]);
        }
        store_dyn_out(acc, bias, n, sh, ae_tile[mi], out_dt,
                      row_ptr_dt(out, (uint64_t)(mb + mi) * N, out_dt));
      }
    }
  }
}

__attribute__((target("avx2,avxvnni"))) static void
q8g32_matmul_dyn_vnni(const int8_t *a, const uint8_t *w, const int32_t *bias,
                      const int32_t *shift_tab, const int32_t *a_exp,
                      int a_exp_per_grp, int32_t shift, uint32_t M, uint32_t N,
                      uint32_t K, uint8_t out_dt, void *out) {
  uint32_t ng = K / 32u;
  uint64_t rb = (uint64_t)ng * 36u;
  __m256i sign_flip = _mm256_set1_epi8((char)0x80);
  int32_t ae_tile[SBL_TILE_MB];
  uint8_t dsh_tile[SBL_TILE_CAP];
  int per_grp = (a_exp_per_grp && a_exp) ? 1 : 0;

  if (M == 0u || N == 0u || ng == 0u) return;
  if (ng > SBL_TILE_CAP) {
    sbl_k_q8g32_matmul_dyn_scalar(a, w, bias, shift_tab, a_exp, a_exp_per_grp,
                                  shift, M, N, K, out_dt, out);
    return;
  }
  uint32_t mb_step = calc_mb_step(ng);

  for (uint32_t mb = 0u; mb < M; mb += mb_step) {
    uint32_t mb_len = (M - mb < mb_step) ? (M - mb) : mb_step;
    for (uint32_t mi = 0u; mi < mb_len; mi++) {
      const int32_t *erow =
          a_exp ? (a_exp + (uint64_t)(mb + mi) * (a_exp_per_grp ? ng : 1u)) : 0;
      int32_t ae = row_max_exp(erow, ng, a_exp_per_grp);
      uint8_t *dsh_dst = &dsh_tile[mi * ng];
      ae_tile[mi] = ae;
      for (uint32_t g = 0u; g < ng; g++)
        dsh_dst[g] = per_grp ? (uint8_t)grp_dsh(erow, g, 1, ae) : 0u;
    }

    for (uint32_t n = 0u; n < N; n++) {
      const uint8_t *wr = w + (uint64_t)n * rb;
      int32_t sh = shift_tab ? shift_tab[n] : shift;
      uint32_t mi = 0u;
      for (; mi + 4u <= mb_len; mi += 4u) {
        const int8_t *ar0 = a + (uint64_t)(mb + mi + 0u) * K;
        const int8_t *ar1 = ar0 + K;
        const int8_t *ar2 = ar1 + K;
        const int8_t *ar3 = ar2 + K;
        const uint8_t *d0 = &dsh_tile[(mi + 0u) * ng];
        const uint8_t *d1 = &dsh_tile[(mi + 1u) * ng];
        const uint8_t *d2 = &dsh_tile[(mi + 2u) * ng];
        const uint8_t *d3 = &dsh_tile[(mi + 3u) * ng];
        int64_t acc0 = 0, acc1 = 0, acc2 = 0, acc3 = 0;
        for (uint32_t g = 0u; g < ng; g++) {
          const uint8_t *bg = wr + (uint64_t)g * 36u;
          __m256i ws8 = _mm256_loadu_si256((const __m256i *)(const void *)bg);
          int32_t sc = (int32_t)rd_i16_le(bg + 32u);
          int32_t wsum128 = 128 * (int32_t)rd_i16_le(bg + 34u);
          uint32_t off = g * 32u;
          __m256i a0 = _mm256_xor_si256(_mm256_loadu_si256((const __m256i *)(const void *)(ar0 + off)), sign_flip);
          __m256i a1 = _mm256_xor_si256(_mm256_loadu_si256((const __m256i *)(const void *)(ar1 + off)), sign_flip);
          __m256i a2 = _mm256_xor_si256(_mm256_loadu_si256((const __m256i *)(const void *)(ar2 + off)), sign_flip);
          __m256i a3 = _mm256_xor_si256(_mm256_loadu_si256((const __m256i *)(const void *)(ar3 + off)), sign_flip);
          acc0 += grp_term_dsh(q8g32_dot_ws8_vnni(a0, ws8, wsum128), sc, d0[g]);
          acc1 += grp_term_dsh(q8g32_dot_ws8_vnni(a1, ws8, wsum128), sc, d1[g]);
          acc2 += grp_term_dsh(q8g32_dot_ws8_vnni(a2, ws8, wsum128), sc, d2[g]);
          acc3 += grp_term_dsh(q8g32_dot_ws8_vnni(a3, ws8, wsum128), sc, d3[g]);
        }
        store_dyn_out(acc0, bias, n, sh, ae_tile[mi + 0u], out_dt,
                      row_ptr_dt(out, (uint64_t)(mb + mi + 0u) * N, out_dt));
        store_dyn_out(acc1, bias, n, sh, ae_tile[mi + 1u], out_dt,
                      row_ptr_dt(out, (uint64_t)(mb + mi + 1u) * N, out_dt));
        store_dyn_out(acc2, bias, n, sh, ae_tile[mi + 2u], out_dt,
                      row_ptr_dt(out, (uint64_t)(mb + mi + 2u) * N, out_dt));
        store_dyn_out(acc3, bias, n, sh, ae_tile[mi + 3u], out_dt,
                      row_ptr_dt(out, (uint64_t)(mb + mi + 3u) * N, out_dt));
      }
      for (; mi < mb_len; mi++) {
        const int8_t *ar = a + (uint64_t)(mb + mi) * K;
        const uint8_t *d0 = &dsh_tile[mi * ng];
        int64_t acc = 0;
        for (uint32_t g = 0u; g < ng; g++) {
          __m256i au8 = _mm256_xor_si256(
              _mm256_loadu_si256((const __m256i *)(const void *)(ar + (uint64_t)g * 32u)),
              sign_flip);
          const uint8_t *bg = wr + (uint64_t)g * 36u;
          acc += grp_term_dsh(q8g32_dot_vnni(au8, bg), (int32_t)rd_i16_le(bg + 32u), d0[g]);
        }
        store_dyn_out(acc, bias, n, sh, ae_tile[mi], out_dt,
                      row_ptr_dt(out, (uint64_t)(mb + mi) * N, out_dt));
      }
    }
  }
}

__attribute__((target("avx2,avxvnni"))) static void
q4g32_lmhead_dyn_vnni(const int8_t *a_last, const uint8_t *w,
                      const int32_t *bias, const int32_t *shift_tab,
                      const uint32_t *row_ids, const int32_t *a_exp_last,
                      int a_exp_per_grp, int32_t shift, uint32_t n_rows,
                      uint32_t K, int32_t *out) {
  uint32_t ng = K / 32u;
  uint64_t rb = (uint64_t)ng * 18u;
  int32_t a_sums[2048];
  uint8_t dsh_tab[2048];
  uint64_t half_tab[2048];
  int32_t ae = row_max_exp(a_exp_last, ng, a_exp_per_grp);
  precompute_dsh(a_exp_last, ng, a_exp_per_grp, ae, dsh_tab, half_tab);
  for (uint32_t g = 0; g < ng; g++)
    a_sums[g] = sum_i8_32_avx2(a_last + (uint64_t)g * 32u);

  for (uint32_t i = 0; i < n_rows; i++) {
    uint32_t r = row_ids ? row_ids[i] : i;
    const uint8_t *wr = w + (uint64_t)r * rb;
    int64_t acc = 0;
    for (uint32_t g = 0; g < ng; g++) {
      __m256i as8 = _mm256_loadu_si256(
          (const __m256i *)(const void *)(a_last + (uint64_t)g * 32u));
      const uint8_t *bg = wr + (uint64_t)g * 18u;
      acc += grp_term_fast(q4g32_dot_vnni(as8, bg, a_sums[g]), (int32_t)rd_i16_le(bg + 16u), dsh_tab[g], half_tab[g]);
    }
    int32_t sh = shift_tab ? shift_tab[r] : shift;
    int64_t v = sbl_shift_round(acc, sh - ae);
    if (bias) v += (int64_t)bias[r];
    out[i] = sbl_sat32(v);
  }
}

__attribute__((target("avx2"))) static void
q4g32_lmhead_dyn_avx2(const int8_t *a_last, const uint8_t *w,
                      const int32_t *bias, const int32_t *shift_tab,
                      const uint32_t *row_ids, const int32_t *a_exp_last,
                      int a_exp_per_grp, int32_t shift, uint32_t n_rows,
                      uint32_t K, int32_t *out) {
  uint32_t ng = K / 32u;
  uint64_t rb = (uint64_t)ng * 18u;
  int32_t a_sums[2048];
  uint8_t dsh_tab[2048];
  uint64_t half_tab[2048];
  int32_t ae = row_max_exp(a_exp_last, ng, a_exp_per_grp);
  precompute_dsh(a_exp_last, ng, a_exp_per_grp, ae, dsh_tab, half_tab);
  for (uint32_t g = 0; g < ng; g++)
    a_sums[g] = sum_i8_32_avx2(a_last + (uint64_t)g * 32u);

  for (uint32_t i = 0; i < n_rows; i++) {
    uint32_t r = row_ids ? row_ids[i] : i;
    const uint8_t *wr = w + (uint64_t)r * rb;
    int64_t acc = 0;
    for (uint32_t g = 0; g < ng; g++) {
      __m256i as8 = _mm256_loadu_si256(
          (const __m256i *)(const void *)(a_last + (uint64_t)g * 32u));
      const uint8_t *bg = wr + (uint64_t)g * 18u;
      acc += grp_term_fast(q4g32_dot_avx2(as8, bg, a_sums[g]), (int32_t)rd_i16_le(bg + 16u), dsh_tab[g], half_tab[g]);
    }
    int32_t sh = shift_tab ? shift_tab[r] : shift;
    int64_t v = sbl_shift_round(acc, sh - ae);
    if (bias) v += (int64_t)bias[r];
    out[i] = sbl_sat32(v);
  }
}

__attribute__((target("avx2,avxvnni"))) static void
q8g32_lmhead_dyn_vnni(const int8_t *a_last, const uint8_t *w,
                      const int32_t *bias, const int32_t *shift_tab,
                      const uint32_t *row_ids, const int32_t *a_exp_last,
                      int a_exp_per_grp, int32_t shift, uint32_t n_rows,
                      uint32_t K, int32_t *out) {
  uint32_t ng = K / 32u;
  uint64_t rb = (uint64_t)ng * 36u;
  __m256i sign_flip = _mm256_set1_epi8((char)0x80);
  uint8_t dsh_tab[2048];
  uint64_t half_tab[2048];
  int32_t ae = row_max_exp(a_exp_last, ng, a_exp_per_grp);
  precompute_dsh(a_exp_last, ng, a_exp_per_grp, ae, dsh_tab, half_tab);

  for (uint32_t i = 0; i < n_rows; i++) {
    uint32_t r = row_ids ? row_ids[i] : i;
    const uint8_t *wr = w + (uint64_t)r * rb;
    int64_t acc = 0;
    for (uint32_t g = 0; g < ng; g++) {
      __m256i au8 = _mm256_xor_si256(
          _mm256_loadu_si256(
              (const __m256i *)(const void *)(a_last + (uint64_t)g * 32u)),
          sign_flip);
      const uint8_t *bg = wr + (uint64_t)g * 36u;
      acc += grp_term_fast(q8g32_dot_vnni(au8, bg), (int32_t)rd_i16_le(bg + 32u), dsh_tab[g], half_tab[g]);
    }
    int32_t sh = shift_tab ? shift_tab[r] : shift;
    int64_t v = sbl_shift_round(acc, sh - ae);
    if (bias) v += (int64_t)bias[r];
    out[i] = sbl_sat32(v);
  }
}

__attribute__((target("avx2"))) static void
q8g32_lmhead_dyn_avx2(const int8_t *a_last, const uint8_t *w,
                      const int32_t *bias, const int32_t *shift_tab,
                      const uint32_t *row_ids, const int32_t *a_exp_last,
                      int a_exp_per_grp, int32_t shift, uint32_t n_rows,
                      uint32_t K, int32_t *out) {
  uint32_t ng = K / 32u;
  uint64_t rb = (uint64_t)ng * 36u;
  uint8_t dsh_tab[2048];
  uint64_t half_tab[2048];
  int32_t ae = row_max_exp(a_exp_last, ng, a_exp_per_grp);
  precompute_dsh(a_exp_last, ng, a_exp_per_grp, ae, dsh_tab, half_tab);

  for (uint32_t i = 0; i < n_rows; i++) {
    uint32_t r = row_ids ? row_ids[i] : i;
    const uint8_t *wr = w + (uint64_t)r * rb;
    int64_t acc = 0;
    for (uint32_t g = 0; g < ng; g++) {
      const int8_t *ag = a_last + (uint64_t)g * 32u;
      __m256i alo = _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *)(const void *)ag));
      __m256i ahi = _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *)(const void *)(ag + 16)));
      const uint8_t *bg = wr + (uint64_t)g * 36u;
      acc += grp_term_fast(q8g32_dot_avx2(alo, ahi, bg), (int32_t)rd_i16_le(bg + 32u), dsh_tab[g], half_tab[g]);
    }
    int32_t sh = shift_tab ? shift_tab[r] : shift;
    int64_t v = sbl_shift_round(acc, sh - ae);
    if (bias) v += (int64_t)bias[r];
    out[i] = sbl_sat32(v);
  }
}

void sbl_k_q4g32_matmul_rq(uint64_t cpu_caps, const int8_t *a, const uint8_t *w,
                           const int32_t *bias, const int32_t *shift_tab,
                           int32_t shift, int32_t bias_shift, uint32_t M,
                           uint32_t N, uint32_t K, int8_t *out) {
  if (cpu_caps & SBL_CPU_AVX_VNNI)
    q4g32_matmul_rq_vnni(a, w, bias, shift_tab, shift, bias_shift, M, N, K, out);
  else if (cpu_caps & SBL_CPU_AVX2)
    q4g32_matmul_rq_avx2(a, w, bias, shift_tab, shift, bias_shift, M, N, K, out);
  else
    sbl_k_q4g32_matmul_rq_scalar(a, w, bias, shift_tab, shift, bias_shift, M, N, K, out);
}

void sbl_k_q4g32_matmul_dyn(uint64_t cpu_caps, const int8_t *a,
                            const uint8_t *w, const int32_t *bias,
                            const int32_t *shift_tab, const int32_t *a_exp,
                            int a_exp_per_grp, int32_t shift, uint32_t M,
                            uint32_t N, uint32_t K, uint8_t out_dt, void *out) {
  if (cpu_caps & SBL_CPU_AVX_VNNI)
    q4g32_matmul_dyn_vnni(a, w, bias, shift_tab, a_exp, a_exp_per_grp, shift, M, N, K, out_dt, out);
  else if (cpu_caps & SBL_CPU_AVX2)
    q4g32_matmul_dyn_avx2(a, w, bias, shift_tab, a_exp, a_exp_per_grp, shift, M, N, K, out_dt, out);
  else
    sbl_k_q4g32_matmul_dyn_scalar(a, w, bias, shift_tab, a_exp, a_exp_per_grp, shift, M, N, K, out_dt, out);
}

void sbl_k_q8g32_matmul_rq(uint64_t cpu_caps, const int8_t *a, const uint8_t *w,
                           const int32_t *bias, const int32_t *shift_tab,
                           int32_t shift, int32_t bias_shift, uint32_t M,
                           uint32_t N, uint32_t K, int8_t *out) {
  if (cpu_caps & SBL_CPU_AVX_VNNI)
    q8g32_matmul_rq_vnni(a, w, bias, shift_tab, shift, bias_shift, M, N, K, out);
  else if (cpu_caps & SBL_CPU_AVX2)
    q8g32_matmul_rq_avx2(a, w, bias, shift_tab, shift, bias_shift, M, N, K, out);
  else
    sbl_k_q8g32_matmul_rq_scalar(a, w, bias, shift_tab, shift, bias_shift, M, N, K, out);
}

void sbl_k_q8g32_matmul_dyn(uint64_t cpu_caps, const int8_t *a,
                            const uint8_t *w, const int32_t *bias,
                            const int32_t *shift_tab, const int32_t *a_exp,
                            int a_exp_per_grp, int32_t shift, uint32_t M,
                            uint32_t N, uint32_t K, uint8_t out_dt, void *out) {
  if (cpu_caps & SBL_CPU_AVX_VNNI)
    q8g32_matmul_dyn_vnni(a, w, bias, shift_tab, a_exp, a_exp_per_grp, shift, M, N, K, out_dt, out);
  else if (cpu_caps & SBL_CPU_AVX2)
    q8g32_matmul_dyn_avx2(a, w, bias, shift_tab, a_exp, a_exp_per_grp, shift, M, N, K, out_dt, out);
  else
    sbl_k_q8g32_matmul_dyn_scalar(a, w, bias, shift_tab, a_exp, a_exp_per_grp, shift, M, N, K, out_dt, out);
}

void sbl_k_q4g32_lmhead_i32(uint64_t cpu_caps, const int8_t *a_last,
                            const uint8_t *w, const int32_t *bias,
                            const int32_t *shift_tab, const uint32_t *row_ids,
                            int32_t shift, int32_t bias_shift, uint32_t n_rows,
                            uint32_t K, int32_t *out) {
  if (cpu_caps & SBL_CPU_AVX_VNNI)
    q4g32_lmhead_vnni(a_last, w, bias, shift_tab, row_ids, shift, bias_shift, n_rows, K, out);
  else if (cpu_caps & SBL_CPU_AVX2)
    q4g32_lmhead_avx2(a_last, w, bias, shift_tab, row_ids, shift, bias_shift, n_rows, K, out);
  else
    sbl_k_q4g32_lmhead_i32_scalar(a_last, w, bias, shift_tab, row_ids, shift, bias_shift, n_rows, K, out);
}

void sbl_k_q4g32_lmhead_dyn(uint64_t cpu_caps, const int8_t *a_last,
                            const uint8_t *w, const int32_t *bias,
                            const int32_t *shift_tab, const uint32_t *row_ids,
                            const int32_t *a_exp_last, int a_exp_per_grp,
                            int32_t shift, uint32_t n_rows, uint32_t K,
                            int32_t *out) {
  if (cpu_caps & SBL_CPU_AVX_VNNI)
    q4g32_lmhead_dyn_vnni(a_last, w, bias, shift_tab, row_ids, a_exp_last, a_exp_per_grp, shift, n_rows, K, out);
  else if (cpu_caps & SBL_CPU_AVX2)
    q4g32_lmhead_dyn_avx2(a_last, w, bias, shift_tab, row_ids, a_exp_last, a_exp_per_grp, shift, n_rows, K, out);
  else
    sbl_k_q4g32_lmhead_dyn_scalar(a_last, w, bias, shift_tab, row_ids, a_exp_last, a_exp_per_grp, shift, n_rows, K, out);
}

void sbl_k_q8g32_lmhead_i32(uint64_t cpu_caps, const int8_t *a_last,
                            const uint8_t *w, const int32_t *bias,
                            const int32_t *shift_tab, const uint32_t *row_ids,
                            int32_t shift, int32_t bias_shift, uint32_t n_rows,
                            uint32_t K, int32_t *out) {
  if (cpu_caps & SBL_CPU_AVX_VNNI)
    q8g32_lmhead_vnni(a_last, w, bias, shift_tab, row_ids, shift, bias_shift, n_rows, K, out);
  else if (cpu_caps & SBL_CPU_AVX2)
    q8g32_lmhead_avx2(a_last, w, bias, shift_tab, row_ids, shift, bias_shift, n_rows, K, out);
  else
    sbl_k_q8g32_lmhead_i32_scalar(a_last, w, bias, shift_tab, row_ids, shift, bias_shift, n_rows, K, out);
}

void sbl_k_q8g32_lmhead_dyn(uint64_t cpu_caps, const int8_t *a_last,
                            const uint8_t *w, const int32_t *bias,
                            const int32_t *shift_tab, const uint32_t *row_ids,
                            const int32_t *a_exp_last, int a_exp_per_grp,
                            int32_t shift, uint32_t n_rows, uint32_t K,
                            int32_t *out) {
  if (cpu_caps & SBL_CPU_AVX_VNNI)
    q8g32_lmhead_dyn_vnni(a_last, w, bias, shift_tab, row_ids, a_exp_last, a_exp_per_grp, shift, n_rows, K, out);
  else if (cpu_caps & SBL_CPU_AVX2)
    q8g32_lmhead_dyn_avx2(a_last, w, bias, shift_tab, row_ids, a_exp_last, a_exp_per_grp, shift, n_rows, K, out);
  else
    sbl_k_q8g32_lmhead_dyn_scalar(a_last, w, bias, shift_tab, row_ids, a_exp_last, a_exp_per_grp, shift, n_rows, K, out);
}

#endif
