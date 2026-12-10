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
q4g32_dot_avx2(__m256i as8, const uint8_t *qs, int32_t a_sum) {
  __m256i wu8 = unpack_q4_u8(qs);
  __m256i p16 = _mm256_maddubs_epi16(wu8, as8);
  __m256i p32 = _mm256_madd_epi16(p16, _mm256_set1_epi16(1));
  return hsum256_epi32(p32) - 8 * a_sum;
}

__attribute__((target("avx2,avxvnni"))) static inline int32_t
q4g32_dot_vnni(__m256i as8, const uint8_t *qs, int32_t a_sum) {
  __m256i wu8 = unpack_q4_u8(qs);
  __m256i p32 = _mm256_dpbusd_epi32(_mm256_setzero_si256(), wu8, as8);
  return hsum256_epi32(p32) - 8 * a_sum;
}

/* AVX2 Q8G32 dot: widen i8->i16 and use vpmaddwd (exact i16*i16->i32, zero
 * saturation possible). */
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
q8g32_dot_vnni(__m256i au8, const uint8_t *bg) {
  __m256i ws8 = _mm256_loadu_si256((const __m256i *)(const void *)bg);
  __m256i p32 = _mm256_dpbusd_epi32(_mm256_setzero_si256(), au8, ws8);
  int32_t w_sum = (int32_t)rd_i16_le(bg + 34u);
  return hsum256_epi32(p32) - 128 * w_sum;
}

__attribute__((target("avx2"))) static void
q4g32_matmul_rq_avx2(const int8_t *a, const uint8_t *w, const int32_t *bias,
                     const int32_t *shift_tab, int32_t shift,
                     int32_t bias_shift, uint32_t M, uint32_t N, uint32_t K,
                     int8_t *out) {
  uint32_t ng = K / 32u;
  uint64_t rb = (uint64_t)ng * 18u;
  unsigned bsh = (unsigned)bias_shift;
  int32_t a_sums[2048]; /* K <= 65536 => ng <= 2048 */

  for (uint32_t m = 0; m < M; m++) {
    const int8_t *ar = a + (uint64_t)m * K;
    int8_t *orow = out + (uint64_t)m * N;
    for (uint32_t g = 0; g < ng; g++)
      a_sums[g] = sum_i8_32_avx2(ar + (uint64_t)g * 32u);

    uint32_t n = 0;
    for (; n + 4u <= N; n += 4u) {
      const uint8_t *w0 = w + (uint64_t)(n + 0u) * rb;
      const uint8_t *w1 = w + (uint64_t)(n + 1u) * rb;
      const uint8_t *w2 = w + (uint64_t)(n + 2u) * rb;
      const uint8_t *w3 = w + (uint64_t)(n + 3u) * rb;
      int64_t acc0 = bias ? scale_bias(bias[n + 0u], bsh) : 0;
      int64_t acc1 = bias ? scale_bias(bias[n + 1u], bsh) : 0;
      int64_t acc2 = bias ? scale_bias(bias[n + 2u], bsh) : 0;
      int64_t acc3 = bias ? scale_bias(bias[n + 3u], bsh) : 0;
      for (uint32_t g = 0; g < ng; g++) {
        __m256i as8 =
            _mm256_loadu_si256((const __m256i *)(const void *)(ar + (uint64_t)g * 32u));
        int32_t asum = a_sums[g];
        const uint8_t *b0 = w0 + (uint64_t)g * 18u;
        const uint8_t *b1 = w1 + (uint64_t)g * 18u;
        const uint8_t *b2 = w2 + (uint64_t)g * 18u;
        const uint8_t *b3 = w3 + (uint64_t)g * 18u;
        acc0 += (int64_t)q4g32_dot_avx2(as8, b0, asum) * (int64_t)rd_i16_le(b0 + 16u);
        acc1 += (int64_t)q4g32_dot_avx2(as8, b1, asum) * (int64_t)rd_i16_le(b1 + 16u);
        acc2 += (int64_t)q4g32_dot_avx2(as8, b2, asum) * (int64_t)rd_i16_le(b2 + 16u);
        acc3 += (int64_t)q4g32_dot_avx2(as8, b3, asum) * (int64_t)rd_i16_le(b3 + 16u);
      }
      orow[n + 0u] = sbl_sat8(sbl_rshift_round(acc0, (unsigned)(shift_tab ? shift_tab[n + 0u] : shift)));
      orow[n + 1u] = sbl_sat8(sbl_rshift_round(acc1, (unsigned)(shift_tab ? shift_tab[n + 1u] : shift)));
      orow[n + 2u] = sbl_sat8(sbl_rshift_round(acc2, (unsigned)(shift_tab ? shift_tab[n + 2u] : shift)));
      orow[n + 3u] = sbl_sat8(sbl_rshift_round(acc3, (unsigned)(shift_tab ? shift_tab[n + 3u] : shift)));
    }
    for (; n < N; n++) {
      const uint8_t *wr = w + (uint64_t)n * rb;
      int64_t acc = bias ? scale_bias(bias[n], bsh) : 0;
      for (uint32_t g = 0; g < ng; g++) {
        __m256i as8 =
            _mm256_loadu_si256((const __m256i *)(const void *)(ar + (uint64_t)g * 32u));
        const uint8_t *bg = wr + (uint64_t)g * 18u;
        acc += (int64_t)q4g32_dot_avx2(as8, bg, a_sums[g]) * (int64_t)rd_i16_le(bg + 16u);
      }
      orow[n] = sbl_sat8(sbl_rshift_round(acc, (unsigned)(shift_tab ? shift_tab[n] : shift)));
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
  int32_t a_sums[2048];

  for (uint32_t m = 0; m < M; m++) {
    const int8_t *ar = a + (uint64_t)m * K;
    int8_t *orow = out + (uint64_t)m * N;
    for (uint32_t g = 0; g < ng; g++)
      a_sums[g] = sum_i8_32_avx2(ar + (uint64_t)g * 32u);

    uint32_t n = 0;
    for (; n + 4u <= N; n += 4u) {
      const uint8_t *w0 = w + (uint64_t)(n + 0u) * rb;
      const uint8_t *w1 = w + (uint64_t)(n + 1u) * rb;
      const uint8_t *w2 = w + (uint64_t)(n + 2u) * rb;
      const uint8_t *w3 = w + (uint64_t)(n + 3u) * rb;
      int64_t acc0 = bias ? scale_bias(bias[n + 0u], bsh) : 0;
      int64_t acc1 = bias ? scale_bias(bias[n + 1u], bsh) : 0;
      int64_t acc2 = bias ? scale_bias(bias[n + 2u], bsh) : 0;
      int64_t acc3 = bias ? scale_bias(bias[n + 3u], bsh) : 0;
      for (uint32_t g = 0; g < ng; g++) {
        __m256i as8 =
            _mm256_loadu_si256((const __m256i *)(const void *)(ar + (uint64_t)g * 32u));
        int32_t asum = a_sums[g];
        const uint8_t *b0 = w0 + (uint64_t)g * 18u;
        const uint8_t *b1 = w1 + (uint64_t)g * 18u;
        const uint8_t *b2 = w2 + (uint64_t)g * 18u;
        const uint8_t *b3 = w3 + (uint64_t)g * 18u;
        acc0 += (int64_t)q4g32_dot_vnni(as8, b0, asum) * (int64_t)rd_i16_le(b0 + 16u);
        acc1 += (int64_t)q4g32_dot_vnni(as8, b1, asum) * (int64_t)rd_i16_le(b1 + 16u);
        acc2 += (int64_t)q4g32_dot_vnni(as8, b2, asum) * (int64_t)rd_i16_le(b2 + 16u);
        acc3 += (int64_t)q4g32_dot_vnni(as8, b3, asum) * (int64_t)rd_i16_le(b3 + 16u);
      }
      orow[n + 0u] = sbl_sat8(sbl_rshift_round(acc0, (unsigned)(shift_tab ? shift_tab[n + 0u] : shift)));
      orow[n + 1u] = sbl_sat8(sbl_rshift_round(acc1, (unsigned)(shift_tab ? shift_tab[n + 1u] : shift)));
      orow[n + 2u] = sbl_sat8(sbl_rshift_round(acc2, (unsigned)(shift_tab ? shift_tab[n + 2u] : shift)));
      orow[n + 3u] = sbl_sat8(sbl_rshift_round(acc3, (unsigned)(shift_tab ? shift_tab[n + 3u] : shift)));
    }
    for (; n < N; n++) {
      const uint8_t *wr = w + (uint64_t)n * rb;
      int64_t acc = bias ? scale_bias(bias[n], bsh) : 0;
      for (uint32_t g = 0; g < ng; g++) {
        __m256i as8 =
            _mm256_loadu_si256((const __m256i *)(const void *)(ar + (uint64_t)g * 32u));
        const uint8_t *bg = wr + (uint64_t)g * 18u;
        acc += (int64_t)q4g32_dot_vnni(as8, bg, a_sums[g]) * (int64_t)rd_i16_le(bg + 16u);
      }
      orow[n] = sbl_sat8(sbl_rshift_round(acc, (unsigned)(shift_tab ? shift_tab[n] : shift)));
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

  for (uint32_t m = 0; m < M; m++) {
    const int8_t *ar = a + (uint64_t)m * K;
    int8_t *orow = out + (uint64_t)m * N;
    uint32_t n = 0;
    for (; n + 4u <= N; n += 4u) {
      const uint8_t *w0 = w + (uint64_t)(n + 0u) * rb;
      const uint8_t *w1 = w + (uint64_t)(n + 1u) * rb;
      const uint8_t *w2 = w + (uint64_t)(n + 2u) * rb;
      const uint8_t *w3 = w + (uint64_t)(n + 3u) * rb;
      int64_t acc0 = bias ? scale_bias(bias[n + 0u], bsh) : 0;
      int64_t acc1 = bias ? scale_bias(bias[n + 1u], bsh) : 0;
      int64_t acc2 = bias ? scale_bias(bias[n + 2u], bsh) : 0;
      int64_t acc3 = bias ? scale_bias(bias[n + 3u], bsh) : 0;
      for (uint32_t g = 0; g < ng; g++) {
        const int8_t *ag = ar + (uint64_t)g * 32u;
        __m256i alo = _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *)(const void *)ag));
        __m256i ahi = _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *)(const void *)(ag + 16)));
        const uint8_t *b0 = w0 + (uint64_t)g * 36u;
        const uint8_t *b1 = w1 + (uint64_t)g * 36u;
        const uint8_t *b2 = w2 + (uint64_t)g * 36u;
        const uint8_t *b3 = w3 + (uint64_t)g * 36u;
        acc0 += (int64_t)q8g32_dot_avx2(alo, ahi, b0) * (int64_t)rd_i16_le(b0 + 32u);
        acc1 += (int64_t)q8g32_dot_avx2(alo, ahi, b1) * (int64_t)rd_i16_le(b1 + 32u);
        acc2 += (int64_t)q8g32_dot_avx2(alo, ahi, b2) * (int64_t)rd_i16_le(b2 + 32u);
        acc3 += (int64_t)q8g32_dot_avx2(alo, ahi, b3) * (int64_t)rd_i16_le(b3 + 32u);
      }
      orow[n + 0u] = sbl_sat8(sbl_rshift_round(acc0, (unsigned)(shift_tab ? shift_tab[n + 0u] : shift)));
      orow[n + 1u] = sbl_sat8(sbl_rshift_round(acc1, (unsigned)(shift_tab ? shift_tab[n + 1u] : shift)));
      orow[n + 2u] = sbl_sat8(sbl_rshift_round(acc2, (unsigned)(shift_tab ? shift_tab[n + 2u] : shift)));
      orow[n + 3u] = sbl_sat8(sbl_rshift_round(acc3, (unsigned)(shift_tab ? shift_tab[n + 3u] : shift)));
    }
    for (; n < N; n++) {
      const uint8_t *wr = w + (uint64_t)n * rb;
      int64_t acc = bias ? scale_bias(bias[n], bsh) : 0;
      for (uint32_t g = 0; g < ng; g++) {
        const int8_t *ag = ar + (uint64_t)g * 32u;
        __m256i alo = _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *)(const void *)ag));
        __m256i ahi = _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *)(const void *)(ag + 16)));
        const uint8_t *bg = wr + (uint64_t)g * 36u;
        acc += (int64_t)q8g32_dot_avx2(alo, ahi, bg) * (int64_t)rd_i16_le(bg + 32u);
      }
      orow[n] = sbl_sat8(sbl_rshift_round(acc, (unsigned)(shift_tab ? shift_tab[n] : shift)));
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

  for (uint32_t m = 0; m < M; m++) {
    const int8_t *ar = a + (uint64_t)m * K;
    int8_t *orow = out + (uint64_t)m * N;
    uint32_t n = 0;
    for (; n + 4u <= N; n += 4u) {
      const uint8_t *w0 = w + (uint64_t)(n + 0u) * rb;
      const uint8_t *w1 = w + (uint64_t)(n + 1u) * rb;
      const uint8_t *w2 = w + (uint64_t)(n + 2u) * rb;
      const uint8_t *w3 = w + (uint64_t)(n + 3u) * rb;
      int64_t acc0 = bias ? scale_bias(bias[n + 0u], bsh) : 0;
      int64_t acc1 = bias ? scale_bias(bias[n + 1u], bsh) : 0;
      int64_t acc2 = bias ? scale_bias(bias[n + 2u], bsh) : 0;
      int64_t acc3 = bias ? scale_bias(bias[n + 3u], bsh) : 0;
      for (uint32_t g = 0; g < ng; g++) {
        __m256i au8 = _mm256_xor_si256(
            _mm256_loadu_si256((const __m256i *)(const void *)(ar + (uint64_t)g * 32u)),
            sign_flip);
        const uint8_t *b0 = w0 + (uint64_t)g * 36u;
        const uint8_t *b1 = w1 + (uint64_t)g * 36u;
        const uint8_t *b2 = w2 + (uint64_t)g * 36u;
        const uint8_t *b3 = w3 + (uint64_t)g * 36u;
        acc0 += (int64_t)q8g32_dot_vnni(au8, b0) * (int64_t)rd_i16_le(b0 + 32u);
        acc1 += (int64_t)q8g32_dot_vnni(au8, b1) * (int64_t)rd_i16_le(b1 + 32u);
        acc2 += (int64_t)q8g32_dot_vnni(au8, b2) * (int64_t)rd_i16_le(b2 + 32u);
        acc3 += (int64_t)q8g32_dot_vnni(au8, b3) * (int64_t)rd_i16_le(b3 + 32u);
      }
      orow[n + 0u] = sbl_sat8(sbl_rshift_round(acc0, (unsigned)(shift_tab ? shift_tab[n + 0u] : shift)));
      orow[n + 1u] = sbl_sat8(sbl_rshift_round(acc1, (unsigned)(shift_tab ? shift_tab[n + 1u] : shift)));
      orow[n + 2u] = sbl_sat8(sbl_rshift_round(acc2, (unsigned)(shift_tab ? shift_tab[n + 2u] : shift)));
      orow[n + 3u] = sbl_sat8(sbl_rshift_round(acc3, (unsigned)(shift_tab ? shift_tab[n + 3u] : shift)));
    }
    for (; n < N; n++) {
      const uint8_t *wr = w + (uint64_t)n * rb;
      int64_t acc = bias ? scale_bias(bias[n], bsh) : 0;
      for (uint32_t g = 0; g < ng; g++) {
        __m256i au8 = _mm256_xor_si256(
            _mm256_loadu_si256((const __m256i *)(const void *)(ar + (uint64_t)g * 32u)),
            sign_flip);
        const uint8_t *bg = wr + (uint64_t)g * 36u;
        acc += (int64_t)q8g32_dot_vnni(au8, bg) * (int64_t)rd_i16_le(bg + 32u);
      }
      orow[n] = sbl_sat8(sbl_rshift_round(acc, (unsigned)(shift_tab ? shift_tab[n] : shift)));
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
  int32_t a_sums[2048];
  uint8_t dsh_tab[2048];
  uint64_t half_tab[2048];

  for (uint32_t m = 0; m < M; m++) {
    const int8_t *ar = a + (uint64_t)m * K;
    void *orow = row_ptr_dt(out, (uint64_t)m * N, out_dt);
    const int32_t *erow =
        a_exp ? (a_exp + (uint64_t)m * (a_exp_per_grp ? ng : 1u)) : 0;
    int32_t ae = row_max_exp(erow, ng, a_exp_per_grp);
    precompute_dsh(erow, ng, a_exp_per_grp, ae, dsh_tab, half_tab);
    for (uint32_t g = 0; g < ng; g++)
      a_sums[g] = sum_i8_32_avx2(ar + (uint64_t)g * 32u);

    uint32_t n = 0;
    for (; n + 4u <= N; n += 4u) {
      const uint8_t *w0 = w + (uint64_t)(n + 0u) * rb;
      const uint8_t *w1 = w + (uint64_t)(n + 1u) * rb;
      const uint8_t *w2 = w + (uint64_t)(n + 2u) * rb;
      const uint8_t *w3 = w + (uint64_t)(n + 3u) * rb;
      int64_t acc0 = 0, acc1 = 0, acc2 = 0, acc3 = 0;
      for (uint32_t g = 0; g < ng; g++) {
        __m256i as8 =
            _mm256_loadu_si256((const __m256i *)(const void *)(ar + (uint64_t)g * 32u));
        int32_t asum = a_sums[g];
        uint8_t dsh = dsh_tab[g];
        uint64_t half = half_tab[g];
        const uint8_t *b0 = w0 + (uint64_t)g * 18u;
        const uint8_t *b1 = w1 + (uint64_t)g * 18u;
        const uint8_t *b2 = w2 + (uint64_t)g * 18u;
        const uint8_t *b3 = w3 + (uint64_t)g * 18u;
        acc0 += grp_term_fast(q4g32_dot_avx2(as8, b0, asum), (int32_t)rd_i16_le(b0 + 16u), dsh, half);
        acc1 += grp_term_fast(q4g32_dot_avx2(as8, b1, asum), (int32_t)rd_i16_le(b1 + 16u), dsh, half);
        acc2 += grp_term_fast(q4g32_dot_avx2(as8, b2, asum), (int32_t)rd_i16_le(b2 + 16u), dsh, half);
        acc3 += grp_term_fast(q4g32_dot_avx2(as8, b3, asum), (int32_t)rd_i16_le(b3 + 16u), dsh, half);
      }
      store_dyn_out(acc0, bias, n + 0u, shift_tab ? shift_tab[n + 0u] : shift, ae, out_dt, orow);
      store_dyn_out(acc1, bias, n + 1u, shift_tab ? shift_tab[n + 1u] : shift, ae, out_dt, orow);
      store_dyn_out(acc2, bias, n + 2u, shift_tab ? shift_tab[n + 2u] : shift, ae, out_dt, orow);
      store_dyn_out(acc3, bias, n + 3u, shift_tab ? shift_tab[n + 3u] : shift, ae, out_dt, orow);
    }
    for (; n < N; n++) {
      const uint8_t *wr = w + (uint64_t)n * rb;
      int64_t acc = 0;
      for (uint32_t g = 0; g < ng; g++) {
        __m256i as8 =
            _mm256_loadu_si256((const __m256i *)(const void *)(ar + (uint64_t)g * 32u));
        const uint8_t *bg = wr + (uint64_t)g * 18u;
        acc += grp_term_fast(q4g32_dot_avx2(as8, bg, a_sums[g]), (int32_t)rd_i16_le(bg + 16u), dsh_tab[g], half_tab[g]);
      }
      store_dyn_out(acc, bias, n, shift_tab ? shift_tab[n] : shift, ae, out_dt, orow);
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
  int32_t a_sums[2048];
  uint8_t dsh_tab[2048];
  uint64_t half_tab[2048];

  for (uint32_t m = 0; m < M; m++) {
    const int8_t *ar = a + (uint64_t)m * K;
    void *orow = row_ptr_dt(out, (uint64_t)m * N, out_dt);
    const int32_t *erow =
        a_exp ? (a_exp + (uint64_t)m * (a_exp_per_grp ? ng : 1u)) : 0;
    int32_t ae = row_max_exp(erow, ng, a_exp_per_grp);
    precompute_dsh(erow, ng, a_exp_per_grp, ae, dsh_tab, half_tab);
    for (uint32_t g = 0; g < ng; g++)
      a_sums[g] = sum_i8_32_avx2(ar + (uint64_t)g * 32u);

    uint32_t n = 0;
    for (; n + 4u <= N; n += 4u) {
      const uint8_t *w0 = w + (uint64_t)(n + 0u) * rb;
      const uint8_t *w1 = w + (uint64_t)(n + 1u) * rb;
      const uint8_t *w2 = w + (uint64_t)(n + 2u) * rb;
      const uint8_t *w3 = w + (uint64_t)(n + 3u) * rb;
      int64_t acc0 = 0, acc1 = 0, acc2 = 0, acc3 = 0;
      for (uint32_t g = 0; g < ng; g++) {
        __m256i as8 =
            _mm256_loadu_si256((const __m256i *)(const void *)(ar + (uint64_t)g * 32u));
        int32_t asum = a_sums[g];
        uint8_t dsh = dsh_tab[g];
        uint64_t half = half_tab[g];
        const uint8_t *b0 = w0 + (uint64_t)g * 18u;
        const uint8_t *b1 = w1 + (uint64_t)g * 18u;
        const uint8_t *b2 = w2 + (uint64_t)g * 18u;
        const uint8_t *b3 = w3 + (uint64_t)g * 18u;
        acc0 += grp_term_fast(q4g32_dot_vnni(as8, b0, asum), (int32_t)rd_i16_le(b0 + 16u), dsh, half);
        acc1 += grp_term_fast(q4g32_dot_vnni(as8, b1, asum), (int32_t)rd_i16_le(b1 + 16u), dsh, half);
        acc2 += grp_term_fast(q4g32_dot_vnni(as8, b2, asum), (int32_t)rd_i16_le(b2 + 16u), dsh, half);
        acc3 += grp_term_fast(q4g32_dot_vnni(as8, b3, asum), (int32_t)rd_i16_le(b3 + 16u), dsh, half);
      }
      store_dyn_out(acc0, bias, n + 0u, shift_tab ? shift_tab[n + 0u] : shift, ae, out_dt, orow);
      store_dyn_out(acc1, bias, n + 1u, shift_tab ? shift_tab[n + 1u] : shift, ae, out_dt, orow);
      store_dyn_out(acc2, bias, n + 2u, shift_tab ? shift_tab[n + 2u] : shift, ae, out_dt, orow);
      store_dyn_out(acc3, bias, n + 3u, shift_tab ? shift_tab[n + 3u] : shift, ae, out_dt, orow);
    }
    for (; n < N; n++) {
      const uint8_t *wr = w + (uint64_t)n * rb;
      int64_t acc = 0;
      for (uint32_t g = 0; g < ng; g++) {
        __m256i as8 =
            _mm256_loadu_si256((const __m256i *)(const void *)(ar + (uint64_t)g * 32u));
        const uint8_t *bg = wr + (uint64_t)g * 18u;
        acc += grp_term_fast(q4g32_dot_vnni(as8, bg, a_sums[g]), (int32_t)rd_i16_le(bg + 16u), dsh_tab[g], half_tab[g]);
      }
      store_dyn_out(acc, bias, n, shift_tab ? shift_tab[n] : shift, ae, out_dt, orow);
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
  uint8_t dsh_tab[2048];
  uint64_t half_tab[2048];

  for (uint32_t m = 0; m < M; m++) {
    const int8_t *ar = a + (uint64_t)m * K;
    void *orow = row_ptr_dt(out, (uint64_t)m * N, out_dt);
    const int32_t *erow =
        a_exp ? (a_exp + (uint64_t)m * (a_exp_per_grp ? ng : 1u)) : 0;
    int32_t ae = row_max_exp(erow, ng, a_exp_per_grp);
    precompute_dsh(erow, ng, a_exp_per_grp, ae, dsh_tab, half_tab);
    uint32_t n = 0;
    for (; n + 4u <= N; n += 4u) {
      const uint8_t *w0 = w + (uint64_t)(n + 0u) * rb;
      const uint8_t *w1 = w + (uint64_t)(n + 1u) * rb;
      const uint8_t *w2 = w + (uint64_t)(n + 2u) * rb;
      const uint8_t *w3 = w + (uint64_t)(n + 3u) * rb;
      int64_t acc0 = 0, acc1 = 0, acc2 = 0, acc3 = 0;
      for (uint32_t g = 0; g < ng; g++) {
        const int8_t *ag = ar + (uint64_t)g * 32u;
        __m256i alo = _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *)(const void *)ag));
        __m256i ahi = _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *)(const void *)(ag + 16)));
        uint8_t dsh = dsh_tab[g];
        uint64_t half = half_tab[g];
        const uint8_t *b0 = w0 + (uint64_t)g * 36u;
        const uint8_t *b1 = w1 + (uint64_t)g * 36u;
        const uint8_t *b2 = w2 + (uint64_t)g * 36u;
        const uint8_t *b3 = w3 + (uint64_t)g * 36u;
        acc0 += grp_term_fast(q8g32_dot_avx2(alo, ahi, b0), (int32_t)rd_i16_le(b0 + 32u), dsh, half);
        acc1 += grp_term_fast(q8g32_dot_avx2(alo, ahi, b1), (int32_t)rd_i16_le(b1 + 32u), dsh, half);
        acc2 += grp_term_fast(q8g32_dot_avx2(alo, ahi, b2), (int32_t)rd_i16_le(b2 + 32u), dsh, half);
        acc3 += grp_term_fast(q8g32_dot_avx2(alo, ahi, b3), (int32_t)rd_i16_le(b3 + 32u), dsh, half);
      }
      store_dyn_out(acc0, bias, n + 0u, shift_tab ? shift_tab[n + 0u] : shift, ae, out_dt, orow);
      store_dyn_out(acc1, bias, n + 1u, shift_tab ? shift_tab[n + 1u] : shift, ae, out_dt, orow);
      store_dyn_out(acc2, bias, n + 2u, shift_tab ? shift_tab[n + 2u] : shift, ae, out_dt, orow);
      store_dyn_out(acc3, bias, n + 3u, shift_tab ? shift_tab[n + 3u] : shift, ae, out_dt, orow);
    }
    for (; n < N; n++) {
      const uint8_t *wr = w + (uint64_t)n * rb;
      int64_t acc = 0;
      for (uint32_t g = 0; g < ng; g++) {
        const int8_t *ag = ar + (uint64_t)g * 32u;
        __m256i alo = _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *)(const void *)ag));
        __m256i ahi = _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *)(const void *)(ag + 16)));
        const uint8_t *bg = wr + (uint64_t)g * 36u;
        acc += grp_term_fast(q8g32_dot_avx2(alo, ahi, bg), (int32_t)rd_i16_le(bg + 32u), dsh_tab[g], half_tab[g]);
      }
      store_dyn_out(acc, bias, n, shift_tab ? shift_tab[n] : shift, ae, out_dt, orow);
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
  uint8_t dsh_tab[2048];
  uint64_t half_tab[2048];

  for (uint32_t m = 0; m < M; m++) {
    const int8_t *ar = a + (uint64_t)m * K;
    void *orow = row_ptr_dt(out, (uint64_t)m * N, out_dt);
    const int32_t *erow =
        a_exp ? (a_exp + (uint64_t)m * (a_exp_per_grp ? ng : 1u)) : 0;
    int32_t ae = row_max_exp(erow, ng, a_exp_per_grp);
    precompute_dsh(erow, ng, a_exp_per_grp, ae, dsh_tab, half_tab);
    uint32_t n = 0;
    for (; n + 4u <= N; n += 4u) {
      const uint8_t *w0 = w + (uint64_t)(n + 0u) * rb;
      const uint8_t *w1 = w + (uint64_t)(n + 1u) * rb;
      const uint8_t *w2 = w + (uint64_t)(n + 2u) * rb;
      const uint8_t *w3 = w + (uint64_t)(n + 3u) * rb;
      int64_t acc0 = 0, acc1 = 0, acc2 = 0, acc3 = 0;
      for (uint32_t g = 0; g < ng; g++) {
        __m256i au8 = _mm256_xor_si256(
            _mm256_loadu_si256((const __m256i *)(const void *)(ar + (uint64_t)g * 32u)),
            sign_flip);
        uint8_t dsh = dsh_tab[g];
        uint64_t half = half_tab[g];
        const uint8_t *b0 = w0 + (uint64_t)g * 36u;
        const uint8_t *b1 = w1 + (uint64_t)g * 36u;
        const uint8_t *b2 = w2 + (uint64_t)g * 36u;
        const uint8_t *b3 = w3 + (uint64_t)g * 36u;
        acc0 += grp_term_fast(q8g32_dot_vnni(au8, b0), (int32_t)rd_i16_le(b0 + 32u), dsh, half);
        acc1 += grp_term_fast(q8g32_dot_vnni(au8, b1), (int32_t)rd_i16_le(b1 + 32u), dsh, half);
        acc2 += grp_term_fast(q8g32_dot_vnni(au8, b2), (int32_t)rd_i16_le(b2 + 32u), dsh, half);
        acc3 += grp_term_fast(q8g32_dot_vnni(au8, b3), (int32_t)rd_i16_le(b3 + 32u), dsh, half);
      }
      store_dyn_out(acc0, bias, n + 0u, shift_tab ? shift_tab[n + 0u] : shift, ae, out_dt, orow);
      store_dyn_out(acc1, bias, n + 1u, shift_tab ? shift_tab[n + 1u] : shift, ae, out_dt, orow);
      store_dyn_out(acc2, bias, n + 2u, shift_tab ? shift_tab[n + 2u] : shift, ae, out_dt, orow);
      store_dyn_out(acc3, bias, n + 3u, shift_tab ? shift_tab[n + 3u] : shift, ae, out_dt, orow);
    }
    for (; n < N; n++) {
      const uint8_t *wr = w + (uint64_t)n * rb;
      int64_t acc = 0;
      for (uint32_t g = 0; g < ng; g++) {
        __m256i au8 = _mm256_xor_si256(
            _mm256_loadu_si256((const __m256i *)(const void *)(ar + (uint64_t)g * 32u)),
            sign_flip);
        const uint8_t *bg = wr + (uint64_t)g * 36u;
        acc += grp_term_fast(q8g32_dot_vnni(au8, bg), (int32_t)rd_i16_le(bg + 32u), dsh_tab[g], half_tab[g]);
      }
      store_dyn_out(acc, bias, n, shift_tab ? shift_tab[n] : shift, ae, out_dt, orow);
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
