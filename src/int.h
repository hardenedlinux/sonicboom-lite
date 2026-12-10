/* SPDX-License-Identifier: GPL-2.0-or-later */
/*
 * Integer semantics. Every arithmetic rule the executor uses is defined
 * here, without undefined or implementation-defined behaviour: no signed
 * overflow (operands are range-checked by the plan verifier), no right shift
 * of negative values, no division of negative values. docs/semantics.md is
 * the prose version; tools/sblref.py is an independent reference.
 *
 * Copyright (C) 2026 Nala Ginrut <roy@hardenedlinux.org>
 */
#ifndef SBL_INT_H
#define SBL_INT_H

#include <stdint.h>

static inline int8_t sbl_sat8(int64_t x) {
  if (x > 127) return 127;
  if (x < -128) return -128;
  return (int8_t)x;
}

static inline int16_t sbl_sat16(int64_t x) {
  if (x > 32767) return 32767;
  if (x < -32768) return -32768;
  return (int16_t)x;
}

static inline int32_t sbl_sat32(int64_t x) {
  if (x > INT32_MAX) return INT32_MAX;
  if (x < INT32_MIN) return INT32_MIN;
  return (int32_t)x;
}

/* Round x / 2^n to nearest, ties away from zero. Requires |x| < 2^63 - 2^62
 * and 0 <= n <= 62. Works on the magnitude, so no negative shift occurs. */
static inline int64_t sbl_rshift_round(int64_t x, unsigned n) {
  uint64_t ux;
  if (n == 0) return x;
  if (x < 0) {
    ux = (uint64_t)(-(x + 1)) + 1u; /* |x| without overflow */
    ux = (ux + (1ull << (n - 1))) >> n;
    return -(int64_t)ux;
  }
  ux = (uint64_t)x;
  ux = (ux + (1ull << (n - 1))) >> n;
  return (int64_t)ux;
}

/* Signed shift with rounding (sh >= 0: right shift; sh < 0: saturating left
 * shift clamped to int32 range). Overflow-free for any int64 x and int32 sh. */
static inline int64_t sbl_shift_round(int64_t x, int32_t sh) {
  if (sh >= 0) {
    unsigned u = (sh > 62) ? 62u : (unsigned)sh;
    return sbl_rshift_round(x, u);
  } else {
    unsigned u = (sh < -30) ? 30u : (unsigned)(-sh);
    int64_t lim = (int64_t)INT32_MAX >> u;
    if (x > lim) return INT32_MAX;
    if (x < -lim) return INT32_MIN;
    return x * (1ll << u);
  }
}

/* Requantize an int32 accumulator to int8:
 *   y = sat8( round(acc * mult / 2^(31 + shift)) )
 * with mult in [2^30, 2^31 - 1] and shift in [0, 31] (checked at load).
 * |acc * mult| < 2^62, so the product fits in int64. */
static inline int8_t sbl_requant(int32_t acc, int32_t mult, int32_t shift) {
  int64_t p = (int64_t)acc * (int64_t)mult;
  return sbl_sat8(sbl_rshift_round(p, 31u + (unsigned)shift));
}

/* Integer square root: floor(sqrt(v)) for any uint64. Bitwise method, fixed
 * 32 iterations, no division. */
static inline uint32_t sbl_isqrt64(uint64_t v) {
  uint64_t res = 0;
  uint64_t bit = 1ull << 62;
  while (bit > v) bit >>= 2;
  while (bit != 0) {
    if (v >= res + bit) {
      v -= res + bit;
      res = (res >> 1) + bit;
    } else {
      res >>= 1;
    }
    bit >>= 2;
  }
  return (uint32_t)res;
}

/* Round-half-away division of a signed value by a positive divisor. */
static inline int64_t sbl_div_round(int64_t num, int64_t den) {
  uint64_t un, ud = (uint64_t)den;
  int neg = num < 0;
  un = neg ? (uint64_t)(-(num + 1)) + 1u : (uint64_t)num;
  un = (un + ud / 2u) / ud;
  return neg ? -(int64_t)un : (int64_t)un;
}

#endif /* SBL_INT_H */
