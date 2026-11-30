/* SPDX-License-Identifier: GPL-2.0-or-later */
/* Online-learning mechanisms. Copyright (C) 2026 Nala Ginrut <roy@hardenedlinux.org> */
#include "../include/sbl_learn.h"
#include "blake2s.h"
#include "int.h"

#define Q16_LIM ((int64_t)1 << 46) /* state magnitude bound */

static int64_t clamp64(int64_t x, int64_t lo, int64_t hi) {
  return x < lo ? lo : x > hi ? hi : x;
}

int sbl_ewma_init(sbl_ewma *e, uint32_t shift) {
  if (!e || shift < 1 || shift > 16) return -1;
  e->mean_q16 = e->var_q16 = 0;
  e->shift = shift;
  e->n = 0;
  return 0;
}

void sbl_ewma_update(sbl_ewma *e, int32_t x) {
  int64_t xq = (int64_t)x * 65536;
  if (e->n == 0) {
    e->mean_q16 = xq;
    e->n = 1;
    return;
  }
  int64_t d = clamp64(xq - e->mean_q16, -Q16_LIM, Q16_LIM);
  e->mean_q16 = clamp64(e->mean_q16 + sbl_rshift_round(d, e->shift), -Q16_LIM,
                        Q16_LIM);
  /* var += alpha * (d^2 - var), with d^2 taken in Q16: (d >> 8)^2 */
  int64_t d8 = sbl_rshift_round(d, 8);
  int64_t d2 = clamp64(d8 * d8, 0, Q16_LIM);
  e->var_q16 = clamp64(e->var_q16 + sbl_rshift_round(d2 - e->var_q16, e->shift),
                       0, Q16_LIM);
  if (e->n < UINT32_MAX) e->n++;
}

int32_t sbl_ewma_zscore_q8(const sbl_ewma *e, int32_t x) {
  int64_t d = clamp64((int64_t)x * 65536 - e->mean_q16, -Q16_LIM, Q16_LIM);
  uint32_t sd = sbl_isqrt64((uint64_t)e->var_q16) ; /* sd in Q8 */
  if (sd == 0) return 0;
  /* d is Q16, sd is Q8: (d / sd) is Q8 */
  int64_t z = sbl_div_round(d, (int64_t)sd);
  return (int32_t)clamp64(z, -32768, 32767);
}

static uint32_t cms_hash(uint64_t key, uint32_t row, uint32_t bits) {
  static const uint64_t seed[4] = {0x9e3779b97f4a7c15ull, 0xc2b2ae3d27d4eb4full,
                                   0x165667b19e3779f9ull, 0xd6e8feb86659fd93ull};
  uint64_t h = (key ^ seed[row]) * 0xff51afd7ed558ccdull;
  h ^= h >> 33;
  h *= 0xc4ceb9fe1a85ec53ull;
  h ^= h >> 33;
  return (uint32_t)(h >> (64 - bits));
}

int sbl_cms_init(sbl_cms *c, uint32_t *mem, size_t mem_words,
                 uint32_t width_log2, uint32_t depth) {
  if (!c || !mem || width_log2 < 1 || width_log2 > 24 || depth < 1 || depth > 4)
    return -1;
  if (mem_words < ((size_t)depth << width_log2)) return -1;
  c->cnt = mem;
  c->width_log2 = width_log2;
  c->depth = depth;
  c->total = 0;
  for (size_t i = 0; i < ((size_t)depth << width_log2); i++) mem[i] = 0;
  return 0;
}

void sbl_cms_add(sbl_cms *c, uint64_t key, uint32_t n) {
  for (uint32_t r = 0; r < c->depth; r++) {
    uint32_t *p = &c->cnt[((size_t)r << c->width_log2) +
                          cms_hash(key, r, c->width_log2)];
    *p = (UINT32_MAX - *p < n) ? UINT32_MAX : *p + n;
  }
  c->total += n;
}

uint32_t sbl_cms_query(const sbl_cms *c, uint64_t key) {
  uint32_t m = UINT32_MAX;
  for (uint32_t r = 0; r < c->depth; r++) {
    uint32_t v = c->cnt[((size_t)r << c->width_log2) +
                        cms_hash(key, r, c->width_log2)];
    if (v < m) m = v;
  }
  return m;
}

void sbl_cms_decay(sbl_cms *c) {
  for (size_t i = 0; i < ((size_t)c->depth << c->width_log2); i++)
    c->cnt[i] >>= 1;
  c->total >>= 1;
}

uint32_t sbl_cms_freq_q16(const sbl_cms *c, uint64_t key) {
  uint64_t q = (uint64_t)sbl_cms_query(c, key) + 1u;
  uint64_t f = (q << 16) / (c->total + 1u);
  return f > 65536u ? 65536u : (uint32_t)f;
}

int sbl_hist_init(sbl_hist *h, const int32_t *edges, uint32_t n_edges,
                  uint32_t *cnt) {
  if (!h || !edges || !cnt || n_edges == 0 || n_edges > 4096) return -1;
  for (uint32_t i = 1; i < n_edges; i++)
    if (edges[i] <= edges[i - 1]) return -1;
  h->edges = edges;
  h->cnt = cnt;
  h->n_edges = n_edges;
  h->total = 0;
  for (uint32_t i = 0; i <= n_edges; i++) cnt[i] = 0;
  return 0;
}

void sbl_hist_add(sbl_hist *h, int32_t x) {
  uint32_t lo = 0, hi = h->n_edges; /* first edge > x */
  while (lo < hi) {
    uint32_t mid = lo + (hi - lo) / 2;
    if (h->edges[mid] > x) hi = mid; else lo = mid + 1;
  }
  if (h->cnt[lo] < UINT32_MAX) h->cnt[lo]++;
  h->total++;
}

uint32_t sbl_hist_quantile(const sbl_hist *h, uint32_t q_q16) {
  uint64_t target, acc = 0;
  if (q_q16 > 65536u) q_q16 = 65536u;
  target = (h->total * q_q16 + 65535u) >> 16;
  for (uint32_t i = 0; i <= h->n_edges; i++) {
    acc += h->cnt[i];
    if (acc >= target && acc > 0) return i;
  }
  return h->n_edges;
}

void sbl_hist_decay(sbl_hist *h) {
  uint64_t t = 0;
  for (uint32_t i = 0; i <= h->n_edges; i++) {
    h->cnt[i] >>= 1;
    t += h->cnt[i];
  }
  h->total = t;
}

int sbl_lin_init(sbl_lin *l, int32_t *w, uint32_t n, int32_t lr_q16,
                 int32_t max_step, int32_t w_min, int32_t w_max) {
  if (!l || !w || n == 0 || n > 65536 || lr_q16 < 0 || max_step < 0 ||
      w_min > w_max)
    return -1;
  l->w = w;
  l->n = n;
  l->bias = 0;
  l->lr_q16 = lr_q16;
  l->max_step = max_step;
  l->w_min = w_min;
  l->w_max = w_max;
  for (uint32_t i = 0; i < n; i++) w[i] = 0;
  return 0;
}

int64_t sbl_lin_score(const sbl_lin *l, const int8_t *x) {
  int64_t s = (int64_t)l->bias * 65536;
  for (uint32_t i = 0; i < l->n; i++) s += (int64_t)l->w[i] * x[i];
  return s;
}

void sbl_lin_update(sbl_lin *l, const int8_t *x, int32_t err) {
  int64_t ge = (int64_t)l->lr_q16 * err; /* |.| < 2^62 */
  ge = clamp64(ge, -((int64_t)1 << 47), (int64_t)1 << 47);
  for (uint32_t i = 0; i < l->n; i++) {
    int64_t st = sbl_rshift_round(ge * x[i], 16);
    st = clamp64(st, -(int64_t)l->max_step, l->max_step);
    l->w[i] = (int32_t)clamp64((int64_t)l->w[i] + st, l->w_min, l->w_max);
  }
}

int sbl_state_hash(uint8_t out[32], const void *state, size_t len) {
  return sbl_blake2s(out, 32, 0, 0, (const uint8_t *)state, len);
}
