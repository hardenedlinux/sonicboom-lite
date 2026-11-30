/* SPDX-License-Identifier: GPL-2.0-or-later */
/*
 * Online-learning mechanisms: bounded, integer-only, deterministic. All
 * state lives in caller memory; the same updates in the same order give the
 * same bytes. Policy (what to learn, from which signals) is the caller's.
 * Copyright (C) 2026 Nala Ginrut <roy@hardenedlinux.org>
 */
#ifndef SBL_LEARN_H
#define SBL_LEARN_H

#include <stddef.h>
#include <stdint.h>

/* Exponentially weighted mean and variance, Q16 fixed point.
 * alpha = 2^-shift (shift 1..16). */
typedef struct {
  int64_t mean_q16;
  int64_t var_q16;
  uint32_t shift;
  uint32_t n;
} sbl_ewma;
int sbl_ewma_init(sbl_ewma *e, uint32_t shift);
void sbl_ewma_update(sbl_ewma *e, int32_t x);
/* (x - mean) / sqrt(var) in Q8, saturated to int16 range; 0 while var == 0. */
int32_t sbl_ewma_zscore_q8(const sbl_ewma *e, int32_t x);

/* Count-min sketch: depth rows of width counters (width a power of two). */
typedef struct {
  uint32_t *cnt; /* caller memory, depth * width */
  uint32_t width_log2, depth;
  uint64_t total;
} sbl_cms;
int sbl_cms_init(sbl_cms *c, uint32_t *mem, size_t mem_words,
                 uint32_t width_log2, uint32_t depth);
void sbl_cms_add(sbl_cms *c, uint64_t key, uint32_t n);
uint32_t sbl_cms_query(const sbl_cms *c, uint64_t key);
void sbl_cms_decay(sbl_cms *c); /* halve every counter (aging) */
/* Rarity in Q16: (query + 1) * 2^16 / (total + 1), saturated. */
uint32_t sbl_cms_freq_q16(const sbl_cms *c, uint64_t key);

/* Histogram over caller-given bucket edges (ascending): bucket i holds
 * edges[i-1] <= x < edges[i]; n_edges edges give n_edges + 1 buckets. */
typedef struct {
  const int32_t *edges;
  uint32_t *cnt; /* n_edges + 1 */
  uint32_t n_edges;
  uint64_t total;
} sbl_hist;
int sbl_hist_init(sbl_hist *h, const int32_t *edges, uint32_t n_edges,
                  uint32_t *cnt);
void sbl_hist_add(sbl_hist *h, int32_t x);
/* Bucket index containing quantile q (Q16, 0..65536). */
uint32_t sbl_hist_quantile(const sbl_hist *h, uint32_t q_q16);
void sbl_hist_decay(sbl_hist *h);

/* Bounded online linear head: score = bias + sum w[i] * x[i] (w in Q16).
 * update: w[i] += clamp(round(lr * err * x[i] / 2^16)), each step bounded
 * by max_step, each weight kept within [w_min, w_max]. */
typedef struct {
  int32_t *w; /* caller memory, n */
  int32_t bias;
  uint32_t n;
  int32_t lr_q16, max_step, w_min, w_max;
} sbl_lin;
int sbl_lin_init(sbl_lin *l, int32_t *w, uint32_t n, int32_t lr_q16,
                 int32_t max_step, int32_t w_min, int32_t w_max);
int64_t sbl_lin_score(const sbl_lin *l, const int8_t *x); /* Q16 */
void sbl_lin_update(sbl_lin *l, const int8_t *x, int32_t err);

/* BLAKE2s-256 of a state region, for audit records (state hash). */
int sbl_state_hash(uint8_t out[32], const void *state, size_t len);

#endif
