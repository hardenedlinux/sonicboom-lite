/* SPDX-License-Identifier: GPL-2.0-or-later */
/* Smoke and bound tests for the online-learning mechanisms. */
#include "../include/sbl_learn.h"
#include <stdio.h>
static int fails;
#define CHECK(c, m) do { if (!(c)) { fprintf(stderr, "FAIL %s\n", m); fails++; } } while (0)
static unsigned long long s = 88172645463325252ull;
static unsigned long long rnd(void) { s ^= s << 13; s ^= s >> 7; s ^= s << 17; return s; }
int main(void) {
  sbl_ewma e; sbl_ewma_init(&e, 4);
  for (int i = 0; i < 100000; i++) sbl_ewma_update(&e, 1000 + (int)(rnd() % 201) - 100);
  CHECK(e.mean_q16 / 65536 > 980 && e.mean_q16 / 65536 < 1020, "ewma mean");
  CHECK(sbl_ewma_zscore_q8(&e, 1000) > -256 && sbl_ewma_zscore_q8(&e, 1000) < 256, "z near 0");
  CHECK(sbl_ewma_zscore_q8(&e, 5000) > 256 * 10, "z far");
  for (int i = 0; i < 1000; i++) sbl_ewma_update(&e, (int)rnd()); /* extremes stay bounded */
  static uint32_t mem[4 << 10]; sbl_cms c; sbl_cms_init(&c, mem, 4 << 10, 10, 4);
  for (int i = 0; i < 10000; i++) sbl_cms_add(&c, 42, 1);
  sbl_cms_add(&c, 7, 1);
  CHECK(sbl_cms_query(&c, 42) >= 10000 && sbl_cms_query(&c, 7) >= 1, "cms counts");
  CHECK(sbl_cms_freq_q16(&c, 42) > sbl_cms_freq_q16(&c, 7), "cms rarity");
  static const int32_t edges[] = {10, 20, 30, 40}; uint32_t hc[5]; sbl_hist h;
  sbl_hist_init(&h, edges, 4, hc);
  for (int i = 0; i < 100; i++) sbl_hist_add(&h, i % 50);
  CHECK(sbl_hist_quantile(&h, 32768) == 2, "hist median bucket");
  int32_t w[8]; sbl_lin l; sbl_lin_init(&l, w, 8, 1 << 10, 500, -20000, 20000);
  int8_t x[8] = {10, -20, 30, 0, 5, 5, -5, 1};
  for (int i = 0; i < 10000; i++) sbl_lin_update(&l, x, 1000);
  for (int i = 0; i < 8; i++) CHECK(w[i] >= -20000 && w[i] <= 20000, "lin bounds");
  CHECK(sbl_lin_score(&l, x) > 0, "lin moves toward target");
  uint8_t h1[32], h2[32]; sbl_state_hash(h1, w, sizeof w); sbl_state_hash(h2, w, sizeof w);
  CHECK(h1[0] == h2[0] && h1[31] == h2[31], "state hash");
  printf("learn: %d failures\n", fails);
  return fails ? 1 : 0;
}
