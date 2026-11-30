/* SPDX-License-Identifier: GPL-2.0-or-later */
/*
 * Operator routines. This file declares the scalar reference versions; they
 * define the results. Every SIMD version added later must be bit-identical
 * to these (tests/diff_simd.c).
 * Copyright (C) 2026 Nala Ginrut <roy@hardenedlinux.org>
 */
#ifndef SBL_KERN_H
#define SBL_KERN_H

#include <stdint.h>

void sbl_k_matmul_rq(const int8_t *a, const int8_t *w, const int32_t *bias,
                     const int32_t *mult_tab, const int32_t *shift_tab,
                     int32_t mult, int32_t shift, int32_t act, uint32_t M,
                     uint32_t N, uint32_t K, int8_t *out);

void sbl_k_matmul_i32(const int8_t *a, const int8_t *w, const int32_t *bias,
                      uint32_t M, uint32_t N, uint32_t K, int32_t *out);

void sbl_k_add_rq(const int8_t *a, const int8_t *b, int32_t ma, int32_t mb,
                  int32_t s, uint32_t n, int8_t *out);

void sbl_k_lut8(const int8_t *x, const int8_t *table, uint32_t n, int8_t *out);

void sbl_k_softmax(const int8_t *x, const int32_t *exp_table, uint32_t R,
                   uint32_t L, int8_t *out);

void sbl_k_layernorm(const int8_t *x, const int32_t *gamma,
                     const int32_t *beta, int32_t shift, uint32_t R,
                     uint32_t L, int8_t *out);

/* Returns 0, or -1 if an id is out of range (nothing past that row is
 * written). */
int sbl_k_gather(const uint16_t *ids, const int8_t *table, uint32_t T,
                 uint32_t V, uint32_t D, int8_t *out);

void sbl_k_meanpool(const int8_t *x, uint32_t T, uint32_t D, int8_t *out);

void sbl_k_transpose(const int8_t *x, uint32_t R, uint32_t C, int8_t *out);

#endif /* SBL_KERN_H */
