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
void sbl_k_add_rq_i32(const int32_t *a, const int32_t *b, int32_t ma,
                      int32_t mb, int32_t s, uint32_t n, int32_t *out);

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
int sbl_k_gather_u32(const uint32_t *ids, const int8_t *table, uint32_t T,
                     uint32_t V, uint32_t D, int8_t *out);
int sbl_k_gather_u32_i32(const uint32_t *ids, const int8_t *table, uint32_t T,
                         uint32_t V, uint32_t D, int32_t mult, int32_t shift,
                         int32_t *out);

void sbl_k_meanpool(const int8_t *x, uint32_t T, uint32_t D, int8_t *out);

void sbl_k_transpose(const int8_t *x, uint32_t R, uint32_t C, int8_t *out);

/* SBLP v2 fixed-point Qwen2.5-0.5B scalar reference routines. */
void sbl_k_rmsnorm(const int8_t *x, const int32_t *gamma, int32_t shift,
                   int32_t eps_q16, uint32_t R, uint32_t L, int8_t *out);
void sbl_k_rmsnorm_i32(const int32_t *x, const int32_t *gamma, int32_t shift,
                       int32_t eps_q16, uint32_t R, uint32_t L, int32_t *out);

void sbl_k_row_exp_i16(const int16_t *x, int32_t min_exp, int32_t max_exp,
                       uint32_t R, uint32_t L, uint32_t grp, int32_t *out);
void sbl_k_row_exp_i32(const int32_t *x, int32_t min_exp, int32_t max_exp,
                       uint32_t R, uint32_t L, uint32_t grp, int32_t *out);
void sbl_k_row_quant_i16_to_i8(const int16_t *x, const int32_t *exp, uint32_t R,
                               uint32_t L, uint32_t grp, int8_t *out);
void sbl_k_row_quant_i32_to_i8(const int32_t *x, const int32_t *exp, uint32_t R,
                               uint32_t L, uint32_t grp, int8_t *out);

void sbl_k_rope_neox(const int8_t *x, const int16_t *cos_tab,
                     const int16_t *sin_tab, uint32_t T, uint32_t H, uint32_t D,
                     uint32_t pos_offset, int8_t *out);
void sbl_k_rope_neox_i16(const int16_t *x, const int16_t *cos_tab,
                         const int16_t *sin_tab, uint32_t T, uint32_t H,
                         uint32_t D, uint32_t pos_offset, int16_t *out);

void sbl_k_swiglu_rq(const int8_t *gate, const int8_t *up,
                     const int16_t *silu_lut, int32_t shift, uint32_t n,
                     int8_t *out);
void sbl_k_swiglu_i16_to_i32(const int16_t *gate, const int16_t *up,
                             const int16_t *sig_lut, int32_t shift, uint32_t n,
                             int32_t *out);

void sbl_k_gqa_causal_attn(const int8_t *q, const int8_t *k, const int8_t *v,
                           const int32_t *exp_tab, uint32_t T, uint32_t Hq,
                           uint32_t Hkv, uint32_t D, int32_t qk_shift,
                           int8_t *out);
void sbl_k_gqa_causal_attn_i16(const int16_t *q, const int16_t *k,
                               const int16_t *v, const int32_t *exp_tab,
                               uint32_t T, uint32_t Hq, uint32_t Hkv,
                               uint32_t D, int32_t qk_shift, int16_t *out);

void sbl_k_q4g32_matmul_rq_scalar(const int8_t *a, const uint8_t *w,
                                  const int32_t *bias, const int32_t *shift_tab,
                                  int32_t shift, int32_t bias_shift, uint32_t M,
                                  uint32_t N, uint32_t K, int8_t *out);
void sbl_k_q4g32_matmul_dyn_scalar(const int8_t *a, const uint8_t *w,
                                   const int32_t *bias,
                                   const int32_t *shift_tab,
                                   const int32_t *a_exp, int a_exp_per_grp,
                                   int32_t shift, uint32_t M, uint32_t N,
                                   uint32_t K, uint8_t out_dt, void *out);

void sbl_k_q8g32_matmul_rq_scalar(const int8_t *a, const uint8_t *w,
                                  const int32_t *bias, const int32_t *shift_tab,
                                  int32_t shift, int32_t bias_shift, uint32_t M,
                                  uint32_t N, uint32_t K, int8_t *out);
void sbl_k_q8g32_matmul_dyn_scalar(const int8_t *a, const uint8_t *w,
                                   const int32_t *bias,
                                   const int32_t *shift_tab,
                                   const int32_t *a_exp, int a_exp_per_grp,
                                   int32_t shift, uint32_t M, uint32_t N,
                                   uint32_t K, uint8_t out_dt, void *out);

void sbl_k_q4g32_lmhead_i32_scalar(const int8_t *a_last, const uint8_t *w,
                                   const int32_t *bias,
                                   const int32_t *shift_tab,
                                   const uint32_t *row_ids, int32_t shift,
                                   int32_t bias_shift, uint32_t n_rows,
                                   uint32_t K, int32_t *out);
void sbl_k_q4g32_lmhead_dyn_scalar(const int8_t *a_last, const uint8_t *w,
                                   const int32_t *bias,
                                   const int32_t *shift_tab,
                                   const uint32_t *row_ids,
                                   const int32_t *a_exp_last, int a_exp_per_grp,
                                   int32_t shift, uint32_t n_rows, uint32_t K,
                                   int32_t *out);

void sbl_k_q8g32_lmhead_i32_scalar(const int8_t *a_last, const uint8_t *w,
                                   const int32_t *bias,
                                   const int32_t *shift_tab,
                                   const uint32_t *row_ids, int32_t shift,
                                   int32_t bias_shift, uint32_t n_rows,
                                   uint32_t K, int32_t *out);
void sbl_k_q8g32_lmhead_dyn_scalar(const int8_t *a_last, const uint8_t *w,
                                   const int32_t *bias,
                                   const int32_t *shift_tab,
                                   const uint32_t *row_ids,
                                   const int32_t *a_exp_last, int a_exp_per_grp,
                                   int32_t shift, uint32_t n_rows, uint32_t K,
                                   int32_t *out);

/* Optional x86-64 SIMD dispatch (compiled when SBL_ENABLE_X86_SIMD is set;
 * guaranteed bit-identical to scalar reference above). */
int sbl_simd_caps_available(uint64_t cpu_caps);
void sbl_k_q4g32_matmul_rq(uint64_t cpu_caps, const int8_t *a, const uint8_t *w,
                           const int32_t *bias, const int32_t *shift_tab,
                           int32_t shift, int32_t bias_shift, uint32_t M,
                           uint32_t N, uint32_t K, int8_t *out);
void sbl_k_q4g32_matmul_dyn(uint64_t cpu_caps, const int8_t *a,
                            const uint8_t *w, const int32_t *bias,
                            const int32_t *shift_tab, const int32_t *a_exp,
                            int a_exp_per_grp, int32_t shift, uint32_t M,
                            uint32_t N, uint32_t K, uint8_t out_dt, void *out);
void sbl_k_q8g32_matmul_rq(uint64_t cpu_caps, const int8_t *a, const uint8_t *w,
                           const int32_t *bias, const int32_t *shift_tab,
                           int32_t shift, int32_t bias_shift, uint32_t M,
                           uint32_t N, uint32_t K, int8_t *out);
void sbl_k_q8g32_matmul_dyn(uint64_t cpu_caps, const int8_t *a,
                            const uint8_t *w, const int32_t *bias,
                            const int32_t *shift_tab, const int32_t *a_exp,
                            int a_exp_per_grp, int32_t shift, uint32_t M,
                            uint32_t N, uint32_t K, uint8_t out_dt, void *out);
void sbl_k_q4g32_lmhead_i32(uint64_t cpu_caps, const int8_t *a_last,
                            const uint8_t *w, const int32_t *bias,
                            const int32_t *shift_tab, const uint32_t *row_ids,
                            int32_t shift, int32_t bias_shift, uint32_t n_rows,
                            uint32_t K, int32_t *out);
void sbl_k_q4g32_lmhead_dyn(uint64_t cpu_caps, const int8_t *a_last,
                            const uint8_t *w, const int32_t *bias,
                            const int32_t *shift_tab, const uint32_t *row_ids,
                            const int32_t *a_exp_last, int a_exp_per_grp,
                            int32_t shift, uint32_t n_rows, uint32_t K,
                            int32_t *out);
void sbl_k_q8g32_lmhead_i32(uint64_t cpu_caps, const int8_t *a_last,
                            const uint8_t *w, const int32_t *bias,
                            const int32_t *shift_tab, const uint32_t *row_ids,
                            int32_t shift, int32_t bias_shift, uint32_t n_rows,
                            uint32_t K, int32_t *out);
void sbl_k_q8g32_lmhead_dyn(uint64_t cpu_caps, const int8_t *a_last,
                            const uint8_t *w, const int32_t *bias,
                            const int32_t *shift_tab, const uint32_t *row_ids,
                            const int32_t *a_exp_last, int a_exp_per_grp,
                            int32_t shift, uint32_t n_rows, uint32_t K,
                            int32_t *out);

#endif /* SBL_KERN_H */
