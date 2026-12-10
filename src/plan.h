/* SPDX-License-Identifier: GPL-2.0-or-later */
/*
 * Flat execution plan: format, verifier, executor.
 * Copyright (C) 2026 Nala Ginrut <roy@hardenedlinux.org>
 *
 * Binary layout (little-endian, 4-byte aligned):
 *   header   : struct sbl_plan_hdr                       (32 bytes)
 *   buffers  : n_buf  * struct sbl_buf_desc              (32 bytes each)
 *   ops      : n_op   * struct sbl_op_desc               (48 bytes each)
 * Constants live in the package's data section; a const buffer's offset is
 * relative to it. Arena buffers' offsets are relative to the scratch arena.
 */
#ifndef SBL_PLAN_H
#define SBL_PLAN_H

#include <stddef.h>
#include <stdint.h>

#define SBL_PLAN_MAGIC 0x504c4253u /* "SBLP" */
#define SBL_PLAN_VERSION 2u

#define SBL_MAX_BUF 4096u
#define SBL_MAX_OP 4096u
#define SBL_MAX_IN 6u
#define SBL_NO_BUF 0xffffffffu

/* Upper bound on any reduction length, so int32 accumulators cannot
 * overflow: 131071 * 128 * 128 < 2^31. */
#define SBL_MAX_K 131071u
#define SBL_GROUP_SIZE 32u
#define SBL_Q4G32_BLK_BYTES 18u /* 16B packed u4 (w+8) + 2B int16 scale */
#define SBL_Q8G32_BLK_BYTES 36u /* 32B int8 + 2B int16 scale + 2B int16 wsum */
#define SBL_MAX_ATTN_SEQ 2048u
#define SBL_MAX_HEAD_DIM 256u

enum sbl_buf_kind { SBL_BUF_ARENA = 0, SBL_BUF_CONST = 1 };

enum sbl_opcode {
  /* out[m,n] = rq(bias[n] + sum_k a[m,k] * w[n,k]); optional per-channel
   * requant tables; act: 0 none, 1 relu.
   * in: a(i8 [M,K]), w(i8 [N,K]), bias(i32 [N] or none),
   *     mult(i32 [N] or none), shift(i32 [N] or none)
   * params: p0 mult, p1 shift (per-tensor, used when tables absent), p2 act */
  SBL_OP_MATMUL_RQ = 1,
  /* out[m,n] = bias[n] + sum_k a[m,k] * w[n,k]  (int32, no requant)
   * in: a, w, bias(optional) */
  SBL_OP_MATMUL_I32 = 2,
  /* out = sat8(round((a*ma + b*mb) / 2^s)); params: p0 ma, p1 mb, p2 s */
  SBL_OP_ADD_RQ = 3,
  /* out[i] = table[(uint8)(in[i] + 128)]; in: x(i8), table(i8 [256]) */
  SBL_OP_LUT8 = 4,
  /* row softmax over the last dim; in: x(i8 [R,L]), exp_table(i32 [256])
   * e = table[max - x], out = round(e * 127 / sum e)  (i8, scale 1/127) */
  SBL_OP_SOFTMAX = 5,
  /* row layer norm over the last dim; in: x(i8 [R,L]), gamma(i32 [L]),
   * beta(i32 [L]); params: p0 shift
   * d = x - round(mean); sigma_q = isqrt(floor(sum d^2 * 2^16 / L))
   * n = sigma_q ? round(d * 2^15 / sigma_q) : 0   (d/sigma in Q7)
   * out = sat8(round((n * gamma + beta) / 2^shift)) */
  SBL_OP_LAYERNORM = 6,
  /* out[t,:] = table[ids[t],:]; in: ids(u16 [T]), table(i8 [V,D]) */
  SBL_OP_GATHER = 7,
  /* out[d] = round(sum_t x[t,d] / T); in: x(i8 [T,D]) */
  SBL_OP_MEANPOOL = 8,
  /* out[j,i] = x[i,j]; in: x(i8 [R,C]) */
  SBL_OP_TRANSPOSE = 9,
  /* row RMSNorm over last dim; in: x(i8 [R,L]), gamma(i32 [L]);
   * params: p0 shift, p1 eps_q16 */
  SBL_OP_RMSNORM = 10,
  /* NeoX RoPE in Q1.14; in: x(i8 [T,H*D]), cos(i16 [S,D/2]), sin(i16 [S,D/2]);
   * params: p0 H, p1 D, p2 pos_offset */
  SBL_OP_ROPE_NEOX = 11,
  /* fused SwiGLU: out[i] = sat8(rshift(silu_lut[gate[i]+128] * up[i], shift));
   * in: gate(i8 [R,D]), up(i8 [R,D]), silu_lut(i16 [256]); params: p0 shift */
  SBL_OP_SWIGLU_RQ = 12,
  /* causal GQA attention (outer loop over kv_head);
   * in: q(i8 [T,Hq*D]), k(i8 [T,Hkv*D]), v(i8 [T,Hkv*D]), exp_tab(i32 [256]);
   * params: p0 Hq, p1 Hkv, p2 D, p3 qk_shift */
  SBL_OP_GQA_CAUSAL_ATTN = 13,
  /* group-32 symmetric int4 (stored as u4=w+8) matmul + requant to int8;
   * in: a(i8 [M,K]), w(u8 [N,(K/32)*18]), bias(i32 [N]|none), shift(i32 [N]|none);
   * params: p0 shift, p1 bias_shift, p2 K */
  SBL_OP_Q4G32_MATMUL_RQ = 14,
  /* group-32 symmetric int8 matmul + requant to int8;
   * in: a(i8 [M,K]), w(u8 [N,(K/32)*36]), bias(i32 [N]|none), shift(i32 [N]|none);
   * params: p0 shift, p1 bias_shift, p2 K */
  SBL_OP_Q8G32_MATMUL_RQ = 15,
  /* final-token LM-head matmul (Q4G32) -> int32 logits over row_ids (or all V);
   * in: a(i8 [T,K]), w(u8 [V,(K/32)*18]), bias(i32 [V]|none),
   *     shift(i32 [V]|none), row_ids(u32 [N_out]|none);
   * params: p0 shift, p1 bias_shift, p2 K */
  SBL_OP_Q4G32_LMHEAD_I32 = 16,
  /* final-token LM-head matmul (Q8G32) -> int32 logits over row_ids (or all V);
   * optional in[5] = a_exp(i32 [T]) for per-row dynamic activation exponent */
  SBL_OP_Q8G32_LMHEAD_I32 = 17,
  /* per-row power-of-two exponent for dynamic int8 quantization:
   * exp[r] = clamp(bit_length(max_k |y[r,k]|) - 7, p0, p1);
   * in: y(i16|i32 [R,L]); out: exp(i32 [R]); params: p0 min_exp, p1 max_exp */
  SBL_OP_ROW_EXP = 18,
  /* per-row dynamic quantization to int8 using exp[r]:
   * out[r,k] = sat8(shift_round(y[r,k], exp[r]));
   * in: y(i16|i32 [R,L]), exp(i32 [R]); out: q(i8 [R,L]) */
  SBL_OP_ROW_QUANT_I8 = 19,
  SBL_OP_MAX_
};

struct sbl_plan_hdr {
  uint32_t magic;
  uint16_t version;
  uint16_t flags;
  uint32_t n_buf;
  uint32_t n_op;
  uint32_t arena_bytes;
  uint32_t input0;   /* buffer id of the context input */
  uint32_t input1;   /* buffer id of the option input, or SBL_NO_BUF */
  uint32_t output;   /* buffer id of the i32 score vector */
};

struct sbl_buf_desc {
  uint8_t dtype;  /* enum sbl_dtype */
  uint8_t rank;   /* 1..4 */
  uint8_t kind;   /* enum sbl_buf_kind */
  uint8_t pad;
  uint32_t shape[4]; /* unused dims are 1 */
  uint32_t offset;
  uint32_t reserved[2];
};

struct sbl_op_desc {
  uint16_t opcode;
  uint8_t n_in;
  uint8_t n_out; /* always 1 */
  uint32_t in[SBL_MAX_IN];
  uint32_t out;
  int32_t p[4];
};

/* A verified plan: views into memory the model owns. */
struct sbl_plan {
  const struct sbl_plan_hdr *hdr;
  const struct sbl_buf_desc *buf;
  const struct sbl_op_desc *op;
  const uint8_t *data;
  uint32_t data_len;
  uint64_t cost; /* worst-case MACs of one run */
};

/* Workspace (int32 words) the verifier needs for this plan; 0 if the
 * header is unusable. */
uint32_t sbl_plan_ws_words(const uint8_t *plan, uint32_t plan_len);

/* Verify everything the executor relies on. On success fills *out. */
int sbl_plan_verify(struct sbl_plan *out, const uint8_t *plan, uint32_t plan_len,
                    const uint8_t *data, uint32_t data_len, int32_t *ws,
                    uint32_t ws_words);

/* Run a verified plan (scalar path). Inputs are copied into the arena first. */
int sbl_plan_run(const struct sbl_plan *p, uint8_t *arena, size_t arena_size,
                 const void *in0, size_t in0_bytes, const void *in1,
                 size_t in1_bytes);

/* Run a verified plan with explicit CPU caps and optional runtime K-row pruning
 * on a final LMHEAD_I32 op (when lm_row_ids != NULL, writes lm_n_rows scores
 * into lm_scores_out and skips evaluating unrequested vocabulary rows). */
int sbl_plan_run_ex(const struct sbl_plan *p, uint64_t cpu_caps, uint8_t *arena,
                    size_t arena_size, const void *in0, size_t in0_bytes,
                    const void *in1, size_t in1_bytes,
                    const uint32_t *lm_row_ids, uint32_t lm_n_rows,
                    int32_t *lm_scores_out, int *lm_pruned_out);

/* Element count and byte size of a buffer (verified plans only). */
uint64_t sbl_buf_elems(const struct sbl_buf_desc *b);
uint64_t sbl_buf_bytes(const struct sbl_buf_desc *b);

#endif /* SBL_PLAN_H */
