/* SPDX-License-Identifier: GPL-2.0-or-later */
/*
 * sonicboom-lite (sbl): a verified, integer-only executor for small models.
 *
 * Copyright (C) 2026 Nala Ginrut <roy@hardenedlinux.org>
 *
 * Freestanding C11: no libc, no floating point, no allocation, no global
 * mutable state. All memory comes from the caller. Safe to call from atomic
 * context (scalar path).
 */
#ifndef SBL_H
#define SBL_H

#include <stddef.h>
#include <stdint.h>

#define SBL_ABI_VERSION 1u

/* Error codes: a fixed enum, no strings. 0 is success. */
enum sbl_err {
  SBL_OK = 0,
  SBL_E_ARG = -1,       /* bad argument from the caller */
  SBL_E_MEM = -2,       /* the arena the caller passed is too small */
  SBL_E_FORMAT = -3,    /* malformed package header or sections */
  SBL_E_VERSION = -4,   /* unsupported package format or ABI version */
  SBL_E_SIG = -5,       /* signature does not verify */
  SBL_E_PLAN = -6,      /* the plan failed verification */
  SBL_E_INPUT = -7,     /* input shape/dtype mismatch or out-of-range id */
  SBL_E_CPU = -8        /* requested CPU path not available in this build */
};

/* Tensor element types. */
enum sbl_dtype {
  SBL_I8 = 1,
  SBL_I32 = 2,
  SBL_U16 = 3, /* 16-bit token ids */
  SBL_U32 = 4, /* 32-bit token ids (e.g. 152k vocab) and row indices */
  SBL_I16 = 5, /* Q1.14 RoPE tables, int16 SiLU LUTs */
  SBL_U8 = 6   /* packed quantized weight blocks (Q4G32 / Q8G32) */
};

/* CPU feature bits passed by the caller (sbl never probes the CPU). */
#define SBL_CPU_SCALAR 0ull       /* always available */
#define SBL_CPU_AVX2 (1ull << 0)  /* x86-64 AVX2 bit-identical path */
#define SBL_CPU_AVX_VNNI (1ull << 1) /* x86-64 AVX-VNNI (VPDPBUSD) path */

typedef struct {
  uint8_t *base;
  size_t size;
} sbl_arena;

typedef struct sbl_model sbl_model; /* opaque, lives in caller memory */

typedef struct {
  uint8_t dtype;
  uint8_t rank;
  uint32_t shape[4];
  const void *data;
} sbl_tensor;

typedef struct {
  uint32_t n_options;
  const uint32_t *option_ids;      /* dual encoder: indices into the plan's
                                      score vector; NULL = all scores */
  const sbl_tensor *option_inputs; /* cross encoder: one second input per
                                      option; NULL for dual encoder */
} sbl_options;

typedef struct {
  uint32_t choice;     /* index into the requested options */
  int32_t *scores;     /* caller-provided, length n_options */
  uint8_t pkg_hash[32];
} sbl_result;

/* 1. Read the header only: how much memory load and one call need. */
int sbl_query_mem(const uint8_t *pkg, size_t len, size_t *model_mem,
                  size_t *scratch_mem);

/* 2. Copy the package into model_mem, then (on the copy) check the
 *    signature and verify the plan. The caller's buffer may be released or
 *    modified afterwards: nothing points into it. */
int sbl_load(sbl_model **out, const uint8_t *pkg, size_t len,
             const uint8_t pubkey[32], uint64_t cpu_caps,
             sbl_arena model_mem);

/* 3. One choice. The model is read-only; concurrent calls are safe as long
 *    as each caller uses its own scratch. */
int sbl_choose(const sbl_model *m, const sbl_tensor *context,
               const sbl_options *opts, sbl_arena scratch, sbl_result *out);

/* Embedded tokenizer / structured verdict support (SBTK meta, format v1).
 *
 * A package may carry a signed binary tokenizer and an 11-class verdict head.
 * sbl_query_mem() includes a fixed scratch reserve for the window and token
 * buffer when the package has meta; sbl_eval_text() returns SBL_E_MEM if the
 * caller's scratch cannot hold the input.  sbl_tokenize() is pure: it applies
 * no windowing or padding.  sbl_eval_ids() applies the packaged window policy
 * (left pad; keep_head_tail on overflow; fail_closed rejects overflow), runs
 * one fixed-window forward, and sets SBL_EVAL_F_TRUNCATED when the input was
 * truncated.  Both are deterministic and use the signed tables only.
 *
 * sbl_format_verdict() writes
 *   (verdict (v 1) (attack #t|#f) (category <name>) (conf <50..100>)
 *    (truncated #t|#f))
 * and returns the byte count excluding the NUL, or SBL_E_MEM if cap is too
 * small.  out->scores must have room for the packaged class count (typically
 * 11); out->choice receives its argmax (ties to the lowest index). */
#define SBL_HAS_EVAL_TEXT 1u
#define SBL_EVAL_F_TRUNCATED (1u << 0)

int sbl_has_tokenizer(const sbl_model *m);
int sbl_tokenize(const sbl_model *m, const char *text, size_t len,
                 uint32_t *ids, size_t max_ids, size_t *n_ids);
int sbl_eval_ids(const sbl_model *m, const uint32_t *ids, size_t n_ids,
                 sbl_arena scratch, sbl_result *out, uint32_t *out_flags);
int sbl_eval_text(const sbl_model *m, const char *text, size_t len,
                  sbl_arena scratch, sbl_result *out, uint32_t *out_flags);
int sbl_format_verdict(const sbl_model *m, const sbl_result *res,
                       uint32_t eval_flags, char *buf, size_t cap);

/* Worst-case multiply-accumulates of one plan run (per option for a cross
 *    encoder), so a caller can decide whether it may run synchronously. */
uint64_t sbl_cost(const sbl_model *m);

#endif /* SBL_H */
