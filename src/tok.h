/* SPDX-License-Identifier: GPL-2.0-or-later */
/*
 * Embedded binary tokenizer and verdict metadata (SBTK v1).
 * Copyright (C) 2026 Nala Ginrut <roy@hardenedlinux.org>
 *
 * The package meta section may start with a fixed little-endian SBTK header.
 * All token ids, offsets and table ranges are validated at load time; after
 * sbl_tok_parse() accepts a meta section, tokenization uses only bounded
 * loops over the caller's text and the signed tables.
 */
#ifndef SBL_TOK_H
#define SBL_TOK_H

#include <stddef.h>
#include <stdint.h>

#define SBL_TOK_MAGIC 0x4b544253u /* "SBTK" */
#define SBL_TOK_VERSION 1u
#define SBL_TOK_HDR_BYTES 1120u

#define SBL_TOK_MAX_VOCAB 65536u
#define SBL_TOK_MAX_MERGES 65535u
#define SBL_TOK_MAX_SEQ 4096u
#define SBL_TOK_MAX_CLASSES 32u
#define SBL_TOK_MAX_NAME 31u
#define SBL_TOK_MAX_TOKEN 255u
#define SBL_TOK_ABSENT 0xffffffffu

#define SBL_TOK_WIN_FAIL_CLOSED 0u
#define SBL_TOK_WIN_KEEP_HEAD_TAIL 1u

/* A merge entry is four little-endian u32: left id, right id, merged id and
 * the original merge rank. Entries are sorted by (left, right). */
#define SBL_TOK_MERGE_BYTES 16u

/* Reserved scratch for the fixed window and sbl_eval_text's token buffer.
 * sbl_query_mem() adds this when the package carries a tokenizer. */
#define SBL_TOK_EVAL_RESERVE (64u * 1024u)

struct sbl_tok_meta {
  uint8_t valid;
  uint8_t window_policy;
  uint16_t pad_field;
  uint32_t vocab_size;
  uint32_t n_merges;
  uint32_t seq_len;
  uint32_t pad_id;
  uint32_t bos_id;
  uint32_t eos_id;
  uint32_t head_keep;
  uint32_t n_classes;
  uint32_t conf_min;
  uint32_t conf_max;
  uint32_t conf_mul;
  uint32_t conf_shift;
  const uint8_t *vocab;
  uint32_t vocab_len;
  const uint8_t *merges;
  uint32_t merges_len;
  const uint8_t *verdict;
  uint32_t verdict_len;
  const uint8_t *class_blob;
  uint32_t class_blob_len;
  const uint8_t *calib;
  uint32_t calib_len;
  const uint8_t *class_name[SBL_TOK_MAX_CLASSES];
  uint8_t class_name_len[SBL_TOK_MAX_CLASSES];
  uint32_t byte_map[256];
};

/* Parse and fully validate the SBTK meta section.  The struct points into
 * meta and remains valid while it does.  Returns SBL_OK or SBL_E_FORMAT. */
int sbl_tok_parse(struct sbl_tok_meta *t, const uint8_t *meta, uint32_t len);

/* Byte-level BPE tokenization with no windowing or padding.  One output slot
 * per input byte is required (max_ids >= len); ids must not alias text.
 * Returns SBL_OK, SBL_E_ARG or SBL_E_MEM. */
int sbl_tok_tokenize(const struct sbl_tok_meta *t, const char *text, size_t len,
                     uint32_t *ids, size_t max_ids, size_t *n_ids);

/* Apply the model's window policy into win[0..seq_len).  Validates ids. */
int sbl_tok_make_window(const struct sbl_tok_meta *t, const uint32_t *ids,
                        size_t n_ids, uint32_t *win, uint32_t *truncated);

/* Canonical verdict S-expression.  Returns bytes written excluding NUL, or
 * SBL_E_ARG / SBL_E_MEM / SBL_E_FORMAT. */
int sbl_tok_format_verdict(const struct sbl_tok_meta *t,
                           const int32_t *scores, uint32_t eval_flags,
                           char *buf, size_t cap);

#endif /* SBL_TOK_H */
