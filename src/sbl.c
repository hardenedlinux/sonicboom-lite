/* SPDX-License-Identifier: GPL-2.0-or-later */
/*
 * Public API: package check, load, choose.
 * Copyright (C) 2026 Nala Ginrut <roy@hardenedlinux.org>
 */
#include "../include/sbl.h"
#include "blake2s.h"
#include "kern.h"
#include "pkg.h"
#include "plan.h"
#include "spx_b2s.h"

_Static_assert(sizeof(struct sbl_pkg_hdr) == 64, "package header layout");

#define SBL_MODEL_MAGIC 0x4c444f4du /* "MODL" */

struct sbl_model {
  uint32_t magic;
  uint32_t pkg_len;
  uint64_t cpu_caps;
  uint8_t pkg_hash[32];
  struct sbl_plan plan;
  /* followed by: verifier workspace, then the package copy (8-aligned) */
};

static size_t align8(size_t x) { return (x + 7u) & ~(size_t)7u; }

static int read_hdr(const uint8_t *pkg, size_t len, struct sbl_pkg_hdr *h) {
  const uint8_t *s = pkg;
  uint8_t *d = (uint8_t *)h;
  if (!pkg || len < sizeof(*h) + SBL_SIG_BYTES || len > 0x7fffffffu)
    return SBL_E_FORMAT;
  for (size_t i = 0; i < sizeof(*h); i++) d[i] = s[i];
  if (h->magic != SBL_PKG_MAGIC) return SBL_E_FORMAT;
  if (h->fmt_version != SBL_PKG_VERSION || h->abi_version != SBL_ABI_VERSION)
    return SBL_E_VERSION;
  return SBL_OK;
}

static int section_ok(uint32_t off, uint32_t n, size_t body) {
  if (off % 8 != 0 || off < sizeof(struct sbl_pkg_hdr)) return 0;
  return (uint64_t)off + n <= body;
}

static int overlap(uint32_t a, uint32_t an, uint32_t b, uint32_t bn) {
  return an && bn && a < (uint64_t)b + bn && b < (uint64_t)a + an;
}

static uint32_t ws_words_from_hdr(const uint8_t *pkg, const struct sbl_pkg_hdr *h,
                                  size_t len) {
  /* The plan header sits at plan_off; read n_buf without trusting more. */
  uint32_t n_buf;
  const uint8_t *q;
  if (!section_ok(h->plan_off, h->plan_len, len - SBL_SIG_BYTES) ||
      h->plan_len < 32)
    return 0;
  q = pkg + h->plan_off + 8;
  n_buf = (uint32_t)q[0] | ((uint32_t)q[1] << 8) | ((uint32_t)q[2] << 16) |
          ((uint32_t)q[3] << 24);
  if (n_buf > SBL_MAX_BUF) return 0;
  return 2u * n_buf;
}

int sbl_query_mem(const uint8_t *pkg, size_t len, size_t *model_mem,
                  size_t *scratch_mem) {
  struct sbl_pkg_hdr h;
  uint32_t ws;
  int rc = read_hdr(pkg, len, &h);
  if (rc) return rc;
  if (!model_mem || !scratch_mem) return SBL_E_ARG;
  ws = ws_words_from_hdr(pkg, &h, len);
  if (ws == 0) return SBL_E_FORMAT;
  *model_mem = align8(sizeof(struct sbl_model)) + align8((size_t)ws * 4u) +
               align8(len) + 8u /* base alignment slack */;
  *scratch_mem = (size_t)h.scratch_mem + 8u;
  return SBL_OK;
}

int sbl_load(sbl_model **out, const uint8_t *pkg, size_t len,
             const uint8_t pubkey[32], uint64_t cpu_caps, sbl_arena model_mem) {
  struct sbl_pkg_hdr h;
  struct sbl_model *m;
  uint8_t *base, *copy;
  int32_t *ws;
  uint32_t ws_words;
  size_t need, body;
  int rc;

  if (!out || !pubkey || !model_mem.base) return SBL_E_ARG;
  *out = 0;
  if (!sbl_simd_caps_available(cpu_caps)) return SBL_E_CPU;
  rc = read_hdr(pkg, len, &h);
  if (rc) return rc;
  ws_words = ws_words_from_hdr(pkg, &h, len);
  if (ws_words == 0) return SBL_E_FORMAT;
  need = align8(sizeof(struct sbl_model)) + align8((size_t)ws_words * 4u) +
         align8(len);
  base = (uint8_t *)(((uintptr_t)model_mem.base + 7u) & ~(uintptr_t)7u);
  if ((size_t)(base - model_mem.base) + need > model_mem.size) return SBL_E_MEM;

  m = (struct sbl_model *)(void *)base;
  ws = (int32_t *)(void *)(base + align8(sizeof(struct sbl_model)));
  copy = base + align8(sizeof(struct sbl_model)) + align8((size_t)ws_words * 4u);

  /* Copy first, then check only the copy: the caller's buffer may change
   * under us (another thread, or user memory in the kernel). */
  for (size_t i = 0; i < len; i++) copy[i] = pkg[i];
  rc = read_hdr(copy, len, &h);
  if (rc) return rc;
  if ((uint32_t)ws_words != ws_words_from_hdr(copy, &h, len)) return SBL_E_FORMAT;

  body = len - SBL_SIG_BYTES;
  if (h.flags != 0) return SBL_E_FORMAT;
  for (int i = 0; i < 6; i++)
    if (h.reserved[i] != 0) return SBL_E_FORMAT;
  if (!section_ok(h.plan_off, h.plan_len, body) ||
      !section_ok(h.data_off, h.data_len, body) ||
      (h.meta_len && !section_ok(h.meta_off, h.meta_len, body)))
    return SBL_E_FORMAT;
  if (overlap(h.plan_off, h.plan_len, h.data_off, h.data_len) ||
      overlap(h.plan_off, h.plan_len, h.meta_off, h.meta_len) ||
      overlap(h.data_off, h.data_len, h.meta_off, h.meta_len))
    return SBL_E_FORMAT;

  /* Post-quantum SPHINCS+-BLAKE2s-128s signature over BLAKE2s-256(body). */
  if (sbl_blake2s(m->pkg_hash, 32, 0, 0, copy, body)) return SBL_E_FORMAT;
  if (sbl_spx_verify(m->pkg_hash, 32, copy + body, pubkey) != 0)
    return SBL_E_SIG;

  rc = sbl_plan_verify(&m->plan, copy + h.plan_off, h.plan_len,
                       h.data_len ? copy + h.data_off : copy, h.data_len, ws,
                       ws_words);
  if (rc) return rc;
  if (m->plan.hdr->arena_bytes != h.scratch_mem) return SBL_E_PLAN;

  m->pkg_len = (uint32_t)len;
  m->cpu_caps = cpu_caps;
  m->magic = SBL_MODEL_MAGIC;
  *out = m;
  return SBL_OK;
}

static uint32_t elem_size(uint8_t dt) {
  switch (dt) {
  case SBL_I8:
  case SBL_U8: return 1u;
  case SBL_U16:
  case SBL_I16: return 2u;
  case SBL_I32:
  case SBL_U32: return 4u;
  default: return 0u;
  }
}

/* The caller's tensor must match the plan's input buffer exactly. */
static int match_input(const sbl_tensor *t, const struct sbl_buf_desc *b,
                       size_t *bytes) {
  uint64_t n = 1;
  if (!t || !t->data || t->dtype != b->dtype || t->rank != b->rank)
    return SBL_E_INPUT;
  for (uint32_t i = 0; i < 4; i++) {
    uint32_t d = i < t->rank ? t->shape[i] : 1u;
    if (d != b->shape[i]) return SBL_E_INPUT;
    n *= d;
  }
  *bytes = (size_t)(n * elem_size(t->dtype));
  return SBL_OK;
}

int sbl_choose(const sbl_model *m, const sbl_tensor *context,
               const sbl_options *opts, sbl_arena scratch, sbl_result *out) {
  const struct sbl_plan *p;
  const struct sbl_plan_hdr *h;
  const struct sbl_buf_desc *ob;
  const int32_t *scores;
  uint8_t *arena;
  size_t b0, b1;
  int rc;

  if (!m || m->magic != SBL_MODEL_MAGIC || !opts || !out || !out->scores ||
      opts->n_options == 0 || !scratch.base)
    return SBL_E_ARG;
  p = &m->plan;
  h = p->hdr;
  ob = &p->buf[h->output];
  arena = (uint8_t *)(((uintptr_t)scratch.base + 7u) & ~(uintptr_t)7u);
  if ((size_t)(arena - scratch.base) + h->arena_bytes > scratch.size)
    return SBL_E_MEM;
  scores = (const int32_t *)(const void *)(arena + ob->offset);
  rc = match_input(context, &p->buf[h->input0], &b0);
  if (rc) return rc;

  if (h->input1 == SBL_NO_BUF) {
    /* Dual encoder / classifier: one run, with optional runtime K-row pruning
     * when the final op is an unpruned LMHEAD_I32. */
    int pruned = 0;
    if (opts->option_inputs) return SBL_E_ARG;
    if (!opts->option_ids && opts->n_options != ob->shape[0]) return SBL_E_ARG;
    if (opts->option_ids) {
      for (uint32_t i = 0; i < opts->n_options; i++)
        if (opts->option_ids[i] >= ob->shape[0]) return SBL_E_ARG;
    }
    rc = sbl_plan_run_ex(p, m->cpu_caps, arena, h->arena_bytes, context->data,
                         b0, 0, 0, opts->option_ids, opts->n_options,
                         out->scores, &pruned);
    if (rc) return rc;
    if (!pruned) {
      for (uint32_t i = 0; i < opts->n_options; i++) {
        uint32_t id = opts->option_ids ? opts->option_ids[i] : i;
        out->scores[i] = scores[id];
      }
    }
  } else {
    /* Cross encoder: one run per option, a single score each. */
    if (!opts->option_inputs || opts->option_ids || ob->shape[0] != 1)
      return SBL_E_ARG;
    for (uint32_t i = 0; i < opts->n_options; i++) {
      rc = match_input(&opts->option_inputs[i], &p->buf[h->input1], &b1);
      if (rc) return rc;
      rc = sbl_plan_run_ex(p, m->cpu_caps, arena, h->arena_bytes, context->data,
                           b0, opts->option_inputs[i].data, b1, 0, 0, 0, 0);
      if (rc) return rc;
      out->scores[i] = scores[0];
    }
  }

  /* Argmax; ties go to the lowest index. */
  out->choice = 0;
  for (uint32_t i = 1; i < opts->n_options; i++)
    if (out->scores[i] > out->scores[out->choice]) out->choice = i;
  for (int i = 0; i < 32; i++) out->pkg_hash[i] = m->pkg_hash[i];
  return SBL_OK;
}

uint64_t sbl_cost(const sbl_model *m) {
  if (!m || m->magic != SBL_MODEL_MAGIC) return 0;
  return m->plan.cost;
}
