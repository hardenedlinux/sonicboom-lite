/* SPDX-License-Identifier: GPL-2.0-or-later */
/*
 * Plan verifier and executor.
 * Copyright (C) 2026 Nala Ginrut <roy@hardenedlinux.org>
 *
 * The verifier is the safety argument: after it accepts a plan, the
 * executor performs no out-of-bounds access and no arithmetic overflow for
 * any input bytes. Rejecting is always safe; when in doubt, reject.
 */
#include "plan.h"
#include "kern.h"
#include "../include/sbl.h"

_Static_assert(sizeof(struct sbl_plan_hdr) == 32, "plan header layout");
_Static_assert(sizeof(struct sbl_buf_desc) == 32, "buffer desc layout");
_Static_assert(sizeof(struct sbl_op_desc) == 48, "op desc layout");

static uint32_t dtype_size(uint8_t dt) {
  switch (dt) {
  case SBL_I8:
  case SBL_U8: return 1;
  case SBL_U16:
  case SBL_I16: return 2;
  case SBL_I32:
  case SBL_U32: return 4;
  default: return 0;
  }
}

uint64_t sbl_buf_elems(const struct sbl_buf_desc *b) {
  return (uint64_t)b->shape[0] * b->shape[1] * b->shape[2] * b->shape[3];
}

uint64_t sbl_buf_bytes(const struct sbl_buf_desc *b) {
  return sbl_buf_elems(b) * dtype_size(b->dtype);
}

/* Logical 2-D view: rows = product of all dims but the last of the rank. */
static uint32_t last_dim(const struct sbl_buf_desc *b) {
  return b->shape[b->rank - 1];
}
static uint64_t rows(const struct sbl_buf_desc *b) {
  return sbl_buf_elems(b) / last_dim(b);
}

static int verify_buffer(const struct sbl_buf_desc *b, uint32_t arena_bytes,
                         uint32_t data_len) {
  uint32_t sz = dtype_size(b->dtype);
  uint64_t elems = 1, bytes;
  if (sz == 0 || b->rank < 1 || b->rank > 4) return -1;
  if (b->kind != SBL_BUF_ARENA && b->kind != SBL_BUF_CONST) return -1;
  if (b->pad != 0 || b->reserved[0] != 0 || b->reserved[1] != 0) return -1;
  for (uint32_t i = 0; i < 4; i++) {
    if (b->shape[i] == 0) return -1;
    if (i >= b->rank && b->shape[i] != 1) return -1;
    elems *= b->shape[i];
    if (elems > (1ull << 31)) return -1;
  }
  bytes = elems * sz;
  if (b->offset % 4 != 0) return -1;
  if (b->kind == SBL_BUF_ARENA) {
    if ((uint64_t)b->offset + bytes > arena_bytes) return -1;
  } else {
    if ((uint64_t)b->offset + bytes > data_len) return -1;
  }
  return 0;
}

#define BUF(id) (&p->buf[(id)])
#define IS(id, dt) (BUF(id)->dtype == (dt))

/* Constant tables read at verification time (consts are immutable after
 * load, so checking them once is enough). */
static const int32_t *cdata32(const struct sbl_plan *p, uint32_t id) {
  return (const int32_t *)(const void *)(p->data + BUF(id)->offset);
}

static int is_const(const struct sbl_plan *p, uint32_t id) {
  return BUF(id)->kind == SBL_BUF_CONST;
}

static int check_matmul(const struct sbl_plan *p, const struct sbl_op_desc *o,
                        int rq, uint64_t *cost) {
  uint32_t a = o->in[0], w = o->in[1], bias = o->in[2], out = o->out;
  uint32_t M, N, K;
  if (!IS(a, SBL_I8) || !IS(w, SBL_I8)) return -1;
  if (BUF(w)->rank != 2) return -1;
  K = last_dim(BUF(a));
  if (BUF(w)->shape[1] != K || K > SBL_MAX_K) return -1;
  N = BUF(w)->shape[0];
  if (rows(BUF(a)) > UINT32_MAX) return -1;
  M = (uint32_t)rows(BUF(a));
  if (!IS(out, rq ? SBL_I8 : SBL_I32)) return -1;
  if (last_dim(BUF(out)) != N || rows(BUF(out)) != M) return -1;
  /* Bias: |bias| + K * 2^14 must stay within int32. */
  if (bias != SBL_NO_BUF) {
    const int32_t *bt;
    int64_t lim = (int64_t)INT32_MAX - (int64_t)K * 16384;
    if (!IS(bias, SBL_I32) || BUF(bias)->rank != 1 ||
        BUF(bias)->shape[0] != N || !is_const(p, bias))
      return -1;
    bt = cdata32(p, bias);
    for (uint32_t i = 0; i < N; i++)
      if (bt[i] > lim || bt[i] < -lim) return -1;
  }
  if (rq) {
    uint32_t mt = o->in[3], st = o->in[4];
    if ((mt == SBL_NO_BUF) != (st == SBL_NO_BUF)) return -1;
    if (mt == SBL_NO_BUF) {
      if (o->p[0] < (1 << 30) || o->p[1] < 0 || o->p[1] > 31) return -1;
    } else {
      const int32_t *m, *s;
      if (!IS(mt, SBL_I32) || !IS(st, SBL_I32) || !is_const(p, mt) ||
          !is_const(p, st) || sbl_buf_elems(BUF(mt)) != N ||
          sbl_buf_elems(BUF(st)) != N)
        return -1;
      m = cdata32(p, mt);
      s = cdata32(p, st);
      for (uint32_t i = 0; i < N; i++)
        if (m[i] < (1 << 30) || s[i] < 0 || s[i] > 31) return -1;
    }
    if (o->p[2] != 0 && o->p[2] != 1) return -1;
  } else {
    for (uint32_t i = 3; i < SBL_MAX_IN; i++)
      if (o->in[i] != SBL_NO_BUF) return -1;
  }
  *cost += (uint64_t)M * N * K;
  return 0;
}

static int same_shape(const struct sbl_buf_desc *x, const struct sbl_buf_desc *y) {
  if (x->rank != y->rank) return 0;
  for (uint32_t i = 0; i < 4; i++)
    if (x->shape[i] != y->shape[i]) return 0;
  return 1;
}

static int check_qg32_matmul(const struct sbl_plan *p,
                             const struct sbl_op_desc *o, uint32_t blk_bytes,
                             int is_lmhead, uint64_t *cost) {
  uint32_t a = o->in[0], w = o->in[1], bias = o->in[2], st = o->in[3];
  uint32_t out = o->out;
  uint32_t K = (uint32_t)o->p[2], N, M, n_groups;
  if (!IS(a, SBL_I8) || !IS(w, SBL_U8) || !is_const(p, w)) return -1;
  if (BUF(w)->rank != 2) return -1;
  if (o->p[2] <= 0 || (K % SBL_GROUP_SIZE) != 0 || K > 65536u) return -1;
  if (last_dim(BUF(a)) != K) return -1;
  n_groups = K / SBL_GROUP_SIZE;
  if (BUF(w)->shape[1] != n_groups * blk_bytes) return -1;
  N = BUF(w)->shape[0];
  if (rows(BUF(a)) > UINT32_MAX || rows(BUF(a)) == 0) return -1;
  M = (uint32_t)rows(BUF(a));
  if (o->p[0] < 0 || o->p[0] > 62) return -1;
  if (o->p[1] < 0 || o->p[1] > 24) return -1;

  if (bias != SBL_NO_BUF) {
    if (!IS(bias, SBL_I32) || BUF(bias)->rank != 1 ||
        BUF(bias)->shape[0] != N || !is_const(p, bias))
      return -1;
  }
  if (st != SBL_NO_BUF) {
    const int32_t *sv;
    if (!IS(st, SBL_I32) || BUF(st)->rank != 1 || BUF(st)->shape[0] != N ||
        !is_const(p, st))
      return -1;
    sv = cdata32(p, st);
    for (uint32_t i = 0; i < N; i++)
      if (sv[i] < 0 || sv[i] > 62) return -1;
  }

  if (!is_lmhead) {
    if (!IS(out, SBL_I8) || last_dim(BUF(out)) != N || rows(BUF(out)) != M)
      return -1;
    *cost += (uint64_t)M * N * K;
  } else {
    uint32_t rids = o->in[4], n_out;
    if (!IS(out, SBL_I32) || BUF(out)->rank != 1) return -1;
    n_out = BUF(out)->shape[0];
    if (rids != SBL_NO_BUF) {
      const uint32_t *rv;
      if (!IS(rids, SBL_U32) || BUF(rids)->rank != 1 ||
          BUF(rids)->shape[0] != n_out || !is_const(p, rids))
        return -1;
      rv = (const uint32_t *)(const void *)(p->data + BUF(rids)->offset);
      for (uint32_t i = 0; i < n_out; i++)
        if (rv[i] >= N) return -1;
    } else if (n_out != N) {
      return -1;
    }
    *cost += (uint64_t)n_out * K;
  }
  return 0;
}

static int check_op(const struct sbl_plan *p, const struct sbl_op_desc *o,
                    uint64_t *cost) {
  uint32_t x = o->in[0], out = o->out;
  switch (o->opcode) {
  case SBL_OP_MATMUL_RQ:
    if (o->n_in != 5) return -1;
    return check_matmul(p, o, 1, cost);
  case SBL_OP_MATMUL_I32:
    if (o->n_in != 3) return -1;
    return check_matmul(p, o, 0, cost);
  case SBL_OP_ADD_RQ: {
    uint32_t y = o->in[1];
    if (o->n_in != 2 || !IS(x, SBL_I8) || !IS(y, SBL_I8) || !IS(out, SBL_I8))
      return -1;
    if (!same_shape(BUF(x), BUF(y)) || !same_shape(BUF(x), BUF(out))) return -1;
    if (o->p[2] < 0 || o->p[2] > 62) return -1;
    *cost += sbl_buf_elems(BUF(x));
    return 0;
  }
  case SBL_OP_LUT8: {
    uint32_t t = o->in[1];
    if (o->n_in != 2 || !IS(x, SBL_I8) || !IS(out, SBL_I8) || !IS(t, SBL_I8))
      return -1;
    if (!is_const(p, t) || sbl_buf_elems(BUF(t)) != 256) return -1;
    if (!same_shape(BUF(x), BUF(out))) return -1;
    *cost += sbl_buf_elems(BUF(x));
    return 0;
  }
  case SBL_OP_SOFTMAX: {
    uint32_t t = o->in[1];
    const int32_t *e;
    if (o->n_in != 2 || !IS(x, SBL_I8) || !IS(out, SBL_I8) || !IS(t, SBL_I32))
      return -1;
    if (!is_const(p, t) || sbl_buf_elems(BUF(t)) != 256) return -1;
    if (!same_shape(BUF(x), BUF(out))) return -1;
    if (last_dim(BUF(x)) > 32767) return -1;
    e = cdata32(p, t);
    if (e[0] < 1) return -1;
    for (uint32_t i = 0; i < 256; i++)
      if (e[i] < 0 || e[i] > 65536) return -1;
    *cost += 3 * sbl_buf_elems(BUF(x));
    return 0;
  }
  case SBL_OP_LAYERNORM: {
    uint32_t g = o->in[1], b = o->in[2], L;
    const int32_t *gt;
    if (o->n_in != 3 || !IS(x, SBL_I8) || !IS(out, SBL_I8) || !IS(g, SBL_I32) ||
        !IS(b, SBL_I32))
      return -1;
    if (!same_shape(BUF(x), BUF(out))) return -1;
    L = last_dim(BUF(x));
    if (L > 65535) return -1;
    if (!is_const(p, g) || !is_const(p, b) || sbl_buf_elems(BUF(g)) != L ||
        sbl_buf_elems(BUF(b)) != L)
      return -1;
    gt = cdata32(p, g);
    for (uint32_t i = 0; i < L; i++)
      if (gt[i] > (1 << 24) || gt[i] < -(1 << 24)) return -1;
    if (o->p[0] < 0 || o->p[0] > 62) return -1;
    *cost += 3 * sbl_buf_elems(BUF(x));
    return 0;
  }
  case SBL_OP_GATHER: {
    uint32_t t = o->in[1];
    if (o->n_in != 2 || (!IS(x, SBL_U16) && !IS(x, SBL_U32)) ||
        !IS(t, SBL_I8) || !IS(out, SBL_I8))
      return -1;
    if (BUF(x)->rank != 1 || BUF(t)->rank != 2 || BUF(out)->rank != 2) return -1;
    if (BUF(out)->shape[0] != BUF(x)->shape[0] ||
        BUF(out)->shape[1] != BUF(t)->shape[1])
      return -1;
    *cost += sbl_buf_elems(BUF(out));
    return 0;
  }
  case SBL_OP_MEANPOOL:
    if (o->n_in != 1 || !IS(x, SBL_I8) || !IS(out, SBL_I8)) return -1;
    if (BUF(x)->rank != 2 || BUF(out)->rank != 1 ||
        BUF(out)->shape[0] != BUF(x)->shape[1])
      return -1;
    *cost += sbl_buf_elems(BUF(x));
    return 0;
  case SBL_OP_TRANSPOSE:
    if (o->n_in != 1 || !IS(x, SBL_I8) || !IS(out, SBL_I8)) return -1;
    if (BUF(x)->rank != 2 || BUF(out)->rank != 2 ||
        BUF(out)->shape[0] != BUF(x)->shape[1] ||
        BUF(out)->shape[1] != BUF(x)->shape[0])
      return -1;
    *cost += sbl_buf_elems(BUF(x));
    return 0;
  case SBL_OP_RMSNORM: {
    uint32_t g = o->in[1], L;
    const int32_t *gt;
    if (o->n_in != 2 || !IS(x, SBL_I8) || !IS(out, SBL_I8) || !IS(g, SBL_I32))
      return -1;
    if (!same_shape(BUF(x), BUF(out))) return -1;
    L = last_dim(BUF(x));
    if (L > 65535u || !is_const(p, g) || sbl_buf_elems(BUF(g)) != L) return -1;
    gt = cdata32(p, g);
    for (uint32_t i = 0; i < L; i++)
      if (gt[i] > (1 << 24) || gt[i] < -(1 << 24)) return -1;
    if (o->p[0] < 0 || o->p[0] > 62 || o->p[1] < 0 || o->p[1] > (1 << 20))
      return -1;
    *cost += 2 * sbl_buf_elems(BUF(x));
    return 0;
  }
  case SBL_OP_ROPE_NEOX: {
    uint32_t ct = o->in[1], st = o->in[2];
    uint32_t T, H, D, pos_off;
    if (o->n_in != 3 || !IS(x, SBL_I8) || !IS(out, SBL_I8) || !IS(ct, SBL_I16) ||
        !IS(st, SBL_I16))
      return -1;
    if (BUF(x)->rank != 2 || !same_shape(BUF(x), BUF(out))) return -1;
    if (!is_const(p, ct) || !is_const(p, st) || BUF(ct)->rank != 2 ||
        BUF(st)->rank != 2 || !same_shape(BUF(ct), BUF(st)))
      return -1;
    if (o->p[0] <= 0 || o->p[1] < 2 || o->p[2] < 0) return -1;
    T = BUF(x)->shape[0];
    H = (uint32_t)o->p[0];
    D = (uint32_t)o->p[1];
    pos_off = (uint32_t)o->p[2];
    if ((D & 1u) != 0 || D > SBL_MAX_HEAD_DIM || (uint64_t)H * D != BUF(x)->shape[1])
      return -1;
    if (BUF(ct)->shape[1] != D / 2u || (uint64_t)pos_off + T > BUF(ct)->shape[0])
      return -1;
    *cost += sbl_buf_elems(BUF(x));
    return 0;
  }
  case SBL_OP_SWIGLU_RQ: {
    uint32_t up = o->in[1], lut = o->in[2];
    if (o->n_in != 3 || !IS(x, SBL_I8) || !IS(up, SBL_I8) || !IS(out, SBL_I8) ||
        !IS(lut, SBL_I16))
      return -1;
    if (!same_shape(BUF(x), BUF(up)) || !same_shape(BUF(x), BUF(out))) return -1;
    if (!is_const(p, lut) || sbl_buf_elems(BUF(lut)) != 256u) return -1;
    if (o->p[0] < 0 || o->p[0] > 62) return -1;
    *cost += 2 * sbl_buf_elems(BUF(x));
    return 0;
  }
  case SBL_OP_GQA_CAUSAL_ATTN: {
    uint32_t kb = o->in[1], vb = o->in[2], et = o->in[3];
    uint32_t T, Hq, Hkv, D;
    const int32_t *e;
    if (o->n_in != 4 || !IS(x, SBL_I8) || !IS(kb, SBL_I8) || !IS(vb, SBL_I8) ||
        !IS(et, SBL_I32) || !IS(out, SBL_I8))
      return -1;
    if (BUF(x)->rank != 2 || BUF(kb)->rank != 2 || BUF(vb)->rank != 2 ||
        !same_shape(BUF(x), BUF(out)) || !same_shape(BUF(kb), BUF(vb)))
      return -1;
    if (o->p[0] <= 0 || o->p[1] <= 0 || o->p[2] <= 0 || o->p[3] < 0 ||
        o->p[3] > 31)
      return -1;
    T = BUF(x)->shape[0];
    Hq = (uint32_t)o->p[0];
    Hkv = (uint32_t)o->p[1];
    D = (uint32_t)o->p[2];
    if (T == 0 || T > SBL_MAX_ATTN_SEQ || D > SBL_MAX_HEAD_DIM) return -1;
    if ((Hq % Hkv) != 0 || BUF(kb)->shape[0] != T) return -1;
    if ((uint64_t)Hq * D != BUF(x)->shape[1] ||
        (uint64_t)Hkv * D != BUF(kb)->shape[1])
      return -1;
    if (!is_const(p, et) || sbl_buf_elems(BUF(et)) != 256u) return -1;
    e = cdata32(p, et);
    if (e[0] < 1) return -1;
    for (uint32_t i = 0; i < 256u; i++)
      if (e[i] < 0 || e[i] > 65536) return -1;
    *cost += (uint64_t)Hq * T * T * D;
    return 0;
  }
  case SBL_OP_Q4G32_MATMUL_RQ:
    if (o->n_in != 4) return -1;
    return check_qg32_matmul(p, o, SBL_Q4G32_BLK_BYTES, 0, cost);
  case SBL_OP_Q8G32_MATMUL_RQ:
    if (o->n_in != 4) return -1;
    return check_qg32_matmul(p, o, SBL_Q8G32_BLK_BYTES, 0, cost);
  case SBL_OP_Q4G32_LMHEAD_I32:
    if (o->n_in != 5) return -1;
    return check_qg32_matmul(p, o, SBL_Q4G32_BLK_BYTES, 1, cost);
  case SBL_OP_Q8G32_LMHEAD_I32:
    if (o->n_in != 5) return -1;
    return check_qg32_matmul(p, o, SBL_Q8G32_BLK_BYTES, 1, cost);
  default:
    return -1;
  }
}

uint32_t sbl_plan_ws_words(const uint8_t *plan, uint32_t plan_len) {
  const struct sbl_plan_hdr *h = (const struct sbl_plan_hdr *)(const void *)plan;
  if (!plan || plan_len < sizeof(*h) || h->n_buf > SBL_MAX_BUF) return 0;
  return 2u * h->n_buf;
}

int sbl_plan_verify(struct sbl_plan *out, const uint8_t *plan, uint32_t plan_len,
                    const uint8_t *data, uint32_t data_len, int32_t *ws,
                    uint32_t ws_words) {
  struct sbl_plan pl, *p = &pl;
  const struct sbl_plan_hdr *h;
  uint64_t need, cost = 0;

  if (!out || !plan || ((uintptr_t)plan % 8) != 0) return SBL_E_ARG;
  if (data_len && ((uintptr_t)data % 8) != 0) return SBL_E_ARG;
  if (plan_len < sizeof(*h)) return SBL_E_PLAN;
  h = (const struct sbl_plan_hdr *)(const void *)plan;
  if (h->magic != SBL_PLAN_MAGIC || h->version < 1u ||
      h->version > SBL_PLAN_VERSION || h->flags != 0)
    return SBL_E_PLAN;
  if (h->n_buf == 0 || h->n_buf > SBL_MAX_BUF || h->n_op == 0 ||
      h->n_op > SBL_MAX_OP)
    return SBL_E_PLAN;
  need = sizeof(*h) + (uint64_t)h->n_buf * sizeof(struct sbl_buf_desc) +
         (uint64_t)h->n_op * sizeof(struct sbl_op_desc);
  if (need != plan_len) return SBL_E_PLAN;

  p->hdr = h;
  p->buf = (const struct sbl_buf_desc *)(const void *)(plan + sizeof(*h));
  p->op = (const struct sbl_op_desc *)(const void *)(plan + sizeof(*h) +
                                                     (uint64_t)h->n_buf *
                                                         sizeof(struct sbl_buf_desc));
  p->data = data;
  p->data_len = data_len;

  for (uint32_t i = 0; i < h->n_buf; i++)
    if (verify_buffer(&p->buf[i], h->arena_bytes, data_len)) return SBL_E_PLAN;

  /* Inputs and output. */
  if (h->input0 >= h->n_buf || BUF(h->input0)->kind != SBL_BUF_ARENA)
    return SBL_E_PLAN;
  if (h->input1 != SBL_NO_BUF &&
      (h->input1 >= h->n_buf || h->input1 == h->input0 ||
       BUF(h->input1)->kind != SBL_BUF_ARENA))
    return SBL_E_PLAN;
  if (h->output >= h->n_buf || BUF(h->output)->kind != SBL_BUF_ARENA ||
      !IS(h->output, SBL_I32) || BUF(h->output)->rank != 1)
    return SBL_E_PLAN;

  /* Ops: ids in range, outputs are arena buffers, then per-op rules. */
  for (uint32_t i = 0; i < h->n_op; i++) {
    const struct sbl_op_desc *o = &p->op[i];
    if (o->n_out != 1 || o->n_in == 0 || o->n_in > SBL_MAX_IN) return SBL_E_PLAN;
    for (uint32_t j = 0; j < SBL_MAX_IN; j++) {
      if (j < o->n_in) {
        /* Optional matmul/lmhead inputs may be SBL_NO_BUF. */
        if (o->in[j] == SBL_NO_BUF) {
          int optional = (o->opcode == SBL_OP_MATMUL_RQ && j >= 2) ||
                         (o->opcode == SBL_OP_MATMUL_I32 && j == 2) ||
                         ((o->opcode == SBL_OP_Q4G32_MATMUL_RQ ||
                           o->opcode == SBL_OP_Q8G32_MATMUL_RQ ||
                           o->opcode == SBL_OP_Q4G32_LMHEAD_I32 ||
                           o->opcode == SBL_OP_Q8G32_LMHEAD_I32) &&
                          j >= 2);
          if (!optional) return SBL_E_PLAN;
        } else if (o->in[j] >= h->n_buf) {
          return SBL_E_PLAN;
        }
      } else if (o->in[j] != SBL_NO_BUF) {
        return SBL_E_PLAN;
      }
    }
    if (o->out >= h->n_buf || BUF(o->out)->kind != SBL_BUF_ARENA ||
        o->out == h->input0 || o->out == h->input1)
      return SBL_E_PLAN;
    if (check_op(p, o, &cost)) return SBL_E_PLAN;
  }

  /* Def-before-use and single definition, in op order. ws holds, per
   * buffer, the defining op (-1 = plan input, -2 = undefined) and the last
   * op that reads it. */
  if (!ws || ws_words < 2u * h->n_buf) return SBL_E_ARG;
  {
    int32_t *def = ws, *last = ws + h->n_buf;
    for (uint32_t i = 0; i < h->n_buf; i++) {
      def[i] = -2;
      last[i] = -2;
    }
    def[h->input0] = -1;
    if (h->input1 != SBL_NO_BUF) def[h->input1] = -1;
    for (uint32_t i = 0; i < h->n_op; i++) {
      const struct sbl_op_desc *o = &p->op[i];
      for (uint32_t j = 0; j < o->n_in; j++) {
        uint32_t id = o->in[j];
        if (id == SBL_NO_BUF || BUF(id)->kind == SBL_BUF_CONST) continue;
        if (def[id] == -2) return SBL_E_PLAN; /* read before written */
        last[id] = (int32_t)i;
      }
      if (def[o->out] != -2) return SBL_E_PLAN; /* written twice */
      def[o->out] = (int32_t)i;
    }
    if (def[h->output] < 0) return SBL_E_PLAN; /* scores must be computed */
    last[h->output] = (int32_t)h->n_op;

    /* No two arena buffers live at the same time may overlap. O(n_buf^2)
     * with n_buf <= 4096. */
    for (uint32_t a = 0; a < h->n_buf; a++) {
      int32_t da = def[a], la = last[a];
      uint64_t a0, a1;
      if (BUF(a)->kind != SBL_BUF_ARENA || da == -2) continue;
      if (la < da) la = da; /* defined, never read */
      a0 = BUF(a)->offset;
      a1 = a0 + sbl_buf_bytes(BUF(a));
      for (uint32_t b = a + 1; b < h->n_buf; b++) {
        int32_t db = def[b], lb = last[b];
        uint64_t b0, b1;
        if (BUF(b)->kind != SBL_BUF_ARENA || db == -2) continue;
        if (lb < db) lb = db;
        if (la < db || lb < da) continue; /* lifetimes disjoint */
        b0 = BUF(b)->offset;
        b1 = b0 + sbl_buf_bytes(BUF(b));
        if (a0 < b1 && b0 < a1) return SBL_E_PLAN;
      }
    }
  }

  p->cost = cost;
  *out = pl;
  return SBL_OK;
}

#define APTR(id) (arena + BUF(id)->offset)
#define CPTR(id) (p->data + BUF(id)->offset)
#define PTR(id) (BUF(id)->kind == SBL_BUF_CONST ? CPTR(id) : (const uint8_t *)APTR(id))
#define OPT32(id) ((id) == SBL_NO_BUF ? (const int32_t *)0 : (const int32_t *)(const void *)PTR(id))

static void copy_bytes(uint8_t *dst, const uint8_t *src, size_t n) {
  for (size_t i = 0; i < n; i++) dst[i] = src[i];
}

int sbl_plan_run_ex(const struct sbl_plan *p, uint64_t cpu_caps, uint8_t *arena,
                    size_t arena_size, const void *in0, size_t in0_bytes,
                    const void *in1, size_t in1_bytes,
                    const uint32_t *lm_row_ids, uint32_t lm_n_rows,
                    int32_t *lm_scores_out, int *lm_pruned_out) {
  const struct sbl_plan_hdr *h = p->hdr;
  if (lm_pruned_out) *lm_pruned_out = 0;
  if (!arena || arena_size < h->arena_bytes || ((uintptr_t)arena % 8) != 0)
    return SBL_E_MEM;
  if (!in0 || in0_bytes != sbl_buf_bytes(BUF(h->input0))) return SBL_E_INPUT;
  copy_bytes(APTR(h->input0), in0, in0_bytes);
  if (h->input1 != SBL_NO_BUF) {
    if (!in1 || in1_bytes != sbl_buf_bytes(BUF(h->input1))) return SBL_E_INPUT;
    copy_bytes(APTR(h->input1), in1, in1_bytes);
  }

  for (uint32_t i = 0; i < h->n_op; i++) {
    const struct sbl_op_desc *o = &p->op[i];
    const struct sbl_buf_desc *x = BUF(o->in[0]), *y = BUF(o->out);
    const int8_t *xi8 = (const int8_t *)(const void *)PTR(o->in[0]);
    switch (o->opcode) {
    case SBL_OP_MATMUL_RQ:
    case SBL_OP_MATMUL_I32: {
      const struct sbl_buf_desc *w = BUF(o->in[1]);
      uint32_t K = last_dim(x), N = w->shape[0], M = (uint32_t)rows(x);
      const int8_t *wi8 = (const int8_t *)(const void *)PTR(o->in[1]);
      if (o->opcode == SBL_OP_MATMUL_RQ)
        sbl_k_matmul_rq(xi8, wi8, OPT32(o->in[2]), OPT32(o->in[3]),
                        OPT32(o->in[4]), o->p[0], o->p[1], o->p[2], M, N, K,
                        (int8_t *)(void *)APTR(o->out));
      else
        sbl_k_matmul_i32(xi8, wi8, OPT32(o->in[2]), M, N, K,
                         (int32_t *)(void *)APTR(o->out));
      break;
    }
    case SBL_OP_ADD_RQ:
      sbl_k_add_rq(xi8, (const int8_t *)(const void *)PTR(o->in[1]), o->p[0],
                   o->p[1], o->p[2], (uint32_t)sbl_buf_elems(x),
                   (int8_t *)(void *)APTR(o->out));
      break;
    case SBL_OP_LUT8:
      sbl_k_lut8(xi8, (const int8_t *)(const void *)PTR(o->in[1]),
                 (uint32_t)sbl_buf_elems(x), (int8_t *)(void *)APTR(o->out));
      break;
    case SBL_OP_SOFTMAX:
      sbl_k_softmax(xi8, OPT32(o->in[1]), (uint32_t)rows(x), last_dim(x),
                    (int8_t *)(void *)APTR(o->out));
      break;
    case SBL_OP_LAYERNORM:
      sbl_k_layernorm(xi8, OPT32(o->in[1]), OPT32(o->in[2]), o->p[0],
                      (uint32_t)rows(x), last_dim(x),
                      (int8_t *)(void *)APTR(o->out));
      break;
    case SBL_OP_GATHER: {
      const struct sbl_buf_desc *t = BUF(o->in[1]);
      int rc = (x->dtype == SBL_U32)
                   ? sbl_k_gather_u32(
                         (const uint32_t *)(const void *)PTR(o->in[0]),
                         (const int8_t *)(const void *)PTR(o->in[1]),
                         x->shape[0], t->shape[0], t->shape[1],
                         (int8_t *)(void *)APTR(o->out))
                   : sbl_k_gather((const uint16_t *)(const void *)PTR(o->in[0]),
                                  (const int8_t *)(const void *)PTR(o->in[1]),
                                  x->shape[0], t->shape[0], t->shape[1],
                                  (int8_t *)(void *)APTR(o->out));
      if (rc) return SBL_E_INPUT;
      break;
    }
    case SBL_OP_MEANPOOL:
      sbl_k_meanpool(xi8, x->shape[0], x->shape[1],
                     (int8_t *)(void *)APTR(o->out));
      break;
    case SBL_OP_TRANSPOSE:
      sbl_k_transpose(xi8, x->shape[0], x->shape[1],
                      (int8_t *)(void *)APTR(o->out));
      break;
    case SBL_OP_RMSNORM:
      sbl_k_rmsnorm(xi8, OPT32(o->in[1]), o->p[0], o->p[1], (uint32_t)rows(x),
                    last_dim(x), (int8_t *)(void *)APTR(o->out));
      break;
    case SBL_OP_ROPE_NEOX:
      sbl_k_rope_neox(xi8, (const int16_t *)(const void *)PTR(o->in[1]),
                      (const int16_t *)(const void *)PTR(o->in[2]), x->shape[0],
                      (uint32_t)o->p[0], (uint32_t)o->p[1], (uint32_t)o->p[2],
                      (int8_t *)(void *)APTR(o->out));
      break;
    case SBL_OP_SWIGLU_RQ:
      sbl_k_swiglu_rq(xi8, (const int8_t *)(const void *)PTR(o->in[1]),
                      (const int16_t *)(const void *)PTR(o->in[2]), o->p[0],
                      (uint32_t)sbl_buf_elems(x),
                      (int8_t *)(void *)APTR(o->out));
      break;
    case SBL_OP_GQA_CAUSAL_ATTN:
      sbl_k_gqa_causal_attn(xi8, (const int8_t *)(const void *)PTR(o->in[1]),
                            (const int8_t *)(const void *)PTR(o->in[2]),
                            OPT32(o->in[3]), x->shape[0], (uint32_t)o->p[0],
                            (uint32_t)o->p[1], (uint32_t)o->p[2], o->p[3],
                            (int8_t *)(void *)APTR(o->out));
      break;
    case SBL_OP_Q4G32_MATMUL_RQ:
    case SBL_OP_Q8G32_MATMUL_RQ: {
      const struct sbl_buf_desc *w = BUF(o->in[1]);
      uint32_t K = (uint32_t)o->p[2], N = w->shape[0], M = (uint32_t)rows(x);
      if (o->opcode == SBL_OP_Q4G32_MATMUL_RQ)
        sbl_k_q4g32_matmul_rq(cpu_caps, xi8, PTR(o->in[1]), OPT32(o->in[2]),
                              OPT32(o->in[3]), o->p[0], o->p[1], M, N, K,
                              (int8_t *)(void *)APTR(o->out));
      else
        sbl_k_q8g32_matmul_rq(cpu_caps, xi8, PTR(o->in[1]), OPT32(o->in[2]),
                              OPT32(o->in[3]), o->p[0], o->p[1], M, N, K,
                              (int8_t *)(void *)APTR(o->out));
      break;
    }
    case SBL_OP_Q4G32_LMHEAD_I32:
    case SBL_OP_Q8G32_LMHEAD_I32: {
      uint32_t K = (uint32_t)o->p[2];
      uint32_t M = (uint32_t)rows(x);
      const int8_t *a_last = xi8 + (uint64_t)(M - 1u) * K;
      const uint32_t *rids =
          (o->in[4] == SBL_NO_BUF)
              ? (const uint32_t *)0
              : (const uint32_t *)(const void *)PTR(o->in[4]);
      uint32_t n_rows = y->shape[0];
      int32_t *dst = (int32_t *)(void *)APTR(o->out);

      /* Runtime K-row pruning: when this is the final op writing h->output and
       * the caller supplied option_ids against an unpruned vocab head, only
       * evaluate the requested K rows directly into lm_scores_out. */
      if (i + 1u == h->n_op && o->out == h->output && rids == 0 &&
          lm_row_ids != 0 && lm_scores_out != 0 && lm_n_rows > 0u) {
        rids = lm_row_ids;
        n_rows = lm_n_rows;
        dst = lm_scores_out;
        if (lm_pruned_out) *lm_pruned_out = 1;
      }
      if (o->opcode == SBL_OP_Q4G32_LMHEAD_I32)
        sbl_k_q4g32_lmhead_i32(cpu_caps, a_last, PTR(o->in[1]), OPT32(o->in[2]),
                               OPT32(o->in[3]), rids, o->p[0], o->p[1], n_rows,
                               K, dst);
      else
        sbl_k_q8g32_lmhead_i32(cpu_caps, a_last, PTR(o->in[1]), OPT32(o->in[2]),
                               OPT32(o->in[3]), rids, o->p[0], o->p[1], n_rows,
                               K, dst);
      break;
    }
    default:
      return SBL_E_PLAN; /* unreachable for a verified plan */
    }
  }
  return SBL_OK;
}

int sbl_plan_run(const struct sbl_plan *p, uint8_t *arena, size_t arena_size,
                 const void *in0, size_t in0_bytes, const void *in1,
                 size_t in1_bytes) {
  return sbl_plan_run_ex(p, SBL_CPU_SCALAR, arena, arena_size, in0, in0_bytes,
                         in1, in1_bytes, 0, 0, 0, 0);
}
