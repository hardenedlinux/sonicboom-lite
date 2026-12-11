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
  uint8_t rk = b->rank;
  if (rk < 1u || rk > 4u) return 0u;
  return b->shape[rk - 1u];
}
static uint64_t rows(const struct sbl_buf_desc *b) {
  uint32_t ld = last_dim(b);
  if (ld == 0u) return 0u;
  return sbl_buf_elems(b) / ld;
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
#define IS(id, dt) ((id) < n_buf && BUF(id)->dtype == (dt))

/* Constant tables read at verification time (consts are immutable after
 * load, so checking them once is enough). Per-element bounds checks keep
 * every dereference locally self-verifying for static analyzers. */
static int check_i32_range(const struct sbl_plan *p, uint32_t id,
                           uint32_t n_buf, uint32_t n, int64_t lo,
                           int64_t hi) {
  uint32_t off;
  if (id >= n_buf || !p->data) return -1;
  off = BUF(id)->offset;
  if ((off & 3u) != 0u || (uint64_t)off + (uint64_t)n * 4u > p->data_len)
    return -1;
  for (uint32_t i = 0; i < n; i++) {
    uint64_t pos = (uint64_t)off + (uint64_t)i * 4u;
    int32_t v;
    if (pos + 4u > p->data_len) return -1;
    v = *(const int32_t *)(const void *)(p->data + pos);
    if (v < lo || v > hi) return -1;
  }
  return 0;
}

static int check_u32_lt(const struct sbl_plan *p, uint32_t id, uint32_t n_buf,
                        uint32_t n, uint32_t lim) {
  uint32_t off;
  if (id >= n_buf || !p->data) return -1;
  off = BUF(id)->offset;
  if ((off & 3u) != 0u || (uint64_t)off + (uint64_t)n * 4u > p->data_len)
    return -1;
  for (uint32_t i = 0; i < n; i++) {
    uint64_t pos = (uint64_t)off + (uint64_t)i * 4u;
    uint32_t v;
    if (pos + 4u > p->data_len) return -1;
    v = *(const uint32_t *)(const void *)(p->data + pos);
    if (v >= lim) return -1;
  }
  return 0;
}

static int check_exp_tab(const struct sbl_plan *p, uint32_t id,
                         uint32_t n_buf) {
  if (check_i32_range(p, id, n_buf, 256u, 0, 65536)) return -1;
  return check_i32_range(p, id, n_buf, 1u, 1, 65536);
}

static int is_const(const struct sbl_plan *p, uint32_t id, uint32_t n_buf) {
  return id < n_buf && BUF(id)->kind == SBL_BUF_CONST;
}

static int check_matmul(const struct sbl_plan *p, uint32_t n_buf,
                        const struct sbl_op_desc *o, int rq, uint64_t *cost) {
  uint32_t a = o->in[0], w = o->in[1], bias = o->in[2], out = o->out;
  uint32_t M, N, K;
  if (!IS(a, SBL_I8) || !IS(w, SBL_I8)) return -1;
  if (BUF(w)->rank != 2) return -1;
  K = last_dim(BUF(a));
  if (K == 0 || BUF(w)->shape[1] != K || K > SBL_MAX_K) return -1;
  N = BUF(w)->shape[0];
  if (rows(BUF(a)) > UINT32_MAX) return -1;
  M = (uint32_t)rows(BUF(a));
  if (!IS(out, rq ? SBL_I8 : SBL_I32)) return -1;
  if (last_dim(BUF(out)) != N || rows(BUF(out)) != M) return -1;
  /* Bias: |bias| + K * 2^14 must stay within int32. */
  if (bias != SBL_NO_BUF) {
    int64_t lim = (int64_t)INT32_MAX - (int64_t)K * 16384;
    if (!IS(bias, SBL_I32) || BUF(bias)->rank != 1 ||
        BUF(bias)->shape[0] != N || !is_const(p, bias, n_buf))
      return -1;
    if (check_i32_range(p, bias, n_buf, N, -lim, lim)) return -1;
  }
  if (rq) {
    uint32_t mt = o->in[3], st = o->in[4];
    if ((mt == SBL_NO_BUF) != (st == SBL_NO_BUF)) return -1;
    if (mt == SBL_NO_BUF) {
      if (o->p[0] < (1 << 30) || o->p[1] < 0 || o->p[1] > 31) return -1;
    } else {
      if (!IS(mt, SBL_I32) || !IS(st, SBL_I32) || !is_const(p, mt, n_buf) ||
          !is_const(p, st, n_buf) || sbl_buf_elems(BUF(mt)) != N ||
          sbl_buf_elems(BUF(st)) != N)
        return -1;
      if (check_i32_range(p, mt, n_buf, N, (int64_t)(1 << 30), INT32_MAX))
        return -1;
      if (check_i32_range(p, st, n_buf, N, 0, 31)) return -1;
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

static int check_qg32_matmul(const struct sbl_plan *p, uint32_t n_buf,
                             const struct sbl_op_desc *o, uint32_t blk_bytes,
                             int is_lmhead, uint64_t *cost) {
  uint32_t a = o->in[0], w = o->in[1], bias = o->in[2], st = o->in[3];
  uint32_t out = o->out;
  uint32_t K = (uint32_t)o->p[2], N, M, n_groups;
  if (!IS(a, SBL_I8) || !IS(w, SBL_U8) || !is_const(p, w, n_buf)) return -1;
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
        BUF(bias)->shape[0] != N || !is_const(p, bias, n_buf))
      return -1;
  }
  if (st != SBL_NO_BUF) {
    if (!IS(st, SBL_I32) || BUF(st)->rank != 1 || BUF(st)->shape[0] != N ||
        !is_const(p, st, n_buf))
      return -1;
    if (check_i32_range(p, st, n_buf, N, 0, 62)) return -1;
  }

  if (out >= n_buf) return -1;
  if (!is_lmhead) {
    uint32_t aexp = (o->n_in == 5) ? o->in[4] : SBL_NO_BUF;
    if (aexp != SBL_NO_BUF) {
      if (!IS(aexp, SBL_I32)) return -1;
      if (!(BUF(aexp)->rank == 1 && BUF(aexp)->shape[0] == M) &&
          !(BUF(aexp)->rank == 2 && BUF(aexp)->shape[0] == M &&
            BUF(aexp)->shape[1] == n_groups))
        return -1;
      if (BUF(out)->dtype != SBL_I8 && BUF(out)->dtype != SBL_I16 &&
          BUF(out)->dtype != SBL_I32)
        return -1;
    } else {
      if (BUF(out)->dtype != SBL_I8) return -1;
    }
    if (last_dim(BUF(out)) != N || rows(BUF(out)) != M) return -1;
    *cost += (uint64_t)M * N * K;
  } else {
    uint32_t rids = o->in[4], n_out;
    uint32_t aexp = (o->n_in == 6) ? o->in[5] : SBL_NO_BUF;
    if (BUF(out)->dtype != SBL_I32 || BUF(out)->rank != 1) return -1;
    n_out = BUF(out)->shape[0];
    if (rids != SBL_NO_BUF) {
      if (!IS(rids, SBL_U32) || BUF(rids)->rank != 1 ||
          BUF(rids)->shape[0] != n_out || !is_const(p, rids, n_buf))
        return -1;
      if (check_u32_lt(p, rids, n_buf, n_out, N)) return -1;
    } else if (n_out != N) {
      return -1;
    }
    if (aexp != SBL_NO_BUF) {
      if (!IS(aexp, SBL_I32)) return -1;
      if (!(BUF(aexp)->rank == 1 && BUF(aexp)->shape[0] == M) &&
          !(BUF(aexp)->rank == 2 && BUF(aexp)->shape[0] == M &&
            BUF(aexp)->shape[1] == n_groups))
        return -1;
    }
    *cost += (uint64_t)n_out * K;
  }
  return 0;
}

static int check_op(const struct sbl_plan *p, uint32_t n_buf,
                    const struct sbl_op_desc *o, uint64_t *cost) {
  uint32_t x = o->in[0], out = o->out;
  switch (o->opcode) {
  case SBL_OP_MATMUL_RQ:
    if (o->n_in != 5) return -1;
    return check_matmul(p, n_buf, o, 1, cost);
  case SBL_OP_MATMUL_I32:
    if (o->n_in != 3) return -1;
    return check_matmul(p, n_buf, o, 0, cost);
  case SBL_OP_ADD_RQ: {
    uint32_t y = o->in[1];
    if (o->n_in != 2 || x >= n_buf || y >= n_buf || out >= n_buf) return -1;
    if (!(BUF(x)->dtype == SBL_I8 && BUF(y)->dtype == SBL_I8 &&
          BUF(out)->dtype == SBL_I8) &&
        !(BUF(x)->dtype == SBL_I32 && BUF(y)->dtype == SBL_I32 &&
          BUF(out)->dtype == SBL_I32))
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
    if (!is_const(p, t, n_buf) || sbl_buf_elems(BUF(t)) != 256) return -1;
    if (!same_shape(BUF(x), BUF(out))) return -1;
    *cost += sbl_buf_elems(BUF(x));
    return 0;
  }
  case SBL_OP_SOFTMAX: {
    uint32_t t = o->in[1];
    if (o->n_in != 2 || !IS(x, SBL_I8) || !IS(out, SBL_I8) || !IS(t, SBL_I32))
      return -1;
    if (!is_const(p, t, n_buf) || sbl_buf_elems(BUF(t)) != 256) return -1;
    if (!same_shape(BUF(x), BUF(out))) return -1;
    if (last_dim(BUF(x)) > 32767) return -1;
    if (check_exp_tab(p, t, n_buf)) return -1;
    *cost += 3 * sbl_buf_elems(BUF(x));
    return 0;
  }
  case SBL_OP_LAYERNORM: {
    uint32_t g = o->in[1], b = o->in[2], L;
    if (o->n_in != 3 || !IS(x, SBL_I8) || !IS(out, SBL_I8) || !IS(g, SBL_I32) ||
        !IS(b, SBL_I32))
      return -1;
    if (!same_shape(BUF(x), BUF(out))) return -1;
    L = last_dim(BUF(x));
    if (L == 0 || L > 65535) return -1;
    if (!is_const(p, g, n_buf) || !is_const(p, b, n_buf) ||
        sbl_buf_elems(BUF(g)) != L || sbl_buf_elems(BUF(b)) != L)
      return -1;
    if (check_i32_range(p, g, n_buf, L, -(1 << 24), (1 << 24))) return -1;
    if (o->p[0] < 0 || o->p[0] > 62) return -1;
    *cost += 3 * sbl_buf_elems(BUF(x));
    return 0;
  }
  case SBL_OP_GATHER: {
    uint32_t t = o->in[1];
    if (o->n_in != 2 || x >= n_buf || t >= n_buf || out >= n_buf) return -1;
    if (BUF(t)->dtype != SBL_I8) return -1;
    if (BUF(out)->dtype == SBL_I8) {
      if (BUF(x)->dtype != SBL_U16 && BUF(x)->dtype != SBL_U32) return -1;
    } else if (BUF(out)->dtype == SBL_I32) {
      if (BUF(x)->dtype != SBL_U32) return -1;
      if (o->p[0] < -(1 << 24) || o->p[0] > (1 << 24) || o->p[1] < 0 ||
          o->p[1] > 30)
        return -1;
    } else {
      return -1;
    }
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
    if (o->n_in != 2 || x >= n_buf || g >= n_buf || out >= n_buf) return -1;
    if (BUF(g)->dtype != SBL_I32) return -1;
    if (!(BUF(x)->dtype == SBL_I8 && BUF(out)->dtype == SBL_I8) &&
        !(BUF(x)->dtype == SBL_I32 && BUF(out)->dtype == SBL_I32))
      return -1;
    if (!same_shape(BUF(x), BUF(out))) return -1;
    L = last_dim(BUF(x));
    if (L == 0 || L > 65535u || !is_const(p, g, n_buf) ||
        sbl_buf_elems(BUF(g)) != L)
      return -1;
    if (check_i32_range(p, g, n_buf, L, -(1 << 24), (1 << 24))) return -1;
    if (o->p[0] < 0 || o->p[0] > 62 || o->p[1] < 0 || o->p[1] > (1 << 24))
      return -1;
    *cost += 2 * sbl_buf_elems(BUF(x));
    return 0;
  }
  case SBL_OP_ROPE_NEOX: {
    uint32_t ct = o->in[1], st = o->in[2];
    uint32_t T, H, D, pos_off;
    if (o->n_in != 3 || x >= n_buf || ct >= n_buf || st >= n_buf ||
        out >= n_buf)
      return -1;
    if (BUF(ct)->dtype != SBL_I16 || BUF(st)->dtype != SBL_I16) return -1;
    if (!(BUF(x)->dtype == SBL_I8 && BUF(out)->dtype == SBL_I8) &&
        !(BUF(x)->dtype == SBL_I16 && BUF(out)->dtype == SBL_I16))
      return -1;
    if (BUF(x)->rank != 2 || !same_shape(BUF(x), BUF(out))) return -1;
    if (!is_const(p, ct, n_buf) || !is_const(p, st, n_buf) ||
        BUF(ct)->rank != 2 || BUF(st)->rank != 2 ||
        !same_shape(BUF(ct), BUF(st)))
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
    if (o->n_in != 3 || x >= n_buf || up >= n_buf || lut >= n_buf ||
        out >= n_buf)
      return -1;
    if (BUF(lut)->dtype != SBL_I16) return -1;
    if (!(BUF(x)->dtype == SBL_I8 && BUF(up)->dtype == SBL_I8 &&
          BUF(out)->dtype == SBL_I8) &&
        !(BUF(x)->dtype == SBL_I16 && BUF(up)->dtype == SBL_I16 &&
          BUF(out)->dtype == SBL_I32))
      return -1;
    if (!same_shape(BUF(x), BUF(up)) || !same_shape(BUF(x), BUF(out))) return -1;
    if (!is_const(p, lut, n_buf) || sbl_buf_elems(BUF(lut)) != 256u) return -1;
    if (o->p[0] < 0 || o->p[0] > 62) return -1;
    *cost += 2 * sbl_buf_elems(BUF(x));
    return 0;
  }
  case SBL_OP_GQA_CAUSAL_ATTN: {
    uint32_t kb = o->in[1], vb = o->in[2], et = o->in[3];
    uint32_t T, Hq, Hkv, D;
    if (o->n_in != 4 || x >= n_buf || kb >= n_buf || vb >= n_buf ||
        et >= n_buf || out >= n_buf)
      return -1;
    if (BUF(et)->dtype != SBL_I32) return -1;
    if (!(BUF(x)->dtype == SBL_I8 && BUF(kb)->dtype == SBL_I8 &&
          BUF(vb)->dtype == SBL_I8 && BUF(out)->dtype == SBL_I8) &&
        !(BUF(x)->dtype == SBL_I16 && BUF(kb)->dtype == SBL_I16 &&
          BUF(vb)->dtype == SBL_I16 && BUF(out)->dtype == SBL_I16))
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
    if (!is_const(p, et, n_buf) || sbl_buf_elems(BUF(et)) != 256u) return -1;
    if (check_exp_tab(p, et, n_buf)) return -1;
    *cost += (uint64_t)Hq * T * T * D;
    return 0;
  }
  case SBL_OP_Q4G32_MATMUL_RQ:
    if (o->n_in != 4 && o->n_in != 5) return -1;
    return check_qg32_matmul(p, n_buf, o, SBL_Q4G32_BLK_BYTES, 0, cost);
  case SBL_OP_Q8G32_MATMUL_RQ:
    if (o->n_in != 4 && o->n_in != 5) return -1;
    return check_qg32_matmul(p, n_buf, o, SBL_Q8G32_BLK_BYTES, 0, cost);
  case SBL_OP_Q4G32_LMHEAD_I32:
    if (o->n_in != 5 && o->n_in != 6) return -1;
    return check_qg32_matmul(p, n_buf, o, SBL_Q4G32_BLK_BYTES, 1, cost);
  case SBL_OP_Q8G32_LMHEAD_I32:
    if (o->n_in != 5 && o->n_in != 6) return -1;
    return check_qg32_matmul(p, n_buf, o, SBL_Q8G32_BLK_BYTES, 1, cost);
  case SBL_OP_ROW_EXP: {
    uint64_t R;
    uint32_t L;
    if (o->n_in != 1 || x >= n_buf || out >= n_buf) return -1;
    if ((BUF(x)->dtype != SBL_I16 && BUF(x)->dtype != SBL_I32) ||
        BUF(out)->dtype != SBL_I32)
      return -1;
    R = rows(BUF(x));
    L = last_dim(BUF(x));
    if (R == 0 || R > UINT32_MAX || L == 0) return -1;
    if (!(BUF(out)->rank == 1 && BUF(out)->shape[0] == (uint32_t)R) &&
        !(BUF(out)->rank == 2 && BUF(out)->shape[0] == (uint32_t)R &&
          (L % SBL_GROUP_SIZE) == 0u &&
          BUF(out)->shape[1] == L / SBL_GROUP_SIZE))
      return -1;
    if (o->p[0] < -24 || o->p[1] > 30 || o->p[0] > o->p[1]) return -1;
    *cost += sbl_buf_elems(BUF(x));
    return 0;
  }
  case SBL_OP_ROW_QUANT_I8: {
    uint32_t e = o->in[1], L;
    uint64_t R;
    if (o->n_in != 2 || x >= n_buf || e >= n_buf || out >= n_buf) return -1;
    if ((BUF(x)->dtype != SBL_I16 && BUF(x)->dtype != SBL_I32) ||
        BUF(e)->dtype != SBL_I32 || BUF(out)->dtype != SBL_I8)
      return -1;
    if (!same_shape(BUF(x), BUF(out))) return -1;
    R = rows(BUF(x));
    L = last_dim(BUF(x));
    if (R == 0 || R > UINT32_MAX || L == 0) return -1;
    if (!(BUF(e)->rank == 1 && BUF(e)->shape[0] == (uint32_t)R) &&
        !(BUF(e)->rank == 2 && BUF(e)->shape[0] == (uint32_t)R &&
          (L % SBL_GROUP_SIZE) == 0u &&
          BUF(e)->shape[1] == L / SBL_GROUP_SIZE))
      return -1;
    *cost += sbl_buf_elems(BUF(x));
    return 0;
  }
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
  uint32_t n_buf, n_op, rem, max_buf, buf_bytes, max_op;
  uint32_t in0, in1, out_id;
  uint64_t need, cost = 0;

  if (!out || !plan || ((uintptr_t)plan % 8) != 0) return SBL_E_ARG;
  if (data_len && (!data || ((uintptr_t)data % 8) != 0)) return SBL_E_ARG;
  if (plan_len < sizeof(*h)) return SBL_E_PLAN;
  h = (const struct sbl_plan_hdr *)(const void *)plan;
  if (h->magic != SBL_PLAN_MAGIC || h->version < 1u ||
      h->version > SBL_PLAN_VERSION || h->flags != 0)
    return SBL_E_PLAN;
  rem = plan_len - (uint32_t)sizeof(*h);
  max_buf = rem / (uint32_t)sizeof(struct sbl_buf_desc);
  n_buf = h->n_buf;
  if (n_buf == 0 || n_buf > SBL_MAX_BUF || n_buf > max_buf) return SBL_E_PLAN;
  buf_bytes = n_buf * (uint32_t)sizeof(struct sbl_buf_desc);
  max_op = (rem - buf_bytes) / (uint32_t)sizeof(struct sbl_op_desc);
  n_op = h->n_op;
  if (n_op == 0 || n_op > SBL_MAX_OP || n_op > max_op) return SBL_E_PLAN;
  need = sizeof(*h) + (uint64_t)buf_bytes +
         (uint64_t)n_op * sizeof(struct sbl_op_desc);
  if (need != plan_len) return SBL_E_PLAN;

  p->hdr = h;
  p->buf = (const struct sbl_buf_desc *)(const void *)(plan + sizeof(*h));
  p->op = (const struct sbl_op_desc *)(const void *)(plan + sizeof(*h) +
                                                     buf_bytes);
  p->data = data;
  p->data_len = data_len;

  for (uint32_t i = 0; i < n_buf; i++)
    if (verify_buffer(&p->buf[i], h->arena_bytes, data_len)) return SBL_E_PLAN;

  /* Inputs and output. */
  in0 = h->input0;
  in1 = h->input1;
  out_id = h->output;
  if (in0 >= n_buf || BUF(in0)->kind != SBL_BUF_ARENA) return SBL_E_PLAN;
  if (in1 != SBL_NO_BUF &&
      (in1 >= n_buf || in1 == in0 || BUF(in1)->kind != SBL_BUF_ARENA))
    return SBL_E_PLAN;
  if (out_id >= n_buf || BUF(out_id)->kind != SBL_BUF_ARENA ||
      !IS(out_id, SBL_I32) || BUF(out_id)->rank != 1)
    return SBL_E_PLAN;

  /* Ops: ids in range, outputs are arena buffers, then per-op rules. */
  for (uint32_t i = 0; i < n_op; i++) {
    uint64_t op_off = (uint64_t)sizeof(*h) + (uint64_t)buf_bytes +
                      (uint64_t)i * sizeof(struct sbl_op_desc);
    struct sbl_op_desc op;
    if (op_off + sizeof(struct sbl_op_desc) > plan_len) return SBL_E_PLAN;
    op = *(const struct sbl_op_desc *)(const void *)(plan + op_off);
    if (op.n_out != 1 || op.n_in == 0 || op.n_in > SBL_MAX_IN)
      return SBL_E_PLAN;
    for (uint32_t j = 0; j < SBL_MAX_IN; j++) {
      if (j < op.n_in) {
        /* Optional matmul/lmhead inputs may be SBL_NO_BUF. */
        if (op.in[j] == SBL_NO_BUF) {
          int optional = (op.opcode == SBL_OP_MATMUL_RQ && j >= 2) ||
                         (op.opcode == SBL_OP_MATMUL_I32 && j == 2) ||
                         ((op.opcode == SBL_OP_Q4G32_MATMUL_RQ ||
                           op.opcode == SBL_OP_Q8G32_MATMUL_RQ ||
                           op.opcode == SBL_OP_Q4G32_LMHEAD_I32 ||
                           op.opcode == SBL_OP_Q8G32_LMHEAD_I32) &&
                          j >= 2);
          if (!optional) return SBL_E_PLAN;
        } else if (op.in[j] >= n_buf) {
          return SBL_E_PLAN;
        }
      } else if (op.in[j] != SBL_NO_BUF) {
        return SBL_E_PLAN;
      }
    }
    if (op.out >= n_buf || BUF(op.out)->kind != SBL_BUF_ARENA ||
        op.out == in0 || op.out == in1)
      return SBL_E_PLAN;
    if (check_op(p, n_buf, &op, &cost)) return SBL_E_PLAN;
  }

  /* Def-before-use and single definition, in op order. ws holds, per
   * buffer, the defining op (-1 = plan input, -2 = undefined) and the last
   * op that reads it. */
  if (!ws || ws_words < 2u * n_buf) return SBL_E_ARG;
  {
    int32_t *def = ws, *last = ws + n_buf;
    for (uint32_t i = 0; i < n_buf; i++) {
      def[i] = -2;
      last[i] = -2;
    }
    def[in0] = -1;
    if (in1 != SBL_NO_BUF) def[in1] = -1;
    for (uint32_t i = 0; i < n_op; i++) {
      uint64_t op_off = (uint64_t)sizeof(*h) + (uint64_t)buf_bytes +
                        (uint64_t)i * sizeof(struct sbl_op_desc);
      struct sbl_op_desc op;
      if (op_off + sizeof(struct sbl_op_desc) > plan_len) return SBL_E_PLAN;
      op = *(const struct sbl_op_desc *)(const void *)(plan + op_off);
      if (op.n_in > SBL_MAX_IN || op.out >= n_buf) return SBL_E_PLAN;
      for (uint32_t j = 0; j < op.n_in; j++) {
        uint32_t id = op.in[j];
        if (id == SBL_NO_BUF) continue;
        if (id >= n_buf) return SBL_E_PLAN;
        if (BUF(id)->kind == SBL_BUF_CONST) continue;
        if (def[id] == -2) return SBL_E_PLAN; /* read before written */
        last[id] = (int32_t)i;
      }
      if (def[op.out] != -2) return SBL_E_PLAN; /* written twice */
      def[op.out] = (int32_t)i;
    }
    if (def[out_id] < 0) return SBL_E_PLAN; /* scores must be computed */
    last[out_id] = (int32_t)n_op;

    /* No two arena buffers live at the same time may overlap. O(n_buf^2)
     * with n_buf <= 4096. */
    for (uint32_t a = 0; a < n_buf; a++) {
      int32_t da = def[a], la = last[a];
      uint64_t a0, a1;
      if (BUF(a)->kind != SBL_BUF_ARENA || da == -2) continue;
      if (la < da) la = da; /* defined, never read */
      a0 = BUF(a)->offset;
      a1 = a0 + sbl_buf_bytes(BUF(a));
      for (uint32_t b = a + 1; b < n_buf; b++) {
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
      if (x->dtype == SBL_I32)
        sbl_k_add_rq_i32((const int32_t *)(const void *)PTR(o->in[0]),
                         (const int32_t *)(const void *)PTR(o->in[1]), o->p[0],
                         o->p[1], o->p[2], (uint32_t)sbl_buf_elems(x),
                         (int32_t *)(void *)APTR(o->out));
      else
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
      int rc;
      if (y->dtype == SBL_I32)
        rc = sbl_k_gather_u32_i32(
            (const uint32_t *)(const void *)PTR(o->in[0]),
            (const int8_t *)(const void *)PTR(o->in[1]), x->shape[0],
            t->shape[0], t->shape[1], o->p[0], o->p[1],
            (int32_t *)(void *)APTR(o->out));
      else if (x->dtype == SBL_U32)
        rc = sbl_k_gather_u32(
            (const uint32_t *)(const void *)PTR(o->in[0]),
            (const int8_t *)(const void *)PTR(o->in[1]), x->shape[0],
            t->shape[0], t->shape[1], (int8_t *)(void *)APTR(o->out));
      else
        rc = sbl_k_gather((const uint16_t *)(const void *)PTR(o->in[0]),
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
      if (x->dtype == SBL_I32)
        sbl_k_rmsnorm_i32((const int32_t *)(const void *)PTR(o->in[0]),
                          OPT32(o->in[1]), o->p[0], o->p[1], (uint32_t)rows(x),
                          last_dim(x), (int32_t *)(void *)APTR(o->out));
      else
        sbl_k_rmsnorm(xi8, OPT32(o->in[1]), o->p[0], o->p[1], (uint32_t)rows(x),
                      last_dim(x), (int8_t *)(void *)APTR(o->out));
      break;
    case SBL_OP_ROPE_NEOX:
      if (x->dtype == SBL_I16)
        sbl_k_rope_neox_i16((const int16_t *)(const void *)PTR(o->in[0]),
                            (const int16_t *)(const void *)PTR(o->in[1]),
                            (const int16_t *)(const void *)PTR(o->in[2]),
                            x->shape[0], (uint32_t)o->p[0], (uint32_t)o->p[1],
                            (uint32_t)o->p[2], (int16_t *)(void *)APTR(o->out));
      else
        sbl_k_rope_neox(xi8, (const int16_t *)(const void *)PTR(o->in[1]),
                        (const int16_t *)(const void *)PTR(o->in[2]),
                        x->shape[0], (uint32_t)o->p[0], (uint32_t)o->p[1],
                        (uint32_t)o->p[2], (int8_t *)(void *)APTR(o->out));
      break;
    case SBL_OP_SWIGLU_RQ:
      if (x->dtype == SBL_I16)
        sbl_k_swiglu_i16_to_i32((const int16_t *)(const void *)PTR(o->in[0]),
                                (const int16_t *)(const void *)PTR(o->in[1]),
                                (const int16_t *)(const void *)PTR(o->in[2]),
                                o->p[0], (uint32_t)sbl_buf_elems(x),
                                (int32_t *)(void *)APTR(o->out));
      else
        sbl_k_swiglu_rq(xi8, (const int8_t *)(const void *)PTR(o->in[1]),
                        (const int16_t *)(const void *)PTR(o->in[2]), o->p[0],
                        (uint32_t)sbl_buf_elems(x),
                        (int8_t *)(void *)APTR(o->out));
      break;
    case SBL_OP_GQA_CAUSAL_ATTN:
      if (x->dtype == SBL_I16)
        sbl_k_gqa_causal_attn_i16((const int16_t *)(const void *)PTR(o->in[0]),
                                  (const int16_t *)(const void *)PTR(o->in[1]),
                                  (const int16_t *)(const void *)PTR(o->in[2]),
                                  OPT32(o->in[3]), x->shape[0],
                                  (uint32_t)o->p[0], (uint32_t)o->p[1],
                                  (uint32_t)o->p[2], o->p[3],
                                  (int16_t *)(void *)APTR(o->out));
      else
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
      const int32_t *aexp = (o->n_in == 5) ? OPT32(o->in[4]) : (const int32_t *)0;
      if (aexp != 0) {
        int per_grp = (BUF(o->in[4])->rank == 2);
        if (o->opcode == SBL_OP_Q4G32_MATMUL_RQ)
          sbl_k_q4g32_matmul_dyn(cpu_caps, xi8, PTR(o->in[1]), OPT32(o->in[2]),
                                 OPT32(o->in[3]), aexp, per_grp, o->p[0], M, N,
                                 K, y->dtype, (void *)APTR(o->out));
        else
          sbl_k_q8g32_matmul_dyn(cpu_caps, xi8, PTR(o->in[1]), OPT32(o->in[2]),
                                 OPT32(o->in[3]), aexp, per_grp, o->p[0], M, N,
                                 K, y->dtype, (void *)APTR(o->out));
      } else {
        if (o->opcode == SBL_OP_Q4G32_MATMUL_RQ)
          sbl_k_q4g32_matmul_rq(cpu_caps, xi8, PTR(o->in[1]), OPT32(o->in[2]),
                                OPT32(o->in[3]), o->p[0], o->p[1], M, N, K,
                                (int8_t *)(void *)APTR(o->out));
        else
          sbl_k_q8g32_matmul_rq(cpu_caps, xi8, PTR(o->in[1]), OPT32(o->in[2]),
                                OPT32(o->in[3]), o->p[0], o->p[1], M, N, K,
                                (int8_t *)(void *)APTR(o->out));
      }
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
      const int32_t *aexp = (o->n_in == 6) ? OPT32(o->in[5]) : (const int32_t *)0;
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
      if (aexp != 0) {
        int per_grp = (BUF(o->in[5])->rank == 2);
        uint32_t estr = per_grp ? (K / SBL_GROUP_SIZE) : 1u;
        const int32_t *ae_last = aexp + (uint64_t)(M - 1u) * estr;
        if (o->opcode == SBL_OP_Q4G32_LMHEAD_I32)
          sbl_k_q4g32_lmhead_dyn(cpu_caps, a_last, PTR(o->in[1]),
                                 OPT32(o->in[2]), OPT32(o->in[3]), rids,
                                 ae_last, per_grp, o->p[0], n_rows, K, dst);
        else
          sbl_k_q8g32_lmhead_dyn(cpu_caps, a_last, PTR(o->in[1]),
                                 OPT32(o->in[2]), OPT32(o->in[3]), rids,
                                 ae_last, per_grp, o->p[0], n_rows, K, dst);
      } else {
        if (o->opcode == SBL_OP_Q4G32_LMHEAD_I32)
          sbl_k_q4g32_lmhead_i32(cpu_caps, a_last, PTR(o->in[1]),
                                 OPT32(o->in[2]), OPT32(o->in[3]), rids,
                                 o->p[0], o->p[1], n_rows, K, dst);
        else
          sbl_k_q8g32_lmhead_i32(cpu_caps, a_last, PTR(o->in[1]),
                                 OPT32(o->in[2]), OPT32(o->in[3]), rids,
                                 o->p[0], o->p[1], n_rows, K, dst);
      }
      break;
    }
    case SBL_OP_ROW_EXP: {
      uint32_t L = last_dim(x);
      uint32_t grp = (y->rank == 2) ? SBL_GROUP_SIZE : L;
      if (x->dtype == SBL_I16)
        sbl_k_row_exp_i16((const int16_t *)(const void *)PTR(o->in[0]), o->p[0],
                          o->p[1], (uint32_t)rows(x), L, grp,
                          (int32_t *)(void *)APTR(o->out));
      else
        sbl_k_row_exp_i32((const int32_t *)(const void *)PTR(o->in[0]), o->p[0],
                          o->p[1], (uint32_t)rows(x), L, grp,
                          (int32_t *)(void *)APTR(o->out));
      break;
    }
    case SBL_OP_ROW_QUANT_I8: {
      uint32_t L = last_dim(x);
      uint32_t grp = (BUF(o->in[1])->rank == 2) ? SBL_GROUP_SIZE : L;
      if (x->dtype == SBL_I16)
        sbl_k_row_quant_i16_to_i8((const int16_t *)(const void *)PTR(o->in[0]),
                                  OPT32(o->in[1]), (uint32_t)rows(x), L, grp,
                                  (int8_t *)(void *)APTR(o->out));
      else
        sbl_k_row_quant_i32_to_i8((const int32_t *)(const void *)PTR(o->in[0]),
                                  OPT32(o->in[1]), (uint32_t)rows(x), L, grp,
                                  (int8_t *)(void *)APTR(o->out));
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
