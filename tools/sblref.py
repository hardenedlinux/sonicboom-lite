# SPDX-License-Identifier: GPL-2.0-or-later
# Independent reference implementation of the sbl integer semantics.
# Copyright (C) 2026 Nala Ginrut <roy@hardenedlinux.org>
"""Written from docs/semantics.md, not from the C code, using Python's
unbounded integers. The C executor must match it bit for bit."""

import math

from sblfmt import CONST


def sat8(x):
    return max(-128, min(127, x))


def rshift_round(x, n):
    """Round x / 2^n to nearest, ties away from zero."""
    if n == 0:
        return x
    q = (abs(x) + (1 << (n - 1))) >> n
    return -q if x < 0 else q


def div_round(num, den):
    q = (abs(num) + den // 2) // den
    return -q if num < 0 else q


def isqrt(v):
    return math.isqrt(v)


def requant(acc, mult, shift):
    return sat8(rshift_round(acc * mult, 31 + shift))


def rows_last(shape):
    last = shape[-1]
    n = 1
    for d in shape:
        n *= d
    return n // last, last


def run(plan, in0, in1=None):
    """in0/in1: flat lists of ints. Returns the flat score list."""
    val = {}
    for b in plan.bufs:
        if b.kind == CONST:
            val[b.id] = b.values
    val[plan.input0] = list(in0)
    if in1 is not None:
        val[plan.input1] = list(in1)
    B = plan.bufs
    for opc, ids, o, p in plan.ops:
        x = val[ids[0]]
        if opc in (1, 2):  # MATMUL_RQ / MATMUL_I32
            w = val[ids[1]]
            N, K = B[ids[1]].shape
            M, k2 = rows_last(B[ids[0]].shape)
            assert k2 == K
            bias = val[ids[2]] if ids[2] != 0xFFFFFFFF else None
            res = []
            for m in range(M):
                for n in range(N):
                    acc = (bias[n] if bias else 0) + sum(
                        x[m * K + k] * w[n * K + k] for k in range(K))
                    assert -2**31 <= acc < 2**31
                    if opc == 2:
                        res.append(acc)
                        continue
                    if ids[3] != 0xFFFFFFFF:
                        mu, sh = val[ids[3]][n], val[ids[4]][n]
                    else:
                        mu, sh = p[0], p[1]
                    y = requant(acc, mu, sh)
                    if p[2] == 1:
                        y = max(0, y)
                    res.append(y)
            val[o] = res
        elif opc == 3:  # ADD_RQ
            y = val[ids[1]]
            val[o] = [sat8(rshift_round(a * p[0] + b * p[1], p[2]))
                      for a, b in zip(x, y)]
        elif opc == 4:  # LUT8
            t = val[ids[1]]
            val[o] = [t[v + 128] for v in x]
        elif opc == 5:  # SOFTMAX
            t = val[ids[1]]
            R, L = rows_last(B[ids[0]].shape)
            res = []
            for r in range(R):
                row = x[r * L:(r + 1) * L]
                mx = max(row)
                es = [t[mx - v] for v in row]
                s = sum(es)
                res += [(e * 254 + s) // (2 * s) for e in es]
            val[o] = res
        elif opc == 6:  # LAYERNORM
            g, be = val[ids[1]], val[ids[2]]
            R, L = rows_last(B[ids[0]].shape)
            res = []
            for r in range(R):
                row = x[r * L:(r + 1) * L]
                mean = div_round(sum(row), L)
                ds = [v - mean for v in row]
                sq = isqrt((sum(d * d for d in ds) << 16) // L)
                for i, d in enumerate(ds):
                    nq = div_round(d * 32768, sq) if sq else 0
                    res.append(sat8(rshift_round(nq * g[i] + be[i], p[0])))
            val[o] = res
        elif opc == 7:  # GATHER
            t = val[ids[1]]
            V, D = B[ids[1]].shape
            res = []
            for i in x:
                if i >= V:
                    raise ValueError("id out of range")
                res += t[i * D:(i + 1) * D]
            val[o] = res
        elif opc == 8:  # MEANPOOL
            T, D = B[ids[0]].shape
            val[o] = [sat8(div_round(sum(x[t * D + d] for t in range(T)), T))
                      for d in range(D)]
        elif opc == 9:  # TRANSPOSE
            R, C = B[ids[0]].shape
            val[o] = [x[i * C + j] for j in range(C) for i in range(R)]
        else:
            raise ValueError(opc)
    return val[plan.output]
