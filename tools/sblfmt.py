# SPDX-License-Identifier: GPL-2.0-or-later
# sonicboom-lite package and plan writer (host side, Python 3).
# Copyright (C) 2026 Nala Ginrut <roy@hardenedlinux.org>
"""Build plans and signed packages in the format src/plan.h and src/pkg.h
define. This is the reference writer; SonicBoom's compiler must produce the
same bytes for the same plan."""

import hashlib
import struct

I8, I32, U16 = 1, 2, 3
ARENA, CONST = 0, 1
NO_BUF = 0xFFFFFFFF

OP = dict(MATMUL_RQ=1, MATMUL_I32=2, ADD_RQ=3, LUT8=4, SOFTMAX=5,
          LAYERNORM=6, GATHER=7, MEANPOOL=8, TRANSPOSE=9)

DSIZE = {I8: 1, I32: 4, U16: 2}
PLAN_MAGIC = 0x504C4253
PKG_MAGIC = 0x4B4C4253
ABI_VERSION = 1


def _align(x, a):
    return (x + a - 1) // a * a


class Buf:
    def __init__(self, bid, dtype, shape, kind, offset, values=None):
        self.id, self.dtype, self.shape, self.kind = bid, dtype, list(shape), kind
        self.offset, self.values = offset, values

    def elems(self):
        n = 1
        for d in self.shape:
            n *= d
        return n

    def nbytes(self):
        return self.elems() * DSIZE[self.dtype]


class Plan:
    """Bump-allocates arena buffers (no reuse) unless an offset is given."""

    def __init__(self):
        self.bufs, self.ops = [], []
        self.arena = 0
        self.data = bytearray()
        self.input0 = self.input1 = NO_BUF
        self.output = NO_BUF

    def arena_buf(self, dtype, shape, offset=None):
        b = Buf(len(self.bufs), dtype, shape, ARENA, 0)
        if offset is None:
            self.arena = _align(self.arena, 8)
            b.offset = self.arena
            self.arena += b.nbytes()
        else:
            b.offset = offset
            self.arena = max(self.arena, _align(offset + b.nbytes(), 8))
        self.bufs.append(b)
        return b

    def const_buf(self, dtype, shape, values):
        b = Buf(len(self.bufs), dtype, shape, CONST, 0, list(values))
        assert len(b.values) == b.elems()
        self.data += b"\0" * (_align(len(self.data), 8) - len(self.data))
        b.offset = len(self.data)
        fmt = {I8: "b", I32: "i", U16: "H"}[dtype]
        self.data += struct.pack("<%d%s" % (len(b.values), fmt), *b.values)
        self.bufs.append(b)
        return b

    def op(self, name, ins, out, params=(0, 0, 0, 0)):
        ids = [i.id if i is not None else NO_BUF for i in ins]
        self.ops.append((OP[name], ids, out.id, list(params) + [0] * (4 - len(params))))
        return out

    def serialize(self):
        h = struct.pack("<IHHIIIIII", PLAN_MAGIC, 1, 0, len(self.bufs),
                        len(self.ops), _align(self.arena, 8), self.input0,
                        self.input1, self.output)
        out = bytearray(h)
        for b in self.bufs:
            shape = b.shape + [1] * (4 - len(b.shape))
            out += struct.pack("<BBBB4II2I", b.dtype, len(b.shape), b.kind, 0,
                               *shape, b.offset, 0, 0)
        for opc, ids, o, p in self.ops:
            ins = ids + [NO_BUF] * (6 - len(ids))
            out += struct.pack("<HBB6II4i", opc, len(ids), 1, *ins, o, *p)
        return bytes(out)


def build_package(plan_bytes, data_bytes, arena_bytes, sign, meta=b""):
    """sign(msg32) -> 64-byte Ed25519 signature."""
    off = 64
    plan_off = off
    off = _align(off + len(plan_bytes), 8)
    data_off = off
    off = _align(off + len(data_bytes), 8)
    meta_off = off if meta else 0
    off = _align(off + len(meta), 8) if meta else off
    hdr = struct.pack("<IHHI7I6I", PKG_MAGIC, 1, ABI_VERSION, 0, plan_off,
                      len(plan_bytes), data_off, len(data_bytes), meta_off,
                      len(meta), arena_bytes, 0, 0, 0, 0, 0, 0)
    assert len(hdr) == 64
    body = bytearray(off)
    body[0:64] = hdr
    body[plan_off:plan_off + len(plan_bytes)] = plan_bytes
    body[data_off:data_off + len(data_bytes)] = data_bytes
    if meta:
        body[meta_off:meta_off + len(meta)] = meta
    h = hashlib.blake2s(bytes(body), digest_size=32).digest()
    return bytes(body) + sign(h), h


def finish(plan, sign, meta=b""):
    pb = plan.serialize()
    return build_package(pb, bytes(plan.data), _align(plan.arena, 8), sign, meta)
