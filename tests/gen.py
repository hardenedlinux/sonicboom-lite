# SPDX-License-Identifier: GPL-2.0-or-later
# Generate signed test packages, inputs and reference outputs.
# Copyright (C) 2026 Nala Ginrut <roy@hardenedlinux.org>
import math
import os
import random
import struct
import subprocess
import sys
import tempfile

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "tools"))

import sblfmt as F  # noqa: E402
import sblref as R  # noqa: E402

OUT = sys.argv[1] if len(sys.argv) > 1 else "tests/data"
SIGNER = sys.argv[2] if len(sys.argv) > 2 else os.path.join(
    os.path.dirname(__file__), "..", "build", "sbl-sign")
os.makedirs(OUT, exist_ok=True)
rng = random.Random(20261130)

_KEY_TMP = tempfile.TemporaryDirectory()
_SK1 = os.path.join(_KEY_TMP.name, "k1.sk")
_PK1 = os.path.join(_KEY_TMP.name, "k1.pk")
_SK2 = os.path.join(_KEY_TMP.name, "k2.sk")
_PK2 = os.path.join(_KEY_TMP.name, "k2.pk")
subprocess.run([SIGNER, "keygen", _SK1, _PK1, "--seed=" + ("11" * 48)], check=True)
subprocess.run([SIGNER, "keygen", _SK2, _PK2, "--seed=" + ("22" * 48)], check=True)
with open(_PK1, "rb") as _f:
    pub = _f.read()


def _make_signer(sk_path):
    def _sign(h32):
        sig_p = os.path.join(_KEY_TMP.name, "tmp.sig")
        subprocess.run([SIGNER, "sign-hash", sk_path, h32.hex(), sig_p], check=True)
        with open(sig_p, "rb") as sf:
            return sf.read()
    return _sign


sign = _make_signer(_SK1)
other_sign = _make_signer(_SK2)


def ri8(n, lo=-128, hi=127):
    return [rng.randint(lo, hi) for _ in range(n)]


def mult():
    return rng.randint(1 << 30, (1 << 31) - 1)


def model_a():
    p = F.Plan()
    D, T, H, NOPT = 16, 4, 32, 6
    x = p.arena_buf(F.I8, [T, D])
    p.input0 = x.id
    g = p.const_buf(F.I32, [D], [rng.randint(600, 1400) for _ in range(D)])
    b = p.const_buf(F.I32, [D], [rng.randint(-2000, 2000) for _ in range(D)])
    xn = p.op("LAYERNORM", [x, g, b], p.arena_buf(F.I8, [T, D]), [11])

    def mm(a, n, k, relu=False, per_channel=False, bias=True):
        w = p.const_buf(F.I8, [n, k], ri8(n * k))
        bb = p.const_buf(F.I32, [n], [rng.randint(-5000, 5000) for _ in range(n)]) if bias else None
        out = p.arena_buf(F.I8, [a.shape[0], n] if len(a.shape) == 2 else [n])
        if per_channel:
            mt = p.const_buf(F.I32, [n], [mult() for _ in range(n)])
            st = p.const_buf(F.I32, [n], [rng.randint(7, 10) for _ in range(n)])
            return p.op("MATMUL_RQ", [a, w, bb, mt, st], out, [0, 0, 1 if relu else 0])
        return p.op("MATMUL_RQ", [a, w, bb, None, None], out,
                    [mult(), 9, 1 if relu else 0])

    q = mm(xn, D, D)
    k = mm(xn, D, D)
    v = mm(xn, D, D, per_channel=True)
    s = p.op("MATMUL_RQ", [q, k, None, None, None], p.arena_buf(F.I8, [T, T]),
             [mult(), 10, 0])
    et = p.const_buf(F.I32, [256], [int(round(65536 * math.exp(-i / 12.0))) for i in range(256)])
    pr = p.op("SOFTMAX", [s, et], p.arena_buf(F.I8, [T, T]))
    vt = p.op("TRANSPOSE", [v], p.arena_buf(F.I8, [D, T]))
    att = p.op("MATMUL_RQ", [pr, vt, None, None, None], p.arena_buf(F.I8, [T, D]),
               [mult(), 6, 0])
    r = p.op("ADD_RQ", [att, xn], p.arena_buf(F.I8, [T, D]), [mult() >> 8, mult() >> 8, 23])
    h = mm(r, H, D, relu=True)

    def gelu_q(v):
        xf = v / 32.0
        y = 0.5 * xf * (1 + math.erf(xf / math.sqrt(2)))
        return max(-128, min(127, int(round(y * 32))))

    lut = p.const_buf(F.I8, [256], [gelu_q(i - 128) for i in range(256)])
    g2 = p.op("LUT8", [h, lut], p.arena_buf(F.I8, [T, H]))
    f = mm(g2, D, H)
    pooled = p.op("MEANPOOL", [f], p.arena_buf(F.I8, [D]))
    opt = p.const_buf(F.I8, [NOPT, D], ri8(NOPT * D))
    ob = p.const_buf(F.I32, [NOPT], [rng.randint(-100, 100) for _ in range(NOPT)])
    sc = p.op("MATMUL_I32", [pooled, opt, ob], p.arena_buf(F.I32, [NOPT]))
    p.output = sc.id
    return p


def model_b():
    p = F.Plan()
    V, D, T0, T1 = 50, 16, 6, 5
    i0 = p.arena_buf(F.U16, [T0])
    i1 = p.arena_buf(F.U16, [T1])
    p.input0, p.input1 = i0.id, i1.id
    emb = p.const_buf(F.I8, [V, D], ri8(V * D))
    e0 = p.op("GATHER", [i0, emb], p.arena_buf(F.I8, [T0, D]))
    e1 = p.op("GATHER", [i1, emb], p.arena_buf(F.I8, [T1, D]))
    m0 = p.op("MEANPOOL", [e0], p.arena_buf(F.I8, [D]))
    m1 = p.op("MEANPOOL", [e1], p.arena_buf(F.I8, [D]))
    s = p.op("ADD_RQ", [m0, m1], p.arena_buf(F.I8, [D]), [3, -2, 1])
    w = p.const_buf(F.I8, [1, D], ri8(D))
    sc = p.op("MATMUL_I32", [s, w, None], p.arena_buf(F.I32, [1]))
    p.output = sc.id
    return p


def wbin(name, data):
    with open(os.path.join(OUT, name), "wb") as f:
        f.write(data)


manifest = []
wbin("pub.key", pub)

# Model A: dual encoder, 8 random inputs.
pa = model_a()
pkg, h = F.finish(pa, sign)
wbin("a.sblk", pkg)
for c in range(8):
    x = ri8(4 * 16)
    sc = R.run(pa, x)
    wbin("a.in%d" % c, struct.pack("<64b", *x))
    manifest.append("dual a.sblk a.in%d %s" % (c, " ".join(map(str, sc))))

# Model B: cross encoder, 3 contexts x 4 options each.
pb = model_b()
pkg_b, _ = F.finish(pb, sign)
wbin("b.sblk", pkg_b)
for c in range(3):
    ctx = [rng.randrange(50) for _ in range(6)]
    wbin("b.ctx%d" % c, struct.pack("<6H", *ctx))
    scores = []
    names = []
    for o in range(4):
        opt = [rng.randrange(50) for _ in range(5)]
        wbin("b.opt%d_%d" % (c, o), struct.pack("<5H", *opt))
        names.append("b.opt%d_%d" % (c, o))
        scores.append(R.run(pb, ctx, opt)[0])
    manifest.append("cross b.sblk b.ctx%d %s %s" % (c, ",".join(names),
                                                  " ".join(map(str, scores))))

# Negative packages (all correctly signed unless the test is the signature).
bad = bytearray(pkg)
bad[200] ^= 1
wbin("bad_tamper.sblk", bytes(bad))
manifest.append("expect bad_tamper.sblk -5")
pk2, _ = F.finish(pa, other_sign)
wbin("bad_key.sblk", pk2)
manifest.append("expect bad_key.sblk -5")

# Overlapping live buffers.
p = F.Plan()
x = p.arena_buf(F.I8, [16]); p.input0 = x.id
w = p.const_buf(F.I8, [4, 16], ri8(64))
y = p.op("MATMUL_RQ", [x, w, None, None, None], p.arena_buf(F.I8, [4], offset=8), [mult(), 9, 0])
w2 = p.const_buf(F.I8, [2, 4], ri8(8))
z = p.op("MATMUL_I32", [y, w2, None], p.arena_buf(F.I32, [2], offset=32))
p.output = z.id
wbin("bad_overlap.sblk", F.finish(p, sign)[0])
manifest.append("expect bad_overlap.sblk -6")

# Bias too large for the accumulator bound.
p = F.Plan()
x = p.arena_buf(F.I8, [16]); p.input0 = x.id
w = p.const_buf(F.I8, [2, 16], ri8(32))
bb = p.const_buf(F.I32, [2], [2**31 - 1, 0])
z = p.op("MATMUL_I32", [x, w, bb], p.arena_buf(F.I32, [2]))
p.output = z.id
wbin("bad_bias.sblk", F.finish(p, sign)[0])
manifest.append("expect bad_bias.sblk -6")

# Read before write.
p = F.Plan()
x = p.arena_buf(F.I8, [16]); p.input0 = x.id
ghost = p.arena_buf(F.I8, [16])
w = p.const_buf(F.I8, [2, 16], ri8(32))
z = p.op("MATMUL_I32", [ghost, w, None], p.arena_buf(F.I32, [2]))
p.output = z.id
wbin("bad_undef.sblk", F.finish(p, sign)[0])
manifest.append("expect bad_undef.sblk -6")

# Token id out of range at run time.
wbin("b.badctx", struct.pack("<6H", 1, 2, 3, 99, 4, 5))
manifest.append("runerr b.sblk b.badctx b.opt0_0 -7")

# BLAKE2s vectors (hashlib), plain and keyed, many lengths.
import hashlib  # noqa: E402
with open(os.path.join(OUT, "blake2s.txt"), "w") as f:
    for n in [0, 1, 3, 63, 64, 65, 127, 128, 129, 1000]:
        msg = bytes(rng.randrange(256) for _ in range(n))
        for kl in [0, 1, 32]:
            kk = bytes(rng.randrange(256) for _ in range(kl))
            for ol in [32, 16]:
                d = hashlib.blake2s(msg, key=kk, digest_size=ol).hexdigest()
                f.write("%s %s %d %s\n" % (msg.hex() or "-", kk.hex() or "-", ol, d))

with open(os.path.join(OUT, "manifest.txt"), "w") as f:
    f.write("\n".join(manifest) + "\n")
print("wrote", len(manifest), "cases to", OUT)
