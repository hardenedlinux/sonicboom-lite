# SPDX-License-Identifier: GPL-2.0-or-later
# Generate signed SBTK tokenizer/verdict test packages and meta negatives.
# Copyright (C) 2026 Nala Ginrut <roy@hardenedlinux.org>
#
# Default (no arguments): build the small synthetic packages tests/test_tok.c
# uses under tests/data/tok.  With --tokenizer/--classes, build a package that
# carries a real tokenizer.json for the tokenizer parity harness.  The plan is
# a tiny integer pipeline with the same input/output shape contract the loader
# checks: U32 [seq] input, a GATHER over a V-row table, I32 [n_classes] output.
import argparse
import json
import os
import struct
import subprocess
import sys
import tempfile

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "tools"))

import sblfmt as F  # noqa: E402

H = 32


def build_tiny_plan(V, seq_len, n_classes):
    p = F.Plan()
    ids = p.arena_buf(F.U32, [seq_len])
    p.input0 = ids.id
    emb = p.const_buf(F.I8, [V, H], [((i * 37 + j * 11) % 255) - 127
                                     for i in range(V) for j in range(H)])
    g = p.op("GATHER", [ids, emb], p.arena_buf(F.I8, [seq_len, H]))
    m = p.op("MEANPOOL", [g], p.arena_buf(F.I8, [H]))
    wv = [((i * 53 + j * 7) % 255) - 127 for i in range(n_classes) for j in range(H)]
    bv = [100 * (i + 1) for i in range(n_classes)]
    w = p.const_buf(F.I8, [n_classes, H], wv)
    b = p.const_buf(F.I32, [n_classes], bv)
    s = p.op("MATMUL_I32", [m, w, b], p.arena_buf(F.I32, [n_classes]))
    p.output = s.id
    return p


def synthetic_tokenizer(V_extra=3):
    """259-symbol BPE: the 256 byte symbols (id = byte) plus three merges."""
    vocab = {}
    by_id = []
    for b in range(256):
        sym = F.bytes_to_unicode()[b]
        vocab[sym] = b
        by_id.append(sym)
    # Merges: "ab" (rank 0), "abc" (rank 1), "ĠĠ" (two spaces, rank 2).  The
    # pairs are byte-level symbols, as in tokenizer.json; the merged token
    # string must be present for build_sbtk_meta's consistency checks.
    space = F.bytes_to_unicode()[32]
    for extra, (a, b) in enumerate([("a", "b"), ("ab", "c"), (space, space)]):
        token = a + b
        assert token not in vocab
        vocab[token] = 256 + extra
        by_id.append(token)
    assert len(vocab) == 256 + V_extra and sorted(vocab.values()) == list(range(256 + V_extra))
    return {
        "model": {
            "type": "BPE",
            "vocab": vocab,
            "merges": [["a", "b"], ["ab", "c"],
                       [F.bytes_to_unicode()[32], F.bytes_to_unicode()[32]]],
        }
    }


def _make_signer(signer, workdir):
    sk = os.path.join(workdir, "k.sk")
    pk = os.path.join(workdir, "k.pk")
    subprocess.run([signer, "keygen", sk, pk, "--seed=" + ("5a" * 48)], check=True)
    with open(pk, "rb") as f:
        pub = f.read()

    def sign(h32):
        sig_p = os.path.join(workdir, "tmp.sig")
        subprocess.run([signer, "sign-hash", sk, h32.hex(), sig_p], check=True)
        with open(sig_p, "rb") as f:
            return f.read()

    return sign, pub


def _patch(meta, off, data):
    m = bytearray(meta)
    m[off:off + len(data)] = data
    return bytes(m)


def build(meta, plan, sign):
    return F.finish(plan, sign, meta=meta)[0]


def write_cases(outdir, signer, tokenizer_json, seq_len, pad, policy, head_keep,
                classes, conf, synth):
    """Build one package family; returns (pub, meta_len)."""
    os.makedirs(outdir, exist_ok=True)
    with tempfile.TemporaryDirectory() as td:
        sign, pub = _make_signer(signer, td)
        meta = F.build_sbtk_meta(tokenizer_json, seq_len, pad, policy, head_keep,
                                 classes, *conf)
        V = struct.unpack_from("<I", meta, 12)[0]
        ncls = struct.unpack_from("<I", meta, 68)[0]
        plan = build_tiny_plan(V, seq_len, ncls)
        pkg = build(meta, plan, sign)

        def w(name, data):
            with open(os.path.join(outdir, name), "wb") as f:
                f.write(data)

        w("tok.pub", pub)
        w("tok.sblk", pkg)
        if not synth:
            return pub, len(meta)

        # Same plan, fail_closed window policy.
        meta_closed = F.build_sbtk_meta(tokenizer_json, seq_len, pad, "fail_closed",
                                        0, classes, *conf)
        w("tok_closed.sblk", build(meta_closed, plan, sign))

        # Signed meta negatives (the signature is valid; the meta is not).
        w("bad_magic.sblk", build(_patch(meta, 0, b"\0\0\0\0"), plan, sign))
        w("bad_seq0.sblk", build(_patch(meta, 20, struct.pack("<I", 0)), plan, sign))
        w("bad_bytemap.sblk",
          build(_patch(meta, 96, struct.pack("<I", V)), plan, sign))
        w("bad_verdict_len.sblk",
          build(_patch(meta, 64, struct.pack("<I", 0)), plan, sign))
        n_merges = struct.unpack_from("<I", meta, 16)[0]
        if n_merges >= 2:
            merges_off = struct.unpack_from("<I", meta, 52)[0]
            e0 = meta[merges_off:merges_off + 16]
            e1 = meta[merges_off + 16:merges_off + 32]
            w("bad_merge_order.sblk", build(_patch(meta, merges_off, e1 + e0), plan, sign))
        class_off = struct.unpack_from("<I", meta, 72)[0]
        w("bad_class_char.sblk",
          build(_patch(meta, class_off + 1, b"A"), plan, sign))

        # Meta/plan shape disagreements that survive parsing.
        w("bad_out_classes.sblk", build(meta, build_tiny_plan(V, seq_len, ncls - 1), sign))
        w("bad_in_seq.sblk", build(meta, build_tiny_plan(V, seq_len + 1, ncls), sign))

        # Tampering with the signed bytes: drop the signature check to E_SIG.
        bad = bytearray(pkg)
        meta_off = struct.unpack_from("<I", bad, 28)[0]
        bad[meta_off] ^= 1
        w("bad_tamper_meta.sblk", bytes(bad))

        # Record the small BPE facts the C test asserts.
        info = {
            "vocab_size": V,
            "n_classes": ncls,
            "seq_len": seq_len,
            "pad_id": struct.unpack_from("<I", meta, 24)[0],
            "classes": classes,
            "conf": list(conf),
            "byte_map": list(struct.unpack_from("<256I", meta, 96)),
            "merges": [[97, 98, 256, 0], [256, 99, 257, 1], [32, 32, 258, 2]],
        }
        with open(os.path.join(outdir, "tok_info.json"), "w") as f:
            json.dump(info, f)
    return pub, len(meta)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("outdir", nargs="?", default="tests/data/tok")
    ap.add_argument("signer", nargs="?", default=os.path.join(
        os.path.dirname(__file__), "..", "build", "sbl-sign"))
    ap.add_argument("--tokenizer", default="")
    ap.add_argument("--classes", default="")
    ap.add_argument("--seq", type=int, default=None)
    ap.add_argument("--pad", default="")
    ap.add_argument("--policy", choices=["keep_head_tail", "fail_closed"],
                    default="keep_head_tail")
    ap.add_argument("--head-keep", type=int, default=24)
    ap.add_argument("--conf", default="")
    args = ap.parse_args()

    if args.tokenizer:
        classes = [c.strip() for c in args.classes.split(",") if c.strip()]
        if not classes:
            raise SystemExit("--tokenizer needs --classes")
        if not args.pad:
            raise SystemExit("--tokenizer needs --pad")
        seq = args.seq or 138
        conf = tuple(int(x, 0) for x in args.conf.split(",")) if args.conf else (50, 100, 0, 0)
        write_cases(args.outdir, args.signer, args.tokenizer, seq, args.pad,
                    args.policy, args.head_keep, classes, conf, synth=False)
        print(f"wrote tokenizer package family to {args.outdir}")
        return

    with tempfile.TemporaryDirectory() as td:
        tj = os.path.join(td, "tokenizer.json")
        with open(tj, "w") as f:
            json.dump(synthetic_tokenizer(), f)
        classes = ["benign", "execution", "other"]
        write_cases(args.outdir, args.signer, tj, 8, "a", "keep_head_tail", 3,
                    classes, (50, 100, 64, 6), synth=True)
    print(f"wrote synthetic tokenizer packages to {args.outdir}")


if __name__ == "__main__":
    main()
