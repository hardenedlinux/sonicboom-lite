#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-2.0-or-later
# Tokenizer parity: sbl_tokenize (C, via build/tok_cli) against the reference
# tokenizer.json and against a byte-domain BPE reference on arbitrary bytes.
# Copyright (C) 2026 Nala Ginrut <roy@hardenedlinux.org>
#
# Configured by environment (skipped when unset):
#   SBL_TOKENIZER_JSON   Qwen2/GPT-2 tokenizer.json used to pack the package
#   SBL_CORPUS           colon-separated JSONL files; every row's last user
#                        message is tokenized
#   SBL_EDGE             1 (default) to also compare Unicode/edge cases
#
# The corpus and all valid-UTF-8 edge strings must match HF token-for-token.
# Arbitrary (possibly invalid UTF-8) bytes cannot be represented to the HF
# Python API, so those are checked against the same byte-domain BPE reference
# the C implementation was built from.
import json
import os
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "tools"))
import sblfmt as F  # noqa: E402

CLASSES = ("benign,anomaly,credential-access,defense-evasion,discovery,"
           "execution,exfiltration,lateral-movement,persistence,"
           "privilege-escalation,other")


def byte_ref(tokenizer_json):
    """Reference BPE over raw bytes (GPT-2/Qwen2 semantics, as in-spec)."""
    with open(tokenizer_json, "r", encoding="utf-8") as f:
        model = json.load(f)["model"]
    vocab = model["vocab"]
    b2u = F.bytes_to_unicode()
    byte_map = [vocab[b2u[b]] for b in range(256)]
    ranks = {}
    for i, mg in enumerate(model["merges"]):
        a, b = mg if isinstance(mg, list) else str(mg).split(" ")
        if a not in vocab or b not in vocab or (a + b) not in vocab:
            raise SystemExit(f"merge {i}: inconsistent tokenizer.json")
        ranks[(vocab[a], vocab[b])] = (i, vocab[a + b])

    def is_letter(c):
        return 65 <= c <= 90 or 97 <= c <= 122

    def is_digit(c):
        return 48 <= c <= 57

    def is_nl(c):
        return c in (10, 13)

    def is_space(c):
        return c in (32, 9, 10, 13, 11, 12)

    def is_sym(c):
        return not is_space(c) and not is_letter(c) and not is_digit(c)

    def low(c):
        return c + 32 if 65 <= c <= 90 else c

    def pretokens(b):
        n = len(b)
        i = 0
        while i < n:
            c = b[i]
            if c == 39 and i + 1 < n:  # contraction, case-insensitive
                d = low(b[i + 1])
                j = None
                if d in (115, 116, 109, 100):
                    j = i + 2
                elif d in (114, 118) and i + 2 < n and low(b[i + 2]) == 101:
                    j = i + 3
                elif d == 108 and i + 2 < n and low(b[i + 2]) == 108:
                    j = i + 3
                if j is not None:
                    yield b[i:j]
                    i = j
                    continue
            if is_letter(c):
                j = i + 1
                while j < n and is_letter(b[j]):
                    j += 1
                yield b[i:j]
                i = j
                continue
            if (i + 1 < n and not is_nl(c) and not is_letter(c) and
                    not is_digit(c) and is_letter(b[i + 1])):
                j = i + 2
                while j < n and is_letter(b[j]):
                    j += 1
                yield b[i:j]
                i = j
                continue
            if is_digit(c):
                yield b[i:i + 1]
                i += 1
                continue
            k = i
            if b[k] == 32:
                k += 1
            if k < n and is_sym(b[k]):
                while k < n and is_sym(b[k]):
                    k += 1
                while k < n and is_nl(b[k]):
                    k += 1
                yield b[i:k]
                i = k
                continue
            if is_space(c):
                k = i
                last_nl = -1
                while k < n and is_space(b[k]):
                    if is_nl(b[k]):
                        last_nl = k
                    k += 1
                if last_nl >= 0:
                    yield b[i:last_nl + 1]
                    i = last_nl + 1
                elif k < n and k - i >= 2:
                    # \s+(?!\S) leaves the last whitespace for the next
                    # alternative (which may absorb it with a letter/symbol).
                    yield b[i:k - 1]
                    i = k - 1
                else:
                    yield b[i:k]
                    i = k
                continue
            yield b[i:i + 1]
            i += 1

    def bpe(ids):
        ids = list(ids)
        while len(ids) > 1:
            best = None
            for k in range(len(ids) - 1):
                r = ranks.get((ids[k], ids[k + 1]))
                if r is not None and (best is None or r[0] < best[0]):
                    best = (r[0], ids[k], ids[k + 1], r[1])
            if best is None:
                break
            _, a, b, merged = best
            out = []
            k = 0
            while k < len(ids):
                if k + 1 < len(ids) and ids[k] == a and ids[k + 1] == b:
                    out.append(merged)
                    k += 2
                else:
                    out.append(ids[k])
                    k += 1
            ids = out
        return ids

    def tokenize(b):
        out = []
        for pt in pretokens(b):
            out.extend(bpe([byte_map[x] for x in pt]))
        return out

    return tokenize


def edge_strings():
    import random
    rng = random.Random(20261214)
    fixed = [
        "", "a", " ", "\n", "\r\n", "\t", "'", "'s", "'S", "'re", "'RE",
        "a's", "can't", "we're", "I'll", "he'd", "1", "42", "3.14", "!!!",
        "...", "foo_bar", "a" * 1000, "a b" * 500, " " + "x" * 2000,
        "Ä", "汉字", "🙂", "naïve café", "𠜎", "cmd /bin/sh -c \"id\"",
        "(win (dt 0) (n 1) (seq (auth o0)))", "\x01\x02", "\x7f",
        "é" * 300, "é", "ǅ", "١٢٣", "½", "→", "a b", "  ",
        "a  b", "a   b", "a    b", "a  1", "a   !", "   ",
        "word  word",
    ]
    rand = []
    for _ in range(60):
        n = rng.randrange(0, 120)
        alphabet = ("abcdefghijklmnopqrstuvwxyz ABCDEFGHIJKLMNOPQRSTUVWXYZ"
                    "0123456789'.,;:!?-_/()[]{}<>\n\r\t")
        rand.append("".join(rng.choice(alphabet) for _ in range(n)))
    return fixed + rand


def edge_bytes():
    import random
    rng = random.Random(777)
    cases = [bytes(range(256)), b"a\x00b", b"\xc3\x28", b"\x80\x80", b"\xff\xfe",
             b"\xc3"]
    for _ in range(40):
        n = rng.randrange(0, 200)
        cases.append(bytes(rng.randrange(256) for _ in range(n)))
    return cases


def main():
    tok_json = os.environ.get("SBL_TOKENIZER_JSON", "")
    corpus = os.environ.get("SBL_CORPUS", "")
    if not tok_json or not corpus:
        print("SKIP: set SBL_TOKENIZER_JSON and SBL_CORPUS to run parity")
        return 0
    signer = os.path.join(ROOT, "build", "sbl-sign")
    cli = os.path.join(ROOT, "build", "tok_cli")
    for p in (signer, cli, tok_json):
        if not os.path.exists(p):
            print(f"FAIL: missing {p}", file=sys.stderr)
            return 2
    from tokenizers import Tokenizer
    hf = Tokenizer.from_file(tok_json)

    with tempfile.TemporaryDirectory() as td:
        pkgdir = os.path.join(td, "pkg")
        rc = subprocess.run(
            [sys.executable, os.path.join(HERE, "gen_tok.py"), pkgdir, signer,
             "--tokenizer", tok_json, "--classes", CLASSES, "--seq", "138",
             "--pad", " log", "--policy", "keep_head_tail", "--head-keep", "24"],
            check=False)
        if rc.returncode != 0:
            print("FAIL: package build", file=sys.stderr)
            return 2
        pkg = os.path.join(pkgdir, "tok.sblk")
        pub = os.path.join(pkgdir, "tok.pub")

        recs = []  # (kind, payload, expected)

        def add_str(s):
            recs.append(("hf", s.encode("utf-8"), hf.encode(s, add_special_tokens=False).ids))

        total = 0
        for path in [p for p in corpus.split(":") if p]:
            with open(path) as f:
                for line in f:
                    o = json.loads(line)
                    text = [m for m in o["messages"] if m["role"] == "user"][-1]["content"]
                    add_str(text)
                    total += 1
        n_corpus = total
        if os.environ.get("SBL_EDGE", "1") != "0":
            for s in edge_strings():
                add_str(s)
                total += 1
            ref = byte_ref(tok_json)
            for b in edge_bytes():
                recs.append(("ref", b, ref(b)))
                total += 1

        lines = []
        for _, payload, _ in recs:
            lines.append(payload.hex() if payload else "-")
        inp = ("\n".join(lines) + "\n").encode()
        pr = subprocess.run([cli, pkg, pub], input=inp, stdout=subprocess.PIPE,
                            stderr=subprocess.PIPE)
        if pr.returncode != 0:
            print("FAIL: tok_cli:", pr.stderr.decode(errors="replace"), file=sys.stderr)
            return 2
        got_lines = pr.stdout.decode().splitlines()
        if len(got_lines) != len(recs):
            print(f"FAIL: {len(got_lines)} outputs for {len(recs)} records", file=sys.stderr)
            return 2
        bad = 0
        first = []
        for i, ((kind, payload, want), gl) in enumerate(zip(recs, got_lines)):
            got = [int(x) for x in gl.split()] if gl.strip() else []
            if got != want:
                bad += 1
                if len(first) < 8:
                    k = next((j for j, (a, b) in enumerate(zip(got, want)) if a != b),
                             min(len(got), len(want)))
                    first.append((i, kind, payload[:80], k,
                                  got[max(0, k - 4):k + 8], want[max(0, k - 4):k + 8]))
        ok = total - bad
        pct = 100.0 * ok / total if total else 100.0
        print(f"corpus rows: {n_corpus}, cases: {total}, matched: {ok}, "
              f"mismatched: {bad}, parity: {pct:.2f}%")
        for f in first:
            print(" mismatch:", f)
        if bad:
            return 1
        if pct != 100.0:
            print("FAIL: parity is not exactly 100.0%", file=sys.stderr)
            return 1
    print("tokenizer parity: OK (100.0%)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
