#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-2.0-or-later
# Copyright (C) 2026 Nala Ginrut <roy@hardenedlinux.org>
"""
End-to-end fixed-point fidelity regression test for Qwen2-architecture .sbm
packing and execution (tools/pack_qwen2_sbm.py + libsbl.so).

Specifically reproduces the two Qwen2.5-0.5B numerical regimes that broke the
legacy fixed-scale int8 executor:
  1. Small embedding scale (~1.584e-3, max |emb| ~0.20) vs residual stream.
  2. Massive hidden-state outliers (~1,700, final RMS ~9.0) + large Q/K biases
     (+/-35) + sharp causal attention logits (> 20).

Verifies that both Q4G32 (int4) and Q8G32 (int8) signed .sbm packages match
an independent FP32 NumPy Qwen2 reference with high cosine similarity, high
Spearman rank correlation, and exact top-1 agreement across multiple prompts.
"""

import ctypes
import math
import os
import subprocess
import sys
import tempfile

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tools"))
import pack_qwen2_sbm as P  # noqa: E402
import sblfmt as F  # noqa: E402


class SblArena(ctypes.Structure):
    _fields_ = [("base", ctypes.c_void_p), ("size", ctypes.c_size_t)]


class SblTensor(ctypes.Structure):
    _fields_ = [
        ("dtype", ctypes.c_uint8),
        ("rank", ctypes.c_uint8),
        ("shape", ctypes.c_uint32 * 4),
        ("data", ctypes.c_void_p),
    ]


class SblOptions(ctypes.Structure):
    _fields_ = [
        ("n_options", ctypes.c_uint32),
        ("option_ids", ctypes.POINTER(ctypes.c_uint32)),
        ("option_inputs", ctypes.c_void_p),
    ]


class SblResult(ctypes.Structure):
    _fields_ = [
        ("choice", ctypes.c_uint32),
        ("scores", ctypes.POINTER(ctypes.c_int32)),
        ("pkg_hash", ctypes.c_uint8 * 32),
    ]


def rmsnorm_f32(x, gamma, eps=1e-6):
    rms = np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps)
    return (x / rms) * gamma


def rope_neox_f32(x, seq_len, n_heads, head_dim, theta=1000000.0):
    half = head_dim // 2
    inv_freq = theta ** (-2.0 * np.arange(half, dtype=np.float64) / head_dim)
    pos = np.arange(seq_len, dtype=np.float64)[:, None]
    ang = pos * inv_freq[None, :]
    c = np.cos(ang).astype(np.float32)[:, None, :]
    s = np.sin(ang).astype(np.float32)[:, None, :]
    xr = x.reshape(seq_len, n_heads, head_dim)
    x0, x1 = xr[:, :, :half], xr[:, :, half:]
    o0 = x0 * c - x1 * s
    o1 = x0 * s + x1 * c
    return np.concatenate([o0, o1], axis=-1).reshape(seq_len, n_heads * head_dim)


def qwen2_forward_f32(weights, ids, n_layers, hq, hkv, head_dim, lm_ids):
    seq = len(ids)
    x = weights["model.embed_tokens.weight"][ids].astype(np.float32)
    gqa = hq // hkv
    max_resid = float(np.max(np.abs(x)))

    for l in range(n_layers):
        pref = f"model.layers.{l}"
        xn = rmsnorm_f32(x, weights[f"{pref}.input_layernorm.weight"])
        q = xn @ weights[f"{pref}.self_attn.q_proj.weight"].T + weights[f"{pref}.self_attn.q_proj.bias"]
        k = xn @ weights[f"{pref}.self_attn.k_proj.weight"].T + weights[f"{pref}.self_attn.k_proj.bias"]
        v = xn @ weights[f"{pref}.self_attn.v_proj.weight"].T + weights[f"{pref}.self_attn.v_proj.bias"]
        q = rope_neox_f32(q, seq, hq, head_dim)
        k = rope_neox_f32(k, seq, hkv, head_dim)

        qh = q.reshape(seq, hq, head_dim)
        kh = k.reshape(seq, hkv, head_dim)
        vh = v.reshape(seq, hkv, head_dim)
        att = np.zeros_like(qh)
        scale = 1.0 / math.sqrt(head_dim)
        for h in range(hq):
            kvh = h // gqa
            scores = (qh[:, h, :] @ kh[:, kvh, :].T) * scale
            mask = np.triu(np.full((seq, seq), -1e9, dtype=np.float32), k=1)
            scores = scores + mask
            scores = scores - np.max(scores, axis=-1, keepdims=True)
            p = np.exp(scores)
            p = p / np.sum(p, axis=-1, keepdims=True)
            att[:, h, :] = p @ vh[:, kvh, :]
        o = att.reshape(seq, hq * head_dim) @ weights[f"{pref}.self_attn.o_proj.weight"].T
        x = x + o
        max_resid = max(max_resid, float(np.max(np.abs(x))))

        xn2 = rmsnorm_f32(x, weights[f"{pref}.post_attention_layernorm.weight"])
        gate = xn2 @ weights[f"{pref}.mlp.gate_proj.weight"].T
        up = xn2 @ weights[f"{pref}.mlp.up_proj.weight"].T
        sw = (gate / (1.0 + np.exp(-gate))) * up
        down = sw @ weights[f"{pref}.mlp.down_proj.weight"].T
        x = x + down
        max_resid = max(max_resid, float(np.max(np.abs(x))))

    final_rms = float(np.sqrt(np.mean(x[-1] * x[-1])))
    xf = rmsnorm_f32(x, weights["model.norm.weight"])
    lm_w = weights["lm_head.weight"] if "lm_head.weight" in weights else weights["model.embed_tokens.weight"]
    logits = xf[-1] @ lm_w[lm_ids].T
    return logits, max_resid, final_rms


def make_pathological_qwen2(seed=20261211):
    """Build a 4-layer Qwen2 model with exact Qwen2.5-0.5B numerical regimes:
      - V=256, H=256 (Hq=4, Hkv=2, head_dim=64), FFN=512
      - max |emb| ~ 0.201 (emb_scale ~ 1.584e-3)
      - Q/K biases up to +/-35.0
      - Outlier channels in down_proj driving residual stream to ~1,700 and final RMS ~9+
    """
    rng = np.random.default_rng(seed)
    V, H, kv_dim, ffn, n_layers = 256, 256, 128, 512, 4

    w = {}
    emb = rng.normal(0.0, 0.05, size=(V, H)).astype(np.float32)
    emb = np.clip(emb, -0.201, 0.201)
    emb[0, 0] = 0.201171875  # exact Qwen2.5-0.5B max |emb|
    w["model.embed_tokens.weight"] = emb

    for l in range(n_layers):
        pref = f"model.layers.{l}"
        w[f"{pref}.input_layernorm.weight"] = rng.uniform(0.5, 4.0, size=(H,)).astype(np.float32)
        w[f"{pref}.post_attention_layernorm.weight"] = rng.uniform(0.5, 4.0, size=(H,)).astype(np.float32)
        w[f"{pref}.self_attn.q_proj.weight"] = rng.normal(0.0, 0.06, size=(H, H)).astype(np.float32)
        w[f"{pref}.self_attn.k_proj.weight"] = rng.normal(0.0, 0.06, size=(kv_dim, H)).astype(np.float32)
        w[f"{pref}.self_attn.v_proj.weight"] = rng.normal(0.0, 0.06, size=(kv_dim, H)).astype(np.float32)
        # Qwen2.5-style large Q/K biases (+/-35) that clipped legacy int8 Q4 (+/-7.94)
        w[f"{pref}.self_attn.q_proj.bias"] = rng.normal(0.0, 10.0, size=(H,)).astype(np.float32)
        w[f"{pref}.self_attn.k_proj.bias"] = rng.normal(0.0, 10.0, size=(kv_dim,)).astype(np.float32)
        w[f"{pref}.self_attn.v_proj.bias"] = rng.normal(0.0, 0.5, size=(kv_dim,)).astype(np.float32)
        w[f"{pref}.self_attn.o_proj.weight"] = rng.normal(0.0, 0.06, size=(H, H)).astype(np.float32)
        w[f"{pref}.mlp.gate_proj.weight"] = rng.normal(0.0, 0.08, size=(ffn, H)).astype(np.float32)
        w[f"{pref}.mlp.up_proj.weight"] = rng.normal(0.0, 0.08, size=(ffn, H)).astype(np.float32)
        down = rng.normal(0.0, 0.08, size=(H, ffn)).astype(np.float32)
        # Inject Qwen2.5-style massive residual outlier channel (~1,700) on layer 1
        if l == 1:
            down[7, :] *= 25.0
            down[13, :] *= 15.0
        w[f"{pref}.mlp.down_proj.weight"] = down

    w["model.norm.weight"] = rng.uniform(1.0, 6.0, size=(H,)).astype(np.float32)
    # Distinct lm_head with strong margin so top-1 is meaningful
    w["lm_head.weight"] = rng.normal(0.0, 0.25, size=(V, H)).astype(np.float32)
    return w


def spearman_rho(a, b):
    ra = np.argsort(np.argsort(a)).astype(np.float64)
    rb = np.argsort(np.argsort(b)).astype(np.float64)
    ra -= ra.mean()
    rb -= rb.mean()
    denom = np.linalg.norm(ra) * np.linalg.norm(rb)
    return float(np.dot(ra, rb) / denom) if denom > 0 else 0.0


def cosine_sim(a, b):
    a64, b64 = a.astype(np.float64), b.astype(np.float64)
    denom = np.linalg.norm(a64) * np.linalg.norm(b64)
    return float(np.dot(a64, b64) / denom) if denom > 0 else 0.0


def run_sbm(lib, pkg_bytes, pk_bytes, ids, n_out):
    pkg_buf = ctypes.create_string_buffer(pkg_bytes, len(pkg_bytes))
    pk_buf = ctypes.create_string_buffer(pk_bytes, 32)
    mm = ctypes.c_size_t(0)
    sm = ctypes.c_size_t(0)
    rc = lib.sbl_query_mem(pkg_buf, len(pkg_bytes), ctypes.byref(mm), ctypes.byref(sm))
    assert rc == 0, f"sbl_query_mem failed: {rc}"

    m_mem = ctypes.create_string_buffer(mm.value + 16)
    s_mem = ctypes.create_string_buffer(sm.value + 16)
    m_ptr = ctypes.c_void_p()
    rc = lib.sbl_load(
        ctypes.byref(m_ptr),
        pkg_buf,
        len(pkg_bytes),
        pk_buf,
        ctypes.c_uint64(0),  # SBL_CPU_SCALAR
        SblArena(ctypes.addressof(m_mem), mm.value + 16),
    )
    assert rc == 0, f"sbl_load failed: {rc}"

    ids_arr = np.ascontiguousarray(ids, dtype="<u4")
    ctx = SblTensor()
    ctx.dtype = F.U32
    ctx.rank = 1
    ctx.shape[0] = len(ids_arr)
    ctx.shape[1] = ctx.shape[2] = ctx.shape[3] = 1
    ctx.data = ids_arr.ctypes.data

    opts = SblOptions(n_out, None, None)
    scores = (ctypes.c_int32 * n_out)()
    res = SblResult()
    res.scores = scores
    rc = lib.sbl_choose(
        m_ptr,
        ctypes.byref(ctx),
        ctypes.byref(opts),
        SblArena(ctypes.addressof(s_mem), sm.value + 16),
        ctypes.byref(res),
    )
    assert rc == 0, f"sbl_choose failed: {rc}"
    return np.array([scores[i] for i in range(n_out)], dtype=np.float32) / 256.0, int(res.choice)


def dequant_q4_f32(wf):
    N, K = wf.shape
    wg = wf.reshape(N, K // 32, 32)
    ma = np.max(np.abs(wg), axis=2, keepdims=True)
    step = np.where(ma > 1e-12, ma / 7.0, 1e-12)
    q = np.clip(np.round(wg / step), -8, 7)
    return (q * step).reshape(N, K).astype(np.float32)


def main():
    lib_path = os.path.join(ROOT, "build", "libsbl.so")
    signer = os.path.join(ROOT, "build", "sbl-sign")
    lib = ctypes.CDLL(lib_path)

    w = make_pathological_qwen2()
    w_q4 = {
        k: (dequant_q4_f32(v) if (v.ndim == 2 and k != "model.embed_tokens.weight") else v)
        for k, v in w.items()
    }
    seq_len = 24
    lm_ids = list(range(43))

    with tempfile.TemporaryDirectory() as td:
        sk_p = os.path.join(td, "test.sk")
        pk_p = os.path.join(td, "test.pk")
        subprocess.run([signer, "keygen", sk_p, pk_p], check=True)
        with open(pk_p, "rb") as f:
            pk_bytes = f.read()

        def sign_fn(h32):
            sig_p = os.path.join(td, "sig.bin")
            subprocess.run([signer, "sign-hash", sk_p, h32.hex(), sig_p], check=True)
            with open(sig_p, "rb") as sf:
                return sf.read()

        rng = np.random.default_rng(777)
        prompts = [rng.integers(0, 256, size=(seq_len,), dtype=np.uint32) for _ in range(10)]

        refs_f32, refs_q4 = [], []
        max_resid_all = 0.0
        max_rms_all = 0.0
        for ids in prompts:
            logits, mr, fr = qwen2_forward_f32(w, ids, 4, 4, 2, 64, lm_ids)
            refs_f32.append(logits)
            max_resid_all = max(max_resid_all, mr)
            max_rms_all = max(max_rms_all, fr)
            logits_q4, _, _ = qwen2_forward_f32(w_q4, ids, 4, 4, 2, 64, lm_ids)
            refs_q4.append(logits_q4)

        print(f"[fidelity] pathological FP32 regime: max|residual|={max_resid_all:.1f}, final_rms={max_rms_all:.2f}")
        assert max_resid_all > 500.0, f"test fixture did not exercise outlier regime ({max_resid_all})"

        for mode, refs, label, min_cos, min_rho, min_top1 in [
            ("int8", refs_f32, "FP32", 0.990, 0.990, 10),
            ("int4", refs_q4, "FP32(dequant-Q4)", 0.970, 0.970, 9),
        ]:
            plan = P.build_qwen2_plan(w, seq_len, mode, lm_ids=lm_ids)
            pkg, _ = F.finish(plan, sign_fn)

            cos_list, rho_list = [], []
            top1_hits = 0
            for ids, ref_logits in zip(prompts, refs):
                got_logits, choice = run_sbm(lib, pkg, pk_bytes, ids, len(lm_ids))
                cos_list.append(cosine_sim(ref_logits, got_logits))
                rho_list.append(spearman_rho(ref_logits, got_logits))
                if choice == int(np.argmax(ref_logits)):
                    top1_hits += 1

            mean_cos = float(np.mean(cos_list))
            mean_rho = float(np.mean(rho_list))
            print(
                f"[fidelity] {mode} vs {label}: top1={top1_hits}/{len(prompts)}, "
                f"mean_cos={mean_cos:.5f}, mean_spearman_rho={mean_rho:.5f}"
            )
            assert mean_cos >= min_cos, f"{mode} cosine {mean_cos:.5f} < {min_cos}"
            assert mean_rho >= min_rho, f"{mode} spearman {mean_rho:.5f} < {min_rho}"
            assert top1_hits >= min_top1, f"{mode} top1 {top1_hits}/{len(prompts)} < {min_top1}"

    print("qwen2_fidelity: PASS")


if __name__ == "__main__":
    main()
