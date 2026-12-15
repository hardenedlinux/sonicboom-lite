#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-2.0-or-later
# Copyright (C) 2026 Nala Ginrut <roy@hardenedlinux.org>
"""
Offline Qwen2.5-0.5B safetensors (+ optional PEFT LoRA adapter) -> .sbm packer.

Reads HF Qwen2.5 model.safetensors (F32/F16/BF16), optionally merges a standard
PEFT LoRA adapter (adapter.safetensors + adapter_config.json) via
  W = W_base + (lora_alpha / r) * (B @ A)
in float32, quantizes weights into symmetric group-32 int4 (w_u4 = w_s4 + 8,
18 B / 32 weights) and/or int8 (36 B / 32 weights), builds a verified SBLP v2
plan with linear-scan static tensor_arena reuse, and signs with
SPHINCS+-BLAKE2s-128s via build/sbl-sign.

Zero torch/safetensors pip dependencies (uses Python 3 stdlib + numpy).

With --lm-ids the LM head is physically sliced to those rows: only the
candidate rows are quantized and stored (no runtime row-id table), and the
plan's score vector is one entry per candidate, in the same order.

Usage:
  python3 tools/pack_qwen2_sbm.py \\
    --base model.safetensors \\
    [--adapter adapter.safetensors --adapter-config adapter_config.json] \\
    [--save-merged merged.safetensors] \\
    --sk boom.sk --out-prefix qwen25-0.5b \\
    [--quant both|int4|int8] [--seq 64] [--lm-ids 2138,11798] \\
    [--vocab-remap vocab_remap.json]

--vocab-remap maps --lm-ids from the original vocabulary to the base model's
(pruned) vocabulary using new_to_old. Input token ids passed to the packed
model are likewise ids in the base model's vocabulary, so a caller feeding
ids from the original tokenizer remaps them with the same file.

With --tokenizer and --verdict-head the package carries the signed SBTK v1
meta section (byte-level BPE tokenizer, window policy, class names and
fixed-point confidence calibration) and the final head is an N-class linear
verdict head instead of the vocabulary LM head. That is the sbl_eval_text /
sbl_format_verdict package shape; --seq defaults to 138 for it.
"""

import argparse
import json
import math
import os
import struct
import subprocess
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sblfmt as F  # noqa: E402

# Fixed verdict class order for the SBTK eval package. Row 0 is benign; the
# ten attack categories are the corpus taxonomy, sorted; row 10 is a reserved
# "other" row with no weight. The same list is the training label order.
VERDICT_CLASSES = [
    "benign",
    "anomaly",
    "credential-access",
    "defense-evasion",
    "discovery",
    "execution",
    "exfiltration",
    "lateral-movement",
    "persistence",
    "privilege-escalation",
    "other",
]


# ---------------------------------------------------------------------------
# Minimal self-contained safetensors reader/writer (F32, F16, BF16)
# ---------------------------------------------------------------------------

def _bf16_bytes_to_f32(raw, shape):
    u16 = np.frombuffer(raw, dtype="<u2").reshape(shape)
    u32 = u16.astype(np.uint32) << 16
    return u32.view(np.float32)


class SafeTensorsFile:
    def __init__(self, path):
        self.path = path
        with open(path, "rb") as f:
            hdr_len = struct.unpack("<Q", f.read(8))[0]
            self.header = json.loads(f.read(hdr_len).decode("utf-8"))
            self.data_off = 8 + hdr_len
        self.keys = [k for k in self.header.keys() if k != "__metadata__"]

    def has(self, name):
        return name in self.header and name != "__metadata__"

    def load_f32(self, name):
        meta = self.header[name]
        dtype = meta["dtype"]
        shape = tuple(meta["shape"])
        b0, b1 = meta["data_offsets"]
        with open(self.path, "rb") as f:
            f.seek(self.data_off + b0)
            raw = f.read(b1 - b0)
        if dtype == "F32":
            return np.frombuffer(raw, dtype="<f4").reshape(shape).copy()
        if dtype == "F16":
            return np.frombuffer(raw, dtype="<f2").reshape(shape).astype(np.float32)
        if dtype == "BF16":
            return _bf16_bytes_to_f32(raw, shape).copy()
        raise ValueError(f"unsupported safetensors dtype {dtype} for {name}")


def write_safetensors_f32(path, tensors):
    hdr = {}
    chunks = []
    off = 0
    for name, arr in tensors.items():
        a = np.ascontiguousarray(arr, dtype="<f4")
        raw = a.tobytes()
        hdr[name] = {
            "dtype": "F32",
            "shape": list(a.shape),
            "data_offsets": [off, off + len(raw)],
        }
        chunks.append(raw)
        off += len(raw)
    hdr_bytes = json.dumps(hdr, separators=(",", ":")).encode("utf-8")
    pad = (8 - (len(hdr_bytes) % 8)) % 8
    hdr_bytes += b" " * pad
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(hdr_bytes)))
        f.write(hdr_bytes)
        for c in chunks:
            f.write(c)


# ---------------------------------------------------------------------------
# LoRA merge (PEFT standard: W = W_base + (alpha / r) * (B @ A))
# ---------------------------------------------------------------------------

def _find_lora_pair(adapter_st, base_name):
    # base_name like "model.layers.0.self_attn.q_proj.weight"
    stem = base_name[:-7] if base_name.endswith(".weight") else base_name
    prefixes = [
        f"base_model.model.{stem}",
        stem,
    ]
    for pref in prefixes:
        a_key = f"{pref}.lora_A.weight"
        b_key = f"{pref}.lora_B.weight"
        if adapter_st.has(a_key) and adapter_st.has(b_key):
            return a_key, b_key
    return None, None


def load_merged_weights(base_path, adapter_path=None, adapter_cfg_path=None):
    base_st = SafeTensorsFile(base_path)
    adapter_st = SafeTensorsFile(adapter_path) if adapter_path else None
    scale = 1.0
    if adapter_st:
        if not adapter_cfg_path:
            raise ValueError("--adapter requires --adapter-config")
        with open(adapter_cfg_path, "r", encoding="utf-8") as f:
            cfg = json.load(f)
        r = float(cfg["r"])
        alpha = float(cfg["lora_alpha"])
        scale = alpha / r

    merged = {}
    lora_hits = 0
    for k in base_st.keys:
        w = base_st.load_f32(k)
        if adapter_st:
            ak, bk = _find_lora_pair(adapter_st, k)
            if ak and bk:
                a = adapter_st.load_f32(ak)
                b = adapter_st.load_f32(bk)
                w = w + np.float32(scale) * (b @ a)
                lora_hits += 1
        merged[k] = w
    if adapter_st:
        print(f"[pack] merged {lora_hits} LoRA adapters (scale={scale:.4f})")
    return merged


# ---------------------------------------------------------------------------
# Fixed-point group-32 quantizers (exact match for src/kern_scalar.c & x86)
# ---------------------------------------------------------------------------

def quantize_q4g32_matrix(w_f32, act_scale=1.0 / 32.0, out_scale=1.0 / 32.0,
                          bias_f32=None, for_lmhead=False, dyn_out_bits=None):
    """Quantize [N, K] float32 matrix into Q4G32 (18 B / 32 weights, split
    nibbles w_u4 = w_s4 + 8, per-row shared shift + per-group int16 scale_g).
    When dyn_out_bits is set, bias_i32 is quantized directly in Q(dyn_out_bits)
    (bias_shift=0) for dynamic per-row activation exponent matmul."""
    w_f32 = np.ascontiguousarray(w_f32, dtype=np.float32)
    N, K = w_f32.shape
    assert K % 32 == 0, f"K={K} not divisible by 32"
    ng = K // 32

    wg = w_f32.reshape(N, ng, 32)
    max_abs = np.max(np.abs(wg), axis=2)  # [N, ng]
    w_step = np.where(max_abs > 1e-12, max_abs / 7.0, 1e-12)  # [N, ng]
    q = np.clip(np.round(wg / w_step[:, :, None]), -8, 7).astype(np.int32)
    u4 = (q + 8).astype(np.uint8)  # [N, ng, 32] in [0..15]

    # Split low-16 / high-16 nibble packing matching kern_scalar.c & kern_x86.c.
    packed_qs = (u4[:, :, :16] | (u4[:, :, 16:] << 4)).astype(np.uint8)  # [N, ng, 16]

    # Effective float multiplier per group: eff_g = (act_scale * w_step) / out_scale.
    # For LM-head int32 logits, use out_scale = 1/256 (Q8 logits).
    eff_out = (1.0 / 256.0) if for_lmhead else out_scale
    eff = (act_scale * w_step) / eff_out  # [N, ng]
    row_max_eff = np.max(eff, axis=1)  # [N]

    max_sh = 56 if dyn_out_bits is not None else 30
    shifts = np.zeros(N, dtype=np.int32)
    scales_i16 = np.zeros((N, ng), dtype=np.int16)
    for n in range(N):
        rm = float(row_max_eff[n])
        if rm <= 1e-15:
            shifts[n] = 15
            continue
        # Choose shift so max(eff) * 2^shift lands near 16384 (fits int16 comfortably).
        sh = int(math.floor(math.log2(16384.0 / rm)))
        sh = max(0, min(max_sh, sh))
        shifts[n] = sh
        sg = np.round(eff[n] * (2.0 ** sh))
        scales_i16[n] = np.clip(sg, 0, 32767).astype(np.int16)

    # Assemble [N, ng, 18] bytes: 16B packed_qs + 2B little-endian int16 scale_g.
    blk = np.empty((N, ng, 18), dtype=np.uint8)
    blk[:, :, :16] = packed_qs
    blk[:, :, 16:18] = scales_i16.astype("<i2").view(np.uint8).reshape(N, ng, 2)

    bias_i32 = None
    bias_shift = 0
    if bias_f32 is not None:
        if dyn_out_bits is not None:
            b_scaled = bias_f32.astype(np.float64) * (2.0 ** dyn_out_bits)
            bias_i32 = np.clip(
                np.round(b_scaled), -2147483647, 2147483647
            ).astype("<i4")
        else:
            # bias_f32[n] / eff_out * 2^(shifts[n] - bias_shift) -> int32
            b_scaled = (bias_f32 / eff_out) * np.exp2(shifts.astype(np.float64))
            b_max = float(np.max(np.abs(b_scaled))) if N > 0 else 0.0
            while b_max > 1.5e9 and bias_shift < 24:
                bias_shift += 1
                b_max /= 2.0
            bias_i32 = np.clip(
                np.round(b_scaled / float(1 << bias_shift)), -2147483647, 2147483647
            ).astype("<i4")

    return blk.reshape(N, ng * 18).tobytes(), bias_i32, shifts.astype("<i4"), bias_shift


def quantize_q8g32_matrix(w_f32, act_scale=1.0 / 32.0, out_scale=1.0 / 32.0,
                          bias_f32=None, for_lmhead=False, dyn_out_bits=None):
    """Quantize [N, K] float32 matrix into Q8G32 (36 B / 32 weights: 32B int8 +
    2B int16 scale_g + 2B int16 w_sum)."""
    w_f32 = np.ascontiguousarray(w_f32, dtype=np.float32)
    N, K = w_f32.shape
    assert K % 32 == 0, f"K={K} not divisible by 32"
    ng = K // 32

    wg = w_f32.reshape(N, ng, 32)
    max_abs = np.max(np.abs(wg), axis=2)
    w_step = np.where(max_abs > 1e-12, max_abs / 127.0, 1e-12)
    q = np.clip(np.round(wg / w_step[:, :, None]), -127, 127).astype(np.int8)
    w_sum = np.sum(q.astype(np.int32), axis=2).astype("<i2")  # |w_sum| <= 4064

    eff_out = (1.0 / 256.0) if for_lmhead else out_scale
    eff = (act_scale * w_step) / eff_out
    row_max_eff = np.max(eff, axis=1)

    max_sh = 56 if dyn_out_bits is not None else 30
    shifts = np.zeros(N, dtype=np.int32)
    scales_i16 = np.zeros((N, ng), dtype=np.int16)
    for n in range(N):
        rm = float(row_max_eff[n])
        if rm <= 1e-15:
            shifts[n] = 15
            continue
        sh = int(math.floor(math.log2(16384.0 / rm)))
        sh = max(0, min(max_sh, sh))
        shifts[n] = sh
        sg = np.round(eff[n] * (2.0 ** sh))
        scales_i16[n] = np.clip(sg, 0, 32767).astype(np.int16)

    blk = np.empty((N, ng, 36), dtype=np.uint8)
    blk[:, :, :32] = q.view(np.uint8)
    blk[:, :, 32:34] = scales_i16.astype("<i2").view(np.uint8).reshape(N, ng, 2)
    blk[:, :, 34:36] = w_sum.view(np.uint8).reshape(N, ng, 2)

    bias_i32 = None
    bias_shift = 0
    if bias_f32 is not None:
        if dyn_out_bits is not None:
            b_scaled = bias_f32.astype(np.float64) * (2.0 ** dyn_out_bits)
            bias_i32 = np.clip(
                np.round(b_scaled), -2147483647, 2147483647
            ).astype("<i4")
        else:
            b_scaled = (bias_f32 / eff_out) * np.exp2(shifts.astype(np.float64))
            b_max = float(np.max(np.abs(b_scaled))) if N > 0 else 0.0
            while b_max > 1.5e9 and bias_shift < 24:
                bias_shift += 1
                b_max /= 2.0
            bias_i32 = np.clip(
                np.round(b_scaled / float(1 << bias_shift)), -2147483647, 2147483647
            ).astype("<i4")

    return blk.reshape(N, ng * 36).tobytes(), bias_i32, shifts.astype("<i4"), bias_shift


def load_verdict_head(path):
    """Read a verdict head safetensors: 'weight' [N,H] plus 'bias' [N]."""
    st = SafeTensorsFile(path)
    wname = "weight" if st.has("weight") else "verdict_head.weight"
    bname = "bias" if st.has("bias") else "verdict_head.bias"
    if not st.has(wname) or not st.has(bname):
        raise SystemExit(f"{path}: expected tensors 'weight' and 'bias'")
    w = st.load_f32(wname)
    b = st.load_f32(bname)
    if w.ndim != 2 or b.shape != (w.shape[0],):
        raise SystemExit(f"{path}: bad head shapes weight={w.shape} bias={b.shape}")
    return w, b


def load_verdict_mlp(path):
    """Read a 2-layer verdict MLP head safetensors: w1 [HID,H], b1 [HID],
    w2 [N,HID], b2 [N].  HID must be a multiple of 32."""
    st = SafeTensorsFile(path)
    for name in ("w1", "b1", "w2", "b2"):
        if not st.has(name):
            raise SystemExit(f"{path}: expected tensors 'w1','b1','w2','b2'")
    w1 = st.load_f32("w1")
    b1 = st.load_f32("b1")
    w2 = st.load_f32("w2")
    b2 = st.load_f32("b2")
    if (w1.ndim != 2 or w1.shape[0] % 32 != 0 or b1.shape != (w1.shape[0],) or
            w2.ndim != 2 or w2.shape[1] != w1.shape[0] or b2.shape != (w2.shape[0],)):
        raise SystemExit(
            f"{path}: bad MLP head shapes w1={w1.shape} b1={b1.shape} "
            f"w2={w2.shape} b2={b2.shape}")
    return w1, b1, w2, b2


def pack_mlp_layer1_a(w1_f32, b1_f32, fixed_exp, hidden_bits):
    """Exact packer quantization for the fixed-scale 896->HID MATMUL_RQ
    verdict layer (ReLU).  Returns (w1_q int8 [HID,H], bias_i32, mults,
    shifts); requant factor is mult / 2^(31 + shift)."""
    w1 = np.asarray(w1_f32, dtype=np.float32)
    b1 = np.asarray(b1_f32, dtype=np.float32)
    hid, H = w1.shape
    E = int(fixed_exp)
    F_H1 = int(hidden_bits)
    w1_q = np.zeros((hid, H), dtype=np.int8)
    mults = np.zeros(hid, dtype=np.int32)
    shifts = np.zeros(hid, dtype=np.int32)
    bias1 = np.zeros(hid, dtype=np.int32)
    bias_bound = 2147483647 - H * 16384
    for n in range(hid):
        row = w1[n].astype(np.float64)
        wmax = float(np.max(np.abs(row))) if row.size else 0.0
        if wmax <= 1e-30:
            w_scale = 0.5 * (2.0 ** (-(E - 12 + F_H1)))
            w1_q[n] = 0
        else:
            w_scale = wmax / 127.0
            w1_q[n] = np.clip(np.round(row / w_scale), -127, 127).astype(np.int8)
        p_target = w_scale * (2.0 ** (E - 12 + F_H1))
        # Requant factor = p_target = mult / 2^(31 + shift), with
        # mult in [2^30, INT32_MAX] and shift in [0, 31].
        s_lo = int(math.ceil(math.log2(0.5 / p_target)))
        s_hi = int(math.floor(
            math.log2((2.0 ** 31 - 1.0) / (p_target * (2.0 ** 31)))))
        s_lo = max(0, s_lo)
        s_hi = min(31, s_hi)
        p_mult = 0
        sh = s_hi
        while sh >= s_lo:
            cand = int(round(p_target * (2.0 ** (31 + sh))))
            if (1 << 30) <= cand <= 2147483647:
                p_mult = cand
                break
            sh -= 1
        if p_mult == 0:
            raise ValueError(
                f"MLP layer1 row {n}: p={p_target:.6g} not representable "
                f"for E={E}, F_H1={F_H1}; adjust --mlp-fixed-exp/--mlp-hidden-bits")
        mults[n] = p_mult
        shifts[n] = sh
        base = w_scale * (2.0 ** (E - 12))
        bq = int(round(float(b1[n]) / base)) if base != 0 else 0
        if abs(bq) > bias_bound:
            raise ValueError(
                f"MLP layer1 row {n}: bias_i32={bq} exceeds verifier bound {bias_bound}")
        bias1[n] = bq
    return w1_q, bias1, mults, shifts


def build_qwen2_plan(weights, seq_len, quant_mode, lm_ids=None, rope_theta=1000000.0,
                     verdict_head=None, verdict_mlp=None, fold_rmsnorm=False,
                     num_layers=None, ffn_keep_mask=None, mlp_mode="a",
                     mlp_hidden_bits=5, mlp_fixed_exp=8):
    """Build a high-fidelity SBLP v2 Plan for Qwen2-architecture safetensors weights.

    lm_ids, when given, are row ids into the embedding table (which is also
    the tied LM head). The head is sliced to exactly those rows and the plan
    stores no runtime row-id table; scores come out in lm_ids order.

    verdict_head=(W, bias), when given, replaces the LM head with a linear
    N-class classifier on the final hidden state, and the plan output is the
    N int32 scores. The final position is the newest real token by window
    policy construction, so one forward yields the verdict.

    Fixed-point conventions (integer-only, zero clipping on Qwen2.5 outliers):
      - Residual stream x: int32 Q12 (1/4096, range +/-524,288), exact ADD_RQ [1,1,0].
      - Embedding table: int8 with exact GATHER rescaling into int32 Q12.
      - RMSNorm: int32 Q12 -> int32 Q12 (overflow-safe per-row pre-shift).
      - Matmul inputs: per-row dynamic int8 + int32 exponent (ROW_EXP + ROW_QUANT_I8).
      - Q/K/V, RoPE, Attention: int16 Q7 (1/128, range +/-256), int32 softmax scores.
      - Gate/Up: int16 Q7 -> SwiGLU (Q14 sigmoid LUT) -> int32 Q12.
      - LM-head output: int32 Q8 logits (1/256).
    """
    emb_f32 = weights["model.embed_tokens.weight"]
    V, H = emb_f32.shape

    # Infer layer count, heads, FFN width from weight shapes.
    n_layers = 0
    while f"model.layers.{n_layers}.self_attn.q_proj.weight" in weights:
        n_layers += 1
    assert n_layers > 0, "no model.layers.0.self_attn.q_proj.weight found"

    kv_dim = weights["model.layers.0.self_attn.k_proj.weight"].shape[0]
    ffn = weights["model.layers.0.mlp.gate_proj.weight"].shape[0]
    # Qwen2.5-0.5B: H=896, kv_dim=128 -> head_dim=64, Hq=14, Hkv=2.
    head_dim = 64 if (H % 64 == 0 and kv_dim % 64 == 0) else min(kv_dim, H)
    hq = H // head_dim
    hkv = kv_dim // head_dim

    is_q4 = quant_mode == "int4"
    qfn = quantize_q4g32_matrix if is_q4 else quantize_q8g32_matrix
    op_mm = "Q4G32_MATMUL_RQ" if is_q4 else "Q8G32_MATMUL_RQ"
    op_lm = "Q4G32_LMHEAD_I32" if is_q4 else "Q8G32_LMHEAD_I32"
    blk_bytes = 18 if is_q4 else 36
    if verdict_head is not None and verdict_mlp is not None:
        raise ValueError("verdict_head and verdict_mlp are mutually exclusive")
    if mlp_mode not in ("a", "b"):
        raise ValueError(f"unknown mlp_mode {mlp_mode!r}")
    use_layers = n_layers if num_layers is None else int(num_layers)
    if use_layers < 1 or use_layers > n_layers:
        raise ValueError(f"num_layers={use_layers} outside 1..{n_layers}")
    masks = {}
    if ffn_keep_mask:
        for k, v in ffn_keep_mask.items():
            li = int(k)
            if li < 0 or li >= use_layers:
                continue
            idx = np.asarray(v, dtype=np.int64)
            if idx.ndim != 1 or idx.size == 0:
                raise ValueError(f"ffn mask layer {li}: empty or non-list")
            if idx.size % 32 != 0:
                raise ValueError(f"ffn mask layer {li}: size {idx.size} not %32")
            if idx.size >= ffn or idx.min() < 0 or idx.max() >= ffn:
                raise ValueError(f"ffn mask layer {li}: index outside 0..{ffn - 1}")
            if np.unique(idx).size != idx.size:
                raise ValueError(f"ffn mask layer {li}: duplicate indices")
            masks[li] = idx

    F_RES = 12    # residual stream: int32 Q12 (1/4096)
    F_QKV = 7     # Q/K/V & attention: int16 Q7 (1/128)
    F_MLP = 7     # gate/up: int16 Q7 (1/128)
    F_SW = 12     # SwiGLU output: int32 Q12 (1/4096)
    F_LOGIT = 8   # LM-head logits: int32 Q8 (1/256)

    p = F.Plan()
    ids_buf = p.arena_buf(F.U32, [seq_len])
    p.input0 = ids_buf.id

    # Quantize token embedding table to int8, then GATHER directly into int32 Q12
    # using exact (mult, shift) so embedding scale matches the residual stream.
    emb_scale = float(np.max(np.abs(emb_f32))) / 127.0 if emb_f32.size else 1.0
    emb_scale = max(emb_scale, 1e-6)
    emb_i8 = np.clip(np.round(emb_f32 / emb_scale), -128, 127).astype(np.int8)
    emb_const = p.const_bytes(F.I8, [V, H], emb_i8.tobytes())
    emb_factor = emb_scale * (1 << F_RES)
    emb_shift = max(0, min(30, int(math.floor(math.log2((1 << 22) / max(emb_factor, 1e-12))))))
    emb_mult = max(1, min((1 << 24), int(round(emb_factor * (1 << emb_shift)))))
    x = p.op(
        "GATHER",
        [ids_buf, emb_const],
        p.arena_buf(F.I32, [seq_len, H]),
        [emb_mult, emb_shift],
    )

    # Shared tables: RoPE cos/sin (Q1.14), Q14 sigmoid LUT on [-8, +8],
    # and causal softmax exp LUT.
    half = head_dim // 2
    inv_freq = np.array(
        [rope_theta ** (-2.0 * i / head_dim) for i in range(half)], dtype=np.float64
    )
    pos = np.arange(seq_len, dtype=np.float64)[:, None]
    ang = pos * inv_freq[None, :]
    cos_i16 = np.clip(np.round(np.cos(ang) * 16384.0), -32768, 32767).astype("<i2")
    sin_i16 = np.clip(np.round(np.sin(ang) * 16384.0), -32768, 32767).astype("<i2")
    cos_c = p.const_bytes(F.I16, [seq_len, half], cos_i16.tobytes())
    sin_c = p.const_bytes(F.I16, [seq_len, half], sin_i16.tobytes())

    # Sigmoid LUT in Q14 ([0..16384]) for x = (i - 128) / 16.0 in [-8, +8).
    sig_vals = []
    for i in range(256):
        xf = (i - 128) / 16.0
        yv = 1.0 / (1.0 + math.exp(-xf))
        sig_vals.append(max(0, min(16384, int(round(yv * 16384.0)))))
    sig_c = p.const_buf(F.I16, [256], sig_vals)

    exp_vals = [max(1, int(round(65536.0 * math.exp(-i / 16.0)))) for i in range(256)]
    exp_c = p.const_buf(F.I32, [256], exp_vals)

    # RMSNorm eps=1e-6 in Q16 of (int32 Q12)^2: 1e-6 * 4096^2 * 65536 = 1,099,512.
    rms_eps_q16 = int(round(1e-6 * ((1 << F_RES) ** 2) * 65536.0))
    qk_shift = 2 * F_QKV + int(round(math.log2(math.sqrt(head_dim)))) - 4

    def add_rmsnorm(inp, g_f32):
        # nq is Q8, gamma is Q14 -> nq*gamma is Q22; shift=10 -> int32 Q12.
        # With --fold-rmsnorm the gamma has been folded into the following
        # columns (or is supplied as a unit vector), so emit a unit gamma
        # constant (16384) and leave the runtime RMSNORM op unchanged.
        if fold_rmsnorm:
            g_i32 = np.full(len(g_f32), 16384, dtype="<i4")
        else:
            g_i32 = np.clip(np.round(g_f32 * 16384.0), -(1 << 23), (1 << 23)).astype("<i4")
        gc = p.const_bytes(F.I32, [len(g_i32)], g_i32.tobytes())
        return p.op("RMSNORM", [inp, gc], p.arena_buf(F.I32, list(inp.shape)), [22 - F_RES, rms_eps_q16])

    def quant_act(y):
        ng = y.shape[1] // 32
        exp = p.op("ROW_EXP", [y], p.arena_buf(F.I32, [seq_len, ng]), [-12, 24])
        q = p.op("ROW_QUANT_I8", [y, exp], p.arena_buf(F.I8, list(y.shape)))
        return q, exp

    def add_linear(a_q, a_exp, w_name, f_in, f_out, out_dt, b_name=None,
                   wf_override=None, fold_gamma=None):
        wf = wf_override if wf_override is not None else weights[w_name]
        bf = weights[b_name] if (b_name and b_name in weights) else None
        if fold_rmsnorm and fold_gamma is not None:
            wf = wf * fold_gamma[None, :]
        N, K = wf.shape
        wb, bi32, sh, _ = qfn(
            wf,
            act_scale=2.0 ** (-f_in),
            out_scale=2.0 ** (-f_out),
            bias_f32=bf,
            dyn_out_bits=f_out,
        )
        wc = p.const_bytes(F.U8, [N, (K // 32) * blk_bytes], wb)
        bc = p.const_bytes(F.I32, [N], bi32.tobytes()) if bi32 is not None else None
        sc = p.const_bytes(F.I32, [N], sh.tobytes())
        return p.op(op_mm, [a_q, wc, bc, sc, a_exp], p.arena_buf(out_dt, [seq_len, N]), [0, 0, K])

    for l in range(use_layers):
        pref = f"model.layers.{l}"
        gin = weights[f"{pref}.input_layernorm.weight"]
        gpost = weights[f"{pref}.post_attention_layernorm.weight"]
        xn = add_rmsnorm(x, gin)
        xn_q, xn_exp = quant_act(xn)
        fold_in = gin if fold_rmsnorm else None
        q = add_linear(xn_q, xn_exp, f"{pref}.self_attn.q_proj.weight", F_RES, F_QKV, F.I16, f"{pref}.self_attn.q_proj.bias", fold_gamma=fold_in)
        k = add_linear(xn_q, xn_exp, f"{pref}.self_attn.k_proj.weight", F_RES, F_QKV, F.I16, f"{pref}.self_attn.k_proj.bias", fold_gamma=fold_in)
        v = add_linear(xn_q, xn_exp, f"{pref}.self_attn.v_proj.weight", F_RES, F_QKV, F.I16, f"{pref}.self_attn.v_proj.bias", fold_gamma=fold_in)
        qr = p.op("ROPE_NEOX", [q, cos_c, sin_c], p.arena_buf(F.I16, [seq_len, H]), [hq, head_dim, 0])
        kr = p.op("ROPE_NEOX", [k, cos_c, sin_c], p.arena_buf(F.I16, [seq_len, kv_dim]), [hkv, head_dim, 0])
        att = p.op("GQA_CAUSAL_ATTN", [qr, kr, v, exp_c], p.arena_buf(F.I16, [seq_len, H]), [hq, hkv, head_dim, qk_shift])
        att_q, att_exp = quant_act(att)
        o = add_linear(att_q, att_exp, f"{pref}.self_attn.o_proj.weight", F_QKV, F_RES, F.I32)
        x = p.op("ADD_RQ", [x, o], p.arena_buf(F.I32, [seq_len, H]), [1, 1, 0])

        xn2 = add_rmsnorm(x, gpost)
        xn2_q, xn2_exp = quant_act(xn2)
        fold_post = gpost if fold_rmsnorm else None
        keep = masks.get(l)
        if keep is not None:
            ffn_l = int(keep.size)
            gate_w = weights[f"{pref}.mlp.gate_proj.weight"][keep, :]
            up_w = weights[f"{pref}.mlp.up_proj.weight"][keep, :]
            down_w = weights[f"{pref}.mlp.down_proj.weight"][:, keep]
        else:
            ffn_l = ffn
            gate_w = up_w = down_w = None
        gate = add_linear(xn2_q, xn2_exp, f"{pref}.mlp.gate_proj.weight", F_RES, F_MLP, F.I16, wf_override=gate_w, fold_gamma=fold_post)
        up = add_linear(xn2_q, xn2_exp, f"{pref}.mlp.up_proj.weight", F_RES, F_MLP, F.I16, wf_override=up_w, fold_gamma=fold_post)
        sw = p.op("SWIGLU_RQ", [gate, up, sig_c], p.arena_buf(F.I32, [seq_len, ffn_l]), [2 * F_MLP - F_SW])
        sw_q, sw_exp = quant_act(sw)
        down = add_linear(sw_q, sw_exp, f"{pref}.mlp.down_proj.weight", F_SW, F_RES, F.I32, wf_override=down_w)
        x = p.op("ADD_RQ", [x, down], p.arena_buf(F.I32, [seq_len, H]), [1, 1, 0])

    final_gamma = weights["model.norm.weight"]
    x_final = add_rmsnorm(x, final_gamma)

    if verdict_mlp is not None:
        w1, b1, w2, b2 = verdict_mlp
        if lm_ids:
            raise ValueError("verdict_mlp and lm_ids are mutually exclusive")
        if w1.ndim != 2 or w1.shape[1] != H or b1.shape != (w1.shape[0],):
            raise ValueError(f"verdict MLP layer1 must be [HID,{H}], got {w1.shape}")
        if w2.ndim != 2 or w2.shape[1] != w1.shape[0] or b2.shape != (w2.shape[0],):
            raise ValueError("verdict MLP layer2 shape mismatch")
        hid = w1.shape[0]
        w1 = w1.astype(np.float32)
        if fold_rmsnorm:
            w1 = w1 * final_gamma[None, :]
        b1 = b1.astype(np.float32)
        w2 = w2.astype(np.float32)
        b2 = b2.astype(np.float32)
        F_H1 = int(mlp_hidden_bits)
        if mlp_mode == "a":
            # Literal fixed-scale MATMUL_RQ(act=relu) path: x_final int32 Q12 ->
            # ROW_EXP with constant exponent E -> ROW_QUANT_I8 fixed scale ->
            # MATMUL_RQ per-row requant tables, ReLU -> i8 hidden @ 2^-F_H1.
            E = int(mlp_fixed_exp)
            exp1 = p.op("ROW_EXP", [x_final], p.arena_buf(F.I32, [seq_len]), [E, E])
            xq = p.op("ROW_QUANT_I8", [x_final, exp1], p.arena_buf(F.I8, [seq_len, H]))
            w1_q, bias1, mults, shifts = pack_mlp_layer1_a(w1, b1, E, F_H1)
            w1c = p.const_bytes(F.I8, [hid, H], w1_q.tobytes())
            b1c = p.const_bytes(F.I32, [hid], bias1.astype("<i4").tobytes())
            m1c = p.const_bytes(F.I32, [hid], mults.astype("<i4").tobytes())
            s1c = p.const_bytes(F.I32, [hid], shifts.astype("<i4").tobytes())
            h1 = p.op("MATMUL_RQ", [xq, w1c, b1c, m1c, s1c],
                      p.arena_buf(F.I8, [seq_len, hid]), [0, 0, 1])
        else:
            # Dynamic-exponent fallback: Q8/Q4 G32 matmul with activation ROW_EXP
            # -> LUT8 ReLU, then the same fixed-scale non-dynamic LMHEAD layer2.
            xf_q, xf_exp = quant_act(x_final)
            wb1, bi1, sh1, _ = qfn(
                w1, act_scale=2.0 ** (-F_RES), out_scale=2.0 ** (-F_H1),
                bias_f32=b1, dyn_out_bits=F_H1)
            wb1c = p.const_bytes(F.U8, [hid, (H // 32) * blk_bytes], wb1)
            b1c = p.const_bytes(F.I32, [hid], bi1.tobytes())
            s1c = p.const_bytes(F.I32, [hid], sh1.tobytes())
            lin1 = p.op(op_mm, [xf_q, wb1c, b1c, s1c, xf_exp],
                        p.arena_buf(F.I8, [seq_len, hid]), [0, 0, H])
            relu_tab = np.array([max(0, i - 128) for i in range(256)], dtype=np.int8)
            reluc = p.const_bytes(F.I8, [256], relu_tab.tobytes())
            h1 = p.op("LUT8", [lin1, reluc], p.arena_buf(F.I8, [seq_len, hid]))
        # Layer 2: fixed-scale i8 activation [seq,hid] -> int32 Q8 logits.
        # The tiny MLP layer2 always uses Q8G32_LMHEAD_I32, including in the
        # i4 package, so the head is independent of the transformer weight mode.
        n_out = w2.shape[0]
        wb2, bi2, sh2, bsh2 = quantize_q8g32_matrix(
            w2, act_scale=2.0 ** (-F_H1), out_scale=2.0 ** (-F_LOGIT),
            bias_f32=b2, for_lmhead=True, dyn_out_bits=None)
        if bsh2 > 24:
            raise ValueError(f"MLP layer2 bias_shift={bsh2} > 24")
        w2c = p.const_bytes(F.U8, [n_out, (hid // 32) * 36], wb2)
        b2c = p.const_bytes(F.I32, [n_out], bi2.tobytes())
        s2c = p.const_bytes(F.I32, [n_out], sh2.tobytes())
        logits = p.op("Q8G32_LMHEAD_I32", [h1, w2c, b2c, s2c, None],
                      p.arena_buf(F.I32, [n_out]), [0, int(bsh2), hid])
    else:
        xf_q, xf_exp = quant_act(x_final)
        head_bias = None
        if verdict_head is not None:
            if lm_ids:
                raise ValueError("verdict_head and lm_ids are mutually exclusive")
            lm_w, head_bias = verdict_head
            if lm_w.ndim != 2 or lm_w.shape[1] != H:
                raise ValueError(f"verdict head must be [N,{H}], got {lm_w.shape}")
            if head_bias.shape != (lm_w.shape[0],):
                raise ValueError("verdict head bias shape mismatch")
            if fold_rmsnorm:
                lm_w = lm_w.astype(np.float32) * final_gamma[None, :]
        else:
            lm_w = weights["lm_head.weight"] if "lm_head.weight" in weights else emb_f32
            if lm_ids:
                sel = np.asarray(lm_ids, dtype=np.int64)
                assert sel.ndim == 1 and sel.size > 0 and int(sel.max()) < lm_w.shape[0]
                lm_w = lm_w[sel]
        n_out = lm_w.shape[0]
        wb, bi32, sh, _ = qfn(
            lm_w,
            act_scale=2.0 ** (-F_RES),
            out_scale=2.0 ** (-F_LOGIT),
            bias_f32=head_bias,
            for_lmhead=True,
            dyn_out_bits=F_LOGIT,
        )
        lm_wc = p.const_bytes(F.U8, [n_out, (H // 32) * blk_bytes], wb)
        bc = p.const_bytes(F.I32, [n_out], bi32.tobytes()) if bi32 is not None else None
        lm_sc = p.const_bytes(F.I32, [n_out], sh.tobytes())
        logits = p.op(
            op_lm,
            [xf_q, lm_wc, bc, lm_sc, None, xf_exp],
            p.arena_buf(F.I32, [n_out]),
            [0, 0, H],
        )
    p.output = logits.id

    arena_bytes = p.pack_arena()
    pruned_note = ""
    if masks:
        kept = {str(l): int(masks[l].size) for l in sorted(masks)}
        pruned_note = f" ffn_kept={kept}"
    print(
        f"[pack] {quant_mode}: layers={use_layers}/{n_layers} H={H} FFN={ffn}{pruned_note} "
        f"V={V} seq={seq_len} fold_rmsnorm={fold_rmsnorm} "
        f"ops={len(p.ops)} bufs={len(p.bufs)} arena={arena_bytes/1024:.1f} KiB "
        f"weights={len(p.data)/(1024*1024):.2f} MiB"
    )
    return p


def main():
    ap = argparse.ArgumentParser(description="Pack HF Qwen2 safetensors (+ LoRA) into signed .sbm")
    ap.add_argument("--base", required=True, help="Base HF model.safetensors")
    ap.add_argument("--adapter", default="", help="Optional PEFT adapter.safetensors (F32)")
    ap.add_argument("--adapter-config", default="", help="Optional PEFT adapter_config.json")
    ap.add_argument("--save-merged", default="", help="Optional output path for merged F32 safetensors")
    ap.add_argument("--sk", required=True, help="64-byte SPHINCS+-BLAKE2s-128s secret key")
    ap.add_argument("--signer", default=os.path.join(os.path.dirname(__file__), "..", "build", "sbl-sign"),
                    help="Path to sbl-sign binary")
    ap.add_argument("--out-prefix", required=True, help="Output prefix (emits <prefix>-i4.sbm / -i8.sbm)")
    ap.add_argument("--quant", choices=["both", "int4", "int8"], default="both")
    ap.add_argument("--seq", type=int, default=None,
                    help="Fixed input token sequence length (default 64; 138 with --tokenizer)")
    ap.add_argument("--lm-ids", default="",
                    help="Optional comma-separated candidate token IDs in the base "
                         "model's vocabulary (rows kept in the tied head)")
    ap.add_argument("--vocab-remap", default="",
                    help="Optional vocab_remap.json (new_to_old) mapping --lm-ids "
                         "from the original vocabulary to the base model's vocabulary")
    ap.add_argument("--tokenizer", default="",
                    help="tokenizer.json; embeds the signed SBTK v1 meta section")
    ap.add_argument("--verdict-head", default="",
                    help="verdict head safetensors ('weight' [N,H], 'bias' [N]); "
                         "replaces the LM head with an N-class linear classifier")
    ap.add_argument("--verdict-mlp", default="",
                    help="2-layer MLP verdict head safetensors ('w1' [HID,H], "
                         "'b1' [HID], 'w2' [N,HID], 'b2' [N]); mutually "
                         "exclusive with --verdict-head")
    ap.add_argument("--mlp-mode", choices=["a", "b"], default="a",
                    help="--verdict-mlp layer-1 path: 'a' = fixed-scale "
                         "ROW_EXP/ROW_QUANT_I8 + MATMUL_RQ(act=relu) (default); "
                         "'b' = dynamic-exponent G32 matmul + LUT8 ReLU")
    ap.add_argument("--mlp-hidden-bits", type=int, default=5,
                    help="fixed-point fraction bits for the i8 hidden (layer 1 out)")
    ap.add_argument("--mlp-fixed-exp", type=int, default=8,
                    help="mlp-mode a: constant ROW_EXP exponent E for x_final")
    ap.add_argument("--fold-rmsnorm", action=argparse.BooleanOptionalAction,
                    default=True,
                    help="compile-time fold RMSNorm gammas into following "
                         "column weights / head first layer (default: on)")
    ap.add_argument("--num-layers", type=int, default=None,
                    help="static layer pruning: keep only model.layers.0..L-1 "
                         "before the final norm and verdict head")
    ap.add_argument("--ffn-keep-mask", default="",
                    help="JSON file of per-layer kept SwiGLU channel indices; "
                         "either {\"<layer>\": [...]} or {\"layers\": {...}}. "
                         "Each kept width must be a non-empty multiple of 32.")
    ap.add_argument("--window-policy", choices=["keep_head_tail", "fail_closed"],
                    default="keep_head_tail")
    ap.add_argument("--head-keep", type=int, default=24,
                    help="keep_head_tail: number of leading tokens kept on overflow")
    ap.add_argument("--pad-token", default=" log",
                    help="raw text of the left-pad token (must be one vocabulary token)")
    ap.add_argument("--classes", default="",
                    help="comma-separated verdict class names, row order; "
                         "defaults to the fixed corpus taxonomy")
    ap.add_argument("--conf-min", type=int, default=50)
    ap.add_argument("--conf-max", type=int, default=100)
    ap.add_argument("--conf-mul", type=lambda s: int(s, 0), default=0,
                    help="fixed-point confidence scale (decimal or 0x hex)")
    ap.add_argument("--conf-shift", type=int, default=0)
    args = ap.parse_args()

    lm_ids = [int(x) for x in args.lm_ids.split(",") if x.strip()] if args.lm_ids else None
    class_names = ([c.strip() for c in args.classes.split(",") if c.strip()]
                   if args.classes else list(VERDICT_CLASSES))
    if args.verdict_head and args.verdict_mlp:
        raise SystemExit("--verdict-head and --verdict-mlp are mutually exclusive")
    has_head = bool(args.verdict_head or args.verdict_mlp)
    if args.tokenizer and not has_head:
        raise SystemExit("--tokenizer requires --verdict-head or --verdict-mlp")
    if has_head and not args.tokenizer:
        raise SystemExit("--verdict-head/--verdict-mlp requires --tokenizer")
    verdict_head = load_verdict_head(args.verdict_head) if args.verdict_head else None
    verdict_mlp = load_verdict_mlp(args.verdict_mlp) if args.verdict_mlp else None
    n_head_rows = (verdict_head[0].shape[0] if verdict_head is not None else
                   (verdict_mlp[2].shape[0] if verdict_mlp is not None else None))
    if n_head_rows is not None and n_head_rows != len(class_names):
        raise SystemExit(
            f"verdict head has {n_head_rows} rows but "
            f"{len(class_names)} class names are configured")
    ffn_keep_mask = None
    if args.ffn_keep_mask:
        with open(args.ffn_keep_mask, "r", encoding="utf-8") as f:
            raw_mask = json.load(f)
        if isinstance(raw_mask, dict) and "layers" in raw_mask:
            raw_mask = raw_mask["layers"]
        if not isinstance(raw_mask, dict):
            raise SystemExit("--ffn-keep-mask must be a JSON object keyed by layer")
        ffn_keep_mask = {str(k): [int(x) for x in v] for k, v in raw_mask.items()}
    seq_len = args.seq if args.seq is not None else (138 if args.tokenizer else 64)
    merged = load_merged_weights(args.base, args.adapter or None, args.adapter_config or None)
    if args.vocab_remap:
        with open(args.vocab_remap, "r", encoding="utf-8") as f:
            new_to_old = json.load(f)["new_to_old"]
        old2new = {int(o): i for i, o in enumerate(new_to_old)}
        vocab = merged["model.embed_tokens.weight"].shape[0]
        if vocab != len(new_to_old):
            raise SystemExit(
                f"--vocab-remap has {len(new_to_old)} entries but {args.base} has "
                f"a {vocab}-row embedding table")
        if lm_ids is not None:
            missing = [i for i in lm_ids if i not in old2new]
            if missing:
                raise SystemExit(f"--lm-ids not in the pruned vocabulary: {missing}")
            lm_ids = [old2new[i] for i in lm_ids]
        print(f"[pack] vocab remap: {len(new_to_old)} rows, "
              f"lm rows {lm_ids if lm_ids is not None else '-'}")
    if args.save_merged:
        write_safetensors_f32(args.save_merged, merged)
        print(f"[pack] saved merged F32 safetensors: {args.save_merged}")

    with tempfile.TemporaryDirectory() as td:
        def sign_fn(h32):
            sig_p = os.path.join(td, "sig.bin")
            subprocess.run([args.signer, "sign-hash", args.sk, h32.hex(), sig_p], check=True)
            with open(sig_p, "rb") as sf:
                return sf.read()

        meta = b""
        if args.tokenizer:
            meta = F.build_sbtk_meta(
                args.tokenizer, seq_len, args.pad_token, args.window_policy,
                args.head_keep, class_names, args.conf_min, args.conf_max,
                args.conf_mul, args.conf_shift)
            print(f"[pack] SBTK meta: {len(meta)} B, classes={class_names}")

        modes = ["int4", "int8"] if args.quant == "both" else [args.quant]
        for mode in modes:
            suffix = "i4" if mode == "int4" else "i8"
            plan = build_qwen2_plan(
                merged, seq_len, mode, lm_ids=lm_ids, verdict_head=verdict_head,
                verdict_mlp=verdict_mlp, fold_rmsnorm=args.fold_rmsnorm,
                num_layers=args.num_layers, ffn_keep_mask=ffn_keep_mask,
                mlp_mode=args.mlp_mode, mlp_hidden_bits=args.mlp_hidden_bits,
                mlp_fixed_exp=args.mlp_fixed_exp)
            pkg, h = F.finish(plan, sign_fn, meta=meta)
            out_path = f"{args.out_prefix}-{suffix}.sbm"
            with open(out_path, "wb") as f:
                f.write(pkg)
            print(f"[pack] wrote {out_path} ({len(pkg)/(1024*1024):.2f} MiB, blake2s={h.hex()[:16]}...)")


if __name__ == "__main__":
    main()
