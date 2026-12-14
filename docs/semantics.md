<!-- SPDX-License-Identifier: GPL-2.0-or-later -->
# sonicboom-lite integer semantics (format version 1)

This is the normative definition. `src/int.h` and `src/kern_scalar.c` implement it in C; `tools/sblref.py` implements it independently in Python; the Lean model (later) formalizes it. All three must agree bit for bit.

## Primitives
- `sat8(x) = min(127, max(-128, x))`
- `rshift_round(x, n)`: for `n = 0`, `x`; otherwise `sign(x) * floor((|x| + 2^(n-1)) / 2^n)` (round to nearest, ties away from zero).
- `div_round(a, b)` for `b > 0`: `sign(a) * floor((|a| + floor(b/2)) / b)`.
- `isqrt(v) = floor(sqrt(v))` for `0 <= v < 2^64`.
- `requant(acc, mult, shift) = sat8(rshift_round(acc * mult, 31 + shift))` with `2^30 <= mult < 2^31`, `0 <= shift <= 31`. This represents a scale in `[2^-32, 1)`.

## Operators
Tensors are row-major. "rows" = product of all dims except the last.

| op | definition | load-time checks |
|---|---|---|
| MATMUL_RQ | `out[m,n] = act(requant(bias[n] + Σ_k a[m,k]·w[n,k], mult_n, shift_n))`; `act` = identity or `max(0, ·)`; mult/shift per tensor (params) or per channel (const tables) | `K <= 131071`; `|bias[n]| <= 2^31-1 - 16384·K`; mult/shift ranges; bias, tables are constants |
| MATMUL_I32 | `out[m,n] = bias[n] + Σ_k a[m,k]·w[n,k]` (int32) | same K and bias bounds |
| ADD_RQ | `out = sat8(rshift_round(a·ma + b·mb, s))` | same shapes; `0 <= s <= 62` |
| LUT8 | `out = table[x + 128]` | table: const int8[256] |
| SOFTMAX | per row: `e_i = T[max(row) - x_i]`, `S = Σ e_i`, `out_i = floor((254·e_i + S) / (2S))` (int8 in [0,127], scale 1/127) | T: const int32[256], `T[0] >= 1`, `0 <= T[i] <= 65536`; row length `<= 32767` |
| LAYERNORM | per row of length L: `μ = div_round(Σx, L)`, `d_i = x_i - μ`, `σq = isqrt(floor(Σd² · 2^16 / L))`, `n_i = σq ? div_round(d_i · 2^15, σq) : 0`, `out_i = sat8(rshift_round(n_i·γ_i + β_i, shift))` | `L <= 65535`; `|γ_i| <= 2^24`; `0 <= shift <= 62` |
| GATHER | `out[t,:] = table[ids[t],:]` | shapes; ids checked at run time (`>= V` is an input error) |
| MEANPOOL | `out[d] = sat8(div_round(Σ_t x[t,d], T))` | shapes |
| TRANSPOSE | `out[j,i] = x[i,j]` | shapes |
| RMSNORM (v2) | `rms_q = isqrt(floor(Σ x² · 2^16 / L) + eps_q16)`, `n = div_round(x · 2^15, rms_q)`, `out = sat8(rshift_round(n · γ, shift))` | `L <= 65535`; `|γ| <= 2^24`; `0 <= shift <= 62` |
| ROPE_NEOX (v2) | NeoX half-split Q1.14 rotation using precomputed `cos/sin` `int16` tables (`>> 14`) | even `D <= 256`; `pos_offset + T <= max_seq` |
| SWIGLU_RQ (v2) | `out[i] = sat8(rshift_round(silu_lut[gate[i]+128] · up[i], shift))` | `silu_lut`: const `int16[256]`; `0 <= shift <= 62` |
| GQA_CAUSAL_ATTN (v2) | outer loop over `kv_head`; causal mask `j <= t`; scaled `int8` QK dot; `exp_tab` softmax; weighted `V` | `T <= 2048`; `D <= 256`; `Hq % Hkv == 0` |
| Q4G32_MATMUL_RQ (v2) | symmetric `int4` group-32 (`w_u4 = w_s4 + 8`, 18 B/32: 16 B split nibbles + `int16` `scale_g`), `dot32 = dot(w_u4, a) - 8·Σa`, `acc64 += dot32 · scale_g`, optional `bias << bias_shift`, row-shared `shift` | `K % 32 == 0`, `K <= 65536`, `0 <= shift <= 62`, `0 <= bias_shift <= 24` |
| Q8G32_MATMUL_RQ (v2) | symmetric `int8` group-32 (36 B/32: 32 B `int8` + `int16` `scale_g` + `int16` `w_sum`), `acc64 += dot32 · scale_g`, row-shared `shift` | same K and shift bounds |
| Q4G32_LMHEAD_I32 / Q8G32_LMHEAD_I32 (v2) | evaluates only final row `t = T-1` over `row_ids` (static or runtime K-row pruned via `sbl_choose`) -> `int32` | `row_ids[i] < V`; same K and shift bounds |

Under the load-time checks, no intermediate value exceeds the range of the C type that holds it (int32 accumulators, int64 elsewhere).

## Plan-level rules (verifier)
- Buffers: valid dtype (`I8`, `I32`, `U16`, `U32`, `I16`, `U8`), rank 1–4, no zero dims, unused dims are 1, at most 2^31 elements, 4-byte aligned offsets, inside the arena or the constant section.
- Ops in order; every arena buffer is written by exactly one op (plan inputs by none) and read only after it is written. Plan inputs and constants are never written.
- Two arena buffers whose lifetimes (definition to last read, inclusive) intersect do not overlap in the arena.
- The output is an int32 vector computed by an op.
- Limits: 4096 buffers, 4096 ops.

## Package (.sbm / SBLK v2)
`BLAKE2s-256` over everything before the trailing 7856-byte **SPHINCS+-BLAKE2s-128s** (FIPS 205 / SLH-DSA) post-quantum signature; the signature signs that 32-byte hash. `sbl_load` copies the package into model memory first and checks only the copy.

## Embedded tokenizer and verdict meta (SBTK v1)
A package whose `meta_len` is nonzero carries a signed **SBTK v1** section
starting with a fixed 1120-byte little-endian header. The meta is inside the
signed body; corrupting it therefore fails the signature check before parsing
(a correctly signed but inconsistent meta fails with `SBL_E_FORMAT`). A package
with `meta_len == 0` has no tokenizer; `sbl_has_tokenizer` returns 0 and the
`eval_text` API returns `SBL_E_ARG`.

Header fields (byte offsets): `magic` 0 = `0x4b544253` ("SBTK"), `version` 4 =
1, `hdr_bytes` 6 = 1120, `flags` 8 = 0, `vocab_size` 12, `n_merges` 16,
`seq_len` 20 (1..4096), `pad_token_id` 24, `bos_token_id` 28 and `eos_token_id`
32 (`0xffffffff` = absent), `window_policy` 36, `head_keep_tokens` 40,
`vocab_off`/`vocab_len` 44/48, `merges_off`/`merges_len` 52/56,
`verdict_off`/`verdict_len` 60/64, `n_classes` 68 (1..32),
`class_off`/`class_len` 72/76, `calib_off`/`calib_len` 80/84 (16),
`reserved[2]` 88/92 = 0, `byte_map[256]` 96..1120.

- `vocab`: `vocab_size` NUL-terminated token strings (1..255 bytes), in id
  order; ids are contiguous `0..vocab_size-1`.
- `byte_map[256]`: byte -> base token id; every value must be `< vocab_size`.
- `merges`: `n_merges` 16-byte entries `left u32, right u32, merged u32,
  rank u32`, sorted by `(left, right)` and strictly increasing; all ids are
  `< vocab_size` and `rank < n_merges`. This is the Qwen2/GPT-2 rank table:
  per pass, the minimum-rank pair is merged at all non-overlapping positions.
- `class_off`/`class_len` and `calib_off` lie inside the verdict block. Class
  names are length-prefixed (`[a-z0-9-]`, 1..31 bytes), one per class in score
  order; the blob is consumed exactly by `n_classes` names. Calibration is
  four u32: `conf_min`, `conf_max`, `conf_mul`, `conf_shift` with
  `50 <= conf_min <= conf_max <= 100` and `conf_shift <= 31`.
- All offsets are 8-byte aligned, at or after the header, inside the meta, and
  the vocab/merges/verdict regions do not overlap.

Tokenization (`sbl_tokenize`) is byte-level BPE with the Qwen2 pre-tokenizer
(the GPT-2 contractions and letter/number/symbol/whitespace alternatives).
Bytes are mapped through the byte-level alphabet to `byte_map` ids, merged
per pre-token with the rank table, and written one id per output slot
(`max_ids >= len(text)`); no windowing or padding is applied.

The pre-tokenizer is defined on bytes: ASCII letters and digits take the
regex letter/number classes, and every other byte (including non-ASCII UTF-8
bytes) is a symbol.  This is exactly the Qwen2/GPT-2 pipeline for the ASCII
event-stream corpus.  Text mixing non-ASCII letters with adjacent ASCII
punctuation can pre-tokenize differently from a code-point regex; arbitrary
byte sequences are therefore checked against the byte-domain reference, while
the corpus and the ASCII/UTF-8 edge set are checked against HF token-for-token.

Window policy (`sbl_eval_ids`, `sbl_eval_text`):
- `0` fail_closed: an input longer than `seq_len` is `SBL_E_INPUT`.
- `1` keep_head_tail: the first `head_keep_tokens` ids and the last
  `seq_len - head_keep_tokens` ids form the window, the final position is the
  newest real token, and `SBL_EVAL_F_TRUNCATED` is set. Shorter inputs are
  left-padded with `pad_token_id` (no flag).

The plan contract for an eval package: input 0 is `U32 [seq_len]`; there is a
`GATHER` over a table with `vocab_size` rows reading input 0; output is
`I32 [n_classes]`. The final head reads the last window position, so one
fixed-window forward is the verdict (no autoregression).

Class order is fixed: the packer/trainer write row 0 = `benign`, then the
attack categories, then a reserved row. This implementation uses `benign,
anomaly, credential-access, defense-evasion, discovery, execution,
exfiltration, lateral-movement, persistence, privilege-escalation, other`
(11 rows; `other` has no weight).

Confidence is integer-only: with `s = scores[top1] - scores[top2]` (clamped to
`[0, 2^31-1]`),
`conf = min(conf_max, conf_min + ((s * conf_mul) >> conf_shift))`, so it is in
`[conf_min, conf_max]` and ties give `conf_min`. `sbl_format_verdict` writes

```
(verdict (v 1) (attack <#t|#f>) (category <name>) (conf <50..100>) (truncated <#t|#f>))
```

`attack` is `top1 != 0`, `category` is the top-1 class name and `truncated`
comes from `SBL_EVAL_F_TRUNCATED`. The call returns the byte count excluding
the NUL and `SBL_E_MEM` (leaving `buf[0] = 0`) if `cap` is too small.
