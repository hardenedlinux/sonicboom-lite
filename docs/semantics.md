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

Under the load-time checks, no intermediate value exceeds the range of the C type that holds it (int32 accumulators, int64 elsewhere).

## Plan-level rules (verifier)
- Buffers: valid dtype, rank 1–4, no zero dims, unused dims are 1, at most 2^31 elements, 4-byte aligned offsets, inside the arena or the constant section.
- Ops in order; every arena buffer is written by exactly one op (plan inputs by none) and read only after it is written. Plan inputs and constants are never written.
- Two arena buffers whose lifetimes (definition to last read, inclusive) intersect do not overlap in the arena.
- The output is an int32 vector computed by an op.
- Limits: 4096 buffers, 4096 ops.

## Package
`BLAKE2s-256` over everything before the trailing 64-byte Ed25519 signature; the signature signs that 32-byte hash. `sbl_load` copies the package into model memory first and checks only the copy.
