<!-- SPDX-License-Identifier: GPL-2.0-or-later -->
# sonicboom-lite (sbl)

A small, integer-only executor for signed model packages compiled by SonicBoom. It is meant to run where a full inference engine cannot: inside the Linux kernel (animula-boom, VED), in user-space daemons, and on microcontrollers.

- Freestanding C11: no libc, no floating point, no allocation, no global mutable state, no code generation. Reentrant; the scalar path is safe in atomic context.
- Every `.sbm` package is hash-checked (BLAKE2s-256) and post-quantum signature-checked (SPHINCS+-BLAKE2s-128s, FIPS 205), then the plan is verified: after the verifier accepts it, the executor cannot read or write out of bounds or overflow, for any input.
- Results are bit-identical across compilers and CPUs (scalar, AVX2, AVX-VNNI). `docs/semantics.md` is the definition.

## Layout
| path | content |
|---|---|
| `include/sbl.h` | public API |
| `src/int.h` | integer semantics (rounding shifts, requantization, isqrt) |
| `src/kern_scalar.c` | operator routines, scalar reference (v1 + SBLP v2 Qwen2.5-0.5B fixed-point ops) |
| `src/kern_x86.c` | optional x86-64 AVX2 / AVX-VNNI bit-identical ukernels (group-32 int4/int8) |
| `src/plan.c` | plan verifier and executor (with runtime K-row LM-head pruning) |
| `src/sbl.c`, `src/pkg.h` | `.sbm` package check, load, choose |
| `src/blake2s.c` | BLAKE2s (RFC 7693) |
| `src/spx_b2s.c` | stateless post-quantum SPHINCS+-BLAKE2s-128s verification (zero third-party code) |
| `tools/sbl-sign.c` | host-side SPHINCS+-BLAKE2s-128s keygen and signer |
| `tools/pack_qwen2_sbm.py` | offline HF `safetensors` (+ PEFT LoRA adapter) to `int4`/`int8` `.sbm` packer |
| `tools/sblfmt.py`, `tools/sblref.py` | reference package writer and independent Python reference |
| `tests/` | unit tests, end-to-end tests, SIMD bit-identity & P-core bench, verifier fuzzing |

## Build and test
```
make            # build/libsbl.a + build/sbl-sign
make test       # freestanding check, licence check, unit, e2e, SIMD bit-identity, fuzz (ASan + UBSan)
```
Tests need Python 3 (stdlib only; `pack_qwen2_sbm.py` needs `numpy`).

## Licence
GPL-2.0-or-later (see COPYING), with zero third-party code, so it links cleanly into the Linux kernel and GPLv3 programs.
