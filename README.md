<!-- SPDX-License-Identifier: GPL-2.0-or-later -->
# sonicboom-lite (sbl)

A small, integer-only executor for signed model packages compiled by SonicBoom. It is meant to run where a full inference engine cannot: inside the Linux kernel (animula-boom, VED), in user-space daemons, and on microcontrollers.

- Freestanding C11: no libc, no floating point, no allocation, no global mutable state, no code generation. Reentrant; the scalar path is safe in atomic context.
- Every package is hash-checked (BLAKE2s-256) and signature-checked (Ed25519), then the plan is verified: after the verifier accepts it, the executor cannot read or write out of bounds or overflow, for any input.
- Results are bit-identical across compilers and CPUs. `docs/semantics.md` is the definition.

## Layout
| path | content |
|---|---|
| `include/sbl.h` | public API |
| `src/int.h` | integer semantics (rounding shifts, requantization, isqrt) |
| `src/kern_scalar.c` | operator routines, scalar reference |
| `src/plan.c` | plan verifier and executor |
| `src/sbl.c`, `src/pkg.h` | package check, load, choose |
| `src/blake2s.c` | BLAKE2s (RFC 7693) |
| `third_party/monocypher` | Ed25519 verification (Monocypher 4.0.2, BSD-2 / CC0) |
| `tools/sblfmt.py`, `tools/sblref.py` | reference package writer and independent Python reference |
| `tests/` | unit tests, end-to-end tests against the Python reference, verifier fuzzing |

## Build and test
```
make            # build/libsbl.a
make test       # freestanding check, licence check, unit, end-to-end, fuzz (ASan + UBSan)
```
Tests need Python 3 with `cryptography` (for signing test packages).

## Licence
GPL-2.0-or-later (see COPYING), so it can be linked into the Linux kernel and into GPLv3 programs. Third-party code is limited to GPLv2-compatible licences.
