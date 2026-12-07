/* SPDX-License-Identifier: GPL-2.0-or-later */
/*
 * Stateless post-quantum signature verification: SPHINCS+-BLAKE2s-128s
 * (FIPS 205 / SLH-DSA 128s-simple parameter set instantiated with BLAKE2s-256).
 *
 * Freestanding C11: no libc, no floating point, no allocation.
 * Matches animula-ng's core/sig.c bit-for-bit so .lef and .sbm share one
 * keypair and verification primitive.
 *
 * Copyright (C) 2026 Nala Ginrut <roy@hardenedlinux.org>
 */
#ifndef SBL_SPX_B2S_H
#define SBL_SPX_B2S_H

#include <stddef.h>
#include <stdint.h>

#define SBL_SPX_PK_BYTES 32u    /* PK.seed (16) || PK.root (16) */
#define SBL_SPX_SK_BYTES 64u    /* SK.seed || SK.prf || PK.seed || PK.root */
#define SBL_SPX_SIG_BYTES 7856u /* R(16) + FORS(2912) + HT(4928) */
#define SBL_SPX_KEYID_BYTES 8u

void sbl_spx_key_id(const uint8_t pk[SBL_SPX_PK_BYTES],
                    uint8_t out[SBL_SPX_KEYID_BYTES]);

/* Returns 0 if signature verifies, -1 otherwise. */
int sbl_spx_verify(const uint8_t *msg, size_t msg_len,
                   const uint8_t sig[SBL_SPX_SIG_BYTES],
                   const uint8_t pk[SBL_SPX_PK_BYTES]);

#endif /* SBL_SPX_B2S_H */
