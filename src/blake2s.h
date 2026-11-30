/* SPDX-License-Identifier: GPL-2.0-or-later */
/* BLAKE2s (RFC 7693). Copyright (C) 2026 Nala Ginrut <roy@hardenedlinux.org> */
#ifndef SBL_BLAKE2S_H
#define SBL_BLAKE2S_H

#include <stddef.h>
#include <stdint.h>

/* outlen 1..32, keylen 0..32. Returns 0 on success. */
int sbl_blake2s(uint8_t *out, size_t outlen, const uint8_t *key, size_t keylen,
                const uint8_t *in, size_t inlen);

#endif
