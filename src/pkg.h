/* SPDX-License-Identifier: GPL-2.0-or-later */
/*
 * Deployment package format.
 * Copyright (C) 2026 Nala Ginrut <roy@hardenedlinux.org>
 *
 *   [0, 64)              struct sbl_pkg_hdr
 *   sections             plan, data (constants), meta (opaque), 8-aligned,
 *                        inside [64, len - SBL_SIG_BYTES), non-overlapping
 *   [len - 7856, len)    SPHINCS+-BLAKE2s-128s signature over pkg_hash
 *   pkg_hash = BLAKE2s-256(bytes [0, len - 7856))
 */
#ifndef SBL_PKG_H
#define SBL_PKG_H

#include <stdint.h>

#define SBL_PKG_MAGIC 0x4b4c4253u /* "SBLK" */
#define SBL_PKG_VERSION 2u
#define SBL_SIG_BYTES 7856u /* SPHINCS+-BLAKE2s-128s (FIPS 205) */

struct sbl_pkg_hdr {
  uint32_t magic;
  uint16_t fmt_version;
  uint16_t abi_version;
  uint32_t flags;
  uint32_t plan_off, plan_len;
  uint32_t data_off, data_len;
  uint32_t meta_off, meta_len;
  uint32_t scratch_mem; /* must equal the plan's arena_bytes */
  uint32_t reserved[6];
};

#endif
