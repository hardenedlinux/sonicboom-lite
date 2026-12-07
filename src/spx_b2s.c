/* SPDX-License-Identifier: GPL-2.0-or-later */
/*
 * Stateless post-quantum signature verification: SPHINCS+-BLAKE2s-128s.
 *
 * Pure hash-based construction (FIPS 205 / SPHINCS+ 128s-simple parameter
 * set: n=16, h=63, d=7, hp=9, a=12, k=14, w=16, len=35) instantiated with
 * BLAKE2s-256. Bit-identical to animula-ng's core/sig.c.
 *
 * Copyright (C) 2026 Nala Ginrut <roy@hardenedlinux.org>
 */
#include "spx_b2s.h"
#include "blake2s.h"

#define SPX_N 16u
#define SPX_D 7u
#define SPX_HP 9u
#define SPX_A 12u
#define SPX_K 14u
#define SPX_W 16u
#define SPX_LEN1 32u
#define SPX_LEN2 3u
#define SPX_LEN (SPX_LEN1 + SPX_LEN2)
#define SPX_ADRS_LEN 32u
#define SPX_FORS_BYTES (SPX_K * (1u + SPX_A) * SPX_N)
#define SPX_WOTS_BYTES (SPX_LEN * SPX_N)
#define SPX_LAYER_BYTES ((SPX_LEN + SPX_HP) * SPX_N)
#define SPX_DIGEST_BYTES 30u
#define SPX_TREE_MASK ((uint64_t)0x003FFFFFFFFFFFFFULL)
#define SPX_LEAF_MASK 0x1FFu

enum {
  ADRS_WOTS_HASH = 0u,
  ADRS_WOTS_PK = 1u,
  ADRS_TREE = 2u,
  ADRS_FORS_TREE = 3u,
  ADRS_FORS_ROOTS = 4u
};

static const uint8_t KEY_ID_DOMAIN[15] = {
    'a', 'n', '-', 'l', 'e', 'f', '-', 'k', 'e', 'y', 'i', 'd', '-', 'v', '1'};
static const uint8_t MSG_DOMAIN[15] = {
    'a', 'n', '-', 'l', 'e', 'f', '-', 's', 'i', 'g', '-', 'v', '1', '-', 'm'};
static const uint8_t HMSG_DOMAIN[14] = {
    'a', 'n', '-', 's', 'p', 'x', '-', 'h', 'm', 's', 'g', '-', 'v', '1'};

static void spx_cpy(uint8_t *dst, const uint8_t *src, size_t n) {
  for (size_t i = 0; i < n; i++) dst[i] = src[i];
}

static void spx_zero(uint8_t *dst, size_t n) {
  for (size_t i = 0; i < n; i++) dst[i] = 0;
}

static void put_be32(uint8_t *dst, uint32_t v) {
  dst[0] = (uint8_t)(v >> 24);
  dst[1] = (uint8_t)(v >> 16);
  dst[2] = (uint8_t)(v >> 8);
  dst[3] = (uint8_t)v;
}

static void put_be64(uint8_t *dst, uint64_t v) {
  put_be32(dst, (uint32_t)(v >> 32));
  put_be32(dst + 4u, (uint32_t)v);
}

static void adrs_set_layer(uint8_t adrs[SPX_ADRS_LEN], uint32_t layer) {
  put_be32(adrs, layer);
}

static void adrs_set_tree(uint8_t adrs[SPX_ADRS_LEN], uint64_t tree) {
  put_be32(adrs + 4u, 0u);
  put_be64(adrs + 8u, tree);
}

static void adrs_set_type(uint8_t adrs[SPX_ADRS_LEN], uint32_t type) {
  put_be32(adrs + 16u, type);
  spx_zero(adrs + 20u, 12u);
}

static void adrs_set_kp(uint8_t adrs[SPX_ADRS_LEN], uint32_t kp) {
  put_be32(adrs + 20u, kp);
}

static void adrs_set_word6(uint8_t adrs[SPX_ADRS_LEN], uint32_t v) {
  put_be32(adrs + 24u, v);
}

static void adrs_set_word7(uint8_t adrs[SPX_ADRS_LEN], uint32_t v) {
  put_be32(adrs + 28u, v);
}

static void thash1(uint8_t out[SPX_N], const uint8_t pk_seed[SPX_N],
                   const uint8_t adrs[SPX_ADRS_LEN], const uint8_t in[SPX_N]) {
  uint8_t buf[SPX_ADRS_LEN + SPX_N];
  spx_cpy(buf, adrs, SPX_ADRS_LEN);
  spx_cpy(buf + SPX_ADRS_LEN, in, SPX_N);
  (void)sbl_blake2s(out, SPX_N, pk_seed, SPX_N, buf, sizeof(buf));
}

static void thash2(uint8_t out[SPX_N], const uint8_t pk_seed[SPX_N],
                   const uint8_t adrs[SPX_ADRS_LEN], const uint8_t left[SPX_N],
                   const uint8_t right[SPX_N]) {
  uint8_t buf[SPX_ADRS_LEN + 2u * SPX_N];
  spx_cpy(buf, adrs, SPX_ADRS_LEN);
  spx_cpy(buf + SPX_ADRS_LEN, left, SPX_N);
  spx_cpy(buf + SPX_ADRS_LEN + SPX_N, right, SPX_N);
  (void)sbl_blake2s(out, SPX_N, pk_seed, SPX_N, buf, sizeof(buf));
}

static uint32_t fors_index(const uint8_t md[21], uint32_t i) {
  uint32_t g = (i >> 1) * 3u;
  if ((i & 1u) == 0u)
    return (((uint32_t)md[g] << 4) | ((uint32_t)md[g + 1u] >> 4)) & 0xFFFu;
  return ((((uint32_t)md[g + 1u] & 0x0Fu) << 8) | (uint32_t)md[g + 2u]) & 0xFFFu;
}

static void fors_pk_from_sig(uint8_t pk_out[SPX_N],
                             const uint8_t sig[SPX_FORS_BYTES],
                             const uint8_t md[21],
                             const uint8_t pk_seed[SPX_N],
                             uint8_t adrs[SPX_ADRS_LEN], uint32_t kp) {
  uint8_t roots[SPX_ADRS_LEN + SPX_K * SPX_N];
  spx_zero(roots, sizeof(roots));
  adrs_set_type(adrs, ADRS_FORS_TREE);
  adrs_set_kp(adrs, kp);

  for (uint32_t i = 0u; i < SPX_K; i++) {
    uint32_t off = i * (1u + SPX_A) * SPX_N;
    uint32_t idx = fors_index(md, i);
    uint32_t tidx = (i << SPX_A) + idx;
    uint8_t node[SPX_N];

    adrs_set_word6(adrs, 0u);
    adrs_set_word7(adrs, tidx);
    thash1(node, pk_seed, adrs, sig + off);

    for (uint32_t h = 0u; h < SPX_A; h++) {
      const uint8_t *auth = sig + off + (1u + h) * SPX_N;
      uint32_t right_child = tidx & 1u;
      tidx >>= 1;
      adrs_set_word6(adrs, h + 1u);
      adrs_set_word7(adrs, tidx);
      if (right_child == 0u)
        thash2(node, pk_seed, adrs, node, auth);
      else
        thash2(node, pk_seed, adrs, auth, node);
    }
    spx_cpy(roots + SPX_ADRS_LEN + i * SPX_N, node, SPX_N);
  }

  adrs_set_type(adrs, ADRS_FORS_ROOTS);
  adrs_set_kp(adrs, kp);
  spx_cpy(roots, adrs, SPX_ADRS_LEN);
  (void)sbl_blake2s(pk_out, SPX_N, pk_seed, SPX_N, roots, sizeof(roots));
}

static void wots_pk_from_sig(uint8_t pk_out[SPX_N],
                             const uint8_t sig[SPX_WOTS_BYTES],
                             const uint8_t msg[SPX_N],
                             const uint8_t pk_seed[SPX_N],
                             uint8_t adrs[SPX_ADRS_LEN], uint32_t kp) {
  uint8_t digits[SPX_LEN];
  uint8_t buf[SPX_ADRS_LEN + SPX_LEN * SPX_N];
  uint32_t csum = 0u;

  spx_zero(buf, sizeof(buf));
  for (uint32_t i = 0u; i < SPX_N; i++) {
    uint8_t hi = (uint8_t)(msg[i] >> 4);
    uint8_t lo = (uint8_t)(msg[i] & 0x0Fu);
    digits[2u * i] = hi;
    digits[2u * i + 1u] = lo;
    csum += (SPX_W - 1u - (uint32_t)hi) + (SPX_W - 1u - (uint32_t)lo);
  }
  digits[SPX_LEN1] = (uint8_t)((csum >> 8) & 0x0Fu);
  digits[SPX_LEN1 + 1u] = (uint8_t)((csum >> 4) & 0x0Fu);
  digits[SPX_LEN1 + 2u] = (uint8_t)(csum & 0x0Fu);

  adrs_set_type(adrs, ADRS_WOTS_HASH);
  adrs_set_kp(adrs, kp);

  for (uint32_t i = 0u; i < SPX_LEN; i++) {
    uint8_t cur[SPX_N];
    uint32_t start = digits[i];
    spx_cpy(cur, sig + i * SPX_N, SPX_N);
    adrs_set_word6(adrs, i);
    for (uint32_t s = start; s < SPX_W - 1u; s++) {
      adrs_set_word7(adrs, s);
      thash1(cur, pk_seed, adrs, cur);
    }
    spx_cpy(buf + SPX_ADRS_LEN + i * SPX_N, cur, SPX_N);
  }

  adrs_set_type(adrs, ADRS_WOTS_PK);
  adrs_set_kp(adrs, kp);
  spx_cpy(buf, adrs, SPX_ADRS_LEN);
  (void)sbl_blake2s(pk_out, SPX_N, pk_seed, SPX_N, buf, sizeof(buf));
}

void sbl_spx_key_id(const uint8_t pk[SBL_SPX_PK_BYTES],
                    uint8_t out[SBL_SPX_KEYID_BYTES]) {
  (void)sbl_blake2s(out, SBL_SPX_KEYID_BYTES, KEY_ID_DOMAIN,
                    sizeof(KEY_ID_DOMAIN), pk, SBL_SPX_PK_BYTES);
}

int sbl_spx_verify(const uint8_t *msg, size_t msg_len,
                   const uint8_t sig[SBL_SPX_SIG_BYTES],
                   const uint8_t pk[SBL_SPX_PK_BYTES]) {
  const uint8_t *pk_seed = pk;
  const uint8_t *pk_root = pk + SPX_N;
  uint8_t mhash[32];
  uint8_t hmsg_in[SPX_N + SPX_N + SPX_N + 32u];
  uint8_t digest[SPX_DIGEST_BYTES];
  uint8_t adrs[SPX_ADRS_LEN];
  uint8_t root[SPX_N];
  uint64_t idx_tree = 0u;
  uint32_t idx_leaf;
  uint8_t diff = 0u;

  if ((!msg && msg_len > 0u) || !sig || !pk) return -1;

  spx_zero(mhash, sizeof(mhash));
  spx_zero(digest, sizeof(digest));
  spx_zero(adrs, sizeof(adrs));

  (void)sbl_blake2s(mhash, sizeof(mhash), MSG_DOMAIN, sizeof(MSG_DOMAIN), msg,
                    msg_len);
  spx_cpy(hmsg_in, sig, SPX_N);
  spx_cpy(hmsg_in + SPX_N, pk_seed, SPX_N);
  spx_cpy(hmsg_in + 2u * SPX_N, pk_root, SPX_N);
  spx_cpy(hmsg_in + 3u * SPX_N, mhash, sizeof(mhash));
  (void)sbl_blake2s(digest, sizeof(digest), HMSG_DOMAIN, sizeof(HMSG_DOMAIN),
                    hmsg_in, sizeof(hmsg_in));

  for (uint32_t i = 0u; i < 7u; i++)
    idx_tree = (idx_tree << 8) | (uint64_t)digest[21u + i];
  idx_tree &= SPX_TREE_MASK;
  idx_leaf =
      (((uint32_t)digest[28] << 8) | (uint32_t)digest[29]) & SPX_LEAF_MASK;

  adrs_set_layer(adrs, 0u);
  adrs_set_tree(adrs, idx_tree);
  fors_pk_from_sig(root, sig + SPX_N, digest, pk_seed, adrs, idx_leaf);

  for (uint32_t layer = 0u; layer < SPX_D; layer++) {
    uint32_t loff = SPX_N + SPX_FORS_BYTES + layer * SPX_LAYER_BYTES;
    const uint8_t *lsig = sig + loff;
    uint8_t node[SPX_N];
    uint32_t tidx = idx_leaf;

    adrs_set_layer(adrs, layer);
    adrs_set_tree(adrs, idx_tree);
    wots_pk_from_sig(node, lsig, root, pk_seed, adrs, idx_leaf);

    adrs_set_type(adrs, ADRS_TREE);
    for (uint32_t h = 0u; h < SPX_HP; h++) {
      const uint8_t *auth = lsig + SPX_WOTS_BYTES + h * SPX_N;
      uint32_t right_child = tidx & 1u;
      tidx >>= 1;
      adrs_set_word6(adrs, h + 1u);
      adrs_set_word7(adrs, tidx);
      if (right_child == 0u)
        thash2(node, pk_seed, adrs, node, auth);
      else
        thash2(node, pk_seed, adrs, auth, node);
    }
    spx_cpy(root, node, SPX_N);
    idx_leaf = (uint32_t)(idx_tree & SPX_LEAF_MASK);
    idx_tree >>= SPX_HP;
  }

  for (uint32_t i = 0u; i < SPX_N; i++) diff |= (uint8_t)(root[i] ^ pk_root[i]);
  return diff == 0u ? 0 : -1;
}
