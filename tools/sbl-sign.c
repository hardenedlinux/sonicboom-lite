/* SPDX-License-Identifier: GPL-2.0-or-later */
/*
 * sbl-sign: host-side SPHINCS+-BLAKE2s-128s key generator and signer for
 * sonicboom-lite (.sbm) packages. Compatible bit-for-bit with animula-sign.
 *
 * Usage:
 *   sbl-sign keygen <sk-out> <pk-out> [--seed=<96-hex>]
 *   sbl-sign sign-hash <sk-file> <64-hex-hash> <sig-out>
 *   sbl-sign verify-hash <pk-file> <64-hex-hash> <sig-file>
 *
 * Copyright (C) 2026 Nala Ginrut <roy@hardenedlinux.org>
 */
#include "../src/blake2s.h"
#include "../src/spx_b2s.h"

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define SPX_N 16u
#define SPX_D 7u
#define SPX_HP 9u
#define SPX_HP_LEAVES (1u << SPX_HP)
#define SPX_A 12u
#define SPX_A_LEAVES (1u << SPX_A)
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
  ADRS_FORS_ROOTS = 4u,
  ADRS_WOTS_PRF = 5u,
  ADRS_FORS_PRF = 6u
};

static const uint8_t MSG_DOMAIN[15] = {
    'a', 'n', '-', 'l', 'e', 'f', '-', 's', 'i', 'g', '-', 'v', '1', '-', 'm'};
static const uint8_t HMSG_DOMAIN[14] = {
    'a', 'n', '-', 's', 'p', 'x', '-', 'h', 'm', 's', 'g', '-', 'v', '1'};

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

static void adrs_set_layer(uint8_t a[32], uint32_t l) { put_be32(a, l); }
static void adrs_set_tree(uint8_t a[32], uint64_t t) {
  put_be32(a + 4u, 0u);
  put_be64(a + 8u, t);
}
static void adrs_set_type(uint8_t a[32], uint32_t tp) {
  put_be32(a + 16u, tp);
  memset(a + 20u, 0, 12u);
}
static void adrs_set_kp(uint8_t a[32], uint32_t kp) { put_be32(a + 20u, kp); }
static void adrs_set_w6(uint8_t a[32], uint32_t v) { put_be32(a + 24u, v); }
static void adrs_set_w7(uint8_t a[32], uint32_t v) { put_be32(a + 28u, v); }

static void thash1(uint8_t out[SPX_N], const uint8_t pk_seed[SPX_N],
                   const uint8_t adrs[32], const uint8_t in[SPX_N]) {
  uint8_t buf[32 + SPX_N];
  memcpy(buf, adrs, 32);
  memcpy(buf + 32, in, SPX_N);
  (void)sbl_blake2s(out, SPX_N, pk_seed, SPX_N, buf, sizeof(buf));
}

static void thash2(uint8_t out[SPX_N], const uint8_t pk_seed[SPX_N],
                   const uint8_t adrs[32], const uint8_t l[SPX_N],
                   const uint8_t r[SPX_N]) {
  uint8_t buf[32 + 2u * SPX_N];
  memcpy(buf, adrs, 32);
  memcpy(buf + 32, l, SPX_N);
  memcpy(buf + 32 + SPX_N, r, SPX_N);
  (void)sbl_blake2s(out, SPX_N, pk_seed, SPX_N, buf, sizeof(buf));
}

static void prf_addr(uint8_t out[SPX_N], const uint8_t sk_seed[SPX_N],
                     const uint8_t pk_seed[SPX_N], const uint8_t adrs[32]) {
  uint8_t key[2u * SPX_N];
  memcpy(key, sk_seed, SPX_N);
  memcpy(key + SPX_N, pk_seed, SPX_N);
  (void)sbl_blake2s(out, SPX_N, key, sizeof(key), adrs, 32);
}

static uint32_t fors_index(const uint8_t md[21], uint32_t i) {
  uint32_t g = (i >> 1) * 3u;
  if ((i & 1u) == 0u)
    return (((uint32_t)md[g] << 4) | ((uint32_t)md[g + 1u] >> 4)) & 0xFFFu;
  return ((((uint32_t)md[g + 1u] & 0x0Fu) << 8) | (uint32_t)md[g + 2u]) & 0xFFFu;
}

static void wots_digits(const uint8_t msg[SPX_N], uint8_t digits[SPX_LEN]) {
  uint32_t csum = 0u;
  for (uint32_t i = 0u; i < SPX_N; i++) {
    uint8_t hi = (uint8_t)(msg[i] >> 4);
    uint8_t lo = (uint8_t)(msg[i] & 0x0Fu);
    digits[2u * i] = hi;
    digits[2u * i + 1u] = lo;
    csum += (SPX_W - 1u - hi) + (SPX_W - 1u - lo);
  }
  digits[SPX_LEN1] = (uint8_t)((csum >> 8) & 0x0Fu);
  digits[SPX_LEN1 + 1u] = (uint8_t)((csum >> 4) & 0x0Fu);
  digits[SPX_LEN1 + 2u] = (uint8_t)(csum & 0x0Fu);
}

static void wots_gen_pk(uint8_t pk_out[SPX_N], const uint8_t sk_seed[SPX_N],
                        const uint8_t pk_seed[SPX_N], uint32_t layer,
                        uint64_t tree, uint32_t kp) {
  uint8_t adrs[32], buf[32 + SPX_LEN * SPX_N];
  memset(adrs, 0, sizeof(adrs));
  adrs_set_layer(adrs, layer);
  adrs_set_tree(adrs, tree);
  for (uint32_t i = 0u; i < SPX_LEN; i++) {
    uint8_t cur[SPX_N];
    adrs_set_type(adrs, ADRS_WOTS_PRF);
    adrs_set_kp(adrs, kp);
    adrs_set_w6(adrs, i);
    adrs_set_w7(adrs, 0u);
    prf_addr(cur, sk_seed, pk_seed, adrs);
    adrs_set_type(adrs, ADRS_WOTS_HASH);
    adrs_set_kp(adrs, kp);
    adrs_set_w6(adrs, i);
    for (uint32_t s = 0u; s < SPX_W - 1u; s++) {
      adrs_set_w7(adrs, s);
      thash1(cur, pk_seed, adrs, cur);
    }
    memcpy(buf + 32 + i * SPX_N, cur, SPX_N);
  }
  adrs_set_type(adrs, ADRS_WOTS_PK);
  adrs_set_kp(adrs, kp);
  memcpy(buf, adrs, 32);
  (void)sbl_blake2s(pk_out, SPX_N, pk_seed, SPX_N, buf, sizeof(buf));
}

static void wots_sign(uint8_t sig_out[SPX_WOTS_BYTES], const uint8_t msg[SPX_N],
                      const uint8_t sk_seed[SPX_N],
                      const uint8_t pk_seed[SPX_N], uint32_t layer,
                      uint64_t tree, uint32_t kp) {
  uint8_t digits[SPX_LEN], adrs[32];
  wots_digits(msg, digits);
  memset(adrs, 0, sizeof(adrs));
  adrs_set_layer(adrs, layer);
  adrs_set_tree(adrs, tree);
  for (uint32_t i = 0u; i < SPX_LEN; i++) {
    uint8_t cur[SPX_N];
    adrs_set_type(adrs, ADRS_WOTS_PRF);
    adrs_set_kp(adrs, kp);
    adrs_set_w6(adrs, i);
    adrs_set_w7(adrs, 0u);
    prf_addr(cur, sk_seed, pk_seed, adrs);
    adrs_set_type(adrs, ADRS_WOTS_HASH);
    adrs_set_kp(adrs, kp);
    adrs_set_w6(adrs, i);
    for (uint32_t s = 0u; s < digits[i]; s++) {
      adrs_set_w7(adrs, s);
      thash1(cur, pk_seed, adrs, cur);
    }
    memcpy(sig_out + i * SPX_N, cur, SPX_N);
  }
}

static void xmss_root_and_auth(uint8_t root_out[SPX_N], uint8_t *auth_out,
                               const uint8_t sk_seed[SPX_N],
                               const uint8_t pk_seed[SPX_N], uint32_t layer,
                               uint64_t tree, uint32_t idx_leaf) {
  uint8_t nodes[SPX_HP_LEAVES * SPX_N], adrs[32];
  uint32_t level_n = SPX_HP_LEAVES;
  for (uint32_t i = 0u; i < SPX_HP_LEAVES; i++)
    wots_gen_pk(nodes + i * SPX_N, sk_seed, pk_seed, layer, tree, i);
  memset(adrs, 0, sizeof(adrs));
  adrs_set_layer(adrs, layer);
  adrs_set_tree(adrs, tree);
  adrs_set_type(adrs, ADRS_TREE);
  for (uint32_t h = 0u; h < SPX_HP; h++) {
    uint32_t sib = (idx_leaf >> h) ^ 1u;
    if (auth_out) memcpy(auth_out + h * SPX_N, nodes + sib * SPX_N, SPX_N);
    level_n >>= 1;
    adrs_set_w6(adrs, h + 1u);
    for (uint32_t i = 0u; i < level_n; i++) {
      adrs_set_w7(adrs, i);
      thash2(nodes + i * SPX_N, pk_seed, adrs, nodes + (2u * i) * SPX_N,
             nodes + (2u * i + 1u) * SPX_N);
    }
  }
  memcpy(root_out, nodes, SPX_N);
}

static void fors_sign(uint8_t sig_out[SPX_FORS_BYTES], uint8_t pk_out[SPX_N],
                      const uint8_t md[21], const uint8_t sk_seed[SPX_N],
                      const uint8_t pk_seed[SPX_N], uint64_t tree,
                      uint32_t kp) {
  uint8_t *nodes = (uint8_t *)malloc(SPX_A_LEAVES * SPX_N);
  uint8_t adrs[32], roots[32 + SPX_K * SPX_N];
  if (!nodes) exit(2);
  memset(adrs, 0, sizeof(adrs));
  adrs_set_layer(adrs, 0u);
  adrs_set_tree(adrs, tree);
  for (uint32_t i = 0u; i < SPX_K; i++) {
    uint32_t off = i * (1u + SPX_A) * SPX_N;
    uint32_t idx = fors_index(md, i);
    uint32_t level_n = SPX_A_LEAVES;
    for (uint32_t j = 0u; j < SPX_A_LEAVES; j++) {
      uint32_t tidx = (i << SPX_A) + j;
      uint8_t sk_val[SPX_N];
      adrs_set_type(adrs, ADRS_FORS_PRF);
      adrs_set_kp(adrs, kp);
      adrs_set_w6(adrs, 0u);
      adrs_set_w7(adrs, tidx);
      prf_addr(sk_val, sk_seed, pk_seed, adrs);
      if (j == idx) memcpy(sig_out + off, sk_val, SPX_N);
      adrs_set_type(adrs, ADRS_FORS_TREE);
      adrs_set_kp(adrs, kp);
      adrs_set_w6(adrs, 0u);
      adrs_set_w7(adrs, tidx);
      thash1(nodes + j * SPX_N, pk_seed, adrs, sk_val);
    }
    adrs_set_type(adrs, ADRS_FORS_TREE);
    adrs_set_kp(adrs, kp);
    for (uint32_t h = 0u; h < SPX_A; h++) {
      uint32_t sib = (idx >> h) ^ 1u;
      memcpy(sig_out + off + (1u + h) * SPX_N, nodes + sib * SPX_N, SPX_N);
      level_n >>= 1;
      adrs_set_w6(adrs, h + 1u);
      for (uint32_t j = 0u; j < level_n; j++) {
        uint32_t tidx = (i << (SPX_A - h - 1u)) + j;
        adrs_set_w7(adrs, tidx);
        thash2(nodes + j * SPX_N, pk_seed, adrs, nodes + (2u * j) * SPX_N,
               nodes + (2u * j + 1u) * SPX_N);
      }
    }
    memcpy(roots + 32 + i * SPX_N, nodes, SPX_N);
  }
  free(nodes);
  adrs_set_type(adrs, ADRS_FORS_ROOTS);
  adrs_set_kp(adrs, kp);
  memcpy(roots, adrs, 32);
  (void)sbl_blake2s(pk_out, SPX_N, pk_seed, SPX_N, roots, sizeof(roots));
}

static void spx_sign(uint8_t sig_out[SBL_SPX_SIG_BYTES], const uint8_t *msg,
                     size_t msg_len, const uint8_t sk[SBL_SPX_SK_BYTES]) {
  const uint8_t *sk_seed = sk;
  const uint8_t *sk_prf = sk + SPX_N;
  const uint8_t *pk_seed = sk + 2u * SPX_N;
  const uint8_t *pk_root = sk + 3u * SPX_N;
  uint8_t mhash[32], prf_in[SPX_N + 32u], hmsg_in[3u * SPX_N + 32u];
  uint8_t digest[SPX_DIGEST_BYTES], root[SPX_N];
  uint64_t idx_tree = 0u;
  uint32_t idx_leaf;

  (void)sbl_blake2s(mhash, sizeof(mhash), MSG_DOMAIN, sizeof(MSG_DOMAIN), msg,
                    msg_len);
  memcpy(prf_in, pk_seed, SPX_N);
  memcpy(prf_in + SPX_N, mhash, sizeof(mhash));
  (void)sbl_blake2s(sig_out, SPX_N, sk_prf, SPX_N, prf_in, sizeof(prf_in));

  memcpy(hmsg_in, sig_out, SPX_N);
  memcpy(hmsg_in + SPX_N, pk_seed, SPX_N);
  memcpy(hmsg_in + 2u * SPX_N, pk_root, SPX_N);
  memcpy(hmsg_in + 3u * SPX_N, mhash, sizeof(mhash));
  (void)sbl_blake2s(digest, sizeof(digest), HMSG_DOMAIN, sizeof(HMSG_DOMAIN),
                    hmsg_in, sizeof(hmsg_in));

  for (uint32_t i = 0u; i < 7u; i++)
    idx_tree = (idx_tree << 8) | (uint64_t)digest[21u + i];
  idx_tree &= SPX_TREE_MASK;
  idx_leaf =
      (((uint32_t)digest[28] << 8) | (uint32_t)digest[29]) & SPX_LEAF_MASK;

  fors_sign(sig_out + SPX_N, root, digest, sk_seed, pk_seed, idx_tree,
            idx_leaf);

  for (uint32_t layer = 0u; layer < SPX_D; layer++) {
    uint8_t *lsig = sig_out + SPX_N + SPX_FORS_BYTES + layer * SPX_LAYER_BYTES;
    wots_sign(lsig, root, sk_seed, pk_seed, layer, idx_tree, idx_leaf);
    xmss_root_and_auth(root, lsig + SPX_WOTS_BYTES, sk_seed, pk_seed, layer,
                       idx_tree, idx_leaf);
    idx_leaf = (uint32_t)(idx_tree & SPX_LEAF_MASK);
    idx_tree >>= SPX_HP;
  }
}

static int hex_nib(char c) {
  if (c >= '0' && c <= '9') return c - '0';
  if (c >= 'a' && c <= 'f') return 10 + (c - 'a');
  if (c >= 'A' && c <= 'F') return 10 + (c - 'A');
  return -1;
}

static int parse_hex(const char *s, uint8_t *out, size_t n) {
  if (strlen(s) != n * 2u) return -1;
  for (size_t i = 0; i < n; i++) {
    int hi = hex_nib(s[2u * i]), lo = hex_nib(s[2u * i + 1u]);
    if (hi < 0 || lo < 0) return -1;
    out[i] = (uint8_t)((hi << 4) | lo);
  }
  return 0;
}

static int read_exact(const char *path, uint8_t *buf, size_t n) {
  FILE *f = fopen(path, "rb");
  if (!f) return -1;
  size_t r = fread(buf, 1, n, f);
  int extra = fgetc(f);
  fclose(f);
  return (r == n && extra == EOF) ? 0 : -1;
}

static int write_exact(const char *path, const uint8_t *buf, size_t n) {
  FILE *f = fopen(path, "wb");
  if (!f) return -1;
  size_t w = fwrite(buf, 1, n, f);
  return (fclose(f) == 0 && w == n) ? 0 : -1;
}

int main(int argc, char **argv) {
  if (argc >= 4 && strcmp(argv[1], "keygen") == 0) {
    uint8_t seed[48], sk[SBL_SPX_SK_BYTES], pk[SBL_SPX_PK_BYTES];
    if (argc == 5 && strncmp(argv[4], "--seed=", 7) == 0) {
      if (parse_hex(argv[4] + 7, seed, sizeof(seed)) != 0) {
        fprintf(stderr, "bad --seed (need 96 hex chars)\n");
        return 2;
      }
    } else {
      FILE *u = fopen("/dev/urandom", "rb");
      if (!u || fread(seed, 1, sizeof(seed), u) != sizeof(seed)) {
        if (u) fclose(u);
        return 2;
      }
      fclose(u);
    }
    memcpy(sk, seed, 48u);
    xmss_root_and_auth(sk + 48u, NULL, sk, sk + 32u, SPX_D - 1u, 0u, 0u);
    memcpy(pk, sk + 32u, 32u);
    if (write_exact(argv[2], sk, sizeof(sk)) != 0 ||
        write_exact(argv[3], pk, sizeof(pk)) != 0)
      return 2;
    return 0;
  }

  if (argc == 5 && strcmp(argv[1], "sign-hash") == 0) {
    uint8_t sk[SBL_SPX_SK_BYTES], hash[32], sig[SBL_SPX_SIG_BYTES];
    if (read_exact(argv[2], sk, sizeof(sk)) != 0 ||
        parse_hex(argv[3], hash, sizeof(hash)) != 0)
      return 2;
    spx_sign(sig, hash, sizeof(hash), sk);
    return write_exact(argv[4], sig, sizeof(sig)) == 0 ? 0 : 2;
  }

  if (argc == 5 && strcmp(argv[1], "verify-hash") == 0) {
    uint8_t pk[SBL_SPX_PK_BYTES], hash[32], sig[SBL_SPX_SIG_BYTES];
    if (read_exact(argv[2], pk, sizeof(pk)) != 0 ||
        parse_hex(argv[3], hash, sizeof(hash)) != 0 ||
        read_exact(argv[4], sig, sizeof(sig)) != 0)
      return 2;
    return sbl_spx_verify(hash, sizeof(hash), sig, pk) == 0 ? 0 : 1;
  }

  fprintf(stderr,
          "Usage:\n"
          "  sbl-sign keygen <sk-out> <pk-out> [--seed=<96-hex>]\n"
          "  sbl-sign sign-hash <sk> <64-hex-hash> <sig-out>\n"
          "  sbl-sign verify-hash <pk> <64-hex-hash> <sig>\n");
  return 2;
}
