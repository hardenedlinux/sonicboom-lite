/* SPDX-License-Identifier: GPL-2.0-or-later */
/* Unit tests: integer semantics against 128-bit references, BLAKE2s against
 * RFC 7693 and hashlib vectors. */
#include "../src/blake2s.h"
#include "../src/int.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int fails;
#define CHECK(c, ...)                                                          \
  do {                                                                         \
    if (!(c)) {                                                                \
      fprintf(stderr, "FAIL: " __VA_ARGS__);                                   \
      fputc('\n', stderr);                                                     \
      fails++;                                                                 \
    }                                                                          \
  } while (0)

static uint64_t s = 0x9e3779b97f4a7c15ull;
static uint64_t rnd(void) {
  s ^= s << 13;
  s ^= s >> 7;
  s ^= s << 17;
  return s;
}

static __int128 ref_rshift_round(__int128 x, unsigned n) {
  __int128 ax = x < 0 ? -x : x, q;
  if (n == 0) return x;
  q = (ax + ((__int128)1 << (n - 1))) >> n;
  return x < 0 ? -q : q;
}

static void test_int(void) {
  for (int i = 0; i < 2000000; i++) {
    int32_t acc = (int32_t)rnd();
    int32_t mult = (int32_t)((1u << 30) + (uint32_t)(rnd() % (1u << 30)));
    int32_t sh = (int32_t)(rnd() % 32);
    __int128 r = ref_rshift_round((__int128)acc * mult, 31u + (unsigned)sh);
    int8_t want = r > 127 ? 127 : r < -128 ? -128 : (int8_t)r;
    CHECK(sbl_requant(acc, mult, sh) == want, "requant %d %d %d", acc, mult, sh);
  }
  for (int i = 0; i < 1000000; i++) {
    int64_t x = (int64_t)(rnd() >> 2) * ((rnd() & 1) ? 1 : -1);
    unsigned n = (unsigned)(rnd() % 63);
    CHECK(sbl_rshift_round(x, n) == (int64_t)ref_rshift_round(x, n),
          "rshift %lld %u", (long long)x, n);
  }
  CHECK(sbl_rshift_round(-3, 1) == -2 && sbl_rshift_round(3, 1) == 2 &&
            sbl_rshift_round(-1, 1) == -1 && sbl_rshift_round(1, 1) == 1,
        "ties away from zero");
  for (int i = 0; i < 1000000; i++) {
    uint64_t v = rnd() >> (rnd() % 64);
    uint64_t r = sbl_isqrt64(v);
    CHECK(r * r <= v && (r + 1) * (r + 1) > v, "isqrt %llu",
          (unsigned long long)v);
  }
  CHECK(sbl_isqrt64(UINT64_MAX) == 0xffffffffu, "isqrt max");
  for (int i = 0; i < 1000000; i++) {
    int64_t num = (int64_t)(rnd() >> 4) * ((rnd() & 1) ? 1 : -1);
    int64_t den = (int64_t)(rnd() % 100000) + 1;
    __int128 an = num < 0 ? -(__int128)num : num;
    __int128 q = (an + den / 2) / den;
    CHECK(sbl_div_round(num, den) == (int64_t)(num < 0 ? -q : q), "div_round");
  }
}

static int unhex(const char *h, uint8_t *out) {
  int n = 0;
  if (!strcmp(h, "-")) return 0;
  while (h[0] && h[1]) {
    unsigned v;
    sscanf(h, "%2x", &v);
    out[n++] = (uint8_t)v;
    h += 2;
  }
  return n;
}

static void test_blake2s(const char *dir) {
  /* RFC 7693 Appendix B */
  static const uint8_t abc_want[32] = {
      0x50, 0x8C, 0x5E, 0x8C, 0x32, 0x7C, 0x14, 0xE2, 0xE1, 0xA7, 0x2B,
      0xA3, 0x4E, 0xEB, 0x45, 0x2F, 0x37, 0x45, 0x8B, 0x20, 0x9E, 0xD6,
      0x3A, 0x29, 0x4D, 0x99, 0x9B, 0x4C, 0x86, 0x67, 0x59, 0x82};
  uint8_t out[32];
  char path[512], msg[4096], key[128], dig[128];
  int ol, nv = 0;
  FILE *f;
  sbl_blake2s(out, 32, 0, 0, (const uint8_t *)"abc", 3);
  CHECK(!memcmp(out, abc_want, 32), "blake2s abc");
  snprintf(path, sizeof path, "%s/blake2s.txt", dir);
  f = fopen(path, "r");
  if (!f) {
    fprintf(stderr, "no %s\n", path);
    fails++;
    return;
  }
  while (fscanf(f, "%4095s %127s %d %127s", msg, key, &ol, dig) == 4) {
    static uint8_t m[2048];
    uint8_t k[32], w[32];
    int ml = unhex(msg, m), kl = unhex(key, k);
    unhex(dig, w);
    sbl_blake2s(out, (size_t)ol, kl ? k : 0, (size_t)kl, ml ? m : 0, (size_t)ml);
    CHECK(!memcmp(out, w, (size_t)ol), "blake2s vector %d (len %d key %d)", nv,
          ml, kl);
    nv++;
  }
  fclose(f);
  CHECK(nv == 60, "blake2s vector count %d", nv);
}

int main(int argc, char **argv) {
  test_int();
  test_blake2s(argc > 1 ? argv[1] : "tests/data");
  printf("unit: %d failures\n", fails);
  return fails ? 1 : 0;
}
