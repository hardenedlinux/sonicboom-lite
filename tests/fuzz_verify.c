/* SPDX-License-Identifier: GPL-2.0-or-later */
/*
 * Verifier fuzz: mutate the plan and constant bytes of a valid package and
 * feed them straight to the verifier (bypassing the signature, which is the
 * point: the verifier must be safe on its own). Whatever it accepts must run
 * on random inputs without any out-of-bounds access or overflow. Run under
 * ASan + UBSan.
 */
#include "../src/pkg.h"
#include "../src/plan.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static uint64_t s = 0x243f6a8885a308d3ull;
static uint64_t rnd(void) {
  s ^= s << 13;
  s ^= s >> 7;
  s ^= s << 17;
  return s;
}

int main(int argc, char **argv) {
  const char *path = argc > 1 ? argv[1] : "tests/data/a.sblk";
  long iters = argc > 2 ? atol(argv[2]) : 200000;
  FILE *f = fopen(path, "rb");
  unsigned char *pkg;
  long n;
  struct sbl_pkg_hdr h;
  long accepted = 0;
  if (!f) return 2;
  fseek(f, 0, SEEK_END);
  n = ftell(f);
  fseek(f, 0, SEEK_SET);
  pkg = malloc((size_t)n);
  if (fread(pkg, 1, (size_t)n, f) != (size_t)n) return 2;
  fclose(f);
  memcpy(&h, pkg, sizeof h);

  uint8_t *plan = aligned_alloc(8, (h.plan_len + 7) & ~7u);
  uint8_t *data = aligned_alloc(8, (h.data_len + 7) & ~7u);
  int32_t *ws = malloc(sizeof(int32_t) * 2 * SBL_MAX_BUF);
  for (long it = 0; it < iters; it++) {
    memcpy(plan, pkg + h.plan_off, h.plan_len);
    memcpy(data, pkg + h.data_off, h.data_len);
    int muts = 1 + (int)(rnd() % 8);
    for (int k = 0; k < muts; k++) {
      int where = (int)(rnd() % 4);
      if (where < 3) { /* plan bytes: header, descs */
        uint32_t i = (uint32_t)(rnd() % h.plan_len);
        switch (rnd() % 4) {
        case 0: plan[i] ^= (uint8_t)(1u << (rnd() % 8)); break;
        case 1: plan[i] = (uint8_t)rnd(); break;
        case 2: plan[i] = 0xff; break;
        default: plan[i] = 0; break;
        }
      } else if (h.data_len) {
        data[rnd() % h.data_len] = (uint8_t)rnd();
      }
    }
    struct sbl_plan p;
    if (sbl_plan_verify(&p, plan, h.plan_len, data, h.data_len, ws,
                        2 * SBL_MAX_BUF) == 0) {
      accepted++;
      size_t ab = p.hdr->arena_bytes;
      uint8_t *arena = aligned_alloc(8, (ab + 8) & ~(size_t)7);
      size_t b0 = (size_t)sbl_buf_bytes(&p.buf[p.hdr->input0]);
      size_t b1 = p.hdr->input1 != SBL_NO_BUF
                      ? (size_t)sbl_buf_bytes(&p.buf[p.hdr->input1])
                      : 0;
      uint8_t *in0 = malloc(b0 + 1), *in1 = malloc(b1 + 1);
      for (size_t i = 0; i < b0; i++) in0[i] = (uint8_t)rnd();
      for (size_t i = 0; i < b1; i++) in1[i] = (uint8_t)rnd();
      (void)sbl_plan_run(&p, arena, ab, in0, b0, in1, b1);
      free(in0);
      free(in1);
      free(arena);
    }
  }
  printf("fuzz: %ld iterations, %ld accepted mutants ran clean\n", iters,
         accepted);
  free(plan);
  free(data);
  free(ws);
  free(pkg);
  return 0;
}
