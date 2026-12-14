/* SPDX-License-Identifier: GPL-2.0-or-later */
/*
 * Embedded binary tokenizer and verdict metadata (SBTK v1).
 * Copyright (C) 2026 Nala Ginrut <roy@hardenedlinux.org>
 *
 * Freestanding: no libc, no floating point, no allocation, no mutable
 * globals.  The tokenizer implements the Qwen2/GPT-2 byte-level BPE pipeline
 * (Qwen2 Split pre-tokenizer + ByteLevel + ranked merges) for the signed
 * vocabulary tables carried in the package meta section.  No recursion; every
 * loop is bounded by the text length, the table sizes, or fixed limits.
 */
#include "../include/sbl.h"
#include "tok.h"

#include <stddef.h>
#include <stdint.h>

struct sbtk_hdr {
  uint32_t magic;
  uint16_t version;
  uint16_t hdr_bytes;
  uint32_t flags;
  uint32_t vocab_size;
  uint32_t n_merges;
  uint32_t seq_len;
  uint32_t pad_token_id;
  uint32_t bos_token_id;
  uint32_t eos_token_id;
  uint32_t window_policy;
  uint32_t head_keep_tokens;
  uint32_t vocab_off;
  uint32_t vocab_len;
  uint32_t merges_off;
  uint32_t merges_len;
  uint32_t verdict_off;
  uint32_t verdict_len;
  uint32_t n_classes;
  uint32_t class_off;
  uint32_t class_len;
  uint32_t calib_off;
  uint32_t calib_len;
  uint32_t reserved[2];
  uint32_t byte_map[256];
};

_Static_assert(sizeof(struct sbtk_hdr) == SBL_TOK_HDR_BYTES, "SBTK header");
_Static_assert(offsetof(struct sbtk_hdr, flags) == 8, "SBTK flags");
_Static_assert(offsetof(struct sbtk_hdr, vocab_size) == 12, "SBTK vocab");
_Static_assert(offsetof(struct sbtk_hdr, byte_map) == 96, "SBTK byte map");

#define H(f) ((size_t)offsetof(struct sbtk_hdr, f))

static uint32_t rd32(const uint8_t *p) {
  return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) |
         ((uint32_t)p[3] << 24);
}

static uint32_t rd16(const uint8_t *p) {
  return (uint32_t)p[0] | ((uint32_t)p[1] << 8);
}

static int tok_range(uint32_t off, uint32_t n, uint32_t total) {
  if (off < SBL_TOK_HDR_BYTES) return 0;
  if ((off & 7u) != 0u) return 0;
  return (uint64_t)off + (uint64_t)n <= (uint64_t)total;
}

static int tok_overlap(uint32_t a, uint32_t an, uint32_t b, uint32_t bn) {
  return an != 0 && bn != 0 && (uint64_t)a < (uint64_t)b + bn &&
         (uint64_t)b < (uint64_t)a + an;
}

int sbl_tok_parse(struct sbl_tok_meta *t, const uint8_t *meta, uint32_t len) {
  uint32_t flags, version, hdr_bytes, off, n;
  const uint8_t *p, *end;
  uint32_t i;

  if (!t) return SBL_E_ARG;
  t->valid = 0;
  t->window_policy = 0;
  t->pad_field = 0;
  t->vocab_size = 0;
  t->n_merges = 0;
  t->seq_len = 0;
  t->pad_id = 0;
  t->bos_id = 0;
  t->eos_id = 0;
  t->head_keep = 0;
  t->n_classes = 0;
  t->conf_min = 0;
  t->conf_max = 0;
  t->conf_mul = 0;
  t->conf_shift = 0;
  t->vocab = 0;
  t->vocab_len = 0;
  t->merges = 0;
  t->merges_len = 0;
  t->verdict = 0;
  t->verdict_len = 0;
  t->class_blob = 0;
  t->class_blob_len = 0;
  t->calib = 0;
  t->calib_len = 0;
  for (i = 0; i < SBL_TOK_MAX_CLASSES; i++) {
    t->class_name[i] = 0;
    t->class_name_len[i] = 0;
  }
  for (i = 0; i < 256u; i++) t->byte_map[i] = 0;

  if (!meta || len < SBL_TOK_HDR_BYTES) return SBL_E_FORMAT;
  if (rd32(meta + H(magic)) != SBL_TOK_MAGIC) return SBL_E_FORMAT;
  version = rd16(meta + H(version));
  hdr_bytes = rd16(meta + H(hdr_bytes));
  if (version != SBL_TOK_VERSION || hdr_bytes != SBL_TOK_HDR_BYTES)
    return SBL_E_FORMAT;
  flags = rd32(meta + H(flags));
  if (flags != 0 || rd32(meta + H(reserved)) != 0 ||
      rd32(meta + H(reserved) + 4u) != 0)
    return SBL_E_FORMAT;

  t->vocab_size = rd32(meta + H(vocab_size));
  t->n_merges = rd32(meta + H(n_merges));
  t->seq_len = rd32(meta + H(seq_len));
  t->pad_id = rd32(meta + H(pad_token_id));
  t->bos_id = rd32(meta + H(bos_token_id));
  t->eos_id = rd32(meta + H(eos_token_id));
  t->window_policy = 0;
  t->head_keep = rd32(meta + H(head_keep_tokens));
  t->n_classes = rd32(meta + H(n_classes));

  if (t->vocab_size == 0 || t->vocab_size > SBL_TOK_MAX_VOCAB)
    return SBL_E_FORMAT;
  if (t->n_merges > SBL_TOK_MAX_MERGES) return SBL_E_FORMAT;
  if (t->seq_len == 0 || t->seq_len > SBL_TOK_MAX_SEQ) return SBL_E_FORMAT;
  {
    uint32_t pol = rd32(meta + H(window_policy));
    if (pol != SBL_TOK_WIN_FAIL_CLOSED && pol != SBL_TOK_WIN_KEEP_HEAD_TAIL)
      return SBL_E_FORMAT;
    t->window_policy = (uint8_t)pol;
  }
  if (t->head_keep > t->seq_len) return SBL_E_FORMAT;
  /* The final window position must stay a real newest token. */
  if (t->window_policy == SBL_TOK_WIN_KEEP_HEAD_TAIL &&
      t->head_keep >= t->seq_len)
    return SBL_E_FORMAT;
  if (t->n_classes == 0 || t->n_classes > SBL_TOK_MAX_CLASSES)
    return SBL_E_FORMAT;
  if (t->pad_id >= t->vocab_size) return SBL_E_FORMAT;
  if (t->bos_id != SBL_TOK_ABSENT && t->bos_id >= t->vocab_size)
    return SBL_E_FORMAT;
  if (t->eos_id != SBL_TOK_ABSENT && t->eos_id >= t->vocab_size)
    return SBL_E_FORMAT;

  /* Vocabulary table: vocab_size NUL-terminated UTF-8/byte-symbol strings,
   * one per id, in id order. */
  off = rd32(meta + H(vocab_off));
  n = rd32(meta + H(vocab_len));
  if (n == 0 || !tok_range(off, n, len)) return SBL_E_FORMAT;
  t->vocab = meta + off;
  t->vocab_len = n;
  p = t->vocab;
  end = p + n;
  for (i = 0; i < t->vocab_size; i++) {
    const uint8_t *s = p;
    uint32_t l;
    while (p < end && *p != 0) p++;
    if (p >= end) return SBL_E_FORMAT;
    l = (uint32_t)(p - s);
    if (l == 0 || l > SBL_TOK_MAX_TOKEN) return SBL_E_FORMAT;
    p++;
  }
  if (p != end) return SBL_E_FORMAT;

  /* Merge table: sorted (left, right) keys, 16 B per entry. */
  off = rd32(meta + H(merges_off));
  n = rd32(meta + H(merges_len));
  if ((uint64_t)t->n_merges * SBL_TOK_MERGE_BYTES != (uint64_t)n)
    return SBL_E_FORMAT;
  if (n != 0 && !tok_range(off, n, len)) return SBL_E_FORMAT;
  if (n == 0 && off != 0) return SBL_E_FORMAT;
  t->merges = n ? meta + off : 0;
  t->merges_len = n;
  for (i = 0; i < t->n_merges; i++) {
    const uint8_t *e = t->merges + (size_t)i * SBL_TOK_MERGE_BYTES;
    uint32_t l = rd32(e), r = rd32(e + 4), mg = rd32(e + 8), rank = rd32(e + 12);
    if (l >= t->vocab_size || r >= t->vocab_size || mg >= t->vocab_size)
      return SBL_E_FORMAT;
    if (rank >= t->n_merges) return SBL_E_FORMAT;
    if (i != 0) {
      const uint8_t *q = t->merges + (size_t)(i - 1u) * SBL_TOK_MERGE_BYTES;
      uint32_t pl = rd32(q), pr = rd32(q + 4);
      if (l < pl || (l == pl && r <= pr)) return SBL_E_FORMAT;
    }
  }

  /* Verdict block: class names + calibration. */
  off = rd32(meta + H(verdict_off));
  n = rd32(meta + H(verdict_len));
  if (n == 0 || !tok_range(off, n, len)) return SBL_E_FORMAT;
  t->verdict = meta + off;
  t->verdict_len = n;

  off = rd32(meta + H(class_off));
  n = rd32(meta + H(class_len));
  if (n == 0 || !tok_range(off, n, len)) return SBL_E_FORMAT;
  if (off < (uint32_t)(t->verdict - meta) ||
      (uint64_t)off + n >
          (uint64_t)(t->verdict - meta) + (uint64_t)t->verdict_len)
    return SBL_E_FORMAT;
  t->class_blob = meta + off;
  t->class_blob_len = n;
  p = t->class_blob;
  end = p + n;
  for (i = 0; i < t->n_classes; i++) {
    uint32_t l, j;
    if (p >= end) return SBL_E_FORMAT;
    l = *p;
    p++;
    if (l == 0 || l > SBL_TOK_MAX_NAME || (size_t)(end - p) < l)
      return SBL_E_FORMAT;
    for (j = 0; j < l; j++) {
      uint8_t c = p[j];
      if (!((c >= (uint8_t)'a' && c <= (uint8_t)'z') ||
            (c >= (uint8_t)'0' && c <= (uint8_t)'9') || c == (uint8_t)'-'))
        return SBL_E_FORMAT;
    }
    t->class_name[i] = p;
    t->class_name_len[i] = (uint8_t)l;
    p += l;
  }
  if (p != end) return SBL_E_FORMAT;

  off = rd32(meta + H(calib_off));
  n = rd32(meta + H(calib_len));
  if (n != 16 || !tok_range(off, n, len)) return SBL_E_FORMAT;
  if (off < (uint32_t)(t->verdict - meta) ||
      (uint64_t)off + n >
          (uint64_t)(t->verdict - meta) + (uint64_t)t->verdict_len)
    return SBL_E_FORMAT;
  t->calib = meta + off;
  t->calib_len = n;
  t->conf_min = rd32(t->calib + 0);
  t->conf_max = rd32(t->calib + 4);
  t->conf_mul = rd32(t->calib + 8);
  t->conf_shift = rd32(t->calib + 12);
  if (t->conf_min < 50 || t->conf_max > 100 || t->conf_min > t->conf_max ||
      t->conf_shift > 31)
    return SBL_E_FORMAT;

  for (i = 0; i < 256u; i++) {
    uint32_t v = rd32(meta + H(byte_map) + (size_t)i * 4u);
    if (v >= t->vocab_size) return SBL_E_FORMAT;
    t->byte_map[i] = v;
  }

  {
    uint32_t vo = (uint32_t)(t->vocab - meta), vn = t->vocab_len;
    uint32_t mo = t->merges ? (uint32_t)(t->merges - meta) : 0;
    uint32_t mn = t->merges_len;
    uint32_t oo = (uint32_t)(t->verdict - meta), on = t->verdict_len;
    if (tok_overlap(vo, vn, mo, mn) || tok_overlap(vo, vn, oo, on) ||
        tok_overlap(mo, mn, oo, on) ||
        tok_overlap((uint32_t)(t->class_blob - meta), t->class_blob_len,
                    (uint32_t)(t->calib - meta), t->calib_len))
      return SBL_E_FORMAT;
  }

  t->valid = 1;
  return SBL_OK;
}

static int tok_is_letter(uint8_t c) {
  return (c >= (uint8_t)'A' && c <= (uint8_t)'Z') ||
         (c >= (uint8_t)'a' && c <= (uint8_t)'z');
}

static int tok_is_digit(uint8_t c) {
  return c >= (uint8_t)'0' && c <= (uint8_t)'9';
}

static int tok_is_nl(uint8_t c) {
  return c == (uint8_t)'\n' || c == (uint8_t)'\r';
}

static int tok_is_space(uint8_t c) {
  return c == (uint8_t)' ' || c == (uint8_t)'\t' || c == (uint8_t)'\n' ||
         c == (uint8_t)'\r' || c == (uint8_t)'\v' || c == (uint8_t)'\f';
}

static int tok_is_sym(uint8_t c) {
  return !tok_is_space(c) && !tok_is_letter(c) && !tok_is_digit(c);
}

static uint8_t tok_low(uint8_t c) {
  return (c >= (uint8_t)'A' && c <= (uint8_t)'Z') ? (uint8_t)(c + 32u) : c;
}

/* One Qwen2 Split pre-token, starting at i < n.  Always returns j > i. */
static size_t tok_pretoken(const uint8_t *s, size_t n, size_t i) {
  uint8_t c = s[i];
  size_t j;

  /* (?i:'s|'t|'re|'ve|'m|'ll|'d) */
  if (c == (uint8_t)'\'' && i + 1u < n) {
    uint8_t d = tok_low(s[i + 1u]);
    if (d == (uint8_t)'s' || d == (uint8_t)'t' || d == (uint8_t)'m' ||
        d == (uint8_t)'d')
      return i + 2u;
    if ((d == (uint8_t)'r' || d == (uint8_t)'v') && i + 2u < n &&
        tok_low(s[i + 2u]) == (uint8_t)'e')
      return i + 3u;
    if (d == (uint8_t)'l' && i + 2u < n &&
        tok_low(s[i + 2u]) == (uint8_t)'l')
      return i + 3u;
  }

  /* [^\r\n\p{L}\p{N}]?\p{L}+ */
  if (tok_is_letter(c)) {
    j = i + 1u;
    while (j < n && tok_is_letter(s[j])) j++;
    return j;
  }
  if (i + 1u < n && !tok_is_nl(c) && !tok_is_letter(c) && !tok_is_digit(c) &&
      tok_is_letter(s[i + 1u])) {
    j = i + 2u;
    while (j < n && tok_is_letter(s[j])) j++;
    return j;
  }

  /* \p{N} */
  if (tok_is_digit(c)) return i + 1u;

  /*  ?[^\s\p{L}\p{N}]+[\r\n]* */
  j = i;
  if (s[j] == (uint8_t)' ') j++;
  if (j < n && tok_is_sym(s[j])) {
    while (j < n && tok_is_sym(s[j])) j++;
    while (j < n && tok_is_nl(s[j])) j++;
    return j;
  }

  /* \s*[\r\n]+ | \s+(?!\S) | \s+.
   * With a newline in the run, consume through the last newline.  Otherwise
   * `\s+(?!\S)` prefers one whitespace fewer: the last whitespace is left for
   * the next alternative, which may absorb it with a following letter or
   * symbol (e.g. "a  b" -> "a", " ", " b").  At end of input the whole run is
   * one pre-token. */
  if (tok_is_space(c)) {
    size_t k = i, last_nl = 0;
    int has_nl = 0;
    while (k < n && tok_is_space(s[k])) {
      if (tok_is_nl(s[k])) {
        last_nl = k;
        has_nl = 1;
      }
      k++;
    }
    if (has_nl) return last_nl + 1u;
    if (k < n && k - i >= 2u) return k - 1u;
    return k;
  }

  /* Every byte is in one of the classes above; keep progress anyway. */
  return i + 1u;
}

static int tok_pair(const struct sbl_tok_meta *t, uint32_t a, uint32_t b,
                    uint32_t *out_rank, uint32_t *out_merged) {
  uint32_t lo = 0, hi = t->n_merges;
  for (uint32_t it = 0; it < 32u && lo < hi; it++) {
    uint32_t mid = lo + (hi - lo) / 2u;
    const uint8_t *e = t->merges + (size_t)mid * SBL_TOK_MERGE_BYTES;
    uint32_t l = rd32(e), r = rd32(e + 4u);
    if (a < l || (a == l && b < r)) {
      hi = mid;
    } else if (a == l && b == r) {
      *out_rank = rd32(e + 12u);
      *out_merged = rd32(e + 8u);
      return 1;
    } else {
      lo = mid + 1u;
    }
  }
  return 0;
}

/*@ requires \valid(ids + (0 .. max_ids - 1));
*/
static size_t tok_merge_word(const struct sbl_tok_meta *t, uint32_t *ids,
                             size_t off, size_t wlen, size_t max_ids) {
  size_t bound = wlen;
  if (off > max_ids) return 0u;
  if (wlen > max_ids - off) return 0u;
  for (size_t pass = 0; pass < bound; pass++) {
    uint32_t best_rank = 0, ba = 0, bb = 0, bm = 0;
    int found = 0;
    for (size_t k = 0; k + 1u < wlen; k++) {
      size_t p0 = off + k, p1 = p0 + 1u;
      uint32_t r = 0, m = 0;
      if (p0 >= max_ids || p1 >= max_ids) return 0u;
      if (tok_pair(t, ids[p0], ids[p1], &r, &m)) {
        if (!found || r < best_rank) {
          found = 1;
          best_rank = r;
          ba = ids[p0];
          bb = ids[p1];
          bm = m;
        }
      }
    }
    if (!found) break;
    {
      size_t out = 0, k = 0;
      while (k < wlen) {
        size_t p0 = off + k, p1 = p0 + 1u;
        size_t po = off + out;
        int merged = 0;
        if (p0 >= max_ids || po >= max_ids) return 0u;
        if (k + 1u < wlen) {
          if (p1 >= max_ids) return 0u;
          merged = (ids[p0] == ba && ids[p1] == bb);
        }
        ids[po] = merged ? bm : ids[p0];
        out++;
        k += merged ? 2u : 1u;
      }
      wlen = out;
    }
    if (wlen < 2u) break;
  }
  return wlen;
}

int sbl_tok_tokenize(const struct sbl_tok_meta *t, const char *text, size_t len,
                     uint32_t *ids, size_t max_ids, size_t *n_ids) {
  const uint8_t *s = (const uint8_t *)text;
  size_t i = 0, out = 0;

  if (!t || !t->valid || !n_ids) return SBL_E_ARG;
  if (len > 0x7fffffffu) return SBL_E_MEM;
  if (len != 0 && (!text || !ids)) return SBL_E_ARG;
  if (len > max_ids) return SBL_E_MEM;

  while (i < len) {
    size_t j = tok_pretoken(s, len, i);
    size_t wlen, k;
    if (j <= i || j > len) return SBL_E_FORMAT;
    wlen = j - i;
    if (out > max_ids) return SBL_E_MEM;
    if (wlen > max_ids - out) return SBL_E_MEM;
    for (k = 0; k < wlen; k++) {
      size_t pos = i + k;
      if (pos >= len) return SBL_E_FORMAT;
      if (out + k >= max_ids) return SBL_E_MEM;
      ids[out + k] = t->byte_map[(uint8_t)text[pos]];
    }
    wlen = tok_merge_word(t, ids, out, wlen, max_ids);
    out += (size_t)wlen;
    i = j;
  }
  *n_ids = out;
  return SBL_OK;
}

int sbl_tok_make_window(const struct sbl_tok_meta *t, const uint32_t *ids,
                        size_t n_ids, uint32_t *win, uint32_t *truncated) {
  uint32_t seq, padn, i;

  if (!t || !t->valid || !win || !truncated) return SBL_E_ARG;
  if (n_ids != 0 && !ids) return SBL_E_ARG;
  if (t->pad_id >= t->vocab_size) return SBL_E_FORMAT;
  seq = t->seq_len;
  *truncated = 0;

  if (t->window_policy == SBL_TOK_WIN_KEEP_HEAD_TAIL && n_ids > (size_t)seq) {
    uint32_t h = t->head_keep, tail;
    if (h > seq) h = seq;
    tail = seq - h;
    for (i = 0; i < h; i++) {
      if (ids[i] >= t->vocab_size) return SBL_E_INPUT;
      win[i] = ids[i];
    }
    for (i = 0; i < tail; i++) {
      uint32_t v = ids[n_ids - (size_t)tail + (size_t)i];
      if (v >= t->vocab_size) return SBL_E_INPUT;
      win[h + i] = v;
    }
    *truncated = 1u;
    return SBL_OK;
  }
  if (n_ids > (size_t)seq) return SBL_E_INPUT; /* fail_closed / bad policy */

  for (i = 0; i < (uint32_t)n_ids; i++)
    if (ids[i] >= t->vocab_size) return SBL_E_INPUT;
  padn = seq - (uint32_t)n_ids;
  for (i = 0; i < padn; i++) win[i] = t->pad_id;
  for (i = 0; i < (uint32_t)n_ids; i++) win[padn + i] = ids[i];
  return SBL_OK;
}

static int tok_put(char *buf, size_t cap, size_t *pos, const char *s, size_t n) {
  if (*pos > cap || n > cap - *pos) return 0;
  for (size_t i = 0; i < n; i++) buf[*pos + i] = s[i];
  *pos += n;
  return 1;
}

int sbl_tok_format_verdict(const struct sbl_tok_meta *t,
                           const int32_t *scores, uint32_t eval_flags,
                           char *buf, size_t cap) {
  int32_t best, second;
  uint32_t best_i = 0, i, conf;
  int have_second = 0;
  int64_t margin;
  uint64_t scaled;
  const uint8_t *name;
  uint32_t nlen;
  char tmp[4];
  uint32_t tn = 0;
  size_t pos = 0;

  if (!t || !t->valid || !scores || (!buf && cap != 0) || t->n_classes == 0)
    return SBL_E_ARG;
  if (cap != 0) buf[0] = 0;

  best = scores[0];
  second = 0;
  for (i = 1; i < t->n_classes; i++) {
    int32_t v = scores[i];
    if (v > best) {
      second = best;
      have_second = 1;
      best = v;
      best_i = i;
    } else if (!have_second || v > second) {
      second = v;
      have_second = 1;
    }
  }
  if (!have_second) second = best;
  margin = (int64_t)best - (int64_t)second;
  if (margin < 0) margin = 0;
  if (margin > 0x7fffffff) margin = 0x7fffffff;
  scaled = (uint64_t)margin * (uint64_t)t->conf_mul;
  if (t->conf_shift != 0) scaled >>= (unsigned)t->conf_shift;
  if (scaled > 1000000u) scaled = 1000000u;
  conf = t->conf_min + (uint32_t)scaled;
  if (conf > t->conf_max) conf = t->conf_max;

  if (best_i >= t->n_classes) return SBL_E_FORMAT;
  name = t->class_name[best_i];
  nlen = t->class_name_len[best_i];
  if (!name || nlen == 0) return SBL_E_FORMAT;

  {
    uint32_t v = conf;
    do {
      tmp[tn] = (char)('0' + (char)(v % 10u));
      tn++;
      v /= 10u;
    } while (v != 0 && tn < sizeof(tmp));
  }

  if (!tok_put(buf, cap, &pos, "(verdict (v 1) (attack ",
               sizeof("(verdict (v 1) (attack ") - 1u))
    goto mem;
  {
    const char *flag = best_i != 0 ? "#t" : "#f";
    if (!tok_put(buf, cap, &pos, flag, 2)) goto mem;
  }
  if (!tok_put(buf, cap, &pos, ") (category ", sizeof(") (category ") - 1u))
    goto mem;
  if (!tok_put(buf, cap, &pos, (const char *)name, (size_t)nlen)) goto mem;
  if (!tok_put(buf, cap, &pos, ") (conf ", sizeof(") (conf ") - 1u)) goto mem;
  while (tn != 0) {
    tn--;
    if (!tok_put(buf, cap, &pos, &tmp[tn], 1)) goto mem;
  }
  if (!tok_put(buf, cap, &pos, ") (truncated ",
               sizeof(") (truncated ") - 1u))
    goto mem;
  {
    const char *flag =
        (eval_flags & SBL_EVAL_F_TRUNCATED) != 0 ? "#t" : "#f";
    if (!tok_put(buf, cap, &pos, flag, 2)) goto mem;
  }
  if (!tok_put(buf, cap, &pos, "))", 2)) goto mem;
  if (pos >= cap) goto mem;
  buf[pos] = 0;
  return (int)pos;

mem:
  if (cap != 0) buf[0] = 0;
  return SBL_E_MEM;
}
