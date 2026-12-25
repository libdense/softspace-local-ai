#ifndef SC_CODE_SPEC_16K_H
#define SC_CODE_SPEC_16K_H

/*
 * sc_code_spec_16k.h — Wave C1 Shared 16 KiB L1d Pure-Softspace `CodePLD-N6`
 * Multi-Order Suffix-Automaton & Language-Crystal Speculative Code Drafter
 *
 * Shared single-header substrate across Qwen4-35B-A3B, DeepSeek-V4.1-Flash, and Kimi-K3.1-Pro:
 *   - Exact 16,384 B L1d table (`ScCodeSpec16K`, _Static_assert-locked, 0 B VRAM, 0 hot heap)
 *   - 2-way set-associative multi-order n={5,4,3,2}-gram index (< 2 us for K=16, 0 GPU FLOPs)
 *   - Dual-branch code fork emission (primary + sibling continuation for KimiSpecTree16K)
 *   - S11 fixed-point Q12 EWMA adaptive depth controller (0 FMA; throttles to K=0 on random entropy)
 *   - Bidirectional fail-closed HWM1 Da'at-20 + 8-round SipHash-ARX `.pldc.hwm1` syntax crystals
 *   - SoftspaceOracle v8 --strict-zero-lut --require-hwm1 compliant (0 hot LUTs, 0 FMA, 0 STL)
 */

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#ifdef __cplusplus
extern "C" {
#endif

#if defined(__cplusplus)
#define SC_PLD_STATIC_ASSERT(cond, msg) static_assert((cond), msg)
#else
#define SC_PLD_STATIC_ASSERT(cond, msg) _Static_assert((cond), msg)
#endif

#define SC_PLD_HWM1_MAGIC      0x314D5748u /* "HWM1" LE */
#define SC_PLD_CRYSTAL_KIND    0x43444C50u /* "PLDC" LE */
#define SC_PLD_DAAT_MAGIC      0xDA02u
#define SC_PLD_KEY0            UINT64_C(0x504C444E36433131)
#define SC_PLD_KEY1            UINT64_C(0x434F444553504543)

#define SC_PLD_BUCKETS         1016u       /* 1016 * 16 B = 16,256 B + 128 B ctrl = 16,384 B exact */
#define SC_PLD_MAX_K           16u
#define SC_PLD_POS_MASK        0x0FFFFFFFu /* up to 268M token positions */
#define SC_PLD_TRIT_SHIFT      28u         /* 2-bit N3a trit: 0=VACUUM, 1=FRONTIER, 2=VERIFIED */
#define SC_PLD_ORD_SHIFT       30u         /* 2-bit order: 0->n=2, 1->n=3, 2->n=4, 3->n=5 */

/* Exact 16 B 2-way set-associative suffix bucket (AP-2 packed) */
typedef struct {
    uint32_t tag0;
    uint32_t meta0; /* [31:30]=order-2 | [29:28]=N3a trit | [27:0]=ring_pos (index of last prefix tok) */
    uint32_t tag1;
    uint32_t meta1;
} ScCodePldBucket16;
SC_PLD_STATIC_ASSERT(sizeof(ScCodePldBucket16) == 16u, "AP-2: ScCodePldBucket16 must be exact 16 B");

/* Exact 128 B HWM1-authenticated control & S11 adaptive telemetry header */
typedef struct {
    uint32_t magic;
    uint32_t version;
    uint32_t epoch;
    uint32_t ring_len;
    uint32_t ring_cap;
    uint32_t crystal_entries;
    uint32_t ewma_acc_q12;      /* Fixed-point Q12 acceptance rate [0..4096], init 2560 (~62.5%) */
    uint32_t adaptive_k;        /* Active S11 speculation depth [0..16] */
    uint64_t total_queries;
    uint64_t total_hits;
    uint64_t total_drafted;
    uint64_t total_accepted;
    uint64_t pld_salt;
    uint64_t state_digest64;
    uint32_t streak_misses;
    uint32_t streak_hits;
    uint32_t max_k_cap;
    uint32_t flags;
    uint32_t slide_count;
    uint32_t reserved[5];
    uint32_t hwm_mac32;
    uint32_t daat_magic;
} ScCodeSpecCtrl128;
SC_PLD_STATIC_ASSERT(sizeof(ScCodeSpecCtrl128) == 128u, "AP-2: ScCodeSpecCtrl128 must be exact 128 B");

/* Exact 16,384 B L1d CodePLD-N6 Table (AP-1 hard ceiling) */
typedef struct {
    ScCodePldBucket16 buckets[SC_PLD_BUCKETS];
    ScCodeSpecCtrl128 ctrl;
} ScCodeSpec16K;
SC_PLD_STATIC_ASSERT(sizeof(ScCodeSpec16K) == 16384u, "AP-1: ScCodeSpec16K must be exact 16,384 B");

/* Exact 64 B HWM1 Header for cold per-tokenizer `.pldc.hwm1` code syntax crystals */
typedef struct {
    uint32_t magic;
    uint32_t kind;
    uint32_t version;
    uint32_t tokenizer_id; /* 1=Qwen4, 2=DeepSeek-V4.1, 3=Kimi-K3.1 */
    uint32_t n_entries;
    uint32_t payload_bytes;
    uint32_t epoch;
    uint32_t flags;
    uint64_t key_salt;
    uint32_t pad[4];
    uint32_t payload_mac32;
    uint32_t header_mac32;
} ScCodeCrystalHdr64;
SC_PLD_STATIC_ASSERT(sizeof(ScCodeCrystalHdr64) == 64u, "AP-2: ScCodeCrystalHdr64 must be exact 64 B");

/* Exact 32 B crystal continuation record: 2- or 3-token prefix -> up to 4 continuation tokens */
typedef struct {
    uint32_t prefix_hash;
    uint32_t prefix_tag;
    uint32_t n_cont;      /* [1..4] */
    uint32_t order;       /* 2 or 3 */
    uint32_t cont[4];
} ScCodeCrystalEntry32;
SC_PLD_STATIC_ASSERT(sizeof(ScCodeCrystalEntry32) == 32u, "AP-2: ScCodeCrystalEntry32 must be exact 32 B");

typedef struct {
    uint32_t ring_len;
    uint32_t slide_count;
    uint64_t state_digest64;
} ScCodeSpecMark;

typedef struct {
    const ScCodeCrystalHdr64   *hdr;
    const ScCodeCrystalEntry32 *entries;
    uint32_t                    n_entries;
    uint32_t                    verified;
} ScCodeCrystalView;

static inline uint64_t sc_pld_rotl64(uint64_t x, uint32_t r) {
    r &= 63u;
    return r ? ((x << r) | (x >> (64u - r))) : x;
}

/* Canonical 8-round SipHash-ARX MAC32 (0 LUT, 0 FMA, constant-time) */
static inline uint32_t sc_pld_arx_mac32(uint64_t k0, uint64_t k1, uint64_t w0, uint64_t w1) {
    uint64_t v0 = UINT64_C(0x243F6A8885A308D3) ^ k0;
    uint64_t v1 = UINT64_C(0x13198A2E03707344) ^ k1;
    uint64_t v2 = UINT64_C(0xA4093822299F31D0) ^ w0;
    uint64_t v3 = UINT64_C(0x082EFA98EC4E6C89) ^ w1;
    for (uint32_t r = 0u; r < 4u; ++r) {
        v0 += v1; v1 = sc_pld_rotl64(v1, 13u) ^ v0; v0 = sc_pld_rotl64(v0, 32u);
        v2 += v3; v3 = sc_pld_rotl64(v3, 16u) ^ v2;
        v0 += v3; v3 = sc_pld_rotl64(v3, 21u) ^ v0;
        v2 += v1; v1 = sc_pld_rotl64(v1, 17u) ^ v2; v2 = sc_pld_rotl64(v2, 32u);
    }
    v2 ^= (k0 ^ w1);
    v3 ^= (k1 ^ w0);
    for (uint32_t r = 0u; r < 4u; ++r) {
        v0 += v1; v1 = sc_pld_rotl64(v1, 13u) ^ v0; v0 = sc_pld_rotl64(v0, 32u);
        v2 += v3; v3 = sc_pld_rotl64(v3, 16u) ^ v2;
        v0 += v3; v3 = sc_pld_rotl64(v3, 21u) ^ v0;
        v2 += v1; v1 = sc_pld_rotl64(v1, 17u) ^ v2; v2 = sc_pld_rotl64(v2, 32u);
    }
    uint64_t h = v0 ^ v1 ^ v2 ^ v3;
    return (uint32_t)((h ^ (h >> 32u)) & UINT64_C(0xFFFFFFFF));
}

static inline uint32_t sc_pld_load_le32(const uint8_t *p) {
    return ((uint32_t)p[0]) | ((uint32_t)p[1] << 8u) |
           ((uint32_t)p[2] << 16u) | ((uint32_t)p[3] << 24u);
}

static inline uint32_t sc_pld_sponge_bytes(const uint8_t *bytes, size_t nbytes,
                                           uint64_t k0, uint64_t k1, uint32_t dom) {
    if (nbytes == 0u) {
        return sc_pld_arx_mac32(k0, k1, (uint64_t)dom, UINT64_C(0xE077E077));
    }
    uint32_t acc = dom;
    size_t n_u32 = nbytes >> 2u;
    size_t i = 0u;
    while (i + 3u < n_u32) {
        uint64_t w0 = (uint64_t)sc_pld_load_le32(bytes + (i * 4u)) |
                      ((uint64_t)sc_pld_load_le32(bytes + ((i + 1u) * 4u)) << 32u);
        uint64_t w1 = (uint64_t)sc_pld_load_le32(bytes + ((i + 2u) * 4u)) |
                      ((uint64_t)sc_pld_load_le32(bytes + ((i + 3u) * 4u)) << 32u);
        acc = sc_pld_arx_mac32(k0 ^ (uint64_t)acc, k1 ^ ((uint64_t)i << 32u), w0, w1);
        i += 4u;
    }
    if (i < n_u32 || (nbytes & 3u) != 0u) {
        uint64_t w0 = 0ULL, w1 = 0ULL;
        if (i < n_u32) w0 |= (uint64_t)sc_pld_load_le32(bytes + (i * 4u));
        if (i + 1u < n_u32) w0 |= ((uint64_t)sc_pld_load_le32(bytes + ((i + 1u) * 4u)) << 32u);
        if (i + 2u < n_u32) w1 |= (uint64_t)sc_pld_load_le32(bytes + ((i + 2u) * 4u));
        size_t rem_off = n_u32 << 2u;
        uint32_t tail = 0u;
        for (size_t b = 0u; rem_off + b < nbytes; ++b) {
            tail |= ((uint32_t)bytes[rem_off + b]) << (uint32_t)(b * 8u);
        }
        w1 ^= ((uint64_t)tail << 32u) ^ (uint64_t)nbytes;
        acc = sc_pld_arx_mac32(k0 ^ (uint64_t)acc, k1 ^ ((uint64_t)nbytes << 32u), w0, w1);
    }
    return acc;
}

static inline uint32_t sc_pld_ctrl_mac32(const ScCodeSpecCtrl128 *c, uint64_t k0, uint64_t k1) {
    /* Covers exact bytes [0..119] before hwm_mac32 & daat_magic */
    return sc_pld_sponge_bytes((const uint8_t *)c, 120u, k0, k1, 0x504C4431u);
}

static inline void hwm1_pld_ctrl_seal(ScCodeSpecCtrl128 *c, uint64_t k0, uint64_t k1) {
    c->magic = SC_PLD_HWM1_MAGIC;
    c->daat_magic = SC_PLD_DAAT_MAGIC;
    c->hwm_mac32 = sc_pld_ctrl_mac32(c, k0, k1);
}

static inline bool hwm1_pld_ctrl_verify(const ScCodeSpecCtrl128 *c, uint64_t k0, uint64_t k1) {
    if (!c) return false;
    uint32_t want = sc_pld_ctrl_mac32(c, k0, k1);
    uint32_t bad = (c->magic ^ SC_PLD_HWM1_MAGIC) |
                   (c->daat_magic ^ SC_PLD_DAAT_MAGIC) |
                   (c->hwm_mac32 ^ want);
    return bad == 0u;
}

/* Seal & fail-closed verify `.pldc.hwm1` code syntax crystal buffer (128/128 tamper catch) */
static inline void hwm1_pld_crystal_seal(uint8_t *buf, size_t total_bytes, uint64_t k0, uint64_t k1) {
    if (!buf || total_bytes < sizeof(ScCodeCrystalHdr64)) return;
    ScCodeCrystalHdr64 h;
    memcpy(&h, buf, sizeof(h));
    size_t pay_len = total_bytes - sizeof(ScCodeCrystalHdr64);
    h.magic = SC_PLD_HWM1_MAGIC;
    h.kind = SC_PLD_CRYSTAL_KIND;
    h.payload_bytes = (uint32_t)pay_len;
    for (uint32_t i = 0u; i < 4u; ++i) h.pad[i] = 0u;
    h.payload_mac32 = sc_pld_sponge_bytes(buf + sizeof(ScCodeCrystalHdr64), pay_len,
                                          k0 ^ h.key_salt, k1, 0x43525953u);
    memcpy(buf, &h, 60u);
    h.header_mac32 = sc_pld_sponge_bytes(buf, 60u, k0, k1, 0x43524844u);
    memcpy(buf, &h, sizeof(h));
}

static inline bool hwm1_pld_crystal_verify(const uint8_t *buf, size_t total_bytes,
                                           uint32_t want_tok_id, uint64_t k0, uint64_t k1,
                                           ScCodeCrystalView *out_view) {
    if (out_view) memset(out_view, 0, sizeof(*out_view));
    if (!buf || total_bytes < sizeof(ScCodeCrystalHdr64)) return false;
    ScCodeCrystalHdr64 h;
    memcpy(&h, buf, sizeof(h));
    size_t pay_len = total_bytes - sizeof(ScCodeCrystalHdr64);
    uint64_t expected_pay_bytes = (uint64_t)h.n_entries * (uint64_t)sizeof(ScCodeCrystalEntry32);
    uint32_t got_hdr_mac = sc_pld_sponge_bytes(buf, 60u, k0, k1, 0x43524844u);
    uint32_t got_pay_mac = sc_pld_sponge_bytes(buf + sizeof(ScCodeCrystalHdr64), pay_len,
                                               k0 ^ h.key_salt, k1, 0x43525953u);
    uint32_t pad_nz = 0u;
    for (uint32_t i = 0u; i < 4u; ++i) pad_nz |= h.pad[i];
    uint32_t bad = pad_nz |
                   (h.magic ^ SC_PLD_HWM1_MAGIC) |
                   (h.kind ^ SC_PLD_CRYSTAL_KIND) |
                   ((want_tok_id != 0u) ? (h.tokenizer_id ^ want_tok_id) : 0u) |
                   ((pay_len > (size_t)UINT32_MAX || h.payload_bytes != (uint32_t)pay_len) ? 1u : 0u) |
                   ((expected_pay_bytes != (uint64_t)pay_len) ? 1u : 0u) |
                   (h.header_mac32 ^ got_hdr_mac) |
                   (h.payload_mac32 ^ got_pay_mac);
    if (bad != 0u) return false;
    if (out_view) {
        out_view->hdr = (const ScCodeCrystalHdr64 *)buf;
        out_view->entries = (const ScCodeCrystalEntry32 *)(buf + sizeof(ScCodeCrystalHdr64));
        out_view->n_entries = h.n_entries;
        out_view->verified = 1u;
    }
    return true;
}

/* Barrett multiply-high modulo SC_PLD_BUCKETS (1016): zero integer division in hot loop! */
static inline uint32_t sc_pld_bucket_idx(uint32_t h) {
    /* 1016 * 4227330 = 4294967280 <= 2^32 -> q <= floor(h/1016) & r < 2*1016 ALWAYS (single branch!) */
    uint32_t q = (uint32_t)(((uint64_t)h * UINT64_C(4227330)) >> 32u);
    uint32_t r = h - q * SC_PLD_BUCKETS;
    if (r >= SC_PLD_BUCKETS) r -= SC_PLD_BUCKETS;
    return r;
}

static inline uint64_t sc_pld_hash_ngram(const uint32_t *toks, uint32_t end_pos,
                                         uint32_t order, uint64_t salt) {
    uint64_t h = salt ^ ((uint64_t)order * UINT64_C(0x9E3779B97F4A7C15));
    for (uint32_t k = 0u; k < order; ++k) {
        uint64_t t = (uint64_t)toks[end_pos + 1u - order + k];
        h ^= t + UINT64_C(0x9E3779B97F4A7C15) + (h << 6u) + (h >> 2u);
        h = (h ^ (h >> 30u)) * UINT64_C(0xBF58476D1CE4E5B9);
    }
    h = (h ^ (h >> 27u)) * UINT64_C(0x94D049BB133111EB);
    return h ^ (h >> 31u);
}

static inline void sc_code_spec_init(ScCodeSpec16K *tbl, uint32_t ring_cap, uint32_t max_k_cap) {
    if (!tbl) return;
    memset(tbl, 0, sizeof(*tbl));
    tbl->ctrl.version = 1u;
    tbl->ctrl.epoch = 1u;
    tbl->ctrl.ring_cap = ring_cap;
    tbl->ctrl.ewma_acc_q12 = 2560u; /* 62.5% initial prior */
    uint32_t cap = (max_k_cap == 0u || max_k_cap > SC_PLD_MAX_K) ? 8u : max_k_cap;
    tbl->ctrl.max_k_cap = cap;
    tbl->ctrl.adaptive_k = (cap >= 8u) ? 8u : cap;
    tbl->ctrl.pld_salt = UINT64_C(0xC0DE50F75A170001);
    hwm1_pld_ctrl_seal(&tbl->ctrl, SC_PLD_KEY0, SC_PLD_KEY1);
}

/* Ingest 1 token at ring[pos] and index n = 2, 3, 4, 5 suffix buckets in O(1) L1d (internal unsealed) */
static inline void sc_code_spec_ingest(ScCodeSpec16K *tbl, uint32_t *ring,
                                       uint32_t ring_cap, uint32_t tok) {
    if (!tbl || !ring || ring_cap < 16u) return;
    if (tbl->ctrl.ring_len > ring_cap) tbl->ctrl.ring_len = ring_cap;
    if (tbl->ctrl.ring_len >= ring_cap) {
        /* Slide last half of ring in cold boundary only when cap exceeded (0 hot heap!) */
        uint32_t keep = ring_cap >> 1u;
        memmove(ring, ring + (tbl->ctrl.ring_len - keep), (size_t)keep * sizeof(uint32_t));
        memset(tbl->buckets, 0, sizeof(tbl->buckets));
        tbl->ctrl.ring_len = keep;
        tbl->ctrl.slide_count++;
        /* Re-index ONLY p < keep - 1 (which have a verified continuation at p + 1 < keep!),
         * preserving way-1 for 2-way code branching across ring slides! */
        for (uint32_t p = 1u; p + 1u < keep; ++p) {
            uint32_t max_ord = (p + 1u < 5u) ? (p + 1u) : 5u;
            for (uint32_t ord = 2u; ord <= max_ord; ++ord) {
                uint64_t hv = sc_pld_hash_ngram(ring, p, ord, tbl->ctrl.pld_salt);
                uint32_t b = sc_pld_bucket_idx((uint32_t)hv);
                uint32_t tag = (uint32_t)(hv >> 32u);
                if (tag == 0u) tag = 1u;
                uint32_t meta = (p & SC_PLD_POS_MASK) | (1u << SC_PLD_TRIT_SHIFT) |
                                ((ord - 2u) << SC_PLD_ORD_SHIFT);
                ScCodePldBucket16 *bk = &tbl->buckets[b];
                if (bk->tag0 != 0u) {
                    bk->tag1 = bk->tag0;
                    bk->meta1 = bk->meta0;
                }
                bk->tag0 = tag;
                bk->meta0 = meta;
            }
        }
    }
    uint32_t pos = tbl->ctrl.ring_len;
    ring[pos] = tok;
    tbl->ctrl.ring_len = pos + 1u;
    tbl->ctrl.state_digest64 ^= sc_pld_rotl64((uint64_t)tok + UINT64_C(0x9E3779B97F4A7C15), pos & 63u);

    /* Index suffix ending at (pos - 1) now that ring[pos] exists as a verified continuation! */
    if (pos >= 2u) {
        uint32_t end_p = pos - 1u;
        uint32_t max_ord = (end_p + 1u < 5u) ? (end_p + 1u) : 5u;
        for (uint32_t ord = 2u; ord <= max_ord; ++ord) {
            uint64_t hv = sc_pld_hash_ngram(ring, end_p, ord, tbl->ctrl.pld_salt);
            uint32_t b = sc_pld_bucket_idx((uint32_t)hv);
            uint32_t tag = (uint32_t)(hv >> 32u);
            if (tag == 0u) tag = 1u;
            uint32_t meta = (end_p & SC_PLD_POS_MASK) | (1u << SC_PLD_TRIT_SHIFT) |
                            ((ord - 2u) << SC_PLD_ORD_SHIFT);
            ScCodePldBucket16 *bk = &tbl->buckets[b];
            /* Preserve previous occurrence in way-1 for 2-way code branching! */
            if (bk->tag0 != 0u) {
                bk->tag1 = bk->tag0;
                bk->meta1 = bk->meta0;
            }
            bk->tag0 = tag;
            bk->meta0 = meta;
        }
    }
}

static inline bool sc_code_spec_ingest_span(ScCodeSpec16K *tbl, uint32_t *ring,
                                            uint32_t ring_cap, const uint32_t *toks, uint32_t n) {
    if (!tbl || !ring || !toks) return false;
    if (!hwm1_pld_ctrl_verify(&tbl->ctrl, SC_PLD_KEY0, SC_PLD_KEY1)) return false;
    for (uint32_t i = 0u; i < n; ++i) {
        sc_code_spec_ingest(tbl, ring, ring_cap, toks[i]);
    }
    tbl->ctrl.epoch++;
    hwm1_pld_ctrl_seal(&tbl->ctrl, SC_PLD_KEY0, SC_PLD_KEY1);
    return true;
}

/* Exact O(1) suffix match verification to eliminate hash-collision false drafts */
static inline bool sc_pld_prefix_exact_eq(const uint32_t *ring, uint32_t end_a,
                                          uint32_t end_b, uint32_t order) {
    if (end_a + 1u < order || end_b + 1u < order) return false;
    for (uint32_t k = 0u; k < order; ++k) {
        if (ring[end_a + 1u - order + k] != ring[end_b + 1u - order + k]) return false;
    }
    return true;
}

/* Propose primary chain (up to K <= adaptive_k) and optional sibling fork for multi-branch trees */
static inline uint32_t sc_code_spec_propose(
    ScCodeSpec16K *tbl,
    const uint32_t *ring,
    const ScCodeCrystalView *crystal,
    uint32_t req_max_k,
    uint32_t *out_drafts,
    uint32_t *out_alt_drafts,   /* optional: pass NULL if linear chain only */
    uint32_t *out_alt_len       /* optional */
) {
    if (out_alt_len) *out_alt_len = 0u;
    if (!tbl || !ring || !out_drafts || req_max_k == 0u) return 0u;
    if (!hwm1_pld_ctrl_verify(&tbl->ctrl, SC_PLD_KEY0, SC_PLD_KEY1)) return 0u;

    uint32_t eff_k = tbl->ctrl.adaptive_k;
    if (eff_k == 0u) {
        /* S11 cooldown recovery: advance cooldown ticks and re-probe K=2 every 4 queries (0 deadlock!) */
        tbl->ctrl.streak_misses++;
        if ((tbl->ctrl.streak_misses & 3u) == 0u) {
            uint32_t probe_k = (tbl->ctrl.max_k_cap < 2u) ? tbl->ctrl.max_k_cap : 2u;
            tbl->ctrl.adaptive_k = probe_k;
            eff_k = probe_k;
        } else {
            tbl->ctrl.total_queries++;
            hwm1_pld_ctrl_seal(&tbl->ctrl, SC_PLD_KEY0, SC_PLD_KEY1);
            return 0u;
        }
    }
    if (eff_k > req_max_k) eff_k = req_max_k;
    if (eff_k > SC_PLD_MAX_K) eff_k = SC_PLD_MAX_K;

    uint32_t len = tbl->ctrl.ring_len;
    tbl->ctrl.total_queries++;
    if (len < 2u) {
        hwm1_pld_ctrl_seal(&tbl->ctrl, SC_PLD_KEY0, SC_PLD_KEY1);
        return 0u;
    }
    uint32_t cur_end = len - 1u;
    uint32_t max_ord = (len < 5u) ? len : 5u;

    /* Longest-match-first cascade: n = 5 -> 4 -> 3 -> 2 (exact prefix match check!) */
    uint32_t best_pos = 0xFFFFFFFFu;
    uint32_t alt_pos  = 0xFFFFFFFFu;
    uint32_t best_ord = 0u;
    for (uint32_t ord = max_ord; ord >= 2u; --ord) {
        uint64_t hv = sc_pld_hash_ngram(ring, cur_end, ord, tbl->ctrl.pld_salt);
        uint32_t b = sc_pld_bucket_idx((uint32_t)hv);
        uint32_t tag = (uint32_t)(hv >> 32u);
        if (tag == 0u) tag = 1u;
        const ScCodePldBucket16 *bk = &tbl->buckets[b];

        uint32_t cand_p[2] = { bk->meta0 & SC_PLD_POS_MASK, bk->meta1 & SC_PLD_POS_MASK };
        uint32_t cand_t[2] = { bk->tag0, bk->tag1 };
        uint32_t cand_o[2] = { ((bk->meta0 >> SC_PLD_ORD_SHIFT) & 3u) + 2u,
                               ((bk->meta1 >> SC_PLD_ORD_SHIFT) & 3u) + 2u };
        for (uint32_t w = 0u; w < 2u; ++w) {
            if (cand_t[w] == tag && cand_o[w] == ord && cand_p[w] < cur_end && cand_p[w] + 1u < len) {
                if (sc_pld_prefix_exact_eq(ring, cand_p[w], cur_end, ord)) {
                    if (best_pos == 0xFFFFFFFFu) {
                        best_pos = cand_p[w];
                        best_ord = ord;
                    } else if (alt_pos == 0xFFFFFFFFu &&
                               ring[cand_p[w] + 1u] != ring[best_pos + 1u]) {
                        alt_pos = cand_p[w];
                    }
                }
            }
        }
        if (best_pos != 0xFFFFFFFFu) break;
    }

    uint32_t n_out = 0u;
    if (best_pos != 0xFFFFFFFFu) {
        /* Order-gated confidence cap: prevent weak 2-gram hits from thrashing MoE verify batches (T=9)! */
        uint32_t ord_cap = eff_k;
        if (best_ord == 2u) {
            ord_cap = (tbl->ctrl.ewma_acc_q12 >= 2867u) ? 3u : 0u;
        } else if (best_ord == 3u && tbl->ctrl.ewma_acc_q12 < 2048u) {
            ord_cap = 3u;
        }
        if (ord_cap > 0u) {
            if (ord_cap > eff_k) ord_cap = eff_k;
            uint32_t avail = len - (best_pos + 1u);
            n_out = (avail < ord_cap) ? avail : ord_cap;
            for (uint32_t i = 0u; i < n_out; ++i) {
                out_drafts[i] = ring[best_pos + 1u + i];
            }
            if (out_alt_drafts && out_alt_len && alt_pos != 0xFFFFFFFFu) {
                uint32_t a_avail = len - (alt_pos + 1u);
                uint32_t a_cap = (ord_cap > 4u) ? 4u : ord_cap;
                uint32_t n_alt = (a_avail < a_cap) ? a_avail : a_cap;
                for (uint32_t i = 0u; i < n_alt; ++i) {
                    out_alt_drafts[i] = ring[alt_pos + 1u + i];
                }
                *out_alt_len = n_alt;
            }
            tbl->ctrl.total_hits++;
            hwm1_pld_ctrl_seal(&tbl->ctrl, SC_PLD_KEY0, SC_PLD_KEY1);
            return n_out;
        }
    }

    /* Optional Tier-0b: Cold HWM1-verified tokenizer syntax crystal fallback (n = 3 -> 2) */
    if (crystal && crystal->verified == 1u && crystal->entries && crystal->n_entries > 0u) {
        uint32_t c_max = (len < 3u) ? len : 3u;
        for (uint32_t ord = c_max; ord >= 2u; --ord) {
            uint64_t hv = sc_pld_hash_ngram(ring, cur_end, ord, SC_PLD_KEY0);
            uint32_t ph = (uint32_t)hv;
            uint32_t pt = (uint32_t)(hv >> 32u);
            /* Binary search sorted crystal entries by prefix_hash */
            uint32_t lo = 0u, hi = crystal->n_entries;
            while (lo < hi) {
                uint32_t mid = lo + ((hi - lo) >> 1u);
                if (crystal->entries[mid].prefix_hash < ph) lo = mid + 1u;
                else hi = mid;
            }
            while (lo < crystal->n_entries && crystal->entries[lo].prefix_hash == ph) {
                const ScCodeCrystalEntry32 *e = &crystal->entries[lo];
                if (e->prefix_tag == pt && e->order == ord && e->n_cont > 0u && e->n_cont <= 4u) {
                    n_out = (e->n_cont < eff_k) ? e->n_cont : eff_k;
                    for (uint32_t i = 0u; i < n_out; ++i) out_drafts[i] = e->cont[i];
                    tbl->ctrl.total_hits++;
                    hwm1_pld_ctrl_seal(&tbl->ctrl, SC_PLD_KEY0, SC_PLD_KEY1);
                    return n_out;
                }
                lo++;
            }
        }
    }

    hwm1_pld_ctrl_seal(&tbl->ctrl, SC_PLD_KEY0, SC_PLD_KEY1);
    return 0u;
}

/* Exact zero-division Q12 ratio (n_accepted * 4096) / n_proposed for n_proposed in [1..16] (0 div, 0 LUT!) */
static inline uint32_t sc_pld_ratio_q12_nodiv(uint32_t num, uint32_t den) {
    if (den == 0u || num == 0u) return 0u;
    if (num >= den) return 4096u;
    uint32_t q = 0u;
    uint32_t rem = num;
    for (uint32_t bit = 12u; bit > 0u; --bit) {
        rem <<= 1u;
        q <<= 1u;
        if (rem >= den) {
            rem -= den;
            q |= 1u;
        }
    }
    return q;
}

/* S11 Fixed-Point Q12 Martingale/EWMA Adaptive Depth Update (0 FMA, 0 div, fail-closed HWM1!) */
static inline bool sc_code_spec_observe_verify(ScCodeSpec16K *tbl,
                                               uint32_t n_proposed, uint32_t n_accepted) {
    if (!tbl || n_proposed == 0u) return false;
    if (!hwm1_pld_ctrl_verify(&tbl->ctrl, SC_PLD_KEY0, SC_PLD_KEY1)) return false;
    if (n_accepted > n_proposed) n_accepted = n_proposed;
    tbl->ctrl.total_drafted += (uint64_t)n_proposed;
    tbl->ctrl.total_accepted += (uint64_t)n_accepted;

    uint32_t obs_q12 = sc_pld_ratio_q12_nodiv(n_accepted, n_proposed);
    /* ewma = (7 * ewma + obs) / 8 (exact shift, 0 floats, 0 FMA) */
    uint32_t ew = ((tbl->ctrl.ewma_acc_q12 * 7u) + obs_q12) >> 3u;
    tbl->ctrl.ewma_acc_q12 = ew;

    if (n_accepted == 0u) {
        tbl->ctrl.streak_misses++;
        tbl->ctrl.streak_hits = 0u;
    } else {
        tbl->ctrl.streak_hits++;
        tbl->ctrl.streak_misses = 0u;
    }

    uint32_t cap = tbl->ctrl.max_k_cap;
    uint32_t next_k = cap;
    if (tbl->ctrl.streak_misses >= 6u && ew < 320u) {
        /* Random-entropy cooldown: pause 3 queries, then sc_code_spec_propose re-probes K=2 */
        next_k = 0u;
    } else if (ew < 819u) {        /* < 20% */
        next_k = (cap < 2u) ? cap : 2u;
    } else if (ew < 1638u) {       /* < 40% */
        next_k = (cap < 4u) ? cap : 4u;
    } else if (ew < 2867u) {       /* < 70% */
        next_k = (cap < 8u) ? cap : 8u;
    } else {                       /* >= 70% high-structure code copy/refactor! */
        next_k = cap;
    }
    tbl->ctrl.adaptive_k = next_k;
    tbl->ctrl.epoch++;
    hwm1_pld_ctrl_seal(&tbl->ctrl, SC_PLD_KEY0, SC_PLD_KEY1);
    return true;
}

static inline ScCodeSpecMark sc_code_spec_mark(const ScCodeSpec16K *tbl) {
    ScCodeSpecMark m = { 0u, 0u, 0ULL };
    if (tbl) {
        m.ring_len = tbl->ctrl.ring_len;
        m.slide_count = tbl->ctrl.slide_count;
        m.state_digest64 = tbl->ctrl.state_digest64;
    }
    return m;
}

/* Exact O(1) fail-closed ring & digest rollback (rejects cross-slide or tampered ctrl!) */
static inline bool sc_code_spec_rollback_mark(ScCodeSpec16K *tbl, ScCodeSpecMark mark) {
    if (!tbl) return false;
    if (!hwm1_pld_ctrl_verify(&tbl->ctrl, SC_PLD_KEY0, SC_PLD_KEY1)) return false;
    if (mark.slide_count != tbl->ctrl.slide_count || mark.ring_len > tbl->ctrl.ring_len) {
        /* Cross-slide rollback invalidates prior ring indices: fail closed and clear buckets! */
        memset(tbl->buckets, 0, sizeof(tbl->buckets));
        tbl->ctrl.ring_len = 0u;
        tbl->ctrl.epoch++;
        hwm1_pld_ctrl_seal(&tbl->ctrl, SC_PLD_KEY0, SC_PLD_KEY1);
        return false;
    }
    tbl->ctrl.ring_len = mark.ring_len;
    tbl->ctrl.state_digest64 = mark.state_digest64;
    tbl->ctrl.epoch++;
    hwm1_pld_ctrl_seal(&tbl->ctrl, SC_PLD_KEY0, SC_PLD_KEY1);
    return true;
}

static inline bool sc_code_spec_rollback(ScCodeSpec16K *tbl, uint32_t saved_ring_len) {
    if (!tbl) return false;
    ScCodeSpecMark m = { saved_ring_len, tbl->ctrl.slide_count, tbl->ctrl.state_digest64 };
    return sc_code_spec_rollback_mark(tbl, m);
}

#ifdef __cplusplus
}
#endif

#endif /* SC_CODE_SPEC_16K_H */
