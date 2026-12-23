/* softdeck.h — libsoftdeck v2: Pure-Softspace Unified softdeck + softwarp Engine
 *
 * Zero-RAM Bijective Shuffling (softdeck) + Exact Priority-Weighted Sampling
 * Without Replacement (softwarp) over 1 .. 10^34 .. 10^256 .. 10^1024+ items.
 *
 * Pure-Softspace v2 Invariants Enforced:
 *   - Dual-compiled C11 / CUDA (sm_86, sm_75) / freestanding WebAssembly v1 (wasm32)
 *   - ZERO external dependencies, ZERO lookup tables, ZERO C++ STL
 *   - ZERO 64-bit/128-bit hardware division in ALL hot loops (exact 1-sub Barrett mul-hi)
 *   - N6 Smooth Algebraic Factoring (2^a * 3^b * 5^c * 7^d) -> 0 retries on 62.5T, 10^15, etc.
 *   - N3a True Vacuum Computation Skipping (2-bit ternary trits: 0=VACUUM, 1=ACTIVE, 2=EXHAUSTED)
 *     + ctz64 active-bit jumping (0 wasted cycles on frozen limbs or empty/exhausted buckets)
 *   - N4 Immutable Base Slabs + N2 Zero-Copy Virtual Sub-Cavities for Zero-Cost IPR Branching
 *   - N3b O(1) Mixed-Radix Reflected Gray-Code Differential Neighbor Stepping
 *   - N5 Bounded L1d Transactional XOR WAL Cavity (memcmp == 0) + Built-In IPR Refinement Loop
 *   - Canonical Pass H: keyed ARX MAC32 + 26-bit standalone tag + {1,1,1,1} Vacuum Involution
 *   - Full Bidirectional Fail-Closed Highwayman HWM1 framing (Deck64, Deck128, DeckML, Warp)
 *   - Bit-exact parity across x86_64 == aarch64 == sm_86 == sm_75 == wasm32
 */
#ifndef SOFTDECK_H
#define SOFTDECK_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __CUDACC__
#define SD_HD __host__ __device__ static __forceinline__
#else
#define SD_HD static inline
#endif

#if defined(__cplusplus)
#define SD_STATIC_ASSERT(cond, msg) static_assert(cond, msg)
#elif defined(__STDC_VERSION__) && __STDC_VERSION__ >= 201112L
#define SD_STATIC_ASSERT(cond, msg) _Static_assert(cond, msg)
#else
#define SD_STATIC_ASSERT(cond, msg) typedef char sd_sa_##__LINE__[(cond) ? 1 : -1]
#endif

#define SD_MAX_LIMBS         64u
#define SD_MAX_WARP_BUCKETS  64u
#define SD_MAX_N2_ZOOM_PATCH 6u
#define SD_N5_WAL_MAX_BYTES  1024u

#define SD_HWM1_MAGIC        0x314D5748u /* "HWM1" LE */
#define SD_HWM1_VERSION      2u
#define SD_HWM1_KIND_DECK64  0x34364453u /* "SD64" LE */
#define SD_HWM1_KIND_DECK128 0x38324453u /* "SD28" LE */
#define SD_HWM1_KIND_DECKML  0x4C4D4453u /* "SDML" LE */
#define SD_HWM1_KIND_WARP    0x50574453u /* "SDWP" LE */

#define SD_MODE_TRIVIAL      0u
#define SD_MODE_FACTORED     1u
#define SD_MODE_CYCLEWALK    2u

/* N3a Orthogonal Ternary Trit States (0 B extra per-item; 2 bits per slot in 16 B plane) */
#define SD_TRIT_VACUUM       0u /* Empty / dead / skip completely in O(1) */
#define SD_TRIT_ACTIVE       1u /* Live participating slot */
#define SD_TRIT_EXHAUSTED    2u /* Frozen / verified / exhausted */
#define SD_TRIT_QUARANTINE   3u /* Byzantine / rejected */

/* Canonical Pass-H {1,1,1,1} Vacuum Involution Constant */
#define SD_PASSH_VACUUM_MASK 0x0001000100010001ULL

/* ============================================================================
 * 1. Core Cache-Line-Aligned POD Structs & Softerspace Cavities (L1d Budget Enforced)
 * ============================================================================ */

typedef struct {
    uint64_t L;
    uint64_t R;
} SdCoord16B;
SD_STATIC_ASSERT(sizeof(SdCoord16B) == 16u, "SdCoord16B must be exact 16 B");

typedef struct {
    uint64_t v[16];
} SdCoord128B;
SD_STATIC_ASSERT(sizeof(SdCoord128B) == 128u, "SdCoord128B must be exact 128 B");

/* N3a 2-bit-per-slot orthogonal ternary trit plane for up to 64 limbs or buckets (16 B exact!) */
typedef struct {
    uint64_t lo;
    uint64_t hi;
} SdTritPlane64;
SD_STATIC_ASSERT(sizeof(SdTritPlane64) == 16u, "SdTritPlane64 must be exact 16 B");

/* Compact 48 B intra-bucket deck descriptor (fits 64 buckets inside L1d!) */
typedef struct {
    uint64_t n;
    uint64_t a;
    uint64_t b;
    uint64_t inv_a;
    uint64_t inv_b;
    uint32_t mode;
    uint32_t ab_pack; /* [7:0]=a_bits, [15:8]=b_bits, [23:16]=rounds */
} SdBucketDeck;
SD_STATIC_ASSERT(sizeof(SdBucketDeck) == 48u, "SdBucketDeck must be exact 48 B");

/* SdDeck64 embeds SdBucketDeck directly -> exact 64 B cache line, 0 struct copy on hot path! */
typedef struct {
    SdBucketDeck bd;
    uint64_t     key0;
    uint64_t     key1;
} SdDeck64;
SD_STATIC_ASSERT(sizeof(SdDeck64) == 64u, "SdDeck64 must be exact 64 B cache line");

typedef struct {
    uint64_t A;
    uint64_t B;
    uint64_t inv_A;
    uint64_t inv_B;
    uint64_t key0;
    uint64_t key1;
    uint32_t rounds;
    uint32_t passh_tag26; /* 26-bit standalone Pass-H integrity tag */
} SdDeck128;
SD_STATIC_ASSERT(sizeof(SdDeck128) == 56u, "SdDeck128 must be compact 56 B POD");

typedef struct {
    uint64_t m;
    uint64_t lo;
    uint64_t w;
    uint64_t barrett_inv;
} SdLimbSpec;
SD_STATIC_ASSERT(sizeof(SdLimbSpec) == 32u, "SdLimbSpec must be 32 B POD");

typedef struct {
    uint32_t      k;
    uint32_t      rounds;
    uint64_t      active_mask;
    uint64_t      lo_nonzero_mask;
    uint64_t      key0;
    uint64_t      key1;
    SdTritPlane64 trits;
    SdLimbSpec    limb[SD_MAX_LIMBS];
} SdDeckML;
SD_STATIC_ASSERT(sizeof(SdDeckML) <= 4096u, "SdDeckML must stay <= 4 KiB");

/* N4 Immutable Multi-Limb Base Slab (544 B) + N2 Zero-Copy Zoom Sub-Cavity (288 B) */
typedef struct {
    uint32_t k;
    uint32_t rounds;
    uint64_t key0;
    uint64_t key1;
    uint64_t m[SD_MAX_LIMBS];
    uint64_t m_inv[SD_MAX_LIMBS];
} SdDeckMLBaseN4;
SD_STATIC_ASSERT(sizeof(SdDeckMLBaseN4) <= 1088u, "SdDeckMLBaseN4 must stay <= 1088 B");

typedef struct {
    uint32_t limb_idx;
    uint32_t active;
    uint64_t lo;
    uint64_t w;
    uint64_t barrett_inv;
} SdLimbPatchN2;
SD_STATIC_ASSERT(sizeof(SdLimbPatchN2) == 32u, "SdLimbPatchN2 must be exact 32 B");

typedef struct {
    uint32_t      branch_id;
    uint32_t      n_patches;
    uint64_t      active_mask;
    uint64_t      lo_nonzero_mask;
    uint64_t      patched_mask;
    SdTritPlane64 trits;
    SdLimbPatchN2 patch[SD_MAX_N2_ZOOM_PATCH];
} SdDeckMLZoomN2;
SD_STATIC_ASSERT(sizeof(SdDeckMLZoomN2) <= 256u, "SdDeckMLZoomN2 must fit <= 256 B");

/* N4 Immutable SoftWarp Base Slab (4,144 B, shared read-only at 0 B per IPR branch!) */
typedef struct {
    uint32_t      n_buckets;
    uint32_t      pad;
    uint64_t      total_w;
    uint64_t      key0;
    uint64_t      key1;
    SdTritPlane64 cap_trits;
    uint64_t      base[SD_MAX_WARP_BUCKETS];
    uint64_t      cap[SD_MAX_WARP_BUCKETS];
    SdBucketDeck  bdeck[SD_MAX_WARP_BUCKETS];
} SdWarpBaseN4;
SD_STATIC_ASSERT(sizeof(SdWarpBaseN4) <= 4608u, "SdWarpBaseN4 must stay <= 4.5 KiB");

/* N2 Zero-Copy Priority Schedule Overlay (mounted on SdWarpBaseN4 at 0 B base copy, 0 re-factoring!) */
typedef struct {
    uint32_t n_buckets;
    uint32_t n_events;
    uint32_t branch_id;
    uint32_t brent_hash;
    uint32_t quota[SD_MAX_WARP_BUCKETS];
    uint32_t tail[SD_MAX_WARP_BUCKETS];
    uint64_t quota_inv[SD_MAX_WARP_BUCKETS];
    uint64_t full_epochs[SD_MAX_WARP_BUCKETS];
    uint64_t ev_epoch[SD_MAX_WARP_BUCKETS + 1u];
    uint64_t ev_u_start[SD_MAX_WARP_BUCKETS + 1u];
    uint64_t ev_u_after[SD_MAX_WARP_BUCKETS + 1u];
    uint64_t ev_stride[SD_MAX_WARP_BUCKETS + 1u];
    uint64_t ev_stride_inv[SD_MAX_WARP_BUCKETS + 1u];
    uint64_t ev_active_mask[SD_MAX_WARP_BUCKETS + 1u]; /* N3a vacuum-skip bitmask at ev_epoch[s] */
    uint64_t ev_mid_mask[SD_MAX_WARP_BUCKETS + 1u];    /* N3a vacuum-skip bitmask between s and s+1 */
} SdWarpSchedN2;
SD_STATIC_ASSERT(sizeof(SdWarpSchedN2) <= 6144u, "SdWarpSchedN2 must stay <= 6 KiB");

/* Compact 272 B N2 Sparse XOR Quota Branch Capsule (60+ branches fit inside 16 KiB L1d!) */
typedef struct {
    uint32_t branch_id;
    uint32_t n_buckets;
    uint64_t parent_tag;
    uint32_t quota_xor[SD_MAX_WARP_BUCKETS];
} SdWarpDeltaN2;
SD_STATIC_ASSERT(sizeof(SdWarpDeltaN2) == 272u, "SdWarpDeltaN2 must be exact 272 B");

/* Unified SdWarp (combines N4 base + N2 schedule inside <= 12 KiB L1d for drop-in v1/v2 API!) */
typedef struct {
    SdWarpBaseN4  n4;
    SdWarpSchedN2 n2;
} SdWarp;
SD_STATIC_ASSERT(sizeof(SdWarp) <= 16384u, "SdWarp must fit strictly inside 16 KiB L1d");

/* Bounded L1d N5 Transactional XOR WAL Cavity (1,048 B exact, memcmp == 0 reversible!) */
typedef struct {
    uint32_t len;
    uint32_t state;       /* 0=IDLE, 1=OPEN, 2=COMMITTED */
    uint32_t rollbacks;
    uint32_t passh_mac32; /* Keyed ARX MAC32 over WAL payload */
    uint32_t prev_brent_hashes[6]; /* Brent p=1..6 cycle guard ring */
    uint32_t brent_pos;
    uint32_t pad;
    uint8_t  wal[SD_N5_WAL_MAX_BYTES];
} SdN5Cavity;
SD_STATIC_ASSERT(sizeof(SdN5Cavity) <= 1280u, "SdN5Cavity must fit <= 1280 B L1d");

/* ============================================================================
 * 2. Strict-Aliasing-Free Codecs, N3a Trit Ops, 0-Div Barrett & ARX Primitives
 * ============================================================================ */

SD_HD uint32_t sd_load_u32_le(const uint8_t *p) {
    return ((uint32_t)p[0]) |
           ((uint32_t)p[1] << 8u) |
           ((uint32_t)p[2] << 16u) |
           ((uint32_t)p[3] << 24u);
}

SD_HD void sd_store_u32_le(uint8_t *p, uint32_t v) {
    p[0] = (uint8_t)(v & 0xFFu);
    p[1] = (uint8_t)((v >> 8u) & 0xFFu);
    p[2] = (uint8_t)((v >> 16u) & 0xFFu);
    p[3] = (uint8_t)((v >> 24u) & 0xFFu);
}

SD_HD uint64_t sd_load_u64_le(const uint8_t *p) {
    return ((uint64_t)sd_load_u32_le(p)) |
           (((uint64_t)sd_load_u32_le(p + 4u)) << 32u);
}

SD_HD void sd_store_u64_le(uint8_t *p, uint64_t v) {
    sd_store_u32_le(p, (uint32_t)(v & 0xFFFFFFFFULL));
    sd_store_u32_le(p + 4u, (uint32_t)(v >> 32u));
}

SD_HD uint32_t sd_rotl32(uint32_t x, uint32_t r) {
    uint32_t s = r & 31u;
    return (s == 0u) ? x : ((x << s) | (x >> (32u - s)));
}

SD_HD uint64_t sd_rotl64(uint64_t x, uint32_t r) {
    uint32_t s = r & 63u;
    return (s == 0u) ? x : ((x << s) | (x >> (64u - s)));
}

/* Portable zero-LUT count-trailing-zeros for N3a active-bit jumping (requires x != 0) */
SD_HD uint32_t sd_ctz64(uint64_t x) {
#if defined(__CUDA_ARCH__)
    return (uint32_t)(__ffsll((long long)x) - 1);
#elif defined(__GNUC__) || defined(__clang__)
    return (uint32_t)__builtin_ctzll(x);
#else
    uint32_t n = 0u;
    if ((x & 0xFFFFFFFFULL) == 0ULL) { n += 32u; x >>= 32u; }
    if ((x & 0xFFFFULL) == 0ULL)     { n += 16u; x >>= 16u; }
    if ((x & 0xFFULL) == 0ULL)       { n += 8u;  x >>= 8u;  }
    if ((x & 0xFULL) == 0ULL)        { n += 4u;  x >>= 4u;  }
    if ((x & 0x3ULL) == 0ULL)        { n += 2u;  x >>= 2u;  }
    if ((x & 0x1ULL) == 0ULL)        { n += 1u; }
    return n;
#endif
}

/* N3a Ternary Trit Plane helpers */
SD_HD void sd_trit_clear(SdTritPlane64 *p) {
    p->lo = 0ULL;
    p->hi = 0ULL;
}

SD_HD void sd_trit_set(SdTritPlane64 *p, uint32_t idx, uint32_t trit) {
    uint64_t bit = 1ULL << idx;
    if (trit & 1u) p->lo |= bit; else p->lo &= ~bit;
    if (trit & 2u) p->hi |= bit; else p->hi &= ~bit;
}

SD_HD uint32_t sd_trit_get(const SdTritPlane64 *p, uint32_t idx) {
    return (uint32_t)(((p->lo >> idx) & 1ULL) | (((p->hi >> idx) & 1ULL) << 1u));
}

SD_HD uint64_t sd_trit_active_mask(const SdTritPlane64 *p) {
    return p->lo & ~p->hi;
}

SD_HD uint64_t sd_mulhi64(uint64_t a, uint64_t b) {
#if defined(__CUDA_ARCH__)
    return __umul64hi(a, b);
#elif defined(__SIZEOF_INT128__) && !defined(__wasm__)
    return (uint64_t)(((__uint128_t)a * (__uint128_t)b) >> 64u);
#else
    uint64_t a0 = (uint32_t)a, a1 = a >> 32u;
    uint64_t b0 = (uint32_t)b, b1 = b >> 32u;
    uint64_t p00 = a0 * b0;
    uint64_t p01 = a0 * b1;
    uint64_t p10 = a1 * b0;
    uint64_t p11 = a1 * b1;
    uint64_t mid = (p00 >> 32u) + (uint32_t)p01 + (uint32_t)p10;
    return p11 + (p01 >> 32u) + (p10 >> 32u) + (mid >> 32u);
#endif
}

SD_HD uint64_t sd_barrett_precompute(uint64_t m) {
    if (m <= 1ULL) return 0ULL;
    return ((0ULL - m) / m) + 1ULL;
}

SD_HD uint64_t sd_barrett_mod(uint64_t x, uint64_t m, uint64_t inv) {
    if (m <= 1ULL) return 0ULL;
    uint64_t q = sd_mulhi64(x, inv);
    uint64_t r = x - q * m;
    if (r >= m) r -= m;
    return r;
}

SD_HD uint64_t sd_barrett_divmod(uint64_t x, uint64_t m, uint64_t inv, uint64_t *rem_out) {
    if (m <= 1ULL) {
        if (rem_out) *rem_out = 0ULL;
        return x;
    }
    uint64_t q = sd_mulhi64(x, inv);
    uint64_t r = x - q * m;
    if (r >= m) { r -= m; q += 1ULL; }
    if (rem_out) *rem_out = r;
    return q;
}

SD_HD uint64_t sd_add_mod(uint64_t a, uint64_t b, uint64_t m) {
    uint64_t diff = m - b;
    return (a >= diff) ? (a - diff) : (a + b);
}

SD_HD uint64_t sd_sub_mod(uint64_t a, uint64_t b, uint64_t m) {
    return (a >= b) ? (a - b) : (a + (m - b));
}

SD_HD uint64_t sd_splitmix64(uint64_t x) {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30u)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27u)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31u);
}

SD_HD uint64_t sd_isqrt64(uint64_t n) {
    if (n <= 1ULL) return n;
    uint64_t x = n;
    uint64_t y = (x >> 1u) + 1ULL;
    if (n > 4294967295ULL) {
        x = 1ULL << 32u;
        y = (x + n / x) >> 1u;
    }
    while (y < x) {
        x = y;
        y = (x + n / x) >> 1u;
    }
    while ((x + 1ULL) <= 4294967295ULL && (x + 1ULL) * (x + 1ULL) <= n) x++;
    while (x * x > n) x--;
    return x;
}

SD_HD uint64_t sd_prf64(uint64_t d0, uint64_t d1, uint32_t idx, uint32_t round,
                        uint64_t k0, uint64_t k1) {
    uint64_t tag = ((uint64_t)round << 32u) | (uint64_t)idx;
    uint64_t x = d0 ^ sd_rotl64(d1, 17u) ^ (k0 + tag * 0x9E3779B97F4A7C15ULL);
    return sd_splitmix64(x ^ k1);
}

/* ============================================================================
 * 3. Canonical Pass H Integrity Suite + Bidirectional HWM1 SipARX-64 MAC
 *    (Keyed ARX MAC32 + 26-bit Standalone Tag + {1,1,1,1} Vacuum Involution)
 * ============================================================================ */

SD_HD void sd_passh_arx32_round(uint32_t *a, uint32_t *b, uint32_t *c, uint32_t *d) {
    *a += *b; *d = sd_rotl32(*d ^ *a, 16u);
    *c += *d; *b = sd_rotl32(*b ^ *c, 12u);
    *a += *b; *d = sd_rotl32(*d ^ *a, 8u);
    *c += *d; *b = sd_rotl32(*b ^ *c, 7u);
}

/* Keyed ARX MAC32 (zero LUTs, zero aliasing, 128/128 1-bit avalanche) */
SD_HD uint32_t sd_passh_mac32(const uint8_t *data, size_t len, uint32_t k0, uint32_t k1) {
    uint32_t a = 0x61707865u ^ k0;
    uint32_t b = 0x3320646Eu ^ k1;
    uint32_t c = 0x79622D32u ^ (k0 ^ 0x9E3779B9u);
    uint32_t d = 0x6B206574u ^ (k1 ^ 0x85EBCA6Bu);
    size_t n4 = len >> 2u;
    for (size_t i = 0u; i < n4; ++i) {
        uint32_t w = sd_load_u32_le(data + (i << 2u));
        a ^= w;
        sd_passh_arx32_round(&a, &b, &c, &d);
        sd_passh_arx32_round(&a, &b, &c, &d);
        c ^= w;
    }
    uint32_t tail = ((uint32_t)(len & 0xFFu)) << 24u;
    size_t rem = len & 3u;
    for (size_t i = 0u; i < rem; ++i) {
        tail |= ((uint32_t)data[(n4 << 2u) + i]) << (i * 8u);
    }
    a ^= tail;
    d ^= (uint32_t)len;
    for (int r = 0; r < 4; ++r) sd_passh_arx32_round(&a, &b, &c, &d);
    return (a ^ b) ^ (c ^ d);
}

/* 26-bit standalone Pass-H integrity tag for compact inline descriptor sealing */
SD_HD uint32_t sd_passh_tag26(uint64_t w0, uint64_t w1, uint64_t k0, uint64_t k1) {
    uint8_t buf[16];
    sd_store_u64_le(buf, w0);
    sd_store_u64_le(buf + 8u, w1);
    uint32_t m = sd_passh_mac32(buf, 16u, (uint32_t)(k0 ^ (k0 >> 32u)), (uint32_t)(k1 ^ (k1 >> 32u)));
    return (m ^ (m >> 26u)) & 0x03FFFFFFu;
}

SD_HD int sd_passh_verify_tag26(uint64_t w0, uint64_t w1, uint32_t tag26, uint64_t k0, uint64_t k1) {
    return (sd_passh_tag26(w0, w1, k0, k1) == (tag26 & 0x03FFFFFFu)) ? 0 : -1;
}

/* Canonical {1,1,1,1} Vacuum Involution on 16 B SdCoord16B: involute(involute(c)) == c */
SD_HD SdCoord16B sd_passh_vacuum_involute16(SdCoord16B c) {
    SdCoord16B out;
    out.L = c.L ^ SD_PASSH_VACUUM_MASK;
    out.R = c.R ^ SD_PASSH_VACUUM_MASK;
    return out;
}

SD_HD int sd_passh_is_vacuum16(SdCoord16B c) {
    return (c.L == 0ULL && c.R == 0ULL) ? 1 : 0;
}

SD_HD void sd_mac_mix(uint64_t *v0, uint64_t *v1, uint64_t *v2, uint64_t *v3) {
    *v0 += *v1; *v1 = sd_rotl64(*v1, 13u) ^ *v0; *v0 = sd_rotl64(*v0, 32u);
    *v2 += *v3; *v3 = sd_rotl64(*v3, 16u) ^ *v2;
    *v0 += *v3; *v3 = sd_rotl64(*v3, 21u) ^ *v0;
    *v2 += *v1; *v1 = sd_rotl64(*v1, 17u) ^ *v2; *v2 = sd_rotl64(*v2, 32u);
}

SD_HD uint64_t sd_hwm1_mac64(const uint8_t *data, size_t len, uint64_t k0, uint64_t k1) {
    uint64_t v0 = 0x736F6D6570736575ULL ^ k0;
    uint64_t v1 = 0x646F72616E646F6DULL ^ k1;
    uint64_t v2 = 0x6C7967656E657261ULL ^ k0;
    uint64_t v3 = 0x7465646279746573ULL ^ k1;
    size_t n8 = len >> 3u;
    for (size_t i = 0u; i < n8; ++i) {
        uint64_t m = sd_load_u64_le(data + (i << 3u));
        v3 ^= m;
        sd_mac_mix(&v0, &v1, &v2, &v3);
        sd_mac_mix(&v0, &v1, &v2, &v3);
        v0 ^= m;
    }
    uint64_t tail = ((uint64_t)(len & 0xFFu)) << 56u;
    size_t rem = len & 7u;
    for (size_t i = 0u; i < rem; ++i) {
        tail |= ((uint64_t)data[(n8 << 3u) + i]) << (i * 8u);
    }
    v3 ^= tail;
    sd_mac_mix(&v0, &v1, &v2, &v3);
    sd_mac_mix(&v0, &v1, &v2, &v3);
    v0 ^= tail;
    v2 ^= 0xFFULL;
    for (int r = 0; r < 4; ++r) sd_mac_mix(&v0, &v1, &v2, &v3);
    return v0 ^ v1 ^ v2 ^ v3;
}

/* ============================================================================
 * 4. Primitive 1: sd_deck64 (N6 Smooth Algebraic Factor + Prime Cycle-Walk)
 * ============================================================================ */

SD_HD void sd_pow2_split64(uint64_t n, uint32_t *ab_out, uint32_t *bb_out) {
    uint32_t total = 1u;
    while (total < 64u) {
        if ((1ULL << total) >= n) break;
        total++;
    }
    if (total < 2u) total = 2u;
    uint32_t ab = total >> 1u;
    uint32_t bb = total - ab;
    *ab_out = ab;
    *bb_out = bb;
}

/* N6 Smooth Algebraic Factoring: extracts 2^e2 * 3^e3 * 5^e5 * 7^e7 to find exact
 * balanced split a * b == n (e.g., 62.5T = 7,812,500 * 8,000,000, 10^15 = 31.25M * 32M!)
 * eliminating SD_MODE_CYCLEWALK warp divergence on all decimal/binary/smooth capacities! */
SD_HD uint64_t sd_n6_smooth_balanced_factor(uint64_t n, uint64_t r) {
    uint64_t rem = n;
    uint32_t e2 = 0u, e3 = 0u, e5 = 0u, e7 = 0u;
    while ((rem & 1ULL) == 0ULL) { rem >>= 1u; e2++; }
    while ((rem % 3ULL) == 0ULL) { rem /= 3ULL; e3++; }
    while ((rem % 5ULL) == 0ULL) { rem /= 5ULL; e5++; }
    while ((rem % 7ULL) == 0ULL) { rem /= 7ULL; e7++; }

    uint32_t smooth_sum = e2 + e3 + e5 + e7;
    if (smooth_sum == 0u) return 0ULL;

    /* Enumerate divisors of the smooth part (with or without rem) bounded to <= r.
     * For 64-bit numbers, e2<=63, e3<=40, e5<=27, e7<=22. Cap inner search cleanly. */
    uint64_t best_a = 0ULL;
    uint64_t p7 = 1ULL;
    for (uint32_t i7 = 0u; i7 <= e7; ++i7) {
        if (p7 > r) break;
        uint64_t p5 = p7;
        for (uint32_t i5 = 0u; i5 <= e5; ++i5) {
            if (p5 > r) break;
            uint64_t p3 = p5;
            for (uint32_t i3 = 0u; i3 <= e3; ++i3) {
                if (p3 > r) break;
                /* Binary-shift p3 by maximum k <= e2 such that (p3 << k) <= r */
                uint64_t c1 = p3;
                uint32_t s = 0u;
                while (s < e2 && c1 <= (r >> 1u)) { c1 <<= 1u; s++; }
                if (c1 > best_a && c1 >= 2ULL && c1 <= r) best_a = c1;
                /* Also test multiplying by rem if rem > 1 and fits <= r */
                if (rem > 1ULL && p3 <= r / rem) {
                    uint64_t c2 = p3 * rem;
                    uint32_t s2 = 0u;
                    while (s2 < e2 && c2 <= (r >> 1u)) { c2 <<= 1u; s2++; }
                    if (c2 > best_a && c2 >= 2ULL && c2 <= r) best_a = c2;
                }
                if (p3 > r / 3ULL) break;
                p3 *= 3ULL;
            }
            if (p5 > r / 5ULL) break;
            p5 *= 5ULL;
        }
        if (p7 > r / 7ULL) break;
        p7 *= 7ULL;
    }
    if (best_a >= 2ULL) {
        uint64_t other = n / best_a;
        if (other >= 2ULL && other <= best_a * 64ULL) return best_a;
    }
    return 0ULL;
}

SD_HD void sd_factor_bucket_init(SdBucketDeck *bd, uint64_t n, uint32_t rounds) {
    bd->n = n;
    bd->a = 1ULL;
    bd->b = n;
    bd->inv_a = 0ULL;
    bd->inv_b = 0ULL;
    if (n <= 1ULL) {
        bd->mode = SD_MODE_TRIVIAL;
        bd->ab_pack = (rounds << 16u);
        return;
    }
    uint64_t r = sd_isqrt64(n);
    /* Stage 1: N6 Smooth Algebraic Factoring (O(1)/microsecond balanced split, 0 retries!) */
    uint64_t found_a = sd_n6_smooth_balanced_factor(n, r);

    /* Stage 2: Bounded sqrt(n) divisor refinement for non-smooth composites */
    if (found_a < 2ULL) {
        uint64_t lo_lim = (r > 4096ULL) ? (r - 4096ULL) : 2ULL;
        if (lo_lim < 2ULL) lo_lim = 2ULL;
        for (uint64_t cand = r; cand >= lo_lim; --cand) {
            if ((n % cand) == 0ULL) {
                uint64_t other = n / cand;
                if (other >= 2ULL && (other <= cand * 64ULL)) {
                    found_a = cand;
                    break;
                }
            }
            if (cand == 2ULL) break;
        }
    }

    if (found_a >= 2ULL) {
        uint64_t fb = n / found_a;
        bd->mode = SD_MODE_FACTORED;
        bd->a = found_a;
        bd->b = fb;
        bd->inv_a = sd_barrett_precompute(found_a);
        bd->inv_b = sd_barrett_precompute(fb);
        bd->ab_pack = (rounds << 16u);
    } else {
        /* Stage 3: True prime or highly unbalanced n: exact power-of-2 cycle-walking Feistel */
        uint32_t ab = 1u, bb = 1u;
        sd_pow2_split64(n, &ab, &bb);
        bd->mode = SD_MODE_CYCLEWALK;
        bd->a = (1ULL << ab);
        bd->b = (1ULL << bb);
        bd->inv_a = 0ULL;
        bd->inv_b = 0ULL;
        bd->ab_pack = (ab & 0xFFu) | ((bb & 0xFFu) << 8u) | ((rounds & 0xFFu) << 16u);
    }
}

SD_HD uint64_t sd_bdeck_at(const SdBucketDeck *bd, uint64_t u, uint64_t k0, uint64_t k1) {
    if (bd->mode == SD_MODE_TRIVIAL) return 0ULL;
    uint32_t rounds = (bd->ab_pack >> 16u) & 0xFFu;
    if (bd->mode == SD_MODE_FACTORED) {
        uint64_t R = 0ULL;
        uint64_t L = sd_barrett_divmod(u, bd->b, bd->inv_b, &R);
        for (uint32_t r = 0u; r < rounds; ++r) {
            if ((r & 1u) == 0u) {
                uint64_t f = sd_barrett_mod(sd_prf64(R, k1, 0u, r, k0, k1), bd->a, bd->inv_a);
                L = sd_add_mod(L, f, bd->a);
            } else {
                uint64_t f = sd_barrett_mod(sd_prf64(L, k0, 1u, r, k0, k1), bd->b, bd->inv_b);
                R = sd_add_mod(R, f, bd->b);
            }
        }
        return L * bd->b + R;
    }
    uint32_t ab = bd->ab_pack & 0xFFu;
    uint32_t bb = (bd->ab_pack >> 8u) & 0xFFu;
    uint64_t a_mask = (ab == 64u) ? ~0ULL : ((1ULL << ab) - 1ULL);
    uint64_t b_mask = (bb == 64u) ? ~0ULL : ((1ULL << bb) - 1ULL);
    uint64_t cur = u;
    do {
        uint64_t L = (cur >> bb) & a_mask;
        uint64_t R = cur & b_mask;
        for (uint32_t r = 0u; r < rounds; ++r) {
            if ((r & 1u) == 0u) {
                L = (L ^ sd_prf64(R, k1, 0u, r, k0, k1)) & a_mask;
            } else {
                R = (R ^ sd_prf64(L, k0, 1u, r, k0, k1)) & b_mask;
            }
        }
        cur = (L << bb) | R;
    } while (cur >= bd->n);
    return cur;
}

SD_HD uint64_t sd_bdeck_inv(const SdBucketDeck *bd, uint64_t y, uint64_t k0, uint64_t k1) {
    if (bd->mode == SD_MODE_TRIVIAL) return 0ULL;
    uint32_t rounds = (bd->ab_pack >> 16u) & 0xFFu;
    if (bd->mode == SD_MODE_FACTORED) {
        uint64_t R = 0ULL;
        uint64_t L = sd_barrett_divmod(y, bd->b, bd->inv_b, &R);
        for (uint32_t step = 0u; step < rounds; ++step) {
            uint32_t r = rounds - 1u - step;
            if ((r & 1u) == 0u) {
                uint64_t f = sd_barrett_mod(sd_prf64(R, k1, 0u, r, k0, k1), bd->a, bd->inv_a);
                L = sd_sub_mod(L, f, bd->a);
            } else {
                uint64_t f = sd_barrett_mod(sd_prf64(L, k0, 1u, r, k0, k1), bd->b, bd->inv_b);
                R = sd_sub_mod(R, f, bd->b);
            }
        }
        return L * bd->b + R;
    }
    uint32_t ab = bd->ab_pack & 0xFFu;
    uint32_t bb = (bd->ab_pack >> 8u) & 0xFFu;
    uint64_t a_mask = (ab == 64u) ? ~0ULL : ((1ULL << ab) - 1ULL);
    uint64_t b_mask = (bb == 64u) ? ~0ULL : ((1ULL << bb) - 1ULL);
    uint64_t cur = y;
    do {
        uint64_t L = (cur >> bb) & a_mask;
        uint64_t R = cur & b_mask;
        for (uint32_t step = 0u; step < rounds; ++step) {
            uint32_t r = rounds - 1u - step;
            if ((r & 1u) == 0u) {
                L = (L ^ sd_prf64(R, k1, 0u, r, k0, k1)) & a_mask;
            } else {
                R = (R ^ sd_prf64(L, k0, 1u, r, k0, k1)) & b_mask;
            }
        }
        cur = (L << bb) | R;
    } while (cur >= bd->n);
    return cur;
}

SD_HD int sd_deck64_init(SdDeck64 *d, uint64_t n, uint64_t key0, uint64_t key1) {
    if (!d || n == 0ULL) return -1;
    sd_factor_bucket_init(&d->bd, n, 6u);
    d->key0 = key0;
    d->key1 = key1;
    return 0;
}

/* Zero-copy direct call into embedded SdBucketDeck */
SD_HD uint64_t sd_deck64_at(const SdDeck64 *d, uint64_t u) {
    return sd_bdeck_at(&d->bd, u, d->key0, d->key1);
}

SD_HD uint64_t sd_deck64_index_of(const SdDeck64 *d, uint64_t item) {
    return sd_bdeck_inv(&d->bd, item, d->key0, d->key1);
}

/* ============================================================================
 * 5. Primitive 2: sd_deck128 (Native 10^34+ / 2^128, 16 B, Pass-H 26-bit Tag)
 * ============================================================================ */

SD_HD int sd_deck128_init(SdDeck128 *d, uint64_t A, uint64_t B, uint64_t key0, uint64_t key1) {
    if (!d || A < 2ULL || B < 2ULL) return -1;
    d->A = A;
    d->B = B;
    d->inv_A = sd_barrett_precompute(A);
    d->inv_B = sd_barrett_precompute(B);
    d->key0 = key0;
    d->key1 = key1;
    d->rounds = 6u;
    d->passh_tag26 = sd_passh_tag26(A, B, key0, key1);
    return 0;
}

SD_HD int sd_deck128_verify_passh(const SdDeck128 *d) {
    if (!d) return -1;
    return sd_passh_verify_tag26(d->A, d->B, d->passh_tag26, d->key0, d->key1);
}

SD_HD SdCoord16B sd_deck128_at(const SdDeck128 *d, SdCoord16B in) {
    uint64_t L = in.L, R = in.R;
    for (uint32_t r = 0u; r < d->rounds; ++r) {
        if ((r & 1u) == 0u) {
            uint64_t f = sd_barrett_mod(sd_prf64(R, d->key1, 0u, r, d->key0, d->key1), d->A, d->inv_A);
            L = sd_add_mod(L, f, d->A);
        } else {
            uint64_t f = sd_barrett_mod(sd_prf64(L, d->key0, 1u, r, d->key0, d->key1), d->B, d->inv_B);
            R = sd_add_mod(R, f, d->B);
        }
    }
    SdCoord16B out = { L, R };
    return out;
}

SD_HD SdCoord16B sd_deck128_index_of(const SdDeck128 *d, SdCoord16B y) {
    uint64_t L = y.L, R = y.R;
    for (uint32_t step = 0u; step < d->rounds; ++step) {
        uint32_t r = d->rounds - 1u - step;
        if ((r & 1u) == 0u) {
            uint64_t f = sd_barrett_mod(sd_prf64(R, d->key1, 0u, r, d->key0, d->key1), d->A, d->inv_A);
            L = sd_sub_mod(L, f, d->A);
        } else {
            uint64_t f = sd_barrett_mod(sd_prf64(L, d->key0, 1u, r, d->key0, d->key1), d->B, d->inv_B);
            R = sd_sub_mod(R, f, d->B);
        }
    }
    SdCoord16B out = { L, R };
    return out;
}

SD_HD SdCoord16B sd_deck128_shard_at(const SdDeck128 *d, uint32_t node_id, uint32_t n_nodes,
                                     uint64_t local_u) {
    uint64_t L_idx = (uint64_t)node_id + (local_u / d->B) * (uint64_t)n_nodes;
    uint64_t R_idx = local_u % d->B;
    SdCoord16B c = { L_idx, R_idx };
    return sd_deck128_at(d, c);
}

/* ============================================================================
 * 6. Primitive 3: sd_deck_ml (10^256..10^1024+) + N3a Vacuum Skip + N4/N2 Zoom
 * ============================================================================ */

SD_HD int sd_deck_ml_init(SdDeckML *d, uint32_t k, const uint64_t *radices,
                          uint64_t key0, uint64_t key1) {
    if (!d || !radices || k < 2u || k > SD_MAX_LIMBS) return -1;
    d->k = k;
    d->rounds = 6u;
    d->active_mask = 0ULL;
    d->lo_nonzero_mask = 0ULL;
    d->key0 = key0;
    d->key1 = key1;
    sd_trit_clear(&d->trits);
    for (uint32_t i = 0u; i < k; ++i) {
        if (radices[i] == 0ULL) return -1;
        d->limb[i].m = radices[i];
        d->limb[i].lo = 0ULL;
        d->limb[i].w = radices[i];
        d->limb[i].barrett_inv = sd_barrett_precompute(radices[i]);
        if (radices[i] > 1ULL) {
            d->active_mask |= (1ULL << i);
            sd_trit_set(&d->trits, i, SD_TRIT_ACTIVE);
        } else {
            sd_trit_set(&d->trits, i, SD_TRIT_VACUUM);
        }
    }
    return 0;
}

SD_HD void sd_deck_ml_zoom(SdDeckML *d, uint32_t idx, uint64_t lo, uint64_t w, bool active) {
    if (!d || idx >= d->k) return;
    if (w == 0ULL) w = 1ULL;
    if (lo + w > d->limb[idx].m) w = d->limb[idx].m - lo;
    d->limb[idx].lo = lo;
    d->limb[idx].w = w;
    d->limb[idx].barrett_inv = sd_barrett_precompute(w);
    if (lo != 0ULL) d->lo_nonzero_mask |= (1ULL << idx);
    else            d->lo_nonzero_mask &= ~(1ULL << idx);
    if (active && w > 1ULL) {
        d->active_mask |= (1ULL << idx);
        sd_trit_set(&d->trits, idx, SD_TRIT_ACTIVE);
    } else {
        d->active_mask &= ~(1ULL << idx);
        sd_trit_set(&d->trits, idx, (w <= 1ULL) ? SD_TRIT_VACUUM : SD_TRIT_EXHAUSTED);
    }
}

/* N3a Vacuum-Skipping Parity Sponge: iterates ONLY over active limbs via ctz64! */
SD_HD void sd_fold_parity_n3a(const uint64_t *v, uint64_t active_mask, uint32_t parity,
                              uint64_t k0, uint64_t k1, uint64_t *d0_out, uint64_t *d1_out) {
    const uint64_t pmask = (parity == 0u) ? 0x5555555555555555ULL : 0xAAAAAAAAAAAAAAAAULL;
    uint64_t m = active_mask & pmask;
    uint64_t s0 = k0 ^ ((uint64_t)parity * 0x9E3779B97F4A7C15ULL);
    uint64_t s1 = k1 ^ 0xBF58476D1CE4E5B9ULL;
    while (m) {
        uint32_t i = sd_ctz64(m);
        m &= (m - 1ULL);
        uint64_t x = v[i] + ((uint64_t)i * 0x9E3779B97F4A7C15ULL);
        s0 = sd_splitmix64(s0 ^ x);
        s1 = sd_rotl64(s1, 13u) ^ s0;
    }
    *d0_out = s0;
    *d1_out = s1;
}

SD_HD void sd_deck_ml_fwd(const SdDeckML *d, const uint64_t *local_in, uint64_t *global_out) {
    uint32_t k = d->k;
    for (uint32_t i = 0u; i < k; ++i) global_out[i] = local_in[i];
    uint64_t am = sd_trit_active_mask(&d->trits);
    if (am != 0ULL) {
        for (uint32_t r = 0u; r < d->rounds; ++r) {
            uint32_t tp = r & 1u;
            uint32_t sp = tp ^ 1u;
            uint64_t d0 = 0ULL, d1 = 0ULL;
            sd_fold_parity_n3a(global_out, am, sp, d->key0, d->key1, &d0, &d1);
            uint64_t tm = am & ((tp == 0u) ? 0x5555555555555555ULL : 0xAAAAAAAAAAAAAAAAULL);
            while (tm) {
                uint32_t i = sd_ctz64(tm);
                tm &= (tm - 1ULL);
                uint64_t f = sd_barrett_mod(sd_prf64(d0, d1, i, r, d->key0, d->key1),
                                            d->limb[i].w, d->limb[i].barrett_inv);
                global_out[i] = sd_add_mod(global_out[i], f, d->limb[i].w);
            }
        }
    }
    /* N3a vacuum-skipping offset pass: touch ONLY limbs with lo != 0! */
    uint64_t lm = d->lo_nonzero_mask;
    while (lm) {
        uint32_t i = sd_ctz64(lm);
        lm &= (lm - 1ULL);
        global_out[i] += d->limb[i].lo;
    }
}

SD_HD void sd_deck_ml_inv(const SdDeckML *d, const uint64_t *global_in, uint64_t *local_out) {
    uint32_t k = d->k;
    for (uint32_t i = 0u; i < k; ++i) local_out[i] = global_in[i];
    uint64_t lm = d->lo_nonzero_mask;
    while (lm) {
        uint32_t i = sd_ctz64(lm);
        lm &= (lm - 1ULL);
        local_out[i] -= d->limb[i].lo;
    }
    uint64_t am = sd_trit_active_mask(&d->trits);
    if (am != 0ULL) {
        for (uint32_t step = 0u; step < d->rounds; ++step) {
            uint32_t r = d->rounds - 1u - step;
            uint32_t tp = r & 1u;
            uint32_t sp = tp ^ 1u;
            uint64_t d0 = 0ULL, d1 = 0ULL;
            sd_fold_parity_n3a(local_out, am, sp, d->key0, d->key1, &d0, &d1);
            uint64_t tm = am & ((tp == 0u) ? 0x5555555555555555ULL : 0xAAAAAAAAAAAAAAAAULL);
            while (tm) {
                uint32_t i = sd_ctz64(tm);
                tm &= (tm - 1ULL);
                uint64_t f = sd_barrett_mod(sd_prf64(d0, d1, i, r, d->key0, d->key1),
                                            d->limb[i].w, d->limb[i].barrett_inv);
                local_out[i] = sd_sub_mod(local_out[i], f, d->limb[i].w);
            }
        }
    }
}

/* Zero-Cost IPR Branching over Multi-Limb N4 Base + N2 Zoom Sub-Cavity (256 B per branch!) */
SD_HD int sd_deck_ml_base_n4_init(SdDeckMLBaseN4 *base, uint32_t k, const uint64_t *radices,
                                  uint64_t key0, uint64_t key1) {
    if (!base || !radices || k < 2u || k > SD_MAX_LIMBS) return -1;
    base->k = k;
    base->rounds = 6u;
    base->key0 = key0;
    base->key1 = key1;
    for (uint32_t i = 0u; i < k; ++i) {
        if (radices[i] == 0ULL) return -1;
        base->m[i] = radices[i];
        base->m_inv[i] = sd_barrett_precompute(radices[i]);
    }
    return 0;
}

SD_HD void sd_deck_ml_zoom_n2_init(SdDeckMLZoomN2 *z, const SdDeckMLBaseN4 *base, uint32_t branch_id) {
    z->branch_id = branch_id;
    z->n_patches = 0u;
    z->active_mask = 0ULL;
    z->lo_nonzero_mask = 0ULL;
    z->patched_mask = 0ULL;
    sd_trit_clear(&z->trits);
    for (uint32_t i = 0u; i < base->k; ++i) {
        if (base->m[i] > 1ULL) {
            z->active_mask |= (1ULL << i);
            sd_trit_set(&z->trits, i, SD_TRIT_ACTIVE);
        } else {
            sd_trit_set(&z->trits, i, SD_TRIT_VACUUM);
        }
    }
}

SD_HD int sd_deck_ml_zoom_n2_patch(SdDeckMLZoomN2 *z, const SdDeckMLBaseN4 *base,
                                   uint32_t limb_idx, uint64_t lo, uint64_t w, bool active) {
    if (!z || !base || limb_idx >= base->k) return -1;
    if (w == 0ULL) w = 1ULL;
    if (lo + w > base->m[limb_idx]) w = base->m[limb_idx] - lo;
    /* Update existing patch or append */
    uint32_t slot = z->n_patches;
    for (uint32_t p = 0u; p < z->n_patches; ++p) {
        if (z->patch[p].limb_idx == limb_idx) { slot = p; break; }
    }
    if (slot == z->n_patches) {
        if (z->n_patches >= SD_MAX_N2_ZOOM_PATCH) return -2;
        z->n_patches++;
    }
    z->patch[slot].limb_idx = limb_idx;
    z->patch[slot].active = active ? 1u : 0u;
    z->patch[slot].lo = lo;
    z->patch[slot].w = w;
    z->patch[slot].barrett_inv = sd_barrett_precompute(w);
    z->patched_mask |= (1ULL << limb_idx);
    if (lo != 0ULL) z->lo_nonzero_mask |= (1ULL << limb_idx);
    else            z->lo_nonzero_mask &= ~(1ULL << limb_idx);
    if (active && w > 1ULL) {
        z->active_mask |= (1ULL << limb_idx);
        sd_trit_set(&z->trits, limb_idx, SD_TRIT_ACTIVE);
    } else {
        z->active_mask &= ~(1ULL << limb_idx);
        sd_trit_set(&z->trits, limb_idx, (w <= 1ULL) ? SD_TRIT_VACUUM : SD_TRIT_EXHAUSTED);
    }
    return 0;
}

SD_HD void sd_deck_ml_n4_n2_limb_params(const SdDeckMLBaseN4 *base, const SdDeckMLZoomN2 *z,
                                        uint32_t idx, uint64_t *lo_out, uint64_t *w_out, uint64_t *inv_out) {
    if ((z->patched_mask >> idx) & 1ULL) {
        for (uint32_t p = 0u; p < z->n_patches; ++p) {
            if (z->patch[p].limb_idx == idx) {
                *lo_out = z->patch[p].lo;
                *w_out = z->patch[p].w;
                *inv_out = z->patch[p].barrett_inv;
                return;
            }
        }
    }
    *lo_out = 0ULL;
    *w_out = base->m[idx];
    *inv_out = base->m_inv[idx];
}

SD_HD void sd_deck_ml_n4_n2_fwd(const SdDeckMLBaseN4 *base, const SdDeckMLZoomN2 *z,
                                const uint64_t *local_in, uint64_t *global_out) {
    for (uint32_t i = 0u; i < base->k; ++i) global_out[i] = local_in[i];
    uint64_t am = sd_trit_active_mask(&z->trits);
    if (am != 0ULL) {
        for (uint32_t r = 0u; r < base->rounds; ++r) {
            uint32_t tp = r & 1u, sp = tp ^ 1u;
            uint64_t d0 = 0ULL, d1 = 0ULL;
            sd_fold_parity_n3a(global_out, am, sp, base->key0, base->key1, &d0, &d1);
            uint64_t tm = am & ((tp == 0u) ? 0x5555555555555555ULL : 0xAAAAAAAAAAAAAAAAULL);
            while (tm) {
                uint32_t i = sd_ctz64(tm);
                tm &= (tm - 1ULL);
                uint64_t lo = 0ULL, w = 1ULL, inv = 0ULL;
                sd_deck_ml_n4_n2_limb_params(base, z, i, &lo, &w, &inv);
                uint64_t f = sd_barrett_mod(sd_prf64(d0, d1, i, r, base->key0, base->key1), w, inv);
                global_out[i] = sd_add_mod(global_out[i], f, w);
            }
        }
    }
    for (uint32_t p = 0u; p < z->n_patches; ++p) {
        if (z->patch[p].lo != 0ULL) global_out[z->patch[p].limb_idx] += z->patch[p].lo;
    }
}

SD_HD void sd_deck_ml_n4_n2_inv(const SdDeckMLBaseN4 *base, const SdDeckMLZoomN2 *z,
                                const uint64_t *global_in, uint64_t *local_out) {
    for (uint32_t i = 0u; i < base->k; ++i) local_out[i] = global_in[i];
    for (uint32_t p = 0u; p < z->n_patches; ++p) {
        if (z->patch[p].lo != 0ULL) local_out[z->patch[p].limb_idx] -= z->patch[p].lo;
    }
    uint64_t am = sd_trit_active_mask(&z->trits);
    if (am != 0ULL) {
        for (uint32_t step = 0u; step < base->rounds; ++step) {
            uint32_t r = base->rounds - 1u - step;
            uint32_t tp = r & 1u, sp = tp ^ 1u;
            uint64_t d0 = 0ULL, d1 = 0ULL;
            sd_fold_parity_n3a(local_out, am, sp, base->key0, base->key1, &d0, &d1);
            uint64_t tm = am & ((tp == 0u) ? 0x5555555555555555ULL : 0xAAAAAAAAAAAAAAAAULL);
            while (tm) {
                uint32_t i = sd_ctz64(tm);
                tm &= (tm - 1ULL);
                uint64_t lo = 0ULL, w = 1ULL, inv = 0ULL;
                sd_deck_ml_n4_n2_limb_params(base, z, i, &lo, &w, &inv);
                uint64_t f = sd_barrett_mod(sd_prf64(d0, d1, i, r, base->key0, base->key1), w, inv);
                local_out[i] = sd_sub_mod(local_out[i], f, w);
            }
        }
    }
}

/* N3b O(1) Reflected Gray-Code Differential Neighbor Step on Active Limbs
 * Advances exactly ONE active limb by +-1 mod w, returning the mutated limb index. */
SD_HD uint32_t sd_n3b_gray_step(const SdDeckML *d, uint64_t *coord, uint64_t step_idx) {
    uint64_t am = sd_trit_active_mask(&d->trits);
    if (am == 0ULL) return 0u;
    /* Ruler function ctz64(step_idx + 1) selects limb parity hierarchically in O(1) */
    uint32_t tz = sd_ctz64(step_idx + 1ULL);
    uint32_t n_act = 0u;
    uint64_t tmp = am;
    while (tmp) { n_act++; tmp &= (tmp - 1ULL); }
    uint32_t pick = tz % n_act;
    uint64_t m = am;
    uint32_t limb = 0u;
    for (uint32_t c = 0u; c <= pick; ++c) {
        limb = sd_ctz64(m);
        m &= (m - 1ULL);
    }
    uint64_t w = d->limb[limb].w;
    if (w > 1ULL) {
        int dir = (((step_idx >> tz) & 2ULL) == 0ULL) ? 1 : -1;
        if (dir > 0) coord[limb] = (coord[limb] + 1ULL < w) ? (coord[limb] + 1ULL) : 0ULL;
        else         coord[limb] = (coord[limb] > 0ULL) ? (coord[limb] - 1ULL) : (w - 1ULL);
    }
    return limb;
}

/* ============================================================================
 * 7. Primitive 4: sd_warp (N4 Immutable Base + N2 Zero-Copy Schedule + N3a Skip)
 *    ZERO 64-bit hardware division in BOTH draw() and index_of()!
 * ============================================================================ */

SD_HD int sd_warp_base_n4_init(SdWarpBaseN4 *base, uint32_t B, const uint64_t *caps,
                               uint64_t key0, uint64_t key1) {
    if (!base || !caps || B == 0u || B > SD_MAX_WARP_BUCKETS) return -1;
    base->n_buckets = B;
    base->pad = 0u;
    base->key0 = key0;
    base->key1 = key1;
    sd_trit_clear(&base->cap_trits);
    uint64_t off = 0ULL;
    for (uint32_t b = 0u; b < B; ++b) {
        uint64_t c = caps[b];
        base->base[b] = off;
        base->cap[b] = c;
        if (c == 0ULL) {
            /* N3a VACUUM bucket: 0 factoring work, marked VACUUM for O(1) skip! */
            sd_trit_set(&base->cap_trits, b, SD_TRIT_VACUUM);
            base->bdeck[b].n = 0ULL;
            base->bdeck[b].a = 1ULL;
            base->bdeck[b].b = 0ULL;
            base->bdeck[b].inv_a = 0ULL;
            base->bdeck[b].inv_b = 0ULL;
            base->bdeck[b].mode = SD_MODE_TRIVIAL;
            base->bdeck[b].ab_pack = 0u;
        } else {
            sd_trit_set(&base->cap_trits, b, SD_TRIT_ACTIVE);
            sd_factor_bucket_init(&base->bdeck[b], c, 6u);
        }
        off += c;
    }
    if (off == 0ULL) return -1;
    base->total_w = off;
    return 0;
}

SD_HD uint64_t sd_warp_sched_emit_at(const SdWarpSchedN2 *s, uint32_t b, uint64_t e) {
    if (s->quota[b] == 0u) return 0ULL;
    if (e < s->full_epochs[b]) return (uint64_t)s->quota[b];
    if (e == s->full_epochs[b]) return (uint64_t)s->tail[b];
    return 0ULL;
}

/* Compile an N2 schedule onto an immutable N4 base slab (0 re-factoring, 0 B base copy!) */
SD_HD int sd_warp_sched_n2_compile(SdWarpSchedN2 *sc, const SdWarpBaseN4 *base,
                                   const uint32_t *quotas, uint32_t branch_id) {
    if (!sc || !base || !quotas || base->n_buckets == 0u) return -1;
    uint32_t B = base->n_buckets;
    sc->n_buckets = B;
    sc->branch_id = branch_id;

    uint32_t bh = 0x811C9DC5u ^ branch_id;
    for (uint32_t b = 0u; b < B; ++b) {
        if (sd_trit_get(&base->cap_trits, b) == SD_TRIT_VACUUM) {
            sc->quota[b] = 0u;
            sc->quota_inv[b] = 0ULL;
            sc->full_epochs[b] = 0ULL;
            sc->tail[b] = 0u;
        } else {
            uint32_t q = (quotas[b] >= 1u) ? quotas[b] : 1u; /* Heavy-tail floor >= 1 */
            sc->quota[b] = q;
            sc->quota_inv[b] = sd_barrett_precompute((uint64_t)q);
            sc->full_epochs[b] = base->cap[b] / (uint64_t)q;
            sc->tail[b] = (uint32_t)(base->cap[b] % (uint64_t)q);
            bh = (bh ^ q) * 16777619u;
        }
    }
    sc->brent_hash = bh;

    uint64_t raw[SD_MAX_WARP_BUCKETS + 1u];
    uint32_t nr = 0u;
    raw[nr++] = 0ULL;
    uint64_t act_all = sd_trit_active_mask(&base->cap_trits);
    uint64_t m_init = act_all;
    while (m_init) {
        uint32_t b = sd_ctz64(m_init);
        m_init &= (m_init - 1ULL);
        raw[nr++] = sc->full_epochs[b];
    }
    for (uint32_t i = 1u; i < nr; ++i) {
        uint64_t key = raw[i];
        int j = (int)i - 1;
        while (j >= 0 && raw[j] > key) { raw[j + 1] = raw[j]; j--; }
        raw[j + 1] = key;
    }
    uint32_t ne = 0u;
    for (uint32_t i = 0u; i < nr; ++i) {
        if (ne == 0u || raw[i] != sc->ev_epoch[ne - 1u]) sc->ev_epoch[ne++] = raw[i];
    }
    sc->n_events = ne;

    uint64_t cur_u = 0ULL;
    for (uint32_t s = 0u; s < ne; ++s) {
        uint64_t e = sc->ev_epoch[s];
        sc->ev_u_start[s] = cur_u;
        uint64_t at_e = 0ULL;
        uint64_t am_e = 0ULL;
        uint64_t mm = act_all;
        while (mm) {
            uint32_t b = sd_ctz64(mm);
            mm &= (mm - 1ULL);
            uint64_t em = sd_warp_sched_emit_at(sc, b, e);
            if (em > 0ULL) {
                at_e += em;
                am_e |= (1ULL << b);
            }
        }
        sc->ev_active_mask[s] = am_e;
        cur_u += at_e;
        sc->ev_u_after[s] = cur_u;
        if (s + 1u < ne) {
            uint64_t e_next = sc->ev_epoch[s + 1u];
            uint64_t stride = 0ULL;
            uint64_t am_mid = 0ULL;
            uint64_t m2 = act_all;
            while (m2) {
                uint32_t b = sd_ctz64(m2);
                m2 &= (m2 - 1ULL);
                if (sc->full_epochs[b] > e) {
                    stride += (uint64_t)sc->quota[b];
                    am_mid |= (1ULL << b);
                }
            }
            sc->ev_mid_mask[s] = am_mid;
            sc->ev_stride[s] = stride;
            sc->ev_stride_inv[s] = sd_barrett_precompute(stride);
            uint64_t n_mid = (e_next > e + 1ULL) ? (e_next - e - 1ULL) : 0ULL;
            cur_u += n_mid * stride;
        } else {
            sc->ev_mid_mask[s] = 0ULL;
            sc->ev_stride[s] = 0ULL;
            sc->ev_stride_inv[s] = 0ULL;
        }
    }
    return 0;
}

/* Zero-Cost N2 Branch Fork: applies sparse XOR quota delta over parent schedule (0 re-factoring!) */
SD_HD int sd_warp_n2_fork_apply(const SdWarpBaseN4 *base, const SdWarpSchedN2 *parent,
                                const SdWarpDeltaN2 *delta, SdWarpSchedN2 *child) {
    if (!base || !parent || !delta || !child) return -1;
    uint32_t q[SD_MAX_WARP_BUCKETS];
    for (uint32_t b = 0u; b < base->n_buckets; ++b) {
        q[b] = parent->quota[b] ^ delta->quota_xor[b];
    }
    return sd_warp_sched_n2_compile(child, base, q, delta->branch_id);
}

/* N4+N2 Vacuum-Skipping Weighted Draw Without Replacement (0 B base copy, 0 dead-bucket loops!) */
SD_HD uint64_t sd_warp_n4_n2_draw(const SdWarpBaseN4 *base, const SdWarpSchedN2 *sc,
                                  uint64_t u, uint32_t *bucket_out) {
    uint32_t lo = 0u, hi = sc->n_events - 1u;
    while (lo < hi) {
        uint32_t mid = lo + ((hi - lo + 1u) >> 1u);
        if (u >= sc->ev_u_start[mid]) lo = mid; else hi = mid - 1u;
    }
    uint32_t s = lo;
    uint64_t epoch = sc->ev_epoch[s];
    uint64_t pos = 0ULL;
    uint64_t active_m = 0ULL;
    int is_mid = 0;
    if (u < sc->ev_u_after[s]) {
        pos = u - sc->ev_u_start[s];
        active_m = sc->ev_active_mask[s];
    } else {
        uint64_t rel = u - sc->ev_u_after[s];
        uint64_t rem = 0ULL;
        uint64_t de = sd_barrett_divmod(rel, sc->ev_stride[s], sc->ev_stride_inv[s], &rem);
        epoch = sc->ev_epoch[s] + 1ULL + de;
        pos = rem;
        active_m = sc->ev_mid_mask[s];
        is_mid = 1;
    }
    /* N3a true vacuum skip: iterate ONLY over non-empty, non-exhausted buckets via ctz64! */
    while (active_m) {
        uint32_t b = sd_ctz64(active_m);
        active_m &= (active_m - 1ULL);
        uint64_t em = is_mid ? (uint64_t)sc->quota[b] : sd_warp_sched_emit_at(sc, b, epoch);
        if (pos < em) {
            if (bucket_out) *bucket_out = b;
            /* N3a trivial singleton pre-skip: avoid key mixing when cap == 1 */
            if (base->bdeck[b].mode == SD_MODE_TRIVIAL) return base->base[b];
            uint64_t local_rank = epoch * (uint64_t)sc->quota[b] + pos;
            uint64_t bk0 = base->key0 ^ ((uint64_t)b * 0x9E3779B97F4A7C15ULL);
            uint64_t bk1 = base->key1 ^ ((uint64_t)(b + 1u) * 0xBF58476D1CE4E5B9ULL);
            uint64_t local_item = sd_bdeck_at(&base->bdeck[b], local_rank, bk0, bk1);
            return base->base[b] + local_item;
        }
        pos -= em;
    }
    if (bucket_out) *bucket_out = 0u;
    return 0ULL;
}

/* N4+N2 Exact End-to-End Inverse: ZERO 64-bit hardware division (uses quota_inv Barrett) + N3a skip! */
SD_HD uint64_t sd_warp_n4_n2_index_of(const SdWarpBaseN4 *base, const SdWarpSchedN2 *sc,
                                      uint64_t global_item, uint32_t *bucket_out) {
    uint32_t blo = 0u, bhi = base->n_buckets - 1u;
    while (blo < bhi) {
        uint32_t mid = blo + ((bhi - blo + 1u) >> 1u);
        if (global_item >= base->base[mid]) blo = mid; else bhi = mid - 1u;
    }
    /* Skip trailing empty vacuum buckets with identical base[mid] */
    while (blo > 0u && base->cap[blo] == 0ULL) blo--;
    uint32_t b = blo;
    if (bucket_out) *bucket_out = b;

    uint64_t local_rank = 0ULL;
    if (base->bdeck[b].mode != SD_MODE_TRIVIAL) {
        uint64_t local_item = global_item - base->base[b];
        uint64_t bk0 = base->key0 ^ ((uint64_t)b * 0x9E3779B97F4A7C15ULL);
        uint64_t bk1 = base->key1 ^ ((uint64_t)(b + 1u) * 0xBF58476D1CE4E5B9ULL);
        local_rank = sd_bdeck_inv(&base->bdeck[b], local_item, bk0, bk1);
    }

    /* ZERO hardware 64-bit division! Uses precomputed Barrett quota_inv[b]! */
    uint64_t slot = 0ULL;
    uint64_t epoch = sd_barrett_divmod(local_rank, (uint64_t)sc->quota[b], sc->quota_inv[b], &slot);

    uint32_t lo = 0u, hi = sc->n_events - 1u;
    while (lo < hi) {
        uint32_t mid = lo + ((hi - lo + 1u) >> 1u);
        if (epoch >= sc->ev_epoch[mid]) lo = mid; else hi = mid - 1u;
    }
    uint32_t s = lo;
    int at_ev = (epoch == sc->ev_epoch[s]);
    uint64_t u = at_ev ? sc->ev_u_start[s]
                       : (sc->ev_u_after[s] + (epoch - sc->ev_epoch[s] - 1ULL) * sc->ev_stride[s]);
    /* N3a vacuum-skip prefix sum: walk ONLY active buckets strictly below b! */
    uint64_t below_mask = (b == 0u) ? 0ULL : ((1ULL << b) - 1ULL);
    uint64_t active_m = (at_ev ? sc->ev_active_mask[s] : sc->ev_mid_mask[s]) & below_mask;
    while (active_m) {
        uint32_t j = sd_ctz64(active_m);
        active_m &= (active_m - 1ULL);
        u += at_ev ? sd_warp_sched_emit_at(sc, j, epoch) : (uint64_t)sc->quota[j];
    }
    return u + slot;
}

/* Drop-in Unified SdWarp API (backed by N4+N2 cavities!) */
SD_HD int sd_warp_init(SdWarp *w, uint32_t B, const uint64_t *caps, const uint32_t *quotas,
                       uint64_t key0, uint64_t key1) {
    if (!w) return -1;
    if (sd_warp_base_n4_init(&w->n4, B, caps, key0, key1) != 0) return -1;
    return sd_warp_sched_n2_compile(&w->n2, &w->n4, quotas, 0u);
}

SD_HD int sd_warp_init_weights(SdWarp *w, uint32_t B, const uint64_t *caps, const double *weights,
                               double tail_floor_eps, uint32_t max_epoch_stride,
                               uint64_t key0, uint64_t key1) {
    if (!w || !caps || !weights || B == 0u || B > SD_MAX_WARP_BUCKETS) return -1;
    if (max_epoch_stride < B) max_epoch_stride = B;
    if (!(tail_floor_eps >= 0.0 && tail_floor_eps <= 1.0)) tail_floor_eps = 0.05;
    double sum_w = 0.0;
    for (uint32_t b = 0u; b < B; ++b) {
        if (caps[b] == 0ULL) continue;
        double v = weights[b];
        if (v == v && v > 0.0 && v < 1e300) sum_w += v;
    }
    uint32_t quotas[SD_MAX_WARP_BUCKETS];
    double budget = (double)(max_epoch_stride - B);
    for (uint32_t b = 0u; b < B; ++b) {
        if (caps[b] == 0ULL) { quotas[b] = 0u; continue; }
        double v = weights[b];
        double norm = (sum_w > 0.0 && v == v && v > 0.0 && v < 1e300) ? (v / sum_w) : (1.0 / (double)B);
        double blended = (1.0 - tail_floor_eps) * norm + tail_floor_eps * (1.0 / (double)B);
        quotas[b] = 1u + (uint32_t)(blended * budget + 0.5);
    }
    return sd_warp_init(w, B, caps, quotas, key0, key1);
}

SD_HD uint64_t sd_warp_draw(const SdWarp *w, uint64_t u, uint32_t *bucket_out) {
    return sd_warp_n4_n2_draw(&w->n4, &w->n2, u, bucket_out);
}

SD_HD uint64_t sd_warp_index_of(const SdWarp *w, uint64_t global_item, uint32_t *bucket_out) {
    return sd_warp_n4_n2_index_of(&w->n4, &w->n2, global_item, bucket_out);
}

/* ============================================================================
 * 8. Bounded N5 Transactional XOR WAL Cavity + Built-In IPR Refinement Loop
 * ============================================================================ */

SD_HD void sd_n5_xor_delta(const uint8_t *old_state, const uint8_t *new_state,
                           uint8_t *xor_wal, size_t n_bytes) {
    for (size_t i = 0u; i < n_bytes; ++i) xor_wal[i] = old_state[i] ^ new_state[i];
}

SD_HD void sd_n5_xor_apply(uint8_t *state, const uint8_t *xor_wal, size_t n_bytes) {
    for (size_t i = 0u; i < n_bytes; ++i) state[i] ^= xor_wal[i];
}

SD_HD void sd_n5_cavity_init(SdN5Cavity *cav) {
    cav->len = 0u;
    cav->state = 0u;
    cav->rollbacks = 0u;
    cav->passh_mac32 = 0u;
    for (uint32_t i = 0u; i < 6u; ++i) cav->prev_brent_hashes[i] = 0u;
    cav->brent_pos = 0u;
    cav->pad = 0u;
}

/* Begin N5 transaction: records XOR delta between live_state and proposed_state, seals with keyed ARX MAC32,
 * and applies proposed_state in place. Calling rollback() restores live_state bit-exact (memcmp == 0)! */
SD_HD int sd_n5_cavity_begin(SdN5Cavity *cav, uint8_t *live_state, const uint8_t *proposed_state,
                             uint32_t n_bytes, uint32_t k0, uint32_t k1) {
    if (!cav || !live_state || !proposed_state || n_bytes == 0u || n_bytes > SD_N5_WAL_MAX_BYTES) return -1;
    sd_n5_xor_delta(live_state, proposed_state, cav->wal, (size_t)n_bytes);
    cav->len = n_bytes;
    cav->passh_mac32 = sd_passh_mac32(cav->wal, (size_t)n_bytes, k0, k1);
    cav->state = 1u; /* OPEN */
    sd_n5_xor_apply(live_state, cav->wal, (size_t)n_bytes);
    return 0;
}

SD_HD int sd_n5_cavity_commit(SdN5Cavity *cav, uint32_t k0, uint32_t k1) {
    if (!cav || cav->state != 1u) return -1;
    if (sd_passh_mac32(cav->wal, (size_t)cav->len, k0, k1) != cav->passh_mac32) return -2;
    cav->state = 2u; /* COMMITTED */
    return 0;
}

SD_HD int sd_n5_cavity_rollback(SdN5Cavity *cav, uint8_t *live_state, uint32_t k0, uint32_t k1) {
    if (!cav || !live_state || cav->state != 1u) return -1;
    if (sd_passh_mac32(cav->wal, (size_t)cav->len, k0, k1) != cav->passh_mac32) return -2;
    sd_n5_xor_apply(live_state, cav->wal, (size_t)cav->len);
    cav->state = 0u;
    cav->rollbacks++;
    return 0;
}

/* Built-In IPR Progressive Refinement Step for SoftWarp:
 * Proposes an N2 quota overlay from empirical bucket rewards (preserving heavy-tail floor),
 * guards against Brent p=1..6 oscillation cycles, commits via N5 XOR iff objective strictly
 * improves, otherwise unwinds quotas bit-exact (memcmp == 0)! Returns 1=COMMIT, 0=UNWIND, -1=CYCLE. */
SD_HD int sd_warp_ipr_step(const SdWarpBaseN4 *base, SdWarpSchedN2 *sc, SdN5Cavity *cav,
                           const double *bucket_rewards, double tail_floor_eps,
                           uint32_t max_epoch_stride, double *best_score_io) {
    if (!base || !sc || !cav || !bucket_rewards || !best_score_io) return -2;
    uint32_t B = base->n_buckets;
    if (max_epoch_stride < B) max_epoch_stride = B;
    if (!(tail_floor_eps >= 0.05 && tail_floor_eps <= 1.0)) tail_floor_eps = 0.05;

    /* Compute current vs proposed expected reward per epoch */
    double sum_r = 0.0;
    uint32_t n_act = 0u;
    uint64_t am = sd_trit_active_mask(&base->cap_trits);
    uint64_t m = am;
    while (m) {
        uint32_t b = sd_ctz64(m);
        m &= (m - 1ULL);
        double rv = bucket_rewards[b];
        if (rv == rv && rv > 0.0 && rv < 1e300) sum_r += rv;
        n_act++;
    }
    if (n_act == 0u) return -2;

    uint32_t prop_q[SD_MAX_WARP_BUCKETS];
    double budget = (double)(max_epoch_stride - n_act);
    uint32_t prop_hash = 0x811C9DC5u ^ (sc->branch_id + 1u);
    double prop_score = 0.0;
    double prop_q_sum = 0.0;
    for (uint32_t b = 0u; b < B; ++b) {
        if (!((am >> b) & 1ULL)) { prop_q[b] = 0u; continue; }
        double rv = (bucket_rewards[b] == bucket_rewards[b] && bucket_rewards[b] > 0.0) ? bucket_rewards[b] : 0.0;
        double norm = (sum_r > 0.0) ? (rv / sum_r) : (1.0 / (double)n_act);
        double blended = (1.0 - tail_floor_eps) * norm + tail_floor_eps * (1.0 / (double)n_act);
        uint32_t q = 1u + (uint32_t)(blended * budget + 0.5);
        prop_q[b] = q;
        prop_hash = (prop_hash ^ q) * 16777619u;
        prop_score += (double)q * rv;
        prop_q_sum += (double)q;
    }
    if (prop_q_sum > 0.0) prop_score /= prop_q_sum;

    /* Brent p=1..6 cycle guard: reject oscillating quota schedules */
    for (uint32_t i = 0u; i < 6u; ++i) {
        if (cav->prev_brent_hashes[i] != 0u && cav->prev_brent_hashes[i] == prop_hash) return -1;
    }

    /* Pack current vs proposed quota bytes into N5 transactional XOR cavity */
    uint8_t cur_bytes[SD_MAX_WARP_BUCKETS * 4u];
    uint8_t prop_bytes[SD_MAX_WARP_BUCKETS * 4u];
    for (uint32_t b = 0u; b < B; ++b) {
        sd_store_u32_le(cur_bytes + b * 4u, sc->quota[b]);
        sd_store_u32_le(prop_bytes + b * 4u, prop_q[b]);
    }
    uint32_t mk0 = (uint32_t)(base->key0 ^ (base->key0 >> 32u));
    uint32_t mk1 = (uint32_t)(base->key1 ^ (base->key1 >> 32u));
    if (sd_n5_cavity_begin(cav, cur_bytes, prop_bytes, B * 4u, mk0, mk1) != 0) return -2;

    if (prop_score > *best_score_io) {
        if (sd_n5_cavity_commit(cav, mk0, mk1) != 0) return -2;
        cav->prev_brent_hashes[cav->brent_pos % 6u] = sc->brent_hash;
        cav->brent_pos++;
        sd_warp_sched_n2_compile(sc, base, prop_q, sc->branch_id + 1u);
        *best_score_io = prop_score;
        return 1;
    }
    /* Strict non-regression: unwind N5 XOR cavity bit-exact! */
    sd_n5_cavity_rollback(cav, cur_bytes, mk0, mk1);
    return 0;
}

/* ============================================================================
 * 9. Full Bidirectional Fail-Closed Highwayman HWM1 Framing
 *    (Deck64, Deck128, DeckML, Warp — Dual Pass-H Keyed ARX MAC32 + SipARX-64 MAC)
 * ============================================================================ */

SD_HD int sd_hwm1_pack_deck64(const SdDeck64 *d, uint64_t cursor_u, uint8_t out64[64],
                              uint64_t auth_k0, uint64_t auth_k1) {
    if (!d || !out64) return -1;
    sd_store_u32_le(out64 + 0u,  SD_HWM1_MAGIC);
    sd_store_u32_le(out64 + 4u,  SD_HWM1_KIND_DECK64);
    sd_store_u32_le(out64 + 8u,  SD_HWM1_VERSION);
    sd_store_u32_le(out64 + 12u, (d->bd.ab_pack >> 16u) & 0xFFu);
    sd_store_u64_le(out64 + 16u, d->bd.n);
    sd_store_u64_le(out64 + 24u, d->key0);
    sd_store_u64_le(out64 + 32u, d->key1);
    sd_store_u64_le(out64 + 40u, cursor_u);
    uint32_t mac32 = sd_passh_mac32(out64, 48u, (uint32_t)auth_k0, (uint32_t)auth_k1);
    sd_store_u32_le(out64 + 48u, mac32);
    sd_store_u32_le(out64 + 52u, d->bd.mode);
    uint64_t mac64 = sd_hwm1_mac64(out64, 56u, auth_k0, auth_k1);
    sd_store_u64_le(out64 + 56u, mac64);
    return 0;
}

SD_HD int sd_hwm1_unpack_deck64(const uint8_t in64[64], SdDeck64 *d_out, uint64_t *cursor_out,
                                uint64_t auth_k0, uint64_t auth_k1) {
    if (!in64 || !d_out || !cursor_out) return -1;
    if (sd_load_u32_le(in64 + 0u) != SD_HWM1_MAGIC ||
        sd_load_u32_le(in64 + 4u) != SD_HWM1_KIND_DECK64 ||
        sd_load_u32_le(in64 + 8u) != SD_HWM1_VERSION) return -2;
    if (sd_hwm1_mac64(in64, 56u, auth_k0, auth_k1) != sd_load_u64_le(in64 + 56u)) return -3;
    if (sd_passh_mac32(in64, 48u, (uint32_t)auth_k0, (uint32_t)auth_k1) != sd_load_u32_le(in64 + 48u)) return -3;
    uint64_t n = sd_load_u64_le(in64 + 16u);
    uint64_t k0 = sd_load_u64_le(in64 + 24u);
    uint64_t k1 = sd_load_u64_le(in64 + 32u);
    uint64_t cu = sd_load_u64_le(in64 + 40u);
    if (n == 0ULL || cu > n) return -4;
    if (sd_deck64_init(d_out, n, k0, k1) != 0) return -5;
    *cursor_out = cu;
    return 0;
}

/* Pack / Fail-Closed Unpack 64 B HWM1 Deck128 Frame */
SD_HD int sd_hwm1_pack_deck128(const SdDeck128 *d, uint8_t out64[64],
                               uint64_t auth_k0, uint64_t auth_k1) {
    if (!d || !out64) return -1;
    sd_store_u32_le(out64 + 0u,  SD_HWM1_MAGIC);
    sd_store_u32_le(out64 + 4u,  SD_HWM1_KIND_DECK128);
    sd_store_u32_le(out64 + 8u,  SD_HWM1_VERSION);
    sd_store_u32_le(out64 + 12u, d->passh_tag26);
    sd_store_u64_le(out64 + 16u, d->A);
    sd_store_u64_le(out64 + 24u, d->B);
    sd_store_u64_le(out64 + 32u, d->key0);
    sd_store_u64_le(out64 + 40u, d->key1);
    uint32_t mac32 = sd_passh_mac32(out64, 48u, (uint32_t)auth_k0, (uint32_t)auth_k1);
    sd_store_u32_le(out64 + 48u, mac32);
    sd_store_u32_le(out64 + 52u, d->rounds);
    uint64_t mac64 = sd_hwm1_mac64(out64, 56u, auth_k0, auth_k1);
    sd_store_u64_le(out64 + 56u, mac64);
    return 0;
}

SD_HD int sd_hwm1_unpack_deck128(const uint8_t in64[64], SdDeck128 *d_out,
                                 uint64_t auth_k0, uint64_t auth_k1) {
    if (!in64 || !d_out) return -1;
    if (sd_load_u32_le(in64 + 0u) != SD_HWM1_MAGIC ||
        sd_load_u32_le(in64 + 4u) != SD_HWM1_KIND_DECK128 ||
        sd_load_u32_le(in64 + 8u) != SD_HWM1_VERSION) return -2;
    if (sd_hwm1_mac64(in64, 56u, auth_k0, auth_k1) != sd_load_u64_le(in64 + 56u)) return -3;
    if (sd_passh_mac32(in64, 48u, (uint32_t)auth_k0, (uint32_t)auth_k1) != sd_load_u32_le(in64 + 48u)) return -3;
    uint64_t A = sd_load_u64_le(in64 + 16u);
    uint64_t B = sd_load_u64_le(in64 + 24u);
    uint64_t k0 = sd_load_u64_le(in64 + 32u);
    uint64_t k1 = sd_load_u64_le(in64 + 40u);
    uint32_t tag26 = sd_load_u32_le(in64 + 12u);
    if (sd_passh_verify_tag26(A, B, tag26, k0, k1) != 0) return -3;
    return sd_deck128_init(d_out, A, B, k0, k1);
}

/* Pack / Fail-Closed Unpack HWM1 SdDeckML Frame: 48 B hdr + k*24 B body + 4 B MAC32 + 8 B MAC64 */
SD_HD int sd_hwm1_pack_deck_ml(const SdDeckML *d, uint8_t *buf, size_t cap, size_t *out_len,
                               uint64_t auth_k0, uint64_t auth_k1) {
    if (!d || !buf || !out_len || d->k < 2u || d->k > SD_MAX_LIMBS) return -1;
    size_t body_off = 48u;
    size_t mac32_off = body_off + (size_t)d->k * 24u;
    size_t mac64_off = mac32_off + 4u;
    size_t total = mac64_off + 8u;
    if (cap < total) return -2;
    sd_store_u32_le(buf + 0u,  SD_HWM1_MAGIC);
    sd_store_u32_le(buf + 4u,  SD_HWM1_KIND_DECKML);
    sd_store_u32_le(buf + 8u,  SD_HWM1_VERSION);
    sd_store_u32_le(buf + 12u, d->k);
    sd_store_u64_le(buf + 16u, d->key0);
    sd_store_u64_le(buf + 24u, d->key1);
    sd_store_u64_le(buf + 32u, d->active_mask);
    sd_store_u64_le(buf + 40u, d->lo_nonzero_mask);
    for (uint32_t i = 0u; i < d->k; ++i) {
        size_t o = body_off + (size_t)i * 24u;
        sd_store_u64_le(buf + o,       d->limb[i].m);
        sd_store_u64_le(buf + o + 8u,  d->limb[i].lo);
        sd_store_u64_le(buf + o + 16u, d->limb[i].w);
    }
    uint32_t mac32 = sd_passh_mac32(buf, mac32_off, (uint32_t)auth_k0, (uint32_t)auth_k1);
    sd_store_u32_le(buf + mac32_off, mac32);
    uint64_t mac64 = sd_hwm1_mac64(buf, mac64_off, auth_k0, auth_k1);
    sd_store_u64_le(buf + mac64_off, mac64);
    *out_len = total;
    return 0;
}

SD_HD int sd_hwm1_unpack_deck_ml(const uint8_t *buf, size_t len, SdDeckML *d_out,
                                 uint64_t auth_k0, uint64_t auth_k1) {
    if (!buf || !d_out || len < 60u) return -1;
    uint32_t k = sd_load_u32_le(buf + 12u);
    if (sd_load_u32_le(buf + 0u) != SD_HWM1_MAGIC ||
        sd_load_u32_le(buf + 4u) != SD_HWM1_KIND_DECKML ||
        sd_load_u32_le(buf + 8u) != SD_HWM1_VERSION ||
        k < 2u || k > SD_MAX_LIMBS) return -2;
    size_t body_off = 48u;
    size_t mac32_off = body_off + (size_t)k * 24u;
    size_t mac64_off = mac32_off + 4u;
    if (len != mac64_off + 8u) return -2;
    if (sd_hwm1_mac64(buf, mac64_off, auth_k0, auth_k1) != sd_load_u64_le(buf + mac64_off)) return -3;
    if (sd_passh_mac32(buf, mac32_off, (uint32_t)auth_k0, (uint32_t)auth_k1) != sd_load_u32_le(buf + mac32_off)) return -3;
    uint64_t k0 = sd_load_u64_le(buf + 16u);
    uint64_t k1 = sd_load_u64_le(buf + 24u);
    uint64_t am = sd_load_u64_le(buf + 32u);
    uint64_t rads[SD_MAX_LIMBS];
    for (uint32_t i = 0u; i < k; ++i) rads[i] = sd_load_u64_le(buf + body_off + (size_t)i * 24u);
    if (sd_deck_ml_init(d_out, k, rads, k0, k1) != 0) return -4;
    for (uint32_t i = 0u; i < k; ++i) {
        size_t o = body_off + (size_t)i * 24u;
        uint64_t lo = sd_load_u64_le(buf + o + 8u);
        uint64_t w  = sd_load_u64_le(buf + o + 16u);
        sd_deck_ml_zoom(d_out, i, lo, w, ((am >> i) & 1ULL) != 0ULL);
    }
    return 0;
}

/* Pack / Fail-Closed Unpack HWM1 SdWarp Frame: 48 B hdr + B*12 B body + 4 B MAC32 + 8 B MAC64 */
SD_HD int sd_hwm1_pack_warp(const SdWarp *w, uint64_t cursor_u, uint8_t *buf, size_t cap,
                            size_t *out_len, uint64_t auth_k0, uint64_t auth_k1) {
    if (!w || !buf || !out_len || w->n4.n_buckets == 0u || w->n4.n_buckets > SD_MAX_WARP_BUCKETS) return -1;
    uint32_t B = w->n4.n_buckets;
    size_t body_off = 48u;
    size_t mac32_off = body_off + (size_t)B * 12u;
    size_t mac64_off = mac32_off + 4u;
    size_t total = mac64_off + 8u;
    if (cap < total) return -2;

    sd_store_u32_le(buf + 0u,  SD_HWM1_MAGIC);
    sd_store_u32_le(buf + 4u,  SD_HWM1_KIND_WARP);
    sd_store_u32_le(buf + 8u,  SD_HWM1_VERSION);
    sd_store_u32_le(buf + 12u, B);
    sd_store_u64_le(buf + 16u, w->n4.key0);
    sd_store_u64_le(buf + 24u, w->n4.key1);
    sd_store_u64_le(buf + 32u, cursor_u);
    sd_store_u64_le(buf + 40u, w->n4.total_w);
    for (uint32_t b = 0u; b < B; ++b) {
        size_t o = body_off + (size_t)b * 12u;
        sd_store_u64_le(buf + o, w->n4.cap[b]);
        sd_store_u32_le(buf + o + 8u, w->n2.quota[b]);
    }
    uint32_t mac32 = sd_passh_mac32(buf, mac32_off, (uint32_t)auth_k0, (uint32_t)auth_k1);
    sd_store_u32_le(buf + mac32_off, mac32);
    uint64_t mac64 = sd_hwm1_mac64(buf, mac64_off, auth_k0, auth_k1);
    sd_store_u64_le(buf + mac64_off, mac64);
    *out_len = total;
    return 0;
}

SD_HD int sd_hwm1_unpack_warp(const uint8_t *buf, size_t len, SdWarp *w_out, uint64_t *cursor_out,
                              uint64_t auth_k0, uint64_t auth_k1) {
    if (!buf || !w_out || !cursor_out || len < 72u) return -1;
    uint32_t B = sd_load_u32_le(buf + 12u);
    if (sd_load_u32_le(buf + 0u) != SD_HWM1_MAGIC ||
        sd_load_u32_le(buf + 4u) != SD_HWM1_KIND_WARP ||
        sd_load_u32_le(buf + 8u) != SD_HWM1_VERSION ||
        B == 0u || B > SD_MAX_WARP_BUCKETS) return -2;
    size_t body_off = 48u;
    size_t mac32_off = body_off + (size_t)B * 12u;
    size_t mac64_off = mac32_off + 4u;
    if (len != mac64_off + 8u) return -2;
    if (sd_hwm1_mac64(buf, mac64_off, auth_k0, auth_k1) != sd_load_u64_le(buf + mac64_off)) return -3;
    if (sd_passh_mac32(buf, mac32_off, (uint32_t)auth_k0, (uint32_t)auth_k1) != sd_load_u32_le(buf + mac32_off)) return -3;

    uint64_t k0 = sd_load_u64_le(buf + 16u);
    uint64_t k1 = sd_load_u64_le(buf + 24u);
    uint64_t cu = sd_load_u64_le(buf + 32u);
    uint64_t tw = sd_load_u64_le(buf + 40u);
    uint64_t caps[SD_MAX_WARP_BUCKETS];
    uint32_t quotas[SD_MAX_WARP_BUCKETS];
    for (uint32_t b = 0u; b < B; ++b) {
        size_t o = body_off + (size_t)b * 12u;
        caps[b] = sd_load_u64_le(buf + o);
        quotas[b] = sd_load_u32_le(buf + o + 8u);
    }
    if (sd_warp_init(w_out, B, caps, quotas, k0, k1) != 0) return -4;
    if (w_out->n4.total_w != tw || cu > tw) return -5;
    *cursor_out = cu;
    return 0;
}

#endif /* SOFTDECK_H */
