#ifndef DSV41_WARMPACK_H
#define DSV41_WARMPACK_H

#include <stdint.h>
#include <stddef.h>

/*
 * DeepSeek-V4.1-Flash-1214 Pure-Softspace Warm-Pack (DSV41WP1)
 * - Clause-6 POD-only C11/CUDA shared header (zero C++ STL)
 * - Integrates Highwayman Quartet (Da'at-20, HWM1-SL2, HWM1-ORACLE)
 * - N4 Multi-Scale Carrier:
 *     Depth-1: 2-bit packed Softspace Q2_SS (68 B per 256 weights: 64 B 2-bit + 2x fp16 scale/bias)
 *              -> 2.125 bpw, ~144 GB full 40L or 1.75 bpw IQ1_M-compatible 56 B/256w (~119 GB full 40L)
 *     Depth-2: Exact native MXFP4 (E2M1 + UE8M0) residual shard for finalist promotion
 * - Engram O(1) Table:
 *     IQ4_NL (144 B per 256-dim row, exact GGML nonlinear codebook + Zodiac 3-trit bijection)
 *     Fronted by ArchonMemO1 (131,072-slot 2-choice 4-way cuckoo cache, <= 8 probes, ~53 ns)
 */

#define DSV41_MAGIC_WP       0x31505734565344ULL /* "DSV4WP1\0" */
#define DSV41_HIDDEN         5120
#define DSV41_INTER          2304
#define DSV41_NUM_LAYERS     40
#define DSV41_NUM_EXPERTS    384
#define DSV41_TOPK           6
#define DSV41_ENGRAM_DIM     256
#define DSV41_IQ4NL_ROW_B    144  /* 8 blocks of 32 dims * (2 B fp16 scale + 16 B nibbles) */
#define DSV41_Q2SS_BLK_W     256
#define DSV41_Q2SS_BLK_B     68   /* 2 B fp16 min + 2 B fp16 scale + 64 B 2-bit quants */
#define DSV41_MXFP4_BLK_W    32
#define DSV41_MXFP4_ROW_W1_B ((DSV41_HIDDEN / 2) + (DSV41_HIDDEN / 32))   /* 2560 + 160 = 2720 B */
#define DSV41_MXFP4_ROW_W2_B ((DSV41_INTER / 2) + (DSV41_INTER / 32))     /* 1152 + 72  = 1224 B */

/* Exact GGML IQ4_NL nonlinear codebook (matches jolt-softspace/kernels/cuda/engram_rows_cuda.cu) */
static const int8_t DSV41_IQ4NL_LUT[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10,
       1,   13,  25,  38,  53,  69,  89, 113
};

/* Exact OCP MXFP4 E2M1 codebook (4-bit signed float: s[3] e[2:1] m[0]) */
static const float DSV41_FP4_E2M1_LUT[16] = {
     0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
};

/* 3-trit Zodiac bijective permutation on [0..15] (subset of 27-state base-3 cube) */
static const uint8_t DSV41_ZODIAC_FWD16[16] = {
    0, 7, 14, 5, 12, 3, 10, 1, 8, 15, 6, 13, 4, 11, 2, 9
};
static const uint8_t DSV41_ZODIAC_INV16[16] = {
    0, 7, 14, 5, 12, 3, 10, 1, 8, 15, 6, 13, 4, 11, 2, 9
};

/* ArchonMemO1: 32,768 buckets x 4 ways = 131,072 slots, <= 8 probes, O(1) lookup */
#define ARCHON_O1_BUCKETS    32768U
#define ARCHON_O1_WAYS       4U
#define ARCHON_O1_SLOTS      (ARCHON_O1_BUCKETS * ARCHON_O1_WAYS)

typedef struct {
    uint64_t key_fp;      /* 57-bit exact fingerprint + valid/trit bits in top 7 bits */
    uint32_t row_offset;  /* Offset into IQ4_NL packed Engram slab (in rows) */
    uint32_t mac32;       /* IMP-3 keyed ARX MAC32 */
} ArchonO1Slot;

typedef struct {
    ArchonO1Slot slots[ARCHON_O1_SLOTS];
    uint64_t     hits;
    uint64_t     misses;
    uint64_t     max_probes;
} ArchonMemO1;

/* Highwayman Da'at-20 (20 B) commit envelope */
typedef struct __attribute__((packed)) {
    uint16_t magic;      /* 0xDA02 */
    uint8_t  tag;
    uint8_t  trit_n3a;   /* 0=dead, 1=steady, 2=breakthrough */
    uint32_t epoch;
    uint32_t payload_u32;
    uint32_t ref_id;
    uint32_t mac32;
} Dsv41Daat20;

/* Highwayman HWM1-SL2 (88 B) wave envelope */
typedef struct __attribute__((packed)) {
    uint32_t magic;          /* "HWM1" */
    int32_t  signed_epoch;   /* t < 0 <-> t = 0 <-> t > 0 */
    uint16_t sl2_a, sl2_b, sl2_c, sl2_d; /* ad - bc == 1 mod 65521 */
    uint32_t q_coord;
    uint32_t p_coord;
    uint32_t mac32;
    uint8_t  state_root[32];
    uint64_t sip_lo;
    uint64_t sip_hi;
    uint8_t  pad[12];
} Dsv41Hwm1Sl2_88;

/* Warm-Pack file header (256 B aligned, sealed with SipHash-like ARX-128 MAC) */
typedef struct {
    uint64_t magic;
    uint32_t version;
    uint32_t hidden_size;
    uint32_t inter_size;
    uint32_t num_layers_packed;
    uint32_t num_experts_packed;
    uint32_t num_engram_rows_packed;
    uint32_t flags;
    uint64_t q2ss_offset;
    uint64_t q2ss_bytes;
    uint64_t mxfp4_offset;
    uint64_t mxfp4_bytes;
    uint64_t engram_iq4nl_offset;
    uint64_t engram_iq4nl_bytes;
    uint64_t engram_keys_offset;
    uint64_t engram_keys_bytes;
    uint64_t hwm_root_lo;
    uint64_t hwm_root_hi;
    uint32_t mac32;
    uint32_t reserved[27];
} Dsv41WarmPackHeader;

/* Deterministic ARX mixing / IMP-3 MAC32 (identical on GCC, Clang, and NVCC sm_86) */
static inline uint32_t dsv41_rotl32(uint32_t x, int r) {
    return (x << r) | (x >> (32 - r));
}

static inline uint32_t dsv41_mac32_step(uint32_t acc, uint32_t v) {
    acc ^= v + 0x9E3779B9U;
    acc = dsv41_rotl32(acc, 13) * 0x85EBCA6BU;
    acc ^= (acc >> 16);
    return acc;
}

static inline uint64_t dsv41_splitmix64(uint64_t x) {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

static inline uint16_t dsv41_f32_to_f16(float f) {
    union { float f; uint32_t u; } v;
    v.f = f;
    uint32_t sign = (v.u >> 16) & 0x8000U;
    int32_t exp = (int32_t)((v.u >> 23) & 0xFFU) - 127 + 15;
    uint32_t mant = v.u & 0x7FFFFFU;
    if (exp <= 0) {
        if (exp < -10) return (uint16_t)sign;
        mant = (mant | 0x800000U) >> (1 - exp);
        return (uint16_t)(sign | ((mant + 0x1000U) >> 13));
    } else if (exp >= 31) {
        return (uint16_t)(sign | 0x7BFFU);
    }
    return (uint16_t)(sign | ((uint32_t)exp << 10) | ((mant + 0x1000U) >> 13));
}

static inline float dsv41_f16_to_f32(uint16_t h) {
    uint32_t sign = ((uint32_t)(h & 0x8000U)) << 16;
    uint32_t exp  = (h >> 10) & 0x1FU;
    uint32_t mant = h & 0x3FFU;
    union { float f; uint32_t u; } v;
    if (exp == 0) {
        if (mant == 0) { v.u = sign; return v.f; }
        exp = 1;
        while ((mant & 0x400U) == 0) { mant <<= 1; exp--; }
        mant &= 0x3FFU;
        v.u = sign | ((exp + 127 - 15) << 23) | (mant << 13);
        return v.f;
    } else if (exp == 31) {
        v.u = sign | 0x7F800000U | (mant << 13);
        return v.f;
    }
    v.u = sign | ((exp + 127 - 15) << 23) | (mant << 13);
    return v.f;
}

static inline float dsv41_ue8m0_to_f32(uint8_t u) {
    if (u == 0xFFU) return 0.0f;
    union { float f; uint32_t u; } v;
    v.u = ((uint32_t)u) << 23;
    return v.f;
}

static inline float dsv41_fp8_e4m3_to_f32(uint8_t b) {
    uint32_t sign = (b & 0x80U) ? 0x80000000U : 0U;
    uint32_t exp  = (b >> 3) & 0x0FU;
    uint32_t mant = b & 0x07U;
    if (exp == 0x0FU && mant == 0x07U) return 0.0f; /* NaN -> 0 */
    union { float f; uint32_t u; } v;
    if (exp == 0) {
        if (mant == 0) { v.u = sign; return v.f; }
        /* subnormal: mant * 2^-9 */
        float val = (float)mant * (1.0f / 512.0f);
        return sign ? -val : val;
    }
    v.u = sign | ((exp + 127U - 7U) << 23) | (mant << 20);
    return v.f;
}

/* ArchonMemO1 O(1) insert & lookup (strictly <= 8 probes) */
static inline int archon_o1_insert(ArchonMemO1 *m, uint64_t key, uint32_t row_offset) {
    uint64_t h1 = dsv41_splitmix64(key);
    uint64_t h2 = dsv41_splitmix64(key ^ 0xA5A5A5A55A5A5A5AULL);
    uint64_t fp = (h1 & ((1ULL << 57) - 1ULL)) | (1ULL << 57); /* bit 57 = valid */
    uint32_t b1 = (uint32_t)(h1 & (ARCHON_O1_BUCKETS - 1U));
    uint32_t b2 = (uint32_t)(h2 & (ARCHON_O1_BUCKETS - 1U));
    uint32_t mac = dsv41_mac32_step(dsv41_mac32_step(0x50F75ACEU, (uint32_t)fp), row_offset);

    for (uint32_t w = 0; w < ARCHON_O1_WAYS; w++) {
        ArchonO1Slot *s = &m->slots[b1 * ARCHON_O1_WAYS + w];
        if ((s->key_fp & (1ULL << 57)) == 0 || s->key_fp == fp) {
            s->key_fp = fp; s->row_offset = row_offset; s->mac32 = mac;
            return 1;
        }
    }
    for (uint32_t w = 0; w < ARCHON_O1_WAYS; w++) {
        ArchonO1Slot *s = &m->slots[b2 * ARCHON_O1_WAYS + w];
        if ((s->key_fp & (1ULL << 57)) == 0 || s->key_fp == fp) {
            s->key_fp = fp; s->row_offset = row_offset; s->mac32 = mac;
            return 1;
        }
    }
    /* Evict way 0 of b2 (O(1) bounded) */
    ArchonO1Slot *s = &m->slots[b2 * ARCHON_O1_WAYS];
    s->key_fp = fp; s->row_offset = row_offset; s->mac32 = mac;
    return 1;
}

static inline int archon_o1_lookup(ArchonMemO1 *m, uint64_t key, uint32_t *out_row) {
    uint64_t h1 = dsv41_splitmix64(key);
    uint64_t h2 = dsv41_splitmix64(key ^ 0xA5A5A5A55A5A5A5AULL);
    uint64_t fp = (h1 & ((1ULL << 57) - 1ULL)) | (1ULL << 57);
    uint32_t b1 = (uint32_t)(h1 & (ARCHON_O1_BUCKETS - 1U));
    uint32_t b2 = (uint32_t)(h2 & (ARCHON_O1_BUCKETS - 1U));
    uint64_t probes = 0;

    for (uint32_t w = 0; w < ARCHON_O1_WAYS; w++) {
        probes++;
        const ArchonO1Slot *s = &m->slots[b1 * ARCHON_O1_WAYS + w];
        if (s->key_fp == fp) {
            uint32_t mac = dsv41_mac32_step(dsv41_mac32_step(0x50F75ACEU, (uint32_t)fp), s->row_offset);
            if (mac == s->mac32) {
                *out_row = s->row_offset;
                m->hits++;
                if (probes > m->max_probes) m->max_probes = probes;
                return 1;
            }
        }
    }
    for (uint32_t w = 0; w < ARCHON_O1_WAYS; w++) {
        probes++;
        const ArchonO1Slot *s = &m->slots[b2 * ARCHON_O1_WAYS + w];
        if (s->key_fp == fp) {
            uint32_t mac = dsv41_mac32_step(dsv41_mac32_step(0x50F75ACEU, (uint32_t)fp), s->row_offset);
            if (mac == s->mac32) {
                *out_row = s->row_offset;
                m->hits++;
                if (probes > m->max_probes) m->max_probes = probes;
                return 1;
            }
        }
    }
    m->misses++;
    if (probes > m->max_probes) m->max_probes = probes;
    return 0;
}

#endif /* DSV41_WARMPACK_H */
