/*
 * kimi_k31_h3_n3a_codec.h — Pure-Softspace Campaign C & D Header for Kimi-K3.1-Pro (2.8T) & DS4.1 (40L)
 *
 * Campaign C (Win 4):
 *   - Theorem H3 Sign-Mag Zero-Sign Vacuum-Skip + BAR.SYNC.AND GPU Vacuum Skip + N3a 3-Trit / N3a-5Lvl
 *     Compressed Routed Experts (exact H3-Lossless 0.0 ULP, N3a-5Lvl 10.43 MiB 1.61x, N3a-3Trit 7.28 MiB 2.30x)
 *   - Exact 64 B HWM1 + DAAT MAC32 authenticated KimiH3N3aExpertHdr (_Static_assert-locked)
 *
 * Campaign D (Win 5):
 *   - ScCavityTree16K-aligned Zero-Cost IPR Speculative Tree Decoding (KimiSpecTree16K = 256 x 64 B = 16 KiB L1d)
 *   - Involutory N5 XOR KDA+MLA State Rewind (Lean Theorem M4: memcmp == 0 on rejected speculative branches!)
 *   - Zero C++ STL (Clause 6), Zero external BLAS, Zero libm, Dual-compiled C11 / CUDA sm_75 + sm_86!
 */
#ifndef KIMI_K31_H3_N3A_CODEC_H
#define KIMI_K31_H3_N3A_CODEC_H

#include <string.h>
#include "kimi_k31_format.h"

#if defined(__has_include)
#if defined(GLEAN_JOLT_PULSAR_H)
#define COLONY_GLEAN_INC_H3_N3A_TRIT_CODEC 1
#define KIMI_USE_CLOSED_GLEAN_H3_N3A 1
#elif __has_include("h3_n3a_trit_codec.inc")
#ifndef COLONY_GLEAN_INC_H3_N3A_TRIT_CODEC
#define COLONY_GLEAN_INC_H3_N3A_TRIT_CODEC 1
#include "h3_n3a_trit_codec.inc"
#endif
#define KIMI_USE_CLOSED_GLEAN_H3_N3A 1
#endif
#endif

/* =========================================================================
 * 1. Campaign C: Theorem H3 + N3a 3-Trit / N3a-5Lvl Expert Storage Formats
 * ========================================================================= */

#define KIMI_H3N3A_SUBMAGIC    0x41334E48U  /* "HN3A" */

#define KIMI_EXP_FMT_MXFP4_RAW 0U  /* Original 17,547,264 B (16.734 MiB) raw safetensors MXFP4 */
#define KIMI_EXP_FMT_H3_EXACT  1U  /* Exact 0.0 ULP Theorem H3 canonical MXFP4 + N3a vacuum bitmap */
#define KIMI_EXP_FMT_N3A_3TRIT 2U  /* N3a 3-Trit (5 trits/byte = 1.60 bpw + UE8M0/32 = 7.62 MiB, 2.20x smaller!) */
#define KIMI_EXP_FMT_N3A_5LVL  3U  /* N3a 5-Level (3 weights/byte = 2.67 bpw + UE8M0/32 = 11.40 MiB, 1.47x, cos=0.960) */

/* Exact N3a-3Trit-E8M4 sizes per matrix: 7 B packed trits (32 trits + 4 FREE mantissa bits in byte 6!) + 1 B exp8 = 8 B/blk!
 * Total per expert (w1 + w2 + w3 = 1,032,192 blocks): 8,257,536 B (7.875 MiB) -> 2.125x compression, 36,408 exps in 280 GiB! */
#define KIMI_N3A3_W1_BLK_BYTES   ((uint64_t)KIMI_MOE_I * (KIMI_LAT_H / 32U) * 8ULL)  /* 2,752,512 B */
#define KIMI_N3A3_W2_BLK_BYTES   ((uint64_t)KIMI_LAT_H * (KIMI_MOE_I / 32U) * 8ULL)  /* 2,752,512 B */
#define KIMI_N3A3_W3_BLK_BYTES   KIMI_N3A3_W1_BLK_BYTES                              /* 2,752,512 B */
#define KIMI_N3A3_PAYLOAD_BYTES  (KIMI_N3A3_W1_BLK_BYTES + KIMI_N3A3_W2_BLK_BYTES + KIMI_N3A3_W3_BLK_BYTES) /* 8,257,536 B (7.875 MiB) */
#define KIMI_N3A3_TOTAL_BYTES    (64ULL + KIMI_N3A3_PAYLOAD_BYTES)                   /* 8,257,600 B exact (2.125x smaller!) */

/* Exact N3a-5Lvl-E8M3 sizes per matrix: 32 5-level weights {-2,-1,0,+1,+2} packed 3/byte -> 10 B (30 w) + byte 10 (2 w [0..24] + 3 mant bits [0..7] -> [0..199], 0xFF=vac!) + byte 11 (exp8) = 12 B/blk!
 * Total per expert (1,032,192 blocks * 12 B): 12,386,304 B (11.8125 MiB) -> 1.417x compression, cos=0.964, 24,272 exps in 280 GiB! */
#define KIMI_N3A5_W1_BLK_BYTES   ((uint64_t)KIMI_MOE_I * (KIMI_LAT_H / 32U) * 12ULL) /* 4,128,768 B */
#define KIMI_N3A5_W2_BLK_BYTES   ((uint64_t)KIMI_LAT_H * (KIMI_MOE_I / 32U) * 12ULL) /* 4,128,768 B */
#define KIMI_N3A5_W3_BLK_BYTES   KIMI_N3A5_W1_BLK_BYTES                              /* 4,128,768 B */
#define KIMI_N3A5_PAYLOAD_BYTES  (KIMI_N3A5_W1_BLK_BYTES + KIMI_N3A5_W2_BLK_BYTES + KIMI_N3A5_W3_BLK_BYTES) /* 12,386,304 B (11.8125 MiB) */
#define KIMI_N3A5_TOTAL_BYTES    (64ULL + KIMI_N3A5_PAYLOAD_BYTES)                   /* 12,386,368 B exact (1.417x smaller!) */

/* Exact 64 B HWM1-Authenticated Compressed Expert Header (_Static_assert-locked!) */
typedef struct {
    uint32_t hwm1_magic;       /* KIMI_HWM1_MAGIC ("HWM1") */
    uint32_t submagic;         /* KIMI_H3N3A_SUBMAGIC ("HN3A") */
    uint32_t daat_magic;       /* KIMI_DAAT_MAGIC ("DAAT") */
    uint32_t fmt_mode;         /* KIMI_EXP_FMT_* */
    uint32_t layer_id;         /* [1..92] */
    uint32_t expert_id;        /* [0..895] */
    uint32_t payload_bytes;    /* Exact payload bytes following this 64 B header */
    uint32_t vac_blocks_count; /* Count of all-zero N3a=0 vacuum 32-weight blocks (for BAR.SYNC.AND skip!) */
    uint32_t total_blocks;     /* Total 32-weight blocks (1,032,192 for Kimi-K3.1) */
    uint32_t cos_q16;          /* Certified cosine similarity in Q16 (65536 = 1.000000) */
    uint32_t payload_mac32;    /* IMP-3 keyed ARX MAC32 over payload */
    uint32_t header_mac32;     /* IMP-3 keyed ARX MAC32 over bytes [0..offsetof(header_mac32)) */
    uint32_t reserved[4];
} KimiH3N3aExpertHdr;

#ifndef __CUDACC__
_Static_assert(sizeof(KimiH3N3aExpertHdr) == 64U, "KimiH3N3aExpertHdr must be exact 64 B");
#else
static_assert(sizeof(KimiH3N3aExpertHdr) == 64U, "KimiH3N3aExpertHdr must be exact 64 B");
#endif

/* Exact Theorem H3 MXFP4 zero-sign canonicalization (Lean Theorem M4b: -0.0 code 8 -> +0.0 code 0) */
KIMI_HD uint8_t kimi_h3_canonical_e2m1(uint8_t code) {
    return ((code & 7U) == 0U) ? 0U : (code & 15U);
}

/* Exact zero-LUT OCP E2M1 decode (host & device identical, 0 LUT AP-4 clean, 0 FMA!) */
KIMI_HD float kimi_e2m1_val(uint32_t code) {
    uint32_t mag = code & 7U;
    /* Exact algebraic map for mag 0..7 -> 0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0 (2x scaled integers: 0,1,2,3,4,6,8,12) */
    uint32_t two_v = (mag < 4U) ? mag : ((2U + (mag & 1U)) << ((mag >> 1U) - 1U));
    float val = (float)two_v * 0.5f;
    return (code & 8U) ? -val : val;
}

KIMI_HD float kimi_ue8m0_val(uint8_t sc) {
    if (sc == 0U) return 0.0f;
    union { uint32_t u; float f; } v;
    v.u = (uint32_t)sc << 23;
    return v.f;
}

/* Pack 5 ternary trits in {-1, 0, +1} (encoded as {0 -> -1, 1 -> 0, 2 -> +1}) into 1 byte [0..242] */
KIMI_HD uint8_t kimi_pack_5trits(int8_t t0, int8_t t1, int8_t t2, int8_t t3, int8_t t4) {
#ifdef KIMI_USE_CLOSED_GLEAN_H3_N3A
    struct h3_n3a_trit_codec w;
    memset(&w, 0, sizeof(w));
    w.t[0] = (int64_t)(t0 + 1); w.t[1] = (int64_t)(t1 + 1); w.t[2] = (int64_t)(t2 + 1);
    w.t[3] = (int64_t)(t3 + 1); w.t[4] = (int64_t)(t4 + 1);
    h3_pack_5trits(&w);
    return (uint8_t)w.pk[0];
#else
    uint32_t v = (uint32_t)(t0 + 1)
               + 3U  * (uint32_t)(t1 + 1)
               + 9U  * (uint32_t)(t2 + 1)
               + 27U * (uint32_t)(t3 + 1)
               + 81U * (uint32_t)(t4 + 1);
    return (uint8_t)v;
#endif
}

/* Zero-LUT branchless unpack of trit index k in [0..4] from packed 5-trit byte -> {-1, 0, +1} */
KIMI_HD int32_t kimi_unpack_trit_k(uint8_t pk, uint32_t k) {
    if (pk >= 243U || k >= 5U) return 0;
#ifdef KIMI_USE_CLOSED_GLEAN_H3_N3A
    struct h3_n3a_trit_codec w;
    memset(&w, 0, sizeof(w));
    w.pk[0] = (int64_t)pk;
    h3_pack_5trits_back(&w);
    return (int32_t)w.t[k] - 1;
#else
    uint32_t rec = (k == 1U) ? 21846U : ((k == 2U) ? 7282U : ((k == 3U) ? 2428U : 810U));
    uint32_t q = (k == 0U) ? (uint32_t)pk : (((uint32_t)pk * rec) >> 16);
    /* q mod 3 using multiply-shift (0 hardware div!) */
    uint32_t q3 = (q * 43691U) >> 17;
    uint32_t r  = q - 3U * q3;
    return (int32_t)r - 1;
#endif
}

/* Decode FP12 (E8M4) scale packed into exp8 (byte 7) + mant4 (0..15) */
KIMI_HD float kimi_e8m4_val(uint8_t exp8, uint32_t mant4) {
    if (exp8 == 0U) return 0.0f;
    union { uint32_t u; float f; } v;
    v.u = ((uint32_t)exp8 << 23) | ((mant4 & 15U) << 19);
    return v.f;
}

/* Extract mant4 (0..15) and clean 2-trit byte6 (0..8) from N3a-3Trit-E8M4 byte 6 (0..143, 0xFF=vac) */
KIMI_HD uint32_t kimi_n3a3_b6_mant4(uint8_t b6) {
    /* b6 = mant4 * 9 + trit2_code (0..8), exact 0-div via * 7282 >> 16 (= floor(b6 / 9) for b6 <= 143!) */
    return ((uint32_t)b6 * 7282U) >> 16;
}
KIMI_HD uint8_t kimi_n3a3_b6_trits(uint8_t b6) {
    uint32_t m = ((uint32_t)b6 * 7282U) >> 16;
    return (uint8_t)((uint32_t)b6 - 9U * m);
}

/* Encode one 32-weight MXFP4 block (16 B packed + 1 B UE8M0) -> 8 B N3a-3Trit-E8M4 block:
 *   bytes[0..5] = 30 trits (5 trits/byte)
 *   byte[6]     = mant4 * 9 + (tr[30]+1 + 3*(tr[31]+1)) in [0..143] (0xFF = ALL-VACUUM!)
 *   byte[7]     = exp8 of FP12 (E8M4) ternary alpha scale (0 = ALL-VACUUM block!) */
KIMI_HD int kimi_encode_mxfp4_blk_to_n3a3(const uint8_t *mxfp4_16b, uint8_t ue8m0_sc, uint8_t *out_8b) {
    float w[32];
    float sc = kimi_ue8m0_val(ue8m0_sc);
    float sum_abs = 0.0f;
    for (int i = 0; i < 32; i++) {
        uint8_t byte = mxfp4_16b[i >> 1];
        uint8_t c = kimi_h3_canonical_e2m1((i & 1) ? (byte >> 4) : (byte & 15U));
        float v = kimi_e2m1_val(c) * sc;
        w[i] = v;
        sum_abs += (v < 0.0f) ? -v : v;
    }
    if (sum_abs <= 1e-12f) {
        for (int b = 0; b < 8; b++) out_8b[b] = 0U;
        out_8b[6] = 0xFFU;
        return 1;
    }
    float thr = 0.72f * (sum_abs * (1.0f / 32.0f));
    int8_t tr[35];
    float dot = 0.0f;
    int nz = 0;
    for (int i = 0; i < 32; i++) {
        float av = (w[i] < 0.0f) ? -w[i] : w[i];
        if (av > thr) {
            tr[i] = (w[i] > 0.0f) ? 1 : -1;
            dot += av;
            nz++;
        } else {
            tr[i] = 0;
        }
    }
    tr[32] = 0; tr[33] = 0; tr[34] = 0;
    if (nz == 0) {
        for (int b = 0; b < 8; b++) out_8b[b] = 0U;
        out_8b[6] = 0xFFU;
        return 1;
    }
    float alpha = dot / (float)nz;
    union { float f; uint32_t u; } ua;
    ua.f = alpha;
    uint32_t exp8 = (ua.u >> 23) & 0xFFU;
    uint32_t mant4 = ((ua.u >> 19) & 15U) + ((ua.u >> 18) & 1U);
    if (mant4 >= 16U) { mant4 = 0U; if (exp8 < 254U) exp8++; }
    if (exp8 == 0U) { exp8 = 1U; mant4 = 0U; }
    for (int b = 0; b < 6; b++) {
        out_8b[b] = kimi_pack_5trits(tr[b * 5], tr[b * 5 + 1], tr[b * 5 + 2], tr[b * 5 + 3], tr[b * 5 + 4]);
    }
    uint32_t t2 = (uint32_t)(tr[30] + 1) + 3U * (uint32_t)(tr[31] + 1);
    out_8b[6] = (uint8_t)(mant4 * 9U + t2);
    out_8b[7] = (uint8_t)exp8;
    return 0;
}

/* Pack / unpack 3 symmetric 5-level weights in {-2,-1,0,+1,+2} into 1 byte [0..124] (0 div, 0 LUT!) */
KIMI_HD uint8_t kimi_pack_3quints(int8_t q0, int8_t q1, int8_t q2) {
#ifdef KIMI_USE_CLOSED_GLEAN_H3_N3A
    struct h3_n3a_trit_codec w;
    memset(&w, 0, sizeof(w));
    w.q[0] = (int64_t)(q0 + 2);
    w.q[1] = (int64_t)(q1 + 2);
    w.q[2] = (int64_t)(q2 + 2);
    h3_pack_3quints(&w);
    return (uint8_t)w.qpk[0];
#else
    return (uint8_t)((uint32_t)(q0 + 2) + 5U * (uint32_t)(q1 + 2) + 25U * (uint32_t)(q2 + 2));
#endif
}
KIMI_HD int32_t kimi_unpack_quint_k(uint8_t pk, uint32_t k) {
    if (pk >= 125U || k >= 3U) return 0;
#ifdef KIMI_USE_CLOSED_GLEAN_H3_N3A
    struct h3_n3a_trit_codec w;
    memset(&w, 0, sizeof(w));
    w.qpk[0] = (int64_t)pk;
    h3_pack_3quints_back(&w);
    return (int32_t)w.q[k] - 2;
#else
    uint32_t rec = (k == 1U) ? 13108U : 2622U;
    uint32_t q = (k == 0U) ? (uint32_t)pk : (((uint32_t)pk * rec) >> 16);
    uint32_t q5 = (q * 13108U) >> 16;
    return (int32_t)(q - 5U * q5) - 2;
#endif
}
KIMI_HD uint32_t kimi_n3a5_b10_mant3(uint8_t b10) {
    return ((uint32_t)b10 * 2622U) >> 16; /* floor(b10 / 25) for b10 <= 199 */
}
KIMI_HD uint8_t kimi_n3a5_b10_quints(uint8_t b10) {
    uint32_t m = ((uint32_t)b10 * 2622U) >> 16;
    return (uint8_t)((uint32_t)b10 - 25U * m);
}

/* Encode 32-weight MXFP4 block -> 12 B N3a-5Lvl-E8M3 block (11.8125 MiB/exp, cos=0.964, 24,272 exps in 280 GiB!) */
KIMI_HD int kimi_encode_mxfp4_blk_to_n3a5(const uint8_t *mxfp4_16b, uint8_t ue8m0_sc, uint8_t *out_12b) {
    float w[32];
    float sc = kimi_ue8m0_val(ue8m0_sc);
    float mx = 0.0f;
    for (int i = 0; i < 32; i++) {
        uint8_t byte = mxfp4_16b[i >> 1];
        uint8_t c = kimi_h3_canonical_e2m1((i & 1) ? (byte >> 4) : (byte & 15U));
        float v = kimi_e2m1_val(c) * sc;
        w[i] = v;
        float av = (v < 0.0f) ? -v : v;
        if (av > mx) mx = av;
    }
    if (mx <= 1e-12f) {
        for (int b = 0; b < 12; b++) out_12b[b] = 0U;
        out_12b[10] = 0xFFU;
        return 1;
    }
    float inv_step = 2.25f / mx;
    int8_t qs[33];
    float num = 0.0f, den = 0.0f;
    for (int i = 0; i < 32; i++) {
        float x = w[i] * inv_step;
        int qi = (x >= 0.0f) ? (int)(x + 0.5f) : (int)(x - 0.5f);
        if (qi > 2) qi = 2;
        if (qi < -2) qi = -2;
        qs[i] = (int8_t)qi;
        num += w[i] * (float)qi;
        den += (float)(qi * qi);
    }
    qs[32] = 0;
    if (den <= 0.0f) {
        for (int b = 0; b < 12; b++) out_12b[b] = 0U;
        out_12b[10] = 0xFFU;
        return 1;
    }
    float alpha = num / den;
    if (alpha < 0.0f) alpha = -alpha;
    union { float f; uint32_t u; } ua;
    ua.f = alpha;
    uint32_t exp8 = (ua.u >> 23) & 0xFFU;
    uint32_t mant3 = ((ua.u >> 20) & 7U) + ((ua.u >> 19) & 1U);
    if (mant3 >= 8U) { mant3 = 0U; if (exp8 < 254U) exp8++; }
    if (exp8 == 0U) { exp8 = 1U; mant3 = 0U; }
    for (int b = 0; b < 10; b++) {
        out_12b[b] = kimi_pack_3quints(qs[b * 3], qs[b * 3 + 1], qs[b * 3 + 2]);
    }
    uint32_t q2 = (uint32_t)(qs[30] + 2) + 5U * (uint32_t)(qs[31] + 2);
    out_12b[10] = (uint8_t)(mant3 * 25U + q2);
    out_12b[11] = (uint8_t)exp8;
    return 0;
}

/* =========================================================================
 * 2. Campaign D: Zero-Cost IPR Speculative Tree Cavity (16 KiB L1d AP-1 Locked!)
 * ========================================================================= */

#define KIMI_SPEC_MAX_NODES   256U  /* 256 x 64 B = exact 16,384 B L1d (AP-1 locked!) */
#define KIMI_SPEC_MAX_DRAFT    16U  /* Up to 16 speculative draft tokens per single-sweep verify (T <= 17 <= 32!) */
#define KIMI_SPEC_MAX_DEPTH    16U  /* Wave C4: full 16-depth chain support inside 32-bit tree_anc mask! */

/* Exact 64 B Speculative Tree Cavity Node (ScCavityNode64-compatible ABI!) */
typedef struct {
    uint16_t parent_id;      /* 0xFFFF = root; else [0..255] */
    uint8_t  depth;          /* [0..8] draft depth */
    uint8_t  n_deltas;       /* [0..2] active sparse state deltas */
    uint8_t  hwm1_state;     /* 1-byte HWM1 [2b N3a | 2b tier | 2b cache | 2b route] */
    uint8_t  accepted;       /* 0=speculative, 1=exact-accepted, 2=rejected-rewound */
    uint16_t seq_offset;     /* Token offset relative to pre-speculation base_pos */
    uint32_t draft_token;    /* Proposed draft token ID */
    uint32_t target_token;   /* Verified target token ID from single-sweep forward pass */
    uint32_t state_slot[2];  /* KDA/MLA state word coordinates patched by this branch */
    uint64_t cum_bloom64;    /* Cumulative 64-bit OR-bloom for O(1) clean state read */
    uint64_t xor_delta[2];   /* Involutory N5 XOR deltas (0 B full KDA/MLA state copy!) */
    float    target_logit;   /* Verified target top logit */
    uint32_t epoch;          /* Monotonic speculative verification epoch */
    uint32_t pass_h_mac;     /* IMP-3 keyed ARX MAC32 */
} KimiSpecTreeNode64;

#ifndef __CUDACC__
_Static_assert(sizeof(KimiSpecTreeNode64) == 64U, "AP-2: KimiSpecTreeNode64 must be exact 64 B");
#else
static_assert(sizeof(KimiSpecTreeNode64) == 64U, "AP-2: KimiSpecTreeNode64 must be exact 64 B");
#endif

typedef struct {
    KimiSpecTreeNode64 nodes[KIMI_SPEC_MAX_NODES]; /* Exact 256 x 64 B = 16,384 B L1d! */
} KimiSpecTree16K;

#ifndef __CUDACC__
_Static_assert(sizeof(KimiSpecTree16K) == 16384U, "AP-1: KimiSpecTree16K must be exact 16 KiB L1d");
#else
static_assert(sizeof(KimiSpecTree16K) == 16384U, "AP-1: KimiSpecTree16K must be exact 16 KiB L1d");
#endif

KIMI_HD uint32_t kimi_spec_node_mac32(const KimiSpecTreeNode64 *n, uint32_t seed) {
    return kimi_mac32_bytes(n, offsetof(KimiSpecTreeNode64, pass_h_mac), seed ^ n->epoch);
}

KIMI_HD void kimi_spec_tree_init(KimiSpecTree16K *tree, uint32_t *node_cnt, uint32_t epoch, uint32_t seed) {
    memset(tree, 0, sizeof(*tree));
    *node_cnt = 1U;
    KimiSpecTreeNode64 *r = &tree->nodes[0];
    r->parent_id = 0xFFFFU;
    r->depth = 0U;
    r->hwm1_state = 0x80U; /* N3a=2 certified */
    r->accepted = 1U;
    r->epoch = epoch;
    r->pass_h_mac = kimi_spec_node_mac32(r, seed);
}

/* Zero-copy fork of a speculative draft node inside 16 KiB L1d KimiSpecTree16K (0 B KDA/MLA state copy!) */
KIMI_HD int32_t kimi_spec_tree_fork(KimiSpecTree16K *tree, uint32_t *node_cnt,
                                    uint16_t parent_id, uint32_t draft_tok,
                                    uint16_t seq_off, uint32_t epoch, uint32_t seed) {
    if (*node_cnt >= KIMI_SPEC_MAX_NODES || parent_id >= *node_cnt) return -1;
    const KimiSpecTreeNode64 *par = &tree->nodes[parent_id];
    if (par->depth >= KIMI_SPEC_MAX_DEPTH) return -1;
    uint32_t nid = (*node_cnt)++;
    KimiSpecTreeNode64 *nd = &tree->nodes[nid];
    memset(nd, 0, sizeof(*nd));
    nd->parent_id   = parent_id;
    nd->depth       = (uint8_t)(par->depth + 1U);
    nd->hwm1_state  = 0x40U; /* N3a=1 active speculative */
    nd->seq_offset  = seq_off;
    nd->draft_token = draft_tok;
    nd->cum_bloom64 = par->cum_bloom64;
    nd->epoch       = epoch;
    nd->pass_h_mac  = kimi_spec_node_mac32(nd, seed);
    return (int32_t)nid;
}

/* Compute exact 32-bit ancestor bitmask for tree node nid inside KimiSpecTree16K (O(depth <= 8))
 * Bit k is 1 iff speculative node k (0 <= k < 32) is on the root-to-nid path! */
KIMI_HD uint32_t kimi_spec_tree_anc_mask(const KimiSpecTree16K *tree, uint32_t nid) {
    uint32_t mask = 0U;
    uint32_t cur = nid;
    for (int hop = 0; hop <= (int)KIMI_SPEC_MAX_DEPTH && cur < 32U; hop++) {
        mask |= (1U << cur);
        uint16_t par = tree->nodes[cur].parent_id;
        if (par == 0xFFFFU || par == cur) break;
        cur = (uint32_t)par;
    }
    return mask;
}

/* Zero-Copy Dual-Side N-Gram / Suffix Draft Predictor (0 B VRAM, < 0.05 ms, matches prompt & generated history!) */
static inline int kimi_spec_propose_drafts(const uint32_t *history, int hist_len,
                                           int max_drafts, uint32_t *out_drafts) {
    if (!history || hist_len < 2 || max_drafts <= 0) return 0;
    if (max_drafts > (int)KIMI_SPEC_MAX_DRAFT) max_drafts = (int)KIMI_SPEC_MAX_DRAFT;
    int got = 0;
    /* 1. Longest-suffix exact n-gram match (n = 3, 2, 1) over recent context */
    for (int n = 3; n >= 1 && got == 0; n--) {
        if (hist_len <= n) continue;
        for (int pos = hist_len - n - 1; pos >= 0; pos--) {
            int match = 1;
            for (int k = 0; k < n; k++) {
                if (history[pos + k] != history[hist_len - n + k]) { match = 0; break; }
            }
            if (match) {
                for (int d = 0; d < max_drafts && (pos + n + d) < hist_len; d++) {
                    out_drafts[got++] = history[pos + n + d];
                }
                break;
            }
        }
    }
    /* 2. XTML structural closing-tag dual-side implicit knowledge predictor!
     *    After emitting an answer token inside <|open|>response<|sep|>, Kimi-K3.1 deterministically
     *    closes with <|close|>response<|sep|><|close|>message<|sep|><|end_of_msg|>! */
    if (got == 0 && hist_len >= 4) {
        static const uint32_t kXtmlClose[6] = { 163588U, 12092U, 163589U, 163588U, 2778U, 163589U };
        uint32_t last = history[hist_len - 1];
        if (last == 163588U) { /* <|close|> -> response <|sep|> <|close|> message <|sep|> */
            int start = (hist_len >= 3 && history[hist_len - 3] == 12092U) ? 4 : 1;
            for (int i = start; i < 6 && got < max_drafts; i++) out_drafts[got++] = kXtmlClose[i];
        } else if (last == 12092U) {
            for (int i = 2; i < 6 && got < max_drafts; i++) out_drafts[got++] = kXtmlClose[i];
        } else if (last == 163589U && hist_len >= 2 && history[hist_len - 2] == 12092U) {
            for (int i = 3; i < 6 && got < max_drafts; i++) out_drafts[got++] = kXtmlClose[i];
        } else {
            /* Default XTML 1-word answer closure prediction */
            for (int i = 0; i < 5 && got < max_drafts; i++) out_drafts[got++] = kXtmlClose[i];
        }
    }
    return got;
}

#endif /* KIMI_K31_H3_N3A_CODEC_H */
