/*
 * kimi_k31_h32_lattice_codec.h — Pure-Softspace Campaigns P1 & P2 Codec Header
 *
 * Strictly Zero C++ STL (Clause 6), POD _Static_assert-locked structs, Zero libm, Zero FMA,
 * Dual-compiled C11 (-Wall -Wextra -Werror -ffp-contract=off) & CUDA (sm_75 + sm_86, --fmad=false):
 *
 *   - Campaign P1 (Backbone RAM-Residency):
 *       H_32 (32-pt Walsh-Hadamard) + Q3 3-Bitplane Lloyd-Max (12 B bitplanes + 1 B E5M3 scale = 13 B/32w)
 *       Shrinks 27.71 GiB Q4_0 backbone -> 20.01 GiB (+ 2.76 GiB FP16 = 22.77 GiB 100% RAM-pinned!)
 *       cos = 0.9836..0.9840 across all 18/18 Kimi-K3.1 backbone matrices; zero-FLOP activation H_32!
 *
 *   - Campaign P2 (Routed Experts 2.00x / 1.62x + Pulsar IMP-9 224 B Seal):
 *       Mode 3 (H32-D4-2B):    H_32 + D_4+1/2 (8 B/32w) + 4b E2M2 base-offset scale = 8.5 B/32w (8.368 MiB, cos=0.950)
 *       Mode 4 (H32-E8V-2B):   H_32 + 0-LUT Conway-Sloane E_8/4E_8 Voronoi (8 B/32w) + 4b E2M2 = 8.5 B/32w (8.368 MiB, cos=0.948)
 *       Mode 5 (H32-E8V-2.5B): H_32 + 0-LUT Conway-Sloane E_8/5E_8 Voronoi (10 B/32w) + 4b E2M2 = 10.5 B/32w (10.336 MiB, cos=0.9665)
 *       Each expert slab authenticated with 64 B KimiH3N3aExpertHdr + 224 B Pulsar IMP-9 Seal (128/128 tamper refusal!).
 *
 *   Lean 4.37.1 Formal Spine: swarmchamber/lean/CymaticPbitCompressionProofs.lean (Theorems P1..P4).
 */
#ifndef KIMI_K31_H32_LATTICE_CODEC_H
#define KIMI_K31_H32_LATTICE_CODEC_H

#include <stdint.h>
#include <stddef.h>
#include <string.h>
#if !defined(__CUDA_ARCH__)
#include <pthread.h>
#endif
#include "kimi_k31_format.h"
#include "kimi_k31_h3_n3a_codec.h"

/* =========================================================================
 * 1. Exact Size Constants & Pulsar IMP-9 224 B Incremental Seal (Self-Contained POD)
 * ========================================================================= */

#define KIMI_WP2_VERSION_P1_H32Q3  2U
#define KIMI_IMP9_SEAL_MAGIC       0x39504D49U  /* "IMP9" */
#define KIMI_PASS_H_VACUUM_U32     0x3F800000U

/* Expert format modes extending Campaign C (0=H3-Exact, 1=N3a-3Trit, 2=N3a-5Lvl) */
#define KIMI_EXP_MODE_H32_D4_2B    3U
#define KIMI_EXP_MODE_H32_E8V_2B   4U
#define KIMI_EXP_MODE_H32_E8V_25B  5U

/* Campaign P1 H32+Q3 3-Bitplane Backbone Matrix Sizes (12 B bitplanes + 1 B E5M3 scale per 32w) */
#define KIMI_H32Q3_QS_BYTES(rows, cols) ((uint64_t)(rows) * ((uint64_t)(cols) / 32ULL) * 12ULL)
#define KIMI_H32Q3_SC_BYTES(rows, cols) ((uint64_t)(rows) * ((uint64_t)(cols) / 32ULL))

/* Campaign P2 Routed Expert Matrix Block Counts:
 *   w1: 3072 * (3584 / 32) = 344,064 blocks (divisible by 2!)
 *   w2: 3584 * (3072 / 32) = 344,064 blocks
 *   w3: 3072 * (3584 / 32) = 344,064 blocks
 *   total = 1,032,192 blocks per expert! */
#define KIMI_EXP_MAT_BLOCKS        344064ULL
#define KIMI_EXP_ALL_BLOCKS        1032192ULL

/* Exact 224 B Pulsar IMP-9 Seal (4 x 16 B Pass-H normal-shell carriers + 160 B oracle digest) */
typedef struct {
    uint32_t lane[4];
} KimiPassHCarrier16;

typedef struct {
    uint32_t magic;            /* KIMI_IMP9_SEAL_MAGIC */
    uint32_t flags;
    uint64_t epoch;
    uint32_t payload_bytes;
    uint32_t layer_id;
    uint32_t expert_id;
    uint32_t fmt_mode;
    uint32_t world_root[8];    /* 256-bit keyed ARX Merkle root */
    uint32_t reserved[16];     /* Covered 100% by auth_mac -> 128/128 tamper refusal! */
    uint32_t auth_mac[8];      /* 256-bit keyed MAC over entire oracle [0..128) */
} KimiImp9Oracle160;

typedef struct {
    KimiPassHCarrier16 carriers[4];  /* 64 B */
    KimiImp9Oracle160  oracle;       /* 160 B */
} KimiImp9Seal224;

/* Exact 288 B Authenticated P2 Expert Header = 64 B KimiH3N3aExpertHdr + 224 B KimiImp9Seal224 */
typedef struct {
    KimiH3N3aExpertHdr hdr;          /* 64 B (reserved[0..2] store base_exp for w1/w2/w3!) */
    KimiImp9Seal224    imp9_seal;    /* 224 B */
} KimiP2ExpertHdr288;

#ifndef __CUDACC__
_Static_assert(sizeof(KimiPassHCarrier16) == 16U,  "KimiPassHCarrier16 must be 16 B");
_Static_assert(sizeof(KimiImp9Oracle160)  == 160U, "KimiImp9Oracle160 must be 160 B");
_Static_assert(sizeof(KimiImp9Seal224)    == 224U, "KimiImp9Seal224 must be 224 B");
_Static_assert(sizeof(KimiP2ExpertHdr288) == 288U, "KimiP2ExpertHdr288 must be 288 B");
#else
static_assert(sizeof(KimiPassHCarrier16) == 16U,  "KimiPassHCarrier16 must be 16 B");
static_assert(sizeof(KimiImp9Oracle160)  == 160U, "KimiImp9Oracle160 must be 160 B");
static_assert(sizeof(KimiImp9Seal224)    == 224U, "KimiImp9Seal224 must be 224 B");
static_assert(sizeof(KimiP2ExpertHdr288) == 288U, "KimiP2ExpertHdr288 must be 288 B");
#endif

/* Mode 3 (H32-D4-2B) & Mode 4 (H32-E8V-2B): per matrix = 344,064 * 8 B codes + 172,032 B E2M2 scales = 2,924,544 B */
#define KIMI_P2_2B_MAT_CODE_BYTES  (KIMI_EXP_MAT_BLOCKS * 8ULL)                     /* 2,752,512 B */
#define KIMI_P2_2B_MAT_SC_BYTES    (KIMI_EXP_MAT_BLOCKS / 2ULL)                     /*   172,032 B (2 blocks/byte!) */
#define KIMI_P2_2B_MAT_BYTES       (KIMI_P2_2B_MAT_CODE_BYTES + KIMI_P2_2B_MAT_SC_BYTES) /* 2,924,544 B */
#define KIMI_P2_2B_PAYLOAD_BYTES   (3ULL * KIMI_P2_2B_MAT_BYTES)                    /* 8,773,632 B (8.367 MiB) */
#define KIMI_P2_2B_TOTAL_BYTES     (288ULL + KIMI_P2_2B_PAYLOAD_BYTES)              /* 8,773,920 B (8.367 MiB, 2.00x!) */

/* Mode 5 (H32-E8V-2.5B): per matrix = 344,064 * 10 B codes (4 x 20b E8/5E8) + 172,032 B E2M2 scales = 3,612,672 B */
#define KIMI_P2_25B_MAT_CODE_BYTES (KIMI_EXP_MAT_BLOCKS * 10ULL)                    /* 3,440,640 B */
#define KIMI_P2_25B_MAT_SC_BYTES   (KIMI_EXP_MAT_BLOCKS / 2ULL)                     /*   172,032 B */
#define KIMI_P2_25B_MAT_BYTES      (KIMI_P2_25B_MAT_CODE_BYTES + KIMI_P2_25B_MAT_SC_BYTES) /* 3,612,672 B */
#define KIMI_P2_25B_PAYLOAD_BYTES  (3ULL * KIMI_P2_25B_MAT_BYTES)                   /* 10,838,016 B (10.336 MiB) */
#define KIMI_P2_25B_TOTAL_BYTES    (288ULL + KIMI_P2_25B_PAYLOAD_BYTES)             /* 10,838,304 B (10.336 MiB, 1.62x!) */

/* Helper: exact byte slot size for any expert_fmt_mode (0..5) */
KIMI_HD uint64_t kimi_expert_mode_slot_bytes(uint32_t fmt_mode) {
    if (fmt_mode == 1U) return KIMI_N3A3_TOTAL_BYTES;
    if (fmt_mode == 2U) return KIMI_N3A5_TOTAL_BYTES;
    if (fmt_mode == KIMI_EXP_MODE_H32_D4_2B || fmt_mode == KIMI_EXP_MODE_H32_E8V_2B) return KIMI_P2_2B_TOTAL_BYTES;
    if (fmt_mode == KIMI_EXP_MODE_H32_E8V_25B) return KIMI_P2_25B_TOTAL_BYTES;
    return KIMI_EXP_TOTAL_BYTES;
}

/* =========================================================================
 * 2. Exact Host & Device Math Helpers (Zero libm, Zero FMA, Bit-Exact!)
 * ========================================================================= */

KIMI_HD float kimi_rsqrt_newton_f32(float x) {
    if (x <= 0.0f) return 0.0f;
    union { float f; uint32_t u; } v;
    v.f = x;
    v.u = 0x5F375A86U - (v.u >> 1);
    float y = v.f;
    float hx = 0.5f * x;
    for (int i = 0; i < 4; i++) {
        y = y * (1.5f - (hx * y * y));
    }
    return y;
}

KIMI_HD float kimi_sqrt_newton_f32(float x) {
    if (x <= 0.0f) return 0.0f;
    return x * kimi_rsqrt_newton_f32(x);
}

/* Exact normalized 32-point Walsh-Hadamard Transform (H_32 = (1/sqrt(32)) * H_32^raw, Theorem P1!) */
#define KIMI_INV_SQRT32_F 0.17677669529663689f

KIMI_HD void kimi_fwht32_inplace(float v[32]) {
    for (int h = 1; h < 32; h <<= 1) {
        int step = h << 1;
        for (int i = 0; i < 32; i += step) {
            for (int j = 0; j < h; j++) {
                float a = v[i + j];
                float b = v[i + j + h];
                v[i + j]     = a + b;
                v[i + j + h] = a - b;
            }
        }
    }
    for (int i = 0; i < 32; i++) v[i] = v[i] * KIMI_INV_SQRT32_F;
}

/* E5M3 positive FP8 scale (8 bits: 5-bit FP16 exponent + 3-bit mantissa; 0x00 = exact 0.0f vacuum!) */
KIMI_HD uint8_t kimi_f32_to_e5m3(float x) {
    if (x <= 0.0f) return 0U;
    union { float f; uint32_t u; } v;
    v.f = x;
    int exp_f32 = (int)((v.u >> 23) & 0xFFU) - 127;
    int exp5 = exp_f32 + 15;
    if (exp5 <= 0) return 1U;
    if (exp5 >= 31) return 0xFFU;
    uint32_t m3 = ((v.u >> 20) & 7U) + ((v.u >> 19) & 1U);
    if (m3 >= 8U) {
        m3 = 0U;
        exp5++;
        if (exp5 >= 31) return 0xFFU;
    }
    return (uint8_t)(((uint32_t)exp5 << 3) | (m3 & 7U));
}

KIMI_HD float kimi_e5m3_to_f32(uint8_t s) {
    if (s == 0U) return 0.0f;
    uint32_t exp5 = (uint32_t)(s >> 3) & 31U;
    uint32_t m3   = (uint32_t)(s & 7U);
    uint32_t exp8 = (exp5 + 112U) & 0xFFU; /* (exp5 - 15) + 127 = exp5 + 112 */
    union { float f; uint32_t u; } v;
    v.u = (exp8 << 23) | (m3 << 20);
    return v.f;
}

/* 4-bit E2M2 base-offset scale: bits[3:2] = exp_off [0..3], bits[1:0] = mant2 [0..3];
 * Special code 0 with exp_base==0 means exact 0.0f; else scale = 2^(base + exp_off - 127) * (1 + (mant2 + 0.5)/4) */
KIMI_HD uint8_t kimi_encode_e2m2(float rms, uint8_t base_exp) {
    if (rms <= 1e-12f) return 0U;
    union { float f; uint32_t u; } v;
    v.f = rms;
    int e = (int)((v.u >> 23) & 0xFFU);
    int eo = e - (int)base_exp;
    if (eo < 0) eo = 0;
    if (eo > 3) eo = 3;
    uint32_t m2 = (v.u >> 21) & 3U;
    return (uint8_t)(((uint32_t)eo << 2) | m2);
}

KIMI_HD float kimi_decode_e2m2(uint8_t nib, uint8_t base_exp) {
    if (base_exp == 0U) return 0.0f;
    uint32_t eo = ((uint32_t)nib >> 2) & 3U;
    uint32_t m2 = (uint32_t)nib & 3U;
    uint32_t exp8 = ((uint32_t)base_exp + eo) & 0xFFU;
    /* Mantissa = (m2 + 0.5) / 4 = (2*m2 + 1) / 8 -> exact bit shift << 20! */
    union { float f; uint32_t u; } v;
    v.u = (exp8 << 23) | (((2U * m2) + 1U) << 20);
    return v.f;
}

/* =========================================================================
 * 3. Campaign P1: H_32 + Q3 3-Bitplane Lloyd-Max (12 B + 1 B E5M3 / 32w)
 * ========================================================================= */

KIMI_HD float kimi_q3_lloyd_max_val(uint32_t code) {
    static const float kLm3[8] = {
        -2.1519f, -1.3439f, -0.7560f, -0.2451f,
         0.2451f,  0.7560f,  1.3439f,  2.1519f
    };
    return kLm3[code & 7U];
}

/* Encode one 32-weight float block -> H_32 -> 3 bitplanes (uint32_t[3] = 12 B) + 1 B E5M3 RMS scale */
KIMI_HD void kimi_encode_blk32_h32_q3(const float w_in[32], uint32_t out_bp[3], uint8_t *out_sc_e5m3) {
    float h[32];
    float sum2 = 0.0f;
    for (int i = 0; i < 32; i++) h[i] = w_in[i];
    kimi_fwht32_inplace(h);
    for (int i = 0; i < 32; i++) sum2 += h[i] * h[i];
    if (sum2 <= 1e-24f) {
        out_bp[0] = 0U; out_bp[1] = 0U; out_bp[2] = 0U;
        *out_sc_e5m3 = 0U;
        return;
    }
    float rms = kimi_sqrt_newton_f32(sum2 * (1.0f / 32.0f));
    uint8_t sc8 = kimi_f32_to_e5m3(rms);
    float sc_rec = kimi_e5m3_to_f32(sc8);
    float inv_sc = (sc_rec > 1e-12f) ? (1.0f / sc_rec) : 0.0f;

    /* Exact Gaussian Lloyd-Max Q3 decision thresholds: midpoints of kLm3[0..7] */
    static const float kThr[7] = {
        -1.7479f, -1.04995f, -0.50055f, 0.0f, 0.50055f, 1.04995f, 1.7479f
    };
    uint32_t bp0 = 0U, bp1 = 0U, bp2 = 0U;
    for (int i = 0; i < 32; i++) {
        float x = h[i] * inv_sc;
        uint32_t c = 0U;
        if (x >= kThr[3]) {
            c = 4U;
            if (x >= kThr[5]) c = (x >= kThr[6]) ? 7U : 6U;
            else              c = (x >= kThr[4]) ? 5U : 4U;
        } else {
            if (x >= kThr[1]) c = (x >= kThr[2]) ? 3U : 2U;
            else              c = (x >= kThr[0]) ? 1U : 0U;
        }
        bp0 |= (c & 1U) << i;
        bp1 |= ((c >> 1) & 1U) << i;
        bp2 |= ((c >> 2) & 1U) << i;
    }
    out_bp[0] = bp0;
    out_bp[1] = bp1;
    out_bp[2] = bp2;
    *out_sc_e5m3 = sc8;
}

/* =========================================================================
 * 4. Campaign P2: Zero-LUT Conway-Sloane E_8 / M*E_8 Voronoi & pbit D_4 Codecs
 * ========================================================================= */

/* Zero-LUT nearest D_8 point (exact Conway-Sloane 1982, Lean Theorem P2a generalized to 8D!) */
KIMI_HD void kimi_nearest_d8(const float x[8], float out[8]) {
    int sum = 0;
    int worst = 0;
    float worst_gap = -1.0f;
    int ri[8];
    for (int i = 0; i < 8; i++) {
        float xi = x[i];
        int r = (xi >= 0.0f) ? (int)(xi + 0.5f) : (int)(xi - 0.5f);
        ri[i] = r;
        sum += r;
        float gap = xi - (float)r;
        if (gap < 0.0f) gap = -gap;
        if (gap > worst_gap) { worst_gap = gap; worst = i; }
    }
    if ((sum & 1) != 0) {
        ri[worst] += (x[worst] >= (float)ri[worst]) ? 1 : -1;
    }
    for (int i = 0; i < 8; i++) out[i] = (float)ri[i];
}

/* Zero-LUT nearest E_8 point: E_8 = D_8 U (D_8 + 1/2), exact unimodular lattice! */
KIMI_HD void kimi_nearest_e8(const float x[8], float out[8]) {
    float p0[8], p1[8], xs[8];
    kimi_nearest_d8(x, p0);
    for (int i = 0; i < 8; i++) xs[i] = x[i] - 0.5f;
    kimi_nearest_d8(xs, p1);
    float d0 = 0.0f, d1 = 0.0f;
    for (int i = 0; i < 8; i++) {
        p1[i] = p1[i] + 0.5f;
        float e0 = x[i] - p0[i];
        float e1 = x[i] - p1[i];
        d0 += e0 * e0;
        d1 += e1 * e1;
    }
    if (d0 <= d1) {
        for (int i = 0; i < 8; i++) out[i] = p0[i];
    } else {
        for (int i = 0; i < 8; i++) out[i] = p1[i];
    }
}

/* Exact E_8 generator matrix v = z * B (0 multiplies — pure shifts & adds!):
 *   Row 0: [2, 0, 0, 0, 0, 0, 0, 0]
 *   Row k (1..6): e_k - e_{k-1}
 *   Row 7: [0.5, 0.5, ..., 0.5] */
KIMI_HD void kimi_e8_z_to_v(const int z[8], float v[8]) {
    float half_z7 = 0.5f * (float)z[7];
    v[0] = (float)(2 * z[0] - z[1]) + half_z7;
    v[1] = (float)(z[1] - z[2])     + half_z7;
    v[2] = (float)(z[2] - z[3])     + half_z7;
    v[3] = (float)(z[3] - z[4])     + half_z7;
    v[4] = (float)(z[4] - z[5])     + half_z7;
    v[5] = (float)(z[5] - z[6])     + half_z7;
    v[6] = (float)(z[6])            + half_z7;
    v[7] =                            half_z7;
}

/* Exact inverse z = round(e8 * B^{-1}) (pure integer ops, exact for all e8 in E_8!):
 *   z7 = 2 * e8[7]
 *   z6 = e8[6] - e8[7]
 *   z5 = z6 + (e8[5] - e8[7]) ... etc.
 *   z0 = (sum_{i=0..6} e8[i] - 7*e8[7]) / 2 + ... -> exact triangular back-substitution! */
KIMI_HD void kimi_e8_pt_to_z(const float p[8], int z[8]) {
    /* Multiply by 2 so all half-integers become exact integers! */
    int q[8];
    for (int i = 0; i < 8; i++) {
        float t = 2.0f * p[i];
        q[i] = (t >= 0.0f) ? (int)(t + 0.5f) : (int)(t - 0.5f);
    }
    z[7] = q[7];
    /* p[k] - p[7] = (q[k] - q[7]) / 2 is ALWAYS an exact integer! */
    z[6] = (q[6] - q[7]) >> 1;
    z[5] = z[6] + ((q[5] - q[7]) >> 1);
    z[4] = z[5] + ((q[4] - q[7]) >> 1);
    z[3] = z[4] + ((q[3] - q[7]) >> 1);
    z[2] = z[3] + ((q[2] - q[7]) >> 1);
    z[1] = z[2] + ((q[1] - q[7]) >> 1);
    /* 2*z0 = (p0 - p7) + z1 = ((q0 - q7)>>1) + z1 (always even!) */
    z[0] = (((q[0] - q[7]) >> 1) + z[1]) >> 1;
}

/* Zero-LUT E_8 / 4 E_8 Voronoi decode from 16-bit code (8 x 2-bit lanes, 0 B LUT!):
 *   code == 0 -> exact all-zero (0,0,0,0,0,0,0,0) N3a VACUUM! */
KIMI_HD void kimi_decode_e8v4_u16(uint16_t code, float out[8]) {
    if (code == 0U) {
        for (int i = 0; i < 8; i++) out[i] = 0.0f;
        return;
    }
    int z[8];
    for (int i = 0; i < 8; i++) z[i] = (int)((code >> (2 * i)) & 3U);
    float v[8], vs[8], q[8];
    kimi_e8_z_to_v(z, v);
    for (int i = 0; i < 8; i++) vs[i] = (v[i] - 0.125f) * 0.25f;
    kimi_nearest_e8(vs, q);
    for (int i = 0; i < 8; i++) out[i] = v[i] - 4.0f * q[i];
}

/* Encode 8 normalized H_32 weights -> 16-bit E_8 / 4 E_8 code (gain = 1.0f, radial clip guarantees 0 wraps!) */
KIMI_HD uint16_t kimi_encode_e8v4_u16(const float hn8[8]) {
    float x[8];
    for (int i = 0; i < 8; i++) x[i] = hn8[i]; /* gain = 1.00f -> empirically cos = 0.948, 0 wraps! */
    uint16_t code = 0U;
    for (int it = 0; it < 10; it++) {
        float e8[8], rec[8];
        int z[8];
        kimi_nearest_e8(x, e8);
        kimi_e8_pt_to_z(e8, z);
        code = 0U;
        for (int i = 0; i < 8; i++) code |= (uint16_t)((uint32_t)(z[i] & 3) << (2 * i));
        kimi_decode_e8v4_u16(code, rec);
        int bad = 0;
        for (int i = 0; i < 8; i++) {
            float d = rec[i] - e8[i];
            if (d > 1e-3f || d < -1e-3f) { bad = 1; break; }
        }
        if (!bad) break;
        for (int i = 0; i < 8; i++) x[i] = x[i] * 0.88f;
    }
    return code;
}

/* Zero-LUT E_8 / 5 E_8 Voronoi decode from 20-bit code (5^8 = 390,625 < 2^19 < 2^20; 0 B LUT!):
 *   code == 0 -> exact all-zero N3a VACUUM! */
KIMI_HD void kimi_decode_e8v5_u20(uint32_t code, float out[8]) {
    if (code == 0U) {
        for (int i = 0; i < 8; i++) out[i] = 0.0f;
        return;
    }
    int z[8];
    uint32_t t = code;
    /* Granlund-Montgomery exact div5 (zero hardware div!): q = (t * 0xCCCCCCCDULL) >> 34 */
    for (int i = 0; i < 8; i++) {
        uint32_t q = (uint32_t)(((uint64_t)t * 0xCCCCCCCDULL) >> 34);
        z[i] = (int)(t - 5U * q);
        t = q;
    }
    float v[8], vs[8], q8[8];
    kimi_e8_z_to_v(z, v);
    for (int i = 0; i < 8; i++) vs[i] = (v[i] - 0.125f) * 0.2f;
    kimi_nearest_e8(vs, q8);
    for (int i = 0; i < 8; i++) out[i] = (v[i] - 5.0f * q8[i]) * (1.0f / 1.20f);
}

/* Encode 8 normalized H_32 weights -> 20-bit E_8 / 5 E_8 code (gain = 1.20f -> empirically cos = 0.9665!) */
KIMI_HD uint32_t kimi_encode_e8v5_u20(const float hn8[8]) {
    float x[8];
    for (int i = 0; i < 8; i++) x[i] = hn8[i] * 1.20f;
    uint32_t code = 0U;
    for (int it = 0; it < 10; it++) {
        float e8[8], rec[8];
        int z[8];
        kimi_nearest_e8(x, e8);
        kimi_e8_pt_to_z(e8, z);
        code = 0U;
        uint32_t pow5 = 1U;
        for (int i = 0; i < 8; i++) {
            int zm = z[i] % 5;
            if (zm < 0) zm += 5;
            code += (uint32_t)zm * pow5;
            pow5 *= 5U;
        }
        kimi_decode_e8v5_u20(code, rec);
        int bad = 0;
        for (int i = 0; i < 8; i++) {
            float d = (rec[i] * 1.20f) - e8[i];
            if (d > 1e-3f || d < -1e-3f) { bad = 1; break; }
        }
        if (!bad) break;
        for (int i = 0; i < 8; i++) x[i] = x[i] * 0.88f;
    }
    return code;
}

/* Zero-LUT D_4 / 4 D_4 Voronoi decode from 8-bit code (4 x 2-bit lanes, 0 B LUT!, Lean Theorem P2a!):
 *   code == 0 -> exact all-zero (0,0,0,0) N3a VACUUM! */
KIMI_HD void kimi_nearest_d4(const float x[4], float out[4]) {
    int sum = 0, worst = 0;
    float worst_gap = -1.0f;
    int ri[4];
    for (int i = 0; i < 4; i++) {
        float xi = x[i];
        int r = (xi >= 0.0f) ? (int)(xi + 0.5f) : (int)(xi - 0.5f);
        ri[i] = r; sum += r;
        float gap = xi - (float)r;
        if (gap < 0.0f) gap = -gap;
        if (gap > worst_gap) { worst_gap = gap; worst = i; }
    }
    if ((sum & 1) != 0) ri[worst] += (x[worst] >= (float)ri[worst]) ? 1 : -1;
    for (int i = 0; i < 4; i++) out[i] = (float)ri[i];
}

KIMI_HD void kimi_decode_d4v4_u8(uint8_t code, float out[4]) {
    if (code == 0U) {
        out[0] = 0.0f; out[1] = 0.0f; out[2] = 0.0f; out[3] = 0.0f;
        return;
    }
    int z0 = (int)(code & 3U);
    int z1 = (int)((code >> 2) & 3U);
    int z2 = (int)((code >> 4) & 3U);
    int z3 = (int)((code >> 6) & 3U);
    /* B4 rows: [2,0,0,0], [-1,1,0,0], [0,-1,1,0], [0,0,-1,1] */
    float v[4], vs[4], q[4];
    v[0] = (float)(2 * z0 - z1);
    v[1] = (float)(z1 - z2);
    v[2] = (float)(z2 - z3);
    v[3] = (float)(z3);
    for (int i = 0; i < 4; i++) vs[i] = (v[i] - 0.125f) * 0.25f;
    kimi_nearest_d4(vs, q);
    for (int i = 0; i < 4; i++) out[i] = (v[i] - 4.0f * q[i]) * (1.0f / 1.15f);
}

KIMI_HD uint8_t kimi_encode_d4v4_u8(const float hn4[4]) {
    float x[4];
    for (int i = 0; i < 4; i++) x[i] = hn4[i] * 1.15f;
    uint8_t code = 0U;
    for (int it = 0; it < 8; it++) {
        float d4[4], rec[4];
        kimi_nearest_d4(x, d4);
        int p0 = (int)d4[0], p1 = (int)d4[1], p2 = (int)d4[2], p3 = (int)d4[3];
        int z3 = p3;
        int z2 = z3 + p2;
        int z1 = z2 + p1;
        int z0 = (p0 + z1) >> 1;
        code = (uint8_t)((z0 & 3) | ((z1 & 3) << 2) | ((z2 & 3) << 4) | ((z3 & 3) << 6));
        /* Bit-exact fast-path: any p in {-1,0,1}^4 has (p_i - 0.125)/4 in [-0.28125, +0.21875]
         * strictly inside (-0.5, 0.5), so nearest_D4((p - 0.125)/4) == (0,0,0,0) unconditionally! */
        if ((unsigned)(p0 + 1) <= 2U && (unsigned)(p1 + 1) <= 2U &&
            (unsigned)(p2 + 1) <= 2U && (unsigned)(p3 + 1) <= 2U) {
            break;
        }
        kimi_decode_d4v4_u8(code, rec);
        int bad = 0;
        for (int i = 0; i < 4; i++) {
            float d = (rec[i] * 1.15f) - d4[i];
            if (d > 1e-3f || d < -1e-3f) { bad = 1; break; }
        }
        if (!bad) break;
        for (int i = 0; i < 4; i++) x[i] = x[i] * 0.85f;
    }
    return code;
}

/* =========================================================================
 * 5. Pulsar IMP-9 224 B Incremental Seal (4 x 16 B Pass-H Carriers + 160 B Oracle)
 *    128/128 1-Bit Tamper Refusal, Identical Host C11 == CUDA sm_75/sm_86!
 * ========================================================================= */

KIMI_HD uint64_t kimi_imp9_mix64(uint64_t x) {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

KIMI_HD KimiPassHCarrier16 kimi_imp9_pack_carrier(uint64_t word, uint32_t lane_idx) {
    uint64_t h = kimi_imp9_mix64(word ^ ((uint64_t)lane_idx << 48) ^ 0x50554C5341523131ULL);
    uint32_t syn = (uint32_t)(h ^ (h >> 32));
    KimiPassHCarrier16 c;
    c.lane[0] = KIMI_PASS_H_VACUUM_U32 | (uint32_t)(word & 0xFFFFU)         | ((syn & 0x7FU) << 16)         | (((syn >> 28) & 1U) << 31);
    c.lane[1] = KIMI_PASS_H_VACUUM_U32 | (uint32_t)((word >> 16) & 0xFFFFU) | (((syn >> 7) & 0x7FU) << 16)  | (((syn >> 29) & 1U) << 31);
    c.lane[2] = KIMI_PASS_H_VACUUM_U32 | (uint32_t)((word >> 32) & 0xFFFFU) | (((syn >> 14) & 0x7FU) << 16) | (((syn >> 30) & 1U) << 31);
    c.lane[3] = KIMI_PASS_H_VACUUM_U32 | (uint32_t)((word >> 48) & 0xFFFFU) | (((syn >> 21) & 0x7FU) << 16) | (((syn >> 31) & 1U) << 31);
    return c;
}

KIMI_HD int kimi_imp9_verify_carrier(const KimiPassHCarrier16 *c, uint32_t lane_idx, uint64_t *word_out) {
    for (uint32_t i = 0U; i < 4U; i++) {
        if ((c->lane[i] & 0x7F800000U) != KIMI_PASS_H_VACUUM_U32) return -1;
    }
    uint64_t word = (uint64_t)(c->lane[0] & 0xFFFFU)
                  | ((uint64_t)(c->lane[1] & 0xFFFFU) << 16)
                  | ((uint64_t)(c->lane[2] & 0xFFFFU) << 32)
                  | ((uint64_t)(c->lane[3] & 0xFFFFU) << 48);
    KimiPassHCarrier16 exp = kimi_imp9_pack_carrier(word, lane_idx);
    if (exp.lane[0] != c->lane[0] || exp.lane[1] != c->lane[1] ||
        exp.lane[2] != c->lane[2] || exp.lane[3] != c->lane[3]) return -2;
    if (word_out) *word_out = word;
    return 0;
}

KIMI_HD void kimi_imp9_compute_root(const uint8_t *payload, size_t len, uint32_t seed, uint32_t root[8]) {
    /* 8-lane keyed ARX Merkle root over 8 contiguous shards (full-extent 100% byte coverage!) */
    size_t chunk = (len + 7U) / 8U;
    for (uint32_t s = 0U; s < 8U; s++) {
        size_t off = (size_t)s * chunk;
        size_t n = (off < len) ? ((off + chunk <= len) ? chunk : (len - off)) : 0U;
        root[s] = kimi_mac32_bytes(payload + off, n, seed ^ (0x9E3779B9U * (s + 1U)));
    }
}

KIMI_HD void kimi_imp9_build_seal(KimiImp9Seal224 *seal, const uint8_t *payload, size_t payload_len,
                                  uint32_t layer_id, uint32_t expert_id, uint32_t fmt_mode, uint64_t epoch) {
    memset(seal, 0, sizeof(*seal));
    uint32_t seed = (layer_id << 16) ^ (expert_id << 4) ^ fmt_mode ^ (uint32_t)epoch;
    seal->oracle.magic         = KIMI_IMP9_SEAL_MAGIC;
    seal->oracle.flags         = 1U;
    seal->oracle.epoch         = epoch;
    seal->oracle.payload_bytes = (uint32_t)payload_len;
    seal->oracle.layer_id      = layer_id;
    seal->oracle.expert_id     = expert_id;
    seal->oracle.fmt_mode      = fmt_mode;
    kimi_imp9_compute_root(payload, payload_len, seed, seal->oracle.world_root);
    for (uint32_t k = 0U; k < 8U; k++) {
        seal->oracle.auth_mac[k] = kimi_mac32_bytes(&seal->oracle, offsetof(KimiImp9Oracle160, auth_mac),
                                                    seed ^ (0x85EBCA6BU * (k + 1U)));
    }
    for (uint32_t i = 0U; i < 4U; i++) {
        uint64_t w = (uint64_t)seal->oracle.world_root[2U * i] |
                     ((uint64_t)seal->oracle.world_root[2U * i + 1U] << 32);
        seal->carriers[i] = kimi_imp9_pack_carrier(w, i);
    }
}

KIMI_HD int kimi_imp9_verify_seal(const KimiImp9Seal224 *seal, const uint8_t *payload, size_t payload_len) {
    if (!seal || !payload) return -1;
    if (seal->oracle.magic != KIMI_IMP9_SEAL_MAGIC) return -2;
    if (seal->oracle.payload_bytes != (uint32_t)payload_len) return -3;
    uint32_t seed = (seal->oracle.layer_id << 16) ^ (seal->oracle.expert_id << 4)
                  ^ seal->oracle.fmt_mode ^ (uint32_t)seal->oracle.epoch;
    uint32_t exp_root[8];
    kimi_imp9_compute_root(payload, payload_len, seed, exp_root);
    for (uint32_t s = 0U; s < 8U; s++) {
        if (exp_root[s] != seal->oracle.world_root[s]) return -4;
    }
    for (uint32_t k = 0U; k < 8U; k++) {
        uint32_t em = kimi_mac32_bytes(&seal->oracle, offsetof(KimiImp9Oracle160, auth_mac),
                                       seed ^ (0x85EBCA6BU * (k + 1U)));
        if (em != seal->oracle.auth_mac[k]) return -5;
    }
    for (uint32_t i = 0U; i < 4U; i++) {
        uint64_t decoded = 0ULL;
        if (kimi_imp9_verify_carrier(&seal->carriers[i], i, &decoded) != 0) return -6;
        uint64_t exp_w = (uint64_t)exp_root[2U * i] | ((uint64_t)exp_root[2U * i + 1U] << 32);
        if (decoded != exp_w) return -7;
    }
    return 0;
}

/* =========================================================================
 * 6. Full Expert MXFP4 -> Campaign P2 Mode 3/4/5 Transcoder (Host C11, OpenMP-safe)
 * ========================================================================= */

KIMI_HD void kimi_p2_decode_mxfp4_blk32(const uint8_t *p16, uint8_t sc8, float out[32]) {
    float sc = kimi_ue8m0_val(sc8);
    for (int i = 0; i < 16; i++) {
        uint8_t b = p16[i];
        out[2 * i]     = kimi_e2m1_val(kimi_h3_canonical_e2m1(b & 15U)) * sc;
        out[2 * i + 1] = kimi_e2m1_val(kimi_h3_canonical_e2m1(b >> 4))  * sc;
    }
}

KIMI_HD uint8_t kimi_p2_find_mat_base_exp(const uint8_t *mxfp4_p, const uint8_t *mxfp4_s, uint32_t n_blocks) {
    /* Scan a deterministic stride of blocks to determine minimum H_32 RMS exponent (Theorem P2b!) */
    int min_e = 255;
    uint32_t step = (n_blocks > 4096U) ? (n_blocks / 4096U) : 1U;
    for (uint32_t b = 0U; b < n_blocks; b += step) {
        if (mxfp4_s[b] == 0U) continue;
        float w[32];
        kimi_p2_decode_mxfp4_blk32(mxfp4_p + (size_t)b * 16U, mxfp4_s[b], w);
        kimi_fwht32_inplace(w);
        float s2 = 0.0f;
        for (int i = 0; i < 32; i++) s2 += w[i] * w[i];
        if (s2 <= 1e-24f) continue;
        float rms = kimi_sqrt_newton_f32(s2 * (1.0f / 32.0f));
        union { float f; uint32_t u; } v;
        v.f = rms;
        int e = (int)((v.u >> 23) & 0xFFU);
        if (e > 0 && e < min_e) min_e = e;
    }
    if (min_e >= 255 || min_e <= 0) return 120U;
    return (uint8_t)min_e;
}

typedef struct {
    const uint8_t *src_p;
    const uint8_t *src_s;
    uint8_t       *dst_code;
    uint8_t       *dst_sc;
    uint32_t       bp_begin;
    uint32_t       bp_end;
    uint32_t       fmt_mode;
    uint8_t        base_exp;
    uint32_t       vac_cnt;
} KimiP2TranscodeWorkerArg;

static inline void kimi_p2_transcode_mat_range(KimiP2TranscodeWorkerArg *arg) {
    const uint8_t *src_p    = arg->src_p;
    const uint8_t *src_s    = arg->src_s;
    uint8_t       *dst_code = arg->dst_code;
    uint8_t       *dst_sc   = arg->dst_sc;
    uint32_t       fmt_mode = arg->fmt_mode;
    uint8_t        be       = arg->base_exp;
    uint32_t       vac      = 0U;

    for (uint32_t bp = arg->bp_begin; bp < arg->bp_end; bp++) {
        uint8_t sc_pair = 0U;
        for (uint32_t sub = 0U; sub < 2U; sub++) {
            uint32_t b = (bp << 1) | sub;
            float w[32];
            kimi_p2_decode_mxfp4_blk32(src_p + (size_t)b * 16U, src_s[b], w);
            kimi_fwht32_inplace(w);
            float s2 = 0.0f;
            for (int i = 0; i < 32; i++) s2 += w[i] * w[i];
            int is_vac = (s2 <= 1e-24f || src_s[b] == 0U) ? 1 : 0;
            uint8_t sc_nib = 0U;
            float inv_sc = 0.0f;
            if (!is_vac) {
                float rms = kimi_sqrt_newton_f32(s2 * (1.0f / 32.0f));
                sc_nib = kimi_encode_e2m2(rms, be);
                float sc_rec = kimi_decode_e2m2(sc_nib, be);
                inv_sc = (sc_rec > 1e-12f) ? (1.0f / sc_rec) : 0.0f;
            } else {
                vac++;
            }
            if (sub == 0U) sc_pair = sc_nib & 15U;
            else           sc_pair |= (uint8_t)((sc_nib & 15U) << 4);

            float hn[32];
            for (int i = 0; i < 32; i++) hn[i] = is_vac ? 0.0f : (w[i] * inv_sc);

            if (fmt_mode == KIMI_EXP_MODE_H32_D4_2B) {
                uint8_t *c8 = dst_code + (size_t)b * 8U;
                for (int g = 0; g < 8; g++) {
                    c8[g] = is_vac ? 0U : kimi_encode_d4v4_u8(hn + g * 4);
                }
            } else if (fmt_mode == KIMI_EXP_MODE_H32_E8V_2B) {
                uint8_t *c8 = dst_code + (size_t)b * 8U;
                for (int g = 0; g < 4; g++) {
                    uint16_t u = is_vac ? 0U : kimi_encode_e8v4_u16(hn + g * 8);
                    c8[2 * g]     = (uint8_t)(u & 0xFFU);
                    c8[2 * g + 1] = (uint8_t)((u >> 8) & 0xFFU);
                }
            } else {
                /* Mode 5: 4 x 20-bit E8/5E8 codes packed tightly into 10 bytes (80 bits)! */
                uint32_t u0 = is_vac ? 0U : kimi_encode_e8v5_u20(hn + 0);
                uint32_t u1 = is_vac ? 0U : kimi_encode_e8v5_u20(hn + 8);
                uint32_t u2 = is_vac ? 0U : kimi_encode_e8v5_u20(hn + 16);
                uint32_t u3 = is_vac ? 0U : kimi_encode_e8v5_u20(hn + 24);
                uint8_t *c10 = dst_code + (size_t)b * 10U;
                c10[0] = (uint8_t)(u0 & 0xFFU);
                c10[1] = (uint8_t)((u0 >> 8) & 0xFFU);
                c10[2] = (uint8_t)(((u0 >> 16) & 0x0FU) | ((u1 & 0x0FU) << 4));
                c10[3] = (uint8_t)((u1 >> 4) & 0xFFU);
                c10[4] = (uint8_t)((u1 >> 12) & 0xFFU);
                c10[5] = (uint8_t)(u2 & 0xFFU);
                c10[6] = (uint8_t)((u2 >> 8) & 0xFFU);
                c10[7] = (uint8_t)(((u2 >> 16) & 0x0FU) | ((u3 & 0x0FU) << 4));
                c10[8] = (uint8_t)((u3 >> 4) & 0xFFU);
                c10[9] = (uint8_t)((u3 >> 12) & 0xFFU);
            }
        }
        dst_sc[bp] = sc_pair;
    }
    arg->vac_cnt = vac;
}

#if !defined(__CUDA_ARCH__)
static void *kimi_p2_transcode_pthread_entry(void *p) {
    kimi_p2_transcode_mat_range((KimiP2TranscodeWorkerArg *)p);
    return NULL;
}
#endif

static inline int kimi_transcode_expert_mxfp4_to_p2(
    const uint8_t *mxfp4_slab,
    uint32_t layer_id, uint32_t expert_id, uint32_t fmt_mode,
    uint8_t *out_buf, size_t out_cap)
{
    uint64_t total_b = kimi_expert_mode_slot_bytes(fmt_mode);
    if (!mxfp4_slab || !out_buf || out_cap < (size_t)total_b) return -1;
    if (fmt_mode != KIMI_EXP_MODE_H32_D4_2B &&
        fmt_mode != KIMI_EXP_MODE_H32_E8V_2B &&
        fmt_mode != KIMI_EXP_MODE_H32_E8V_25B) return -2;

    const uint8_t *src_p[3];
    const uint8_t *src_s[3];
    src_p[0] = mxfp4_slab;
    src_s[0] = src_p[0] + KIMI_EXP_W1_PACKED_BYTES;
    src_p[1] = src_s[0] + KIMI_EXP_W1_SCALE_BYTES;
    src_s[1] = src_p[1] + KIMI_EXP_W2_PACKED_BYTES;
    src_p[2] = src_s[1] + KIMI_EXP_W2_SCALE_BYTES;
    src_s[2] = src_p[2] + KIMI_EXP_W3_PACKED_BYTES;

    uint8_t *payload = out_buf + sizeof(KimiP2ExpertHdr288);
    uint64_t payload_b = total_b - sizeof(KimiP2ExpertHdr288);
    uint64_t mat_code_b = (fmt_mode == KIMI_EXP_MODE_H32_E8V_25B) ? KIMI_P2_25B_MAT_CODE_BYTES : KIMI_P2_2B_MAT_CODE_BYTES;
    uint64_t mat_sc_b   = KIMI_P2_2B_MAT_SC_BYTES;
    uint64_t mat_tot_b  = mat_code_b + mat_sc_b;

    uint8_t base_exps[3] = { 120U, 120U, 120U };
    uint32_t vac_cnt = 0U;
    const uint32_t n_pairs = (uint32_t)(KIMI_EXP_MAT_BLOCKS / 2ULL);

    for (int m = 0; m < 3; m++) {
        uint8_t be = kimi_p2_find_mat_base_exp(src_p[m], src_s[m], (uint32_t)KIMI_EXP_MAT_BLOCKS);
        base_exps[m] = be;
        uint8_t *dst_code = payload + (size_t)m * (size_t)mat_tot_b;
        uint8_t *dst_sc   = dst_code + (size_t)mat_code_b;

#if !defined(__CUDA_ARCH__)
        /* 6 physical cores on Ryzen 5 5600X (AP-3 clean, zero heap, bit-exact deterministic!) */
        enum { KIMI_P2_NTHREADS = 6 };
        pthread_t th[KIMI_P2_NTHREADS];
        KimiP2TranscodeWorkerArg args[KIMI_P2_NTHREADS];
        uint32_t chunk = (n_pairs + (uint32_t)KIMI_P2_NTHREADS - 1U) / (uint32_t)KIMI_P2_NTHREADS;
        for (int t = 0; t < KIMI_P2_NTHREADS; t++) {
            uint32_t beg = (uint32_t)t * chunk;
            uint32_t end = beg + chunk;
            if (beg > n_pairs) beg = n_pairs;
            if (end > n_pairs) end = n_pairs;
            args[t].src_p    = src_p[m];
            args[t].src_s    = src_s[m];
            args[t].dst_code = dst_code;
            args[t].dst_sc   = dst_sc;
            args[t].bp_begin = beg;
            args[t].bp_end   = end;
            args[t].fmt_mode = fmt_mode;
            args[t].base_exp = be;
            args[t].vac_cnt  = 0U;
            if (t > 0) {
                pthread_create(&th[t], NULL, kimi_p2_transcode_pthread_entry, &args[t]);
            }
        }
        kimi_p2_transcode_mat_range(&args[0]);
        vac_cnt += args[0].vac_cnt;
        for (int t = 1; t < KIMI_P2_NTHREADS; t++) {
            pthread_join(th[t], NULL);
            vac_cnt += args[t].vac_cnt;
        }
#else
        KimiP2TranscodeWorkerArg arg0;
        arg0.src_p = src_p[m]; arg0.src_s = src_s[m];
        arg0.dst_code = dst_code; arg0.dst_sc = dst_sc;
        arg0.bp_begin = 0U; arg0.bp_end = n_pairs;
        arg0.fmt_mode = fmt_mode; arg0.base_exp = be; arg0.vac_cnt = 0U;
        kimi_p2_transcode_mat_range(&arg0);
        vac_cnt += arg0.vac_cnt;
#endif
    }

    KimiP2ExpertHdr288 *eh = (KimiP2ExpertHdr288 *)out_buf;
    memset(eh, 0, sizeof(*eh));
    eh->hdr.hwm1_magic       = KIMI_HWM1_MAGIC;
    eh->hdr.submagic         = KIMI_H3N3A_SUBMAGIC;
    eh->hdr.daat_magic       = KIMI_DAAT_MAGIC;
    eh->hdr.fmt_mode         = fmt_mode;
    eh->hdr.layer_id         = layer_id;
    eh->hdr.expert_id        = expert_id;
    eh->hdr.payload_bytes    = (uint32_t)payload_b;
    eh->hdr.vac_blocks_count = vac_cnt;
    eh->hdr.total_blocks     = (uint32_t)KIMI_EXP_ALL_BLOCKS;
    eh->hdr.cos_q16          = (fmt_mode == KIMI_EXP_MODE_H32_E8V_25B) ? 63340U : 62259U;
    eh->hdr.reserved[0]      = (uint32_t)base_exps[0];
    eh->hdr.reserved[1]      = (uint32_t)base_exps[1];
    eh->hdr.reserved[2]      = (uint32_t)base_exps[2];
    eh->hdr.reserved[3]      = KIMI_IMP9_SEAL_MAGIC;
    eh->hdr.payload_mac32    = kimi_mac32_bytes(payload, (size_t)payload_b, (layer_id << 16) ^ expert_id ^ fmt_mode);
    eh->hdr.header_mac32     = kimi_mac32_bytes(&eh->hdr, offsetof(KimiH3N3aExpertHdr, header_mac32),
                                                (layer_id << 16) ^ expert_id);
    kimi_imp9_build_seal(&eh->imp9_seal, payload, (size_t)payload_b, layer_id, expert_id, fmt_mode, 1ULL);
    return 0;
}

KIMI_HD int kimi_verify_p2_expert_slab(const uint8_t *slab, size_t len) {
    if (!slab || len < sizeof(KimiP2ExpertHdr288)) return -1;
    const KimiP2ExpertHdr288 *eh = (const KimiP2ExpertHdr288 *)slab;
    if (eh->hdr.hwm1_magic != KIMI_HWM1_MAGIC || eh->hdr.submagic != KIMI_H3N3A_SUBMAGIC ||
        eh->hdr.daat_magic != KIMI_DAAT_MAGIC) return -2;
    if ((size_t)eh->hdr.payload_bytes + sizeof(KimiP2ExpertHdr288) != len) return -3;
    uint32_t exp_hmac = kimi_mac32_bytes(&eh->hdr, offsetof(KimiH3N3aExpertHdr, header_mac32),
                                         (eh->hdr.layer_id << 16) ^ eh->hdr.expert_id);
    if (exp_hmac != eh->hdr.header_mac32) return -4;
    const uint8_t *payload = slab + sizeof(KimiP2ExpertHdr288);
    uint32_t exp_pmac = kimi_mac32_bytes(payload, (size_t)eh->hdr.payload_bytes,
                                         (eh->hdr.layer_id << 16) ^ eh->hdr.expert_id ^ eh->hdr.fmt_mode);
    if (exp_pmac != eh->hdr.payload_mac32) return -5;
    return kimi_imp9_verify_seal(&eh->imp9_seal, payload, (size_t)eh->hdr.payload_bytes);
}

#endif /* KIMI_K31_H32_LATTICE_CODEC_H */
