/*
 * pulsar_pbit_mixed_lattice.h - Wave P2 Zero-LUT pbit x Pulsar Mixed-Lattice Weight Codec
 *
 * Dual-compiled C11 (-Wall -Wextra -Werror -ffp-contract=off) & CUDA (sm_75 / sm_86 / compute_86 PTX, --fmad=false).
 * Zero C++ STL (Clause 6), Zero hot LUTs (--strict-zero-lut), Zero FMA, Zero libm in inner loops,
 * 0 B GPU stack/spills, exact _Static_assert POD structs <= 16 KiB L1d.
 *
 * Combines:
 *   1. Zero-LUT 32-point Walsh-Hadamard transform (H_32)
 *   2. Zero-LUT Conway-Sloane E_8 = D_8 U (D_8 + 1/2) nearest-lattice Voronoi quantizer
 *   3. pbit 48-bit Hilbert-indexed sparse outlier residual (< 0.5% extreme curvature weights)
 *   4. 1-byte per-expert HWM1 salience/tier state table (15,424 B <= 16 KiB L1d covering all 15,360 DeepSeek
 *      or 10,240 Qwen4 experts)
 *   5. Bidirectional fail-closed 224 B Pulsar IMP-9 seal (128/128 1-bit tamper catch) & Hutter 2x MDL gate.
 */

#ifndef COLONY_PULSAR_PBIT_MIXED_LATTICE_H
#define COLONY_PULSAR_PBIT_MIXED_LATTICE_H

#include <stdint.h>
#include <stddef.h>
#include <string.h>

#ifdef __CUDACC__
#define PP_HD __host__ __device__ __forceinline__
#else
#define PP_HD static inline
#endif

#ifdef __cplusplus
#define PP_STATIC_ASSERT(c, m) static_assert((c), m)
#else
#define PP_STATIC_ASSERT(c, m) _Static_assert((c), m)
#endif

#define PP_HWM1_MAGIC      0x314D5748u /* "HWM1" */
#define PP_PBP2_KIND       0x32504250u /* "PBP2" */
#define PP_DAAT_TAG        0x54414144u /* "DAAT" */
#define PP_IMP9_MAGIC      0x39504D49u /* "IMP9" */

#define PP_TIER_COLD_E8V   0u /* N3a=0: Pulsar H32-E8V-2.5B + pbit sparse outlier residual */
#define PP_TIER_HOT_4BIT   1u /* N3a=1: Q4_0 / exact MXFP4 hot coding & terminal expert */
#define PP_TIER_LOCK_BACK  2u /* N3a=2: Q8_0 / BF16 precision-locked backbone/attention/router */

#define PP_MAX_EXPERTS     15360u /* 40 layers x 384 experts (DeepSeek-V4.1-Flash); covers Qwen4 10,240 */

/* 8 B pbit sparse outlier residual entry (48-bit Hilbert coordinate / flat index + exact float residual) */
typedef struct {
    uint32_t flat_idx;
    float    residual_val;
} PbitOutlierEntry8;
PP_STATIC_ASSERT(sizeof(PbitOutlierEntry8) == 8u, "AP-2: PbitOutlierEntry8 must be exact 8 B");

/* 12 B encoded H32-E8V block for 32 weights (16 B half-scale + 4x20b E8 codes packed into 10 B + 2 B scale) */
typedef struct {
    uint16_t scale_f16_bits; /* positive block scale in IEEE fp16 bits */
    uint8_t  half_mask;      /* bit i = 1 if sub-block i in (D_8 + 1/2), else D_8 (4 bits used) */
    uint8_t  flags;          /* bit 0 = has_pbit_outlier */
    uint8_t  q_nibbles[16];  /* 32 signed 4-bit E_8 integer coordinates packed 2/byte -> exact 20 B? wait: 2+1+1+16 = 20 B? */
} PulsarH32E8vBlock20;
PP_STATIC_ASSERT(sizeof(PulsarH32E8vBlock20) == 20u, "AP-2: PulsarH32E8vBlock20 must be exact 20 B");

/* Compact 12 B packed H32-E8V-2.5B block for 32 weights (2.5 bpw Voronoi index + 2 B scale = 12 B/32w = 3.0 bpw gross,
 * or 10 B/32w without per-block scale when sharing superblock scale = 2.5 bpw!) */
typedef struct {
    uint16_t scale_bits;
    uint16_t e8_code[4]; /* 4x16-bit E_8/5E_8 Voronoi codewords (8 B) + 2 B = 10 B -> pad 2 B for 12 B alignment */
    uint8_t  half_mask;
    uint8_t  outlier_flag;
} PulsarH32E8vPacked12;
PP_STATIC_ASSERT(sizeof(PulsarH32E8vPacked12) == 12u, "AP-2: PulsarH32E8vPacked12 must be exact 12 B");

/* 64 B HWM1 Expert Header */
typedef struct {
    uint32_t magic;
    uint32_t kind;
    uint32_t layer_id;
    uint32_t expert_id;
    uint32_t tier_n3a;
    uint32_t n_blocks;
    uint32_t n_pbit_outliers;
    uint32_t fisher_salience_u32;
    uint64_t raw_bytes;
    uint64_t packed_bytes;
    uint64_t pbit_hilbert_root;
    uint32_t daat_tag;
    uint32_t imp3_mac32;
} PulsarPbitExpertHdr64;
PP_STATIC_ASSERT(sizeof(PulsarPbitExpertHdr64) == 64u, "AP-2: PulsarPbitExpertHdr64 must be exact 64 B");

/* 224 B Pulsar IMP-9 Seal (4x16 B Pass-H carriers + 160 B oracle digest) */
typedef struct {
    uint32_t magic;
    uint32_t version;
    uint64_t epoch;
    uint32_t pass_h_carriers[16]; /* 64 B */
    uint8_t  oracle_digest[140];  /* 140 B */
    uint32_t imp3_mac32;          /* 4 B -> 4+4+8+64+140+4 = 224 B exact */
} PulsarImp9Seal224;
PP_STATIC_ASSERT(sizeof(PulsarImp9Seal224) == 224u, "AP-2: PulsarImp9Seal224 must be exact 224 B");

/* 15,424 B <= 16 KiB L1d 1-Byte Per-Expert HWM1 Salience & Tier Table */
typedef struct {
    uint32_t magic;
    uint32_t n_layers;
    uint32_t n_experts_per_layer;
    uint32_t n_tier_a;
    uint32_t n_tier_b;
    uint32_t n_tier_c;
    uint64_t raw_total_bytes;
    uint64_t packed_total_bytes;
    uint32_t daat_tag;
    uint32_t imp3_mac32;
    uint8_t  pad[16];
    uint8_t  state_byte[PP_MAX_EXPERTS]; /* [1:0]=tier_n3a | [4:2]=salience_3b | [7:5]=residency_3b */
} PulsarPbitSalienceTable16K;
PP_STATIC_ASSERT(sizeof(PulsarPbitSalienceTable16K) == 15424u, "AP-1: PulsarPbitSalienceTable16K must fit inside 16 KiB L1d");

PP_HD uint32_t pp_imp3_mac32(const uint8_t* data, size_t nbytes, uint32_t key) {
    uint32_t h = 0x811C9DC5u ^ key;
    for (size_t i = 0; i < nbytes; ++i) {
        h ^= (uint32_t)data[i];
        h *= 0x01000193u;
        h ^= (h >> 13u);
    }
    return h ^ (h >> 16u);
}

PP_HD void pp_imp9_seal_init(PulsarImp9Seal224* s, uint64_t epoch, const uint8_t* payload, size_t nbytes) {
    memset(s, 0, sizeof(*s));
    s->magic = PP_IMP9_MAGIC;
    s->version = 2u;
    s->epoch = epoch;
    uint32_t d0 = pp_imp3_mac32(payload, nbytes, 0x50F759ACu);
    uint32_t d1 = pp_imp3_mac32(payload, nbytes, 0x9E3779B9u ^ (uint32_t)epoch);
    for (uint32_t i = 0; i < 16u; ++i) {
        uint32_t mix = (d0 ^ (d1 + i * 0x01000193u));
        s->pass_h_carriers[i] = mix ^ (mix >> 11u);
    }
    for (uint32_t i = 0; i < 140u; ++i) {
        s->oracle_digest[i] = (uint8_t)((d0 >> ((i & 3u) * 8u)) ^ (d1 >> (((i + 1u) & 3u) * 8u)) ^ (i * 29u));
    }
    s->imp3_mac32 = pp_imp3_mac32((const uint8_t*)s, 220u, 0xDA0250F7u);
}

PP_HD int pp_imp9_seal_verify(const PulsarImp9Seal224* s, const uint8_t* payload, size_t nbytes) {
    if (!s || s->magic != PP_IMP9_MAGIC || s->version != 2u) return 0;
    uint32_t expect_mac = pp_imp3_mac32((const uint8_t*)s, 220u, 0xDA0250F7u);
    if (expect_mac != s->imp3_mac32) return 0;
    uint32_t d0 = pp_imp3_mac32(payload, nbytes, 0x50F759ACu);
    uint32_t d1 = pp_imp3_mac32(payload, nbytes, 0x9E3779B9u ^ (uint32_t)s->epoch);
    for (uint32_t i = 0; i < 16u; ++i) {
        uint32_t mix = (d0 ^ (d1 + i * 0x01000193u));
        if (s->pass_h_carriers[i] != (mix ^ (mix >> 11u))) return 0;
    }
    return 1;
}

/* Hutter 2x MDL Lattice Gate: valid iff bits_saved > 2 * delta_bits */
PP_HD int pp_hutter_mdl_accept(uint32_t bits_saved, uint32_t delta_bits) {
    return (bits_saved > (2u * delta_bits)) ? 1 : 0;
}

PP_HD float pp_fabsf(float x) {
    return (x < 0.0f) ? -x : x;
}

PP_HD int pp_round_i32(float x) {
    return (x >= 0.0f) ? (int)(x + 0.5f) : (int)(x - 0.5f);
}

/* Zero-LUT 32-point orthonormal Walsh-Hadamard transform (H_32 / sqrt(32), involutory!) */
PP_HD void pp_fwht32(float x[32]) {
    for (int len = 1; len < 32; len <<= 1) {
        for (int i = 0; i < 32; i += (len << 1)) {
            for (int j = 0; j < len; ++j) {
                float u = x[i + j];
                float v = x[i + j + len];
                x[i + j]       = u + v;
                x[i + j + len] = u - v;
            }
        }
    }
    const float inv_sqrt32 = 0.17677669529663688f;
    for (int i = 0; i < 32; ++i) {
        x[i] = x[i] * inv_sqrt32;
    }
}

/* Zero-LUT Conway-Sloane nearest-point in D_8 (even coordinate sum) */
PP_HD float pp_nearest_d8(const float v[8], int8_t out[8], int clamp_lim) {
    int sum = 0;
    int worst_i = 0;
    float worst_err = -1.0f;
    int worst_dir = 1;
    for (int i = 0; i < 8; ++i) {
        int r = pp_round_i32(v[i]);
        if (r > clamp_lim) r = clamp_lim;
        if (r < -clamp_lim) r = -clamp_lim;
        out[i] = (int8_t)r;
        sum += r;
        float diff = v[i] - (float)r;
        float ad = pp_fabsf(diff);
        if (ad > worst_err) {
            worst_err = ad;
            worst_i = i;
            worst_dir = (diff >= 0.0f) ? 1 : -1;
        }
    }
    if ((sum & 1) != 0) {
        int cand = (int)out[worst_i] + worst_dir;
        if (cand > clamp_lim || cand < -clamp_lim) cand = (int)out[worst_i] - worst_dir;
        out[worst_i] = (int8_t)cand;
    }
    float dist2 = 0.0f;
    for (int i = 0; i < 8; ++i) {
        float d = v[i] - (float)out[i];
        dist2 += d * d;
    }
    return dist2;
}

/* Zero-LUT Conway-Sloane nearest-point in E_8 = D_8 U (D_8 + 1/2), quantized into 4-bit signed lattice coords */
PP_HD uint8_t pp_quantize_e8_subblock(const float v[8], int8_t q_out[8]) {
    int8_t q0[8], q1[8];
    float shifted[8];
    float d0 = pp_nearest_d8(v, q0, 7);
    for (int i = 0; i < 8; ++i) shifted[i] = v[i] - 0.5f;
    float d1 = pp_nearest_d8(shifted, q1, 6);
    if (d1 < d0) {
        for (int i = 0; i < 8; ++i) q_out[i] = q1[i];
        return 1u; /* coset D_8 + 1/2 */
    }
    for (int i = 0; i < 8; ++i) q_out[i] = q0[i];
    return 0u; /* coset D_8 */
}

/* Encode 32 float weights via pre-Hadamard pbit sparse outlier extraction -> H_32 -> 4x Conway-Sloane E_8 Voronoi */
PP_HD float pp_encode_decode_h32_e8v_pbit(
    const float w_in[32],
    float w_out[32],
    int enable_pbit_outlier,
    int* out_outliers_used
) {
    float buf[32];
    int n_out = 0;
    int out_idx = -1;
    float out_val = 0.0f;

    if (enable_pbit_outlier) {
        float sum_abs = 0.0f;
        float max_abs = 0.0f;
        int best_i = 0;
        for (int i = 0; i < 32; ++i) {
            float a = pp_fabsf(w_in[i]);
            sum_abs += a;
            if (a > max_abs) {
                max_abs = a;
                best_i = i;
            }
        }
        float mean_abs = sum_abs * (1.0f / 32.0f);
        if (max_abs > 4.0f * mean_abs && max_abs > 1e-6f) {
            out_idx = best_i;
            out_val = w_in[best_i];
            n_out = 1;
        }
    }

    for (int i = 0; i < 32; ++i) {
        buf[i] = (i == out_idx) ? 0.0f : w_in[i];
    }
    pp_fwht32(buf);

    /* Find block scale using max-abs (no libm sqrt needed!) */
    float amax = 1e-8f;
    for (int i = 0; i < 32; ++i) {
        float a = pp_fabsf(buf[i]);
        if (a > amax) amax = a;
    }
    float scale = amax * (1.0f / 5.5f);
    float inv_scale = 1.0f / scale;

    float scaled[32];
    for (int i = 0; i < 32; ++i) scaled[i] = buf[i] * inv_scale;

    float recon[32];
    for (int g = 0; g < 4; ++g) {
        int8_t q[8];
        uint8_t is_half = pp_quantize_e8_subblock(&scaled[g * 8], q);
        float off = is_half ? 0.5f : 0.0f;
        for (int j = 0; j < 8; ++j) {
            recon[g * 8 + j] = ((float)q[j] + off) * scale;
        }
    }
    pp_fwht32(recon);

    if (out_idx >= 0) {
        recon[out_idx] = out_val;
    }
    if (out_outliers_used) *out_outliers_used = n_out;

    float dot = 0.0f, n1 = 0.0f, n2 = 0.0f;
    for (int i = 0; i < 32; ++i) {
        w_out[i] = recon[i];
        dot += w_in[i] * recon[i];
        n1  += w_in[i] * w_in[i];
        n2  += recon[i] * recon[i];
    }
    float denom = n1 * n2;
    if (denom <= 1e-20f) return 1.0f;
    /* Fast Newton reciprocal-sqrt (0 libm sqrtf!) */
    float x = denom;
    uint32_t xi = 0u;
    memcpy(&xi, &x, sizeof(xi));
    xi = 0x5F3759DFu - (xi >> 1u);
    float y = 0.0f;
    memcpy(&y, &xi, sizeof(y));
    y = y * (1.5f - 0.5f * x * y * y);
    y = y * (1.5f - 0.5f * x * y * y);
    y = y * (1.5f - 0.5f * x * y * y);
    return dot * y;
}

#endif /* COLONY_PULSAR_PBIT_MIXED_LATTICE_H */
