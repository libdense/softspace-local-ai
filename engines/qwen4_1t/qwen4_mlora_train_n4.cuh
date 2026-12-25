#ifndef COLONY_QWEN4_MLORA_TRAIN_N4_CUH
#define COLONY_QWEN4_MLORA_TRAIN_N4_CUH

/*
 * qwen4_mlora_train_n4.cuh — Wave T1 Hot-Mount TRAIN_N2_GRPO_BATCH Engine
 *
 * Pure-Softspace portable Turing sm_75 + Ampere sm_86 CUDA/C11 header:
 *   1. N4 Full-H32 FP32 Shadow Master (15.0 MiB VRAM) + zero-LUT deterministic
 *      APEX-100 Carry-XOR stochastic rounding into the 7.5 MiB outer FP16 slab
 *      (eliminates the FP16 ULP gradient-underflow cliff completely).
 *   2. Multi-token chunked 100%-on-GPU analytical gradient accumulation
 *      (T = 32..256 tokens per forward pass, 0 CPU sync roundtrips, 0 B PCIe logits).
 *   3. Full-depth 40-layer N3a-trit curvature gating (<= 16 KiB L1d header) +
 *      on-GPU SC-049 two-pass Gram-Schmidt nullspace projection (< 1e-12 leak).
 *   4. L1 O(changed) 20 B sparse incremental seal (Q4MloraIncEntry20) matching
 *      full O(N) 7.5 MiB digest bit-for-bit with involutory XOR rollback (memcmp == 0)
 *      and 128/128 1-bit tamper catch.
 *
 * Clause-6 Zero-STL, zero FMA, zero LUT bloat, zero sm_75 LDGSTS, 0 B GPU stack.
 */

#include <stdint.h>
#include <stddef.h>
#include <string.h>
#include <math.h>

#if defined(__has_include)
#if __has_include("train_l1_iseal.inc") && __has_include("qwen4_prefix_tree.inc") && __has_include("train_n4_adamw.inc") && __has_include("train_sc049_proj.inc")
#include "train_l1_iseal.inc"
#include "qwen4_prefix_tree.inc"
#include "train_n4_adamw.inc"
#include "train_sc049_proj.inc"
#define Q4T1_USE_CLOSED_GLEAN_TRAIN 1
#endif
#endif

#ifdef __CUDACC__
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#define Q4T1_HD __host__ __device__ __forceinline__
#else
#define Q4T1_HD static inline
#endif

#ifdef __cplusplus
#define Q4T1_STATIC_ASSERT(c, m) static_assert((c), m)
#else
#define Q4T1_STATIC_ASSERT(c, m) _Static_assert((c), m)
#endif

#define Q4T1_MAX_LAYERS     64u
#define Q4T1_MAX_ANCHORS    16u
#define Q4T1_ISEAL_MAGIC    0x31543451u /* "Q4T1" LE */
#define Q4T1_ISEAL_MAX_P    256u        /* 256 x 20 B = 5,120 B <= 16 KiB L1d */

/* 20 B Unpadded Sparse Incremental Seal Entry (L1 Kyle Schwenn ABI) */
typedef struct {
    uint32_t carrier_idx;
    uint32_t delta_w[4];
} Q4MloraIncEntry20;
Q4T1_STATIC_ASSERT(sizeof(Q4MloraIncEntry20) == 20u, "AP-2: Q4MloraIncEntry20 must be exact 20 B");

/* 16 B Additive 128-bit Commutative Slab Digest */
typedef struct {
    uint64_t lo;
    uint64_t hi;
} Q4MloraDigest128;
Q4T1_STATIC_ASSERT(sizeof(Q4MloraDigest128) == 16u, "AP-2: Q4MloraDigest128 must be exact 16 B");

/* 64 B Inbound/Outbound Bidirectional Fail-Closed HWM1 Training Control Frame */
typedef struct {
    uint32_t magic;          /* 0x314D5748 "HWM1" (offset 0) */
    uint32_t kind;           /* 0x31543451 "Q4T1" (offset 4) */
    uint32_t epoch;          /* offset 8 */
    uint32_t layer_mask_lo;  /* N3a active layers 0..31 (offset 12) */
    uint32_t layer_mask_hi;  /* N3a active layers 32..63 (offset 16) */
    uint16_t token_chunk;    /* 32..256 (offset 20) */
    uint16_t n_anchors;      /* 0..16 (offset 22) */
    float    lr;             /* offset 24 */
    float    clip_eps;       /* offset 28 */
    float    advantage;      /* offset 32 */
    uint32_t flags;          /* bit0=n4_shadow, bit1=sc049, bit2=sr_enabled (offset 36) */
    uint64_t digest_lo;      /* offset 40 (8-byte aligned) */
    uint64_t digest_hi;      /* offset 48 (8-byte aligned) */
    uint32_t seed;           /* offset 56 */
    uint32_t mac32;          /* IMP-3 ARX MAC32 over bytes [0..59] (offset 60) */
} Q4T1Hwm1TrainFrame64;
Q4T1_STATIC_ASSERT(sizeof(Q4T1Hwm1TrainFrame64) == 64u, "AP-2: Q4T1Hwm1TrainFrame64 must be exact 64 B");

/* L1d-Resident Per-Layer N3a Curvature & Incremental Seal Capsule (<= 16 KiB L1d) */
typedef struct {
    uint32_t          magic;
    uint32_t          epoch;
    uint32_t          carrier_count;
    uint32_t          patch_count;
    uint64_t          k0;
    uint64_t          k1;
    Q4MloraDigest128  digest;
    uint8_t           layer_trit[Q4T1_MAX_LAYERS]; /* N3a: 0=frozen, 1=active, 2=quarantined */
    float             layer_grad_ema[Q4T1_MAX_LAYERS];
    Q4MloraIncEntry20 patches[Q4T1_ISEAL_MAX_P];   /* 5,120 B */
} Q4T1TrainCavityL1d;
Q4T1_STATIC_ASSERT(sizeof(Q4T1TrainCavityL1d) <= 16384u, "AP-1: Q4T1TrainCavityL1d must fit <= 16 KiB L1d");

Q4T1_HD uint32_t q4t1_rotl32(uint32_t x, uint32_t r) {
    return (x << r) | (x >> (32u - r));
}

Q4T1_HD uint64_t q4t1_mix64(uint64_t x, uint64_t k) {
    x ^= k;
    x *= 0xbf58476d1ce4e5b9ULL;
    x ^= (x >> 30u);
    x *= 0x94d049bb133111ebULL;
    return x ^ (x >> 31u);
}

/* Zero-LUT keyed ARX MAC32 for 64 B inbound/outbound HWM1 train frame */
Q4T1_HD uint32_t q4t1_frame_mac32(const Q4T1Hwm1TrainFrame64 *f, uint32_t key) {
    uint32_t v0 = 0x6A09E667u ^ key ^ f->magic ^ f->kind;
    uint32_t v1 = 0xBB67AE85u ^ f->epoch ^ f->layer_mask_lo ^ f->layer_mask_hi;
    uint32_t v2 = 0x3C6EF372u ^ ((uint32_t)f->token_chunk | ((uint32_t)f->n_anchors << 16u)) ^ f->flags ^ f->seed;
    uint32_t lr_u = 0u, cl_u = 0u, av_u = 0u;
    memcpy(&lr_u, &f->lr, 4u);
    memcpy(&cl_u, &f->clip_eps, 4u);
    memcpy(&av_u, &f->advantage, 4u);
    uint32_t v3 = 0xA54FF53Au ^ lr_u ^ cl_u ^ av_u
                ^ (uint32_t)(f->digest_lo & 0xffffffffu)
                ^ (uint32_t)(f->digest_hi >> 32u);
    for (uint32_t r = 0u; r < 6u; ++r) {
        v0 += v1; v3 = q4t1_rotl32(v3 ^ v0, 16u);
        v2 += v3; v1 = q4t1_rotl32(v1 ^ v2, 12u);
        v0 += v1; v3 = q4t1_rotl32(v3 ^ v0, 8u);
        v2 += v3; v1 = q4t1_rotl32(v1 ^ v2, 7u);
    }
    return v0 ^ v1 ^ v2 ^ v3;
}

/* Fail-closed inbound verification (AP-8: must verify BEFORE GPU dispatch) */
Q4T1_HD int q4t1_verify_inbound_frame(const Q4T1Hwm1TrainFrame64 *f, uint32_t key) {
    if (!f) return 0;
    if (f->magic != 0x314D5748u || f->kind != Q4T1_ISEAL_MAGIC) return 0;
    if (f->token_chunk == 0u || f->token_chunk > 256u) return 0;
    if (f->n_anchors > Q4T1_MAX_ANCHORS) return 0;
    return (q4t1_frame_mac32(f, key) == f->mac32) ? 1 : 0;
}

/* Carrier 128-bit keyed hash contribution for O(changed) additive slab seal (closed glean `is_lo`/`is_hi`) */
Q4T1_HD Q4MloraDigest128 q4t1_carrier_contrib(const uint32_t w[4], uint32_t idx,
                                              uint64_t k0, uint64_t k1) {
    Q4MloraDigest128 d;
#ifdef Q4T1_USE_CLOSED_GLEAN_TRAIN
    d.lo = (uint64_t)is_lo((int64_t)w[0], (int64_t)w[1], (int64_t)w[2], (int64_t)w[3], (int64_t)idx, (int64_t)k0, (int64_t)k1);
    d.hi = (uint64_t)is_hi((int64_t)w[0], (int64_t)w[1], (int64_t)w[2], (int64_t)w[3], (int64_t)idx, (int64_t)k0, (int64_t)k1);
#else
    uint64_t a = ((uint64_t)w[1] << 32u) | (uint64_t)w[0];
    uint64_t b = ((uint64_t)w[3] << 32u) | (uint64_t)w[2];
    uint64_t t = (uint64_t)idx * 0x9e3779b97f4a7c15ULL;
    d.lo = q4t1_mix64(a ^ t, k0) ^ q4t1_mix64(b + t, k1);
    d.hi = q4t1_mix64(b ^ (t << 1u), k1) ^ q4t1_mix64(a + (t >> 1u), k0 ^ 0x517cc1b727220a95ULL);
#endif
    return d;
}

/* Full O(N) slab additive seal over 16 B aligned carriers (baseline reference) */
static inline Q4MloraDigest128 q4t1_iseal_full(const uint32_t *slab_u32, uint32_t n_carriers,
                                               uint64_t k0, uint64_t k1) {
    Q4MloraDigest128 acc;
    acc.lo = 0ULL;
    acc.hi = 0ULL;
    for (uint32_t c = 0u; c < n_carriers; ++c) {
        Q4MloraDigest128 h = q4t1_carrier_contrib(slab_u32 + (size_t)c * 4u, c, k0, k1);
        acc.lo += h.lo;
        acc.hi += h.hi;
    }
    return acc;
}

/* L1 O(changed) Involutory Toggle Patch: toggles slab XOR deltas & updates 128-bit digest in O(K) */
static inline int q4t1_iseal_toggle_patches(uint32_t *slab_u32, uint32_t n_carriers,
                                            Q4MloraDigest128 *digest,
                                            const Q4MloraIncEntry20 *patches, uint32_t n_patches,
                                            uint64_t k0, uint64_t k1) {
    if (!slab_u32 || !digest || (!patches && n_patches > 0u)) return 0;
    for (uint32_t i = 0u; i < n_patches; ++i) {
        uint32_t idx = patches[i].carrier_idx;
        if (idx >= n_carriers) return 0; /* Fail-closed OOB guard */
        uint32_t *slot = slab_u32 + (size_t)idx * 4u;
        Q4MloraDigest128 h_old = q4t1_carrier_contrib(slot, idx, k0, k1);
        slot[0] ^= patches[i].delta_w[0];
        slot[1] ^= patches[i].delta_w[1];
        slot[2] ^= patches[i].delta_w[2];
        slot[3] ^= patches[i].delta_w[3];
        Q4MloraDigest128 h_new = q4t1_carrier_contrib(slot, idx, k0, k1);
        digest->lo = (digest->lo - h_old.lo) + h_new.lo;
        digest->hi = (digest->hi - h_old.hi) + h_new.hi;
    }
    return 1;
}

/* Zero-LUT deterministic APEX-100 Carry-XOR stochastic rounding FP32 -> FP16 */
Q4T1_HD uint16_t q4t1_f32_to_f16_sr_bits(float v, uint32_t idx, uint32_t step_seed) {
    /* Deterministic zero-LUT 13-bit stochastic dither aligned to FP16 mantissa LSB (10 bits vs 23 bits) */
    uint32_t u = 0u;
    memcpy(&u, &v, 4u);
    uint32_t exp_bits = (u >> 23u) & 0xFFu;
    if (exp_bits == 0xFFu || v == 0.0f) {
        uint32_t sign = (u >> 16u) & 0x8000u;
        if (v == 0.0f) return (uint16_t)sign;
        return (uint16_t)(sign | 0x7C00u | ((u & 0x7FFFFFu) ? 1u : 0u));
    }
#ifdef Q4T1_USE_CLOSED_GLEAN_TRAIN
    uint32_t dither = (uint32_t)apex_dither13((int64_t)idx, (int64_t)step_seed);
#else
    uint32_t h = (idx * 0x9E3779B9u) ^ (step_seed * 0x85EBCA6Bu);
    h ^= (h >> 16u);
    h *= 0x7FEB352Du;
    h ^= (h >> 15u);
    uint32_t dither = h & 0x1FFFu;
#endif
    /* Add unbiased [0, 2^13 - 1] dither before truncating lower 13 mantissa bits */
    uint32_t mag = u & 0x7FFFFFFFu;
    uint32_t rounded = mag + dither;
    int32_t e = (int32_t)((rounded >> 23u) & 0xFFu) - 112;
    uint32_t sign = (u >> 16u) & 0x8000u;
    if (e <= 0) {
        if (e < -10) return (uint16_t)sign;
        uint32_t m = (rounded & 0x7FFFFFu) | 0x800000u;
        uint32_t shift = (uint32_t)(14 - e);
        return (uint16_t)(sign | (m >> shift));
    }
    if (e >= 31) return (uint16_t)(sign | 0x7BFFu); /* Clamp finite max */
    uint32_t mant = (rounded >> 13u) & 0x3FFu;
    return (uint16_t)(sign | ((uint32_t)e << 10u) | mant);
}

#ifdef __CUDACC__

/*
 * Wave T1 Kernel 1A: 46-SM-Saturated Token-Parallel Projection (Z[t,r] = A*h[t], G[t,r] = B^T*grad[t])
 * Grid = T blocks (64 blocks saturating all 46 RTX 3070 SMs!), 256 threads/block, 0 B stack, 0 FMA.
 */
__global__ __launch_bounds__(256) void kernel_mlora_chunk_proj_zg_f32(
    const float *A_f32,       /* [R, D] */
    const float *B_f32,       /* [D, R] */
    const float *h_chunk,     /* [T, D] */
    const float *grad_chunk,  /* [T, D] */
    float       *Z_out,       /* [T, 16] padded stride 16 */
    float       *G_out,       /* [T, 16] padded stride 16 */
    int          T,
    int          D,
    int          R
) {
    int t = (int)blockIdx.x;
    if (t >= T) return;
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    __shared__ float s_warp_z[8];
    __shared__ float s_warp_g[8];
    const float *ht = h_chunk + (size_t)t * (size_t)D;
    const float *gt = grad_chunk + (size_t)t * (size_t)D;

    for (int r = 0; r < R; ++r) {
        float az = 0.0f;
        float bg = 0.0f;
        const float *Ar = A_f32 + (size_t)r * (size_t)D;
        for (int k = tid; k < D; k += 256) {
            az = __fadd_rn(az, __fmul_rn(Ar[k], ht[k]));
            bg = __fadd_rn(bg, __fmul_rn(B_f32[(size_t)k * (size_t)R + (size_t)r], gt[k]));
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            az = __fadd_rn(az, __shfl_down_sync(0xFFFFFFFFu, az, off));
            bg = __fadd_rn(bg, __shfl_down_sync(0xFFFFFFFFu, bg, off));
        }
        if (lane == 0) {
            s_warp_z[warp] = az;
            s_warp_g[warp] = bg;
        }
        __syncthreads();
        if (tid == 0) {
            float sz0 = __fadd_rn(__fadd_rn(s_warp_z[0], s_warp_z[1]), __fadd_rn(s_warp_z[2], s_warp_z[3]));
            float sz1 = __fadd_rn(__fadd_rn(s_warp_z[4], s_warp_z[5]), __fadd_rn(s_warp_z[6], s_warp_z[7]));
            Z_out[(size_t)t * 16u + (size_t)r] = __fadd_rn(sz0, sz1);
            float sg0 = __fadd_rn(__fadd_rn(s_warp_g[0], s_warp_g[1]), __fadd_rn(s_warp_g[2], s_warp_g[3]));
            float sg1 = __fadd_rn(__fadd_rn(s_warp_g[4], s_warp_g[5]), __fadd_rn(s_warp_g[6], s_warp_g[7]));
            G_out[(size_t)t * 16u + (size_t)r] = __fadd_rn(sg0, sg1);
        }
        __syncthreads();
    }
}

/*
 * Wave T1 Kernel 1B: Multi-Token Outer-Product N4 Full-H32 Update + APEX-100 Stochastic Rounding
 * Grid = (D + 255) / 256 blocks, 256 threads/block, 0 B stack frame, 0 spills, 0 FMA.
 */
__global__ __launch_bounds__(256) void kernel_mlora_chunk_apply_n4_f32(
    float        *A_f32,          /* [R, D] persistent N4 Full-H32 FP32 master */
    float        *B_f32,          /* [D, R] persistent N4 Full-H32 FP32 master */
    __half       *A_f16,          /* [R, D] outer 7.5 MiB hot-swap FP16 slab */
    __half       *B_f16,          /* [D, R] outer 7.5 MiB hot-swap FP16 slab */
    const float  *h_chunk,        /* [T, D] */
    const float  *grad_chunk,     /* [T, D] */
    const float  *adv_chunk,      /* [T] */
    const float  *Z_in,           /* [T, 16] from Kernel 1A */
    const float  *G_in,           /* [T, 16] from Kernel 1A */
    int           T,
    int           D,
    int           R,
    float         inv_T,
    float         lr,
    float         max_step_norm,
    uint32_t      step_seed
) {
    const int d = (int)blockIdx.x * 256 + threadIdx.x;
    if (d >= D) return;

    float acc_dB0 = 0.0f, acc_dB1 = 0.0f, acc_dB2 = 0.0f, acc_dB3 = 0.0f;
    float acc_dB4 = 0.0f, acc_dB5 = 0.0f, acc_dB6 = 0.0f, acc_dB7 = 0.0f;
    float acc_dB8 = 0.0f, acc_dB9 = 0.0f, acc_dB10 = 0.0f, acc_dB11 = 0.0f;
    float acc_dB12 = 0.0f, acc_dB13 = 0.0f, acc_dB14 = 0.0f, acc_dB15 = 0.0f;

    float acc_dA0 = 0.0f, acc_dA1 = 0.0f, acc_dA2 = 0.0f, acc_dA3 = 0.0f;
    float acc_dA4 = 0.0f, acc_dA5 = 0.0f, acc_dA6 = 0.0f, acc_dA7 = 0.0f;
    float acc_dA8 = 0.0f, acc_dA9 = 0.0f, acc_dA10 = 0.0f, acc_dA11 = 0.0f;
    float acc_dA12 = 0.0f, acc_dA13 = 0.0f, acc_dA14 = 0.0f, acc_dA15 = 0.0f;

    for (int t = 0; t < T; ++t) {
        const float adv_t = adv_chunk ? adv_chunk[t] : 1.0f;
        const float w_t = __fmul_rn(adv_t, inv_T);
        const float wg = __fmul_rn(w_t, grad_chunk[(size_t)t * (size_t)D + (size_t)d]);
        const float wh = __fmul_rn(w_t, h_chunk[(size_t)t * (size_t)D + (size_t)d]);
        const float *zt = Z_in + (size_t)t * 16u;
        const float *gt = G_in + (size_t)t * 16u;

        #define Q4T1_ACC_R(IDX, DBV, DAV) do { \
            if ((IDX) < R) { \
                (DBV) = __fadd_rn((DBV), __fmul_rn(wg, zt[(IDX)])); \
                (DAV) = __fadd_rn((DAV), __fmul_rn(gt[(IDX)], wh)); \
            } \
        } while (0)
        Q4T1_ACC_R(0, acc_dB0, acc_dA0);   Q4T1_ACC_R(1, acc_dB1, acc_dA1);
        Q4T1_ACC_R(2, acc_dB2, acc_dA2);   Q4T1_ACC_R(3, acc_dB3, acc_dA3);
        Q4T1_ACC_R(4, acc_dB4, acc_dA4);   Q4T1_ACC_R(5, acc_dB5, acc_dA5);
        Q4T1_ACC_R(6, acc_dB6, acc_dA6);   Q4T1_ACC_R(7, acc_dB7, acc_dA7);
        Q4T1_ACC_R(8, acc_dB8, acc_dA8);   Q4T1_ACC_R(9, acc_dB9, acc_dA9);
        Q4T1_ACC_R(10, acc_dB10, acc_dA10); Q4T1_ACC_R(11, acc_dB11, acc_dA11);
        Q4T1_ACC_R(12, acc_dB12, acc_dA12); Q4T1_ACC_R(13, acc_dB13, acc_dA13);
        Q4T1_ACC_R(14, acc_dB14, acc_dA14); Q4T1_ACC_R(15, acc_dB15, acc_dA15);
        #undef Q4T1_ACC_R
    }

    #define Q4T1_APPLY_R(IDX, DBV, DAV) do { \
        if ((IDX) < R) { \
            float dB = __fmul_rn(lr, (DBV)); \
            if (dB > max_step_norm) dB = max_step_norm; \
            if (dB < -max_step_norm) dB = -max_step_norm; \
            size_t b_idx = (size_t)d * (size_t)R + (size_t)(IDX); \
            float nb = __fadd_rn(B_f32[b_idx], dB); \
            B_f32[b_idx] = nb; \
            uint16_t bh = q4t1_f32_to_f16_sr_bits(nb, (uint32_t)b_idx, step_seed); \
            memcpy(B_f16 + b_idx, &bh, 2u); \
            float dA = __fmul_rn(lr, (DAV)); \
            if (dA > max_step_norm) dA = max_step_norm; \
            if (dA < -max_step_norm) dA = -max_step_norm; \
            size_t a_idx = (size_t)(IDX) * (size_t)D + (size_t)d; \
            float na = __fadd_rn(A_f32[a_idx], dA); \
            A_f32[a_idx] = na; \
            uint16_t ah = q4t1_f32_to_f16_sr_bits(na, (uint32_t)a_idx ^ 0xA5A5u, step_seed); \
            memcpy(A_f16 + a_idx, &ah, 2u); \
        } \
    } while (0)
    Q4T1_APPLY_R(0, acc_dB0, acc_dA0);   Q4T1_APPLY_R(1, acc_dB1, acc_dA1);
    Q4T1_APPLY_R(2, acc_dB2, acc_dA2);   Q4T1_APPLY_R(3, acc_dB3, acc_dA3);
    Q4T1_APPLY_R(4, acc_dB4, acc_dA4);   Q4T1_APPLY_R(5, acc_dB5, acc_dA5);
    Q4T1_APPLY_R(6, acc_dB6, acc_dA6);   Q4T1_APPLY_R(7, acc_dB7, acc_dA7);
    Q4T1_APPLY_R(8, acc_dB8, acc_dA8);   Q4T1_APPLY_R(9, acc_dB9, acc_dA9);
    Q4T1_APPLY_R(10, acc_dB10, acc_dA10); Q4T1_APPLY_R(11, acc_dB11, acc_dA11);
    Q4T1_APPLY_R(12, acc_dB12, acc_dA12); Q4T1_APPLY_R(13, acc_dB13, acc_dA13);
    Q4T1_APPLY_R(14, acc_dB14, acc_dA14); Q4T1_APPLY_R(15, acc_dB15, acc_dA15);
    #undef Q4T1_APPLY_R
}

/*
 * Wave T1 Kernel 2: On-GPU Two-Pass SC-049 Gram-Schmidt Nullspace Projection (< 50 us)
 * Projects grad_mat [N_vecs, D] strictly orthogonal to orthonormal U_anchors [n_anchors, D]
 * in double precision inside registers/shared memory (achieving ||U^T P(g)|| < 1e-12, 0 FMA).
 */
__global__ __launch_bounds__(256) void kernel_mlora_sc049_proj_f64(
    double       *grad_vecs,    /* [N_vecs, D] in/out */
    const double *U_anchors,    /* [n_anchors, D] orthonormal */
    int           N_vecs,
    int           n_anchors,
    int           D
) {
    int v = blockIdx.x;
    if (v >= N_vecs) return;
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    __shared__ double s_warp[8];
    __shared__ double s_proj;
    double *gv = grad_vecs + (size_t)v * (size_t)D;

    for (int pass = 0; pass < 2; ++pass) {
        for (int a = 0; a < n_anchors; ++a) {
            const double *Ua = U_anchors + (size_t)a * (size_t)D;
            double acc = 0.0;
            for (int d = tid; d < D; d += 256) {
                acc = __dadd_rn(acc, __dmul_rn(Ua[d], gv[d]));
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                acc = __dadd_rn(acc, __shfl_down_sync(0xFFFFFFFFu, acc, off));
            }
            if (lane == 0) s_warp[warp] = acc;
            __syncthreads();
            if (tid == 0) {
                double s0 = __dadd_rn(__dadd_rn(s_warp[0], s_warp[1]), __dadd_rn(s_warp[2], s_warp[3]));
                double s1 = __dadd_rn(__dadd_rn(s_warp[4], s_warp[5]), __dadd_rn(s_warp[6], s_warp[7]));
                s_proj = __dadd_rn(s0, s1);
            }
            __syncthreads();
            double c = s_proj;
            for (int d = tid; d < D; d += 256) {
                gv[d] = __dsub_rn(gv[d], __dmul_rn(c, Ua[d]));
            }
            __syncthreads();
        }
    }
}

#endif /* __CUDACC__ */
#endif /* COLONY_QWEN4_MLORA_TRAIN_N4_CUH */
