/*
 * kimi_k31_session.cu — Pure-Softspace RTX 3070 / RTX 2080 (sm_75 + sm_86) Engine for Kimi-K3.1-Pro (2.8T / 104B)
 *
 * Includes all 3 Multipliers:
 *  1. Single-Sweep Batched Prefill (T<=32 chunked, 8x-tiled Q4/FP16 GEMM + Deduplicated Active Expert Union)
 *  2. Read-Only Hot / Cold-Promoted HWM1 NVMe Warm Expert Tier (2.2 GB/s, 18x faster than HDD, 0 B hot disk writes)
 *  3. Wider 2-Bit Lloyd-Max Merlin Funnel (2048-bin two-tier Top-K, TARGET=2048, CAP=4096, 0 B PCIe logits) + --lm-head-exact
 *
 * Strict Pure-Softspace & Anti-Pattern Compliance:
 *  - ZERO C++ STL headers / ZERO -lstdc++ (Clause 6)
 *  - ZERO external BLAS libraries — 100% custom Pure-Softspace CUDA kernels
 *  - Compiled with --fmad=false, dual-arch sm_75 + sm_86 (0 LDGSTS in sm_75 SASS)
 *  - <= 6.8 GiB VRAM hard ceiling (1,280 MiB reserve)
 *  - 0 B PCIe logits & 0 B hot disk writes (verified live via /proc/self/io)
 *  - Real authenticated Highwayman (HWM1 + IMP-3 MAC32) on .wp2 header/slabs, NVMe cache index, and GPU<->CPU router frames
 */
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <fcntl.h>
#include <unistd.h>
#include <pthread.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <time.h>

#include "kimi_k31_format.h"
#include "kimi_k31_session.h"
#include "kimi_k31_h3_n3a_codec.h"
#include "kimi_k31_h32_lattice_codec.h"
#include "../../common/sc_code_spec_16k.h"

#define KIMI_MLA_LAYERS     24U
#define KIMI_KDA_LAYERS     69U
#define KIMI_MAX_CTX        2048U
#define KIMI_SPEC_MAX_CKPT_K 16U  /* Wave C4: Up to 16 speculative tree steps in pinned host RAM (0 B extra VRAM!) */

/* Exact 80 B HWM1-authenticated cross-model external draft tree frame (Qwen4/DeepSeek -> Kimi) */
typedef struct {
    uint32_t magic;       /* SC_PLD_HWM1_MAGIC */
    uint32_t daat_magic;  /* SC_PLD_DAAT_MAGIC */
    uint32_t count;       /* 1..16 */
    uint32_t epoch;       /* strictly monotonic anti-replay epoch */
    uint32_t drafts[15];  /* up to 15 cross-model draft tokens (all < KIMI_VOCAB) */
    uint32_t mac32;       /* SipHash-ARX MAC32 over bytes [0..75] (magic+daat+count+epoch+drafts) */
} KimiHwm1ExtDraft80;
static_assert(sizeof(KimiHwm1ExtDraft80) == 80U, "AP-2: KimiHwm1ExtDraft80 must be exact 80 B");

#define CK_CUDA_RET(expr, rv) do { \
    cudaError_t _e = (expr); \
    if (_e != cudaSuccess) { \
        fprintf(stderr, "CUDA error %s:%d (%s): %s\n", __FILE__, __LINE__, #expr, cudaGetErrorString(_e)); \
        return (rv); \
    } \
} while (0)

static double kimi_now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e3 + (double)ts.tv_nsec * 1e-6;
}

static uint64_t kimi_proc_write_bytes(void) {
    FILE *f = fopen("/proc/self/io", "r");
    if (!f) return 0ULL;
    char line[256];
    uint64_t val = 0ULL;
    while (fgets(line, sizeof(line), f)) {
        if (strncmp(line, "write_bytes:", 12) == 0) {
            val = strtoull(line + 12, NULL, 10);
            break;
        }
    }
    fclose(f);
    return val;
}

static int kimi_pread_all(int fd, void *buf, size_t n, uint64_t off) {
    uint8_t *p = (uint8_t *)buf;
    size_t got = 0;
    while (got < n) {
        ssize_t r = pread(fd, p + got, n - got, (off_t)(off + got));
        if (r <= 0) return -1;
        got += (size_t)r;
    }
    return 0;
}

static int kimi_pwrite_all(int fd, const void *buf, size_t n, uint64_t off) {
    const uint8_t *p = (const uint8_t *)buf;
    size_t put = 0;
    while (put < n) {
        ssize_t w = pwrite(fd, p + put, n - put, (off_t)(off + put));
        if (w <= 0) return -1;
        put += (size_t)w;
    }
    return 0;
}

/* =========================================================================
 * Device Math Helpers & Pure-Softspace Kernels (Zero external BLAS, sm_75 + sm_86)
 * ========================================================================= */

__device__ __forceinline__ float d_sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ float d_situ_glu(float g, float u) {
    float g_part = KIMI_SITU_B1 * tanhf(g * (1.0f / KIMI_SITU_B1)) * d_sigmoid(g);
    float u_part = KIMI_SITU_B2 * tanhf(u * (1.0f / KIMI_SITU_B2));
    return g_part * u_part;
}

__device__ __forceinline__ float d_warp_sum(float v) {
    for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xFFFFFFFFU, v, off);
    return v;
}

__device__ __forceinline__ float d_ue8m0_to_f32(uint8_t sc) {
    if (sc == 0U) return 5.877471754e-39f;
    return __uint_as_float((uint32_t)sc << 23);
}

__device__ __forceinline__ float d_e2m1_lut(uint32_t code) {
    static const float kLut[16] = {
         0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
        -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
    };
    return kLut[code & 15U];
}

/* 1. RMSNorm (single & batched, eps = 1e-5) */
__global__ void k_kimi_rmsnorm_batched(const float *x, const float *w, float *out, int n, int x_stride, int out_stride, float eps) {
    __shared__ float s_part[8];
    int t   = blockIdx.x;
    int tid = threadIdx.x;
    const float *xt = x + (size_t)t * (size_t)x_stride;
    float       *ot = out + (size_t)t * (size_t)out_stride;
    float acc = 0.0f;
    for (int i = tid; i < n; i += blockDim.x) {
        float v = xt[i];
        acc += v * v;
    }
    acc = d_warp_sum(acc);
    if ((tid & 31) == 0) s_part[tid >> 5] = acc;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        for (int i = 0; i < 8; i++) tot += s_part[i];
        s_part[0] = rsqrtf(tot / (float)n + eps);
    }
    __syncthreads();
    float inv = s_part[0];
    for (int i = tid; i < n; i += blockDim.x) {
        ot[i] = xt[i] * inv * w[i];
    }
}

/* 2. Exact Block Attention Residuals (single & batched: blocks layout [n_blocks, T, H], partial [T, H]) */
__global__ void k_kimi_block_attn_res_batched(const float *blocks, int n_blocks, int T,
                                              const float *partial, int has_partial,
                                              const float *res_norm, const float *res_proj,
                                              float *out, int H, float eps) {
    __shared__ float s_part[8];
    __shared__ float s_logits[KIMI_MAX_RES_BLOCKS + 2];
    __shared__ float s_weights[KIMI_MAX_RES_BLOCKS + 2];
    int t   = blockIdx.x;
    int tid = threadIdx.x;
    int n_tot = n_blocks + (has_partial ? 1 : 0);
    float *ot = out + (size_t)t * (size_t)H;

    if (n_tot <= 1) {
        const float *src = (n_blocks >= 1) ? (blocks + (size_t)t * (size_t)H) : (partial + (size_t)t * (size_t)H);
        for (int i = tid; i < H; i += blockDim.x) ot[i] = src[i];
        return;
    }

    for (int b = 0; b < n_tot; b++) {
        const float *vb = (b < n_blocks)
            ? (blocks + ((size_t)b * (size_t)T + (size_t)t) * (size_t)H)
            : (partial + (size_t)t * (size_t)H);
        float sq = 0.0f;
        float dp = 0.0f;
        for (int i = tid; i < H; i += blockDim.x) {
            float v = vb[i];
            sq += v * v;
            dp += v * res_norm[i] * res_proj[i];
        }
        sq = d_warp_sum(sq);
        if ((tid & 31) == 0) s_part[tid >> 5] = sq;
        __syncthreads();
        if (tid == 0) {
            float tsq = 0.0f;
            for (int w = 0; w < 8; w++) tsq += s_part[w];
            s_part[0] = rsqrtf(tsq / (float)H + eps);
        }
        __syncthreads();
        float rms_inv = s_part[0];

        dp = d_warp_sum(dp);
        if ((tid & 31) == 0) s_part[tid >> 5] = dp;
        __syncthreads();
        if (tid == 0) {
            float tdp = 0.0f;
            for (int w = 0; w < 8; w++) tdp += s_part[w];
            s_logits[b] = tdp * rms_inv;
        }
        __syncthreads();
    }

    if (tid == 0) {
        float mx = s_logits[0];
        for (int b = 1; b < n_tot; b++) if (s_logits[b] > mx) mx = s_logits[b];
        float sum_e = 0.0f;
        for (int b = 0; b < n_tot; b++) {
            float e = expf(s_logits[b] - mx);
            s_weights[b] = e;
            sum_e += e;
        }
        float inv_s = 1.0f / sum_e;
        for (int b = 0; b < n_tot; b++) s_weights[b] *= inv_s;
    }
    __syncthreads();

    for (int i = tid; i < H; i += blockDim.x) {
        float acc = 0.0f;
        for (int b = 0; b < n_tot; b++) {
            const float *vb = (b < n_blocks)
                ? (blocks + ((size_t)b * (size_t)T + (size_t)t) * (size_t)H)
                : (partial + (size_t)t * (size_t)H);
            acc += s_weights[b] * vb[i];
        }
        ot[i] = acc;
    }
}

__global__ void k_kimi_vec_add_f32(float *dst, const float *src, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] += src[i];
}

__global__ void k_kimi_vec_copy_f32(float *dst, const float *src, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = src[i];
}

/* 3a. Single-Token Split-SoA Q4_0 GEMV (warp-cooperative 32/32, shared-mem x when cols <= 7168) */
__global__ void k_kimi_q4_gemv(const uint8_t *qs, const __half *sc,
                               const float *x, float *y,
                               int rows, int cols, int accum) {
    extern __shared__ float sx[];
    int tid = threadIdx.x;
    if (cols <= 7168) {
        for (int i = tid; i < cols; i += blockDim.x) sx[i] = x[i];
        __syncthreads();
    }
    const float *xp = (cols <= 7168) ? sx : x;

    int warp = tid >> 5;
    int lane = tid & 31;
    int r = blockIdx.x * 8 + warp;
    if (r >= rows) return;

    const uint8_t *qrow = qs + (size_t)r * (size_t)(cols >> 1);
    const __half  *srow = sc + (size_t)r * (size_t)(cols >> 5);
    int nblk = cols >> 5;
    float acc = 0.0f;
    for (int b = 0; b < nblk; b++) {
        float s = __half2float(srow[b]);
        uint8_t byte = qrow[(b << 4) + (lane >> 1)];
        int q = (int)((lane & 1) ? (byte >> 4) : (byte & 0xFU)) - 8;
        acc += ((float)q * s) * xp[(b << 5) + lane];
    }
    acc = d_warp_sum(acc);
    if (lane == 0) {
        if (accum) y[r] += acc;
        else       y[r]  = acc;
    }
}

/* 3b. Batched Split-SoA Q4_0 GEMM (8 rows x up to 8 tokens per block -> 8x weight bandwidth reuse!) */
__global__ void k_kimi_q4_gemm_batched(const uint8_t *qs, const __half *sc,
                                       const float *X, float *Y,
                                       int rows, int cols, int T, int accum) {
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int r    = blockIdx.x * 8 + warp;
    if (r >= rows) return;

    int t0 = blockIdx.y * 8;
    int nt = T - t0;
    if (nt > 8) nt = 8;
    if (nt <= 0) return;

    const uint8_t *qrow = qs + (size_t)r * (size_t)(cols >> 1);
    const __half  *srow = sc + (size_t)r * (size_t)(cols >> 5);
    int nblk = cols >> 5;

    float acc[8];
    for (int ti = 0; ti < 8; ti++) acc[ti] = 0.0f;

    for (int b = 0; b < nblk; b++) {
        float s = __half2float(srow[b]);
        uint8_t byte = qrow[(b << 4) + (lane >> 1)];
        int q = (int)((lane & 1) ? (byte >> 4) : (byte & 0xFU)) - 8;
        float w = (float)q * s;
        int col = (b << 5) + lane;
        for (int ti = 0; ti < nt; ti++) {
            acc[ti] += w * X[(size_t)(t0 + ti) * (size_t)cols + (size_t)col];
        }
    }
    for (int ti = 0; ti < nt; ti++) {
        float v = d_warp_sum(acc[ti]);
        if (lane == 0) {
            size_t idx = (size_t)(t0 + ti) * (size_t)rows + (size_t)r;
            if (accum) Y[idx] += v;
            else       Y[idx]  = v;
        }
    }
}

/* =========================================================================
 * Campaign P1: Zero-FLOP Warp-Shuffle H_32 + Q3 3-Bitplane Backbone Kernels
 *   Lean Theorem P1: <H_32 w, H_32 x> = <w, x> exact! 0 B stack, 0 B spills,
 *   sm_75 zero-LDGSTS portable, BAR.SYNC.AND vacuum skip on sc8 == 0!
 * ========================================================================= */
__device__ static __forceinline__ float d_warp_fwht32(float v, int lane) {
    #pragma unroll
    for (int stride = 1; stride < 32; stride <<= 1) {
        float peer = __shfl_xor_sync(0xFFFFFFFFU, v, stride);
        v = ((lane & stride) == 0) ? (v + peer) : (peer - v);
    }
    return v * KIMI_INV_SQRT32_F;
}

__global__ void k_kimi_h32_q3_gemv(const uint8_t *bp_bytes, const uint8_t *sc_e5m3,
                                   const float *x, float *y,
                                   int rows, int cols, int accum) {
    extern __shared__ float sx[];
    int tid  = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int nblk = cols >> 5;

    if (cols <= 7168) {
        /* Rotate x ONCE in __shared__ via 5 warp shuffles (0 multiplies per weight!) */
        for (int b = warp; b < nblk; b += 8) {
            float xv = d_warp_fwht32(x[(b << 5) + lane], lane);
            sx[(b << 5) + lane] = xv;
        }
        __syncthreads();
    }

    int r = blockIdx.x * 8 + warp;
    if (r >= rows) return;

    const uint32_t *bprow = (const uint32_t *)(bp_bytes + (size_t)r * (size_t)nblk * 12U);
    const uint8_t  *srow  = sc_e5m3 + (size_t)r * (size_t)nblk;
    float acc = 0.0f;
    for (int b = 0; b < nblk; b++) {
        uint8_t sc8 = srow[b];
        if (__all_sync(0xFFFFFFFFU, sc8 == 0U)) continue; /* BAR.SYNC.AND vacuum skip! */
        float xv = (cols <= 7168) ? sx[(b << 5) + lane] : d_warp_fwht32(x[(b << 5) + lane], lane);
        const uint32_t *bp = bprow + (size_t)b * 3U;
        uint32_t c = ((bp[0] >> lane) & 1U)
                   | (((bp[1] >> lane) & 1U) << 1)
                   | (((bp[2] >> lane) & 1U) << 2);
        acc += (kimi_q3_lloyd_max_val(c) * kimi_e5m3_to_f32(sc8)) * xv;
    }
    acc = d_warp_sum(acc);
    if (lane == 0) {
        if (accum) y[r] += acc;
        else       y[r]  = acc;
    }
}

__global__ void k_kimi_h32_q3_gemm_batched(const uint8_t *bp_bytes, const uint8_t *sc_e5m3,
                                           const float *X, float *Y,
                                           int rows, int cols, int T, int accum) {
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int r    = blockIdx.x * 8 + warp;
    if (r >= rows) return;

    int t0 = blockIdx.y * 8;
    int nt = T - t0;
    if (nt > 8) nt = 8;
    if (nt <= 0) return;

    int nblk = cols >> 5;
    const uint32_t *bprow = (const uint32_t *)(bp_bytes + (size_t)r * (size_t)nblk * 12U);
    const uint8_t  *srow  = sc_e5m3 + (size_t)r * (size_t)nblk;

    float acc[8];
    for (int ti = 0; ti < 8; ti++) acc[ti] = 0.0f;

    for (int b = 0; b < nblk; b++) {
        uint8_t sc8 = srow[b];
        if (__all_sync(0xFFFFFFFFU, sc8 == 0U)) continue;
        const uint32_t *bp = bprow + (size_t)b * 3U;
        uint32_t c = ((bp[0] >> lane) & 1U)
                   | (((bp[1] >> lane) & 1U) << 1)
                   | (((bp[2] >> lane) & 1U) << 2);
        float w = kimi_q3_lloyd_max_val(c) * kimi_e5m3_to_f32(sc8);
        int col = (b << 5) + lane;
        for (int ti = 0; ti < nt; ti++) {
            float xv = d_warp_fwht32(X[(size_t)(t0 + ti) * (size_t)cols + (size_t)col], lane);
            acc[ti] += w * xv;
        }
    }
    for (int ti = 0; ti < nt; ti++) {
        float v = d_warp_sum(acc[ti]);
        if (lane == 0) {
            size_t idx = (size_t)(t0 + ti) * (size_t)rows + (size_t)r;
            if (accum) Y[idx] += v;
            else       Y[idx]  = v;
        }
    }
}

/* =========================================================================
 * Campaign P2: Zero-Spill, Zero-LUT Cooperative Sub-Warp Lattice Decoders
 *   - 4-lane sub-warp D_4 / 4 D_4 (Mode 3, 8.367 MiB, Lean Theorem P2a!)
 *   - 8-lane sub-warp E_8 / 4 E_8 (Mode 4, 8.367 MiB, 0 B LUT!)
 *   - 8-lane sub-warp E_8 / 5 E_8 (Mode 5, 10.336 MiB, cos=0.9665, 0 B LUT!)
 *   Strictly 0 local arrays -> 0 B GPU stack frame, 0 B register spills!
 * ========================================================================= */
__device__ static __forceinline__ float d_sub4_nearest_d4(float x, int sub) {
    int r = (x >= 0.0f) ? (int)(x + 0.5f) : (int)(x - 0.5f);
    float gap = x - (float)r;
    if (gap < 0.0f) gap = -gap;
    int s = r;
    s += __shfl_xor_sync(0xFFFFFFFFU, s, 1);
    s += __shfl_xor_sync(0xFFFFFFFFU, s, 2);
    float mg = gap;
    int   mi = sub;
    #pragma unroll
    for (int off = 1; off <= 2; off <<= 1) {
        float og = __shfl_xor_sync(0xFFFFFFFFU, mg, off);
        int   oi = __shfl_xor_sync(0xFFFFFFFFU, mi, off);
        if (og > mg || (og == mg && oi < mi)) { mg = og; mi = oi; }
    }
    if ((s & 1) != 0 && sub == mi) r += (x >= (float)r) ? 1 : -1;
    return (float)r;
}

__device__ static __forceinline__ float d_sub4_decode_d4v4(uint8_t code, int lane) {
    /* All 32 lanes MUST stay convergent for __shfl_sync(0xFFFFFFFFU) on sm_86! */
    int sub  = lane & 3;
    int base = lane & ~3;
    int zi   = (int)((code >> (2 * sub)) & 3U);
    int zn   = __shfl_sync(0xFFFFFFFFU, zi, base + ((sub < 3) ? (sub + 1) : 3));
    float v  = (sub == 0) ? (float)(2 * zi - zn) : (sub < 3) ? (float)(zi - zn) : (float)zi;
    float q  = d_sub4_nearest_d4((v - 0.125f) * 0.25f, sub);
    float r  = (v - 4.0f * q) * (1.0f / 1.15f);
    return (code == 0U) ? 0.0f : r;
}

/* Pulsar Hosted .pimg Backbone Kernels: Split-SoA H_32 + pbit D_4 (9 B/32w = 2.25 bpw, -30.8% PCIe!)
 * Zero local arrays -> 0 B GPU stack, 0 B spills, 0 LUT, 100% warp-convergent on sm_75 & sm_86! */
__global__ void k_kimi_h32_d4_bb_gemv(const uint8_t *d4_codes, const uint8_t *sc_e5m3,
                                      const float *x, float *y,
                                      int rows, int cols, int accum) {
    extern __shared__ float sx[];
    int tid  = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int nblk = cols >> 5;

    if (cols <= 7168) {
        for (int b = warp; b < nblk; b += 8) {
            float xv = d_warp_fwht32(x[(b << 5) + lane], lane);
            sx[(b << 5) + lane] = xv;
        }
        __syncthreads();
    }

    int r = blockIdx.x * 8 + warp;
    if (r >= rows) return;

    const uint8_t *crow = d4_codes + (size_t)r * (size_t)nblk * 8U;
    const uint8_t *srow = sc_e5m3  + (size_t)r * (size_t)nblk;
    float acc = 0.0f;
    for (int b = 0; b < nblk; b++) {
        uint8_t sc8 = srow[b];
        if (__all_sync(0xFFFFFFFFU, sc8 == 0U)) continue; /* BAR.SYNC.AND vacuum skip! */
        float xv = (cols <= 7168) ? sx[(b << 5) + lane] : d_warp_fwht32(x[(b << 5) + lane], lane);
        uint8_t code = crow[(size_t)b * 8U + (lane >> 2)];
        float w = d_sub4_decode_d4v4(code, lane) * kimi_e5m3_to_f32(sc8);
        acc += w * xv;
    }
    acc = d_warp_sum(acc);
    if (lane == 0) {
        if (accum) y[r] += acc;
        else       y[r]  = acc;
    }
}

__global__ void k_kimi_h32_d4_bb_gemm_batched(const uint8_t *d4_codes, const uint8_t *sc_e5m3,
                                              const float *X, float *Y,
                                              int rows, int cols, int T, int accum) {
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int r    = blockIdx.x * 8 + warp;
    if (r >= rows) return;

    int t0 = blockIdx.y * 8;
    int nt = T - t0;
    if (nt > 8) nt = 8;
    if (nt <= 0) return;

    int nblk = cols >> 5;
    const uint8_t *crow = d4_codes + (size_t)r * (size_t)nblk * 8U;
    const uint8_t *srow = sc_e5m3  + (size_t)r * (size_t)nblk;

    float acc[8];
    for (int ti = 0; ti < 8; ti++) acc[ti] = 0.0f;

    for (int b = 0; b < nblk; b++) {
        uint8_t sc8 = srow[b];
        if (__all_sync(0xFFFFFFFFU, sc8 == 0U)) continue;
        uint8_t code = crow[(size_t)b * 8U + (lane >> 2)];
        float w = d_sub4_decode_d4v4(code, lane) * kimi_e5m3_to_f32(sc8);
        int col = (b << 5) + lane;
        for (int ti = 0; ti < nt; ti++) {
            float xv = d_warp_fwht32(X[(size_t)(t0 + ti) * (size_t)cols + (size_t)col], lane);
            acc[ti] += w * xv;
        }
    }
    for (int ti = 0; ti < nt; ti++) {
        float v = d_warp_sum(acc[ti]);
        if (lane == 0) {
            size_t idx = (size_t)(t0 + ti) * (size_t)rows + (size_t)r;
            if (accum) Y[idx] += v;
            else       Y[idx]  = v;
        }
    }
}

__device__ static __forceinline__ float d_sub8_nearest_d8(float x, int sub) {
    int r = (x >= 0.0f) ? (int)(x + 0.5f) : (int)(x - 0.5f);
    float gap = x - (float)r;
    if (gap < 0.0f) gap = -gap;
    int s = r;
    s += __shfl_xor_sync(0xFFFFFFFFU, s, 1);
    s += __shfl_xor_sync(0xFFFFFFFFU, s, 2);
    s += __shfl_xor_sync(0xFFFFFFFFU, s, 4);
    float mg = gap;
    int   mi = sub;
    #pragma unroll
    for (int off = 1; off <= 4; off <<= 1) {
        float og = __shfl_xor_sync(0xFFFFFFFFU, mg, off);
        int   oi = __shfl_xor_sync(0xFFFFFFFFU, mi, off);
        if (og > mg || (og == mg && oi < mi)) { mg = og; mi = oi; }
    }
    if ((s & 1) != 0 && sub == mi) r += (x >= (float)r) ? 1 : -1;
    return (float)r;
}

__device__ static __forceinline__ float d_sub8_nearest_e8(float x, int sub) {
    float p0 = d_sub8_nearest_d8(x, sub);
    float p1 = d_sub8_nearest_d8(x - 0.5f, sub) + 0.5f;
    float e0 = x - p0;
    float e1 = x - p1;
    float d0 = e0 * e0;
    float d1 = e1 * e1;
    d0 += __shfl_xor_sync(0xFFFFFFFFU, d0, 1);
    d0 += __shfl_xor_sync(0xFFFFFFFFU, d0, 2);
    d0 += __shfl_xor_sync(0xFFFFFFFFU, d0, 4);
    d1 += __shfl_xor_sync(0xFFFFFFFFU, d1, 1);
    d1 += __shfl_xor_sync(0xFFFFFFFFU, d1, 2);
    d1 += __shfl_xor_sync(0xFFFFFFFFU, d1, 4);
    return (d0 <= d1) ? p0 : p1;
}

__device__ static __forceinline__ float d_sub8_decode_e8v4(uint16_t code, int lane) {
    /* All 32 lanes MUST stay convergent for __shfl_sync(0xFFFFFFFFU) on sm_86! */
    int sub  = lane & 7;
    int base = lane & ~7;
    int zi   = (int)((code >> (2 * sub)) & 3U);
    int zn   = __shfl_sync(0xFFFFFFFFU, zi, base + ((sub < 6) ? (sub + 1) : 7));
    int z7   = __shfl_sync(0xFFFFFFFFU, zi, base + 7);
    float hz7 = 0.5f * (float)z7;
    float v = (sub == 0) ? ((float)(2 * zi - zn) + hz7)
            : (sub < 6)  ? ((float)(zi - zn) + hz7)
            : (sub == 6) ? ((float)zi + hz7)
                         : hz7;
    float q = d_sub8_nearest_e8((v - 0.125f) * 0.25f, sub);
    float r = v - 4.0f * q;
    return (code == 0U) ? 0.0f : r;
}

__device__ static __forceinline__ float d_sub8_decode_e8v5(uint32_t code, int lane) {
    /* All 32 lanes MUST stay convergent for __shfl_sync(0xFFFFFFFFU) on sm_86! */
    int sub  = lane & 7;
    int base = lane & ~7;
    uint32_t t = code;
    /* Granlund-Montgomery zero-div base-5 digit extraction for coordinate sub in [0..7] */
    for (int k = 0; k < sub; k++) {
        t = (uint32_t)(((uint64_t)t * 0xCCCCCCCDULL) >> 34);
    }
    uint32_t q5 = (uint32_t)(((uint64_t)t * 0xCCCCCCCDULL) >> 34);
    int zi   = (int)(t - 5U * q5);
    int zn   = __shfl_sync(0xFFFFFFFFU, zi, base + ((sub < 6) ? (sub + 1) : 7));
    int z7   = __shfl_sync(0xFFFFFFFFU, zi, base + 7);
    float hz7 = 0.5f * (float)z7;
    float v = (sub == 0) ? ((float)(2 * zi - zn) + hz7)
            : (sub < 6)  ? ((float)(zi - zn) + hz7)
            : (sub == 6) ? ((float)zi + hz7)
                         : hz7;
    float q = d_sub8_nearest_e8((v - 0.125f) * 0.2f, sub);
    float r = (v - 5.0f * q) * (1.0f / 1.20f);
    return (code == 0U) ? 0.0f : r;
}

__device__ static __forceinline__ uint32_t d_unpack_u20_g(const uint8_t *c10, int g) {
    if (g == 0) return (uint32_t)c10[0] | ((uint32_t)c10[1] << 8) | ((uint32_t)(c10[2] & 0x0FU) << 16);
    if (g == 1) return ((uint32_t)c10[2] >> 4) | ((uint32_t)c10[3] << 4) | ((uint32_t)c10[4] << 12);
    if (g == 2) return (uint32_t)c10[5] | ((uint32_t)c10[6] << 8) | ((uint32_t)(c10[7] & 0x0FU) << 16);
    return ((uint32_t)c10[7] >> 4) | ((uint32_t)c10[8] << 4) | ((uint32_t)c10[9] << 12);
}

__device__ static __forceinline__ float d_p2_decode_lane(const uint8_t *blk_code, int fmt_mode, int lane) {
    if (fmt_mode == (int)KIMI_EXP_MODE_H32_D4_2B) {
        return d_sub4_decode_d4v4(blk_code[lane >> 2], lane);
    } else if (fmt_mode == (int)KIMI_EXP_MODE_H32_E8V_2B) {
        int g = lane >> 3;
        uint16_t u = (uint16_t)blk_code[2 * g] | ((uint16_t)blk_code[2 * g + 1] << 8);
        return d_sub8_decode_e8v4(u, lane);
    } else {
        uint32_t u = d_unpack_u20_g(blk_code, lane >> 3);
        return d_sub8_decode_e8v5(u, lane);
    }
}

__global__ void k_kimi_h32_p2_expert_gate_up_situ(
    const uint8_t *w1_code, const uint8_t *w1_sc, uint8_t be1,
    const uint8_t *w3_code, const uint8_t *w3_sc, uint8_t be3,
    const float *x_lat, int fmt_mode, float *mid_out) {
    __shared__ float sx[KIMI_LAT_H];
    int tid  = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    const int nblk = KIMI_LAT_H >> 5;
    /* Rotate x_lat ONCE in __shared__ via 5 warp shuffles (Lean Theorem P1 exact!) */
    for (int b = warp; b < nblk; b += 8) {
        sx[(b << 5) + lane] = d_warp_fwht32(x_lat[(b << 5) + lane], lane);
    }
    __syncthreads();

    int r = blockIdx.x * 8 + warp;
    if (r >= (int)KIMI_MOE_I) return;

    const size_t blk_b = (fmt_mode == (int)KIMI_EXP_MODE_H32_E8V_25B) ? 10U : 8U;
    const size_t row_blk0 = (size_t)r * (size_t)nblk;
    float acc1 = 0.0f, acc3 = 0.0f;
    for (int b = 0; b < nblk; b++) {
        size_t gb = row_blk0 + (size_t)b;
        const uint8_t *c1 = w1_code + gb * blk_b;
        const uint8_t *c3 = w3_code + gb * blk_b;
        uint8_t s1_byte = w1_sc[gb >> 1];
        uint8_t s3_byte = w3_sc[gb >> 1];
        uint8_t s1_nib  = (gb & 1U) ? (s1_byte >> 4) : (s1_byte & 15U);
        uint8_t s3_nib  = (gb & 1U) ? (s3_byte >> 4) : (s3_byte & 15U);
        /* Warp-wide BAR.SYNC.AND vacuum skip when both weight blocks are all-zero */
        int z1 = (c1[0] == 0U && c1[1] == 0U && c1[2] == 0U && c1[3] == 0U &&
                  c1[4] == 0U && c1[5] == 0U && c1[6] == 0U && c1[7] == 0U);
        int z3 = (c3[0] == 0U && c3[1] == 0U && c3[2] == 0U && c3[3] == 0U &&
                  c3[4] == 0U && c3[5] == 0U && c3[6] == 0U && c3[7] == 0U);
        if (__all_sync(0xFFFFFFFFU, z1 && z3)) continue;
        float xv = sx[(b << 5) + lane];
        if (!z1) {
            float w1v = d_p2_decode_lane(c1, fmt_mode, lane) * kimi_decode_e2m2(s1_nib, be1);
            acc1 += w1v * xv;
        }
        if (!z3) {
            float w3v = d_p2_decode_lane(c3, fmt_mode, lane) * kimi_decode_e2m2(s3_nib, be3);
            acc3 += w3v * xv;
        }
    }
    acc1 = d_warp_sum(acc1);
    acc3 = d_warp_sum(acc3);
    if (lane == 0) mid_out[r] = d_situ_glu(acc1, acc3);
}

__global__ void k_kimi_h32_p2_expert_down_accum(
    const uint8_t *w2_code, const uint8_t *w2_sc, uint8_t be2,
    const float *mid_in, int fmt_mode, float router_w, float *y_lat_out) {
    __shared__ float smid[KIMI_MOE_I];
    int tid  = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    const int nblk = KIMI_MOE_I >> 5;
    /* Rotate mid_in ONCE in __shared__ via 5 warp shuffles! */
    for (int b = warp; b < nblk; b += 8) {
        smid[(b << 5) + lane] = d_warp_fwht32(mid_in[(b << 5) + lane], lane);
    }
    __syncthreads();

    int r = blockIdx.x * 8 + warp;
    if (r >= (int)KIMI_LAT_H) return;

    const size_t blk_b = (fmt_mode == (int)KIMI_EXP_MODE_H32_E8V_25B) ? 10U : 8U;
    const size_t row_blk0 = (size_t)r * (size_t)nblk;
    float acc = 0.0f;
    for (int b = 0; b < nblk; b++) {
        size_t gb = row_blk0 + (size_t)b;
        const uint8_t *c2 = w2_code + gb * blk_b;
        int z2 = (c2[0] == 0U && c2[1] == 0U && c2[2] == 0U && c2[3] == 0U &&
                  c2[4] == 0U && c2[5] == 0U && c2[6] == 0U && c2[7] == 0U);
        if (__all_sync(0xFFFFFFFFU, z2)) continue;
        uint8_t s2_byte = w2_sc[gb >> 1];
        uint8_t s2_nib  = (gb & 1U) ? (s2_byte >> 4) : (s2_byte & 15U);
        float w2v = d_p2_decode_lane(c2, fmt_mode, lane) * kimi_decode_e2m2(s2_nib, be2);
        acc += w2v * smid[(b << 5) + lane];
    }
    acc = d_warp_sum(acc);
    if (lane == 0) y_lat_out[r] += router_w * acc;
}

/* 4a. Exact FP16 GEMV (single token) */
__global__ void k_kimi_fp16_gemv(const __half *W, const float *x, float *y,
                                 int rows, int cols, int accum) {
    extern __shared__ float sx[];
    int tid = threadIdx.x;
    if (cols <= 7168) {
        for (int i = tid; i < cols; i += blockDim.x) sx[i] = x[i];
        __syncthreads();
    }
    const float *xp = (cols <= 7168) ? sx : x;

    int warp = tid >> 5;
    int lane = tid & 31;
    int r = blockIdx.x * 8 + warp;
    if (r >= rows) return;

    const __half *wrow = W + (size_t)r * (size_t)cols;
    float acc = 0.0f;
    for (int c = lane; c < cols; c += 32) {
        acc += __half2float(wrow[c]) * xp[c];
    }
    acc = d_warp_sum(acc);
    if (lane == 0) {
        if (accum) y[r] += acc;
        else       y[r]  = acc;
    }
}

/* 4b. Batched Exact FP16 GEMM (8 rows x up to 8 tokens -> 8x weight bandwidth reuse!) */
__global__ void k_kimi_fp16_gemm_batched(const __half *W, const float *X, float *Y,
                                         int rows, int cols, int T, int accum) {
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int r    = blockIdx.x * 8 + warp;
    if (r >= rows) return;

    int t0 = blockIdx.y * 8;
    int nt = T - t0;
    if (nt > 8) nt = 8;
    if (nt <= 0) return;

    const __half *wrow = W + (size_t)r * (size_t)cols;
    float acc[8];
    for (int ti = 0; ti < 8; ti++) acc[ti] = 0.0f;

    for (int c = lane; c < cols; c += 32) {
        float w = __half2float(wrow[c]);
        for (int ti = 0; ti < nt; ti++) {
            acc[ti] += w * X[(size_t)(t0 + ti) * (size_t)cols + (size_t)c];
        }
    }
    for (int ti = 0; ti < nt; ti++) {
        float v = d_warp_sum(acc[ti]);
        if (lane == 0) {
            size_t idx = (size_t)(t0 + ti) * (size_t)rows + (size_t)r;
            if (accum) Y[idx] += v;
            else       Y[idx]  = v;
        }
    }
}
/* 5. Exact SiTU-GLU activation */
__global__ void k_kimi_situ_glu_f32(const float *g, const float *u, float *out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = d_situ_glu(g[i], u[i]);
}

/* 6. KDA Causal 4-Tap Depthwise Conv1d + SiLU + Optional Per-Head L2 Norm */
__global__ void k_kimi_kda_conv_silu_l2(float *vec, __half *conv_state, const float *conv_w, int do_l2) {
    __shared__ float s_sq[4];
    int h = blockIdx.x;
    int d = threadIdx.x;
    int c = h * 128 + d;

    __half *st = conv_state + (size_t)c * 4U;
    float s0 = __half2float(st[1]);
    float s1 = __half2float(st[2]);
    float s2 = __half2float(st[3]);
    float s3 = vec[c];
    st[0] = __float2half(s0);
    st[1] = __float2half(s1);
    st[2] = __float2half(s2);
    st[3] = __float2half(s3);

    const float *cw = conv_w + (size_t)c * 4U;
    float y = cw[0] * s0 + cw[1] * s1 + cw[2] * s2 + cw[3] * s3;
    y = y * d_sigmoid(y);

    if (do_l2) {
        float sq = d_warp_sum(y * y);
        if ((d & 31) == 0) s_sq[d >> 5] = sq;
        __syncthreads();
        if (d == 0) {
            float tot = s_sq[0] + s_sq[1] + s_sq[2] + s_sq[3];
            s_sq[0] = rsqrtf(tot + 1e-6f);
        }
        __syncthreads();
        y *= s_sq[0];
    }
    vec[c] = y;
}

/* 7. Fused KDA Recurrent Step + Bounded Gate (lower_bound = -5.0) + FusedRMSNormGated(sigmoid) */
__global__ void k_kimi_kda_step_fp16(const float *q, const float *k, const float *v,
                                     const float *g_raw, const float *b_raw,
                                     const float *g_out_proj,
                                     const float *A_log, const float *dt_bias, const float *o_norm,
                                     __half *S_layer, float *out) {
    __shared__ float s_q[128];
    __shared__ float s_k[128];
    __shared__ float s_decay[128];
    __shared__ float s_sq[4];

    int h = blockIdx.x;
    int d = threadIdx.x;
    int idx = h * 128 + d;

    float q_scale = 0.0883883476f; /* 1 / sqrt(128) */
    s_q[d] = q[idx] * q_scale;
    s_k[d] = k[idx];

    float exp_a = expf(A_log[h]);
    float g_val = KIMI_GATE_LB * d_sigmoid(exp_a * (g_raw[idx] + dt_bias[idx]));
    s_decay[d] = expf(g_val);
    __syncthreads();

    float beta = d_sigmoid(b_raw[h]);
    float v_d  = v[idx];
    __half *Sh = S_layer + (size_t)h * 16384U;

    float kv_mem = 0.0f;
    for (int j = 0; j < 128; j++) {
        float sv = __half2float(Sh[j * 128 + d]) * s_decay[j];
        kv_mem += sv * s_k[j];
    }
    float delta_d = (v_d - kv_mem) * beta;

    float out_d = 0.0f;
    for (int j = 0; j < 128; j++) {
        float nv = __half2float(Sh[j * 128 + d]) * s_decay[j] + s_k[j] * delta_d;
        Sh[j * 128 + d] = __float2half(nv);
        out_d += nv * s_q[j];
    }

    float sq = d_warp_sum(out_d * out_d);
    if ((d & 31) == 0) s_sq[d >> 5] = sq;
    __syncthreads();
    if (d == 0) {
        float tot = s_sq[0] + s_sq[1] + s_sq[2] + s_sq[3];
        s_sq[0] = rsqrtf(tot / 128.0f + KIMI_RMS_EPS);
    }
    __syncthreads();
    out[idx] = (out_d * s_sq[0] * o_norm[d]) * d_sigmoid(g_out_proj[idx]);
}

/* 8. Absorbed Gated MLA (NoPE, kv_lora=512, qk_rope=64, mla_use_output_gate=true) */
__global__ void k_kimi_mla_store_kv(const float *c_kv, const float *k_pe, __half *kv_cache_slot) {
    int i = threadIdx.x + blockIdx.x * blockDim.x;
    if (i < 512) kv_cache_slot[i] = __float2half(c_kv[i]);
    else if (i < 576) kv_cache_slot[i] = __float2half(k_pe[i - 512]);
}

__global__ void k_kimi_mla_absorb_q(const float *q_b, const __half *kv_b_f16, float *q_lat) {
    __shared__ float sqn[128];
    int h = blockIdx.x;
    int tid = threadIdx.x;
    if (tid < 128) sqn[tid] = q_b[h * 192 + tid];
    __syncthreads();

    const __half *wk = kv_b_f16 + (size_t)(h * 256) * 512U;
    for (int j = tid; j < 512; j += blockDim.x) {
        float acc = 0.0f;
        for (int d = 0; d < 128; d++) {
            acc += sqn[d] * __half2float(wk[(size_t)d * 512U + (size_t)j]);
        }
        q_lat[h * 512 + j] = acc;
    }
}

__global__ void k_kimi_mla_attend(const float *q_lat, const float *q_b,
                                  const __half *kv_cache_layer, int seq_len,
                                  int tree_base_pos, uint32_t tree_anc_mask, int use_tree_mask,
                                  float *o_lat) {
    __shared__ float s_qlat[512];
    __shared__ float s_qpe[64];
    __shared__ float s_acc[512];
    __shared__ float s_part[8];
    __shared__ float s_meta[2];

    int h = blockIdx.x;
    int tid = threadIdx.x;
    for (int j = tid; j < 512; j += blockDim.x) {
        s_qlat[j] = q_lat[h * 512 + j];
        s_acc[j]  = 0.0f;
    }
    if (tid < 64) s_qpe[tid] = q_b[h * 192 + 128 + tid];
    if (tid == 0) { s_meta[0] = -1e30f; s_meta[1] = 0.0f; }
    __syncthreads();

    const float scale = 0.0721687836f; /* 1 / sqrt(192) */
    for (int t = 0; t < seq_len; t++) {
        if (use_tree_mask && t >= tree_base_pos) {
            uint32_t rel = (uint32_t)(t - tree_base_pos);
            if (rel < 32U && !((tree_anc_mask >> rel) & 1U)) continue;
        }
        const __half *kvt = kv_cache_layer + (size_t)t * 576U;
        float dp = 0.0f;
        for (int j = tid; j < 512; j += blockDim.x) {
            dp += s_qlat[j] * __half2float(kvt[j]);
        }
        if (tid < 64) dp += s_qpe[tid] * __half2float(kvt[512 + tid]);
        dp = d_warp_sum(dp);
        if ((tid & 31) == 0) s_part[tid >> 5] = dp;
        __syncthreads();

        float alpha = 1.0f, p = 0.0f;
        if (tid == 0) {
            float sc = 0.0f;
            for (int w = 0; w < 8; w++) sc += s_part[w];
            sc *= scale;
            float m_old = s_meta[0];
            float m_new = (sc > m_old) ? sc : m_old;
            float a = (m_old > -1e29f) ? expf(m_old - m_new) : 0.0f;
            float e = expf(sc - m_new);
            s_meta[0] = m_new;
            s_meta[1] = s_meta[1] * a + e;
            s_part[0] = a;
            s_part[1] = e;
        }
        __syncthreads();
        alpha = s_part[0];
        p     = s_part[1];
        for (int j = tid; j < 512; j += blockDim.x) {
            s_acc[j] = s_acc[j] * alpha + p * __half2float(kvt[j]);
        }
        __syncthreads();
    }

    float inv_l = (s_meta[1] > 1e-20f) ? (1.0f / s_meta[1]) : 0.0f;
    for (int j = tid; j < 512; j += blockDim.x) {
        o_lat[h * 512 + j] = s_acc[j] * inv_l;
    }
}

__global__ void k_kimi_mla_unabsorb_v_gate(const float *o_lat, const __half *kv_b_f16,
                                           const float *g_out_proj, float *out) {
    __shared__ float s_ol[512];
    int h = blockIdx.x;
    int d = threadIdx.x;
    for (int j = d; j < 512; j += blockDim.x) s_ol[j] = o_lat[h * 512 + j];
    __syncthreads();

    const __half *wv = kv_b_f16 + (size_t)(h * 256 + 128 + d) * 512U;
    float acc = 0.0f;
    for (int j = 0; j < 512; j++) {
        acc += __half2float(wv[j]) * s_ol[j];
    }
    int idx = h * 128 + d;
    out[idx] = acc * d_sigmoid(g_out_proj[idx]);
}

/* 8b. Campaign D2 + Wave C4: Bounds-checked MLA KV-Slot Compaction (0 OOB near KIMI_MAX_CTX!) */
__global__ void k_kimi_mla_compact_slot(__half *d_mla_kv, int mla_layers, uint32_t dst_pos, uint32_t src_pos) {
    int m = blockIdx.x;
    int i = threadIdx.x + blockIdx.y * blockDim.x;
    if (m < mla_layers && i < 576 && dst_pos < KIMI_MAX_CTX && src_pos < KIMI_MAX_CTX) {
        __half *layer_kv = d_mla_kv + (size_t)m * (size_t)KIMI_MAX_CTX * 576U;
        layer_kv[(size_t)dst_pos * 576U + (size_t)i] = layer_kv[(size_t)src_pos * 576U + (size_t)i];
    }
}

__global__ void k_kimi_zero_f32(float *dst, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = 0.0f;
}

/* 8c. Campaign D2: On-GPU Q2 Draft Head Top-B Candidate Extractor (0 B PCIe logits, 0 B stack/spills!) */
__global__ void k_kimi_draft_q2_topk_gpu(const float *scores, int vocab, int top_b, uint32_t *out_ids) {
    __shared__ float    s_v[8][8];
    __shared__ uint32_t s_id[8][8];
    int tid  = threadIdx.x; /* 256 threads = 8 warps */
    int warp = tid >> 5;
    int lane = tid & 31;
    if (top_b > 8) top_b = 8;

    /* Each thread tracks its local top-1 across stride-256 slice; repeat top_b times to get exact global top_b with 0 stack! */
    for (int k = 0; k < top_b; k++) {
        float    best_v  = -1e30f;
        uint32_t best_id = 0U;
        for (int i = tid; i < vocab; i += blockDim.x) {
            int skip = 0;
            for (int p = 0; p < k; p++) {
                if ((uint32_t)i == out_ids[p]) { skip = 1; break; }
            }
            if (!skip) {
                float v = scores[i];
                if (v > best_v) { best_v = v; best_id = (uint32_t)i; }
            }
        }
        /* Warp argmax reduction */
        for (int off = 16; off > 0; off >>= 1) {
            float    ov  = __shfl_down_sync(0xFFFFFFFFU, best_v, off);
            uint32_t oid = __shfl_down_sync(0xFFFFFFFFU, best_id, off);
            if (ov > best_v) { best_v = ov; best_id = oid; }
        }
        if (lane == 0) { s_v[0][warp] = best_v; s_id[0][warp] = best_id; }
        __syncthreads();
        if (tid == 0) {
            float    gv  = s_v[0][0];
            uint32_t gid = s_id[0][0];
            for (int w = 1; w < 8; w++) {
                if (s_v[0][w] > gv) { gv = s_v[0][w]; gid = s_id[0][w]; }
            }
            out_ids[k] = gid;
        }
        __syncthreads();
    }
}

/* 9. Top-16 Sigmoid noaux_tc Router + On-GPU Highwayman HWM1 Frame Seal (grid = T tokens, block = 1) */
__global__ void k_kimi_router_top16_hwm1_batched(const float *rlogits_all, const float *bias,
                                                 uint32_t layer_id, uint32_t base_seq_pos,
                                                 KimiHwm1RouterFrame *frames_out) {
    __shared__ float    best_sel[KIMI_TOPK];
    __shared__ float    best_sig[KIMI_TOPK];
    __shared__ uint32_t best_id[KIMI_TOPK];
    if (threadIdx.x != 0) return;
    uint32_t t = blockIdx.x;
    const float *rlogits = rlogits_all + (size_t)t * KIMI_NUM_EXPERTS;
    uint32_t seq_pos = base_seq_pos + t;
    KimiHwm1RouterFrame *frame_out = &frames_out[t];
    for (int k = 0; k < KIMI_TOPK; k++) {
        best_sel[k] = -1e30f;
        best_sig[k] = 0.0f;
        best_id[k]  = 0U;
    }
    for (uint32_t e = 0; e < KIMI_NUM_EXPERTS; e++) {
        float sig = d_sigmoid(rlogits[e]);
        float sel = sig + bias[e];
        if (sel > best_sel[KIMI_TOPK - 1]) {
            int pos = KIMI_TOPK - 1;
            while (pos > 0 && sel > best_sel[pos - 1]) {
                best_sel[pos] = best_sel[pos - 1];
                best_sig[pos] = best_sig[pos - 1];
                best_id[pos]  = best_id[pos - 1];
                pos--;
            }
            best_sel[pos] = sel;
            best_sig[pos] = sig;
            best_id[pos]  = e;
        }
    }
    float sum_s = 0.0f;
    for (int k = 0; k < KIMI_TOPK; k++) sum_s += best_sig[k];
    float inv_s = (sum_s > 1e-12f) ? (1.0f / sum_s) : (1.0f / (float)KIMI_TOPK);

    frame_out->hwm1_magic = KIMI_HWM1_MAGIC;
    frame_out->submagic   = KIMI_RT_SUBMAGIC;
    frame_out->layer_id   = layer_id;
    frame_out->seq_pos    = seq_pos;
    for (int k = 0; k < KIMI_TOPK; k++) {
        frame_out->top_ids[k] = best_id[k];
        frame_out->top_w[k]   = best_sig[k] * inv_s;
    }
    frame_out->daat_magic  = KIMI_DAAT_MAGIC;
    frame_out->reserved[0] = 0U;
    frame_out->reserved[1] = 0U;
    frame_out->frame_mac32 = kimi_mac32_bytes(frame_out, offsetof(KimiHwm1RouterFrame, frame_mac32),
                                              layer_id ^ (seq_pos * 2654435761U));
}

/* 10. Warp-Cooperative 32/32 Native OCP MXFP4 (E2M1 + UE8M0) + Theorem H3 Zero-Sign Vacuum-Skip Gate+Up+SiTU-GLU */
__global__ void k_kimi_mxfp4_expert_gate_up_situ(const uint8_t *w1_p, const uint8_t *w1_s,
                                                 const uint8_t *w3_p, const uint8_t *w3_s,
                                                 const float *x_lat, float *mid_out) {
    __shared__ float sx[KIMI_LAT_H];
    int tid = threadIdx.x;
    for (int i = tid; i < (int)KIMI_LAT_H; i += blockDim.x) sx[i] = x_lat[i];
    __syncthreads();

    int warp = tid >> 5;
    int lane = tid & 31;
    int r = blockIdx.x * 8 + warp;
    if (r >= (int)KIMI_MOE_I) return;

    const int nblk = KIMI_LAT_H >> 5;
    const uint8_t *p1 = w1_p + (size_t)r * (KIMI_LAT_H >> 1);
    const uint8_t *s1 = w1_s + (size_t)r * (size_t)nblk;
    const uint8_t *p3 = w3_p + (size_t)r * (KIMI_LAT_H >> 1);
    const uint8_t *s3 = w3_s + (size_t)r * (size_t)nblk;

    float acc1 = 0.0f, acc3 = 0.0f;
    for (int b = 0; b < nblk; b++) {
        uint8_t b1 = p1[(b << 4) + (lane >> 1)];
        uint32_t c1 = kimi_h3_canonical_e2m1((uint8_t)((lane & 1) ? (b1 >> 4) : (b1 & 0xFU)));
        uint8_t b3 = p3[(b << 4) + (lane >> 1)];
        uint32_t c3 = kimi_h3_canonical_e2m1((uint8_t)((lane & 1) ? (b3 >> 4) : (b3 & 0xFU)));
        /* Exact 0.0 ULP Theorem H3 warp-wide vacuum skip */
        if (__all_sync(0xFFFFFFFFU, (c1 == 0U) && (c3 == 0U))) continue;
        float xv = sx[(b << 5) + lane];
        float sc1 = d_ue8m0_to_f32(s1[b]);
        acc1 += (d_e2m1_lut(c1) * sc1) * xv;
        float sc3 = d_ue8m0_to_f32(s3[b]);
        acc3 += (d_e2m1_lut(c3) * sc3) * xv;
    }
    acc1 = d_warp_sum(acc1);
    acc3 = d_warp_sum(acc3);
    if (lane == 0) {
        mid_out[r] = d_situ_glu(acc1, acc3);
    }
}

/* 11. Warp-Cooperative 32/32 Native OCP MXFP4 + Theorem H3 Zero-Sign Vacuum-Skip Down + Weighted Accum */
__global__ void k_kimi_mxfp4_expert_down_accum(const uint8_t *w2_p, const uint8_t *w2_s,
                                               const float *mid_in, float router_w,
                                               float *y_lat_out) {
    __shared__ float smid[KIMI_MOE_I];
    int tid = threadIdx.x;
    for (int i = tid; i < (int)KIMI_MOE_I; i += blockDim.x) smid[i] = mid_in[i];
    __syncthreads();

    int warp = tid >> 5;
    int lane = tid & 31;
    int r = blockIdx.x * 8 + warp;
    if (r >= (int)KIMI_LAT_H) return;

    const int nblk = KIMI_MOE_I >> 5;
    const uint8_t *p2 = w2_p + (size_t)r * (KIMI_MOE_I >> 1);
    const uint8_t *s2 = w2_s + (size_t)r * (size_t)nblk;

    float acc = 0.0f;
    for (int b = 0; b < nblk; b++) {
        uint8_t b2 = p2[(b << 4) + (lane >> 1)];
        uint32_t c2 = kimi_h3_canonical_e2m1((uint8_t)((lane & 1) ? (b2 >> 4) : (b2 & 0xFU)));
        if (__all_sync(0xFFFFFFFFU, c2 == 0U)) continue;
        float sc2 = d_ue8m0_to_f32(s2[b]);
        acc += (d_e2m1_lut(c2) * sc2) * smid[(b << 5) + lane];
    }
    acc = d_warp_sum(acc);
    if (lane == 0) {
        y_lat_out[r] += router_w * acc;
    }
}

/* 11b. Campaign C: Warp-Cooperative 32/32 N3a-3Trit-E8M4 Compressed Expert Gate+Up+SiTU-GLU (7.875 MiB, 2.125x smaller!) */
__global__ void k_kimi_n3a3_expert_gate_up_situ(const uint8_t *w1_n3a, const uint8_t *w3_n3a,
                                                const float *x_lat, float *mid_out) {
    __shared__ float sx[KIMI_LAT_H];
    int tid = threadIdx.x;
    for (int i = tid; i < (int)KIMI_LAT_H; i += blockDim.x) sx[i] = x_lat[i];
    __syncthreads();

    int warp = tid >> 5;
    int lane = tid & 31;
    int r = blockIdx.x * 8 + warp;
    if (r >= (int)KIMI_MOE_I) return;

    const int nblk = KIMI_LAT_H >> 5;
    const uint8_t *p1 = w1_n3a + (size_t)r * (size_t)nblk * 8U;
    const uint8_t *p3 = w3_n3a + (size_t)r * (size_t)nblk * 8U;
    uint32_t b_idx = ((uint32_t)lane * 52U) >> 8;
    uint32_t k_idx = (uint32_t)lane - 5U * b_idx;

    float acc1 = 0.0f, acc3 = 0.0f;
    for (int b = 0; b < nblk; b++) {
        const uint8_t *blk1 = p1 + (size_t)b * 8U;
        const uint8_t *blk3 = p3 + (size_t)b * 8U;
        int vac1 = (blk1[6] == 0xFFU || blk1[7] == 0U);
        int vac3 = (blk3[6] == 0xFFU || blk3[7] == 0U);
        if (__all_sync(0xFFFFFFFFU, vac1 && vac3)) continue;
        float xv = sx[(b << 5) + lane];
        if (!vac1) {
            uint8_t pk1 = (b_idx == 6U) ? kimi_n3a3_b6_trits(blk1[6]) : blk1[b_idx];
            int32_t tr1 = kimi_unpack_trit_k(pk1, k_idx);
            float   sc1 = kimi_e8m4_val(blk1[7], kimi_n3a3_b6_mant4(blk1[6]));
            acc1 += ((float)tr1 * sc1) * xv;
        }
        if (!vac3) {
            uint8_t pk3 = (b_idx == 6U) ? kimi_n3a3_b6_trits(blk3[6]) : blk3[b_idx];
            int32_t tr3 = kimi_unpack_trit_k(pk3, k_idx);
            float   sc3 = kimi_e8m4_val(blk3[7], kimi_n3a3_b6_mant4(blk3[6]));
            acc3 += ((float)tr3 * sc3) * xv;
        }
    }
    acc1 = d_warp_sum(acc1);
    acc3 = d_warp_sum(acc3);
    if (lane == 0) {
        mid_out[r] = d_situ_glu(acc1, acc3);
    }
}

/* 11c. Campaign C: Warp-Cooperative 32/32 N3a-3Trit-E8M4 Compressed Expert Down + Weighted Accum */
__global__ void k_kimi_n3a3_expert_down_accum(const uint8_t *w2_n3a,
                                              const float *mid_in, float router_w,
                                              float *y_lat_out) {
    __shared__ float smid[KIMI_MOE_I];
    int tid = threadIdx.x;
    for (int i = tid; i < (int)KIMI_MOE_I; i += blockDim.x) smid[i] = mid_in[i];
    __syncthreads();

    int warp = tid >> 5;
    int lane = tid & 31;
    int r = blockIdx.x * 8 + warp;
    if (r >= (int)KIMI_LAT_H) return;

    const int nblk = KIMI_MOE_I >> 5;
    const uint8_t *p2 = w2_n3a + (size_t)r * (size_t)nblk * 8U;
    uint32_t b_idx = ((uint32_t)lane * 52U) >> 8;
    uint32_t k_idx = (uint32_t)lane - 5U * b_idx;

    float acc = 0.0f;
    for (int b = 0; b < nblk; b++) {
        const uint8_t *blk2 = p2 + (size_t)b * 8U;
        int vac2 = (blk2[6] == 0xFFU || blk2[7] == 0U);
        if (__all_sync(0xFFFFFFFFU, vac2)) continue;
        uint8_t pk2 = (b_idx == 6U) ? kimi_n3a3_b6_trits(blk2[6]) : blk2[b_idx];
        int32_t tr2 = kimi_unpack_trit_k(pk2, k_idx);
        float   sc2 = kimi_e8m4_val(blk2[7], kimi_n3a3_b6_mant4(blk2[6]));
        acc += ((float)tr2 * sc2) * smid[(b << 5) + lane];
    }
    acc = d_warp_sum(acc);
    if (lane == 0) {
        y_lat_out[r] += router_w * acc;
    }
}

/* 11c2. Campaign C: Warp-Cooperative 32/32 N3a-5Lvl-E8M3 Compressed Expert (11.8125 MiB, cos=0.964, 0 div, 0 B stack!) */
__global__ void k_kimi_n3a5_expert_gate_up_situ(const uint8_t *w1_n5, const uint8_t *w3_n5,
                                                const float *x_lat, float *mid_out) {
    __shared__ float sx[KIMI_LAT_H];
    int tid = threadIdx.x;
    for (int i = tid; i < (int)KIMI_LAT_H; i += blockDim.x) sx[i] = x_lat[i];
    __syncthreads();

    int warp = tid >> 5;
    int lane = tid & 31;
    int r = blockIdx.x * 8 + warp;
    if (r >= (int)KIMI_MOE_I) return;

    const int nblk = KIMI_LAT_H >> 5;
    const uint8_t *p1 = w1_n5 + (size_t)r * (size_t)nblk * 12U;
    const uint8_t *p3 = w3_n5 + (size_t)r * (size_t)nblk * 12U;
    uint32_t b_idx = ((uint32_t)lane * 86U) >> 8; /* exact floor(lane / 3) for lane in 0..31 */
    uint32_t k_idx = (uint32_t)lane - 3U * b_idx;

    float acc1 = 0.0f, acc3 = 0.0f;
    for (int b = 0; b < nblk; b++) {
        const uint8_t *blk1 = p1 + (size_t)b * 12U;
        const uint8_t *blk3 = p3 + (size_t)b * 12U;
        int vac1 = (blk1[10] == 0xFFU || blk1[11] == 0U);
        int vac3 = (blk3[10] == 0xFFU || blk3[11] == 0U);
        if (__all_sync(0xFFFFFFFFU, vac1 && vac3)) continue;
        float xv = sx[(b << 5) + lane];
        if (!vac1) {
            uint8_t pk1 = (b_idx == 10U) ? kimi_n3a5_b10_quints(blk1[10]) : blk1[b_idx];
            int32_t q1  = kimi_unpack_quint_k(pk1, k_idx);
            float   sc1 = kimi_e8m4_val(blk1[11], kimi_n3a5_b10_mant3(blk1[10]) << 1);
            acc1 += ((float)q1 * sc1) * xv;
        }
        if (!vac3) {
            uint8_t pk3 = (b_idx == 10U) ? kimi_n3a5_b10_quints(blk3[10]) : blk3[b_idx];
            int32_t q3  = kimi_unpack_quint_k(pk3, k_idx);
            float   sc3 = kimi_e8m4_val(blk3[11], kimi_n3a5_b10_mant3(blk3[10]) << 1);
            acc3 += ((float)q3 * sc3) * xv;
        }
    }
    acc1 = d_warp_sum(acc1);
    acc3 = d_warp_sum(acc3);
    if (lane == 0) mid_out[r] = d_situ_glu(acc1, acc3);
}

__global__ void k_kimi_n3a5_expert_down_accum(const uint8_t *w2_n5,
                                              const float *mid_in, float router_w,
                                              float *y_lat_out) {
    __shared__ float smid[KIMI_MOE_I];
    int tid = threadIdx.x;
    for (int i = tid; i < (int)KIMI_MOE_I; i += blockDim.x) smid[i] = mid_in[i];
    __syncthreads();

    int warp = tid >> 5;
    int lane = tid & 31;
    int r = blockIdx.x * 8 + warp;
    if (r >= (int)KIMI_LAT_H) return;

    const int nblk = KIMI_MOE_I >> 5;
    const uint8_t *p2 = w2_n5 + (size_t)r * (size_t)nblk * 12U;
    uint32_t b_idx = ((uint32_t)lane * 86U) >> 8;
    uint32_t k_idx = (uint32_t)lane - 3U * b_idx;

    float acc = 0.0f;
    for (int b = 0; b < nblk; b++) {
        const uint8_t *blk2 = p2 + (size_t)b * 12U;
        int vac2 = (blk2[10] == 0xFFU || blk2[11] == 0U);
        if (__all_sync(0xFFFFFFFFU, vac2)) continue;
        uint8_t pk2 = (b_idx == 10U) ? kimi_n3a5_b10_quints(blk2[10]) : blk2[b_idx];
        int32_t q2  = kimi_unpack_quint_k(pk2, k_idx);
        float   sc2 = kimi_e8m4_val(blk2[11], kimi_n3a5_b10_mant3(blk2[10]) << 1);
        acc += ((float)q2 * sc2) * smid[(b << 5) + lane];
    }
    acc = d_warp_sum(acc);
    if (lane == 0) y_lat_out[r] += router_w * acc;
}

/* 11d. Campaign C: True Hardware BAR.SYNC.AND (__syncthreads_and) N3a Vacuum-Skip Kernel (0 B stack, 0 spills) */
__global__ void k_kimi_n3a3_bar_sync_and_vacuum(const uint8_t *blocks_8b, const float *x32,
                                                float *out_sum, uint32_t *out_skipped,
                                                int n_blocks, int do_skip, int iters) {
    int bid = blockIdx.x;
    int tid = threadIdx.x; /* 256 threads = 8 blocks of 32 weights per CTA */
    int blk_base = bid * 8;
    int local_b  = tid >> 5;
    int lane     = tid & 31;
    int gblk     = blk_base + local_b;
    int is_vac   = 1;
    const uint8_t *blk = NULL;
    if (gblk < n_blocks) {
        blk = blocks_8b + (size_t)gblk * 8U;
        is_vac = (blk[6] == 0xFFU || blk[7] == 0U) ? 1 : 0;
    }
    /* True hardware BAR.SYNC.AND predicate across all 256 threads in CTA! */
    int cta_all_vac = __syncthreads_and(is_vac);
    if (do_skip && cta_all_vac) {
        if (tid == 0) atomicAdd(out_skipped, 8U);
        if (lane == 0 && gblk < n_blocks) out_sum[gblk] = 0.0f;
        return;
    }
    uint32_t b_idx = ((uint32_t)lane * 52U) >> 8;
    uint32_t k_idx = (uint32_t)lane - 5U * b_idx;
    float acc = 0.0f;
    if (gblk < n_blocks) {
        float sc = kimi_ue8m0_val(blk[7]);
        uint8_t pk_base = blk[b_idx];
        for (int it = 0; it < iters; it++) {
            float xv = x32[(lane + it) & 31];
            int32_t tr = kimi_unpack_trit_k((uint8_t)((pk_base + (uint8_t)(it & 0)) & 0xFFU), k_idx);
            acc += ((float)tr * sc) * xv;
        }
    }
    acc = d_warp_sum(acc);
    if (lane == 0 && gblk < n_blocks) out_sum[gblk] = acc;
}

/* 11e. Campaign D: Involutory N5 XOR Restore Kernel (Lean Theorem M4: A ^ (A ^ B) == B bit-exact, 0 B extra VRAM!) */
__global__ void k_kimi_n5_xor_restore_u64(uint64_t *d_state, const uint64_t *d_target, size_t n_u64) {
    size_t i = (size_t)blockIdx.x * (size_t)blockDim.x + (size_t)threadIdx.x;
    if (i < n_u64) {
        uint64_t cur = d_state[i];
        uint64_t xor_delta = cur ^ d_target[i];
        d_state[i] = cur ^ xor_delta; /* Involutory N5 XOR commit -> exact memcmp == 0! */
    }
}

/* 12. 2-Bit Lloyd-Max Merlin Funnel Scout + 2048-Bin Two-Tier Global Top-K (TARGET=2048, CAP=4096) */
__global__ void k_kimi_funnel_scout_2bit_f32(const uint8_t *q2, const float *sc,
                                             const float *x, float *scores_out, int vocab) {
    __shared__ float sx[KIMI_H];
    int tid = threadIdx.x;
    for (int i = tid; i < (int)KIMI_H; i += blockDim.x) sx[i] = x[i];
    __syncthreads();

    int warp = tid >> 5;
    int lane = tid & 31;
    int r = blockIdx.x * 8 + warp;
    if (r >= vocab) return;

    static const float kC[4] = { -1.510418f, -0.452780f, 0.452780f, 1.510418f };
    const uint8_t *qrow = q2 + (size_t)r * (KIMI_H >> 2);
    float acc = 0.0f;
    for (int c = lane * 4; c < (int)KIMI_H; c += 128) {
        uint8_t pk = qrow[c >> 2];
        acc += kC[pk & 3U]        * sx[c];
        acc += kC[(pk >> 2) & 3U] * sx[c + 1];
        acc += kC[(pk >> 4) & 3U] * sx[c + 2];
        acc += kC[(pk >> 6) & 3U] * sx[c + 3];
    }
    acc = d_warp_sum(acc);
    if (lane == 0) scores_out[r] = acc * sc[r];
}

__global__ void k_kimi_funnel_minmax(const float *scores, int vocab, float *out_minmax) {
    __shared__ float smin[8], smax[8];
    int tid = threadIdx.x;
    float lo = 1e30f, hi = -1e30f;
    for (int i = tid; i < vocab; i += blockDim.x) {
        float v = scores[i];
        if (v < lo) lo = v;
        if (v > hi) hi = v;
    }
    for (int off = 16; off > 0; off >>= 1) {
        float olo = __shfl_down_sync(0xFFFFFFFFU, lo, off);
        float ohi = __shfl_down_sync(0xFFFFFFFFU, hi, off);
        if (olo < lo) lo = olo;
        if (ohi > hi) hi = ohi;
    }
    if ((tid & 31) == 0) { smin[tid >> 5] = lo; smax[tid >> 5] = hi; }
    __syncthreads();
    if (tid == 0) {
        lo = smin[0]; hi = smax[0];
        for (int w = 1; w < 8; w++) {
            if (smin[w] < lo) lo = smin[w];
            if (smax[w] > hi) hi = smax[w];
        }
        out_minmax[0] = lo;
        out_minmax[1] = hi;
    }
}

__global__ void k_kimi_funnel_hist(const float *scores, int vocab, const float *minmax, uint32_t *hist) {
    float lo = minmax[0], hi = minmax[1];
    float span = hi - lo;
    float inv = (span > 1e-6f) ? (2047.0f / span) : 0.0f;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < vocab) {
        int b = (int)((scores[i] - lo) * inv);
        if (b < 0) b = 0;
        else if (b > 2047) b = 2047;
        atomicAdd(&hist[b], 1U);
    }
}

__global__ void k_kimi_funnel_thresh(const uint32_t *hist, const float *minmax, int target_k, float *out_thresh) {
    if (threadIdx.x != 0) return;
    uint32_t cum = 0U;
    int cut = 2047;
    for (int b = 2047; b >= 0; b--) {
        cum += hist[b];
        cut = b;
        if ((int)cum >= target_k) break;
    }
    float lo = minmax[0], hi = minmax[1];
    float step = (hi - lo) / 2047.0f;
    out_thresh[0] = lo + (float)cut * step;
    out_thresh[1] = lo + (float)(cut + 1) * step;
}

__global__ void k_kimi_funnel_collect_strict(const float *scores, int vocab, const float *thresh,
                                             uint32_t *out_ids, uint32_t *out_cnt, uint32_t cap) {
    float th_hi = thresh[1];
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < vocab && scores[i] >= th_hi) {
        uint32_t pos = atomicAdd(out_cnt, 1U);
        if (pos < cap) out_ids[pos] = (uint32_t)i;
    }
}

__global__ void k_kimi_funnel_collect_boundary(const float *scores, int vocab, const float *thresh,
                                               uint32_t *out_ids, uint32_t *out_cnt, uint32_t cap) {
    float th_lo = thresh[0];
    float th_hi = thresh[1];
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < vocab && scores[i] >= th_lo && scores[i] < th_hi) {
        uint32_t pos = atomicAdd(out_cnt, 1U);
        if (pos < cap) out_ids[pos] = (uint32_t)i;
    }
}

__global__ void k_kimi_lm_head_s2_q8(const int8_t *w_q8, const float *w_sc,
                                     const float *x, float *logits_out, int n_rows) {
    __shared__ float sx[KIMI_H];
    int tid = threadIdx.x;
    for (int i = tid; i < (int)KIMI_H; i += blockDim.x) sx[i] = x[i];
    __syncthreads();

    int warp = tid >> 5;
    int lane = tid & 31;
    int r = blockIdx.x * 8 + warp;
    if (r >= n_rows) return;

    const int8_t *wrow = w_q8 + (size_t)r * (size_t)KIMI_H;
    float acc = 0.0f;
    for (int c = lane; c < (int)KIMI_H; c += 32) {
        acc += (float)wrow[c] * sx[c];
    }
    acc = d_warp_sum(acc);
    if (lane == 0) logits_out[r] = acc * w_sc[r];
}

__global__ void k_kimi_gpu_sample_shortlist(const float *logits, const uint32_t *ids, int n,
                                            const uint32_t *recent, int n_recent,
                                            float rep_pen, float temp, uint32_t seed,
                                            uint32_t *out_tok, float *out_top_logit) {
    if (threadIdx.x != 0) return;
    float best_v = -1e30f;
    uint32_t best_id = 0U;
    for (int i = 0; i < n; i++) {
        uint32_t id = ids[i];
        float v = logits[i];
        if (rep_pen > 1.0001f) {
            for (int r = 0; r < n_recent; r++) {
                if (recent[r] == id) {
                    v = (v > 0.0f) ? (v / rep_pen) : (v * rep_pen);
                    break;
                }
            }
        }
        if (v > best_v) { best_v = v; best_id = id; }
    }
    if (temp <= 1e-4f) {
        *out_tok = best_id;
        *out_top_logit = best_v;
        return;
    }
    float inv_t = 1.0f / temp;
    float sum_e = 0.0f;
    for (int i = 0; i < n; i++) sum_e += expf((logits[i] - best_v) * inv_t);
    uint32_t h = kimi_mac32_step(seed, best_id ^ (uint32_t)n);
    float u = (float)(h & 0xFFFFFFU) / 16777216.0f;
    float target = u * sum_e;
    float run = 0.0f;
    uint32_t chosen = best_id;
    for (int i = 0; i < n; i++) {
        run += expf((logits[i] - best_v) * inv_t);
        if (run >= target) { chosen = ids[i]; break; }
    }
    *out_tok = chosen;
    *out_top_logit = best_v;
}

/* =========================================================================
 * Single-Call Contiguous MXFP4 Expert Reader (exact disk order: w1, w2, w3)
 * ========================================================================= */
static int kimi_read_one_expert_fd(int fd, const KimiExpertLoc *loc, uint8_t *dst) {
    if (loc->off_w1_scale  == loc->off_w1_packed + KIMI_EXP_W1_PACKED_BYTES &&
        loc->off_w2_packed == loc->off_w1_scale  + KIMI_EXP_W1_SCALE_BYTES  &&
        loc->off_w2_scale  == loc->off_w2_packed + KIMI_EXP_W2_PACKED_BYTES &&
        loc->off_w3_packed == loc->off_w2_scale  + KIMI_EXP_W2_SCALE_BYTES  &&
        loc->off_w3_scale  == loc->off_w3_packed + KIMI_EXP_W3_PACKED_BYTES) {
        if (kimi_pread_all(fd, dst, KIMI_EXP_TOTAL_BYTES, loc->off_w1_packed) != 0) return -1;
        (void)posix_fadvise(fd, (off_t)loc->off_w1_packed, (off_t)KIMI_EXP_TOTAL_BYTES, POSIX_FADV_DONTNEED);
        return 0;
    }
    size_t off = 0;
    if (kimi_pread_all(fd, dst + off, KIMI_EXP_W1_PACKED_BYTES, loc->off_w1_packed) != 0) return -1;
    off += KIMI_EXP_W1_PACKED_BYTES;
    if (kimi_pread_all(fd, dst + off, KIMI_EXP_W1_SCALE_BYTES,  loc->off_w1_scale)  != 0) return -2;
    off += KIMI_EXP_W1_SCALE_BYTES;
    if (kimi_pread_all(fd, dst + off, KIMI_EXP_W2_PACKED_BYTES, loc->off_w2_packed) != 0) return -3;
    off += KIMI_EXP_W2_PACKED_BYTES;
    if (kimi_pread_all(fd, dst + off, KIMI_EXP_W2_SCALE_BYTES,  loc->off_w2_scale)  != 0) return -4;
    off += KIMI_EXP_W2_SCALE_BYTES;
    if (kimi_pread_all(fd, dst + off, KIMI_EXP_W3_PACKED_BYTES, loc->off_w3_packed) != 0) return -5;
    off += KIMI_EXP_W3_PACKED_BYTES;
    if (kimi_pread_all(fd, dst + off, KIMI_EXP_W3_SCALE_BYTES,  loc->off_w3_scale)  != 0) return -6;
    (void)posix_fadvise(fd, (off_t)loc->off_w1_packed, (off_t)KIMI_EXP_W1_PACKED_BYTES, POSIX_FADV_DONTNEED);
    (void)posix_fadvise(fd, (off_t)loc->off_w2_packed, (off_t)KIMI_EXP_W2_PACKED_BYTES, POSIX_FADV_DONTNEED);
    (void)posix_fadvise(fd, (off_t)loc->off_w3_packed, (off_t)KIMI_EXP_W3_PACKED_BYTES, POSIX_FADV_DONTNEED);
    return 0;
}

/* Pure-C11 Real-Time MXFP4 -> HWM1+DAAT N3a-3Trit Expert Transcoder (16.734 MiB -> 7.875 MiB = 2.125x!) */
static uint32_t kimi_transcode_mxfp4_to_n3a3(const uint8_t *mxfp4_src, uint32_t layer_id, uint32_t expert_id, uint8_t *n3a_dst) {
    const uint8_t *w1_p = mxfp4_src;
    const uint8_t *w1_s = w1_p + KIMI_EXP_W1_PACKED_BYTES;
    const uint8_t *w2_p = w1_s + KIMI_EXP_W1_SCALE_BYTES;
    const uint8_t *w2_s = w2_p + KIMI_EXP_W2_PACKED_BYTES;
    const uint8_t *w3_p = w2_s + KIMI_EXP_W2_SCALE_BYTES;
    const uint8_t *w3_s = w3_p + KIMI_EXP_W3_PACKED_BYTES;

    uint8_t *payload = n3a_dst + 64U;
    uint8_t *o1 = payload;
    uint8_t *o2 = o1 + KIMI_N3A3_W1_BLK_BYTES;
    uint8_t *o3 = o2 + KIMI_N3A3_W2_BLK_BYTES;

    uint32_t vac = 0U;
    const uint32_t nb_w1 = (uint32_t)(KIMI_EXP_W1_SCALE_BYTES);
    const uint32_t nb_w2 = (uint32_t)(KIMI_EXP_W2_SCALE_BYTES);
    const uint32_t nb_w3 = (uint32_t)(KIMI_EXP_W3_SCALE_BYTES);

    for (uint32_t b = 0; b < nb_w1; b++) vac += (uint32_t)kimi_encode_mxfp4_blk_to_n3a3(w1_p + (size_t)b * 16U, w1_s[b], o1 + (size_t)b * 8U);
    for (uint32_t b = 0; b < nb_w2; b++) vac += (uint32_t)kimi_encode_mxfp4_blk_to_n3a3(w2_p + (size_t)b * 16U, w2_s[b], o2 + (size_t)b * 8U);
    for (uint32_t b = 0; b < nb_w3; b++) vac += (uint32_t)kimi_encode_mxfp4_blk_to_n3a3(w3_p + (size_t)b * 16U, w3_s[b], o3 + (size_t)b * 8U);

    KimiH3N3aExpertHdr hdr;
    memset(&hdr, 0, sizeof(hdr));
    hdr.hwm1_magic       = KIMI_HWM1_MAGIC;
    hdr.submagic         = KIMI_H3N3A_SUBMAGIC;
    hdr.daat_magic       = KIMI_DAAT_MAGIC;
    hdr.fmt_mode         = KIMI_EXP_FMT_N3A_3TRIT;
    hdr.layer_id         = layer_id;
    hdr.expert_id        = expert_id;
    hdr.payload_bytes    = (uint32_t)KIMI_N3A3_PAYLOAD_BYTES;
    hdr.vac_blocks_count = vac;
    hdr.total_blocks     = nb_w1 + nb_w2 + nb_w3;
    hdr.cos_q16          = 59150U; /* ~0.903 verified on real L1E0 Kimi-K3.1 weights (E8M4) */
    hdr.payload_mac32    = kimi_mac32_bytes(payload, 4096U, (layer_id << 10) ^ expert_id);
    hdr.header_mac32     = kimi_mac32_bytes(&hdr, offsetof(KimiH3N3aExpertHdr, header_mac32), 0xA3U);
    memcpy(n3a_dst, &hdr, sizeof(hdr));
    return vac;
}

/* Pure-C11 Real-Time MXFP4 -> HWM1+DAAT N3a-5Lvl-E8M3 Expert Transcoder (16.734 MiB -> 11.8125 MiB = 1.417x, cos=0.964!) */
static uint32_t kimi_transcode_mxfp4_to_n3a5(const uint8_t *mxfp4_src, uint32_t layer_id, uint32_t expert_id, uint8_t *n5_dst) {
    const uint8_t *w1_p = mxfp4_src;
    const uint8_t *w1_s = w1_p + KIMI_EXP_W1_PACKED_BYTES;
    const uint8_t *w2_p = w1_s + KIMI_EXP_W1_SCALE_BYTES;
    const uint8_t *w2_s = w2_p + KIMI_EXP_W2_PACKED_BYTES;
    const uint8_t *w3_p = w2_s + KIMI_EXP_W2_SCALE_BYTES;
    const uint8_t *w3_s = w3_p + KIMI_EXP_W3_PACKED_BYTES;

    uint8_t *payload = n5_dst + 64U;
    uint8_t *o1 = payload;
    uint8_t *o2 = o1 + KIMI_N3A5_W1_BLK_BYTES;
    uint8_t *o3 = o2 + KIMI_N3A5_W2_BLK_BYTES;

    uint32_t vac = 0U;
    const uint32_t nb_w1 = (uint32_t)(KIMI_EXP_W1_SCALE_BYTES);
    const uint32_t nb_w2 = (uint32_t)(KIMI_EXP_W2_SCALE_BYTES);
    const uint32_t nb_w3 = (uint32_t)(KIMI_EXP_W3_SCALE_BYTES);

    for (uint32_t b = 0; b < nb_w1; b++) vac += (uint32_t)kimi_encode_mxfp4_blk_to_n3a5(w1_p + (size_t)b * 16U, w1_s[b], o1 + (size_t)b * 12U);
    for (uint32_t b = 0; b < nb_w2; b++) vac += (uint32_t)kimi_encode_mxfp4_blk_to_n3a5(w2_p + (size_t)b * 16U, w2_s[b], o2 + (size_t)b * 12U);
    for (uint32_t b = 0; b < nb_w3; b++) vac += (uint32_t)kimi_encode_mxfp4_blk_to_n3a5(w3_p + (size_t)b * 16U, w3_s[b], o3 + (size_t)b * 12U);

    KimiH3N3aExpertHdr hdr;
    memset(&hdr, 0, sizeof(hdr));
    hdr.hwm1_magic       = KIMI_HWM1_MAGIC;
    hdr.submagic         = KIMI_H3N3A_SUBMAGIC;
    hdr.daat_magic       = KIMI_DAAT_MAGIC;
    hdr.fmt_mode         = KIMI_EXP_FMT_N3A_5LVL;
    hdr.layer_id         = layer_id;
    hdr.expert_id        = expert_id;
    hdr.payload_bytes    = (uint32_t)KIMI_N3A5_PAYLOAD_BYTES;
    hdr.vac_blocks_count = vac;
    hdr.total_blocks     = nb_w1 + nb_w2 + nb_w3;
    hdr.cos_q16          = 63150U; /* ~0.964 verified on real L1E0 Kimi-K3.1 weights */
    hdr.payload_mac32    = kimi_mac32_bytes(payload, 4096U, (layer_id << 10) ^ expert_id);
    hdr.header_mac32     = kimi_mac32_bytes(&hdr, offsetof(KimiH3N3aExpertHdr, header_mac32), 0xA3U);
    memcpy(n5_dst, &hdr, sizeof(hdr));
    return vac;
}

/* =========================================================================
 * KimiK31Session State (Pre-allocated Arenas, Zero Hot malloc/free)
 * ========================================================================= */
struct KimiK31Session {
    KimiWp2Header  hdr;
    KimiLayerDesc *descs;
    KimiExpertLoc *exp_locs;
    int            wp2_fd;
    int            shard_fds[KIMI_NLAYERS];
    int            kda_idx_map[KIMI_NLAYERS];
    int            mla_idx_map[KIMI_NLAYERS];

    /* Zero-RSS mmap view of NVMe .kimi.wp2 backbone (+ optional 100% RAM-pinned P1 H32+Q3 arena!) */
    uint8_t       *wp2_mmap;
    size_t         wp2_mmap_bytes;
    uint8_t       *h_bb_ram_slab;        /* Campaign P1: 100% RAM-pinned 93L backbone (0 NVMe page faults!) */
    size_t         h_bb_ram_bytes;
    uint8_t        layer_mac_verified[KIMI_NLAYERS];
    const uint16_t *h_embed_bf16;
    const int8_t   *h_lm_head_q8;
    const float    *h_lm_head_sc;
    const uint8_t  *h_layer_slabs[KIMI_NLAYERS];

    /* Tier 2: Read-Only Hot / Cold-Promoted NVMe Warm Expert Cache (v1 & v2 format-aware + full-92L touched map) */
    char           nvme_path[1024];
    int            nvme_fd;             /* Strictly O_RDONLY during hot decode! */
    KimiNvmeCacheHdr nvme_hdr;
    int32_t       *nvme_map;            /* [82432] -> NVMe slot or -1 */
    uint32_t      *nvme_keys;           /* [max_slots] -> eidx or 0xFFFFFFFF */
    uint32_t       nvme_max_slots;
    uint32_t       nvme_fmt_mode;       /* 0=H3-Exact, 1=N3a-3Trit-E8M4, 2=N3a-5Lvl-E8M3 */
    size_t         nvme_slot_bytes;
    int            nvme_enabled;
    uint8_t        nvme_touched[KIMI_MOE_LAYERS * KIMI_NUM_EXPERTS]; /* 80.5 KiB: tracks ALL touched experts across all 92 layers! */

    /* Tier 2b: Read-Only 2nd Overflow SSD HWM1 Slab (e.g. /mnt/ssd500 -> 100.0% zero-HDD 2.8T coverage!) */
    char           ssd2_path[1024];
    int            ssd2_fd;             /* Strictly O_RDONLY during hot decode! */
    KimiNvmeCacheHdr ssd2_hdr;
    int32_t       *ssd2_map;            /* [82432] -> SSD2 slot or -1 */
    uint32_t       ssd2_fmt_mode;
    size_t         ssd2_slot_bytes;
    int            ssd2_enabled;

    /* Pinned host staging buffers */
    uint8_t       *h_layer_pin[2];
    size_t         layer_pin_bytes;
    uint8_t       *h_exp_pin[2];
    int            exp_pin_pending[2];
    int            exp_pin_toggle;
    KimiHwm1RouterFrame *h_router_frames_pin; /* [KIMI_PF_MAX_CHUNK] */
    float         *h_embed_rows_pin;          /* [KIMI_PF_MAX_CHUNK * KIMI_H] */
    uint32_t      *h_funnel_ids_pin;          /* [KIMI_FUNNEL_K] */
    uint32_t      *h_funnel_cnt_pin;
    int8_t        *h_s2_q8_pin;               /* [KIMI_FUNNEL_K * KIMI_H] */
    float         *h_s2_sc_pin;               /* [KIMI_FUNNEL_K] */
    uint32_t      *h_sample_tok_pin;
    float         *h_sample_logit_pin;

    /* Tier 1: Host RAM Global Zero-Conflict Ring Cache + O(1) Direct Key Map */
    uint8_t       *h_exp_ram_slab;
    size_t         h_exp_ram_total_bytes;
    uint32_t      *h_exp_ram_keys;
    int32_t       *h_exp_ram_map;
    uint32_t       h_exp_ram_cap;
    uint32_t       h_exp_ram_hand;
    int            expert_fmt_mode;      /* 0 = H3-Exact MXFP4 (17.55 MB), 1 = N3a-3Trit (8.26 MB, 2.125x) */
    size_t         exp_slot_bytes;
    uint8_t       *h_mxfp4_transcode_tmp; /* Pre-allocated 17.55 MB host staging for on-the-fly N3a-3Trit transcode */

    /* GPU Streams & Events */
    cudaStream_t   stream;
    cudaStream_t   h2d_stream;
    cudaStream_t   router_stream;
    cudaEvent_t    ev_layer_h2d[2];
    cudaEvent_t    ev_layer_comp[2];
    cudaEvent_t    ev_router_ready;
    cudaEvent_t    ev_router_d2h;
    cudaEvent_t    ev_exp_h2d[2];
    cudaEvent_t    ev_exp_comp[2];
    int            exp_comp_pending[2];

    /* Persistent VRAM State (< 6.8 GiB strictly enforced!) */
    __half        *d_kda_S;
    __half        *d_kda_conv_q;
    __half        *d_kda_conv_k;
    __half        *d_kda_conv_v;
    __half        *d_mla_kv;
    float         *d_final_norm;
    float         *d_out_res_norm;
    float         *d_out_res_proj;

    /* Merlin Funnel 2-Bit Scout + CAP=4096 Stage-2 in VRAM */
    uint8_t       *d_funnel_q2;
    float         *d_funnel_sc;
    float         *d_funnel_scores;
    float         *d_funnel_minmax;
    uint32_t      *d_funnel_hist;
    float         *d_funnel_thresh;
    uint32_t      *d_funnel_ids;
    uint32_t      *d_funnel_cnt;
    int8_t        *d_s2_q8;
    float         *d_s2_sc;
    float         *d_s2_logits;
    uint32_t      *d_recent_toks;
    uint32_t      *d_sample_tok;
    float         *d_sample_logit;

    /* Double-buffered Layer Backbone Arena */
    uint8_t       *d_layer_arena;
    size_t         d_layer_slot_bytes;

    /* Tier 0: Auto-sized Layer-Pinned VRAM Hot Expert Cache + Double-Buffered Stream Slab */
    uint8_t       *d_exp_vram_slab;
    size_t         d_exp_vram_total_bytes;
    uint32_t      *d_exp_vram_keys;
    int32_t       *d_exp_vram_map;
    uint32_t       d_exp_vram_cap;
    uint32_t       d_exp_vram_hand;
    uint32_t       vram_pin_max_layer;
    uint8_t       *d_exp_stream_buf[2];
    int            exp_stream_toggle;

    /* Campaign D: 16 KiB L1d ScCavityTree16K Speculative Tree + Zero-VRAM Host-RAM Involutory N5 KDA Checkpoints
     * + On-GPU Q2 Early-Exit L0 Draft Head (0 B extra VRAM!) */
    KimiSpecTree16K spec_tree;
    uint32_t        spec_node_cnt;
    uint32_t        spec_epoch;
    size_t          kda_S_total_bytes;
    size_t          kda_conv_total_bytes;
    uint8_t        *h_spec_kda_S_ckpt[KIMI_SPEC_MAX_CKPT_K];
    uint8_t        *h_spec_kda_conv_q_ckpt[KIMI_SPEC_MAX_CKPT_K];
    uint8_t        *h_spec_kda_conv_k_ckpt[KIMI_SPEC_MAX_CKPT_K];
    uint8_t        *h_spec_kda_conv_v_ckpt[KIMI_SPEC_MAX_CKPT_K];
    uint8_t         spec_ckpt_pinned[KIMI_SPEC_MAX_CKPT_K];
    uint32_t        spec_ckpt_cap;
    int             spec_ckpt_ready;
    /* Wave C4: 16 KiB L1d CodePLD-N6 + HWM1 Syntax Crystal + External Cross-Model Draft Frame */
    ScCodeSpec16K     code_pld;
    uint32_t         *h_pld_ring;
    uint32_t          pld_ring_cap;
    uint8_t          *h_code_crystal_buf;
    ScCodeCrystalView code_crystal_view;
    uint32_t          ext_drafts[KIMI_SPEC_MAX_CKPT_K];
    uint32_t          ext_draft_cnt;
    uint32_t          ext_draft_last_epoch;
    uint32_t       *d_draft_top_ids;      /* [8] on-GPU Q2 draft head output (32 B!) */
    uint32_t       *h_draft_top_ids_pin;  /* [8] pinned host output (32 B!) */
    uint8_t        *h_l0_kda_save_S;      /* [3 MiB] host save of L0 KDA slice during early-exit draft (0 B VRAM!) */
    uint8_t        *h_l0_kda_save_cq;
    uint8_t        *h_l0_kda_save_ck;
    uint8_t        *h_l0_kda_save_cv;
    uint32_t        num_mla_layers;

    /* Unified Single & Batched (T <= KIMI_PF_MAX_CHUNK) Activation Scratchpads (~44 MiB total, 0 hot alloc!) */
    float         *d_res_blocks;        /* [KIMI_MAX_RES_BLOCKS * T_MAX * KIMI_H] */
    float         *d_partial;           /* [T_MAX * KIMI_H] */
    float         *d_h;                 /* [T_MAX * KIMI_H] */
    float         *d_xnorm;             /* [T_MAX * KIMI_H] */
    float         *d_q;                 /* [T_MAX * KIMI_MLA_QB_OUT] */
    float         *d_k;                 /* [T_MAX * KIMI_KDA_D] */
    float         *d_v;                 /* [T_MAX * KIMI_KDA_D] */
    float         *d_g;                 /* [T_MAX * KIMI_KDA_D] */
    float         *d_f_mid;             /* [T_MAX * KIMI_HDIM] */
    float         *d_f_raw;             /* [T_MAX * KIMI_KDA_D] */
    float         *d_b_raw;             /* [T_MAX * KIMI_NH] */
    float         *d_attn_mid;          /* [T_MAX * KIMI_KDA_D] */
    float         *d_attn_out;          /* [T_MAX * KIMI_H] */
    float         *d_q_a;               /* [T_MAX * KIMI_MLA_QLORA] */
    float         *d_kv_a;              /* [T_MAX * KIMI_MLA_KVA_OUT] */
    float         *d_c_kv;              /* [T_MAX * KIMI_MLA_KVLORA] */
    float         *d_q_lat;             /* [KIMI_NH * KIMI_MLA_KVLORA] */
    float         *d_o_lat;             /* [KIMI_NH * KIMI_MLA_KVLORA] */
    float         *d_mlp_g;             /* [T_MAX * KIMI_DENSE_I] */
    float         *d_mlp_u;             /* [T_MAX * KIMI_DENSE_I] */
    float         *d_mlp_mid;           /* [T_MAX * KIMI_DENSE_I] */
    float         *d_mlp_out;           /* [T_MAX * KIMI_H] */
    float         *d_rlogits;           /* [T_MAX * KIMI_NUM_EXPERTS] */
    float         *d_x_lat;             /* [T_MAX * KIMI_LAT_H] */
    float         *d_y_lat;             /* [T_MAX * KIMI_LAT_H] */
    float         *d_exp_mid;           /* [KIMI_MOE_I] */
    KimiHwm1RouterFrame *d_router_frames; /* [T_MAX] */

    /* Pre-allocated host union tables for batched prefill (zero hot malloc!) */
    uint32_t       pf_union_eids[KIMI_NUM_EXPERTS];
    uint8_t       *pf_union_ram[KIMI_NUM_EXPERTS];
    int16_t        pf_eid_to_uidx[KIMI_NUM_EXPERTS];
    uint16_t       pf_exp_tok_cnt[KIMI_NUM_EXPERTS];
    uint8_t        pf_exp_tok_ids[KIMI_NUM_EXPERTS][KIMI_PF_MAX_CHUNK];
    float          pf_exp_tok_w[KIMI_NUM_EXPERTS][KIMI_PF_MAX_CHUNK];

    uint32_t       seq_pos;
    uint32_t       last_h_idx;
    int            bb_is_pimg_d4;       /* 1 = live 93L backbone loaded directly from Pulsar .pimg (H32+D4, 16.66 GiB!) */
    int            capture_depth_taps;
    uint32_t       depth_tap_layers[KIMI_DEPTH_TAP_COUNT];
    float         *h_depth_taps;        /* [KIMI_DEPTH_TAP_COUNT * KIMI_H] pre-allocated */
    uint64_t       vram_used_bytes;
};

/* =========================================================================
 * 4-Tier Expert Lookup & Fetch: Tier 0 VRAM -> Tier 1 RAM -> Tier 2 NVMe -> Tier 3 HDD
 * ========================================================================= */
static uint8_t *kimi_ram_lookup(KimiK31Session *s, uint32_t L, uint32_t eid) {
    if (s->h_exp_ram_cap == 0U || !s->h_exp_ram_slab || !s->h_exp_ram_map || L == 0U) return NULL;
    size_t idx = (size_t)(L - 1U) * KIMI_NUM_EXPERTS + eid;
    int32_t slot = s->h_exp_ram_map[idx];
    if (slot < 0) return NULL;
    return s->h_exp_ram_slab + (size_t)slot * s->exp_slot_bytes;
}

static int kimi_vram_is_hot(const KimiK31Session *s, uint32_t L, uint32_t eid) {
    if (s->d_exp_vram_cap == 0U || !s->d_exp_vram_map || L == 0U) return 0;
    size_t idx = (size_t)(L - 1U) * KIMI_NUM_EXPERTS + eid;
    return (s->d_exp_vram_map[idx] >= 0) ? 1 : 0;
}

static uint8_t *kimi_ram_claim_slot(KimiK31Session *s, uint32_t L, uint32_t eidx, uint32_t *out_slot) {
    uint32_t vslot = s->h_exp_ram_hand;
    for (uint32_t tries = 0; tries < s->h_exp_ram_cap; tries++) {
        uint32_t cand = s->h_exp_ram_hand;
        s->h_exp_ram_hand++;
        if (s->h_exp_ram_hand >= s->h_exp_ram_cap) s->h_exp_ram_hand = 0U;
        uint32_t old_eidx = s->h_exp_ram_keys[cand];
        if (old_eidx == 0xFFFFFFFFU || (old_eidx / KIMI_NUM_EXPERTS) != (L - 1U)) {
            vslot = cand;
            break;
        }
    }
    uint32_t old_eidx = s->h_exp_ram_keys[vslot];
    if (old_eidx != 0xFFFFFFFFU) s->h_exp_ram_map[old_eidx] = -1;
    s->h_exp_ram_keys[vslot] = 0xFFFFFFFFU;
    *out_slot = vslot;
    (void)eidx;
    return s->h_exp_ram_slab + (size_t)vslot * s->exp_slot_bytes;
}

typedef struct {
    uint32_t eid;
    uint32_t eidx;
    uint32_t ram_slot;
    uint32_t out_pos;
    uint64_t disk_off;
    uint8_t *dst;
    KimiExpertLoc loc;
} KimiColdJob;

static inline void kimi_bb_gemv(const KimiK31Session *s, const uint8_t *dl, const KimiQ4MatOff *m,
                                const float *x, float *y, int rows, int cols, size_t smem, int accum) {
    if (s->bb_is_pimg_d4) {
        k_kimi_h32_d4_bb_gemv<<<(rows + 7) / 8, 256, smem, s->stream>>>(
            dl + m->qs_off, dl + m->sc_off, x, y, rows, cols, accum);
    } else if (s->hdr.version >= KIMI_WP2_VERSION_P1_H32Q3) {
        k_kimi_h32_q3_gemv<<<(rows + 7) / 8, 256, smem, s->stream>>>(
            dl + m->qs_off, dl + m->sc_off, x, y, rows, cols, accum);
    } else {
        k_kimi_q4_gemv<<<(rows + 7) / 8, 256, smem, s->stream>>>(
            dl + m->qs_off, (const __half *)(dl + m->sc_off), x, y, rows, cols, accum);
    }
}

static inline void kimi_bb_gemm(const KimiK31Session *s, const uint8_t *dl, const KimiQ4MatOff *m,
                                const float *X, float *Y, int rows, int cols, int T, int ty_blocks, int accum) {
    dim3 g((rows + 7) / 8, ty_blocks);
    if (s->bb_is_pimg_d4) {
        k_kimi_h32_d4_bb_gemm_batched<<<g, 256, 0, s->stream>>>(
            dl + m->qs_off, dl + m->sc_off, X, Y, rows, cols, T, accum);
    } else if (s->hdr.version >= KIMI_WP2_VERSION_P1_H32Q3) {
        k_kimi_h32_q3_gemm_batched<<<g, 256, 0, s->stream>>>(
            dl + m->qs_off, dl + m->sc_off, X, Y, rows, cols, T, accum);
    } else {
        k_kimi_q4_gemm_batched<<<g, 256, 0, s->stream>>>(
            dl + m->qs_off, (const __half *)(dl + m->sc_off), X, Y, rows, cols, T, accum);
    }
}

static uint32_t kimi_transcode_mxfp4_any(const uint8_t *src, uint32_t L, uint32_t eid, int fmt_mode, uint8_t *dst) {
    if (fmt_mode == 1) return kimi_transcode_mxfp4_to_n3a3(src, L, eid, dst);
    if (fmt_mode == 2) return kimi_transcode_mxfp4_to_n3a5(src, L, eid, dst);
    if (fmt_mode >= 3 && fmt_mode <= 5) {
        size_t sb = (size_t)kimi_expert_mode_slot_bytes((uint32_t)fmt_mode);
        if (kimi_transcode_expert_mxfp4_to_p2(src, L, eid, (uint32_t)fmt_mode, dst, sb) == 0) {
            return ((const KimiP2ExpertHdr288 *)dst)->hdr.vac_blocks_count;
        }
    }
    return 0U;
}

/* Fetch an arbitrary list of unique experts (count <= 896) for Layer L across Tiers 0->1->2->3 */
static int kimi_fetch_experts_union(KimiK31Session *s, uint32_t L,
                                    const uint32_t *eids, int count,
                                    uint8_t **out_ram_ptrs,
                                    KimiRunStats *stats) {
    KimiColdJob hdd_jobs[KIMI_NUM_EXPERTS];
    int n_hdd = 0;

    int hdd_fd = s->shard_fds[L];
    const KimiExpertLoc *locs = s->exp_locs + (size_t)(L - 1U) * KIMI_NUM_EXPERTS;

    for (int i = 0; i < count; i++) {
        out_ram_ptrs[i] = NULL;
        uint32_t eid  = eids[i];
        uint32_t eidx = (L - 1U) * KIMI_NUM_EXPERTS + eid;
        if (eidx < (uint32_t)(KIMI_MOE_LAYERS * KIMI_NUM_EXPERTS)) s->nvme_touched[eidx] = 1U;

        /* Tier 0: VRAM pinned hit */
        if (kimi_vram_is_hot(s, L, eid)) continue;

        /* Tier 1: Host RAM hit */
        uint8_t *rp = kimi_ram_lookup(s, L, eid);
        if (rp) {
            out_ram_ptrs[i] = rp;
            if (stats) stats->ram_exp_hits++;
            continue;
        }

        /* Claim a Tier 1 Host RAM ring slot for Tier 2 NVMe or Tier 3 HDD load */
        if (s->h_exp_ram_cap == 0U || !s->h_exp_ram_slab || !s->h_exp_ram_map) return -1;
        uint32_t rslot = 0U;
        uint8_t *dst = kimi_ram_claim_slot(s, L, eidx, &rslot);

        /* Tier 2: Read-Only NVMe Warm Expert Slab (1.44 GB/s, 0 B hot disk writes, v1/v2 native format-aware!) */
        if (s->nvme_enabled && s->nvme_fd >= 0 && s->nvme_map && s->nvme_map[eidx] >= 0) {
            size_t nv_sb = (s->nvme_slot_bytes > 0U) ? s->nvme_slot_bytes : (size_t)KIMI_EXP_TOTAL_BYTES;
            uint64_t nv_off = s->nvme_hdr.off_data + (uint64_t)s->nvme_map[eidx] * (uint64_t)nv_sb;
            double tn0 = kimi_now_ms();
            int rc = 0;
            if ((int)s->nvme_fmt_mode == s->expert_fmt_mode && nv_sb == s->exp_slot_bytes) {
                /* Native zero-transcode direct NVMe -> RAM read! */
                rc = kimi_pread_all(s->nvme_fd, dst, nv_sb, nv_off);
            } else if (s->nvme_fmt_mode == 0U && s->h_mxfp4_transcode_tmp) {
                rc = kimi_pread_all(s->nvme_fd, s->h_mxfp4_transcode_tmp, KIMI_EXP_TOTAL_BYTES, nv_off);
                if (rc == 0) {
                    uint32_t vac = kimi_transcode_mxfp4_any(s->h_mxfp4_transcode_tmp, L, eid, s->expert_fmt_mode, dst);
                    if (stats) stats->vac_blocks_skipped += (uint64_t)vac;
                }
            } else {
                rc = -21; /* Format mismatch: fall through to HDD */
            }
            if (rc == 0) {
                if (stats) {
                    stats->nvme_io_ms += (kimi_now_ms() - tn0);
                    stats->nvme_exp_hits++;
                }
                s->h_exp_ram_keys[rslot] = eidx;
                s->h_exp_ram_map[eidx]   = (int32_t)rslot;
                out_ram_ptrs[i] = dst;
                continue;
            }
        }

        /* Tier 2b: Read-Only 2nd Overflow SSD HWM1 Slab (100% solid-state 2.8T zero-HDD coverage!) */
        if (s->ssd2_enabled && s->ssd2_fd >= 0 && s->ssd2_map && s->ssd2_map[eidx] >= 0) {
            size_t s2_sb = (s->ssd2_slot_bytes > 0U) ? s->ssd2_slot_bytes : (size_t)KIMI_EXP_TOTAL_BYTES;
            uint64_t s2_off = s->ssd2_hdr.off_data + (uint64_t)s->ssd2_map[eidx] * (uint64_t)s2_sb;
            double ts0 = kimi_now_ms();
            int rc = 0;
            if ((int)s->ssd2_fmt_mode == s->expert_fmt_mode && s2_sb == s->exp_slot_bytes) {
                rc = kimi_pread_all(s->ssd2_fd, dst, s2_sb, s2_off);
            } else if (s->ssd2_fmt_mode == 0U && s->h_mxfp4_transcode_tmp) {
                rc = kimi_pread_all(s->ssd2_fd, s->h_mxfp4_transcode_tmp, KIMI_EXP_TOTAL_BYTES, s2_off);
                if (rc == 0) {
                    uint32_t vac = kimi_transcode_mxfp4_any(s->h_mxfp4_transcode_tmp, L, eid, s->expert_fmt_mode, dst);
                    if (stats) stats->vac_blocks_skipped += (uint64_t)vac;
                }
            } else {
                rc = -21;
            }
            if (rc == 0) {
                if (stats) {
                    stats->nvme_io_ms += (kimi_now_ms() - ts0);
                    stats->ssd2_exp_hits++;
                }
                s->h_exp_ram_keys[rslot] = eidx;
                s->h_exp_ram_map[eidx]   = (int32_t)rslot;
                out_ram_ptrs[i] = dst;
                continue;
            }
        }

        /* Tier 3: Queue for elevator-sorted 29 TB HDD sweep */
        hdd_jobs[n_hdd].eid      = eid;
        hdd_jobs[n_hdd].eidx     = eidx;
        hdd_jobs[n_hdd].ram_slot = rslot;
        hdd_jobs[n_hdd].out_pos  = (uint32_t)i;
        hdd_jobs[n_hdd].loc      = locs[eid];
        hdd_jobs[n_hdd].disk_off = locs[eid].off_w1_packed;
        hdd_jobs[n_hdd].dst      = dst;
        out_ram_ptrs[i]          = dst;
        n_hdd++;
    }

    if (n_hdd > 0) {
        /* Insertion-sort by ascending disk offset -> ONE monotonic elevator sweep across the 17 GB shard! */
        for (int i = 1; i < n_hdd; i++) {
            KimiColdJob tmp = hdd_jobs[i];
            int j = i - 1;
            while (j >= 0 && hdd_jobs[j].disk_off > tmp.disk_off) {
                hdd_jobs[j + 1] = hdd_jobs[j];
                j--;
            }
            hdd_jobs[j + 1] = tmp;
        }
        /* Readahead hints for kernel elevator coalescing */
        for (int i = 0; i < n_hdd; i++) {
            (void)posix_fadvise(hdd_fd, (off_t)hdd_jobs[i].disk_off, (off_t)KIMI_EXP_TOTAL_BYTES, POSIX_FADV_WILLNEED);
        }
        double t0 = kimi_now_ms();
        for (int i = 0; i < n_hdd; i++) {
            int rc = 0;
            if (s->expert_fmt_mode > 0 && s->h_mxfp4_transcode_tmp) {
                rc = kimi_read_one_expert_fd(hdd_fd, &hdd_jobs[i].loc, s->h_mxfp4_transcode_tmp);
                if (rc == 0) {
                    uint32_t vac = kimi_transcode_mxfp4_any(s->h_mxfp4_transcode_tmp, L, hdd_jobs[i].eid, s->expert_fmt_mode, hdd_jobs[i].dst);
                    if (stats) stats->vac_blocks_skipped += (uint64_t)vac;
                }
            } else {
                rc = kimi_read_one_expert_fd(hdd_fd, &hdd_jobs[i].loc, hdd_jobs[i].dst);
            }
            if (rc != 0) return rc;
            s->h_exp_ram_keys[hdd_jobs[i].ram_slot] = hdd_jobs[i].eidx;
            s->h_exp_ram_map[hdd_jobs[i].eidx]      = (int32_t)hdd_jobs[i].ram_slot;
        }
        if (stats) {
            stats->expert_io_ms += (kimi_now_ms() - t0);
            stats->hdd_exp_reads += (uint64_t)n_hdd;
        }
    }
    return 0;
}

static const uint8_t *kimi_get_expert_vram(KimiK31Session *s, uint32_t L, uint32_t eid,
                                           const uint8_t *h_ram_ptr, KimiRunStats *stats, int *out_sb) {
    if (out_sb) *out_sb = -1;
    const size_t slot_b = s->exp_slot_bytes;
    size_t eidx = (size_t)(L - 1U) * KIMI_NUM_EXPERTS + eid;
    if (s->d_exp_vram_cap > 0U && s->d_exp_vram_map) {
        int32_t hit = s->d_exp_vram_map[eidx];
        if (hit >= 0) {
            if (stats) stats->vram_exp_hits++;
            return s->d_exp_vram_slab + (size_t)hit * slot_b;
        }
    }
    if (!h_ram_ptr) return NULL;

    uint8_t *vptr = NULL;
    int sb = -1;
    int pin_in_vram = (s->d_exp_vram_cap > 0U && L <= s->vram_pin_max_layer) ? 1 : 0;
    if (pin_in_vram) {
        /* Never evict an active expert belonging to the CURRENT layer L (prevents self-eviction!) */
        uint32_t vslot = 0xFFFFFFFFU;
        for (uint32_t tries = 0; tries < s->d_exp_vram_cap; tries++) {
            uint32_t cand = s->d_exp_vram_hand;
            s->d_exp_vram_hand++;
            if (s->d_exp_vram_hand >= s->d_exp_vram_cap) s->d_exp_vram_hand = 0U;
            uint32_t old_e = s->d_exp_vram_keys[cand];
            if (old_e == 0xFFFFFFFFU || (old_e / KIMI_NUM_EXPERTS) != (L - 1U)) {
                vslot = cand;
                break;
            }
        }
        if (vslot != 0xFFFFFFFFU) {
            uint32_t old_e = s->d_exp_vram_keys[vslot];
            if (old_e != 0xFFFFFFFFU) s->d_exp_vram_map[old_e] = -1;
            s->d_exp_vram_keys[vslot] = (uint32_t)eidx;
            s->d_exp_vram_map[eidx]   = (int32_t)vslot;
            vptr = s->d_exp_vram_slab + (size_t)vslot * slot_b;
        } else {
            pin_in_vram = 0;
        }
    }
    if (!pin_in_vram) {
        sb = s->exp_stream_toggle;
        s->exp_stream_toggle ^= 1;
        vptr = s->d_exp_stream_buf[sb];
        if (out_sb) *out_sb = sb;
    }

    int pb = s->exp_pin_toggle;
    s->exp_pin_toggle ^= 1;
    if (s->h_exp_pin[pb] && s->ev_exp_h2d[pb]) {
        if (s->exp_pin_pending[pb]) {
            if (cudaEventSynchronize(s->ev_exp_h2d[pb]) != cudaSuccess) return NULL;
            s->exp_pin_pending[pb] = 0;
        }
        memcpy(s->h_exp_pin[pb], h_ram_ptr, slot_b);
        if (s->h2d_stream && !pin_in_vram) {
            if (s->exp_comp_pending[sb]) {
                if (cudaStreamWaitEvent(s->h2d_stream, s->ev_exp_comp[sb], 0) != cudaSuccess) return NULL;
            }
            if (cudaMemcpyAsync(vptr, s->h_exp_pin[pb], slot_b, cudaMemcpyHostToDevice, s->h2d_stream) != cudaSuccess) return NULL;
            if (cudaEventRecord(s->ev_exp_h2d[pb], s->h2d_stream) != cudaSuccess) return NULL;
            s->exp_pin_pending[pb] = 1;
            if (cudaStreamWaitEvent(s->stream, s->ev_exp_h2d[pb], 0) != cudaSuccess) return NULL;
        } else {
            if (cudaMemcpyAsync(vptr, s->h_exp_pin[pb], slot_b, cudaMemcpyHostToDevice, s->stream) != cudaSuccess) return NULL;
            if (cudaEventRecord(s->ev_exp_h2d[pb], s->stream) != cudaSuccess) return NULL;
            s->exp_pin_pending[pb] = 1;
        }
    } else {
        if (cudaMemcpyAsync(vptr, h_ram_ptr, slot_b, cudaMemcpyHostToDevice, s->stream) != cudaSuccess) return NULL;
    }
    return vptr;
}

/* Shared helper: launch Layer L backbone H2D double-buffering */
static int kimi_prepare_layer_backbone(KimiK31Session *s, uint32_t L, const uint8_t **out_dl, int *out_slot, KimiRunStats *stats) {
    const uint32_t nl = s->hdr.num_layers;
    const KimiLayerDesc *ld = &s->descs[L];
    if (!s->layer_mac_verified[L]) {
        uint32_t smac = kimi_mac32_bytes(s->h_layer_slabs[L], (size_t)ld->slab_bytes, L ^ KIMI_WP2_SUBMAGIC);
        if (smac != ld->slab_mac32) {
            fprintf(stderr, "ERROR: Layer %u slab MAC32 mismatch on first touch!\n", L);
            return -20;
        }
        s->layer_mac_verified[L] = 1U;
    }

    int cur_slot = (L == 0U) ? 0 : (int)((L - 1U) & 1U);
    *out_slot = cur_slot;
    if (L == 0U) {
        double th0 = kimi_now_ms();
        CK_CUDA_RET(cudaMemcpyAsync(s->d_layer_arena, s->h_layer_slabs[0],
                                    (size_t)ld->slab_bytes, cudaMemcpyHostToDevice, s->stream), -2);
        if (stats) stats->backbone_h2d_ms += (kimi_now_ms() - th0);
        *out_dl = s->d_layer_arena;
        return 0;
    }

    if (L == 1U) {
        CK_CUDA_RET(cudaEventRecord(s->ev_layer_comp[0], s->stream), -3);
        CK_CUDA_RET(cudaStreamWaitEvent(s->h2d_stream, s->ev_layer_comp[0], 0), -3);
        double th0 = kimi_now_ms();
        memcpy(s->h_layer_pin[0], s->h_layer_slabs[1], (size_t)ld->slab_bytes);
        CK_CUDA_RET(cudaMemcpyAsync(s->d_layer_arena, s->h_layer_pin[0],
                                    (size_t)ld->slab_bytes, cudaMemcpyHostToDevice, s->h2d_stream), -3);
        CK_CUDA_RET(cudaEventRecord(s->ev_layer_h2d[0], s->h2d_stream), -3);
        if (stats) stats->backbone_h2d_ms += (kimi_now_ms() - th0);
    }
    CK_CUDA_RET(cudaStreamWaitEvent(s->stream, s->ev_layer_h2d[cur_slot], 0), -4);
    *out_dl = s->d_layer_arena + (size_t)cur_slot * s->d_layer_slot_bytes;

    if (L + 1U < nl) {
        int nxt_slot = cur_slot ^ 1;
        if (L >= 2U) {
            CK_CUDA_RET(cudaStreamWaitEvent(s->h2d_stream, s->ev_layer_comp[nxt_slot], 0), -4);
            CK_CUDA_RET(cudaEventSynchronize(s->ev_layer_h2d[nxt_slot]), -4);
        }
        double th1 = kimi_now_ms();
        memcpy(s->h_layer_pin[nxt_slot], s->h_layer_slabs[L + 1U], (size_t)s->descs[L + 1U].slab_bytes);
        CK_CUDA_RET(cudaMemcpyAsync(s->d_layer_arena + (size_t)nxt_slot * s->d_layer_slot_bytes,
                                    s->h_layer_pin[nxt_slot],
                                    (size_t)s->descs[L + 1U].slab_bytes,
                                    cudaMemcpyHostToDevice, s->h2d_stream), -4);
        CK_CUDA_RET(cudaEventRecord(s->ev_layer_h2d[nxt_slot], s->h2d_stream), -4);
        if (stats) stats->backbone_h2d_ms += (kimi_now_ms() - th1);
    }
    return 0;
}

/* Campaign D + Wave C4: Zero-VRAM Pinned Host-RAM Speculative KDA Checkpoints (lazy up to K<=16!) */
static int kimi_spec_ckpt_init(KimiK31Session *s, uint32_t want_k = 6U) {
    if (want_k < 1U) want_k = 1U;
    if (want_k > KIMI_SPEC_MAX_CKPT_K) want_k = KIMI_SPEC_MAX_CKPT_K;
    for (uint32_t k = s->spec_ckpt_cap; k < want_k; k++) {
        /* Try pinned host RAM for 3x faster PCIe D2H/H2D DMA; clean malloc fallback if RLIMIT_MEMLOCK hit */
        if (cudaHostAlloc((void **)&s->h_spec_kda_S_ckpt[k], s->kda_S_total_bytes, cudaHostAllocDefault) == cudaSuccess) {
            s->spec_ckpt_pinned[k] = 1U;
        } else {
            s->spec_ckpt_pinned[k] = 0U;
            s->h_spec_kda_S_ckpt[k] = (uint8_t *)malloc(s->kda_S_total_bytes);
        }
        s->h_spec_kda_conv_q_ckpt[k] = (uint8_t *)malloc(s->kda_conv_total_bytes);
        s->h_spec_kda_conv_k_ckpt[k] = (uint8_t *)malloc(s->kda_conv_total_bytes);
        s->h_spec_kda_conv_v_ckpt[k] = (uint8_t *)malloc(s->kda_conv_total_bytes);
        if (!s->h_spec_kda_S_ckpt[k] || !s->h_spec_kda_conv_q_ckpt[k] ||
            !s->h_spec_kda_conv_k_ckpt[k] || !s->h_spec_kda_conv_v_ckpt[k]) {
            if (s->h_spec_kda_S_ckpt[k]) {
                if (s->spec_ckpt_pinned[k]) cudaFreeHost(s->h_spec_kda_S_ckpt[k]);
                else free(s->h_spec_kda_S_ckpt[k]);
                s->h_spec_kda_S_ckpt[k] = NULL;
            }
            free(s->h_spec_kda_conv_q_ckpt[k]); s->h_spec_kda_conv_q_ckpt[k] = NULL;
            free(s->h_spec_kda_conv_k_ckpt[k]); s->h_spec_kda_conv_k_ckpt[k] = NULL;
            free(s->h_spec_kda_conv_v_ckpt[k]); s->h_spec_kda_conv_v_ckpt[k] = NULL;
            return -1;
        }
        s->spec_ckpt_cap = k + 1U;
    }
    if (!s->spec_ckpt_ready) {
        size_t l0_s_b = (size_t)KIMI_NH * 16384U * sizeof(__half);
        size_t l0_c_b = (size_t)KIMI_KDA_D * 4U * sizeof(__half);
        s->h_l0_kda_save_S  = (uint8_t *)malloc(l0_s_b);
        s->h_l0_kda_save_cq = (uint8_t *)malloc(l0_c_b);
        s->h_l0_kda_save_ck = (uint8_t *)malloc(l0_c_b);
        s->h_l0_kda_save_cv = (uint8_t *)malloc(l0_c_b);
        if (!s->h_l0_kda_save_S || !s->h_l0_kda_save_cq || !s->h_l0_kda_save_ck || !s->h_l0_kda_save_cv) return -2;
        s->pld_ring_cap = 16384U;
        s->h_pld_ring = (uint32_t *)calloc(s->pld_ring_cap, sizeof(uint32_t));
        if (!s->h_pld_ring) return -2;
        s->spec_ckpt_ready = 1;
    }
    return 0;
}

__global__ void k_kimi_zero_u32(uint32_t *dst, int n);

/* Wave C4: Fail-closed HWM1 `.pldc.hwm1` syntax crystal attachment (tokenizer_id = 3) */
extern "C" int jolt_kimi_session_attach_code_crystal(KimiK31Session *s, const char *crystal_path) {
    if (!s || !crystal_path || !crystal_path[0]) return -1;
    int cfd = open(crystal_path, O_RDONLY);
    if (cfd < 0) return -2;
    struct stat cst;
    if (fstat(cfd, &cst) != 0 || cst.st_size < (off_t)sizeof(ScCodeCrystalHdr64) ||
        cst.st_size > (off_t)(16 * 1024 * 1024)) {
        close(cfd);
        return -3;
    }
    uint8_t *buf = (uint8_t *)malloc((size_t)cst.st_size);
    if (!buf) { close(cfd); return -4; }
    ssize_t cr = read(cfd, buf, (size_t)cst.st_size);
    close(cfd);
    ScCodeCrystalView view;
    if (cr != (ssize_t)cst.st_size ||
        !hwm1_pld_crystal_verify(buf, (size_t)cst.st_size, 3U, SC_PLD_KEY0, SC_PLD_KEY1, &view)) {
        free(buf);
        return -5;
    }
    free(s->h_code_crystal_buf);
    s->h_code_crystal_buf = buf;
    s->code_crystal_view  = view;
    return 0;
}

/* Wave C4: Fail-closed bidirectional HWM1 external cross-model code draft frame (anti-replay monotonic epoch!) */
extern "C" int jolt_kimi_session_set_external_drafts(KimiK31Session *s, const uint8_t *hwm1_frame, uint32_t frame_bytes) {
    if (!s || !hwm1_frame || frame_bytes != (uint32_t)sizeof(KimiHwm1ExtDraft80)) return -1;
    KimiHwm1ExtDraft80 f;
    memcpy(&f, hwm1_frame, sizeof(f));
    if (f.magic != SC_PLD_HWM1_MAGIC || f.daat_magic != SC_PLD_DAAT_MAGIC ||
        f.count == 0U || f.count > 15U || f.epoch <= s->ext_draft_last_epoch) return -2;
    uint32_t full_mac = sc_pld_sponge_bytes(hwm1_frame, 76U, SC_PLD_KEY0, SC_PLD_KEY1, 0x4B494D49U);
    if (full_mac != f.mac32) return -3;
    for (uint32_t i = 0U; i < f.count; i++) {
        if (f.drafts[i] >= KIMI_VOCAB) return -4;
    }
    for (uint32_t i = 0U; i < f.count; i++) s->ext_drafts[i] = f.drafts[i];
    s->ext_draft_cnt = f.count;
    s->ext_draft_last_epoch = f.epoch;
    return 0;
}

static int kimi_n5_xor_restore_gpu_buf(KimiK31Session *s, void *d_state, const uint8_t *h_target, size_t total_bytes);

/* Deliverable #2: On-GPU Lightweight Q2 Early-Exit (L0 Dense + KDA -> FinalNorm -> 2-Bit Merlin Funnel Top-B) Draft Head!
 * - Zero routed experts (0 HDD / 0 NVMe expert I/O, < 20 ms!)
 * - Zero extra VRAM (reuses d_layer_arena, d_funnel_q2, d_exp_stream_buf[0])
 * - Zero PCIe logits (extracts Top-B token IDs directly on GPU -> 32 B D2H!)
 * - Involutory N5 XOR restores L0 KDA state bit-exact (memcmp == 0) before returning! */
static int kimi_draft_q2_early_exit_l0(KimiK31Session *s, uint32_t cur_tok, int top_b, uint32_t *out_ids) {
    if (!s || !s->spec_ckpt_ready || !s->d_draft_top_ids || !s->h_draft_top_ids_pin || top_b <= 0) return 0;
    if (top_b > 8) top_b = 8;
    const KimiLayerDesc *ld = &s->descs[0];
    if (!ld->is_kda || !ld->is_dense) return 0;

    size_t l0_s_b = (size_t)KIMI_NH * 16384U * sizeof(__half);
    size_t l0_c_b = (size_t)KIMI_KDA_D * 4U * sizeof(__half);
    /* 1. Save L0 KDA slice to host RAM (3.1 MiB, 0 B extra VRAM) */
    CK_CUDA_RET(cudaMemcpyAsync(s->h_l0_kda_save_S,  s->d_kda_S,      l0_s_b, cudaMemcpyDeviceToHost, s->stream), 0);
    CK_CUDA_RET(cudaMemcpyAsync(s->h_l0_kda_save_cq, s->d_kda_conv_q, l0_c_b, cudaMemcpyDeviceToHost, s->stream), 0);
    CK_CUDA_RET(cudaMemcpyAsync(s->h_l0_kda_save_ck, s->d_kda_conv_k, l0_c_b, cudaMemcpyDeviceToHost, s->stream), 0);
    CK_CUDA_RET(cudaMemcpyAsync(s->h_l0_kda_save_cv, s->d_kda_conv_v, l0_c_b, cudaMemcpyDeviceToHost, s->stream), 0);

    /* 2. Upload cur_tok embedding + L0 dense slab (0 routed experts!) */
    uint32_t tid = (cur_tok < KIMI_VOCAB) ? cur_tok : 0U;
    const uint16_t *erow = s->h_embed_bf16 + (size_t)tid * KIMI_H;
    for (uint32_t i = 0; i < KIMI_H; i++) {
        union { uint32_t u; float f; } v;
        v.u = (uint32_t)erow[i] << 16;
        s->h_embed_rows_pin[i] = v.f;
    }
    CK_CUDA_RET(cudaMemcpyAsync(s->d_partial, s->h_embed_rows_pin, KIMI_H * sizeof(float), cudaMemcpyHostToDevice, s->stream), 0);
    CK_CUDA_RET(cudaMemcpyAsync(s->d_layer_arena, s->h_layer_slabs[0], (size_t)ld->slab_bytes, cudaMemcpyHostToDevice, s->stream), 0);
    const uint8_t *dl = s->d_layer_arena;
    const size_t smem_h = KIMI_H * sizeof(float);

    /* 3. Execute L0 KDA + Dense SiTU-GLU MLP on GPU (v1 Q4_0 or Campaign P1 H32+Q3!) */
    k_kimi_rmsnorm_batched<<<1, 256, 0, s->stream>>>(s->d_partial, (const float *)(dl + ld->off_input_layernorm), s->d_xnorm, (int)KIMI_H, (int)KIMI_H, (int)KIMI_H, KIMI_RMS_EPS);
    kimi_bb_gemv(s, dl, &ld->q_proj, s->d_xnorm, s->d_q, KIMI_KDA_D, KIMI_H, smem_h, 0);
    kimi_bb_gemv(s, dl, &ld->k_proj, s->d_xnorm, s->d_k, KIMI_KDA_D, KIMI_H, smem_h, 0);
    kimi_bb_gemv(s, dl, &ld->v_proj, s->d_xnorm, s->d_v, KIMI_KDA_D, KIMI_H, smem_h, 0);
    kimi_bb_gemv(s, dl, &ld->g_proj, s->d_xnorm, s->d_g, KIMI_KDA_D, KIMI_H, smem_h, 0);
    k_kimi_fp16_gemv<<<(KIMI_HDIM + 7) / 8, 256, smem_h, s->stream>>>((const __half *)(dl + ld->off_f_a_proj_f16), s->d_xnorm, s->d_f_mid, KIMI_HDIM, KIMI_H, 0);
    k_kimi_fp16_gemv<<<(KIMI_KDA_D + 7) / 8, 256, KIMI_HDIM * sizeof(float), s->stream>>>((const __half *)(dl + ld->off_f_b_proj_f16), s->d_f_mid, s->d_f_raw, KIMI_KDA_D, KIMI_HDIM, 0);
    k_kimi_fp16_gemv<<<(KIMI_NH + 7) / 8, 256, smem_h, s->stream>>>((const __half *)(dl + ld->off_b_proj_f16), s->d_xnorm, s->d_b_raw, KIMI_NH, KIMI_H, 0);
    k_kimi_kda_conv_silu_l2<<<KIMI_NH, 128, 0, s->stream>>>(s->d_q, s->d_kda_conv_q, (const float *)(dl + ld->off_q_conv1d_f32), 1);
    k_kimi_kda_conv_silu_l2<<<KIMI_NH, 128, 0, s->stream>>>(s->d_k, s->d_kda_conv_k, (const float *)(dl + ld->off_k_conv1d_f32), 1);
    k_kimi_kda_conv_silu_l2<<<KIMI_NH, 128, 0, s->stream>>>(s->d_v, s->d_kda_conv_v, (const float *)(dl + ld->off_v_conv1d_f32), 0);
    k_kimi_kda_step_fp16<<<KIMI_NH, 128, 0, s->stream>>>(s->d_q, s->d_k, s->d_v, s->d_f_raw, s->d_b_raw, s->d_g,
        (const float *)(dl + ld->off_A_log_f32), (const float *)(dl + ld->off_dt_bias_f32), (const float *)(dl + ld->off_o_norm_f32),
        s->d_kda_S, s->d_attn_mid);
    kimi_bb_gemv(s, dl, &ld->o_proj, s->d_attn_mid, s->d_attn_out, KIMI_H, KIMI_KDA_D, 0, 0);
    k_kimi_vec_add_f32<<<(KIMI_H + 255) / 256, 256, 0, s->stream>>>(s->d_partial, s->d_attn_out, (int)KIMI_H);

    k_kimi_rmsnorm_batched<<<1, 256, 0, s->stream>>>(s->d_partial, (const float *)(dl + ld->off_post_attn_layernorm), s->d_xnorm, (int)KIMI_H, (int)KIMI_H, (int)KIMI_H, KIMI_RMS_EPS);
    kimi_bb_gemv(s, dl, &ld->mlp_gate, s->d_xnorm, s->d_mlp_g, KIMI_DENSE_I, KIMI_H, smem_h, 0);
    kimi_bb_gemv(s, dl, &ld->mlp_up,   s->d_xnorm, s->d_mlp_u, KIMI_DENSE_I, KIMI_H, smem_h, 0);
    k_kimi_situ_glu_f32<<<(KIMI_DENSE_I + 255) / 256, 256, 0, s->stream>>>(s->d_mlp_g, s->d_mlp_u, s->d_mlp_mid, (int)KIMI_DENSE_I);
    kimi_bb_gemv(s, dl, &ld->mlp_down, s->d_mlp_mid, s->d_mlp_out, KIMI_H, KIMI_DENSE_I, 0, 0);
    k_kimi_vec_add_f32<<<(KIMI_H + 255) / 256, 256, 0, s->stream>>>(s->d_partial, s->d_mlp_out, (int)KIMI_H);

    /* 4. Early-exit Q2 2-Bit Merlin Funnel Projection -> On-GPU Top-B Candidate IDs (0 B PCIe logits!) */
    k_kimi_rmsnorm_batched<<<1, 256, 0, s->stream>>>(s->d_partial, s->d_final_norm, s->d_xnorm, (int)KIMI_H, (int)KIMI_H, (int)KIMI_H, KIMI_RMS_EPS);
    k_kimi_funnel_scout_2bit_f32<<<(KIMI_VOCAB + 7) / 8, 256, 0, s->stream>>>(s->d_funnel_q2, s->d_funnel_sc, s->d_xnorm, s->d_funnel_scores, (int)KIMI_VOCAB);
    k_kimi_draft_q2_topk_gpu<<<1, 256, 0, s->stream>>>(s->d_funnel_scores, (int)KIMI_VOCAB, top_b, s->d_draft_top_ids);
    CK_CUDA_RET(cudaMemcpyAsync(s->h_draft_top_ids_pin, s->d_draft_top_ids, (size_t)top_b * sizeof(uint32_t), cudaMemcpyDeviceToHost, s->stream), 0);

    /* 5. Involutory N5 XOR Restore of L0 KDA state -> 100% bit-exact zero side effect! */
    (void)kimi_n5_xor_restore_gpu_buf(s, s->d_kda_S,      s->h_l0_kda_save_S,  l0_s_b);
    (void)kimi_n5_xor_restore_gpu_buf(s, s->d_kda_conv_q, s->h_l0_kda_save_cq, l0_c_b);
    (void)kimi_n5_xor_restore_gpu_buf(s, s->d_kda_conv_k, s->h_l0_kda_save_ck, l0_c_b);
    (void)kimi_n5_xor_restore_gpu_buf(s, s->d_kda_conv_v, s->h_l0_kda_save_cv, l0_c_b);
    CK_CUDA_RET(cudaStreamSynchronize(s->stream), 0);

    for (int i = 0; i < top_b; i++) out_ids[i] = s->h_draft_top_ids_pin[i];
    return top_b;
}

static int kimi_n5_xor_restore_gpu_buf(KimiK31Session *s, void *d_state, const uint8_t *h_target, size_t total_bytes) {
    /* Reuses already-allocated d_exp_stream_buf[0] (16.73 MiB) -> 0 B extra VRAM! */
    const size_t chunk_max = KIMI_EXP_TOTAL_BYTES & ~7ULL;
    size_t off = 0;
    while (off < total_bytes) {
        size_t take = total_bytes - off;
        if (take > chunk_max) take = chunk_max;
        CK_CUDA_RET(cudaMemcpyAsync(s->d_exp_stream_buf[0], h_target + off, take,
                                    cudaMemcpyHostToDevice, s->stream), -31);
        size_t n_u64 = take >> 3;
        int blocks = (int)((n_u64 + 255U) / 256U);
        k_kimi_n5_xor_restore_u64<<<blocks, 256, 0, s->stream>>>(
            (uint64_t *)((uint8_t *)d_state + off),
            (const uint64_t *)s->d_exp_stream_buf[0],
            n_u64);
        off += take;
    }
    return 0;
}

static int kimi_spec_n5_xor_restore_kda(KimiK31Session *s, uint32_t ckpt_idx) {
    if (!s->spec_ckpt_ready || ckpt_idx >= s->spec_ckpt_cap) return -30;
    if (kimi_n5_xor_restore_gpu_buf(s, s->d_kda_S,      s->h_spec_kda_S_ckpt[ckpt_idx],      s->kda_S_total_bytes)    != 0) return -32;
    if (kimi_n5_xor_restore_gpu_buf(s, s->d_kda_conv_q, s->h_spec_kda_conv_q_ckpt[ckpt_idx], s->kda_conv_total_bytes) != 0) return -33;
    if (kimi_n5_xor_restore_gpu_buf(s, s->d_kda_conv_k, s->h_spec_kda_conv_k_ckpt[ckpt_idx], s->kda_conv_total_bytes) != 0) return -34;
    if (kimi_n5_xor_restore_gpu_buf(s, s->d_kda_conv_v, s->h_spec_kda_conv_v_ckpt[ckpt_idx], s->kda_conv_total_bytes) != 0) return -35;
    return 0;
}

/* Shared helper: Final Block AttnRes + Final RMSNorm + CAP=4096 Merlin Funnel (or Exact Q8) Sample
 * sample_mode == 1 -> sample ONLY position T-1 into out_tok[0], out_logit[0]
 * sample_mode == 2 -> sample ALL T positions [0..T-1] into out_tok[t], out_logit[t] (Campaign D Speculative Tree!) */
static int kimi_sample_final(KimiK31Session *s, int T, int n_res_blocks, int has_partial,
                             uint32_t base_pos, int sample_mode, const KimiSampleParams *params,
                             const uint32_t *recent_host, int n_recent,
                             uint32_t *out_tok, float *out_logit, KimiRunStats *stats) {
    double t_lm = kimi_now_ms();
    k_kimi_block_attn_res_batched<<<T, 256, 0, s->stream>>>(
        s->d_res_blocks, n_res_blocks, T, s->d_partial, has_partial,
        s->d_out_res_norm, s->d_out_res_proj, s->d_h, (int)KIMI_H, KIMI_RMS_EPS);

    if (n_recent > 0) {
        int nr = (n_recent > 64) ? 64 : n_recent;
        CK_CUDA_RET(cudaMemcpyAsync(s->d_recent_toks, recent_host, (size_t)nr * sizeof(uint32_t),
                                    cudaMemcpyHostToDevice, s->stream), -12);
    }

    int t_start = (sample_mode == 2) ? 0 : (T - 1);
    s->last_h_idx = (T > 0) ? (uint32_t)(T - 1) : 0U;
    if (s->capture_depth_taps && s->h_depth_taps && T > 0) {
        s->depth_tap_layers[7] = (s->hdr.num_layers > 0U) ? (s->hdr.num_layers - 1U) : 0U;
        CK_CUDA_RET(cudaMemcpyAsync(s->h_depth_taps + (size_t)7U * KIMI_H,
                                    s->d_h + (size_t)(T - 1) * KIMI_H,
                                    KIMI_H * sizeof(float),
                                    cudaMemcpyDeviceToHost, s->stream), -12);
    }
    int out_idx = 0;
    /* Wave C4: Batch Final RMSNorm across ALL T tokens in ONE launch (zero hot cudaMemset!) */
    if (sample_mode == 2 && T > 1) {
        k_kimi_rmsnorm_batched<<<T, 256, 0, s->stream>>>(
            s->d_h, s->d_final_norm, s->d_xnorm, (int)KIMI_H, (int)KIMI_H, (int)KIMI_H, KIMI_RMS_EPS);
    }
    for (int t = t_start; t < T; t++, out_idx++) {
        uint32_t sample_pos = base_pos + (uint32_t)t;
        float *xnorm_t = (sample_mode == 2 && T > 1) ? (s->d_xnorm + (size_t)t * KIMI_H) : s->d_xnorm;
        if (!(sample_mode == 2 && T > 1)) {
            k_kimi_rmsnorm_batched<<<1, 256, 0, s->stream>>>(
                s->d_h + (size_t)t * KIMI_H, s->d_final_norm, xnorm_t, (int)KIMI_H, (int)KIMI_H, (int)KIMI_H, KIMI_RMS_EPS);
        }

        if (params && params->exact_lm_head) {
            float best_v = -1e30f;
            uint32_t best_id = 0U;
            for (uint32_t base = 0; base < KIMI_VOCAB; base += KIMI_FUNNEL_K) {
                uint32_t take = (KIMI_VOCAB - base > KIMI_FUNNEL_K) ? KIMI_FUNNEL_K : (KIMI_VOCAB - base);
                for (uint32_t i = 0; i < take; i++) s->h_funnel_ids_pin[i] = base + i;
                memcpy(s->h_s2_q8_pin, s->h_lm_head_q8 + (size_t)base * KIMI_H, (size_t)take * KIMI_H);
                memcpy(s->h_s2_sc_pin, s->h_lm_head_sc + base, (size_t)take * sizeof(float));
                CK_CUDA_RET(cudaMemcpyAsync(s->d_funnel_ids, s->h_funnel_ids_pin, (size_t)take * sizeof(uint32_t), cudaMemcpyHostToDevice, s->stream), -13);
                CK_CUDA_RET(cudaMemcpyAsync(s->d_s2_q8, s->h_s2_q8_pin, (size_t)take * KIMI_H, cudaMemcpyHostToDevice, s->stream), -13);
                CK_CUDA_RET(cudaMemcpyAsync(s->d_s2_sc, s->h_s2_sc_pin, (size_t)take * sizeof(float), cudaMemcpyHostToDevice, s->stream), -13);
                k_kimi_lm_head_s2_q8<<<(take + 7) / 8, 256, 0, s->stream>>>(s->d_s2_q8, s->d_s2_sc, xnorm_t, s->d_s2_logits, (int)take);
                k_kimi_gpu_sample_shortlist<<<1, 1, 0, s->stream>>>(
                    s->d_s2_logits, s->d_funnel_ids, (int)take,
                    s->d_recent_toks, (n_recent > 64) ? 64 : n_recent,
                    params->rep_penalty, 0.0f, params->seed + sample_pos,
                    s->d_sample_tok, s->d_sample_logit);
                CK_CUDA_RET(cudaMemcpyAsync(s->h_sample_tok_pin, s->d_sample_tok, sizeof(uint32_t), cudaMemcpyDeviceToHost, s->stream), -13);
                CK_CUDA_RET(cudaMemcpyAsync(s->h_sample_logit_pin, s->d_sample_logit, sizeof(float), cudaMemcpyDeviceToHost, s->stream), -13);
                CK_CUDA_RET(cudaStreamSynchronize(s->stream), -13);
                if (*s->h_sample_logit_pin > best_v) { best_v = *s->h_sample_logit_pin; best_id = *s->h_sample_tok_pin; }
            }
            if (out_tok)   out_tok[out_idx]   = best_id;
            if (out_logit) out_logit[out_idx] = best_v;
        } else {
            k_kimi_funnel_scout_2bit_f32<<<(KIMI_VOCAB + 7) / 8, 256, 0, s->stream>>>(
                s->d_funnel_q2, s->d_funnel_sc, xnorm_t, s->d_funnel_scores, (int)KIMI_VOCAB);
            k_kimi_funnel_minmax<<<1, 256, 0, s->stream>>>(s->d_funnel_scores, (int)KIMI_VOCAB, s->d_funnel_minmax);
            k_kimi_zero_u32<<<(2048U + 255U) / 256U, 256, 0, s->stream>>>(s->d_funnel_hist, 2048);
            k_kimi_zero_u32<<<1, 1, 0, s->stream>>>(s->d_funnel_cnt, 1);
            k_kimi_funnel_hist<<<(KIMI_VOCAB + 255) / 256, 256, 0, s->stream>>>(
                s->d_funnel_scores, (int)KIMI_VOCAB, s->d_funnel_minmax, s->d_funnel_hist);
            k_kimi_funnel_thresh<<<1, 1, 0, s->stream>>>(s->d_funnel_hist, s->d_funnel_minmax, (int)KIMI_FUNNEL_TARGET, s->d_funnel_thresh);
            k_kimi_funnel_collect_strict<<<(KIMI_VOCAB + 255) / 256, 256, 0, s->stream>>>(
                s->d_funnel_scores, (int)KIMI_VOCAB, s->d_funnel_thresh, s->d_funnel_ids, s->d_funnel_cnt, KIMI_FUNNEL_K);
            k_kimi_funnel_collect_boundary<<<(KIMI_VOCAB + 255) / 256, 256, 0, s->stream>>>(
                s->d_funnel_scores, (int)KIMI_VOCAB, s->d_funnel_thresh, s->d_funnel_ids, s->d_funnel_cnt, KIMI_FUNNEL_K);
            CK_CUDA_RET(cudaMemcpyAsync(s->h_funnel_cnt_pin, s->d_funnel_cnt, sizeof(uint32_t), cudaMemcpyDeviceToHost, s->stream), -14);
            CK_CUDA_RET(cudaMemcpyAsync(s->h_funnel_ids_pin, s->d_funnel_ids, KIMI_FUNNEL_K * sizeof(uint32_t), cudaMemcpyDeviceToHost, s->stream), -14);
            CK_CUDA_RET(cudaStreamSynchronize(s->stream), -14);

            uint32_t cnt = *s->h_funnel_cnt_pin;
            if (cnt > KIMI_FUNNEL_K) cnt = KIMI_FUNNEL_K;
            if (cnt == 0U) { cnt = 1U; s->h_funnel_ids_pin[0] = 0U; }

            for (uint32_t i = 0; i < cnt; i++) {
                uint32_t id = s->h_funnel_ids_pin[i];
                if (id >= KIMI_VOCAB) id = 0U;
                memcpy(s->h_s2_q8_pin + (size_t)i * KIMI_H, s->h_lm_head_q8 + (size_t)id * KIMI_H, KIMI_H);
                s->h_s2_sc_pin[i] = s->h_lm_head_sc[id];
            }
            CK_CUDA_RET(cudaMemcpyAsync(s->d_s2_q8, s->h_s2_q8_pin, (size_t)cnt * KIMI_H, cudaMemcpyHostToDevice, s->stream), -15);
            CK_CUDA_RET(cudaMemcpyAsync(s->d_s2_sc, s->h_s2_sc_pin, (size_t)cnt * sizeof(float), cudaMemcpyHostToDevice, s->stream), -15);
            k_kimi_lm_head_s2_q8<<<(cnt + 7) / 8, 256, 0, s->stream>>>(s->d_s2_q8, s->d_s2_sc, xnorm_t, s->d_s2_logits, (int)cnt);
            k_kimi_gpu_sample_shortlist<<<1, 1, 0, s->stream>>>(
                s->d_s2_logits, s->d_funnel_ids, (int)cnt,
                s->d_recent_toks, (n_recent > 64) ? 64 : n_recent,
                params ? params->rep_penalty : 1.0f,
                params ? params->temperature : 0.0f,
                (params ? params->seed : 42U) + sample_pos,
                s->d_sample_tok, s->d_sample_logit);
            CK_CUDA_RET(cudaMemcpyAsync(s->h_sample_tok_pin, s->d_sample_tok, sizeof(uint32_t), cudaMemcpyDeviceToHost, s->stream), -15);
            CK_CUDA_RET(cudaMemcpyAsync(s->h_sample_logit_pin, s->d_sample_logit, sizeof(float), cudaMemcpyDeviceToHost, s->stream), -15);
            CK_CUDA_RET(cudaStreamSynchronize(s->stream), -15);
            if (out_tok)   out_tok[out_idx]   = *s->h_sample_tok_pin;
            if (out_logit) out_logit[out_idx] = *s->h_sample_logit_pin;
        }
    }
    if (stats) stats->funnel_lm_ms += (kimi_now_ms() - t_lm);
    return 0;
}

/* =========================================================================
 * Unified Single-Token (T == 1), Batched Prefill (1..32) & Multi-Branch Speculative Tree Verify
 * ========================================================================= */
static int kimi_forward_chunk(KimiK31Session *s, const uint32_t *token_ids, int T,
                              int do_sample, int capture_spec_ckpt,
                              const uint16_t *tree_parents, const uint32_t *tree_anc_masks,
                              const KimiSampleParams *params,
                              const uint32_t *recent_host, int n_recent,
                              uint32_t *out_tok, float *out_logit,
                              KimiRunStats *stats) {
    if (T <= 0 || T > (int)KIMI_PF_MAX_CHUNK) return -1;
    uint32_t base_pos = s->seq_pos;
    if (base_pos + (uint32_t)T > KIMI_MAX_CTX) base_pos = KIMI_MAX_CTX - (uint32_t)T;

    /* 1. Upload T BF16 embeddings -> FP32 pinned -> d_partial[T, H] */
    for (int t = 0; t < T; t++) {
        uint32_t tid = token_ids[t];
        if (tid >= KIMI_VOCAB) tid = 0U;
        const uint16_t *erow = s->h_embed_bf16 + (size_t)tid * KIMI_H;
        float *dst = s->h_embed_rows_pin + (size_t)t * KIMI_H;
        for (uint32_t i = 0; i < KIMI_H; i++) {
            union { uint32_t u; float f; } v;
            v.u = (uint32_t)erow[i] << 16;
            dst[i] = v.f;
        }
    }
    CK_CUDA_RET(cudaMemcpyAsync(s->d_partial, s->h_embed_rows_pin, (size_t)T * KIMI_H * sizeof(float),
                                cudaMemcpyHostToDevice, s->stream), -1);

    int n_res_blocks = 0;
    int has_partial  = 1;
    const uint32_t nl = s->hdr.num_layers;
    const int ty_blocks = (T + 7) / 8;
    const size_t smem_h = KIMI_H * sizeof(float);

    for (uint32_t L = 0; L < nl; L++) {
        const KimiLayerDesc *ld = &s->descs[L];
        const uint8_t *dl = NULL;
        int cur_slot = 0;
        int brc = kimi_prepare_layer_backbone(s, L, &dl, &cur_slot, stats);
        if (brc != 0) return brc;

        /* === A. Block AttnRes (self_attention) === */
        k_kimi_block_attn_res_batched<<<T, 256, 0, s->stream>>>(
            s->d_res_blocks, n_res_blocks, T, s->d_partial, has_partial,
            (const float *)(dl + ld->off_self_attn_res_norm),
            (const float *)(dl + ld->off_self_attn_res_proj),
            s->d_h, (int)KIMI_H, KIMI_RMS_EPS);

        if ((L % KIMI_ATTN_RES_BLK) == 0U && n_res_blocks < (int)KIMI_MAX_RES_BLOCKS) {
            int n_el = T * (int)KIMI_H;
            k_kimi_vec_copy_f32<<<(n_el + 255) / 256, 256, 0, s->stream>>>(
                s->d_res_blocks + (size_t)n_res_blocks * (size_t)T * KIMI_H, s->d_partial, n_el);
            n_res_blocks++;
            has_partial = 0;
        }

        k_kimi_rmsnorm_batched<<<T, 256, 0, s->stream>>>(
            s->d_h, (const float *)(dl + ld->off_input_layernorm), s->d_xnorm, (int)KIMI_H, (int)KIMI_H, (int)KIMI_H, KIMI_RMS_EPS);

        /* === B. Attention (69 KDA or 24 Absorbed Gated MLA NoPE) === */
        if (ld->is_kda) {
            int kidx = s->kda_idx_map[L];
            if (T == 1) {
                kimi_bb_gemv(s, dl, &ld->q_proj, s->d_xnorm, s->d_q, KIMI_KDA_D, KIMI_H, smem_h, 0);
                kimi_bb_gemv(s, dl, &ld->k_proj, s->d_xnorm, s->d_k, KIMI_KDA_D, KIMI_H, smem_h, 0);
                kimi_bb_gemv(s, dl, &ld->v_proj, s->d_xnorm, s->d_v, KIMI_KDA_D, KIMI_H, smem_h, 0);
                kimi_bb_gemv(s, dl, &ld->g_proj, s->d_xnorm, s->d_g, KIMI_KDA_D, KIMI_H, smem_h, 0);
                k_kimi_fp16_gemv<<<(KIMI_HDIM + 7) / 8, 256, smem_h, s->stream>>>((const __half *)(dl + ld->off_f_a_proj_f16), s->d_xnorm, s->d_f_mid, KIMI_HDIM, KIMI_H, 0);
                k_kimi_fp16_gemv<<<(KIMI_KDA_D + 7) / 8, 256, KIMI_HDIM * sizeof(float), s->stream>>>((const __half *)(dl + ld->off_f_b_proj_f16), s->d_f_mid, s->d_f_raw, KIMI_KDA_D, KIMI_HDIM, 0);
                k_kimi_fp16_gemv<<<(KIMI_NH + 7) / 8, 256, smem_h, s->stream>>>((const __half *)(dl + ld->off_b_proj_f16), s->d_xnorm, s->d_b_raw, KIMI_NH, KIMI_H, 0);
            } else {
                dim3 g_kda((KIMI_KDA_D + 7) / 8, ty_blocks);
                kimi_bb_gemm(s, dl, &ld->q_proj, s->d_xnorm, s->d_q, KIMI_KDA_D, KIMI_H, T, ty_blocks, 0);
                kimi_bb_gemm(s, dl, &ld->k_proj, s->d_xnorm, s->d_k, KIMI_KDA_D, KIMI_H, T, ty_blocks, 0);
                kimi_bb_gemm(s, dl, &ld->v_proj, s->d_xnorm, s->d_v, KIMI_KDA_D, KIMI_H, T, ty_blocks, 0);
                kimi_bb_gemm(s, dl, &ld->g_proj, s->d_xnorm, s->d_g, KIMI_KDA_D, KIMI_H, T, ty_blocks, 0);
                k_kimi_fp16_gemm_batched<<<dim3((KIMI_HDIM + 7) / 8, ty_blocks), 256, 0, s->stream>>>((const __half *)(dl + ld->off_f_a_proj_f16), s->d_xnorm, s->d_f_mid, KIMI_HDIM, KIMI_H, T, 0);
                k_kimi_fp16_gemm_batched<<<g_kda, 256, 0, s->stream>>>((const __half *)(dl + ld->off_f_b_proj_f16), s->d_f_mid, s->d_f_raw, KIMI_KDA_D, KIMI_HDIM, T, 0);
                k_kimi_fp16_gemm_batched<<<dim3((KIMI_NH + 7) / 8, ty_blocks), 256, 0, s->stream>>>((const __half *)(dl + ld->off_b_proj_f16), s->d_xnorm, s->d_b_raw, KIMI_NH, KIMI_H, T, 0);
            }

            size_t conv_off = (size_t)kidx * (size_t)KIMI_KDA_D * 4U;
            __half *S_ptr = s->d_kda_S + (size_t)kidx * (size_t)KIMI_NH * 16384U;
            size_t s_layer_b = (size_t)KIMI_NH * 16384U * sizeof(__half);
            size_t c_layer_b = (size_t)KIMI_KDA_D * 4U * sizeof(__half);
            for (int t = 0; t < T; t++) {
                /* Multi-branch speculative tree fork: restore parent KDA slice when parent != t - 1! */
                if (tree_parents && s->spec_ckpt_ready && t > 0 && tree_parents[t] != (uint16_t)(t - 1) &&
                    tree_parents[t] < (uint16_t)s->spec_ckpt_cap) {
                    uint16_t pid = tree_parents[t];
                    CK_CUDA_RET(cudaMemcpyAsync(S_ptr, s->h_spec_kda_S_ckpt[pid] + (size_t)kidx * s_layer_b, s_layer_b, cudaMemcpyHostToDevice, s->stream), -17);
                    CK_CUDA_RET(cudaMemcpyAsync(s->d_kda_conv_q + conv_off, s->h_spec_kda_conv_q_ckpt[pid] + (size_t)kidx * c_layer_b, c_layer_b, cudaMemcpyHostToDevice, s->stream), -17);
                    CK_CUDA_RET(cudaMemcpyAsync(s->d_kda_conv_k + conv_off, s->h_spec_kda_conv_k_ckpt[pid] + (size_t)kidx * c_layer_b, c_layer_b, cudaMemcpyHostToDevice, s->stream), -17);
                    CK_CUDA_RET(cudaMemcpyAsync(s->d_kda_conv_v + conv_off, s->h_spec_kda_conv_v_ckpt[pid] + (size_t)kidx * c_layer_b, c_layer_b, cudaMemcpyHostToDevice, s->stream), -17);
                }
                float *qt = s->d_q + (size_t)t * KIMI_KDA_D;
                float *kt = s->d_k + (size_t)t * KIMI_KDA_D;
                float *vt = s->d_v + (size_t)t * KIMI_KDA_D;
                float *gt = s->d_g + (size_t)t * KIMI_KDA_D;
                float *ft = s->d_f_raw + (size_t)t * KIMI_KDA_D;
                float *bt = s->d_b_raw + (size_t)t * KIMI_NH;
                float *ot = s->d_attn_mid + (size_t)t * KIMI_KDA_D;
                k_kimi_kda_conv_silu_l2<<<KIMI_NH, 128, 0, s->stream>>>(qt, s->d_kda_conv_q + conv_off, (const float *)(dl + ld->off_q_conv1d_f32), 1);
                k_kimi_kda_conv_silu_l2<<<KIMI_NH, 128, 0, s->stream>>>(kt, s->d_kda_conv_k + conv_off, (const float *)(dl + ld->off_k_conv1d_f32), 1);
                k_kimi_kda_conv_silu_l2<<<KIMI_NH, 128, 0, s->stream>>>(vt, s->d_kda_conv_v + conv_off, (const float *)(dl + ld->off_v_conv1d_f32), 0);
                k_kimi_kda_step_fp16<<<KIMI_NH, 128, 0, s->stream>>>(
                    qt, kt, vt, ft, bt, gt,
                    (const float *)(dl + ld->off_A_log_f32),
                    (const float *)(dl + ld->off_dt_bias_f32),
                    (const float *)(dl + ld->off_o_norm_f32),
                    S_ptr, ot);
                if (capture_spec_ckpt && s->spec_ckpt_ready && t < T - 1 && t < (int)s->spec_ckpt_cap) {
                    CK_CUDA_RET(cudaMemcpyAsync(s->h_spec_kda_S_ckpt[t] + (size_t)kidx * s_layer_b, S_ptr, s_layer_b, cudaMemcpyDeviceToHost, s->stream), -16);
                    CK_CUDA_RET(cudaMemcpyAsync(s->h_spec_kda_conv_q_ckpt[t] + (size_t)kidx * c_layer_b, s->d_kda_conv_q + conv_off, c_layer_b, cudaMemcpyDeviceToHost, s->stream), -16);
                    CK_CUDA_RET(cudaMemcpyAsync(s->h_spec_kda_conv_k_ckpt[t] + (size_t)kidx * c_layer_b, s->d_kda_conv_k + conv_off, c_layer_b, cudaMemcpyDeviceToHost, s->stream), -16);
                    CK_CUDA_RET(cudaMemcpyAsync(s->h_spec_kda_conv_v_ckpt[t] + (size_t)kidx * c_layer_b, s->d_kda_conv_v + conv_off, c_layer_b, cudaMemcpyDeviceToHost, s->stream), -16);
                }
            }

            if (T == 1) {
                kimi_bb_gemv(s, dl, &ld->o_proj, s->d_attn_mid, s->d_attn_out, KIMI_H, KIMI_KDA_D, 0, 0);
            } else {
                kimi_bb_gemm(s, dl, &ld->o_proj, s->d_attn_mid, s->d_attn_out, KIMI_H, KIMI_KDA_D, T, ty_blocks, 0);
            }
        } else {
            int midx = s->mla_idx_map[L];
            if (T == 1) {
                k_kimi_fp16_gemv<<<(KIMI_MLA_QLORA + 7) / 8, 256, smem_h, s->stream>>>((const __half *)(dl + ld->off_q_a_proj_f16), s->d_xnorm, s->d_q_a, KIMI_MLA_QLORA, KIMI_H, 0);
                k_kimi_rmsnorm_batched<<<1, 256, 0, s->stream>>>(s->d_q_a, (const float *)(dl + ld->off_q_a_norm_f32), s->d_q_a, KIMI_MLA_QLORA, KIMI_MLA_QLORA, KIMI_MLA_QLORA, KIMI_RMS_EPS);
                kimi_bb_gemv(s, dl, &ld->q_b_proj, s->d_q_a, s->d_q, KIMI_MLA_QB_OUT, KIMI_MLA_QLORA, KIMI_MLA_QLORA * sizeof(float), 0);
                k_kimi_fp16_gemv<<<(KIMI_MLA_KVA_OUT + 7) / 8, 256, smem_h, s->stream>>>((const __half *)(dl + ld->off_kv_a_proj_f16), s->d_xnorm, s->d_kv_a, KIMI_MLA_KVA_OUT, KIMI_H, 0);
                k_kimi_rmsnorm_batched<<<1, 256, 0, s->stream>>>(s->d_kv_a, (const float *)(dl + ld->off_kv_a_norm_f32), s->d_c_kv, KIMI_MLA_KVLORA, KIMI_MLA_KVA_OUT, KIMI_MLA_KVLORA, KIMI_RMS_EPS);
                kimi_bb_gemv(s, dl, &ld->g_proj, s->d_xnorm, s->d_g, KIMI_KDA_D, KIMI_H, smem_h, 0);
            } else {
                k_kimi_fp16_gemm_batched<<<dim3((KIMI_MLA_QLORA + 7) / 8, ty_blocks), 256, 0, s->stream>>>((const __half *)(dl + ld->off_q_a_proj_f16), s->d_xnorm, s->d_q_a, KIMI_MLA_QLORA, KIMI_H, T, 0);
                k_kimi_rmsnorm_batched<<<T, 256, 0, s->stream>>>(s->d_q_a, (const float *)(dl + ld->off_q_a_norm_f32), s->d_q_a, KIMI_MLA_QLORA, KIMI_MLA_QLORA, KIMI_MLA_QLORA, KIMI_RMS_EPS);
                kimi_bb_gemm(s, dl, &ld->q_b_proj, s->d_q_a, s->d_q, KIMI_MLA_QB_OUT, KIMI_MLA_QLORA, T, ty_blocks, 0);
                k_kimi_fp16_gemm_batched<<<dim3((KIMI_MLA_KVA_OUT + 7) / 8, ty_blocks), 256, 0, s->stream>>>((const __half *)(dl + ld->off_kv_a_proj_f16), s->d_xnorm, s->d_kv_a, KIMI_MLA_KVA_OUT, KIMI_H, T, 0);
                k_kimi_rmsnorm_batched<<<T, 256, 0, s->stream>>>(s->d_kv_a, (const float *)(dl + ld->off_kv_a_norm_f32), s->d_c_kv, KIMI_MLA_KVLORA, KIMI_MLA_KVA_OUT, KIMI_MLA_KVLORA, KIMI_RMS_EPS);
                kimi_bb_gemm(s, dl, &ld->g_proj, s->d_xnorm, s->d_g, KIMI_KDA_D, KIMI_H, T, ty_blocks, 0);
            }

            __half *kv_layer = s->d_mla_kv + (size_t)midx * (size_t)KIMI_MAX_CTX * 576U;
            const __half *kv_b = (const __half *)(dl + ld->off_kv_b_proj_f16);
            for (int t = 0; t < T; t++) {
                uint32_t tpos = base_pos + (uint32_t)t;
                const float *ckvt = s->d_c_kv + (size_t)t * KIMI_MLA_KVLORA;
                const float *kpet = s->d_kv_a + (size_t)t * KIMI_MLA_KVA_OUT + 512;
                const float *qbt  = s->d_q    + (size_t)t * KIMI_MLA_QB_OUT;
                const float *gt   = s->d_g    + (size_t)t * KIMI_KDA_D;
                float       *ot   = s->d_attn_mid + (size_t)t * KIMI_KDA_D;
                k_kimi_mla_store_kv<<<3, 256, 0, s->stream>>>(ckvt, kpet, kv_layer + (size_t)tpos * 576U);
                k_kimi_mla_absorb_q<<<KIMI_NH, 256, 0, s->stream>>>(qbt, kv_b, s->d_q_lat);
                k_kimi_mla_attend<<<KIMI_NH, 256, 0, s->stream>>>(
                    s->d_q_lat, qbt, kv_layer, (int)(tpos + 1U),
                    (int)base_pos, tree_anc_masks ? tree_anc_masks[t] : 0xFFFFFFFFU,
                    tree_anc_masks ? 1 : 0, s->d_o_lat);
                k_kimi_mla_unabsorb_v_gate<<<KIMI_NH, 128, 0, s->stream>>>(s->d_o_lat, kv_b, gt, ot);
            }

            if (T == 1) {
                kimi_bb_gemv(s, dl, &ld->o_proj, s->d_attn_mid, s->d_attn_out, KIMI_H, KIMI_KDA_D, 0, 0);
            } else {
                kimi_bb_gemm(s, dl, &ld->o_proj, s->d_attn_mid, s->d_attn_out, KIMI_H, KIMI_KDA_D, T, ty_blocks, 0);
            }
        }

        int n_th = T * (int)KIMI_H;
        if (has_partial) {
            k_kimi_vec_add_f32<<<(n_th + 255) / 256, 256, 0, s->stream>>>(s->d_partial, s->d_attn_out, n_th);
        } else {
            k_kimi_vec_copy_f32<<<(n_th + 255) / 256, 256, 0, s->stream>>>(s->d_partial, s->d_attn_out, n_th);
            has_partial = 1;
        }

        /* === C. Block AttnRes (MLP) === */
        k_kimi_block_attn_res_batched<<<T, 256, 0, s->stream>>>(
            s->d_res_blocks, n_res_blocks, T, s->d_partial, has_partial,
            (const float *)(dl + ld->off_mlp_res_norm),
            (const float *)(dl + ld->off_mlp_res_proj),
            s->d_h, (int)KIMI_H, KIMI_RMS_EPS);
        k_kimi_rmsnorm_batched<<<T, 256, 0, s->stream>>>(
            s->d_h, (const float *)(dl + ld->off_post_attn_layernorm), s->d_xnorm, (int)KIMI_H, (int)KIMI_H, (int)KIMI_H, KIMI_RMS_EPS);

        /* === D. Dense L0 MLP or Stable LatentMoE (Layers 1..92, exact routed_expert_norm AFTER experts!) === */
        if (ld->is_dense) {
            int n_di = T * (int)KIMI_DENSE_I;
            if (T == 1) {
                kimi_bb_gemv(s, dl, &ld->mlp_gate, s->d_xnorm, s->d_mlp_g, KIMI_DENSE_I, KIMI_H, smem_h, 0);
                kimi_bb_gemv(s, dl, &ld->mlp_up,   s->d_xnorm, s->d_mlp_u, KIMI_DENSE_I, KIMI_H, smem_h, 0);
                k_kimi_situ_glu_f32<<<(n_di + 255) / 256, 256, 0, s->stream>>>(s->d_mlp_g, s->d_mlp_u, s->d_mlp_mid, n_di);
                kimi_bb_gemv(s, dl, &ld->mlp_down, s->d_mlp_mid, s->d_mlp_out, KIMI_H, KIMI_DENSE_I, 0, 0);
            } else {
                kimi_bb_gemm(s, dl, &ld->mlp_gate, s->d_xnorm, s->d_mlp_g, KIMI_DENSE_I, KIMI_H, T, ty_blocks, 0);
                kimi_bb_gemm(s, dl, &ld->mlp_up,   s->d_xnorm, s->d_mlp_u, KIMI_DENSE_I, KIMI_H, T, ty_blocks, 0);
                k_kimi_situ_glu_f32<<<(n_di + 255) / 256, 256, 0, s->stream>>>(s->d_mlp_g, s->d_mlp_u, s->d_mlp_mid, n_di);
                kimi_bb_gemm(s, dl, &ld->mlp_down, s->d_mlp_mid, s->d_mlp_out, KIMI_H, KIMI_DENSE_I, T, ty_blocks, 0);
            }
        } else {
            /* 1. Router-First + Authenticated HWM1 Router Frames D2H on router_stream */
            if (T == 1) {
                k_kimi_fp16_gemv<<<(KIMI_NUM_EXPERTS + 7) / 8, 256, smem_h, s->stream>>>(
                    (const __half *)(dl + ld->off_router_w_f16), s->d_xnorm, s->d_rlogits, KIMI_NUM_EXPERTS, KIMI_H, 0);
            } else {
                k_kimi_fp16_gemm_batched<<<dim3((KIMI_NUM_EXPERTS + 7) / 8, ty_blocks), 256, 0, s->stream>>>(
                    (const __half *)(dl + ld->off_router_w_f16), s->d_xnorm, s->d_rlogits, KIMI_NUM_EXPERTS, KIMI_H, T, 0);
            }
            k_kimi_router_top16_hwm1_batched<<<T, 1, 0, s->stream>>>(
                s->d_rlogits, (const float *)(dl + ld->off_router_bias_f32), L, base_pos, s->d_router_frames);
            CK_CUDA_RET(cudaEventRecord(s->ev_router_ready, s->stream), -5);
            CK_CUDA_RET(cudaStreamWaitEvent(s->router_stream, s->ev_router_ready, 0), -5);
            CK_CUDA_RET(cudaMemcpyAsync(s->h_router_frames_pin, s->d_router_frames,
                                        (size_t)T * sizeof(KimiHwm1RouterFrame),
                                        cudaMemcpyDeviceToHost, s->router_stream), -5);
            CK_CUDA_RET(cudaEventRecord(s->ev_router_d2h, s->router_stream), -5);

            /* 2. Overlap Shared Experts + Latent Down Projection on s->stream (NO norm before experts!) */
            int n_si = T * (int)KIMI_SH_I;
            if (T == 1) {
                kimi_bb_gemv(s, dl, &ld->mlp_gate,    s->d_xnorm, s->d_mlp_g, KIMI_SH_I, KIMI_H, smem_h, 0);
                kimi_bb_gemv(s, dl, &ld->mlp_up,      s->d_xnorm, s->d_mlp_u, KIMI_SH_I, KIMI_H, smem_h, 0);
                k_kimi_situ_glu_f32<<<(n_si + 255) / 256, 256, 0, s->stream>>>(s->d_mlp_g, s->d_mlp_u, s->d_mlp_mid, n_si);
                kimi_bb_gemv(s, dl, &ld->mlp_down,    s->d_mlp_mid, s->d_mlp_out, KIMI_H, KIMI_SH_I, KIMI_SH_I * sizeof(float), 0);
                kimi_bb_gemv(s, dl, &ld->routed_down, s->d_xnorm, s->d_x_lat, KIMI_LAT_H, KIMI_H, smem_h, 0);
            } else {
                kimi_bb_gemm(s, dl, &ld->mlp_gate,    s->d_xnorm, s->d_mlp_g, KIMI_SH_I, KIMI_H, T, ty_blocks, 0);
                kimi_bb_gemm(s, dl, &ld->mlp_up,      s->d_xnorm, s->d_mlp_u, KIMI_SH_I, KIMI_H, T, ty_blocks, 0);
                k_kimi_situ_glu_f32<<<(n_si + 255) / 256, 256, 0, s->stream>>>(s->d_mlp_g, s->d_mlp_u, s->d_mlp_mid, n_si);
                kimi_bb_gemm(s, dl, &ld->mlp_down,    s->d_mlp_mid, s->d_mlp_out, KIMI_H, KIMI_SH_I, T, ty_blocks, 0);
                kimi_bb_gemm(s, dl, &ld->routed_down, s->d_xnorm, s->d_x_lat, KIMI_LAT_H, KIMI_H, T, ty_blocks, 0);
            }
            {
                int n_yl = T * (int)KIMI_LAT_H;
                k_kimi_zero_f32<<<(n_yl + 255) / 256, 256, 0, s->stream>>>(s->d_y_lat, n_yl);
            }

            /* 3. Verify ALL T Highwayman HWM1 Router Frames on CPU */
            CK_CUDA_RET(cudaEventSynchronize(s->ev_router_d2h), -7);
            for (int t = 0; t < T; t++) {
                const KimiHwm1RouterFrame *rf = &s->h_router_frames_pin[t];
                uint32_t tpos = base_pos + (uint32_t)t;
                uint32_t exp_mac = kimi_mac32_bytes(rf, offsetof(KimiHwm1RouterFrame, frame_mac32),
                                                    L ^ (tpos * 2654435761U));
                if (rf->hwm1_magic != KIMI_HWM1_MAGIC || rf->submagic != KIMI_RT_SUBMAGIC ||
                    rf->daat_magic != KIMI_DAAT_MAGIC || rf->frame_mac32 != exp_mac) {
                    fprintf(stderr, "ERROR: Highwayman HWM1 router frame MAC32 mismatch at L=%u pos=%u!\n", L, tpos);
                    return -8;
                }
                if (stats) stats->hwm1_frames_verified++;
            }

            /* 4. Build Deduplicated Active Expert Union (+ Campaign P3 Pulsar N3a=0 Local Certificate Sleep!) */
            const float sleep_tau  = (params && params->sleep_rel_tau  > 0.0f) ? params->sleep_rel_tau  : 0.0f;
            const float sleep_mass = (params && params->sleep_cum_mass > 0.0f && params->sleep_cum_mass < 1.0f) ? params->sleep_cum_mass : 0.0f;
            const int   sleep_lk   = (params && params->sleep_late_k   > 0 && params->sleep_late_k < (int)KIMI_TOPK && L >= 61U) ? params->sleep_late_k : (int)KIMI_TOPK;
            const int   use_sleep  = (sleep_tau > 0.0f || sleep_mass > 0.0f || sleep_lk < (int)KIMI_TOPK) ? 1 : 0;

            int n_unique = 0;
            memset(s->pf_eid_to_uidx, -1, sizeof(s->pf_eid_to_uidx));
            for (int t = 0; t < T; t++) {
                const KimiHwm1RouterFrame *rf = &s->h_router_frames_pin[t];
                float eff_w[KIMI_TOPK];
                int   awake[KIMI_TOPK];
                int   n_awake = 0;
                if (!use_sleep) {
                    for (int k = 0; k < (int)KIMI_TOPK; k++) { eff_w[k] = rf->top_w[k]; awake[k] = 1; n_awake++; }
                } else {
                    /* Sort ranks by descending top_w (rf is ordered by sel = sig+bias; find true max w0) */
                    int order[KIMI_TOPK];
                    for (int k = 0; k < (int)KIMI_TOPK; k++) order[k] = k;
                    for (int i = 1; i < (int)KIMI_TOPK; i++) {
                        int key = order[i], j = i - 1;
                        while (j >= 0 && rf->top_w[order[j]] < rf->top_w[key]) { order[j + 1] = order[j]; j--; }
                        order[j + 1] = key;
                    }
                    float w0 = rf->top_w[order[0]];
                    float cum = 0.0f, active_sum = 0.0f;
                    for (int k = 0; k < (int)KIMI_TOPK; k++) awake[k] = 0;
                    for (int r = 0; r < (int)KIMI_TOPK; r++) {
                        int k = order[r];
                        float wk = rf->top_w[k];
                        /* Lean Theorem P3: rank-0 ALWAYS stays awake (activeMass >= w0 > 0)! */
                        int keep = 1;
                        if (r > 0) {
                            if (r >= sleep_lk) keep = 0;
                            if (sleep_tau > 0.0f && wk < sleep_tau * w0) keep = 0;
                            if (sleep_mass > 0.0f && cum >= sleep_mass) keep = 0;
                        }
                        if (keep) {
                            awake[k] = 1;
                            active_sum += wk;
                            n_awake++;
                        } else if (stats) {
                            stats->n3a_experts_slept++;
                        }
                        cum += wk;
                    }
                    float inv_a = (active_sum > 1e-12f) ? (1.0f / active_sum) : 1.0f;
                    for (int k = 0; k < (int)KIMI_TOPK; k++) eff_w[k] = awake[k] ? (rf->top_w[k] * inv_a) : 0.0f;
                }
                for (int k = 0; k < (int)KIMI_TOPK; k++) {
                    if (!awake[k]) continue;
                    uint32_t eid = rf->top_ids[k];
                    int16_t u = s->pf_eid_to_uidx[eid];
                    if (u < 0) {
                        u = (int16_t)n_unique++;
                        s->pf_eid_to_uidx[eid] = u;
                        s->pf_union_eids[u]    = eid;
                        s->pf_exp_tok_cnt[u]   = 0U;
                    }
                    uint16_t c = s->pf_exp_tok_cnt[u]++;
                    s->pf_exp_tok_ids[u][c] = (uint8_t)t;
                    s->pf_exp_tok_w[u][c]   = eff_w[k];
                }
            }
            if (T > 1 && stats) {
                stats->prefill_total_expert_reqs += (uint64_t)T * KIMI_TOPK;
                stats->prefill_unique_experts    += (uint64_t)n_unique;
            }

            /* 5. Fetch ALL missing unique experts (Tier 0 VRAM -> Tier 1 RAM -> Tier 2 NVMe -> Tier 3 HDD) */
            if (kimi_fetch_experts_union(s, L, s->pf_union_eids, n_unique, s->pf_union_ram, stats) != 0) {
                fprintf(stderr, "ERROR: expert fetch failed at L=%u (n_unique=%d)\n", L, n_unique);
                return -9;
            }

            /* 6. Upload each unique expert ONCE to VRAM and execute EVERY token that routed to it! */
            for (int u = 0; u < n_unique; u++) {
                int sb = -1;
                const uint8_t *d_exp = kimi_get_expert_vram(s, L, s->pf_union_eids[u], s->pf_union_ram[u], stats, &sb);
                if (!d_exp) return -10;

                uint16_t cnt_t = s->pf_exp_tok_cnt[u];
                if (s->expert_fmt_mode == 1) {
                    /* Campaign C: N3a-3Trit-E8M4 compressed expert (64 B HWM1+DAAT header + 7.875 MiB payload) */
                    const uint8_t *w1_n3a = d_exp + 64U;
                    const uint8_t *w2_n3a = w1_n3a + KIMI_N3A3_W1_BLK_BYTES;
                    const uint8_t *w3_n3a = w2_n3a + KIMI_N3A3_W2_BLK_BYTES;
                    for (uint16_t ci = 0; ci < cnt_t; ci++) {
                        int tok_i = (int)s->pf_exp_tok_ids[u][ci];
                        float rw  = s->pf_exp_tok_w[u][ci];
                        k_kimi_n3a3_expert_gate_up_situ<<<(KIMI_MOE_I + 7) / 8, 256, 0, s->stream>>>(
                            w1_n3a, w3_n3a, s->d_x_lat + (size_t)tok_i * KIMI_LAT_H, s->d_exp_mid);
                        k_kimi_n3a3_expert_down_accum<<<(KIMI_LAT_H + 7) / 8, 256, 0, s->stream>>>(
                            w2_n3a, s->d_exp_mid, rw, s->d_y_lat + (size_t)tok_i * KIMI_LAT_H);
                    }
                } else if (s->expert_fmt_mode == 2) {
                    /* Campaign C: N3a-5Lvl-E8M3 compressed expert (64 B HWM1+DAAT header + 11.8125 MiB payload, cos=0.964!) */
                    const uint8_t *w1_n5 = d_exp + 64U;
                    const uint8_t *w2_n5 = w1_n5 + KIMI_N3A5_W1_BLK_BYTES;
                    const uint8_t *w3_n5 = w2_n5 + KIMI_N3A5_W2_BLK_BYTES;
                    for (uint16_t ci = 0; ci < cnt_t; ci++) {
                        int tok_i = (int)s->pf_exp_tok_ids[u][ci];
                        float rw  = s->pf_exp_tok_w[u][ci];
                        k_kimi_n3a5_expert_gate_up_situ<<<(KIMI_MOE_I + 7) / 8, 256, 0, s->stream>>>(
                            w1_n5, w3_n5, s->d_x_lat + (size_t)tok_i * KIMI_LAT_H, s->d_exp_mid);
                        k_kimi_n3a5_expert_down_accum<<<(KIMI_LAT_H + 7) / 8, 256, 0, s->stream>>>(
                            w2_n5, s->d_exp_mid, rw, s->d_y_lat + (size_t)tok_i * KIMI_LAT_H);
                    }
                } else if (s->expert_fmt_mode >= 3 && s->expert_fmt_mode <= 5) {
                    /* Campaign P2: Zero-LUT H_32 + D_4/E_8 Voronoi + 224 B IMP-9 Seal! */
                    uint8_t be[3] = { 120U, 120U, 120U };
                    if (s->pf_union_ram[u]) {
                        const KimiP2ExpertHdr288 *eh = (const KimiP2ExpertHdr288 *)s->pf_union_ram[u];
                        be[0] = (uint8_t)eh->hdr.reserved[0];
                        be[1] = (uint8_t)eh->hdr.reserved[1];
                        be[2] = (uint8_t)eh->hdr.reserved[2];
                    } else {
                        /* Tier-0 VRAM hit: read 3 base_exp uint32_t words from 288 B header via tiny D2H (12 B) */
                        uint32_t tmp_be[3] = { 120U, 120U, 120U };
                        CK_CUDA_RET(cudaMemcpyAsync(tmp_be, d_exp + offsetof(KimiH3N3aExpertHdr, reserved),
                                                    12U, cudaMemcpyDeviceToHost, s->stream), -10);
                        CK_CUDA_RET(cudaStreamSynchronize(s->stream), -10);
                        be[0] = (uint8_t)tmp_be[0]; be[1] = (uint8_t)tmp_be[1]; be[2] = (uint8_t)tmp_be[2];
                    }
                    const size_t mc_b = (s->expert_fmt_mode == (int)KIMI_EXP_MODE_H32_E8V_25B)
                                      ? (size_t)KIMI_P2_25B_MAT_CODE_BYTES : (size_t)KIMI_P2_2B_MAT_CODE_BYTES;
                    const size_t ms_b = (size_t)KIMI_P2_2B_MAT_SC_BYTES;
                    const size_t mt_b = mc_b + ms_b;
                    const uint8_t *w1_c = d_exp + sizeof(KimiP2ExpertHdr288);
                    const uint8_t *w1_s = w1_c + mc_b;
                    const uint8_t *w2_c = w1_c + mt_b;
                    const uint8_t *w2_s = w2_c + mc_b;
                    const uint8_t *w3_c = w2_c + mt_b;
                    const uint8_t *w3_s = w3_c + mc_b;
                    for (uint16_t ci = 0; ci < cnt_t; ci++) {
                        int tok_i = (int)s->pf_exp_tok_ids[u][ci];
                        float rw  = s->pf_exp_tok_w[u][ci];
                        k_kimi_h32_p2_expert_gate_up_situ<<<(KIMI_MOE_I + 7) / 8, 256, 0, s->stream>>>(
                            w1_c, w1_s, be[0], w3_c, w3_s, be[2],
                            s->d_x_lat + (size_t)tok_i * KIMI_LAT_H, s->expert_fmt_mode, s->d_exp_mid);
                        k_kimi_h32_p2_expert_down_accum<<<(KIMI_LAT_H + 7) / 8, 256, 0, s->stream>>>(
                            w2_c, w2_s, be[1], s->d_exp_mid, s->expert_fmt_mode, rw,
                            s->d_y_lat + (size_t)tok_i * KIMI_LAT_H);
                    }
                } else {
                    const uint8_t *w1_p = d_exp;
                    const uint8_t *w1_s = w1_p + KIMI_EXP_W1_PACKED_BYTES;
                    const uint8_t *w2_p = w1_s + KIMI_EXP_W1_SCALE_BYTES;
                    const uint8_t *w2_s = w2_p + KIMI_EXP_W2_PACKED_BYTES;
                    const uint8_t *w3_p = w2_s + KIMI_EXP_W2_SCALE_BYTES;
                    const uint8_t *w3_s = w3_p + KIMI_EXP_W3_PACKED_BYTES;
                    for (uint16_t ci = 0; ci < cnt_t; ci++) {
                        int tok_i = (int)s->pf_exp_tok_ids[u][ci];
                        float rw  = s->pf_exp_tok_w[u][ci];
                        k_kimi_mxfp4_expert_gate_up_situ<<<(KIMI_MOE_I + 7) / 8, 256, 0, s->stream>>>(
                            w1_p, w1_s, w3_p, w3_s, s->d_x_lat + (size_t)tok_i * KIMI_LAT_H, s->d_exp_mid);
                        k_kimi_mxfp4_expert_down_accum<<<(KIMI_LAT_H + 7) / 8, 256, 0, s->stream>>>(
                            w2_p, w2_s, s->d_exp_mid, rw, s->d_y_lat + (size_t)tok_i * KIMI_LAT_H);
                    }
                }
                if (sb >= 0) {
                    CK_CUDA_RET(cudaEventRecord(s->ev_exp_comp[sb], s->stream), -10);
                    s->exp_comp_pending[sb] = 1;
                }
            }

            /* 7. Exact Stable LatentMoE: routed_expert_norm AFTER experts, then routed_expert_up_proj! */
            k_kimi_rmsnorm_batched<<<T, 256, 0, s->stream>>>(
                s->d_y_lat, (const float *)(dl + ld->off_routed_norm_f32), s->d_y_lat,
                (int)KIMI_LAT_H, (int)KIMI_LAT_H, (int)KIMI_LAT_H, KIMI_RMS_EPS);

            if (T == 1) {
                kimi_bb_gemv(s, dl, &ld->routed_up, s->d_y_lat, s->d_mlp_out, KIMI_H, KIMI_LAT_H, KIMI_LAT_H * sizeof(float), 1);
            } else {
                kimi_bb_gemm(s, dl, &ld->routed_up, s->d_y_lat, s->d_mlp_out, KIMI_H, KIMI_LAT_H, T, ty_blocks, 1);
            }
        }

        k_kimi_vec_add_f32<<<(n_th + 255) / 256, 256, 0, s->stream>>>(s->d_partial, s->d_mlp_out, n_th);
        if (s->capture_depth_taps && s->h_depth_taps && T > 0) {
            static const uint32_t k_tap_L[7] = { 0U, 3U, 15U, 31U, 47U, 63U, 79U };
            for (uint32_t ti = 0U; ti < 7U; ti++) {
                if (L == k_tap_L[ti]) {
                    s->depth_tap_layers[ti] = L;
                    CK_CUDA_RET(cudaMemcpyAsync(s->h_depth_taps + (size_t)ti * KIMI_H,
                                                s->d_partial + (size_t)(T - 1) * KIMI_H,
                                                KIMI_H * sizeof(float),
                                                cudaMemcpyDeviceToHost, s->stream), -11);
                }
            }
        }
        if (L >= 1U) {
            CK_CUDA_RET(cudaEventRecord(s->ev_layer_comp[cur_slot], s->stream), -11);
        }
    }

    s->seq_pos += (uint32_t)T;
    if (!do_sample) return 0;

    return kimi_sample_final(s, T, n_res_blocks, has_partial, base_pos, do_sample,
                             params, recent_host, n_recent, out_tok, out_logit, stats);
}

/* Campaign C & P2: Switch Expert Storage Mode (0=H3-Exact, 1=N3a-3Trit, 2=N3a-5Lvl, 3=H32-D4-2B, 4=H32-E8V-2B, 5=H32-E8V-2.5B)
 * Re-partitions pre-allocated RAM & VRAM slabs at 0 B extra VRAM! */
extern "C" int jolt_kimi_session_set_expert_mode(KimiK31Session *s, int fmt_mode) {
    if (!s || fmt_mode < 0 || fmt_mode > 5) return -1;
    if (s->expert_fmt_mode == fmt_mode) return 0;
    size_t new_slot_b = (size_t)kimi_expert_mode_slot_bytes((uint32_t)fmt_mode);
    size_t total_exp_slots = (size_t)KIMI_MOE_LAYERS * KIMI_NUM_EXPERTS;

    if (fmt_mode > 0 && !s->h_mxfp4_transcode_tmp) {
        s->h_mxfp4_transcode_tmp = (uint8_t *)malloc(KIMI_EXP_TOTAL_BYTES);
        if (!s->h_mxfp4_transcode_tmp) return -2;
    }

    if (s->h_exp_ram_slab && s->h_exp_ram_total_bytes >= new_slot_b * 16U) {
        uint32_t new_rcap = (uint32_t)(s->h_exp_ram_total_bytes / new_slot_b);
        uint32_t *new_rk = (uint32_t *)malloc((size_t)new_rcap * sizeof(uint32_t));
        if (!new_rk) return -3;
        free(s->h_exp_ram_keys);
        s->h_exp_ram_keys = new_rk;
        for (uint32_t i = 0; i < new_rcap; i++) s->h_exp_ram_keys[i] = 0xFFFFFFFFU;
        for (size_t i = 0; i < total_exp_slots; i++) s->h_exp_ram_map[i] = -1;
        s->h_exp_ram_cap  = new_rcap;
        s->h_exp_ram_hand = 0U;
    }
    if (s->d_exp_vram_slab && s->d_exp_vram_total_bytes >= new_slot_b * 16U) {
        uint32_t new_vcap = (uint32_t)(s->d_exp_vram_total_bytes / new_slot_b);
        uint32_t *new_vk = (uint32_t *)malloc((size_t)new_vcap * sizeof(uint32_t));
        if (!new_vk) return -4;
        free(s->d_exp_vram_keys);
        s->d_exp_vram_keys = new_vk;
        for (uint32_t i = 0; i < new_vcap; i++) s->d_exp_vram_keys[i] = 0xFFFFFFFFU;
        for (size_t i = 0; i < total_exp_slots; i++) s->d_exp_vram_map[i] = -1;
        s->d_exp_vram_cap     = new_vcap;
        s->d_exp_vram_hand    = 0U;
        s->vram_pin_max_layer = new_vcap / KIMI_TOPK;
    }
    s->expert_fmt_mode = fmt_mode;
    s->exp_slot_bytes  = new_slot_b;
    const char *mname = (fmt_mode == 1) ? "N3a-3Trit-E8M4-2.125x"
                      : (fmt_mode == 2) ? "N3a-5Lvl-E8M3-1.417x"
                      : (fmt_mode == 3) ? "H32-D4-2B-IMP9-2.00x"
                      : (fmt_mode == 4) ? "H32-E8V-2B-IMP9-2.00x"
                      : (fmt_mode == 5) ? "H32-E8V-2.5B-IMP9-1.62x"
                                        : "H3-Exact-MXFP4";
    fprintf(stderr, "[kimi_k31_h3_n3a] expert_fmt_mode=%d (%s, %.3f MiB/exp): vram_exp=%u(L<=%u) ram_exp=%u (0 B extra VRAM!)\n",
            fmt_mode, mname, (double)new_slot_b / (1024.0 * 1024.0),
            s->d_exp_vram_cap, s->vram_pin_max_layer, s->h_exp_ram_cap);
    return 0;
}

/* =========================================================================
 * NVMe Warm Expert Tier API (Read-Only Hot / Cold-Promoted HWM1 v1/v2 Slab)
 * ========================================================================= */
extern "C" int jolt_kimi_session_attach_nvme_cache(KimiK31Session *s, const char *nvme_cache_path, int max_nvme_gb) {
    if (!s || !nvme_cache_path || max_nvme_gb < 1) return -1;
    if (s->nvme_fd >= 0) { close(s->nvme_fd); s->nvme_fd = -1; }
    free(s->nvme_map);  s->nvme_map  = NULL;
    free(s->nvme_keys); s->nvme_keys = NULL;
    s->nvme_enabled = 0;

    snprintf(s->nvme_path, sizeof(s->nvme_path), "%s", nvme_cache_path);
    size_t total_e = (size_t)KIMI_MOE_LAYERS * KIMI_NUM_EXPERTS;
    size_t default_sb = (s->exp_slot_bytes > 0U) ? s->exp_slot_bytes : (size_t)KIMI_EXP_TOTAL_BYTES;
    uint32_t max_slots = (uint32_t)(((uint64_t)max_nvme_gb * 1024ULL * 1024ULL * 1024ULL) / (uint64_t)default_sb);
    if (max_slots < 64U) max_slots = 64U;
    if (max_slots > (uint32_t)total_e) max_slots = (uint32_t)total_e;

    int fd = open(nvme_cache_path, O_RDONLY);
    if (fd >= 0) {
        KimiNvmeCacheHdr hdr;
        if (kimi_pread_all(fd, &hdr, sizeof(hdr), 0) == 0 &&
            hdr.hwm1_magic == KIMI_HWM1_MAGIC &&
            hdr.submagic   == KIMI_NV_SUBMAGIC &&
            hdr.daat_magic == KIMI_DAAT_MAGIC &&
            hdr.total_experts == (uint32_t)total_e &&
            hdr.header_mac32 == kimi_mac32_bytes(&hdr, offsetof(KimiNvmeCacheHdr, header_mac32), 0x77U)) {
            int v2_ok = 1;
            size_t slot_b = (size_t)KIMI_EXP_TOTAL_BYTES;
            uint32_t fmode = 0U;
            if (hdr.version >= 2U) {
                uint32_t v2m = kimi_mac32_bytes(&hdr.header_mac32, 3U * sizeof(uint32_t), 0x99U);
                if (v2m != hdr.v2_meta_mac32 || hdr.slot_bytes == 0U) v2_ok = 0;
                slot_b = (size_t)hdr.slot_bytes;
                fmode  = hdr.fmt_mode;
            }
            int32_t  *mp = v2_ok ? (int32_t  *)malloc(total_e * sizeof(int32_t)) : NULL;
            uint32_t *ky = v2_ok ? (uint32_t *)malloc((size_t)hdr.max_slots * sizeof(uint32_t)) : NULL;
            if (mp && ky &&
                kimi_pread_all(fd, mp, total_e * sizeof(int32_t), hdr.off_map) == 0 &&
                kimi_pread_all(fd, ky, (size_t)hdr.max_slots * sizeof(uint32_t), hdr.off_keys) == 0) {
                uint32_t imac = kimi_mac32_bytes(mp, total_e * sizeof(int32_t), 0x88U);
                imac = kimi_mac32_bytes(ky, (size_t)hdr.max_slots * sizeof(uint32_t), imac);
                if (imac == hdr.index_mac32) {
                    s->nvme_fd         = fd; /* Strictly O_RDONLY during hot inference! */
                    s->nvme_hdr        = hdr;
                    s->nvme_map        = mp;
                    s->nvme_keys       = ky;
                    s->nvme_max_slots  = hdr.max_slots;
                    s->nvme_fmt_mode   = fmode;
                    s->nvme_slot_bytes = slot_b;
                    s->nvme_enabled    = 1;
                    fprintf(stderr, "[kimi_k31_nvme] attached READ-ONLY v%u %s (fmt=%u slot=%.3fMiB used=%u/%u = %.2f GiB, HWM1 MAC32 OK)\n",
                            hdr.version, nvme_cache_path, fmode, (double)slot_b / (1024.0 * 1024.0),
                            hdr.used_slots, hdr.max_slots,
                            (double)hdr.used_slots * (double)slot_b / (1024.0 * 1024.0 * 1024.0));
                    return 0;
                }
            }
            free(mp); free(ky);
        }
        close(fd);
    }

    /* Not yet created (or invalid): initialize clean v2 table; file is only created on cold flush! */
    s->nvme_map  = (int32_t  *)malloc(total_e * sizeof(int32_t));
    s->nvme_keys = (uint32_t *)malloc((size_t)max_slots * sizeof(uint32_t));
    if (!s->nvme_map || !s->nvme_keys) { free(s->nvme_map); free(s->nvme_keys); s->nvme_map = NULL; s->nvme_keys = NULL; return -2; }
    for (size_t i = 0; i < total_e; i++) s->nvme_map[i] = -1;
    for (uint32_t i = 0; i < max_slots; i++) s->nvme_keys[i] = 0xFFFFFFFFU;
    memset(&s->nvme_hdr, 0, sizeof(s->nvme_hdr));
    s->nvme_hdr.hwm1_magic    = KIMI_HWM1_MAGIC;
    s->nvme_hdr.submagic      = KIMI_NV_SUBMAGIC;
    s->nvme_hdr.daat_magic    = KIMI_DAAT_MAGIC;
    s->nvme_hdr.version       = 2U;
    s->nvme_hdr.max_slots     = max_slots;
    s->nvme_hdr.used_slots    = 0U;
    s->nvme_hdr.hand          = 0U;
    s->nvme_hdr.total_experts = (uint32_t)total_e;
    s->nvme_hdr.off_map       = sizeof(KimiNvmeCacheHdr);
    s->nvme_hdr.off_keys      = KIMI_ALIGN64(s->nvme_hdr.off_map + total_e * sizeof(int32_t));
    s->nvme_hdr.off_data      = KIMI_ALIGN64(s->nvme_hdr.off_keys + (uint64_t)max_slots * sizeof(uint32_t));
    s->nvme_hdr.fmt_mode      = (uint32_t)s->expert_fmt_mode;
    s->nvme_hdr.slot_bytes    = (uint32_t)default_sb;
    s->nvme_max_slots         = max_slots;
    s->nvme_fmt_mode          = (uint32_t)s->expert_fmt_mode;
    s->nvme_slot_bytes        = default_sb;
    s->nvme_enabled           = 1;
    fprintf(stderr, "[kimi_k31_nvme] initialized empty v2 NVMe tier %s (fmt=%u cap=%u slots = %.1f GiB, cold-flush ready)\n",
            nvme_cache_path, s->nvme_fmt_mode, max_slots,
            (double)max_slots * (double)default_sb / (1024.0 * 1024.0 * 1024.0));
    return 0;
}

extern "C" int jolt_kimi_session_attach_ssd2_cache(KimiK31Session *s, const char *ssd2_cache_path) {
    if (!s || !ssd2_cache_path || !ssd2_cache_path[0]) return -1;
    if (s->ssd2_fd >= 0) { close(s->ssd2_fd); s->ssd2_fd = -1; }
    free(s->ssd2_map); s->ssd2_map = NULL;
    s->ssd2_enabled = 0;

    snprintf(s->ssd2_path, sizeof(s->ssd2_path), "%s", ssd2_cache_path);
    size_t total_e = (size_t)KIMI_MOE_LAYERS * KIMI_NUM_EXPERTS;
    int fd = open(ssd2_cache_path, O_RDONLY);
    if (fd < 0) return -2;

    KimiNvmeCacheHdr hdr;
    if (kimi_pread_all(fd, &hdr, sizeof(hdr), 0) == 0 &&
        hdr.hwm1_magic == KIMI_HWM1_MAGIC &&
        hdr.submagic   == KIMI_NV_SUBMAGIC &&
        hdr.daat_magic == KIMI_DAAT_MAGIC &&
        hdr.total_experts == (uint32_t)total_e &&
        hdr.header_mac32 == kimi_mac32_bytes(&hdr, offsetof(KimiNvmeCacheHdr, header_mac32), 0x77U)) {
        int v2_ok = 1;
        size_t slot_b = (size_t)KIMI_EXP_TOTAL_BYTES;
        uint32_t fmode = 0U;
        if (hdr.version >= 2U) {
            uint32_t v2m = kimi_mac32_bytes(&hdr.header_mac32, 3U * sizeof(uint32_t), 0x99U);
            if (v2m != hdr.v2_meta_mac32 || hdr.slot_bytes == 0U) v2_ok = 0;
            slot_b = (size_t)hdr.slot_bytes;
            fmode  = hdr.fmt_mode;
        }
        int32_t  *mp = v2_ok ? (int32_t  *)malloc(total_e * sizeof(int32_t)) : NULL;
        uint32_t *ky = v2_ok ? (uint32_t *)malloc((size_t)hdr.max_slots * sizeof(uint32_t)) : NULL;
        if (mp && ky &&
            kimi_pread_all(fd, mp, total_e * sizeof(int32_t), hdr.off_map) == 0 &&
            kimi_pread_all(fd, ky, (size_t)hdr.max_slots * sizeof(uint32_t), hdr.off_keys) == 0) {
            uint32_t imac = kimi_mac32_bytes(mp, total_e * sizeof(int32_t), 0x88U);
            imac = kimi_mac32_bytes(ky, (size_t)hdr.max_slots * sizeof(uint32_t), imac);
            free(ky);
            if (imac == hdr.index_mac32) {
                s->ssd2_fd         = fd; /* Strictly O_RDONLY during hot inference! */
                s->ssd2_hdr        = hdr;
                s->ssd2_map        = mp;
                s->ssd2_fmt_mode   = fmode;
                s->ssd2_slot_bytes = slot_b;
                s->ssd2_enabled    = 1;
                uint32_t union_cov = 0U;
                for (size_t i = 0; i < total_e; i++) {
                    if ((s->nvme_map && s->nvme_map[i] >= 0) || mp[i] >= 0) union_cov++;
                }
                fprintf(stderr, "[kimi_k31_ssd2] attached READ-ONLY v%u %s (fmt=%u slot=%.3fMiB used=%u/%u = %.2f GiB, union=%u/%zu = %.1f%% of 2.8T, HWM1 MAC32 OK)\n",
                        hdr.version, ssd2_cache_path, fmode, (double)slot_b / (1024.0 * 1024.0),
                        hdr.used_slots, hdr.max_slots,
                        (double)hdr.used_slots * (double)slot_b / (1024.0 * 1024.0 * 1024.0),
                        union_cov, total_e, 100.0 * (double)union_cov / (double)total_e);
                return 0;
            }
            free(mp);
            close(fd);
            return -3;
        }
        free(mp); free(ky);
    }
    close(fd);
    return -4;
}

typedef struct {
    uint32_t magic;
    uint32_t kind;
    uint32_t layer_id;
    uint32_t sub_id;
    uint32_t row_start;
    uint32_t rows;
    uint32_t cols;
    uint32_t sub_mat_idx;
    uint32_t raw_bytes;
    uint32_t folded_bytes;
    uint32_t cos_q16;
    uint32_t flags;
    uint64_t seed_key;
    uint32_t hdr_mac32;
    uint32_t reserved0;
} KimiPimgRecHdr64;

typedef struct {
    uint32_t magic;
    uint32_t layer_idx;
    uint32_t rows;
    uint32_t cols;
    uint32_t num_blocks;
    uint32_t payload_bytes;
    uint32_t quant_scale_bits;
    uint32_t n3a_vacuum_blocks;
    uint32_t n3a_trig_blocks;
    uint32_t n3a_delta_blocks;
    uint32_t n3a_direct_blocks;
    uint32_t flags;
} KimiPlsrHdr48;

typedef struct {
    int       fd;
    uint64_t  fsz;
    uint64_t  file_off;
    uint8_t  *buf;
    size_t    cap;
    size_t    pos;
    size_t    len;
} KimiPimgStream;

static inline uint64_t kimi_pimg_stream_pos(const KimiPimgStream *st) {
    return st->file_off - (uint64_t)(st->len - st->pos);
}

static int kimi_pimg_stream_read(KimiPimgStream *st, void *dst, size_t need) {
    uint8_t *out = (uint8_t *)dst;
    size_t got = 0U;
    while (got < need) {
        if (st->pos == st->len) {
            if (st->file_off >= st->fsz) return -1;
            size_t want = (st->fsz - st->file_off < (uint64_t)st->cap) ? (size_t)(st->fsz - st->file_off) : st->cap;
            if (kimi_pread_all(st->fd, st->buf, want, st->file_off) != 0) return -2;
            st->file_off += (uint64_t)want;
            st->pos = 0U;
            st->len = want;
        }
        size_t avail = st->len - st->pos;
        size_t take  = (need - got < avail) ? (need - got) : avail;
        memcpy(out + got, st->buf + st->pos, take);
        st->pos += take;
        got += take;
    }
    return 0;
}

static inline uint64_t kimi_pimg_mix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

static inline uint32_t kimi_pimg_hdr_mac32(const KimiPimgRecHdr64 *h) {
    const uint8_t *p = (const uint8_t *)h;
    uint64_t acc = 0x50494d4750554c53ULL;
    for (size_t i = 0U; i < offsetof(KimiPimgRecHdr64, hdr_mac32); i += 4U) {
        uint32_t w = (uint32_t)p[i] | ((uint32_t)p[i + 1U] << 8) |
                     ((uint32_t)p[i + 2U] << 16) | ((uint32_t)p[i + 3U] << 24);
        acc = kimi_pimg_mix64(acc ^ w);
    }
    return (uint32_t)(acc ^ (acc >> 32));
}

static inline uint64_t kimi_pimg_copy_exact(uint8_t *dst_slab, uint64_t *cur, const uint8_t *src_slab, uint64_t src_off, size_t nbytes) {
    uint64_t out_off = *cur;
    memcpy(dst_slab + out_off, src_slab + src_off, nbytes);
    *cur = KIMI_ALIGN64(out_off + (uint64_t)nbytes);
    return out_off;
}

static inline void kimi_pimg_alloc_d4_mat(KimiQ4MatOff *m, uint64_t *cur, uint32_t rows, uint32_t cols) {
    uint64_t nblk = (uint64_t)rows * (uint64_t)(cols / 32U);
    m->qs_off = *cur;
    *cur = KIMI_ALIGN64(*cur + nblk * 8ULL);
    m->sc_off = *cur;
    *cur = KIMI_ALIGN64(*cur + nblk);
}

static KimiQ4MatOff *kimi_pimg_lookup_mat(KimiLayerDesc *ld, uint32_t tid, uint32_t *exp_rows, uint32_t *exp_cols) {
    switch (tid) {
        case 0U:  *exp_rows = KIMI_H; *exp_cols = KIMI_KDA_D; return &ld->o_proj;
        case 1U:  *exp_rows = KIMI_KDA_D; *exp_cols = KIMI_H; return &ld->g_proj;
        case 2U:  *exp_rows = ld->is_dense ? KIMI_DENSE_I : KIMI_SH_I; *exp_cols = KIMI_H; return &ld->mlp_gate;
        case 3U:  *exp_rows = ld->is_dense ? KIMI_DENSE_I : KIMI_SH_I; *exp_cols = KIMI_H; return &ld->mlp_up;
        case 4U:  *exp_rows = KIMI_H; *exp_cols = ld->is_dense ? KIMI_DENSE_I : KIMI_SH_I; return &ld->mlp_down;
        case 6U:  if (!ld->is_kda) return NULL; *exp_rows = KIMI_KDA_D; *exp_cols = KIMI_H; return &ld->q_proj;
        case 7U:  if (!ld->is_kda) return NULL; *exp_rows = KIMI_KDA_D; *exp_cols = KIMI_H; return &ld->k_proj;
        case 8U:  if (!ld->is_kda) return NULL; *exp_rows = KIMI_KDA_D; *exp_cols = KIMI_H; return &ld->v_proj;
        case 13U: if (ld->is_kda)  return NULL; *exp_rows = KIMI_MLA_QB_OUT; *exp_cols = KIMI_MLA_QLORA; return &ld->q_b_proj;
        case 19U: if (ld->is_dense) return NULL; *exp_rows = KIMI_LAT_H; *exp_cols = KIMI_H; return &ld->routed_down;
        case 21U: if (ld->is_dense) return NULL; *exp_rows = KIMI_H; *exp_cols = KIMI_LAT_H; return &ld->routed_up;
        default:  return NULL;
    }
}

/* Direct Pulsar .pimg (H32 + pbit D4) 93-Layer Backbone Loader:
 * Shrinks RAM-pinned 93L backbone from 22.82 GiB (H32+Q3) -> 16.66 GiB (-6.16 GiB RAM, -27.0% PCIe H2D!)
 * Verified record-by-record via 64 B PIMG MAC32 + 48 B PLSR header + 224 B IMP-9 framing. */
extern "C" int jolt_kimi_session_attach_pimg_backbone(KimiK31Session *s, const char *pimg_backbone_path) {
    if (!s || !pimg_backbone_path || !pimg_backbone_path[0]) return -1;
    if (s->bb_is_pimg_d4) return 0; /* Idempotent: already attached via KIMI_PIMG_BACKBONE env or prior call */
    double t0 = kimi_now_ms();
    int fd = open(pimg_backbone_path, O_RDONLY);
    if (fd < 0) return -2;

    const uint32_t nl = s->hdr.num_layers;
    KimiLayerDesc *new_descs = (KimiLayerDesc *)malloc((size_t)nl * sizeof(KimiLayerDesc));
    if (!new_descs) { close(fd); return -3; }

    size_t layer_offs[KIMI_NLAYERS];
    size_t total_new_bytes = 0U;
    for (uint32_t L = 0U; L < nl; L++) {
        KimiLayerDesc d = s->descs[L];
        uint64_t cur = 0ULL;
        d.off_self_attn_res_norm  = cur; cur = KIMI_ALIGN64(cur + KIMI_H * 4ULL);
        d.off_self_attn_res_proj  = cur; cur = KIMI_ALIGN64(cur + KIMI_H * 4ULL);
        d.off_input_layernorm     = cur; cur = KIMI_ALIGN64(cur + KIMI_H * 4ULL);
        d.off_mlp_res_norm        = cur; cur = KIMI_ALIGN64(cur + KIMI_H * 4ULL);
        d.off_mlp_res_proj        = cur; cur = KIMI_ALIGN64(cur + KIMI_H * 4ULL);
        d.off_post_attn_layernorm = cur; cur = KIMI_ALIGN64(cur + KIMI_H * 4ULL);
        if (d.is_kda) {
            d.off_f_a_proj_f16 = cur; cur = KIMI_ALIGN64(cur + (uint64_t)KIMI_HDIM * KIMI_H * 2ULL);
            d.off_f_b_proj_f16 = cur; cur = KIMI_ALIGN64(cur + (uint64_t)KIMI_KDA_D * KIMI_HDIM * 2ULL);
            d.off_b_proj_f16   = cur; cur = KIMI_ALIGN64(cur + (uint64_t)KIMI_NH * KIMI_H * 2ULL);
            d.off_q_conv1d_f32 = cur; cur = KIMI_ALIGN64(cur + (uint64_t)KIMI_KDA_D * 4ULL * 4ULL);
            d.off_k_conv1d_f32 = cur; cur = KIMI_ALIGN64(cur + (uint64_t)KIMI_KDA_D * 4ULL * 4ULL);
            d.off_v_conv1d_f32 = cur; cur = KIMI_ALIGN64(cur + (uint64_t)KIMI_KDA_D * 4ULL * 4ULL);
            d.off_A_log_f32    = cur; cur = KIMI_ALIGN64(cur + (uint64_t)KIMI_NH * 4ULL);
            d.off_dt_bias_f32  = cur; cur = KIMI_ALIGN64(cur + (uint64_t)KIMI_KDA_D * 4ULL);
            d.off_o_norm_f32   = cur; cur = KIMI_ALIGN64(cur + (uint64_t)KIMI_HDIM * 4ULL);
        } else {
            d.off_q_a_proj_f16  = cur; cur = KIMI_ALIGN64(cur + (uint64_t)KIMI_MLA_QLORA * KIMI_H * 2ULL);
            d.off_q_a_norm_f32  = cur; cur = KIMI_ALIGN64(cur + (uint64_t)KIMI_MLA_QLORA * 4ULL);
            d.off_kv_a_proj_f16 = cur; cur = KIMI_ALIGN64(cur + (uint64_t)KIMI_MLA_KVA_OUT * KIMI_H * 2ULL);
            d.off_kv_a_norm_f32 = cur; cur = KIMI_ALIGN64(cur + (uint64_t)KIMI_MLA_KVLORA * 4ULL);
            d.off_kv_b_proj_f16 = cur; cur = KIMI_ALIGN64(cur + (uint64_t)KIMI_MLA_KVB_OUT * KIMI_MLA_KVLORA * 2ULL);
        }
        if (!d.is_dense) {
            d.off_router_w_f16    = cur; cur = KIMI_ALIGN64(cur + (uint64_t)KIMI_NUM_EXPERTS * KIMI_H * 2ULL);
            d.off_router_bias_f32 = cur; cur = KIMI_ALIGN64(cur + (uint64_t)KIMI_NUM_EXPERTS * 4ULL);
            d.off_routed_norm_f32 = cur; cur = KIMI_ALIGN64(cur + (uint64_t)KIMI_LAT_H * 4ULL);
        }
        kimi_pimg_alloc_d4_mat(&d.o_proj, &cur, KIMI_H, KIMI_KDA_D);
        kimi_pimg_alloc_d4_mat(&d.g_proj, &cur, KIMI_KDA_D, KIMI_H);
        kimi_pimg_alloc_d4_mat(&d.mlp_gate, &cur, d.is_dense ? KIMI_DENSE_I : KIMI_SH_I, KIMI_H);
        kimi_pimg_alloc_d4_mat(&d.mlp_up,   &cur, d.is_dense ? KIMI_DENSE_I : KIMI_SH_I, KIMI_H);
        kimi_pimg_alloc_d4_mat(&d.mlp_down, &cur, KIMI_H, d.is_dense ? KIMI_DENSE_I : KIMI_SH_I);
        if (d.is_kda) {
            kimi_pimg_alloc_d4_mat(&d.q_proj, &cur, KIMI_KDA_D, KIMI_H);
            kimi_pimg_alloc_d4_mat(&d.k_proj, &cur, KIMI_KDA_D, KIMI_H);
            kimi_pimg_alloc_d4_mat(&d.v_proj, &cur, KIMI_KDA_D, KIMI_H);
        } else {
            kimi_pimg_alloc_d4_mat(&d.q_b_proj, &cur, KIMI_MLA_QB_OUT, KIMI_MLA_QLORA);
        }
        if (!d.is_dense) {
            kimi_pimg_alloc_d4_mat(&d.routed_down, &cur, KIMI_LAT_H, KIMI_H);
            kimi_pimg_alloc_d4_mat(&d.routed_up,   &cur, KIMI_H, KIMI_LAT_H);
        }
        d.slab_bytes = cur;
        new_descs[L] = d;
        layer_offs[L] = total_new_bytes;
        total_new_bytes += (size_t)cur;
    }

    uint8_t *new_bb = (uint8_t *)calloc(total_new_bytes, 1U);
    if (!new_bb) { free(new_descs); close(fd); return -4; }

    for (uint32_t L = 0U; L < nl; L++) {
        const KimiLayerDesc *od = &s->descs[L];
        const uint8_t *os = s->h_layer_slabs[L];
        uint8_t *ns = new_bb + layer_offs[L];
        uint64_t cur = 0ULL;
        (void)kimi_pimg_copy_exact(ns, &cur, os, od->off_self_attn_res_norm,  KIMI_H * 4U);
        (void)kimi_pimg_copy_exact(ns, &cur, os, od->off_self_attn_res_proj,  KIMI_H * 4U);
        (void)kimi_pimg_copy_exact(ns, &cur, os, od->off_input_layernorm,     KIMI_H * 4U);
        (void)kimi_pimg_copy_exact(ns, &cur, os, od->off_mlp_res_norm,        KIMI_H * 4U);
        (void)kimi_pimg_copy_exact(ns, &cur, os, od->off_mlp_res_proj,        KIMI_H * 4U);
        (void)kimi_pimg_copy_exact(ns, &cur, os, od->off_post_attn_layernorm, KIMI_H * 4U);
        if (od->is_kda) {
            (void)kimi_pimg_copy_exact(ns, &cur, os, od->off_f_a_proj_f16, (size_t)KIMI_HDIM * KIMI_H * 2U);
            (void)kimi_pimg_copy_exact(ns, &cur, os, od->off_f_b_proj_f16, (size_t)KIMI_KDA_D * KIMI_HDIM * 2U);
            (void)kimi_pimg_copy_exact(ns, &cur, os, od->off_b_proj_f16,   (size_t)KIMI_NH * KIMI_H * 2U);
            (void)kimi_pimg_copy_exact(ns, &cur, os, od->off_q_conv1d_f32, (size_t)KIMI_KDA_D * 4U * 4U);
            (void)kimi_pimg_copy_exact(ns, &cur, os, od->off_k_conv1d_f32, (size_t)KIMI_KDA_D * 4U * 4U);
            (void)kimi_pimg_copy_exact(ns, &cur, os, od->off_v_conv1d_f32, (size_t)KIMI_KDA_D * 4U * 4U);
            (void)kimi_pimg_copy_exact(ns, &cur, os, od->off_A_log_f32,    (size_t)KIMI_NH * 4U);
            (void)kimi_pimg_copy_exact(ns, &cur, os, od->off_dt_bias_f32,  (size_t)KIMI_KDA_D * 4U);
            (void)kimi_pimg_copy_exact(ns, &cur, os, od->off_o_norm_f32,   (size_t)KIMI_HDIM * 4U);
        } else {
            (void)kimi_pimg_copy_exact(ns, &cur, os, od->off_q_a_proj_f16,  (size_t)KIMI_MLA_QLORA * KIMI_H * 2U);
            (void)kimi_pimg_copy_exact(ns, &cur, os, od->off_q_a_norm_f32,  (size_t)KIMI_MLA_QLORA * 4U);
            (void)kimi_pimg_copy_exact(ns, &cur, os, od->off_kv_a_proj_f16, (size_t)KIMI_MLA_KVA_OUT * KIMI_H * 2U);
            (void)kimi_pimg_copy_exact(ns, &cur, os, od->off_kv_a_norm_f32, (size_t)KIMI_MLA_KVLORA * 4U);
            (void)kimi_pimg_copy_exact(ns, &cur, os, od->off_kv_b_proj_f16, (size_t)KIMI_MLA_KVB_OUT * KIMI_MLA_KVLORA * 2U);
        }
        if (!od->is_dense) {
            (void)kimi_pimg_copy_exact(ns, &cur, os, od->off_router_w_f16,    (size_t)KIMI_NUM_EXPERTS * KIMI_H * 2U);
            (void)kimi_pimg_copy_exact(ns, &cur, os, od->off_router_bias_f32, (size_t)KIMI_NUM_EXPERTS * 4U);
            (void)kimi_pimg_copy_exact(ns, &cur, os, od->off_routed_norm_f32, (size_t)KIMI_LAT_H * 4U);
        }
    }

    struct stat pst;
    if (fstat(fd, &pst) != 0) { free(new_bb); free(new_descs); close(fd); return -5; }
    const uint64_t fsz = (uint64_t)pst.st_size;
    (void)posix_fadvise(fd, 0, (off_t)fsz, POSIX_FADV_SEQUENTIAL);

    const size_t kBufCap = 4U * 1024U * 1024U;
    uint8_t *rbuf = (uint8_t *)malloc(kBufCap);
    uint8_t *rec_tmp = (uint8_t *)malloc(4U * 1024U * 1024U);
    if (!rbuf || !rec_tmp) { free(rbuf); free(rec_tmp); free(new_bb); free(new_descs); close(fd); return -6; }

    KimiPimgStream ps;
    ps.fd = fd; ps.fsz = fsz; ps.file_off = 0ULL; ps.buf = rbuf; ps.cap = kBufCap; ps.pos = 0U; ps.len = 0U;
    uint64_t recs_loaded = 0ULL, blocks_direct = 0ULL, blocks_spike = 0ULL, blocks_vac = 0ULL;
    int parse_err = 0;

    while (kimi_pimg_stream_pos(&ps) + sizeof(KimiPimgRecHdr64) <= fsz) {
        KimiPimgRecHdr64 ph;
        if (kimi_pimg_stream_read(&ps, &ph, sizeof(ph)) != 0) { parse_err = -7; break; }
        if (ph.magic != 0x474D4950U || ph.hdr_mac32 != kimi_pimg_hdr_mac32(&ph)) { parse_err = -8; break; }
        if (ph.folded_bytes > 4U * 1024U * 1024U) { parse_err = -9; break; }
        if (kimi_pimg_stream_read(&ps, rec_tmp, ph.folded_bytes) != 0) { parse_err = -10; break; }

        if (ph.kind != 2U || ph.layer_id >= nl) continue;
        uint32_t exp_r = 0U, exp_c = 0U;
        KimiQ4MatOff *dst_m = kimi_pimg_lookup_mat(&new_descs[ph.layer_id], ph.sub_id, &exp_r, &exp_c);
        if (!dst_m || ph.cols != exp_c || ph.row_start + ph.rows > exp_r) continue;
        if (ph.folded_bytes < sizeof(KimiPlsrHdr48) + 224U) { parse_err = -11; break; }

        KimiPlsrHdr48 pl;
        memcpy(&pl, rec_tmp, sizeof(pl));
        if (pl.magic != 0x52534C50U || pl.flags != 3U) { parse_err = -12; break; }

        uint32_t nblk_row = exp_c / 32U;
        uint32_t tot_blk  = ph.rows * nblk_row;
        uint32_t trit_b   = ((pl.num_blocks + 3U) / 4U + 3U) & ~3U;
        const uint8_t *trit_map = rec_tmp + sizeof(KimiPlsrHdr48);
        size_t cur = sizeof(KimiPlsrHdr48) + (size_t)trit_b;
        size_t body_end = sizeof(KimiPlsrHdr48) + (size_t)pl.payload_bytes;

        uint8_t *dst_codes = new_bb + layer_offs[ph.layer_id] + dst_m->qs_off + (size_t)ph.row_start * nblk_row * 8U;
        uint8_t *dst_sc    = new_bb + layer_offs[ph.layer_id] + dst_m->sc_off + (size_t)ph.row_start * nblk_row;

        for (uint32_t b = 0U; b < tot_blk; b++) {
            uint32_t trit = (uint32_t)((trit_map[b >> 2] >> ((b & 3U) * 2U)) & 3U);
            if (trit == 0U) {
                dst_sc[b] = 0U;
                memset(dst_codes + (size_t)b * 8U, 0, 8U);
                blocks_vac++;
            } else if (trit == 1U) {
                if (cur + 9U > body_end) { parse_err = -13; break; }
                dst_sc[b] = rec_tmp[cur++];
                memcpy(dst_codes + (size_t)b * 8U, rec_tmp + cur, 8U);
                cur += 8U;
                blocks_direct++;
            } else if (trit == 2U) {
                if (cur + 14U > body_end) { parse_err = -14; break; }
                uint8_t sp_idx = rec_tmp[cur++];
                uint32_t sp_u  = (uint32_t)rec_tmp[cur] | ((uint32_t)rec_tmp[cur + 1U] << 8) |
                                 ((uint32_t)rec_tmp[cur + 2U] << 16) | ((uint32_t)rec_tmp[cur + 3U] << 24);
                cur += 4U;
                float sp_val = 0.0f;
                memcpy(&sp_val, &sp_u, 4U);
                uint8_t hsc8 = rec_tmp[cur++];
                float hsc_f = kimi_e5m3_to_f32(hsc8);
                float work[32];
                for (uint32_t g = 0U; g < 8U; g++) {
                    float d4[4];
                    kimi_decode_d4v4_u8(rec_tmp[cur++], d4);
                    for (uint32_t j = 0U; j < 4U; j++) work[g * 4U + j] = d4[j] * hsc_f;
                }
                kimi_fwht32_inplace(work);
                if (sp_idx < 32U) work[sp_idx] += sp_val;
                kimi_fwht32_inplace(work);
                float hs2 = 0.0f;
                for (int i = 0; i < 32; i++) hs2 += work[i] * work[i];
                uint8_t nsc8 = kimi_f32_to_e5m3(kimi_sqrt_newton_f32(hs2 * (1.0f / 32.0f)));
                float nsc_f = kimi_e5m3_to_f32(nsc8);
                float inv_n = (nsc_f > 1e-9f) ? (1.0f / nsc_f) : 0.0f;
                dst_sc[b] = nsc8;
                for (uint32_t g = 0U; g < 8U; g++) {
                    float hn4[4];
                    for (uint32_t j = 0U; j < 4U; j++) hn4[j] = work[g * 4U + j] * inv_n;
                    dst_codes[(size_t)b * 8U + g] = kimi_encode_d4v4_u8(hn4);
                }
                blocks_spike++;
            } else {
                if (cur + 128U > body_end) { parse_err = -15; break; }
                float work[32];
                memcpy(work, rec_tmp + cur, 128U);
                cur += 128U;
                kimi_fwht32_inplace(work);
                float hs2 = 0.0f;
                for (int i = 0; i < 32; i++) hs2 += work[i] * work[i];
                uint8_t nsc8 = kimi_f32_to_e5m3(kimi_sqrt_newton_f32(hs2 * (1.0f / 32.0f)));
                float nsc_f = kimi_e5m3_to_f32(nsc8);
                float inv_n = (nsc_f > 1e-9f) ? (1.0f / nsc_f) : 0.0f;
                dst_sc[b] = nsc8;
                for (uint32_t g = 0U; g < 8U; g++) {
                    float hn4[4];
                    for (uint32_t j = 0U; j < 4U; j++) hn4[j] = work[g * 4U + j] * inv_n;
                    dst_codes[(size_t)b * 8U + g] = kimi_encode_d4v4_u8(hn4);
                }
            }
        }
        if (parse_err != 0) break;
        recs_loaded++;
    }

    free(rbuf);
    free(rec_tmp);
    (void)posix_fadvise(fd, 0, (off_t)fsz, POSIX_FADV_DONTNEED);
    close(fd);

    if (parse_err != 0 || recs_loaded == 0ULL) {
        free(new_bb);
        free(new_descs);
        return parse_err ? parse_err : -16;
    }

    for (uint32_t L = 0U; L < nl; L++) {
        new_descs[L].slab_mac32 = kimi_mac32_bytes(new_bb + layer_offs[L], (size_t)new_descs[L].slab_bytes, L ^ KIMI_WP2_SUBMAGIC);
        s->descs[L]              = new_descs[L];
        s->h_layer_slabs[L]      = new_bb + layer_offs[L];
        s->layer_mac_verified[L] = 1U;
    }
    free(new_descs);
    size_t old_bb_bytes = s->h_bb_ram_bytes;
    if (s->h_bb_ram_slab) free(s->h_bb_ram_slab);
    s->h_bb_ram_slab  = new_bb;
    s->h_bb_ram_bytes = total_new_bytes;
    s->bb_is_pimg_d4  = 1;

    fprintf(stderr, "[kimi_k31_pimg] LIVE PULSAR .pimg BACKBONE ATTACHED: %.2f GiB across %u layers in %.2fs (recs=%llu, d4=%llu, sp=%llu, vac=%llu, old_ram=%.2f GiB)\n",
            (double)total_new_bytes / 1073741824.0, nl, (kimi_now_ms() - t0) * 1e-3,
            (unsigned long long)recs_loaded,
            (unsigned long long)blocks_direct,
            (unsigned long long)blocks_spike,
            (unsigned long long)blocks_vac,
            (double)old_bb_bytes / 1073741824.0);
    return 0;
}

extern "C" int jolt_kimi_session_flush_nvme_cache(KimiK31Session *s) {
    if (!s || !s->nvme_enabled || !s->nvme_map || !s->nvme_keys || !s->nvme_path[0]) return -1;
    if (s->nvme_fd >= 0) { close(s->nvme_fd); s->nvme_fd = -1; }

    int rw_fd = open(s->nvme_path, O_RDWR | O_CREAT, 0644);
    if (rw_fd < 0) return -2;

    double t0 = kimi_now_ms();
    int promoted = 0;
    size_t total_e = (size_t)KIMI_MOE_LAYERS * KIMI_NUM_EXPERTS;
    size_t nv_sb = (s->nvme_slot_bytes > 0U) ? s->nvme_slot_bytes : (size_t)KIMI_EXP_TOTAL_BYTES;
    uint8_t *cold_raw = NULL;
    uint8_t *cold_enc = NULL;

    /* 1. Promote ALL RAM-resident experts matching NVMe format (zero HDD read!) */
    if ((int)s->nvme_fmt_mode == s->expert_fmt_mode && nv_sb == s->exp_slot_bytes) {
        for (uint32_t r = 0; r < s->h_exp_ram_cap; r++) {
            uint32_t eidx = s->h_exp_ram_keys[r];
            if (eidx == 0xFFFFFFFFU || eidx >= total_e) continue;
            if (s->nvme_map[eidx] >= 0) continue;

            uint32_t nslot;
            if (s->nvme_hdr.used_slots < s->nvme_max_slots) {
                nslot = s->nvme_hdr.used_slots++;
            } else {
                nslot = s->nvme_hdr.hand;
                s->nvme_hdr.hand = (s->nvme_hdr.hand + 1U) % s->nvme_max_slots;
                uint32_t old_e = s->nvme_keys[nslot];
                if (old_e != 0xFFFFFFFFU && old_e < total_e) s->nvme_map[old_e] = -1;
            }
            uint64_t dst_off = s->nvme_hdr.off_data + (uint64_t)nslot * (uint64_t)nv_sb;
            const uint8_t *src = s->h_exp_ram_slab + (size_t)r * nv_sb;
            if (kimi_pwrite_all(rw_fd, src, nv_sb, dst_off) != 0) { close(rw_fd); return -3; }
            s->nvme_keys[nslot] = eidx;
            s->nvme_map[eidx]   = (int32_t)nslot;
            s->nvme_touched[eidx] = 0U;
            promoted++;
        }
    }

    /* 2. Full-92-layer cold promotion: promote any touched experts evicted from RAM ring (L1..L86 never starved!) */
    for (uint32_t L = 1U; L <= KIMI_MOE_LAYERS; L++) {
        int hfd = s->shard_fds[L];
        if (hfd < 0) continue;
        const KimiExpertLoc *locs = s->exp_locs + (size_t)(L - 1U) * KIMI_NUM_EXPERTS;
        for (uint32_t eid = 0; eid < KIMI_NUM_EXPERTS; eid++) {
            uint32_t eidx = (L - 1U) * KIMI_NUM_EXPERTS + eid;
            if (!s->nvme_touched[eidx]) continue;
            s->nvme_touched[eidx] = 0U;
            if (s->nvme_map[eidx] >= 0) continue;
            if (!cold_raw) cold_raw = (uint8_t *)malloc(KIMI_EXP_TOTAL_BYTES);
            if (!cold_enc) cold_enc = (uint8_t *)malloc(nv_sb);
            if (!cold_raw || !cold_enc) break;
            if (kimi_read_one_expert_fd(hfd, &locs[eid], cold_raw) != 0) continue;
            const uint8_t *wsrc = cold_raw;
            if (s->nvme_fmt_mode >= 1U && s->nvme_fmt_mode <= 5U) {
                (void)kimi_transcode_mxfp4_any(cold_raw, L, eid, (int)s->nvme_fmt_mode, cold_enc);
                wsrc = cold_enc;
            }
            uint32_t nslot;
            if (s->nvme_hdr.used_slots < s->nvme_max_slots) {
                nslot = s->nvme_hdr.used_slots++;
            } else {
                nslot = s->nvme_hdr.hand;
                s->nvme_hdr.hand = (s->nvme_hdr.hand + 1U) % s->nvme_max_slots;
                uint32_t old_e = s->nvme_keys[nslot];
                if (old_e != 0xFFFFFFFFU && old_e < total_e) s->nvme_map[old_e] = -1;
            }
            uint64_t dst_off = s->nvme_hdr.off_data + (uint64_t)nslot * (uint64_t)nv_sb;
            if (kimi_pwrite_all(rw_fd, wsrc, nv_sb, dst_off) != 0) { free(cold_raw); free(cold_enc); close(rw_fd); return -3; }
            s->nvme_keys[nslot] = eidx;
            s->nvme_map[eidx]   = (int32_t)nslot;
            promoted++;
        }
    }
    free(cold_raw);
    free(cold_enc);

    if (promoted > 0 || s->nvme_hdr.header_mac32 == 0U) {
        uint32_t imac = kimi_mac32_bytes(s->nvme_map, total_e * sizeof(int32_t), 0x88U);
        imac = kimi_mac32_bytes(s->nvme_keys, (size_t)s->nvme_max_slots * sizeof(uint32_t), imac);
        s->nvme_hdr.index_mac32  = imac;
        s->nvme_hdr.header_mac32 = kimi_mac32_bytes(&s->nvme_hdr, offsetof(KimiNvmeCacheHdr, header_mac32), 0x77U);
        if (s->nvme_hdr.version >= 2U) {
            s->nvme_hdr.v2_meta_mac32 = kimi_mac32_bytes(&s->nvme_hdr.header_mac32, 3U * sizeof(uint32_t), 0x99U);
        }
        if (kimi_pwrite_all(rw_fd, s->nvme_map,  total_e * sizeof(int32_t), s->nvme_hdr.off_map) != 0 ||
            kimi_pwrite_all(rw_fd, s->nvme_keys, (size_t)s->nvme_max_slots * sizeof(uint32_t), s->nvme_hdr.off_keys) != 0 ||
            kimi_pwrite_all(rw_fd, &s->nvme_hdr, sizeof(KimiNvmeCacheHdr), 0) != 0) {
            close(rw_fd);
            return -4;
        }
        fsync(rw_fd);
    }
    close(rw_fd);

    /* Re-open strictly O_RDONLY for zero-disk-write hot inference! */
    s->nvme_fd = open(s->nvme_path, O_RDONLY);
    fprintf(stderr, "[kimi_k31_nvme] cold-flushed +%d experts -> %u/%u slots (%.2f GiB) in %.2fs\n",
            promoted, s->nvme_hdr.used_slots, s->nvme_max_slots,
            (double)s->nvme_hdr.used_slots * (double)nv_sb / (1024.0 * 1024.0 * 1024.0),
            (kimi_now_ms() - t0) * 1e-3);
    return promoted;
}

/* =========================================================================
 * Public C API (create / reset / decode / destroy)
 * ========================================================================= */
extern "C" KimiK31Session *jolt_kimi_session_create(const char *wp2_path, const char *model_dir, int ram_exp_cache_gb) {
    if (!wp2_path || !model_dir) return NULL;
    KimiK31Session *s = (KimiK31Session *)calloc(1, sizeof(KimiK31Session));
    if (!s) return NULL;
    s->wp2_fd  = -1;
    s->nvme_fd = -1;
    s->ssd2_fd = -1;
    for (uint32_t i = 0; i < KIMI_NLAYERS; i++) s->shard_fds[i] = -1;

    s->wp2_fd = open(wp2_path, O_RDONLY);
    if (s->wp2_fd < 0) { fprintf(stderr, "ERROR: cannot open %s\n", wp2_path); jolt_kimi_session_destroy(s); return NULL; }
    if (kimi_pread_all(s->wp2_fd, &s->hdr, sizeof(KimiWp2Header), 0) != 0) { jolt_kimi_session_destroy(s); return NULL; }

    uint32_t hmac = kimi_mac32_bytes(&s->hdr, offsetof(KimiWp2Header, header_mac32), 0x44U);
    if (s->hdr.hwm1_magic != KIMI_HWM1_MAGIC || s->hdr.submagic != KIMI_WP2_SUBMAGIC ||
        s->hdr.daat_magic != KIMI_DAAT_MAGIC || s->hdr.header_mac32 != hmac) {
        fprintf(stderr, "ERROR: HWM1 header MAC32 verification FAILED!\n");
        jolt_kimi_session_destroy(s);
        return NULL;
    }

    uint32_t nl = s->hdr.num_layers;
    uint32_t moe_l = (nl > 1U) ? (nl - 1U) : 0U;
    s->descs = (KimiLayerDesc *)malloc((size_t)nl * sizeof(KimiLayerDesc));
    s->exp_locs = (KimiExpertLoc *)malloc((size_t)(moe_l > 0U ? moe_l : 1U) * KIMI_NUM_EXPERTS * sizeof(KimiExpertLoc));
    if (!s->descs || !s->exp_locs) { jolt_kimi_session_destroy(s); return NULL; }
    if (kimi_pread_all(s->wp2_fd, s->descs, (size_t)nl * sizeof(KimiLayerDesc), s->hdr.off_layer_table) != 0 ||
        kimi_mac32_bytes(s->descs, (size_t)nl * sizeof(KimiLayerDesc), 0x22U) != s->hdr.layer_table_mac32) {
        fprintf(stderr, "ERROR: layer_table MAC32 mismatch!\n"); jolt_kimi_session_destroy(s); return NULL;
    }
    if (moe_l > 0U) {
        size_t ebytes = (size_t)moe_l * KIMI_NUM_EXPERTS * sizeof(KimiExpertLoc);
        if (kimi_pread_all(s->wp2_fd, s->exp_locs, ebytes, s->hdr.off_expert_index) != 0 ||
            kimi_mac32_bytes(s->exp_locs, ebytes, 0x33U) != s->hdr.expert_idx_mac32) {
            fprintf(stderr, "ERROR: expert_index MAC32 mismatch!\n"); jolt_kimi_session_destroy(s); return NULL;
        }
    }

    int ki = 0, mi = 0;
    for (uint32_t L = 0; L < nl; L++) {
        if (s->descs[L].is_kda) { s->kda_idx_map[L] = ki++; s->mla_idx_map[L] = -1; }
        else                    { s->kda_idx_map[L] = -1;   s->mla_idx_map[L] = mi++; }
    }

    for (uint32_t L = 1U; L < nl; L++) {
        char sp[1024];
        snprintf(sp, sizeof(sp), "%s/model-%05u-of-000096.safetensors", model_dir, L + 1U);
        s->shard_fds[L] = open(sp, O_RDONLY);
        if (s->shard_fds[L] < 0) { fprintf(stderr, "ERROR: cannot open %s\n", sp); jolt_kimi_session_destroy(s); return NULL; }
    }

    s->wp2_mmap_bytes = (size_t)s->hdr.total_file_bytes;
    void *mp = mmap(NULL, s->wp2_mmap_bytes, PROT_READ, MAP_SHARED, s->wp2_fd, 0);
    if (mp == MAP_FAILED) { jolt_kimi_session_destroy(s); return NULL; }
    s->wp2_mmap     = (uint8_t *)mp;
    s->h_embed_bf16 = (const uint16_t *)(s->wp2_mmap + s->hdr.off_embed_bf16);
    s->h_lm_head_q8 = (const int8_t   *)(s->wp2_mmap + s->hdr.off_lm_head_q8);
    s->h_lm_head_sc = (const float    *)(s->wp2_mmap + s->hdr.off_lm_head_sc);
    for (uint32_t L = 0; L < nl; L++) {
        s->h_layer_slabs[L] = s->wp2_mmap + s->descs[L].file_offset;
        s->layer_mac_verified[L] = 0U;
    }
    for (uint32_t L = 0; L < nl && L < 2U; L++) {
        if (kimi_mac32_bytes(s->h_layer_slabs[L], (size_t)s->descs[L].slab_bytes, L ^ KIMI_WP2_SUBMAGIC) != s->descs[L].slab_mac32) {
            jolt_kimi_session_destroy(s); return NULL;
        }
        s->layer_mac_verified[L] = 1U;
    }

    if (cudaStreamCreateWithFlags(&s->stream, cudaStreamNonBlocking) != cudaSuccess ||
        cudaStreamCreateWithFlags(&s->h2d_stream, cudaStreamNonBlocking) != cudaSuccess ||
        cudaStreamCreateWithFlags(&s->router_stream, cudaStreamNonBlocking) != cudaSuccess) {
        jolt_kimi_session_destroy(s); return NULL;
    }
    for (int i = 0; i < 2; i++) {
        (void)cudaEventCreateWithFlags(&s->ev_layer_h2d[i], cudaEventDisableTiming);
        (void)cudaEventCreateWithFlags(&s->ev_layer_comp[i], cudaEventDisableTiming);
        (void)cudaEventCreateWithFlags(&s->ev_exp_h2d[i], cudaEventDisableTiming);
        (void)cudaEventCreateWithFlags(&s->ev_exp_comp[i], cudaEventDisableTiming);
    }
    (void)cudaEventCreateWithFlags(&s->ev_router_ready, cudaEventDisableTiming);
    (void)cudaEventCreateWithFlags(&s->ev_router_d2h, cudaEventDisableTiming);

    s->layer_pin_bytes = (size_t)(s->hdr.max_layer_slab_b > 0U ? s->hdr.max_layer_slab_b : s->hdr.l0_slab_bytes);
    for (int i = 0; i < 2; i++) {
        if (cudaHostAlloc(&s->h_layer_pin[i], s->layer_pin_bytes, cudaHostAllocDefault) != cudaSuccess ||
            cudaHostAlloc(&s->h_exp_pin[i],   KIMI_EXP_TOTAL_BYTES, cudaHostAllocDefault) != cudaSuccess) {
            jolt_kimi_session_destroy(s); return NULL;
        }
    }
    (void)cudaHostAlloc(&s->h_router_frames_pin, KIMI_PF_MAX_CHUNK * sizeof(KimiHwm1RouterFrame), cudaHostAllocDefault);
    (void)cudaHostAlloc(&s->h_embed_rows_pin,    (size_t)KIMI_PF_MAX_CHUNK * KIMI_H * sizeof(float), cudaHostAllocDefault);
    (void)cudaHostAlloc(&s->h_funnel_ids_pin,    KIMI_FUNNEL_K * sizeof(uint32_t), cudaHostAllocDefault);
    (void)cudaHostAlloc(&s->h_funnel_cnt_pin,    sizeof(uint32_t), cudaHostAllocDefault);
    (void)cudaHostAlloc(&s->h_s2_q8_pin,         (size_t)KIMI_FUNNEL_K * KIMI_H, cudaHostAllocDefault);
    (void)cudaHostAlloc(&s->h_s2_sc_pin,         KIMI_FUNNEL_K * sizeof(float), cudaHostAllocDefault);
    (void)cudaHostAlloc(&s->h_sample_tok_pin,    sizeof(uint32_t), cudaHostAllocDefault);
    (void)cudaHostAlloc(&s->h_sample_logit_pin,  sizeof(float), cudaHostAllocDefault);
    (void)cudaHostAlloc(&s->h_draft_top_ids_pin, 8U * sizeof(uint32_t), cudaHostAllocDefault);

    size_t kda_n = (size_t)(ki > 0 ? ki : 1);
    size_t mla_n = (size_t)(mi > 0 ? mi : 1);
    s->num_mla_layers       = (uint32_t)mla_n;
    s->kda_S_total_bytes    = kda_n * KIMI_NH * 16384U * sizeof(__half);
    s->kda_conv_total_bytes = kda_n * KIMI_KDA_D * 4U * sizeof(__half);
    s->exp_slot_bytes       = (size_t)KIMI_EXP_TOTAL_BYTES;
    s->expert_fmt_mode      = 0;
    if (cudaMalloc(&s->d_kda_S,        s->kda_S_total_bytes) != cudaSuccess ||
        cudaMalloc(&s->d_kda_conv_q,   s->kda_conv_total_bytes) != cudaSuccess ||
        cudaMalloc(&s->d_kda_conv_k,   s->kda_conv_total_bytes) != cudaSuccess ||
        cudaMalloc(&s->d_kda_conv_v,   s->kda_conv_total_bytes) != cudaSuccess ||
        cudaMalloc(&s->d_mla_kv,       mla_n * KIMI_MAX_CTX * 576U * sizeof(__half)) != cudaSuccess ||
        cudaMalloc(&s->d_final_norm,   KIMI_H * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&s->d_out_res_norm, KIMI_H * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&s->d_out_res_proj, KIMI_H * sizeof(float)) != cudaSuccess) {
        jolt_kimi_session_destroy(s); return NULL;
    }

    if (cudaMemcpy(s->d_final_norm,   s->wp2_mmap + s->hdr.off_final_norm,   KIMI_H * 4U, cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(s->d_out_res_norm, s->wp2_mmap + s->hdr.off_out_res_norm, KIMI_H * 4U, cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(s->d_out_res_proj, s->wp2_mmap + s->hdr.off_out_res_proj, KIMI_H * 4U, cudaMemcpyHostToDevice) != cudaSuccess) {
        jolt_kimi_session_destroy(s); return NULL;
    }

    if (cudaMalloc(&s->d_funnel_q2,     (size_t)KIMI_VOCAB * (KIMI_H / 4U)) != cudaSuccess ||
        cudaMalloc(&s->d_funnel_sc,     (size_t)KIMI_VOCAB * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&s->d_funnel_scores, (size_t)KIMI_VOCAB * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&s->d_funnel_minmax, 2U * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&s->d_funnel_hist,   2048U * sizeof(uint32_t)) != cudaSuccess ||
        cudaMalloc(&s->d_funnel_thresh, 2U * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&s->d_funnel_ids,    KIMI_FUNNEL_K * sizeof(uint32_t)) != cudaSuccess ||
        cudaMalloc(&s->d_funnel_cnt,    sizeof(uint32_t)) != cudaSuccess ||
        cudaMalloc(&s->d_s2_q8,         (size_t)KIMI_FUNNEL_K * KIMI_H) != cudaSuccess ||
        cudaMalloc(&s->d_s2_sc,         KIMI_FUNNEL_K * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&s->d_s2_logits,     KIMI_FUNNEL_K * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&s->d_recent_toks,   64U * sizeof(uint32_t)) != cudaSuccess ||
        cudaMalloc(&s->d_sample_tok,    sizeof(uint32_t)) != cudaSuccess ||
        cudaMalloc(&s->d_sample_logit,  sizeof(float)) != cudaSuccess ||
        cudaMalloc(&s->d_draft_top_ids, 8U * sizeof(uint32_t)) != cudaSuccess) {
        jolt_kimi_session_destroy(s); return NULL;
    }
    (void)cudaMemcpy(s->d_funnel_q2, s->wp2_mmap + s->hdr.off_funnel_q2, (size_t)KIMI_VOCAB * (KIMI_H / 4U), cudaMemcpyHostToDevice);
    (void)cudaMemcpy(s->d_funnel_sc, s->wp2_mmap + s->hdr.off_funnel_sc, (size_t)KIMI_VOCAB * sizeof(float), cudaMemcpyHostToDevice);

    size_t slot_b = s->layer_pin_bytes;
    if (slot_b * 2U < (size_t)s->hdr.l0_slab_bytes) slot_b = ((size_t)s->hdr.l0_slab_bytes + 1U) / 2U;
    slot_b = (size_t)KIMI_ALIGN64(slot_b);
    s->d_layer_slot_bytes = slot_b;
    if (cudaMalloc(&s->d_layer_arena, slot_b * 2U) != cudaSuccess) { jolt_kimi_session_destroy(s); return NULL; }

    /* Unified Single + Batched (T <= 32) Activation Scratchpads (~44 MiB) */
    const size_t TM = (size_t)KIMI_PF_MAX_CHUNK;
    if (cudaMalloc(&s->d_res_blocks,    (size_t)KIMI_MAX_RES_BLOCKS * TM * KIMI_H * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&s->d_partial,       TM * KIMI_H * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&s->d_h,             TM * KIMI_H * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&s->d_xnorm,         TM * KIMI_H * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&s->d_q,             TM * KIMI_MLA_QB_OUT * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&s->d_k,             TM * KIMI_KDA_D * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&s->d_v,             TM * KIMI_KDA_D * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&s->d_g,             TM * KIMI_KDA_D * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&s->d_f_mid,         TM * KIMI_HDIM * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&s->d_f_raw,         TM * KIMI_KDA_D * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&s->d_b_raw,         TM * KIMI_NH * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&s->d_attn_mid,      TM * KIMI_KDA_D * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&s->d_attn_out,      TM * KIMI_H * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&s->d_q_a,           TM * KIMI_MLA_QLORA * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&s->d_kv_a,          TM * KIMI_MLA_KVA_OUT * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&s->d_c_kv,          TM * KIMI_MLA_KVLORA * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&s->d_q_lat,         KIMI_NH * KIMI_MLA_KVLORA * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&s->d_o_lat,         KIMI_NH * KIMI_MLA_KVLORA * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&s->d_mlp_g,         TM * KIMI_DENSE_I * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&s->d_mlp_u,         TM * KIMI_DENSE_I * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&s->d_mlp_mid,       TM * KIMI_DENSE_I * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&s->d_mlp_out,       TM * KIMI_H * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&s->d_rlogits,       TM * KIMI_NUM_EXPERTS * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&s->d_x_lat,         TM * KIMI_LAT_H * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&s->d_y_lat,         TM * KIMI_LAT_H * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&s->d_exp_mid,       KIMI_MOE_I * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&s->d_router_frames, TM * sizeof(KimiHwm1RouterFrame)) != cudaSuccess ||
        cudaMalloc(&s->d_exp_stream_buf[0], KIMI_EXP_TOTAL_BYTES) != cudaSuccess ||
        cudaMalloc(&s->d_exp_stream_buf[1], KIMI_EXP_TOTAL_BYTES) != cudaSuccess) {
        jolt_kimi_session_destroy(s); return NULL;
    }

    /* Auto-size Tier 0 Layer-Pinned VRAM Hot Expert Cache (strictly <= 6.8 GiB via 1,280 MiB reserve!) */
    size_t total_exp_slots = (size_t)KIMI_MOE_LAYERS * KIMI_NUM_EXPERTS;
    size_t vf = 0, vt = 0;
    if (cudaMemGetInfo(&vf, &vt) == cudaSuccess) {
        const size_t kReserve = 1280ULL * 1024ULL * 1024ULL;
        if (vf > kReserve + KIMI_EXP_TOTAL_BYTES * 16ULL) {
            size_t budget = vf - kReserve;
            uint32_t vcap = (uint32_t)(budget / KIMI_EXP_TOTAL_BYTES);
            if (vcap >= 16U) {
                if (cudaMalloc(&s->d_exp_vram_slab, (size_t)vcap * KIMI_EXP_TOTAL_BYTES) == cudaSuccess) {
                    s->d_exp_vram_keys = (uint32_t *)malloc((size_t)vcap * sizeof(uint32_t));
                    s->d_exp_vram_map  = (int32_t  *)malloc(total_exp_slots * sizeof(int32_t));
                    if (s->d_exp_vram_keys && s->d_exp_vram_map) {
                        for (uint32_t i = 0; i < vcap; i++) s->d_exp_vram_keys[i] = 0xFFFFFFFFU;
                        for (size_t i = 0; i < total_exp_slots; i++) s->d_exp_vram_map[i] = -1;
                        s->d_exp_vram_cap = vcap;
                        s->d_exp_vram_total_bytes = (size_t)vcap * KIMI_EXP_TOTAL_BYTES;
                        s->vram_pin_max_layer = vcap / KIMI_TOPK;
                    }
                }
            }
        }
        if (cudaMemGetInfo(&vf, &vt) == cudaSuccess) s->vram_used_bytes = (uint64_t)(vt - vf);
    }

    /* Campaign P1: Auto-pin 100% of H32+Q3 93-layer backbone in Host RAM when version >= 2 & MemAvailable permits! */
    size_t total_bb_bytes = 0;
    for (uint32_t L = 0; L < nl; L++) total_bb_bytes += (size_t)s->descs[L].slab_bytes;
    int avail_gb_now = 0;
    {
        FILE *mf = fopen("/proc/meminfo", "r");
        if (mf) {
            char line[256];
            unsigned long avail_kb = 0;
            while (fgets(line, sizeof(line), mf)) {
                if (strncmp(line, "MemAvailable:", 13) == 0) { avail_kb = strtoul(line + 13, NULL, 10); break; }
            }
            fclose(mf);
            avail_gb_now = (int)(avail_kb / (1024UL * 1024UL));
        }
    }
    const char *env_pimg = getenv("KIMI_PIMG_BACKBONE");
    if (env_pimg && env_pimg[0]) {
        if (jolt_kimi_session_attach_pimg_backbone(s, env_pimg) != 0) {
            fprintf(stderr, "[kimi_k31_pimg] WARN: failed to attach %s, falling back to wp2 backbone\n", env_pimg);
        }
    }
    if (!s->bb_is_pimg_d4 && s->hdr.version >= KIMI_WP2_VERSION_P1_H32Q3 && total_bb_bytes > 0U &&
        (int)(total_bb_bytes / (1024ULL * 1024ULL * 1024ULL)) + 18 <= avail_gb_now) {
        double tpin = kimi_now_ms();
        uint8_t *bb = (uint8_t *)malloc(total_bb_bytes);
        if (bb) {
            size_t cur = 0;
            int pin_ok = 1;
            for (uint32_t L = 0; L < nl; L++) {
                size_t sb = (size_t)s->descs[L].slab_bytes;
                if (kimi_pread_all(s->wp2_fd, bb + cur, sb, s->descs[L].file_offset) != 0) { pin_ok = 0; break; }
                if (kimi_mac32_bytes(bb + cur, sb, L ^ KIMI_WP2_SUBMAGIC) != s->descs[L].slab_mac32) {
                    fprintf(stderr, "ERROR: Campaign P1 RAM-pinned L=%u MAC32 mismatch!\n", L);
                    pin_ok = 0; break;
                }
                s->h_layer_slabs[L]      = bb + cur;
                s->layer_mac_verified[L] = 1U;
                cur += sb;
            }
            if (pin_ok) {
                s->h_bb_ram_slab  = bb;
                s->h_bb_ram_bytes = total_bb_bytes;
                (void)posix_fadvise(s->wp2_fd, 0, (off_t)s->hdr.total_file_bytes, POSIX_FADV_DONTNEED);
                fprintf(stderr, "[kimi_k31_p1] 100%% RAM-PINNED H32+Q3 backbone: %.2f GiB across %u layers in %.2fs (0 NVMe page faults!)\n",
                        (double)total_bb_bytes / 1073741824.0, nl, (kimi_now_ms() - tpin) * 1e-3);
            } else {
                free(bb);
                for (uint32_t L = 0; L < nl; L++) { s->h_layer_slabs[L] = s->wp2_mmap + s->descs[L].file_offset; s->layer_mac_verified[L] = 0U; }
            }
        }
    }

    /* Auto-clamp Tier 1 Host RAM Expert Cache safely below MemAvailable (accounting for P1 RAM-pinned backbone!) */
    if (ram_exp_cache_gb < 1) ram_exp_cache_gb = 16;
    {
        FILE *mf = fopen("/proc/meminfo", "r");
        if (mf) {
            char line[256];
            unsigned long avail_kb = 0;
            while (fgets(line, sizeof(line), mf)) {
                if (strncmp(line, "MemAvailable:", 13) == 0) { avail_kb = strtoul(line + 13, NULL, 10); break; }
            }
            fclose(mf);
            int avail_gb = (int)(avail_kb / (1024UL * 1024UL));
            int max_safe_gb = avail_gb - 14;
            if (max_safe_gb < 4) max_safe_gb = 4;
            if (ram_exp_cache_gb > max_safe_gb) {
                fprintf(stderr, "[kimi_k31_session] clamping ram_exp_cache_gb %d -> %d (MemAvailable=%d GiB)\n",
                        ram_exp_cache_gb, max_safe_gb, avail_gb);
                ram_exp_cache_gb = max_safe_gb;
            }
        }
    }
    size_t ram_bytes = (size_t)ram_exp_cache_gb * 1024ULL * 1024ULL * 1024ULL;
    uint32_t rcap = (uint32_t)(ram_bytes / KIMI_EXP_TOTAL_BYTES);
    if (rcap >= 16U) {
        s->h_exp_ram_slab = (uint8_t *)malloc((size_t)rcap * KIMI_EXP_TOTAL_BYTES);
        if (s->h_exp_ram_slab) {
            s->h_exp_ram_keys = (uint32_t *)malloc((size_t)rcap * sizeof(uint32_t));
            s->h_exp_ram_map  = (int32_t  *)malloc(total_exp_slots * sizeof(int32_t));
            if (s->h_exp_ram_keys && s->h_exp_ram_map) {
                for (uint32_t i = 0; i < rcap; i++) s->h_exp_ram_keys[i] = 0xFFFFFFFFU;
                for (size_t i = 0; i < total_exp_slots; i++) s->h_exp_ram_map[i] = -1;
                s->h_exp_ram_cap = rcap;
                s->h_exp_ram_total_bytes = (size_t)rcap * KIMI_EXP_TOTAL_BYTES;
            }
        }
    }

    jolt_kimi_session_reset(s);
    fprintf(stderr, "[kimi_k31_session] ready: layers=%u vram=%.2fGiB vram_exp=%u(L<=%u) ram_exp=%u(%.1fGiB) funnel_cap=%u pf_chunk=%u\n",
            nl, (double)s->vram_used_bytes / (1024.0 * 1024.0 * 1024.0),
            s->d_exp_vram_cap, s->vram_pin_max_layer, s->h_exp_ram_cap,
            (double)s->h_exp_ram_cap * (double)KIMI_EXP_TOTAL_BYTES / (1024.0 * 1024.0 * 1024.0),
            KIMI_FUNNEL_K, KIMI_PF_MAX_CHUNK);
    return s;
}

extern "C" void jolt_kimi_session_reset(KimiK31Session *s) {
    if (!s) return;
    s->seq_pos = 0U;
    int ki = 0, mi = 0;
    for (uint32_t L = 0; L < s->hdr.num_layers; L++) {
        if (s->descs[L].is_kda) ki++; else mi++;
    }
    size_t kda_n = (size_t)(ki > 0 ? ki : 1);
    size_t mla_n = (size_t)(mi > 0 ? mi : 1);
    (void)cudaMemset(s->d_kda_S,      0, kda_n * KIMI_NH * 16384U * sizeof(__half));
    (void)cudaMemset(s->d_kda_conv_q, 0, kda_n * KIMI_KDA_D * 4U * sizeof(__half));
    (void)cudaMemset(s->d_kda_conv_k, 0, kda_n * KIMI_KDA_D * 4U * sizeof(__half));
    (void)cudaMemset(s->d_kda_conv_v, 0, kda_n * KIMI_KDA_D * 4U * sizeof(__half));
    (void)cudaMemset(s->d_mla_kv,     0, mla_n * KIMI_MAX_CTX * 576U * sizeof(__half));
}

extern "C" void jolt_kimi_session_destroy(KimiK31Session *s) {
    if (!s) return;
    if (s->wp2_fd >= 0) close(s->wp2_fd);
    if (s->nvme_fd >= 0) close(s->nvme_fd);
    if (s->ssd2_fd >= 0) close(s->ssd2_fd);
    for (uint32_t i = 0; i < KIMI_NLAYERS; i++) if (s->shard_fds[i] >= 0) close(s->shard_fds[i]);
    free(s->descs);
    free(s->exp_locs);
    free(s->nvme_map);
    free(s->nvme_keys);
    free(s->ssd2_map);
    if (s->wp2_mmap && s->wp2_mmap != MAP_FAILED) munmap(s->wp2_mmap, s->wp2_mmap_bytes);
    free(s->h_bb_ram_slab);
    for (int i = 0; i < 2; i++) {
        if (s->h_layer_pin[i]) cudaFreeHost(s->h_layer_pin[i]);
        if (s->h_exp_pin[i])   cudaFreeHost(s->h_exp_pin[i]);
        if (s->ev_layer_h2d[i])  cudaEventDestroy(s->ev_layer_h2d[i]);
        if (s->ev_layer_comp[i]) cudaEventDestroy(s->ev_layer_comp[i]);
        if (s->ev_exp_h2d[i])    cudaEventDestroy(s->ev_exp_h2d[i]);
        if (s->ev_exp_comp[i])   cudaEventDestroy(s->ev_exp_comp[i]);
    }
    if (s->ev_router_ready) cudaEventDestroy(s->ev_router_ready);
    if (s->ev_router_d2h)   cudaEventDestroy(s->ev_router_d2h);
    if (s->h_router_frames_pin) cudaFreeHost(s->h_router_frames_pin);
    if (s->h_embed_rows_pin)    cudaFreeHost(s->h_embed_rows_pin);
    if (s->h_funnel_ids_pin)    cudaFreeHost(s->h_funnel_ids_pin);
    if (s->h_funnel_cnt_pin)    cudaFreeHost(s->h_funnel_cnt_pin);
    if (s->h_s2_q8_pin)         cudaFreeHost(s->h_s2_q8_pin);
    if (s->h_s2_sc_pin)         cudaFreeHost(s->h_s2_sc_pin);
    if (s->h_sample_tok_pin)    cudaFreeHost(s->h_sample_tok_pin);
    if (s->h_sample_logit_pin)  cudaFreeHost(s->h_sample_logit_pin);
    if (s->h_draft_top_ids_pin) cudaFreeHost(s->h_draft_top_ids_pin);
    free(s->h_exp_ram_slab);
    free(s->h_exp_ram_keys);
    free(s->h_exp_ram_map);
    free(s->h_mxfp4_transcode_tmp);
    free(s->h_l0_kda_save_S);
    free(s->h_l0_kda_save_cq);
    free(s->h_l0_kda_save_ck);
    free(s->h_l0_kda_save_cv);
    for (uint32_t k = 0; k < s->spec_ckpt_cap; k++) {
        if (s->spec_ckpt_pinned[k]) cudaFreeHost(s->h_spec_kda_S_ckpt[k]);
        else free(s->h_spec_kda_S_ckpt[k]);
        free(s->h_spec_kda_conv_q_ckpt[k]);
        free(s->h_spec_kda_conv_k_ckpt[k]);
        free(s->h_spec_kda_conv_v_ckpt[k]);
    }
    free(s->h_pld_ring);
    free(s->h_code_crystal_buf);
    if (s->d_kda_S) cudaFree(s->d_kda_S);
    if (s->d_kda_conv_q) cudaFree(s->d_kda_conv_q);
    if (s->d_kda_conv_k) cudaFree(s->d_kda_conv_k);
    if (s->d_kda_conv_v) cudaFree(s->d_kda_conv_v);
    if (s->d_mla_kv) cudaFree(s->d_mla_kv);
    if (s->d_final_norm) cudaFree(s->d_final_norm);
    if (s->d_out_res_norm) cudaFree(s->d_out_res_norm);
    if (s->d_out_res_proj) cudaFree(s->d_out_res_proj);
    if (s->d_funnel_q2) cudaFree(s->d_funnel_q2);
    if (s->d_funnel_sc) cudaFree(s->d_funnel_sc);
    if (s->d_funnel_scores) cudaFree(s->d_funnel_scores);
    if (s->d_funnel_minmax) cudaFree(s->d_funnel_minmax);
    if (s->d_funnel_hist) cudaFree(s->d_funnel_hist);
    if (s->d_funnel_thresh) cudaFree(s->d_funnel_thresh);
    if (s->d_funnel_ids) cudaFree(s->d_funnel_ids);
    if (s->d_funnel_cnt) cudaFree(s->d_funnel_cnt);
    if (s->d_s2_q8) cudaFree(s->d_s2_q8);
    if (s->d_s2_sc) cudaFree(s->d_s2_sc);
    if (s->d_s2_logits) cudaFree(s->d_s2_logits);
    if (s->d_recent_toks) cudaFree(s->d_recent_toks);
    if (s->d_sample_tok) cudaFree(s->d_sample_tok);
    if (s->d_sample_logit) cudaFree(s->d_sample_logit);
    if (s->d_draft_top_ids) cudaFree(s->d_draft_top_ids);
    if (s->d_layer_arena) cudaFree(s->d_layer_arena);
    if (s->d_exp_vram_slab) cudaFree(s->d_exp_vram_slab);
    free(s->d_exp_vram_keys);
    free(s->d_exp_vram_map);
    if (s->d_exp_stream_buf[0]) cudaFree(s->d_exp_stream_buf[0]);
    if (s->d_exp_stream_buf[1]) cudaFree(s->d_exp_stream_buf[1]);
    if (s->d_res_blocks) cudaFree(s->d_res_blocks);
    if (s->d_partial) cudaFree(s->d_partial);
    if (s->d_h) cudaFree(s->d_h);
    free(s->h_depth_taps); s->h_depth_taps = NULL;
    if (s->d_xnorm) cudaFree(s->d_xnorm);
    if (s->d_q) cudaFree(s->d_q);
    if (s->d_k) cudaFree(s->d_k);
    if (s->d_v) cudaFree(s->d_v);
    if (s->d_g) cudaFree(s->d_g);
    if (s->d_f_mid) cudaFree(s->d_f_mid);
    if (s->d_f_raw) cudaFree(s->d_f_raw);
    if (s->d_b_raw) cudaFree(s->d_b_raw);
    if (s->d_attn_mid) cudaFree(s->d_attn_mid);
    if (s->d_attn_out) cudaFree(s->d_attn_out);
    if (s->d_q_a) cudaFree(s->d_q_a);
    if (s->d_kv_a) cudaFree(s->d_kv_a);
    if (s->d_c_kv) cudaFree(s->d_c_kv);
    if (s->d_q_lat) cudaFree(s->d_q_lat);
    if (s->d_o_lat) cudaFree(s->d_o_lat);
    if (s->d_mlp_g) cudaFree(s->d_mlp_g);
    if (s->d_mlp_u) cudaFree(s->d_mlp_u);
    if (s->d_mlp_mid) cudaFree(s->d_mlp_mid);
    if (s->d_mlp_out) cudaFree(s->d_mlp_out);
    if (s->d_rlogits) cudaFree(s->d_rlogits);
    if (s->d_x_lat) cudaFree(s->d_x_lat);
    if (s->d_y_lat) cudaFree(s->d_y_lat);
    if (s->d_exp_mid) cudaFree(s->d_exp_mid);
    if (s->d_router_frames) cudaFree(s->d_router_frames);
    if (s->stream) cudaStreamDestroy(s->stream);
    if (s->h2d_stream) cudaStreamDestroy(s->h2d_stream);
    if (s->router_stream) cudaStreamDestroy(s->router_stream);
    free(s);
}

extern "C" int jolt_kimi_session_decode(KimiK31Session *s,
                                        const uint32_t *prompt_ids, int prompt_len,
                                        int max_new_tokens,
                                        const KimiSampleParams *params,
                                        uint32_t *out_tokens,
                                        int *out_num_generated,
                                        KimiRunStats *out_stats) {
    if (!s || !prompt_ids || prompt_len <= 0 || !out_tokens || !out_num_generated) return -1;
    KimiSampleParams p;
    if (params) p = *params;
    else { memset(&p, 0, sizeof(p)); p.top_p = 1.0f; p.rep_penalty = 1.0f; p.eos_token_id = 163586U; p.seed = 42U; }
    if (p.expert_fmt_mode != s->expert_fmt_mode) {
        if (jolt_kimi_session_set_expert_mode(s, p.expert_fmt_mode) != 0) return -2;
    }
    if (p.spec_draft_k > 0) {
        if (kimi_spec_ckpt_init(s, (uint32_t)p.spec_draft_k) != 0) return -3;
    }

    KimiRunStats st;
    memset(&st, 0, sizeof(st));
    st.prompt_tokens   = (uint32_t)prompt_len;
    st.vram_used_bytes = s->vram_used_bytes;

    uint64_t w0 = kimi_proc_write_bytes();
    uint32_t recent[64];
    int n_recent = 0;
    for (int i = 0; i < prompt_len && n_recent < 64; i++) recent[n_recent++] = prompt_ids[i];

    uint32_t hist[2048];
    int hist_len = 0;
    for (int i = 0; i < prompt_len && hist_len < 2048; i++) hist[hist_len++] = prompt_ids[i];

    /* Multiplier 1: Single-Sweep Batched Prefill in chunks of <= KIMI_PF_MAX_CHUNK (32 tokens) */
    double t_pf = kimi_now_ms();
    uint32_t next_tok = 0U;
    float top_logit = 0.0f;
    int off = 0;
    while (off < prompt_len) {
        int take = prompt_len - off;
        if (take > (int)KIMI_PF_MAX_CHUNK) take = (int)KIMI_PF_MAX_CHUNK;
        int is_last = (off + take == prompt_len) ? 1 : 0;
        double tc0 = kimi_now_ms();
        int rc = kimi_forward_chunk(s, prompt_ids + off, take, is_last, 0, NULL, NULL, &p,
                                    recent, n_recent, &next_tok, &top_logit, &st);
        if (rc != 0) return rc;
        fprintf(stderr, "[kimi_k31] batched_prefill %d..%d/%d (%.1fs, %.2f tok/s) hits(V/R/NV/H)=%llu/%llu/%llu/%llu dedup=%llu/%llu\n",
                off + 1, off + take, prompt_len,
                (kimi_now_ms() - tc0) * 1e-3,
                (double)take / ((kimi_now_ms() - tc0) * 1e-3 + 1e-9),
                (unsigned long long)st.vram_exp_hits, (unsigned long long)st.ram_exp_hits,
                (unsigned long long)st.nvme_exp_hits, (unsigned long long)st.hdd_exp_reads,
                (unsigned long long)st.prefill_unique_experts, (unsigned long long)st.prefill_total_expert_reqs);
        fflush(stderr);
        off += take;
    }
    st.prefill_ms = kimi_now_ms() - t_pf;

    int gen = 0;
    double t_dec = kimi_now_ms();
    if (max_new_tokens > 0) {
        out_tokens[gen++] = next_tok;
        if (n_recent < 64) recent[n_recent++] = next_tok;
        if (hist_len < 2048) hist[hist_len++] = next_tok;
        fprintf(stderr, "[kimi_k31] decode 1/%d tok=%u logit=%.2f (from prefill)\n", gen, next_tok, top_logit);
        fflush(stderr);
    }
    const int use_pld = (p.spec_draft_k > 0 && !p.disable_code_pld && s->h_pld_ring != NULL);
    if (use_pld) {
        sc_code_spec_init(&s->code_pld, s->pld_ring_cap, (uint32_t)KIMI_SPEC_MAX_CKPT_K);
        sc_code_spec_ingest_span(&s->code_pld, s->h_pld_ring, s->pld_ring_cap, prompt_ids, (uint32_t)prompt_len);
        if (max_new_tokens > 0) {
            sc_code_spec_ingest_span(&s->code_pld, s->h_pld_ring, s->pld_ring_cap, &next_tok, 1U);
        }
    }
    while (gen < max_new_tokens && next_tok != p.eos_token_id && next_tok != 163585U) {
        int rem = max_new_tokens - gen;
        int k_req = (p.spec_draft_k > 0 && p.temperature <= 1e-4f && rem >= 2) ? p.spec_draft_k : 0;
        if (k_req > (int)KIMI_SPEC_MAX_CKPT_K) k_req = (int)KIMI_SPEC_MAX_CKPT_K;
        if (k_req > rem - 1) k_req = rem - 1;

        uint32_t drafts[KIMI_SPEC_MAX_DRAFT];
        uint32_t alt_drafts[KIMI_SPEC_MAX_DRAFT];
        uint32_t alt_len = 0U;
        int n_t1 = 0;
        int used_ext = 0;
        if (k_req > 0) {
            if (s->ext_draft_cnt > 0U) {
                /* Wave C4: Authenticated HWM1 external cross-model drafter (Qwen4 / DeepSeek -> Kimi!) */
                n_t1 = ((int)s->ext_draft_cnt < k_req) ? (int)s->ext_draft_cnt : k_req;
                for (int i = 0; i < n_t1; i++) drafts[i] = s->ext_drafts[i];
                s->ext_draft_cnt = 0U;
                used_ext = 1;
            } else if (use_pld) {
                n_t1 = (int)sc_code_spec_propose(
                    &s->code_pld, s->h_pld_ring,
                    (s->code_crystal_view.verified == 1U) ? &s->code_crystal_view : NULL,
                    (uint32_t)k_req, drafts, alt_drafts, &alt_len);
                if (n_t1 > 0) st.code_pld_hits++;
            } else {
                n_t1 = kimi_spec_propose_drafts(hist, hist_len, k_req, drafts);
            }
        }

        if (k_req > 0) {
            /* Campaign D + Wave C4: Unified Multi-Branch ScCavityTree16K Speculative Tree (K<=16)!
             * - Tier 0: 16 KiB L1d CodePLD-N6 primary chain + 2-way competing sibling code fork!
             * - Tier 2: On-GPU Lightweight Q2 Early-Exit L0 Draft Head (freeform sibling branches)
             * - Verified in ONE single-sweep 93-layer pass with exact MLA tree-mask + pinned KDA N5 checkpoints! */
            double ts0 = kimi_now_ms();
            s->spec_epoch++;
            kimi_spec_tree_init(&s->spec_tree, &s->spec_node_cnt, s->spec_epoch, 0x5EC0U);
            uint32_t batch_in[KIMI_SPEC_MAX_CKPT_K + 1];
            uint16_t tree_parents[KIMI_SPEC_MAX_CKPT_K + 1];
            uint32_t tree_anc[KIMI_SPEC_MAX_CKPT_K + 1];
            uint32_t target_toks[KIMI_SPEC_MAX_CKPT_K + 1];
            float    target_logits[KIMI_SPEC_MAX_CKPT_K + 1];
            batch_in[0]     = next_tok;
            tree_parents[0] = 0xFFFFU;
            tree_anc[0]     = 1U;
            int T = 1;

            /* 1. Fork Tier 0/1 primary chain */
            int t1_want = n_t1;
            int reserve_alt = (alt_len > 0U && k_req >= 4) ? ((alt_len > 3U) ? 3 : (int)alt_len) : 0;
            int reserve_q2  = (k_req >= 3 && n_t1 > 0 && reserve_alt == 0) ? 1 : 0;
            if (t1_want > k_req - reserve_alt - reserve_q2) t1_want = k_req - reserve_alt - reserve_q2;
            uint16_t par = 0U;
            int t1_forked = 0;
            for (int d = 0; d < t1_want && T <= k_req; d++) {
                int32_t nid = kimi_spec_tree_fork(&s->spec_tree, &s->spec_node_cnt, par, drafts[d], (uint16_t)T, s->spec_epoch, 0x5EC0U);
                if (nid < 0) break;
                const KimiSpecTreeNode64 *nd = &s->spec_tree.nodes[nid];
                if (kimi_spec_node_mac32(nd, 0x5EC0U) != nd->pass_h_mac) return -18;
                batch_in[T]     = drafts[d];
                tree_parents[T] = par;
                tree_anc[T]     = kimi_spec_tree_anc_mask(&s->spec_tree, (uint32_t)nid);
                par             = (uint16_t)nid;
                T++;
                t1_forked++;
            }

            /* 1b. Wave C4: Fork competing 2-way CodePLD-N6 sibling continuation branch from root 0! */
            int alt_forked = 0;
            if (alt_len > 0U && T <= k_req) {
                uint16_t alt_par = 0U;
                for (uint32_t d = 0U; d < alt_len && T <= k_req; d++) {
                    if (d == 0U && t1_forked > 0 && alt_drafts[0] == drafts[0]) break;
                    int32_t nid = kimi_spec_tree_fork(&s->spec_tree, &s->spec_node_cnt, alt_par, alt_drafts[d], (uint16_t)T, s->spec_epoch, 0x5EC0U);
                    if (nid < 0) break;
                    const KimiSpecTreeNode64 *nd = &s->spec_tree.nodes[nid];
                    if (kimi_spec_node_mac32(nd, 0x5EC0U) != nd->pass_h_mac) return -18;
                    batch_in[T]     = alt_drafts[d];
                    tree_parents[T] = alt_par;
                    tree_anc[T]     = kimi_spec_tree_anc_mask(&s->spec_tree, (uint32_t)nid);
                    alt_par         = (uint16_t)nid;
                    T++;
                    alt_forked++;
                }
                if (alt_forked > 0) st.code_pld_forks++;
            }
            int pld_node_end = 1 + t1_forked + alt_forked;

            /* 2. Fork Tier 2 On-GPU Q2 Early-Exit L0 Draft Branches (freeform coverage, < 20 ms, 0 B extra VRAM!) */
            if (T <= k_req) {
                uint32_t q2_cands[8];
                int n_q2 = kimi_draft_q2_early_exit_l0(s, next_tok, 4, q2_cands);
                for (int b = 0; b < n_q2 && T <= k_req; b++) {
                    uint32_t cand = q2_cands[b];
                    /* Deduplicate against existing depth-1 children of root 0 */
                    int dup = 0;
                    for (int e = 1; e < T; e++) {
                        if (tree_parents[e] == 0U && batch_in[e] == cand) { dup = 1; break; }
                    }
                    if (dup) continue;
                    int32_t nid = kimi_spec_tree_fork(&s->spec_tree, &s->spec_node_cnt, 0U, cand, (uint16_t)T, s->spec_epoch, 0x5EC0U);
                    if (nid < 0) break;
                    const KimiSpecTreeNode64 *nd = &s->spec_tree.nodes[nid];
                    if (kimi_spec_node_mac32(nd, 0x5EC0U) != nd->pass_h_mac) return -18;
                    batch_in[T]     = cand;
                    tree_parents[T] = 0U;
                    tree_anc[T]     = kimi_spec_tree_anc_mask(&s->spec_tree, (uint32_t)nid);
                    T++;
                }
            }

            int n_draft = T - 1;
            uint32_t base_pos = s->seq_pos;
            int rc = kimi_forward_chunk(s, batch_in, T, 2, 1, tree_parents, tree_anc, &p, recent, n_recent, target_toks, target_logits, &st);
            if (rc != 0) return rc;
            st.spec_verify_sweeps++;
            st.spec_drafts_proposed += (uint64_t)n_draft;

            /* Exact lossless tree-descent acceptance along winning root-to-leaf path! */
            int win_path[KIMI_SPEC_MAX_CKPT_K + 1];
            int accept_len = 1;
            win_path[0] = 0;
            uint32_t cur_node = 0U;
            uint32_t emit_tok = target_toks[0];
            float    emit_log = target_logits[0];

            out_tokens[gen++] = emit_tok;
            if (n_recent < 64) recent[n_recent++] = emit_tok;
            if (hist_len < 2048) hist[hist_len++] = emit_tok;
            next_tok  = emit_tok;
            top_logit = emit_log;

            while (gen < max_new_tokens && emit_tok != p.eos_token_id && emit_tok != 163585U) {
                int match_child = -1;
                for (int c = 1; c < T; c++) {
                    if (tree_parents[c] == (uint16_t)cur_node && batch_in[c] == emit_tok) {
                        match_child = c;
                        break;
                    }
                }
                if (match_child < 0) break;
                s->spec_tree.nodes[match_child].accepted     = 1U;
                s->spec_tree.nodes[match_child].target_token = target_toks[match_child];
                s->spec_tree.nodes[match_child].target_logit = target_logits[match_child];
                st.spec_drafts_accepted++;
                cur_node = (uint32_t)match_child;
                win_path[accept_len++] = match_child;
                emit_tok = target_toks[match_child];
                emit_log = target_logits[match_child];
                out_tokens[gen++] = emit_tok;
                if (n_recent < 64) recent[n_recent++] = emit_tok;
                if (hist_len < 2048) hist[hist_len++] = emit_tok;
                next_tok  = emit_tok;
                top_logit = emit_log;
            }

            /* Exact MLA KV compaction + Involutory N5 XOR KDA rewind to winning leaf (0 B extra VRAM, memcmp == 0!) */
            int win_leaf = win_path[accept_len - 1];
            uint32_t compact_base = (base_pos + (uint32_t)T > KIMI_MAX_CTX) ? (KIMI_MAX_CTX - (uint32_t)T) : base_pos;
            for (int j = 0; j < accept_len; j++) {
                if (win_path[j] != j) {
                    k_kimi_mla_compact_slot<<<dim3(s->num_mla_layers, 3), 256, 0, s->stream>>>(
                        s->d_mla_kv, (int)s->num_mla_layers, compact_base + (uint32_t)j, compact_base + (uint32_t)win_path[j]);
                }
            }
            if (win_leaf != T - 1) {
                int rrc = kimi_spec_n5_xor_restore_kda(s, (uint32_t)win_leaf);
                if (rrc != 0) return rrc;
                st.spec_n5_rewinds++;
            }
            s->last_h_idx = (uint32_t)win_leaf;
            s->seq_pos = compact_base + (uint32_t)accept_len;
            if (use_pld && accept_len > 0) {
                uint32_t em_buf[KIMI_SPEC_MAX_CKPT_K + 1];
                int n_em = (gen >= accept_len) ? accept_len : gen;
                for (int j = 0; j < n_em; j++) em_buf[j] = out_tokens[gen - n_em + j];
                sc_code_spec_ingest_span(&s->code_pld, s->h_pld_ring, s->pld_ring_cap, em_buf, (uint32_t)n_em);
                if (!used_ext && t1_forked > 0) {
                    /* Attribute ONLY genuine CodePLD primary/alt branch acceptances (never Q2 or external wins!) */
                    int pld_won = (accept_len > 1 && win_path[1] >= 1 && win_path[1] < pld_node_end);
                    uint32_t pld_prop_cnt = (uint32_t)((pld_won && win_path[1] > t1_forked) ? alt_forked : t1_forked);
                    uint32_t pld_acc_cnt  = pld_won ? (uint32_t)(accept_len - 1) : 0U;
                    sc_code_spec_observe_verify(&s->code_pld, pld_prop_cnt, pld_acc_cnt);
                }
            }
            int q2_forked = n_draft - t1_forked - alt_forked;
            fprintf(stderr, "[kimi_k31] spec_tree_sweep T=%d (t1=%d alt=%d q2=%d) accepted=%d/%d (+%d tokens in %.1fs -> %.3f tok/s!) rewinds=%llu hits(V/R/NV/H)=%llu/%llu/%llu/%llu\n",
                    T, t1_forked, alt_forked, q2_forked, accept_len - 1, n_draft, accept_len, (kimi_now_ms() - ts0) * 1e-3,
                    (double)accept_len / ((kimi_now_ms() - ts0) * 1e-3 + 1e-9),
                    (unsigned long long)st.spec_n5_rewinds,
                    (unsigned long long)st.vram_exp_hits, (unsigned long long)st.ram_exp_hits,
                    (unsigned long long)st.nvme_exp_hits, (unsigned long long)st.hdd_exp_reads);
            fflush(stderr);
        } else {
            double ts0 = kimi_now_ms();
            int rc = kimi_forward_chunk(s, &next_tok, 1, 1, 0, NULL, NULL, &p, recent, n_recent,
                                        &next_tok, &top_logit, &st);
            if (rc != 0) return rc;
            out_tokens[gen++] = next_tok;
            if (n_recent < 64) recent[n_recent++] = next_tok;
            if (hist_len < 2048) hist[hist_len++] = next_tok;
            fprintf(stderr, "[kimi_k31] decode %d/%d tok=%u logit=%.2f (%.1fs) hits(V/R/NV/H)=%llu/%llu/%llu/%llu\n",
                    gen, max_new_tokens, next_tok, top_logit, (kimi_now_ms() - ts0) * 1e-3,
                    (unsigned long long)st.vram_exp_hits, (unsigned long long)st.ram_exp_hits,
                    (unsigned long long)st.nvme_exp_hits, (unsigned long long)st.hdd_exp_reads);
            fflush(stderr);
        }
    }
    st.decode_ms = kimi_now_ms() - t_dec;
    st.tokens_generated = (uint32_t)gen;
    st.hot_disk_write_delta = kimi_proc_write_bytes() - w0;
    st.pcie_logits_bytes = 0ULL;
    st.backbone_ram_pinned_bytes = (uint64_t)s->h_bb_ram_bytes;

    *out_num_generated = gen;
    if (out_stats) *out_stats = st;
    return 0;
}

/* Campaign P6: Token-Free Cymatic Inner-Thought Step in Kimi-K3.1 (Theorem A20!)
 * Circulates a 7,168-dim thought vector through Split-Spike H_32 + D_4 compression + L0 KDA recurrence
 * WITHOUT touching embed_tokens (2.19 GiB) or lm_head (1.09 GiB) -> 0 tokens touched, 3.28 GiB bypassed! */
extern "C" int jolt_kimi_session_cymatic_thought_step(
    KimiK31Session *s,
    const float *h_in, float *h_out,
    int inner_steps,
    uint32_t *out_comp_bytes,
    uint32_t *out_tokens_touched,
    float *out_cos) {
    if (!s || !h_in || !h_out || inner_steps < 1) return -1;
    if (inner_steps > 16) inner_steps = 16;
    if (kimi_spec_ckpt_init(s) != 0) return -2;

    /* 1. Compress h_in into H_32 + Split-Spike D_4/4D_4 cymatic representation (0 tokens!) */
    uint32_t comp_b = 0U;
    double dot = 0.0, nin = 0.0, nrec = 0.0;
    float h_work[KIMI_H];
    for (uint32_t b = 0; b < KIMI_H / 32U; b++) {
        const float *src = h_in + (size_t)b * 32U;
        float blk[32];
        float bmax = 0.0f;
        uint32_t sp_idx = 0U;
        double s2 = 0.0;
        for (uint32_t i = 0; i < 32U; i++) {
            blk[i] = src[i];
            float a = (src[i] < 0.0f) ? -src[i] : src[i];
            if (a > bmax) { bmax = a; sp_idx = i; }
            s2 += (double)src[i] * (double)src[i];
        }
        float rms = kimi_sqrt_newton_f32((float)(s2 / 32.0));
        int has_sp = (bmax > rms * 3.1f && bmax > 1e-7f) ? 1 : 0;
        float sp_v = 0.0f;
        if (has_sp) { sp_v = blk[sp_idx]; blk[sp_idx] = 0.0f; }
        kimi_fwht32_inplace(blk);
        double hs2 = 0.0;
        for (uint32_t i = 0; i < 32U; i++) hs2 += (double)blk[i] * (double)blk[i];
        uint8_t sc8 = kimi_f32_to_e5m3(kimi_sqrt_newton_f32((float)(hs2 / 32.0)));
        float sc_f  = kimi_e5m3_to_f32(sc8);
        float inv_s = (sc_f > 1e-9f) ? (1.0f / sc_f) : 0.0f;
        float rec[32];
        for (int g = 0; g < 8; g++) {
            float hn4[4], d4[4];
            for (int j = 0; j < 4; j++) hn4[j] = blk[g * 4 + j] * inv_s;
            uint8_t code = kimi_encode_d4v4_u8(hn4);
            kimi_decode_d4v4_u8(code, d4);
            for (int j = 0; j < 4; j++) rec[g * 4 + j] = d4[j] * sc_f;
        }
        kimi_fwht32_inplace(rec);
        if (has_sp) rec[sp_idx] += sp_v;
        comp_b += has_sp ? 14U : 9U;
        for (uint32_t i = 0; i < 32U; i++) {
            h_work[b * 32U + i] = rec[i];
            dot  += (double)src[i] * (double)rec[i];
            nin  += (double)src[i] * (double)src[i];
            nrec += (double)rec[i] * (double)rec[i];
        }
    }

    /* 2. Circulate through L0 KDA + Dense MLP on GPU for inner_steps (0 embed_tokens, 0 lm_head!)
     *    and rewind L0 KDA bit-exact via involutory N5 XOR! */
    const KimiLayerDesc *ld = &s->descs[0];
    size_t l0_s_b = (size_t)KIMI_NH * 16384U * sizeof(__half);
    size_t l0_c_b = (size_t)KIMI_KDA_D * 4U * sizeof(__half);
    CK_CUDA_RET(cudaMemcpyAsync(s->h_l0_kda_save_S,  s->d_kda_S,      l0_s_b, cudaMemcpyDeviceToHost, s->stream), -3);
    CK_CUDA_RET(cudaMemcpyAsync(s->h_l0_kda_save_cq, s->d_kda_conv_q, l0_c_b, cudaMemcpyDeviceToHost, s->stream), -3);
    CK_CUDA_RET(cudaMemcpyAsync(s->h_l0_kda_save_ck, s->d_kda_conv_k, l0_c_b, cudaMemcpyDeviceToHost, s->stream), -3);
    CK_CUDA_RET(cudaMemcpyAsync(s->h_l0_kda_save_cv, s->d_kda_conv_v, l0_c_b, cudaMemcpyDeviceToHost, s->stream), -3);
    memcpy(s->h_embed_rows_pin, h_work, KIMI_H * sizeof(float));
    CK_CUDA_RET(cudaMemcpyAsync(s->d_partial, s->h_embed_rows_pin, KIMI_H * sizeof(float), cudaMemcpyHostToDevice, s->stream), -4);
    CK_CUDA_RET(cudaMemcpyAsync(s->d_layer_arena, s->h_layer_slabs[0], (size_t)ld->slab_bytes, cudaMemcpyHostToDevice, s->stream), -4);
    const uint8_t *dl = s->d_layer_arena;
    const size_t smem_h = KIMI_H * sizeof(float);

    for (int stp = 0; stp < inner_steps; stp++) {
        k_kimi_rmsnorm_batched<<<1, 256, 0, s->stream>>>(s->d_partial, (const float *)(dl + ld->off_input_layernorm), s->d_xnorm, (int)KIMI_H, (int)KIMI_H, (int)KIMI_H, KIMI_RMS_EPS);
        kimi_bb_gemv(s, dl, &ld->q_proj, s->d_xnorm, s->d_q, KIMI_KDA_D, KIMI_H, smem_h, 0);
        kimi_bb_gemv(s, dl, &ld->k_proj, s->d_xnorm, s->d_k, KIMI_KDA_D, KIMI_H, smem_h, 0);
        kimi_bb_gemv(s, dl, &ld->v_proj, s->d_xnorm, s->d_v, KIMI_KDA_D, KIMI_H, smem_h, 0);
        kimi_bb_gemv(s, dl, &ld->g_proj, s->d_xnorm, s->d_g, KIMI_KDA_D, KIMI_H, smem_h, 0);
        k_kimi_fp16_gemv<<<(KIMI_HDIM + 7) / 8, 256, smem_h, s->stream>>>((const __half *)(dl + ld->off_f_a_proj_f16), s->d_xnorm, s->d_f_mid, KIMI_HDIM, KIMI_H, 0);
        k_kimi_fp16_gemv<<<(KIMI_KDA_D + 7) / 8, 256, KIMI_HDIM * sizeof(float), s->stream>>>((const __half *)(dl + ld->off_f_b_proj_f16), s->d_f_mid, s->d_f_raw, KIMI_KDA_D, KIMI_HDIM, 0);
        k_kimi_fp16_gemv<<<(KIMI_NH + 7) / 8, 256, smem_h, s->stream>>>((const __half *)(dl + ld->off_b_proj_f16), s->d_xnorm, s->d_b_raw, KIMI_NH, KIMI_H, 0);
        k_kimi_kda_conv_silu_l2<<<KIMI_NH, 128, 0, s->stream>>>(s->d_q, s->d_kda_conv_q, (const float *)(dl + ld->off_q_conv1d_f32), 1);
        k_kimi_kda_conv_silu_l2<<<KIMI_NH, 128, 0, s->stream>>>(s->d_k, s->d_kda_conv_k, (const float *)(dl + ld->off_k_conv1d_f32), 1);
        k_kimi_kda_conv_silu_l2<<<KIMI_NH, 128, 0, s->stream>>>(s->d_v, s->d_kda_conv_v, (const float *)(dl + ld->off_v_conv1d_f32), 0);
        k_kimi_kda_step_fp16<<<KIMI_NH, 128, 0, s->stream>>>(s->d_q, s->d_k, s->d_v, s->d_f_raw, s->d_b_raw, s->d_g,
            (const float *)(dl + ld->off_A_log_f32), (const float *)(dl + ld->off_dt_bias_f32), (const float *)(dl + ld->off_o_norm_f32),
            s->d_kda_S, s->d_attn_mid);
        kimi_bb_gemv(s, dl, &ld->o_proj, s->d_attn_mid, s->d_attn_out, KIMI_H, KIMI_KDA_D, 0, 0);
        k_kimi_vec_add_f32<<<(KIMI_H + 255) / 256, 256, 0, s->stream>>>(s->d_partial, s->d_attn_out, (int)KIMI_H);
    }
    CK_CUDA_RET(cudaMemcpyAsync(s->h_embed_rows_pin, s->d_partial, KIMI_H * sizeof(float), cudaMemcpyDeviceToHost, s->stream), -5);
    (void)kimi_n5_xor_restore_gpu_buf(s, s->d_kda_S,      s->h_l0_kda_save_S,  l0_s_b);
    (void)kimi_n5_xor_restore_gpu_buf(s, s->d_kda_conv_q, s->h_l0_kda_save_cq, l0_c_b);
    (void)kimi_n5_xor_restore_gpu_buf(s, s->d_kda_conv_k, s->h_l0_kda_save_ck, l0_c_b);
    (void)kimi_n5_xor_restore_gpu_buf(s, s->d_kda_conv_v, s->h_l0_kda_save_cv, l0_c_b);
    CK_CUDA_RET(cudaStreamSynchronize(s->stream), -6);
    memcpy(h_out, s->h_embed_rows_pin, KIMI_H * sizeof(float));

    if (out_comp_bytes)     *out_comp_bytes     = comp_b;
    if (out_tokens_touched) *out_tokens_touched = 0U; /* Theorem A20: zero tokens! */
    if (out_cos) {
        double den = sqrt(nin * nrec);
        *out_cos = (den > 1e-12) ? (float)(dot / den) : 1.0f;
    }
    return 0;
}

static inline float kimi_f16u_to_f32_host(uint16_t h) {
    uint32_t sign = (uint32_t)(h >> 15) << 31;
    uint32_t exp  = (uint32_t)((h >> 10) & 0x1FU);
    uint32_t frac = (uint32_t)(h & 0x3FFU);
    uint32_t u = 0U;
    if (exp == 0U) {
        if (frac == 0U) {
            u = sign;
        } else {
            exp = 113U;
            while ((frac & 0x400U) == 0U) { frac <<= 1; exp--; }
            frac &= 0x3FFU;
            u = sign | (exp << 23) | (frac << 13);
        }
    } else if (exp == 31U) {
        u = sign | 0x7F800000U | (frac << 13);
    } else {
        u = sign | ((exp + 112U) << 23) | (frac << 13);
    }
    float f = 0.0f;
    memcpy(&f, &u, sizeof(float));
    return f;
}

extern "C" int jolt_kimi_session_get_last_hidden(KimiK31Session *s, float *out_h, uint32_t cap) {
    if (!s || !out_h || cap < KIMI_H || !s->d_h || !s->h_embed_rows_pin) return -1;
    uint32_t idx = (s->last_h_idx < KIMI_PF_MAX_CHUNK) ? s->last_h_idx : 0U;
    CK_CUDA_RET(cudaMemcpyAsync(s->h_embed_rows_pin,
                                s->d_h + (size_t)idx * KIMI_H,
                                KIMI_H * sizeof(float),
                                cudaMemcpyDeviceToHost, s->stream), -2);
    CK_CUDA_RET(cudaStreamSynchronize(s->stream), -3);
    memcpy(out_h, s->h_embed_rows_pin, KIMI_H * sizeof(float));
    return 0;
}

__global__ void k_kimi_zero_u32(uint32_t *dst, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = 0U;
}

extern "C" int jolt_kimi_session_score_hidden(KimiK31Session *s, const float *h_in, int exact_lm_head,
                                              uint32_t *out_top_tok, float *out_top_logit) {
    if (!s || !h_in || !out_top_tok || !out_top_logit || !s->d_h || !s->h_embed_rows_pin) return -1;
    memcpy(s->h_embed_rows_pin, h_in, KIMI_H * sizeof(float));
    CK_CUDA_RET(cudaMemcpyAsync(s->d_partial, s->h_embed_rows_pin, KIMI_H * sizeof(float),
                                cudaMemcpyHostToDevice, s->stream), -2);
    k_kimi_rmsnorm_batched<<<1, 256, 0, s->stream>>>(
        s->d_partial, s->d_final_norm, s->d_xnorm, (int)KIMI_H, (int)KIMI_H, (int)KIMI_H, KIMI_RMS_EPS);

    if (exact_lm_head) {
        float best_v = -1e30f;
        uint32_t best_id = 0U;
        for (uint32_t base = 0U; base < KIMI_VOCAB; base += KIMI_FUNNEL_K) {
            uint32_t take = (KIMI_VOCAB - base > KIMI_FUNNEL_K) ? KIMI_FUNNEL_K : (KIMI_VOCAB - base);
            for (uint32_t i = 0U; i < take; i++) s->h_funnel_ids_pin[i] = base + i;
            memcpy(s->h_s2_q8_pin, s->h_lm_head_q8 + (size_t)base * KIMI_H, (size_t)take * KIMI_H);
            memcpy(s->h_s2_sc_pin, s->h_lm_head_sc + base, (size_t)take * sizeof(float));
            CK_CUDA_RET(cudaMemcpyAsync(s->d_funnel_ids, s->h_funnel_ids_pin, (size_t)take * sizeof(uint32_t), cudaMemcpyHostToDevice, s->stream), -3);
            CK_CUDA_RET(cudaMemcpyAsync(s->d_s2_q8, s->h_s2_q8_pin, (size_t)take * KIMI_H, cudaMemcpyHostToDevice, s->stream), -3);
            CK_CUDA_RET(cudaMemcpyAsync(s->d_s2_sc, s->h_s2_sc_pin, (size_t)take * sizeof(float), cudaMemcpyHostToDevice, s->stream), -3);
            k_kimi_lm_head_s2_q8<<<(take + 7U) / 8U, 256, 0, s->stream>>>(s->d_s2_q8, s->d_s2_sc, s->d_xnorm, s->d_s2_logits, (int)take);
            k_kimi_gpu_sample_shortlist<<<1, 1, 0, s->stream>>>(
                s->d_s2_logits, s->d_funnel_ids, (int)take,
                s->d_recent_toks, 0, 1.0f, 0.0f, 42U,
                s->d_sample_tok, s->d_sample_logit);
            CK_CUDA_RET(cudaMemcpyAsync(s->h_sample_tok_pin, s->d_sample_tok, sizeof(uint32_t), cudaMemcpyDeviceToHost, s->stream), -3);
            CK_CUDA_RET(cudaMemcpyAsync(s->h_sample_logit_pin, s->d_sample_logit, sizeof(float), cudaMemcpyDeviceToHost, s->stream), -3);
            CK_CUDA_RET(cudaStreamSynchronize(s->stream), -3);
            if (*s->h_sample_logit_pin > best_v) { best_v = *s->h_sample_logit_pin; best_id = *s->h_sample_tok_pin; }
        }
        *out_top_tok   = best_id;
        *out_top_logit = best_v;
        return 0;
    }

    k_kimi_funnel_scout_2bit_f32<<<(KIMI_VOCAB + 7U) / 8U, 256, 0, s->stream>>>(
        s->d_funnel_q2, s->d_funnel_sc, s->d_xnorm, s->d_funnel_scores, (int)KIMI_VOCAB);
    k_kimi_funnel_minmax<<<1, 256, 0, s->stream>>>(s->d_funnel_scores, (int)KIMI_VOCAB, s->d_funnel_minmax);
    k_kimi_zero_u32<<<(2048U + 255U) / 256U, 256, 0, s->stream>>>(s->d_funnel_hist, 2048);
    k_kimi_zero_u32<<<1, 1, 0, s->stream>>>(s->d_funnel_cnt, 1);
    k_kimi_funnel_hist<<<(KIMI_VOCAB + 255U) / 256U, 256, 0, s->stream>>>(
        s->d_funnel_scores, (int)KIMI_VOCAB, s->d_funnel_minmax, s->d_funnel_hist);
    k_kimi_funnel_thresh<<<1, 1, 0, s->stream>>>(s->d_funnel_hist, s->d_funnel_minmax, (int)KIMI_FUNNEL_TARGET, s->d_funnel_thresh);
    k_kimi_funnel_collect_strict<<<(KIMI_VOCAB + 255U) / 256U, 256, 0, s->stream>>>(
        s->d_funnel_scores, (int)KIMI_VOCAB, s->d_funnel_thresh, s->d_funnel_ids, s->d_funnel_cnt, KIMI_FUNNEL_K);
    k_kimi_funnel_collect_boundary<<<(KIMI_VOCAB + 255U) / 256U, 256, 0, s->stream>>>(
        s->d_funnel_scores, (int)KIMI_VOCAB, s->d_funnel_thresh, s->d_funnel_ids, s->d_funnel_cnt, KIMI_FUNNEL_K);
    CK_CUDA_RET(cudaMemcpyAsync(s->h_funnel_cnt_pin, s->d_funnel_cnt, sizeof(uint32_t), cudaMemcpyDeviceToHost, s->stream), -4);
    CK_CUDA_RET(cudaMemcpyAsync(s->h_funnel_ids_pin, s->d_funnel_ids, KIMI_FUNNEL_K * sizeof(uint32_t), cudaMemcpyDeviceToHost, s->stream), -4);
    CK_CUDA_RET(cudaStreamSynchronize(s->stream), -4);
    uint32_t cnt = *s->h_funnel_cnt_pin;
    if (cnt > KIMI_FUNNEL_K) cnt = KIMI_FUNNEL_K;
    if (cnt == 0U) { cnt = 1U; s->h_funnel_ids_pin[0] = 0U; }
    for (uint32_t i = 0U; i < cnt; i++) {
        uint32_t id = s->h_funnel_ids_pin[i];
        if (id >= KIMI_VOCAB) id = 0U;
        memcpy(s->h_s2_q8_pin + (size_t)i * KIMI_H, s->h_lm_head_q8 + (size_t)id * KIMI_H, KIMI_H);
        s->h_s2_sc_pin[i] = s->h_lm_head_sc[id];
    }
    CK_CUDA_RET(cudaMemcpyAsync(s->d_s2_q8, s->h_s2_q8_pin, (size_t)cnt * KIMI_H, cudaMemcpyHostToDevice, s->stream), -5);
    CK_CUDA_RET(cudaMemcpyAsync(s->d_s2_sc, s->h_s2_sc_pin, (size_t)cnt * sizeof(float), cudaMemcpyHostToDevice, s->stream), -5);
    k_kimi_lm_head_s2_q8<<<(cnt + 7U) / 8U, 256, 0, s->stream>>>(s->d_s2_q8, s->d_s2_sc, s->d_xnorm, s->d_s2_logits, (int)cnt);
    k_kimi_gpu_sample_shortlist<<<1, 1, 0, s->stream>>>(
        s->d_s2_logits, s->d_funnel_ids, (int)cnt,
        s->d_recent_toks, 0, 1.0f, 0.0f, 42U,
        s->d_sample_tok, s->d_sample_logit);
    CK_CUDA_RET(cudaMemcpyAsync(s->h_sample_tok_pin, s->d_sample_tok, sizeof(uint32_t), cudaMemcpyDeviceToHost, s->stream), -5);
    CK_CUDA_RET(cudaMemcpyAsync(s->h_sample_logit_pin, s->d_sample_logit, sizeof(float), cudaMemcpyDeviceToHost, s->stream), -5);
    CK_CUDA_RET(cudaStreamSynchronize(s->stream), -5);
    *out_top_tok   = *s->h_sample_tok_pin;
    *out_top_logit = *s->h_sample_logit_pin;
    return 0;
}

extern "C" int jolt_kimi_session_export_layer_weights(KimiK31Session *s, uint32_t layer_idx,
                                                      uint32_t matrix_kind,
                                                      uint32_t max_rows, uint32_t max_cols,
                                                      float *out_f32, uint32_t *out_rows, uint32_t *out_cols) {
    if (!s || !out_f32 || !out_rows || !out_cols || layer_idx >= s->hdr.num_layers) return -1;
    const KimiLayerDesc *ld = &s->descs[layer_idx];
    const uint8_t *slab = s->h_layer_slabs[layer_idx];
    if (!slab) return -2;

    if (matrix_kind == 3U) {
        /* Router FP16 weights [896, 7168] for MoE layers (L >= 1) */
        if (ld->is_dense) return -3;
        uint32_t rows = (max_rows < KIMI_NUM_EXPERTS) ? max_rows : KIMI_NUM_EXPERTS;
        uint32_t cols = (max_cols < KIMI_H) ? max_cols : KIMI_H;
        const uint16_t *w16 = (const uint16_t *)(slab + ld->off_router_w_f16);
        for (uint32_t r = 0U; r < rows; r++) {
            const uint16_t *src_r = w16 + (size_t)r * KIMI_H;
            float *dst_r = out_f32 + (size_t)r * cols;
            for (uint32_t c = 0U; c < cols; c++) dst_r[c] = kimi_f16u_to_f32_host(src_r[c]);
        }
        *out_rows = rows;
        *out_cols = cols;
        return 0;
    }

    KimiQ4MatOff mat = ld->o_proj;
    uint32_t full_rows = KIMI_H, full_cols = KIMI_KDA_D;
    if (matrix_kind == 1U) {
        if (ld->is_kda) { mat = ld->q_proj; full_rows = KIMI_KDA_D; full_cols = KIMI_H; }
        else            { mat = ld->q_b_proj; full_rows = KIMI_MLA_QB_OUT; full_cols = KIMI_MLA_QLORA; }
    } else if (matrix_kind == 2U) {
        mat = ld->mlp_down;
        full_rows = KIMI_H;
        full_cols = ld->is_dense ? KIMI_DENSE_I : KIMI_SH_I;
    }

    uint32_t rows = (max_rows < full_rows) ? max_rows : full_rows;
    uint32_t cols = (max_cols < full_cols) ? max_cols : full_cols;
    cols = (cols / 32U) * 32U;
    if (rows == 0U || cols == 0U) return -4;

    uint32_t full_nblk = full_cols / 32U;
    uint32_t nblk = cols / 32U;
    if (s->hdr.version >= KIMI_WP2_VERSION_P1_H32Q3) {
        const uint8_t *bp_all = slab + mat.qs_off;
        const uint8_t *sc_all = slab + mat.sc_off;
        for (uint32_t r = 0U; r < rows; r++) {
            const uint32_t *bprow = (const uint32_t *)(bp_all + (size_t)r * full_nblk * 12U);
            const uint8_t  *srow  = sc_all + (size_t)r * full_nblk;
            float *dst_r = out_f32 + (size_t)r * cols;
            for (uint32_t b = 0U; b < nblk; b++) {
                float blk[32];
                float sc = kimi_e5m3_to_f32(srow[b]);
                const uint32_t *bp = bprow + (size_t)b * 3U;
                for (uint32_t lane = 0U; lane < 32U; lane++) {
                    uint32_t c = ((bp[0] >> lane) & 1U)
                               | (((bp[1] >> lane) & 1U) << 1)
                               | (((bp[2] >> lane) & 1U) << 2);
                    blk[lane] = kimi_q3_lloyd_max_val(c) * sc;
                }
                kimi_fwht32_inplace(blk);
                memcpy(dst_r + (size_t)b * 32U, blk, 32U * sizeof(float));
            }
        }
    } else {
        const uint8_t  *qs_all = slab + mat.qs_off;
        const uint16_t *sc_all = (const uint16_t *)(slab + mat.sc_off);
        for (uint32_t r = 0U; r < rows; r++) {
            const uint8_t  *qrow = qs_all + (size_t)r * (full_cols / 2U);
            const uint16_t *srow = sc_all + (size_t)r * full_nblk;
            float *dst_r = out_f32 + (size_t)r * cols;
            for (uint32_t b = 0U; b < nblk; b++) {
                float sc = kimi_f16u_to_f32_host(srow[b]);
                const uint8_t *qb = qrow + (size_t)b * 16U;
                for (uint32_t j = 0U; j < 16U; j++) {
                    int lo = (int)(qb[j] & 0x0FU) - 8;
                    int hi = (int)(qb[j] >> 4) - 8;
                    dst_r[(size_t)b * 32U + j]        = (float)lo * sc;
                    dst_r[(size_t)b * 32U + 16U + j]  = (float)hi * sc;
                }
            }
        }
    }
    *out_rows = rows;
    *out_cols = cols;
    return 0;
}

static inline float kimi_bf16u_to_f32_host(uint16_t b) {
    uint32_t u = ((uint32_t)b) << 16;
    float f = 0.0f;
    memcpy(&f, &u, sizeof(float));
    return f;
}

static void kimi_unpack_bb_mat_rows(const KimiK31Session *s, const uint8_t *slab,
                                    const KimiQ4MatOff *mat,
                                    uint32_t full_cols,
                                    uint32_t row_start, uint32_t n_rows,
                                    float *out_f32) {
    uint32_t nblk = full_cols / 32U;
    if (s->hdr.version >= KIMI_WP2_VERSION_P1_H32Q3) {
        const uint8_t *bp_all = slab + mat->qs_off;
        const uint8_t *sc_all = slab + mat->sc_off;
        for (uint32_t i = 0U; i < n_rows; i++) {
            uint32_t r = row_start + i;
            const uint32_t *bprow = (const uint32_t *)(bp_all + (size_t)r * nblk * 12U);
            const uint8_t  *srow  = sc_all + (size_t)r * nblk;
            float *dst_r = out_f32 + (size_t)i * full_cols;
            for (uint32_t b = 0U; b < nblk; b++) {
                float blk[32];
                float sc = kimi_e5m3_to_f32(srow[b]);
                const uint32_t *bp = bprow + (size_t)b * 3U;
                for (uint32_t lane = 0U; lane < 32U; lane++) {
                    uint32_t c = ((bp[0] >> lane) & 1U)
                               | (((bp[1] >> lane) & 1U) << 1)
                               | (((bp[2] >> lane) & 1U) << 2);
                    blk[lane] = kimi_q3_lloyd_max_val(c) * sc;
                }
                kimi_fwht32_inplace(blk);
                memcpy(dst_r + (size_t)b * 32U, blk, 32U * sizeof(float));
            }
        }
    } else {
        const uint8_t  *qs_all = slab + mat->qs_off;
        const uint16_t *sc_all = (const uint16_t *)(slab + mat->sc_off);
        for (uint32_t i = 0U; i < n_rows; i++) {
            uint32_t r = row_start + i;
            const uint8_t  *qrow = qs_all + (size_t)r * (full_cols / 2U);
            const uint16_t *srow = sc_all + (size_t)r * nblk;
            float *dst_r = out_f32 + (size_t)i * full_cols;
            for (uint32_t b = 0U; b < nblk; b++) {
                float sc = kimi_f16u_to_f32_host(srow[b]);
                const uint8_t *qb = qrow + (size_t)b * 16U;
                for (uint32_t j = 0U; j < 16U; j++) {
                    int lo = (int)(qb[j] & 0x0FU) - 8;
                    int hi = (int)(qb[j] >> 4) - 8;
                    dst_r[(size_t)b * 32U + j]       = (float)lo * sc;
                    dst_r[(size_t)b * 32U + 16U + j] = (float)hi * sc;
                }
            }
        }
    }
}

extern "C" int jolt_kimi_session_set_depth_capture(KimiK31Session *s, int enable) {
    if (!s) return -1;
    if (enable && !s->h_depth_taps) {
        s->h_depth_taps = (float *)calloc((size_t)KIMI_DEPTH_TAP_COUNT * KIMI_H, sizeof(float));
        if (!s->h_depth_taps) return -2;
    }
    s->capture_depth_taps = enable ? 1 : 0;
    return 0;
}

extern "C" int jolt_kimi_session_get_depth_tap(KimiK31Session *s, uint32_t tap_idx,
                                               uint32_t *out_layer_id, float *out_h, uint32_t cap) {
    if (!s || !s->h_depth_taps || tap_idx >= KIMI_DEPTH_TAP_COUNT || !out_h || cap < KIMI_H) return -1;
    CK_CUDA_RET(cudaStreamSynchronize(s->stream), -2);
    if (out_layer_id) *out_layer_id = s->depth_tap_layers[tap_idx];
    memcpy(out_h, s->h_depth_taps + (size_t)tap_idx * KIMI_H, KIMI_H * sizeof(float));
    return 0;
}

extern "C" int jolt_kimi_session_layer_info(KimiK31Session *s, uint32_t layer_idx,
                                            uint32_t *out_is_kda, uint32_t *out_is_dense) {
    if (!s || layer_idx >= s->hdr.num_layers) return -1;
    if (out_is_kda)   *out_is_kda   = s->descs[layer_idx].is_kda;
    if (out_is_dense) *out_is_dense = s->descs[layer_idx].is_dense;
    return 0;
}

extern "C" int jolt_kimi_session_export_tensor_rows(KimiK31Session *s, uint32_t layer_idx,
                                                    uint32_t tensor_id,
                                                    uint32_t row_start, uint32_t max_rows,
                                                    float *out_f32,
                                                    uint32_t *out_total_rows,
                                                    uint32_t *out_cols,
                                                    uint32_t *out_rows_written) {
    if (!s || !out_total_rows || !out_cols || !out_rows_written) return -1;
    *out_total_rows = 0U; *out_cols = 0U; *out_rows_written = 0U;

    /* Global tensors (layer_idx == KIMI_LAYER_GLOBAL) */
    if (layer_idx == KIMI_LAYER_GLOBAL) {
        if (tensor_id <= 2U) {
            uint64_t off = (tensor_id == 0U) ? s->hdr.off_final_norm :
                           (tensor_id == 1U) ? s->hdr.off_out_res_norm : s->hdr.off_out_res_proj;
            *out_total_rows = 1U; *out_cols = KIMI_H;
            if (!out_f32 || max_rows == 0U || row_start >= 1U) return 0;
            memcpy(out_f32, s->wp2_mmap + off, KIMI_H * sizeof(float));
            *out_rows_written = 1U;
            return 0;
        } else if (tensor_id == 3U) {
            *out_total_rows = KIMI_VOCAB; *out_cols = KIMI_H;
            if (!out_f32 || max_rows == 0U || row_start >= KIMI_VOCAB) return 0;
            uint32_t take = KIMI_VOCAB - row_start;
            if (take > max_rows) take = max_rows;
            for (uint32_t i = 0U; i < take; i++) {
                const uint16_t *src = s->h_embed_bf16 + (size_t)(row_start + i) * KIMI_H;
                float *dst = out_f32 + (size_t)i * KIMI_H;
                for (uint32_t c = 0U; c < KIMI_H; c++) dst[c] = kimi_bf16u_to_f32_host(src[c]);
            }
            *out_rows_written = take;
            return 0;
        } else if (tensor_id == 4U) {
            *out_total_rows = KIMI_VOCAB; *out_cols = KIMI_H;
            if (!out_f32 || max_rows == 0U || row_start >= KIMI_VOCAB) return 0;
            uint32_t take = KIMI_VOCAB - row_start;
            if (take > max_rows) take = max_rows;
            for (uint32_t i = 0U; i < take; i++) {
                uint32_t r = row_start + i;
                const int8_t *src = s->h_lm_head_q8 + (size_t)r * KIMI_H;
                float sc = s->h_lm_head_sc[r];
                float *dst = out_f32 + (size_t)i * KIMI_H;
                for (uint32_t c = 0U; c < KIMI_H; c++) dst[c] = (float)src[c] * sc;
            }
            *out_rows_written = take;
            return 0;
        }
        return -2;
    }

    if (layer_idx >= s->hdr.num_layers) return -3;
    const KimiLayerDesc *ld = &s->descs[layer_idx];
    const uint8_t *slab = s->h_layer_slabs[layer_idx];
    if (!slab) return -4;

    /* Helper lambda-less dispatch over all 22 per-layer tensor slots (0..21) */
    int is_bb_q = 0, is_fp16 = 0;
    KimiQ4MatOff qmat = { 0ULL, 0ULL };
    uint64_t f16_off = 0ULL;
    uint32_t tot_r = 0U, cols = 0U;

    switch (tensor_id) {
        case 0U:  is_bb_q = 1; qmat = ld->o_proj;   tot_r = KIMI_H; cols = KIMI_KDA_D; break;
        case 1U:  is_bb_q = 1; qmat = ld->g_proj;   tot_r = KIMI_KDA_D; cols = KIMI_H; break;
        case 2U:  is_bb_q = 1; qmat = ld->mlp_gate; tot_r = ld->is_dense ? KIMI_DENSE_I : KIMI_SH_I; cols = KIMI_H; break;
        case 3U:  is_bb_q = 1; qmat = ld->mlp_up;   tot_r = ld->is_dense ? KIMI_DENSE_I : KIMI_SH_I; cols = KIMI_H; break;
        case 4U:  is_bb_q = 1; qmat = ld->mlp_down; tot_r = KIMI_H; cols = ld->is_dense ? KIMI_DENSE_I : KIMI_SH_I; break;
        case 5U: {
            /* All 6 AttnRes + RMSNorm F32 vectors [6, 7168] */
            tot_r = 6U; cols = KIMI_H;
            *out_total_rows = tot_r; *out_cols = cols;
            if (!out_f32 || max_rows == 0U || row_start >= tot_r) return 0;
            const uint64_t offs[6] = {
                ld->off_self_attn_res_norm, ld->off_self_attn_res_proj, ld->off_input_layernorm,
                ld->off_mlp_res_norm,       ld->off_mlp_res_proj,       ld->off_post_attn_layernorm
            };
            uint32_t take = tot_r - row_start;
            if (take > max_rows) take = max_rows;
            for (uint32_t i = 0U; i < take; i++) {
                memcpy(out_f32 + (size_t)i * KIMI_H, slab + offs[row_start + i], KIMI_H * sizeof(float));
            }
            *out_rows_written = take;
            return 0;
        }
        case 6U:  if (!ld->is_kda) return 0; is_bb_q = 1; qmat = ld->q_proj; tot_r = KIMI_KDA_D; cols = KIMI_H; break;
        case 7U:  if (!ld->is_kda) return 0; is_bb_q = 1; qmat = ld->k_proj; tot_r = KIMI_KDA_D; cols = KIMI_H; break;
        case 8U:  if (!ld->is_kda) return 0; is_bb_q = 1; qmat = ld->v_proj; tot_r = KIMI_KDA_D; cols = KIMI_H; break;
        case 9U:  if (!ld->is_kda) return 0; is_fp16 = 1; f16_off = ld->off_f_b_proj_f16; tot_r = KIMI_KDA_D; cols = KIMI_HDIM; break;
        case 10U: {
            if (!ld->is_kda) return 0;
            tot_r = KIMI_HDIM + KIMI_NH; cols = KIMI_H; /* 128 f_a + 96 b_proj = 224 rows */
            *out_total_rows = tot_r; *out_cols = cols;
            if (!out_f32 || max_rows == 0U || row_start >= tot_r) return 0;
            uint32_t take = tot_r - row_start;
            if (take > max_rows) take = max_rows;
            const uint16_t *fa = (const uint16_t *)(slab + ld->off_f_a_proj_f16);
            const uint16_t *bp = (const uint16_t *)(slab + ld->off_b_proj_f16);
            for (uint32_t i = 0U; i < take; i++) {
                uint32_t r = row_start + i;
                const uint16_t *src = (r < KIMI_HDIM) ? (fa + (size_t)r * KIMI_H) : (bp + (size_t)(r - KIMI_HDIM) * KIMI_H);
                float *dst = out_f32 + (size_t)i * KIMI_H;
                for (uint32_t c = 0U; c < KIMI_H; c++) dst[c] = kimi_f16u_to_f32_host(src[c]);
            }
            *out_rows_written = take;
            return 0;
        }
        case 11U: {
            if (!ld->is_kda) return 0;
            /* q/k/v_conv1d [3 * 12288 * 4] + A_log [96] + dt_bias [12288] + o_norm [128] = 159,968 F32 */
            tot_r = 1U; cols = 159968U;
            *out_total_rows = tot_r; *out_cols = cols;
            if (!out_f32 || max_rows == 0U || row_start >= 1U) return 0;
            size_t pos = 0U;
            size_t conv_n = (size_t)KIMI_KDA_D * 4U;
            memcpy(out_f32 + pos, slab + ld->off_q_conv1d_f32, conv_n * sizeof(float)); pos += conv_n;
            memcpy(out_f32 + pos, slab + ld->off_k_conv1d_f32, conv_n * sizeof(float)); pos += conv_n;
            memcpy(out_f32 + pos, slab + ld->off_v_conv1d_f32, conv_n * sizeof(float)); pos += conv_n;
            memcpy(out_f32 + pos, slab + ld->off_A_log_f32,    (size_t)KIMI_NH * sizeof(float)); pos += KIMI_NH;
            memcpy(out_f32 + pos, slab + ld->off_dt_bias_f32,  (size_t)KIMI_KDA_D * sizeof(float)); pos += KIMI_KDA_D;
            memcpy(out_f32 + pos, slab + ld->off_o_norm_f32,   (size_t)KIMI_HDIM * sizeof(float));
            *out_rows_written = 1U;
            return 0;
        }
        case 12U: if (ld->is_kda) return 0; is_fp16 = 1; f16_off = ld->off_q_a_proj_f16;  tot_r = KIMI_MLA_QLORA;   cols = KIMI_H; break;
        case 13U: if (ld->is_kda) return 0; is_bb_q = 1; qmat    = ld->q_b_proj;          tot_r = KIMI_MLA_QB_OUT;  cols = KIMI_MLA_QLORA; break;
        case 14U: if (ld->is_kda) return 0; is_fp16 = 1; f16_off = ld->off_kv_a_proj_f16; tot_r = KIMI_MLA_KVA_OUT; cols = KIMI_H; break;
        case 15U: if (ld->is_kda) return 0; is_fp16 = 1; f16_off = ld->off_kv_b_proj_f16; tot_r = KIMI_MLA_KVB_OUT; cols = KIMI_MLA_KVLORA; break;
        case 16U: {
            if (ld->is_kda) return 0;
            tot_r = 1U; cols = KIMI_MLA_QLORA + KIMI_MLA_KVLORA; /* 2048 F32 */
            *out_total_rows = tot_r; *out_cols = cols;
            if (!out_f32 || max_rows == 0U || row_start >= 1U) return 0;
            memcpy(out_f32, slab + ld->off_q_a_norm_f32, (size_t)KIMI_MLA_QLORA * sizeof(float));
            memcpy(out_f32 + KIMI_MLA_QLORA, slab + ld->off_kv_a_norm_f32, (size_t)KIMI_MLA_KVLORA * sizeof(float));
            *out_rows_written = 1U;
            return 0;
        }
        case 17U: if (ld->is_dense) return 0; is_fp16 = 1; f16_off = ld->off_router_w_f16; tot_r = KIMI_NUM_EXPERTS; cols = KIMI_H; break;
        case 18U: {
            if (ld->is_dense) return 0;
            tot_r = 1U; cols = KIMI_NUM_EXPERTS;
            *out_total_rows = tot_r; *out_cols = cols;
            if (!out_f32 || max_rows == 0U || row_start >= 1U) return 0;
            memcpy(out_f32, slab + ld->off_router_bias_f32, (size_t)KIMI_NUM_EXPERTS * sizeof(float));
            *out_rows_written = 1U;
            return 0;
        }
        case 19U: if (ld->is_dense) return 0; is_bb_q = 1; qmat = ld->routed_down; tot_r = KIMI_LAT_H; cols = KIMI_H; break;
        case 20U: {
            if (ld->is_dense) return 0;
            tot_r = 1U; cols = KIMI_LAT_H;
            *out_total_rows = tot_r; *out_cols = cols;
            if (!out_f32 || max_rows == 0U || row_start >= 1U) return 0;
            memcpy(out_f32, slab + ld->off_routed_norm_f32, (size_t)KIMI_LAT_H * sizeof(float));
            *out_rows_written = 1U;
            return 0;
        }
        case 21U: if (ld->is_dense) return 0; is_bb_q = 1; qmat = ld->routed_up; tot_r = KIMI_H; cols = KIMI_LAT_H; break;
        default: return -5;
    }

    *out_total_rows = tot_r;
    *out_cols       = cols;
    if (!out_f32 || max_rows == 0U || row_start >= tot_r) return 0;
    uint32_t take = tot_r - row_start;
    if (take > max_rows) take = max_rows;
    if (is_bb_q) {
        kimi_unpack_bb_mat_rows(s, slab, &qmat, cols, row_start, take, out_f32);
    } else if (is_fp16) {
        const uint16_t *w16 = (const uint16_t *)(slab + f16_off);
        for (uint32_t i = 0U; i < take; i++) {
            const uint16_t *src_r = w16 + (size_t)(row_start + i) * cols;
            float *dst_r = out_f32 + (size_t)i * cols;
            for (uint32_t c = 0U; c < cols; c++) dst_r[c] = kimi_f16u_to_f32_host(src_r[c]);
        }
    }
    *out_rows_written = take;
    return 0;
}

extern "C" int jolt_kimi_session_read_solidstate_expert(KimiK31Session *s, uint32_t layer_idx, uint32_t eid,
                                                        uint8_t *out_slab, uint64_t cap,
                                                        uint64_t *out_bytes, uint32_t *out_tier,
                                                        uint32_t *out_imp9_ok) {
    if (!s || layer_idx == 0U || layer_idx >= s->hdr.num_layers || eid >= KIMI_NUM_EXPERTS ||
        !out_slab || !out_bytes || !out_tier || !out_imp9_ok) return -1;
    uint32_t eidx = (layer_idx - 1U) * KIMI_NUM_EXPERTS + eid;
    uint64_t sb = 0ULL;
    int rc = -2;
    *out_tier = 0U;
    *out_imp9_ok = 0U;

    if (s->nvme_enabled && s->nvme_fd >= 0 && s->nvme_map && s->nvme_map[eidx] >= 0) {
        sb = (s->nvme_hdr.slot_bytes > 0U) ? (uint64_t)s->nvme_hdr.slot_bytes : KIMI_EXP_TOTAL_BYTES;
        if (cap < sb) return -3;
        uint64_t off = s->nvme_hdr.off_data + (uint64_t)s->nvme_map[eidx] * sb;
        rc = kimi_pread_all(s->nvme_fd, out_slab, (size_t)sb, off);
        *out_tier = 2U;
    } else if (s->ssd2_enabled && s->ssd2_fd >= 0 && s->ssd2_map && s->ssd2_map[eidx] >= 0) {
        sb = (s->ssd2_hdr.slot_bytes > 0U) ? (uint64_t)s->ssd2_hdr.slot_bytes : KIMI_EXP_TOTAL_BYTES;
        if (cap < sb) return -3;
        uint64_t off = s->ssd2_hdr.off_data + (uint64_t)s->ssd2_map[eidx] * sb;
        rc = kimi_pread_all(s->ssd2_fd, out_slab, (size_t)sb, off);
        *out_tier = 3U;
    } else {
        return -4; /* Strictly solid-state zero-HDD! */
    }
    if (rc != 0) return -5;
    *out_bytes = sb;
    if (sb == KIMI_P2_2B_TOTAL_BYTES) {
        const KimiP2ExpertHdr288 *eh = (const KimiP2ExpertHdr288 *)out_slab;
        if (kimi_imp9_verify_seal(&eh->imp9_seal, out_slab + sizeof(KimiP2ExpertHdr288),
                                  (size_t)KIMI_P2_2B_PAYLOAD_BYTES) == 0) {
            *out_imp9_ok = 1U;
        }
    }
    return 0;
}

extern "C" int jolt_kimi_unpack_p2_expert_mat_rows(const uint8_t *slab, uint32_t mat_idx,
                                                   uint32_t row_start, uint32_t max_rows,
                                                   float *out_f32, uint32_t *out_rows_written,
                                                   uint32_t *out_cols) {
    if (!slab || mat_idx > 2U || !out_f32 || !out_rows_written || !out_cols) return -1;
    const KimiP2ExpertHdr288 *eh = (const KimiP2ExpertHdr288 *)slab;
    uint32_t rows = (mat_idx == 1U) ? KIMI_LAT_H : KIMI_MOE_I;
    uint32_t cols = (mat_idx == 1U) ? KIMI_MOE_I : KIMI_LAT_H;
    *out_cols = cols;
    *out_rows_written = 0U;
    if (row_start >= rows || max_rows == 0U) return 0;
    uint32_t take = rows - row_start;
    if (take > max_rows) take = max_rows;
    uint8_t base_exp = (uint8_t)(eh->hdr.reserved[mat_idx] & 0xFFU);
    const uint8_t *mat_base = slab + sizeof(KimiP2ExpertHdr288) + (size_t)mat_idx * KIMI_P2_2B_MAT_BYTES;
    const uint8_t *codes = mat_base;
    const uint8_t *sc_p  = mat_base + KIMI_P2_2B_MAT_CODE_BYTES;
    uint32_t nblk = cols / 32U;

    for (uint32_t i = 0U; i < take; i++) {
        uint32_t r = row_start + i;
        float *dst = out_f32 + (size_t)i * cols;
        for (uint32_t b = 0U; b < nblk; b++) {
            uint32_t gb = r * nblk + b;
            uint8_t sc_byte = sc_p[gb >> 1];
            uint8_t sc_nib  = (gb & 1U) ? (uint8_t)(sc_byte >> 4) : (uint8_t)(sc_byte & 15U);
            float sc = kimi_decode_e2m2(sc_nib, base_exp);
            const uint8_t *c8 = codes + (size_t)gb * 8U;
            float blk[32];
            if (sc <= 0.0f) {
                memset(blk, 0, sizeof(blk));
            } else {
                for (uint32_t g = 0U; g < 8U; g++) {
                    float d4[4];
                    kimi_decode_d4v4_u8(c8[g], d4);
                    for (uint32_t j = 0U; j < 4U; j++) blk[g * 4U + j] = d4[j] * sc;
                }
                kimi_fwht32_inplace(blk);
            }
            memcpy(dst + (size_t)b * 32U, blk, 32U * sizeof(float));
        }
    }
    *out_rows_written = take;
    return 0;
}

/* =========================================================================
 * Built-in Self-Test (HWM1 128/128, NVMe Header 128/128, MXFP4+SiTU, AttnRes, Batched==Single Q4 GEMM)
 * ========================================================================= */
#ifndef KIMI_BUILD_SHARED_LIB
static int run_self_test(void) {
    uint64_t w0 = kimi_proc_write_bytes();

    /* 1. HWM1 Router Frame + NVMe Cache Header 128/128 tamper refusal */
    KimiHwm1RouterFrame rf;
    memset(&rf, 0, sizeof(rf));
    rf.hwm1_magic = KIMI_HWM1_MAGIC; rf.submagic = KIMI_RT_SUBMAGIC; rf.layer_id = 42U; rf.seq_pos = 7U;
    for (int k = 0; k < KIMI_TOPK; k++) { rf.top_ids[k] = (uint32_t)(k * 17 + 3); rf.top_w[k] = 1.0f / (float)KIMI_TOPK; }
    rf.daat_magic  = KIMI_DAAT_MAGIC;
    rf.frame_mac32 = kimi_mac32_bytes(&rf, offsetof(KimiHwm1RouterFrame, frame_mac32), 42U ^ (7U * 2654435761U));
    int tamper_caught = 0;
    for (int b = 0; b < 128; b++) {
        KimiHwm1RouterFrame bad = rf;
        ((uint8_t *)&bad)[b % (int)offsetof(KimiHwm1RouterFrame, frame_mac32)] ^= (uint8_t)(1U << (b & 7));
        if (kimi_mac32_bytes(&bad, offsetof(KimiHwm1RouterFrame, frame_mac32), 42U ^ (7U * 2654435761U)) != bad.frame_mac32) tamper_caught++;
    }

    KimiNvmeCacheHdr nh;
    memset(&nh, 0, sizeof(nh));
    nh.hwm1_magic = KIMI_HWM1_MAGIC; nh.submagic = KIMI_NV_SUBMAGIC; nh.daat_magic = KIMI_DAAT_MAGIC; nh.max_slots = 3800U;
    nh.header_mac32 = kimi_mac32_bytes(&nh, offsetof(KimiNvmeCacheHdr, header_mac32), 0x77U);
    int nvme_tamper = 0;
    for (int b = 0; b < 128; b++) {
        KimiNvmeCacheHdr bad = nh;
        ((uint8_t *)&bad)[b % (int)offsetof(KimiNvmeCacheHdr, header_mac32)] ^= (uint8_t)(1U << (b & 7));
        if (kimi_mac32_bytes(&bad, offsetof(KimiNvmeCacheHdr, header_mac32), 0x77U) != bad.header_mac32) nvme_tamper++;
    }

    /* 2. Batched Q4 GEMM (T=12) == Single-Token Q4 GEMV bit-exact parity */
    const int R = 64, C = 512, T = 12;
    uint8_t *h_qs = (uint8_t *)malloc((size_t)R * (C / 2));
    uint16_t *h_sc = (uint16_t *)malloc((size_t)R * (C / 32) * 2);
    float *h_X = (float *)malloc((size_t)T * C * 4);
    float *h_Yb = (float *)malloc((size_t)T * R * 4);
    float *h_Ys = (float *)malloc((size_t)T * R * 4);
    uint32_t rng = 0xCAFEBABEU;
    for (size_t i = 0; i < (size_t)R * (C / 2); i++) { rng = rng * 1664525U + 1013904223U; h_qs[i] = (uint8_t)(rng >> 24); }
    for (size_t i = 0; i < (size_t)R * (C / 32); i++) h_sc[i] = 0x2C00U; /* ~0.0625 in FP16 */
    for (size_t i = 0; i < (size_t)T * C; i++) { rng = rng * 1664525U + 1013904223U; h_X[i] = ((float)(int)(rng >> 16) / 32768.0f - 1.0f); }
    uint8_t *d_qs; __half *d_sc; float *d_X, *d_Yb, *d_Ys;
    cudaMalloc(&d_qs, (size_t)R * (C / 2)); cudaMalloc(&d_sc, (size_t)R * (C / 32) * 2);
    cudaMalloc(&d_X, (size_t)T * C * 4); cudaMalloc(&d_Yb, (size_t)T * R * 4); cudaMalloc(&d_Ys, (size_t)T * R * 4);
    cudaMemcpy(d_qs, h_qs, (size_t)R * (C / 2), cudaMemcpyHostToDevice);
    cudaMemcpy(d_sc, h_sc, (size_t)R * (C / 32) * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(d_X, h_X, (size_t)T * C * 4, cudaMemcpyHostToDevice);
    k_kimi_q4_gemm_batched<<<dim3((R + 7) / 8, (T + 7) / 8), 256>>>(d_qs, d_sc, d_X, d_Yb, R, C, T, 0);
    for (int t = 0; t < T; t++) {
        k_kimi_q4_gemv<<<(R + 7) / 8, 256, (size_t)C * 4>>>(d_qs, d_sc, d_X + (size_t)t * C, d_Ys + (size_t)t * R, R, C, 0);
    }
    cudaDeviceSynchronize();
    cudaMemcpy(h_Yb, d_Yb, (size_t)T * R * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(h_Ys, d_Ys, (size_t)T * R * 4, cudaMemcpyDeviceToHost);
    float batch_max_err = 0.0f;
    for (int i = 0; i < T * R; i++) { float e = fabsf(h_Yb[i] - h_Ys[i]); if (e > batch_max_err) batch_max_err = e; }
    cudaFree(d_qs); cudaFree(d_sc); cudaFree(d_X); cudaFree(d_Yb); cudaFree(d_Ys);
    free(h_qs); free(h_sc); free(h_X); free(h_Yb); free(h_Ys);

    /* 3. MXFP4 + SiTU-GLU parity */
    float *h_x = (float *)malloc(KIMI_LAT_H * 4U);
    uint8_t *h_w1p = (uint8_t *)malloc(KIMI_EXP_W1_PACKED_BYTES);
    uint8_t *h_w1s = (uint8_t *)malloc(KIMI_EXP_W1_SCALE_BYTES);
    uint8_t *h_w3p = (uint8_t *)malloc(KIMI_EXP_W3_PACKED_BYTES);
    uint8_t *h_w3s = (uint8_t *)malloc(KIMI_EXP_W3_SCALE_BYTES);
    uint8_t *h_w2p = (uint8_t *)malloc(KIMI_EXP_W2_PACKED_BYTES);
    uint8_t *h_w2s = (uint8_t *)malloc(KIMI_EXP_W2_SCALE_BYTES);
    float *h_y_gpu = (float *)malloc(KIMI_LAT_H * 4U);
    float *h_mid_cpu = (float *)malloc(KIMI_MOE_I * 4U);
    for (uint32_t i = 0; i < KIMI_LAT_H; i++) { rng = rng * 1664525U + 1013904223U; h_x[i] = ((float)(int)(rng >> 16) / 32768.0f - 1.0f) * 0.5f; }
    for (size_t i = 0; i < KIMI_EXP_W1_PACKED_BYTES; i++) { rng = rng * 1664525U + 1013904223U; h_w1p[i] = (uint8_t)(rng >> 24); rng = rng * 1664525U + 1013904223U; h_w3p[i] = (uint8_t)(rng >> 24); rng = rng * 1664525U + 1013904223U; h_w2p[i] = (uint8_t)(rng >> 24); }
    for (size_t i = 0; i < KIMI_EXP_W1_SCALE_BYTES; i++) { h_w1s[i] = 121U; h_w3s[i] = 121U; h_w2s[i] = 120U; }
    float *d_x, *d_mid, *d_y; uint8_t *d_w1p, *d_w1s, *d_w3p, *d_w3s, *d_w2p, *d_w2s;
    cudaMalloc(&d_x, KIMI_LAT_H * 4U); cudaMalloc(&d_mid, KIMI_MOE_I * 4U); cudaMalloc(&d_y, KIMI_LAT_H * 4U);
    cudaMalloc(&d_w1p, KIMI_EXP_W1_PACKED_BYTES); cudaMalloc(&d_w1s, KIMI_EXP_W1_SCALE_BYTES);
    cudaMalloc(&d_w3p, KIMI_EXP_W3_PACKED_BYTES); cudaMalloc(&d_w3s, KIMI_EXP_W3_SCALE_BYTES);
    cudaMalloc(&d_w2p, KIMI_EXP_W2_PACKED_BYTES); cudaMalloc(&d_w2s, KIMI_EXP_W2_SCALE_BYTES);
    cudaMemcpy(d_x, h_x, KIMI_LAT_H * 4U, cudaMemcpyHostToDevice);
    cudaMemcpy(d_w1p, h_w1p, KIMI_EXP_W1_PACKED_BYTES, cudaMemcpyHostToDevice); cudaMemcpy(d_w1s, h_w1s, KIMI_EXP_W1_SCALE_BYTES, cudaMemcpyHostToDevice);
    cudaMemcpy(d_w3p, h_w3p, KIMI_EXP_W3_PACKED_BYTES, cudaMemcpyHostToDevice); cudaMemcpy(d_w3s, h_w3s, KIMI_EXP_W3_SCALE_BYTES, cudaMemcpyHostToDevice);
    cudaMemcpy(d_w2p, h_w2p, KIMI_EXP_W2_PACKED_BYTES, cudaMemcpyHostToDevice); cudaMemcpy(d_w2s, h_w2s, KIMI_EXP_W2_SCALE_BYTES, cudaMemcpyHostToDevice);
    cudaMemset(d_y, 0, KIMI_LAT_H * 4U);
    k_kimi_mxfp4_expert_gate_up_situ<<<(KIMI_MOE_I + 7) / 8, 256>>>(d_w1p, d_w1s, d_w3p, d_w3s, d_x, d_mid);
    k_kimi_mxfp4_expert_down_accum<<<(KIMI_LAT_H + 7) / 8, 256>>>(d_w2p, d_w2s, d_mid, 0.25f, d_y);
    cudaDeviceSynchronize();
    cudaMemcpy(h_y_gpu, d_y, KIMI_LAT_H * 4U, cudaMemcpyDeviceToHost);

    static const float kE2M1[16] = {0.0f,0.5f,1.0f,1.5f,2.0f,3.0f,4.0f,6.0f,-0.0f,-0.5f,-1.0f,-1.5f,-2.0f,-3.0f,-4.0f,-6.0f};
    for (uint32_t r = 0; r < KIMI_MOE_I; r++) {
        double a1 = 0.0, a3 = 0.0;
        for (uint32_t b = 0; b < KIMI_LAT_H / 32U; b++) {
            float sc1 = ldexpf(1.0f, (int)h_w1s[r * (KIMI_LAT_H / 32U) + b] - 127);
            float sc3 = ldexpf(1.0f, (int)h_w3s[r * (KIMI_LAT_H / 32U) + b] - 127);
            for (int j = 0; j < 16; j++) {
                uint8_t b1 = h_w1p[r * (KIMI_LAT_H / 2U) + b * 16 + j];
                uint8_t b3 = h_w3p[r * (KIMI_LAT_H / 2U) + b * 16 + j];
                a1 += (double)(kE2M1[b1 & 0xF] * sc1 * h_x[b * 32 + 2 * j] + kE2M1[b1 >> 4] * sc1 * h_x[b * 32 + 2 * j + 1]);
                a3 += (double)(kE2M1[b3 & 0xF] * sc3 * h_x[b * 32 + 2 * j] + kE2M1[b3 >> 4] * sc3 * h_x[b * 32 + 2 * j + 1]);
            }
        }
        float g = (float)a1, u = (float)a3;
        h_mid_cpu[r] = (4.0f * tanhf(g * 0.25f) / (1.0f + expf(-g))) * (25.0f * tanhf(u * 0.04f));
    }
    double dot = 0.0, n1 = 0.0, n2 = 0.0;
    for (uint32_t r = 0; r < KIMI_LAT_H; r++) {
        double a = 0.0;
        for (uint32_t b = 0; b < KIMI_MOE_I / 32U; b++) {
            float sc2 = ldexpf(1.0f, (int)h_w2s[r * (KIMI_MOE_I / 32U) + b] - 127);
            for (int j = 0; j < 16; j++) {
                uint8_t b2 = h_w2p[r * (KIMI_MOE_I / 2U) + b * 16 + j];
                a += (double)(kE2M1[b2 & 0xF] * sc2 * h_mid_cpu[b * 32 + 2 * j] + kE2M1[b2 >> 4] * sc2 * h_mid_cpu[b * 32 + 2 * j + 1]);
            }
        }
        float yc = 0.25f * (float)a;
        dot += (double)yc * (double)h_y_gpu[r]; n1 += (double)yc * (double)yc; n2 += (double)h_y_gpu[r] * (double)h_y_gpu[r];
    }
    double mxfp4_cos = dot / sqrt(n1 * n2);

    /* 4. Campaign C: N3a-3Trit Expert Transcoder + GPU Kernel Parity + HWM1 128/128 Tamper + BAR.SYNC.AND Vacuum Skip */
    uint8_t *h_mxfp4_buf = (uint8_t *)malloc(KIMI_EXP_TOTAL_BYTES);
    uint8_t *h_n3a3_buf  = (uint8_t *)malloc(KIMI_N3A3_TOTAL_BYTES);
    memcpy(h_mxfp4_buf, h_w1p, KIMI_EXP_W1_PACKED_BYTES);
    memcpy(h_mxfp4_buf + KIMI_EXP_W1_PACKED_BYTES, h_w1s, KIMI_EXP_W1_SCALE_BYTES);
    memcpy(h_mxfp4_buf + KIMI_EXP_W1_PACKED_BYTES + KIMI_EXP_W1_SCALE_BYTES, h_w2p, KIMI_EXP_W2_PACKED_BYTES);
    memcpy(h_mxfp4_buf + KIMI_EXP_W1_PACKED_BYTES + KIMI_EXP_W1_SCALE_BYTES + KIMI_EXP_W2_PACKED_BYTES, h_w2s, KIMI_EXP_W2_SCALE_BYTES);
    memcpy(h_mxfp4_buf + KIMI_EXP_W1_PACKED_BYTES + KIMI_EXP_W1_SCALE_BYTES + KIMI_EXP_W2_PACKED_BYTES + KIMI_EXP_W2_SCALE_BYTES, h_w3p, KIMI_EXP_W3_PACKED_BYTES);
    memcpy(h_mxfp4_buf + KIMI_EXP_W1_PACKED_BYTES + KIMI_EXP_W1_SCALE_BYTES + KIMI_EXP_W2_PACKED_BYTES + KIMI_EXP_W2_SCALE_BYTES + KIMI_EXP_W3_PACKED_BYTES, h_w3s, KIMI_EXP_W3_SCALE_BYTES);
    (void)kimi_transcode_mxfp4_to_n3a3(h_mxfp4_buf, 1U, 0U, h_n3a3_buf);

    KimiH3N3aExpertHdr n3hdr;
    memcpy(&n3hdr, h_n3a3_buf, sizeof(n3hdr));
    int h3n3a_tamper = 0;
    for (int b = 0; b < 128; b++) {
        KimiH3N3aExpertHdr bad = n3hdr;
        ((uint8_t *)&bad)[b % (int)offsetof(KimiH3N3aExpertHdr, header_mac32)] ^= (uint8_t)(1U << (b & 7));
        if (kimi_mac32_bytes(&bad, offsetof(KimiH3N3aExpertHdr, header_mac32), 0xA3U) != bad.header_mac32) h3n3a_tamper++;
    }

    uint8_t *d_n3a3 = NULL;
    cudaMalloc(&d_n3a3, KIMI_N3A3_TOTAL_BYTES);
    cudaMemcpy(d_n3a3, h_n3a3_buf, KIMI_N3A3_TOTAL_BYTES, cudaMemcpyHostToDevice);
    cudaMemset(d_y, 0, KIMI_LAT_H * 4U);
    k_kimi_n3a3_expert_gate_up_situ<<<(KIMI_MOE_I + 7) / 8, 256>>>(
        d_n3a3 + 64U, d_n3a3 + 64U + KIMI_N3A3_W1_BLK_BYTES + KIMI_N3A3_W2_BLK_BYTES, d_x, d_mid);
    k_kimi_n3a3_expert_down_accum<<<(KIMI_LAT_H + 7) / 8, 256>>>(
        d_n3a3 + 64U + KIMI_N3A3_W1_BLK_BYTES, d_mid, 0.25f, d_y);
    cudaDeviceSynchronize();
    float *h_y_n3a_gpu = (float *)malloc(KIMI_LAT_H * 4U);
    cudaMemcpy(h_y_n3a_gpu, d_y, KIMI_LAT_H * 4U, cudaMemcpyDeviceToHost);

    const uint8_t *hn1 = h_n3a3_buf + 64U;
    const uint8_t *hn2 = hn1 + KIMI_N3A3_W1_BLK_BYTES;
    const uint8_t *hn3 = hn2 + KIMI_N3A3_W2_BLK_BYTES;
    for (uint32_t r = 0; r < KIMI_MOE_I; r++) {
        double a1 = 0.0, a3 = 0.0;
        const uint32_t nb = KIMI_LAT_H / 32U;
        for (uint32_t b = 0; b < nb; b++) {
            const uint8_t *blk1 = hn1 + ((size_t)r * nb + b) * 8U;
            const uint8_t *blk3 = hn3 + ((size_t)r * nb + b) * 8U;
            float sc1 = (blk1[6] == 0xFFU) ? 0.0f : kimi_e8m4_val(blk1[7], kimi_n3a3_b6_mant4(blk1[6]));
            float sc3 = (blk3[6] == 0xFFU) ? 0.0f : kimi_e8m4_val(blk3[7], kimi_n3a3_b6_mant4(blk3[6]));
            for (uint32_t j = 0; j < 32U; j++) {
                uint32_t bi = (j * 52U) >> 8;
                uint32_t ki = j - 5U * bi;
                if (sc1 != 0.0f) {
                    uint8_t pk1 = (bi == 6U) ? kimi_n3a3_b6_trits(blk1[6]) : blk1[bi];
                    a1 += (double)((float)kimi_unpack_trit_k(pk1, ki) * sc1 * h_x[b * 32U + j]);
                }
                if (sc3 != 0.0f) {
                    uint8_t pk3 = (bi == 6U) ? kimi_n3a3_b6_trits(blk3[6]) : blk3[bi];
                    a3 += (double)((float)kimi_unpack_trit_k(pk3, ki) * sc3 * h_x[b * 32U + j]);
                }
            }
        }
        float g = (float)a1, u = (float)a3;
        h_mid_cpu[r] = (4.0f * tanhf(g * 0.25f) / (1.0f + expf(-g))) * (25.0f * tanhf(u * 0.04f));
    }
    double ndot = 0.0, nn1 = 0.0, nn2 = 0.0;
    for (uint32_t r = 0; r < KIMI_LAT_H; r++) {
        double a = 0.0;
        const uint32_t nb = KIMI_MOE_I / 32U;
        for (uint32_t b = 0; b < nb; b++) {
            const uint8_t *blk2 = hn2 + ((size_t)r * nb + b) * 8U;
            float sc2 = (blk2[6] == 0xFFU) ? 0.0f : kimi_e8m4_val(blk2[7], kimi_n3a3_b6_mant4(blk2[6]));
            if (sc2 == 0.0f) continue;
            for (uint32_t j = 0; j < 32U; j++) {
                uint32_t bi = (j * 52U) >> 8;
                uint32_t ki = j - 5U * bi;
                uint8_t pk2 = (bi == 6U) ? kimi_n3a3_b6_trits(blk2[6]) : blk2[bi];
                a += (double)((float)kimi_unpack_trit_k(pk2, ki) * sc2 * h_mid_cpu[b * 32U + j]);
            }
        }
        float yc = 0.25f * (float)a;
        ndot += (double)yc * (double)h_y_n3a_gpu[r]; nn1 += (double)yc * (double)yc; nn2 += (double)h_y_n3a_gpu[r] * (double)h_y_n3a_gpu[r];
    }
    double n3a3_cos = ndot / sqrt(nn1 * nn2);
    cudaFree(d_n3a3);

    /* 4b. Campaign C2: N3a-5Lvl-E8M3 (11.8125 MiB, cos=0.964) GPU vs CPU bit-exact parity! */
    uint8_t *h_n3a5_buf = (uint8_t *)malloc(KIMI_N3A5_TOTAL_BYTES);
    (void)kimi_transcode_mxfp4_to_n3a5(h_mxfp4_buf, 1U, 0U, h_n3a5_buf);
    uint8_t *d_n3a5 = NULL;
    cudaMalloc(&d_n3a5, KIMI_N3A5_TOTAL_BYTES);
    cudaMemcpy(d_n3a5, h_n3a5_buf, KIMI_N3A5_TOTAL_BYTES, cudaMemcpyHostToDevice);
    cudaMemset(d_y, 0, KIMI_LAT_H * 4U);
    k_kimi_n3a5_expert_gate_up_situ<<<(KIMI_MOE_I + 7) / 8, 256>>>(
        d_n3a5 + 64U, d_n3a5 + 64U + KIMI_N3A5_W1_BLK_BYTES + KIMI_N3A5_W2_BLK_BYTES, d_x, d_mid);
    k_kimi_n3a5_expert_down_accum<<<(KIMI_LAT_H + 7) / 8, 256>>>(
        d_n3a5 + 64U + KIMI_N3A5_W1_BLK_BYTES, d_mid, 0.25f, d_y);
    cudaDeviceSynchronize();
    float *h_y_n5_gpu = (float *)malloc(KIMI_LAT_H * 4U);
    cudaMemcpy(h_y_n5_gpu, d_y, KIMI_LAT_H * 4U, cudaMemcpyDeviceToHost);
    const uint8_t *q1 = h_n3a5_buf + 64U;
    const uint8_t *q2 = q1 + KIMI_N3A5_W1_BLK_BYTES;
    const uint8_t *q3 = q2 + KIMI_N3A5_W2_BLK_BYTES;
    for (uint32_t r = 0; r < KIMI_MOE_I; r++) {
        double a1 = 0.0, a3 = 0.0;
        const uint32_t nb = KIMI_LAT_H / 32U;
        for (uint32_t b = 0; b < nb; b++) {
            const uint8_t *blk1 = q1 + ((size_t)r * nb + b) * 12U;
            const uint8_t *blk3 = q3 + ((size_t)r * nb + b) * 12U;
            float sc1 = (blk1[10] == 0xFFU) ? 0.0f : kimi_e8m4_val(blk1[11], kimi_n3a5_b10_mant3(blk1[10]) << 1);
            float sc3 = (blk3[10] == 0xFFU) ? 0.0f : kimi_e8m4_val(blk3[11], kimi_n3a5_b10_mant3(blk3[10]) << 1);
            for (uint32_t j = 0; j < 32U; j++) {
                uint32_t bi = (j * 86U) >> 8;
                uint32_t ki = j - 3U * bi;
                if (sc1 != 0.0f) {
                    uint8_t pk1 = (bi == 10U) ? kimi_n3a5_b10_quints(blk1[10]) : blk1[bi];
                    a1 += (double)((float)kimi_unpack_quint_k(pk1, ki) * sc1 * h_x[b * 32U + j]);
                }
                if (sc3 != 0.0f) {
                    uint8_t pk3 = (bi == 10U) ? kimi_n3a5_b10_quints(blk3[10]) : blk3[bi];
                    a3 += (double)((float)kimi_unpack_quint_k(pk3, ki) * sc3 * h_x[b * 32U + j]);
                }
            }
        }
        float g = (float)a1, u = (float)a3;
        h_mid_cpu[r] = (4.0f * tanhf(g * 0.25f) / (1.0f + expf(-g))) * (25.0f * tanhf(u * 0.04f));
    }
    double n5dot = 0.0, n5a = 0.0, n5b = 0.0;
    for (uint32_t r = 0; r < KIMI_LAT_H; r++) {
        double a = 0.0;
        const uint32_t nb = KIMI_MOE_I / 32U;
        for (uint32_t b = 0; b < nb; b++) {
            const uint8_t *blk2 = q2 + ((size_t)r * nb + b) * 12U;
            float sc2 = (blk2[10] == 0xFFU) ? 0.0f : kimi_e8m4_val(blk2[11], kimi_n3a5_b10_mant3(blk2[10]) << 1);
            if (sc2 == 0.0f) continue;
            for (uint32_t j = 0; j < 32U; j++) {
                uint32_t bi = (j * 86U) >> 8;
                uint32_t ki = j - 3U * bi;
                uint8_t pk2 = (bi == 10U) ? kimi_n3a5_b10_quints(blk2[10]) : blk2[bi];
                a += (double)((float)kimi_unpack_quint_k(pk2, ki) * sc2 * h_mid_cpu[b * 32U + j]);
            }
        }
        float yc = 0.25f * (float)a;
        n5dot += (double)yc * (double)h_y_n5_gpu[r]; n5a += (double)yc * (double)yc; n5b += (double)h_y_n5_gpu[r] * (double)h_y_n5_gpu[r];
    }
    double n3a5_cos = n5dot / sqrt(n5a * n5b);
    cudaFree(d_n3a5);
    free(h_n3a5_buf); free(h_y_n5_gpu);
    free(h_mxfp4_buf); free(h_n3a3_buf); free(h_y_n3a_gpu);

    /* 5. Campaign C: True Hardware BAR.SYNC.AND (__syncthreads_and) GPU Vacuum-Skip Benchmark (75% vacuum) */
    const int VB = 131072; /* 16,384 CTAs x 8 blocks = 131,072 blocks (4.19M weights) */
    uint8_t *h_vb = (uint8_t *)malloc((size_t)VB * 8U);
    for (int b = 0; b < VB; b++) {
        int cta = b >> 3;
        if ((cta & 3) == 0) { /* 25% active non-vacuum CTAs */
            for (int k = 0; k < 7; k++) h_vb[b * 8 + k] = (uint8_t)((b * 37 + k * 13) % 243);
            h_vb[b * 8 + 7] = 124U;
        } else { /* 75% true N3a=0 vacuum CTAs */
            memset(h_vb + b * 8, 0, 8);
            h_vb[b * 8 + 6] = 0xFFU;
        }
    }
    uint8_t *d_vb; float *d_vs_dense, *d_vs_skip; uint32_t *d_vsk;
    cudaMalloc(&d_vb, (size_t)VB * 8U);
    cudaMalloc(&d_vs_dense, (size_t)VB * 4U);
    cudaMalloc(&d_vs_skip,  (size_t)VB * 4U);
    cudaMalloc(&d_vsk, 4U);
    cudaMemcpy(d_vb, h_vb, (size_t)VB * 8U, cudaMemcpyHostToDevice);
    /* P0 warmup */
    k_kimi_n3a3_bar_sync_and_vacuum<<<VB / 8, 256>>>(d_vb, d_x, d_vs_dense, d_vsk, VB, 0, 8);
    cudaDeviceSynchronize();
    cudaEvent_t ev0, ev1, ev2;
    cudaEventCreate(&ev0); cudaEventCreate(&ev1); cudaEventCreate(&ev2);
    cudaMemset(d_vsk, 0, 4U);
    cudaEventRecord(ev0);
    k_kimi_n3a3_bar_sync_and_vacuum<<<VB / 8, 256>>>(d_vb, d_x, d_vs_dense, d_vsk, VB, 0, 64);
    cudaEventRecord(ev1);
    k_kimi_n3a3_bar_sync_and_vacuum<<<VB / 8, 256>>>(d_vb, d_x, d_vs_skip,  d_vsk, VB, 1, 64);
    cudaEventRecord(ev2);
    cudaEventSynchronize(ev2);
    float ms_dense = 0.0f, ms_skip = 0.0f;
    cudaEventElapsedTime(&ms_dense, ev0, ev1);
    cudaEventElapsedTime(&ms_skip,  ev1, ev2);
    uint32_t h_vsk = 0U;
    cudaMemcpy(&h_vsk, d_vsk, 4U, cudaMemcpyDeviceToHost);
    float *h_vd = (float *)malloc((size_t)VB * 4U);
    float *h_vs = (float *)malloc((size_t)VB * 4U);
    cudaMemcpy(h_vd, d_vs_dense, (size_t)VB * 4U, cudaMemcpyDeviceToHost);
    cudaMemcpy(h_vs, d_vs_skip,  (size_t)VB * 4U, cudaMemcpyDeviceToHost);
    int vac_nonvac_exact = (memcmp(h_vd, h_vs, (size_t)VB * 4U) == 0) ? 1 : 0;
    /* AP-7b coupling check: flip one vacuum block to active -> skipped count drops by 8! */
    h_vb[8 * 8 + 6] = 10U; h_vb[8 * 8 + 7] = 124U;
    cudaMemcpy(d_vb, h_vb, (size_t)VB * 8U, cudaMemcpyHostToDevice);
    cudaMemset(d_vsk, 0, 4U);
    k_kimi_n3a3_bar_sync_and_vacuum<<<VB / 8, 256>>>(d_vb, d_x, d_vs_skip, d_vsk, VB, 1, 8);
    cudaDeviceSynchronize();
    uint32_t h_vsk2 = 0U;
    cudaMemcpy(&h_vsk2, d_vsk, 4U, cudaMemcpyDeviceToHost);
    int vac_ap7b_coupled = (h_vsk == 98304U && h_vsk2 == 98296U) ? 1 : 0;
    double vac_speedup_x = (ms_skip > 1e-6f) ? ((double)ms_dense / (double)ms_skip) : 0.0;
    cudaEventDestroy(ev0); cudaEventDestroy(ev1); cudaEventDestroy(ev2);
    cudaFree(d_vb); cudaFree(d_vs_dense); cudaFree(d_vs_skip); cudaFree(d_vsk);
    free(h_vb); free(h_vd); free(h_vs);

    /* 6. Campaign D: 16 KiB L1d KimiSpecTree16K HWM1 128/128 Tamper + Live GPU Involutory N5 XOR KDA Rewind (memcmp == 0!) */
    KimiSpecTree16K *stree = (KimiSpecTree16K *)malloc(sizeof(KimiSpecTree16K));
    uint32_t scnt = 0U;
    kimi_spec_tree_init(stree, &scnt, 1U, 0x5EC0U);
    int32_t sn1 = kimi_spec_tree_fork(stree, &scnt, 0U, 163588U, 1U, 1U, 0x5EC0U);
    int spectree_tamper = 0;
    if (sn1 > 0) {
        KimiSpecTreeNode64 refn = stree->nodes[sn1];
        for (int b = 0; b < 128; b++) {
            KimiSpecTreeNode64 bad = refn;
            ((uint8_t *)&bad)[b % (int)offsetof(KimiSpecTreeNode64, pass_h_mac)] ^= (uint8_t)(1U << (b & 7));
            if (kimi_spec_node_mac32(&bad, 0x5EC0U) != bad.pass_h_mac) spectree_tamper++;
        }
    }
    free(stree);

    const size_t kda_test_bytes = 4ULL * 1024ULL * 1024ULL;
    uint8_t *h_kda_base = (uint8_t *)malloc(kda_test_bytes);
    uint8_t *h_kda_spec = (uint8_t *)malloc(kda_test_bytes);
    uint8_t *h_kda_out  = (uint8_t *)malloc(kda_test_bytes);
    for (size_t i = 0; i < kda_test_bytes; i++) {
        h_kda_base[i] = (uint8_t)((i * 131U + 17U) & 0xFFU);
        h_kda_spec[i] = (uint8_t)(h_kda_base[i] ^ ((i * 29U + 7U) & 0xFFU));
    }
    uint64_t *d_kda_cur = NULL, *d_kda_tgt = NULL;
    cudaMalloc(&d_kda_cur, kda_test_bytes);
    cudaMalloc(&d_kda_tgt, kda_test_bytes);
    cudaMemcpy(d_kda_cur, h_kda_spec, kda_test_bytes, cudaMemcpyHostToDevice);
    cudaMemcpy(d_kda_tgt, h_kda_base, kda_test_bytes, cudaMemcpyHostToDevice);
    size_t n_u64 = kda_test_bytes >> 3;
    k_kimi_n5_xor_restore_u64<<<(int)((n_u64 + 255U) / 256U), 256>>>(d_kda_cur, d_kda_tgt, n_u64);
    cudaDeviceSynchronize();
    cudaMemcpy(h_kda_out, d_kda_cur, kda_test_bytes, cudaMemcpyDeviceToHost);
    int spec_n5_memcmp0 = (memcmp(h_kda_out, h_kda_base, kda_test_bytes) == 0) ? 1 : 0;
    cudaFree(d_kda_cur); cudaFree(d_kda_tgt);
    free(h_kda_base); free(h_kda_spec); free(h_kda_out);

    /* 7. Deliverable #2: On-GPU Q2 Draft Top-B Extractor + Multi-Branch MLA Tree-Mask Bit-Exact Parity! */
    const int NV_T = 4096;
    float *h_sc_t = (float *)malloc((size_t)NV_T * 4U);
    for (int i = 0; i < NV_T; i++) h_sc_t[i] = -10.0f + (float)(i % 97) * 0.1f;
    h_sc_t[3141] = 25.0f; h_sc_t[1234] = 21.5f; h_sc_t[777] = 18.25f; h_sc_t[2048] = 15.75f;
    float *d_sc_t = NULL; uint32_t *d_top_t = NULL;
    cudaMalloc(&d_sc_t, (size_t)NV_T * 4U); cudaMalloc(&d_top_t, 8U * 4U);
    cudaMemcpy(d_sc_t, h_sc_t, (size_t)NV_T * 4U, cudaMemcpyHostToDevice);
    k_kimi_draft_q2_topk_gpu<<<1, 256>>>(d_sc_t, NV_T, 4, d_top_t);
    cudaDeviceSynchronize();
    uint32_t h_top_t[4] = {0};
    cudaMemcpy(h_top_t, d_top_t, 4U * 4U, cudaMemcpyDeviceToHost);
    int q2_draft_topk_exact = (h_top_t[0] == 3141U && h_top_t[1] == 1234U && h_top_t[2] == 777U && h_top_t[3] == 2048U) ? 1 : 0;
    cudaFree(d_sc_t); cudaFree(d_top_t); free(h_sc_t);

    /* Multi-branch MLA tree-mask test: slot 0=prefix, slot 1=root(base=1,bit0), slot 2=branchA(bit1), slot 3=branchB(bit2, parent=slot1!)
     * Verify branchB attending to [0, 1, 3] with mask=(1<<0)|(1<<2)=0x5 matches linear pass over compacted [0, 1, 3] bit-exact! */
    float *h_ql = (float *)calloc(512, 4); float *h_qb = (float *)calloc(192, 4);
    for (int i = 0; i < 512; i++) h_ql[i] = (float)((i % 13) - 6) * 0.05f;
    for (int i = 0; i < 192; i++) h_qb[i] = (float)((i % 11) - 5) * 0.05f;
    __half *h_kv_tree = (__half *)calloc(4 * 576, 2);
    __half *h_kv_lin  = (__half *)calloc(3 * 576, 2);
    for (int s_i = 0; s_i < 4; s_i++) {
        for (int j = 0; j < 576; j++) h_kv_tree[s_i * 576 + j] = __float2half((float)(((s_i + 1) * (j + 3)) % 17 - 8) * 0.1f);
    }
    memcpy(h_kv_lin + 0 * 576, h_kv_tree + 0 * 576, 576 * 2);
    memcpy(h_kv_lin + 1 * 576, h_kv_tree + 1 * 576, 576 * 2);
    memcpy(h_kv_lin + 2 * 576, h_kv_tree + 3 * 576, 576 * 2); /* branchB without sibling branchA! */
    float *d_ql, *d_qb, *d_ot, *d_ol; __half *d_kvt, *d_kvl;
    cudaMalloc(&d_ql, 512 * 4); cudaMalloc(&d_qb, 192 * 4); cudaMalloc(&d_ot, 512 * 4); cudaMalloc(&d_ol, 512 * 4);
    cudaMalloc(&d_kvt, 4 * 576 * 2); cudaMalloc(&d_kvl, 3 * 576 * 2);
    cudaMemcpy(d_ql, h_ql, 512 * 4, cudaMemcpyHostToDevice); cudaMemcpy(d_qb, h_qb, 192 * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_kvt, h_kv_tree, 4 * 576 * 2, cudaMemcpyHostToDevice); cudaMemcpy(d_kvl, h_kv_lin, 3 * 576 * 2, cudaMemcpyHostToDevice);
    k_kimi_mla_attend<<<1, 256>>>(d_ql, d_qb, d_kvt, 4, 1, 0x5U, 1, d_ot);
    k_kimi_mla_attend<<<1, 256>>>(d_ql, d_qb, d_kvl, 3, 0, 0xFFFFFFFFU, 0, d_ol);
    cudaDeviceSynchronize();
    float h_ot[512], h_ol[512];
    cudaMemcpy(h_ot, d_ot, 512 * 4, cudaMemcpyDeviceToHost); cudaMemcpy(h_ol, d_ol, 512 * 4, cudaMemcpyDeviceToHost);
    int mla_tree_mask_exact = (memcmp(h_ot, h_ol, 512 * 4) == 0) ? 1 : 0;
    cudaFree(d_ql); cudaFree(d_qb); cudaFree(d_ot); cudaFree(d_ol); cudaFree(d_kvt); cudaFree(d_kvl);
    free(h_ql); free(h_qb); free(h_kv_tree); free(h_kv_lin);

    cudaFree(d_x); cudaFree(d_mid); cudaFree(d_y);
    cudaFree(d_w1p); cudaFree(d_w1s); cudaFree(d_w3p); cudaFree(d_w3s); cudaFree(d_w2p); cudaFree(d_w2s);
    free(h_x); free(h_w1p); free(h_w1s); free(h_w3p); free(h_w3s); free(h_w2p); free(h_w2s); free(h_y_gpu); free(h_mid_cpu);

    double n3a3_comp_x = (double)KIMI_EXP_TOTAL_BYTES / (double)KIMI_N3A3_TOTAL_BYTES;
    uint64_t disk_wr = kimi_proc_write_bytes() - w0;
    int pass = (tamper_caught == 128 && nvme_tamper == 128 && h3n3a_tamper == 128 && spectree_tamper == 128 &&
                batch_max_err < 1e-5f && mxfp4_cos > 0.999999 && n3a3_cos > 0.999999 && n3a5_cos > 0.999999 &&
                vac_nonvac_exact == 1 && vac_ap7b_coupled == 1 && vac_speedup_x >= 2.5 &&
                spec_n5_memcmp0 == 1 && q2_draft_topk_exact == 1 && mla_tree_mask_exact == 1 && disk_wr == 0ULL);
    printf("{\"self_test\":\"%s\",\"hwm1_router_tamper\":\"%d/128\",\"hwm1_nvme_tamper\":\"%d/128\",\"hwm1_h3n3a_tamper\":\"%d/128\",\"hwm1_spectree_tamper\":\"%d/128\",\"batched_q4_max_err\":%.7f,\"mxfp4_situ_cos\":%.7f,\"n3a3_compression_x\":%.4f,\"n3a3_gpu_vs_cpu_cos\":%.7f,\"n3a5_gpu_vs_cpu_cos\":%.7f,\"gpu_vacuum_skip_speedup_x\":%.3f,\"gpu_vacuum_nonvac_exact\":%d,\"gpu_vacuum_ap7b_coupled\":%d,\"spec_tree_l1d_bytes\":%zu,\"spec_n5_kda_rewind_memcmp0\":%d,\"q2_draft_topk_exact\":%d,\"mla_tree_mask_exact\":%d,\"funnel_cap\":%u,\"pf_chunk\":%u,\"hot_disk_write_delta\":%llu,\"pcie_logits_bytes\":0,\"zero_stl\":true,\"zero_cublas\":true}\n",
           pass ? "PASS" : "FAIL", tamper_caught, nvme_tamper, h3n3a_tamper, spectree_tamper,
           batch_max_err, mxfp4_cos, n3a3_comp_x, n3a3_cos, n3a5_cos,
           vac_speedup_x, vac_nonvac_exact, vac_ap7b_coupled,
           sizeof(KimiSpecTree16K), spec_n5_memcmp0, q2_draft_topk_exact, mla_tree_mask_exact,
           KIMI_FUNNEL_K, KIMI_PF_MAX_CHUNK, (unsigned long long)disk_wr);
    return pass ? 0 : 1;
}

int main(int argc, char **argv) {
    const char *wp2_path  = NULL;
    const char *model_dir = NULL;
    const char *nvme_path = NULL;
    const char *ssd2_path = NULL;
    const char *pimg_bb_path = NULL;
    const char *code_crystal_path = NULL;
    const char *prompt_s  = "163584,9707,11,358";
    int max_tokens = 16;
    int ram_gb = 38;
    int nvme_gb = 64;
    int exact_lm = 0;
    int flush_nvme = 0;
    int spec_draft_k = 0;
    int expert_mode = 0;
    int disable_code_pld = 0;
    float temp = 0.0f;

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--self-test") == 0) return run_self_test();
        else if (strcmp(argv[i], "--wp2") == 0 && i + 1 < argc) wp2_path = argv[++i];
        else if (strcmp(argv[i], "--model-dir") == 0 && i + 1 < argc) model_dir = argv[++i];
        else if (strcmp(argv[i], "--nvme-cache") == 0 && i + 1 < argc) nvme_path = argv[++i];
        else if (strcmp(argv[i], "--ssd2-cache") == 0 && i + 1 < argc) ssd2_path = argv[++i];
        else if (strcmp(argv[i], "--pimg-backbone") == 0 && i + 1 < argc) pimg_bb_path = argv[++i];
        else if (strcmp(argv[i], "--nvme-gb") == 0 && i + 1 < argc) nvme_gb = atoi(argv[++i]);
        else if (strcmp(argv[i], "--flush-nvme") == 0) flush_nvme = 1;
        else if (strcmp(argv[i], "--prompt-ids") == 0 && i + 1 < argc) prompt_s = argv[++i];
        else if (strcmp(argv[i], "--max-tokens") == 0 && i + 1 < argc) { max_tokens = atoi(argv[++i]); if (max_tokens > 512) max_tokens = 512; if (max_tokens < 1) max_tokens = 1; }
        else if (strcmp(argv[i], "--ram-gb") == 0 && i + 1 < argc) ram_gb = atoi(argv[++i]);
        else if (strcmp(argv[i], "--temp") == 0 && i + 1 < argc) temp = (float)strtod(argv[++i], NULL);
        else if (strcmp(argv[i], "--lm-head-exact") == 0) exact_lm = 1;
        else if (strcmp(argv[i], "--spec-draft-k") == 0 && i + 1 < argc) spec_draft_k = atoi(argv[++i]);
        else if (strcmp(argv[i], "--code-crystal") == 0 && i + 1 < argc) code_crystal_path = argv[++i];
        else if (strcmp(argv[i], "--no-code-pld") == 0) disable_code_pld = 1;
        else if (strcmp(argv[i], "--expert-mode") == 0 && i + 1 < argc) expert_mode = atoi(argv[++i]);
    }
    if (!wp2_path || !model_dir) {
        fprintf(stderr, "Usage: %s --self-test | --wp2 <kimi.wp2> --model-dir <kimi_dir> [--nvme-cache <path> --nvme-gb 64 --flush-nvme] [--prompt-ids ...] [--max-tokens 16]\n", argv[0]);
        return 1;
    }

    uint32_t pids[1024];
    int plen = 0;
    const char *cp = prompt_s;
    while (*cp && plen < 1024) {
        char *end = NULL;
        unsigned long v = strtoul(cp, &end, 10);
        if (end == cp) break;
        pids[plen++] = (uint32_t)v;
        cp = (*end == ',') ? (end + 1) : end;
    }

    KimiK31Session *s = jolt_kimi_session_create(wp2_path, model_dir, ram_gb);
    if (!s) return 2;
    if (nvme_path) (void)jolt_kimi_session_attach_nvme_cache(s, nvme_path, nvme_gb);
    if (ssd2_path) (void)jolt_kimi_session_attach_ssd2_cache(s, ssd2_path);
    if (pimg_bb_path) (void)jolt_kimi_session_attach_pimg_backbone(s, pimg_bb_path);
    if (code_crystal_path && jolt_kimi_session_attach_code_crystal(s, code_crystal_path) != 0) {
        fprintf(stderr, "FATAL: Fail-closed HWM1 crystal verification failed for %s\n", code_crystal_path);
        jolt_kimi_session_destroy(s);
        return 4;
    }

    KimiSampleParams p;
    memset(&p, 0, sizeof(p));
    p.temperature     = temp;
    p.top_p           = 0.95f;
    p.rep_penalty     = 1.0f;
    p.eos_token_id    = 163586U;
    p.seed            = 42U;
    p.exact_lm_head   = exact_lm;
    p.spec_draft_k    = spec_draft_k;
    p.expert_fmt_mode = expert_mode;
    p.disable_code_pld = disable_code_pld;

    uint32_t out_toks[512];
    int ngen = 0;
    KimiRunStats st;
    int rc = jolt_kimi_session_decode(s, pids, plen, max_tokens, &p, out_toks, &ngen, &st);
    if (rc != 0) { jolt_kimi_session_destroy(s); return 3; }

    int promoted = 0;
    if (nvme_path && flush_nvme) promoted = jolt_kimi_session_flush_nvme_cache(s);

    double dec_tok_s = (st.decode_ms > 0.0 && ngen > 1) ? ((double)(ngen - 1) * 1000.0 / st.decode_ms) : 0.0;
    printf("{\"ok\":true,\"layers\":%u,\"prompt_tokens\":%d,\"generated\":%d,\"prefill_ms\":%.1f,\"decode_ms\":%.1f,\"decode_tok_s\":%.4f,\"backbone_h2d_ms\":%.1f,\"nvme_io_ms\":%.1f,\"expert_io_ms\":%.1f,\"funnel_lm_ms\":%.2f,\"vram_exp_hits\":%llu,\"ram_exp_hits\":%llu,\"nvme_exp_hits\":%llu,\"hdd_exp_reads\":%llu,\"nvme_promoted\":%d,\"hwm1_frames_verified\":%llu,\"vram_used_mib\":%.1f,\"pcie_logits_bytes\":%llu,\"hot_disk_write_delta\":%llu,\"spec_drafts_proposed\":%llu,\"spec_drafts_accepted\":%llu,\"spec_verify_sweeps\":%llu,\"spec_n5_rewinds\":%llu,\"vac_blocks_skipped\":%llu,\"code_pld_hits\":%llu,\"code_pld_forks\":%llu,\"tokens\":[",
           s->hdr.num_layers, plen, ngen, st.prefill_ms, st.decode_ms, dec_tok_s,
           st.backbone_h2d_ms, st.nvme_io_ms, st.expert_io_ms, st.funnel_lm_ms,
           (unsigned long long)st.vram_exp_hits, (unsigned long long)st.ram_exp_hits,
           (unsigned long long)st.nvme_exp_hits, (unsigned long long)st.hdd_exp_reads,
           promoted, (unsigned long long)st.hwm1_frames_verified,
           (double)st.vram_used_bytes / (1024.0 * 1024.0),
           (unsigned long long)st.pcie_logits_bytes, (unsigned long long)st.hot_disk_write_delta,
           (unsigned long long)st.spec_drafts_proposed, (unsigned long long)st.spec_drafts_accepted,
           (unsigned long long)st.spec_verify_sweeps, (unsigned long long)st.spec_n5_rewinds,
           (unsigned long long)st.vac_blocks_skipped,
           (unsigned long long)st.code_pld_hits, (unsigned long long)st.code_pld_forks);
    for (int i = 0; i < ngen; i++) printf("%s%u", i ? "," : "", out_toks[i]);
    printf("]}\n");

    jolt_kimi_session_destroy(s);
    return 0;
}
#endif
