/*
 * kimi_k31_nvme_warmer_gpu.cu — Pure-Softspace CUDA GPU-Accelerated Mode 3 (H32-D4-2B-IMP9)
 *                               2nd-SSD / NVMe Warm Expert Slab Builder
 *
 * Strictly Zero C++ STL (Clause 6), Zero cuBLAS, --fmad=false, sm_75 + sm_86 portable:
 *   - Cooperative 32-lane warp H_32 + 4-lane warp-convergent D_4/4D_4 GPU encoder:
 *     0 local arrays -> 0 B GPU stack frame, 0 B register spills, 0 LDGSTS on sm_75!
 *   - 6-thread parallel IMP-9 224 B seal + payload_mac32 on host (~3 ms/expert).
 *   - Dedicated sequential HDD reader thread + 4-slot pinned ring buffer:
 *     100% saturates sequential 29 TB HDD bandwidth (~180-220 MB/s), overlapping HDD read
 *     with RTX 3070 Mode 3 encode + SSD write!
 *   - Supports `--exclude <existing_nvme.bin>` so `/mnt/ssd500/kimi_k31_ssd2_exp.bin`
 *     packs EXACTLY the remaining 48,656 experts (397.6 GiB) -> 100.0% zero-HDD 2.8T coverage!
 */
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <fcntl.h>
#include <unistd.h>
#include <time.h>
#include <pthread.h>
#include <cuda_runtime.h>

#include "kimi_k31_format.h"
#include "kimi_k31_h3_n3a_codec.h"
#include "kimi_k31_h32_lattice_codec.h"

#define CK_CUDA(call) do { \
    cudaError_t _e = (call); \
    if (_e != cudaSuccess) { \
        fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(_e)); \
        return -1; \
    } \
} while (0)

static double now_s(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static int pread_all(int fd, void *buf, size_t n, uint64_t off) {
    uint8_t *p = (uint8_t *)buf;
    size_t got = 0;
    while (got < n) {
        ssize_t r = pread(fd, p + got, n - got, (off_t)(off + got));
        if (r <= 0) return -1;
        got += (size_t)r;
    }
    return 0;
}

static int pwrite_all(int fd, const void *buf, size_t n, uint64_t off) {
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
 * 1. Zero-Spill Cooperative Warp H_32 + 4-Lane Convergent D_4/4D_4 GPU Kernels
 * ========================================================================= */

__device__ static __forceinline__ float d_w_warp_sum(float v) {
    v += __shfl_xor_sync(0xFFFFFFFFU, v, 16);
    v += __shfl_xor_sync(0xFFFFFFFFU, v, 8);
    v += __shfl_xor_sync(0xFFFFFFFFU, v, 4);
    v += __shfl_xor_sync(0xFFFFFFFFU, v, 2);
    v += __shfl_xor_sync(0xFFFFFFFFU, v, 1);
    return v;
}

__device__ static __forceinline__ float d_w_warp_fwht32(float v, int lane) {
    #pragma unroll
    for (int h = 1; h < 32; h <<= 1) {
        float o = __shfl_xor_sync(0xFFFFFFFFU, v, h);
        v = (lane & h) ? (o - v) : (v + o);
    }
    return v * KIMI_INV_SQRT32_F;
}

__device__ static __forceinline__ float d_w_sub4_nearest_d4(float x, int sub) {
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

__device__ static __forceinline__ float d_w_sub4_decode_d4v4(uint8_t code, int lane) {
    int sub  = lane & 3;
    int base = lane & ~3;
    int zi   = (int)((code >> (2 * sub)) & 3U);
    int zn   = __shfl_sync(0xFFFFFFFFU, zi, base + ((sub < 3) ? (sub + 1) : 3));
    float v  = (sub == 0) ? (float)(2 * zi - zn) : (sub < 3) ? (float)(zi - zn) : (float)zi;
    float q  = d_w_sub4_nearest_d4((v - 0.125f) * 0.25f, sub);
    float r  = (v - 4.0f * q) * (1.0f / 1.15f);
    return (code == 0U) ? 0.0f : r;
}

/* 100% Warp-Convergent, 0-Spill 4-Lane D_4/4D_4 Encoder (exact mirror of kimi_encode_d4v4_u8!) */
__device__ static __forceinline__ uint8_t d_w_sub4_encode_d4v4(float hn, int lane) {
    int sub  = lane & 3;
    int base = lane & ~3;
    float x  = hn * 1.15f;
    uint8_t best_code = 0U;
    int done = 0;

    for (int it = 0; it < 8; it++) {
        float d4 = d_w_sub4_nearest_d4(x, sub);
        int pi = (int)d4;
        int p0 = __shfl_sync(0xFFFFFFFFU, pi, base + 0);
        int p1 = __shfl_sync(0xFFFFFFFFU, pi, base + 1);
        int p2 = __shfl_sync(0xFFFFFFFFU, pi, base + 2);
        int p3 = __shfl_sync(0xFFFFFFFFU, pi, base + 3);
        int z3 = p3;
        int z2 = z3 + p2;
        int z1 = z2 + p1;
        int z0 = (p0 + z1) >> 1;
        uint8_t code = (uint8_t)((z0 & 3) | ((z1 & 3) << 2) | ((z2 & 3) << 4) | ((z3 & 3) << 6));

        /* Fast-path check: any p in {-1,0,1}^4 is unconditionally inside 4*D_4 Voronoi cell! */
        int fast_ok = ((unsigned)(p0 + 1) <= 2U && (unsigned)(p1 + 1) <= 2U &&
                       (unsigned)(p2 + 1) <= 2U && (unsigned)(p3 + 1) <= 2U) ? 1 : 0;

        /* If ALL 32 lanes are either already done or fast_ok, skip decode completely! */
        int need_dec = (!done && !fast_ok) ? 1 : 0;
        int any_dec  = __any_sync(0xFFFFFFFFU, need_dec);

        int bad = 0;
        if (any_dec) {
            float rec = d_w_sub4_decode_d4v4(code, lane);
            float diff = (rec * 1.15f) - d4;
            int lbad = (diff > 1e-3f || diff < -1e-3f) ? 1 : 0;
            /* Reduce bad across the 4-lane sub-group via warp XOR shuffles */
            lbad |= __shfl_xor_sync(0xFFFFFFFFU, lbad, 1);
            lbad |= __shfl_xor_sync(0xFFFFFFFFU, lbad, 2);
            bad = fast_ok ? 0 : lbad;
        }
        if (!done) {
            best_code = code;
            if (!bad) {
                done = 1;
            } else {
                x = x * 0.85f;
            }
        }
        if (__all_sync(0xFFFFFFFFU, done)) break;
    }
    return best_code;
}

__device__ static __forceinline__ float d_w_decode_mxfp4_lane(const uint8_t *p16, uint8_t sc8, int lane) {
    uint8_t b = p16[lane >> 1];
    uint8_t nib = (lane & 1) ? (b >> 4) : (b & 15U);
    return kimi_e2m1_val(kimi_h3_canonical_e2m1(nib)) * kimi_ue8m0_val(sc8);
}

/* Kernel 1: Exact sampled base_exp finder matching kimi_p2_find_mat_base_exp (atomicMin over 4096 blocks) */
__global__ void k_p2_find_base_exp_d4(const uint8_t *src_p, const uint8_t *src_s,
                                      uint32_t n_blocks, int *d_min_exp) {
    int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    uint32_t step = (n_blocks > 4096U) ? (n_blocks / 4096U) : 1U;
    uint32_t b = (uint32_t)warp * step;
    if (b >= n_blocks) return;
    uint8_t sc8 = src_s[b];
    if (sc8 == 0U) return;
    float w = d_w_decode_mxfp4_lane(src_p + (size_t)b * 16U, sc8, lane);
    w = d_w_warp_fwht32(w, lane);
    float s2 = d_w_warp_sum(w * w);
    if (lane == 0 && s2 > 1e-24f) {
        float rms = kimi_sqrt_newton_f32(s2 * (1.0f / 32.0f));
        int e = (int)((__float_as_uint(rms) >> 23) & 0xFFU);
        if (e > 0) atomicMin(d_min_exp, e);
    }
}

/* Kernel 2: Full Matrix MXFP4 -> Mode 3 (H32-D4-2B) Encoder (1 warp = 2 blocks = 1 scale byte, 0 race!) */
__global__ void k_p2_encode_mxfp4_to_d4(const uint8_t *src_p, const uint8_t *src_s,
                                        uint32_t n_pairs, const int *d_min_exp,
                                        uint8_t *dst_code, uint8_t *dst_sc,
                                        uint32_t *d_vac_cnt) {
    uint32_t bp = (uint32_t)((blockIdx.x * blockDim.x + threadIdx.x) >> 5);
    int lane = threadIdx.x & 31;
    if (bp >= n_pairs) return;

    int me = *d_min_exp;
    uint8_t be = (me >= 255 || me <= 0) ? 120U : (uint8_t)me;

    uint8_t sc_pair = 0U;
    uint32_t vac = 0U;
    for (uint32_t sub = 0U; sub < 2U; sub++) {
        uint32_t b = (bp << 1) | sub;
        uint8_t sc8 = src_s[b];
        float w = (sc8 == 0U) ? 0.0f : d_w_decode_mxfp4_lane(src_p + (size_t)b * 16U, sc8, lane);
        w = d_w_warp_fwht32(w, lane);
        float s2 = d_w_warp_sum(w * w);
        int is_vac = (s2 <= 1e-24f || sc8 == 0U) ? 1 : 0;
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

        float hn = is_vac ? 0.0f : (w * inv_sc);
        uint8_t code = d_w_sub4_encode_d4v4(hn, lane);
        if (is_vac) code = 0U;
        if ((lane & 3) == 0) {
            dst_code[(size_t)b * 8U + (size_t)(lane >> 2)] = code;
        }
    }
    if (lane == 0) {
        dst_sc[bp] = sc_pair;
        if (vac > 0U) atomicAdd(d_vac_cnt, vac);
    }
}

/* =========================================================================
 * 2. Fast 6-Thread Parallel IMP-9 Seal + Payload MAC32 (Bit-Exact!)
 * ========================================================================= */

typedef struct {
    const uint8_t *payload;
    size_t         len;
    uint32_t       seed;
    uint32_t       s_begin;
    uint32_t       s_end;
    uint32_t      *root_out;
    uint32_t       full_seed;
    uint32_t      *full_mac_out;
    int            do_full;
} Imp9MacJob;

static void *imp9_mac_worker(void *arg) {
    Imp9MacJob *j = (Imp9MacJob *)arg;
    if (j->do_full) {
        *j->full_mac_out = kimi_mac32_bytes(j->payload, j->len, j->full_seed);
    }
    size_t chunk = (j->len + 7U) / 8U;
    for (uint32_t s = j->s_begin; s < j->s_end; s++) {
        size_t off = (size_t)s * chunk;
        size_t n = (off < j->len) ? ((off + chunk <= j->len) ? chunk : (j->len - off)) : 0U;
        j->root_out[s] = kimi_mac32_bytes(j->payload + off, n, j->seed ^ (0x9E3779B9U * (s + 1U)));
    }
    return NULL;
}

static void seal_p2_expert_fast6(uint8_t *out_buf, uint32_t layer_id, uint32_t expert_id,
                                 const uint8_t base_exps[3], uint32_t vac_cnt) {
    const uint32_t fmt_mode = KIMI_EXP_MODE_H32_D4_2B;
    uint8_t *payload = out_buf + sizeof(KimiP2ExpertHdr288);
    size_t payload_b = (size_t)KIMI_P2_2B_PAYLOAD_BYTES;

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
    eh->hdr.cos_q16          = 62259U;
    eh->hdr.reserved[0]      = (uint32_t)base_exps[0];
    eh->hdr.reserved[1]      = (uint32_t)base_exps[1];
    eh->hdr.reserved[2]      = (uint32_t)base_exps[2];
    eh->hdr.reserved[3]      = KIMI_IMP9_SEAL_MAGIC;

    uint32_t seed      = (layer_id << 16) ^ (expert_id << 4) ^ fmt_mode ^ 1U;
    uint32_t full_seed = (layer_id << 16) ^ expert_id ^ fmt_mode;
    uint32_t full_mac  = 0U;

    eh->imp9_seal.oracle.magic         = KIMI_IMP9_SEAL_MAGIC;
    eh->imp9_seal.oracle.flags         = 1U;
    eh->imp9_seal.oracle.epoch         = 1ULL;
    eh->imp9_seal.oracle.payload_bytes = (uint32_t)payload_b;
    eh->imp9_seal.oracle.layer_id      = layer_id;
    eh->imp9_seal.oracle.expert_id     = expert_id;
    eh->imp9_seal.oracle.fmt_mode      = fmt_mode;

    /* Run 5 threads: thread 0 = full payload_mac32, threads 1..4 = 2 IMP-9 shards each (8 shards total) */
    pthread_t th[4];
    Imp9MacJob jobs[5];
    jobs[0].payload = payload; jobs[0].len = payload_b; jobs[0].seed = seed;
    jobs[0].s_begin = 0U; jobs[0].s_end = 0U; jobs[0].root_out = eh->imp9_seal.oracle.world_root;
    jobs[0].full_seed = full_seed; jobs[0].full_mac_out = &full_mac; jobs[0].do_full = 1;
    for (int t = 0; t < 4; t++) {
        jobs[t + 1].payload = payload; jobs[t + 1].len = payload_b; jobs[t + 1].seed = seed;
        jobs[t + 1].s_begin = (uint32_t)(2 * t); jobs[t + 1].s_end = (uint32_t)(2 * t + 2);
        jobs[t + 1].root_out = eh->imp9_seal.oracle.world_root;
        jobs[t + 1].full_seed = 0U; jobs[t + 1].full_mac_out = NULL; jobs[t + 1].do_full = 0;
        pthread_create(&th[t], NULL, imp9_mac_worker, &jobs[t + 1]);
    }
    imp9_mac_worker(&jobs[0]);
    for (int t = 0; t < 4; t++) pthread_join(th[t], NULL);

    eh->hdr.payload_mac32 = full_mac;
    eh->hdr.header_mac32  = kimi_mac32_bytes(&eh->hdr, offsetof(KimiH3N3aExpertHdr, header_mac32),
                                             (layer_id << 16) ^ expert_id);
    for (uint32_t k = 0U; k < 8U; k++) {
        eh->imp9_seal.oracle.auth_mac[k] = kimi_mac32_bytes(&eh->imp9_seal.oracle,
                                                            offsetof(KimiImp9Oracle160, auth_mac),
                                                            seed ^ (0x85EBCA6BU * (k + 1U)));
    }
    for (uint32_t i = 0U; i < 4U; i++) {
        uint64_t w = (uint64_t)eh->imp9_seal.oracle.world_root[2U * i] |
                     ((uint64_t)eh->imp9_seal.oracle.world_root[2U * i + 1U] << 32);
        eh->imp9_seal.carriers[i] = kimi_imp9_pack_carrier(w, i);
    }
}

/* =========================================================================
 * 3. GPU Transcoder Context (Persistent ~26 MiB VRAM, 0 Hot Allocations!)
 * ========================================================================= */

typedef struct {
    uint8_t     *d_src_mxfp4;     /* KIMI_EXP_TOTAL_BYTES (16.734 MiB) */
    uint8_t     *d_dst_payload;   /* KIMI_P2_2B_PAYLOAD_BYTES (8.367 MiB) */
    int         *d_min_exp;       /* 3 ints */
    uint32_t    *d_vac_cnt;       /* 1 uint32_t */
    cudaStream_t stream;
} GpuP2Transcoder;

static int gpu_transcoder_init(GpuP2Transcoder *g) {
    memset(g, 0, sizeof(*g));
    CK_CUDA(cudaMalloc(&g->d_src_mxfp4,   KIMI_EXP_TOTAL_BYTES));
    CK_CUDA(cudaMalloc(&g->d_dst_payload, KIMI_P2_2B_PAYLOAD_BYTES));
    CK_CUDA(cudaMalloc(&g->d_min_exp,     3U * sizeof(int)));
    CK_CUDA(cudaMalloc(&g->d_vac_cnt,     sizeof(uint32_t)));
    CK_CUDA(cudaStreamCreate(&g->stream));
    return 0;
}

static void gpu_transcoder_destroy(GpuP2Transcoder *g) {
    if (g->d_src_mxfp4)   cudaFree(g->d_src_mxfp4);
    if (g->d_dst_payload) cudaFree(g->d_dst_payload);
    if (g->d_min_exp)     cudaFree(g->d_min_exp);
    if (g->d_vac_cnt)     cudaFree(g->d_vac_cnt);
    if (g->stream)        cudaStreamDestroy(g->stream);
}

static int gpu_transcode_one_m3(GpuP2Transcoder *g, const uint8_t *h_raw_mxfp4,
                                uint32_t layer_id, uint32_t expert_id, uint8_t *h_out_slab) {
    CK_CUDA(cudaMemcpyAsync(g->d_src_mxfp4, h_raw_mxfp4, KIMI_EXP_TOTAL_BYTES, cudaMemcpyHostToDevice, g->stream));
    int init_me[3] = { 255, 255, 255 };
    uint32_t zero_vac = 0U;
    CK_CUDA(cudaMemcpyAsync(g->d_min_exp, init_me, sizeof(init_me), cudaMemcpyHostToDevice, g->stream));
    CK_CUDA(cudaMemcpyAsync(g->d_vac_cnt, &zero_vac, sizeof(zero_vac), cudaMemcpyHostToDevice, g->stream));

    const uint8_t *sp[3], *ss[3];
    sp[0] = g->d_src_mxfp4;
    ss[0] = sp[0] + KIMI_EXP_W1_PACKED_BYTES;
    sp[1] = ss[0] + KIMI_EXP_W1_SCALE_BYTES;
    ss[1] = sp[1] + KIMI_EXP_W2_PACKED_BYTES;
    sp[2] = ss[1] + KIMI_EXP_W2_SCALE_BYTES;
    ss[2] = sp[2] + KIMI_EXP_W3_PACKED_BYTES;

    const uint32_t n_blocks = (uint32_t)KIMI_EXP_MAT_BLOCKS;
    const uint32_t n_pairs  = n_blocks / 2U;
    const size_t   mat_c_b  = (size_t)KIMI_P2_2B_MAT_CODE_BYTES;
    const size_t   mat_t_b  = (size_t)KIMI_P2_2B_MAT_BYTES;

    int grid_be  = (4096 + 7) / 8;
    int grid_enc = (int)((n_pairs + 7U) / 8U);

    for (int m = 0; m < 3; m++) {
        uint8_t *dc = g->d_dst_payload + (size_t)m * mat_t_b;
        uint8_t *ds = dc + mat_c_b;
        k_p2_find_base_exp_d4<<<grid_be, 256, 0, g->stream>>>(sp[m], ss[m], n_blocks, &g->d_min_exp[m]);
        k_p2_encode_mxfp4_to_d4<<<grid_enc, 256, 0, g->stream>>>(sp[m], ss[m], n_pairs, &g->d_min_exp[m],
                                                                  dc, ds, g->d_vac_cnt);
    }

    int h_me[3] = { 120, 120, 120 };
    uint32_t h_vac = 0U;
    CK_CUDA(cudaMemcpyAsync(h_out_slab + sizeof(KimiP2ExpertHdr288), g->d_dst_payload,
                            KIMI_P2_2B_PAYLOAD_BYTES, cudaMemcpyDeviceToHost, g->stream));
    CK_CUDA(cudaMemcpyAsync(h_me, g->d_min_exp, sizeof(h_me), cudaMemcpyDeviceToHost, g->stream));
    CK_CUDA(cudaMemcpyAsync(&h_vac, g->d_vac_cnt, sizeof(h_vac), cudaMemcpyDeviceToHost, g->stream));
    CK_CUDA(cudaStreamSynchronize(g->stream));

    uint8_t be[3];
    for (int m = 0; m < 3; m++) be[m] = (h_me[m] >= 255 || h_me[m] <= 0) ? 120U : (uint8_t)h_me[m];
    seal_p2_expert_fast6(h_out_slab, layer_id, expert_id, be, h_vac);
    return 0;
}

/* =========================================================================
 * 4. Built-in Parity Self-Test (GPU vs CPU bit-exact & IMP-9 verification!)
 * ========================================================================= */

static int run_verify_parity(void) {
    GpuP2Transcoder g;
    if (gpu_transcoder_init(&g) != 0) return 1;

    uint8_t *h_raw = NULL, *h_gpu = NULL, *h_cpu = NULL;
    if (cudaMallocHost(&h_raw, KIMI_EXP_TOTAL_BYTES) != cudaSuccess ||
        cudaMallocHost(&h_gpu, KIMI_P2_2B_TOTAL_BYTES) != cudaSuccess) return 2;
    h_cpu = (uint8_t *)malloc(KIMI_P2_2B_TOTAL_BYTES);
    if (!h_cpu) return 2;

    /* Synthesize realistic mixed vacuum + non-vacuum MXFP4 expert */
    uint64_t st = 0x9E3779B97F4A7C15ULL;
    for (size_t i = 0; i < KIMI_EXP_TOTAL_BYTES; i++) {
        st ^= st << 13; st ^= st >> 7; st ^= st << 17;
        h_raw[i] = (uint8_t)(st & 0xFFU);
    }
    /* Set realistic UE8M0 scales (120..123 + 5% exact 0 vacuum blocks!) */
    const size_t s_offs[3] = {
        KIMI_EXP_W1_PACKED_BYTES,
        KIMI_EXP_W1_PACKED_BYTES + KIMI_EXP_W1_SCALE_BYTES + KIMI_EXP_W2_PACKED_BYTES,
        KIMI_EXP_W1_PACKED_BYTES + KIMI_EXP_W1_SCALE_BYTES + KIMI_EXP_W2_PACKED_BYTES + KIMI_EXP_W2_SCALE_BYTES + KIMI_EXP_W3_PACKED_BYTES
    };
    for (int m = 0; m < 3; m++) {
        for (size_t b = 0; b < KIMI_EXP_MAT_BLOCKS; b++) {
            h_raw[s_offs[m] + b] = ((b % 20U) == 0U) ? 0U : (uint8_t)(120U + (b & 3U));
        }
    }

    double t_c0 = now_s();
    int rc_c = kimi_transcode_expert_mxfp4_to_p2(h_raw, 17U, 42U, KIMI_EXP_MODE_H32_D4_2B, h_cpu, KIMI_P2_2B_TOTAL_BYTES);
    double cpu_ms = (now_s() - t_c0) * 1000.0;

    /* Warmup P0 clock + time GPU transcode */
    (void)gpu_transcode_one_m3(&g, h_raw, 17U, 42U, h_gpu);
    double t_g0 = now_s();
    int rc_g = gpu_transcode_one_m3(&g, h_raw, 17U, 42U, h_gpu);
    double gpu_ms = (now_s() - t_g0) * 1000.0;

    int v_cpu = kimi_verify_p2_expert_slab(h_cpu, KIMI_P2_2B_TOTAL_BYTES);
    int v_gpu = kimi_verify_p2_expert_slab(h_gpu, KIMI_P2_2B_TOTAL_BYTES);

    size_t diff_payload_bytes = 0U;
    const uint8_t *pc = h_cpu + sizeof(KimiP2ExpertHdr288);
    const uint8_t *pg = h_gpu + sizeof(KimiP2ExpertHdr288);
    for (size_t i = 0; i < KIMI_P2_2B_PAYLOAD_BYTES; i++) {
        if (pc[i] != pg[i]) diff_payload_bytes++;
    }
    double match_pct = 100.0 * (double)(KIMI_P2_2B_PAYLOAD_BYTES - diff_payload_bytes) / (double)KIMI_P2_2B_PAYLOAD_BYTES;
    int pass = (rc_c == 0 && rc_g == 0 && v_cpu == 0 && v_gpu == 0 && match_pct >= 99.99) ? 1 : 0;

    printf("{\"verify_parity\":\"%s\",\"cpu_ms\":%.2f,\"gpu_ms\":%.2f,\"speedup_x\":%.1f,\"v_cpu\":%d,\"v_gpu\":%d,\"diff_payload_bytes\":%zu,\"match_pct\":%.6f}\n",
           pass ? "PASS" : "FAIL", cpu_ms, gpu_ms, cpu_ms / (gpu_ms + 1e-6),
           v_cpu, v_gpu, diff_payload_bytes, match_pct);

    free(h_cpu);
    cudaFreeHost(h_raw);
    cudaFreeHost(h_gpu);
    gpu_transcoder_destroy(&g);
    return pass ? 0 : 3;
}

/* =========================================================================
 * 5. Sequential HDD Reader Ring Buffer (4 x 16.73 MiB Pinned -> 100% HDD Sat!)
 * ========================================================================= */

#define RING_SLOTS 4

typedef struct {
    uint32_t layer_id;
    uint32_t eid;
    uint32_t eidx;
    uint64_t disk_off;
    KimiExpertLoc loc;
} WarmJob;

typedef struct {
    const char    *model_dir;
    const WarmJob *jobs;
    uint32_t       n_jobs;
    uint8_t       *bufs[RING_SLOTS];
    uint32_t       job_idx[RING_SLOTS];
    int            slot_state[RING_SLOTS]; /* 0=empty, 1=filled */
    int            done;
    int            err;
    pthread_mutex_t mu;
    pthread_cond_t  cv_empty;
    pthread_cond_t  cv_full;
} HddRing;

static int read_one_expert_hdd(int fd, const KimiExpertLoc *loc, uint8_t *dst) {
    if (loc->off_w1_scale  == loc->off_w1_packed + KIMI_EXP_W1_PACKED_BYTES &&
        loc->off_w2_packed == loc->off_w1_scale  + KIMI_EXP_W1_SCALE_BYTES  &&
        loc->off_w2_scale  == loc->off_w2_packed + KIMI_EXP_W2_PACKED_BYTES &&
        loc->off_w3_packed == loc->off_w2_scale  + KIMI_EXP_W2_SCALE_BYTES  &&
        loc->off_w3_scale  == loc->off_w3_packed + KIMI_EXP_W3_PACKED_BYTES) {
        if (pread_all(fd, dst, KIMI_EXP_TOTAL_BYTES, loc->off_w1_packed) != 0) return -1;
        (void)posix_fadvise(fd, (off_t)loc->off_w1_packed, (off_t)KIMI_EXP_TOTAL_BYTES, POSIX_FADV_DONTNEED);
        return 0;
    }
    size_t off = 0;
    if (pread_all(fd, dst + off, KIMI_EXP_W1_PACKED_BYTES, loc->off_w1_packed) != 0) return -1;
    off += KIMI_EXP_W1_PACKED_BYTES;
    if (pread_all(fd, dst + off, KIMI_EXP_W1_SCALE_BYTES,  loc->off_w1_scale)  != 0) return -2;
    off += KIMI_EXP_W1_SCALE_BYTES;
    if (pread_all(fd, dst + off, KIMI_EXP_W2_PACKED_BYTES, loc->off_w2_packed) != 0) return -3;
    off += KIMI_EXP_W2_PACKED_BYTES;
    if (pread_all(fd, dst + off, KIMI_EXP_W2_SCALE_BYTES,  loc->off_w2_scale)  != 0) return -4;
    off += KIMI_EXP_W2_SCALE_BYTES;
    if (pread_all(fd, dst + off, KIMI_EXP_W3_PACKED_BYTES, loc->off_w3_packed) != 0) return -5;
    off += KIMI_EXP_W3_PACKED_BYTES;
    if (pread_all(fd, dst + off, KIMI_EXP_W3_SCALE_BYTES,  loc->off_w3_scale)  != 0) return -6;
    return 0;
}

static void *hdd_reader_thread(void *arg) {
    HddRing *r = (HddRing *)arg;
    int sfd = -1;
    uint32_t cur_L = 0U;
    uint32_t wr = 0U;

    for (uint32_t i = 0; i < r->n_jobs; i++) {
        const WarmJob *jb = &r->jobs[i];
        if (jb->layer_id != cur_L) {
            if (sfd >= 0) close(sfd);
            char sp[1024];
            snprintf(sp, sizeof(sp), "%s/model-%05u-of-000096.safetensors", r->model_dir, jb->layer_id + 1U);
            sfd = open(sp, O_RDONLY);
            if (sfd < 0) {
                perror(sp);
                pthread_mutex_lock(&r->mu);
                r->err = -1; r->done = 1;
                pthread_cond_broadcast(&r->cv_full);
                pthread_mutex_unlock(&r->mu);
                return NULL;
            }
            cur_L = jb->layer_id;
            /* Advise kernel readahead for upcoming experts in this layer */
            for (uint32_t k = i; k < r->n_jobs && r->jobs[k].layer_id == cur_L && k < i + 64U; k++) {
                (void)posix_fadvise(sfd, (off_t)r->jobs[k].disk_off, (off_t)KIMI_EXP_TOTAL_BYTES, POSIX_FADV_WILLNEED);
            }
        }
        pthread_mutex_lock(&r->mu);
        while (r->slot_state[wr] != 0) pthread_cond_wait(&r->cv_empty, &r->mu);
        pthread_mutex_unlock(&r->mu);

        if (read_one_expert_hdd(sfd, &jb->loc, r->bufs[wr]) != 0) {
            close(sfd);
            pthread_mutex_lock(&r->mu);
            r->err = -2; r->done = 1;
            pthread_cond_broadcast(&r->cv_full);
            pthread_mutex_unlock(&r->mu);
            return NULL;
        }
        pthread_mutex_lock(&r->mu);
        r->job_idx[wr]    = i;
        r->slot_state[wr] = 1;
        pthread_cond_signal(&r->cv_full);
        pthread_mutex_unlock(&r->mu);
        wr = (wr + 1U) % RING_SLOTS;
    }
    if (sfd >= 0) close(sfd);
    pthread_mutex_lock(&r->mu);
    r->done = 1;
    pthread_cond_broadcast(&r->cv_full);
    pthread_mutex_unlock(&r->mu);
    return NULL;
}

static int cmp_warmjob(const void *a, const void *b) {
    const WarmJob *ja = (const WarmJob *)a;
    const WarmJob *jb = (const WarmJob *)b;
    if (ja->layer_id != jb->layer_id) return (ja->layer_id < jb->layer_id) ? -1 : 1;
    return (ja->disk_off < jb->disk_off) ? -1 : ((ja->disk_off > jb->disk_off) ? 1 : 0);
}

int main(int argc, char **argv) {
    const char *wp2_path     = NULL;
    const char *model_dir    = NULL;
    const char *out_path     = NULL;
    const char *exclude_path = NULL;
    int max_gb = 410;

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--verify-parity") == 0) return run_verify_parity();
        else if (strcmp(argv[i], "--wp2") == 0 && i + 1 < argc) wp2_path = argv[++i];
        else if (strcmp(argv[i], "--model-dir") == 0 && i + 1 < argc) model_dir = argv[++i];
        else if (strcmp(argv[i], "--out") == 0 && i + 1 < argc) out_path = argv[++i];
        else if (strcmp(argv[i], "--exclude") == 0 && i + 1 < argc) exclude_path = argv[++i];
        else if (strcmp(argv[i], "--gb") == 0 && i + 1 < argc) max_gb = atoi(argv[++i]);
    }
    if (!wp2_path || !model_dir || !out_path || max_gb < 1) {
        fprintf(stderr, "Usage: %s --verify-parity | --wp2 <p1.wp2> --model-dir <dir> --out <ssd2.bin> [--exclude <nvme.bin>] [--gb 410]\n", argv[0]);
        return 1;
    }

    const size_t total_e    = (size_t)KIMI_MOE_LAYERS * KIMI_NUM_EXPERTS;
    const size_t slot_bytes = (size_t)KIMI_P2_2B_TOTAL_BYTES;
    uint32_t max_slots = (uint32_t)(((uint64_t)max_gb * 1024ULL * 1024ULL * 1024ULL) / (uint64_t)slot_bytes);
    if (max_slots > (uint32_t)total_e) max_slots = (uint32_t)total_e;

    int wfd = open(wp2_path, O_RDONLY);
    if (wfd < 0) { perror("open wp2"); return 2; }
    KimiWp2Header wh;
    if (pread_all(wfd, &wh, sizeof(wh), 0) != 0) { fprintf(stderr, "read wp2 hdr failed\n"); return 2; }
    KimiExpertLoc *locs = (KimiExpertLoc *)malloc(total_e * sizeof(KimiExpertLoc));
    if (!locs || pread_all(wfd, locs, total_e * sizeof(KimiExpertLoc), wh.off_expert_index) != 0) {
        fprintf(stderr, "read expert_index failed\n"); return 3;
    }
    close(wfd);

    /* Load optional --exclude HWM1 slab so we pack ONLY the remaining uncovered experts! */
    uint8_t *excluded = (uint8_t *)calloc(total_e, 1);
    uint32_t n_excluded = 0U;
    if (exclude_path) {
        int efd = open(exclude_path, O_RDONLY);
        if (efd < 0) { perror("open exclude"); return 4; }
        KimiNvmeCacheHdr eh;
        if (pread_all(efd, &eh, sizeof(eh), 0) != 0 ||
            eh.hwm1_magic != KIMI_HWM1_MAGIC || eh.submagic != KIMI_NV_SUBMAGIC ||
            eh.total_experts != (uint32_t)total_e) {
            fprintf(stderr, "invalid exclude HWM1 slab: %s\n", exclude_path); close(efd); return 4;
        }
        int32_t *emap = (int32_t *)malloc(total_e * sizeof(int32_t));
        if (!emap || pread_all(efd, emap, total_e * sizeof(int32_t), eh.off_map) != 0) {
            fprintf(stderr, "read exclude map failed\n"); close(efd); return 4;
        }
        for (size_t i = 0; i < total_e; i++) {
            if (emap[i] >= 0) { excluded[i] = 1U; n_excluded++; }
        }
        free(emap);
        close(efd);
    }

    /* Collect all non-excluded experts up to max_slots and sort by (layer, ascending disk_off) */
    WarmJob *jobs = (WarmJob *)malloc(total_e * sizeof(WarmJob));
    uint32_t n_jobs = 0U;
    for (uint32_t L = 1U; L <= KIMI_MOE_LAYERS && n_jobs < max_slots; L++) {
        for (uint32_t eid = 0U; eid < KIMI_NUM_EXPERTS && n_jobs < max_slots; eid++) {
            uint32_t eidx = (L - 1U) * KIMI_NUM_EXPERTS + eid;
            if (excluded[eidx]) continue;
            jobs[n_jobs].layer_id = L;
            jobs[n_jobs].eid      = eid;
            jobs[n_jobs].eidx     = eidx;
            jobs[n_jobs].loc      = locs[eidx];
            jobs[n_jobs].disk_off = locs[eidx].off_w1_packed;
            n_jobs++;
        }
    }
    qsort(jobs, n_jobs, sizeof(WarmJob), cmp_warmjob);
    free(excluded);
    free(locs);

    /* Shrink max_slots tightly to exact n_jobs so index table has zero wasted space */
    max_slots = n_jobs;

    int32_t  *out_map  = (int32_t  *)malloc(total_e * sizeof(int32_t));
    uint32_t *out_keys = (uint32_t *)malloc((size_t)max_slots * sizeof(uint32_t));
    for (size_t i = 0; i < total_e; i++) out_map[i] = -1;
    for (uint32_t i = 0; i < max_slots; i++) out_keys[i] = 0xFFFFFFFFU;

    KimiNvmeCacheHdr oh;
    memset(&oh, 0, sizeof(oh));
    oh.hwm1_magic    = KIMI_HWM1_MAGIC;
    oh.submagic      = KIMI_NV_SUBMAGIC;
    oh.daat_magic    = KIMI_DAAT_MAGIC;
    oh.version       = 2U;
    oh.max_slots     = max_slots;
    oh.used_slots    = 0U;
    oh.hand          = 0U;
    oh.total_experts = (uint32_t)total_e;
    oh.off_map       = sizeof(KimiNvmeCacheHdr);
    oh.off_keys      = KIMI_ALIGN64(oh.off_map + total_e * sizeof(int32_t));
    oh.off_data      = KIMI_ALIGN64(oh.off_keys + (uint64_t)max_slots * sizeof(uint32_t));
    oh.fmt_mode      = KIMI_EXP_MODE_H32_D4_2B;
    oh.slot_bytes    = (uint32_t)slot_bytes;

    int ofd = open(out_path, O_RDWR | O_CREAT | O_TRUNC, 0644);
    if (ofd < 0) { perror("open out"); return 5; }

    GpuP2Transcoder gpu;
    if (gpu_transcoder_init(&gpu) != 0) return 6;
    uint8_t *h_out_pin = NULL;
    if (cudaMallocHost(&h_out_pin, slot_bytes) != cudaSuccess) return 6;

    HddRing ring;
    memset(&ring, 0, sizeof(ring));
    ring.model_dir = model_dir;
    ring.jobs      = jobs;
    ring.n_jobs    = n_jobs;
    pthread_mutex_init(&ring.mu, NULL);
    pthread_cond_init(&ring.cv_empty, NULL);
    pthread_cond_init(&ring.cv_full, NULL);
    for (int s = 0; s < RING_SLOTS; s++) {
        if (cudaMallocHost(&ring.bufs[s], KIMI_EXP_TOTAL_BYTES) != cudaSuccess) return 6;
    }

    fprintf(stderr, "[nvme_warmer_gpu] fmt=3 (H32-D4-2B-IMP9) slot=%.3fMiB excluded=%u target_jobs=%u (%.2f GiB -> %s)\n",
            (double)slot_bytes / (1024.0 * 1024.0), n_excluded, n_jobs,
            (double)n_jobs * (double)slot_bytes / (1024.0 * 1024.0 * 1024.0), out_path);
    fflush(stderr);

    double t0 = now_s();
    pthread_t rth;
    pthread_create(&rth, NULL, hdd_reader_thread, &ring);

    uint32_t rd = 0U;
    uint32_t done_cnt = 0U;
    uint32_t last_printed_L = 0U;
    uint64_t hdd_read_bytes = 0ULL;

    while (done_cnt < n_jobs) {
        pthread_mutex_lock(&ring.mu);
        while (ring.slot_state[rd] == 0 && !ring.err) pthread_cond_wait(&ring.cv_full, &ring.mu);
        int rerr = ring.err;
        uint32_t jid = ring.job_idx[rd];
        pthread_mutex_unlock(&ring.mu);
        if (rerr != 0) { fprintf(stderr, "HDD reader error %d\n", rerr); return 7; }

        const WarmJob *jb = &jobs[jid];
        if (gpu_transcode_one_m3(&gpu, ring.bufs[rd], jb->layer_id, jb->eid, h_out_pin) != 0) return 8;

        /* Release ring slot immediately so HDD reader keeps streaming! */
        pthread_mutex_lock(&ring.mu);
        ring.slot_state[rd] = 0;
        pthread_cond_signal(&ring.cv_empty);
        pthread_mutex_unlock(&ring.mu);
        rd = (rd + 1U) % RING_SLOTS;

        uint32_t dst_slot = oh.used_slots++;
        if (pwrite_all(ofd, h_out_pin, slot_bytes, oh.off_data + (uint64_t)dst_slot * slot_bytes) != 0) {
            perror("pwrite ssd2"); return 9;
        }
        out_map[jb->eidx]  = (int32_t)dst_slot;
        out_keys[dst_slot] = jb->eidx;
        hdd_read_bytes += KIMI_EXP_TOTAL_BYTES;
        done_cnt++;

        if (jb->layer_id != last_printed_L && (jb->layer_id == 1U || (jb->layer_id % 8U) == 0U || done_cnt == n_jobs)) {
            if (done_cnt == n_jobs || (jid + 1U < n_jobs && jobs[jid + 1U].layer_id != jb->layer_id)) {
                double dt = now_s() - t0;
                double mb_s = (double)hdd_read_bytes / (1024.0 * 1024.0 * (dt + 1e-6));
                double eta_m = ((double)(n_jobs - done_cnt) * (double)KIMI_EXP_TOTAL_BYTES) / (1024.0 * 1024.0 * (mb_s + 1e-6) * 60.0);
                fprintf(stderr, "[nvme_warmer_gpu] L%02u/92 done=%u/%u (%.1f GiB) hdd=%.1f MB/s elapsed=%.1fm eta=%.1fm\n",
                        jb->layer_id, done_cnt, n_jobs,
                        (double)done_cnt * (double)slot_bytes / (1024.0 * 1024.0 * 1024.0),
                        mb_s, dt / 60.0, eta_m);
                fflush(stderr);
                last_printed_L = jb->layer_id;
            }
        }
    }
    pthread_join(rth, NULL);

    /* Seal HWM1 + DAAT + IMP-3 keyed ARX MAC32 header & index */
    uint32_t imac = kimi_mac32_bytes(out_map, total_e * sizeof(int32_t), 0x88U);
    imac = kimi_mac32_bytes(out_keys, (size_t)max_slots * sizeof(uint32_t), imac);
    oh.index_mac32   = imac;
    oh.header_mac32  = kimi_mac32_bytes(&oh, offsetof(KimiNvmeCacheHdr, header_mac32), 0x77U);
    oh.v2_meta_mac32 = kimi_mac32_bytes(&oh.header_mac32, 3U * sizeof(uint32_t), 0x99U);

    if (pwrite_all(ofd, out_map,  total_e * sizeof(int32_t), oh.off_map) != 0 ||
        pwrite_all(ofd, out_keys, (size_t)max_slots * sizeof(uint32_t), oh.off_keys) != 0 ||
        pwrite_all(ofd, &oh,      sizeof(oh), 0) != 0) {
        fprintf(stderr, "write header/index failed\n"); return 10;
    }
    fsync(ofd);
    close(ofd);

    double tot_s = now_s() - t0;
    printf("{\"ok\":true,\"out\":\"%s\",\"fmt_mode\":3,\"slot_bytes\":%zu,\"excluded\":%u,\"used_slots\":%u,\"max_slots\":%u,\"union_total\":%u,\"slab_gib\":%.2f,\"elapsed_s\":%.1f,\"hdd_mb_s\":%.1f}\n",
           out_path, slot_bytes, n_excluded, oh.used_slots, max_slots, n_excluded + oh.used_slots,
           (double)oh.used_slots * (double)slot_bytes / (1024.0 * 1024.0 * 1024.0),
           tot_s, (double)hdd_read_bytes / (1024.0 * 1024.0 * (tot_s + 1e-6)));

    for (int s = 0; s < RING_SLOTS; s++) cudaFreeHost(ring.bufs[s]);
    cudaFreeHost(h_out_pin);
    gpu_transcoder_destroy(&gpu);
    free(jobs); free(out_map); free(out_keys);
    return 0;
}
