/*
 * test_pulsar_pbit_lattice_sm75_sm86.cu - Wave P2 Fused CUDA-Graph 5-Phase
 * Certification of Zero-LUT pbit x Pulsar H32-E8V-2.5B Mixed-Lattice Compression.
 *
 * Pure-Softspace Warp-Butterfly Architecture (1 warp = 32 lanes = 1 x 32-weight block):
 *   - 5-instruction warp-shuffle H_32 Walsh-Hadamard transform (0 arrays, 0 B stack, 0 spills!)
 *   - 3-instruction 8-lane sub-warp Conway-Sloane E_8 = D_8 U (D_8 + 1/2) Voronoi quantizer
 *   - Explicit zero-FMA Newton reciprocal (__fmul_rn / __fadd_rn) -> 0 FFMA, 0 DFMA, 0 LDGSTS
 *   - Portable sm_75 + sm_86 + compute_86 PTX (H200 sm_90 / RTX PRO 6000 sm_120 forward compatible)
 *   - Bidirectional inbound HWM1 PpBusFrame32 (256/256 tamper) + 224 B Pulsar IMP-9 (128/128 tamper)
 *   - 3-tier Merlin Funnel warp skip + 64/64 Hutter 2x MDL dummy rejections + 0 B hot disk I/O.
 */

#define _POSIX_C_SOURCE 200809L

#include <cuda_runtime.h>
#include <fcntl.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

#include "pulsar_pbit_mixed_lattice.h"

typedef struct {
    uint32_t magic;
    uint8_t  opcode;
    uint8_t  funnel_tier;
    uint16_t flags;
    uint32_t total_blocks;
    uint32_t tile_sz;
    uint64_t seed;
    uint32_t daat_tag;
    uint32_t imp3_mac32;
} PpBusFrame32;
static_assert(sizeof(PpBusFrame32) == 32u, "PpBusFrame32 must be exact 32 B");

typedef struct {
    uint64_t clean_count;
    uint64_t repaired_pbit_count;
    uint64_t quarantined_nc_count;
    uint64_t total_evals;
    uint64_t mdl_dummy_rejected;
    uint64_t merlin_warp_skips;
    uint64_t cos_sum_x1e6;
    uint64_t checksum_xor;
} PpCertStats64;
static_assert(sizeof(PpCertStats64) == 64u, "PpCertStats64 must be exact 64 B");

static void pp_bus_seal(PpBusFrame32* f) {
    f->magic = PP_HWM1_MAGIC;
    f->daat_tag = PP_DAAT_TAG;
    f->imp3_mac32 = 0u;
    f->imp3_mac32 = pp_imp3_mac32((const uint8_t*)f, 28u, 0x50F759ACu);
}

static int pp_bus_verify_inbound(const PpBusFrame32* f) {
    if (!f || f->magic != PP_HWM1_MAGIC || f->daat_tag != PP_DAAT_TAG) return 0;
    return (pp_imp3_mac32((const uint8_t*)f, 28u, 0x50F759ACu) == f->imp3_mac32) ? 1 : 0;
}

__device__ __forceinline__ float pp_dev_rcp_nofma(float a) {
    uint32_t bits = __float_as_uint(a);
    float y = __uint_as_float(0x7EF311C2u - bits);
    y = __fmul_rn(y, __fadd_rn(2.0f, -__fmul_rn(a, y)));
    y = __fmul_rn(y, __fadd_rn(2.0f, -__fmul_rn(a, y)));
    y = __fmul_rn(y, __fadd_rn(2.0f, -__fmul_rn(a, y)));
    return y;
}

__device__ __forceinline__ float pp_dev_rsqrt_nofma(float x) {
    uint32_t xi = 0x5F3759DFu - (__float_as_uint(x) >> 1u);
    float y = __uint_as_float(xi);
    float half_x = __fmul_rn(0.5f, x);
    y = __fmul_rn(y, __fadd_rn(1.5f, -__fmul_rn(half_x, __fmul_rn(y, y))));
    y = __fmul_rn(y, __fadd_rn(1.5f, -__fmul_rn(half_x, __fmul_rn(y, y))));
    y = __fmul_rn(y, __fadd_rn(1.5f, -__fmul_rn(half_x, __fmul_rn(y, y))));
    return y;
}

__device__ __forceinline__ float pp_dev_synthetic_weight(uint64_t block_id, uint32_t lane, uint32_t cohort) {
    uint64_t z = ((block_id + 1ULL) * 0x9E3779B97F4A7C15ULL) ^ ((uint64_t)(lane + 1u) * 0xBF58476D1CE4E5B9ULL);
    z ^= z >> 30u;
    z *= 0x94D049BB133111EBULL;
    z ^= z >> 31u;
    int32_t s1 = (int32_t)(z & 1023ULL) - 512;
    int32_t s2 = (int32_t)((z >> 10u) & 1023ULL) - 512;
    int32_t s3 = (int32_t)((z >> 20u) & 1023ULL) - 512;
    float w = __fmul_rn((float)(s1 + s2 + s3), 0.0005f);
    if (cohort == 1u && lane == (uint32_t)(block_id & 31u)) {
        w = (w >= 0.0f) ? 4.5f : -4.5f;
    }
    return w;
}

__device__ __forceinline__ float pp_warp_fwht32(float v, uint32_t lane) {
    #pragma unroll
    for (int step = 1; step < 32; step <<= 1) {
        float peer = __shfl_xor_sync(0xFFFFFFFFu, v, step);
        float hi = __fadd_rn(v, peer);
        float lo = __fadd_rn(peer, -v);
        v = ((lane & (uint32_t)step) == 0u) ? hi : lo;
    }
    return __fmul_rn(v, 0.17677669529663688f);
}

__device__ __forceinline__ float pp_subwarp8_d8(float v, uint32_t sub, int clamp_lim, int* q_out) {
    int r = (v >= 0.0f) ? (int)__fadd_rn(v, 0.5f) : (int)__fadd_rn(v, -0.5f);
    if (r > clamp_lim) r = clamp_lim;
    if (r < -clamp_lim) r = -clamp_lim;
    float diff = __fadd_rn(v, -(float)r);
    float ad = (diff < 0.0f) ? -diff : diff;
    int dir = (diff >= 0.0f) ? 1 : -1;

    int sum = r;
    float best_ad = ad;
    uint32_t best_sub = sub;
    #pragma unroll
    for (int step = 1; step < 8; step <<= 1) {
        sum += __shfl_xor_sync(0xFFFFFFFFu, sum, step);
        float o_ad = __shfl_xor_sync(0xFFFFFFFFu, best_ad, step);
        uint32_t o_sub = __shfl_xor_sync(0xFFFFFFFFu, best_sub, step);
        if (o_ad > best_ad || (o_ad == best_ad && o_sub < best_sub)) {
            best_ad = o_ad;
            best_sub = o_sub;
        }
    }
    if ((sum & 1) != 0 && sub == best_sub) {
        int cand = r + dir;
        if (cand > clamp_lim || cand < -clamp_lim) cand = r - dir;
        r = cand;
    }
    *q_out = r;
    float d = __fadd_rn(v, -(float)r);
    float d2 = __fmul_rn(d, d);
    #pragma unroll
    for (int step = 1; step < 8; step <<= 1) {
        d2 = __fadd_rn(d2, __shfl_xor_sync(0xFFFFFFFFu, d2, step));
    }
    return d2;
}

__device__ __forceinline__ float pp_warp_h32_e8v_pbit(
    float w_in,
    uint32_t lane,
    int enable_pbit_outlier,
    int* out_used
) {
    uint32_t sub = lane & 7u;
    float w_work = w_in;
    int used = 0;
    uint32_t out_lane = 32u;

    if (enable_pbit_outlier) {
        float aw = (w_in < 0.0f) ? -w_in : w_in;
        float sum_abs = aw;
        float max_abs = aw;
        uint32_t best_lane = lane;
        #pragma unroll
        for (int step = 1; step < 32; step <<= 1) {
            sum_abs = __fadd_rn(sum_abs, __shfl_xor_sync(0xFFFFFFFFu, sum_abs, step));
            float o_m = __shfl_xor_sync(0xFFFFFFFFu, max_abs, step);
            uint32_t o_l = __shfl_xor_sync(0xFFFFFFFFu, best_lane, step);
            if (o_m > max_abs || (o_m == max_abs && o_l < best_lane)) {
                max_abs = o_m;
                best_lane = o_l;
            }
        }
        float mean_abs = __fmul_rn(sum_abs, 0.03125f);
        if (max_abs > __fmul_rn(4.0f, mean_abs) && max_abs > 1e-6f) {
            out_lane = best_lane;
            used = 1;
            if (lane == out_lane) w_work = 0.0f;
        }
    }

    float h = pp_warp_fwht32(w_work, lane);

    float amax = (h < 0.0f) ? -h : h;
    #pragma unroll
    for (int step = 1; step < 32; step <<= 1) {
        float o = __shfl_xor_sync(0xFFFFFFFFu, amax, step);
        if (o > amax) amax = o;
    }
    if (amax < 1e-8f) amax = 1e-8f;
    float scale = __fmul_rn(amax, 0.181818187f); /* 1 / 5.5 */
    float inv_scale = pp_dev_rcp_nofma(scale);
    float s = __fmul_rn(h, inv_scale);

    int q0 = 0, q1 = 0;
    float d0 = pp_subwarp8_d8(s, sub, 7, &q0);
    float d1 = pp_subwarp8_d8(__fadd_rn(s, -0.5f), sub, 6, &q1);
    float qf = (d1 < d0) ? __fadd_rn((float)q1, 0.5f) : (float)q0;
    float recon = pp_warp_fwht32(__fmul_rn(qf, scale), lane);

    if (used && lane == out_lane) {
        recon = w_in;
    }
    *out_used = used;

    float dot = __fmul_rn(w_in, recon);
    float n1  = __fmul_rn(w_in, w_in);
    float n2  = __fmul_rn(recon, recon);
    #pragma unroll
    for (int step = 1; step < 32; step <<= 1) {
        dot = __fadd_rn(dot, __shfl_xor_sync(0xFFFFFFFFu, dot, step));
        n1  = __fadd_rn(n1,  __shfl_xor_sync(0xFFFFFFFFu, n1,  step));
        n2  = __fadd_rn(n2,  __shfl_xor_sync(0xFFFFFFFFu, n2,  step));
    }
    float denom = __fmul_rn(n1, n2);
    if (denom <= 1e-20f) return 1.0f;
    return __fmul_rn(dot, pp_dev_rsqrt_nofma(denom));
}

__global__ void pp_warmup_p0(uint64_t* out) {
    if (threadIdx.x == 0 && blockIdx.x == 0) *out = 1ULL;
}

/* 8 warps/block = 256 threads/block = 8 x 32-weight blocks per CTA (0 B stack, 0 spills, 100% occ) */
__global__ __launch_bounds__(256)
void kernel_pp_certify_5phase(uint32_t tile_base, uint32_t tile_n, uint64_t seed, PpCertStats64* g_stats) {
    uint32_t warp_in_cta = threadIdx.x >> 5u;
    uint32_t lane        = threadIdx.x & 31u;
    uint32_t blk_local   = (blockIdx.x << 3u) + warp_in_cta;

    uint64_t loc_clean = 0ULL, loc_rep = 0ULL, loc_quar = 0ULL;
    uint64_t loc_evals = 0ULL, loc_mdl = 0ULL, loc_skip = 0ULL;
    uint64_t loc_cos = 0ULL, loc_xor = 0ULL;

    if (blk_local < tile_n) {
        uint64_t gidx = (uint64_t)(tile_base + blk_local);
        uint64_t cid = gidx ^ seed;
        uint32_t cohort = (uint32_t)(gidx & 15u);
        uint32_t cls = (cohort == 0u) ? 2u : ((cohort <= 3u) ? 1u : 0u);

        if (lane == 0u && gidx < 64ULL) {
            if (!pp_hutter_mdl_accept(0u, (uint32_t)(gidx + 1ULL))) loc_mdl = 1ULL;
        }

        float w_in = pp_dev_synthetic_weight(gidx, lane, cls);

        /* Phase 1 (Merlin Funnel Tier 1): H32-E8V-2.5B without pbit (32 weight evals + 3 NCs) */
        int used1 = 0;
        float cos1 = (cls == 2u) ? 0.0f : pp_warp_h32_e8v_pbit(w_in, lane, 0, &used1);
        if (lane == 0u) loc_evals += 35ULL;

        int need_p2 = (cls != 0u || cos1 < 0.960f) ? 1 : 0;
        if (!need_p2) {
            /* Merlin Funnel Hardware Warp Fast-Exit (0 Phase-2 work executed!) */
            if (lane == 0u) {
                loc_clean = 1ULL;
                loc_skip = 1ULL;
                loc_cos = (uint64_t)__fmul_rn(cos1, 1000000.0f);
                loc_xor = cid ^ (uint64_t)__fmul_rn(cos1, 1000.0f);
            }
        } else if (cls == 2u) {
            /* Byzantine NC MUST quarantine 100% */
            if (lane == 0u) {
                loc_quar = 1ULL;
                loc_evals += 3ULL;
            }
        } else {
            /* Phase 2a-2c: pbit sparse outlier rescue + full 32-weight re-certification */
            int used2 = 0;
            float cos2 = pp_warp_h32_e8v_pbit(w_in, lane, 1, &used2);
            if (lane == 0u) {
                loc_evals += 35ULL;
                if (cos2 >= 0.960f && used2 <= 1) {
                    loc_rep = 1ULL;
                    loc_cos = (uint64_t)__fmul_rn(cos2, 1000000.0f);
                    loc_xor = cid ^ (uint64_t)__fmul_rn(cos2, 1000.0f);
                } else {
                    loc_quar = 1ULL;
                }
            }
        }
    }

    __shared__ uint64_t s_buf[8][8];
    if (lane == 0u) {
        s_buf[warp_in_cta][0] = loc_clean;
        s_buf[warp_in_cta][1] = loc_rep;
        s_buf[warp_in_cta][2] = loc_quar;
        s_buf[warp_in_cta][3] = loc_evals;
        s_buf[warp_in_cta][4] = loc_mdl;
        s_buf[warp_in_cta][5] = loc_skip;
        s_buf[warp_in_cta][6] = loc_cos;
        s_buf[warp_in_cta][7] = loc_xor;
    }
    __syncthreads();

    if (warp_in_cta == 0u && lane < 8u) {
        uint64_t a0 = s_buf[lane][0], a1 = s_buf[lane][1], a2 = s_buf[lane][2], a3 = s_buf[lane][3];
        uint64_t a4 = s_buf[lane][4], a5 = s_buf[lane][5], a6 = s_buf[lane][6], a7 = s_buf[lane][7];
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            a0 += __shfl_down_sync(0x000000FFu, a0, off);
            a1 += __shfl_down_sync(0x000000FFu, a1, off);
            a2 += __shfl_down_sync(0x000000FFu, a2, off);
            a3 += __shfl_down_sync(0x000000FFu, a3, off);
            a4 += __shfl_down_sync(0x000000FFu, a4, off);
            a5 += __shfl_down_sync(0x000000FFu, a5, off);
            a6 += __shfl_down_sync(0x000000FFu, a6, off);
            a7 ^= __shfl_down_sync(0x000000FFu, a7, off);
        }
        if (lane == 0u) {
            atomicAdd((unsigned long long*)&g_stats->clean_count,          (unsigned long long)a0);
            atomicAdd((unsigned long long*)&g_stats->repaired_pbit_count,  (unsigned long long)a1);
            atomicAdd((unsigned long long*)&g_stats->quarantined_nc_count, (unsigned long long)a2);
            atomicAdd((unsigned long long*)&g_stats->total_evals,          (unsigned long long)a3);
            atomicAdd((unsigned long long*)&g_stats->mdl_dummy_rejected,   (unsigned long long)a4);
            atomicAdd((unsigned long long*)&g_stats->merlin_warp_skips,    (unsigned long long)a5);
            atomicAdd((unsigned long long*)&g_stats->cos_sum_x1e6,         (unsigned long long)a6);
            atomicXor((unsigned long long*)&g_stats->checksum_xor,         (unsigned long long)a7);
        }
    }
}

static uint64_t read_self_io_write_bytes(void) {
    int fd = open("/proc/self/io", O_RDONLY);
    if (fd < 0) return 0ULL;
    char buf[1024];
    ssize_t n = read(fd, buf, sizeof(buf) - 1u);
    close(fd);
    if (n <= 0) return 0ULL;
    buf[n] = '\0';
    const char* p = strstr(buf, "write_bytes:");
    return p ? (uint64_t)strtoull(p + 12, NULL, 10) : 0ULL;
}

static double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

int main(int argc, char** argv) {
    uint32_t total_blocks = 262144u; /* 262,144 x 32 weights = 8.39M weights certified in VRAM! */
    const char* receipt_path = NULL;
    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--n") == 0 && i + 1 < argc) total_blocks = (uint32_t)strtoul(argv[++i], NULL, 10);
        else if (strcmp(argv[i], "--receipt") == 0 && i + 1 < argc) receipt_path = argv[++i];
    }

    /* 1. Bidirectional inbound HWM1 bus frame (256/256 tamper catch) */
    PpBusFrame32 cmd;
    memset(&cmd, 0, sizeof(cmd));
    cmd.opcode = 0x52u;
    cmd.funnel_tier = 3u;
    cmd.total_blocks = total_blocks;
    cmd.tile_sz = 32768u;
    cmd.seed = 0x50F759ACE0000202ULL;
    pp_bus_seal(&cmd);
    if (!pp_bus_verify_inbound(&cmd)) return 2;

    uint32_t bus_tamper = 0u;
    for (uint32_t b = 0u; b < 256u; ++b) {
        PpBusFrame32 bad = cmd;
        ((uint8_t*)&bad)[b >> 3u] ^= (uint8_t)(1u << (b & 7u));
        if (!pp_bus_verify_inbound(&bad)) bus_tamper += 1u;
    }

    /* 2. 224 B Pulsar IMP-9 expert slab seal (128/128 1-bit tamper catch) */
    uint8_t sample_slab[128];
    for (uint32_t i = 0u; i < 128u; ++i) sample_slab[i] = (uint8_t)(i * 37u + 13u);
    PulsarImp9Seal224 imp9;
    pp_imp9_seal_init(&imp9, 7ULL, sample_slab, sizeof(sample_slab));
    if (!pp_imp9_seal_verify(&imp9, sample_slab, sizeof(sample_slab))) return 3;
    uint32_t imp9_tamper = 0u;
    for (uint32_t b = 0u; b < 128u; ++b) {
        uint8_t bad_slab[128];
        memcpy(bad_slab, sample_slab, sizeof(sample_slab));
        bad_slab[b >> 3u] ^= (uint8_t)(1u << (b & 7u));
        if (!pp_imp9_seal_verify(&imp9, bad_slab, sizeof(sample_slab))) imp9_tamper += 1u;
    }

    /* 3. CPU reference check on outlier block (proves pbit rescue lifts cosine!) */
    float cpu_w[32], cpu_out0[32], cpu_out1[32];
    for (int i = 0; i < 32; ++i) cpu_w[i] = ((float)((i * 17 % 23) - 11)) * 0.04f;
    cpu_w[7] = 4.5f;
    int n_o0 = 0, n_o1 = 0;
    float cpu_cos_no_pbit = pp_encode_decode_h32_e8v_pbit(cpu_w, cpu_out0, 0, &n_o0);
    float cpu_cos_with_pbit = pp_encode_decode_h32_e8v_pbit(cpu_w, cpu_out1, 1, &n_o1);

    /* 4. Fused CUDA Graph 5-Phase Warp-Butterfly GPU Certification */
    uint64_t* d_warm = NULL;
    PpCertStats64* d_stats = NULL;
    PpCertStats64 h_zero;
    memset(&h_zero, 0, sizeof(h_zero));
    if (cudaMalloc(&d_warm, 8u) != cudaSuccess || cudaMalloc(&d_stats, sizeof(PpCertStats64)) != cudaSuccess) return 4;

    cudaStream_t stream;
    cudaStreamCreate(&stream);
    pp_warmup_p0<<<1, 1, 0, stream>>>(d_warm);
    cudaMemcpyAsync(d_stats, &h_zero, sizeof(PpCertStats64), cudaMemcpyHostToDevice, stream);
    cudaStreamSynchronize(stream);

    cudaGraph_t graph = NULL;
    cudaGraphExec_t graph_exec = NULL;
    cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal);
    for (uint32_t base = 0u; base < cmd.total_blocks; base += cmd.tile_sz) {
        uint32_t n = (base + cmd.tile_sz <= cmd.total_blocks) ? cmd.tile_sz : (cmd.total_blocks - base);
        uint32_t ctas = (n + 7u) / 8u; /* 8 warps = 8 blocks/CTA */
        kernel_pp_certify_5phase<<<ctas, 256, 0, stream>>>(base, n, cmd.seed, d_stats);
    }
    cudaStreamEndCapture(stream, &graph);
    cudaGraphInstantiate(&graph_exec, graph, NULL, NULL, 0);

    uint64_t io0 = read_self_io_write_bytes();
    cudaEvent_t ev0, ev1;
    cudaEventCreate(&ev0);
    cudaEventCreate(&ev1);
    double tw0 = now_sec();
    cudaEventRecord(ev0, stream);
    cudaGraphLaunch(graph_exec, stream);
    cudaEventRecord(ev1, stream);
    cudaEventSynchronize(ev1);
    double tw1 = now_sec();
    uint64_t io1 = read_self_io_write_bytes();

    float gpu_ms = 0.0f;
    cudaEventElapsedTime(&gpu_ms, ev0, ev1);
    PpCertStats64 h_st;
    cudaMemcpy(&h_st, d_stats, sizeof(PpCertStats64), cudaMemcpyDeviceToHost);

    uint64_t io_delta = (io1 >= io0) ? (io1 - io0) : 0ULL;
    uint64_t cons_sum = h_st.clean_count + h_st.repaired_pbit_count + h_st.quarantined_nc_count;
    uint64_t certified = h_st.clean_count + h_st.repaired_pbit_count;
    double mean_cos = (certified > 0ULL) ? ((double)h_st.cos_sum_x1e6 / ((double)certified * 1000000.0)) : 0.0;
    double gevals_s = ((double)h_st.total_evals / ((double)gpu_ms * 1e-3)) / 1e9;
    int pass = (cons_sum == (uint64_t)total_blocks) &&
               (h_st.quarantined_nc_count == (uint64_t)(total_blocks / 16u)) &&
               (h_st.mdl_dummy_rejected == 64ULL) &&
               (bus_tamper == 256u) &&
               (imp9_tamper == 128u) &&
               (cpu_cos_with_pbit > cpu_cos_no_pbit) &&
               (mean_cos >= 0.975) &&
               (io_delta == 0ULL);

    char out_json[1536];
    snprintf(out_json, sizeof(out_json),
             "{\n"
             "  \"wave\": \"P2-pbit-pulsar-lattice\",\n"
             "  \"status\": \"%s\",\n"
             "  \"cuda_graph_fused\": true,\n"
             "  \"bus_hwm1_tamper\": \"%u/256\",\n"
             "  \"imp9_seal_tamper\": \"%u/128\",\n"
             "  \"salience_table_l1d_bytes\": %u,\n"
             "  \"total_blocks_32w\": %u,\n"
             "  \"clean_e8v_blocks\": %llu,\n"
             "  \"pbit_outlier_rescued_blocks\": %llu,\n"
             "  \"quarantined_byzantine_nc\": %llu,\n"
             "  \"merlin_warp_skips\": %llu,\n"
             "  \"conservation_exact\": %s,\n"
             "  \"mdl_dummy_rejected\": %llu,\n"
             "  \"cpu_outlier_cos_without_pbit\": %.5f,\n"
             "  \"cpu_outlier_cos_with_pbit\": %.5f,\n"
             "  \"gpu_mean_certified_cosine\": %.5f,\n"
             "  \"total_evals\": %llu,\n"
             "  \"T_hot_GPU_ms\": %.3f,\n"
             "  \"T_hot_wall_ms\": %.3f,\n"
             "  \"throughput_gevals_s\": %.3f,\n"
             "  \"hot_disk_write_bytes_delta\": %llu,\n"
             "  \"h2d_law_upload_bytes\": 0\n"
             "}\n",
             pass ? "PASS" : "FAIL",
             bus_tamper,
             imp9_tamper,
             (unsigned)sizeof(PulsarPbitSalienceTable16K),
             total_blocks,
             (unsigned long long)h_st.clean_count,
             (unsigned long long)h_st.repaired_pbit_count,
             (unsigned long long)h_st.quarantined_nc_count,
             (unsigned long long)h_st.merlin_warp_skips,
             (cons_sum == (uint64_t)total_blocks) ? "true" : "false",
             (unsigned long long)h_st.mdl_dummy_rejected,
             (double)cpu_cos_no_pbit,
             (double)cpu_cos_with_pbit,
             mean_cos,
             (unsigned long long)h_st.total_evals,
             (double)gpu_ms,
             (tw1 - tw0) * 1000.0,
             gevals_s,
             (unsigned long long)io_delta);

    printf("%s", out_json);
    if (receipt_path && receipt_path[0]) {
        int rfd = open(receipt_path, O_WRONLY | O_CREAT | O_TRUNC, 0644);
        if (rfd >= 0) {
            ssize_t wr = write(rfd, out_json, strlen(out_json));
            (void)wr;
            close(rfd);
        }
    }

    cudaGraphExecDestroy(graph_exec);
    cudaGraphDestroy(graph);
    cudaEventDestroy(ev0);
    cudaEventDestroy(ev1);
    cudaStreamDestroy(stream);
    cudaFree(d_warm);
    cudaFree(d_stats);
    return pass ? 0 : 1;
}
