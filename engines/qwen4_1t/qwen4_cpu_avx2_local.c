/*
 * qwen4_cpu_avx2_local.c — High-Speed 256-Bit AVX2 Stay-Local Cold-Expert Engine
 * for Qwen4-35B-A3B (`Q4_0` 4.5-bit + `Q2LM` 2.25-bit).
 *
 * Key architecture properties:
 *   - True 256-bit AVX2 `_mm256_maddubs_epi16` + `_mm256_madd_epi16` (32 MACs/op, 0 LUTs)
 *   - Condvar-sleeping worker pool pinned to physical cores 1..5 (Core 0 stays 100% free
 *     for CUDA driver & main thread — zero busy-spin starvation!)
 *   - Supports both T=1 and T>1 (SC-051 draft verify & B=4 batched decode) cold offload
 *   - Compiled with: gcc -O3 -std=c11 -mavx2 -ffp-contract=off -Wall -Wextra -Werror
 */
#define _POSIX_C_SOURCE 200809L
#define _GNU_SOURCE
#include "qwen4_cpu_avx2_local.h"

#include <immintrin.h>
#include <math.h>
#include <pthread.h>
#include <sched.h>
#include <stdlib.h>
#include <string.h>

static inline float q4_f16_to_f32(uint16_t h) {
    uint32_t s = ((uint32_t)(h & 0x8000u)) << 16;
    uint32_t e = (h >> 10) & 0x1Fu;
    uint32_t m = h & 0x3FFu;
    uint32_t f;
    if (e == 0u) {
        if (m == 0u) {
            f = s;
        } else {
            e = 1u;
            while ((m & 0x400u) == 0u) { m <<= 1; e--; }
            m &= 0x3FFu;
            f = s | ((e + 112u) << 23) | (m << 13);
        }
    } else if (e == 31u) {
        f = s | 0x7F800000u | (m << 13);
    } else {
        f = s | ((e + 112u) << 23) | (m << 13);
    }
    float out;
    memcpy(&out, &f, 4);
    return out;
}

static inline uint16_t q4_f32_to_f16(float x) {
    uint32_t f;
    memcpy(&f, &x, 4);
    uint32_t s = (f >> 16) & 0x8000u;
    int32_t  e = (int32_t)((f >> 23) & 0xFFu) - 127;
    uint32_t m = f & 0x7FFFFFu;
    if (e > 15) return (uint16_t)(s | 0x7BFFu);
    if (e < -14) return (uint16_t)s;
    uint32_t he = (uint32_t)(e + 15);
    uint32_t hm = (m + 0x1000u) >> 13;
    if (hm >= 0x400u) { hm = 0u; he++; }
    if (he >= 31u) return (uint16_t)(s | 0x7BFFu);
    return (uint16_t)(s | (he << 10) | hm);
}

static inline float q4_fast_silu(float x) {
    return x / (1.0f + expf(-x));
}

void q4_cpu_avx2_quantize_x64(const float *x, Q4Avx2ActGrp64 *out_grps, int cols) {
    const int ngrps = cols >> 6;
    for (int g = 0; g < ngrps; ++g) {
        const float *xp = x + (g << 6);
        float amax = 0.0f;
        for (int i = 0; i < 64; ++i) {
            float av = fabsf(xp[i]);
            if (av > amax) amax = av;
        }
        float sc = (amax > 1e-12f) ? (amax / 127.0f) : 0.0f;
        float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
        Q4Avx2ActGrp64 *dst = &out_grps[g];
        dst->scale = sc;
        int32_t sq = 0;
        for (int s = 0; s < 16; ++s) {
            int c0 = s << 2;
            int q0 = (int)lrintf(xp[c0 + 0] * inv);
            int q1 = (int)lrintf(xp[c0 + 1] * inv);
            int q2 = (int)lrintf(xp[c0 + 2] * inv);
            int q3 = (int)lrintf(xp[c0 + 3] * inv);
            if (q0 < -127) q0 = -127; else if (q0 > 127) q0 = 127;
            if (q1 < -127) q1 = -127; else if (q1 > 127) q1 = 127;
            if (q2 < -127) q2 = -127; else if (q2 > 127) q2 = 127;
            if (q3 < -127) q3 = -127; else if (q3 > 127) q3 = 127;
            dst->p0[s] = (int8_t)q0;
            dst->p1[s] = (int8_t)q1;
            dst->p2[s] = (int8_t)q2;
            dst->p3[s] = (int8_t)q3;
            sq += q0 + q1 + q2 + q3;
        }
        dst->sum_q = sq;
    }
}

void q4_cpu_avx2_quantize_x32(const float *x, Q4Avx2ActGrp32 *out_grps, int cols) {
    const int ngrps = cols >> 5;
    for (int g = 0; g < ngrps; ++g) {
        const float *xp = x + (g << 5);
        float amax = 0.0f;
        for (int i = 0; i < 32; ++i) {
            float av = fabsf(xp[i]);
            if (av > amax) amax = av;
        }
        float sc = (amax > 1e-12f) ? (amax / 127.0f) : 0.0f;
        float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
        Q4Avx2ActGrp32 *dst = &out_grps[g];
        dst->scale = sc;
        int32_t sq = 0;
        for (int s = 0; s < 16; ++s) {
            int q0 = (int)lrintf(xp[2 * s + 0] * inv);
            int q1 = (int)lrintf(xp[2 * s + 1] * inv);
            if (q0 < -127) q0 = -127; else if (q0 > 127) q0 = 127;
            if (q1 < -127) q1 = -127; else if (q1 > 127) q1 = 127;
            dst->lo[s] = (int8_t)q0;
            dst->hi[s] = (int8_t)q1;
            sq += q0 + q1;
        }
        dst->sum_q = sq;
    }
}

/* 256-bit AVX2 Q4_0 dot product (32 MACs per single `_mm256_maddubs_epi16`, 0 LUTs!):
 *   sum_{i=0..31} (q_i - 8) * x_q[i] = sum(q_i * x_q[i]) - 8 * sum_q.
 *   Max pair sum in int16 = 2 * 15 * 127 = 3,810 << 32,767 (exact, zero overflow!). */
static inline float q4_q40_dot_row_avx2(const uint8_t *qs_row,
                                        const uint16_t *d_row,
                                        const Q4Avx2ActGrp32 *x_grps,
                                        int ngrps) {
    float acc = 0.0f;
#ifdef __AVX2__
    const __m128i mask0f = _mm_set1_epi8(0x0F);
    const __m256i ones16 = _mm256_set1_epi16(1);
    for (int g = 0; g < ngrps; ++g) {
        const uint8_t *qb = qs_row + ((size_t)g << 4); /* 16 bytes = 32 nibbles */
        const Q4Avx2ActGrp32 *xg = &x_grps[g];
        float sc = q4_f16_to_f32(d_row[g]) * xg->scale;

        __m128i raw = _mm_loadu_si128((const __m128i *)qb);
        __m128i wlo = _mm_and_si128(raw, mask0f);
        __m128i whi = _mm_and_si128(_mm_srli_epi16(raw, 4), mask0f);
        __m256i w32 = _mm256_inserti128_si256(_mm256_castsi128_si256(wlo), whi, 1);
        __m256i x32 = _mm256_loadu_si256((const __m256i *)xg->lo); /* contiguous lo[16], hi[16] */

        __m256i p16 = _mm256_maddubs_epi16(w32, x32);
        __m256i s32 = _mm256_madd_epi16(p16, ones16);
        __m128i lo4 = _mm256_castsi256_si128(s32);
        __m128i hi4 = _mm256_extracti128_si256(s32, 1);
        __m128i s4  = _mm_add_epi32(lo4, hi4);
        s4 = _mm_add_epi32(s4, _mm_shuffle_epi32(s4, 0x4E));
        s4 = _mm_add_epi32(s4, _mm_shuffle_epi32(s4, 0xB1));
        int32_t cdot = _mm_cvtsi128_si32(s4);
        int32_t dot  = cdot - (xg->sum_q << 3);
        acc += (float)dot * sc;
    }
#else
    for (int g = 0; g < ngrps; ++g) {
        const uint8_t *qb = qs_row + ((size_t)g << 4);
        const Q4Avx2ActGrp32 *xg = &x_grps[g];
        float sc = q4_f16_to_f32(d_row[g]) * xg->scale;
        int32_t cdot = 0;
        for (int s = 0; s < 16; ++s) {
            uint8_t b = qb[s];
            cdot += (int32_t)(b & 0x0Fu) * (int32_t)xg->lo[s];
            cdot += (int32_t)(b >> 4)    * (int32_t)xg->hi[s];
        }
        acc += (float)(cdot - (xg->sum_q << 3)) * sc;
    }
#endif
    return acc;
}

static inline float q4_q2lm_dot_row_avx2(const uint8_t *qs_row,
                                         const uint16_t *d_row,
                                         const Q4Avx2ActGrp64 *x_grps,
                                         int ngrps) {
    float acc = 0.0f;
#ifdef __AVX2__
    const __m128i mask3_128  = _mm_set1_epi8(0x03);
    const __m128i ones16_128 = _mm_set1_epi16(1);
    for (int g = 0; g < ngrps; ++g) {
        const uint8_t *qb = qs_row + ((size_t)g << 4);
        const Q4Avx2ActGrp64 *xg = &x_grps[g];
        float sc = q4_f16_to_f32(d_row[g]) * xg->scale;

        __m128i v  = _mm_loadu_si128((const __m128i *)qb);
        __m128i w0 = _mm_and_si128(v, mask3_128);
        __m128i w1 = _mm_and_si128(_mm_srli_epi16(v, 2), mask3_128);
        __m128i w2 = _mm_and_si128(_mm_srli_epi16(v, 4), mask3_128);
        __m128i w3 = _mm_and_si128(_mm_srli_epi16(v, 6), mask3_128);

        __m128i p0 = _mm_maddubs_epi16(w0, _mm_loadu_si128((const __m128i *)xg->p0));
        __m128i p1 = _mm_maddubs_epi16(w1, _mm_loadu_si128((const __m128i *)xg->p1));
        __m128i p2 = _mm_maddubs_epi16(w2, _mm_loadu_si128((const __m128i *)xg->p2));
        __m128i p3 = _mm_maddubs_epi16(w3, _mm_loadu_si128((const __m128i *)xg->p3));

        __m128i s16 = _mm_add_epi16(_mm_add_epi16(p0, p1), _mm_add_epi16(p2, p3));
        __m128i s32 = _mm_madd_epi16(s16, ones16_128);
        s32 = _mm_add_epi32(s32, _mm_shuffle_epi32(s32, 0x4E));
        s32 = _mm_add_epi32(s32, _mm_shuffle_epi32(s32, 0xB1));
        int32_t cdot = _mm_cvtsi128_si32(s32);
        int32_t dot  = (cdot << 1) - 3 * xg->sum_q;
        acc += (float)dot * sc;
    }
#else
    for (int g = 0; g < ngrps; ++g) {
        const uint8_t *qb = qs_row + ((size_t)g << 4);
        const Q4Avx2ActGrp64 *xg = &x_grps[g];
        float sc = q4_f16_to_f32(d_row[g]) * xg->scale;
        int32_t cdot = 0;
        for (int s = 0; s < 16; ++s) {
            uint32_t b = qb[s];
            cdot += (int32_t)((b >> 0) & 3u) * (int32_t)xg->p0[s];
            cdot += (int32_t)((b >> 2) & 3u) * (int32_t)xg->p1[s];
            cdot += (int32_t)((b >> 4) & 3u) * (int32_t)xg->p2[s];
            cdot += (int32_t)((b >> 6) & 3u) * (int32_t)xg->p3[s];
        }
        acc += (float)((cdot << 1) - 3 * xg->sum_q) * sc;
    }
#endif
    return acc;
}

void q4_cpu_avx2_q2lm_expert_single(const uint8_t *exp_slab,
                                    const Q4Avx2ActGrp64 *x_grps,
                                    float route_weight,
                                    float *out_acc) {
    const uint8_t  *qs_gu = exp_slab + Q4_Q2LM_GU_QS_OFF;
    const uint16_t *d_gu  = (const uint16_t *)(exp_slab + Q4_Q2LM_GU_D_OFF);
    const uint8_t  *qs_dn = exp_slab + Q4_Q2LM_DN_QS_OFF;
    const uint16_t *d_dn  = (const uint16_t *)(exp_slab + Q4_Q2LM_DN_D_OFF);

    float mid[Q4_AVX_INTER];
    const int ngrps_gu = Q4_AVX_DIM >> 6;
    const size_t gu_qs_stride = Q4_AVX_DIM >> 2;
    for (int j = 0; j < Q4_AVX_INTER; ++j) {
        float g_val = q4_q2lm_dot_row_avx2(qs_gu + (size_t)j * gu_qs_stride,
                                           d_gu  + (size_t)j * (size_t)ngrps_gu,
                                           x_grps, ngrps_gu);
        float u_val = q4_q2lm_dot_row_avx2(qs_gu + (size_t)(j + Q4_AVX_INTER) * gu_qs_stride,
                                           d_gu  + (size_t)(j + Q4_AVX_INTER) * (size_t)ngrps_gu,
                                           x_grps, ngrps_gu);
        mid[j] = q4_fast_silu(g_val) * u_val;
    }

    Q4Avx2ActGrp64 mid_grps[Q4_AVX_INTER >> 6];
    q4_cpu_avx2_quantize_x64(mid, mid_grps, Q4_AVX_INTER);

    const int ngrps_dn = Q4_AVX_INTER >> 6;
    const size_t dn_qs_stride = Q4_AVX_INTER >> 2;
    for (int r = 0; r < Q4_AVX_DIM; ++r) {
        float v = q4_q2lm_dot_row_avx2(qs_dn + (size_t)r * dn_qs_stride,
                                       d_dn  + (size_t)r * (size_t)ngrps_dn,
                                       mid_grps, ngrps_dn);
        out_acc[r] += v * route_weight;
    }
}

void q4_cpu_avx2_q40_expert_single(const uint8_t *exp_slab,
                                   const Q4Avx2ActGrp32 *x_grps,
                                   float route_weight,
                                   float *out_acc) {
    const uint8_t  *qs_gu = exp_slab + 0u;
    const uint16_t *d_gu  = (const uint16_t *)(exp_slab + 1048576u);
    const uint8_t  *qs_dn = exp_slab + 1179648u;
    const uint16_t *d_dn  = (const uint16_t *)(exp_slab + 1703936u);

    float mid[Q4_AVX_INTER];
    for (int j = 0; j < Q4_AVX_INTER; ++j) {
        float g_val = q4_q40_dot_row_avx2(qs_gu + (size_t)j * 1024u,
                                          d_gu  + (size_t)j * 64u, x_grps, 64);
        float u_val = q4_q40_dot_row_avx2(qs_gu + (size_t)(j + Q4_AVX_INTER) * 1024u,
                                          d_gu  + (size_t)(j + Q4_AVX_INTER) * 64u, x_grps, 64);
        mid[j] = q4_fast_silu(g_val) * u_val;
    }
    Q4Avx2ActGrp32 mid_grps[Q4_AVX_INTER >> 5]; /* 16 groups */
    q4_cpu_avx2_quantize_x32(mid, mid_grps, Q4_AVX_INTER);

    for (int r = 0; r < Q4_AVX_DIM; ++r) {
        float v = q4_q40_dot_row_avx2(qs_dn + (size_t)r * 256u,
                                      d_dn  + (size_t)r * 16u, mid_grps, 16);
        out_acc[r] += v * route_weight;
    }
}

/* ============================================================================
 * Persistent Condvar-Sleeping Worker Pool (Pinned to Cores 1..5; Core 0 Free!)
 * ============================================================================ */
struct Q4CpuAvx2Pool {
    int n_threads;
    pthread_t threads[Q4_AVX_MAX_THREADS];
    pthread_mutex_t mu;
    pthread_cond_t  cv_work;
    pthread_cond_t  cv_done;

    const uint8_t *slabs[Q4_AVX_MAX_COLD];
    int            tok_ids[Q4_AVX_MAX_COLD];
    float          wts[Q4_AVX_MAX_COLD];
    int            n_cold;
    int            quant_mode;
    int            n_toks;
    Q4Avx2ActGrp64 x_grps64[Q4_AVX_MAX_TOK][Q4_AVX_DIM >> 6];
    Q4Avx2ActGrp32 x_grps32[Q4_AVX_MAX_TOK][Q4_AVX_DIM >> 5];
    float          partial_out[Q4_AVX_MAX_THREADS][Q4_AVX_MAX_TOK * Q4_AVX_DIM];
    float         *target_out;

    uint64_t job_epoch;
    int      workers_done;
    int      shutdown;
};

typedef struct {
    Q4CpuAvx2Pool *pool;
    int            tid;
} Q4WorkerArg;

static Q4WorkerArg g_worker_args[Q4_AVX_MAX_THREADS];

static void *q4_avx2_worker_main(void *arg) {
    Q4WorkerArg *wa = (Q4WorkerArg *)arg;
    Q4CpuAvx2Pool *p = wa->pool;
    const int tid = wa->tid;

    /* Pin to physical core (tid + 1) -> Cores 1..5, keeping Core 0 100% free for CUDA driver! */
    cpu_set_t cs;
    CPU_ZERO(&cs);
    CPU_SET(tid + 1, &cs);
    (void)pthread_setaffinity_np(pthread_self(), sizeof(cs), &cs);

    uint64_t seen_epoch = 0ULL;
    for (;;) {
        pthread_mutex_lock(&p->mu);
        while (p->job_epoch == seen_epoch && !p->shutdown) {
            pthread_cond_wait(&p->cv_work, &p->mu);
        }
        if (p->shutdown) {
            pthread_mutex_unlock(&p->mu);
            break;
        }
        seen_epoch = p->job_epoch;
        const int nc = p->n_cold;
        const int nt = p->n_threads;
        const int qm = p->quant_mode;
        const int ntok = p->n_toks;
        pthread_mutex_unlock(&p->mu);

        float *my_out = p->partial_out[tid];
        memset(my_out, 0, sizeof(float) * (size_t)ntok * Q4_AVX_DIM);

        for (int i = tid; i < nc; i += nt) {
            int tok = p->tok_ids[i];
            float *dst = my_out + (size_t)tok * Q4_AVX_DIM;
            if (qm == 3) {
                q4_cpu_avx2_q2lm_expert_single(p->slabs[i], p->x_grps64[tok], p->wts[i], dst);
            } else {
                q4_cpu_avx2_q40_expert_single(p->slabs[i], p->x_grps32[tok], p->wts[i], dst);
            }
        }

        pthread_mutex_lock(&p->mu);
        p->workers_done++;
        if (p->workers_done == p->n_threads) {
            pthread_cond_signal(&p->cv_done);
        }
        pthread_mutex_unlock(&p->mu);
    }
    return NULL;
}

Q4CpuAvx2Pool *q4_cpu_avx2_pool_create(int n_threads) {
    if (n_threads < 1) n_threads = 1;
    if (n_threads > Q4_AVX_MAX_THREADS) n_threads = Q4_AVX_MAX_THREADS;
    Q4CpuAvx2Pool *p = NULL;
    if (posix_memalign((void **)&p, 64, sizeof(Q4CpuAvx2Pool)) != 0 || !p) return NULL;
    memset(p, 0, sizeof(*p));
    p->n_threads = n_threads;
    p->workers_done = n_threads;
    pthread_mutex_init(&p->mu, NULL);
    pthread_cond_init(&p->cv_work, NULL);
    pthread_cond_init(&p->cv_done, NULL);
    for (int t = 0; t < n_threads; ++t) {
        g_worker_args[t].pool = p;
        g_worker_args[t].tid  = t;
        pthread_create(&p->threads[t], NULL, q4_avx2_worker_main, &g_worker_args[t]);
    }
    return p;
}

void q4_cpu_avx2_pool_destroy(Q4CpuAvx2Pool *p) {
    if (!p) return;
    pthread_mutex_lock(&p->mu);
    p->shutdown = 1;
    pthread_cond_broadcast(&p->cv_work);
    pthread_mutex_unlock(&p->mu);
    for (int t = 0; t < p->n_threads; ++t) {
        pthread_join(p->threads[t], NULL);
    }
    pthread_cond_destroy(&p->cv_work);
    pthread_cond_destroy(&p->cv_done);
    pthread_mutex_destroy(&p->mu);
    free(p);
}

void q4_cpu_avx2_submit_cold_multi_tok(Q4CpuAvx2Pool *p,
                                       const uint8_t *const *slabs,
                                       const int *tok_ids,
                                       const float *wts,
                                       int n_cold,
                                       int quant_mode,
                                       const float *x_f32_all,
                                       int T,
                                       float *out_acc_all) {
    if (!p || n_cold <= 0 || T <= 0) return;
    if (n_cold > Q4_AVX_MAX_COLD) n_cold = Q4_AVX_MAX_COLD;
    if (T > Q4_AVX_MAX_TOK) T = Q4_AVX_MAX_TOK;

    /* Quantize only tokens that actually appear in cold jobs */
    uint8_t tok_seen[Q4_AVX_MAX_TOK];
    memset(tok_seen, 0, sizeof(tok_seen));
    for (int i = 0; i < n_cold; ++i) {
        int tk = tok_ids[i];
        if (tk >= 0 && tk < T) tok_seen[tk] = 1u;
    }
    for (int t = 0; t < T; ++t) {
        if (!tok_seen[t]) continue;
        const float *xt = x_f32_all + (size_t)t * Q4_AVX_DIM;
        if (quant_mode == 3) {
            q4_cpu_avx2_quantize_x64(xt, p->x_grps64[t], Q4_AVX_DIM);
        } else {
            q4_cpu_avx2_quantize_x32(xt, p->x_grps32[t], Q4_AVX_DIM);
        }
    }

    pthread_mutex_lock(&p->mu);
    for (int i = 0; i < n_cold; ++i) {
        p->slabs[i]   = slabs[i];
        p->tok_ids[i] = tok_ids[i];
        p->wts[i]     = wts[i];
    }
    p->n_cold       = n_cold;
    p->quant_mode   = quant_mode;
    p->n_toks       = T;
    p->target_out   = out_acc_all;
    p->workers_done = 0;
    p->job_epoch++;
    pthread_cond_broadcast(&p->cv_work);
    pthread_mutex_unlock(&p->mu);
}

void q4_cpu_avx2_submit_cold_batch(Q4CpuAvx2Pool *p,
                                   const uint8_t *const *slabs,
                                   const float *wts,
                                   int n_cold,
                                   int quant_mode,
                                   const float *x_f32,
                                   float *out_acc) {
    int zero_toks[Q4_AVX_MAX_COLD];
    int nc = (n_cold > Q4_AVX_MAX_COLD) ? Q4_AVX_MAX_COLD : n_cold;
    for (int i = 0; i < nc; ++i) zero_toks[i] = 0;
    q4_cpu_avx2_submit_cold_multi_tok(p, slabs, zero_toks, wts, nc, quant_mode, x_f32, 1, out_acc);
}

void q4_cpu_avx2_wait(Q4CpuAvx2Pool *p) {
    if (!p || p->n_cold <= 0) return;
    pthread_mutex_lock(&p->mu);
    while (p->workers_done < p->n_threads) {
        pthread_cond_wait(&p->cv_done, &p->mu);
    }
    int n_tot = p->n_toks * Q4_AVX_DIM;
    int active_t = (p->n_cold < p->n_threads) ? p->n_cold : p->n_threads;
    float *dst = p->target_out;
    pthread_mutex_unlock(&p->mu);

    memset(dst, 0, sizeof(float) * (size_t)n_tot);
    for (int t = 0; t < active_t; ++t) {
        const float *src = p->partial_out[t];
        for (int d = 0; d < n_tot; ++d) {
            dst[d] += src[d];
        }
    }
    p->n_cold = 0;
}

/* Zero-LUT Algebraic Q2LM Quantizers */
static inline void q4_quantize_group64_f32_to_q2lm(const float w[64], uint8_t qs[16], uint16_t *out_d) {
    float s2 = 0.0f;
    for (int i = 0; i < 64; ++i) s2 += w[i] * w[i];
    float rms = sqrtf(s2 * (1.0f / 64.0f));
    float d_raw = rms * 0.4978f;
    float num = 0.0f, den = 0.0f;
    float inv_d = (d_raw > 1e-12f) ? (1.0f / d_raw) : 0.0f;
    for (int i = 0; i < 64; ++i) {
        float t = w[i] * inv_d;
        uint8_t c = (t < -2.0f) ? 0u : ((t < 0.0f) ? 1u : ((t < 2.0f) ? 2u : 3u));
        float lvl = (float)((int)c * 2 - 3);
        num += w[i] * lvl;
        den += lvl * lvl;
    }
    float d_opt = (den > 0.0f) ? (num / den) : 0.0f;
    if (d_opt < 0.0f) d_opt = d_raw;
    uint16_t d_bits = q4_f32_to_f16(d_opt);
    float d_fp16 = q4_f16_to_f32(d_bits);
    float inv_opt = (d_fp16 > 1e-12f) ? (1.0f / d_fp16) : 0.0f;
    *out_d = d_bits;

    for (int s = 0; s < 16; ++s) {
        int i0 = s << 2;
        float t0 = w[i0 + 0] * inv_opt; uint8_t c0 = (t0 < -2.0f) ? 0u : ((t0 < 0.0f) ? 1u : ((t0 < 2.0f) ? 2u : 3u));
        float t1 = w[i0 + 1] * inv_opt; uint8_t c1 = (t1 < -2.0f) ? 0u : ((t1 < 0.0f) ? 1u : ((t1 < 2.0f) ? 2u : 3u));
        float t2 = w[i0 + 2] * inv_opt; uint8_t c2 = (t2 < -2.0f) ? 0u : ((t2 < 0.0f) ? 1u : ((t2 < 2.0f) ? 2u : 3u));
        float t3 = w[i0 + 3] * inv_opt; uint8_t c3 = (t3 < -2.0f) ? 0u : ((t3 < 0.0f) ? 1u : ((t3 < 2.0f) ? 2u : 3u));
        qs[s] = (uint8_t)(c0 | (c1 << 2) | (c2 << 4) | (c3 << 6));
    }
}

void q4_quantize_f32_to_q2lm(const float *src, int rows, int cols,
                             uint8_t *dst_qs, uint16_t *dst_d) {
    const int ngrps = cols >> 6;
    for (int r = 0; r < rows; ++r) {
        const float *row = src + (size_t)r * (size_t)cols;
        uint8_t  *qrow = dst_qs + (size_t)r * (size_t)(cols >> 2);
        uint16_t *drow = dst_d  + (size_t)r * (size_t)ngrps;
        for (int g = 0; g < ngrps; ++g) {
            q4_quantize_group64_f32_to_q2lm(row + ((size_t)g << 6), qrow + ((size_t)g << 4), &drow[g]);
        }
    }
}

static void q4_repack_q40_mat_to_q2lm(const uint8_t *src_qs, const uint16_t *src_d,
                                      int rows, int cols,
                                      uint8_t *dst_qs, uint16_t *dst_d) {
    const int ngrps64 = cols >> 6;
    const int ngrps32 = cols >> 5;
    float w64[64];
    for (int r = 0; r < rows; ++r) {
        const uint8_t  *sqs = src_qs + (size_t)r * (size_t)(cols >> 1);
        const uint16_t *sd  = src_d  + (size_t)r * (size_t)ngrps32;
        uint8_t        *dqs = dst_qs + (size_t)r * (size_t)(cols >> 2);
        uint16_t       *dd  = dst_d  + (size_t)r * (size_t)ngrps64;
        for (int g = 0; g < ngrps64; ++g) {
            float d0 = q4_f16_to_f32(sd[2 * g + 0]);
            float d1 = q4_f16_to_f32(sd[2 * g + 1]);
            const uint8_t *p0 = sqs + (size_t)(2 * g + 0) * 16u;
            const uint8_t *p1 = sqs + (size_t)(2 * g + 1) * 16u;
            for (int j = 0; j < 16; ++j) {
                w64[2 * j + 0]      = (float)((int)(p0[j] & 0x0Fu) - 8) * d0;
                w64[2 * j + 1]      = (float)((int)(p0[j] >> 4) - 8) * d0;
                w64[32 + 2 * j + 0] = (float)((int)(p1[j] & 0x0Fu) - 8) * d1;
                w64[32 + 2 * j + 1] = (float)((int)(p1[j] >> 4) - 8) * d1;
            }
            q4_quantize_group64_f32_to_q2lm(w64, dqs + ((size_t)g << 4), &dd[g]);
        }
    }
}

void q4_repack_q40_expert_to_q2lm(const uint8_t *src_q40, uint8_t *dst_q2lm) {
    q4_repack_q40_mat_to_q2lm(src_q40 + 0u, (const uint16_t *)(src_q40 + 1048576u),
                              Q4_AVX_GU_ROWS, Q4_AVX_DIM,
                              dst_q2lm + Q4_Q2LM_GU_QS_OFF,
                              (uint16_t *)(dst_q2lm + Q4_Q2LM_GU_D_OFF));
    q4_repack_q40_mat_to_q2lm(src_q40 + 1179648u, (const uint16_t *)(src_q40 + 1703936u),
                              Q4_AVX_DIM, Q4_AVX_INTER,
                              dst_q2lm + Q4_Q2LM_DN_QS_OFF,
                              (uint16_t *)(dst_q2lm + Q4_Q2LM_DN_D_OFF));
}
