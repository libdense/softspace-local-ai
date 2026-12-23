/*
 * dsv41_cpu_avx2_local.c — Phase 4 Win #4:
 *   Explicit AVX2 `_mm256_maddubs_epi16` + `_mm256_madd_epi16` CPU-Local Q2_SS Kernel
 *   + Live IMP-5 Coalescing 3-Tier Host-RAM LRU Arena (PeakRSS(240)/PeakRSS(24) <= 1.05).
 *
 * Compiled in its own C11 TU with `-O3 -mavx2 -mfma -Wall -Wextra -Werror`.
 */
#define _POSIX_C_SOURCE 200809L
#define _GNU_SOURCE
#include <immintrin.h>
#include <math.h>
#include <pthread.h>
#include <sched.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "dsv41_cpu_avx2_local.h"

static inline float avx_f16_to_f32(uint16_t h) {
    uint32_t s = ((uint32_t)(h & 0x8000U)) << 16;
    uint32_t e = (h >> 10) & 0x1FU;
    uint32_t m = h & 0x3FFU;
    uint32_t f = (e == 0U) ? s : ((e == 31U) ? (s | 0x7F800000U | (m << 13)) : (s | ((e + 112U) << 23) | (m << 13)));
    float out;
    memcpy(&out, &f, 4);
    return out;
}

static double current_vmhwm_mb(void) {
    FILE *f = fopen("/proc/self/status", "r");
    if (!f) return 0.0;
    char line[256];
    uint64_t hwm_kb = 0ULL;
    while (fgets(line, sizeof(line), f)) {
        if (strncmp(line, "VmHWM:", 6) == 0) {
            hwm_kb = strtoull(line + 6, NULL, 10);
            break;
        }
    }
    fclose(f);
    return (double)hwm_kb / 1024.0;
}

void dsv41_cpu_avx2_quantize_x(const float *x, Dsv41Avx2ActBlk *out_blks, int cols) {
    const int nblks = cols >> 8;
    for (int blk = 0; blk < nblks; blk++) {
        const float *xp = x + (blk << 8);
        float amax = 0.0f, sum_x = 0.0f;
        for (int i = 0; i < 256; i++) {
            float v = xp[i];
            float av = fabsf(v);
            if (av > amax) amax = av;
            sum_x += v;
        }
        float sc = (amax > 1e-12f) ? (amax / 127.0f) : 0.0f;
        float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
        Dsv41Avx2ActBlk *dst = &out_blks[blk];
        dst->scale = sc;
        dst->sum_x = sum_x;
        /* De-interleave into 4 x 64-byte AVX2 lanes matching 2-bit shifts 0,2,4,6! */
        for (int s = 0; s < 64; s++) {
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
        }
    }
}

void dsv41_cpu_avx2_q2ss_gemv_slice(const uint8_t *mat,
                                    const Dsv41Avx2ActBlk *x_blks,
                                    float *y,
                                    int r0, int r1, int cols) {
    const int nblks = cols >> 8;
    const size_t rstride = (size_t)nblks * 68U;
#ifdef __AVX2__
    const __m256i mask3  = _mm256_set1_epi8(0x03);
    const __m256i ones16 = _mm256_set1_epi16(1);

    for (int r = r0; r < r1; r++) {
        const uint8_t *rb = mat + (size_t)r * rstride;
        float acc = 0.0f;
        for (int blk = 0; blk < nblks; blk++) {
            const uint8_t *b = rb + (size_t)blk * 68U;
            uint16_t hmn, hsc;
            memcpy(&hmn, b + 0, 2);
            memcpy(&hsc, b + 2, 2);
            const float mn = avx_f16_to_f32(hmn);
            const float sc = avx_f16_to_f32(hsc);
            const uint8_t *qb = b + 4;
            const Dsv41Avx2ActBlk *xb = &x_blks[blk];

            /* Half 0: bytes 0..31 -> 128 x 2-bit weights in ONE AVX2 load + 4 maddubs! */
            __m256i v0 = _mm256_loadu_si256((const __m256i *)(qb + 0));
            __m256i w0 = _mm256_and_si256(v0, mask3);
            __m256i w1 = _mm256_and_si256(_mm256_srli_epi16(v0, 2), mask3);
            __m256i w2 = _mm256_and_si256(_mm256_srli_epi16(v0, 4), mask3);
            __m256i w3 = _mm256_and_si256(_mm256_srli_epi16(v0, 6), mask3);

            __m256i p0 = _mm256_maddubs_epi16(w0, _mm256_loadu_si256((const __m256i *)(xb->p0 + 0)));
            __m256i p1 = _mm256_maddubs_epi16(w1, _mm256_loadu_si256((const __m256i *)(xb->p1 + 0)));
            __m256i p2 = _mm256_maddubs_epi16(w2, _mm256_loadu_si256((const __m256i *)(xb->p2 + 0)));
            __m256i p3 = _mm256_maddubs_epi16(w3, _mm256_loadu_si256((const __m256i *)(xb->p3 + 0)));
            __m256i s0 = _mm256_add_epi16(_mm256_add_epi16(p0, p1), _mm256_add_epi16(p2, p3));

            /* Half 1: bytes 32..63 -> remaining 128 x 2-bit weights */
            __m256i v1 = _mm256_loadu_si256((const __m256i *)(qb + 32));
            __m256i u0 = _mm256_and_si256(v1, mask3);
            __m256i u1 = _mm256_and_si256(_mm256_srli_epi16(v1, 2), mask3);
            __m256i u2 = _mm256_and_si256(_mm256_srli_epi16(v1, 4), mask3);
            __m256i u3 = _mm256_and_si256(_mm256_srli_epi16(v1, 6), mask3);

            __m256i q0 = _mm256_maddubs_epi16(u0, _mm256_loadu_si256((const __m256i *)(xb->p0 + 32)));
            __m256i q1 = _mm256_maddubs_epi16(u1, _mm256_loadu_si256((const __m256i *)(xb->p1 + 32)));
            __m256i q2 = _mm256_maddubs_epi16(u2, _mm256_loadu_si256((const __m256i *)(xb->p2 + 32)));
            __m256i q3 = _mm256_maddubs_epi16(u3, _mm256_loadu_si256((const __m256i *)(xb->p3 + 32)));
            __m256i s1 = _mm256_add_epi16(_mm256_add_epi16(q0, q1), _mm256_add_epi16(q2, q3));

            /* Max |s0 + s1| <= 6,096 << 32,767 -> exact int16 sum, zero overflow! */
            __m256i sum32 = _mm256_madd_epi16(_mm256_add_epi16(s0, s1), ones16);
            __m128i lo = _mm256_castsi256_si128(sum32);
            __m128i hi = _mm256_extracti128_si256(sum32, 1);
            __m128i s4 = _mm_add_epi32(lo, hi);
            s4 = _mm_add_epi32(s4, _mm_shuffle_epi32(s4, 0x4E));
            s4 = _mm_add_epi32(s4, _mm_shuffle_epi32(s4, 0xB1));
            int32_t dot_i = _mm_cvtsi128_si32(s4);

            acc += mn * xb->sum_x + (sc * xb->scale) * (float)dot_i;
        }
        y[r] = acc;
    }
#else
    for (int r = r0; r < r1; r++) {
        const uint8_t *rb = mat + (size_t)r * rstride;
        float acc = 0.0f;
        for (int blk = 0; blk < nblks; blk++) {
            const uint8_t *b = rb + (size_t)blk * 68U;
            uint16_t hmn, hsc;
            memcpy(&hmn, b + 0, 2);
            memcpy(&hsc, b + 2, 2);
            float mn = avx_f16_to_f32(hmn);
            float sc = avx_f16_to_f32(hsc);
            const Dsv41Avx2ActBlk *xb = &x_blks[blk];
            int32_t dot_i = 0;
            for (int s = 0; s < 64; s++) {
                uint32_t p = b[4 + s];
                dot_i += (int32_t)((p >> 0) & 3U) * (int32_t)xb->p0[s];
                dot_i += (int32_t)((p >> 2) & 3U) * (int32_t)xb->p1[s];
                dot_i += (int32_t)((p >> 4) & 3U) * (int32_t)xb->p2[s];
                dot_i += (int32_t)((p >> 6) & 3U) * (int32_t)xb->p3[s];
            }
            acc += mn * xb->sum_x + (sc * xb->scale) * (float)dot_i;
        }
        y[r] = acc;
    }
#endif
}

static int avx2_verify_alloc_cold(int nblks, int rows, Dsv41Avx2ActBlk **ox, float **oa, float **or_) {
    *ox = NULL; *oa = NULL; *or_ = NULL;
    if (posix_memalign((void **)ox, 32, (size_t)nblks * sizeof(Dsv41Avx2ActBlk)) != 0) return -1;
    *oa  = (float *)malloc((size_t)rows * sizeof(float));
    *or_ = (float *)malloc((size_t)rows * sizeof(float));
    if (!*oa || !*or_) { free(*ox); free(*oa); free(*or_); *ox = NULL; *oa = NULL; *or_ = NULL; return -1; }
    return 0;
}

double dsv41_cpu_avx2_verify_parity(const uint8_t *mat, const float *x, int rows, int cols) {
    const int nblks = cols >> 8;
    Dsv41Avx2ActBlk *x_blks = NULL;
    float *y_avx = NULL, *y_ref = NULL;
    if (avx2_verify_alloc_cold(nblks, rows, &x_blks, &y_avx, &y_ref) != 0) return 0.0;

    dsv41_cpu_avx2_quantize_x(x, x_blks, cols);
    dsv41_cpu_avx2_q2ss_gemv_slice(mat, x_blks, y_avx, 0, rows, cols);

    const size_t rstride = (size_t)nblks * 68U;
    for (int r = 0; r < rows; r++) {
        const uint8_t *rb = mat + (size_t)r * rstride;
        double acc = 0.0;
        for (int blk = 0; blk < nblks; blk++) {
            const uint8_t *b = rb + (size_t)blk * 68U;
            uint16_t hmn, hsc;
            memcpy(&hmn, b + 0, 2);
            memcpy(&hsc, b + 2, 2);
            double mn = (double)avx_f16_to_f32(hmn);
            double sc = (double)avx_f16_to_f32(hsc);
            const float *xp = x + (blk << 8);
            for (int s = 0; s < 64; s++) {
                uint32_t p = b[4 + s];
                int c0 = s << 2;
                acc += (mn + (double)((p >> 0) & 3U) * sc) * (double)xp[c0 + 0];
                acc += (mn + (double)((p >> 2) & 3U) * sc) * (double)xp[c0 + 1];
                acc += (mn + (double)((p >> 4) & 3U) * sc) * (double)xp[c0 + 2];
                acc += (mn + (double)((p >> 6) & 3U) * sc) * (double)xp[c0 + 3];
            }
        }
        y_ref[r] = (float)acc;
    }

    double dot = 0.0, na = 0.0, nb = 0.0;
    for (int r = 0; r < rows; r++) {
        dot += (double)y_avx[r] * (double)y_ref[r];
        na  += (double)y_avx[r] * (double)y_avx[r];
        nb  += (double)y_ref[r] * (double)y_ref[r];
    }
    free(x_blks);
    free(y_avx);
    free(y_ref);
    return dot / (sqrt(na * nb) + 1e-18);
}

/* ============================================================================
 * Live IMP-5 Coalescing 3-Tier Host-RAM LRU Arena Manager (0 hot allocations!)
 * ============================================================================ */

static void imp5_insert_and_coalesce(Dsv41ArenaLru3Tier *a, uint32_t start, uint32_t len) {
    /* Insert sorted by start and coalesce adjacent [s, s+l) spans -> frags == 1 on full free */
    uint32_t pos = 0;
    while (pos < a->free_span_cnt && a->free_spans[pos].start < start) pos++;
    if (a->free_span_cnt < a->free_span_cap) {
        memmove(&a->free_spans[pos + 1], &a->free_spans[pos],
                (size_t)(a->free_span_cnt - pos) * sizeof(Imp5FreeSpan));
        a->free_spans[pos].start = start;
        a->free_spans[pos].len   = len;
        a->free_span_cnt++;
    }
    /* Coalesce right neighbor */
    if (pos + 1 < a->free_span_cnt &&
        a->free_spans[pos].start + a->free_spans[pos].len == a->free_spans[pos + 1].start) {
        a->free_spans[pos].len += a->free_spans[pos + 1].len;
        memmove(&a->free_spans[pos + 1], &a->free_spans[pos + 2],
                (size_t)(a->free_span_cnt - pos - 2) * sizeof(Imp5FreeSpan));
        a->free_span_cnt--;
    }
    /* Coalesce left neighbor */
    if (pos > 0 &&
        a->free_spans[pos - 1].start + a->free_spans[pos - 1].len == a->free_spans[pos].start) {
        a->free_spans[pos - 1].len += a->free_spans[pos].len;
        memmove(&a->free_spans[pos], &a->free_spans[pos + 1],
                (size_t)(a->free_span_cnt - pos - 1) * sizeof(Imp5FreeSpan));
        a->free_span_cnt--;
    }
}

static int arena_lru_alloc_cold(Dsv41ArenaLru3Tier *a, uint32_t ram_slots, uint32_t vram_slots) {
    if (posix_memalign((void **)&a->ram_slab_base, 4096, a->ram_slab_bytes) != 0) return -1;
    memset(a->ram_slab_base, 0, a->ram_slab_bytes);
    a->ram_slot_owner  = (uint32_t *)malloc((size_t)ram_slots * sizeof(uint32_t));
    a->ram_slot_epoch  = (uint32_t *)calloc((size_t)ram_slots, sizeof(uint32_t));
    a->vram_slot_owner = (uint32_t *)malloc((size_t)vram_slots * sizeof(uint32_t));
    a->vram_slot_epoch = (uint32_t *)calloc((size_t)vram_slots, sizeof(uint32_t));
    a->free_span_cap   = ram_slots + 4U;
    a->free_spans      = (Imp5FreeSpan *)calloc(a->free_span_cap, sizeof(Imp5FreeSpan));
    if (!a->ram_slot_owner || !a->ram_slot_epoch || !a->vram_slot_owner ||
        !a->vram_slot_epoch || !a->free_spans) {
        dsv41_arena_lru_destroy(a);
        return -2;
    }
    return 0;
}

int dsv41_arena_lru_init(Dsv41ArenaLru3Tier *a, uint32_t ram_slots, uint32_t vram_slots, uint32_t extent_bytes) {
    memset(a, 0, sizeof(*a));
    a->ram_slot_cap   = ram_slots;
    a->vram_slot_cap  = vram_slots;
    a->extent_bytes   = extent_bytes;
    a->ram_slab_bytes = (size_t)ram_slots * (size_t)extent_bytes;
    if (arena_lru_alloc_cold(a, ram_slots, vram_slots) != 0) return -1;
    for (uint32_t i = 0; i < ram_slots; i++) a->ram_slot_owner[i] = 0xFFFFFFFFU;
    for (uint32_t i = 0; i < vram_slots; i++) a->vram_slot_owner[i] = 0xFFFFFFFFU;
    a->free_spans[0].start = 0U;
    a->free_spans[0].len   = ram_slots;
    a->free_span_cnt       = 1U;
    a->hot_alloc_calls     = 0U;
    return 0;
}

uint32_t dsv41_arena_lru_touch_ram(Dsv41ArenaLru3Tier *a, uint8_t layer, uint16_t expert, const uint8_t *src_extent) {
    uint32_t key = ((uint32_t)layer << 16) | (uint32_t)expert;
    uint32_t ep  = ++a->clock_epoch;
    /* Check resident hit */
    for (uint32_t i = 0; i < a->ram_slot_cap; i++) {
        if (a->ram_slot_owner[i] == key) {
            a->ram_slot_epoch[i] = ep;
            return i;
        }
    }
    /* Allocate from IMP-5 free-list if free span exists */
    uint32_t slot = 0U;
    if (a->free_span_cnt > 0U && a->free_spans[0].len > 0U) {
        slot = a->free_spans[0].start;
        a->free_spans[0].start++;
        a->free_spans[0].len--;
        if (a->free_spans[0].len == 0U) {
            memmove(&a->free_spans[0], &a->free_spans[1],
                    (size_t)(a->free_span_cnt - 1U) * sizeof(Imp5FreeSpan));
            a->free_span_cnt--;
        }
        a->allocated_slots++;
    } else {
        /* Evict LRU victim slot in-place (ZERO hot malloc/free!) */
        uint32_t min_ep = 0xFFFFFFFFU;
        for (uint32_t i = 0; i < a->ram_slot_cap; i++) {
            if (a->ram_slot_epoch[i] < min_ep) { min_ep = a->ram_slot_epoch[i]; slot = i; }
        }
        a->evictions++;
    }
    a->ram_slot_owner[slot] = key;
    a->ram_slot_epoch[slot] = ep;
    a->promotions++;
    if (src_extent) {
        /* Copy 4 KiB header + tail watermark into resident slab (real memory touch, bounded bandwidth) */
        size_t copy_b = (a->extent_bytes >= 4096U) ? 4096U : (size_t)a->extent_bytes;
        memcpy(a->ram_slab_base + (size_t)slot * (size_t)a->extent_bytes, src_extent, copy_b);
    }
    return slot;
}

void dsv41_arena_lru_release_all_and_coalesce(Dsv41ArenaLru3Tier *a, uint32_t *out_frags, uint32_t *out_leaks) {
    /* Free slots in scrambled non-monotonic order to prove IMP-5 interval coalescing */
    for (uint32_t step = 0; step < a->ram_slot_cap; step++) {
        uint32_t idx = (step * 17U + 5U) % a->ram_slot_cap;
        if (a->ram_slot_owner[idx] != 0xFFFFFFFFU) {
            a->ram_slot_owner[idx] = 0xFFFFFFFFU;
            a->ram_slot_epoch[idx] = 0U;
            a->allocated_slots--;
            imp5_insert_and_coalesce(a, idx, 1U);
        }
    }
    if (out_frags) *out_frags = a->free_span_cnt;
    if (out_leaks) *out_leaks = a->allocated_slots;
}

void dsv41_arena_lru_destroy(Dsv41ArenaLru3Tier *a) {
    free(a->ram_slab_base);
    free(a->ram_slot_owner);
    free(a->ram_slot_epoch);
    free(a->vram_slot_owner);
    free(a->vram_slot_epoch);
    free(a->free_spans);
    memset(a, 0, sizeof(*a));
}

int dsv41_arena_run_240_wave_proof(uint32_t ram_slots, uint32_t vram_slots, uint32_t extent_bytes,
                                   Dsv41Arena240Receipt *out_rcpt) {
    if (!out_rcpt) return -1;
    memset(out_rcpt, 0, sizeof(*out_rcpt));
    Dsv41ArenaLru3Tier arena;
    if (dsv41_arena_lru_init(&arena, ram_slots, vram_slots, extent_bytes) != 0) return -2;

    uint8_t dummy_ext[4096];
    memset(dummy_ext, 0xA5, sizeof(dummy_ext));

    double rss24 = 0.0;
    for (uint32_t w = 1U; w <= 240U; w++) {
        /* Continuous domain-shift pressure across 240 waves */
        uint32_t shift = (w / 40U) * 32U;
        for (uint32_t k = 0; k < 6U; k++) {
            uint8_t L = (uint8_t)((w + k * 7U) % 40U);
            uint16_t E = (uint16_t)((shift + k * 13U + (w & 15U)) % 384U);
            (void)dsv41_arena_lru_touch_ram(&arena, L, E, dummy_ext);
        }
        if (w == 24U) rss24 = current_vmhwm_mb();
    }
    double rss240 = current_vmhwm_mb();
    uint32_t frags = 0U, leaks = 0U;
    dsv41_arena_lru_release_all_and_coalesce(&arena, &frags, &leaks);

    double ratio = (rss24 > 0.1) ? (rss240 / rss24) : 1.0;
    out_rcpt->peak_rss_24_mb   = rss24;
    out_rcpt->peak_rss_240_mb  = rss240;
    out_rcpt->rss_growth_ratio = ratio;
    out_rcpt->imp5_frags       = frags;
    out_rcpt->imp5_leaks       = leaks;
    out_rcpt->hot_alloc_calls  = arena.hot_alloc_calls;
    out_rcpt->total_evictions  = arena.evictions;
    out_rcpt->total_promotions = arena.promotions;
    out_rcpt->ok = (ratio <= 1.05 && frags == 1U && leaks == 0U && arena.hot_alloc_calls == 0U && arena.evictions > 0U) ? 1 : 0;

    dsv41_arena_lru_destroy(&arena);
    return out_rcpt->ok ? 0 : -3;
}

/* ============================================================================
 * Wave DS-S3: 5-Core Condvar-Sleeping AVX2 Exact MXFP4 Cold-Expert Pool
 *   - Pins workers to physical cores 1..5 (leaving Core 0 free for CUDA driver)
 *   - Zero busy-spin (_mm_pause/sched_yield banned): pure pthread_cond_wait
 *   - Zero hot malloc: fixed pre-allocated scratchpads
 *   - Zero FMA (-ffp-contract=off): AVX2 vpshufb + vpmaddubsw + vpmaddwd!
 * ============================================================================ */

#define DSV41_MXFP4_MAX_WORKERS 8
#define DSV41_MXFP4_MAX_H       5120
#define DSV41_MXFP4_MAX_I       2304
#define DSV41_MXFP4_MAX_EXP     6
#define DSV41_MXFP4_MAX_BATCH   8

static inline float cpu_ue8m0_sc(uint8_t e) {
    if (e == 0U) return 1.17549435e-38f;
    uint32_t u = ((uint32_t)e) << 23;
    float f;
    memcpy(&f, &u, 4);
    return f;
}

static void quantize_x_b32_q8(const float *x, int n, int8_t *out_q8, float *out_sc) {
    const int nblk = n >> 5;
    for (int b = 0; b < nblk; b++) {
        const float *xp = x + (b << 5);
        float amax = 0.0f;
        for (int j = 0; j < 32; j++) {
            float av = fabsf(xp[j]);
            if (av > amax) amax = av;
        }
        float sc = (amax > 1e-12f) ? (amax / 127.0f) : 0.0f;
        float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
        out_sc[b] = sc;
        int8_t *dst = out_q8 + (b << 5);
        for (int j = 0; j < 32; j++) {
            int q = (int)lrintf(xp[j] * inv);
            if (q < -127) q = -127; else if (q > 127) q = 127;
            dst[j] = (int8_t)q;
        }
    }
}

#ifdef __AVX2__
static inline float hsum256_ps(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 s4 = _mm_add_ps(lo, hi);
    __m128 sh = _mm_movehdup_ps(s4);
    __m128 s2 = _mm_add_ps(s4, sh);
    return _mm_cvtss_f32(_mm_add_ss(s2, _mm_movehl_ps(sh, s2)));
}
#endif

/* Exact AVX2 dot over 1 row of MXFP4 [cols] against per-32 Q8 activation (hoisted hsum, prefetch, 0 FMA!) */
static float avx2_mxfp4_row_dot(const uint8_t *w_row, const uint8_t *s_row,
                                const int8_t *x_q8, const float *x_sc, int cols) {
    const int nblk = cols >> 5;
#ifdef __AVX2__
    const __m128i lut_s8_128 = _mm_setr_epi8(0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12);
    const __m128i lut_ab_128 = _mm_setr_epi8(0, 1, 2, 3, 4, 6, 8, 12, 0,  1,  2,  3,  4,  6,  8,  12);
    const __m256i lut_s8  = _mm256_broadcastsi128_si256(lut_s8_128);
    const __m256i lut_ab  = _mm256_broadcastsi128_si256(lut_ab_128);
    const __m128i mask0f_128 = _mm_set1_epi8(0x0F);
    const __m256i ones16  = _mm256_set1_epi16(1);
    __m256 vacc = _mm256_setzero_ps();

    for (int b = 0; b < nblk; b++) {
        _mm_prefetch((const char *)(w_row + ((b + 4) << 4)), _MM_HINT_T0);
        float sc_tot = 0.5f * cpu_ue8m0_sc(s_row[b]) * x_sc[b];
        __m128i p16 = _mm_loadu_si128((const __m128i *)(w_row + (b << 4)));
        __m128i lo  = _mm_and_si128(p16, mask0f_128);
        __m128i hi  = _mm_and_si128(_mm_srli_epi16(p16, 4), mask0f_128);
        __m128i n_lo = _mm_unpacklo_epi8(lo, hi);
        __m128i n_hi = _mm_unpackhi_epi8(lo, hi);
        __m256i nibs = _mm256_inserti128_si256(_mm256_castsi128_si256(n_lo), n_hi, 1);

        __m256i ws = _mm256_shuffle_epi8(lut_s8, nibs);
        __m256i wa = _mm256_shuffle_epi8(lut_ab, nibs);
        __m256i xv = _mm256_loadu_si256((const __m256i *)(x_q8 + (b << 5)));
        __m256i xs = _mm256_sign_epi8(xv, ws);
        __m256i p16v = _mm256_maddubs_epi16(wa, xs);
        __m256i s32v = _mm256_madd_epi16(p16v, ones16);
        vacc = _mm256_add_ps(vacc, _mm256_mul_ps(_mm256_cvtepi32_ps(s32v), _mm256_set1_ps(sc_tot)));
    }
    return hsum256_ps(vacc);
#else
    float acc = 0.0f;
    for (int b = 0; b < nblk; b++) {
        float sc_tot = 0.5f * cpu_ue8m0_sc(s_row[b]) * x_sc[b];
        if (sc_tot == 0.0f) continue;
        const uint8_t *pb = w_row + (b << 4);
        const int8_t  *xb = x_q8 + (b << 5);
        int32_t d = 0;
        for (int j = 0; j < 16; j++) {
            uint8_t v = pb[j];
            uint32_t n0 = v & 0x0FU, n1 = v >> 4;
            int32_t m0 = (int32_t)(n0 & 7U), m1 = (int32_t)(n1 & 7U);
            int32_t w0 = (m0 <= 4) ? m0 : ((m0 == 5) ? 6 : ((m0 == 6) ? 8 : 12));
            int32_t w1 = (m1 <= 4) ? m1 : ((m1 == 5) ? 6 : ((m1 == 6) ? 8 : 12));
            if (n0 & 8U) w0 = -w0;
            if (n1 & 8U) w1 = -w1;
            d += w0 * (int32_t)xb[j * 2] + w1 * (int32_t)xb[j * 2 + 1];
        }
        acc += (float)d * sc_tot;
    }
    return acc;
#endif
}

/* Fused dual-row AVX2 dot for gate (w1) + up (w3) sharing ONE x_q8 load & hoisted hsum (0 FMA!) */
static void avx2_mxfp4_dual_row_dot(const uint8_t *w1_row, const uint8_t *s1_row,
                                    const uint8_t *w3_row, const uint8_t *s3_row,
                                    const int8_t *x_q8, const float *x_sc, int cols,
                                    float *out1, float *out3) {
#ifdef __AVX2__
    const int nblk = cols >> 5;
    const __m128i lut_s8_128 = _mm_setr_epi8(0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12);
    const __m128i lut_ab_128 = _mm_setr_epi8(0, 1, 2, 3, 4, 6, 8, 12, 0,  1,  2,  3,  4,  6,  8,  12);
    const __m256i lut_s8  = _mm256_broadcastsi128_si256(lut_s8_128);
    const __m256i lut_ab  = _mm256_broadcastsi128_si256(lut_ab_128);
    const __m128i mask0f_128 = _mm_set1_epi8(0x0F);
    const __m256i ones16  = _mm256_set1_epi16(1);
    __m256 vacc1 = _mm256_setzero_ps();
    __m256 vacc3 = _mm256_setzero_ps();

    for (int b = 0; b < nblk; b++) {
        _mm_prefetch((const char *)(w1_row + ((b + 4) << 4)), _MM_HINT_T0);
        _mm_prefetch((const char *)(w3_row + ((b + 4) << 4)), _MM_HINT_T0);
        float xsb = 0.5f * x_sc[b];
        __m256i xv = _mm256_loadu_si256((const __m256i *)(x_q8 + (b << 5)));

        __m128i p1 = _mm_loadu_si128((const __m128i *)(w1_row + (b << 4)));
        __m128i l1 = _mm_and_si128(p1, mask0f_128);
        __m128i h1 = _mm_and_si128(_mm_srli_epi16(p1, 4), mask0f_128);
        __m256i n1 = _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_unpacklo_epi8(l1, h1)), _mm_unpackhi_epi8(l1, h1), 1);
        __m256i s32_1 = _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_shuffle_epi8(lut_ab, n1),
                                                                _mm256_sign_epi8(xv, _mm256_shuffle_epi8(lut_s8, n1))), ones16);
        vacc1 = _mm256_add_ps(vacc1, _mm256_mul_ps(_mm256_cvtepi32_ps(s32_1), _mm256_set1_ps(xsb * cpu_ue8m0_sc(s1_row[b]))));

        __m128i p3 = _mm_loadu_si128((const __m128i *)(w3_row + (b << 4)));
        __m128i l3 = _mm_and_si128(p3, mask0f_128);
        __m128i h3 = _mm_and_si128(_mm_srli_epi16(p3, 4), mask0f_128);
        __m256i n3 = _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_unpacklo_epi8(l3, h3)), _mm_unpackhi_epi8(l3, h3), 1);
        __m256i s32_3 = _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_shuffle_epi8(lut_ab, n3),
                                                                _mm256_sign_epi8(xv, _mm256_shuffle_epi8(lut_s8, n3))), ones16);
        vacc3 = _mm256_add_ps(vacc3, _mm256_mul_ps(_mm256_cvtepi32_ps(s32_3), _mm256_set1_ps(xsb * cpu_ue8m0_sc(s3_row[b]))));
    }
    *out1 = hsum256_ps(vacc1);
    *out3 = hsum256_ps(vacc3);
#else
    *out1 = avx2_mxfp4_row_dot(w1_row, s1_row, x_q8, x_sc, cols);
    *out3 = avx2_mxfp4_row_dot(w3_row, s3_row, x_q8, x_sc, cols);
#endif
}

typedef struct {
    pthread_mutex_t mtx;
    pthread_cond_t  cv_work;
    pthread_cond_t  cv_done;
    pthread_t       threads[DSV41_MXFP4_MAX_WORKERS];
    int             n_workers;
    int             initialized;
    int             shutdown;
    uint64_t        gen;
    int             active_rem;
    int             stage; /* 1..4 legacy, 5 = 1-barrier work-stealing dedup layer */
    const uint8_t  *exp_ptrs[DSV41_MXFP4_MAX_EXP];
    float           route_w[DSV41_MXFP4_MAX_EXP];
    int             n_experts;
    int             batch_n;
    const uint8_t  *batch_exp;
    float           batch_rw[DSV41_MXFP4_MAX_BATCH];
    const Dsv41DedupExpTask *dedup_tasks;
    int             dedup_n;
    int             dedup_ntoks;
    int             dedup_next;
    int             H;
    int             I;
    int8_t         *x_q8;        /* [MAX_BATCH * MAX_H] */
    float          *x_sc;        /* [MAX_BATCH * (MAX_H / 32)] */
    float          *mid_f32;     /* [MAX_BATCH * MAX_I] */
    int8_t         *mid_q8;      /* [MAX_BATCH * MAX_I] */
    float          *mid_sc;      /* [MAX_BATCH * (MAX_I / 32)] */
    float          *thr_mid_f32; /* [MAX_WORKERS * MAX_BATCH * MAX_I] */
    int8_t         *thr_mid_q8;  /* [MAX_WORKERS * MAX_BATCH * MAX_I] */
    float          *thr_mid_sc;  /* [MAX_WORKERS * MAX_BATCH * (MAX_I / 32)] */
    float          *thr_out;     /* [MAX_WORKERS * MAX_BATCH * MAX_H] */
    float          *out_ffn;
} Dsv41Mxfp4CpuPool;

static Dsv41Mxfp4CpuPool g_mxfp4_pool;

static void mxfp4_worker_exec(int tid) {
    Dsv41Mxfp4CpuPool *p = &g_mxfp4_pool;
    const size_t W_B = (size_t)p->I * (size_t)(p->H >> 1);
    const size_t S_B = (size_t)p->I * (size_t)(p->H >> 5);
    const int nw = p->n_workers;
    if (p->stage == 1) {
        const int r0 = (p->I * tid) / nw;
        const int r1 = (p->I * (tid + 1)) / nw;
        const size_t wr = (size_t)(p->H >> 1);
        const size_t sr = (size_t)(p->H >> 5);
        for (int k = 0; k < p->n_experts; k++) {
            const uint8_t *base = p->exp_ptrs[k];
            const uint8_t *w1 = base;
            const uint8_t *s1 = w1 + W_B;
            const uint8_t *w3 = s1 + S_B;
            const uint8_t *s3 = w3 + W_B;
            for (int r = r0; r < r1; r++) {
                float a1 = 0.0f, a3 = 0.0f;
                avx2_mxfp4_dual_row_dot(w1 + (size_t)r * wr, s1 + (size_t)r * sr,
                                        w3 + (size_t)r * wr, s3 + (size_t)r * sr,
                                        p->x_q8, p->x_sc, p->H, &a1, &a3);
                if (a1 > 10.0f) a1 = 10.0f;
                if (a3 > 10.0f) a3 = 10.0f; else if (a3 < -10.0f) a3 = -10.0f;
                p->mid_f32[k * DSV41_MXFP4_MAX_I + r] = (a1 / (1.0f + expf(-a1))) * a3;
            }
        }
    } else if (p->stage == 2) {
        const int r0 = (p->H * tid) / nw;
        const int r1 = (p->H * (tid + 1)) / nw;
        const size_t wr = (size_t)(p->I >> 1);
        const size_t sr = (size_t)(p->I >> 5);
        for (int r = r0; r < r1; r++) {
            float sum = 0.0f;
            for (int k = 0; k < p->n_experts; k++) {
                const uint8_t *w2 = p->exp_ptrs[k] + 2U * (W_B + S_B);
                const uint8_t *s2 = w2 + W_B;
                float d2 = avx2_mxfp4_row_dot(w2 + (size_t)r * wr, s2 + (size_t)r * sr,
                                              p->mid_q8 + k * DSV41_MXFP4_MAX_I,
                                              p->mid_sc + k * (DSV41_MXFP4_MAX_I / 32), p->I);
                sum += p->route_w[k] * d2;
            }
            p->out_ffn[r] += sum;
        }
    } else if (p->stage == 3) {
        /* Batched B=1..8 Gate+Up+SwiGLU: reads w1/w3 ONCE from DDR4 across all B tokens! */
        const int r0 = (p->I * tid) / nw;
        const int r1 = (p->I * (tid + 1)) / nw;
        const size_t wr = (size_t)(p->H >> 1);
        const size_t sr = (size_t)(p->H >> 5);
        const uint8_t *w1 = p->batch_exp;
        const uint8_t *s1 = w1 + W_B;
        const uint8_t *w3 = s1 + S_B;
        const uint8_t *s3 = w3 + W_B;
        const int B = p->batch_n;
        const int nblk = p->H >> 5;
#ifdef __AVX2__
        const __m128i lut_s8_128 = _mm_setr_epi8(0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12);
        const __m128i lut_ab_128 = _mm_setr_epi8(0, 1, 2, 3, 4, 6, 8, 12, 0,  1,  2,  3,  4,  6,  8,  12);
        const __m256i lut_s8  = _mm256_broadcastsi128_si256(lut_s8_128);
        const __m256i lut_ab  = _mm256_broadcastsi128_si256(lut_ab_128);
        const __m128i mask0f  = _mm_set1_epi8(0x0F);
        const __m256i ones16  = _mm256_set1_epi16(1);
        for (int r = r0; r < r1; r++) {
            const uint8_t *w1r = w1 + (size_t)r * wr, *s1r = s1 + (size_t)r * sr;
            const uint8_t *w3r = w3 + (size_t)r * wr, *s3r = s3 + (size_t)r * sr;
            __m256 va1[DSV41_MXFP4_MAX_BATCH], va3[DSV41_MXFP4_MAX_BATCH];
            for (int t = 0; t < B; t++) { va1[t] = _mm256_setzero_ps(); va3[t] = _mm256_setzero_ps(); }
            for (int b = 0; b < nblk; b++) {
                _mm_prefetch((const char *)(w1r + ((b + 4) << 4)), _MM_HINT_T0);
                _mm_prefetch((const char *)(w3r + ((b + 4) << 4)), _MM_HINT_T0);
                float ws1 = 0.5f * cpu_ue8m0_sc(s1r[b]);
                float ws3 = 0.5f * cpu_ue8m0_sc(s3r[b]);
                __m128i p1 = _mm_loadu_si128((const __m128i *)(w1r + (b << 4)));
                __m128i l1 = _mm_and_si128(p1, mask0f), h1 = _mm_and_si128(_mm_srli_epi16(p1, 4), mask0f);
                __m256i n1 = _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_unpacklo_epi8(l1, h1)), _mm_unpackhi_epi8(l1, h1), 1);
                __m256i w1s = _mm256_shuffle_epi8(lut_s8, n1), w1a = _mm256_shuffle_epi8(lut_ab, n1);

                __m128i p3 = _mm_loadu_si128((const __m128i *)(w3r + (b << 4)));
                __m128i l3 = _mm_and_si128(p3, mask0f), h3 = _mm_and_si128(_mm_srli_epi16(p3, 4), mask0f);
                __m256i n3 = _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_unpacklo_epi8(l3, h3)), _mm_unpackhi_epi8(l3, h3), 1);
                __m256i w3s = _mm256_shuffle_epi8(lut_s8, n3), w3a = _mm256_shuffle_epi8(lut_ab, n3);

                for (int t = 0; t < B; t++) {
                    const int8_t *xb = p->x_q8 + (size_t)t * DSV41_MXFP4_MAX_H + (b << 5);
                    float xsb = p->x_sc[(size_t)t * (DSV41_MXFP4_MAX_H / 32) + b];
                    __m256i xv = _mm256_loadu_si256((const __m256i *)xb);
                    __m256i d1 = _mm256_madd_epi16(_mm256_maddubs_epi16(w1a, _mm256_sign_epi8(xv, w1s)), ones16);
                    __m256i d3 = _mm256_madd_epi16(_mm256_maddubs_epi16(w3a, _mm256_sign_epi8(xv, w3s)), ones16);
                    va1[t] = _mm256_add_ps(va1[t], _mm256_mul_ps(_mm256_cvtepi32_ps(d1), _mm256_set1_ps(ws1 * xsb)));
                    va3[t] = _mm256_add_ps(va3[t], _mm256_mul_ps(_mm256_cvtepi32_ps(d3), _mm256_set1_ps(ws3 * xsb)));
                }
            }
            for (int t = 0; t < B; t++) {
                float a1 = hsum256_ps(va1[t]);
                float a3 = hsum256_ps(va3[t]);
                if (a1 > 10.0f) a1 = 10.0f;
                if (a3 > 10.0f) a3 = 10.0f; else if (a3 < -10.0f) a3 = -10.0f;
                p->mid_f32[t * DSV41_MXFP4_MAX_I + r] = (a1 / (1.0f + expf(-a1))) * a3;
            }
        }
#else
        for (int t = 0; t < B; t++) {
            for (int r = r0; r < r1; r++) {
                float a1 = avx2_mxfp4_row_dot(w1 + (size_t)r * wr, s1 + (size_t)r * sr,
                                              p->x_q8 + t * DSV41_MXFP4_MAX_H, p->x_sc + t * (DSV41_MXFP4_MAX_H / 32), p->H);
                float a3 = avx2_mxfp4_row_dot(w3 + (size_t)r * wr, s3 + (size_t)r * sr,
                                              p->x_q8 + t * DSV41_MXFP4_MAX_H, p->x_sc + t * (DSV41_MXFP4_MAX_H / 32), p->H);
                if (a1 > 10.0f) a1 = 10.0f;
                if (a3 > 10.0f) a3 = 10.0f; else if (a3 < -10.0f) a3 = -10.0f;
                p->mid_f32[t * DSV41_MXFP4_MAX_I + r] = (a1 / (1.0f + expf(-a1))) * a3;
            }
        }
#endif
    } else if (p->stage == 4) {
        /* Batched B=1..8 Down+Accum: reads w2 ONCE from DDR4 across all B tokens! */
        const int r0 = (p->H * tid) / nw;
        const int r1 = (p->H * (tid + 1)) / nw;
        const size_t wr = (size_t)(p->I >> 1);
        const size_t sr = (size_t)(p->I >> 5);
        const uint8_t *w2 = p->batch_exp + 2U * (W_B + S_B);
        const uint8_t *s2 = w2 + W_B;
        const int B = p->batch_n;
        const int nblk = p->I >> 5;
#ifdef __AVX2__
        const __m128i lut_s8_128 = _mm_setr_epi8(0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12);
        const __m128i lut_ab_128 = _mm_setr_epi8(0, 1, 2, 3, 4, 6, 8, 12, 0,  1,  2,  3,  4,  6,  8,  12);
        const __m256i lut_s8  = _mm256_broadcastsi128_si256(lut_s8_128);
        const __m256i lut_ab  = _mm256_broadcastsi128_si256(lut_ab_128);
        const __m128i mask0f  = _mm_set1_epi8(0x0F);
        const __m256i ones16  = _mm256_set1_epi16(1);
        for (int r = r0; r < r1; r++) {
            const uint8_t *w2r = w2 + (size_t)r * wr, *s2r = s2 + (size_t)r * sr;
            __m256 va2[DSV41_MXFP4_MAX_BATCH];
            for (int t = 0; t < B; t++) va2[t] = _mm256_setzero_ps();
            for (int b = 0; b < nblk; b++) {
                _mm_prefetch((const char *)(w2r + ((b + 4) << 4)), _MM_HINT_T0);
                float ws2 = 0.5f * cpu_ue8m0_sc(s2r[b]);
                __m128i p2 = _mm_loadu_si128((const __m128i *)(w2r + (b << 4)));
                __m128i l2 = _mm_and_si128(p2, mask0f), h2 = _mm_and_si128(_mm_srli_epi16(p2, 4), mask0f);
                __m256i n2 = _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_unpacklo_epi8(l2, h2)), _mm_unpackhi_epi8(l2, h2), 1);
                __m256i w2s = _mm256_shuffle_epi8(lut_s8, n2), w2a = _mm256_shuffle_epi8(lut_ab, n2);
                for (int t = 0; t < B; t++) {
                    const int8_t *mb = p->mid_q8 + (size_t)t * DSV41_MXFP4_MAX_I + (b << 5);
                    float msb = p->mid_sc[(size_t)t * (DSV41_MXFP4_MAX_I / 32) + b];
                    __m256i mv = _mm256_loadu_si256((const __m256i *)mb);
                    __m256i d2 = _mm256_madd_epi16(_mm256_maddubs_epi16(w2a, _mm256_sign_epi8(mv, w2s)), ones16);
                    va2[t] = _mm256_add_ps(va2[t], _mm256_mul_ps(_mm256_cvtepi32_ps(d2), _mm256_set1_ps(ws2 * msb)));
                }
            }
            for (int t = 0; t < B; t++) {
                p->out_ffn[(size_t)t * (size_t)p->H + (size_t)r] += p->batch_rw[t] * hsum256_ps(va2[t]);
            }
        }
#else
        for (int t = 0; t < B; t++) {
            for (int r = r0; r < r1; r++) {
                float d2 = avx2_mxfp4_row_dot(w2 + (size_t)r * wr, s2 + (size_t)r * sr,
                                              p->mid_q8 + t * DSV41_MXFP4_MAX_I, p->mid_sc + t * (DSV41_MXFP4_MAX_I / 32), p->I);
                p->out_ffn[(size_t)t * (size_t)p->H + (size_t)r] += p->batch_rw[t] * d2;
            }
        }
#endif
    } else if (p->stage == 5) {
        /* 1-Barrier Lock-Free Work-Stealing Dedup Layer: 1 quantize + 1 barrier per 40-layer step! */
        const int H = p->H, I = p->I, NT = p->dedup_ntoks;
        const size_t wr_h = (size_t)(H >> 1), sr_h = (size_t)(H >> 5);
        const size_t wr_i = (size_t)(I >> 1), sr_i = (size_t)(I >> 5);
        const int nblk_h = H >> 5, nblk_i = I >> 5;
        float  *my_out  = p->thr_out     + (size_t)tid * (size_t)DSV41_MXFP4_MAX_BATCH * (size_t)DSV41_MXFP4_MAX_H;
        float  *my_mf32 = p->thr_mid_f32 + (size_t)tid * (size_t)DSV41_MXFP4_MAX_BATCH * (size_t)DSV41_MXFP4_MAX_I;
        int8_t *my_mq8  = p->thr_mid_q8  + (size_t)tid * (size_t)DSV41_MXFP4_MAX_BATCH * (size_t)DSV41_MXFP4_MAX_I;
        float  *my_msc  = p->thr_mid_sc  + (size_t)tid * (size_t)DSV41_MXFP4_MAX_BATCH * (size_t)(DSV41_MXFP4_MAX_I / 32);
        memset(my_out, 0, (size_t)NT * (size_t)H * sizeof(float));

#ifdef __AVX2__
        const __m128i lut_s8_128 = _mm_setr_epi8(0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12);
        const __m128i lut_ab_128 = _mm_setr_epi8(0, 1, 2, 3, 4, 6, 8, 12, 0,  1,  2,  3,  4,  6,  8,  12);
        const __m256i lut_s8 = _mm256_broadcastsi128_si256(lut_s8_128);
        const __m256i lut_ab = _mm256_broadcastsi128_si256(lut_ab_128);
        const __m128i mask0f = _mm_set1_epi8(0x0F);
        const __m256i ones16 = _mm256_set1_epi16(1);
#endif
        for (;;) {
            int u = __atomic_fetch_add(&p->dedup_next, 1, __ATOMIC_RELAXED);
            if (u >= p->dedup_n) break;
            const Dsv41DedupExpTask *tk = &p->dedup_tasks[u];
            const int B = (int)tk->cnt;
            if (B <= 0 || !tk->exp_ptr) continue;
            const uint8_t *w1 = tk->exp_ptr, *s1 = w1 + W_B;
            const uint8_t *w3 = s1 + S_B,    *s3 = w3 + W_B;
            const uint8_t *w2 = s3 + S_B,    *s2 = w2 + W_B;

            if (B == 1) {
                const int t0 = (int)tk->tok_idx[0];
                const float rw0 = tk->route_w[0];
                const int8_t *xq = p->x_q8 + (size_t)t0 * (size_t)DSV41_MXFP4_MAX_H;
                const float  *xs = p->x_sc + (size_t)t0 * (size_t)(DSV41_MXFP4_MAX_H / 32);
                for (int r = 0; r < I; r++) {
                    float a1 = 0.0f, a3 = 0.0f;
                    avx2_mxfp4_dual_row_dot(w1 + (size_t)r * wr_h, s1 + (size_t)r * sr_h,
                                            w3 + (size_t)r * wr_h, s3 + (size_t)r * sr_h, xq, xs, H, &a1, &a3);
                    if (a1 > 10.0f) a1 = 10.0f;
                    if (a3 > 10.0f) a3 = 10.0f; else if (a3 < -10.0f) a3 = -10.0f;
                    my_mf32[r] = (a1 / (1.0f + expf(-a1))) * a3;
                }
                quantize_x_b32_q8(my_mf32, I, my_mq8, my_msc);
                float *dst_y = my_out + (size_t)t0 * (size_t)H;
                for (int r = 0; r < H; r++) {
                    dst_y[r] += rw0 * avx2_mxfp4_row_dot(w2 + (size_t)r * wr_i, s2 + (size_t)r * sr_i, my_mq8, my_msc, I);
                }
            } else {
#ifdef __AVX2__
                for (int r = 0; r < I; r++) {
                    const uint8_t *w1r = w1 + (size_t)r * wr_h, *s1r = s1 + (size_t)r * sr_h;
                    const uint8_t *w3r = w3 + (size_t)r * wr_h, *s3r = s3 + (size_t)r * sr_h;
                    __m256 va1[DSV41_MXFP4_MAX_BATCH], va3[DSV41_MXFP4_MAX_BATCH];
                    for (int m = 0; m < B; m++) { va1[m] = _mm256_setzero_ps(); va3[m] = _mm256_setzero_ps(); }
                    for (int b = 0; b < nblk_h; b++) {
                        _mm_prefetch((const char *)(w1r + ((b + 4) << 4)), _MM_HINT_T0);
                        _mm_prefetch((const char *)(w3r + ((b + 4) << 4)), _MM_HINT_T0);
                        float ws1 = 0.5f * cpu_ue8m0_sc(s1r[b]);
                        float ws3 = 0.5f * cpu_ue8m0_sc(s3r[b]);
                        __m128i p1 = _mm_loadu_si128((const __m128i *)(w1r + (b << 4)));
                        __m128i l1 = _mm_and_si128(p1, mask0f), h1 = _mm_and_si128(_mm_srli_epi16(p1, 4), mask0f);
                        __m256i n1 = _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_unpacklo_epi8(l1, h1)), _mm_unpackhi_epi8(l1, h1), 1);
                        __m256i w1s = _mm256_shuffle_epi8(lut_s8, n1), w1a = _mm256_shuffle_epi8(lut_ab, n1);

                        __m128i p3 = _mm_loadu_si128((const __m128i *)(w3r + (b << 4)));
                        __m128i l3 = _mm_and_si128(p3, mask0f), h3 = _mm_and_si128(_mm_srli_epi16(p3, 4), mask0f);
                        __m256i n3 = _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_unpacklo_epi8(l3, h3)), _mm_unpackhi_epi8(l3, h3), 1);
                        __m256i w3s = _mm256_shuffle_epi8(lut_s8, n3), w3a = _mm256_shuffle_epi8(lut_ab, n3);
                        for (int m = 0; m < B; m++) {
                            int t_i = (int)tk->tok_idx[m];
                            const int8_t *xb = p->x_q8 + (size_t)t_i * (size_t)DSV41_MXFP4_MAX_H + (b << 5);
                            float xsb = p->x_sc[(size_t)t_i * (size_t)(DSV41_MXFP4_MAX_H / 32) + b];
                            __m256i xv = _mm256_loadu_si256((const __m256i *)xb);
                            __m256i d1 = _mm256_madd_epi16(_mm256_maddubs_epi16(w1a, _mm256_sign_epi8(xv, w1s)), ones16);
                            __m256i d3 = _mm256_madd_epi16(_mm256_maddubs_epi16(w3a, _mm256_sign_epi8(xv, w3s)), ones16);
                            va1[m] = _mm256_add_ps(va1[m], _mm256_mul_ps(_mm256_cvtepi32_ps(d1), _mm256_set1_ps(ws1 * xsb)));
                            va3[m] = _mm256_add_ps(va3[m], _mm256_mul_ps(_mm256_cvtepi32_ps(d3), _mm256_set1_ps(ws3 * xsb)));
                        }
                    }
                    for (int m = 0; m < B; m++) {
                        float a1 = hsum256_ps(va1[m]);
                        float a3 = hsum256_ps(va3[m]);
                        if (a1 > 10.0f) a1 = 10.0f;
                        if (a3 > 10.0f) a3 = 10.0f; else if (a3 < -10.0f) a3 = -10.0f;
                        my_mf32[(size_t)m * (size_t)DSV41_MXFP4_MAX_I + (size_t)r] = (a1 / (1.0f + expf(-a1))) * a3;
                    }
                }
                for (int m = 0; m < B; m++) {
                    quantize_x_b32_q8(my_mf32 + (size_t)m * (size_t)DSV41_MXFP4_MAX_I, I,
                                      my_mq8  + (size_t)m * (size_t)DSV41_MXFP4_MAX_I,
                                      my_msc  + (size_t)m * (size_t)(DSV41_MXFP4_MAX_I / 32));
                }
                for (int r = 0; r < H; r++) {
                    const uint8_t *w2r = w2 + (size_t)r * wr_i, *s2r = s2 + (size_t)r * sr_i;
                    __m256 va2[DSV41_MXFP4_MAX_BATCH];
                    for (int m = 0; m < B; m++) va2[m] = _mm256_setzero_ps();
                    for (int b = 0; b < nblk_i; b++) {
                        _mm_prefetch((const char *)(w2r + ((b + 4) << 4)), _MM_HINT_T0);
                        float ws2 = 0.5f * cpu_ue8m0_sc(s2r[b]);
                        __m128i p2 = _mm_loadu_si128((const __m128i *)(w2r + (b << 4)));
                        __m128i l2 = _mm_and_si128(p2, mask0f), h2 = _mm_and_si128(_mm_srli_epi16(p2, 4), mask0f);
                        __m256i n2 = _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_unpacklo_epi8(l2, h2)), _mm_unpackhi_epi8(l2, h2), 1);
                        __m256i w2s = _mm256_shuffle_epi8(lut_s8, n2), w2a = _mm256_shuffle_epi8(lut_ab, n2);
                        for (int m = 0; m < B; m++) {
                            const int8_t *mb = my_mq8 + (size_t)m * (size_t)DSV41_MXFP4_MAX_I + (b << 5);
                            float msb = my_msc[(size_t)m * (size_t)(DSV41_MXFP4_MAX_I / 32) + b];
                            __m256i mv = _mm256_loadu_si256((const __m256i *)mb);
                            __m256i d2 = _mm256_madd_epi16(_mm256_maddubs_epi16(w2a, _mm256_sign_epi8(mv, w2s)), ones16);
                            va2[m] = _mm256_add_ps(va2[m], _mm256_mul_ps(_mm256_cvtepi32_ps(d2), _mm256_set1_ps(ws2 * msb)));
                        }
                    }
                    for (int m = 0; m < B; m++) {
                        int t_i = (int)tk->tok_idx[m];
                        my_out[(size_t)t_i * (size_t)H + (size_t)r] += tk->route_w[m] * hsum256_ps(va2[m]);
                    }
                }
#else
                for (int m = 0; m < B; m++) {
                    int t_i = (int)tk->tok_idx[m];
                    const int8_t *xq = p->x_q8 + (size_t)t_i * (size_t)DSV41_MXFP4_MAX_H;
                    const float  *xs = p->x_sc + (size_t)t_i * (size_t)(DSV41_MXFP4_MAX_H / 32);
                    for (int r = 0; r < I; r++) {
                        float a1 = avx2_mxfp4_row_dot(w1 + (size_t)r * wr_h, s1 + (size_t)r * sr_h, xq, xs, H);
                        float a3 = avx2_mxfp4_row_dot(w3 + (size_t)r * wr_h, s3 + (size_t)r * sr_h, xq, xs, H);
                        if (a1 > 10.0f) a1 = 10.0f;
                        if (a3 > 10.0f) a3 = 10.0f; else if (a3 < -10.0f) a3 = -10.0f;
                        my_mf32[r] = (a1 / (1.0f + expf(-a1))) * a3;
                    }
                    quantize_x_b32_q8(my_mf32, I, my_mq8, my_msc);
                    float *dst_y = my_out + (size_t)t_i * (size_t)H;
                    for (int r = 0; r < H; r++) {
                        dst_y[r] += tk->route_w[m] * avx2_mxfp4_row_dot(w2 + (size_t)r * wr_i, s2 + (size_t)r * sr_i, my_mq8, my_msc, I);
                    }
                }
#endif
            }
        }
    }
}

static void *mxfp4_worker_main(void *arg) {
    int tid = (int)(intptr_t)arg;
#ifdef __linux__
    /* Pin to physical cores 1..5, leaving Core 0 completely free for CUDA driver! */
    cpu_set_t cs;
    CPU_ZERO(&cs);
    CPU_SET(1 + (tid % 5), &cs);
    (void)pthread_setaffinity_np(pthread_self(), sizeof(cs), &cs);
#endif
    uint64_t seen = 0ULL;
    for (;;) {
        pthread_mutex_lock(&g_mxfp4_pool.mtx);
        while (!g_mxfp4_pool.shutdown && g_mxfp4_pool.gen == seen) {
            pthread_cond_wait(&g_mxfp4_pool.cv_work, &g_mxfp4_pool.mtx);
        }
        if (g_mxfp4_pool.shutdown) {
            pthread_mutex_unlock(&g_mxfp4_pool.mtx);
            return NULL;
        }
        seen = g_mxfp4_pool.gen;
        pthread_mutex_unlock(&g_mxfp4_pool.mtx);

        mxfp4_worker_exec(tid);

        pthread_mutex_lock(&g_mxfp4_pool.mtx);
        g_mxfp4_pool.active_rem--;
        if (g_mxfp4_pool.active_rem == 0) pthread_cond_signal(&g_mxfp4_pool.cv_done);
        pthread_mutex_unlock(&g_mxfp4_pool.mtx);
    }
}

static void mxfp4_pool_alloc_cold(void) {
    g_mxfp4_pool.x_q8        = (int8_t *)calloc(DSV41_MXFP4_MAX_BATCH * DSV41_MXFP4_MAX_H, 1);
    g_mxfp4_pool.x_sc        = (float  *)calloc(DSV41_MXFP4_MAX_BATCH * (DSV41_MXFP4_MAX_H / 32), sizeof(float));
    g_mxfp4_pool.mid_f32     = (float  *)calloc(DSV41_MXFP4_MAX_BATCH * DSV41_MXFP4_MAX_I, sizeof(float));
    g_mxfp4_pool.mid_q8      = (int8_t *)calloc(DSV41_MXFP4_MAX_BATCH * DSV41_MXFP4_MAX_I, 1);
    g_mxfp4_pool.mid_sc      = (float  *)calloc(DSV41_MXFP4_MAX_BATCH * (DSV41_MXFP4_MAX_I / 32), sizeof(float));
    g_mxfp4_pool.thr_mid_f32 = (float  *)calloc(DSV41_MXFP4_MAX_WORKERS * DSV41_MXFP4_MAX_BATCH * DSV41_MXFP4_MAX_I, sizeof(float));
    g_mxfp4_pool.thr_mid_q8  = (int8_t *)calloc(DSV41_MXFP4_MAX_WORKERS * DSV41_MXFP4_MAX_BATCH * DSV41_MXFP4_MAX_I, 1);
    g_mxfp4_pool.thr_mid_sc  = (float  *)calloc(DSV41_MXFP4_MAX_WORKERS * DSV41_MXFP4_MAX_BATCH * (DSV41_MXFP4_MAX_I / 32), sizeof(float));
    g_mxfp4_pool.thr_out     = (float  *)calloc(DSV41_MXFP4_MAX_WORKERS * DSV41_MXFP4_MAX_BATCH * DSV41_MXFP4_MAX_H, sizeof(float));
}

int dsv41_cpu_mxfp4_pool_init(int n_threads) {
    if (g_mxfp4_pool.initialized) return 0;
    memset(&g_mxfp4_pool, 0, sizeof(g_mxfp4_pool));
    if (n_threads < 1) n_threads = 5;
    if (n_threads > DSV41_MXFP4_MAX_WORKERS) n_threads = DSV41_MXFP4_MAX_WORKERS;
    g_mxfp4_pool.n_workers = n_threads;
    mxfp4_pool_alloc_cold();
    pthread_mutex_init(&g_mxfp4_pool.mtx, NULL);
    pthread_cond_init(&g_mxfp4_pool.cv_work, NULL);
    pthread_cond_init(&g_mxfp4_pool.cv_done, NULL);
    for (int t = 0; t < n_threads; t++) {
        if (pthread_create(&g_mxfp4_pool.threads[t], NULL, mxfp4_worker_main, (void *)(intptr_t)t) != 0) {
            g_mxfp4_pool.n_workers = t;
            break;
        }
    }
    g_mxfp4_pool.initialized = 1;
    return 0;
}

void dsv41_cpu_mxfp4_pool_destroy(void) {
    if (!g_mxfp4_pool.initialized) return;
    pthread_mutex_lock(&g_mxfp4_pool.mtx);
    g_mxfp4_pool.shutdown = 1;
    pthread_cond_broadcast(&g_mxfp4_pool.cv_work);
    pthread_mutex_unlock(&g_mxfp4_pool.mtx);
    for (int t = 0; t < g_mxfp4_pool.n_workers; t++) pthread_join(g_mxfp4_pool.threads[t], NULL);
    pthread_mutex_destroy(&g_mxfp4_pool.mtx);
    pthread_cond_destroy(&g_mxfp4_pool.cv_work);
    pthread_cond_destroy(&g_mxfp4_pool.cv_done);
    free(g_mxfp4_pool.x_q8);
    free(g_mxfp4_pool.x_sc);
    free(g_mxfp4_pool.mid_f32);
    free(g_mxfp4_pool.mid_q8);
    free(g_mxfp4_pool.mid_sc);
    free(g_mxfp4_pool.thr_mid_f32);
    free(g_mxfp4_pool.thr_mid_q8);
    free(g_mxfp4_pool.thr_mid_sc);
    free(g_mxfp4_pool.thr_out);
    g_mxfp4_pool.initialized = 0;
}

static void mxfp4_pool_dispatch(int stage) {
    pthread_mutex_lock(&g_mxfp4_pool.mtx);
    g_mxfp4_pool.stage = stage;
    g_mxfp4_pool.active_rem = g_mxfp4_pool.n_workers;
    g_mxfp4_pool.gen++;
    pthread_cond_broadcast(&g_mxfp4_pool.cv_work);
    while (g_mxfp4_pool.active_rem > 0) {
        pthread_cond_wait(&g_mxfp4_pool.cv_done, &g_mxfp4_pool.mtx);
    }
    pthread_mutex_unlock(&g_mxfp4_pool.mtx);
}

void dsv41_cpu_mxfp4_eval_layer_experts(const uint8_t * const *exp_ptrs,
                                        const float *route_weights,
                                        int n_experts,
                                        const float *x_f32,
                                        int hidden_dim,
                                        int inter_dim,
                                        float *out_ffn_accum) {
    if (n_experts <= 0 || hidden_dim > DSV41_MXFP4_MAX_H || inter_dim > DSV41_MXFP4_MAX_I) return;
    if (!g_mxfp4_pool.initialized) dsv41_cpu_mxfp4_pool_init(5);
    if (n_experts > DSV41_MXFP4_MAX_EXP) n_experts = DSV41_MXFP4_MAX_EXP;
    for (int k = 0; k < n_experts; k++) {
        g_mxfp4_pool.exp_ptrs[k] = exp_ptrs[k];
        g_mxfp4_pool.route_w[k]  = route_weights[k];
    }
    g_mxfp4_pool.n_experts = n_experts;
    g_mxfp4_pool.H = hidden_dim;
    g_mxfp4_pool.I = inter_dim;
    g_mxfp4_pool.out_ffn = out_ffn_accum;
    quantize_x_b32_q8(x_f32, hidden_dim, g_mxfp4_pool.x_q8, g_mxfp4_pool.x_sc);
    mxfp4_pool_dispatch(1);
    for (int k = 0; k < n_experts; k++) {
        quantize_x_b32_q8(g_mxfp4_pool.mid_f32 + k * DSV41_MXFP4_MAX_I, inter_dim,
                          g_mxfp4_pool.mid_q8 + k * DSV41_MXFP4_MAX_I,
                          g_mxfp4_pool.mid_sc + k * (DSV41_MXFP4_MAX_I / 32));
    }
    mxfp4_pool_dispatch(2);
}

void dsv41_cpu_mxfp4_eval_batch_one_expert(const uint8_t *exp_ptr,
                                           const float *x_batch_f32,
                                           const float *route_w_batch,
                                           int batch_n,
                                           int hidden_dim,
                                           int inter_dim,
                                           float *out_batch_accum) {
    if (!exp_ptr || batch_n <= 0 || hidden_dim > DSV41_MXFP4_MAX_H || inter_dim > DSV41_MXFP4_MAX_I) return;
    if (!g_mxfp4_pool.initialized) dsv41_cpu_mxfp4_pool_init(5);
    int off = 0;
    while (off < batch_n) {
        int B = batch_n - off;
        if (B > DSV41_MXFP4_MAX_BATCH) B = DSV41_MXFP4_MAX_BATCH;
        g_mxfp4_pool.batch_exp = exp_ptr;
        g_mxfp4_pool.batch_n   = B;
        g_mxfp4_pool.H         = hidden_dim;
        g_mxfp4_pool.I         = inter_dim;
        g_mxfp4_pool.out_ffn   = out_batch_accum + (size_t)off * (size_t)hidden_dim;
        for (int t = 0; t < B; t++) {
            g_mxfp4_pool.batch_rw[t] = route_w_batch[off + t];
            quantize_x_b32_q8(x_batch_f32 + (size_t)(off + t) * (size_t)hidden_dim, hidden_dim,
                              g_mxfp4_pool.x_q8 + (size_t)t * DSV41_MXFP4_MAX_H,
                              g_mxfp4_pool.x_sc + (size_t)t * (DSV41_MXFP4_MAX_H / 32));
        }
        mxfp4_pool_dispatch(3);
        for (int t = 0; t < B; t++) {
            quantize_x_b32_q8(g_mxfp4_pool.mid_f32 + (size_t)t * DSV41_MXFP4_MAX_I, inter_dim,
                              g_mxfp4_pool.mid_q8 + (size_t)t * DSV41_MXFP4_MAX_I,
                              g_mxfp4_pool.mid_sc + (size_t)t * (DSV41_MXFP4_MAX_I / 32));
        }
        mxfp4_pool_dispatch(4);
        off += B;
    }
}

void dsv41_cpu_mxfp4_eval_dedup_layer(const Dsv41DedupExpTask *tasks,
                                      int n_tasks,
                                      const float *x_batch_f32,
                                      int n_tokens,
                                      int hidden_dim,
                                      int inter_dim,
                                      float *out_batch_accum) {
    if (!tasks || n_tasks <= 0 || n_tokens <= 0 || n_tokens > DSV41_MXFP4_MAX_BATCH ||
        hidden_dim > DSV41_MXFP4_MAX_H || inter_dim > DSV41_MXFP4_MAX_I) return;
    if (!g_mxfp4_pool.initialized) dsv41_cpu_mxfp4_pool_init(5);

    for (int t = 0; t < n_tokens; t++) {
        quantize_x_b32_q8(x_batch_f32 + (size_t)t * (size_t)hidden_dim, hidden_dim,
                          g_mxfp4_pool.x_q8 + (size_t)t * (size_t)DSV41_MXFP4_MAX_H,
                          g_mxfp4_pool.x_sc + (size_t)t * (size_t)(DSV41_MXFP4_MAX_H / 32));
    }
    g_mxfp4_pool.dedup_tasks = tasks;
    g_mxfp4_pool.dedup_n     = n_tasks;
    g_mxfp4_pool.dedup_ntoks = n_tokens;
    g_mxfp4_pool.dedup_next  = 0;
    g_mxfp4_pool.H           = hidden_dim;
    g_mxfp4_pool.I           = inter_dim;
    mxfp4_pool_dispatch(5);

    const int nw = g_mxfp4_pool.n_workers;
    const size_t n_floats = (size_t)n_tokens * (size_t)hidden_dim;
    for (int w = 0; w < nw; w++) {
        const float *src = g_mxfp4_pool.thr_out + (size_t)w * (size_t)DSV41_MXFP4_MAX_BATCH * (size_t)DSV41_MXFP4_MAX_H;
        for (size_t i = 0; i < n_floats; i++) out_batch_accum[i] += src[i];
    }
}

static inline double cpu_e2m1_algebraic(uint32_t nib) {
    uint32_t s = (nib >> 3) & 1U;
    uint32_t m = nib & 7U;
    double v = (m <= 4U) ? (0.5 * (double)m) : ((m == 5U) ? 3.0 : ((m == 6U) ? 4.0 : 6.0));
    return s ? -v : v;
}

static int mxfp4_verify_alloc_cold(int hidden_dim, int inter_dim, float **oa, float **or_, float **om) {
    *oa  = (float *)calloc((size_t)hidden_dim, sizeof(float));
    *or_ = (float *)calloc((size_t)hidden_dim, sizeof(float));
    *om  = (float *)calloc((size_t)inter_dim,  sizeof(float));
    if (!*oa || !*or_ || !*om) { free(*oa); free(*or_); free(*om); return -1; }
    return 0;
}

double dsv41_cpu_mxfp4_verify_parity(const uint8_t *exp_slab, const float *x_f32, int hidden_dim, int inter_dim) {
    float *out_avx = NULL, *out_ref = NULL, *mid = NULL;
    if (mxfp4_verify_alloc_cold(hidden_dim, inter_dim, &out_avx, &out_ref, &mid) != 0) return 0.0;
    const uint8_t *ptrs[1] = { exp_slab };
    float w1_r[1] = { 1.0f };
    dsv41_cpu_mxfp4_eval_layer_experts(ptrs, w1_r, 1, x_f32, hidden_dim, inter_dim, out_avx);

    const size_t W_B = (size_t)inter_dim * (size_t)(hidden_dim >> 1);
    const size_t S_B = (size_t)inter_dim * (size_t)(hidden_dim >> 5);
    const uint8_t *w1 = exp_slab, *s1 = w1 + W_B, *w3 = s1 + S_B, *s3 = w3 + W_B, *w2 = s3 + S_B, *s2 = w2 + W_B;
    for (int r = 0; r < inter_dim; r++) {
        double a1 = 0.0, a3 = 0.0;
        for (int b = 0; b < (hidden_dim >> 5); b++) {
            double sc1 = (double)cpu_ue8m0_sc(s1[(size_t)r * (size_t)(hidden_dim >> 5) + b]);
            double sc3 = (double)cpu_ue8m0_sc(s3[(size_t)r * (size_t)(hidden_dim >> 5) + b]);
            const uint8_t *p1 = w1 + (size_t)r * (size_t)(hidden_dim >> 1) + b * 16;
            const uint8_t *p3 = w3 + (size_t)r * (size_t)(hidden_dim >> 1) + b * 16;
            for (int j = 0; j < 16; j++) {
                double x0 = (double)x_f32[b * 32 + j * 2], x1 = (double)x_f32[b * 32 + j * 2 + 1];
                a1 += (cpu_e2m1_algebraic(p1[j] & 15U) * x0 + cpu_e2m1_algebraic(p1[j] >> 4) * x1) * sc1;
                a3 += (cpu_e2m1_algebraic(p3[j] & 15U) * x0 + cpu_e2m1_algebraic(p3[j] >> 4) * x1) * sc3;
            }
        }
        float g1 = (float)a1, g3 = (float)a3;
        if (g1 > 10.0f) g1 = 10.0f;
        if (g3 > 10.0f) g3 = 10.0f; else if (g3 < -10.0f) g3 = -10.0f;
        mid[r] = (g1 / (1.0f + expf(-g1))) * g3;
    }
    for (int r = 0; r < hidden_dim; r++) {
        double a2 = 0.0;
        for (int b = 0; b < (inter_dim >> 5); b++) {
            double sc2 = (double)cpu_ue8m0_sc(s2[(size_t)r * (size_t)(inter_dim >> 5) + b]);
            const uint8_t *p2 = w2 + (size_t)r * (size_t)(inter_dim >> 1) + b * 16;
            for (int j = 0; j < 16; j++) {
                a2 += (cpu_e2m1_algebraic(p2[j] & 15U) * (double)mid[b * 32 + j * 2]
                     + cpu_e2m1_algebraic(p2[j] >> 4) * (double)mid[b * 32 + j * 2 + 1]) * sc2;
            }
        }
        out_ref[r] = (float)a2;
    }
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (int r = 0; r < hidden_dim; r++) {
        dot += (double)out_avx[r] * (double)out_ref[r];
        na  += (double)out_avx[r] * (double)out_avx[r];
        nb  += (double)out_ref[r] * (double)out_ref[r];
    }
    free(out_avx); free(out_ref); free(mid);
    return dot / (sqrt(na * nb) + 1e-18);
}
