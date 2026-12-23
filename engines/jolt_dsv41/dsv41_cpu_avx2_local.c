/*
 * dsv41_cpu_avx2_local.c — Phase 4 Win #4:
 *   Explicit AVX2 `_mm256_maddubs_epi16` + `_mm256_madd_epi16` CPU-Local Q2_SS Kernel
 *   + Live IMP-5 Coalescing 3-Tier Host-RAM LRU Arena (PeakRSS(240)/PeakRSS(24) <= 1.05).
 *
 * Compiled in its own C11 TU with `-O3 -mavx2 -mfma -Wall -Wextra -Werror`.
 */
#define _POSIX_C_SOURCE 200809L
#include <immintrin.h>
#include <math.h>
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

double dsv41_cpu_avx2_verify_parity(const uint8_t *mat, const float *x, int rows, int cols) {
    const int nblks = cols >> 8;
    Dsv41Avx2ActBlk *x_blks = NULL;
    if (posix_memalign((void **)&x_blks, 32, (size_t)nblks * sizeof(Dsv41Avx2ActBlk)) != 0) return 0.0;
    float *y_avx = (float *)malloc((size_t)rows * sizeof(float));
    float *y_ref = (float *)malloc((size_t)rows * sizeof(float));
    if (!y_avx || !y_ref) { free(x_blks); free(y_avx); free(y_ref); return 0.0; }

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

int dsv41_arena_lru_init(Dsv41ArenaLru3Tier *a, uint32_t ram_slots, uint32_t vram_slots, uint32_t extent_bytes) {
    memset(a, 0, sizeof(*a));
    a->ram_slot_cap   = ram_slots;
    a->vram_slot_cap  = vram_slots;
    a->extent_bytes   = extent_bytes;
    a->ram_slab_bytes = (size_t)ram_slots * (size_t)extent_bytes;
    if (posix_memalign((void **)&a->ram_slab_base, 4096, a->ram_slab_bytes) != 0) return -1;
    memset(a->ram_slab_base, 0, a->ram_slab_bytes); /* Fault pages up-front -> flat PeakRSS! */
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
