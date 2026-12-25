#ifndef SOFTSPACE_LOCAL_AI_GLEAN_DECK_BRIDGE_H
#define SOFTSPACE_LOCAL_AI_GLEAN_DECK_BRIDGE_H

/* glean_deck_bridge.h — Campaign C11 Bridge wiring upgraded closed-world glean-deck (glean 0.8.1)
 * (`16.57 Gdraws/s` RTX 3070, 6x faster steady mid-epoch bucket-run CPU batch matching
 * `gd_abi_warp_draw_batch_i64`, `SoftspaceOracle v7` `10000 bp`, `-DHWM_NO_SELFTEST_ARENA`)
 * into `softspace-local-ai/coprocessor` with 100% bit-exact libsoftdeck v2 parity.
 */

#ifdef SOFTSPACE_USE_GLEAN_DECK
#include "glean_deck_compat.h"

/* Header-only steady mid-epoch bucket-run CPU batch draw (bit-exact with gd_abi_warp_draw_batch_i64!) */
static inline void ss_glean_warp_draw_chunk_i64(
    const GdWarp *w,
    uint64_t start_u,
    uint32_t i_lo,
    uint32_t i_hi,
    int64_t *items_out,
    uint32_t *buckets_out
) {
    const GdWarpBaseN4  *base = &w->n4;
    const GdWarpSchedN2 *sc   = &w->n2;
    const uint64_t fast_lo  = sc->ev_u_after[0];
    const uint64_t fast_hi  = (sc->n_events > 1u) ? sc->ev_u_start[1] : sc->total_rem;
    const uint64_t stride0  = sc->ev_stride[0];
    const uint64_t mid_mask = sc->ev_mid_mask[0];

    uint32_t i = i_lo;
    while (i < i_hi && (start_u + (uint64_t)i) < fast_lo) {
        uint32_t b = 0u;
        items_out[i] = (int64_t)gd_warp_draw(w, start_u + (uint64_t)i, &b);
        if (buckets_out) buckets_out[i] = b;
        i++;
    }

    if (i < i_hi && stride0 != 0ULL && mid_mask != 0ULL && (start_u + (uint64_t)i) < fast_hi) {
        uint64_t max_in_mid = fast_hi - start_u;
        uint32_t mid_end = (max_in_mid < (uint64_t)i_hi) ? (uint32_t)max_in_mid : i_hi;
        uint64_t u0 = start_u + (uint64_t)i;
        uint64_t pos = 0ULL;
        uint64_t de = gd_barrett_divmod(u0 - fast_lo, stride0, sc->ev_stride_inv[0], &pos);
        uint64_t epoch = sc->ev_epoch[0] + 1ULL + de;

        uint64_t rem_mask = mid_mask;
        uint32_t cur_b = 0u;
        while (rem_mask) {
            cur_b = gd_ctz64(rem_mask);
            rem_mask &= (rem_mask - 1ULL);
            uint64_t qb = (uint64_t)sc->quota[cur_b];
            if (pos < qb) break;
            pos -= qb;
        }

        while (i < mid_end) {
            uint64_t qb = (uint64_t)sc->quota[cur_b];
            uint64_t avail = qb - pos;
            uint32_t left = mid_end - i;
            uint32_t run = (avail < (uint64_t)left) ? (uint32_t)avail : left;

            uint64_t local_rank = sc->drawn_offset[cur_b] + epoch * qb + pos;
            uint64_t bk0 = base->key0 ^ ((uint64_t)cur_b * 0x9E3779B97F4A7C15ULL);
            uint64_t bk1 = base->key1 ^ ((uint64_t)(cur_b + 1u) * 0xBF58476D1CE4E5B9ULL);
            uint64_t base_b = base->base[cur_b];
            const GdBucketDeck *bd = &base->bdeck[cur_b];

            if (bd->mode == GD_MODE_FACTORED) {
                uint64_t R = 0ULL;
                uint64_t L = gd_barrett_divmod(local_rank, bd->b, bd->inv_b, &R);
                uint64_t bd_a = bd->a, bd_b = bd->b, inv_a = bd->inv_a, inv_b = bd->inv_b;
                for (uint32_t t = 0u; t < run; ++t) {
                    items_out[i + t] = (int64_t)(base_b + gd_bdeck_at_factored_lr(L, R, bd_a, bd_b, inv_a, inv_b, bk0, bk1));
                    R++;
                    if (R == bd_b) { R = 0ULL; L++; }
                }
            } else if (bd->mode == GD_MODE_TRIVIAL) {
                for (uint32_t t = 0u; t < run; ++t) items_out[i + t] = (int64_t)base_b;
            } else {
                for (uint32_t t = 0u; t < run; ++t) {
                    items_out[i + t] = (int64_t)(base_b + gd_bdeck_at_cyclewalk(bd, local_rank + (uint64_t)t, bk0, bk1));
                }
            }
            if (buckets_out) {
                for (uint32_t t = 0u; t < run; ++t) buckets_out[i + t] = cur_b;
            }
            i += run;
            pos += (uint64_t)run;
            if (pos >= qb) {
                pos = 0ULL;
                if (rem_mask == 0ULL) {
                    epoch++;
                    rem_mask = mid_mask;
                }
                cur_b = gd_ctz64(rem_mask);
                rem_mask &= (rem_mask - 1ULL);
            }
        }
    }

    while (i < i_hi) {
        uint32_t b = 0u;
        items_out[i] = (int64_t)gd_warp_draw(w, start_u + (uint64_t)i, &b);
        if (buckets_out) buckets_out[i] = b;
        i++;
    }
}

static inline uint32_t ss_glean_warp_draw_batch_i64(
    const GdWarp *w,
    uint64_t start_u,
    uint32_t count,
    int64_t *items_out,
    uint32_t *buckets_out
) {
    if (!w || !items_out || start_u >= w->n2.total_rem) return 0u;
    uint64_t rem = w->n2.total_rem - start_u;
    uint32_t n = ((uint64_t)count <= rem) ? count : (uint32_t)rem;
    if (n == 0u) return 0u;
#if defined(_OPENMP) && !defined(__wasm__) && !defined(__CUDACC__)
    if (n >= 16384u) {
        const uint32_t n_chunks = 5u;
        uint32_t chunk = (n + n_chunks - 1u) / n_chunks;
        #pragma omp parallel for schedule(static, 1) num_threads(5)
        for (uint32_t c = 0u; c < n_chunks; ++c) {
            uint32_t lo = c * chunk;
            if (lo < n) {
                uint32_t hi = lo + chunk;
                if (hi > n) hi = n;
                ss_glean_warp_draw_chunk_i64(w, start_u, lo, hi, items_out, buckets_out);
            }
        }
        return n;
    }
#endif
    ss_glean_warp_draw_chunk_i64(w, start_u, 0u, n, items_out, buckets_out);
    return n;
}
#else
#include "softdeck.h"

static inline uint32_t ss_glean_warp_draw_batch_i64(
    const SdWarp *w,
    uint64_t start_u,
    uint32_t count,
    int64_t *items_out,
    uint32_t *buckets_out
) {
    if (!w || !items_out || start_u >= w->n2.total_rem) return 0u;
    uint64_t rem = w->n2.total_rem - start_u;
    uint32_t n = ((uint64_t)count <= rem) ? count : (uint32_t)rem;
    for (uint32_t i = 0u; i < n; ++i) {
        uint32_t b = 0u;
        items_out[i] = (int64_t)sd_warp_draw(w, start_u + (uint64_t)i, &b);
        if (buckets_out) buckets_out[i] = b;
    }
    return n;
}
#endif

#endif /* SOFTSPACE_LOCAL_AI_GLEAN_DECK_BRIDGE_H */
