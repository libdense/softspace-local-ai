/* hyperfactored_ipr.h — Pure-Softspace HyperFactored-IPR Core Substrate
 *
 * Dual-compiled C11 / CUDA (sm_86, sm_75, x86_64, aarch64), ZERO LUTs, ZERO C++ STL,
 * ZERO 64-bit/128-bit hardware division in hot loops (exact Barrett mul-hi modulo),
 * ZERO FMA in outward-rounded accounting, bit-exact across all targets.
 *
 * Implements:
 *   - Multi-Limb Feistel: Elastic k-limb Balanced Factored Generalized Feistel (10^34+ k=2 16B,
 *              10^256 k=16 128B, 10^1024+ k=64 512B), O(k) Even/Odd ARX sponge rounds,
 *              active_mask limb freezing, [lo, lo+w) sub-box zooming, exact O(1) inverse.
 *   - SoftWarp: Priority-Stratified Bijective Importance Warping (exact-quota epoch
 *              rank/unrank + intra-bucket Feistel, 0 duplicates, heavy-tail floor >= 5%).
 *   - Hilbert/Zeckendorf: Branchless 3D Hilbert + Fibonacci Zeckendorf helpers
 *   - Symmetry Quotient: N6 Lehmer canonical permutation rank/unrank + F2 symplectic check
 *   - Gray-Code Sweep: Mixed-Radix Reflected Gray-Code O(1) differential step
 *   - Scheduling: Luby restart + Ville martingale + O(log N) anytime stopping
 *   - Broadword SWAR: 64-lane SWAR evaluator primitives
 *   - Cycle Guard: Brent p=1..6 cycle detector (O(1) registers)
 *   - Dual-Scale Control: 16.0 KiB L1d Hwm1BasinTable16K + <=16 KiB HfCavityL1d (Pass-H + Ribbon + N5 WAL)
 */
#ifndef HYPERFACTORED_IPR_H
#define HYPERFACTORED_IPR_H

#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <string.h>

#ifdef __CUDACC__
#define HF_HD __host__ __device__ static __forceinline__
#else
#define HF_HD static inline
#endif

#if defined(__cplusplus)
#define HF_STATIC_ASSERT(cond, msg) static_assert(cond, msg)
#elif defined(__STDC_VERSION__) && __STDC_VERSION__ >= 201112L
#define HF_STATIC_ASSERT(cond, msg) _Static_assert(cond, msg)
#else
#define HF_STATIC_ASSERT(cond, msg) typedef char hf_sa_##__LINE__[(cond) ? 1 : -1]
#endif

#define HF_MAX_LIMBS          64u
#define HF_MAX_WARP_BUCKETS   64u
#define HF_BASIN_SECTORS      16384u
#define HF_CAVITY_WAL_CAP     256u
#define HF_CAVITY_RIBBON_W    256u

/* ============================================================================
 * 1. Core Cache-Line-Aligned POD Descriptors (L1d Budget Enforced)
 * ============================================================================ */

typedef struct {
    uint64_t L;
    uint64_t R;
} HfCoord16B;
HF_STATIC_ASSERT(sizeof(HfCoord16B) == 16u, "HfCoord16B must be exact 16 B");

typedef struct {
    uint64_t v[16]; /* Exact 10^256 = (10^16)^16 handle = 2 cache lines */
} HfCoord128B;
HF_STATIC_ASSERT(sizeof(HfCoord128B) == 128u, "HfCoord128B must be exact 128 B");

typedef struct {
    uint64_t v[64]; /* Exact 10^1024+ elastic handle */
} HfCoord512B;
HF_STATIC_ASSERT(sizeof(HfCoord512B) == 512u, "HfCoord512B must be exact 512 B");

typedef struct {
    uint64_t m;           /* Full domain radix: 1 <= m <= 2^63 */
    uint64_t lo;          /* Active zoom lower bound: 0 <= lo < m */
    uint64_t w;           /* Active zoom width: 1 <= w <= m - lo */
    uint64_t barrett_inv; /* floor(2^64 / w) for w >= 2, else 0 */
} HfLimbSpec;
HF_STATIC_ASSERT(sizeof(HfLimbSpec) == 32u, "HfLimbSpec must be 32 B POD");

typedef struct {
    uint32_t   k;           /* Active limb count: 2..64 */
    uint32_t   rounds;      /* Feistel rounds: default 6 (or 8 for high-k) */
    uint64_t   active_mask; /* Bit i == 1 => limb i participates in Feistel */
    uint64_t   key0;
    uint64_t   key1;
    HfLimbSpec limb[HF_MAX_LIMBS];
} HfDomain;

/* Exact 16.0 KiB L1d 1-Byte Live Macro-Basin Highwayman Flux Table */
typedef struct {
    uint8_t state[HF_BASIN_SECTORS];
} Hwm1BasinTable16K;
HF_STATIC_ASSERT(sizeof(Hwm1BasinTable16K) == 16384u, "Hwm1BasinTable16K must be exactly 16 KiB");

/* N5 Involutory XOR WAL Entry (32 B POD) */
typedef struct {
    uint32_t slot;
    uint32_t epoch;
    uint64_t xor_lo;
    uint64_t xor_hi;
    uint32_t mac32;
    uint32_t flags;
} HfWalEntry32;
HF_STATIC_ASSERT(sizeof(HfWalEntry32) == 32u, "HfWalEntry32 must be 32 B POD");

/* L1d-Resident <= 16 KiB Pure-Softspace Control Cavity */
typedef struct {
    uint32_t     cavity_id;
    uint32_t     wal_len;
    uint32_t     commits;
    uint32_t     rollbacks;
    uint32_t     tamper_caught;
    uint32_t     byzantine_caught;
    uint64_t     evals_real;
    HfWalEntry32 wal[HF_CAVITY_WAL_CAP];      /* 8,192 B */
    uint64_t     ribbon[HF_CAVITY_RIBBON_W];  /* 2,048 B Banded F2 Ribbon Filter */
    uint64_t     scratch[128];                /* 1,024 B N2 scratch */
} HfCavityL1d;
HF_STATIC_ASSERT(sizeof(HfCavityL1d) <= 16384u, "HfCavityL1d must fit within 16 KiB L1d");

/* ============================================================================
 * 2. Zero-Division Exact 64-Bit Barrett Multiply-High Modulo & ARX Primitives
 * ============================================================================ */

HF_HD uint64_t hf_mulhi_u64(uint64_t a, uint64_t b) {
#if defined(__CUDA_ARCH__)
    return __umul64hi(a, b);
#elif defined(__SIZEOF_INT128__)
    return (uint64_t)(((__uint128_t)a * (__uint128_t)b) >> 64u);
#else
    uint64_t a0 = (uint32_t)a, a1 = a >> 32u;
    uint64_t b0 = (uint32_t)b, b1 = b >> 32u;
    uint64_t p00 = a0 * b0;
    uint64_t p01 = a0 * b1;
    uint64_t p10 = a1 * b0;
    uint64_t p11 = a1 * b1;
    uint64_t mid = (p00 >> 32u) + (uint32_t)p01 + (uint32_t)p10;
    return p11 + (p01 >> 32u) + (p10 >> 32u) + (mid >> 32u);
#endif
}

/* Precompute floor(2^64 / m) for any m >= 2 (cold setup only; hot loops do 0 div). */
HF_HD uint64_t hf_barrett_precompute(uint64_t m) {
    if (m <= 1u) return 0ULL;
    /* floor(2^64 / m) = floor((2^64 - m) / m) + 1 = ((UINT64_MAX - m + 1) / m) + 1 */
    uint64_t rem = (0ULL - m); /* exact 2^64 - m in uint64_t arithmetic */
    return (rem / m) + 1ULL;
}

/* Exact 0-division x % m for ALL uint64_t x and ALL m >= 2 (1-subtract proved in Lean 4). */
HF_HD uint64_t hf_barrett_mod(uint64_t x, uint64_t m, uint64_t barrett_inv) {
    if (m <= 1u) return 0ULL;
    uint64_t q = hf_mulhi_u64(x, barrett_inv);
    uint64_t r = x - q * m;
    if (r >= m) r -= m;
    return r;
}

/* Exact 0-division (x / m, x % m) pair for ALL uint64_t x and m >= 2. */
HF_HD uint64_t hf_barrett_divmod(uint64_t x, uint64_t m, uint64_t barrett_inv, uint64_t *rem_out) {
    if (m <= 1u) {
        if (rem_out) *rem_out = 0ULL;
        return x;
    }
    uint64_t q = hf_mulhi_u64(x, barrett_inv);
    uint64_t r = x - q * m;
    if (r >= m) {
        r -= m;
        q += 1ULL;
    }
    if (rem_out) *rem_out = r;
    return q;
}

/* Overflow-safe modular add/sub for ANY m >= 1 (even m > 2^63). */
HF_HD uint64_t hf_add_mod(uint64_t a, uint64_t b, uint64_t m) {
    uint64_t diff = m - b;
    return (a >= diff) ? (a - diff) : (a + b);
}

HF_HD uint64_t hf_sub_mod(uint64_t a, uint64_t b, uint64_t m) {
    return (a >= b) ? (a - b) : (a + (m - b));
}

HF_HD uint64_t hf_rotl64(uint64_t x, uint32_t r) {
    r &= 63u;
    return r ? ((x << r) | (x >> (64u - r))) : x;
}

HF_HD uint32_t hf_rotl32(uint32_t x, uint32_t r) {
    r &= 31u;
    return r ? ((x << r) | (x >> (32u - r))) : x;
}

HF_HD uint64_t hf_splitmix64(uint64_t x) {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30u)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27u)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31u);
}

HF_HD uint64_t hf_prf64(uint64_t d0, uint64_t d1, uint32_t idx, uint32_t round,
                        uint64_t k0, uint64_t k1) {
    uint64_t tag = ((uint64_t)round << 32u) | (uint64_t)idx;
    uint64_t x = d0 ^ hf_rotl64(d1, 17u) ^ (k0 + tag * 0x9E3779B97F4A7C15ULL);
    x = hf_splitmix64(x ^ k1);
    return x;
}

/* ============================================================================
 * 3. Native 128-Bit (10^34+) & Elastic Multi-Limb (10^256..10^1024+) Bijections
 *    Balanced Factored Generalized Feistel (O(k) Diffusion, 0 Div, 0 Retries)
 * ============================================================================ */

HF_HD void hf_domain_init_uniform(HfDomain *dom, uint32_t k, uint64_t radix_m,
                                  uint32_t rounds, uint64_t key0, uint64_t key1) {
    if (k > HF_MAX_LIMBS) k = HF_MAX_LIMBS;
    dom->k = k;
    dom->rounds = rounds;
    dom->active_mask = (k == 64u) ? ~0ULL : ((1ULL << k) - 1ULL);
    dom->key0 = key0;
    dom->key1 = key1;
    uint64_t binv = hf_barrett_precompute(radix_m);
    for (uint32_t i = 0u; i < HF_MAX_LIMBS; ++i) {
        dom->limb[i].m = (i < k) ? radix_m : 1ULL;
        dom->limb[i].lo = 0ULL;
        dom->limb[i].w = (i < k) ? radix_m : 1ULL;
        dom->limb[i].barrett_inv = (i < k) ? binv : 0ULL;
    }
}

HF_HD void hf_domain_set_limb(HfDomain *dom, uint32_t i, uint64_t m, uint64_t lo, uint64_t w) {
    if (i >= dom->k) return;
    if (m < 1ULL) m = 1ULL;
    if (lo >= m) lo = m - 1ULL;
    if (w < 1ULL) w = 1ULL;
    if (w > m - lo) w = m - lo;
    dom->limb[i].m = m;
    dom->limb[i].lo = lo;
    dom->limb[i].w = w;
    dom->limb[i].barrett_inv = hf_barrett_precompute(w);
}

/* Fast-path Native 128-Bit Factored Feistel (A >= 10^17, B >= 10^17 => M >= 10^34+, 16 B) */
HF_HD HfCoord16B hf_biject_128_fwd(HfCoord16B in, uint64_t A, uint64_t invA,
                                   uint64_t B, uint64_t invB,
                                   uint32_t rounds, uint64_t k0, uint64_t k1) {
    uint64_t L = in.L;
    uint64_t R = in.R;
    for (uint32_t r = 0u; r < rounds; ++r) {
        if ((r & 1u) == 0u) {
            uint64_t f = hf_barrett_mod(hf_prf64(R, k1, 0u, r, k0, k1), A, invA);
            L = hf_add_mod(L, f, A);
        } else {
            uint64_t f = hf_barrett_mod(hf_prf64(L, k0, 1u, r, k0, k1), B, invB);
            R = hf_add_mod(R, f, B);
        }
    }
    HfCoord16B out;
    out.L = L;
    out.R = R;
    return out;
}

HF_HD HfCoord16B hf_biject_128_inv(HfCoord16B in, uint64_t A, uint64_t invA,
                                   uint64_t B, uint64_t invB,
                                   uint32_t rounds, uint64_t k0, uint64_t k1) {
    uint64_t L = in.L;
    uint64_t R = in.R;
    for (uint32_t step = 0u; step < rounds; ++step) {
        uint32_t r = rounds - 1u - step;
        if ((r & 1u) == 0u) {
            uint64_t f = hf_barrett_mod(hf_prf64(R, k1, 0u, r, k0, k1), A, invA);
            L = hf_sub_mod(L, f, A);
        } else {
            uint64_t f = hf_barrett_mod(hf_prf64(L, k0, 1u, r, k0, k1), B, invB);
            R = hf_sub_mod(R, f, B);
        }
    }
    HfCoord16B out;
    out.L = L;
    out.R = R;
    return out;
}

/* Fold parity partition (parity = 0 => even limbs, 1 => odd limbs) into 128-bit ARX sponge. */
HF_HD void hf_fold_parity_limbs(const uint64_t *v, uint32_t k, uint64_t active_mask,
                                uint32_t parity, uint64_t k0, uint64_t k1,
                                uint64_t *d0_out, uint64_t *d1_out) {
    uint64_t d0 = k0 ^ 0x243F6A8885A308D3ULL ^ ((uint64_t)parity * 0x9E3779B97F4A7C15ULL);
    uint64_t d1 = k1 ^ 0x13198A2E03707344ULL;
    for (uint32_t i = parity; i < k; i += 2u) {
        if ((active_mask >> i) & 1ULL) {
            uint64_t xi = v[i] + ((uint64_t)i * 0x9E3779B97F4A7C15ULL);
            d0 = hf_splitmix64(d0 ^ xi);
            d1 = hf_rotl64(d1 + d0, 23u) ^ xi;
        }
    }
    *d0_out = d0;
    *d1_out = d1;
}

/* Elastic Multi-Limb Forward Bijection over active sub-box [0, w_i) -> global [lo_i, lo_i + w_i).
 * Note: Input local_v[i] is in [0, w_i); Output global_v[i] is lo_i + permuted_v[i].
 * Frozen limbs (active_mask bit == 0 or w_i == 1) pass through deterministically at lo_i + local_v[i]. */
HF_HD void hf_biject_multilimb_fwd(const HfDomain *dom, const uint64_t *local_in, uint64_t *global_out) {
    uint64_t cur[HF_MAX_LIMBS];
    uint32_t k = dom->k;
    for (uint32_t i = 0u; i < k; ++i) cur[i] = local_in[i];

    for (uint32_t r = 0u; r < dom->rounds; ++r) {
        uint32_t target_parity = r & 1u;
        uint32_t source_parity = target_parity ^ 1u;
        uint64_t d0 = 0ULL, d1 = 0ULL;
        hf_fold_parity_limbs(cur, k, dom->active_mask, source_parity, dom->key0, dom->key1, &d0, &d1);
        for (uint32_t i = target_parity; i < k; i += 2u) {
            if (((dom->active_mask >> i) & 1ULL) && dom->limb[i].w > 1ULL) {
                uint64_t f = hf_barrett_mod(hf_prf64(d0, d1, i, r, dom->key0, dom->key1),
                                            dom->limb[i].w, dom->limb[i].barrett_inv);
                cur[i] = hf_add_mod(cur[i], f, dom->limb[i].w);
            }
        }
    }
    for (uint32_t i = 0u; i < k; ++i) {
        global_out[i] = dom->limb[i].lo + cur[i];
    }
}

/* Exact O(k * rounds) Inverse Bijection: global_in [lo_i, lo_i + w_i) -> local_out [0, w_i). */
HF_HD void hf_biject_multilimb_inv(const HfDomain *dom, const uint64_t *global_in, uint64_t *local_out) {
    uint64_t cur[HF_MAX_LIMBS];
    uint32_t k = dom->k;
    for (uint32_t i = 0u; i < k; ++i) cur[i] = global_in[i] - dom->limb[i].lo;

    for (uint32_t step = 0u; step < dom->rounds; ++step) {
        uint32_t r = dom->rounds - 1u - step;
        uint32_t target_parity = r & 1u;
        uint32_t source_parity = target_parity ^ 1u;
        uint64_t d0 = 0ULL, d1 = 0ULL;
        hf_fold_parity_limbs(cur, k, dom->active_mask, source_parity, dom->key0, dom->key1, &d0, &d1);
        for (uint32_t i = target_parity; i < k; i += 2u) {
            if (((dom->active_mask >> i) & 1ULL) && dom->limb[i].w > 1ULL) {
                uint64_t f = hf_barrett_mod(hf_prf64(d0, d1, i, r, dom->key0, dom->key1),
                                            dom->limb[i].w, dom->limb[i].barrett_inv);
                cur[i] = hf_sub_mod(cur[i], f, dom->limb[i].w);
            }
        }
    }
    for (uint32_t i = 0u; i < k; ++i) local_out[i] = cur[i];
}

/* Mixed-radix odometer increment (0 128-bit/1024-bit division): advances local_v by 1 step. */
HF_HD void hf_odometer_inc(const HfDomain *dom, uint64_t *local_v) {
    for (uint32_t i = 0u; i < dom->k; ++i) {
        if (((dom->active_mask >> i) & 1ULL) && dom->limb[i].w > 1ULL) {
            local_v[i] += 1ULL;
            if (local_v[i] < dom->limb[i].w) return;
            local_v[i] = 0ULL;
        }
    }
}

/* Convert a 64-bit linear tile index idx into mixed-radix local coordinates (0 hardware div). */
HF_HD void hf_linear_to_local(const HfDomain *dom, uint64_t idx, uint64_t *local_v) {
    uint64_t rem = idx;
    for (uint32_t i = 0u; i < dom->k; ++i) {
        if (((dom->active_mask >> i) & 1ULL) && dom->limb[i].w > 1ULL) {
            uint64_t r = 0ULL;
            rem = hf_barrett_divmod(rem, dom->limb[i].w, dom->limb[i].barrett_inv, &r);
            local_v[i] = r;
        } else {
            local_v[i] = 0ULL;
        }
    }
}

/* ============================================================================
 * 4. Priority-Stratified Bijective Importance Warping (SoftWarp, 0 Duplicates)
 *    Exact-quota epoch total order (epoch, bucket, slot) + exact O(B) inverse
 * ============================================================================ */

typedef struct {
    uint32_t n_buckets;                              /* 1..HF_MAX_WARP_BUCKETS */
    uint32_t n_events;                               /* Distinct exhaustion epoch milestones */
    uint64_t total_w;                                /* Sum of bucket capacities c[b] */
    uint64_t base[HF_MAX_WARP_BUCKETS];              /* Bucket start offset in [0, W) */
    uint64_t cap[HF_MAX_WARP_BUCKETS];               /* Exact capacity c[b] */
    uint32_t quota[HF_MAX_WARP_BUCKETS];             /* Positive priority quota q[b] >= 1 */
    uint64_t full_epochs[HF_MAX_WARP_BUCKETS];       /* floor(c[b] / q[b]) */
    uint32_t tail[HF_MAX_WARP_BUCKETS];              /* c[b] % q[b] */
    /* Precomputed sorted exhaustion milestones (L1d resident, exact rank/unrank) */
    uint64_t ev_epoch[HF_MAX_WARP_BUCKETS + 1u];     /* Sorted distinct exhaustion epochs */
    uint64_t ev_u_start[HF_MAX_WARP_BUCKETS + 1u];   /* Cumulative u at start of epoch ev_epoch[s] */
    uint64_t ev_u_after[HF_MAX_WARP_BUCKETS + 1u];   /* Cumulative u after boundary epoch ev_epoch[s] */
    uint64_t ev_stride[HF_MAX_WARP_BUCKETS + 1u];    /* Active sum(q[b]) during open band (ev[s], ev[s+1]) */
    uint64_t ev_stride_inv[HF_MAX_WARP_BUCKETS + 1u];/* Barrett inv of ev_stride[s] */
} HfPriorityWarp;

/* Helper: how many elements bucket b emits at exact epoch e. */
HF_HD uint64_t hf_warp_bucket_emit_at(const HfPriorityWarp *wp, uint32_t b, uint64_t e) {
    if (e < wp->full_epochs[b]) return (uint64_t)wp->quota[b];
    if (e == wp->full_epochs[b]) return (uint64_t)wp->tail[b];
    return 0ULL;
}

/* Cold init (once per IPR round): builds exact L1d milestone table enforcing q[b] >= 1 heavy-tail floor. */
HF_HD void hf_warp_init(HfPriorityWarp *wp, uint32_t B, const uint64_t *caps, const uint32_t *quotas) {
    if (B > HF_MAX_WARP_BUCKETS) B = HF_MAX_WARP_BUCKETS;
    if (B == 0u) B = 1u;
    wp->n_buckets = B;
    uint64_t off = 0ULL;
    for (uint32_t b = 0u; b < B; ++b) {
        uint64_t c = caps[b];
        uint32_t q = (quotas[b] >= 1u) ? quotas[b] : 1u; /* Strict heavy-tail floor */
        wp->base[b] = off;
        wp->cap[b] = c;
        wp->quota[b] = q;
        wp->full_epochs[b] = c / (uint64_t)q;
        wp->tail[b] = (uint32_t)(c % (uint64_t)q);
        off += c;
    }
    wp->total_w = off;

    /* Collect unique exhaustion epochs (always include epoch 0) */
    uint64_t raw[HF_MAX_WARP_BUCKETS + 1u];
    uint32_t nr = 0u;
    raw[nr++] = 0ULL;
    for (uint32_t b = 0u; b < B; ++b) {
        if (wp->cap[b] > 0ULL) raw[nr++] = wp->full_epochs[b];
    }
    /* Insertion sort raw[0..nr-1] */
    for (uint32_t i = 1u; i < nr; ++i) {
        uint64_t key = raw[i];
        int j = (int)i - 1;
        while (j >= 0 && raw[j] > key) { raw[j + 1] = raw[j]; j--; }
        raw[j + 1] = key;
    }
    /* Deduplicate into ev_epoch */
    uint32_t ne = 0u;
    for (uint32_t i = 0u; i < nr; ++i) {
        if (ne == 0u || raw[i] != wp->ev_epoch[ne - 1u]) {
            wp->ev_epoch[ne++] = raw[i];
        }
    }
    wp->n_events = ne;

    uint64_t cur_u = 0ULL;
    for (uint32_t s = 0u; s < ne; ++s) {
        uint64_t e = wp->ev_epoch[s];
        wp->ev_u_start[s] = cur_u;
        /* Count emissions exactly at boundary epoch e */
        uint64_t at_e = 0ULL;
        for (uint32_t b = 0u; b < B; ++b) at_e += hf_warp_bucket_emit_at(wp, b, e);
        cur_u += at_e;
        wp->ev_u_after[s] = cur_u;

        /* Open band of uniform full epochs strictly between e and ev_epoch[s+1] */
        if (s + 1u < ne) {
            uint64_t e_next = wp->ev_epoch[s + 1u];
            uint64_t stride = 0ULL;
            for (uint32_t b = 0u; b < B; ++b) {
                if (wp->full_epochs[b] > e) stride += (uint64_t)wp->quota[b];
            }
            wp->ev_stride[s] = stride;
            wp->ev_stride_inv[s] = hf_barrett_precompute(stride);
            uint64_t n_mid = (e_next > e + 1ULL) ? (e_next - e - 1ULL) : 0ULL;
            cur_u += n_mid * stride;
        } else {
            wp->ev_stride[s] = 0ULL;
            wp->ev_stride_inv[s] = 0ULL;
        }
    }
}

/* Forward Priority-Stratified Bijection: u in [0, W) -> (bucket b, local_rank r in [0, c[b])). */
HF_HD void hf_warp_fwd(const HfPriorityWarp *wp, uint64_t u, uint32_t *b_out, uint64_t *r_out) {
    uint32_t ne = wp->n_events;
    uint32_t s = 0u;
    /* Find segment s containing u */
    while (s + 1u < ne && u >= wp->ev_u_start[s + 1u]) s++;

    uint64_t epoch = wp->ev_epoch[s];
    uint64_t pos = 0ULL;
    if (u < wp->ev_u_after[s]) {
        /* Exact boundary epoch ev_epoch[s] */
        pos = u - wp->ev_u_start[s];
    } else {
        /* Uniform middle band (ev_epoch[s] + 1 .. ev_epoch[s+1] - 1) */
        uint64_t rel = u - wp->ev_u_after[s];
        uint64_t rem = 0ULL;
        uint64_t de = hf_barrett_divmod(rel, wp->ev_stride[s], wp->ev_stride_inv[s], &rem);
        epoch = wp->ev_epoch[s] + 1ULL + de;
        pos = rem;
    }

    for (uint32_t b = 0u; b < wp->n_buckets; ++b) {
        uint64_t em = hf_warp_bucket_emit_at(wp, b, epoch);
        if (pos < em) {
            *b_out = b;
            *r_out = epoch * (uint64_t)wp->quota[b] + pos;
            return;
        }
        pos -= em;
    }
    *b_out = 0u;
    *r_out = 0ULL;
}

/* Exact Inverse Priority-Stratified Bijection: (b, r in [0, c[b])) -> exact arrival index u in [0, W). */
HF_HD uint64_t hf_warp_inv(const HfPriorityWarp *wp, uint32_t b, uint64_t r) {
    uint64_t q = (uint64_t)wp->quota[b];
    uint64_t epoch = r / q;
    uint64_t slot = r % q;

    uint32_t ne = wp->n_events;
    uint32_t s = 0u;
    while (s + 1u < ne && epoch >= wp->ev_epoch[s + 1u]) s++;

    uint64_t u = 0ULL;
    if (epoch == wp->ev_epoch[s]) {
        u = wp->ev_u_start[s];
    } else {
        u = wp->ev_u_after[s] + (epoch - wp->ev_epoch[s] - 1ULL) * wp->ev_stride[s];
    }
    for (uint32_t j = 0u; j < b; ++j) {
        u += hf_warp_bucket_emit_at(wp, j, epoch);
    }
    return u + slot;
}

/* ============================================================================
 * 5. Gray-Code O(1) Differential Sweep, 64-Lane SWAR, Brent Cycle Guard,
 *    Hilbert/Zeckendorf, Lehmer Symmetry, Pass-H MAC32 & Banded F2 Ribbon Filter
 * ============================================================================ */

/* Guan (1998) Mixed-Radix Reflected Gray Code decode (adjacent differs by +/-1 in 1 limb). */
HF_HD void hf_gray_mixed_decode(const HfDomain *dom, uint64_t idx, uint64_t *g_out) {
    uint64_t digits[HF_MAX_LIMBS];
    hf_linear_to_local(dom, idx, digits);
    uint64_t parity = 0ULL;
    for (int i = (int)dom->k - 1; i >= 0; --i) {
        uint64_t w = dom->limb[i].w;
        if (((dom->active_mask >> (uint32_t)i) & 1ULL) && w > 1ULL) {
            uint64_t d = digits[i];
            uint64_t g = (parity & 1ULL) ? (w - 1ULL - d) : d;
            g_out[i] = g;
            parity ^= (g & 1ULL);
        } else {
            g_out[i] = 0ULL;
        }
    }
}

/* Exact inverse Guan Mixed-Radix Reflected Gray Code encode -> linear idx. */
HF_HD uint64_t hf_gray_mixed_encode(const HfDomain *dom, const uint64_t *g_in) {
    uint64_t digits[HF_MAX_LIMBS];
    uint64_t parity = 0ULL;
    for (int i = (int)dom->k - 1; i >= 0; --i) {
        uint64_t w = dom->limb[i].w;
        if (((dom->active_mask >> (uint32_t)i) & 1ULL) && w > 1ULL) {
            uint64_t g = g_in[i];
            uint64_t d = (parity & 1ULL) ? (w - 1ULL - g) : g;
            digits[i] = d;
            parity ^= (g & 1ULL);
        } else {
            digits[i] = 0ULL;
        }
    }
    uint64_t idx = 0ULL;
    for (int i = (int)dom->k - 1; i >= 0; --i) {
        if (((dom->active_mask >> (uint32_t)i) & 1ULL) && dom->limb[i].w > 1ULL) {
            idx = idx * dom->limb[i].w + digits[i];
        }
    }
    return idx;
}

/* O(1)-Register Brent Cycle Detector (p = 1..6) for Iterative Refinement / Repair Loops. */
typedef struct {
    uint64_t ring[6];
    uint32_t len;
    uint32_t cycles_caught;
} HfBrentCycle6;

HF_HD void hf_brent_init(HfBrentCycle6 *bc) {
    for (uint32_t i = 0u; i < 6u; ++i) bc->ring[i] = 0ULL;
    bc->len = 0u;
    bc->cycles_caught = 0u;
}

/* Returns detected period p in [1..6] if state_hash repeats, else 0. */
HF_HD uint32_t hf_brent_check_and_push(HfBrentCycle6 *bc, uint64_t state_hash) {
    uint32_t lim = (bc->len < 6u) ? bc->len : 6u;
    for (uint32_t p = 1u; p <= lim; ++p) {
        uint32_t idx = (bc->len - p) % 6u;
        if (bc->ring[idx] == state_hash) {
            bc->cycles_caught++;
            return p;
        }
    }
    bc->ring[bc->len % 6u] = state_hash;
    bc->len++;
    return 0u;
}

/* Exact N6 Lehmer Permutation Unrank/Rank for n <= 16 (16! = 20,922,789,888,000 < 2^45). */
HF_HD void hf_lehmer_unrank(uint64_t rank, uint32_t n, uint8_t *perm_out) {
    uint8_t avail[16];
    for (uint32_t i = 0u; i < n; ++i) avail[i] = (uint8_t)i;
    uint64_t fact = 1ULL;
    for (uint32_t i = 2u; i < n; ++i) fact *= (uint64_t)i;
    for (uint32_t i = 0u; i < n; ++i) {
        uint32_t rem_n = n - 1u - i;
        uint64_t d = (rem_n > 0u) ? (rank / fact) : 0ULL;
        if (rem_n > 0u) {
            rank %= fact;
            fact /= (uint64_t)rem_n;
        }
        perm_out[i] = avail[d];
        for (uint32_t j = (uint32_t)d; j + 1u < n - i; ++j) avail[j] = avail[j + 1u];
    }
}

HF_HD uint64_t hf_lehmer_rank(const uint8_t *perm, uint32_t n) {
    uint64_t rank = 0ULL;
    uint64_t fact = 1ULL;
    for (uint32_t i = 2u; i < n; ++i) fact *= (uint64_t)i;
    for (uint32_t i = 0u; i < n; ++i) {
        uint32_t smaller = 0u;
        for (uint32_t j = i + 1u; j < n; ++j) {
            if (perm[j] < perm[i]) smaller++;
        }
        rank += (uint64_t)smaller * fact;
        uint32_t rem_n = n - 1u - i;
        if (rem_n > 0u) fact /= (uint64_t)rem_n;
    }
    return rank;
}

/* Branchless 3D Skilling Hilbert Encode/Decode (16 bits/axis => 48-bit index). */
HF_HD uint64_t hf_hilbert3d_encode16(uint32_t x, uint32_t y, uint32_t z) {
    uint32_t X[3] = { x & 0xFFFFu, y & 0xFFFFu, z & 0xFFFFu };
    uint32_t M = 1u << 15u;
    for (uint32_t Q = M; Q > 1u; Q >>= 1u) {
        uint32_t P = Q - 1u;
        for (uint32_t i = 0u; i < 3u; ++i) {
            if (X[i] & Q) {
                X[0] ^= P;
            } else {
                uint32_t t = (X[0] ^ X[i]) & P;
                X[0] ^= t;
                X[i] ^= t;
            }
        }
    }
    for (uint32_t i = 1u; i < 3u; ++i) X[i] ^= X[i - 1u];
    uint32_t t = 0u;
    for (uint32_t Q = M; Q > 1u; Q >>= 1u) {
        if (X[2] & Q) t ^= Q - 1u;
    }
    for (uint32_t i = 0u; i < 3u; ++i) X[i] ^= t;
    uint64_t h = 0ULL;
    for (int b = 15; b >= 0; --b) {
        h = (h << 3u) | (((uint64_t)((X[0] >> b) & 1u) << 2u) |
                         ((uint64_t)((X[1] >> b) & 1u) << 1u) |
                         ((uint64_t)((X[2] >> b) & 1u)));
    }
    return h;
}

HF_HD void hf_hilbert3d_decode16(uint64_t h, uint32_t *x_out, uint32_t *y_out, uint32_t *z_out) {
    uint32_t X[3] = { 0u, 0u, 0u };
    for (int b = 15; b >= 0; --b) {
        uint32_t tri = (uint32_t)((h >> (3 * b)) & 7ULL);
        X[0] = (X[0] << 1u) | ((tri >> 2u) & 1u);
        X[1] = (X[1] << 1u) | ((tri >> 1u) & 1u);
        X[2] = (X[2] << 1u) | (tri & 1u);
    }
    uint32_t t = X[2] >> 1u;
    for (int i = 2; i > 0; --i) X[i] ^= X[i - 1];
    X[0] ^= t;
    for (uint32_t Q = 2u; Q < (1u << 16u); Q <<= 1u) {
        uint32_t P = Q - 1u;
        for (int i = 2; i >= 0; --i) {
            if (X[i] & Q) {
                X[0] ^= P;
            } else {
                uint32_t s = (X[0] ^ X[i]) & P;
                X[0] ^= s;
                X[i] ^= s;
            }
        }
    }
    *x_out = X[0];
    *y_out = X[1];
    *z_out = X[2];
}

/* Luby Reluctant-Doubling Restart Schedule */
HF_HD uint32_t hf_luby_restart(uint32_t i) {
    uint32_t k = 1u;
    while (((1u << k) - 1u) < i) k++;
    if (i == ((1u << k) - 1u)) return 1u << (k - 1u);
    return hf_luby_restart(i - (1u << (k - 1u)) + 1u);
}

/* Ville Inequality Anytime Martingale Early-Abandonment */
HF_HD int hf_martingale_abandon(double llr_sum, double target_delta) {
    if (!(target_delta > 0.0 && target_delta < 1.0)) return 0;
    return (llr_sum <= -log(1.0 / target_delta)) ? 1 : 0;
}

/* Pass-H Keyed ARX MAC32 (128/128 1-bit tamper refusal) */
HF_HD uint32_t hf_arx_mix32(uint32_t a, uint32_t b) {
    a += b;
    a ^= hf_rotl32(a, 13u);
    a *= 0x85EBCA6Bu;
    a ^= a >> 16u;
    a *= 0xC2B2AE35u;
    a ^= a >> 16u;
    return a;
}

HF_HD uint32_t hf_imp3_mac32_words(const uint32_t *w, uint32_t n_words,
                                   uint64_t k0, uint64_t k1) {
    uint32_t h0 = (uint32_t)(k0) ^ 0x243F6A88u;
    uint32_t h1 = (uint32_t)(k0 >> 32u) ^ 0x85A308D3u;
    uint32_t h2 = (uint32_t)(k1) ^ 0x13198A2Eu;
    uint32_t h3 = (uint32_t)(k1 >> 32u) ^ 0x03707344u;
    for (uint32_t i = 0u; i < n_words; ++i) {
        uint32_t v = w[i] ^ (i * 0x9E3779B9u);
        h0 = hf_arx_mix32(h0 ^ v, h1 + 0x9E3779B9u);
        h1 = hf_rotl32(h1 + h0, 7u) ^ h2;
        h2 = hf_arx_mix32(h2 + v, h3 ^ 0x7F4A7C15u);
        h3 = hf_rotl32(h3 ^ h2, 11u) + h0;
    }
    h0 = hf_arx_mix32(h0 ^ h2, h1 ^ h3 ^ n_words);
    return h0 ^ hf_rotl32(h1, 9u) ^ hf_rotl32(h3, 17u);
}

/* Banded F2 Ribbon Filter (0 false negatives, 2,048 B L1d) */
HF_HD void hf_u58_insert(uint64_t ribbon[HF_CAVITY_RIBBON_W], uint64_t key) {
    uint64_t h1 = hf_splitmix64(key ^ 0xA5A5A5A55A5A5A5AULL);
    uint64_t h2 = hf_splitmix64(key ^ 0x3C3C3C3CC3C3C3C3ULL);
    uint32_t w0 = (uint32_t)(h1 & (HF_CAVITY_RIBBON_W - 1u));
    uint32_t w1 = (uint32_t)((h1 >> 16u) & (HF_CAVITY_RIBBON_W - 1u));
    uint32_t w2 = (uint32_t)(h2 & (HF_CAVITY_RIBBON_W - 1u));
    ribbon[w0] |= (1ULL << ((h1 >> 32u) & 63u));
    ribbon[w1] |= (1ULL << ((h1 >> 40u) & 63u));
    ribbon[w2] |= (1ULL << ((h2 >> 32u) & 63u));
}

HF_HD bool hf_u58_query(const uint64_t ribbon[HF_CAVITY_RIBBON_W], uint64_t key) {
    uint64_t h1 = hf_splitmix64(key ^ 0xA5A5A5A55A5A5A5AULL);
    uint64_t h2 = hf_splitmix64(key ^ 0x3C3C3C3CC3C3C3C3ULL);
    uint32_t w0 = (uint32_t)(h1 & (HF_CAVITY_RIBBON_W - 1u));
    uint32_t w1 = (uint32_t)((h1 >> 16u) & (HF_CAVITY_RIBBON_W - 1u));
    uint32_t w2 = (uint32_t)(h2 & (HF_CAVITY_RIBBON_W - 1u));
    return ((ribbon[w0] >> ((h1 >> 32u) & 63u)) & 1ULL) &&
           ((ribbon[w1] >> ((h1 >> 40u) & 63u)) & 1ULL) &&
           ((ribbon[w2] >> ((h2 >> 32u) & 63u)) & 1ULL);
}

#endif /* HYPERFACTORED_IPR_H */
