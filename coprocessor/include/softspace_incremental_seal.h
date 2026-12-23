#ifndef SOFTSPACE_INCREMENTAL_SEAL_H
#define SOFTSPACE_INCREMENTAL_SEAL_H

/*
 * softspace_incremental_seal.h - Track L1: O(changed) Sparse Involutory Incremental Seal
 *
 * Dual-compiled C11/CUDA (__host__ __device__) Pure-Softspace header porting sparse additive-digest
 * O(changed) additive-digest incremental seal architecture (additive-digest sparse seal)
 * directly into HyperFactored-IPR HyperFactored-IPR (R7 codebase slabs & swarmchamber_core).
 *
 * Algebraic Invariants (Formally Proved in lean/HyperFactoredCoreUnificationProofs.lean):
 *   1. Exact 20 B unpadded sparse patch entry: index (4 B) + 4 XOR delta words (16 B).
 *   2. Exact involution: toggle(toggle(slab, P), P) == slab (memcmp == 0, 0 B on record).
 *   3. Exact full-slab equivalence: O(changed) additive 128-bit digest update equals O(N)
 *      full-slab re-seal bit-for-bit across arbitrary slab sizes (12.5 MiB R7 / 64 MiB vaults).
 *   4. Fail-closed Pass-H ARX MAC32 per 16 B carrier + 128/128 1-bit tamper refusal.
 *   5. Zero hot-loop heap allocations, zero FMA, zero LUT bloat, strictly L1d-safe.
 */

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __CUDACC__
#define SS_ISEAL_HD __host__ __device__ static inline
#else
#define SS_ISEAL_HD static inline
#endif

#ifdef __cplusplus
#define SS_ISEAL_STATIC_ASSERT(cond, msg) static_assert((cond), msg)
#else
#define SS_ISEAL_STATIC_ASSERT(cond, msg) _Static_assert((cond), msg)
#endif

#define SS_ISEAL_MAGIC      0x4c534953u /* "SISL" LE */
#define SS_ISEAL_MAX_PATCH  256u        /* 256 x 20 B = 5,120 B (strictly L1d-resident) */

/* 16 B Pass-H Sealed Carrier (4 x 32-bit words, bit-compatible with SsParticle16) */
typedef struct {
    uint32_t w[4];
} SsIncCarrier16;
SS_ISEAL_STATIC_ASSERT(sizeof(SsIncCarrier16) == 16u, "SsIncCarrier16 must be 16 B");

/* 20 B Unpadded Sparse Seal Patch Entry (compact 20 B unpadded sparse entry) */
typedef struct {
    uint32_t index;
    uint32_t delta_w[4];
} SsIncSealEntry20;
SS_ISEAL_STATIC_ASSERT(sizeof(SsIncSealEntry20) == 20u, "SsIncSealEntry20 must be exact 20 B, no padding");

/* 16 B Additive 128-bit Slab Digest (exact commutative monoid under uint64_t wrap-add) */
typedef struct {
    uint64_t lo;
    uint64_t hi;
} SsIncDigest128;
SS_ISEAL_STATIC_ASSERT(sizeof(SsIncDigest128) == 16u, "SsIncDigest128 must be 16 B");

/* 64 B Cache-Line-Aligned Incremental Seal Header */
typedef struct {
    uint32_t       magic;
    uint32_t       domain;
    uint32_t       epoch;
    uint32_t       carrier_count;
    uint64_t       key0;
    uint64_t       key1;
    SsIncDigest128 digest;
    uint32_t       header_mac32;
    uint32_t       flags;
    uint64_t       reserved;
} SsIncSealHeader64;
SS_ISEAL_STATIC_ASSERT(sizeof(SsIncSealHeader64) == 64u, "SsIncSealHeader64 must be exact 64 B");

/* Fixed-Backing L1d-Resident Sparse Patch Capsule (<= 6 KiB, zero heap allocations) */
typedef struct {
    uint32_t         magic;
    uint32_t         domain;
    uint32_t         from_epoch;
    uint32_t         to_epoch;
    uint32_t         entry_count;
    uint32_t         patch_mac32;
    SsIncDigest128   digest_delta;
    SsIncSealEntry20 entries[SS_ISEAL_MAX_PATCH]; /* 5,120 B */
} SsIncSealPatchL1d;
SS_ISEAL_STATIC_ASSERT(sizeof(SsIncSealPatchL1d) <= 16384u,
                       "L1d-cap: SsIncSealPatchL1d must fit <= 16 KiB L1d");

SS_ISEAL_HD uint32_t ss_iseal_rotl32(uint32_t x, uint32_t r) {
    return (x << r) | (x >> (32u - r));
}

SS_ISEAL_HD uint64_t ss_iseal_mix64(uint64_t x, uint64_t k) {
    x ^= k;
    x *= 0xbf58476d1ce4e5b9ULL;
    x ^= (x >> 30u);
    x *= 0x94d049bb133111ebULL;
    return x ^ (x >> 31u);
}

/* Keyed ARX MAC32 binding carrier payload words (w0, w1, w2) to its slab index & domain */
SS_ISEAL_HD uint32_t ss_iseal_carrier_mac32(uint32_t w0, uint32_t w1, uint32_t w2,
                                            uint32_t idx, uint32_t domain,
                                            uint64_t k0, uint64_t k1) {
    uint32_t a = w0 ^ (uint32_t)(k0 & 0xffffffffu) ^ idx;
    uint32_t b = w1 ^ (uint32_t)(k0 >> 32u) ^ domain;
    uint32_t c = w2 ^ (uint32_t)(k1 & 0xffffffffu) ^ 0x9e3779b9u;
    uint32_t d = (uint32_t)(k1 >> 32u) ^ (idx * 0x85ebca6bu);
    for (uint32_t r = 0u; r < 4u; ++r) {
        a += b; d ^= a; d = ss_iseal_rotl32(d, 16u);
        c += d; b ^= c; b = ss_iseal_rotl32(b, 12u);
        a += b; d ^= a; d = ss_iseal_rotl32(d, 8u);
        c += d; b ^= c; b = ss_iseal_rotl32(b, 7u);
    }
    return a ^ b ^ c ^ d;
}

/* Build an authenticated 16 B carrier from 3 payload words (12 B payload + 4 B MAC32) */
SS_ISEAL_HD SsIncCarrier16 ss_iseal_make_carrier(uint32_t w0, uint32_t w1, uint32_t w2,
                                                 uint32_t idx, uint32_t domain,
                                                 uint64_t k0, uint64_t k1) {
    SsIncCarrier16 c;
    c.w[0] = w0;
    c.w[1] = w1;
    c.w[2] = w2;
    c.w[3] = ss_iseal_carrier_mac32(w0, w1, w2, idx, domain, k0, k1);
    return c;
}

/* Constant-time carrier authentication check */
SS_ISEAL_HD bool ss_iseal_verify_carrier(const SsIncCarrier16 *c, uint32_t idx,
                                         uint32_t domain, uint64_t k0, uint64_t k1) {
    if (!c) return false;
    uint32_t want = ss_iseal_carrier_mac32(c->w[0], c->w[1], c->w[2], idx, domain, k0, k1);
    return ((c->w[3] ^ want) == 0u);
}

/* Keyed per-carrier 128-bit additive digest contribution h(idx, carrier) */
SS_ISEAL_HD SsIncDigest128 ss_iseal_carrier_digest(const SsIncCarrier16 *c, uint32_t idx,
                                                   uint32_t domain, uint64_t k0, uint64_t k1) {
    uint64_t p0 = ((uint64_t)c->w[1] << 32u) | (uint64_t)c->w[0];
    uint64_t p1 = ((uint64_t)c->w[3] << 32u) | (uint64_t)c->w[2];
    uint64_t tag = ((uint64_t)domain << 32u) | (uint64_t)idx;
    SsIncDigest128 d;
    d.lo = ss_iseal_mix64(p0 ^ tag, k0 ^ 0x243f6a8885a308d3ULL) ^
           ss_iseal_mix64(p1, k1 ^ 0x13198a2e03707344ULL);
    d.hi = ss_iseal_mix64(p1 ^ (tag * 0x9e3779b97f4a7c15ULL), k1 ^ 0xa4093822299f31d0ULL) ^
           ss_iseal_mix64(p0, k0 ^ 0x082efa98ec4e6c89ULL);
    return d;
}

SS_ISEAL_HD uint32_t ss_iseal_header_mac32(const SsIncSealHeader64 *h) {
    uint64_t m = ss_iseal_mix64(((uint64_t)h->magic << 32u) | h->domain, h->key0);
    m ^= ss_iseal_mix64(((uint64_t)h->epoch << 32u) | h->carrier_count, h->key1);
    m ^= ss_iseal_mix64(h->digest.lo, h->key0 ^ 0x9e3779b97f4a7c15ULL);
    m ^= ss_iseal_mix64(h->digest.hi, h->key1 ^ 0xbf58476d1ce4e5b9ULL);
    m ^= ss_iseal_mix64((uint64_t)h->flags, h->key0 ^ h->key1);
    return (uint32_t)(m ^ (m >> 32u));
}

SS_ISEAL_HD uint32_t ss_iseal_patch_mac32(const SsIncSealPatchL1d *p, uint64_t k0, uint64_t k1) {
    uint64_t m = ss_iseal_mix64(((uint64_t)p->magic << 32u) | p->domain, k0);
    m ^= ss_iseal_mix64(((uint64_t)p->from_epoch << 32u) | p->to_epoch, k1);
    m ^= ss_iseal_mix64((uint64_t)p->entry_count, k0 ^ k1);
    m ^= ss_iseal_mix64(p->digest_delta.lo, k0 ^ 0x517cc1b727220a95ULL);
    m ^= ss_iseal_mix64(p->digest_delta.hi, k1 ^ 0x2545f4914f6cdd1dULL);
    for (uint32_t i = 0u; i < p->entry_count && i < SS_ISEAL_MAX_PATCH; ++i) {
        const SsIncSealEntry20 *e = &p->entries[i];
        uint64_t e0 = ((uint64_t)e->delta_w[0] << 32u) | (uint64_t)e->index;
        uint64_t e1 = ((uint64_t)e->delta_w[2] << 32u) | (uint64_t)e->delta_w[1];
        m = ss_iseal_mix64(m ^ e0, k0 ^ (uint64_t)e->delta_w[3]);
        m = ss_iseal_mix64(m ^ e1, k1 ^ ((uint64_t)i * 0x9e3779b97f4a7c15ULL));
    }
    return (uint32_t)(m ^ (m >> 32u));
}

/* Full O(N) seal initialization over carrier slab (cold baseline / full audit) */
SS_ISEAL_HD bool ss_iseal_init_full(SsIncSealHeader64 *hdr, const SsIncCarrier16 *slab,
                                    uint32_t count, uint32_t domain, uint32_t epoch,
                                    uint64_t k0, uint64_t k1) {
    if (!hdr || !slab || count == 0u) return false;
    uint64_t sum_lo = 0ULL;
    uint64_t sum_hi = 0ULL;
    for (uint32_t i = 0u; i < count; ++i) {
        if (!ss_iseal_verify_carrier(&slab[i], i, domain, k0, k1)) return false;
        SsIncDigest128 d = ss_iseal_carrier_digest(&slab[i], i, domain, k0, k1);
        sum_lo += d.lo;
        sum_hi += d.hi;
    }
    hdr->magic = SS_ISEAL_MAGIC;
    hdr->domain = domain;
    hdr->epoch = epoch;
    hdr->carrier_count = count;
    hdr->key0 = k0;
    hdr->key1 = k1;
    hdr->digest.lo = sum_lo;
    hdr->digest.hi = sum_hi;
    hdr->flags = 0u;
    hdr->reserved = 0ULL;
    hdr->header_mac32 = ss_iseal_header_mac32(hdr);
    return true;
}

/* Full O(N) audit verifying every carrier MAC, exact additive digest, and header MAC */
SS_ISEAL_HD bool ss_iseal_verify_full(const SsIncSealHeader64 *hdr, const SsIncCarrier16 *slab) {
    if (!hdr || !slab || hdr->magic != SS_ISEAL_MAGIC || hdr->carrier_count == 0u) return false;
    if (ss_iseal_header_mac32(hdr) != hdr->header_mac32) return false;
    uint64_t sum_lo = 0ULL;
    uint64_t sum_hi = 0ULL;
    uint32_t bad = 0u;
    for (uint32_t i = 0u; i < hdr->carrier_count; ++i) {
        if (!ss_iseal_verify_carrier(&slab[i], i, hdr->domain, hdr->key0, hdr->key1)) bad |= 1u;
        SsIncDigest128 d = ss_iseal_carrier_digest(&slab[i], i, hdr->domain, hdr->key0, hdr->key1);
        sum_lo += d.lo;
        sum_hi += d.hi;
    }
    return (bad == 0u) && (sum_lo == hdr->digest.lo) && (sum_hi == hdr->digest.hi);
}

/*
 * O(changed) Incremental Commit (Zero Heap, Zero Full-Slab Scan!):
 * Updates `changed_count` carriers at `indices[0..changed_count-1]` to `new_vals[...]`,
 * emits the exact 20 B/entry involutory sparse patch into `patch_out` (if non-NULL),
 * and updates `hdr->digest` & `hdr->header_mac32` in O(changed_count) time!
 */
SS_ISEAL_HD bool ss_iseal_commit_sparse(SsIncSealHeader64 *hdr, SsIncCarrier16 *slab,
                                        const uint32_t *indices, const SsIncCarrier16 *new_vals,
                                        uint32_t changed_count, uint32_t to_epoch,
                                        SsIncSealPatchL1d *patch_out) {
    if (!hdr || !slab || !indices || !new_vals || changed_count == 0u ||
        changed_count > SS_ISEAL_MAX_PATCH || hdr->magic != SS_ISEAL_MAGIC) {
        return false;
    }
    if (ss_iseal_header_mac32(hdr) != hdr->header_mac32) return false;
    if (hdr->epoch == to_epoch) return false;

    /* Pre-validate indices (in-bounds, strictly sorted to forbid duplicate slot corruption) & new MACs */
    for (uint32_t k = 0u; k < changed_count; ++k) {
        uint32_t idx = indices[k];
        if (idx >= hdr->carrier_count) return false;
        if (k > 0u && idx <= indices[k - 1u]) return false;
        if (!ss_iseal_verify_carrier(&slab[idx], idx, hdr->domain, hdr->key0, hdr->key1)) return false;
        if (!ss_iseal_verify_carrier(&new_vals[k], idx, hdr->domain, hdr->key0, hdr->key1)) return false;
    }

    uint64_t delta_lo = 0ULL;
    uint64_t delta_hi = 0ULL;
    for (uint32_t k = 0u; k < changed_count; ++k) {
        uint32_t idx = indices[k];
        SsIncCarrier16 old_c = slab[idx];
        SsIncCarrier16 new_c = new_vals[k];
        SsIncDigest128 d_old = ss_iseal_carrier_digest(&old_c, idx, hdr->domain, hdr->key0, hdr->key1);
        SsIncDigest128 d_new = ss_iseal_carrier_digest(&new_c, idx, hdr->domain, hdr->key0, hdr->key1);
        delta_lo += (d_new.lo - d_old.lo);
        delta_hi += (d_new.hi - d_old.hi);
        if (patch_out) {
            patch_out->entries[k].index = idx;
            for (uint32_t j = 0u; j < 4u; ++j) {
                patch_out->entries[k].delta_w[j] = old_c.w[j] ^ new_c.w[j];
            }
        }
        slab[idx] = new_c;
    }

    uint32_t from_epoch = hdr->epoch;
    hdr->digest.lo += delta_lo;
    hdr->digest.hi += delta_hi;
    hdr->epoch = to_epoch;
    hdr->header_mac32 = ss_iseal_header_mac32(hdr);

    if (patch_out) {
        patch_out->magic = SS_ISEAL_MAGIC;
        patch_out->domain = hdr->domain;
        patch_out->from_epoch = from_epoch;
        patch_out->to_epoch = to_epoch;
        patch_out->entry_count = changed_count;
        patch_out->digest_delta.lo = delta_lo;
        patch_out->digest_delta.hi = delta_hi;
        patch_out->patch_mac32 = ss_iseal_patch_mac32(patch_out, hdr->key0, hdr->key1);
    }
    return true;
}

/*
 * O(changed) Zero-Alloc Involutory Patch Toggle (Kyle Schwenn 94ffad5):
 * Applies patch at `from_epoch` -> `to_epoch`, OR exactly undoes it at `to_epoch` -> `from_epoch`!
 * Fails closed on any 1-bit tamper in header, patch, or touched carrier.
 */
SS_ISEAL_HD bool ss_iseal_toggle_patch(SsIncSealHeader64 *hdr, SsIncCarrier16 *slab,
                                       const SsIncSealPatchL1d *p) {
    if (!hdr || !slab || !p || hdr->magic != SS_ISEAL_MAGIC || p->magic != SS_ISEAL_MAGIC) return false;
    if (p->domain != hdr->domain || p->entry_count == 0u || p->entry_count > SS_ISEAL_MAX_PATCH) return false;
    if (ss_iseal_header_mac32(hdr) != hdr->header_mac32) return false;
    if (ss_iseal_patch_mac32(p, hdr->key0, hdr->key1) != p->patch_mac32) return false;

    bool forward = (hdr->epoch == p->from_epoch);
    bool backward = (hdr->epoch == p->to_epoch);
    if (!forward && !backward) return false;

    /* Phase 1: verify every touched carrier before and after XOR toggle (fail-closed, zero partial mutation) */
    uint64_t calc_lo = 0ULL;
    uint64_t calc_hi = 0ULL;
    for (uint32_t k = 0u; k < p->entry_count; ++k) {
        uint32_t idx = p->entries[k].index;
        if (idx >= hdr->carrier_count) return false;
        if (k > 0u && idx <= p->entries[k - 1u].index) return false;
        SsIncCarrier16 cur = slab[idx];
        if (!ss_iseal_verify_carrier(&cur, idx, hdr->domain, hdr->key0, hdr->key1)) return false;
        SsIncCarrier16 nxt;
        for (uint32_t j = 0u; j < 4u; ++j) nxt.w[j] = cur.w[j] ^ p->entries[k].delta_w[j];
        if (!ss_iseal_verify_carrier(&nxt, idx, hdr->domain, hdr->key0, hdr->key1)) return false;
        SsIncDigest128 d_cur = ss_iseal_carrier_digest(&cur, idx, hdr->domain, hdr->key0, hdr->key1);
        SsIncDigest128 d_nxt = ss_iseal_carrier_digest(&nxt, idx, hdr->domain, hdr->key0, hdr->key1);
        calc_lo += (d_nxt.lo - d_cur.lo);
        calc_hi += (d_nxt.hi - d_cur.hi);
    }

    uint64_t want_lo = forward ? p->digest_delta.lo : (0ULL - p->digest_delta.lo);
    uint64_t want_hi = forward ? p->digest_delta.hi : (0ULL - p->digest_delta.hi);
    if (calc_lo != want_lo || calc_hi != want_hi) return false;

    /* Phase 2: commit involutory XOR updates */
    for (uint32_t k = 0u; k < p->entry_count; ++k) {
        uint32_t idx = p->entries[k].index;
        for (uint32_t j = 0u; j < 4u; ++j) {
            slab[idx].w[j] ^= p->entries[k].delta_w[j];
        }
    }
    hdr->digest.lo += calc_lo;
    hdr->digest.hi += calc_hi;
    hdr->epoch = forward ? p->to_epoch : p->from_epoch;
    hdr->header_mac32 = ss_iseal_header_mac32(hdr);
    return true;
}

#endif /* SOFTSPACE_INCREMENTAL_SEAL_H */
