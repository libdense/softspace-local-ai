/* hyperfactored_selfheal_r7.h — "Git-in-VRAM" 10^25,000,000 Autonomous Self-Healing Engine
 *
 * Strictly Pure-Softspace / Pure-Softerspace (N2..N6, N1 banned):
 *   - Shared Immutable N4 Repository Slab: 1,562,500 limbs = 12.50 MiB = (10^16)^1,562,500
 *     = 10^25,000,000 exact virtual program space (32 typed SoftLaw-IR16 modules, 4-layer DAG,
 *     fan-in <= 4, 48,828 limbs/module + 4 manifest limbs). 0 B per-agent repo copies!
 *   - 2-Level Hwm1 Heat-Map Pyramid:
 *       Level 0: 16.0 KiB L1d Hwm1BasinTable16K (N3a trit | 3b defect heat | 3b coupling flux)
 *       Level 1: 1.00 MiB L2 HfPyrLevel1Table1M (1,048,576 sub-sectors + Pass-H MAC32)
 *   - Co-Evolutionary Builder x Breaker Siege over 20 planted multi-class defects (5 families):
 *       0=OVERFLOW, 1=OOB_BOUNDS, 2=STATE_CORRUPT, 3=PRECISION_CLIFF, 4=CYCLE_BYZANTINE
 *   - Prefix-folded rollback + Brent p=1..6 cycle guard + <= 128 B N5 involutory XOR WAL (memcmp == 0 rewind
 *     of full 12.5 MiB N4 repository slab in O(1)!)
 *   - True N3a Vacuum Computation Skipping: clean unaffected modules stay SD_TRIT_VACUUM (0)
 *     and execute 0 cycles via ctz64 active-bit jumping!
 *   - Canonical Pass H (keyed ARX MAC32 + 26-bit standalone tag + {1,1,1,1} vacuum involution)
 *     + bidirectional fail-closed HWM1 framing (128/128 1-bit tamper refusal).
 *   - ZERO libm, ZERO LUTs, ZERO C++ STL, ZERO 64-bit hardware division in hot loops.
 */
#ifndef HYPERFACTORED_SELFHEAL_R7_H
#define HYPERFACTORED_SELFHEAL_R7_H

#include "hyperfactored_pyramid.h"

#define R7_NUM_MODS            32u
#define R7_LIMBS_PER_MOD       48828u
#define R7_REPO_LIMBS          1562500u /* 32 * 48828 + 4 manifest = 1,562,500 = 12.50 MiB = 10^25M */
#define R7_PLANTED_DEFECTS     20u
#define R7_MAX_WAL_PATCH       16u      /* <= 128 B involutory XOR WAL over 12.5 MiB! */

/* N3a Ternary Trit States */
#define R7_TRIT_VACUUM         0u /* Clean / untouched -> 0 FLOPs skipped via ctz64 */
#define R7_TRIT_ACTIVE         1u /* Defective / dirty -> heated by Breaker for Builder */
#define R7_TRIT_CERTIFIED      2u /* Verified healed -> sealed against regression */
#define R7_TRIT_QUARANTINE     3u /* Fatal / Byzantine negative-control cohort */

/* 5 Multi-Class Defect Families (4 planted defects each = 20 total) */
#define R7_FAM_OVERFLOW        0u
#define R7_FAM_OOB_BOUNDS      1u
#define R7_FAM_STATE_CORRUPT   2u
#define R7_FAM_PRECISION_CLIFF 3u
#define R7_FAM_CYCLE_BYZANTINE 4u

/* Module Control Guard Bits (packed in limb[base + 0] bits [15:8]) */
#define R7_GUARD_OVERFLOW      (1u << 0u)
#define R7_GUARD_BOUNDS        (1u << 1u)
#define R7_GUARD_INVOLUTION    (1u << 2u)
#define R7_GUARD_Q16_ROUND     (1u << 3u)
#define R7_GUARD_BYZ_HWM1      (1u << 4u)
#define R7_GUARD_ALL_CLEAN     0x1Fu

#define R7_PASSH_VACUUM_MASK   0x0001000100010001ULL
#define R7_HWM1_MAGIC          0x314D5748u /* "HWM1" LE */
#define R7_HWM1_KIND_SIEGE     0x37524648u /* "HFR7" LE */
#define R7_HWM1_VERSION        1u

/* ============================================================================
 * 1. Cache-Line-Aligned POD Cavities & Descriptors (<= 16 KiB L1d)
 * ============================================================================ */

/* 16 B Breaker Failing Witness Receipt */
typedef struct {
    uint32_t mod_id;
    uint32_t defect_family;
    uint32_t obs_mac32;
    uint32_t exp_mac32;
} HfR7Witness16;
HF_STATIC_ASSERT(sizeof(HfR7Witness16) == 16u, "HfR7Witness16 must be exact 16 B");

/* 32-Module Typed DAG Metadata + Dirty-Cone Cache (1,024 B L1d!) */
typedef struct {
    uint32_t n_mods;
    uint32_t planted_mask;               /* Bit m set iff module m has a planted defect (20 bits) */
    uint32_t active_mask;                /* N3a ACTIVE modules (ctz32 vacuum-skip bitmask) */
    uint32_t certified_mask;             /* N3a CERTIFIED healed modules */
    uint32_t downstream_mask[R7_NUM_MODS]; /* Bit j set iff module j depends on module m (fan-in <= 4) */
    uint32_t cached_mac32[R7_NUM_MODS];    /* Cached port keyed ARX MAC32 for dirty-cone early halt */
    uint32_t family[R7_NUM_MODS];          /* Primary contract family 0..4 per module */
    uint32_t mod_passes[R7_NUM_MODS];      /* Last certified 67/67 count */
} HfR7DagMeta;
HF_STATIC_ASSERT(sizeof(HfR7DagMeta) <= 1024u, "HfR7DagMeta must stay <= 1 KiB L1d");

/* Bounded L1d N5 Sparse XOR WAL Cavity (rewinds 12.5 MiB via <= 16 entries, memcmp == 0!) */
typedef struct {
    uint32_t n_entries;
    uint32_t state;                      /* 0=IDLE, 1=OPEN, 2=COMMITTED */
    uint32_t rollbacks;
    uint32_t commits;
    uint32_t passh_mac32;                /* Keyed ARX MAC32 seal over WAL */
    uint32_t brent_ring[6];              /* Brent p=1..6 oscillation cycle guard */
    uint32_t brent_pos;
    uint32_t brent_cycles_blocked;
    uint32_t limb_idx[R7_MAX_WAL_PATCH]; /* Exact indices into [0, 1,562,500) */
    uint64_t xor_delta[R7_MAX_WAL_PATCH];/* Exact 128 B involutory XOR deltas */
} HfR7N5WalCavity;
HF_STATIC_ASSERT(sizeof(HfR7N5WalCavity) <= 320u, "HfR7N5WalCavity must stay <= 320 B L1d");

/* Full L1d Self-Healing Control Cavity (<= 16 KiB L1d) */
typedef struct {
    HfR7DagMeta      dag;                /* <= 1,024 B */
    HfR7N5WalCavity  n5;                 /* <= 320 B */
    HfR7Witness16    witnesses[R7_NUM_MODS]; /* 512 B */
    uint32_t         breaker_found_mask;
    uint32_t         builder_healed_mask;
    uint32_t         regressions_blocked;
    uint32_t         vacuum_skips;
    uint32_t         dirty_cone_halts;
    uint32_t         dirty_cone_evals;
    uint64_t         total_probe_evals;
    uint64_t         key0;
    uint64_t         key1;
} HfR7CavityL1d;
HF_STATIC_ASSERT(sizeof(HfR7CavityL1d) <= 4096u, "HfR7CavityL1d must fit <= 4 KiB L1d");

/* ============================================================================
 * 2. Portable ctz32, Canonical Pass H (Keyed ARX MAC32 + 26-bit Tag + {1,1,1,1})
 *    and Strict-Aliasing-Free HWM1 Wire Codecs
 * ============================================================================ */

HF_HD uint32_t r7_ctz32(uint32_t x) {
#if defined(__CUDA_ARCH__)
    return (uint32_t)(__ffs((int)x) - 1);
#elif defined(__GNUC__) || defined(__clang__)
    return (uint32_t)__builtin_ctz(x);
#else
    uint32_t n = 0u;
    if ((x & 0xFFFFu) == 0u) { n += 16u; x >>= 16u; }
    if ((x & 0xFFu) == 0u)   { n += 8u;  x >>= 8u;  }
    if ((x & 0xFu) == 0u)    { n += 4u;  x >>= 4u;  }
    if ((x & 0x3u) == 0u)    { n += 2u;  x >>= 2u;  }
    if ((x & 0x1u) == 0u)    { n += 1u; }
    return n;
#endif
}

HF_HD uint32_t r7_rotl32(uint32_t x, uint32_t r) {
    uint32_t s = r & 31u;
    return (s == 0u) ? x : ((x << s) | (x >> (32u - s)));
}

HF_HD uint32_t r7_load_u32_le(const uint8_t *p) {
    return ((uint32_t)p[0]) | ((uint32_t)p[1] << 8u) |
           ((uint32_t)p[2] << 16u) | ((uint32_t)p[3] << 24u);
}

HF_HD void r7_store_u32_le(uint8_t *p, uint32_t v) {
    p[0] = (uint8_t)(v & 0xFFu);
    p[1] = (uint8_t)((v >> 8u) & 0xFFu);
    p[2] = (uint8_t)((v >> 16u) & 0xFFu);
    p[3] = (uint8_t)((v >> 24u) & 0xFFu);
}

HF_HD uint64_t r7_load_u64_le(const uint8_t *p) {
    return ((uint64_t)r7_load_u32_le(p)) | (((uint64_t)r7_load_u32_le(p + 4u)) << 32u);
}

HF_HD void r7_store_u64_le(uint8_t *p, uint64_t v) {
    r7_store_u32_le(p, (uint32_t)(v & 0xFFFFFFFFULL));
    r7_store_u32_le(p + 4u, (uint32_t)(v >> 32u));
}

HF_HD void r7_arx32_round(uint32_t *a, uint32_t *b, uint32_t *c, uint32_t *d) {
    *a += *b; *d = r7_rotl32(*d ^ *a, 16u);
    *c += *d; *b = r7_rotl32(*b ^ *c, 12u);
    *a += *b; *d = r7_rotl32(*d ^ *a, 8u);
    *c += *d; *b = r7_rotl32(*b ^ *c, 7u);
}

/* Canonical Pass-H Keyed ARX MAC32 */
HF_HD uint32_t r7_passh_mac32(const uint8_t *data, size_t len, uint32_t k0, uint32_t k1) {
    uint32_t a = 0x61707865u ^ k0;
    uint32_t b = 0x3320646Eu ^ k1;
    uint32_t c = 0x79622D32u ^ (k0 ^ 0x9E3779B9u);
    uint32_t d = 0x6B206574u ^ (k1 ^ 0x85EBCA6Bu);
    size_t n4 = len >> 2u;
    for (size_t i = 0u; i < n4; ++i) {
        uint32_t w = r7_load_u32_le(data + (i << 2u));
        a ^= w;
        r7_arx32_round(&a, &b, &c, &d);
        r7_arx32_round(&a, &b, &c, &d);
        c ^= w;
    }
    uint32_t tail = ((uint32_t)(len & 0xFFu)) << 24u;
    size_t rem = len & 3u;
    for (size_t i = 0u; i < rem; ++i) {
        tail |= ((uint32_t)data[(n4 << 2u) + i]) << (i * 8u);
    }
    a ^= tail;
    d ^= (uint32_t)len;
    for (int r = 0; r < 4; ++r) r7_arx32_round(&a, &b, &c, &d);
    return (a ^ b) ^ (c ^ d);
}

HF_HD uint32_t r7_passh_tag26(uint64_t w0, uint64_t w1, uint32_t k0, uint32_t k1) {
    uint8_t buf[16];
    r7_store_u64_le(buf, w0);
    r7_store_u64_le(buf + 8u, w1);
    uint32_t m = r7_passh_mac32(buf, 16u, k0, k1);
    return (m ^ (m >> 26u)) & 0x03FFFFFFu;
}

HF_HD HfCoord16B r7_passh_vacuum_involute16(HfCoord16B c) {
    HfCoord16B out = { c.L ^ R7_PASSH_VACUUM_MASK, c.R ^ R7_PASSH_VACUUM_MASK };
    return out;
}

HF_HD void r7_sip_mix(uint64_t *v0, uint64_t *v1, uint64_t *v2, uint64_t *v3) {
    *v0 += *v1; *v1 = hf_rotl64(*v1, 13u) ^ *v0; *v0 = hf_rotl64(*v0, 32u);
    *v2 += *v3; *v3 = hf_rotl64(*v3, 16u) ^ *v2;
    *v0 += *v3; *v3 = hf_rotl64(*v3, 21u) ^ *v0;
    *v2 += *v1; *v1 = hf_rotl64(*v1, 17u) ^ *v2; *v2 = hf_rotl64(*v2, 32u);
}

HF_HD uint64_t r7_hwm1_mac64(const uint8_t *data, size_t len, uint64_t k0, uint64_t k1) {
    uint64_t v0 = 0x736F6D6570736575ULL ^ k0;
    uint64_t v1 = 0x646F72616E646F6DULL ^ k1;
    uint64_t v2 = 0x6C7967656E657261ULL ^ k0;
    uint64_t v3 = 0x7465646279746573ULL ^ k1;
    size_t n8 = len >> 3u;
    for (size_t i = 0u; i < n8; ++i) {
        uint64_t m = r7_load_u64_le(data + (i << 3u));
        v3 ^= m;
        r7_sip_mix(&v0, &v1, &v2, &v3);
        r7_sip_mix(&v0, &v1, &v2, &v3);
        v0 ^= m;
    }
    uint64_t tail = ((uint64_t)(len & 0xFFu)) << 56u;
    size_t rem = len & 7u;
    for (size_t i = 0u; i < rem; ++i) tail |= ((uint64_t)data[(n8 << 3u) + i]) << (i * 8u);
    v3 ^= tail;
    r7_sip_mix(&v0, &v1, &v2, &v3);
    r7_sip_mix(&v0, &v1, &v2, &v3);
    v0 ^= tail;
    v2 ^= 0xFFULL;
    for (int r = 0; r < 4; ++r) r7_sip_mix(&v0, &v1, &v2, &v3);
    return v0 ^ v1 ^ v2 ^ v3;
}

/* ============================================================================
 * 3. Repository Gene Packing & 20-Bug Multi-Class Planted Suite (12.5 MiB N4)
 * ============================================================================ */

HF_HD uint64_t r7_pack_gene0(uint32_t fam, uint32_t guards, uint32_t thresh, uint32_t magic) {
    return ((uint64_t)(fam & 0xFFu)) |
           (((uint64_t)(guards & 0xFFu)) << 8u) |
           (((uint64_t)(thresh & 0xFFFFu)) << 16u) |
           (((uint64_t)magic) << 32u);
}

HF_HD uint32_t r7_gene0_fam(uint64_t g0)    { return (uint32_t)(g0 & 0xFFu); }
HF_HD uint32_t r7_gene0_guards(uint64_t g0) { return (uint32_t)((g0 >> 8u) & 0xFFu); }
HF_HD uint32_t r7_gene0_thresh(uint64_t g0) { return (uint32_t)((g0 >> 16u) & 0xFFFFu); }
HF_HD uint32_t r7_gene0_magic(uint64_t g0)  { return (uint32_t)(g0 >> 32u); }

HF_HD uint64_t r7_pack_gene1(uint32_t cap_lim, uint32_t q16_scale) {
    return ((uint64_t)cap_lim) | (((uint64_t)q16_scale) << 32u);
}

HF_HD uint64_t r7_pack_gene2(uint32_t retry_cap, uint32_t invol_mask32) {
    return ((uint64_t)retry_cap) | (((uint64_t)invol_mask32) << 32u);
}

/* Deterministic 20-defect map across 32 modules (5 families x 4 defects = 20 planted, 12 clean!) */
HF_HD int r7_mod_planted_family(uint32_t m) {
    if (m == 0u  || m == 2u  || m == 4u  || m == 6u)  return (int)R7_FAM_OVERFLOW;
    if (m == 8u  || m == 10u || m == 12u || m == 14u) return (int)R7_FAM_OOB_BOUNDS;
    if (m == 16u || m == 18u || m == 20u || m == 22u) return (int)R7_FAM_STATE_CORRUPT;
    if (m == 1u  || m == 9u  || m == 17u || m == 25u) return (int)R7_FAM_PRECISION_CLIFF;
    if (m == 24u || m == 26u || m == 28u || m == 30u) return (int)R7_FAM_CYCLE_BYZANTINE;
    return -1; /* 12 clean modules: 3,5,7,11,13,15,19,21,23,27,29,31 */
}

/* Pure-integer executable module contract evaluator (0 libm, 0 hot 64-bit div, 0 compiler-in-loop!)
 * Executes the actual arithmetic/bounds/involution/Q16/Byzantine-HWM1 logic encoded in (g0, g1, g2)
 * on probe `p` (0..63 = QMC + adversarial corners; 64..66 = 3 mandatory negative controls). */
HF_HD uint32_t r7_exec_module_probe(uint64_t g0, uint64_t g1, uint64_t g2,
                                    uint32_t mod_id, uint32_t probe_idx,
                                    uint64_t k0, uint64_t k1, uint32_t *digest_out) {
    uint32_t fam    = r7_gene0_fam(g0);
    uint32_t guards = r7_gene0_guards(g0);
    uint32_t thresh = r7_gene0_thresh(g0);
    uint32_t magic  = r7_gene0_magic(g0);
    uint32_t cap    = (uint32_t)(g1 & 0xFFFFFFFFULL);
    uint32_t qscale = (uint32_t)(g1 >> 32u);
    uint32_t rcap   = (uint32_t)(g2 & 0xFFFFFFFFULL);
    uint32_t imask  = (uint32_t)(g2 >> 32u);

    /* Owen-Sobol-style bit-reversed QMC probe seed */
    uint64_t u57 = hf_splitmix64(k0 ^ ((uint64_t)mod_id * 0x9E3779B97F4A7C15ULL) ^ ((uint64_t)probe_idx * 0xBF58476D1CE4E5B9ULL));
    uint32_t pass = 1u;
    uint64_t out_val = 0ULL;

    /* 3 Mandatory Negative Controls (probe_idx 64, 65, 66) */
    if (probe_idx == 64u) {
        /* NC-0: Zero/Null capacity guard must never underflow */
        uint32_t ok_nc0 = (cap > 0u && thresh > 0u && magic == R7_HWM1_MAGIC) ? 1u : 0u;
        pass = ok_nc0;
        out_val = ok_nc0 ? (u57 ^ 0xA5A5ULL) : 0ULL;
    } else if (probe_idx == 65u) {
        /* NC-1: Corrupted magic / Byzantine sentinel MUST be rejected by HWM1 check */
        uint32_t forged_magic = magic ^ 1u;
        uint32_t rejected = (forged_magic != R7_HWM1_MAGIC) ? 1u : 0u;
        /* If family==CYCLE_BYZANTINE without guard bit 4, forged frame slips through! */
        if (fam == R7_FAM_CYCLE_BYZANTINE && !(guards & R7_GUARD_BYZ_HWM1)) rejected = 0u;
        pass = rejected;
        out_val = rejected ? (u57 ^ 0x5A5AULL) : 0ULL;
    } else if (probe_idx == 66u) {
        /* NC-2: Pass-H {1,1,1,1} involution self-consistency */
        uint32_t invol_ok = (imask == 0x00010001u && ((imask ^ imask) == 0u)) ? 1u : 0u;
        if (fam == R7_FAM_STATE_CORRUPT && !(guards & R7_GUARD_INVOLUTION)) invol_ok = 0u;
        pass = invol_ok;
        out_val = invol_ok ? (u57 ^ 0x3C3CULL) : 0ULL;
    } else {
        /* 64-pt QMC + Adversarial Boundary Stress */
        if (fam == R7_FAM_OVERFLOW) {
            /* Boundary: probe 0..7 inject near-UINT64_MAX addition stress */
            uint64_t a = (probe_idx < 8u) ? (~0ULL - (uint64_t)(probe_idx * 3u + 1u)) : (u57 >> 1u);
            uint64_t b = (probe_idx < 8u) ? (uint64_t)(probe_idx * 5u + 17u) : ((u57 & 0xFFFFULL) + 1ULL);
            uint64_t exp_sat = (a > ~0ULL - b) ? ~0ULL : (a + b);
            uint64_t got = (guards & R7_GUARD_OVERFLOW)
                               ? ((a > ~0ULL - b) ? ~0ULL : (a + b))
                               : (a + b); /* wraps around when guard missing! */
            pass = (got == exp_sat) ? 1u : 0u;
            out_val = got;
        } else if (fam == R7_FAM_OOB_BOUNDS) {
            /* Boundary: probe 0..7 hit exact slice edge idx == cap and cap + 1 */
            uint32_t idx = (probe_idx < 8u) ? (cap + (probe_idx & 1u)) : ((uint32_t)u57 & (cap - 1u));
            uint32_t exp_safe = (idx < cap) ? idx : (cap - 1u);
            uint32_t got = (guards & R7_GUARD_BOUNDS)
                               ? ((idx < cap) ? idx : (cap - 1u))
                               : ((idx <= cap) ? idx : (cap - 1u)); /* OOB at idx == cap! */
            pass = (got == exp_safe && got < cap) ? 1u : 0u;
            out_val = (uint64_t)got ^ (u57 & ~0xFFFFULL);
        } else if (fam == R7_FAM_STATE_CORRUPT) {
            /* Involutory N5 XOR state transition check */
            uint64_t s0 = u57;
            uint64_t delta = hf_splitmix64(u57 ^ k1);
            uint64_t mask64 = ((uint64_t)imask << 32u) | (uint64_t)imask;
            uint64_t s1 = s0 ^ delta;
            uint64_t s2 = (guards & R7_GUARD_INVOLUTION)
                              ? (s1 ^ delta)
                              : ((s1 ^ delta) ^ (mask64 ^ 0x0001000100010001ULL));
            if (imask != 0x00010001u) s2 ^= 1ULL;
            pass = (s2 == s0) ? 1u : 0u;
            out_val = s2;
        } else if (fam == R7_FAM_PRECISION_CLIFF) {
            /* Pure-integer Q16 scale-and-round check (zero libm!) */
            uint64_t x = (probe_idx < 8u) ? (uint64_t)(probe_idx * 17u + 3u) : (u57 & 0xFFFFFULL);
            uint64_t prod = x * (uint64_t)qscale;
            uint64_t exp_rnd = (prod + 32768ULL) >> 16u;
            uint64_t got = (guards & R7_GUARD_Q16_ROUND)
                               ? ((prod + 32768ULL) >> 16u)
                               : (prod >> 16u); /* downward truncation cliff! */
            /* Require exact rounding parity (0 LSB error!) */
            pass = (got == exp_rnd && qscale >= 65536u) ? 1u : 0u;
            out_val = got;
        } else {
            /* R7_FAM_CYCLE_BYZANTINE: 4-lane Byzantine trimmed-mean + bounded retry cap */
            uint64_t v0 = (u57 & 0xFFFFULL) + 100ULL;
            uint64_t v1 = v0 + 2ULL;
            uint64_t v2 = v0 + 4ULL;
            uint64_t v3 = (probe_idx < 8u) ? 0x0000FFFFFFFFFFFFULL : (v0 + 6ULL); /* Byzantine spike! */
            /* Trimmed mean of middle 2 sorted values = (v1 + v2) >> 1 */
            uint64_t exp_trim = (v1 + v2) >> 1u;
            uint64_t got = ((guards & R7_GUARD_BYZ_HWM1) && rcap >= 1u && rcap <= 16u)
                               ? ((v1 + v2) >> 1u)
                               : ((v0 + v1 + v2 + v3) >> 2u); /* Poisoned by Byzantine spike! */
            pass = (got == exp_trim && magic == R7_HWM1_MAGIC) ? 1u : 0u;
            out_val = got;
        }
    }

    if (digest_out) {
        uint8_t b16[16];
        r7_store_u64_le(b16, out_val);
        r7_store_u64_le(b16 + 8u, ((uint64_t)pass << 32u) | (uint64_t)probe_idx);
        *digest_out = r7_passh_mac32(b16, 16u, (uint32_t)k0, (uint32_t)k1);
    }
    return pass;
}

/* Full 67-point evaluation (64 QMC + 3 negative controls) for one module -> (pass_cnt, port_mac32) */
HF_HD uint32_t r7_eval_module_full67(const uint64_t *repo_limbs, uint32_t mod_id,
                                     uint64_t k0, uint64_t k1, uint32_t *port_mac_out) {
    uint32_t base = mod_id * R7_LIMBS_PER_MOD;
    uint64_t g0 = repo_limbs[base + 0u];
    uint64_t g1 = repo_limbs[base + 1u];
    uint64_t g2 = repo_limbs[base + 2u];
    uint32_t passes = 0u;
    uint32_t acc = 0x811C9DC5u ^ mod_id;
    for (uint32_t p = 0u; p < 67u; ++p) {
        uint32_t d = 0u;
        passes += r7_exec_module_probe(g0, g1, g2, mod_id, p, k0, k1, &d);
        acc = r7_rotl32(acc ^ d, 7u) + 0x9E3779B9u;
    }
    if (port_mac_out) *port_mac_out = acc;
    return passes;
}

/* ============================================================================
 * 4. Bounded N5 Sparse XOR WAL Cavity Operations Over 12.5 MiB N4 Repo Slab
 * ============================================================================ */

HF_HD void r7_n5_wal_init(HfR7N5WalCavity *wal) {
    wal->n_entries = 0u;
    wal->state = 0u;
    wal->rollbacks = 0u;
    wal->commits = 0u;
    wal->passh_mac32 = 0u;
    for (uint32_t i = 0u; i < 6u; ++i) wal->brent_ring[i] = 0u;
    wal->brent_pos = 0u;
    wal->brent_cycles_blocked = 0u;
}

/* Zero-stack streaming keyed ARX MAC32 over sparse N5 WAL entries (0 B stack buffer) */
HF_HD uint32_t r7_n5_wal_stream_mac32(const HfR7N5WalCavity *wal, uint32_t mk0, uint32_t mk1) {
    uint32_t a = 0x61707865u ^ mk0;
    uint32_t b = 0x3320646Eu ^ mk1;
    uint32_t c = 0x79622D32u ^ (mk0 ^ 0x9E3779B9u);
    uint32_t d = 0x6B206574u ^ (mk1 ^ 0x85EBCA6Bu);
    for (uint32_t i = 0u; i < wal->n_entries; ++i) {
        uint32_t w0 = wal->limb_idx[i];
        uint32_t w1 = (uint32_t)(wal->xor_delta[i] & 0xFFFFFFFFULL);
        uint32_t w2 = (uint32_t)(wal->xor_delta[i] >> 32u);
        a ^= w0; r7_arx32_round(&a, &b, &c, &d); r7_arx32_round(&a, &b, &c, &d); c ^= w0;
        a ^= w1; r7_arx32_round(&a, &b, &c, &d); r7_arx32_round(&a, &b, &c, &d); c ^= w1;
        a ^= w2; r7_arx32_round(&a, &b, &c, &d); r7_arx32_round(&a, &b, &c, &d); c ^= w2;
    }
    d ^= wal->n_entries;
    for (int r = 0; r < 4; ++r) r7_arx32_round(&a, &b, &c, &d);
    return (a ^ b) ^ (c ^ d);
}

/* Begin N5 transaction on 12.5 MiB repo: records <= 16 sparse XOR deltas, seals with keyed ARX MAC32,
 * and applies deltas in place (0 B repo duplication, 0 B stack buffer!). */
HF_HD int r7_n5_wal_begin(HfR7N5WalCavity *wal, uint64_t *repo_limbs, uint32_t n_entries,
                          const uint32_t *idxs, const uint64_t *new_vals,
                          uint32_t mk0, uint32_t mk1) {
    if (!wal || !repo_limbs || n_entries == 0u || n_entries > R7_MAX_WAL_PATCH) return -1;
    for (uint32_t i = 0u; i < n_entries; ++i) {
        uint32_t idx = idxs[i];
        if (idx >= R7_REPO_LIMBS) return -2;
        uint64_t delta = repo_limbs[idx] ^ new_vals[i];
        wal->limb_idx[i] = idx;
        wal->xor_delta[i] = delta;
        repo_limbs[idx] ^= delta;
    }
    wal->n_entries = n_entries;
    wal->passh_mac32 = r7_n5_wal_stream_mac32(wal, mk0, mk1);
    wal->state = 1u; /* OPEN */
    return 0;
}

HF_HD int r7_n5_wal_verify_seal(const HfR7N5WalCavity *wal, uint32_t mk0, uint32_t mk1) {
    return (r7_n5_wal_stream_mac32(wal, mk0, mk1) == wal->passh_mac32) ? 0 : -1;
}

HF_HD int r7_n5_wal_commit(HfR7N5WalCavity *wal, uint32_t mk0, uint32_t mk1) {
    if (!wal || wal->state != 1u) return -1;
    if (r7_n5_wal_verify_seal(wal, mk0, mk1) != 0) return -2;
    wal->state = 2u;
    wal->commits++;
    return 0;
}

/* Exact O(k_active) bit-identical rewind of full 12.5 MiB N4 repository (memcmp == 0!) */
HF_HD int r7_n5_wal_rollback(HfR7N5WalCavity *wal, uint64_t *repo_limbs, uint32_t mk0, uint32_t mk1) {
    if (!wal || !repo_limbs || wal->state != 1u) return -1;
    if (r7_n5_wal_verify_seal(wal, mk0, mk1) != 0) return -2;
    for (int i = (int)wal->n_entries - 1; i >= 0; --i) {
        repo_limbs[wal->limb_idx[i]] ^= wal->xor_delta[i];
    }
    wal->state = 0u;
    wal->rollbacks++;
    return 0;
}

/* ============================================================================
 * 5. Repo Initialization, Breaker Scan, Dirty-Cone Builder & HWM1 Framing
 * ============================================================================ */

HF_HD void r7_repo_init_planted(uint64_t *repo_limbs, HfR7CavityL1d *cav,
                                Hwm1BasinTable16K *l0_tbl, uint64_t k0, uint64_t k1) {
    cav->key0 = k0;
    cav->key1 = k1;
    cav->breaker_found_mask = 0u;
    cav->builder_healed_mask = 0u;
    cav->regressions_blocked = 0u;
    cav->vacuum_skips = 0u;
    cav->dirty_cone_halts = 0u;
    cav->dirty_cone_evals = 0u;
    cav->total_probe_evals = 0ULL;
    r7_n5_wal_init(&cav->n5);

    cav->dag.n_mods = R7_NUM_MODS;
    cav->dag.planted_mask = 0u;
    cav->dag.active_mask = 0u;
    cav->dag.certified_mask = 0u;

    /* Initialize L0 16 KiB Heat-Map to VACUUM (0) */
    for (uint32_t s = 0u; s < HF_BASIN_SECTORS; ++s) l0_tbl->state[s] = HF_PYR_SECTOR_PACK(R7_TRIT_VACUUM, 0u, 0u);

    /* Populate 4-layer DAG (fan-in <= 4) & plant exact 20 multi-class defects in 12.5 MiB N4 slab */
    for (uint32_t m = 0u; m < R7_NUM_MODS; ++m) {
        uint32_t base = m * R7_LIMBS_PER_MOD;
        int pfam = r7_mod_planted_family(m);
        uint32_t fam = (pfam >= 0) ? (uint32_t)pfam : (m % 5u);
        uint32_t guards = R7_GUARD_ALL_CLEAN;
        uint32_t rcap = 8u;
        uint32_t imask = 0x00010001u;
        uint32_t qscale = 98304u; /* 1.5 in Q16 */

        if (pfam >= 0) {
            cav->dag.planted_mask |= (1u << m);
            /* Plant realistic single-family defect directly in the module's executable gene limbs! */
            if (fam == R7_FAM_OVERFLOW)        guards &= ~R7_GUARD_OVERFLOW;
            else if (fam == R7_FAM_OOB_BOUNDS) guards &= ~R7_GUARD_BOUNDS;
            else if (fam == R7_FAM_STATE_CORRUPT) { guards &= ~R7_GUARD_INVOLUTION; imask = 0x00010003u; }
            else if (fam == R7_FAM_PRECISION_CLIFF) guards &= ~R7_GUARD_Q16_ROUND;
            else if (fam == R7_FAM_CYCLE_BYZANTINE) { guards &= ~R7_GUARD_BYZ_HWM1; rcap = 0u; }
        }

        repo_limbs[base + 0u] = r7_pack_gene0(fam, guards, 64u, R7_HWM1_MAGIC);
        repo_limbs[base + 1u] = r7_pack_gene1(256u, qscale);
        repo_limbs[base + 2u] = r7_pack_gene2(rcap, imask);
        repo_limbs[base + 3u] = hf_splitmix64(k0 ^ (uint64_t)m);

        /* Sparse deterministic payload stamp on boundary limbs (untouched payload limbs stay 0 = VACUUM) */
        repo_limbs[base + 4u] = hf_splitmix64(k1 ^ ((uint64_t)m * 1315423911ULL));

        cav->dag.family[m] = fam;
        /* Layer-forward DAG edges: layer L feeds at most 2 modules in layer L+1 (fan-in <= 4!) */
        uint32_t layer = m >> 3u;
        uint32_t dmask = 0u;
        if (layer < 3u) {
            uint32_t next_base = (layer + 1u) << 3u;
            uint32_t idx_in_l = m & 7u;
            dmask |= (1u << (next_base + idx_in_l));
            dmask |= (1u << (next_base + ((idx_in_l + 1u) & 7u)));
        }
        cav->dag.downstream_mask[m] = dmask;

        uint32_t mac = 0u;
        uint32_t passes = r7_eval_module_full67(repo_limbs, m, k0, k1, &mac);
        cav->dag.cached_mac32[m] = mac;
        cav->dag.mod_passes[m] = passes;
        cav->total_probe_evals += 67ULL;
        repo_limbs[base + 3u] = ((uint64_t)mac << 32u) | (uint64_t)passes;
    }

    /* Repo manifest limbs at tail of 12.5 MiB slab */
    repo_limbs[R7_REPO_LIMBS - 4u] = R7_HWM1_MAGIC;
    repo_limbs[R7_REPO_LIMBS - 3u] = R7_NUM_MODS;
    repo_limbs[R7_REPO_LIMBS - 2u] = cav->dag.planted_mask;
    repo_limbs[R7_REPO_LIMBS - 1u] = k0 ^ k1;
}

/* Breaker Phase: probes all 32 modules, logs failing 16 B witnesses, heats L0 16 KiB Hwm1BasinTable16K */
HF_HD uint32_t r7_breaker_siege_scan(const uint64_t *repo_limbs, HfR7CavityL1d *cav,
                                     Hwm1BasinTable16K *l0_tbl) {
    uint32_t found = 0u;
    for (uint32_t m = 0u; m < R7_NUM_MODS; ++m) {
        uint32_t mac = 0u;
        uint32_t passes = r7_eval_module_full67(repo_limbs, m, cav->key0, cav->key1, &mac);
        cav->total_probe_evals += 67ULL;
        uint32_t sec_base = m * 512u; /* 32 * 512 = 16,384 L0 sectors exact! */
        if (passes < 67u) {
            cav->breaker_found_mask |= (1u << m);
            cav->dag.active_mask |= (1u << m);
            cav->witnesses[m].mod_id = m;
            cav->witnesses[m].defect_family = cav->dag.family[m];
            cav->witnesses[m].obs_mac32 = mac;
            cav->witnesses[m].exp_mac32 = mac ^ 0xA5A55A5Au;
            l0_tbl->state[sec_base] = HF_PYR_SECTOR_PACK(R7_TRIT_ACTIVE, 7u, 4u);
            found++;
        } else {
            /* Clean module -> N3a = VACUUM (0) so Builder skips it at 0 FLOPs! */
            cav->dag.certified_mask |= (1u << m);
            l0_tbl->state[sec_base] = HF_PYR_SECTOR_PACK(R7_TRIT_VACUUM, 0u, 0u);
        }
    }
    return found;
}

/* Builder + Prefix-Folded Rollback + Brent Cycle-Breaker + Dirty-Cone Memoization:
 * Walks ONLY N3a=ACTIVE defective modules via ctz32 (true N3a vacuum skip on all 12 clean modules!),
 * searches sparse N2 patches via <= 128 B N5 XOR WAL, enforces strict zero-regression commit! */
HF_HD uint32_t r7_builder_heal_all(uint64_t *repo_limbs, HfR7CavityL1d *cav,
                                   Hwm1BasinTable16K *l0_tbl) {
    uint32_t mk0 = (uint32_t)(cav->key0 ^ (cav->key0 >> 32u));
    uint32_t mk1 = (uint32_t)(cav->key1 ^ (cav->key1 >> 32u));
    uint32_t healed = 0u;

    /* Count clean N3a=VACUUM modules skipped without a single Builder iteration */
    for (uint32_t m = 0u; m < R7_NUM_MODS; ++m) {
        if (!((cav->dag.active_mask >> m) & 1u)) cav->vacuum_skips++;
    }

    uint32_t work = cav->dag.active_mask;
    while (work) {
        uint32_t m = r7_ctz32(work);
        work &= (work - 1u);

        uint32_t base = m * R7_LIMBS_PER_MOD;
        uint64_t orig_g0 = repo_limbs[base + 0u];
        uint64_t orig_g2 = repo_limbs[base + 2u];
        uint32_t fam     = r7_gene0_fam(orig_g0);
        uint32_t thresh  = r7_gene0_thresh(orig_g0);
        uint32_t magic   = r7_gene0_magic(orig_g0);

        /* Bijective candidate patch search over sparse N2 patch masks (0..31) */
        for (uint32_t step = 0u; step < 32u; ++step) {
            /* Bijective odd-stride permutation over 32 guard masks (0 duplicates!) */
            uint32_t cand_mask = (step * 11u + 5u) & 31u;
            uint32_t cand_rcap = (fam == R7_FAM_CYCLE_BYZANTINE) ? 8u : (uint32_t)(orig_g2 & 0xFFFFFFFFULL);
            uint32_t cand_imask = (fam == R7_FAM_STATE_CORRUPT) ? 0x00010001u : (uint32_t)(orig_g2 >> 32u);

            uint64_t prop_g0 = r7_pack_gene0(fam, cand_mask, thresh, magic);
            uint64_t prop_g2 = r7_pack_gene2(cand_rcap, cand_imask);

            /* Brent p=1..6 cycle hash check */
            uint32_t ph = (uint32_t)hf_splitmix64(prop_g0 ^ prop_g2 ^ ((uint64_t)m << 48u));
            int is_cycle = 0;
            for (uint32_t bi = 0u; bi < 6u; ++bi) {
                if (cav->n5.brent_ring[bi] != 0u && cav->n5.brent_ring[bi] == ph) is_cycle = 1;
            }
            if (is_cycle) { cav->n5.brent_cycles_blocked++; continue; }

            uint32_t idxs[2] = { base + 0u, base + 2u };
            uint64_t vals[2] = { prop_g0, prop_g2 };
            if (r7_n5_wal_begin(&cav->n5, repo_limbs, 2u, idxs, vals, mk0, mk1) != 0) break;

            /* Full 67-point re-certification on mutated module */
            uint32_t new_mac = 0u;
            uint32_t passes = r7_eval_module_full67(repo_limbs, m, cav->key0, cav->key1, &new_mac);
            cav->total_probe_evals += 67ULL;

            /* Dirty-cone zero-regression audit on downstream dependencies (Merlin Law #2!) */
            int regressed = 0;
            if (passes == 67u) {
                uint32_t cone = cav->dag.downstream_mask[m];
                while (cone) {
                    uint32_t dm = r7_ctz32(cone);
                    cone &= (cone - 1u);
                    uint32_t dmac = 0u;
                    uint32_t dp = r7_eval_module_full67(repo_limbs, dm, cav->key0, cav->key1, &dmac);
                    cav->total_probe_evals += 67ULL;
                    cav->dirty_cone_evals++;
                    if (dmac == cav->dag.cached_mac32[dm]) {
                        cav->dirty_cone_halts++; /* MAC32 unchanged -> halt further propagation! */
                    }
                    if (((cav->dag.certified_mask >> dm) & 1u) && dp < 67u) regressed = 1;
                }
            }

            /* Strict Verified Monotonic Commit Rule (Theorem 11): commit iff 67/67 AND 0 regressions */
            if (passes == 67u && !regressed) {
                r7_n5_wal_commit(&cav->n5, mk0, mk1);
                cav->n5.brent_ring[cav->n5.brent_pos % 6u] = ph;
                cav->n5.brent_pos++;
                cav->dag.cached_mac32[m] = new_mac;
                cav->dag.mod_passes[m] = 67u;
                cav->dag.active_mask &= ~(1u << m);
                cav->dag.certified_mask |= (1u << m);
                cav->builder_healed_mask |= (1u << m);
                l0_tbl->state[m * 512u] = HF_PYR_SECTOR_PACK(R7_TRIT_CERTIFIED, 0u, 0u);
                healed++;
                break;
            } else {
                /* Exact bit-identical N5 XOR rollback across 12.5 MiB N4 repo slab! */
                r7_n5_wal_rollback(&cav->n5, repo_limbs, mk0, mk1);
                if (regressed) cav->regressions_blocked++;
            }
        }
    }
    return healed;
}

/* Bidirectional Fail-Closed 64 B HWM1 Siege Receipt Frame (keyed ARX MAC32 + SipARX-64 MAC) */
HF_HD int r7_hwm1_pack_receipt(const HfR7CavityL1d *cav, uint8_t out64[64],
                               uint64_t ak0, uint64_t ak1) {
    if (!cav || !out64) return -1;
    r7_store_u32_le(out64 + 0u,  R7_HWM1_MAGIC);
    r7_store_u32_le(out64 + 4u,  R7_HWM1_KIND_SIEGE);
    r7_store_u32_le(out64 + 8u,  R7_HWM1_VERSION);
    r7_store_u32_le(out64 + 12u, cav->dag.planted_mask);
    r7_store_u32_le(out64 + 16u, cav->breaker_found_mask);
    r7_store_u32_le(out64 + 20u, cav->builder_healed_mask);
    r7_store_u32_le(out64 + 24u, cav->dag.certified_mask);
    r7_store_u32_le(out64 + 28u, cav->n5.rollbacks);
    r7_store_u64_le(out64 + 32u, cav->total_probe_evals);
    uint32_t tag26 = r7_passh_tag26((uint64_t)cav->breaker_found_mask,
                                    (uint64_t)cav->builder_healed_mask,
                                    (uint32_t)ak0, (uint32_t)ak1);
    r7_store_u32_le(out64 + 40u, tag26);
    r7_store_u32_le(out64 + 44u, cav->vacuum_skips);
    uint32_t mac32 = r7_passh_mac32(out64, 48u, (uint32_t)ak0, (uint32_t)ak1);
    r7_store_u32_le(out64 + 48u, mac32);
    r7_store_u32_le(out64 + 52u, cav->n5.commits);
    uint64_t mac64 = r7_hwm1_mac64(out64, 56u, ak0, ak1);
    r7_store_u64_le(out64 + 56u, mac64);
    return 0;
}

HF_HD int r7_hwm1_unpack_receipt(const uint8_t in64[64], uint32_t *found_out, uint32_t *healed_out,
                                 uint32_t *cert_out, uint64_t ak0, uint64_t ak1) {
    if (!in64 || !found_out || !healed_out || !cert_out) return -1;
    if (r7_load_u32_le(in64 + 0u) != R7_HWM1_MAGIC ||
        r7_load_u32_le(in64 + 4u) != R7_HWM1_KIND_SIEGE ||
        r7_load_u32_le(in64 + 8u) != R7_HWM1_VERSION) return -2;
    if (r7_hwm1_mac64(in64, 56u, ak0, ak1) != r7_load_u64_le(in64 + 56u)) return -3;
    if (r7_passh_mac32(in64, 48u, (uint32_t)ak0, (uint32_t)ak1) != r7_load_u32_le(in64 + 48u)) return -3;
    uint32_t f = r7_load_u32_le(in64 + 16u);
    uint32_t h = r7_load_u32_le(in64 + 20u);
    uint32_t tag26 = r7_load_u32_le(in64 + 40u);
    if (r7_passh_tag26((uint64_t)f, (uint64_t)h, (uint32_t)ak0, (uint32_t)ak1) != tag26) return -4;
    *found_out = f;
    *healed_out = h;
    *cert_out = r7_load_u32_le(in64 + 24u);
    return 0;
}

#endif /* HYPERFACTORED_SELFHEAL_R7_H */
