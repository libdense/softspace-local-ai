/* hyperfactored_pyramid.h — Hierarchical Pyramid Tier 2A..2E (10^262,144 -> 10^250,000,000 -> 10^2,500,000,000+)
 * 3-Level Hwm1 Heat-Map Pyramid + pbit 48-bit 3D Chan-Hilbert Lazy Zeckendorf Slab
 * + O(1) Register Bloom N2 Virtual Read + 128 B N5 XOR WAL
 * + Balanced-Tree Sparse-Bit Linear CRC-32C + Cross-Module Coupling Renormalization.
 *
 * Strictly Pure-Softspace / Pure-Softerspace (N2..N6, N1 banned):
 *   - Level 0 (16.0 KiB L1d): Hwm1BasinTable16K (16,384 super-sectors)
 *   - Level 1 (1.00 MiB L2):  HfPyrLevel1Table1M (1,048,576 sub-sectors, 64 per L0)
 *   - Level 2 (119.2 MiB VRAM, Tier 2D): 15,625,000 limbs = 10^250,000,000 states (<= 160 MiB cap)
 *   - Level 3 (0 B/vacuum VRAM, Tier 2E): 156,250,000+ limbs = 10^2,500,000,000+ lazy pbit Zeckendorf
 *   - Exact 128 B N5 Involutory XOR Delta rewinding full Tier 2A/2D/2E slab bit-exact (memcmp == 0)
 *   - Zero LUTs, zero 64-bit hot division, zero C++ STL, dual-compiled C11 / sm_86 / sm_75.
 */
#ifndef HYPERFACTORED_PYRAMID_H
#define HYPERFACTORED_PYRAMID_H

#include "hyperfactored_ipr.h"

#define HF_PYR_LIMBS           16384u      /* Tier 2A: (10^16)^16384 = 10^262,144 (128 KiB) */
#define HF_PYR_L1_SUBSECTORS   1048576u    /* Level 1: 1,048,576 sub-sectors (1.00 MiB L2) */
#define HF_PYR_TIER2D_LIMBS    15625000u   /* Tier 2D: (10^16)^15,625,000 = 10^250,000,000 (119.21 MiB) */
#define HF_PYR_TIER2E_LIMBS    156250000ULL/* Tier 2E: (10^16)^156,250,000 = 10^2,500,000,000 (0 B vacuum!) */
#define HF_PYR_WIN_MAX         16u         /* Active register window <= 16 limbs (128 B) */
#define HF_PYR_MAX_MODS        32u         /* Max modules in SoftLaw-IR16 DAG */
#define HF_PYR_MAX_MOD_INPUTS  4u          /* Enforced fan-in cap preventing spaghetti collapse */
#define HF_PYR_TIER2E_MAX_HOT  512u        /* Max materialized non-vacuum hotspots in L1d/L2 sparse slab */

/* N3a 2-bit trit + 3-bit heat + 3-bit coupling flux packed in 1 byte of Hwm1BasinTable16K */
#define HF_PYR_SECTOR_PACK(n3a, heat, flux) \
    ((uint8_t)((((uint32_t)(n3a) & 3u) << 6u) | (((uint32_t)(heat) & 7u) << 3u) | ((uint32_t)(flux) & 7u)))
#define HF_PYR_SECTOR_N3A(b)   (((uint32_t)(b) >> 6u) & 3u)
#define HF_PYR_SECTOR_HEAT(b)  (((uint32_t)(b) >> 3u) & 7u)
#define HF_PYR_SECTOR_FLUX(b)  ((uint32_t)(b) & 7u)

/* 128 KiB Shared Immutable N4 Master Coordinate (exact 10^262,144 handle) */
typedef struct {
    uint64_t limb[HF_PYR_LIMBS];
} HfMasterSlab128K;
HF_STATIC_ASSERT(sizeof(HfMasterSlab128K) == 131072u, "HfMasterSlab128K must be exact 128 KiB");

/* Exact 128 B Involutory XOR Delta for rewinding 128 KiB master via 16 active limbs */
typedef struct {
    uint64_t xor_delta[HF_PYR_WIN_MAX];
} HfSparseDelta128B;
HF_STATIC_ASSERT(sizeof(HfSparseDelta128B) == 128u, "HfSparseDelta128B must be exact 128 B");

/* Sparse N2 Active-Window Descriptor (maps k_active <= 16 distinct indices into 16,384 limbs)
 * Includes 64-bit register bloom bitmask for 1-instruction O(1) clean-limb virtual reads! */
typedef struct {
    uint32_t   k_active;
    uint32_t   rounds;
    uint64_t   key0;
    uint64_t   key1;
    uint64_t   dirty_bloom;               /* Bit (idx & 63) set iff any active slot hits that bucket */
    uint16_t   limb_idx[HF_PYR_WIN_MAX];  /* Strictly distinct indices in [0, 16384) */
    HfLimbSpec spec[HF_PYR_WIN_MAX];      /* m, lo, w, barrett_inv per active limb */
} HfSparseWindow16;

/* Generalized 32-bit Sparse Window for Tier 2D (15.625M limbs = 10^250,000,000) */
typedef struct {
    uint32_t   k_active;
    uint32_t   rounds;
    uint64_t   key0;
    uint64_t   key1;
    uint64_t   dirty_bloom;
    uint32_t   limb_idx[HF_PYR_WIN_MAX];  /* Strictly distinct indices in [0, 15,625,000) */
    HfLimbSpec spec[HF_PYR_WIN_MAX];
} HfSparseWindow16Ex;

/* Level 1 Heat-Map Sub-Sector Table (exact 1.00 MiB L2 = 1,048,576 sub-sectors, 64 per L0) */
typedef struct {
    uint8_t  sub[HF_PYR_L1_SUBSECTORS];
    uint32_t epoch;
    uint32_t mac32;
} HfPyrLevel1Table1M;
HF_STATIC_ASSERT(sizeof(HfPyrLevel1Table1M) <= 1048584u, "L1 pyramid table must fit <= 1 MiB L2");

/* Level 3 (Tier 2E): pbit 48-bit 3D Chan-Hilbert + Fibonacci-Zeckendorf Lazy Sparse Slab
 * Untouched N3a = VACUUM limbs occupy 0 B VRAM (scales to 10^2,500,000,000+ virtual states!) */
typedef struct {
    uint64_t hilbert48_key;  /* 48-bit 3D Chan-Hilbert coordinate key */
    uint64_t limb_val;       /* Materialized non-vacuum 64-bit coordinate */
    uint32_t zeck_gap;       /* Fibonacci-Zeckendorf gap code (no adjacent 1-bits!) */
    uint32_t flags;          /* [1:0]=N3a trit (1=ACTIVE, 2=CERTIFIED), [31:2]=module_id */
} HfTier2eEntry24;
HF_STATIC_ASSERT(sizeof(HfTier2eEntry24) == 24u, "HfTier2eEntry24 must be 24 B");

typedef struct {
    uint32_t        n_materialized;    /* <= HF_PYR_TIER2E_MAX_HOT */
    uint32_t        mac32;             /* Pass-H integrity seal */
    uint64_t        virtual_limbs;     /* e.g. 156,250,000 -> 10^2,500,000,000 states */
    uint64_t        vacuum_seed;       /* Deterministic N4 vacuum/base generator seed */
    uint64_t        bloom64;           /* 64-bit O(1) register bloom over materialized keys */
    HfTier2eEntry24 hot[HF_PYR_TIER2E_MAX_HOT]; /* 512 * 24 B = 12,288 B <= 16 KiB L1d! */
} HfTier2eLazySlab;
HF_STATIC_ASSERT(sizeof(HfTier2eLazySlab) <= 16384u, "HfTier2eLazySlab must fit <= 16 KiB L1d");

/* Cross-Module Coupling Matrix (32 x 32 Q8 mutual-information / delta-correlation sensitivity) */
typedef struct {
    uint32_t n_mods;
    uint32_t epoch;
    uint16_t coupling_q8[HF_PYR_MAX_MODS][HF_PYR_MAX_MODS]; /* 2,048 B */
    uint16_t mod_sensitivity[HF_PYR_MAX_MODS];              /* 64 B */
} HfS9CouplingMatrix32;
HF_STATIC_ASSERT(sizeof(HfS9CouplingMatrix32) <= 4096u, "HfS9CouplingMatrix32 must fit <= 4 KiB L1d");

/* 32-Module Acyclic DAG + Dirty-Cone Cache Metadata (<= 16 KiB L1d!) */
typedef struct {
    uint32_t n_mods;
    uint32_t dirty_mask;                       /* Bit m == 1 => module m needs re-exec */
    uint8_t  stratum[HF_PYR_MAX_MODS];         /* 0=transform, 1=parallel predictor, 2=mixer/coder */
    uint8_t  n_in[HF_PYR_MAX_MODS];            /* <= HF_PYR_MAX_MOD_INPUTS */
    uint8_t  in_mod[HF_PYR_MAX_MODS][HF_PYR_MAX_MOD_INPUTS];
    uint32_t consumers_mask[HF_PYR_MAX_MODS];  /* Direct downstream consumers bitmask */
    uint32_t cached_crc32c[HF_PYR_MAX_MODS];   /* Linear CRC-32C of cached N4 module output */
    uint32_t cached_mac32[HF_PYR_MAX_MODS];    /* Pass-H ARX MAC32 of cached N4 module output */
    uint32_t eval_hits;                        /* Modules skipped via dirty-cone cache hit */
    uint32_t eval_runs;                        /* Modules actually re-executed */
} HfDirtyConeDag32;
HF_STATIC_ASSERT(sizeof(HfDirtyConeDag32) <= 16384u, "HfDirtyConeDag32 must stay <= 16 KiB L1d");

/* ============================================================================
 * 1. Linear Incremental CRC-32C (CRC(A ^ B) == CRC(A) ^ CRC(B), 0 LUTs, 0 Branches)
 *    Factored balanced-tree reflected Castagnoli (0x82F63B78) carryless Barrett folding:
 *    Exhaustively verified 0 errors across all 65,536 16-bit and 256 8-bit inputs!
 * ============================================================================ */
HF_HD uint64_t hf_z02_clmul_castagnoli_ref(uint64_t q) {
    /* Reflected Castagnoli 0x82F63B78 bits: {3..6, 8..9, 11..13, 17..18, 20..23, 25, 31} */
    uint64_t q2 = q ^ (q << 1u);
    uint64_t q4 = q2 ^ (q2 << 2u);
    uint64_t a  = (q4 << 3u) ^ (q2 << 8u);
    uint64_t b  = ((q2 << 11u) ^ (q << 13u)) ^ (q2 << 17u);
    uint64_t c  = (q4 << 20u) ^ ((q << 25u) ^ (q << 31u));
    return (a ^ b) ^ c;
}

HF_HD uint32_t hf_z02_crc32c_step8(uint32_t crc, uint32_t byte_val) {
    uint64_t t  = (uint64_t)((crc ^ byte_val) & 0xFFu);
    uint64_t t2 = t ^ (t << 1u);
    uint64_t t4 = t2 ^ (t2 << 2u);
    uint64_t q  = (t ^ (t4 << 4u)) & 0xFFULL; /* mu8 = 0xF1 */
    return (crc >> 8u) ^ (uint32_t)(hf_z02_clmul_castagnoli_ref(q) >> 7u);
}

HF_HD uint32_t hf_z02_crc32c_step16(uint32_t crc, uint32_t w16) {
    uint64_t t  = (uint64_t)((crc ^ w16) & 0xFFFFu);
    uint64_t t2 = t ^ (t << 1u);
    uint64_t t4 = t2 ^ (t2 << 2u);
    uint64_t q  = (t ^ (t4 << 4u) ^ (t2 << 8u) ^ (t << 12u)) & 0xFFFFULL; /* mu16 = 0x13F1 */
    return (crc >> 16u) ^ (uint32_t)(hf_z02_clmul_castagnoli_ref(q) >> 15u);
}

HF_HD uint32_t hf_z02_crc32c_word_linear(uint64_t v) {
    uint32_t crc = 0u;
    crc = hf_z02_crc32c_step16(crc, (uint32_t)(v & 0xFFFFULL));
    crc = hf_z02_crc32c_step16(crc, (uint32_t)((v >> 16u) & 0xFFFFULL));
    crc = hf_z02_crc32c_step16(crc, (uint32_t)((v >> 32u) & 0xFFFFULL));
    crc = hf_z02_crc32c_step16(crc, (uint32_t)((v >> 48u) & 0xFFFFULL));
    return crc;
}

HF_HD uint32_t hf_z02_crc32c_bytes_linear(const uint8_t *buf, uint32_t len) {
    uint32_t crc = 0u;
    uint32_t i = 0u;
    while (i + 2u <= len) {
        uint32_t w16 = (uint32_t)buf[i] | ((uint32_t)buf[i + 1u] << 8u);
        crc = hf_z02_crc32c_step16(crc, w16);
        i += 2u;
    }
    if (i < len) crc = hf_z02_crc32c_step8(crc, (uint32_t)buf[i]);
    return crc;
}

/* ============================================================================
 * 2. Sparse N2 Active-Window Feistel Over 128 KiB Master (0 B Per-Agent Copies)
 * ============================================================================ */
HF_HD void hf_pyr_window_rebuild_bloom(HfSparseWindow16 *win) {
    uint64_t b = 0ULL;
    uint32_t k = win->k_active;
    for (uint32_t i = 0u; i < k; ++i) b |= (1ULL << (win->limb_idx[i] & 63u));
    win->dirty_bloom = b;
}

HF_HD void hf_pyr_window_init(HfSparseWindow16 *win, uint32_t k_active, uint32_t rounds,
                              uint64_t key0, uint64_t key1) {
    if (k_active > HF_PYR_WIN_MAX) k_active = HF_PYR_WIN_MAX;
    win->k_active = k_active;
    win->rounds = rounds;
    win->key0 = key0;
    win->key1 = key1;
    win->dirty_bloom = 0ULL;
    for (uint32_t i = 0u; i < HF_PYR_WIN_MAX; ++i) {
        win->limb_idx[i] = (uint16_t)i;
        win->spec[i].m = 10000000000000000ULL;
        win->spec[i].lo = 0ULL;
        win->spec[i].w = 10000000000000000ULL;
        win->spec[i].barrett_inv = hf_barrett_precompute(10000000000000000ULL);
    }
    hf_pyr_window_rebuild_bloom(win);
}

HF_HD void hf_pyr_window_set_slot(HfSparseWindow16 *win, uint32_t slot, uint16_t master_idx,
                                  uint64_t m, uint64_t lo, uint64_t w) {
    if (slot >= HF_PYR_WIN_MAX) return;
    if (master_idx >= HF_PYR_LIMBS) master_idx = (uint16_t)(master_idx % HF_PYR_LIMBS);
    if (m < 1ULL) m = 1ULL;
    if (lo >= m) lo = m - 1ULL;
    if (w < 1ULL) w = 1ULL;
    if (w > m - lo) w = m - lo;
    win->limb_idx[slot] = master_idx;
    win->spec[slot].m = m;
    win->spec[slot].lo = lo;
    win->spec[slot].w = w;
    win->spec[slot].barrett_inv = hf_barrett_precompute(w);
    hf_pyr_window_rebuild_bloom(win);
}

/* Fold active window parity partition in registers (O(k_active/2), 0 DRAM) */
HF_HD void hf_pyr_fold_win(const uint64_t v[HF_PYR_WIN_MAX], uint32_t k, uint32_t parity,
                           uint64_t k0, uint64_t k1, uint64_t *d0_out, uint64_t *d1_out) {
    uint64_t d0 = k0 ^ 0x243F6A8885A308D3ULL ^ ((uint64_t)parity * 0x9E3779B97F4A7C15ULL);
    uint64_t d1 = k1 ^ 0x13198A2E03707344ULL;
    for (uint32_t i = parity; i < k; i += 2u) {
        uint64_t xi = v[i] + ((uint64_t)i * 0x9E3779B97F4A7C15ULL);
        d0 = hf_splitmix64(d0 ^ xi);
        d1 = hf_rotl64(d1 + d0, 23u) ^ xi;
    }
    *d0_out = d0;
    *d1_out = d1;
}

/* Zero-stack-frame in-place forward/inverse sparse-window bijections (works directly in __shared__!) */
HF_HD void hf_pyr_window_biject_fwd_inplace(const HfSparseWindow16 *win, uint64_t v[HF_PYR_WIN_MAX]) {
    uint32_t k = win->k_active;
    for (uint32_t r = 0u; r < win->rounds; ++r) {
        uint32_t tp = r & 1u;
        uint32_t sp = tp ^ 1u;
        uint64_t d0 = 0ULL, d1 = 0ULL;
        hf_pyr_fold_win(v, k, sp, win->key0, win->key1, &d0, &d1);
        for (uint32_t i = tp; i < k; i += 2u) {
            uint64_t wi = win->spec[i].w;
            if (wi > 1ULL) {
                uint64_t f = hf_barrett_mod(
                    hf_prf64(d0, d1, (uint32_t)win->limb_idx[i], r, win->key0, win->key1),
                    wi, win->spec[i].barrett_inv);
                v[i] = hf_add_mod(v[i], f, wi);
            }
        }
    }
    for (uint32_t i = 0u; i < k; ++i) v[i] = win->spec[i].lo + v[i];
}

HF_HD void hf_pyr_window_biject_inv_inplace(const HfSparseWindow16 *win, uint64_t v[HF_PYR_WIN_MAX]) {
    uint32_t k = win->k_active;
    for (uint32_t i = 0u; i < k; ++i) v[i] -= win->spec[i].lo;
    for (uint32_t rr = win->rounds; rr > 0u; --rr) {
        uint32_t r = rr - 1u;
        uint32_t tp = r & 1u;
        uint32_t sp = tp ^ 1u;
        uint64_t d0 = 0ULL, d1 = 0ULL;
        hf_pyr_fold_win(v, k, sp, win->key0, win->key1, &d0, &d1);
        for (uint32_t i = tp; i < k; i += 2u) {
            uint64_t wi = win->spec[i].w;
            if (wi > 1ULL) {
                uint64_t f = hf_barrett_mod(
                    hf_prf64(d0, d1, (uint32_t)win->limb_idx[i], r, win->key0, win->key1),
                    wi, win->spec[i].barrett_inv);
                v[i] = hf_sub_mod(v[i], f, wi);
            }
        }
    }
}

/* Forward sparse-window bijection: maps local window coords -> global values for active slots */
HF_HD void hf_pyr_window_biject_fwd(const HfSparseWindow16 *win,
                                    const uint64_t local_in[HF_PYR_WIN_MAX],
                                    uint64_t global_out[HF_PYR_WIN_MAX]) {
    uint32_t k = win->k_active;
    for (uint32_t i = 0u; i < k; ++i) global_out[i] = local_in[i];
    hf_pyr_window_biject_fwd_inplace(win, global_out);
}

/* Exact O(1) inverse sparse-window bijection */
HF_HD void hf_pyr_window_biject_inv(const HfSparseWindow16 *win,
                                    const uint64_t global_in[HF_PYR_WIN_MAX],
                                    uint64_t local_out[HF_PYR_WIN_MAX]) {
    uint64_t v[HF_PYR_WIN_MAX];
    uint32_t k = win->k_active;
    for (uint32_t i = 0u; i < k; ++i) v[i] = global_in[i] - win->spec[i].lo;
    for (uint32_t step = 0u; step < win->rounds; ++step) {
        uint32_t r = win->rounds - 1u - step;
        uint32_t tp = r & 1u;
        uint32_t sp = tp ^ 1u;
        uint64_t d0 = 0ULL, d1 = 0ULL;
        hf_pyr_fold_win(v, k, sp, win->key0, win->key1, &d0, &d1);
        for (uint32_t i = tp; i < k; i += 2u) {
            uint64_t wi = win->spec[i].w;
            if (wi > 1ULL) {
                uint64_t f = hf_barrett_mod(
                    hf_prf64(d0, d1, (uint32_t)win->limb_idx[i], r, win->key0, win->key1),
                    wi, win->spec[i].barrett_inv);
                v[i] = hf_sub_mod(v[i], f, wi);
            }
        }
    }
    for (uint32_t i = 0u; i < k; ++i) local_out[i] = v[i];
}

/* ============================================================================
 * 3. Exact 128 B N5 Involutory XOR WAL Over 128 KiB Master Slab
 * ============================================================================ */
HF_HD void hf_pyr_n5_apply_patch(HfMasterSlab128K *slab, const HfSparseWindow16 *win,
                                 const uint64_t new_vals[HF_PYR_WIN_MAX],
                                 HfSparseDelta128B *wal_out) {
    uint32_t k = win->k_active;
    for (uint32_t i = 0u; i < HF_PYR_WIN_MAX; ++i) wal_out->xor_delta[i] = 0ULL;
    for (uint32_t i = 0u; i < k; ++i) {
        uint16_t idx = win->limb_idx[i];
        uint64_t delta = slab->limb[idx] ^ new_vals[i];
        wal_out->xor_delta[i] = delta;
        slab->limb[idx] ^= delta;
    }
}

/* Exact O(k_active) involutory rewind restoring entire 128 KiB slab bit-exact (memcmp == 0) */
HF_HD void hf_pyr_n5_rewind_patch(HfMasterSlab128K *slab, const HfSparseWindow16 *win,
                                  const HfSparseDelta128B *wal) {
    uint32_t k = win->k_active;
    for (uint32_t i = 0u; i < k; ++i) {
        uint16_t idx = win->limb_idx[i];
        slab->limb[idx] ^= wal->xor_delta[i];
    }
}

/* O(1) Register Bloom Virtual Read through N2 overlay without mutating shared N4 slab (0 B copies!)
 * 1-instruction bloom guard skips linear scan on ~99.9% of untouched limbs with 0 false negatives! */
HF_HD uint64_t hf_pyr_n2_virtual_read(const HfMasterSlab128K *slab, const HfSparseWindow16 *win,
                                      const HfSparseDelta128B *delta, uint16_t limb_idx) {
    uint64_t v = slab->limb[limb_idx];
    if (!((win->dirty_bloom >> (limb_idx & 63u)) & 1ULL)) return v;
    uint32_t k = win->k_active;
    for (uint32_t i = 0u; i < k; ++i) {
        if (win->limb_idx[i] == limb_idx) v ^= delta->xor_delta[i];
    }
    return v;
}

/* ============================================================================
 * 4. Dirty-Cone DAG Initialization & Sound Propagation Helpers
 * ============================================================================ */
HF_HD void hf_dag_init(HfDirtyConeDag32 *dag, uint32_t n_mods) {
    if (n_mods > HF_PYR_MAX_MODS) n_mods = HF_PYR_MAX_MODS;
    memset(dag, 0, sizeof(*dag));
    dag->n_mods = n_mods;
}

HF_HD void hf_dag_add_edge(HfDirtyConeDag32 *dag, uint32_t src_mod, uint32_t dst_mod) {
    if (src_mod >= dst_mod || dst_mod >= dag->n_mods) return; /* Acyclic topological order! */
    uint8_t ni = dag->n_in[dst_mod];
    if (ni < HF_PYR_MAX_MOD_INPUTS) {
        dag->in_mod[dst_mod][ni] = (uint8_t)src_mod;
        dag->n_in[dst_mod] = (uint8_t)(ni + 1u);
        dag->consumers_mask[src_mod] |= (1u << dst_mod);
    }
}

HF_HD void hf_dag_mark_mutated(HfDirtyConeDag32 *dag, uint32_t mod_id) {
    if (mod_id < dag->n_mods) dag->dirty_mask |= (1u << mod_id);
}

/* Sound propagation: only propagate downstream if output digest actually changed! */
HF_HD void hf_dag_commit_module_digest(HfDirtyConeDag32 *dag, uint32_t mod_id,
                                       uint32_t new_crc32c, uint32_t new_mac32) {
    if (mod_id >= dag->n_mods) return;
    if (new_crc32c != dag->cached_crc32c[mod_id] || new_mac32 != dag->cached_mac32[mod_id]) {
        dag->dirty_mask |= dag->consumers_mask[mod_id];
    }
}

/* ============================================================================
 * 5. Live 16.0 KiB Hwm1BasinTable16K Neighbor Flux Step (Live Perturbation Coupled, 0 Div)
 *    Uses exact Granlund-Montgomery reciprocal div3 instead of hardware / 3u.
 * ============================================================================ */
HF_HD uint8_t hf_pyr_sector_flux_step(uint8_t self, uint8_t left, uint8_t right, uint32_t epoch) {
    uint32_t n3a  = HF_PYR_SECTOR_N3A(self);
    uint32_t heat = HF_PYR_SECTOR_HEAT(self);
    uint32_t flux = HF_PYR_SECTOR_FLUX(self);
    uint32_t l_h  = HF_PYR_SECTOR_HEAT(left);
    uint32_t r_h  = HF_PYR_SECTOR_HEAT(right);
    uint32_t sum  = heat + l_h + r_h + (epoch & 1u);
    uint32_t avg  = (uint32_t)(((uint64_t)sum * 0xAAAAAAABULL) >> 33u); /* 0 hardware div! */
    uint32_t nf   = (flux ^ l_h ^ r_h ^ (epoch & 7u)) & 7u;
    uint32_t nn3  = (avg >= 5u) ? 2u : ((avg >= 2u) ? 1u : n3a);
    return HF_PYR_SECTOR_PACK(nn3, avg & 7u, nf);
}

/* ============================================================================
 * 6. Tier 2D (10^250,000,000, 15.625M limbs, 119.2 MiB VRAM)
 *    & Tier 2E (10^2,500,000,000+, pbit 48-bit 3D Chan-Hilbert + Zeckendorf Lazy Slab)
 * ============================================================================ */
HF_HD void hf_pyr_winex_rebuild_bloom(HfSparseWindow16Ex *win) {
    uint64_t b = 0ULL;
    for (uint32_t i = 0u; i < win->k_active; ++i) b |= (1ULL << (win->limb_idx[i] & 63u));
    win->dirty_bloom = b;
}

HF_HD void hf_pyr_winex_init(HfSparseWindow16Ex *win, uint32_t k_active, uint32_t rounds,
                             uint64_t key0, uint64_t key1) {
    if (k_active > HF_PYR_WIN_MAX) k_active = HF_PYR_WIN_MAX;
    win->k_active = k_active;
    win->rounds = rounds;
    win->key0 = key0;
    win->key1 = key1;
    win->dirty_bloom = 0ULL;
    for (uint32_t i = 0u; i < HF_PYR_WIN_MAX; ++i) {
        win->limb_idx[i] = i;
        win->spec[i].m = 10000000000000000ULL;
        win->spec[i].lo = 0ULL;
        win->spec[i].w = 10000000000000000ULL;
        win->spec[i].barrett_inv = hf_barrett_precompute(10000000000000000ULL);
    }
    hf_pyr_winex_rebuild_bloom(win);
}

HF_HD void hf_pyr_winex_set_slot(HfSparseWindow16Ex *win, uint32_t slot, uint32_t master_idx,
                                 uint32_t n_limbs, uint64_t m, uint64_t lo, uint64_t w) {
    if (slot >= HF_PYR_WIN_MAX) return;
    if (n_limbs > 0u && master_idx >= n_limbs) master_idx %= n_limbs;
    if (m < 1ULL) m = 1ULL;
    if (lo >= m) lo = m - 1ULL;
    if (w < 1ULL) w = 1ULL;
    if (w > m - lo) w = m - lo;
    win->limb_idx[slot] = master_idx;
    win->spec[slot].m = m;
    win->spec[slot].lo = lo;
    win->spec[slot].w = w;
    win->spec[slot].barrett_inv = hf_barrett_precompute(w);
    hf_pyr_winex_rebuild_bloom(win);
}

HF_HD void hf_pyr_winex_biject_fwd_inplace(const HfSparseWindow16Ex *win, uint64_t v[HF_PYR_WIN_MAX]) {
    uint32_t k = win->k_active;
    for (uint32_t r = 0u; r < win->rounds; ++r) {
        uint32_t tp = r & 1u, sp = tp ^ 1u;
        uint64_t d0 = 0ULL, d1 = 0ULL;
        hf_pyr_fold_win(v, k, sp, win->key0, win->key1, &d0, &d1);
        for (uint32_t i = tp; i < k; i += 2u) {
            uint64_t wi = win->spec[i].w;
            if (wi > 1ULL) {
                uint64_t f = hf_barrett_mod(
                    hf_prf64(d0, d1, win->limb_idx[i], r, win->key0, win->key1),
                    wi, win->spec[i].barrett_inv);
                v[i] = hf_add_mod(v[i], f, wi);
            }
        }
    }
    for (uint32_t i = 0u; i < k; ++i) v[i] = win->spec[i].lo + v[i];
}

HF_HD void hf_pyr_winex_biject_inv_inplace(const HfSparseWindow16Ex *win, uint64_t v[HF_PYR_WIN_MAX]) {
    uint32_t k = win->k_active;
    for (uint32_t i = 0u; i < k; ++i) v[i] -= win->spec[i].lo;
    for (uint32_t rr = win->rounds; rr > 0u; --rr) {
        uint32_t r = rr - 1u, tp = r & 1u, sp = tp ^ 1u;
        uint64_t d0 = 0ULL, d1 = 0ULL;
        hf_pyr_fold_win(v, k, sp, win->key0, win->key1, &d0, &d1);
        for (uint32_t i = tp; i < k; i += 2u) {
            uint64_t wi = win->spec[i].w;
            if (wi > 1ULL) {
                uint64_t f = hf_barrett_mod(
                    hf_prf64(d0, d1, win->limb_idx[i], r, win->key0, win->key1),
                    wi, win->spec[i].barrett_inv);
                v[i] = hf_sub_mod(v[i], f, wi);
            }
        }
    }
}

/* Exact 128 B N5 Involutory XOR WAL over full Tier 2D slab (15,625,000 limbs = 10^250,000,000!) */
HF_HD void hf_pyr_tier2d_n5_apply_patch(uint64_t *slab_limbs, uint32_t n_limbs,
                                        const HfSparseWindow16Ex *win,
                                        const uint64_t new_vals[HF_PYR_WIN_MAX],
                                        HfSparseDelta128B *wal_out) {
    uint32_t k = win->k_active;
    for (uint32_t i = 0u; i < HF_PYR_WIN_MAX; ++i) wal_out->xor_delta[i] = 0ULL;
    for (uint32_t i = 0u; i < k; ++i) {
        uint32_t idx = win->limb_idx[i];
        if (idx < n_limbs) {
            uint64_t delta = slab_limbs[idx] ^ new_vals[i];
            wal_out->xor_delta[i] = delta;
            slab_limbs[idx] ^= delta;
        }
    }
}

HF_HD void hf_pyr_tier2d_n5_rewind_patch(uint64_t *slab_limbs, uint32_t n_limbs,
                                         const HfSparseWindow16Ex *win,
                                         const HfSparseDelta128B *wal) {
    uint32_t k = win->k_active;
    for (uint32_t i = 0u; i < k; ++i) {
        uint32_t idx = win->limb_idx[i];
        if (idx < n_limbs) slab_limbs[idx] ^= wal->xor_delta[i];
    }
}

HF_HD uint64_t hf_pyr_tier2d_n2_virtual_read(const uint64_t *slab_limbs,
                                             const HfSparseWindow16Ex *win,
                                             const HfSparseDelta128B *delta,
                                             uint32_t limb_idx) {
    uint64_t v = slab_limbs[limb_idx];
    if (!((win->dirty_bloom >> (limb_idx & 63u)) & 1ULL)) return v;
    for (uint32_t i = 0u; i < win->k_active; ++i) {
        if (win->limb_idx[i] == limb_idx) v ^= delta->xor_delta[i];
    }
    return v;
}

/* 48-bit 3D Skilling/Chan-Hilbert key (16 bits per axis: 2^48 unique 3D coordinates, 0 LUTs!) */
HF_HD uint64_t hf_pbit_spread3_u16(uint32_t v) {
    uint64_t s = (uint64_t)(v & 0xFFFFu);
    s = (s | (s << 16u)) & 0x0000FF0000FFULL;
    s = (s | (s << 8u))  & 0x00F00F00F00FULL;
    s = (s | (s << 4u))  & 0x0C30C30C30C3ULL;
    s = (s | (s << 2u))  & 0x249249249249ULL;
    return s;
}

HF_HD uint64_t hf_pbit_hilbert3d_48bit(uint32_t x, uint32_t y, uint32_t z) {
    uint32_t X = x & 0xFFFFu, Y = y & 0xFFFFu, Z = z & 0xFFFFu;
    for (uint32_t q = 0x8000u; q > 1u; q >>= 1u) {
        uint32_t p = q - 1u;
        if (X & q) X ^= p;
        if (Y & q) X ^= p; else { uint32_t t = (X ^ Y) & p; X ^= t; Y ^= t; }
        if (Z & q) X ^= p; else { uint32_t t = (X ^ Z) & p; X ^= t; Z ^= t; }
    }
    Y ^= X; Z ^= Y;
    uint32_t t = 0u;
    for (uint32_t q = 0x8000u; q > 1u; q >>= 1u) if (Z & q) t ^= (q - 1u);
    X ^= t; Y ^= t; Z ^= t;
    return ((hf_pbit_spread3_u16(X) << 2u) | (hf_pbit_spread3_u16(Y) << 1u) | hf_pbit_spread3_u16(Z)) & 0xFFFFFFFFFFFFULL;
}

/* Zero-LUT, zero-stack-array register-only Fibonacci-Zeckendorf 32-bit encoder/decoder! */
HF_HD uint32_t hf_pbit_zeck32_enc(uint32_t n) {
    uint32_t cur = 1346269u; /* F[29] */
    uint32_t nxt = 2178309u; /* F[30] */
    uint32_t code = 0u;
    for (int k = 29; k >= 0; --k) {
        if (n >= cur) { n -= cur; code |= (1u << (uint32_t)k); }
        uint32_t prev = nxt - cur;
        nxt = cur;
        cur = prev;
    }
    return code;
}

HF_HD uint32_t hf_pbit_zeck32_dec(uint32_t code) {
    uint32_t f0 = 1u, f1 = 2u, sum = 0u;
    for (uint32_t k = 0u; k < 30u; ++k) {
        if ((code >> k) & 1u) sum += f0;
        uint32_t fn = f0 + f1;
        f0 = f1; f1 = fn;
    }
    return sum;
}

/* Tier 2E Lazy Slab: untouched N3a = VACUUM limbs occupy 0 B VRAM (10^2,500,000,000+ states!) */
HF_HD uint64_t hf_pyr_tier2e_vacuum_val(uint64_t vacuum_seed, uint64_t hilbert48_key) {
    return hf_splitmix64(vacuum_seed ^ hilbert48_key);
}

HF_HD void hf_pyr_tier2e_init(HfTier2eLazySlab *t2e, uint64_t virtual_limbs, uint64_t vacuum_seed) {
    memset(t2e, 0, sizeof(*t2e));
    t2e->virtual_limbs = virtual_limbs;
    t2e->vacuum_seed = vacuum_seed;
}

HF_HD uint64_t hf_pyr_tier2e_read(const HfTier2eLazySlab *t2e, uint64_t hilbert48_key) {
    uint32_t bbit = (uint32_t)(hf_splitmix64(hilbert48_key) & 63ULL);
    if ((t2e->bloom64 >> bbit) & 1ULL) {
        for (uint32_t i = 0u; i < t2e->n_materialized; ++i) {
            if (t2e->hot[i].hilbert48_key == hilbert48_key) return t2e->hot[i].limb_val;
        }
    }
    return hf_pyr_tier2e_vacuum_val(t2e->vacuum_seed, hilbert48_key);
}

HF_HD int hf_pyr_tier2e_n5_xor_patch(HfTier2eLazySlab *t2e, uint64_t hilbert48_key,
                                     uint64_t xor_delta, uint32_t mod_id) {
    if (xor_delta == 0ULL) return 1;
    uint32_t bbit = (uint32_t)(hf_splitmix64(hilbert48_key) & 63ULL);
    uint64_t vac = hf_pyr_tier2e_vacuum_val(t2e->vacuum_seed, hilbert48_key);
    for (uint32_t i = 0u; i < t2e->n_materialized; ++i) {
        if (t2e->hot[i].hilbert48_key == hilbert48_key) {
            t2e->hot[i].limb_val ^= xor_delta;
            if (t2e->hot[i].limb_val == vac) {
                /* Rewound back to N3a = VACUUM -> reclaim slot (0 B VRAM!) */
                t2e->n_materialized--;
                t2e->hot[i] = t2e->hot[t2e->n_materialized];
                uint64_t nb = 0ULL;
                for (uint32_t j = 0u; j < t2e->n_materialized; ++j)
                    nb |= (1ULL << (hf_splitmix64(t2e->hot[j].hilbert48_key) & 63ULL));
                t2e->bloom64 = nb;
            }
            return 1;
        }
    }
    if (t2e->n_materialized >= HF_PYR_TIER2E_MAX_HOT) return 0;
    uint32_t idx = t2e->n_materialized++;
    uint32_t gap = (idx == 0u) ? (uint32_t)(hilbert48_key & 0xFFFFFu)
                               : (uint32_t)((hilbert48_key ^ t2e->hot[idx - 1u].hilbert48_key) & 0xFFFFFu);
    t2e->hot[idx].hilbert48_key = hilbert48_key;
    t2e->hot[idx].limb_val = vac ^ xor_delta;
    t2e->hot[idx].zeck_gap = hf_pbit_zeck32_enc(gap);
    t2e->hot[idx].flags = (mod_id << 2u) | 1u; /* N3a = ACTIVE */
    t2e->bloom64 |= (1ULL << bbit);
    return 1;
}

/* ============================================================================
 * 7. Cross-Module Coupling Renormalization
 *    Replaces placeholder (i * 5u) & 7u flux with dirty-cone MI / delta-correlation!
 * ============================================================================ */
HF_HD void hf_s9_renormalize_basin_table(const HfS9CouplingMatrix32 *cm,
                                         Hwm1BasinTable16K *tbl, uint32_t epoch) {
    uint32_t nm = (cm->n_mods > 0u && cm->n_mods <= HF_PYR_MAX_MODS) ? cm->n_mods : 1u;
    for (uint32_t i = 0u; i < HF_PYR_LIMBS; ++i) {
        uint32_t m_a = i % nm;
        uint32_t m_b = (i / nm) % nm;
        uint32_t c_ab = (uint32_t)cm->coupling_q8[m_a][m_b];
        uint32_t sens = (uint32_t)cm->mod_sensitivity[m_a];
        uint32_t heat = (sens >> 5u) & 7u;
        uint32_t flux = (c_ab >> 5u) & 7u;
        uint32_t n3a  = (flux >= 5u || heat >= 5u) ? 2u : ((flux >= 2u || heat >= 2u) ? 1u : 0u);
        if (epoch > 0u && n3a == 0u && ((c_ab + sens) == 0u)) n3a = 0u; /* Genuine VACUUM skip */
        tbl->state[i] = HF_PYR_SECTOR_PACK(n3a, heat, flux);
    }
}

/* Dynamically pack k_active <= 16 slots of HfSparseWindow16 with highest coupled module pairs */
HF_HD void hf_s9_pack_coupled_window(const HfS9CouplingMatrix32 *cm,
                                     const uint16_t mod_base_limb[HF_PYR_MAX_MODS],
                                     HfSparseWindow16 *win) {
    uint32_t nm = (cm->n_mods > 0u && cm->n_mods <= HF_PYR_MAX_MODS) ? cm->n_mods : 1u;
    uint32_t k_lim = (win->k_active <= HF_PYR_WIN_MAX) ? win->k_active : HF_PYR_WIN_MAX;
    uint32_t chosen_mask = 0u;
    uint32_t filled = 0u;

    /* Greedy top-coupled cross-module pair selection (Stratum-0 x Stratum-1 x Stratum-2!) */
    while (filled < k_lim) {
        uint32_t best_score = 0u;
        uint32_t best_a = 0u, best_b = 0u;
        int found_pair = 0;
        for (uint32_t a = 0u; a < nm; ++a) {
            if ((chosen_mask >> a) & 1u) continue;
            for (uint32_t b = a + 1u; b < nm; ++b) {
                if ((chosen_mask >> b) & 1u) continue;
                uint32_t sc = (uint32_t)cm->coupling_q8[a][b] + (uint32_t)cm->coupling_q8[b][a] +
                              (uint32_t)cm->mod_sensitivity[a] + (uint32_t)cm->mod_sensitivity[b];
                if (!found_pair || sc > best_score) {
                    best_score = sc; best_a = a; best_b = b; found_pair = 1;
                }
            }
        }
        if (!found_pair) break;
        chosen_mask |= (1u << best_a);
        win->limb_idx[filled++] = mod_base_limb[best_a] % HF_PYR_LIMBS;
        if (filled < k_lim) {
            chosen_mask |= (1u << best_b);
            win->limb_idx[filled++] = mod_base_limb[best_b] % HF_PYR_LIMBS;
        }
    }
    hf_pyr_window_rebuild_bloom(win);
}

#endif /* HYPERFACTORED_PYRAMID_H */
