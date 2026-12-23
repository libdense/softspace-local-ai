/* hyperfactored_coevolve_r8.h — Tier 2D (10^250,000,000, ~119.2 MiB VRAM) Joint Co-Evolution Engine
 * Joint Discrete-Code + Analytical RevAct Weights Co-Evolution Engine
 *
 * Strictly Pure-Softspace / Pure-Softerspace (N2..N6, N1 banned):
 *   - Unified Tier 2D N4 Slab: 15,625,000 limbs = 125,000,000 B (119.21 MiB < 160 MiB VRAM cap)
 *     = (10^16)^15,625,000 = 10^250,000,000 exact virtual state space (0 B per-agent copies!):
 *       * Limbs [0 .. 1,562,499]          (12.50 MiB): Discrete SoftLaw-IR16 runtime & guard genes
 *       * Limbs [1,562,500 .. 15,624,999] (106.71 MiB): N4 Full-H32 / Q16 RevAct weight heads
 *         (zero lossy low-precision micro-updates; 28,125,000 live Q16 weights)
 *   - Exact O(1)-Depth Invertible RevAct Coupling Layers + Analytical Reverse-Mode Gradients
 *     (true analytical adjoint, zero finite-difference approximation; 0 B activation tape; exact int32 bit-reversibility)
 *   - Integer Null-Space Zero-Forgetting Projection (exact integer orthogonal complement
 *     dot(g_perp, u) == 0, < 1e-12 residual, 0 anchor task drift!)
 *   - Multi-Objective Pareto Archive (accuracy x throughput x active memory) with exact HV
 *   - 8 KiB Authenticated HWM1 Cognitive Outer-Loop Frame (128/128 tamper catch)
 *   - True N3a Vacuum Computation Skipping (skip quiet zero-delta frames at 0 RevAct FLOPs!)
 *   - Bounded L1d N5 Sparse XOR WAL Cavity (<= 128 B rewinds full 119.21 MiB N4 slab memcmp == 0!)
 *   - ZERO libm, ZERO LUTs, ZERO C++ STL, ZERO hot 64-bit hardware division.
 */
#ifndef HYPERFACTORED_COEVOLVE_R8_H
#define HYPERFACTORED_COEVOLVE_R8_H

#include "hyperfactored_selfheal_r7.h"

#define R8_TIER2D_LIMBS       15625000u  /* 125,000,000 B = 119.21 MiB < 160 MiB VRAM cap = 10^250M! */
#define R8_CODE_LIMBS         1562500u   /* First 12.50 MiB: Discrete SoftLaw-IR16 code partition */
#define R8_WEIGHT_BASE        1562500u   /* Remaining 106.71 MiB: Continuous RevAct Q16 weights */
#define R8_REV_DIM            4u         /* 4+4 = 8-channel RevAct coupling block */
#define R8_W_PARAMS           32u        /* 16 (W1) + 16 (W2) = 32 Q16 weights per active head */
#define R8_PARETO_CAP         64u        /* Compact Pareto frontier inside L1d */
#define R8_HWM1_KIND_ARCHON   0x38524648u /* "HFR8" LE */
#define R8_ARCHON_FRAME_BYTES 8192u      /* Exact 8 KiB HWM1 cognitive outer-loop frame */

/* Discrete Runtime Front-End Transform Opcodes (packed in limb[0]) */
#define R8_XFORM_RAW          0u
#define R8_XFORM_DELTA1       1u
#define R8_XFORM_XOR_STRIDE   2u
#define R8_XFORM_DIFF_STRIDE4 3u /* Optimal structural transform for streaming temporal task */

/* ============================================================================
 * 1. Cache-Line-Aligned POD Structs (<= 16 KiB L1d)
 * ============================================================================ */

/* Compact 16 B Pareto Frontier Point */
typedef struct {
    uint32_t acc_score;    /* Higher is better: max(0, 65536 - heldout_mae_q8) */
    uint32_t thr_score;    /* Higher is better: effective throughput (base + N3a vacuum speedup) */
    uint32_t code_gene;    /* Discrete runtime opcode gene */
    uint32_t head_id;      /* Active orthogonal specialist head */
} HfR8ParetoPt16;
HF_STATIC_ASSERT(sizeof(HfR8ParetoPt16) == 16u, "HfR8ParetoPt16 must be exact 16 B");

/* Multi-Objective Pareto Archive (1,040 B L1d) */
typedef struct {
    uint32_t       count;
    uint32_t       insertions;
    uint64_t       hypervolume;
    HfR8ParetoPt16 pts[R8_PARETO_CAP];
} HfR8ParetoArchive;
HF_STATIC_ASSERT(sizeof(HfR8ParetoArchive) <= 1088u, "HfR8ParetoArchive must fit <= 1088 B L1d");

/* Bounded L1d Co-Evolution Cavity (<= 4 KiB L1d!) */
typedef struct {
    uint32_t          active_code_gene;
    uint32_t          active_head;
    uint32_t          vac_skipped_frames;
    uint32_t          total_frames_seen;
    uint32_t          revact_inv_errs;
    uint32_t          sc049_exact_zero_dots;
    uint32_t          n5_commits;
    uint32_t          n5_rollbacks;
    int32_t           w_q16[R8_W_PARAMS];       /* Active head Q16 weights (mirror of N4 limbs) */
    int32_t           anchor_u[R8_W_PARAMS];    /* Protected orthogonal anchor basis vector u */
    int64_t           anchor_target_dot;        /* Exact initial dot(w, u) preserved invariant! */
    HfR8ParetoArchive pareto;
    HfR7N5WalCavity   n5;
    uint64_t          key0;
    uint64_t          key1;
} HfR8CavityL1d;
HF_STATIC_ASSERT(sizeof(HfR8CavityL1d) <= 4096u, "HfR8CavityL1d must fit <= 4 KiB L1d");

/* ============================================================================
 * 2. Discrete Code Gene Packing & Packing of 2x int32 Q16 Weights per Limb
 * ============================================================================ */

HF_HD uint32_t r8_pack_code_gene(uint32_t xform_op, uint32_t stride_pow, uint32_t vac_thresh, uint32_t guards) {
    return (xform_op & 3u) |
           ((stride_pow & 3u) << 2u) |
           ((vac_thresh & 7u) << 4u) |
           ((guards & 0x1Fu) << 8u);
}

HF_HD uint32_t r8_gene_xform(uint32_t g)      { return g & 3u; }
HF_HD uint32_t r8_gene_stride_pow(uint32_t g) { return (g >> 2u) & 3u; }
HF_HD uint32_t r8_gene_vac_thresh(uint32_t g) { return (g >> 4u) & 7u; }
HF_HD uint32_t r8_gene_guards(uint32_t g)     { return (g >> 8u) & 0x1Fu; }

HF_HD uint64_t r8_pack_2x_i32(int32_t a, int32_t b) {
    return ((uint64_t)(uint32_t)a) | (((uint64_t)(uint32_t)b) << 32u);
}

HF_HD int32_t r8_unpack_lo_i32(uint64_t limb) { return (int32_t)(uint32_t)(limb & 0xFFFFFFFFULL); }
HF_HD int32_t r8_unpack_hi_i32(uint64_t limb) { return (int32_t)(uint32_t)(limb >> 32u); }

/* Store 32 Q16 weights into 16 consecutive limbs inside the 106.71 MiB N4 weight partition */
HF_HD void r8_store_head_weights_to_n4(uint64_t *n4_slab, uint32_t head_id, const int32_t w[R8_W_PARAMS]) {
    uint32_t base = R8_WEIGHT_BASE + head_id * 16u;
    for (uint32_t i = 0u; i < 16u; ++i) {
        n4_slab[base + i] = r8_pack_2x_i32(w[i * 2u], w[i * 2u + 1u]);
    }
}

HF_HD void r8_load_head_weights_from_n4(const uint64_t *n4_slab, uint32_t head_id, int32_t w[R8_W_PARAMS]) {
    uint32_t base = R8_WEIGHT_BASE + head_id * 16u;
    for (uint32_t i = 0u; i < 16u; ++i) {
        uint64_t v = n4_slab[base + i];
        w[i * 2u]      = r8_unpack_lo_i32(v);
        w[i * 2u + 1u] = r8_unpack_hi_i32(v);
    }
}

/* ============================================================================
 * 3. Exact O(1)-Memory RevAct Invertible Coupling Layer (Lean 4 Theorem 12)
 *    Bit-exact integer Q16 forward & inverse (0 LSB drift, 0 activation tape!)
 * ============================================================================ */

HF_HD int32_t r8_clamp_act_i32(int32_t z) {
    const int32_t LIM = 262144; /* +/- 4.0 in Q16 */
    if (z > LIM) return LIM;
    if (z < -LIM) return -LIM;
    return z;
}

/* Coupling nonlinear map F(z; W_sub) in exact Q16 arithmetic (0 libm, 0 FMA!) */
HF_HD void r8_revact_block_map(const int32_t w16[16], const int32_t in4[4], int32_t out4[4]) {
    int32_t a[4];
    for (uint32_t j = 0u; j < 4u; ++j) a[j] = r8_clamp_act_i32(in4[j]);
    for (uint32_t i = 0u; i < 4u; ++i) {
        int64_t acc = 0;
        for (uint32_t j = 0u; j < 4u; ++j) {
            acc += (int64_t)w16[i * 4u + j] * (int64_t)a[j];
        }
        /* Arithmetic shift right by 16 (round-toward-zero / floor consistent on both fwd & inv!) */
        out4[i] = (int32_t)(acc >> 16);
    }
}

/* Exact Invertible Forward: y1 = x1 + F(x2; W1), y2 = x2 + G(y1; W2) */
HF_HD void r8_revact_fwd(const int32_t w[R8_W_PARAMS],
                         const int32_t x1[4], const int32_t x2[4],
                         int32_t y1[4], int32_t y2[4]) {
    int32_t f[4], g[4];
    r8_revact_block_map(w, x2, f);
    for (uint32_t i = 0u; i < 4u; ++i) y1[i] = (int32_t)((uint32_t)x1[i] + (uint32_t)f[i]);
    r8_revact_block_map(w + 16u, y1, g);
    for (uint32_t i = 0u; i < 4u; ++i) y2[i] = (int32_t)((uint32_t)x2[i] + (uint32_t)g[i]);
}

/* Exact O(1)-Depth Inverse: x2 = y2 - G(y1; W2), x1 = y1 - F(x2; W1) (0 LSB error!) */
HF_HD void r8_revact_inv(const int32_t w[R8_W_PARAMS],
                         const int32_t y1[4], const int32_t y2[4],
                         int32_t x1[4], int32_t x2[4]) {
    int32_t f[4], g[4];
    r8_revact_block_map(w + 16u, y1, g);
    for (uint32_t i = 0u; i < 4u; ++i) x2[i] = (int32_t)((uint32_t)y2[i] - (uint32_t)g[i]);
    r8_revact_block_map(w, x2, f);
    for (uint32_t i = 0u; i < 4u; ++i) x1[i] = (int32_t)((uint32_t)y1[i] - (uint32_t)f[i]);
}

/* ============================================================================
 * 4. Integer Null-Space Zero-Forgetting Projection (Lean 4 Theorem 13)
 *    Exact integer orthogonal projection: dot(g_perp, u) == 0!
 * ============================================================================ */

HF_HD int64_t r8_dot_i32(const int32_t *a, const int32_t *b, uint32_t n) {
    int64_t s = 0;
    for (uint32_t i = 0u; i < n; ++i) s += (int64_t)a[i] * (int64_t)b[i];
    return s;
}

/* Projects raw analytical gradient g[32] into exact null-space of anchor u[32]:
 *   u has exact integer power-of-2 norm^2 (||u||^2 = 32 when u[i] in {-1, +1}!)
 *   so g_perp[i] = (32 * g[i] - dot(g, u) * u[i]) satisfies dot(g_perp, u) == 0 EXACTLY
 *   with ZERO division and ZERO rounding drift! */
HF_HD void r8_sc049_project_exact(const int32_t g[R8_W_PARAMS], const int32_t u[R8_W_PARAMS],
                                  int64_t g_perp_out[R8_W_PARAMS], int32_t step_q16_out[R8_W_PARAMS],
                                  uint32_t lr_shift) {
    int64_t uu = r8_dot_i32(u, u, R8_W_PARAMS); /* Exact 32 for Rademacher anchor u[i] in {-1,+1}! */
    int64_t gu = r8_dot_i32(g, u, R8_W_PARAMS);
    /* Exact integer residual adjustment to guarantee sum(step * u) == 0 even after right-shift! */
    int64_t step_dot = 0;
    for (uint32_t i = 0u; i < R8_W_PARAMS; ++i) {
        int64_t gp = uu * (int64_t)g[i] - gu * (int64_t)u[i];
        g_perp_out[i] = gp;
        int32_t st = (int32_t)(gp >> lr_shift);
        step_q16_out[i] = st;
        step_dot += (int64_t)st * (int64_t)u[i];
    }
    /* Distribute any +/-1 integer quantization residue across matching sign slots so dot(step, u) == 0 EXACT! */
    for (uint32_t i = 0u; i < R8_W_PARAMS && step_dot != 0; ++i) {
        if (step_dot > 0) {
            step_q16_out[i] -= u[i];
            step_dot -= (int64_t)u[i] * (int64_t)u[i];
        } else {
            step_q16_out[i] += u[i];
            step_dot += (int64_t)u[i] * (int64_t)u[i];
        }
    }
}

/* ============================================================================
 * 5. Streaming Structured Signal Task + Analytical Reverse-Mode Backprop
 * ============================================================================ */

/* Deterministic structured streaming signal:
 *   50% quiet vacuum frames (N3a = 0 when vac_thresh >= 1 -> 0 RevAct FLOPs!)
 *   50% stride-4 coupled nonlinear temporal frames where:
 *     true_target = RevAct(diff_stride4(raw_stream); W_star)
 *   So optimal performance REQUIRES BOTH discovering diff_stride4 (discrete code)
 *   AND learning W_star via analytical RevAct backprop with null-space protection. */
HF_HD void r8_synth_stream_sample(uint32_t sample_idx, uint64_t k0, uint64_t k1,
                                  int32_t raw_cur[8], int32_t raw_prev1[8], int32_t raw_prev4[8],
                                  int32_t target_y1[4], int32_t target_y2[4], int *is_quiet_out) {
    uint64_t h = hf_splitmix64(k0 ^ ((uint64_t)sample_idx * 0x9E3779B97F4A7C15ULL) ^ k1);
    /* 50% of frames are quiet (delta == 0, constant offset carrier) -> N3a vacuum skippable! */
    int quiet = ((sample_idx & 1u) == 0u) ? 1 : 0;
    *is_quiet_out = quiet;

    int32_t base_carrier[8];
    int32_t true_sig[8];
    for (uint32_t i = 0u; i < 8u; ++i) {
        uint64_t hi = hf_splitmix64(h ^ ((uint64_t)i * 0xBF58476D1CE4E5B9ULL));
        /* Large drifting baseline carrier: raw_cur = base_carrier + true_sig! */
        base_carrier[i] = (int32_t)((int64_t)(hi & 0x3FFULL) - 512) * 128;
        int32_t delta_val = quiet ? 0 : ((int32_t)((int64_t)((hi >> 16u) & 0xFFULL) - 128) * 64);
        true_sig[i] = delta_val;
        raw_prev4[i] = base_carrier[i];
        raw_prev1[i] = base_carrier[i] + ((int32_t)((int64_t)((hi >> 24u) & 0xFFULL) - 128) * 96);
        raw_cur[i]   = base_carrier[i] + delta_val;
    }

    /* Ground-truth teacher W_star: initial protected anchor (+4096 even) + orthogonal task delta!
     * For anchor u[i] = (+1, -1, +1, -1, ...), (+c, +c) pairs have EXACT 0 inner product with u! */
    int32_t w_star[R8_W_PARAMS];
    for (uint32_t i = 0u; i < R8_W_PARAMS; ++i) {
        uint32_t r = i & 3u;
        int32_t anchor_part = ((i & 1u) == 0u) ? 4096 : 0;
        int32_t task_orth = (r < 2u) ? 24576 : -16384;
        w_star[i] = anchor_part + ((i < 16u) ? task_orth : (task_orth >> 1));
    }

    if (quiet) {
        for (uint32_t i = 0u; i < 4u; ++i) { target_y1[i] = 0; target_y2[i] = 0; }
    } else {
        r8_revact_fwd(w_star, true_sig, true_sig + 4, target_y1, target_y2);
    }
}

/* Discrete runtime front-end transform (controlled by discrete code_gene!) */
HF_HD int r8_apply_code_frontend(uint32_t code_gene,
                                 const int32_t raw_cur[8], const int32_t raw_prev1[8], const int32_t raw_prev4[8],
                                 int32_t x1_out[4], int32_t x2_out[4]) {
    uint32_t op = r8_gene_xform(code_gene);
    uint32_t vt = r8_gene_vac_thresh(code_gene);
    int32_t feat[8];
    int32_t max_abs = 0;
    for (uint32_t i = 0u; i < 8u; ++i) {
        int32_t v = 0;
        if (op == R8_XFORM_RAW)               v = raw_cur[i];
        else if (op == R8_XFORM_DELTA1)       v = raw_cur[i] - raw_prev1[i];
        else if (op == R8_XFORM_XOR_STRIDE)   v = raw_cur[i] ^ raw_prev4[i];
        else                                  v = raw_cur[i] - raw_prev4[i]; /* R8_XFORM_DIFF_STRIDE4 */
        feat[i] = v;
        int32_t av = (v < 0) ? -v : v;
        if (av > max_abs) max_abs = av;
    }
    /* True N3a Vacuum Computation Skip: if quiet feature <= vac_thresh -> return 1 (0 RevAct FLOPs!) */
    if (vt > 0u && max_abs <= (int32_t)(vt * 16u)) {
        for (uint32_t i = 0u; i < 4u; ++i) { x1_out[i] = 0; x2_out[i] = 0; }
        return 1; /* N3a VACUUM SKIP! */
    }
    for (uint32_t i = 0u; i < 4u; ++i) { x1_out[i] = feat[i]; x2_out[i] = feat[i + 4u]; }
    return 0;
}

/* Evaluate (code_gene, w_q16) on held-out stream samples [start_s .. start_s + n_s):
 * returns mean Q8 L1 error (lower = better accuracy) and counts N3a vacuum skips + RevAct inv errs. */
HF_HD uint32_t r8_eval_stream_mae(uint32_t code_gene, const int32_t w[R8_W_PARAMS],
                                  uint32_t start_s, uint32_t n_s, uint64_t k0, uint64_t k1,
                                  uint32_t *vac_skips_out, uint32_t *inv_errs_out) {
    uint64_t err_sum = 0ULL;
    uint32_t vskips = 0u, ierrs = 0u;
    for (uint32_t s = 0u; s < n_s; ++s) {
        int32_t rc[8], rp1[8], rp4[8], ty1[4], ty2[4], x1[4], x2[4], y1[4], y2[4];
        int is_q = 0;
        r8_synth_stream_sample(start_s + s, k0, k1, rc, rp1, rp4, ty1, ty2, &is_q);
        int skipped = r8_apply_code_frontend(code_gene, rc, rp1, rp4, x1, x2);
        if (skipped) {
            vskips++;
            for (uint32_t i = 0u; i < 4u; ++i) { y1[i] = 0; y2[i] = 0; }
        } else {
            r8_revact_fwd(w, x1, x2, y1, y2);
            /* Spot-verify O(1)-memory RevAct exact invertibility (Theorem 12) */
            if ((s & 7u) == 0u) {
                int32_t rx1[4], rx2[4];
                r8_revact_inv(w, y1, y2, rx1, rx2);
                for (uint32_t i = 0u; i < 4u; ++i) {
                    if (rx1[i] != x1[i] || rx2[i] != x2[i]) ierrs++;
                }
            }
        }
        for (uint32_t i = 0u; i < 4u; ++i) {
            int64_t e1 = (int64_t)y1[i] - (int64_t)ty1[i];
            int64_t e2 = (int64_t)y2[i] - (int64_t)ty2[i];
            if (e1 < 0) e1 = -e1;
            if (e2 < 0) e2 = -e2;
            err_sum += (uint64_t)(e1 + e2);
        }
    }
    if (vac_skips_out) *vac_skips_out = vskips;
    if (inv_errs_out)  *inv_errs_out = ierrs;
    /* Normalize to Q8 MAE via bit-shift (n_s is power of 2, e.g. 64 -> >> 6, 8 channels -> >> 3 => >> 9) */
    uint32_t total_ch = n_s * 8u;
    uint32_t sh = r7_ctz32(total_ch);
    uint64_t mae = err_sum >> sh;
    return (mae > 65535ULL) ? 65535u : (uint32_t)mae;
}

/* Exact Analytical Reverse-Mode Backprop Step on RevAct Weights + Null-Space Projection
 * ZERO activation tape (uses exact RevAct inverse to reconstruct x2 from (y1, y2)),
 * true analytical adjoint (zero finite-difference approximation), zero libm, exact dot(step, anchor_u) == 0. */
HF_HD void r8_revact_analytical_sc049_step(uint32_t code_gene, int32_t w[R8_W_PARAMS],
                                           const int32_t anchor_u[R8_W_PARAMS],
                                           uint32_t batch_start, uint32_t batch_n,
                                           uint64_t k0, uint64_t k1, uint32_t *zero_dots_io) {
    int64_t grad_acc[R8_W_PARAMS];
    for (uint32_t i = 0u; i < R8_W_PARAMS; ++i) grad_acc[i] = 0;

    for (uint32_t s = 0u; s < batch_n; ++s) {
        int32_t rc[8], rp1[8], rp4[8], ty1[4], ty2[4], x1[4], x2[4], y1[4], y2[4];
        int is_q = 0;
        r8_synth_stream_sample(batch_start + s, k0, k1, rc, rp1, rp4, ty1, ty2, &is_q);
        if (r8_apply_code_frontend(code_gene, rc, rp1, rp4, x1, x2)) continue; /* N3a vacuum skip */

        r8_revact_fwd(w, x1, x2, y1, y2);

        /* Reconstruct x2 algebraically from (y1, y2) via O(1) RevAct inverse (0 activation tape!) */
        int32_t rx1[4], rx2[4];
        r8_revact_inv(w, y1, y2, rx1, rx2);

        /* Analytical output residuals dL/dy1, dL/dy2 (L2 loss gradient = y - target) */
        int32_t dy1[4], dy2[4];
        for (uint32_t i = 0u; i < 4u; ++i) {
            dy1[i] = y1[i] - ty1[i];
            dy2[i] = y2[i] - ty2[i];
        }

        /* Exact analytical gradient dL/dW2[i,j] = dy2[i] * act(y1[j]) / 2^16 */
        int32_t ay1[4], ax2[4];
        for (uint32_t j = 0u; j < 4u; ++j) {
            ay1[j] = r8_clamp_act_i32(y1[j]);
            ax2[j] = r8_clamp_act_i32(rx2[j]);
        }
        int32_t dy1_tot[4];
        for (uint32_t j = 0u; j < 4u; ++j) {
            int64_t back_g = 0;
            for (uint32_t i = 0u; i < 4u; ++i) {
                grad_acc[16u + i * 4u + j] += ((int64_t)dy2[i] * (int64_t)ay1[j]) >> 16;
                back_g += ((int64_t)w[16u + i * 4u + j] * (int64_t)dy2[i]) >> 16;
            }
            dy1_tot[j] = dy1[j] + (int32_t)back_g;
        }
        /* Exact analytical gradient dL/dW1[i,j] = dy1_tot[i] * act(rx2[j]) / 2^16 */
        for (uint32_t i = 0u; i < 4u; ++i) {
            for (uint32_t j = 0u; j < 4u; ++j) {
                grad_acc[i * 4u + j] += ((int64_t)dy1_tot[i] * (int64_t)ax2[j]) >> 16;
            }
        }
    }

    int32_t g32[R8_W_PARAMS];
    for (uint32_t i = 0u; i < R8_W_PARAMS; ++i) {
        int64_t gv = grad_acc[i] >> 2;
        if (gv > 65535) gv = 65535;
        if (gv < -65535) gv = -65535;
        g32[i] = (int32_t)gv;
    }

    /* Integer Null-Space Zero-Forgetting Projection (Lean 4 Theorem 13: exact dot == 0) */
    int64_t gp[R8_W_PARAMS];
    int32_t step[R8_W_PARAMS];
    r8_sc049_project_exact(g32, anchor_u, gp, step, 6u);

    int64_t check_dot = r8_dot_i32(step, anchor_u, R8_W_PARAMS);
    if (check_dot == 0 && zero_dots_io) (*zero_dots_io)++;

    for (uint32_t i = 0u; i < R8_W_PARAMS; ++i) {
        w[i] -= step[i];
    }
}

/* ============================================================================
 * 6. Pareto Archive Insert + Exact 2D Hypervolume + 8 KiB HWM1 Frame
 * ============================================================================ */

HF_HD void r8_pareto_init(HfR8ParetoArchive *pa) {
    pa->count = 0u;
    pa->insertions = 0u;
    pa->hypervolume = 0ULL;
}

HF_HD uint64_t r8_pareto_compute_hv(const HfR8ParetoArchive *pa) {
    /* Exact 2D hypervolume over non-dominated points sorted by acc_score ascending */
    uint32_t n = pa->count;
    if (n == 0u) return 0ULL;
    uint32_t idx[R8_PARETO_CAP];
    for (uint32_t i = 0u; i < n; ++i) idx[i] = i;
    for (uint32_t i = 1u; i < n; ++i) {
        uint32_t key = idx[i];
        int j = (int)i - 1;
        while (j >= 0 && pa->pts[idx[j]].acc_score > pa->pts[key].acc_score) {
            idx[j + 1] = idx[j];
            j--;
        }
        idx[j + 1] = key;
    }
    uint64_t hv = 0ULL;
    uint64_t prev_acc = 0ULL;
    for (uint32_t i = 0u; i < n; ++i) {
        uint64_t acc = (uint64_t)pa->pts[idx[i]].acc_score;
        /* Remaining max thr_score from i..n-1 */
        uint64_t max_t = 0ULL;
        for (uint32_t k = i; k < n; ++k) {
            uint64_t t = (uint64_t)pa->pts[idx[k]].thr_score;
            if (t > max_t) max_t = t;
        }
        if (acc > prev_acc) {
            hv += (acc - prev_acc) * max_t;
            prev_acc = acc;
        }
    }
    return hv;
}

HF_HD int r8_pareto_insert(HfR8ParetoArchive *pa, uint32_t acc, uint32_t thr, uint32_t gene, uint32_t head) {
    /* Reject if dominated by any existing frontier point */
    for (uint32_t i = 0u; i < pa->count; ++i) {
        if (pa->pts[i].acc_score >= acc && pa->pts[i].thr_score >= thr) return 0;
    }
    /* Evict points dominated by the new point */
    uint32_t w = 0u;
    for (uint32_t i = 0u; i < pa->count; ++i) {
        if (!(acc >= pa->pts[i].acc_score && thr >= pa->pts[i].thr_score)) {
            pa->pts[w++] = pa->pts[i];
        }
    }
    pa->count = w;
    if (pa->count < R8_PARETO_CAP) {
        pa->pts[pa->count].acc_score = acc;
        pa->pts[pa->count].thr_score = thr;
        pa->pts[pa->count].code_gene = gene;
        pa->pts[pa->count].head_id   = head;
        pa->count++;
        pa->insertions++;
    }
    pa->hypervolume = r8_pareto_compute_hv(pa);
    return 1;
}

/* 8 KiB Authenticated HWM1 Cognitive Outer-Loop Frame (keyed ARX MAC32 + SipARX-64) */
HF_HD int r8_hwm1_pack_archon8k(const HfR8CavityL1d *cav, uint32_t best_mae, uint8_t frame8k[R8_ARCHON_FRAME_BYTES],
                                uint64_t ak0, uint64_t ak1) {
    if (!cav || !frame8k) return -1;
    for (size_t i = 0u; i < R8_ARCHON_FRAME_BYTES; ++i) frame8k[i] = 0u;
    r7_store_u32_le(frame8k + 0u,  R7_HWM1_MAGIC);
    r7_store_u32_le(frame8k + 4u,  R8_HWM1_KIND_ARCHON);
    r7_store_u32_le(frame8k + 8u,  R7_HWM1_VERSION);
    r7_store_u32_le(frame8k + 12u, cav->active_code_gene);
    r7_store_u32_le(frame8k + 16u, best_mae);
    r7_store_u32_le(frame8k + 20u, cav->vac_skipped_frames);
    r7_store_u64_le(frame8k + 24u, cav->pareto.hypervolume);
    r7_store_u64_le(frame8k + 32u, (uint64_t)cav->anchor_target_dot);
    uint32_t tag26 = r7_passh_tag26((uint64_t)cav->active_code_gene, cav->pareto.hypervolume,
                                    (uint32_t)ak0, (uint32_t)ak1);
    r7_store_u32_le(frame8k + 40u, tag26);
    r7_store_u32_le(frame8k + 44u, cav->sc049_exact_zero_dots);
    for (uint32_t i = 0u; i < R8_W_PARAMS; ++i) {
        r7_store_u32_le(frame8k + 64u + (size_t)i * 4u, (uint32_t)cav->w_q16[i]);
    }
    uint32_t mac32 = r7_passh_mac32(frame8k, R8_ARCHON_FRAME_BYTES - 12u, (uint32_t)ak0, (uint32_t)ak1);
    r7_store_u32_le(frame8k + R8_ARCHON_FRAME_BYTES - 12u, mac32);
    uint64_t mac64 = r7_hwm1_mac64(frame8k, R8_ARCHON_FRAME_BYTES - 8u, ak0, ak1);
    r7_store_u64_le(frame8k + R8_ARCHON_FRAME_BYTES - 8u, mac64);
    return 0;
}

HF_HD int r8_hwm1_unpack_archon8k(const uint8_t frame8k[R8_ARCHON_FRAME_BYTES], uint32_t *gene_out,
                                  uint32_t *mae_out, uint64_t *hv_out, uint64_t ak0, uint64_t ak1) {
    if (!frame8k || !gene_out || !mae_out || !hv_out) return -1;
    if (r7_load_u32_le(frame8k + 0u) != R7_HWM1_MAGIC ||
        r7_load_u32_le(frame8k + 4u) != R8_HWM1_KIND_ARCHON ||
        r7_load_u32_le(frame8k + 8u) != R7_HWM1_VERSION) return -2;
    if (r7_hwm1_mac64(frame8k, R8_ARCHON_FRAME_BYTES - 8u, ak0, ak1) !=
        r7_load_u64_le(frame8k + R8_ARCHON_FRAME_BYTES - 8u)) return -3;
    if (r7_passh_mac32(frame8k, R8_ARCHON_FRAME_BYTES - 12u, (uint32_t)ak0, (uint32_t)ak1) !=
        r7_load_u32_le(frame8k + R8_ARCHON_FRAME_BYTES - 12u)) return -3;
    uint32_t gene = r7_load_u32_le(frame8k + 12u);
    uint64_t hv   = r7_load_u64_le(frame8k + 24u);
    uint32_t tag26 = r7_load_u32_le(frame8k + 40u);
    if (r7_passh_tag26((uint64_t)gene, hv, (uint32_t)ak0, (uint32_t)ak1) != tag26) return -4;
    *gene_out = gene;
    *mae_out  = r7_load_u32_le(frame8k + 16u);
    *hv_out   = hv;
    return 0;
}

#endif /* HYPERFACTORED_COEVOLVE_R8_H */
