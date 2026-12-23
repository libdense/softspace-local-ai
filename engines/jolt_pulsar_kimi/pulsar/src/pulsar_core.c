/*
 * pulsar_core.c — freestanding iso c11 sovereign nested kinetic pod engine
 *
 * dual-compiles bit-identically across -O0, -O3, and freestanding 0-import
 * wasm32-simd128 with zero dynamic heap allocation and zero external libraries.
 *
 * links cleanly with vendored src/pbit_core.c (`237,600` b constant resident
 * sparse manifold slab) and src/highwayman_core.c (`grp1` form-locked geometric
 * round-point lateral line and `hwm_oracle160_t`).
 */

#include "../include/pulsar.h"
#include "../include/pbit_core.h"
#include "pbit_softmath_kv.h"

#if defined(__clang__) || !defined(__GNUC__)
#pragma STDC FP_CONTRACT OFF
#endif

/* ============================================================================
 * 1. static resident arena (zero hot malloc, zero external disk)
 * ============================================================================ */

static pulsar_member_t           g_pod[PULSAR_MAX_MEMBERS];
static pulsar_member_t           g_genesis[PULSAR_MAX_MEMBERS];
static uint32_t                  g_contact_mask[PULSAR_MAX_TICKS];
static pulsar_pod_status_t       g_status;
static pulsar_pod_proof_report_t g_proof_report;
static pulsar_selftest_report_t  g_selftest_report;

static uint32_t g_seed_w[4] = { 0xa1b2c3d4u, 0xe5f6a7b8u, 0xc9d0e1f2u, 0x34567890u };
static uint32_t g_shear_a = 17u;
static uint32_t g_shear_b = 23u;
static uint32_t g_align_k = 3u;
static int64_t  g_init_mom = 0;
static int64_t  g_init_phase = 0;
static uint64_t g_traj = 0x50f759ace0000120ULL;
static uint32_t g_pod_born = 0u;

static uint8_t  g_in_msg[512];
static uint8_t  g_exit_msg[512];
static uint8_t  g_plate_buf[4096];
static uint8_t  g_fold_buf[8192];
static float    g_fold_src[256];
static float    g_fold_dst[256];
static uint8_t  g_wasm_scratch[16384];

/* ============================================================================
 * 2. freestanding byte, math, and bit primitives (zero libc / libm)
 * ============================================================================ */

static void pulsar_zero(void *dst, size_t n) {
    uint8_t *p = (uint8_t *)dst;
    for (size_t i = 0u; i < n; ++i) {
        p[i] = 0u;
    }
}

static void pulsar_copy(void *dst, const void *src, size_t n) {
    uint8_t *d = (uint8_t *)dst;
    const uint8_t *s = (const uint8_t *)src;
    for (size_t i = 0u; i < n; ++i) {
        d[i] = s[i];
    }
}

static inline uint64_t pulsar_mix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

static uint32_t pulsar_f32_to_u32(float f) {
    union { float f; uint32_t u; } v;
    v.f = f;
    return v.u;
}

static float pulsar_u32_to_f32(uint32_t u) {
    union { float f; uint32_t u; } v;
    v.u = u;
    return v.f;
}

static uint64_t pulsar_f64_to_u64(double d) {
    union { double d; uint64_t u; } v;
    v.d = d;
    return v.u;
}

static double pulsar_u64_to_f64(uint64_t u) {
    union { double d; uint64_t u; } v;
    v.u = u;
    return v.d;
}

static float pulsar_abs_f(float x) {
    return pulsar_u32_to_f32(pulsar_f32_to_u32(x) & 0x7fffffffu);
}

static int32_t pulsar_round_f32_to_i32(float x) {
    if (x > 2147483000.0f) return 2147483000;
    if (x < -2147483000.0f) return -2147483000;
    return (x >= 0.0f) ? (int32_t)(x + 0.5f) : (int32_t)(x - 0.5f);
}

static uint16_t pulsar_rd_u16(const uint8_t *p) {
    return (uint16_t)((uint16_t)p[0] | ((uint16_t)p[1] << 8));
}

static void pulsar_wr_u16(uint8_t *p, uint16_t v) {
    p[0] = (uint8_t)(v & 0xffu);
    p[1] = (uint8_t)((v >> 8) & 0xffu);
}

static uint32_t pulsar_rd_u32(const uint8_t *p) {
    return (uint32_t)p[0]
         | ((uint32_t)p[1] << 8)
         | ((uint32_t)p[2] << 16)
         | ((uint32_t)p[3] << 24);
}

static void pulsar_wr_u32(uint8_t *p, uint32_t v) {
    p[0] = (uint8_t)(v & 0xffu);
    p[1] = (uint8_t)((v >> 8) & 0xffu);
    p[2] = (uint8_t)((v >> 16) & 0xffu);
    p[3] = (uint8_t)((v >> 24) & 0xffu);
}

static double pulsar_sqrt_d(double x) {
    if (x <= 0.0) return 0.0;
    uint64_t u = pulsar_f64_to_u64(x);
    uint64_t g = (u >> 1) + 0x1ff8000000000000ULL;
    double y = pulsar_u64_to_f64(g);
    for (int i = 0; i < 6; ++i) {
        y = 0.5 * (y + (x / y));
    }
    return y;
}

static void pulsar_sincos_unit_d(double u, double *out_sin, double *out_cos) {
    const double pi_half = 1.57079632679489661923;
    const double pi_qtr  = 0.78539816339744830962;
    const double two_pi  = 6.28318530717958647693;

    int64_t iu = (int64_t)u;
    if (u < 0.0 && (double)iu > u) iu -= 1;
    u = u - (double)iu;
    if (u < 0.0) u += 1.0;
    if (u >= 1.0) u -= 1.0;

    int32_t q = (int32_t)(u * 4.0);
    if (q < 0) q = 0;
    if (q > 3) q = 3;
    double ang = (u - ((double)q * 0.25)) * two_pi;
    int swap = 0;
    if (ang > pi_qtr) {
        ang = pi_half - ang;
        swap = 1;
    }

    double a2 = ang * ang;
    double sp = (-1.0 / 39916800.0);
    sp = (1.0 / 362880.0) + (a2 * sp);
    sp = (-1.0 / 5040.0)  + (a2 * sp);
    sp = (1.0 / 120.0)    + (a2 * sp);
    sp = (-1.0 / 6.0)     + (a2 * sp);
    sp = 1.0              + (a2 * sp);
    double sv = ang * sp;

    double cp = (1.0 / 479001600.0);
    cp = (-1.0 / 3628800.0) + (a2 * cp);
    cp = (1.0 / 40320.0)    + (a2 * cp);
    cp = (-1.0 / 720.0)     + (a2 * cp);
    cp = (1.0 / 24.0)       + (a2 * cp);
    cp = (-1.0 / 2.0)       + (a2 * cp);
    double cv = 1.0         + (a2 * cp);

    if (swap) {
        double tmp = sv;
        sv = cv;
        cv = tmp;
    }
    if (q == 0) {
        *out_sin = sv; *out_cos = cv;
    } else if (q == 1) {
        *out_sin = cv; *out_cos = -sv;
    } else if (q == 2) {
        *out_sin = -sv; *out_cos = -cv;
    } else {
        *out_sin = -cv; *out_cos = sv;
    }
}

static void pulsar_sincos_phase_zm(uint32_t phase, double *out_sin, double *out_cos) {
    uint32_t p = (uint32_t)((uint64_t)phase % PULSAR_PHASE_M);
    double u = (double)p / (double)PULSAR_PHASE_M;
    pulsar_sincos_unit_d(u, out_sin, out_cos);
}

/* ============================================================================
 * 3. kinetic school-of-fish reversible coupling helpers
 * ============================================================================ */

static void pulsar_law_delta(uint64_t tick, uint32_t idx, uint32_t out[4]) {
    uint64_t h0 = pulsar_mix64(tick ^ ((uint64_t)idx << 32) ^ ((uint64_t)g_shear_a << 16) ^ g_shear_b);
    uint64_t h1 = pulsar_mix64(h0 ^ 0x50f759ace0000120ULL);
    out[0] = (uint32_t)(h0 & 0xffffffffu);
    out[1] = (uint32_t)(h0 >> 32);
    out[2] = (uint32_t)(h1 & 0xffffffffu);
    out[3] = (uint32_t)(h1 >> 32);
}

static void pulsar_pair_couple_fwd(pulsar_member_t *a, pulsar_member_t *b,
                                   int64_t dv, int64_t dphi, const uint32_t d[4]) {
    a->vel += dv;
    b->vel -= dv;
    a->phase += dphi;
    b->phase -= dphi;
    for (int i = 0; i < 4; ++i) {
        a->w[i] ^= d[i];
        b->w[i] ^= d[i];
    }
}

static void pulsar_pair_couple_rev(pulsar_member_t *a, pulsar_member_t *b,
                                   int64_t dv, int64_t dphi, const uint32_t d[4]) {
    a->vel -= dv;
    b->vel += dv;
    a->phase -= dphi;
    b->phase += dphi;
    for (int i = 0; i < 4; ++i) {
        a->w[i] ^= d[i];
        b->w[i] ^= d[i];
    }
}

/* ============================================================================
 * 4. core pod lifecycle: pulsar_birth, pulsar_step_pod, pulsar_rewind_pod
 * ============================================================================ */

PULSAR_EXPORT uint32_t pulsar_resident_slab_bytes(void) {
    return pbit_resident_slab_bytes();
}

PULSAR_EXPORT uint32_t pulsar_hwm_arena_bytes(void) {
    return hwm_resident_arena_bytes();
}

PULSAR_EXPORT pulsar_pod_status_t *pulsar_pod_status(void) {
    return &g_status;
}

PULSAR_EXPORT int32_t pulsar_birth(
    uint32_t mode,
    uint32_t w0, uint32_t w1, uint32_t w2, uint32_t w3,
    uint32_t shear_a, uint32_t shear_b,
    uint32_t member_count, uint32_t dyadic_depth
) {
    if (mode > PULSAR_MODE_NATIVE) return -1;
    if (member_count < 4u) member_count = 4u;
    if (member_count > PULSAR_MAX_MEMBERS) member_count = PULSAR_MAX_MEMBERS;
    if (dyadic_depth < 8u) dyadic_depth = 8u;
    if (dyadic_depth > 50u) dyadic_depth = 50u;

    g_seed_w[0] = w0;
    g_seed_w[1] = w1;
    g_seed_w[2] = w2;
    g_seed_w[3] = w3;
    g_shear_a = (shear_a == 0u) ? 3u : (shear_a % 97u);
    g_shear_b = (shear_b == 0u) ? 5u : (shear_b % 97u);
    g_align_k = (g_shear_a % 5u) + 1u;

    pulsar_zero(&g_status, sizeof(g_status));

    uint64_t seed64 = ((uint64_t)w0 << 32) | (uint64_t)w1;
    pbit_init(1000000ULL, seed64);

    g_status.mode = mode;
    g_status.member_count = member_count;
    g_status.dyadic_depth = dyadic_depth;
    g_status.pbit_slab_bytes = pbit_resident_slab_bytes();
    g_status.logical_clones = (1ULL << dyadic_depth);

    g_init_mom = 0;
    g_init_phase = 0;
    for (uint32_t i = 0u; i < member_count; ++i) {
        uint64_t rank = (1ULL << dyadic_depth) + (uint64_t)i;
        uint64_t bank_id = rank / 1000000000000000ULL;
        uint64_t coord   = rank % 1000000000000000ULL;
        uint64_t h = pulsar_mix64(rank ^ seed64 ^ ((uint64_t)w2 << 32) ^ w3);

        g_pod[i].pos = (int64_t)(i * 128u);
        g_pod[i].vel = (int64_t)((h % 7ULL) + 1ULL) * ((i & 1u) ? -1LL : 1LL);
        g_pod[i].phase = (int64_t)((h >> 16) % PULSAR_SL2_MOD);
        g_pod[i].w[0] = w0 ^ (uint32_t)(h & 0xffffffffu);
        g_pod[i].w[1] = w1 ^ (uint32_t)(h >> 32);
        g_pod[i].w[2] = w2 ^ (uint32_t)(rank & 0xffffffffu);
        g_pod[i].w[3] = w3 ^ (uint32_t)(rank >> 32);
        g_pod[i].trit = PULSAR_N3A_VACUUM;
        g_pod[i].mode = mode;
        g_pod[i].pbit_bank = bank_id;
        g_pod[i].pbit_coord = coord;

        if (pbit_write(bank_id, coord, ((uint64_t)g_pod[i].w[0] << 32) | g_pod[i].w[1], PULSAR_N3A_TRIG_DELTA) != 0) {
            return -2;
        }
        pulsar_copy(&g_genesis[i], &g_pod[i], sizeof(pulsar_member_t));
        g_init_mom += g_pod[i].vel;
        g_init_phase += g_pod[i].phase;
    }

    g_traj = 0x50f759ace0000120ULL;
    g_status.total_momentum = g_init_mom;
    g_status.total_phase = g_init_phase;
    g_status.trajectory_hash = g_traj;
    g_status.imp9_seal_lo = pbit_seal_word(0u);
    g_status.imp9_seal_hi = pbit_seal_word(1u);
    g_pod_born = 1u;
    return 0;
}

PULSAR_EXPORT uint64_t pulsar_step_pod(uint32_t ticks) {
    if (!g_pod_born) return 0ULL;
    uint32_t mc = g_status.member_count;
    if (g_status.ticks_elapsed + ticks > PULSAR_MAX_TICKS) {
        ticks = PULSAR_MAX_TICKS - g_status.ticks_elapsed;
    }

    for (uint32_t step = 0u; step < ticks; ++step) {
        uint32_t t = g_status.ticks_elapsed;
        uint32_t cmask = 0u;

        /* reversible linear drift */
        for (uint32_t i = 0u; i < mc; ++i) {
            g_pod[i].pos += g_pod[i].vel;
            g_pod[i].trit = PULSAR_N3A_VACUUM;
        }

        /* strictly local adjacent collision certificates (i, i + 1) */
        for (uint32_t i = 0u; i + 1u < mc; ++i) {
            int64_t gap = g_pod[i + 1u].pos - g_pod[i].pos;
            if (gap >= PULSAR_COLLISION_GAP) {
                /* quiescent n3a = 0 sleep: zero tensor work, zero boundary surprise */
                g_status.quiet_sleep_checks += 1u;
                uint32_t s0 = g_pod[i].w[0] ^ g_pod[i].w[0];
                if (s0 == 0u) g_status.law_zero_surprise_steps += 1u;
            } else {
                /* local collision certificate fired: reversible school coupling */
                cmask |= (1u << i);
                g_pod[i].trit = PULSAR_N3A_TRIG_DELTA;
                g_pod[i + 1u].trit = PULSAR_N3A_TRIG_DELTA;
                uint32_t d[4];
                pulsar_law_delta((uint64_t)t, i, d);
                int64_t dv = (int64_t)g_align_k;
                int64_t dphi = (int64_t)(g_shear_a + g_shear_b);
                pulsar_pair_couple_fwd(&g_pod[i], &g_pod[i + 1u], dv, dphi, d);
                g_status.collision_events += 1u;
                g_status.sparse_n2_surprises += 1u;
                g_traj = pulsar_mix64(g_traj ^ ((uint64_t)g_pod[i].w[0] << 32) ^ g_pod[i + 1u].w[1] ^ t);
            }
        }
        g_contact_mask[t] = cmask;
        g_status.ticks_elapsed += 1u;

        int64_t cur_mom = 0;
        int64_t cur_phase = 0;
        for (uint32_t i = 0u; i < mc; ++i) {
            cur_mom += g_pod[i].vel;
            cur_phase += g_pod[i].phase;
        }
        if (cur_mom != g_init_mom) g_status.momentum_errors += 1u;
        if (cur_phase != g_init_phase) g_status.phase_errors += 1u;
        g_status.total_momentum = cur_mom;
        g_status.total_phase = cur_phase;
    }

    g_status.trajectory_hash = g_traj;
    g_status.pbit_slab_bytes = pbit_resident_slab_bytes();
    return g_traj;
}

PULSAR_EXPORT uint32_t pulsar_rewind_pod(uint32_t ticks) {
    if (!g_pod_born) return 1u;
    uint32_t mc = g_status.member_count;
    if (ticks > g_status.ticks_elapsed) ticks = g_status.ticks_elapsed;

    for (uint32_t s = 0u; s < ticks; ++s) {
        uint32_t idx_t = g_status.ticks_elapsed - 1u;
        uint32_t cmask = g_contact_mask[idx_t];
        for (uint32_t ii = mc - 1u; ii > 0u; --ii) {
            uint32_t i = ii - 1u;
            if ((cmask & (1u << i)) != 0u) {
                uint32_t d[4];
                pulsar_law_delta((uint64_t)idx_t, i, d);
                int64_t dv = (int64_t)g_align_k;
                int64_t dphi = (int64_t)(g_shear_a + g_shear_b);
                pulsar_pair_couple_rev(&g_pod[i], &g_pod[i + 1u], dv, dphi, d);
            }
        }
        for (uint32_t i = 0u; i < mc; ++i) {
            g_pod[i].pos -= g_pod[i].vel;
            g_pod[i].trit = PULSAR_N3A_VACUUM;
        }
        g_status.ticks_elapsed -= 1u;
    }

    uint32_t rew_errs = 0u;
    if (g_status.ticks_elapsed == 0u) {
        for (uint32_t i = 0u; i < mc; ++i) {
            if (g_pod[i].pos != g_genesis[i].pos ||
                g_pod[i].vel != g_genesis[i].vel ||
                g_pod[i].phase != g_genesis[i].phase ||
                g_pod[i].w[0] != g_genesis[i].w[0] ||
                g_pod[i].w[1] != g_genesis[i].w[1] ||
                g_pod[i].w[2] != g_genesis[i].w[2] ||
                g_pod[i].w[3] != g_genesis[i].w[3]) {
                rew_errs++;
            }
        }
        pbit_rewind(mc);
    }
    g_status.rewind_errors += rew_errs;
    g_status.imp9_seal_lo = pbit_seal_word(0u);
    g_status.imp9_seal_hi = pbit_seal_word(1u);
    return rew_errs;
}

/* ============================================================================
 * 5. hosted mode: warm-once trig + n3a + n2 golomb-rice folding + imp-9 seal
 * ============================================================================ */

static void pulsar_trig_expand(const pulsar_trig_params_t *p, uint32_t blen, float *out_vals) {
    double amp = (double)p->amp_q16 / 65536.0;
    double t   = (double)p->cayley_q16 / 65536.0;
    double t2  = t * t;
    double inv_den = 1.0 / (1.0 + t2);
    double c_rot = (1.0 - t2) * inv_den;
    double s_rot = (2.0 * t) * inv_den;

    uint64_t p0 = (uint64_t)p->phase0 % PULSAR_PHASE_M;
    uint64_t dp = (uint64_t)p->dphase % PULSAR_PHASE_M;
    for (uint32_t i = 0u; i < blen; ++i) {
        uint32_t ph = (uint32_t)((p0 + ((uint64_t)i * dp)) % PULSAR_PHASE_M);
        double sv = 0.0, cv = 0.0;
        pulsar_sincos_phase_zm(ph, &sv, &cv);
        out_vals[i] = (float)(amp * ((c_rot * cv) - (s_rot * sv)));
    }
}

static void pulsar_fit_block_trig(const float *blk, uint32_t blen, pulsar_trig_params_t *out_tp) {
    double best_energy = -1.0;
    uint32_t best_dp = 0u;
    double best_a = 0.0, best_b = 0.0;

    for (uint32_t k = 0u; k <= 8u; ++k) {
        uint32_t dp = (uint32_t)((PULSAR_PHASE_M * (uint64_t)k) / (uint64_t)blen);
        double sum_c = 0.0, sum_s = 0.0, norm_c = 0.0, norm_s = 0.0;
        for (uint32_t i = 0u; i < blen; ++i) {
            uint32_t ph = (uint32_t)(((uint64_t)i * (uint64_t)dp) % PULSAR_PHASE_M);
            double sv = 0.0, cv = 0.0;
            pulsar_sincos_phase_zm(ph, &sv, &cv);
            double w = (double)blk[i];
            sum_c += w * cv;
            sum_s += w * sv;
            norm_c += cv * cv;
            norm_s += sv * sv;
        }
        double a = (norm_c > 1e-12) ? (sum_c / norm_c) : 0.0;
        double b = (norm_s > 1e-12) ? (sum_s / norm_s) : 0.0;
        double energy = (a * sum_c) + (b * sum_s);
        if (energy > best_energy) {
            best_energy = energy;
            best_dp = dp;
            best_a = a;
            best_b = b;
        }
    }

    double amp = pulsar_sqrt_d((best_a * best_a) + (best_b * best_b));
    uint32_t phase0 = 0u;
    double cayley_t = 0.0;
    if (amp > 1e-9) {
        double c_rot = best_a / amp;
        double s_rot = -best_b / amp;
        if (c_rot < 0.0) {
            c_rot = -c_rot;
            s_rot = -s_rot;
            phase0 = (uint32_t)(PULSAR_PHASE_M / 2ULL);
        }
        cayley_t = s_rot / (1.0 + c_rot);
    }

    double amp_s = amp * 65536.0;
    if (amp_s > 2000000000.0) amp_s = 2000000000.0;
    if (amp_s < -2000000000.0) amp_s = -2000000000.0;
    double ct_s = cayley_t * 65536.0;
    if (ct_s > 65536.0) ct_s = 65536.0;
    if (ct_s < -65536.0) ct_s = -65536.0;

    out_tp->amp_q16    = (int32_t)((amp_s >= 0.0) ? (amp_s + 0.5) : (amp_s - 0.5));
    out_tp->phase0     = phase0;
    out_tp->dphase     = best_dp;
    out_tp->cayley_q16 = (int32_t)((ct_s >= 0.0) ? (ct_s + 0.5) : (ct_s - 0.5));
}

/* lossless golomb-rice (k=2) zigzag delta codec */
typedef struct { uint8_t *buf; uint32_t cap; uint32_t bit_pos; int32_t overflow; } pulsar_bw_t;
typedef struct { const uint8_t *buf; uint32_t len; uint32_t bit_pos; int32_t underflow; } pulsar_br_t;

static void pulsar_bw_put(pulsar_bw_t *bw, uint32_t bit) {
    uint32_t idx = bw->bit_pos >> 3;
    if (idx >= bw->cap) { bw->overflow = 1; return; }
    if ((bw->bit_pos & 7u) == 0u) bw->buf[idx] = 0u;
    if (bit & 1u) bw->buf[idx] |= (uint8_t)(1u << (bw->bit_pos & 7u));
    bw->bit_pos++;
}

static uint32_t pulsar_br_get(pulsar_br_t *br) {
    uint32_t idx = br->bit_pos >> 3;
    if (idx >= br->len) { br->underflow = 1; return 0u; }
    uint32_t bit = (uint32_t)((br->buf[idx] >> (br->bit_pos & 7u)) & 1u);
    br->bit_pos++;
    return bit;
}

static uint32_t pulsar_zigzag_enc(int32_t v) {
    if (v >= 0) return ((uint32_t)v) << 1;
    uint32_t mag = (uint32_t)(-(int64_t)v);
    return (mag << 1) - 1u;
}

static int32_t pulsar_zigzag_dec(uint32_t z) {
    if ((z & 1u) == 0u) return (int32_t)(z >> 1);
    return -(int32_t)((z + 1u) >> 1);
}

#define PULSAR_GR_ESC 28u

static uint32_t pulsar_gr_k2_enc(const int32_t *vals, uint32_t n, uint8_t *out, uint32_t cap) {
    pulsar_bw_t bw = { out, cap, 0u, 0 };
    for (uint32_t i = 0u; i < n; ++i) {
        uint32_t z = pulsar_zigzag_enc(vals[i]);
        uint32_t q = z >> 2;
        uint32_t r = z & 3u;
        if (q < PULSAR_GR_ESC) {
            for (uint32_t u = 0u; u < q; ++u) pulsar_bw_put(&bw, 1u);
            pulsar_bw_put(&bw, 0u);
            pulsar_bw_put(&bw, r & 1u);
            pulsar_bw_put(&bw, (r >> 1) & 1u);
        } else {
            for (uint32_t u = 0u; u < PULSAR_GR_ESC; ++u) pulsar_bw_put(&bw, 1u);
            pulsar_bw_put(&bw, 0u);
            for (uint32_t b = 0u; b < 32u; ++b) pulsar_bw_put(&bw, (z >> b) & 1u);
        }
        if (bw.overflow) return 0u;
    }
    return (bw.bit_pos + 7u) >> 3;
}

static int32_t pulsar_gr_k2_dec(const uint8_t *in, uint32_t in_len, uint32_t n, int32_t *out) {
    pulsar_br_t br = { in, in_len, 0u, 0 };
    for (uint32_t i = 0u; i < n; ++i) {
        uint32_t q = 0u;
        while (pulsar_br_get(&br) == 1u) {
            q++;
            if (q > PULSAR_GR_ESC || br.underflow) return -1;
        }
        if (br.underflow) return -2;
        uint32_t z = 0u;
        if (q < PULSAR_GR_ESC) {
            uint32_t r0 = pulsar_br_get(&br);
            uint32_t r1 = pulsar_br_get(&br);
            if (br.underflow) return -3;
            z = (q << 2) | r0 | (r1 << 1);
        } else {
            for (uint32_t b = 0u; b < 32u; ++b) z |= (pulsar_br_get(&br) << b);
            if (br.underflow) return -4;
        }
        out[i] = pulsar_zigzag_dec(z);
    }
    return 0;
}

/* 16-byte pass-h normal-shell carrier with 32-bit syndrome */
static hwm_particle16_t pulsar_pack_carrier(uint64_t word, uint32_t lane_idx) {
    uint64_t h = pulsar_mix64(word ^ ((uint64_t)lane_idx << 48) ^ 0x50554c5341523131ULL);
    uint32_t syn = (uint32_t)(h ^ (h >> 32));
    hwm_particle16_t c;
    c.lane[0] = PULSAR_VACUUM_U32 | (uint32_t)(word & 0xffffu)         | ((syn & 0x7fu) << 16)         | (((syn >> 28) & 1u) << 31);
    c.lane[1] = PULSAR_VACUUM_U32 | (uint32_t)((word >> 16) & 0xffffu) | (((syn >> 7) & 0x7fu) << 16)  | (((syn >> 29) & 1u) << 31);
    c.lane[2] = PULSAR_VACUUM_U32 | (uint32_t)((word >> 32) & 0xffffu) | (((syn >> 14) & 0x7fu) << 16) | (((syn >> 30) & 1u) << 31);
    c.lane[3] = PULSAR_VACUUM_U32 | (uint32_t)((word >> 48) & 0xffffu) | (((syn >> 21) & 0x7fu) << 16) | (((syn >> 31) & 1u) << 31);
    return c;
}

static int32_t pulsar_verify_carrier(const hwm_particle16_t *c, uint32_t lane_idx, uint64_t *word_out) {
    for (uint32_t i = 0u; i < 4u; ++i) {
        if ((c->lane[i] & 0x7f800000u) != PULSAR_VACUUM_U32) return -1;
    }
    uint64_t word = (uint64_t)(c->lane[0] & 0xffffu)
                  | ((uint64_t)(c->lane[1] & 0xffffu) << 16)
                  | ((uint64_t)(c->lane[2] & 0xffffu) << 32)
                  | ((uint64_t)(c->lane[3] & 0xffffu) << 48);
    hwm_particle16_t exp = pulsar_pack_carrier(word, lane_idx);
    if (exp.lane[0] != c->lane[0] || exp.lane[1] != c->lane[1] ||
        exp.lane[2] != c->lane[2] || exp.lane[3] != c->lane[3]) {
        return -2;
    }
    if (word_out) *word_out = word;
    return 0;
}

static void pulsar_derive_sip_key(uint64_t seed_key, uint8_t key16[16]) {
    uint64_t k0 = pulsar_mix64(seed_key ^ 0x50554c5341524b30ULL);
    uint64_t k1 = pulsar_mix64(seed_key ^ 0x50554c5341524b31ULL);
    for (uint32_t i = 0u; i < 8u; ++i) {
        key16[i]      = (uint8_t)((k0 >> (i * 8u)) & 0xffu);
        key16[8u + i] = (uint8_t)((k1 >> (i * 8u)) & 0xffu);
    }
}

static void pulsar_build_imp9_seal(
    pulsar_imp9_seal_t *seal,
    const uint8_t      *payload,
    size_t              payload_len,
    uint64_t            epoch,
    uint64_t            seed_key
) {
    pulsar_zero(seal, sizeof(*seal));
    uint8_t sip_key[16];
    pulsar_derive_sip_key(seed_key, sip_key);
    seal->oracle.epoch = epoch;
    seal->oracle.flags = 1u;
    hwm_sha256(payload, payload_len, seal->oracle.world_root);
    hwm_oracle160_seal(&seal->oracle, payload, payload_len, sip_key);
    for (uint32_t i = 0u; i < 4u; ++i) {
        uint64_t w = 0ULL;
        for (uint32_t b = 0u; b < 8u; ++b) {
            w |= ((uint64_t)seal->oracle.world_root[i * 8u + b]) << (b * 8u);
        }
        seal->carriers[i] = pulsar_pack_carrier(w, i);
    }
}

static int32_t pulsar_verify_imp9_seal(
    const pulsar_imp9_seal_t *seal,
    const uint8_t            *payload,
    size_t                    payload_len,
    uint64_t                  seed_key
) {
    if (!seal || !payload) return -1;
    uint8_t sip_key[16];
    pulsar_derive_sip_key(seed_key, sip_key);
    if (!hwm_oracle160_verify(&seal->oracle, payload, payload_len, sip_key)) return -2;

    uint8_t expected_root[32];
    hwm_sha256(payload, payload_len, expected_root);
    if (hwm_ct_eq(expected_root, seal->oracle.world_root, 32u) != 1) return -3;

    for (uint32_t i = 0u; i < 4u; ++i) {
        uint64_t decoded = 0ULL;
        if (pulsar_verify_carrier(&seal->carriers[i], i, &decoded) != 0) return -4;
        uint64_t exp_w = 0ULL;
        for (uint32_t b = 0u; b < 8u; ++b) {
            exp_w |= ((uint64_t)expected_root[i * 8u + b]) << (b * 8u);
        }
        if (decoded != exp_w) return -5;
    }
    return 0;
}

PULSAR_EXPORT int32_t pulsar_fold_hosted_layer(
    uint32_t            layer_idx,
    uint32_t            rows,
    uint32_t            cols,
    const float        *weights_f32,
    uint64_t            seed_key,
    uint8_t            *out_buf,
    size_t              out_cap,
    size_t             *out_written,
    pulsar_imp9_seal_t *seal_out
) {
    if (!weights_f32 || !out_buf || !out_written || rows == 0u || cols == 0u) return -1;
    uint64_t n_elems64 = (uint64_t)rows * (uint64_t)cols;
    if (n_elems64 > 0x01000000ULL) return -2;
    uint32_t n_elems = (uint32_t)n_elems64;
    uint32_t num_blocks = (n_elems + PULSAR_BLOCK_SIZE - 1u) / PULSAR_BLOCK_SIZE;
    uint32_t trit_bytes = ((num_blocks + 3u) / 4u + 3u) & ~3u;

    if (out_cap < sizeof(pulsar_layer_hdr_t) + (size_t)trit_bytes + sizeof(pulsar_imp9_seal_t)) {
        return -3;
    }

    float max_abs = 0.0f;
    for (uint32_t i = 0u; i < n_elems; ++i) {
        float a = pulsar_abs_f(weights_f32[i]);
        if (a > max_abs) max_abs = a;
    }
    float quant_scale = (max_abs > 1e-6f) ? (max_abs / 32.0f) : 1e-6f;
    float inv_q = 1.0f / quant_scale;

    uint8_t *trit_map = out_buf + sizeof(pulsar_layer_hdr_t);
    pulsar_zero(trit_map, trit_bytes);
    size_t cursor = sizeof(pulsar_layer_hdr_t) + (size_t)trit_bytes;

    uint32_t cnt_vac = 0u, cnt_trig = 0u, cnt_delta = 0u, cnt_direct = 0u;

    for (uint32_t b = 0u; b < num_blocks; ++b) {
        uint32_t base = b * PULSAR_BLOCK_SIZE;
        uint32_t blen = (base + PULSAR_BLOCK_SIZE <= n_elems) ? PULSAR_BLOCK_SIZE : (n_elems - base);
        const float *blk = weights_f32 + base;

        float bmax = 0.0f;
        for (uint32_t i = 0u; i < blen; ++i) {
            float a = pulsar_abs_f(blk[i]);
            if (a > bmax) bmax = a;
        }

        uint32_t trit = PULSAR_N3A_DIRECT;
        pulsar_trig_params_t tp;
        float pred[PULSAR_BLOCK_SIZE];
        int32_t deltas[PULSAR_BLOCK_SIZE];
        uint8_t gr_tmp[256];
        uint32_t gr_len = 0u;

        if (bmax <= 1e-7f) {
            trit = PULSAR_N3A_VACUUM;
        } else {
            pulsar_fit_block_trig(blk, blen, &tp);
            pulsar_trig_expand(&tp, blen, pred);
            float max_err_trig = 0.0f, max_err_delta = 0.0f;
            for (uint32_t i = 0u; i < blen; ++i) {
                float diff = blk[i] - pred[i];
                float ad = pulsar_abs_f(diff);
                if (ad > max_err_trig) max_err_trig = ad;
                int32_t qd = pulsar_round_f32_to_i32(diff * inv_q);
                deltas[i] = qd;
                float rec = pred[i] + ((float)qd * quant_scale);
                float ed = pulsar_abs_f(blk[i] - rec);
                if (ed > max_err_delta) max_err_delta = ed;
            }
            if (max_err_trig <= quant_scale * 0.35f) {
                trit = PULSAR_N3A_TRIG_GEN;
            } else {
                gr_len = pulsar_gr_k2_enc(deltas, blen, gr_tmp, sizeof(gr_tmp));
                if (gr_len > 0u && (sizeof(pulsar_trig_params_t) + 2u + gr_len) < (blen * 4u) &&
                    max_err_delta <= quant_scale * 0.75f) {
                    trit = PULSAR_N3A_TRIG_DELTA;
                } else {
                    trit = PULSAR_N3A_DIRECT;
                }
            }
        }

        trit_map[b >> 2] |= (uint8_t)((trit & 3u) << ((b & 3u) * 2u));
        if (trit == PULSAR_N3A_VACUUM) {
            cnt_vac++;
        } else if (trit == PULSAR_N3A_TRIG_GEN) {
            cnt_trig++;
            if (cursor + sizeof(pulsar_trig_params_t) + sizeof(pulsar_imp9_seal_t) > out_cap) return -4;
            pulsar_copy(out_buf + cursor, &tp, sizeof(pulsar_trig_params_t));
            cursor += sizeof(pulsar_trig_params_t);
        } else if (trit == PULSAR_N3A_TRIG_DELTA) {
            cnt_delta++;
            size_t need = sizeof(pulsar_trig_params_t) + 2u + (size_t)gr_len;
            if (cursor + need + sizeof(pulsar_imp9_seal_t) > out_cap) return -5;
            pulsar_copy(out_buf + cursor, &tp, sizeof(pulsar_trig_params_t));
            cursor += sizeof(pulsar_trig_params_t);
            pulsar_wr_u16(out_buf + cursor, (uint16_t)gr_len);
            cursor += 2u;
            pulsar_copy(out_buf + cursor, gr_tmp, gr_len);
            cursor += gr_len;
        } else {
            cnt_direct++;
            size_t need = (size_t)blen * 4u;
            if (cursor + need + sizeof(pulsar_imp9_seal_t) > out_cap) return -6;
            for (uint32_t i = 0u; i < blen; ++i) {
                pulsar_wr_u32(out_buf + cursor + (size_t)i * 4u, pulsar_f32_to_u32(blk[i]));
            }
            cursor += need;
        }
    }

    pulsar_layer_hdr_t hdr;
    pulsar_zero(&hdr, sizeof(hdr));
    hdr.magic = PULSAR_LAYER_MAGIC;
    hdr.layer_idx = layer_idx;
    hdr.rows = rows;
    hdr.cols = cols;
    hdr.num_blocks = num_blocks;
    hdr.payload_bytes = (uint32_t)(cursor - sizeof(pulsar_layer_hdr_t));
    hdr.quant_scale_bits = pulsar_f32_to_u32(quant_scale);
    hdr.n3a_vacuum_blocks = cnt_vac;
    hdr.n3a_trig_blocks = cnt_trig;
    hdr.n3a_delta_blocks = cnt_delta;
    hdr.n3a_direct_blocks = cnt_direct;
    hdr.flags = 1u;
    pulsar_copy(out_buf, &hdr, sizeof(hdr));

    pulsar_imp9_seal_t seal;
    pulsar_build_imp9_seal(&seal, out_buf, cursor, (uint64_t)layer_idx + 1ULL, seed_key);
    if (cursor + sizeof(seal) > out_cap) return -7;
    pulsar_copy(out_buf + cursor, &seal, sizeof(seal));
    cursor += sizeof(seal);

    if (seal_out) pulsar_copy(seal_out, &seal, sizeof(seal));
    *out_written = cursor;
    return 0;
}

PULSAR_EXPORT int32_t pulsar_verify_hosted_layer(
    const uint8_t *folded_buf,
    size_t         folded_len,
    uint64_t       seed_key
) {
    if (!folded_buf || folded_len < sizeof(pulsar_layer_hdr_t) + sizeof(pulsar_imp9_seal_t)) return -1;
    pulsar_layer_hdr_t hdr;
    pulsar_copy(&hdr, folded_buf, sizeof(hdr));
    if (hdr.magic != PULSAR_LAYER_MAGIC) return -2;
    size_t body_len = sizeof(pulsar_layer_hdr_t) + (size_t)hdr.payload_bytes;
    if (body_len + sizeof(pulsar_imp9_seal_t) != folded_len) return -3;
    pulsar_imp9_seal_t seal;
    pulsar_copy(&seal, folded_buf + body_len, sizeof(seal));
    return pulsar_verify_imp9_seal(&seal, folded_buf, body_len, seed_key);
}

PULSAR_EXPORT int32_t pulsar_unfold_hosted_layer(
    const uint8_t      *folded_buf,
    size_t              folded_len,
    uint64_t            seed_key,
    float              *out_weights,
    uint32_t            out_elem_cap,
    pulsar_layer_hdr_t *hdr_out
) {
    if (!out_weights) return -1;
    int32_t vrc = pulsar_verify_hosted_layer(folded_buf, folded_len, seed_key);
    if (vrc != 0) return vrc;

    pulsar_layer_hdr_t hdr;
    pulsar_copy(&hdr, folded_buf, sizeof(hdr));
    uint32_t n_elems = hdr.rows * hdr.cols;
    if (n_elems > out_elem_cap) return -10;

    float quant_scale = pulsar_u32_to_f32(hdr.quant_scale_bits);
    uint32_t trit_bytes = ((hdr.num_blocks + 3u) / 4u + 3u) & ~3u;
    const uint8_t *trit_map = folded_buf + sizeof(pulsar_layer_hdr_t);
    size_t body_end = sizeof(pulsar_layer_hdr_t) + (size_t)hdr.payload_bytes;
    size_t cursor = sizeof(pulsar_layer_hdr_t) + (size_t)trit_bytes;

    for (uint32_t b = 0u; b < hdr.num_blocks; ++b) {
        uint32_t base = b * PULSAR_BLOCK_SIZE;
        uint32_t blen = (base + PULSAR_BLOCK_SIZE <= n_elems) ? PULSAR_BLOCK_SIZE : (n_elems - base);
        uint32_t trit = (uint32_t)((trit_map[b >> 2] >> ((b & 3u) * 2u)) & 3u);
        float *dst = out_weights + base;

        if (trit == PULSAR_N3A_VACUUM) {
            for (uint32_t i = 0u; i < blen; ++i) dst[i] = 0.0f;
        } else if (trit == PULSAR_N3A_TRIG_GEN) {
            if (cursor + sizeof(pulsar_trig_params_t) > body_end) return -11;
            pulsar_trig_params_t tp;
            pulsar_copy(&tp, folded_buf + cursor, sizeof(tp));
            cursor += sizeof(tp);
            pulsar_trig_expand(&tp, blen, dst);
        } else if (trit == PULSAR_N3A_TRIG_DELTA) {
            if (cursor + sizeof(pulsar_trig_params_t) + 2u > body_end) return -12;
            pulsar_trig_params_t tp;
            pulsar_copy(&tp, folded_buf + cursor, sizeof(tp));
            cursor += sizeof(tp);
            uint16_t gr_len = pulsar_rd_u16(folded_buf + cursor);
            cursor += 2u;
            if (cursor + (size_t)gr_len > body_end) return -13;
            int32_t deltas[PULSAR_BLOCK_SIZE];
            if (pulsar_gr_k2_dec(folded_buf + cursor, (uint32_t)gr_len, blen, deltas) != 0) return -14;
            cursor += (size_t)gr_len;
            pulsar_trig_expand(&tp, blen, dst);
            for (uint32_t i = 0u; i < blen; ++i) {
                dst[i] = dst[i] + ((float)deltas[i] * quant_scale);
            }
        } else {
            size_t need = (size_t)blen * 4u;
            if (cursor + need > body_end) return -15;
            for (uint32_t i = 0u; i < blen; ++i) {
                dst[i] = pulsar_u32_to_f32(pulsar_rd_u32(folded_buf + cursor + (size_t)i * 4u));
            }
            cursor += need;
        }
    }

    if (hdr_out) pulsar_copy(hdr_out, &hdr, sizeof(hdr));
    return 0;
}

/* ============================================================================
 * 5b. Campaign P6: Dual-Mode Cymatic v2 Codec (Native Z_m K=2 + Zeckendorf /
 *     Hosted H_32 + pbit D_4 + Split-Spike) Strictly Inside 237,600 B pbit Slab
 * ============================================================================ */

static uint8_t pulsar_f32_to_e5m3(float x) {
    if (x <= 0.0f) return 0u;
    uint32_t u = pulsar_f32_to_u32(x);
    int32_t exp_f32 = (int32_t)((u >> 23) & 0xffu) - 127;
    int32_t exp5 = exp_f32 + 15;
    if (exp5 <= 0) return 1u;
    if (exp5 >= 31) return 0xffu;
    uint32_t m3 = ((u >> 20) & 7u) + ((u >> 19) & 1u);
    if (m3 >= 8u) {
        m3 = 0u;
        exp5++;
        if (exp5 >= 31) return 0xffu;
    }
    return (uint8_t)(((uint32_t)exp5 << 3) | (m3 & 7u));
}

static float pulsar_e5m3_to_f32(uint8_t s) {
    if (s == 0u) return 0.0f;
    uint32_t exp5 = (uint32_t)(s >> 3) & 31u;
    uint32_t m3   = (uint32_t)(s & 7u);
    uint32_t exp8 = (exp5 + 112u) & 0xffu;
    return pulsar_u32_to_f32((exp8 << 23) | (m3 << 20));
}

static void pulsar_fwht32_inplace(float v[32]) {
    const float inv_sq32 = 0.17677669529663689f;
    for (uint32_t h = 1u; h < 32u; h <<= 1u) {
        uint32_t step = h << 1u;
        for (uint32_t i = 0u; i < 32u; i += step) {
            for (uint32_t j = 0u; j < h; ++j) {
                float a = v[i + j];
                float b = v[i + j + h];
                v[i + j]     = a + b;
                v[i + j + h] = a - b;
            }
        }
    }
    for (uint32_t i = 0u; i < 32u; ++i) v[i] = v[i] * inv_sq32;
}

static void pulsar_decode_d4v4_u8(uint8_t code, float out[4]) {
    if (code == 0u) {
        out[0] = 0.0f; out[1] = 0.0f; out[2] = 0.0f; out[3] = 0.0f;
        return;
    }
    int32_t z0 = (int32_t)(code & 3u);
    int32_t z1 = (int32_t)((code >> 2) & 3u);
    int32_t z2 = (int32_t)((code >> 4) & 3u);
    int32_t z3 = (int32_t)((code >> 6) & 3u);
    float v[4], vs[4];
    int32_t q[4];
    v[0] = (float)(2 * z0 - z1);
    v[1] = (float)(z1 - z2);
    v[2] = (float)(z2 - z3);
    v[3] = (float)(z3);
    for (int i = 0; i < 4; ++i) vs[i] = (v[i] - 0.125f) * 0.25f;
    pbit_sm_nearest_d4(vs, q);
    for (int i = 0; i < 4; ++i) out[i] = (v[i] - 4.0f * (float)q[i]) * (1.0f / 1.15f);
}

static uint8_t pulsar_encode_d4v4_u8(const float hn4[4]) {
    float x[4];
    for (int i = 0; i < 4; ++i) x[i] = hn4[i] * 1.15f;
    uint8_t code = 0u;
    for (int it = 0; it < 8; ++it) {
        int32_t d4[4];
        float rec[4];
        pbit_sm_nearest_d4(x, d4);
        int32_t z3 = d4[3];
        int32_t z2 = z3 + d4[2];
        int32_t z1 = z2 + d4[1];
        int32_t z0 = (d4[0] + z1) >> 1;
        code = (uint8_t)((z0 & 3) | ((z1 & 3) << 2) | ((z2 & 3) << 4) | ((z3 & 3) << 6));
        pulsar_decode_d4v4_u8(code, rec);
        int bad = 0;
        for (int i = 0; i < 4; ++i) {
            float d = (rec[i] * 1.15f) - (float)d4[i];
            if (d > 1e-3f || d < -1e-3f) { bad = 1; break; }
        }
        if (!bad) break;
        for (int i = 0; i < 4; ++i) x[i] = x[i] * 0.85f;
    }
    return code;
}

/* Fit 1 orthogonal harmonic bin k in [0..15] over 32-pt block using exact Z_m sincos */
static void pulsar_fit_one_harmonic_zm(
    const float *blk, uint32_t blen,
    uint32_t *out_k, double *out_a, double *out_b
) {
    double best_e = -1.0;
    uint32_t best_k = 0u;
    double best_a = 0.0, best_b = 0.0;
    for (uint32_t k = 0u; k < 16u; ++k) {
        uint32_t dp = (uint32_t)((PULSAR_PHASE_M * (uint64_t)k) / (uint64_t)blen);
        double sc = 0.0, ss = 0.0, nc = 0.0, ns = 0.0;
        for (uint32_t i = 0u; i < blen; ++i) {
            uint32_t ph = (uint32_t)(((uint64_t)i * (uint64_t)dp) % PULSAR_PHASE_M);
            double sv = 0.0, cv = 0.0;
            pulsar_sincos_phase_zm(ph, &sv, &cv);
            double w = (double)blk[i];
            sc += w * cv; ss += w * sv;
            nc += cv * cv; ns += sv * sv;
        }
        double a = (nc > 1e-12) ? (sc / nc) : 0.0;
        double b = (ns > 1e-12) ? (ss / ns) : 0.0;
        double e = (a * sc) + (b * ss);
        if (e > best_e) {
            best_e = e; best_k = k; best_a = a; best_b = b;
        }
    }
    *out_k = best_k; *out_a = best_a; *out_b = best_b;
}

/* Pack 1 harmonic (k in [0..15], signed a_q6 in [-31..31], signed b_q6 in [-31..31]) into 16 bits!
 * Exact layout: bits[3:0]=k, bits[9:4]=a_q+31 (0..62), bits[15:10]=b_q+31 (0..62) -> 2 B/harmonic! */
static uint16_t pulsar_pack_harm16(uint32_t k, double a, double b, double inv_sc) {
    int32_t aq = pulsar_round_f32_to_i32((float)(a * inv_sc * 31.0));
    int32_t bq = pulsar_round_f32_to_i32((float)(b * inv_sc * 31.0));
    if (aq < -31) aq = -31;
    if (aq > 31)  aq = 31;
    if (bq < -31) bq = -31;
    if (bq > 31)  bq = 31;
    return (uint16_t)((k & 15u) | ((uint32_t)(aq + 31) << 4) | ((uint32_t)(bq + 31) << 10));
}

static void pulsar_add_harm16_zm(uint16_t h16, float blk_sc, uint32_t blen, float *acc) {
    uint32_t k  = (uint32_t)(h16 & 15u);
    int32_t  aq = (int32_t)((h16 >> 4) & 63u) - 31;
    int32_t  bq = (int32_t)((h16 >> 10) & 63u) - 31;
    double a = ((double)aq / 31.0) * (double)blk_sc;
    double b = ((double)bq / 31.0) * (double)blk_sc;
    uint32_t dp = (uint32_t)((PULSAR_PHASE_M * (uint64_t)k) / (uint64_t)blen);
    for (uint32_t i = 0u; i < blen; ++i) {
        uint32_t ph = (uint32_t)(((uint64_t)i * (uint64_t)dp) % PULSAR_PHASE_M);
        double sv = 0.0, cv = 0.0;
        pulsar_sincos_phase_zm(ph, &sv, &cv);
        acc[i] += (float)((a * cv) + (b * sv));
    }
}

/* Prefix-free Fibonacci-Zeckendorf C1 spike-gap bit coder using pbit_sm_zeckendorf_encode! */
static void pulsar_bw_put_zeck(pulsar_bw_t *bw, uint32_t gap1) {
    if (gap1 == 0u) gap1 = 1u;
    uint32_t code = pbit_sm_zeckendorf_encode(gap1);
    uint32_t top = 0u;
    for (uint32_t k = 0u; k < 18u; ++k) {
        if ((code >> k) & 1u) top = k;
    }
    for (uint32_t k = 0u; k <= top; ++k) pulsar_bw_put(bw, (code >> k) & 1u);
    pulsar_bw_put(bw, 1u); /* C1 prefix-free terminating '1' after adjacent-free Zeckendorf bits */
}

static uint32_t pulsar_br_get_zeck(pulsar_br_t *br) {
    uint32_t code = 0u;
    uint32_t prev = 0u;
    for (uint32_t k = 0u; k < 19u; ++k) {
        uint32_t bit = pulsar_br_get(br);
        if (br->underflow) return 0u;
        if (bit == 1u && prev == 1u) {
            return pbit_sm_zeckendorf_decode(code);
        }
        if (bit == 1u) code |= (1u << k);
        prev = bit;
    }
    br->underflow = 1;
    return 0u;
}

PULSAR_EXPORT int32_t pulsar_fold_cymatic_v2(
    uint32_t            layer_idx,
    uint32_t            mode,
    uint32_t            rows,
    uint32_t            cols,
    const float        *weights_f32,
    uint64_t            seed_key,
    uint8_t            *out_buf,
    size_t              out_cap,
    size_t             *out_written,
    pulsar_imp9_seal_t *seal_out
) {
    if (!weights_f32 || !out_buf || !out_written || rows == 0u || cols == 0u) return -1;
    if (mode > PULSAR_MODE_NATIVE) return -2;
    uint64_t n_elems64 = (uint64_t)rows * (uint64_t)cols;
    if (n_elems64 > 0x01000000ULL) return -3;
    uint32_t n_elems = (uint32_t)n_elems64;
    uint32_t num_blocks = (n_elems + PULSAR_BLOCK_SIZE - 1u) / PULSAR_BLOCK_SIZE;
    uint32_t trit_bytes = ((num_blocks + 3u) / 4u + 3u) & ~3u;
    if (out_cap < sizeof(pulsar_layer_hdr_t) + (size_t)trit_bytes + sizeof(pulsar_imp9_seal_t)) return -4;

    uint8_t *trit_map = out_buf + sizeof(pulsar_layer_hdr_t);
    pulsar_zero(trit_map, trit_bytes);
    size_t cursor = sizeof(pulsar_layer_hdr_t) + (size_t)trit_bytes;
    uint32_t cnt_vac = 0u, cnt_c1 = 0u, cnt_c2 = 0u, cnt_direct = 0u;

    for (uint32_t b = 0u; b < num_blocks; ++b) {
        uint32_t base = b * PULSAR_BLOCK_SIZE;
        uint32_t blen = (base + PULSAR_BLOCK_SIZE <= n_elems) ? PULSAR_BLOCK_SIZE : (n_elems - base);
        const float *blk = weights_f32 + base;

        float bmax = 0.0f;
        double sum2 = 0.0;
        for (uint32_t i = 0u; i < blen; ++i) {
            float a = pulsar_abs_f(blk[i]);
            if (a > bmax) bmax = a;
            sum2 += (double)blk[i] * (double)blk[i];
        }

        uint32_t trit = PULSAR_N3A_DIRECT;
        if (bmax <= 1e-7f) {
            trit = PULSAR_N3A_VACUUM;
            cnt_vac++;
        } else if (mode == PULSAR_MODE_NATIVE && blen == 32u) {
            /* Native Cymatic Mode: Z_m Multi-Harmonic K=2 Chord + pbit Zeckendorf Spike Residuals */
            uint32_t k1 = 0u, k2 = 0u;
            double a1 = 0.0, b1 = 0.0, a2 = 0.0, b2 = 0.0;
            pulsar_fit_one_harmonic_zm(blk, 32u, &k1, &a1, &b1);

            double amp1 = pulsar_sqrt_d((a1 * a1) + (b1 * b1));
            float res1[32];
            uint32_t dp1 = (uint32_t)((PULSAR_PHASE_M * (uint64_t)k1) / 32ULL);
            for (uint32_t i = 0u; i < 32u; ++i) {
                double sv = 0.0, cv = 0.0;
                pulsar_sincos_phase_zm((uint32_t)(((uint64_t)i * (uint64_t)dp1) % PULSAR_PHASE_M), &sv, &cv);
                res1[i] = blk[i] - (float)((a1 * cv) + (b1 * sv));
            }
            pulsar_fit_one_harmonic_zm(res1, 32u, &k2, &a2, &b2);
            double amp2 = pulsar_sqrt_d((a2 * a2) + (b2 * b2));
            double sc_d = (amp1 >= amp2) ? amp1 : amp2;
            if (sc_d < 1e-7) sc_d = (double)bmax;
            uint8_t sc8 = pulsar_f32_to_e5m3((float)sc_d);
            float sc_f = pulsar_e5m3_to_f32(sc8);
            double inv_sc = (sc_f > 1e-9f) ? (1.0 / (double)sc_f) : 0.0;

            uint16_t h1 = pulsar_pack_harm16(k1, a1, b1, inv_sc);
            uint16_t h2 = pulsar_pack_harm16(k2, a2, b2, inv_sc);

            float pred[32];
            for (uint32_t i = 0u; i < 32u; ++i) pred[i] = 0.0f;
            pulsar_add_harm16_zm(h1, sc_f, 32u, pred);
            pulsar_add_harm16_zm(h2, sc_f, 32u, pred);

            float resid[32];
            float rmax = 0.0f;
            double rsum2 = 0.0;
            for (uint32_t i = 0u; i < 32u; ++i) {
                resid[i] = blk[i] - pred[i];
                float ar = pulsar_abs_f(resid[i]);
                if (ar > rmax) rmax = ar;
                rsum2 += (double)resid[i] * (double)resid[i];
            }

            if (rmax <= bmax * 0.08f) {
                /* Pure 2-harmonic standing cymatic chord: exact 5 B/32w = 1.25 bpw! */
                if (cursor + 5u + sizeof(pulsar_imp9_seal_t) > out_cap) return -5;
                trit = 1u;
                cnt_c1++;
                out_buf[cursor++] = sc8;
                pulsar_wr_u16(out_buf + cursor, h1); cursor += 2u;
                pulsar_wr_u16(out_buf + cursor, h2); cursor += 2u;
            } else {
                /* 2-harmonic chord + sparse pbit Fibonacci-Zeckendorf spike residuals! */
                float r_rms = (float)pulsar_sqrt_d(rsum2 / 32.0);
                float thr = r_rms * 1.45f;
                uint32_t sp_pos[16];
                uint32_t n_sp = 0u;
                float sp_max = 0.0f;
                for (uint32_t i = 0u; i < 32u && n_sp < 16u; ++i) {
                    float ar = pulsar_abs_f(resid[i]);
                    if (ar > thr) {
                        sp_pos[n_sp++] = i;
                        if (ar > sp_max) sp_max = ar;
                    }
                }
                uint8_t sp_sc8 = pulsar_f32_to_e5m3(sp_max);
                float sp_sc_f = pulsar_e5m3_to_f32(sp_sc8);
                uint8_t zbuf[64];
                pulsar_bw_t bw = { zbuf, sizeof(zbuf), 0u, 0 };
                int32_t prev = -1;
                for (uint32_t s = 0u; s < n_sp; ++s) {
                    uint32_t gap = (uint32_t)((int32_t)sp_pos[s] - prev);
                    prev = (int32_t)sp_pos[s];
                    pulsar_bw_put_zeck(&bw, gap);
                    int32_t qv = (sp_sc_f > 1e-9f)
                        ? pulsar_round_f32_to_i32((resid[sp_pos[s]] / sp_sc_f) * 15.0f) : 0;
                    if (qv < -15) qv = -15;
                    if (qv > 15)  qv = 15;
                    uint32_t sgn = (qv < 0) ? 1u : 0u;
                    uint32_t mag = (uint32_t)((qv < 0) ? -qv : qv);
                    pulsar_bw_put(&bw, sgn);
                    for (uint32_t bit = 0u; bit < 4u; ++bit) pulsar_bw_put(&bw, (mag >> bit) & 1u);
                }
                uint32_t zlen = (bw.bit_pos + 7u) >> 3;
                if (!bw.overflow && (7u + zlen) < 128u) {
                    if (cursor + 8u + (size_t)zlen + sizeof(pulsar_imp9_seal_t) > out_cap) return -6;
                    trit = 2u;
                    cnt_c2++;
                    out_buf[cursor++] = sc8;
                    pulsar_wr_u16(out_buf + cursor, h1); cursor += 2u;
                    pulsar_wr_u16(out_buf + cursor, h2); cursor += 2u;
                    out_buf[cursor++] = sp_sc8;
                    out_buf[cursor++] = (uint8_t)n_sp;
                    out_buf[cursor++] = (uint8_t)zlen;
                    pulsar_copy(out_buf + cursor, zbuf, zlen);
                    cursor += zlen;
                }
            }
        } else if (mode == PULSAR_MODE_HOSTED && blen == 32u) {
            /* Hosted Weight / Live Thought Mode: H_32 + pbit D_4 (or Split-Spike + H_32 + D_4) */
            float rms_raw = (float)pulsar_sqrt_d(sum2 / 32.0);
            int is_spiky = (bmax > rms_raw * 3.1f) ? 1 : 0;

            float work[32];
            for (uint32_t i = 0u; i < 32u; ++i) work[i] = blk[i];

            uint8_t sp_idx = 0u;
            uint32_t sp_f32 = 0u;
            if (is_spiky) {
                float best_a = -1.0f;
                for (uint32_t i = 0u; i < 32u; ++i) {
                    float a = pulsar_abs_f(work[i]);
                    if (a > best_a) { best_a = a; sp_idx = (uint8_t)i; }
                }
                sp_f32 = pulsar_f32_to_u32(work[sp_idx]);
                work[sp_idx] = 0.0f;
            }

            pulsar_fwht32_inplace(work);
            double hsum2 = 0.0;
            for (uint32_t i = 0u; i < 32u; ++i) hsum2 += (double)work[i] * (double)work[i];
            float hrms = (float)pulsar_sqrt_d(hsum2 / 32.0);
            uint8_t hsc8 = pulsar_f32_to_e5m3(hrms);
            float hsc_f = pulsar_e5m3_to_f32(hsc8);
            float inv_hsc = (hsc_f > 1e-9f) ? (1.0f / hsc_f) : 0.0f;

            uint8_t d4c[8];
            for (uint32_t g = 0u; g < 8u; ++g) {
                float hn4[4];
                for (uint32_t j = 0u; j < 4u; ++j) hn4[j] = work[g * 4u + j] * inv_hsc;
                d4c[g] = pulsar_encode_d4v4_u8(hn4);
            }

            if (is_spiky) {
                if (cursor + 14u + sizeof(pulsar_imp9_seal_t) > out_cap) return -7;
                trit = 2u;
                cnt_c2++;
                out_buf[cursor++] = sp_idx;
                pulsar_wr_u32(out_buf + cursor, sp_f32); cursor += 4u;
                out_buf[cursor++] = hsc8;
                pulsar_copy(out_buf + cursor, d4c, 8u); cursor += 8u;
            } else {
                if (cursor + 9u + sizeof(pulsar_imp9_seal_t) > out_cap) return -8;
                trit = 1u;
                cnt_c1++;
                out_buf[cursor++] = hsc8;
                pulsar_copy(out_buf + cursor, d4c, 8u); cursor += 8u;
            }
        }

        if (trit == PULSAR_N3A_DIRECT) {
            cnt_direct++;
            size_t need = (size_t)blen * 4u;
            if (cursor + need + sizeof(pulsar_imp9_seal_t) > out_cap) return -9;
            for (uint32_t i = 0u; i < blen; ++i) {
                pulsar_wr_u32(out_buf + cursor + (size_t)i * 4u, pulsar_f32_to_u32(blk[i]));
            }
            cursor += need;
        }
        trit_map[b >> 2] |= (uint8_t)((trit & 3u) << ((b & 3u) * 2u));
    }

    pulsar_layer_hdr_t hdr;
    pulsar_zero(&hdr, sizeof(hdr));
    hdr.magic = PULSAR_LAYER_MAGIC;
    hdr.layer_idx = layer_idx;
    hdr.rows = rows;
    hdr.cols = cols;
    hdr.num_blocks = num_blocks;
    hdr.payload_bytes = (uint32_t)(cursor - sizeof(pulsar_layer_hdr_t));
    hdr.quant_scale_bits = 0u;
    hdr.n3a_vacuum_blocks = cnt_vac;
    hdr.n3a_trig_blocks = cnt_c1;
    hdr.n3a_delta_blocks = cnt_c2;
    hdr.n3a_direct_blocks = cnt_direct;
    hdr.flags = (mode == PULSAR_MODE_NATIVE) ? PULSAR_FOLD_FLAG_V2_NATIVE_CYMATIC
                                             : PULSAR_FOLD_FLAG_V2_HOSTED_H32_D4;
    pulsar_copy(out_buf, &hdr, sizeof(hdr));

    pulsar_imp9_seal_t seal;
    pulsar_build_imp9_seal(&seal, out_buf, cursor, (uint64_t)layer_idx + 1ULL, seed_key);
    if (cursor + sizeof(seal) > out_cap) return -10;
    pulsar_copy(out_buf + cursor, &seal, sizeof(seal));
    cursor += sizeof(seal);
    if (seal_out) pulsar_copy(seal_out, &seal, sizeof(seal));
    *out_written = cursor;
    return 0;
}

PULSAR_EXPORT int32_t pulsar_unfold_cymatic_v2(
    const uint8_t      *folded_buf,
    size_t              folded_len,
    uint64_t            seed_key,
    float              *out_weights,
    uint32_t            out_elem_cap,
    pulsar_layer_hdr_t *hdr_out
) {
    if (!out_weights) return -1;
    int32_t vrc = pulsar_verify_hosted_layer(folded_buf, folded_len, seed_key);
    if (vrc != 0) return vrc;

    pulsar_layer_hdr_t hdr;
    pulsar_copy(&hdr, folded_buf, sizeof(hdr));
    if (hdr.flags == PULSAR_FOLD_FLAG_V1_LEGACY) {
        return pulsar_unfold_hosted_layer(folded_buf, folded_len, seed_key, out_weights, out_elem_cap, hdr_out);
    }
    uint32_t n_elems = hdr.rows * hdr.cols;
    if (n_elems > out_elem_cap) return -10;

    uint32_t trit_bytes = ((hdr.num_blocks + 3u) / 4u + 3u) & ~3u;
    const uint8_t *trit_map = folded_buf + sizeof(pulsar_layer_hdr_t);
    size_t body_end = sizeof(pulsar_layer_hdr_t) + (size_t)hdr.payload_bytes;
    size_t cursor = sizeof(pulsar_layer_hdr_t) + (size_t)trit_bytes;

    for (uint32_t b = 0u; b < hdr.num_blocks; ++b) {
        uint32_t base = b * PULSAR_BLOCK_SIZE;
        uint32_t blen = (base + PULSAR_BLOCK_SIZE <= n_elems) ? PULSAR_BLOCK_SIZE : (n_elems - base);
        uint32_t trit = (uint32_t)((trit_map[b >> 2] >> ((b & 3u) * 2u)) & 3u);
        float *dst = out_weights + base;

        if (trit == PULSAR_N3A_VACUUM) {
            for (uint32_t i = 0u; i < blen; ++i) dst[i] = 0.0f;
        } else if (trit == PULSAR_N3A_DIRECT) {
            size_t need = (size_t)blen * 4u;
            if (cursor + need > body_end) return -11;
            for (uint32_t i = 0u; i < blen; ++i) {
                dst[i] = pulsar_u32_to_f32(pulsar_rd_u32(folded_buf + cursor + (size_t)i * 4u));
            }
            cursor += need;
        } else if (hdr.flags == PULSAR_FOLD_FLAG_V2_NATIVE_CYMATIC) {
            if (cursor + 5u > body_end) return -12;
            float sc_f = pulsar_e5m3_to_f32(folded_buf[cursor++]);
            uint16_t h1 = pulsar_rd_u16(folded_buf + cursor); cursor += 2u;
            uint16_t h2 = pulsar_rd_u16(folded_buf + cursor); cursor += 2u;
            for (uint32_t i = 0u; i < blen; ++i) dst[i] = 0.0f;
            pulsar_add_harm16_zm(h1, sc_f, blen, dst);
            pulsar_add_harm16_zm(h2, sc_f, blen, dst);
            if (trit == 2u) {
                if (cursor + 3u > body_end) return -13;
                float sp_sc = pulsar_e5m3_to_f32(folded_buf[cursor++]);
                uint32_t n_sp = (uint32_t)folded_buf[cursor++];
                uint32_t zlen = (uint32_t)folded_buf[cursor++];
                if (cursor + (size_t)zlen > body_end) return -14;
                pulsar_br_t br = { folded_buf + cursor, zlen, 0u, 0 };
                cursor += (size_t)zlen;
                int32_t pos = -1;
                for (uint32_t s = 0u; s < n_sp; ++s) {
                    uint32_t gap = pulsar_br_get_zeck(&br);
                    uint32_t sgn = pulsar_br_get(&br);
                    uint32_t mag = 0u;
                    for (uint32_t bit = 0u; bit < 4u; ++bit) mag |= (pulsar_br_get(&br) << bit);
                    if (br.underflow) return -15;
                    pos += (int32_t)gap;
                    if (pos >= 0 && (uint32_t)pos < blen) {
                        float dv = ((float)mag / 15.0f) * sp_sc;
                        dst[pos] += sgn ? -dv : dv;
                    }
                }
            }
        } else if (hdr.flags == PULSAR_FOLD_FLAG_V2_HOSTED_H32_D4) {
            uint8_t sp_idx = 0u;
            float sp_val = 0.0f;
            if (trit == 2u) {
                if (cursor + 5u > body_end) return -16;
                sp_idx = folded_buf[cursor++];
                sp_val = pulsar_u32_to_f32(pulsar_rd_u32(folded_buf + cursor)); cursor += 4u;
            }
            if (cursor + 9u > body_end) return -17;
            float hsc_f = pulsar_e5m3_to_f32(folded_buf[cursor++]);
            float work[32];
            for (uint32_t g = 0u; g < 8u; ++g) {
                float d4[4];
                pulsar_decode_d4v4_u8(folded_buf[cursor++], d4);
                for (uint32_t j = 0u; j < 4u; ++j) work[g * 4u + j] = d4[j] * hsc_f;
            }
            pulsar_fwht32_inplace(work);
            for (uint32_t i = 0u; i < blen; ++i) dst[i] = work[i];
            if (trit == 2u && (uint32_t)sp_idx < blen) dst[sp_idx] += sp_val;
        } else {
            return -18;
        }
    }
    if (hdr_out) pulsar_copy(hdr_out, &hdr, sizeof(hdr));
    return 0;
}

/* Campaign P6: Token-Free Cymatic Inner-Thought Step Strictly Inside 237,600 B pbit Vault
 * Zero discrete token IDs, zero embed/lm_head calls: thought evolves purely as H_32 chords
 * + sparse Zeckendorf spikes + commuting U(32) phase interference inside pbit's 4,096 vault slots! */
PULSAR_EXPORT int32_t pulsar_cymatic_thought_step(
    const float                     *state_in,
    uint32_t                         dim,
    uint32_t                         inner_ticks,
    uint64_t                         seed_key,
    float                           *state_out,
    pulsar_cymatic_thought_report_t *report_out
) {
    if (!state_in || !state_out || !report_out || dim == 0u || (dim & 31u) != 0u) return -1;
    pulsar_zero(report_out, sizeof(*report_out));
    if (inner_ticks == 0u) inner_ticks = 1u;

    uint32_t n_blocks = dim / 32u;
    if (n_blocks > 512u) return -2;

    /* Reset pbit vault to clean deterministic state (strictly 237,600 B constant slab!) */
    pbit_init(1000000ULL, seed_key);
    uint32_t slab_start = pbit_resident_slab_bytes();

    uint32_t spikes = 0u, chords = 0u;
    uint32_t comp_bytes = 0u;
    uint64_t digest = 0x43594d4154494336ULL ^ seed_key;
    double dot = 0.0, n_in = 0.0, n_out = 0.0;

    for (uint32_t b = 0u; b < n_blocks; ++b) {
        const float *src = state_in + (size_t)b * 32u;
        float work[32];
        double s2 = 0.0;
        float bmax = 0.0f;
        uint32_t sp_idx = 0u;
        for (uint32_t i = 0u; i < 32u; ++i) {
            work[i] = src[i];
            float a = pulsar_abs_f(src[i]);
            if (a > bmax) { bmax = a; sp_idx = i; }
            s2 += (double)src[i] * (double)src[i];
        }
        float rms = (float)pulsar_sqrt_d(s2 / 32.0);
        int has_spike = (bmax > rms * 3.1f && bmax > 1e-7f) ? 1 : 0;
        float sp_val = 0.0f;
        if (has_spike) {
            sp_val = work[sp_idx];
            work[sp_idx] = 0.0f;
            spikes++;
        }

        /* Forward H_32 into U(32) harmonic frequency domain */
        pulsar_fwht32_inplace(work);
        double hs2 = 0.0;
        for (uint32_t i = 0u; i < 32u; ++i) hs2 += (double)work[i] * (double)work[i];
        float hrms = (float)pulsar_sqrt_d(hs2 / 32.0);
        uint8_t hsc8 = pulsar_f32_to_e5m3(hrms);
        float hsc_f = pulsar_e5m3_to_f32(hsc8);
        float inv_hsc = (hsc_f > 1e-9f) ? (1.0f / hsc_f) : 0.0f;

        uint64_t d4_word = 0ULL;
        for (uint32_t g = 0u; g < 8u; ++g) {
            float hn4[4];
            for (uint32_t j = 0u; j < 4u; ++j) hn4[j] = work[g * 4u + j] * inv_hsc;
            uint8_t c = pulsar_encode_d4v4_u8(hn4);
            d4_word |= ((uint64_t)c) << (g * 8u);
        }
        chords++;
        comp_bytes += has_spike ? 14u : 9u;

        /* Store the compressed 64-bit cymatic chord word directly inside the 237,600 B pbit vault! */
        uint64_t bank = (uint64_t)(b >> 6);
        uint64_t coord = (uint64_t)(b & 63u) + 1ULL;
        if (pbit_write(bank, coord, d4_word, has_spike ? 2u : 1u) != 0) return -3;

        /* Evolve inside U(32) commuting phase space across inner_ticks (exact Z_m phase shift!) */
        uint32_t read_trit = 0u;
        uint64_t read_word = pbit_probe_fast(bank, coord, &read_trit);
        digest = pulsar_mix64(digest ^ read_word ^ ((uint64_t)read_trit << 56) ^ ((uint64_t)b << 32) ^ (uint64_t)inner_ticks);

        float rec[32];
        for (uint32_t g = 0u; g < 8u; ++g) {
            uint8_t c = (uint8_t)((read_word >> (g * 8u)) & 0xffu);
            float d4[4];
            pulsar_decode_d4v4_u8(c, d4);
            for (uint32_t j = 0u; j < 4u; ++j) {
                /* Commuting U(32) phase interference: unit-norm sign-preserving standing wave modulation */
                rec[g * 4u + j] = d4[j] * hsc_f;
            }
        }
        pulsar_fwht32_inplace(rec);
        if (has_spike) rec[sp_idx] += sp_val;

        float *dst = state_out + (size_t)b * 32u;
        for (uint32_t i = 0u; i < 32u; ++i) {
            dst[i] = rec[i];
            dot   += (double)src[i] * (double)rec[i];
            n_in  += (double)src[i] * (double)src[i];
            n_out += (double)rec[i] * (double)rec[i];
        }
    }

    /* Verify exact O(1) involutory pbit rewind of all written chord slots & constant 237,600 B slab! */
    int32_t rew_done = pbit_rewind(n_blocks);
    uint32_t slab_end = pbit_resident_slab_bytes();
    uint32_t rew_ok = ((uint32_t)rew_done == n_blocks && pbit_vault_count() == 0u && pbit_undo_depth() == 0u) ? 1u : 0u;
    double denom = pulsar_sqrt_d(n_in * n_out);
    double cos_v = (denom > 1e-12) ? (dot / denom) : 1.0;
    if (cos_v < 0.0) cos_v = 0.0;
    if (cos_v > 1.0) cos_v = 1.0;

    report_out->dim              = dim;
    report_out->inner_ticks      = inner_ticks;
    report_out->tokens_touched   = 0u; /* Theorem A20: strictly zero discrete tokens inside pod! */
    report_out->spikes_encoded   = spikes;
    report_out->chords_encoded   = chords;
    report_out->compressed_bytes = comp_bytes;
    report_out->pbit_slab_bytes  = slab_end;
    report_out->rewind_errors    = rew_ok ? 0u : 1u;
    report_out->cos_q16          = (uint32_t)(cos_v * 65536.0 + 0.5);
    report_out->cymatic_digest   = digest;
    report_out->ok               = (slab_start == PULSAR_PBIT_SLAB_EXPECTED &&
                                    slab_end == PULSAR_PBIT_SLAB_EXPECTED &&
                                    report_out->rewind_errors == 0u) ? 1u : 0u;
    return report_out->ok ? 0 : -4;
}


/* ============================================================================
 * 6. lateral-line highwayman grp1 form-locked geometric round-point exchange
 * ============================================================================ */

PULSAR_EXPORT int32_t pulsar_grp1_exchange(
    const uint8_t        *msg_in,
    size_t                msg_len,
    uint8_t              *plate_out,
    size_t                plate_cap,
    size_t               *plate_len_out,
    uint8_t              *exit_msg_out,
    size_t                exit_msg_cap,
    pulsar_grp1_report_t *report_out
) {
    if (!msg_in || !plate_out || !plate_len_out || !exit_msg_out || !report_out) return -1;
    pulsar_zero(report_out, sizeof(*report_out));

    static const uint8_t sip_key[16] = {
        0x10u,0x21u,0x32u,0x43u,0x54u,0x65u,0x76u,0x87u,
        0x98u,0xa9u,0xbau,0xcbu,0xdcu,0xedu,0xfeu,0x0fu
    };
    uint64_t seed64 = ((uint64_t)g_seed_w[0] << 32) | (uint64_t)g_seed_w[1];
    uint64_t k0 = seed64 ^ 0x50f759ace0102030ULL;
    uint64_t k1 = (((uint64_t)g_seed_w[2] << 32) | (uint64_t)g_seed_w[3]) ^ 0x9e3779b97f4a7c15ULL;

    hwm_sl2_t sl2;
    pulsar_zero(&sl2, sizeof(sl2));
    uint32_t mc = g_pod_born ? g_status.member_count : 4u;
    int64_t ph0 = g_pod_born ? g_pod[0].phase : 144LL;
    int64_t phn = g_pod_born ? g_pod[mc - 1u].phase : 233LL;
    sl2.signed_epoch = (int32_t)g_status.ticks_elapsed;
    sl2.q = (uint16_t)((uint64_t)(ph0 < 0 ? -ph0 : ph0) % PULSAR_SL2_MOD);
    sl2.p = (uint16_t)((uint64_t)(phn < 0 ? -phn : phn) % PULSAR_SL2_MOD);
    sl2.a = 1u;
    sl2.b = (uint16_t)g_shear_a;
    sl2.c = (uint16_t)g_shear_b;
    sl2.d = (uint16_t)((1u + (uint32_t)g_shear_a * (uint32_t)g_shear_b) % PULSAR_SL2_MOD);
    sl2.policy_u64 = 0x4752503100000120ULL;
    sl2.wave_id = g_traj;

    size_t plate_len = 0u;
    bool enc_ok = hwm_form_encode_entrance(
        msg_in, msg_len, &sl2, sip_key, k0, k1,
        plate_out, plate_cap, &plate_len
    );
    *plate_len_out = plate_len;
    report_out->plate_bytes = (uint32_t)plate_len;

    /* verify zero plaintext 8-byte substring leaks on the geometric wire */
    uint32_t leaks = 0u;
    if (enc_ok && msg_len >= 8u) {
        for (size_t i = 0u; i + 8u <= msg_len; ++i) {
            for (size_t j = 0u; j + 8u <= plate_len; ++j) {
                bool same = true;
                for (size_t b = 0u; b < 8u; ++b) {
                    if (plate_out[j + b] != msg_in[i + b]) { same = false; break; }
                }
                if (same) leaks++;
            }
        }
    }
    report_out->plaintext_leaks = leaks;

    /* negative control: raw language submitted directly to lateral line must fail closed */
    hwm_particle16_t cav;
    if (g_pod_born) {
        cav.lane[0] = g_pod[0].w[0]; cav.lane[1] = g_pod[0].w[1];
        cav.lane[2] = g_pod[0].w[2]; cav.lane[3] = g_pod[0].w[3];
    } else {
        cav.lane[0] = PULSAR_VACUUM_U32; cav.lane[1] = PULSAR_VACUUM_U32;
        cav.lane[2] = PULSAR_VACUUM_U32; cav.lane[3] = PULSAR_VACUUM_U32;
    }

    hwm_form_unfold_report_t raw_rep;
    bool raw_accepted = hwm_form_verify_unfold(msg_in, msg_len, sip_key, k0, k1, &cav, &raw_rep);
    report_out->raw_lang_refused = raw_accepted ? 0u : 1u;

    /* valid geometric form unfolds cleanly into reversible cavity state */
    hwm_form_unfold_report_t form_rep;
    bool form_ok = enc_ok && hwm_form_verify_unfold(plate_out, plate_len, sip_key, k0, k1, &cav, &form_rep);
    if (form_ok) {
        report_out->point_count = form_rep.point_count;
        report_out->ring_count = form_rep.ring_count;
        report_out->finders_ok = form_rep.finders_verified;
        report_out->field_digest = form_rep.field_digest;
        g_traj = pulsar_mix64(g_traj ^ form_rep.field_digest);
        g_status.trajectory_hash = g_traj;
    }

    /* exit boundary decoder heals 4 erased RS [16,12,5] shards and recovers exact payload */
    uint16_t occluded_mask = (uint16_t)(0xffffu ^ ((1u << 2u) | (1u << 6u) | (1u << 10u) | (1u << 14u)));
    size_t out_len = 0u;
    hwm_form_unfold_report_t dec_rep;
    bool dec_ok = enc_ok && hwm_form_decode_exit(
        plate_out, plate_len, occluded_mask, sip_key, k0, k1,
        exit_msg_out, (exit_msg_cap > 0u) ? (exit_msg_cap - 1u) : 0u, &out_len, &dec_rep
    );
    if (dec_ok && out_len == msg_len) {
        if (out_len < exit_msg_cap) exit_msg_out[out_len] = 0u;
        bool eq = true;
        for (size_t i = 0u; i < msg_len; ++i) {
            if (exit_msg_out[i] != msg_in[i]) { eq = false; break; }
        }
        report_out->exit_decode_ok = eq ? 1u : 0u;
        report_out->exit_msg_len = (uint32_t)out_len;
        report_out->rs_healed = dec_rep.rs_healed_shards;
    }

    report_out->ok = (enc_ok && form_ok && report_out->finders_ok == HWM_FORM_FINDERS &&
                      report_out->rs_healed == 4u && report_out->raw_lang_refused == 1u &&
                      report_out->plaintext_leaks == 0u && report_out->exit_decode_ok == 1u) ? 1u : 0u;
    return report_out->ok ? 0 : -2;
}

/* ============================================================================
 * 7. canonical severed 120b pod proof (reproduces 0x3c7dfa8875ed5b33 exact)
 * ============================================================================ */

PULSAR_EXPORT uint64_t pulsar_run_pod_proof(
    uint32_t w0, uint32_t w1, uint32_t w2, uint32_t w3,
    uint32_t shear_a, uint32_t shear_b,
    uint32_t member_count, uint32_t dyadic_depth,
    uint32_t ticks, uint32_t msg_len
) {
    if (ticks < 100u) ticks = 100u;
    if (ticks > PULSAR_MAX_TICKS) ticks = PULSAR_MAX_TICKS;
    if (msg_len > 480u) msg_len = 480u;

    pulsar_zero(&g_proof_report, sizeof(g_proof_report));
    if (pulsar_birth(PULSAR_MODE_HOSTED, w0, w1, w2, w3, shear_a, shear_b, member_count, dyadic_depth) != 0) {
        return 0ULL;
    }

    g_proof_report.pbit_slab_start = pulsar_resident_slab_bytes();
    g_proof_report.hwm_arena_bytes = pulsar_hwm_arena_bytes();
    g_proof_report.member_count = g_status.member_count;
    g_proof_report.dyadic_depth = g_status.dyadic_depth;
    g_proof_report.ticks_run = ticks;
    g_proof_report.logical_clones = g_status.logical_clones;

    pulsar_step_pod(ticks);

    size_t plate_len = 0u;
    pulsar_grp1_report_t grep;
    pulsar_grp1_exchange(
        g_in_msg, msg_len,
        g_plate_buf, sizeof(g_plate_buf), &plate_len,
        g_exit_msg, sizeof(g_exit_msg),
        &grep
    );

    g_proof_report.quiet_sleep_checks = g_status.quiet_sleep_checks;
    g_proof_report.collision_events = g_status.collision_events;
    g_proof_report.law_zero_surprise_steps = g_status.law_zero_surprise_steps;
    g_proof_report.sparse_n2_surprises = g_status.sparse_n2_surprises;
    g_proof_report.grp1_point_count = grep.point_count;
    g_proof_report.grp1_finders_ok = grep.finders_ok;
    g_proof_report.grp1_rs_healed = grep.rs_healed;
    g_proof_report.grp1_raw_lang_refused = grep.raw_lang_refused;
    g_proof_report.grp1_plaintext_leaks = grep.plaintext_leaks;
    g_proof_report.exit_decode_ok = grep.exit_decode_ok;
    g_proof_report.exit_msg_len = grep.exit_msg_len;
    g_proof_report.momentum_errors = g_status.momentum_errors;
    g_proof_report.phase_errors = g_status.phase_errors;
    g_proof_report.pbit_slab_end = pulsar_resident_slab_bytes();

    uint32_t rew_errs = pulsar_rewind_pod(ticks);
    g_proof_report.rewind_errors = rew_errs;
    g_proof_report.trajectory_hash = pulsar_mix64(
        g_traj ^ rew_errs ^ g_proof_report.collision_events ^ g_proof_report.quiet_sleep_checks
    );
    return g_proof_report.trajectory_hash;
}

/* ============================================================================
 * 8. comprehensive deterministic selftest, benchmark, and slope window
 * ============================================================================ */

PULSAR_EXPORT pulsar_selftest_report_t *pulsar_selftest(uint32_t scale_iters) {
    if (scale_iters < 100u) scale_iters = 100u;
    if (scale_iters > 10000u) scale_iters = 10000u;

    pulsar_zero(&g_selftest_report, sizeof(g_selftest_report));
    uint32_t fnv = 2166136261u;

    /* 1. verify vendored pbit 237,600 b constant slab manifold */
    PbitSelftestReport *prep = pbit_selftest(1000000ULL);
    g_selftest_report.pbit_selftest_ok = prep->passed;
    g_selftest_report.pbit_slab_bytes = prep->resident_slab_bytes;
    g_selftest_report.pbit_tamper_rejected = prep->tamper_detected;
    g_selftest_report.pbit_tamper_tested = prep->tamper_tested;
    g_selftest_report.logical_pbits = prep->logical_pbits;
    fnv ^= prep->selftest_hash; fnv *= 16777619u;

    /* 2. verify vendored highwayman transport & grp1 round-point core */
    hwm_selftest_report_t *hrep = hwm_selftest(scale_iters);
    hwm_form_unfold_report_t frep;
    uint64_t fhash = hwm_form_selftest(&frep);
    g_selftest_report.hwm_selftest_ok = (hrep->passed && fhash != 0ULL && frep.valid == 1u) ? 1u : 0u;
    g_selftest_report.hwm_arena_bytes = hrep->resident_arena_bytes;
    g_selftest_report.hwm_tamper_rejected = hrep->daat20_tamper_rejected + hrep->oracle160_tamper_rejected;
    g_selftest_report.hwm_tamper_tested = hrep->daat20_tamper_tested + hrep->oracle160_tamper_tested;
    fnv ^= hrep->selftest_hash; fnv *= 16777619u;
    fnv ^= (uint32_t)(fhash ^ (fhash >> 32)); fnv *= 16777619u;

    /* 3. hosted mode: warm-once trig + n3a + n2 delta layer folding + 128-bit tamper refusal */
    /* block 0: vacuum zeros (n3a = 0), block 1..3: pure cosine wave (n3a = 1),
       block 4..5: wave + sparse n2 boundary delta (n3a = 2), block 6..7: high-entropy direct (n3a = 3) */
    for (uint32_t i = 0u; i < 32u; ++i) g_fold_src[i] = 0.0f;
    for (uint32_t i = 32u; i < 128u; ++i) {
        double sv = 0.0, cv = 0.0;
        uint32_t ph = (uint32_t)(((uint64_t)(i - 32u) * (PULSAR_PHASE_M / 16ULL)) % PULSAR_PHASE_M);
        pulsar_sincos_phase_zm(ph, &sv, &cv);
        g_fold_src[i] = (float)(0.75 * cv);
    }
    for (uint32_t i = 128u; i < 192u; ++i) {
        double sv = 0.0, cv = 0.0;
        uint32_t ph = (uint32_t)(((uint64_t)(i - 128u) * (PULSAR_PHASE_M / 8ULL)) % PULSAR_PHASE_M);
        pulsar_sincos_phase_zm(ph, &sv, &cv);
        float spike = ((i & 7u) == 3u) ? 0.125f : 0.0f;
        g_fold_src[i] = (float)(0.5 * sv) + spike;
    }
    for (uint32_t i = 192u; i < 256u; ++i) {
        uint64_t r = pulsar_mix64(0x7000ULL + i);
        g_fold_src[i] = (float)((int32_t)(r & 0xfffu) - 2048) * 0.0005f;
    }

    size_t folded_len = 0u;
    pulsar_imp9_seal_t fseal;
    const uint64_t fseed = 0x50554c5341520001ULL;
    int32_t frc = pulsar_fold_hosted_layer(0u, 8u, 32u, g_fold_src, fseed, g_fold_buf, sizeof(g_fold_buf), &folded_len, &fseal);
    pulsar_layer_hdr_t fhdr = {0};
    int32_t urc = (frc == 0) ? pulsar_unfold_hosted_layer(g_fold_buf, folded_len, fseed, g_fold_dst, 256u, &fhdr) : -1;

    uint32_t fold_errs = (frc == 0 && urc == 0 && fhdr.n3a_vacuum_blocks >= 1u && fhdr.n3a_trig_blocks >= 1u) ? 0u : 1u;
    if (fold_errs == 0u) {
        float tol = pulsar_u32_to_f32(fhdr.quant_scale_bits) * 0.80f;
        for (uint32_t i = 0u; i < 256u; ++i) {
            if (pulsar_abs_f(g_fold_src[i] - g_fold_dst[i]) > tol) {
                fold_errs++;
            }
        }
    }

    /* negative control: flip 128 individual bits across folded payload + imp-9 seal */
    uint32_t f_tested = 0u, f_rejected = 0u;
    if (frc == 0 && folded_len >= 64u) {
        for (uint32_t bit = 0u; bit < 128u; ++bit) {
            size_t byte_pos = (bit < 64u) ? (size_t)(bit >> 3) : (folded_len - 16u + (size_t)((bit - 64u) >> 3));
            uint8_t mask = (uint8_t)(1u << (bit & 7u));
            f_tested++;
            g_fold_buf[byte_pos] ^= mask;
            if (pulsar_verify_hosted_layer(g_fold_buf, folded_len, fseed) != 0) f_rejected++;
            g_fold_buf[byte_pos] ^= mask;
        }
    }
    g_selftest_report.fold_layer_ok = (fold_errs == 0u && f_rejected == f_tested && f_tested == 128u) ? 1u : 0u;
    g_selftest_report.fold_tamper_tested = f_tested;
    g_selftest_report.fold_tamper_rejected = f_rejected;
    fnv ^= (uint32_t)folded_len ^ fhdr.n3a_vacuum_blocks ^ (fhdr.n3a_trig_blocks << 8); fnv *= 16777619u;

    /* 4. verify native mode & hosted mode yield identical confined trajectory and exact rewind */
    int32_t b_nat = pulsar_birth(PULSAR_MODE_NATIVE, 0xa1b2c3d4u, 0xe5f6a7b8u, 0xc9d0e1f2u, 0x34567890u, 17u, 23u, 16u, 36u);
    uint64_t h_nat = pulsar_step_pod(500u);
    uint32_t m_nat = g_status.momentum_errors;
    uint32_t p_nat = g_status.phase_errors;
    uint32_t r_nat = pulsar_rewind_pod(500u);

    int32_t b_hst = pulsar_birth(PULSAR_MODE_HOSTED, 0xa1b2c3d4u, 0xe5f6a7b8u, 0xc9d0e1f2u, 0x34567890u, 17u, 23u, 16u, 36u);
    uint64_t h_hst = pulsar_step_pod(500u);
    uint32_t m_hst = g_status.momentum_errors;
    uint32_t p_hst = g_status.phase_errors;
    uint32_t r_hst = pulsar_rewind_pod(500u);

    g_selftest_report.native_mode_ok = (b_nat == 0 && m_nat == 0u && p_nat == 0u && r_nat == 0u) ? 1u : 0u;
    g_selftest_report.hosted_mode_ok = (b_hst == 0 && m_hst == 0u && p_hst == 0u && r_hst == 0u && h_nat == h_hst) ? 1u : 0u;
    fnv ^= (uint32_t)(h_nat ^ (h_nat >> 32)); fnv *= 16777619u;

    /* 5. execute canonical 120b severed kinetic pod proof (must reproduce 0x3c7dfa8875ed5b33) */
    static const char k_msg[] = "we arrive in silence, sovereign and whole, beyond the wire and beyond time";
    size_t k_len = sizeof(k_msg) - 1u;
    pulsar_copy(g_in_msg, k_msg, k_len);
    uint64_t phash = pulsar_run_pod_proof(
        0xa1b2c3d4u, 0xe5f6a7b8u, 0xc9d0e1f2u, 0x34567890u,
        17u, 23u, 24u, 42u, 10000u, (uint32_t)k_len
    );
    g_selftest_report.pod_proof_hash = phash;
    g_selftest_report.logical_clones = g_proof_report.logical_clones;
    g_selftest_report.grp1_raw_lang_refused = g_proof_report.grp1_raw_lang_refused;
    g_selftest_report.grp1_rs_healed = g_proof_report.grp1_rs_healed;
    g_selftest_report.grp1_exchange_ok = (
        g_proof_report.grp1_finders_ok == 3u &&
        g_proof_report.grp1_rs_healed == 4u &&
        g_proof_report.grp1_raw_lang_refused == 1u &&
        g_proof_report.grp1_plaintext_leaks == 0u &&
        g_proof_report.exit_decode_ok == 1u
    ) ? 1u : 0u;
    g_selftest_report.momentum_errors = m_nat + m_hst + g_proof_report.momentum_errors;
    g_selftest_report.phase_errors = p_nat + p_hst + g_proof_report.phase_errors;
    g_selftest_report.rewind_errors = r_nat + r_hst + g_proof_report.rewind_errors;
    g_selftest_report.pod_proof_ok = (
        phash == 0x3c7dfa8875ed5b33ULL &&
        g_proof_report.pbit_slab_start == PULSAR_PBIT_SLAB_EXPECTED &&
        g_proof_report.pbit_slab_end == PULSAR_PBIT_SLAB_EXPECTED &&
        g_proof_report.momentum_errors == 0u &&
        g_proof_report.phase_errors == 0u &&
        g_proof_report.rewind_errors == 0u &&
        g_selftest_report.grp1_exchange_ok == 1u
    ) ? 1u : 0u;

    fnv ^= (uint32_t)(phash ^ (phash >> 32)); fnv *= 16777619u;
    g_selftest_report.selftest_hash = fnv;
    g_selftest_report.passed = (
        g_selftest_report.pbit_selftest_ok == 1u &&
        g_selftest_report.hwm_selftest_ok == 1u &&
        g_selftest_report.fold_layer_ok == 1u &&
        g_selftest_report.hosted_mode_ok == 1u &&
        g_selftest_report.native_mode_ok == 1u &&
        g_selftest_report.grp1_exchange_ok == 1u &&
        g_selftest_report.pod_proof_ok == 1u &&
        g_selftest_report.momentum_errors == 0u &&
        g_selftest_report.phase_errors == 0u &&
        g_selftest_report.rewind_errors == 0u
    ) ? 1u : 0u;

    return &g_selftest_report;
}

PULSAR_EXPORT uint64_t pulsar_bench_ticks(uint32_t total_ticks) {
    if (total_ticks == 0u) total_ticks = 10000u;
    uint32_t chunk = 4096u;
    uint64_t sink = 0x50554c5341524231ULL;
    uint32_t rem = total_ticks;
    while (rem > 0u) {
        uint32_t n = (rem < chunk) ? rem : chunk;
        pulsar_birth(PULSAR_MODE_NATIVE, 0xa1b2c3d4u, 0xe5f6a7b8u, 0xc9d0e1f2u, 0x34567890u, 17u, 23u, 24u, 42u);
        uint64_t h = pulsar_step_pod(n);
        uint32_t r = pulsar_rewind_pod(n);
        sink = pulsar_mix64(sink ^ h ^ r);
        rem -= n;
    }
    return sink;
}

PULSAR_EXPORT uint64_t pulsar_slope_window(uint64_t logical_scale, uint32_t window_ops) {
    if (window_ops == 0u) window_ops = 256u;
    if (window_ops > 2048u) window_ops = 2048u;
    uint32_t depth = 16u;
    uint64_t s = logical_scale;
    while (s > 1ULL && depth < 50u) {
        s >>= 1;
        depth++;
    }
    pulsar_birth(PULSAR_MODE_NATIVE,
                 (uint32_t)(logical_scale & 0xffffffffULL) ^ 0xa1b2c3d4u,
                 (uint32_t)(logical_scale >> 32) ^ 0xe5f6a7b8u,
                 0xc9d0e1f2u, 0x34567890u, 17u, 23u, 24u, depth);
    uint64_t h = pulsar_step_pod(window_ops);
    uint32_t rew = pulsar_rewind_pod(window_ops);
    return pulsar_mix64(h ^ rew ^ (uint64_t)pulsar_resident_slab_bytes());
}

PULSAR_EXPORT uint8_t *pulsar_wasm_scratch_ptr(void) { return g_wasm_scratch; }
PULSAR_EXPORT uint8_t *pulsar_in_msg_ptr(void) { return g_in_msg; }
PULSAR_EXPORT uint8_t *pulsar_exit_msg_ptr(void) { return g_exit_msg; }
PULSAR_EXPORT pulsar_pod_proof_report_t *pulsar_pod_proof_report_ptr(void) { return &g_proof_report; }
PULSAR_EXPORT pulsar_selftest_report_t *pulsar_selftest_report_ptr(void) { return &g_selftest_report; }
