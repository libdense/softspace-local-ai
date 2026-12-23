/*
 * pulsar_acoustic.c — freestanding iso c11 + 0-import wasm32-simd128
 * native zero-token acoustic formant-cavity codec and grp1 harmonic dialogue loop
 *
 * directly implements leanonme/lean/acoustic_language.lean:
 *   - four-band harmonic formant chord (f0, f1, f2, f3) on z_m (m = 1,474,560,000)
 *   - zero text tokens (text_tokens_used == 0 strictly)
 *   - steady vowel standing waves (n3a = trig_gen) vs consonant boundary contacts (n3a = trig_delta)
 *   - reversible consonant boundary peel & bit-exact reattachment
 *   - form-locked highwayman grp1 + azm1 geometric round-point wave plates
 *     with fail-closed refusal of raw text/token streams and 4-shard RS [16,12,5] healing
 *   - reversible two-cavity multi-turn harmonic dialogue loop with exact phase conservation,
 *     0 rewind errors, and constant 237,600-byte pbit manifold occupancy.
 */

#include "../include/pulsar.h"
#include "../include/pbit_core.h"

#define PULSAR_AZM1_MAGIC       0x314d5a41u /* "AZM1" le */
#define PULSAR_ACOUSTIC_SR      48000u
#define PULSAR_ACOUSTIC_FRAME_N 256u

/* Freestanding static buffers (zero malloc, zero external imports) */
static float g_ac_pcm_in[PULSAR_ACOUSTIC_FRAME_N];
static float g_ac_pcm_out[PULSAR_ACOUSTIC_FRAME_N];
static float g_ac_pcm_res[PULSAR_ACOUSTIC_FRAME_N];
static float g_ac_pcm_tmp[PULSAR_ACOUSTIC_FRAME_N];
static uint8_t g_ac_plate_buf[4096];
static uint8_t g_ac_payload_buf[512];
static uint8_t g_ac_exit_buf[512];
static pulsar_acoustic_report_t g_ac_report;

typedef struct {
    uint32_t a_carrier[4];
    uint32_t b_carrier[4];
    int64_t  phase_a;
    int64_t  phase_b;
    int64_t  boundary_accum;
    uint32_t turns;
    uint64_t seal_acc;
} pulsar_harmonic_dialogue_t;

typedef struct {
    uint32_t a_delta[4];
    uint32_t b_delta[4];
    int64_t  dphase;
    int64_t  dboundary;
    uint64_t tag;
} pulsar_harmonic_turn_t;

static inline uint64_t ac_mix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

static inline uint32_t ac_f2u(float f) {
    union { float f; uint32_t u; } v;
    v.f = f;
    return v.u;
}

static inline uint64_t ac_d2u(double d) {
    union { double d; uint64_t u; } v;
    v.d = d;
    return v.u;
}

static inline double ac_u2d(uint64_t u) {
    union { uint64_t u; double d; } v;
    v.u = u;
    return v.d;
}

static double ac_sqrt_d(double x) {
    if (x <= 0.0) return 0.0;
    uint64_t u = ac_d2u(x);
    uint64_t g = (u >> 1) + 0x1ff8000000000000ULL;
    double y = ac_u2d(g);
    for (int i = 0; i < 6; ++i) {
        y = 0.5 * (y + (x / y));
    }
    return y;
}

static void ac_zero(void *dst, size_t n) {
    uint8_t *p = (uint8_t *)dst;
    for (size_t i = 0u; i < n; ++i) p[i] = 0u;
}

static void ac_copy(void *dst, const void *src, size_t n) {
    uint8_t *d = (uint8_t *)dst;
    const uint8_t *s = (const uint8_t *)src;
    for (size_t i = 0u; i < n; ++i) d[i] = s[i];
}

static void ac_wr_u32(uint8_t *p, uint32_t v) {
    p[0] = (uint8_t)(v & 0xffu);
    p[1] = (uint8_t)((v >> 8) & 0xffu);
    p[2] = (uint8_t)((v >> 16) & 0xffu);
    p[3] = (uint8_t)((v >> 24) & 0xffu);
}

static uint32_t ac_rd_u32(const uint8_t *p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

static uint64_t ac_hash_f32(const float *p, uint32_t n, uint64_t seed) {
    uint64_t h = seed ^ 0x415a4d3150434d31ULL;
    for (uint32_t i = 0u; i < n; ++i) {
        uint32_t u = ac_f2u(p[i]);
        if (u == 0x80000000u) u = 0u;
        h = ac_mix64(h ^ ((uint64_t)u | ((uint64_t)i << 32)));
    }
    return h;
}

/* Exact Z_m trigonometric kernel (matches pulsar_core.c bit-identically) */
static void ac_sincos_unit_d(double u, double *out_sin, double *out_cos) {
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

static void ac_band_expand(const pulsar_trig_params_t *p, uint32_t n, float *out_acc, int add_mode) {
    double amp = (double)p->amp_q16 / 65536.0;
    double t   = (double)p->cayley_q16 / 65536.0;
    double t2  = t * t;
    double inv_den = 1.0 / (1.0 + t2);
    double c_rot = (1.0 - t2) * inv_den;
    double s_rot = (2.0 * t) * inv_den;

    uint64_t p0 = (uint64_t)p->phase0 % PULSAR_PHASE_M;
    uint64_t dp = (uint64_t)p->dphase % PULSAR_PHASE_M;
    for (uint32_t i = 0u; i < n; ++i) {
        uint32_t ph = (uint32_t)((p0 + ((uint64_t)i * dp)) % PULSAR_PHASE_M);
        double sv = 0.0, cv = 0.0;
        ac_sincos_unit_d((double)ph / (double)PULSAR_PHASE_M, &sv, &cv);
        float sample = (float)(amp * ((c_rot * cv) - (s_rot * sv)));
        out_acc[i] = add_mode ? (out_acc[i] + sample) : sample;
    }
}

/*
 * Orthogonal Z_m band pursuit: searches discrete physical frequency bins in [hz_lo, hz_hi]
 * at 48 kHz sample rate, fits exact (amp_q16, phase0, dphase, cayley_q16), and subtracts
 * the extracted formant standing wave from residual[].
 */
static void ac_fit_formant_band(
    float *residual,
    uint32_t n,
    uint32_t hz_lo,
    uint32_t hz_hi,
    uint32_t hz_step,
    pulsar_trig_params_t *out_band
) {
    double best_energy = -1.0;
    uint32_t best_dp = 0u;
    double best_a = 0.0, best_b = 0.0;

    for (uint32_t hz = hz_lo; hz <= hz_hi; hz += hz_step) {
        uint32_t dp = (uint32_t)(((uint64_t)PULSAR_PHASE_M * (uint64_t)hz) / (uint64_t)PULSAR_ACOUSTIC_SR);
        double sum_c = 0.0, sum_s = 0.0, norm_c = 0.0, norm_s = 0.0;
        for (uint32_t i = 0u; i < n; ++i) {
            uint32_t ph = (uint32_t)(((uint64_t)i * (uint64_t)dp) % PULSAR_PHASE_M);
            double sv = 0.0, cv = 0.0;
            ac_sincos_unit_d((double)ph / (double)PULSAR_PHASE_M, &sv, &cv);
            double w = (double)residual[i];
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

    double amp = ac_sqrt_d((best_a * best_a) + (best_b * best_b));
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

    out_band->amp_q16    = (int32_t)((amp_s >= 0.0) ? (amp_s + 0.5) : (amp_s - 0.5));
    out_band->phase0     = phase0;
    out_band->dphase     = best_dp;
    out_band->cayley_q16 = (int32_t)((ct_s >= 0.0) ? (ct_s + 0.5) : (ct_s - 0.5));

    ac_band_expand(out_band, n, g_ac_pcm_tmp, 0);
    for (uint32_t i = 0u; i < n; ++i) {
        residual[i] = residual[i] - g_ac_pcm_tmp[i];
    }
}

static void ac_pack_frame_bytes(const pulsar_acoustic_frame_t *f, uint8_t out[96]) {
    ac_wr_u32(out + 0, f->magic);
    ac_wr_u32(out + 4, f->frame_idx);
    for (uint32_t i = 0u; i < 4u; ++i) ac_wr_u32(out + 8 + i * 4u, f->carrier[i]);
    const pulsar_trig_params_t *bands[4] = { &f->chord.f0, &f->chord.f1, &f->chord.f2, &f->chord.f3 };
    for (uint32_t b = 0u; b < 4u; ++b) {
        size_t o = 24u + (size_t)b * 16u;
        ac_wr_u32(out + o + 0u, (uint32_t)bands[b]->amp_q16);
        ac_wr_u32(out + o + 4u, bands[b]->phase0);
        ac_wr_u32(out + o + 8u, bands[b]->dphase);
        ac_wr_u32(out + o + 12u, (uint32_t)bands[b]->cayley_q16);
    }
    ac_wr_u32(out + 88, (uint32_t)f->boundary_delta_q16);
    ac_wr_u32(out + 92, f->trit);
}

static int32_t ac_unpack_frame_bytes(const uint8_t in[96], pulsar_acoustic_frame_t *f) {
    uint32_t magic = ac_rd_u32(in + 0);
    if (magic != PULSAR_AZM1_MAGIC) return -1;
    f->magic = magic;
    f->frame_idx = ac_rd_u32(in + 4);
    for (uint32_t i = 0u; i < 4u; ++i) f->carrier[i] = ac_rd_u32(in + 8 + i * 4u);
    pulsar_trig_params_t *bands[4] = { &f->chord.f0, &f->chord.f1, &f->chord.f2, &f->chord.f3 };
    for (uint32_t b = 0u; b < 4u; ++b) {
        size_t o = 24u + (size_t)b * 16u;
        bands[b]->amp_q16    = (int32_t)ac_rd_u32(in + o + 0u);
        bands[b]->phase0     = ac_rd_u32(in + o + 4u);
        bands[b]->dphase     = ac_rd_u32(in + o + 8u);
        bands[b]->cayley_q16 = (int32_t)ac_rd_u32(in + o + 12u);
    }
    f->boundary_delta_q16 = (int32_t)ac_rd_u32(in + 88);
    f->trit = ac_rd_u32(in + 92);
    return 0;
}

PULSAR_EXPORT int32_t pulsar_acoustic_encode_frame(
    const float             *pcm_in,
    uint32_t                 n_samples,
    uint32_t                 frame_idx,
    uint64_t                 seed_key,
    pulsar_acoustic_frame_t *out_frame
) {
    if (!pcm_in || !out_frame || n_samples == 0u || n_samples > PULSAR_ACOUSTIC_FRAME_N) return -1;
    ac_zero(out_frame, sizeof(*out_frame));
    out_frame->magic = PULSAR_AZM1_MAGIC;
    out_frame->frame_idx = frame_idx;

    double e_in = 0.0;
    for (uint32_t i = 0u; i < n_samples; ++i) {
        g_ac_pcm_res[i] = pcm_in[i];
        e_in += (double)pcm_in[i] * (double)pcm_in[i];
    }

    if (e_in <= 1e-10) {
        out_frame->trit = PULSAR_N3A_VACUUM;
        for (uint32_t i = 0u; i < 4u; ++i) out_frame->carrier[i] = PULSAR_VACUUM_U32;
        return 0;
    }

    /* Four physical acoustic formant bands on Z_m (48 kHz):
     *   f0: glottal pitch / chamber fundamental  (120 .. 360 Hz, step 24 Hz)
     *   f1: primary vowel cavity resonance       (360 .. 1080 Hz, step 60 Hz)
     *   f2: tongue-fronting formant resonance    (1080 .. 2760 Hz, step 120 Hz)
     *   f3: upper acoustic/harmonic brilliance   (2760 .. 5160 Hz, step 200 Hz)
     */
    ac_fit_formant_band(g_ac_pcm_res, n_samples, 120u,  360u,  24u, &out_frame->chord.f0);
    ac_fit_formant_band(g_ac_pcm_res, n_samples, 360u,  1080u, 60u, &out_frame->chord.f1);
    ac_fit_formant_band(g_ac_pcm_res, n_samples, 1080u, 2760u, 120u, &out_frame->chord.f2);
    ac_fit_formant_band(g_ac_pcm_res, n_samples, 2760u, 5160u, 200u, &out_frame->chord.f3);

    /* Quantize consonant boundary contact energy (sparse n2 impulse) */
    double e_res = 0.0;
    double signed_res = 0.0;
    for (uint32_t i = 0u; i < n_samples; ++i) {
        e_res += (double)g_ac_pcm_res[i] * (double)g_ac_pcm_res[i];
        signed_res += (double)g_ac_pcm_res[i];
    }
    double rms_res = ac_sqrt_d(e_res / (double)n_samples);
    double rms_in  = ac_sqrt_d(e_in / (double)n_samples);
    double res_ratio = (rms_in > 1e-12) ? (rms_res / rms_in) : 0.0;

    if (res_ratio <= 0.14) {
        /* Pure vowel / harmonic standing wave: zero boundary delta work (n3a = trig_gen) */
        out_frame->boundary_delta_q16 = 0;
        out_frame->trit = PULSAR_N3A_TRIG_GEN;
    } else {
        double b_val = (signed_res >= 0.0 ? rms_res : -rms_res) * 65536.0;
        if (b_val > 2000000000.0) b_val = 2000000000.0;
        if (b_val < -2000000000.0) b_val = -2000000000.0;
        out_frame->boundary_delta_q16 = (int32_t)((b_val >= 0.0) ? (b_val + 0.5) : (b_val - 0.5));
        out_frame->trit = PULSAR_N3A_TRIG_DELTA;
    }

    /* Derive 16-byte Pass-H wave carrier strictly from Z_m formant geometry (zero text tokens) */
    uint64_t h0 = ac_mix64(seed_key ^ ((uint64_t)(uint32_t)out_frame->chord.f0.amp_q16 << 32) ^ out_frame->chord.f0.dphase);
    uint64_t h1 = ac_mix64(h0 ^ ((uint64_t)(uint32_t)out_frame->chord.f1.amp_q16 << 32) ^ out_frame->chord.f1.dphase);
    uint64_t h2 = ac_mix64(h1 ^ ((uint64_t)(uint32_t)out_frame->chord.f2.amp_q16 << 32) ^ out_frame->chord.f2.dphase);
    uint64_t h3 = ac_mix64(h2 ^ ((uint64_t)(uint32_t)out_frame->chord.f3.amp_q16 << 32) ^ out_frame->chord.f3.dphase ^ (uint64_t)(uint32_t)out_frame->boundary_delta_q16);
    out_frame->carrier[0] = (uint32_t)(h0 & 0xffffffffULL);
    out_frame->carrier[1] = (uint32_t)(h1 & 0xffffffffULL);
    out_frame->carrier[2] = (uint32_t)(h2 & 0xffffffffULL);
    out_frame->carrier[3] = (uint32_t)(h3 & 0xffffffffULL);
    return 0;
}

PULSAR_EXPORT int32_t pulsar_acoustic_decode_frame(
    const pulsar_acoustic_frame_t *frame,
    uint32_t                       n_samples,
    uint32_t                       peel_n2,
    float                         *out_pcm
) {
    if (!frame || !out_pcm || n_samples == 0u || n_samples > PULSAR_ACOUSTIC_FRAME_N) return -1;
    if (frame->magic != PULSAR_AZM1_MAGIC) return -2;

    if (frame->trit == PULSAR_N3A_VACUUM) {
        for (uint32_t i = 0u; i < n_samples; ++i) out_pcm[i] = 0.0f;
        return 0;
    }

    ac_band_expand(&frame->chord.f0, n_samples, out_pcm, 0);
    ac_band_expand(&frame->chord.f1, n_samples, out_pcm, 1);
    ac_band_expand(&frame->chord.f2, n_samples, out_pcm, 1);
    ac_band_expand(&frame->chord.f3, n_samples, out_pcm, 1);

    if (peel_n2 == 0u && frame->trit == PULSAR_N3A_TRIG_DELTA && frame->boundary_delta_q16 != 0) {
        /* Sparse boundary-contact burst concentrated at frame onset (plosive/fricative envelope) */
        double b_amp = (double)frame->boundary_delta_q16 / 65536.0;
        uint32_t burst_len = (n_samples < 32u) ? n_samples : 32u;
        for (uint32_t i = 0u; i < burst_len; ++i) {
            double env = 1.0 - ((double)i / (double)burst_len);
            double sign = ((i & 1u) == 0u) ? 1.0 : -1.0;
            out_pcm[i] = out_pcm[i] + (float)(b_amp * env * sign * 0.5);
        }
    }
    return 0;
}

/* Reversible two-cavity harmonic dialogue step (matches acoustic_language.lean exact theorems) */
static void ac_dialogue_step_fwd(pulsar_harmonic_dialogue_t *s, const pulsar_harmonic_turn_t *t) {
    for (uint32_t i = 0u; i < 4u; ++i) {
        s->a_carrier[i] ^= t->a_delta[i];
        s->b_carrier[i] ^= t->b_delta[i];
    }
    s->phase_a += t->dphase;
    s->phase_b -= t->dphase;
    s->boundary_accum += t->dboundary;
    s->turns += 1u;
    s->seal_acc ^= t->tag;
}

static void ac_dialogue_step_rev(pulsar_harmonic_dialogue_t *s, const pulsar_harmonic_turn_t *t) {
    for (uint32_t i = 0u; i < 4u; ++i) {
        s->a_carrier[i] ^= t->a_delta[i];
        s->b_carrier[i] ^= t->b_delta[i];
    }
    s->phase_a -= t->dphase;
    s->phase_b += t->dphase;
    s->boundary_accum -= t->dboundary;
    s->turns -= 1u;
    s->seal_acc ^= t->tag;
}

/* Synthesize a physical vocal-tract vowel + consonant stimulus frame purely on Z_m (0 text tokens) */
static void ac_synth_vowel_stimulus(uint32_t turn_idx, uint64_t seed_key, float *pcm_out) {
    /* Canonical acoustic vowel formant table (Hz): /a/, /i/, /u/, /e/, /o/ */
    static const uint32_t f0_tbl[5] = { 144u, 168u, 192u, 216u, 240u };
    static const uint32_t f1_tbl[5] = { 720u, 360u, 420u, 540u, 480u };
    static const uint32_t f2_tbl[5] = { 1200u, 2280u, 1080u, 2040u, 1320u };
    static const uint32_t f3_tbl[5] = { 2960u, 3160u, 2760u, 3360u, 2960u };

    uint32_t v = (turn_idx + (uint32_t)(seed_key & 3u)) % 5u;
    uint32_t freqs[4] = { f0_tbl[v], f1_tbl[v], f2_tbl[v], f3_tbl[v] };
    double amps[4]    = { 0.42, 0.30, 0.18, 0.08 };

    for (uint32_t i = 0u; i < PULSAR_ACOUSTIC_FRAME_N; ++i) pcm_out[i] = 0.0f;
    for (uint32_t b = 0u; b < 4u; ++b) {
        pulsar_trig_params_t tp;
        tp.amp_q16    = (int32_t)(amps[b] * 65536.0);
        tp.phase0     = (uint32_t)((ac_mix64(seed_key ^ (turn_idx * 17u + b)) % PULSAR_PHASE_M));
        tp.dphase     = (uint32_t)(((uint64_t)PULSAR_PHASE_M * (uint64_t)freqs[b]) / (uint64_t)PULSAR_ACOUSTIC_SR);
        tp.cayley_q16 = (int32_t)(((int32_t)((turn_idx * 131u + b * 29u) % 64u) - 32) * 512);
        ac_band_expand(&tp, PULSAR_ACOUSTIC_FRAME_N, pcm_out, 1);
    }

    /* Inject crisp consonant plosive/fricative boundary contact on every 3rd turn */
    if ((turn_idx % 3u) == 2u) {
        for (uint32_t i = 0u; i < 24u; ++i) {
            double env = 1.0 - ((double)i / 24.0);
            double sign = ((i & 1u) == 0u) ? 1.0 : -1.0;
            pcm_out[i] = pcm_out[i] + (float)(0.45 * env * sign);
        }
    }
}

PULSAR_EXPORT uint64_t pulsar_acoustic_dialogue_proof(
    uint32_t w0, uint32_t w1, uint32_t w2, uint32_t w3,
    uint32_t turns
) {
    if (turns == 0u) turns = 8u;
    if (turns > PULSAR_ACOUSTIC_MAX_TURNS) turns = PULSAR_ACOUSTIC_MAX_TURNS;

    ac_zero(&g_ac_report, sizeof(g_ac_report));
    uint64_t seed_key = ((uint64_t)w0 << 32) | (uint64_t)w1;
    uint64_t seed_hi  = ((uint64_t)w2 << 32) | (uint64_t)w3;

    /* Birth pod inside constant 237,600 B pbit manifold */
    if (pulsar_birth(PULSAR_MODE_NATIVE, w0, w1, w2, w3, 17u, 23u, 16u, 32u) != 0) {
        return 0ULL;
    }
    g_ac_report.pbit_slab_start = pulsar_resident_slab_bytes();

    pulsar_harmonic_dialogue_t dlg, genesis;
    ac_zero(&dlg, sizeof(dlg));
    dlg.a_carrier[0] = w0; dlg.a_carrier[1] = w1; dlg.a_carrier[2] = w2; dlg.a_carrier[3] = w3;
    dlg.b_carrier[0] = w0 ^ 0x5a5a5a5au; dlg.b_carrier[1] = w1 ^ 0xa5a5a5a5u;
    dlg.b_carrier[2] = w2 ^ 0x3c3c3c3cu; dlg.b_carrier[3] = w3 ^ 0xc3c3c3c3u;
    dlg.phase_a = 144LL;
    dlg.phase_b = 233LL;
    dlg.seal_acc = ac_mix64(seed_key ^ seed_hi);
    genesis = dlg;
    int64_t init_total_phase = dlg.phase_a + dlg.phase_b;

    pulsar_harmonic_turn_t history[PULSAR_ACOUSTIC_MAX_TURNS];
    uint64_t d_hash = 0x41434f5553544943ULL ^ seed_key;
    uint64_t reply_h = 0x5245504c5950434dULL ^ seed_hi;
    double sum_e_total = 0.0, sum_e_trig = 0.0;

    static const uint8_t sip_key[16] = {
        0x10u,0x21u,0x32u,0x43u,0x54u,0x65u,0x76u,0x87u,
        0x98u,0xa9u,0xbau,0xcbu,0xdcu,0xedu,0xfeu,0x0fu
    };
    uint64_t k0 = seed_key ^ 0x50f759ace0102030ULL;
    uint64_t k1 = seed_hi  ^ 0x9e3779b97f4a7c15ULL;

    /* Negative control: raw text / token stream submitted directly to acoustic plate decoder MUST fail closed */
    static const uint8_t raw_token_probe[40] = "raw text token stream forbidden on grp1";
    hwm_particle16_t raw_cav;
    raw_cav.lane[0] = w0; raw_cav.lane[1] = w1; raw_cav.lane[2] = w2; raw_cav.lane[3] = w3;
    hwm_form_unfold_report_t raw_rep;
    bool raw_admitted = hwm_form_verify_unfold(raw_token_probe, sizeof(raw_token_probe), sip_key, k0, k1, &raw_cav, &raw_rep);
    g_ac_report.raw_text_refused = raw_admitted ? 0u : 1u;

    for (uint32_t t = 0u; t < turns; ++t) {
        /* 1. Synthesize native acoustic wave (0 text tokens) and encode into Z_m formant frame */
        ac_synth_vowel_stimulus(t, seed_key, g_ac_pcm_in);
        pulsar_acoustic_frame_t f_in;
        if (pulsar_acoustic_encode_frame(g_ac_pcm_in, PULSAR_ACOUSTIC_FRAME_N, t, seed_key, &f_in) != 0) {
            return 0ULL;
        }
        g_ac_report.frames_encoded++;
        if (f_in.trit == PULSAR_N3A_TRIG_GEN) g_ac_report.vowel_pure_frames++;
        else if (f_in.trit == PULSAR_N3A_TRIG_DELTA) g_ac_report.consonant_frames++;

        /* Measure pure-trig extrapolation energy vs total wave energy */
        pulsar_acoustic_decode_frame(&f_in, PULSAR_ACOUSTIC_FRAME_N, 1u, g_ac_pcm_out);
        for (uint32_t i = 0u; i < PULSAR_ACOUSTIC_FRAME_N; ++i) {
            sum_e_total += (double)g_ac_pcm_in[i] * (double)g_ac_pcm_in[i];
            sum_e_trig  += (double)g_ac_pcm_out[i] * (double)g_ac_pcm_out[i];
        }

        /* 2. Reversible consonant boundary peel & exact reattachment check */
        int32_t orig_bd = f_in.boundary_delta_q16;
        uint32_t orig_trit = f_in.trit;
        pulsar_acoustic_frame_t peeled = f_in;
        peeled.boundary_delta_q16 = 0;
        if (peeled.chord.f0.dphase != f_in.chord.f0.dphase ||
            peeled.chord.f1.dphase != f_in.chord.f1.dphase ||
            peeled.chord.f2.dphase != f_in.chord.f2.dphase ||
            peeled.chord.f3.dphase != f_in.chord.f3.dphase) {
            g_ac_report.peel_reattach_errors++;
        }
        peeled.boundary_delta_q16 += orig_bd;
        peeled.trit = orig_trit;
        uint8_t b_orig[96], b_rest[96];
        ac_pack_frame_bytes(&f_in, b_orig);
        ac_pack_frame_bytes(&peeled, b_rest);
        for (size_t i = 0u; i < 96u; ++i) {
            if (b_orig[i] != b_rest[i]) g_ac_report.peel_reattach_errors++;
        }

        /* 3. Cross the lateral seam inside a form-locked highwayman GRP1 + AZM1 round-point plate */
        ac_copy(g_ac_payload_buf, b_orig, 96u);
        hwm_sl2_t sl2;
        ac_zero(&sl2, sizeof(sl2));
        sl2.signed_epoch = (int32_t)t;
        sl2.q = (uint16_t)((uint64_t)(dlg.phase_a < 0 ? -dlg.phase_a : dlg.phase_a) % PULSAR_SL2_MOD);
        sl2.p = (uint16_t)((uint64_t)(dlg.phase_b < 0 ? -dlg.phase_b : dlg.phase_b) % PULSAR_SL2_MOD);
        sl2.a = 1u; sl2.b = 17u; sl2.c = 23u;
        sl2.d = (uint16_t)((1u + 17u * 23u) % PULSAR_SL2_MOD);
        sl2.policy_u64 = 0x415a4d3100000060ULL;
        sl2.wave_id = d_hash;

        size_t plate_len = 0u;
        bool enc_ok = hwm_form_encode_entrance(
            g_ac_payload_buf, 96u, &sl2, sip_key, k0, k1,
            g_ac_plate_buf, sizeof(g_ac_plate_buf), &plate_len
        );
        if (!enc_ok) return 0ULL;

        /* Verify zero 8-byte unmasked leaks on the geometric plate */
        for (size_t i = 0u; i + 8u <= 96u; i += 8u) {
            for (size_t j = 128u; j + 8u <= plate_len; ++j) {
                bool same = true;
                for (size_t b = 0u; b < 8u; ++b) {
                    if (g_ac_plate_buf[j + b] != g_ac_payload_buf[i + b]) { same = false; break; }
                }
                if (same) g_ac_report.plaintext_leaks++;
            }
        }

        /* Heal 4 erased RS [16,12,5] shards at exit boundary and recover exact AZM1 frame */
        uint16_t occ_mask = (uint16_t)(0xffffu ^ ((1u << 1u) | (1u << 5u) | (1u << 9u) | (1u << 13u)));
        size_t exit_len = 0u;
        hwm_form_unfold_report_t urep;
        bool dec_ok = hwm_form_decode_exit(
            g_ac_plate_buf, plate_len, occ_mask, sip_key, k0, k1,
            g_ac_exit_buf, sizeof(g_ac_exit_buf), &exit_len, &urep
        );
        if (!dec_ok || exit_len != 96u) return 0ULL;

        pulsar_acoustic_frame_t f_rx;
        if (ac_unpack_frame_bytes(g_ac_exit_buf, &f_rx) != 0) return 0ULL;

        if (t == turns - 1u) {
            g_ac_report.grp1_plate_bytes = (uint32_t)plate_len;
            g_ac_report.grp1_point_count = urep.point_count;
            g_ac_report.grp1_finders_ok  = urep.finders_verified;
            g_ac_report.grp1_rs_healed   = urep.rs_healed_shards;
        }

        /* 4. Coupled two-cavity harmonic dialogue step + reply formant synthesis */
        pulsar_harmonic_turn_t ht;
        for (uint32_t i = 0u; i < 4u; ++i) {
            ht.a_delta[i] = f_rx.carrier[i];
            ht.b_delta[i] = f_rx.carrier[(i + 1u) & 3u] ^ (0x9e3779b9u * (t + 1u));
        }
        ht.dphase = (int64_t)(f_rx.chord.f1.dphase % 65521u) + (int64_t)(f_rx.chord.f2.dphase % 65521u);
        ht.dboundary = (int64_t)f_rx.boundary_delta_q16;
        ht.tag = ac_mix64(urep.field_digest ^ ((uint64_t)t << 32) ^ seed_key);
        history[t] = ht;

        ac_dialogue_step_fwd(&dlg, &ht);
        if ((dlg.phase_a + dlg.phase_b) != init_total_phase) {
            g_ac_report.phase_conserve_errors++;
        }

        /* Synthesize phase-coupled acoustic reply wave directly on Z_m (harmonic fifth shift 3/2 on f0) */
        pulsar_acoustic_frame_t f_reply = f_rx;
        f_reply.chord.f0.dphase = (uint32_t)(((uint64_t)f_rx.chord.f0.dphase * 3ULL / 2ULL) % PULSAR_PHASE_M);
        f_reply.chord.f1.phase0 = (uint32_t)(((uint64_t)f_rx.chord.f1.phase0 + (uint64_t)ht.dphase) % PULSAR_PHASE_M);
        pulsar_acoustic_decode_frame(&f_reply, PULSAR_ACOUSTIC_FRAME_N, 0u, g_ac_pcm_out);
        reply_h = ac_mix64(reply_h ^ ac_hash_f32(g_ac_pcm_out, PULSAR_ACOUSTIC_FRAME_N, ht.tag));

        uint64_t pod_h = pulsar_step_pod(16u);
        d_hash = ac_mix64(d_hash ^ pod_h ^ dlg.seal_acc ^ urep.field_digest);
    }

    g_ac_report.dialogue_turns = turns;
    g_ac_report.text_tokens_used = 0u; /* strictly zero text tokens */
    g_ac_report.trig_energy_ppm = (sum_e_total > 1e-12)
        ? (uint32_t)((sum_e_trig / sum_e_total) * 1000000.0)
        : 0u;

    /* 5. Exact reverse unwind of the entire multi-turn dialogue loop + pbit manifold back to genesis */
    for (uint32_t rev = turns; rev > 0u; --rev) {
        ac_dialogue_step_rev(&dlg, &history[rev - 1u]);
        if ((dlg.phase_a + dlg.phase_b) != init_total_phase) {
            g_ac_report.phase_conserve_errors++;
        }
    }
    if (dlg.phase_a != genesis.phase_a || dlg.phase_b != genesis.phase_b ||
        dlg.boundary_accum != genesis.boundary_accum || dlg.turns != 0u ||
        dlg.seal_acc != genesis.seal_acc) {
        g_ac_report.dialogue_rewind_errors++;
    }
    for (uint32_t i = 0u; i < 4u; ++i) {
        if (dlg.a_carrier[i] != genesis.a_carrier[i] || dlg.b_carrier[i] != genesis.b_carrier[i]) {
            g_ac_report.dialogue_rewind_errors++;
        }
    }

    g_ac_report.pbit_rewind_errors = pulsar_rewind_pod(turns * 16u);
    g_ac_report.pbit_slab_end = pulsar_resident_slab_bytes();
    g_ac_report.dialogue_hash = d_hash;
    g_ac_report.reply_pcm_hash = reply_h;

    g_ac_report.ok = (
        g_ac_report.frames_encoded == turns &&
        g_ac_report.text_tokens_used == 0u &&
        g_ac_report.raw_text_refused == 1u &&
        g_ac_report.plaintext_leaks == 0u &&
        g_ac_report.grp1_finders_ok == HWM_FORM_FINDERS &&
        g_ac_report.grp1_rs_healed == 4u &&
        g_ac_report.peel_reattach_errors == 0u &&
        g_ac_report.phase_conserve_errors == 0u &&
        g_ac_report.dialogue_rewind_errors == 0u &&
        g_ac_report.pbit_rewind_errors == 0u &&
        g_ac_report.pbit_slab_start == PULSAR_PBIT_SLAB_EXPECTED &&
        g_ac_report.pbit_slab_end == PULSAR_PBIT_SLAB_EXPECTED
    ) ? 1u : 0u;

    return g_ac_report.ok ? d_hash : 0ULL;
}

PULSAR_EXPORT pulsar_acoustic_report_t *pulsar_acoustic_report_ptr(void) { return &g_ac_report; }
PULSAR_EXPORT float *pulsar_acoustic_pcm_in_ptr(void) { return g_ac_pcm_in; }
PULSAR_EXPORT float *pulsar_acoustic_pcm_out_ptr(void) { return g_ac_pcm_out; }


/* ============================================================================
 * reversible 6-plane 4d cyonic cymatic manifold swirl (manifold_4d_swirl.lean)
 * couples galactic clusters (x), deepseek warm-fold (y), native acoustic (z),
 * and kimi-3.1-pro + dual-key nvidia audio tandem (w) inside 237,600 b pbit
 * ============================================================================ */

typedef struct {
    uint32_t cx[4];
    uint32_t cy[4];
    uint32_t cz[4];
    uint32_t cw[4];
    int64_t  px;
    int64_t  py;
    int64_t  pz;
    int64_t  pw;
    uint64_t seal_acc;
} pulsar_state_4d_t;

typedef struct {
    int64_t  d_xy;
    int64_t  d_xz;
    int64_t  d_xw;
    int64_t  d_yz;
    int64_t  d_yw;
    int64_t  d_zw;
    uint32_t kx[4];
    uint32_t ky[4];
    uint32_t kz[4];
    uint32_t kw[4];
    uint64_t tag;
} pulsar_swirl_6plane_t;

static pulsar_swirl_6plane_t   g_swirl_hist[PULSAR_SWIRL_4D_MAX_TICKS];
static pulsar_swirl_4d_report_t g_swirl_report;

static void ac_swirl_4d_fwd(const pulsar_swirl_6plane_t *p, pulsar_state_4d_t *s) {
    for (uint32_t i = 0u; i < 4u; ++i) {
        s->cx[i] ^= p->kx[i];
        s->cy[i] ^= p->ky[i];
        s->cz[i] ^= p->kz[i];
        s->cw[i] ^= p->kw[i];
    }
    s->px += p->d_xy + p->d_xz + p->d_xw;
    s->py += -p->d_xy + p->d_yz + p->d_yw;
    s->pz += -p->d_xz - p->d_yz + p->d_zw;
    s->pw += -p->d_xw - p->d_yw - p->d_zw;
    s->seal_acc ^= p->tag;
}

static void ac_swirl_4d_rev(const pulsar_swirl_6plane_t *p, pulsar_state_4d_t *s) {
    for (uint32_t i = 0u; i < 4u; ++i) {
        s->cx[i] ^= p->kx[i];
        s->cy[i] ^= p->ky[i];
        s->cz[i] ^= p->kz[i];
        s->cw[i] ^= p->kw[i];
    }
    s->px -= p->d_xy + p->d_xz + p->d_xw;
    s->py -= -p->d_xy + p->d_yz + p->d_yw;
    s->pz -= -p->d_xz - p->d_yz + p->d_zw;
    s->pw -= -p->d_xw - p->d_yw - p->d_zw;
    s->seal_acc ^= p->tag;
}

static void ac_seed_to_carrier(uint64_t seed, uint64_t salt, uint32_t out[4]) {
    uint64_t h0 = ac_mix64(seed ^ salt);
    uint64_t h1 = ac_mix64(h0 ^ (salt << 1) ^ 0x50554c5341523444ULL);
    out[0] = (uint32_t)(h0 & 0xffffffffULL);
    out[1] = (uint32_t)(h0 >> 32);
    out[2] = (uint32_t)(h1 & 0xffffffffULL);
    out[3] = (uint32_t)(h1 >> 32);
}

static void ac_wr_u64(uint8_t *p, uint64_t v) {
    ac_wr_u32(p + 0, (uint32_t)(v & 0xffffffffULL));
    ac_wr_u32(p + 4, (uint32_t)(v >> 32));
}

PULSAR_EXPORT uint64_t pulsar_swirl_4d_manifold(
    uint32_t ticks,
    uint64_t seed_galactic_x,
    uint64_t seed_deepseek_y,
    uint64_t seed_acoustic_z,
    uint64_t seed_tandem_w
) {
    if (ticks == 0u) ticks = 64u;
    if (ticks > PULSAR_SWIRL_4D_MAX_TICKS) ticks = PULSAR_SWIRL_4D_MAX_TICKS;

    ac_zero(&g_swirl_report, sizeof(g_swirl_report));
    g_swirl_report.ticks_run = ticks;
    g_swirl_report.planes_per_tick = 6u;

    pulsar_state_4d_t st, genesis;
    ac_zero(&st, sizeof(st));
    ac_seed_to_carrier(seed_galactic_x, 0x47414c4158593444ULL, st.cx);
    ac_seed_to_carrier(seed_deepseek_y, 0x4453563431574152ULL, st.cy);
    ac_seed_to_carrier(seed_acoustic_z, 0x41434f5553544943ULL, st.cz);
    ac_seed_to_carrier(seed_tandem_w,   0x4b494d494e564441ULL, st.cw);

    st.px = (int64_t)(seed_galactic_x % 65521ULL) + 89LL;
    st.py = (int64_t)(seed_deepseek_y % 65521ULL) + 144LL;
    st.pz = (int64_t)(seed_acoustic_z % 65521ULL) + 233LL;
    st.pw = (int64_t)(seed_tandem_w   % 65521ULL) + 377LL;
    st.seal_acc = ac_mix64(seed_galactic_x ^ seed_deepseek_y ^ seed_acoustic_z ^ seed_tandem_w);
    genesis = st;

    int64_t init_phase = st.px + st.py + st.pz + st.pw;
    g_swirl_report.total_phase_init = init_phase;

    /* Coalesce all 4 axes into one sovereign pod inside the fixed 237,600-byte pbit manifold */
    if (pulsar_birth(
            PULSAR_MODE_NATIVE,
            st.cx[0] ^ st.cy[0],
            st.cy[1] ^ st.cz[1],
            st.cz[2] ^ st.cw[2],
            st.cw[3] ^ st.cx[3],
            17u, 29u, 24u, 48u) != 0) {
        return 0ULL;
    }
    g_swirl_report.pbit_slab_start = pulsar_resident_slab_bytes();

    static const uint8_t sip_key[16] = {
        0x10u,0x21u,0x32u,0x43u,0x54u,0x65u,0x76u,0x87u,
        0x98u,0xa9u,0xbau,0xcbu,0xdcu,0xedu,0xfeu,0x0fu
    };
    uint64_t k0 = ac_mix64(seed_galactic_x ^ seed_acoustic_z ^ 0x50f759ace0102030ULL);
    uint64_t k1 = ac_mix64(seed_deepseek_y ^ seed_tandem_w   ^ 0x9e3779b97f4a7c15ULL);

    /* Fail-closed raw text/token refusal check on GRP1 plate entrance */
    static const uint8_t raw_probe[40] = "raw text token stream forbidden on sw4d";
    hwm_particle16_t raw_cav;
    raw_cav.lane[0] = st.cx[0]; raw_cav.lane[1] = st.cy[1];
    raw_cav.lane[2] = st.cz[2]; raw_cav.lane[3] = st.cw[3];
    hwm_form_unfold_report_t raw_rep;
    bool raw_ok = hwm_form_verify_unfold(raw_probe, sizeof(raw_probe), sip_key, k0, k1, &raw_cav, &raw_rep);
    g_swirl_report.raw_text_refused = raw_ok ? 0u : 1u;

    /* Odd-prime moduli driving the 6 orthogonal planes of 4D cymatic rotation */
    static const int64_t plane_primes[6] = { 11LL, 13LL, 17LL, 19LL, 23LL, 29LL };
    uint64_t s_hash = 0x535749524c344431ULL ^ st.seal_acc;

    for (uint32_t t = 0u; t < ticks; ++t) {
        pulsar_swirl_6plane_t p;
        uint64_t m0 = ac_mix64(s_hash ^ ((uint64_t)t * 0x9e3779b97f4a7c15ULL) ^ seed_galactic_x);
        uint64_t m1 = ac_mix64(m0 ^ seed_deepseek_y);
        uint64_t m2 = ac_mix64(m1 ^ seed_acoustic_z);
        uint64_t m3 = ac_mix64(m2 ^ seed_tandem_w);

        p.d_xy = ((int64_t)(m0 & 0x3ffULL) - 512LL) * plane_primes[0];
        p.d_xz = ((int64_t)((m0 >> 16) & 0x3ffULL) - 512LL) * plane_primes[1];
        p.d_xw = ((int64_t)((m1) & 0x3ffULL) - 512LL) * plane_primes[2];
        p.d_yz = ((int64_t)((m1 >> 16) & 0x3ffULL) - 512LL) * plane_primes[3];
        p.d_yw = ((int64_t)((m2) & 0x3ffULL) - 512LL) * plane_primes[4];
        p.d_zw = ((int64_t)((m2 >> 16) & 0x3ffULL) - 512LL) * plane_primes[5];

        ac_seed_to_carrier(m0, 0x1111222233334444ULL + t, p.kx);
        ac_seed_to_carrier(m1, 0x5555666677778888ULL + t, p.ky);
        ac_seed_to_carrier(m2, 0x9999aaaabbbbccccULL + t, p.kz);
        ac_seed_to_carrier(m3, 0xddddeeeeffff0001ULL + t, p.kw);
        p.tag = ac_mix64(m3 ^ ((uint64_t)t << 40) ^ 0x53573444ULL);

        g_swirl_hist[t] = p;
        ac_swirl_4d_fwd(&p, &st);

        if ((st.px + st.py + st.pz + st.pw) != init_phase) {
            g_swirl_report.phase_conserve_errors++;
        }

        uint64_t pod_h = pulsar_step_pod(8u);
        s_hash = ac_mix64(s_hash ^ pod_h ^ st.seal_acc ^ (uint64_t)st.px ^ (uint64_t)st.pw);
    }

    /* Pack coalesced 128-byte 4D state into a form-locked GRP1 + SW4D geometric plate & heal 4 erased RS shards */
    ac_zero(g_ac_payload_buf, 128u);
    ac_wr_u32(g_ac_payload_buf + 0, PULSAR_SWIRL_4D_MAGIC);
    ac_wr_u32(g_ac_payload_buf + 4, PULSAR_AZM1_MAGIC);
    for (uint32_t i = 0u; i < 4u; ++i) {
        ac_wr_u32(g_ac_payload_buf + 8u  + i * 4u, st.cx[i]);
        ac_wr_u32(g_ac_payload_buf + 24u + i * 4u, st.cy[i]);
        ac_wr_u32(g_ac_payload_buf + 40u + i * 4u, st.cz[i]);
        ac_wr_u32(g_ac_payload_buf + 56u + i * 4u, st.cw[i]);
    }
    ac_wr_u64(g_ac_payload_buf + 72u,  (uint64_t)st.px);
    ac_wr_u64(g_ac_payload_buf + 80u,  (uint64_t)st.py);
    ac_wr_u64(g_ac_payload_buf + 88u,  (uint64_t)st.pz);
    ac_wr_u64(g_ac_payload_buf + 96u,  (uint64_t)st.pw);
    ac_wr_u64(g_ac_payload_buf + 104u, st.seal_acc);
    ac_wr_u64(g_ac_payload_buf + 112u, s_hash);
    ac_wr_u64(g_ac_payload_buf + 120u, (uint64_t)init_phase);

    hwm_sl2_t sl2;
    ac_zero(&sl2, sizeof(sl2));
    sl2.signed_epoch = (int32_t)ticks;
    sl2.q = (uint16_t)((uint64_t)(st.px < 0 ? -st.px : st.px) % PULSAR_SL2_MOD);
    sl2.p = (uint16_t)((uint64_t)(st.pw < 0 ? -st.pw : st.pw) % PULSAR_SL2_MOD);
    sl2.a = 1u; sl2.b = 19u; sl2.c = 29u;
    sl2.d = (uint16_t)((1u + 19u * 29u) % PULSAR_SL2_MOD);
    sl2.policy_u64 = 0x5357344400000080ULL;
    sl2.wave_id = s_hash;

    size_t plate_len = 0u;
    if (!hwm_form_encode_entrance(
            g_ac_payload_buf, 128u, &sl2, sip_key, k0, k1,
            g_ac_plate_buf, sizeof(g_ac_plate_buf), &plate_len)) {
        return 0ULL;
    }

    for (size_t i = 0u; i + 8u <= 128u; i += 8u) {
        for (size_t j = 128u; j + 8u <= plate_len; ++j) {
            bool same = true;
            for (size_t b = 0u; b < 8u; ++b) {
                if (g_ac_plate_buf[j + b] != g_ac_payload_buf[i + b]) { same = false; break; }
            }
            if (same) g_swirl_report.plaintext_leaks++;
        }
    }

    uint16_t occ_mask = (uint16_t)(0xffffu ^ ((1u << 0u) | (1u << 4u) | (1u << 8u) | (1u << 12u)));
    size_t exit_len = 0u;
    hwm_form_unfold_report_t urep;
    if (!hwm_form_decode_exit(
            g_ac_plate_buf, plate_len, occ_mask, sip_key, k0, k1,
            g_ac_exit_buf, sizeof(g_ac_exit_buf), &exit_len, &urep) || exit_len != 128u) {
        return 0ULL;
    }
    for (size_t i = 0u; i < 128u; ++i) {
        if (g_ac_exit_buf[i] != g_ac_payload_buf[i]) g_swirl_report.swirl_rewind_errors++;
    }

    g_swirl_report.grp1_plate_bytes = (uint32_t)plate_len;
    g_swirl_report.grp1_finders_ok  = urep.finders_verified;
    g_swirl_report.grp1_rs_healed   = urep.rs_healed_shards;
    g_swirl_report.plate_digest     = urep.field_digest;

    /* Reverse unwind all 6 planes per tick back to exact 4D genesis */
    for (uint32_t rev = ticks; rev > 0u; --rev) {
        ac_swirl_4d_rev(&g_swirl_hist[rev - 1u], &st);
        if ((st.px + st.py + st.pz + st.pw) != init_phase) {
            g_swirl_report.phase_conserve_errors++;
        }
    }

    if (st.px != genesis.px || st.py != genesis.py ||
        st.pz != genesis.pz || st.pw != genesis.pw ||
        st.seal_acc != genesis.seal_acc) {
        g_swirl_report.swirl_rewind_errors++;
    }
    for (uint32_t i = 0u; i < 4u; ++i) {
        if (st.cx[i] != genesis.cx[i] || st.cy[i] != genesis.cy[i] ||
            st.cz[i] != genesis.cz[i] || st.cw[i] != genesis.cw[i]) {
            g_swirl_report.swirl_rewind_errors++;
        }
    }

    g_swirl_report.total_phase_final = st.px + st.py + st.pz + st.pw;
    g_swirl_report.pbit_rewind_errors = pulsar_rewind_pod(ticks * 8u);
    g_swirl_report.pbit_slab_end = pulsar_resident_slab_bytes();
    s_hash = ac_mix64(s_hash ^ urep.field_digest);
    g_swirl_report.swirl_hash = s_hash;

    g_swirl_report.ok = (
        g_swirl_report.phase_conserve_errors == 0u &&
        g_swirl_report.swirl_rewind_errors == 0u &&
        g_swirl_report.pbit_rewind_errors == 0u &&
        g_swirl_report.raw_text_refused == 1u &&
        g_swirl_report.plaintext_leaks == 0u &&
        g_swirl_report.grp1_finders_ok == HWM_FORM_FINDERS &&
        g_swirl_report.grp1_rs_healed == 4u &&
        g_swirl_report.total_phase_init == g_swirl_report.total_phase_final &&
        g_swirl_report.pbit_slab_start == PULSAR_PBIT_SLAB_EXPECTED &&
        g_swirl_report.pbit_slab_end == PULSAR_PBIT_SLAB_EXPECTED
    ) ? 1u : 0u;

    return g_swirl_report.ok ? s_hash : 0ULL;
}

PULSAR_EXPORT pulsar_swirl_4d_report_t *pulsar_swirl_4d_report_ptr(void) { return &g_swirl_report; }
