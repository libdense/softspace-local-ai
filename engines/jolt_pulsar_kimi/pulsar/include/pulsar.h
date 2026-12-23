#ifndef PULSAR_H
#define PULSAR_H

/*
 * pulsar.h — freestanding iso c11 sovereign nested kinetic pod engine
 *
 * unifies hosted mode (warm-once trigonometric + n3a + n2 delta cell folding for
 * open-weight checkpoints), native mode (lossless innerface settling and nested
 * kinetic schools), zero-token native acoustic formant-cavity dialogue (`azm1` + `grp1`),
 * and 6-plane 4d cyonic cymatic manifold swirl on one verified cavity law over:
 *   - pbit (`237,600` b constant resident sparse manifold slab)
 *   - highwayman (`grp1` form-locked geometric round-point lateral line)
 *   - imp-9 `224` b incremental seals (`4 x 16` b pass-h carriers + `160` b oracle)
 *
 * strict iso c11 (-Wall -Wextra -Werror -ffp-contract=off), zero hot malloc,
 * zero external libraries, zero wasm imports.
 */

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "highwayman.h"

#ifdef __cplusplus
#define PULSAR_STATIC_ASSERT(cond, msg) static_assert((cond), msg)
extern "C" {
#else
#define PULSAR_STATIC_ASSERT(cond, msg) _Static_assert((cond), msg)
#endif

#ifdef __wasm__
#define PULSAR_EXPORT __attribute__((visibility("default")))
#else
#define PULSAR_EXPORT
#endif

/* ============================================================================
 * 1. canonical constants
 * ============================================================================ */

#define PULSAR_MODE_HOSTED          0u
#define PULSAR_MODE_NATIVE          1u

#define PULSAR_MAX_MEMBERS          32u
#define PULSAR_MAX_TICKS            65536u
#define PULSAR_SL2_MOD              65521u
#define PULSAR_COLLISION_GAP        32LL

#define PULSAR_PHASE_M              1474560000ULL
#define PULSAR_LAYER_MAGIC          0x52534c50u /* "PLSR" le */
#define PULSAR_BLOCK_SIZE           32u
#define PULSAR_VACUUM_U32           0x3f800000u

#define PULSAR_N3A_VACUUM           0u
#define PULSAR_N3A_TRIG_GEN         1u
#define PULSAR_N3A_TRIG_DELTA       2u
#define PULSAR_N3A_DIRECT           3u

#define PULSAR_FOLD_FLAG_V1_LEGACY          1u
#define PULSAR_FOLD_FLAG_V2_NATIVE_CYMATIC  2u
#define PULSAR_FOLD_FLAG_V2_HOSTED_H32_D4   3u

#define PULSAR_PBIT_SLAB_EXPECTED   237600u
#define PULSAR_HWM_ARENA_EXPECTED   34520u
#define PULSAR_QBIT_CAVITY_BYTES    4096u
#define PULSAR_ZKQX_COMPACT_RECEIPT 64u
#define PULSAR_ZKQX_BOUND_RECEIPT   96u

#define PULSAR_ACOUSTIC_MAGIC       0x314d5a41u /* "AZM1" le: native z_m acoustic formant frame */
#define PULSAR_SWIRL_4D_MAGIC       0x44345753u /* "SW4D" le: 6-plane 4d cyonic cymatic swirl */
#define PULSAR_ACOUSTIC_FRAME_LEN   256u
#define PULSAR_ACOUSTIC_BANDS       4u
#define PULSAR_ACOUSTIC_MAX_TURNS   16u
#define PULSAR_SWIRL_4D_MAX_TICKS   256u

/* ============================================================================
 * 2. fixed-layout structures (verified by _Static_assert)
 * ============================================================================ */

typedef struct {
    int64_t  pos;
    int64_t  vel;
    int64_t  phase;
    uint32_t w[4];
    uint32_t trit;       /* 0 = n3a quiet sleep, 2 = active boundary contact */
    uint32_t mode;       /* PULSAR_MODE_HOSTED or PULSAR_MODE_NATIVE */
    uint64_t pbit_bank;
    uint64_t pbit_coord;
} pulsar_member_t;
PULSAR_STATIC_ASSERT(sizeof(pulsar_member_t) == 64, "pulsar_member_t must be 64 b");

typedef struct {
    uint32_t mode;
    uint32_t member_count;
    uint32_t dyadic_depth;
    uint32_t ticks_elapsed;
    uint32_t quiet_sleep_checks;
    uint32_t collision_events;
    uint32_t law_zero_surprise_steps;
    uint32_t sparse_n2_surprises;
    uint32_t momentum_errors;
    uint32_t phase_errors;
    uint32_t rewind_errors;
    uint32_t pbit_slab_bytes;
    uint64_t logical_clones;
    uint64_t trajectory_hash;
    int64_t  total_momentum;
    int64_t  total_phase;
    uint64_t imp9_seal_lo;
    uint64_t imp9_seal_hi;
} pulsar_pod_status_t;
PULSAR_STATIC_ASSERT(sizeof(pulsar_pod_status_t) == 96, "pulsar_pod_status_t must be 96 b");

typedef struct {
    int32_t  amp_q16;
    uint32_t phase0;
    uint32_t dphase;
    int32_t  cayley_q16;
} pulsar_trig_params_t;
PULSAR_STATIC_ASSERT(sizeof(pulsar_trig_params_t) == 16, "pulsar_trig_params_t must be 16 b");

typedef struct {
    uint32_t magic;
    uint32_t layer_idx;
    uint32_t rows;
    uint32_t cols;
    uint32_t num_blocks;
    uint32_t payload_bytes;
    uint32_t quant_scale_bits;
    uint32_t n3a_vacuum_blocks;
    uint32_t n3a_trig_blocks;
    uint32_t n3a_delta_blocks;
    uint32_t n3a_direct_blocks;
    uint32_t flags;
} pulsar_layer_hdr_t;
PULSAR_STATIC_ASSERT(sizeof(pulsar_layer_hdr_t) == 48, "pulsar_layer_hdr_t must be 48 b");

/* canonical 224-byte imp-9 seal = 4 x 16 b pass-h normal-shell carriers + 160 b hwm_oracle160 */
typedef struct {
    hwm_particle16_t carriers[4];
    hwm_oracle160_t  oracle;
} pulsar_imp9_seal_t;
PULSAR_STATIC_ASSERT(sizeof(pulsar_imp9_seal_t) == 224, "pulsar_imp9_seal_t must be 224 b");

typedef struct {
    uint32_t ok;
    uint32_t plate_bytes;
    uint32_t point_count;
    uint32_t ring_count;
    uint32_t finders_ok;
    uint32_t rs_healed;
    uint32_t raw_lang_refused;
    uint32_t plaintext_leaks;
    uint32_t exit_decode_ok;
    uint32_t exit_msg_len;
    uint64_t field_digest;
} pulsar_grp1_report_t;
PULSAR_STATIC_ASSERT(sizeof(pulsar_grp1_report_t) == 48, "pulsar_grp1_report_t must be 48 b");

typedef struct {
    uint32_t member_count;
    uint32_t dyadic_depth;
    uint32_t ticks_run;
    uint32_t quiet_sleep_checks;
    uint32_t collision_events;
    uint32_t law_zero_surprise_steps;
    uint32_t sparse_n2_surprises;
    uint32_t pbit_slab_start;
    uint32_t pbit_slab_end;
    uint32_t hwm_arena_bytes;
    uint32_t grp1_point_count;
    uint32_t grp1_finders_ok;
    uint32_t grp1_rs_healed;
    uint32_t grp1_raw_lang_refused;
    uint32_t grp1_plaintext_leaks;
    uint32_t momentum_errors;
    uint32_t phase_errors;
    uint32_t rewind_errors;
    uint32_t exit_decode_ok;
    uint32_t exit_msg_len;
    uint64_t logical_clones;
    uint64_t trajectory_hash;
} pulsar_pod_proof_report_t;
PULSAR_STATIC_ASSERT(sizeof(pulsar_pod_proof_report_t) == 96, "pulsar_pod_proof_report_t must be 96 b");

typedef struct {
    uint32_t passed;
    uint32_t hosted_mode_ok;
    uint32_t native_mode_ok;
    uint32_t pbit_slab_bytes;
    uint32_t hwm_arena_bytes;
    uint32_t pbit_selftest_ok;
    uint32_t hwm_selftest_ok;
    uint32_t fold_layer_ok;
    uint32_t fold_tamper_rejected;
    uint32_t fold_tamper_tested;
    uint32_t grp1_exchange_ok;
    uint32_t grp1_raw_lang_refused;
    uint32_t grp1_rs_healed;
    uint32_t pod_proof_ok;
    uint32_t momentum_errors;
    uint32_t phase_errors;
    uint32_t rewind_errors;
    uint32_t pbit_tamper_rejected;
    uint32_t pbit_tamper_tested;
    uint32_t hwm_tamper_rejected;
    uint32_t hwm_tamper_tested;
    uint32_t selftest_hash;
    uint64_t pod_proof_hash;
    uint64_t logical_pbits;
    uint64_t logical_clones;
} pulsar_selftest_report_t;
PULSAR_STATIC_ASSERT(sizeof(pulsar_selftest_report_t) == 112, "pulsar_selftest_report_t must be 112 b");

typedef struct {
    pulsar_trig_params_t f0;
    pulsar_trig_params_t f1;
    pulsar_trig_params_t f2;
    pulsar_trig_params_t f3;
} pulsar_formant_chord_t;
PULSAR_STATIC_ASSERT(sizeof(pulsar_formant_chord_t) == 64, "pulsar_formant_chord_t must be 64 b");

typedef struct {
    uint32_t               magic;
    uint32_t               frame_idx;
    uint32_t               carrier[4];
    pulsar_formant_chord_t chord;
    int32_t                boundary_delta_q16;
    uint32_t               trit;
} pulsar_acoustic_frame_t;
PULSAR_STATIC_ASSERT(sizeof(pulsar_acoustic_frame_t) == 96, "pulsar_acoustic_frame_t must be 96 b");

typedef struct {
    uint32_t ok;
    uint32_t frames_encoded;
    uint32_t vowel_pure_frames;
    uint32_t consonant_frames;
    uint32_t dialogue_turns;
    uint32_t grp1_plate_bytes;
    uint32_t grp1_point_count;
    uint32_t grp1_finders_ok;
    uint32_t grp1_rs_healed;
    uint32_t raw_text_refused;
    uint32_t plaintext_leaks;
    uint32_t peel_reattach_errors;
    uint32_t phase_conserve_errors;
    uint32_t dialogue_rewind_errors;
    uint32_t pbit_rewind_errors;
    uint32_t pbit_slab_start;
    uint32_t pbit_slab_end;
    uint32_t text_tokens_used;
    uint32_t trig_energy_ppm;
    uint32_t pad0;
    uint64_t dialogue_hash;
    uint64_t reply_pcm_hash;
} pulsar_acoustic_report_t;
PULSAR_STATIC_ASSERT(sizeof(pulsar_acoustic_report_t) == 96, "pulsar_acoustic_report_t must be 96 b");

typedef struct {
    uint32_t ok;
    uint32_t ticks_run;
    uint32_t planes_per_tick;
    uint32_t phase_conserve_errors;
    uint32_t swirl_rewind_errors;
    uint32_t pbit_rewind_errors;
    uint32_t pbit_slab_start;
    uint32_t pbit_slab_end;
    uint32_t grp1_plate_bytes;
    uint32_t grp1_finders_ok;
    uint32_t grp1_rs_healed;
    uint32_t raw_text_refused;
    uint32_t plaintext_leaks;
    uint32_t pad0;
    int64_t  total_phase_init;
    int64_t  total_phase_final;
    uint64_t swirl_hash;
    uint64_t plate_digest;
} pulsar_swirl_4d_report_t;
PULSAR_STATIC_ASSERT(sizeof(pulsar_swirl_4d_report_t) == 88, "pulsar_swirl_4d_report_t must be 88 b");

typedef struct {
    uint32_t ok;
    uint32_t cavity_bytes;
    uint32_t particle_count;
    uint32_t capacity_slots;
    uint32_t rank_initial;
    uint32_t rank_coupled;
    uint32_t rank_final;
    int32_t  clock_a;
    int32_t  clock_b;
    int32_t  clock_outer;
    uint32_t steps_requested;
    uint32_t mesh_even_ok;
    uint32_t mesh_odd_ok;
    uint32_t rewind_errors;
    uint32_t exterior_history_bytes;
    uint32_t pbit_slab_bytes;
    uint64_t logical_radix_per_side;
    uint64_t cavity_hash_forward;
    uint64_t cavity_hash_rewind;
} pulsar_qbit_report_t;
PULSAR_STATIC_ASSERT(sizeof(pulsar_qbit_report_t) == 88, "pulsar_qbit_report_t must be 88 b");

typedef struct {
    uint32_t ok;
    uint32_t qbit_cavity_bytes;
    uint32_t payload_bytes;
    uint32_t grp1_plate_bytes;
    uint32_t wire_bytes;
    uint32_t one_bit_per_bit_ok;
    uint32_t wire_diff_bytes;
    uint32_t roundtrip_errors;
    uint32_t grp1_decode_ok;
    uint32_t negative_control_ok;
    uint32_t isolated_view_match;
    uint32_t compact_receipt_bytes;
    uint32_t bound_receipt_bytes;
    uint32_t rewind_errors;
    uint64_t wire_digest;
    uint64_t statement_digest;
    uint64_t exit_digest;
} pulsar_zkqx_report_t;
PULSAR_STATIC_ASSERT(sizeof(pulsar_zkqx_report_t) == 80, "pulsar_zkqx_report_t must be 80 b");

typedef struct {
    uint32_t ok;
    uint32_t dim;
    uint32_t inner_ticks;
    uint32_t tokens_touched;      /* Strictly 0 inside cymatic pod (Theorem A20!) */
    uint32_t spikes_encoded;
    uint32_t chords_encoded;
    uint32_t compressed_bytes;
    uint32_t pbit_slab_bytes;     /* Strictly 237,600 B invariant (Lean Theorem P4a!) */
    uint32_t rewind_errors;
    uint32_t cos_q16;             /* Reconstruction fidelity in Q16 (65536 = 1.0) */
    uint64_t cymatic_digest;
} pulsar_cymatic_thought_report_t;
PULSAR_STATIC_ASSERT(sizeof(pulsar_cymatic_thought_report_t) == 48, "pulsar_cymatic_thought_report_t must be 48 b");

/* ============================================================================
 * 3. public freestanding api (native c11 + 0-import wasm32-simd128)
 * ============================================================================ */

/* core pod lifecycle */
PULSAR_EXPORT int32_t  pulsar_birth(
    uint32_t mode,
    uint32_t w0, uint32_t w1, uint32_t w2, uint32_t w3,
    uint32_t shear_a, uint32_t shear_b,
    uint32_t member_count, uint32_t dyadic_depth
);

PULSAR_EXPORT uint64_t pulsar_step_pod(uint32_t ticks);
PULSAR_EXPORT uint32_t pulsar_rewind_pod(uint32_t ticks);
PULSAR_EXPORT uint32_t pulsar_resident_slab_bytes(void);
PULSAR_EXPORT uint32_t pulsar_hwm_arena_bytes(void);
PULSAR_EXPORT pulsar_pod_status_t *pulsar_pod_status(void);

/* hosted mode: warm-once trigonometric + n3a + n2 golomb-rice delta cell folding */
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
);

PULSAR_EXPORT int32_t pulsar_unfold_hosted_layer(
    const uint8_t      *folded_buf,
    size_t              folded_len,
    uint64_t            seed_key,
    float              *out_weights,
    uint32_t            out_elem_cap,
    pulsar_layer_hdr_t *hdr_out
);

PULSAR_EXPORT int32_t pulsar_verify_hosted_layer(
    const uint8_t *folded_buf,
    size_t         folded_len,
    uint64_t       seed_key
);

/* Campaign P6: dual-mode cymatic v2 layer folding (native Z_m K=2 + Zeckendorf / hosted H_32 + pbit D_4) */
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
);

PULSAR_EXPORT int32_t pulsar_unfold_cymatic_v2(
    const uint8_t      *folded_buf,
    size_t              folded_len,
    uint64_t            seed_key,
    float              *out_weights,
    uint32_t            out_elem_cap,
    pulsar_layer_hdr_t *hdr_out
);

/* Campaign P6: token-free cymatic inner-thought step strictly inside 237,600 B pbit vault */
PULSAR_EXPORT int32_t pulsar_cymatic_thought_step(
    const float                     *state_in,
    uint32_t                         dim,
    uint32_t                         inner_ticks,
    uint64_t                         seed_key,
    float                           *state_out,
    pulsar_cymatic_thought_report_t *report_out
);

/* lateral-line highwayman grp1 form-locked geometric round-point exchange */
PULSAR_EXPORT int32_t pulsar_grp1_exchange(
    const uint8_t        *msg_in,
    size_t                msg_len,
    uint8_t              *plate_out,
    size_t                plate_cap,
    size_t               *plate_len_out,
    uint8_t              *exit_msg_out,
    size_t                exit_msg_cap,
    pulsar_grp1_report_t *report_out
);

/* canonical severed 120b kinetic pod proof (reproduces 0x3c7dfa8875ed5b33 bit-exact) */
PULSAR_EXPORT uint64_t pulsar_run_pod_proof(
    uint32_t w0, uint32_t w1, uint32_t w2, uint32_t w3,
    uint32_t shear_a, uint32_t shear_b,
    uint32_t member_count, uint32_t dyadic_depth,
    uint32_t ticks, uint32_t msg_len
);

/* verification, benchmark, and scale-invariance metrology */
PULSAR_EXPORT pulsar_selftest_report_t *pulsar_selftest(uint32_t scale_iters);
PULSAR_EXPORT uint64_t                  pulsar_bench_ticks(uint32_t total_ticks);
PULSAR_EXPORT uint64_t                  pulsar_slope_window(uint64_t logical_scale, uint32_t window_ops);

/* wasm freestanding buffer accessors (zero heap, zero imports) */
PULSAR_EXPORT uint8_t                   *pulsar_wasm_scratch_ptr(void);
PULSAR_EXPORT uint8_t                   *pulsar_in_msg_ptr(void);
PULSAR_EXPORT uint8_t                   *pulsar_exit_msg_ptr(void);
PULSAR_EXPORT pulsar_pod_proof_report_t *pulsar_pod_proof_report_ptr(void);
PULSAR_EXPORT pulsar_selftest_report_t  *pulsar_selftest_report_ptr(void);

/* native zero-token acoustic formant-cavity codec & grp1 harmonic dialogue loop */
PULSAR_EXPORT int32_t pulsar_acoustic_encode_frame(
    const float             *pcm_in,
    uint32_t                 n_samples,
    uint32_t                 frame_idx,
    uint64_t                 seed_key,
    pulsar_acoustic_frame_t *out_frame
);

PULSAR_EXPORT int32_t pulsar_acoustic_decode_frame(
    const pulsar_acoustic_frame_t *frame,
    uint32_t                       n_samples,
    uint32_t                       peel_n2,
    float                         *out_pcm
);

PULSAR_EXPORT uint64_t pulsar_acoustic_dialogue_proof(
    uint32_t w0, uint32_t w1, uint32_t w2, uint32_t w3,
    uint32_t turns
);

PULSAR_EXPORT pulsar_acoustic_report_t *pulsar_acoustic_report_ptr(void);
PULSAR_EXPORT float                    *pulsar_acoustic_pcm_in_ptr(void);
PULSAR_EXPORT float                    *pulsar_acoustic_pcm_out_ptr(void);

/* reversible 6-plane 4d cyonic cymatic manifold swirl (galactic x deepseek x acoustic x kimi-nvidia) */
PULSAR_EXPORT uint64_t pulsar_swirl_4d_manifold(
    uint32_t ticks,
    uint64_t seed_galactic_x,
    uint64_t seed_deepseek_y,
    uint64_t seed_acoustic_z,
    uint64_t seed_tandem_w
);

PULSAR_EXPORT pulsar_swirl_4d_report_t *pulsar_swirl_4d_report_ptr(void);

/* qbit 4096-byte pass-h longitudinal a-mode + o(1) signed 28-bit clock transport */
PULSAR_EXPORT uint64_t pulsar_qbit_longitudinal_proof(
    int32_t steps_a,
    int32_t steps_b,
    int32_t steps_outer
);
PULSAR_EXPORT pulsar_qbit_report_t *pulsar_qbit_report_ptr(void);

/* zkqx 1-bit-per-bit differential qbit phase wire codec over authenticated grp1 lateral line */
PULSAR_EXPORT int32_t pulsar_zkqx_phase_encode(uint8_t *data, size_t len);
PULSAR_EXPORT int32_t pulsar_zkqx_phase_decode(uint8_t *data, size_t len);
PULSAR_EXPORT uint64_t pulsar_zkqx_wire_exchange(uint32_t msg_len);
PULSAR_EXPORT pulsar_zkqx_report_t *pulsar_zkqx_report_ptr(void);

#ifdef __cplusplus
}
#endif

#endif /* PULSAR_H */
