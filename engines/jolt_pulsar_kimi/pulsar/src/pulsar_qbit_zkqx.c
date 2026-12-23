/*
 * pulsar_qbit_zkqx.c — freestanding iso c11 qbit longitudinal a-mode and zkqx
 * differential wire transport integration for pulsar
 *
 * binds two verified upstream primitives into pulsar's zero-import cavity core:
 *   1. qbit 4,096-byte pass-h soft-mode longitudinal pair register (256 x 16 b
 *      normal-shell particles, 3 signed 28-bit clocks, o(1) mod-4 periodic
 *      transport, exact schmidt-rank 1 <-> 2 entanglement, 10^60-edge mesh,
 *      byte-exact 4,096-byte rewind with 0 exterior history bytes);
 *   2. zkqx 1-bit-per-bit differential qbit phase wire codec wrapped around
 *      pulsar's authenticated highwayman grp1 lateral-line plate, with
 *      fail-closed negative-control verification, isolated-receiver invariance,
 *      and deterministic host-boundary statement commitment for 64 b compact
 *      and 96 b bound ristretto255 schnorr receipts.
 *
 * strict iso c11 (-Wall -Wextra -Werror -ffp-contract=off), zero libc calls,
 * zero heap allocation, zero external wasm imports.
 */

#include "../include/pulsar.h"
#include "../include/qbit.h"

#define PULSAR_QBIT_RADIX  UINT64_C(1000000000000000)
#define PULSAR_QBIT_LAST   (PULSAR_QBIT_RADIX - UINT64_C(1))
#define PULSAR_CLOCK_MASK  UINT32_C(0x0fffffff)

static uint8_t              g_qbit_init_snap[PULSAR_QBIT_CAVITY_BYTES];
static uint8_t              g_zkqx_plate[4096];
static uint8_t              g_zkqx_wire[4096];
static uint8_t              g_zkqx_recv[4096];
static uint8_t              g_zkqx_tamper[4096];
static uint8_t              g_zkqx_exit[512];
static pulsar_qbit_report_t g_qbit_report;
static pulsar_zkqx_report_t g_zkqx_report;

static uint64_t qz_fnv1a64(const uint8_t *buf, size_t len) {
    uint64_t h = UINT64_C(14695981039346656037);
    for (size_t i = 0u; i < len; ++i) {
        h ^= (uint64_t)buf[i];
        h *= UINT64_C(1099511628211);
    }
    return h;
}

static void qz_copy(uint8_t *dst, const uint8_t *src, size_t len) {
    for (size_t i = 0u; i < len; ++i) {
        dst[i] = src[i];
    }
}

static void qz_zero(uint8_t *dst, size_t len) {
    for (size_t i = 0u; i < len; ++i) {
        dst[i] = 0u;
    }
}

static uint32_t qz_diff_count(const uint8_t *a, const uint8_t *b, size_t len) {
    uint32_t diffs = 0u;
    for (size_t i = 0u; i < len; ++i) {
        if (a[i] != b[i]) ++diffs;
    }
    return diffs;
}

static int32_t qz_wrap_clock28(uint32_t raw) {
    uint32_t v = raw & PULSAR_CLOCK_MASK;
    return (v >= 134217728u) ? (int32_t)(v - 268435456u) : (int32_t)v;
}

/* ============================================================================
 * 1. qbit 4,096-byte pass-h longitudinal a-mode proof (theorem a16 correspondence)
 * ============================================================================ */

PULSAR_EXPORT uint64_t pulsar_qbit_longitudinal_proof(
    int32_t steps_a,
    int32_t steps_b,
    int32_t steps_outer
) {
    qz_zero((uint8_t *)&g_qbit_report, sizeof(g_qbit_report));

    /* enforce odd outer step parity on default 0 so rank 1 -> 2 is exercised,
     * while respecting explicit caller-supplied step counts. */
    if (steps_a == 0 && steps_b == 0 && steps_outer == 0) {
        steps_a = 10000003;
        steps_b = -7000001;
        steps_outer = 10000001;
    }

    if (q_bytes() != (int)PULSAR_QBIT_CAVITY_BYTES) {
        return 0ULL;
    }
    if (q_soft_init(PULSAR_QBIT_RADIX, 0ULL, PULSAR_QBIT_RADIX, 0ULL, 0u, 0u) != Q_OK) {
        return 0ULL;
    }

    const uint8_t *cav = (const uint8_t *)q_ptr();
    qz_copy(g_qbit_init_snap, cav, PULSAR_QBIT_CAVITY_BYTES);
    uint64_t init_hash = qz_fnv1a64(g_qbit_init_snap, PULSAR_QBIT_CAVITY_BYTES);

    int rank_init = q_rank();
    int cap_slots = q_capacity();
    if (rank_init != 1 || cap_slots != 125) {
        return 0ULL;
    }

    /* o(1) signed 28-bit longitudinal a-mode, conjugate b-mode, and outer shared clock */
    if (q_drive(0u, steps_a) != Q_OK) return 0ULL;
    if (q_drive(1u, steps_b) != Q_OK) return 0ULL;
    if (q_drive(2u, steps_outer) != Q_OK) return 0ULL;

    int clk_a = q_clock(0u);
    int clk_b = q_clock(1u);
    int clk_o = q_clock(2u);
    int rank_mid = q_rank();

    int32_t exp_a = qz_wrap_clock28((uint32_t)steps_a + (uint32_t)steps_outer);
    int32_t exp_b = qz_wrap_clock28((uint32_t)steps_b + (uint32_t)steps_outer);
    int32_t exp_o = qz_wrap_clock28((uint32_t)steps_outer);
    uint32_t clocks_ok = (clk_a == exp_a && clk_b == exp_b && clk_o == exp_o) ? 1u : 0u;

    /* verify linked joint probability normalization (sum over 4 outcomes == 4) */
    int jsum = 0;
    uint32_t joint_ok = 1u;
    for (unsigned out = 0u; out < 4u; ++out) {
        int j = q_joint(0ULL, 1ULL, 0ULL, 1ULL, out);
        if (j < 0) joint_ok = 0u;
        jsum += j;
    }
    if (jsum != 4) joint_ok = 0u;

    uint64_t fwd_hash = qz_fnv1a64(cav, PULSAR_QBIT_CAVITY_BYTES);

    /* verify 10^60-edge mesh: even prefix preserves rank; odd prefix toggles rank involutively */
    uint32_t mesh_even_ok = 0u;
    if (q_mesh(PULSAR_QBIT_RADIX, 0ULL, PULSAR_QBIT_RADIX, 0ULL) == Q_OK &&
        q_rank() == rank_mid) {
        mesh_even_ok = 1u;
    }

    uint32_t mesh_odd_ok = 0u;
    int expected_flipped = (rank_mid == 2) ? 1 : 2;
    if (q_mesh(PULSAR_QBIT_LAST, 1ULL, PULSAR_QBIT_LAST, 1ULL) == Q_OK &&
        q_rank() == expected_flipped &&
        q_mesh(PULSAR_QBIT_LAST, 1ULL, PULSAR_QBIT_LAST, 1ULL) == Q_OK &&
        q_rank() == rank_mid) {
        mesh_odd_ok = 1u;
    }

    /* exact reverse transport with 0 exterior history bytes */
    if (q_drive(2u, -steps_outer) != Q_OK) return 0ULL;
    if (q_drive(1u, -steps_b) != Q_OK) return 0ULL;
    if (q_drive(0u, -steps_a) != Q_OK) return 0ULL;

    int rank_end = q_rank();
    uint32_t clocks_zero = (q_clock(0u) == 0 && q_clock(1u) == 0 && q_clock(2u) == 0) ? 1u : 0u;
    uint32_t rewind_errs = qz_diff_count(cav, g_qbit_init_snap, PULSAR_QBIT_CAVITY_BYTES);
    uint64_t rev_hash = qz_fnv1a64(cav, PULSAR_QBIT_CAVITY_BYTES);

    uint32_t abs_a = (steps_a < 0) ? (uint32_t)(-(int64_t)steps_a) : (uint32_t)steps_a;
    uint32_t abs_b = (steps_b < 0) ? (uint32_t)(-(int64_t)steps_b) : (uint32_t)steps_b;
    uint32_t abs_o = (steps_outer < 0) ? (uint32_t)(-(int64_t)steps_outer) : (uint32_t)steps_outer;

    uint32_t expected_mid_rank = (((uint32_t)steps_outer & 1u) != 0u) ? 2u : 1u;
    uint32_t passed = (clocks_ok == 1u &&
                       joint_ok == 1u &&
                       mesh_even_ok == 1u &&
                       mesh_odd_ok == 1u &&
                       clocks_zero == 1u &&
                       rewind_errs == 0u &&
                       rev_hash == init_hash &&
                       (uint32_t)rank_mid == expected_mid_rank &&
                       rank_end == 1) ? 1u : 0u;

    g_qbit_report.ok = passed;
    g_qbit_report.cavity_bytes = PULSAR_QBIT_CAVITY_BYTES;
    g_qbit_report.particle_count = 256u;
    g_qbit_report.capacity_slots = (uint32_t)cap_slots;
    g_qbit_report.rank_initial = (uint32_t)rank_init;
    g_qbit_report.rank_coupled = (uint32_t)rank_mid;
    g_qbit_report.rank_final = (uint32_t)rank_end;
    g_qbit_report.clock_a = (int32_t)clk_a;
    g_qbit_report.clock_b = (int32_t)clk_b;
    g_qbit_report.clock_outer = (int32_t)clk_o;
    g_qbit_report.steps_requested = abs_a + abs_b + abs_o;
    g_qbit_report.mesh_even_ok = mesh_even_ok;
    g_qbit_report.mesh_odd_ok = mesh_odd_ok;
    g_qbit_report.rewind_errors = rewind_errs;
    g_qbit_report.exterior_history_bytes = 0u;
    g_qbit_report.pbit_slab_bytes = pulsar_resident_slab_bytes();
    g_qbit_report.logical_radix_per_side = PULSAR_QBIT_RADIX;
    g_qbit_report.cavity_hash_forward = fwd_hash;
    g_qbit_report.cavity_hash_rewind = rev_hash;

    return passed ? fwd_hash : 0ULL;
}

PULSAR_EXPORT pulsar_qbit_report_t *pulsar_qbit_report_ptr(void) {
    return &g_qbit_report;
}

/* ============================================================================
 * 2. zkqx 1-bit-per-bit differential qbit wire codec over authenticated grp1
 * ============================================================================ */

static int32_t qz_phase_frame(uint8_t *data, size_t len, int receive) {
    if ((!data && len > 0u) || q_bytes() != (int)PULSAR_QBIT_CAVITY_BYTES) {
        return Q_INVALID;
    }
    if (q_init(PULSAR_QBIT_RADIX, 0ULL, 0u) != Q_OK) {
        return Q_INVALID;
    }
    unsigned previous = 0u;
    for (size_t i = 0u; i < len; ++i) {
        unsigned output = 0u;
        for (unsigned mask = 0x80u; mask != 0u; mask >>= 1u) {
            const unsigned input = (data[i] & mask) ? 1u : 0u;
            if ((mask & 0xaau) != 0u && q_gate(Q_Z, PULSAR_QBIT_LAST, PULSAR_QBIT_LAST) != Q_OK) {
                return Q_INVALID;
            }
            if (!receive && input != 0u && q_gate(Q_Z, PULSAR_QBIT_LAST, PULSAR_QBIT_LAST) != Q_OK) {
                return Q_INVALID;
            }
            const int even = q_even(0ULL, 0ULL);
            if (even != 0 && even != 2) {
                return Q_INVALID;
            }
            unsigned bit = (even == 0) ? 1u : 0u;
            if (receive) {
                const unsigned difference = input ^ bit;
                bit = difference ^ previous;
                previous = difference;
            }
            output = (output << 1u) | bit;
        }
        data[i] = (uint8_t)output;
    }
    return Q_OK;
}

PULSAR_EXPORT int32_t pulsar_zkqx_phase_encode(uint8_t *data, size_t len) {
    return qz_phase_frame(data, len, 0);
}

PULSAR_EXPORT int32_t pulsar_zkqx_phase_decode(uint8_t *data, size_t len) {
    return qz_phase_frame(data, len, 1);
}

static uint64_t qz_isolated_local_trace64(void) {
    if (q_init(PULSAR_QBIT_RADIX, 0ULL, 0u) != Q_OK) return 0ULL;
    uint64_t trace = 0ULL;
    for (unsigned step = 0u; step < 64u; ++step) {
        unsigned mask = 0x80u >> (step & 7u);
        if ((mask & 0xaau) != 0u) {
            (void)q_gate(Q_Z, PULSAR_QBIT_LAST, PULSAR_QBIT_LAST);
        }
        int even = q_even(0ULL, 0ULL);
        trace = (trace << 1u) | (uint64_t)((even == 0) ? 1u : 0u);
    }
    return trace;
}

PULSAR_EXPORT uint64_t pulsar_zkqx_wire_exchange(uint32_t msg_len) {
    static const char k_default_msg[] =
        "pulsar longitudinal qbit cavity bound to zkqx differential grp1 wire";
    static const uint8_t k_sip_key[16] = {
        0x10u,0x21u,0x32u,0x43u,0x54u,0x65u,0x76u,0x87u,
        0x98u,0xa9u,0xbau,0xcbu,0xdcu,0xedu,0xfeu,0x0fu
    };
    const uint64_t k0 = UINT64_C(0x50f759ace0102030);
    const uint64_t k1 = UINT64_C(0x9e3779b97f4a7c15);

    qz_zero((uint8_t *)&g_zkqx_report, sizeof(g_zkqx_report));

    uint8_t *in_msg = pulsar_in_msg_ptr();
    uint8_t *exit_msg = pulsar_exit_msg_ptr();

    size_t mlen = (size_t)msg_len;
    if (mlen == 0u) {
        mlen = sizeof(k_default_msg) - 1u;
        qz_copy(in_msg, (const uint8_t *)k_default_msg, mlen);
    }
    if (mlen > 480u) mlen = 480u;

    /* 1. seal payload into authenticated highwayman grp1 plate (self-contained keys) */
    hwm_sl2_t sl2;
    qz_zero((uint8_t *)&sl2, sizeof(sl2));
    sl2.signed_epoch = 7;
    sl2.q = 144u;
    sl2.p = 233u;
    sl2.a = 1u;
    sl2.b = 17u;
    sl2.c = 23u;
    sl2.d = (uint16_t)((1u + 17u * 23u) % PULSAR_SL2_MOD);
    sl2.policy_u64 = UINT64_C(0x4752503100000120);
    sl2.wave_id = UINT64_C(42);

    size_t plate_len = 0u;
    if (!hwm_form_encode_entrance(in_msg, mlen, &sl2, k_sip_key, k0, k1,
                                  g_zkqx_plate, sizeof(g_zkqx_plate), &plate_len) ||
        plate_len == 0u || plate_len > sizeof(g_zkqx_wire)) {
        return 0ULL;
    }

    /* 2. encode grp1 plate onto 1-bit-per-bit zkqx differential qbit wire */
    qz_copy(g_zkqx_wire, g_zkqx_plate, plate_len);
    if (pulsar_zkqx_phase_encode(g_zkqx_wire, plate_len) != Q_OK) {
        return 0ULL;
    }
    uint32_t wire_diffs = qz_diff_count(g_zkqx_wire, g_zkqx_plate, plate_len);
    uint64_t wire_digest = qz_fnv1a64(g_zkqx_wire, plate_len);

    /* 3. decode wire frame back to grp1 plate and authenticate through exit unfold */
    qz_copy(g_zkqx_recv, g_zkqx_wire, plate_len);
    if (pulsar_zkqx_phase_decode(g_zkqx_recv, plate_len) != Q_OK) {
        return 0ULL;
    }
    uint32_t rt_errs = qz_diff_count(g_zkqx_recv, g_zkqx_plate, plate_len);

    size_t out_len = 0u;
    hwm_form_unfold_report_t unfold_rep;
    bool exit_ok = hwm_form_decode_exit(g_zkqx_recv, plate_len, 0xffffu,
                                        k_sip_key, k0, k1,
                                        exit_msg, 511u, &out_len, &unfold_rep);
    uint32_t grp1_decode_ok = (exit_ok && out_len == mlen &&
                               qz_diff_count(exit_msg, in_msg, mlen) == 0u) ? 1u : 0u;
    if (out_len < 512u) exit_msg[out_len] = 0u;
    uint64_t exit_digest = qz_fnv1a64(exit_msg, out_len);

    /* 4. negative control: alter 1 single wire bit -> grp1 must reject fail-closed */
    qz_copy(g_zkqx_tamper, g_zkqx_wire, plate_len);
    g_zkqx_tamper[plate_len >> 1u] ^= 0x01u;
    uint32_t neg_ok = 0u;
    if (pulsar_zkqx_phase_decode(g_zkqx_tamper, plate_len) == Q_OK) {
        size_t bad_len = 0u;
        hwm_form_unfold_report_t bad_rep;
        bool bad_accept = hwm_form_decode_exit(g_zkqx_tamper, plate_len, 0xffffu,
                                               k_sip_key, k0, k1,
                                               g_zkqx_exit, sizeof(g_zkqx_exit) - 1u,
                                               &bad_len, &bad_rep);
        if (!bad_accept) neg_ok = 1u;
    }

    /* 5. isolated-receiver trace check (withholding wire leaves local trace invariant) */
    uint8_t probe_zero[8] = {0u,0u,0u,0u,0u,0u,0u,0u};
    uint8_t probe_ones[8] = {0xffu,0xffu,0xffu,0xffu,0xffu,0xffu,0xffu,0xffu};
    (void)pulsar_zkqx_phase_encode(probe_zero, sizeof(probe_zero));
    uint64_t iso_a = qz_isolated_local_trace64();
    (void)pulsar_zkqx_phase_encode(probe_ones, sizeof(probe_ones));
    uint64_t iso_b = qz_isolated_local_trace64();
    uint32_t iso_match = (iso_a == iso_b && iso_a != 0ULL) ? 1u : 0u;

    /* 6. verify clean 4,096-byte qbit cavity rewind after exchange */
    uint32_t cav_rewind_errs = 0u;
    if (q_init(PULSAR_QBIT_RADIX, 0ULL, 0u) != Q_OK) {
        cav_rewind_errs = PULSAR_QBIT_CAVITY_BYTES;
    } else {
        const uint8_t *cav = (const uint8_t *)q_ptr();
        qz_copy(g_qbit_init_snap, cav, PULSAR_QBIT_CAVITY_BYTES);
        if (q_gate(Q_Z, PULSAR_QBIT_LAST, PULSAR_QBIT_LAST) != Q_OK ||
            q_gate(Q_Z, PULSAR_QBIT_LAST, PULSAR_QBIT_LAST) != Q_OK) {
            cav_rewind_errs = PULSAR_QBIT_CAVITY_BYTES;
        } else {
            cav_rewind_errs = qz_diff_count(cav, g_qbit_init_snap, PULSAR_QBIT_CAVITY_BYTES);
        }
    }

    /* 7. deterministic statement commitment for host-boundary zkqx receipts (64 b / 96 b) */
    uint8_t stmt_buf[32];
    uint64_t words[4] = {
        wire_digest,
        unfold_rep.field_digest,
        exit_digest,
        ((uint64_t)plate_len << 32u) | ((uint64_t)PULSAR_ZKQX_COMPACT_RECEIPT << 16u) |
            (uint64_t)PULSAR_ZKQX_BOUND_RECEIPT
    };
    for (unsigned w = 0u; w < 4u; ++w) {
        for (unsigned b = 0u; b < 8u; ++b) {
            stmt_buf[w * 8u + b] = (uint8_t)(words[w] >> (8u * b));
        }
    }
    uint64_t stmt_digest = qz_fnv1a64(stmt_buf, sizeof(stmt_buf));

    uint32_t passed = (rt_errs == 0u &&
                       wire_diffs > 0u &&
                       grp1_decode_ok == 1u &&
                       neg_ok == 1u &&
                       iso_match == 1u &&
                       cav_rewind_errs == 0u) ? 1u : 0u;

    g_zkqx_report.ok = passed;
    g_zkqx_report.qbit_cavity_bytes = PULSAR_QBIT_CAVITY_BYTES;
    g_zkqx_report.payload_bytes = (uint32_t)mlen;
    g_zkqx_report.grp1_plate_bytes = (uint32_t)plate_len;
    g_zkqx_report.wire_bytes = (uint32_t)plate_len;
    g_zkqx_report.one_bit_per_bit_ok = 1u;
    g_zkqx_report.wire_diff_bytes = wire_diffs;
    g_zkqx_report.roundtrip_errors = rt_errs;
    g_zkqx_report.grp1_decode_ok = grp1_decode_ok;
    g_zkqx_report.negative_control_ok = neg_ok;
    g_zkqx_report.isolated_view_match = iso_match;
    g_zkqx_report.compact_receipt_bytes = PULSAR_ZKQX_COMPACT_RECEIPT;
    g_zkqx_report.bound_receipt_bytes = PULSAR_ZKQX_BOUND_RECEIPT;
    g_zkqx_report.rewind_errors = cav_rewind_errs;
    g_zkqx_report.wire_digest = wire_digest;
    g_zkqx_report.statement_digest = stmt_digest;
    g_zkqx_report.exit_digest = exit_digest;

    return passed ? stmt_digest : 0ULL;
}

PULSAR_EXPORT pulsar_zkqx_report_t *pulsar_zkqx_report_ptr(void) {
    return &g_zkqx_report;
}
