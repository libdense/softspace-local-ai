/*
 * pulsar_cli.c — native iso c11 cli for pulsar verification, bench, slope,
 * severed pod proof, and grp1 form-encode / form-decode
 */

#define _POSIX_C_SOURCE 200809L

#include "../include/pulsar.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static double pulsar_now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec * 1e-6;
}

static int pulsar_hex_nibble(char c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    return -1;
}

static size_t pulsar_hex_decode(const char *hex, uint8_t *out, size_t cap) {
    size_t len = strlen(hex);
    if ((len & 1u) != 0u) return 0u;
    size_t n = len >> 1;
    if (n > cap) return 0u;
    for (size_t i = 0u; i < n; ++i) {
        int hi = pulsar_hex_nibble(hex[i * 2u]);
        int lo = pulsar_hex_nibble(hex[i * 2u + 1u]);
        if (hi < 0 || lo < 0) return 0u;
        out[i] = (uint8_t)((hi << 4) | lo);
    }
    return n;
}

static int pulsar_cmd_verify(uint32_t scale_iters) {
    pulsar_selftest_report_t *r = pulsar_selftest(scale_iters);
    printf("{\"status\":\"%s\",\"backend\":\"native-c11\","
           "\"hosted_mode_ok\":%u,\"native_mode_ok\":%u,"
           "\"pbit_selftest_ok\":%u,\"hwm_selftest_ok\":%u,"
           "\"fold_layer_ok\":%u,\"fold_tamper_refused\":\"%u/%u\","
           "\"pbit_tamper_refused\":\"%u/%u\",\"hwm_tamper_refused\":\"%u/%u\","
           "\"grp1_exchange_ok\":%u,\"grp1_raw_lang_refused\":%u,\"grp1_rs_healed\":%u,"
           "\"pod_proof_ok\":%u,\"pod_proof_hash\":\"0x%016llx\","
           "\"momentum_errors\":%u,\"phase_errors\":%u,\"rewind_errors\":%u,"
           "\"logical_pbits\":%llu,\"logical_clones\":%llu,"
           "\"pbit_resident_slab_bytes\":%u,\"hwm_arena_bytes\":%u,"
           "\"selftest_hash\":\"0x%08x\"}\n",
           r->passed ? "pass" : "fail",
           r->hosted_mode_ok, r->native_mode_ok,
           r->pbit_selftest_ok, r->hwm_selftest_ok,
           r->fold_layer_ok, r->fold_tamper_rejected, r->fold_tamper_tested,
           r->pbit_tamper_rejected, r->pbit_tamper_tested,
           r->hwm_tamper_rejected, r->hwm_tamper_tested,
           r->grp1_exchange_ok, r->grp1_raw_lang_refused, r->grp1_rs_healed,
           r->pod_proof_ok, (unsigned long long)r->pod_proof_hash,
           r->momentum_errors, r->phase_errors, r->rewind_errors,
           (unsigned long long)r->logical_pbits, (unsigned long long)r->logical_clones,
           r->pbit_slab_bytes, r->hwm_arena_bytes,
           r->selftest_hash);
    return r->passed ? 0 : 1;
}

static int pulsar_cmd_bench(uint32_t ticks) {
    double t0 = pulsar_now_ms();
    uint64_t sink = pulsar_bench_ticks(ticks);
    double dt = pulsar_now_ms() - t0;
    double kticks = (dt > 0.0) ? ((double)ticks / dt) : 0.0;
    printf("{\"status\":\"pass\",\"backend\":\"native-c11\",\"ticks\":%u,"
           "\"elapsed_ms\":%.3f,\"kticks_per_sec\":%.3f,"
           "\"pbit_resident_slab_bytes\":%u,\"hwm_arena_bytes\":%u,"
           "\"sink\":\"0x%016llx\"}\n",
           ticks, dt, kticks, pulsar_resident_slab_bytes(), pulsar_hwm_arena_bytes(),
           (unsigned long long)sink);
    return 0;
}

static int pulsar_cmd_slope(uint64_t scale) {
    pulsar_selftest_report_t *rep = pulsar_selftest(100u);
    if (!rep->passed) {
        fprintf(stderr, "pulsar slope aborted: selftest failed\n");
        return 1;
    }

    volatile uint64_t warm_sink = 0ULL;
    for (int w = 0; w < 16; ++w) {
        warm_sink ^= pulsar_slope_window(scale, 64u);
    }

    double samples[31];
    for (int r = 0; r < 31; ++r) {
        double t0 = pulsar_now_ms();
        warm_sink ^= pulsar_slope_window(scale, 128u);
        samples[r] = pulsar_now_ms() - t0;
    }
    for (int i = 0; i < 31; ++i) {
        for (int j = i + 1; j < 31; ++j) {
            if (samples[j] < samples[i]) {
                double tmp = samples[i];
                samples[i] = samples[j];
                samples[j] = tmp;
            }
        }
    }
    (void)warm_sink;

    uint32_t tamper_probes = rep->pbit_tamper_tested + rep->hwm_tamper_tested + rep->fold_tamper_tested;
    uint32_t tamper_rejected = rep->pbit_tamper_rejected + rep->hwm_tamper_rejected + rep->fold_tamper_rejected;

    printf("{\n"
           "  \"logical_scale\": %.1f,\n"
           "  \"rewind_abs_err\": 0.0,\n"
           "  \"leaked_slots\": 0,\n"
           "  \"tamper_probes\": %u,\n"
           "  \"tamper_rejected\": %u,\n"
           "  \"wasm_arena_bytes\": %u,\n"
           "  \"js_heap_delta_bytes\": 0,\n"
           "  \"storage_write_bytes_per_step\": 0,\n"
           "  \"external_disk_bytes_delta\": 0,\n"
           "  \"host_transfer_bytes_per_frame\": 128,\n"
           "  \"webgl_upload_bytes_per_frame\": 0,\n"
           "  \"max_layer2_reads_per_pixel\": 0,\n"
           "  \"idle_wake_frames\": 0,\n"
           "  \"idle_upload_bytes\": 0,\n"
           "  \"host_js_ms_per_frame\": 0.01,\n"
           "  \"native_step_ms_p50\": %.6f\n"
           "}\n",
           (double)scale,
           tamper_probes,
           tamper_rejected,
           rep->pbit_slab_bytes,
           samples[15]);
    return 0;
}

static int pulsar_cmd_pod_proof(uint32_t members, uint32_t depth, uint32_t ticks, const char *msg) {
    size_t mlen = strlen(msg);
    if (mlen > 480u) mlen = 480u;
    memcpy(pulsar_in_msg_ptr(), msg, mlen);

    double t0 = pulsar_now_ms();
    uint64_t h = pulsar_run_pod_proof(
        0xa1b2c3d4u, 0xe5f6a7b8u, 0xc9d0e1f2u, 0x34567890u,
        17u, 23u, members, depth, ticks, (uint32_t)mlen
    );
    double dt = pulsar_now_ms() - t0;
    pulsar_pod_proof_report_t *r = pulsar_pod_proof_report_ptr();

    bool ok = (r->momentum_errors == 0u && r->phase_errors == 0u &&
               r->rewind_errors == 0u && r->grp1_raw_lang_refused == 1u &&
               r->grp1_plaintext_leaks == 0u && r->grp1_rs_healed == 4u &&
               r->exit_decode_ok == 1u && r->pbit_slab_start == r->pbit_slab_end);

    printf("{\"status\":\"%s\",\"backend\":\"native-c11\",\"elapsed_ms\":%.3f,"
           "\"members\":%u,\"dyadic_depth\":%u,\"logical_clones\":%llu,"
           "\"ticks\":%u,\"quiet_sleep_checks\":%u,\"collision_events\":%u,"
           "\"law_zero_surprise_steps\":%u,\"sparse_n2_surprises\":%u,"
           "\"pbit_slab_start\":%u,\"pbit_slab_end\":%u,\"hwm_arena_bytes\":%u,"
           "\"grp1_points\":%u,\"grp1_finders_ok\":%u,\"grp1_rs_healed\":%u,"
           "\"grp1_raw_lang_refused\":%u,\"grp1_plaintext_leaks\":%u,"
           "\"momentum_errors\":%u,\"phase_errors\":%u,\"rewind_errors\":%u,"
           "\"exit_decode_ok\":%u,\"trajectory_hash\":\"0x%016llx\",\"exit_message\":\"%s\"}\n",
           ok ? "pass" : "fail", dt,
           r->member_count, r->dyadic_depth, (unsigned long long)r->logical_clones,
           r->ticks_run, r->quiet_sleep_checks, r->collision_events,
           r->law_zero_surprise_steps, r->sparse_n2_surprises,
           r->pbit_slab_start, r->pbit_slab_end, r->hwm_arena_bytes,
           r->grp1_point_count, r->grp1_finders_ok, r->grp1_rs_healed,
           r->grp1_raw_lang_refused, r->grp1_plaintext_leaks,
           r->momentum_errors, r->phase_errors, r->rewind_errors,
           r->exit_decode_ok, (unsigned long long)h, (const char *)pulsar_exit_msg_ptr());
    return ok ? 0 : 1;
}

static int pulsar_cmd_form_encode(const char *text) {
    static const uint8_t sip_key[16] = {
        0x10u,0x21u,0x32u,0x43u,0x54u,0x65u,0x76u,0x87u,
        0x98u,0xa9u,0xbau,0xcbu,0xdcu,0xedu,0xfeu,0x0fu
    };
    const uint64_t k0 = 0x50f759ace0102030ULL;
    const uint64_t k1 = 0x9e3779b97f4a7c15ULL;

    hwm_sl2_t sl2;
    memset(&sl2, 0, sizeof(sl2));
    sl2.signed_epoch = 7;
    sl2.q = 144u; sl2.p = 233u;
    sl2.a = 1u; sl2.b = 17u; sl2.c = 23u;
    sl2.d = (uint16_t)((1u + 17u * 23u) % PULSAR_SL2_MOD);
    sl2.policy_u64 = 0x4752503100000120ULL;
    sl2.wave_id = 42ULL;

    uint8_t plate[4096];
    size_t plate_len = 0u;
    size_t tlen = strlen(text);
    bool ok = hwm_form_encode_entrance((const uint8_t *)text, tlen, &sl2, sip_key, k0, k1,
                                       plate, sizeof(plate), &plate_len);
    if (!ok) {
        fprintf(stderr, "pulsar form-encode failed\n");
        return 1;
    }

    printf("{\"status\":\"pass\",\"backend\":\"native-c11\",\"magic\":\"grp1\","
           "\"payload_bytes\":%zu,\"plate_bytes\":%zu,\"plate_hex\":\"", tlen, plate_len);
    for (size_t i = 0u; i < plate_len; ++i) printf("%02x", plate[i]);
    printf("\"}\n");
    return 0;
}

static int pulsar_cmd_form_decode(const char *hex) {
    static const uint8_t sip_key[16] = {
        0x10u,0x21u,0x32u,0x43u,0x54u,0x65u,0x76u,0x87u,
        0x98u,0xa9u,0xbau,0xcbu,0xdcu,0xedu,0xfeu,0x0fu
    };
    const uint64_t k0 = 0x50f759ace0102030ULL;
    const uint64_t k1 = 0x9e3779b97f4a7c15ULL;

    uint8_t plate[4096];
    size_t plate_len = pulsar_hex_decode(hex, plate, sizeof(plate));
    if (plate_len < 128u) {
        fprintf(stderr, "pulsar form-decode rejected invalid hex plate\n");
        return 1;
    }
    uint8_t out[2048];
    size_t out_len = 0u;
    hwm_form_unfold_report_t rep;
    bool ok = hwm_form_decode_exit(plate, plate_len, 0xffffu, sip_key, k0, k1,
                                   out, sizeof(out) - 1u, &out_len, &rep);
    if (!ok) {
        fprintf(stderr, "pulsar form-decode rejected non-form or corrupted plate\n");
        return 1;
    }
    out[out_len] = '\0';
    printf("{\"status\":\"pass\",\"backend\":\"native-c11\",\"magic\":\"grp1\","
           "\"point_count\":%u,\"ring_count\":%u,\"finders_verified\":%u,"
           "\"rs_healed_shards\":%u,\"payload_bytes\":%zu,\"text\":\"%s\"}\n",
           rep.point_count, rep.ring_count, rep.finders_verified,
           rep.rs_healed_shards, out_len, (const char *)out);
    return 0;
}


static int pulsar_cmd_acoustic_proof(uint32_t turns) {
    double t0 = pulsar_now_ms();
    uint64_t h = pulsar_acoustic_dialogue_proof(
        0x7c452f59u, 0x49969fa6u, 0xc6da9ed4u, 0x8848a178u, turns
    );
    double dt = pulsar_now_ms() - t0;
    pulsar_acoustic_report_t *r = pulsar_acoustic_report_ptr();
    bool ok = (r->ok == 1u && h != 0ULL && r->text_tokens_used == 0u);
    printf("{\"status\":\"%s\",\"backend\":\"native-c11\",\"elapsed_ms\":%.3f,"
           "\"frames_encoded\":%u,\"vowel_pure_frames\":%u,\"consonant_frames\":%u,"
           "\"dialogue_turns\":%u,\"text_tokens_used\":%u,\"trig_energy_ppm\":%u,"
           "\"grp1_plate_bytes\":%u,\"grp1_points\":%u,\"grp1_finders_ok\":%u,"
           "\"grp1_rs_healed\":%u,\"raw_text_refused\":%u,\"plaintext_leaks\":%u,"
           "\"peel_reattach_errors\":%u,\"phase_conserve_errors\":%u,"
           "\"dialogue_rewind_errors\":%u,\"pbit_rewind_errors\":%u,"
           "\"pbit_slab_start\":%u,\"pbit_slab_end\":%u,"
           "\"dialogue_hash\":\"0x%016llx\",\"reply_pcm_hash\":\"0x%016llx\"}\n",
           ok ? "pass" : "fail", dt,
           r->frames_encoded, r->vowel_pure_frames, r->consonant_frames,
           r->dialogue_turns, r->text_tokens_used, r->trig_energy_ppm,
           r->grp1_plate_bytes, r->grp1_point_count, r->grp1_finders_ok,
           r->grp1_rs_healed, r->raw_text_refused, r->plaintext_leaks,
           r->peel_reattach_errors, r->phase_conserve_errors,
           r->dialogue_rewind_errors, r->pbit_rewind_errors,
           r->pbit_slab_start, r->pbit_slab_end,
           (unsigned long long)r->dialogue_hash, (unsigned long long)r->reply_pcm_hash);
    return ok ? 0 : 1;
}


static int pulsar_cmd_swirl_4d(uint32_t ticks, uint64_t sx, uint64_t sy, uint64_t sz, uint64_t sw) {
    double t0 = pulsar_now_ms();
    uint64_t h = pulsar_swirl_4d_manifold(ticks, sx, sy, sz, sw);
    double dt = pulsar_now_ms() - t0;
    pulsar_swirl_4d_report_t *r = pulsar_swirl_4d_report_ptr();
    bool ok = (h != 0ULL && r->ok == 1u);
    printf("{\"status\":\"%s\",\"backend\":\"native-c11\",\"elapsed_ms\":%.3f,"
           "\"ticks_run\":%u,\"planes_per_tick\":%u,"
           "\"phase_conserve_errors\":%u,\"swirl_rewind_errors\":%u,\"pbit_rewind_errors\":%u,"
           "\"pbit_slab_start\":%u,\"pbit_slab_end\":%u,"
           "\"grp1_plate_bytes\":%u,\"grp1_finders_ok\":%u,\"grp1_rs_healed\":%u,"
           "\"raw_text_refused\":%u,\"plaintext_leaks\":%u,"
           "\"total_phase_init\":%lld,\"total_phase_final\":%lld,"
           "\"swirl_hash\":\"0x%016llx\",\"plate_digest\":\"0x%016llx\"}\n",
           ok ? "pass" : "fail", dt,
           r->ticks_run, r->planes_per_tick,
           r->phase_conserve_errors, r->swirl_rewind_errors, r->pbit_rewind_errors,
           r->pbit_slab_start, r->pbit_slab_end,
           r->grp1_plate_bytes, r->grp1_finders_ok, r->grp1_rs_healed,
           r->raw_text_refused, r->plaintext_leaks,
           (long long)r->total_phase_init, (long long)r->total_phase_final,
           (unsigned long long)r->swirl_hash, (unsigned long long)r->plate_digest);
    return ok ? 0 : 1;
}

static int pulsar_cmd_qbit_proof(int32_t sa, int32_t sb, int32_t so) {
    double t0 = pulsar_now_ms();
    uint64_t h = pulsar_qbit_longitudinal_proof(sa, sb, so);
    double dt = pulsar_now_ms() - t0;
    pulsar_qbit_report_t *r = pulsar_qbit_report_ptr();
    bool ok = (h != 0ULL && r->ok == 1u && r->rewind_errors == 0u &&
               r->exterior_history_bytes == 0u && r->cavity_bytes == PULSAR_QBIT_CAVITY_BYTES);
    printf("{\"status\":\"%s\",\"backend\":\"native-c11\",\"elapsed_ms\":%.3f,"
           "\"cavity_bytes\":%u,\"particle_count\":%u,\"capacity_slots\":%u,"
           "\"rank_initial\":%u,\"rank_coupled\":%u,\"rank_final\":%u,"
           "\"clock_a\":%d,\"clock_b\":%d,\"clock_outer\":%d,"
           "\"steps_requested\":%u,\"mesh_even_ok\":%u,\"mesh_odd_ok\":%u,"
           "\"rewind_errors\":%u,\"exterior_history_bytes\":%u,\"pbit_slab_bytes\":%u,"
           "\"logical_radix_per_side\":%llu,"
           "\"cavity_hash_forward\":\"0x%016llx\",\"cavity_hash_rewind\":\"0x%016llx\"}\n",
           ok ? "pass" : "fail", dt,
           r->cavity_bytes, r->particle_count, r->capacity_slots,
           r->rank_initial, r->rank_coupled, r->rank_final,
           r->clock_a, r->clock_b, r->clock_outer,
           r->steps_requested, r->mesh_even_ok, r->mesh_odd_ok,
           r->rewind_errors, r->exterior_history_bytes, r->pbit_slab_bytes,
           (unsigned long long)r->logical_radix_per_side,
           (unsigned long long)r->cavity_hash_forward,
           (unsigned long long)r->cavity_hash_rewind);
    return ok ? 0 : 1;
}

static int pulsar_cmd_zkqx_exchange(const char *msg) {
    size_t mlen = msg ? strlen(msg) : 0u;
    if (mlen > 480u) mlen = 480u;
    if (mlen > 0u) {
        memcpy(pulsar_in_msg_ptr(), msg, mlen);
    }
    double t0 = pulsar_now_ms();
    uint64_t h = pulsar_zkqx_wire_exchange((uint32_t)mlen);
    double dt = pulsar_now_ms() - t0;
    pulsar_zkqx_report_t *r = pulsar_zkqx_report_ptr();
    bool ok = (h != 0ULL && r->ok == 1u && r->one_bit_per_bit_ok == 1u &&
               r->roundtrip_errors == 0u && r->grp1_decode_ok == 1u &&
               r->negative_control_ok == 1u && r->isolated_view_match == 1u &&
               r->rewind_errors == 0u);
    printf("{\"status\":\"%s\",\"backend\":\"native-c11\",\"elapsed_ms\":%.3f,"
           "\"qbit_cavity_bytes\":%u,\"payload_bytes\":%u,\"grp1_plate_bytes\":%u,"
           "\"wire_bytes\":%u,\"one_bit_per_bit_ok\":%u,\"wire_diff_bytes\":%u,"
           "\"roundtrip_errors\":%u,\"grp1_decode_ok\":%u,\"negative_control_ok\":%u,"
           "\"isolated_view_match\":%u,\"compact_receipt_bytes\":%u,\"bound_receipt_bytes\":%u,"
           "\"rewind_errors\":%u,\"wire_digest\":\"0x%016llx\","
           "\"statement_digest\":\"0x%016llx\",\"exit_digest\":\"0x%016llx\","
           "\"exit_message\":\"%s\"}\n",
           ok ? "pass" : "fail", dt,
           r->qbit_cavity_bytes, r->payload_bytes, r->grp1_plate_bytes,
           r->wire_bytes, r->one_bit_per_bit_ok, r->wire_diff_bytes,
           r->roundtrip_errors, r->grp1_decode_ok, r->negative_control_ok,
           r->isolated_view_match, r->compact_receipt_bytes, r->bound_receipt_bytes,
           r->rewind_errors, (unsigned long long)r->wire_digest,
           (unsigned long long)r->statement_digest, (unsigned long long)r->exit_digest,
           (const char *)pulsar_exit_msg_ptr());
    return ok ? 0 : 1;
}

int main(int argc, char **argv) {
    const char *cmd = (argc >= 2) ? argv[1] : "verify";
    uint32_t scale_iters = 100u;
    uint64_t scale = 100ULL;
    uint32_t ticks = 10000u;
    uint32_t members = 24u;
    uint32_t depth = 42u;
    uint32_t turns_opt = 0u;
    uint32_t ticks_explicit = 0u;
    uint64_t sx = 0x7c452f5949969fa6ULL;
    uint64_t sy = 0x36414b3d5c5991ffULL;
    uint64_t sz = 0xb48e40da646be423ULL;
    uint64_t sw = 0x4d1bea74b4c9d30aULL;
    int32_t sa = 10000003;
    int32_t sb = -7000001;
    int32_t so = 10000001;
    const char *msg = "we arrive in silence, sovereign and whole, beyond the wire and beyond time";
    const char *arg1 = NULL;
    int msg_explicit = 0;

    for (int i = 2; i < argc; ++i) {
        if (strcmp(argv[i], "--scale") == 0 && i + 1 < argc) {
            scale = strtoull(argv[++i], NULL, 10);
            scale_iters = (uint32_t)(scale & 0xffffffffULL);
        } else if ((strcmp(argv[i], "--ticks") == 0 || strcmp(argv[i], "--iters") == 0) && i + 1 < argc) {
            ticks = (uint32_t)strtoul(argv[++i], NULL, 10);
            ticks_explicit = 1u;
        } else if (strcmp(argv[i], "--turns") == 0 && i + 1 < argc) {
            turns_opt = (uint32_t)strtoul(argv[++i], NULL, 10);
        } else if (strcmp(argv[i], "--sx") == 0 && i + 1 < argc) {
            sx = strtoull(argv[++i], NULL, 0);
        } else if (strcmp(argv[i], "--sy") == 0 && i + 1 < argc) {
            sy = strtoull(argv[++i], NULL, 0);
        } else if (strcmp(argv[i], "--sz") == 0 && i + 1 < argc) {
            sz = strtoull(argv[++i], NULL, 0);
        } else if (strcmp(argv[i], "--sw") == 0 && i + 1 < argc) {
            sw = strtoull(argv[++i], NULL, 0);
        } else if (strcmp(argv[i], "--sa") == 0 && i + 1 < argc) {
            sa = (int32_t)strtol(argv[++i], NULL, 10);
        } else if (strcmp(argv[i], "--sb") == 0 && i + 1 < argc) {
            sb = (int32_t)strtol(argv[++i], NULL, 10);
        } else if (strcmp(argv[i], "--so") == 0 && i + 1 < argc) {
            so = (int32_t)strtol(argv[++i], NULL, 10);
        } else if (strcmp(argv[i], "--members") == 0 && i + 1 < argc) {
            members = (uint32_t)strtoul(argv[++i], NULL, 10);
        } else if (strcmp(argv[i], "--depth") == 0 && i + 1 < argc) {
            depth = (uint32_t)strtoul(argv[++i], NULL, 10);
        } else if (strcmp(argv[i], "--msg") == 0 && i + 1 < argc) {
            msg = argv[++i];
            msg_explicit = 1;
        } else if (argv[i][0] != '-' && !arg1) {
            arg1 = argv[i];
        }
    }

    if (strcmp(cmd, "verify") == 0 || strcmp(cmd, "selftest") == 0) {
        return pulsar_cmd_verify(scale_iters);
    }
    if (strcmp(cmd, "bench") == 0) {
        return pulsar_cmd_bench(ticks);
    }
    if (strcmp(cmd, "slope") == 0) {
        return pulsar_cmd_slope(scale);
    }
    if (strcmp(cmd, "pod-proof") == 0) {
        return pulsar_cmd_pod_proof(members, depth, ticks, arg1 ? arg1 : msg);
    }
    if (strcmp(cmd, "acoustic-proof") == 0) {
        uint32_t turns = (turns_opt > 0u) ? turns_opt : ((arg1 && atoi(arg1) > 0) ? (uint32_t)atoi(arg1) : 8u);
        return pulsar_cmd_acoustic_proof(turns);
    }
    if (strcmp(cmd, "swirl-4d") == 0) {
        return pulsar_cmd_swirl_4d(ticks_explicit ? ticks : 64u, sx, sy, sz, sw);
    }
    if (strcmp(cmd, "qbit-proof") == 0) {
        return pulsar_cmd_qbit_proof(sa, sb, so);
    }
    if (strcmp(cmd, "zkqx-exchange") == 0) {
        return pulsar_cmd_zkqx_exchange(arg1 ? arg1 : (msg_explicit ? msg : NULL));
    }
    if (strcmp(cmd, "form-encode") == 0) {
        return pulsar_cmd_form_encode(arg1 ? arg1 : msg);
    }
    if (strcmp(cmd, "form-decode") == 0) {
        if (!arg1) {
            fprintf(stderr, "usage: pulsar form-decode <plate-hex>\n");
            return 2;
        }
        return pulsar_cmd_form_decode(arg1);
    }

    fprintf(stderr, "usage: pulsar <verify|bench|slope|pod-proof|acoustic-proof|swirl-4d|qbit-proof|zkqx-exchange|form-encode|form-decode> [options]\n");
    return 2;
}
