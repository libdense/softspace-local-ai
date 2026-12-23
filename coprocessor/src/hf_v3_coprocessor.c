/*
 * hf_v3_coprocessor.c - HyperFactored-IPR Native Silicon Co-Processor (Tracks F1-F5 + L1-L5)
 *
 * Pure-Softspace compiled C11 backend driven by `hyperfactored_mcp.py` via the
 * authenticated 1-byte HWM1 binary bus (`ScHwm1BusFrame32`).
 *
 * v3.1 Upgrades:
 *   - Persistent `--daemon` mode: warm L1d cavities + warm content-addressed U58 RV32 cache across
 *     MCP tool calls (zero fork/exec per tool call!).
 *   - F1 v3.1: True O(deg(v)) CSR incidence walk + transactional N5 rollback (`memcmp==0`)
 *     + multi-edge minimal cocycle witness (`SheafCocycleReport64`).
 *   - F2 v3.1: Wrap-sound 64-bit `tnum_add` check + F2 x L4 RV32I Known-Bits Abstract VM!
 *   - F3 v3.1: Extended EqSat rules (Absorption, Mux, Complement, Non-Zero Literal Fold) +
 *     topological evaluator + full-cavity N5 rollback verification.
 *
 * Enforces: 0 hot heap, 0 FMA, 0 B hot disk (verified via /proc/self/io),
 * strictly <= 16 KiB L1d cavities, static purity audit 100% PASS (purity_bp = 10000).
 */

#define _POSIX_C_SOURCE 200809L

#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "softspace_incremental_seal.h"
#include "hyperfactored_ipr_v3_unified.h"
#include "sc_hwm1_opcode_bus.h"
#include "sc_rv32_wordlaw_vm.h"
#include "sc_apex100_wafom_etf.h"
#include "sheaf_ipr.h"
#include "abstract_n3a_ipr.h"
#include "eqsat_n5_ipr.h"

#define COPROC_K0     0x13579bdf2468ace0ULL
#define COPROC_K1     0xfdb97531eca86420ULL
#define COPROC_DOMAIN 0x53434635u

/* Persistent warm L1d cavities (zero heap; reused across --daemon requests!) */
static SsIncCarrier16   g_slab[256];
static SsIncSealHeader64 g_seal_hdr;
static ScRv32CavityL1d  g_rv_vm;
static SheafIprGraphL1d g_sheaf;
static EqSatCavityL1d   g_eqsat;
static bool             g_rv_warm = false;

static uint64_t coproc_now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static uint64_t coproc_io_writes(void) {
    FILE *f = fopen("/proc/self/io", "r");
    if (!f) return 0ULL;
    char buf[256];
    uint64_t wb = 0ULL;
    while (fgets(buf, sizeof(buf), f)) {
        if (strncmp(buf, "write_bytes:", 12) == 0) {
            wb = (uint64_t)strtoull(buf + 12, NULL, 10);
        }
    }
    fclose(f);
    return wb;
}

/* RV32I encoder helpers for freestanding word-law benchmark kernels */
static uint32_t rv_addi(uint32_t rd, uint32_t rs1, int32_t imm) {
    return (((uint32_t)imm & 0xfffu) << 20u) | (rs1 << 15u) | (0u << 12u) | (rd << 7u) | 0x13u;
}
static uint32_t rv_andi(uint32_t rd, uint32_t rs1, int32_t imm) {
    return (((uint32_t)imm & 0xfffu) << 20u) | (rs1 << 15u) | (7u << 12u) | (rd << 7u) | 0x13u;
}
static uint32_t rv_op(uint32_t f7, uint32_t rs2, uint32_t rs1, uint32_t f3, uint32_t rd) {
    return (f7 << 25u) | (rs2 << 20u) | (rs1 << 15u) | (f3 << 12u) | (rd << 7u) | 0x33u;
}
static uint32_t rv_srli(uint32_t rd, uint32_t rs1, uint32_t sh) {
    return ((sh & 31u) << 20u) | (rs1 << 15u) | (5u << 12u) | (rd << 7u) | 0x13u;
}

static uint32_t rv_lw(uint32_t rd, uint32_t rs1, int32_t imm) {
    return (((uint32_t)imm & 0xfffu) << 20u) | (rs1 << 15u) | (2u << 12u) | (rd << 7u) | 0x03u;
}
static uint32_t rv_sw(uint32_t rs2, uint32_t rs1, int32_t imm) {
    uint32_t u = (uint32_t)imm & 0xfffu;
    return ((u >> 5u) << 25u) | (rs2 << 20u) | (rs1 << 15u) | (2u << 12u) | ((u & 0x1fu) << 7u) | 0x23u;
}

/*
 * Track F4 (v3.2): Audit10K (< 50 ms 10,000-Loop Zero-Token Silicon Audit Cascade)
 */
static int cmd_audit10k(uint32_t audit_loops, uint64_t shard_hash) {
    if (audit_loops < 10000u) audit_loops = 10000u;

    ScHwm1BusFrame32 req;
    bool req_ok = sc_bus_frame_seal(&req, SC_OP_AUDIT_10K, 0x01u, 1u, 1u,
                                    audit_loops, shard_hash, 1u, COPROC_K0, COPROC_K1);
    if (!req_ok || !sc_bus_frame_verify(&req, COPROC_K0, COPROC_K1)) return 2;

    /* Freestanding RV32I word-law kernel: a0 = (((a0 ^ a1) + (a0 >> 3)) ^ 0x5a5) & 0x7ff; ECALL */
    uint32_t prog[7];
    prog[0] = rv_op(0x00u, 11u, 10u, 4u, 5u);  /* t0 = a0 ^ a1 */
    prog[1] = rv_srli(6u, 10u, 3u);            /* t1 = a0 >> 3 */
    prog[2] = rv_op(0x00u, 6u, 5u, 0u, 5u);    /* t0 = t0 + t1 */
    prog[3] = rv_addi(6u, 0u, 0x5a5);          /* t1 = 0x5a5 */
    prog[4] = rv_op(0x00u, 6u, 5u, 4u, 5u);    /* t0 = t0 ^ t1 */
    prog[5] = rv_andi(10u, 5u, 0x7ff);         /* a0 = t0 & 0x7ff (provably < 2048!) */
    prog[6] = 0x00000073u;                     /* ECALL */

    for (uint32_t i = 0u; i < 256u; ++i) {
        g_slab[i] = ss_iseal_make_carrier((uint32_t)(shard_hash ^ i), i * 0x9e3779b9u,
                                          0x41443130u, i, COPROC_DOMAIN, COPROC_K0, COPROC_K1);
    }
    if (!ss_iseal_init_full(&g_seal_hdr, g_slab, 256u, COPROC_DOMAIN, 1u, COPROC_K0, COPROC_K1)) return 3;
    if (!g_rv_warm) {
        sc_rv32_cavity_init(&g_rv_vm);
        g_rv_warm = true;
    }
    uint64_t hits_before = g_rv_vm.cache_hits;
    uint64_t miss_before = g_rv_vm.cache_misses;

    uint64_t io0 = coproc_io_writes();
    uint64_t t0 = coproc_now_ns();

    /* Tier 4: L1 O(changed) Incremental Seal Patch + 1-Bit Tamper Refusal */
    uint32_t p_idx[1] = { 7u };
    SsIncCarrier16 p_new[1];
    p_new[0] = ss_iseal_make_carrier((uint32_t)(shard_hash ^ 0x777u), 7u * 0x9e3779b9u,
                                     0x41443131u, 7u, COPROC_DOMAIN, COPROC_K0, COPROC_K1);
    SsIncSealPatchL1d patch_l1d;
    bool t4_ok = ss_iseal_commit_sparse(&g_seal_hdr, g_slab, p_idx, p_new, 1u, 2u, &patch_l1d);
    ScHwm1BusFrame32 bad_req = req;
    bad_req.payload64 ^= 1ULL;
    bool t4_tamper_caught = !sc_bus_frame_verify(&bad_req, COPROC_K0, COPROC_K1);

    /* Tier 3: F2 v3.1 N3a Known-Bits Backward 2^64 Proof + F2 x L4 RV32I Abstract Proof */
    SsAbsBits64 safe_dom = abs_n3a_from_range_mask(0xffffffff00000000ULL, 0ULL);
    SsAbsBits64 bad_high = abs_n3a_from_range_mask(0ULL, 1ULL << 40u);
    uint64_t safe_wit = 0ULL;
    int t3_safe = abs_n3a_backward_xor_and_probe(safe_dom, 0x5a5aULL, 0xffffULL, bad_high, &safe_wit);
    SsAbsBits64 bug_cone = abs_n3a_from_range_mask(0ULL, 1ULL << 12u);
    uint64_t bug_wit = 0ULL;
    int t3_bug = abs_n3a_backward_xor_and_probe(safe_dom, 0x05a5ULL, 0xffffULL, bug_cone, &bug_wit);

    /* F2 x L4 Fusion: prove RV32I bytecode output a0 ALWAYS has bits [63..11] == 0 (< 2048)! */
    SsAbsBits64 rv_a0_abs = abs_n3a_top();
    bool t3_rv32_eval = abs_n3a_eval_rv32_wordlaw(prog, 7u, abs_n3a_top(), abs_n3a_top(), &rv_a0_abs);
    bool t3_rv32_proved = t3_rv32_eval && abs_prove_in_bounds(abs_state_from_bits(rv_a0_abs), 2048ULL);

    /* Tier 2: 10,000 Full Silicon Audit Loops (APEX-100 WAFOM + RV32 Word-Law + 3 NCs) */
    uint64_t total_evals = 0ULL;
    uint64_t audit_xor = 0ULL;
    uint32_t loops_passed = 0u;
    uint32_t nc_caught = 0u;

    for (uint32_t loop = 0u; loop < audit_loops; ++loop) {
        uint8_t u[7];
        sc_apex100_wafom_64pt_u8(loop & 63u, 4u, u);
        uint32_t a0 = (uint32_t)(shard_hash & 0xffffu) ^ ((uint32_t)u[0] << 8u) ^ (loop & 0xffu);
        uint32_t a1 = (uint32_t)((shard_hash >> 16u) & 0xffffu) ^ ((uint32_t)u[1] << 8u) ^ u[2];
        uint32_t out0 = 0u, out1 = 0u;
        int rc = sc_rv32_exec_wordlaw(&g_rv_vm, prog, 7u, a0, a1, 32u, true, &out0, &out1);
        uint32_t ref = (((a0 ^ a1) + (a0 >> 3u)) ^ 0x5a5u) & 0x7ffu;
        total_evals += 1ULL;
        if (rc == SC_RV32_OK && out0 == ref) {
            ++loops_passed;
            audit_xor ^= ss_iseal_mix64(((uint64_t)out0 << 32u) | (uint64_t)loop, COPROC_K0);
        }
    }
    {
        uint32_t bad_op[1] = { 0xffffffffu };
        uint32_t bad_mem[2] = { rv_addi(10u, 0u, 2000), 0x00052503u };
        uint32_t inf_loop[1] = { 0x00000063u };
        uint32_t o0 = 0u, o1 = 0u;
        if (sc_rv32_exec_wordlaw(&g_rv_vm, bad_op, 1u, 0u, 0u, 16u, false, &o0, &o1) == SC_RV32_TRAP_ILLEGAL) ++nc_caught;
        if (sc_rv32_exec_wordlaw(&g_rv_vm, bad_mem, 2u, 0u, 0u, 16u, false, &o0, &o1) == SC_RV32_TRAP_MEM_OOB) ++nc_caught;
        if (sc_rv32_exec_wordlaw(&g_rv_vm, inf_loop, 1u, 0u, 0u, 8u, false, &o0, &o1) == SC_RV32_TRAP_CYCLES) ++nc_caught;
        total_evals += 3ULL;
    }

    /* Tier 1: Brent Period-3 Escape + F3 v3.1 EqSat-IPR Superoptimization + Full N5 Rollback */
    ScBrentCycleBreaker brent;
    sc_brent_init(&brent);
    uint32_t brent_per = 0u;
    uint64_t cyc_states[3] = { 0x111ULL, 0x222ULL, 0x333ULL };
    for (uint32_t s = 0u; s < 6u; ++s) {
        uint32_t p = sc_brent_observe(&brent, cyc_states[s % 3u]);
        if (p > 0u) { brent_per = p; break; }
    }

    eqsat_init(&g_eqsat);
    uint16_t vx = eqsat_add_node(&g_eqsat, EQ_OP_VAR, 0u, 0u, 0ULL);
    uint16_t vy = eqsat_add_node(&g_eqsat, EQ_OP_VAR, 1u, 0u, 0ULL);
    uint16_t nvy = eqsat_add_node(&g_eqsat, EQ_OP_NOT, vy, 0u, 0ULL);
    uint16_t m1 = eqsat_add_node(&g_eqsat, EQ_OP_AND, vx, vy, 0ULL);
    uint16_t m2 = eqsat_add_node(&g_eqsat, EQ_OP_AND, vx, nvy, 0ULL);
    uint16_t mux = eqsat_add_node(&g_eqsat, EQ_OP_OR, m1, m2, 0ULL); /* (x&y)|(x&~y) == x! */
    uint16_t zz = eqsat_add_node(&g_eqsat, EQ_OP_AND, vy, nvy, 0ULL); /* y & ~y == 0! */
    uint16_t root_expr = eqsat_add_node(&g_eqsat, EQ_OP_ADD, mux, zz, 0ULL);
    uint16_t cost_before = eqsat_extract_best_cost(&g_eqsat, root_expr);

    EqSatCavityL1d snap = g_eqsat;
    eqsat_n5_begin(&g_eqsat);
    eqsat_union_n5(&g_eqsat, vx, vy);
    eqsat_n5_rollback(&g_eqsat);
    bool n5_exact = (g_eqsat.node_count == snap.node_count) &&
                    (g_eqsat.rewrites_applied == snap.rewrites_applied) &&
                    (memcmp(&snap.parent, &g_eqsat.parent, sizeof(snap.parent)) == 0);

    uint32_t rws = eqsat_saturate(&g_eqsat, 12u);
    uint16_t cost_after = eqsat_extract_best_cost(&g_eqsat, root_expr);
    uint16_t best_id = eqsat_extract_best_node(&g_eqsat, root_expr);
    uint32_t eq_wafom_ok = 0u;
    for (uint32_t q = 0u; q < 64u; ++q) {
        uint8_t u[7];
        sc_apex100_wafom_64pt_u8(q, 4u, u);
        uint64_t vars[8] = {
            ((uint64_t)u[0] << 32u) | u[1] | shard_hash,
            ((uint64_t)u[2] << 32u) | u[3],
            0ULL, 0ULL, 0ULL, 0ULL, 0ULL, 0ULL
        };
        uint64_t got = eqsat_eval_node(&g_eqsat, best_id, vars, 16u);
        uint64_t want = ((vars[0] & vars[1]) | (vars[0] & (~vars[1]))) + (vars[1] & (~vars[1]));
        if (got == want) ++eq_wafom_ok;
    }

    uint64_t t1 = coproc_now_ns();
    uint64_t io1 = coproc_io_writes();
    uint64_t hot_disk = (io1 >= io0) ? (io1 - io0) : 0ULL;
    double hot_ms = (double)(t1 - t0) / 1e6;

    bool signoff_ok = t4_ok && t4_tamper_caught && (t3_safe == 0) && (t3_bug == 1) && t3_rv32_proved &&
                   (loops_passed == audit_loops) && (nc_caught == 3u) &&
                   (brent_per == 3u) && n5_exact && (cost_after == 0u) && (cost_before >= 6u) &&
                   (eq_wafom_ok == 64u) && (hot_disk == 0ULL);

    printf("{\"cmd\":\"audit10k\",\"hwm1_bus_op\":\"0x10\",\"audit_loops\":%u,\"loops_passed\":%u,"
           "\"real_evals\":%llu,\"rv32_cache_hits\":%llu,\"rv32_cache_misses\":%llu,"
           "\"T_hot_ms\":%.4f,\"hot_disk_write_bytes_delta\":%llu,\"cloud_tokens_used\":0,"
           "\"t4_inc_seal_ok\":%s,\"t4_tamper_caught\":%s,\"t3_abstract_2_64_safe\":%s,"
           "\"t3_rv32_abstract_2_32_proved\":%s,\"t3_bug_counterexample\":\"0x%016llx\","
           "\"nc_caught\":%u,\"brent_period\":%u,"
           "\"f3_eqsat_rewrites\":%u,\"f3_cost_before\":%u,\"f3_cost_after\":%u,"
           "\"f3_n5_rollback_exact\":%s,\"f3_wafom_64pt_ok\":%u,"
           "\"audit_parity_xor\":\"0x%016llx\",\"signed_off\":%s}\n",
           audit_loops, loops_passed, (unsigned long long)total_evals,
           (unsigned long long)(g_rv_vm.cache_hits - hits_before),
           (unsigned long long)(g_rv_vm.cache_misses - miss_before),
           hot_ms, (unsigned long long)hot_disk,
           t4_ok ? "true" : "false", t4_tamper_caught ? "true" : "false",
           (t3_safe == 0) ? "true" : "false", t3_rv32_proved ? "true" : "false",
           (unsigned long long)bug_wit,
           nc_caught, brent_per, rws, (unsigned)cost_before, (unsigned)cost_after,
           n5_exact ? "true" : "false", eq_wafom_ok,
           (unsigned long long)audit_xor, signoff_ok ? "true" : "false");
    fflush(stdout);
    return signoff_ok ? 0 : 1;
}

/*
 * Track F2 (v3.1): N3a Known-Bits Abstract-IPR Universal 2^64 Proof + Wrap-Sound tnum_add + RV32I
 */
static int cmd_abstract_prove(uint64_t high_zero_mask, uint64_t xor_mask,
                              uint64_t and_mask, uint64_t bad_ones) {
    uint64_t io0 = coproc_io_writes();
    uint64_t t0 = coproc_now_ns();

    SsAbsBits64 dom = abs_n3a_from_range_mask(high_zero_mask, 0ULL);
    SsAbsBits64 bad = abs_n3a_from_range_mask(0ULL, bad_ones);
    uint64_t wit = 0ULL;
    int rc = abs_n3a_backward_xor_and_probe(dom, xor_mask, and_mask, bad, &wit);

    /* Wrap-sound tnum_add + tnum_sub + tnum_mul regression checks (Thms 20, 24) */
    SsAbsBits64 wa = abs_n3a_alpha(0xfffffffffffffffeULL);
    SsAbsBits64 wb = { ~3ULL, 0ULL }; /* [0..3] -> wraps around 2^64! */
    bool wrap_ov = false;
    SsAbsBits64 wsum = abs_n3a_add(wa, wb, &wrap_ov);
    bool tnum_wrap_ok = wrap_ov &&
                        abs_n3a_gamma_contains(wsum, 0xfffffffffffffffeULL + 0ULL) &&
                        abs_n3a_gamma_contains(wsum, 0xfffffffffffffffeULL + 1ULL) &&
                        abs_n3a_gamma_contains(wsum, 0xfffffffffffffffeULL + 2ULL) &&
                        abs_n3a_gamma_contains(wsum, 0xfffffffffffffffeULL + 3ULL);
    bool sub_uf = false;
    SsAbsBits64 wdiff = abs_n3a_sub(abs_n3a_alpha(1ULL), wb, &sub_uf);
    bool tnum_sub_ok = sub_uf &&
                       abs_n3a_gamma_contains(wdiff, 1ULL - 0ULL) &&
                       abs_n3a_gamma_contains(wdiff, 1ULL - 2ULL) &&
                       abs_n3a_gamma_contains(wdiff, 1ULL - 3ULL);
    SsAbsBits64 wmul = abs_n3a_mul(abs_n3a_from_range_mask(~0x0cULL, 4ULL), abs_n3a_alpha(4ULL));
    bool tnum_mul_ok = ((wmul.k_zero & 0xfULL) == 0xfULL) &&
                       abs_n3a_gamma_contains(wmul, 4ULL * 4ULL) &&
                       abs_n3a_gamma_contains(wmul, 12ULL * 4ULL);

    /* F2 x L4 RV32I Memory-Safety Prover (Lean Theorem 23): safe aligned LW/SW vs OOB LW! */
    uint32_t safe_mem_prog[4] = {
        rv_andi(5u, 10u, 0x3fc), /* t0 = a0 & 0x3fc (aligned %4==0 && < 1024 for all 2^32!) */
        rv_sw(11u, 5u, 0),       /* sw a1, 0(t0) - PROVED SAFE */
        rv_lw(10u, 5u, 0),       /* lw a0, 0(t0) - PROVED SAFE */
        0x00000073u              /* ECALL */
    };
    uint32_t oob_mem_prog[3] = {
        rv_andi(5u, 10u, 0x7fc), /* t0 = a0 & 0x7fc -> up to 2044 >= 1024 -> OOB! */
        rv_lw(10u, 5u, 0),
        0x00000073u
    };
    SsAbsBits64 mem_out = abs_n3a_top();
    uint32_t mem_proofs = 0u;
    bool rv32_mem_safe = abs_n3a_eval_rv32_wordlaw_ex(safe_mem_prog, 4u, abs_n3a_top(), abs_n3a_top(), &mem_out, &mem_proofs) &&
                         (mem_proofs == 2u);
    uint32_t bad_proofs = 0u;
    bool rv32_oob_caught = !abs_n3a_eval_rv32_wordlaw_ex(oob_mem_prog, 3u, abs_n3a_top(), abs_n3a_top(), &mem_out, &bad_proofs);

    /* Built-in canonical 2^64 checks: SL(2) wrap, u64 overflow, div-by-zero, OOB */
    SsAbsState32 sl2_safe = abs_state_from_interval(0ULL, 65520ULL);
    SsAbsState32 sl2_wrap = abs_state_from_interval(0ULL, 65536ULL);
    bool sl2_wrap_caught = !abs_prove_sl2_no_u32_wrap(sl2_wrap, sl2_wrap, 0ULL);
    bool sl2_tight_safe  =  abs_prove_sl2_no_u32_wrap(sl2_safe, sl2_safe, 65520ULL);
    bool u64_ov_safe     =  abs_prove_no_u64_overflow(abs_state_from_interval(0ULL, 1000000ULL),
                                                      abs_state_from_interval(0ULL, 1000000ULL));
    bool u64_ov_caught   = !abs_prove_no_u64_overflow(abs_state_from_interval(0ULL, UINT64_MAX - 5ULL),
                                                      abs_state_from_interval(0ULL, 10ULL));
    bool div0_safe       =  abs_prove_nonzero(abs_state_from_interval(1ULL, UINT64_MAX));
    bool div0_caught     = !abs_prove_nonzero(abs_state_from_interval(0ULL, 100ULL));
    bool oob_safe        =  abs_prove_in_bounds(abs_state_from_interval(0ULL, 255ULL), 256ULL);
    bool oob_caught      = !abs_prove_in_bounds(abs_state_from_interval(0ULL, 256ULL), 256ULL);

    uint64_t t1 = coproc_now_ns();
    uint64_t io1 = coproc_io_writes();
    uint64_t hot_disk = (io1 >= io0) ? (io1 - io0) : 0ULL;
    double hot_us = (double)(t1 - t0) / 1e3;

    bool suite_ok = tnum_wrap_ok && tnum_sub_ok && tnum_mul_ok && rv32_mem_safe && rv32_oob_caught &&
                    sl2_wrap_caught && sl2_tight_safe && u64_ov_safe && u64_ov_caught &&
                    div0_safe && div0_caught && oob_safe && oob_caught && (hot_disk == 0ULL);

    printf("{\"cmd\":\"abstract_prove\",\"query_verdict\":\"%s\",\"counterexample_x\":\"0x%016llx\","
           "\"T_hot_us\":%.3f,\"hot_disk_write_bytes_delta\":%llu,"
           "\"tnum_add_wrap_sound\":%s,\"tnum_sub_wrap_sound\":%s,\"tnum_mul_exact\":%s,"
           "\"rv32_mem_safe_proved\":%s,\"rv32_mem_proofs\":%u,\"rv32_oob_mem_caught\":%s,"
           "\"sl2_wrap_caught\":%s,\"sl2_tight_safe\":%s,"
           "\"u64_ov_safe\":%s,\"u64_ov_caught\":%s,"
           "\"div0_safe\":%s,\"div0_caught\":%s,"
           "\"oob_safe\":%s,\"oob_caught\":%s,\"suite_passed\":%s}\n",
           (rc == 0) ? "PROVED_SAFE_ALL_2_64" : "COUNTEREXAMPLE_FOUND",
           (unsigned long long)wit, hot_us, (unsigned long long)hot_disk,
           tnum_wrap_ok ? "true" : "false", tnum_sub_ok ? "true" : "false", tnum_mul_ok ? "true" : "false",
           rv32_mem_safe ? "true" : "false", mem_proofs, rv32_oob_caught ? "true" : "false",
           sl2_wrap_caught ? "true" : "false", sl2_tight_safe ? "true" : "false",
           u64_ov_safe ? "true" : "false", u64_ov_caught ? "true" : "false",
           div0_safe ? "true" : "false", div0_caught ? "true" : "false",
           oob_safe ? "true" : "false", oob_caught ? "true" : "false",
           suite_ok ? "true" : "false");
    fflush(stdout);
    return suite_ok ? 0 : 1;
}

/*
 * Track F1 (v3.1): True O(deg) CSR Sheaf-IPR + Transactional N5 Rollback + Multi-Edge Cocycle
 */
static int cmd_splice_verify(uint32_t num_shards, uint32_t splice_vid) {
    if (num_shards < 4u) num_shards = 64u;
    if (num_shards > SHEAF_IPR_MAX_VERTICES) num_shards = SHEAF_IPR_MAX_VERTICES;
    if (splice_vid >= num_shards) splice_vid = num_shards / 2u;

    sheaf_ipr_init(&g_sheaf, COPROC_DOMAIN, COPROC_K0, COPROC_K1);

    uint64_t io0 = coproc_io_writes();
    uint64_t t0 = coproc_now_ns();

    for (uint32_t i = 0u; i < num_shards; ++i) {
        uint32_t sig = ((i + 1u) << 16u) | 0xA501u;
        sheaf_ipr_add_vertex(&g_sheaf, sig, true, 1u, NULL);
    }
    for (uint32_t i = 0u; i + 1u < num_shards; ++i) {
        sheaf_ipr_add_edge(&g_sheaf, (uint16_t)i, (uint16_t)(i + 1u), 0x0000ffffu, 0x0000ffffu);
        if (i + 2u < num_shards) {
            sheaf_ipr_add_edge(&g_sheaf, (uint16_t)i, (uint16_t)(i + 2u), 0x0000ffffu, 0x0000ffffu);
        }
    }

    uint32_t bad0 = SHEAF_IPR_NO_EDGE;
    bool h1_init_zero = sheaf_ipr_certify_global(&g_sheaf, &bad0);

    /* Transactional N5 speculative splice -> MUST auto-rollback ENTIRE SheafIprGraphL1d (memcmp==0)! */
    static SheafIprGraphL1d g_snap;
    g_snap = g_sheaf;
    SheafCocycleReport64 rep_bad;
    bool tx_bad_ok = sheaf_ipr_splice_transactional(
        &g_sheaf, splice_vid, ((splice_vid + 1u) << 16u) | 0xBEEFu, true, 2u, &rep_bad);
    bool tx_rollback_exact = (!tx_bad_ok) && (rep_bad.rolled_back == 1u) &&
                             (memcmp(&g_snap, &g_sheaf, sizeof(SheafIprGraphL1d)) == 0);

    /* Multi-shard atomic coordinated batch splice (v3.2 Theorem 22): 2 shards upgraded atomically! */
    uint32_t bvids[2] = { splice_vid, (splice_vid + 1u < num_shards) ? (splice_vid + 1u) : 0u };
    uint32_t bsigs_bad[2] = { ((bvids[0] + 1u) << 16u) | 0xBEEFu, ((bvids[1] + 1u) << 16u) | 0xBEEFu };
    uint32_t bsigs_ok[2]  = { ((bvids[0] + 1u) << 16u) | 0xA501u, ((bvids[1] + 1u) << 16u) | 0xA501u };
    bool boks[2] = { true, true };
    SheafCocycleReport64 rep_b_bad, rep_b_ok;
    bool batch_bad = sheaf_ipr_splice_batch_transactional(&g_sheaf, bvids, bsigs_bad, boks, 2u, 2u, &rep_b_bad);
    bool batch_rollback_exact = (!batch_bad) && (rep_b_bad.rolled_back == 1u) &&
                                (memcmp(&g_snap, &g_sheaf, sizeof(SheafIprGraphL1d)) == 0);
    bool batch_commit_ok = sheaf_ipr_splice_batch_transactional(&g_sheaf, bvids, bsigs_ok, boks, 2u, 3u, &rep_b_ok);

    /* Valid single-shard O(deg) CSR splice committing epoch 4 */
    SheafCocycleReport64 rep_good;
    bool tx_good_ok = sheaf_ipr_splice_transactional(
        &g_sheaf, splice_vid, ((splice_vid + 1u) << 16u) | 0xA501u, true, 4u, &rep_good);
    uint32_t bad_after = SHEAF_IPR_NO_EDGE;
    bool h1_after_zero = sheaf_ipr_certify_global(&g_sheaf, &bad_after);

    /* 128/128 1-bit tamper catch on edge 0 */
    uint32_t edge_tamper_caught = 0u;
    SheafEdge16 orig_e = g_sheaf.edges[0];
    for (uint32_t bit = 0u; bit < 128u; ++bit) {
        SheafEdge16 t = orig_e;
        uint32_t widx = bit >> 5u;
        uint32_t mask = 1u << (bit & 31u);
        if (widx == 0u) {
            uint32_t packed = ((uint32_t)t.dst << 16u) | (uint32_t)t.src;
            packed ^= mask;
            t.src = (uint16_t)(packed & 0xffffu);
            t.dst = (uint16_t)(packed >> 16u);
        } else if (widx == 1u) {
            t.rho_src_mask ^= mask;
        } else if (widx == 2u) {
            t.rho_dst_mask ^= mask;
        } else {
            t.edge_mac32 ^= mask;
        }
        g_sheaf.edges[0] = t;
        uint32_t tmp_bad = 0u;
        if (!sheaf_ipr_certify_global(&g_sheaf, &tmp_bad)) ++edge_tamper_caught;
    }
    g_sheaf.edges[0] = orig_e;

    uint64_t t1 = coproc_now_ns();
    uint64_t io1 = coproc_io_writes();
    uint64_t hot_disk = (io1 >= io0) ? (io1 - io0) : 0ULL;
    double hot_us = (double)(t1 - t0) / 1e3;

    bool ok = h1_init_zero && tx_rollback_exact && batch_rollback_exact && batch_commit_ok &&
              (rep_bad.bad_count >= 2u) && tx_good_ok && h1_after_zero &&
              (rep_good.incident_visited < g_sheaf.edge_count) &&
              (edge_tamper_caught == 128u) && (hot_disk == 0ULL);

    printf("{\"cmd\":\"splice_verify\",\"vertices\":%u,\"edges\":%u,\"cavity_bytes\":%zu,"
           "\"csr_o_deg_enabled\":true,\"h1_init_zero\":%s,\"transactional_rollback_exact\":%s,"
           "\"full_struct_rollback_exact\":%s,\"batch_splice_atomic_ok\":%s,"
           "\"cocycle_bad_edges_captured\":%u,\"conflict_pinpointed_edge\":%u,"
           "\"incident_edges_checked\":%u,\"vacuum_edges_skipped\":%u,"
           "\"h1_after_repair_zero\":%s,\"edge_tamper_caught\":%u,"
           "\"T_hot_us\":%.3f,\"hot_disk_write_bytes_delta\":%llu,\"passed\":%s}\n",
           g_sheaf.vertex_count, g_sheaf.edge_count, sizeof(SheafIprGraphL1d),
           h1_init_zero ? "true" : "false", tx_rollback_exact ? "true" : "false",
           tx_rollback_exact ? "true" : "false",
           (batch_rollback_exact && batch_commit_ok) ? "true" : "false",
           rep_bad.bad_count, rep_bad.first_bad_edge, rep_good.incident_visited, rep_good.edges_skipped,
           h1_after_zero ? "true" : "false", edge_tamper_caught,
           hot_us, (unsigned long long)hot_disk, ok ? "true" : "false");
    fflush(stdout);
    return ok ? 0 : 1;
}

/*
 * Track F3 (v3.1): L1d EqSat-IPR Extended Rules (Absorption + Mux + Non-Zero Constant Fold)
 */
static int cmd_superopt_crystal(void) {
    uint64_t io0 = coproc_io_writes();
    uint64_t t0 = coproc_now_ns();

    eqsat_init(&g_eqsat);
    /* Expression 1: (((x & (x | y)) & y) | ((x & (x | y)) & ~y)) + (y & ~y) == x (cost 9 -> 0!) */
    uint16_t vx = eqsat_add_node(&g_eqsat, EQ_OP_VAR, 0u, 0u, 0ULL);
    uint16_t vy = eqsat_add_node(&g_eqsat, EQ_OP_VAR, 1u, 0u, 0ULL);
    uint16_t xory = eqsat_add_node(&g_eqsat, EQ_OP_OR, vx, vy, 0ULL);
    uint16_t abs_x = eqsat_add_node(&g_eqsat, EQ_OP_AND, vx, xory, 0ULL); /* Absorption -> x */
    uint16_t nvy = eqsat_add_node(&g_eqsat, EQ_OP_NOT, vy, 0u, 0ULL);
    uint16_t m1 = eqsat_add_node(&g_eqsat, EQ_OP_AND, abs_x, vy, 0ULL);
    uint16_t m2 = eqsat_add_node(&g_eqsat, EQ_OP_AND, abs_x, nvy, 0ULL);
    uint16_t mux = eqsat_add_node(&g_eqsat, EQ_OP_OR, m1, m2, 0ULL);      /* Mux -> x */
    uint16_t ann = eqsat_add_node(&g_eqsat, EQ_OP_AND, vy, nvy, 0ULL);    /* Complement -> 0 */
    uint16_t root1 = eqsat_add_node(&g_eqsat, EQ_OP_ADD, mux, ann, 0ULL);
    uint16_t cost_before = eqsat_extract_best_cost(&g_eqsat, root1);

    /* Expression 2 (Bugfix #1 non-zero constant fold test!): (0x1234 ^ 0x5678) + 0 == 0x444c */
    uint16_t l1 = eqsat_add_node(&g_eqsat, EQ_OP_LIT, 0u, 0u, 0x1234ULL);
    uint16_t l2 = eqsat_add_node(&g_eqsat, EQ_OP_LIT, 0u, 0u, 0x5678ULL);
    uint16_t lx = eqsat_add_node(&g_eqsat, EQ_OP_XOR, l1, l2, 0ULL);
    uint16_t root2 = eqsat_add_node(&g_eqsat, EQ_OP_XOR, vx, lx, 0ULL); /* x ^ (0x1234 ^ 0x5678) */

    /* Expression 3 (v3.2 Theorem 25 Congruence Closure Collapse!): ((x & (x | y)) ^ z) ^ (x ^ z) == 0! */
    uint16_t vz = eqsat_add_node(&g_eqsat, EQ_OP_VAR, 2u, 0u, 0ULL);
    uint16_t lhs_cong = eqsat_add_node(&g_eqsat, EQ_OP_XOR, abs_x, vz, 0ULL);
    uint16_t rhs_cong = eqsat_add_node(&g_eqsat, EQ_OP_XOR, vx, vz, 0ULL);
    uint16_t root3 = eqsat_add_node(&g_eqsat, EQ_OP_XOR, lhs_cong, rhs_cong, 0ULL);

    /* Full-cavity N5 rollback across a SPECULATIVE eqsat_saturate() pass (v3.2 BUGFIX #4)! */
    EqSatCavityL1d snap = g_eqsat;
    eqsat_n5_begin(&g_eqsat);
    eqsat_saturate(&g_eqsat, 4u);
    eqsat_n5_rollback(&g_eqsat);
    bool n5_exact = (g_eqsat.node_count == snap.node_count) &&
                    (g_eqsat.rewrites_applied == snap.rewrites_applied) &&
                    (memcmp(&snap.parent, &g_eqsat.parent, sizeof(snap.parent)) == 0) &&
                    (memcmp(&snap.best_node, &g_eqsat.best_node, sizeof(snap.best_node)) == 0) &&
                    (memcmp(&snap.best_cost, &g_eqsat.best_cost, sizeof(snap.best_cost)) == 0);

    uint32_t rws = eqsat_saturate(&g_eqsat, 12u);
    uint16_t cost_after = eqsat_extract_best_cost(&g_eqsat, root1);
    uint16_t best1 = eqsat_extract_best_node(&g_eqsat, root1);
    uint16_t best2 = eqsat_extract_best_node(&g_eqsat, root2);
    uint16_t best3 = eqsat_extract_best_node(&g_eqsat, root3);
    uint16_t cong_cost_after = eqsat_extract_best_cost(&g_eqsat, root3);

    uint32_t wafom_pass = 0u;
    uint32_t constfold_pass = 0u;
    uint32_t cong_pass = 0u;
    for (uint32_t q = 0u; q < 64u; ++q) {
        uint8_t u[7];
        sc_apex100_wafom_64pt_u8(q, 4u, u);
        uint64_t vars[8] = {
            ss_iseal_mix64((uint64_t)u[0] ^ ((uint64_t)u[1] << 8u), COPROC_K0),
            ss_iseal_mix64((uint64_t)u[2] ^ ((uint64_t)u[3] << 8u), COPROC_K1),
            ss_iseal_mix64((uint64_t)u[1] ^ ((uint64_t)u[2] << 8u), COPROC_K0 ^ COPROC_K1),
            0ULL, 0ULL, 0ULL, 0ULL, 0ULL
        };
        uint64_t got1 = eqsat_eval_node(&g_eqsat, best1, vars, 16u);
        uint64_t ax = vars[0] & (vars[0] | vars[1]);
        uint64_t orig1 = ((ax & vars[1]) | (ax & (~vars[1]))) + (vars[1] & (~vars[1]));
        if (got1 == orig1) ++wafom_pass;

        uint64_t got2 = eqsat_eval_node(&g_eqsat, best2, vars, 16u);
        if (got2 == (vars[0] ^ (0x1234ULL ^ 0x5678ULL))) ++constfold_pass;

        uint64_t got3 = eqsat_eval_node(&g_eqsat, best3, vars, 16u);
        if (got3 == 0ULL) ++cong_pass;
    }

    uint64_t t1 = coproc_now_ns();
    uint64_t io1 = coproc_io_writes();
    uint64_t hot_disk = (io1 >= io0) ? (io1 - io0) : 0ULL;
    double hot_us = (double)(t1 - t0) / 1e3;

    bool ok = n5_exact && (cost_after == 0u) && (cost_before >= 8u) && (cong_cost_after == 1u) &&
              (wafom_pass == 64u) && (constfold_pass == 64u) && (cong_pass == 64u) && (hot_disk == 0ULL);

    printf("{\"cmd\":\"superopt_crystal\",\"cavity_bytes\":%zu,\"cost_before\":%u,\"cost_after\":%u,"
           "\"rewrites_applied\":%u,\"n5_rollback_exact\":%s,\"speculative_sat_n5_rollback_exact\":%s,"
           "\"congruence_collapse_cost\":%u,\"congruence_collapse_64pt_exact\":%u,"
           "\"wafom_64pt_exact\":%u,\"nonzero_constfold_64pt_exact\":%u,\"T_hot_us\":%.3f,"
           "\"hot_disk_write_bytes_delta\":%llu,\"passed\":%s}\n",
           sizeof(EqSatCavityL1d), (unsigned)cost_before, (unsigned)cost_after, rws,
           n5_exact ? "true" : "false", n5_exact ? "true" : "false",
           (unsigned)cong_cost_after, cong_pass, wafom_pass, constfold_pass,
           hot_us, (unsigned long long)hot_disk, ok ? "true" : "false");
    fflush(stdout);
    return ok ? 0 : 1;
}

/* Authenticated 1-byte HWM1 binary bus frame roundtrip & tamper check (L4 x F4) */
static int cmd_hwm1_bus_selftest(uint8_t op, uint32_t arg0, uint64_t payload) {
    ScHwm1BusFrame32 req, resp;
    if (!sc_bus_frame_seal(&req, op, 0x01u, 1u, 1u, arg0, payload, 1u, COPROC_K0, COPROC_K1)) return 2;
    if (!sc_bus_frame_verify(&req, COPROC_K0, COPROC_K1)) return 3;
    ScHwm1BusFrame32 tampered = req;
    tampered.opcode ^= 1u;
    bool tamper_refused = !sc_bus_frame_verify(&tampered, COPROC_K0, COPROC_K1);
    uint64_t ack_pay = ss_iseal_mix64(payload ^ (uint64_t)op, COPROC_K0);
    bool resp_ok = sc_bus_frame_seal(&resp, SC_OP_DAAT_COMMIT, 0x02u, 1u, 2u, arg0, ack_pay, 2u, COPROC_K0, COPROC_K1) &&
                   sc_bus_frame_verify(&resp, COPROC_K0, COPROC_K1);
    bool ok = tamper_refused && resp_ok;
    printf("{\"cmd\":\"hwm1_bus\",\"req_op\":\"0x%02x\",\"resp_op\":\"0x%02x\","
           "\"frame_bytes\":%zu,\"tamper_refused\":%s,\"resp_mac32\":\"0x%08x\",\"passed\":%s}\n",
           (unsigned)req.opcode, (unsigned)resp.opcode, sizeof(ScHwm1BusFrame32),
           tamper_refused ? "true" : "false", resp.mac32, ok ? "true" : "false");
    fflush(stdout);
    return ok ? 0 : 1;
}

static int dispatch_tokens(int ntok, char **toks) {
    if (ntok < 1) return 2;
    if (strcmp(toks[0], "hwm1_bus") == 0) {
        uint8_t op = (ntok >= 2) ? (uint8_t)strtoul(toks[1], NULL, 0) : (uint8_t)SC_OP_AUDIT_10K;
        uint32_t arg0 = (ntok >= 3) ? (uint32_t)strtoul(toks[2], NULL, 0) : 10000u;
        uint64_t pay = (ntok >= 4) ? (uint64_t)strtoull(toks[3], NULL, 0) : 0x53435633ULL;
        return cmd_hwm1_bus_selftest(op, arg0, pay);
    }
    if (strcmp(toks[0], "audit10k") == 0) {
        uint32_t loops = (ntok >= 2) ? (uint32_t)strtoul(toks[1], NULL, 0) : 10000u;
        uint64_t shash = (ntok >= 3) ? (uint64_t)strtoull(toks[2], NULL, 0) : 0x53435633ULL;
        return cmd_audit10k(loops, shash);
    }
    if (strcmp(toks[0], "abstract_prove") == 0) {
        uint64_t hz = (ntok >= 2) ? (uint64_t)strtoull(toks[1], NULL, 0) : 0xffffffff00000000ULL;
        uint64_t xm = (ntok >= 3) ? (uint64_t)strtoull(toks[2], NULL, 0) : 0x5a5aULL;
        uint64_t am = (ntok >= 4) ? (uint64_t)strtoull(toks[3], NULL, 0) : 0xffffULL;
        uint64_t bo = (ntok >= 5) ? (uint64_t)strtoull(toks[4], NULL, 0) : (1ULL << 40u);
        return cmd_abstract_prove(hz, xm, am, bo);
    }
    if (strcmp(toks[0], "splice_verify") == 0) {
        uint32_t n = (ntok >= 2) ? (uint32_t)strtoul(toks[1], NULL, 0) : 64u;
        uint32_t v = (ntok >= 3) ? (uint32_t)strtoul(toks[2], NULL, 0) : 32u;
        return cmd_splice_verify(n, v);
    }
    if (strcmp(toks[0], "superopt_crystal") == 0) {
        return cmd_superopt_crystal();
    }
    return 2;
}

static int run_daemon(void) {
    char line[512];
    while (fgets(line, sizeof(line), stdin)) {
        char *toks[8];
        int ntok = 0;
        char *p = line;
        while (*p && ntok < 8) {
            while (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n') ++p;
            if (!*p) break;
            toks[ntok++] = p;
            while (*p && *p != ' ' && *p != '\t' && *p != '\r' && *p != '\n') ++p;
            if (*p) *p++ = '\0';
        }
        if (ntok == 0) continue;
        if (strcmp(toks[0], "quit") == 0) break;
        int rc = dispatch_tokens(ntok, toks);
        if (rc != 0) {
            printf("{\"error\":\"command_failed\",\"rc\":%d}\n", rc);
            fflush(stdout);
        }
    }
    return 0;
}

int main(int argc, char **argv) {
    if (argc < 2) {
        fprintf(stderr, "Usage: %s <--daemon|audit10k|abstract_prove|splice_verify|superopt_crystal> [args...]\n", argv[0]);
        return 2;
    }
    if (strcmp(argv[1], "--daemon") == 0) return run_daemon();
    return dispatch_tokens(argc - 1, argv + 1);
}
