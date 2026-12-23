/*
 * hf_v3_publication_bench.c - Bare-Silicon Publication Microbenchmark Suite (Pillar P1)
 *
 * Measures exact steady-state throughput and latency of zero-cost N2/N5 IPR branching:
 *   1. F1 Sheaf-IPR transactional N5 speculative splice + full-struct memcmp==0 rollback (64 & 256 shards)
 *   2. F2 N3a Known-Bits universal 2^64 backward safety proofs/sec
 *   3. F3 EqSat-IPR speculative saturation + congruence closure + full N5 rollback
 *   4. L1 O(changed) 20 B sparse incremental seal vs full O(N) seal on a 12.5 MiB slab
 *
 * Zero hot heap, zero FMA, zero hot disk writes.
 */

#define _POSIX_C_SOURCE 200809L

#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "softspace_incremental_seal.h"
#include "sheaf_ipr.h"
#include "abstract_n3a_ipr.h"
#include "eqsat_n5_ipr.h"

#define PB_K0     0x13579bdf2468ace0ULL
#define PB_K1     0xfdb97531eca86420ULL
#define PB_DOMAIN 0x50554233u
#define PB_R7_SLAB_CARRIERS 819200u /* 819,200 x 16 B = 13,107,200 B = 12.50 MiB slab */

static SsIncCarrier16    g_r7_slab[PB_R7_SLAB_CARRIERS];
static SsIncSealHeader64 g_r7_hdr;
static SheafIprGraphL1d  g_sh64;
static SheafIprGraphL1d  g_sh256;
static EqSatCavityL1d    g_eq;

static uint64_t pb_now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static uint64_t pb_io_writes(void) {
    FILE *f = fopen("/proc/self/io", "r");
    if (!f) return 0ULL;
    char buf[256];
    uint64_t wb = 0ULL;
    while (fgets(buf, sizeof(buf), f)) {
        if (strncmp(buf, "write_bytes:", 12) == 0) wb = (uint64_t)strtoull(buf + 12, NULL, 10);
    }
    fclose(f);
    return wb;
}

static void build_sheaf(SheafIprGraphL1d *g, uint32_t n) {
    sheaf_ipr_init(g, PB_DOMAIN, PB_K0, PB_K1);
    for (uint32_t i = 0u; i < n; ++i) {
        sheaf_ipr_add_vertex(g, ((i + 1u) << 16u) | 0xA501u, true, 1u, NULL);
    }
    for (uint32_t i = 0u; i + 1u < n; ++i) {
        sheaf_ipr_add_edge(g, (uint16_t)i, (uint16_t)(i + 1u), 0x0000ffffu, 0x0000ffffu);
        if (i + 2u < n) {
            sheaf_ipr_add_edge(g, (uint16_t)i, (uint16_t)(i + 2u), 0x0000ffffu, 0x0000ffffu);
        }
    }
}

int main(void) {
    build_sheaf(&g_sh64, 64u);
    build_sheaf(&g_sh256, 256u);

    /* Initialize 12.5 MiB slab */
    for (uint32_t i = 0u; i < PB_R7_SLAB_CARRIERS; ++i) {
        g_r7_slab[i] = ss_iseal_make_carrier(i ^ 0x5a5au, i * 0x9e3779b9u, 0x52375042u,
                                             i, PB_DOMAIN, PB_K0, PB_K1);
    }

    uint64_t io0 = pb_io_writes();

    /* 1. F1 transactional N5 speculative branch + rollback (64 shards, 125 edges) */
    const uint32_t N_SH_ITERS = 200000u;
    uint64_t t0 = pb_now_ns();
    uint64_t sh64_sink = 0ULL;
    for (uint32_t it = 0u; it < N_SH_ITERS; ++it) {
        SheafCocycleReport64 rep;
        bool ok = sheaf_ipr_splice_transactional(&g_sh64, 32u, (33u << 16u) | 0xBEEFu, true, it + 2u, &rep);
        sh64_sink += (uint64_t)(!ok && rep.rolled_back == 1u ? rep.incident_visited : 0u);
    }
    uint64_t t1 = pb_now_ns();
    double sh64_ns = (double)(t1 - t0) / (double)N_SH_ITERS;

    /* 2. F1 transactional N5 speculative branch + rollback (256 shards, 509 edges) */
    t0 = pb_now_ns();
    uint64_t sh256_sink = 0ULL;
    for (uint32_t it = 0u; it < N_SH_ITERS; ++it) {
        SheafCocycleReport64 rep;
        bool ok = sheaf_ipr_splice_transactional(&g_sh256, 128u, (129u << 16u) | 0xBEEFu, true, it + 2u, &rep);
        sh256_sink += (uint64_t)(!ok && rep.rolled_back == 1u ? rep.incident_visited : 0u);
    }
    t1 = pb_now_ns();
    double sh256_ns = (double)(t1 - t0) / (double)N_SH_ITERS;

    /* 3. F2 N3a Known-Bits universal 2^64 safety proofs/sec (anti-DCE volatile seed) */
    const uint32_t N_ABS_ITERS = 20000000u;
    volatile uint64_t v_dom_z = 0xffffffff00000000ULL;
    volatile uint64_t v_amask = 0x000000000000ffffULL;
    volatile uint64_t v_bad_base = 1ULL << 36u;
    SsAbsBits64 in_dom = abs_n3a_from_range_mask(v_dom_z, 0ULL);
    uint64_t amask = v_amask;
    uint64_t bad_base = v_bad_base;
    uint64_t xmask = 0x5a5aULL;
    t0 = pb_now_ns();
    uint64_t abs_safe = 0ULL;
    for (uint32_t it = 0u; it < N_ABS_ITERS; ++it) {
        SsAbsBits64 bad_hi = { 0ULL, bad_base << (it & 15u) };
        uint64_t wit = 0ULL;
        int rc = abs_n3a_backward_xor_and_probe(in_dom, xmask, amask, bad_hi, &wit);
        abs_safe += (uint64_t)(rc == 0 ? 1u : 0u);
        xmask = (xmask ^ (uint64_t)it ^ wit) + (uint64_t)(rc + 1);
    }
    t1 = pb_now_ns();
    volatile uint64_t v_xmask_sink = xmask;
    (void)v_xmask_sink;
    double abs_ns = (double)(t1 - t0) / (double)N_ABS_ITERS;

    /* 4. F3 EqSat-IPR speculative saturation + congruence closure + N5 rollback */
    eqsat_init(&g_eq);
    uint16_t vx = eqsat_add_node(&g_eq, EQ_OP_VAR, 0u, 0u, 0ULL);
    uint16_t vy = eqsat_add_node(&g_eq, EQ_OP_VAR, 1u, 0u, 0ULL);
    uint16_t vz = eqsat_add_node(&g_eq, EQ_OP_VAR, 2u, 0u, 0ULL);
    uint16_t xory = eqsat_add_node(&g_eq, EQ_OP_OR, vx, vy, 0ULL);
    uint16_t abs_x = eqsat_add_node(&g_eq, EQ_OP_AND, vx, xory, 0ULL);
    uint16_t l1 = eqsat_add_node(&g_eq, EQ_OP_XOR, abs_x, vz, 0ULL);
    uint16_t l2 = eqsat_add_node(&g_eq, EQ_OP_XOR, vx, vz, 0ULL);
    uint16_t root = eqsat_add_node(&g_eq, EQ_OP_XOR, l1, l2, 0ULL);
    const uint32_t N_EQ_ITERS = 50000u;
    t0 = pb_now_ns();
    uint64_t eq_sink = 0ULL;
    for (uint32_t it = 0u; it < N_EQ_ITERS; ++it) {
        eqsat_n5_begin(&g_eq);
        uint32_t rws = eqsat_saturate(&g_eq, 6u);
        uint16_t ca = eqsat_extract_best_cost(&g_eq, root);
        eq_sink += (uint64_t)(rws + ca);
        eqsat_n5_rollback(&g_eq);
    }
    t1 = pb_now_ns();
    double eq_us = (double)(t1 - t0) / ((double)N_EQ_ITERS * 1e3);

    /* 5. L1 O(changed) 20 B sparse incremental seal vs full O(N) seal on 12.5 MiB slab */
    t0 = pb_now_ns();
    bool init_ok = ss_iseal_init_full(&g_r7_hdr, g_r7_slab, PB_R7_SLAB_CARRIERS, PB_DOMAIN, 1u, PB_K0, PB_K1);
    t1 = pb_now_ns();
    double r7_full_ms = (double)(t1 - t0) / 1e6;

    const uint32_t N_SEAL_ITERS = 200000u;
    uint32_t idx1[1] = { 1024u };
    SsIncCarrier16 c_a[1], c_b[1];
    c_a[0] = ss_iseal_make_carrier(0xaaaa1111u, 1024u * 0x9e3779b9u, 0x52375043u, 1024u, PB_DOMAIN, PB_K0, PB_K1);
    c_b[0] = ss_iseal_make_carrier(0xbbbb2222u, 1024u * 0x9e3779b9u, 0x52375044u, 1024u, PB_DOMAIN, PB_K0, PB_K1);
    SsIncSealPatchL1d patch_l1d;
    t0 = pb_now_ns();
    uint64_t seal_ok_cnt = 0ULL;
    for (uint32_t it = 0u; it < N_SEAL_ITERS; ++it) {
        bool ok = ss_iseal_commit_sparse(&g_r7_hdr, g_r7_slab, idx1, (it & 1u) ? c_b : c_a, 1u, it + 2u, &patch_l1d);
        if (ok) ++seal_ok_cnt;
    }
    t1 = pb_now_ns();
    double r7_inc_ns = (double)(t1 - t0) / (double)N_SEAL_ITERS;
    double r7_speedup = (r7_full_ms * 1e6) / (r7_inc_ns > 0.001 ? r7_inc_ns : 0.001);

    uint64_t io1 = pb_io_writes();
    uint64_t hot_disk = (io1 >= io0) ? (io1 - io0) : 0ULL;

    bool all_ok = init_ok && (sh64_sink == (uint64_t)N_SH_ITERS * 4ULL) &&
                  (sh256_sink == (uint64_t)N_SH_ITERS * 4ULL) &&
                  (abs_safe == (uint64_t)N_ABS_ITERS) &&
                  (seal_ok_cnt == (uint64_t)N_SEAL_ITERS) && (hot_disk == 0ULL);

    printf("{\"sheaf64_tx_branch_ns\":%.2f,\"sheaf64_branches_per_sec\":%.0f,"
           "\"sheaf256_tx_branch_ns\":%.2f,\"sheaf256_branches_per_sec\":%.0f,"
           "\"o_deg_scaling_ratio_256_over_64\":%.3f,"
           "\"abs_n3a_2_64_proof_ns\":%.2f,\"abs_n3a_proofs_per_sec\":%.0f,"
           "\"eqsat_speculative_sat_rollback_us\":%.3f,\"eqsat_branches_per_sec\":%.0f,"
           "\"r7_12_5mb_full_seal_ms\":%.3f,\"r7_12_5mb_inc_seal_ns\":%.2f,"
           "\"r7_inc_seal_speedup_x\":%.1f,\"eq_sink\":%llu,"
           "\"hot_disk_write_bytes_delta\":%llu,\"passed\":%s}\n",
           sh64_ns, 1e9 / sh64_ns,
           sh256_ns, 1e9 / sh256_ns,
           sh256_ns / (sh64_ns > 0.001 ? sh64_ns : 0.001),
           abs_ns, 1e9 / abs_ns,
           eq_us, 1e6 / eq_us,
           r7_full_ms, r7_inc_ns, r7_speedup,
           (unsigned long long)eq_sink, (unsigned long long)hot_disk,
           all_ok ? "true" : "false");
    return all_ok ? 0 : 1;
}
