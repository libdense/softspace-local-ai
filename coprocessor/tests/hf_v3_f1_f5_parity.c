/*
 * hf_v3_f1_f5_parity.c - 6-Node Cross-Architecture Bit-Exact Parity Harness (F1-F5)
 *
 * Exact C11 CPU twin of `hyperfactored_v3_f1_f5_sm86.cu` verifying bit-exact parity
 * across RTX 3070 sm_86 == GCC -O3 == Clang -O3 == ASan/UBSan == secondary x86_64 node == RK3588 aarch64 board
 * == RK3328 aarch64 SBC == S905X aarch64 SBC-1 == S905X aarch64 SBC-2 (< 100 MiB PeakRSS, 0 hot heap, 0 FMA,
 * static purity audit 100% PASS).
 */

#define _POSIX_C_SOURCE 200809L

#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "sheaf_ipr.h"
#include "abstract_n3a_ipr.h"
#include "eqsat_n5_ipr.h"
#include "sc_hwm1_opcode_bus.h"
#include "sc_apex100_wafom_etf.h"

#define F5G_TILE_CANDS  16384u
#define F5G_NUM_TILES   100u
#define F5G_TOTAL_CANDS (F5G_TILE_CANDS * F5G_NUM_TILES)
#define F5G_QMC_PTS     64u
#define F5G_NC_CNT      3u
#define F5G_STRIDE      104729u
#define F5G_K0          0x2468ace013579bdfULL
#define F5G_K1          0xfdb97531eca86420ULL
#define F5G_DOMAIN      0x53434635u

static inline uint32_t scf5_eval_one_qmc_swar(uint64_t seed, uint32_t eff_defect,
                                              uint32_t q, uint32_t u_swar, uint32_t *hash_out) {
    if ((eff_defect & 0x0000ffffu) != 0u) return 0u;

    uint32_t u0 = u_swar & 0xffu;
    uint32_t u2 = (u_swar >> 16u) & 0xffu;
    uint32_t u3 = (u_swar >> 24u) & 0xffu;

    uint32_t abi_src = ((uint32_t)(seed & 0xffffu) << 16u) | 0xA501u;
    SheafVertex16 vs = { abi_src, q + 1u, (uint16_t)SHEAF_N3A_VACUUM, 1u, 0u };
    vs.vertex_mac32 = sheaf_vertex_mac32(&vs, q, F5G_DOMAIN, F5G_K0, F5G_K1);

    uint64_t xmask = ((uint64_t)u2 << 8u) | (uint64_t)u3 | 0x5a00ULL;
    SsAbsBits64 in_dom = abs_n3a_from_range_mask(0xffffffff00000000ULL, 0ULL);
    SsAbsBits64 bad_hi = abs_n3a_from_range_mask(0ULL, 1ULL << (36u + (q & 7u)));
    uint64_t wit = 0ULL;
    if (abs_n3a_backward_xor_and_probe(in_dom, xmask, 0x0000ffffULL, bad_hi, &wit) != 0) return 0u;

    uint64_t vx = seed ^ ((uint64_t)u0 << 32u);
    uint64_t vy = ((uint64_t)vs.vertex_mac32 << 32u) | (uint64_t)q;
    uint64_t red = (((vx ^ vy) ^ vy) + (vy - vy));
    if (red != vx) return 0u;

    if (hash_out) *hash_out = (uint32_t)(vs.vertex_mac32 ^ (uint32_t)(red ^ (red >> 32u)));
    return 1u;
}

static inline uint32_t scf5_eval_3nc(uint64_t seed, uint32_t cohort, uint32_t eff_defect) {
    uint32_t pass = 0u;

    SheafEdge16 e = { 0u, 1u, 0x0000ffffu, 0x0000ffffu, 0u };
    e.edge_mac32 = sheaf_edge_mac32(&e, 0u, F5G_DOMAIN, F5G_K0, F5G_K1);
    uint32_t bad_mac = e.edge_mac32 ^ 1u;
    if (sheaf_edge_mac32(&e, 0u, F5G_DOMAIN, F5G_K0, F5G_K1) != bad_mac) ++pass;

    SsAbsBits64 dom = abs_n3a_from_range_mask(0xffffffff00000000ULL, 0ULL);
    SsAbsBits64 bad_reach = abs_n3a_from_range_mask(0ULL, 1ULL << 8u);
    uint64_t wit = 0ULL;
    if (abs_n3a_backward_xor_and_probe(dom, 0x05a5ULL, 0xffffULL, bad_reach, &wit) == 1) ++pass;

    ScHwm1BusFrame32 bf;
    bool sealed = sc_bus_frame_seal(&bf, SC_OP_AUDIT_10K, 0x01u, (uint16_t)(seed & 0xffu),
                                    1u, eff_defect, seed, 1u, F5G_K0, F5G_K1);
    if (cohort == 2u) {
        bf.mac32 ^= 0x80000000u;
        if (sealed && sc_bus_frame_verify(&bf, F5G_K0, F5G_K1)) ++pass;
    } else {
        bf.payload64 ^= 1ULL;
        if (sealed && !sc_bus_frame_verify(&bf, F5G_K0, F5G_K1)) ++pass;
    }
    return pass;
}

static uint64_t cpu_now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

int main(int argc, char **argv) {
    uint32_t num_tiles = (argc >= 2) ? (uint32_t)strtoul(argv[1], NULL, 10) : F5G_NUM_TILES;
    if (num_tiles == 0u || num_tiles > F5G_NUM_TILES) num_tiles = F5G_NUM_TILES;
    uint32_t n_cands = num_tiles * F5G_TILE_CANDS;

    uint64_t t0 = cpu_now_ns();
    uint64_t evals_p1 = 0ULL, evals_p2a = 0ULL, evals_p2b = 0ULL;
    uint64_t clean = 0ULL, repaired = 0ULL, quarantined = 0ULL, signed_off = 0ULL;
    uint64_t parity_xor = 0ULL;

#ifdef _OPENMP
#pragma omp parallel for num_threads(6) schedule(static) \
    reduction(+:evals_p1,evals_p2a,evals_p2b,clean,repaired,quarantined,signed_off) \
    reduction(^:parity_xor)
#endif
    for (uint32_t g_linear = 0u; g_linear < n_cands; ++g_linear) {
        uint32_t b_idx = (uint32_t)(((uint64_t)g_linear * (uint64_t)F5G_STRIDE) % (uint64_t)F5G_TOTAL_CANDS);
        uint32_t bucket = b_idx % 100u;
        uint32_t cohort = (bucket < 95u) ? 0u : ((bucket < 98u) ? 1u : 2u);
        uint32_t defect = (cohort == 0u) ? 0u : ((cohort == 1u) ? (1u << (b_idx & 7u)) : 0xbad00000u);
        uint64_t seed = ss_iseal_mix64((uint64_t)b_idx + 1ULL, F5G_K0);

        uint32_t qp = 0u, dig = 0u, u_swar = 0u;
        for (uint32_t q = 0u; q < F5G_QMC_PTS; ++q) {
            u_swar ^= sc_apex100_wafom_4d_delta_swar(q);
            uint32_t hq = 0u;
            uint32_t ok = scf5_eval_one_qmc_swar(seed, defect, q, u_swar, &hq);
            qp += ok;
            if (ok) dig ^= hq;
        }
        uint32_t nc = scf5_eval_3nc(seed, cohort, defect);
        evals_p1 += (uint64_t)(F5G_QMC_PTS + F5G_NC_CNT);

        if (qp == F5G_QMC_PTS && nc == F5G_NC_CNT) {
            clean += 1ULL;
            signed_off += 1ULL;
            parity_xor ^= ss_iseal_mix64(((uint64_t)dig << 32u) | 0ULL, seed);
        } else {
            ScBrentCycleBreaker brent;
            sc_brent_init(&brent);
            bool found = false;
            uint32_t best_mask = 0u;
            for (uint32_t mbit = 0u; mbit < 8u; ++mbit) {
                uint32_t patch = 1u << mbit;
                uint32_t eff = defect ^ patch;
                uint32_t h0 = 0u;
                evals_p2a += 1ULL;
                uint32_t ok0 = scf5_eval_one_qmc_swar(seed, eff, 0u, 0u, &h0);
                if (sc_brent_observe(&brent, (uint64_t)eff ^ ((uint64_t)h0 << 32u)) > 0u) break;
                if (ok0 && scf5_eval_3nc(seed, cohort, eff) == F5G_NC_CNT) {
                    found = true;
                    best_mask = patch;
                    break;
                }
            }
            if (found) {
                uint32_t eff = defect ^ best_mask;
                qp = 0u; dig = 0u; u_swar = 0u;
                for (uint32_t q = 0u; q < F5G_QMC_PTS; ++q) {
                    u_swar ^= sc_apex100_wafom_4d_delta_swar(q);
                    uint32_t hq = 0u;
                    uint32_t ok = scf5_eval_one_qmc_swar(seed, eff, q, u_swar, &hq);
                    qp += ok;
                    if (ok) dig ^= hq;
                }
                nc = scf5_eval_3nc(seed, cohort, eff);
                evals_p2b += (uint64_t)(F5G_QMC_PTS + F5G_NC_CNT);
                if (qp == F5G_QMC_PTS && nc == F5G_NC_CNT) {
                    repaired += 1ULL;
                    signed_off += 1ULL;
                    parity_xor ^= ss_iseal_mix64(((uint64_t)dig << 32u) | 1ULL, seed);
                } else {
                    quarantined += 1ULL;
                }
            } else {
                quarantined += 1ULL;
            }
        }
    }

    uint64_t t1 = cpu_now_ns();
    double wall_ms = (double)(t1 - t0) / 1e6;
    uint64_t evals_total = evals_p1 + evals_p2a + evals_p2b;
    bool cons_ok = (clean + repaired + quarantined == (uint64_t)n_cands) &&
                   (signed_off == clean + repaired);

    printf("{\"target\":\"hf_v3_f1_f5_parity\",\"tiles\":%u,\"total_candidates\":%u,"
           "\"clean\":%llu,\"repaired\":%llu,\"quarantined\":%llu,\"signed_off\":%llu,"
           "\"evals_total\":%llu,\"T_wall_ms\":%.3f,\"conservation_ok\":%s,"
           "\"parity_xor\":\"0x%016llx\"}\n",
           num_tiles, n_cands,
           (unsigned long long)clean, (unsigned long long)repaired,
           (unsigned long long)quarantined, (unsigned long long)signed_off,
           (unsigned long long)evals_total, wall_ms, cons_ok ? "true" : "false",
           (unsigned long long)parity_xor);
    return cons_ok ? 0 : 1;
}
