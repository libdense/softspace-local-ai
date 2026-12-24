/*
 * test_pulsar_pbit_cpu_ref.c - Pure C11 CPU Reference & Real-Weight Safetensor Verifier
 * for Wave P2 Zero-LUT pbit x Pulsar H32-E8V-2.5B Mixed-Lattice Codec.
 *
 * Dual-tested under GCC (-O3 -Werror -ffp-contract=off), Clang (-O3 -Werror -ffp-contract=off),
 * and ASan/UBSan. Zero hot heap, zero hot LUTs, zero libm, zero FMA.
 */

#define _POSIX_C_SOURCE 200809L

#include <fcntl.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "pulsar_pbit_mixed_lattice.h"

static float bf16_to_f32(uint16_t b) {
    uint32_t u = ((uint32_t)b) << 16u;
    float f = 0.0f;
    memcpy(&f, &u, sizeof(f));
    return f;
}

static uint64_t eval_raw_bf16_file(
    const char* path,
    uint64_t offset_bytes,
    uint32_t n_blocks,
    double* out_cos_no_pbit,
    double* out_cos_with_pbit,
    uint64_t* out_outliers
) {
    int fd = open(path, O_RDONLY);
    if (fd < 0) return 0ULL;
    if (lseek(fd, (off_t)offset_bytes, SEEK_SET) < 0) {
        close(fd);
        return 0ULL;
    }
    double sum0 = 0.0, sum1 = 0.0;
    uint64_t total_out = 0ULL;
    uint64_t evaluated = 0ULL;
    uint16_t raw32[32];
    float w_in[32], w_out0[32], w_out1[32];

    for (uint32_t b = 0u; b < n_blocks; ++b) {
        ssize_t got = read(fd, raw32, sizeof(raw32));
        if (got != (ssize_t)sizeof(raw32)) break;
        for (int i = 0; i < 32; ++i) w_in[i] = bf16_to_f32(raw32[i]);
        int o0 = 0, o1 = 0;
        float c0 = pp_encode_decode_h32_e8v_pbit(w_in, w_out0, 0, &o0);
        float c1 = pp_encode_decode_h32_e8v_pbit(w_in, w_out1, 1, &o1);
        sum0 += (double)c0;
        sum1 += (double)c1;
        total_out += (uint64_t)o1;
        evaluated += 1ULL;
    }
    close(fd);
    if (evaluated > 0ULL) {
        *out_cos_no_pbit = sum0 / (double)evaluated;
        *out_cos_with_pbit = sum1 / (double)evaluated;
    }
    *out_outliers = total_out;
    return evaluated;
}

int main(int argc, char** argv) {
    /* 1. Self-test IMP-9 seal (128/128 tamper), Hutter 2x MDL (64/64 dummy reject), and outlier lift */
    uint8_t slab[128];
    for (uint32_t i = 0u; i < 128u; ++i) slab[i] = (uint8_t)(i * 37u + 13u);
    PulsarImp9Seal224 imp9;
    pp_imp9_seal_init(&imp9, 7ULL, slab, sizeof(slab));
    if (!pp_imp9_seal_verify(&imp9, slab, sizeof(slab))) return 2;

    uint32_t tamper_caught = 0u;
    for (uint32_t b = 0u; b < 128u; ++b) {
        uint8_t bad[128];
        memcpy(bad, slab, sizeof(slab));
        bad[b >> 3u] ^= (uint8_t)(1u << (b & 7u));
        if (!pp_imp9_seal_verify(&imp9, bad, sizeof(bad))) tamper_caught += 1u;
    }
    uint32_t mdl_rejected = 0u;
    for (uint32_t k = 1u; k <= 64u; ++k) {
        if (!pp_hutter_mdl_accept(0u, k)) mdl_rejected += 1u;
    }

    float syn_w[32], syn_o0[32], syn_o1[32];
    for (int i = 0; i < 32; ++i) syn_w[i] = ((float)((i * 17 % 23) - 11)) * 0.04f;
    syn_w[7] = 4.5f;
    int no0 = 0, no1 = 0;
    float syn_c0 = pp_encode_decode_h32_e8v_pbit(syn_w, syn_o0, 0, &no0);
    float syn_c1 = pp_encode_decode_h32_e8v_pbit(syn_w, syn_o1, 1, &no1);

    if (argc >= 4 && strcmp(argv[1], "--eval-bf16") == 0) {
        const char* path = argv[2];
        uint64_t offset = (uint64_t)strtoull(argv[3], NULL, 10);
        uint32_t nblk = (argc >= 5) ? (uint32_t)strtoul(argv[4], NULL, 10) : 4096u;
        double c0 = 0.0, c1 = 0.0;
        uint64_t nout = 0ULL;
        uint64_t ev = eval_raw_bf16_file(path, offset, nblk, &c0, &c1, &nout);
        if (ev == 0ULL) return 3;
        printf("{\"blocks\":%llu,\"weights\":%llu,\"cos_h32_e8v\":%.6f,\"cos_h32_e8v_pbit\":%.6f,\"pbit_outliers\":%llu,\"outlier_rate_pct\":%.4f}\n",
               (unsigned long long)ev,
               (unsigned long long)(ev * 32ULL),
               c0,
               c1,
               (unsigned long long)nout,
               100.0 * (double)nout / (double)(ev * 32ULL));
        return (c1 >= c0 && c1 >= 0.96) ? 0 : 4;
    }

    int pass = (tamper_caught == 128u) && (mdl_rejected == 64u) && (syn_c1 > syn_c0) && (syn_c1 >= 0.99f);
    printf("{\"status\":\"%s\",\"imp9_tamper\":\"%u/128\",\"mdl_dummy_rejected\":%u,\"salience_table_bytes\":%u,\"syn_cos_no_pbit\":%.5f,\"syn_cos_with_pbit\":%.5f}\n",
           pass ? "PASS" : "FAIL",
           tamper_caught,
           mdl_rejected,
           (unsigned)sizeof(PulsarPbitSalienceTable16K),
           (double)syn_c0,
           (double)syn_c1);
    return pass ? 0 : 1;
}
