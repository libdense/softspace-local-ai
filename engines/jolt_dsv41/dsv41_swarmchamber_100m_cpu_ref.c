/*
 * dsv41_swarmchamber_100m_cpu_ref.c — Pure ISO C11 GCC/Clang Parity Oracle
 * Verifies exact bit-for-bit 50,000-candidate checksum parity against
 * dsv41_swarmchamber_100m_sm75_sm86 (gcc == clang == nvcc sm_75/sm_86).
 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

#include "dsv41_swarmchamber_100m_core.h"

int main(int argc, char **argv) {
    uint64_t offset = (argc > 1) ? strtoull(argv[1], NULL, 0) : 0x208032ULL;
    uint64_t parity_xor = 0ULL;
    uint64_t clean = 0ULL, repaired = 0ULL, quarantined = 0ULL, evals = 0ULL;

    for (uint64_t i = 0ULL; i < SC100_PARITY_SAMPLE; i++) {
        Dsv41StreamLawSpec64 spec;
        Dsv41StreamVerdict32 v;
        sc100_phase0_synthesize(i, offset, &spec);
        uint32_t qmc = 0U;
        for (uint32_t pt = 0U; pt < SC100_QMC_PTS; pt++) qmc += sc100_eval_qmc_pt(&spec, pt);
        uint32_t nc = sc100_eval_3_nc(&spec);
        sc100_phase2_repair_recert_daat(&spec, qmc, nc, &v);

        if (v.status == 1U) clean++;
        else if (v.status == 2U) repaired++;
        else quarantined++;
        evals += v.evals_used;

        uint64_t h = v.cand_id ^ (((uint64_t)v.score_q16) << 17) ^
                     (((uint64_t)v.status) << 51) ^ ((uint64_t)v.evals_used * 2654435761ULL);
        parity_xor ^= h;
    }

    printf("RESULT_JSON {\"oracle\":\"dsv41_swarmchamber_100m_cpu_ref\",\"sample\":%u,"
           "\"clean\":%llu,\"repaired\":%llu,\"quarantined\":%llu,\"evals\":%llu,"
           "\"parity_50k_xor\":\"0x%016llx\"}\n",
           SC100_PARITY_SAMPLE,
           (unsigned long long)clean, (unsigned long long)repaired,
           (unsigned long long)quarantined, (unsigned long long)evals,
           (unsigned long long)parity_xor);
    return 0;
}
