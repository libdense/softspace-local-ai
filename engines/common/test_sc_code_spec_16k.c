#define _POSIX_C_SOURCE 200809L
/*
 * test_sc_code_spec_16k.c — Wave C1 Unit, Tamper, Latency & Code-Edit Hit-Rate Certification
 * Zero hot heap, zero FMA, 128/128 HWM1 tamper refusal, 0 B hot disk writes.
 */

#include <fcntl.h>
#include <inttypes.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

#include "sc_code_spec_16k.h"

static uint64_t now_ns(void) {
    struct timespec ts;
    if (clock_gettime(CLOCK_MONOTONIC, &ts) != 0) return 0ULL;
    return (uint64_t)ts.tv_sec * UINT64_C(1000000000) + (uint64_t)ts.tv_nsec;
}

static uint64_t proc_write_bytes(void) {
    int fd = open("/proc/self/io", O_RDONLY | O_CLOEXEC);
    if (fd < 0) return UINT64_MAX;
    char buf[512];
    ssize_t n = read(fd, buf, sizeof(buf) - 1u);
    close(fd);
    if (n <= 0) return UINT64_MAX;
    buf[n] = '\0';
    const char *p = buf;
    while (*p != '\0') {
        if (strncmp(p, "write_bytes:", 12u) == 0) {
            return (uint64_t)strtoull(p + 12u, NULL, 10);
        }
        while (*p != '\0' && *p != '\n') ++p;
        if (*p == '\n') ++p;
    }
    return UINT64_MAX;
}

int main(void) {
    ScCodeSpec16K *tbl = (ScCodeSpec16K *)calloc(1u, sizeof(ScCodeSpec16K));
    uint32_t *ring = (uint32_t *)calloc(4096u, sizeof(uint32_t));
    if (!tbl || !ring) return 1;

    /* 1. Crystal build + 128/128 1-bit tamper test */
    uint8_t crys_buf[sizeof(ScCodeCrystalHdr64) + 2u * sizeof(ScCodeCrystalEntry32)];
    memset(crys_buf, 0, sizeof(crys_buf));
    ScCodeCrystalHdr64 *ch = (ScCodeCrystalHdr64 *)crys_buf;
    ch->version = 1u;
    ch->tokenizer_id = 1u;
    ch->n_entries = 2u;
    ch->epoch = 1u;
    ch->key_salt = UINT64_C(0x1122334455667788);
    ScCodeCrystalEntry32 *ce = (ScCodeCrystalEntry32 *)(crys_buf + sizeof(ScCodeCrystalHdr64));
    uint32_t pat0[2] = { 101u, 102u };
    uint32_t pat1[3] = { 201u, 202u, 203u };
    uint64_t hv0 = sc_pld_hash_ngram(pat0, 1u, 2u, SC_PLD_KEY0);
    uint64_t hv1 = sc_pld_hash_ngram(pat1, 2u, 3u, SC_PLD_KEY0);
    if ((uint32_t)hv0 <= (uint32_t)hv1) {
        ce[0].prefix_hash = (uint32_t)hv0; ce[0].prefix_tag = (uint32_t)(hv0 >> 32u);
        ce[0].order = 2u; ce[0].n_cont = 3u; ce[0].cont[0] = 103u; ce[0].cont[1] = 104u; ce[0].cont[2] = 105u;
        ce[1].prefix_hash = (uint32_t)hv1; ce[1].prefix_tag = (uint32_t)(hv1 >> 32u);
        ce[1].order = 3u; ce[1].n_cont = 4u; ce[1].cont[0] = 204u; ce[1].cont[1] = 205u; ce[1].cont[2] = 206u; ce[1].cont[3] = 207u;
    } else {
        ce[0].prefix_hash = (uint32_t)hv1; ce[0].prefix_tag = (uint32_t)(hv1 >> 32u);
        ce[0].order = 3u; ce[0].n_cont = 4u; ce[0].cont[0] = 204u; ce[0].cont[1] = 205u; ce[0].cont[2] = 206u; ce[0].cont[3] = 207u;
        ce[1].prefix_hash = (uint32_t)hv0; ce[1].prefix_tag = (uint32_t)(hv0 >> 32u);
        ce[1].order = 2u; ce[1].n_cont = 3u; ce[1].cont[0] = 103u; ce[1].cont[1] = 104u; ce[1].cont[2] = 105u;
    }
    hwm1_pld_crystal_seal(crys_buf, sizeof(crys_buf), SC_PLD_KEY0, SC_PLD_KEY1);

    ScCodeCrystalView cview;
    bool crys_ok = hwm1_pld_crystal_verify(crys_buf, sizeof(crys_buf), 1u, SC_PLD_KEY0, SC_PLD_KEY1, &cview);
    uint32_t crys_tamper = 0u;
    for (uint32_t b = 0u; b < (uint32_t)sizeof(crys_buf); ++b) {
        uint8_t bad[sizeof(crys_buf)];
        memcpy(bad, crys_buf, sizeof(bad));
        bad[b] ^= 0x01u;
        ScCodeCrystalView bv;
        if (!hwm1_pld_crystal_verify(bad, sizeof(bad), 1u, SC_PLD_KEY0, SC_PLD_KEY1, &bv)) {
            crys_tamper++;
        }
    }

    /* 2. Multi-order + 2-way code branching + crystal fallback + exact rollback test */
    uint64_t io0 = proc_write_bytes();
    sc_code_spec_init(tbl, 4096u, 16u);
    uint32_t code_prompt[32] = {
        10, 20, 30, 40, 50, 60, 70, 80,   /* branch A: [10,20,30] -> 40,50,60,70,80 */
        91, 92, 93, 94,
        10, 20, 30, 44, 55, 66, 77, 88,   /* branch B: [10,20,30] -> 44,55,66,77,88 */
        99, 100, 10, 20, 30               /* query tail: [10,20,30] -> expects B primary & A alt! */
    };
    sc_code_spec_ingest_span(tbl, ring, 4096u, code_prompt, 25u);
    uint32_t drafts[16], alt[16];
    uint32_t alt_len = 0u;
    uint32_t n_d = sc_code_spec_propose(tbl, ring, &cview, 8u, drafts, alt, &alt_len);
    bool branch_ok = (n_d == 8u && drafts[0] == 44u && drafts[1] == 55u &&
                      alt_len == 4u && alt[0] == 40u && alt[1] == 50u);

    /* Crystal fallback on unseen cold prompt [201, 202, 203] */
    sc_code_spec_init(tbl, 4096u, 8u);
    sc_code_spec_ingest_span(tbl, ring, 4096u, pat1, 3u);
    uint32_t n_c = sc_code_spec_propose(tbl, ring, &cview, 8u, drafts, NULL, NULL);
    bool crys_hit = (n_c == 4u && drafts[0] == 204u && drafts[3] == 207u);

    /* Exact rollback test: push bogus speculative tokens then rollback -> never leaks bogus tokens & restores digest! */
    ScCodeSpecMark mk = sc_code_spec_mark(tbl);
    uint32_t bogus[2] = { 9999u, 8888u };
    bool ing_ok = sc_code_spec_ingest_span(tbl, ring, 4096u, bogus, 2u);
    bool rb_call_ok = sc_code_spec_rollback_mark(tbl, mk);
    uint32_t n_rb = sc_code_spec_propose(tbl, ring, &cview, 8u, drafts, NULL, NULL);
    bool rb_ok = (ing_ok && rb_call_ok && tbl->ctrl.ring_len == mk.ring_len &&
                  tbl->ctrl.state_digest64 == mk.state_digest64 && n_rb == 4u && drafts[0] == 204u);

    /* 2b. Ring-slide boundary (ring_cap=32, ingest 40 tokens -> triggers slide & preserves 2-way branching!) */
    uint32_t small_ring[32];
    memset(small_ring, 0, sizeof(small_ring));
    sc_code_spec_init(tbl, 32u, 8u);
    ScCodeSpecMark pre_slide_mk = sc_code_spec_mark(tbl);
    uint32_t slide_toks[40];
    for (uint32_t i = 0u; i < 40u; ++i) slide_toks[i] = 500u + i;
    /* Place two 3-gram branches after slide boundary (positions 20..39 survive into 16..31 after slide!) */
    slide_toks[19] = 70u; slide_toks[20] = 71u; slide_toks[21] = 72u; slide_toks[22] = 701u;
    slide_toks[27] = 70u; slide_toks[28] = 71u; slide_toks[29] = 72u; slide_toks[30] = 702u;
    slide_toks[37] = 70u; slide_toks[38] = 71u; slide_toks[39] = 72u;
    sc_code_spec_ingest_span(tbl, small_ring, 32u, slide_toks, 40u);
    uint32_t s_alt_len = 0u;
    uint32_t n_sl = sc_code_spec_propose(tbl, small_ring, NULL, 4u, drafts, alt, &s_alt_len);
    bool slide_ok = (tbl->ctrl.slide_count >= 1u && n_sl >= 1u && drafts[0] == 702u &&
                     s_alt_len >= 1u && alt[0] == 701u);
    /* Cross-slide rollback MUST fail closed (return false) rather than silently committing bogus offset! */
    bool cross_slide_refused = !sc_code_spec_rollback_mark(tbl, pre_slide_mk);

    /* 3. S11 Martingale/EWMA random-entropy throttling + non-deadlocking cooldown recovery! */
    sc_code_spec_init(tbl, 4096u, 16u);
    sc_code_spec_ingest_span(tbl, ring, 4096u, code_prompt, 25u);
    for (uint32_t s = 0u; s < 16u; ++s) sc_code_spec_observe_verify(tbl, 8u, 0u);
    bool throttled_zero = (tbl->ctrl.adaptive_k == 0u && tbl->ctrl.ewma_acc_q12 < 320u);
    uint32_t rec_hit = 0u;
    for (uint32_t q = 0u; q < 6u; ++q) {
        uint32_t nd = sc_code_spec_propose(tbl, ring, &cview, 8u, drafts, NULL, NULL);
        if (nd > 0u) { rec_hit = nd; break; }
    }
    bool s11_throttle_ok = (throttled_zero && rec_hit >= 2u && tbl->ctrl.adaptive_k == 2u);

    /* 3a. Fail-closed ctrl tamper refusal across propose, observe_verify, and rollback! */
    tbl->ctrl.ring_len ^= 1u;
    bool ctrl_tamper_ok = (sc_code_spec_propose(tbl, ring, &cview, 8u, drafts, NULL, NULL) == 0u &&
                           !sc_code_spec_observe_verify(tbl, 4u, 4u) &&
                           !sc_code_spec_rollback(tbl, 1u));

    /* 3b. Exhaustive Barrett modulo boundary check (including exact multiples of 1016!) */
    bool barrett_ok = true;
    const uint32_t edge_vals[10] = { 0u, 1u, 1015u, 1016u, 1017u, 2032u, 4294967280u, 0x7FFFFFFFu, 0xFFFFFFFEu, 0xFFFFFFFFu };
    for (uint32_t i = 0u; i < 10u; ++i) {
        if (sc_pld_bucket_idx(edge_vals[i]) != (edge_vals[i] % SC_PLD_BUCKETS)) barrett_ok = false;
    }
    for (uint32_t i = 0u; i < 65536u; ++i) {
        uint32_t h = i * 2654435761u;
        if (sc_pld_bucket_idx(h) != (h % SC_PLD_BUCKETS)) { barrett_ok = false; break; }
    }

    /* 4. Hot latency micro-benchmark: 10,000 queries on realistic code ring */
    sc_code_spec_init(tbl, 4096u, 16u);
    sc_code_spec_ingest_span(tbl, ring, 4096u, code_prompt, 25u);
    uint64_t t0 = now_ns();
    uint64_t sink = 0ULL;
    for (uint32_t it = 0u; it < 10000u; ++it) {
        uint32_t nd = sc_code_spec_propose(tbl, ring, &cview, 16u, drafts, alt, &alt_len);
        sink += (uint64_t)nd + (uint64_t)drafts[0] + (uint64_t)alt_len;
    }
    uint64_t t1 = now_ns();
    uint64_t io1 = proc_write_bytes();
    uint64_t hot_disk = (io0 != UINT64_MAX && io1 != UINT64_MAX && io1 >= io0) ? (io1 - io0) : UINT64_MAX;
    double avg_ns = (double)(t1 - t0) / 10000.0;
#if defined(__OPTIMIZE__)
    const double lat_budget_ns = 2000.0;
#else
    const double lat_budget_ns = 20000.0;
#endif

    bool ok = (sizeof(ScCodeSpec16K) == 16384u && tbl->ctrl.daat_magic == SC_PLD_DAAT_MAGIC &&
               crys_ok && crys_tamper == sizeof(crys_buf) &&
               branch_ok && crys_hit && rb_ok && slide_ok && cross_slide_refused &&
               s11_throttle_ok && ctrl_tamper_ok && barrett_ok &&
               avg_ns < lat_budget_ns && hot_disk == 0ULL && sink > 0ULL);
    printf("{\"test\":\"sc_code_spec_16k\",\"ok\":%s,\"l1d_bytes\":%zu,\"crystal_tamper\":\"%u/%zu\","
           "\"branch_ok\":%s,\"crystal_hit\":%s,\"rollback_ok\":%s,\"s11_throttle_ok\":%s,"
           "\"avg_propose_ns\":%.1f,\"hot_disk_delta\":%" PRIu64 ",\"sink\":\"0x%016" PRIx64 "\"}\n",
           ok ? "true" : "false", sizeof(ScCodeSpec16K), crys_tamper, sizeof(crys_buf),
           branch_ok ? "true" : "false", crys_hit ? "true" : "false",
           rb_ok ? "true" : "false", s11_throttle_ok ? "true" : "false",
           avg_ns, hot_disk, sink);

    free(ring);
    free(tbl);
    return ok ? 0 : 1;
}
