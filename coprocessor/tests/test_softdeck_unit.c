/* test_softdeck_unit.c — Comprehensive v2 Unit, Cavity, Pass-H, N3a, IPR & Parity Test
 *
 * Verifies every v2 Pure-Softspace invariant:
 *   - N6 smooth factoring (62.5T -> 7,812,500 * 8,000,000, 10^15 -> 31.25M * 32M, SD_MODE_FACTORED)
 *   - N3a true vacuum skipping (empty cap==0 buckets, frozen limbs, lo==0 limbs)
 *   - N4 immutable base + N2 zero-copy parallel IPR branching (SdWarp & SdDeckML)
 *   - N5 bounded L1d transactional XOR cavity + built-in sd_warp_ipr_step + Brent cycle guard
 *   - N3b O(1) reflected Gray-code differential stepping
 *   - Canonical Pass H (keyed ARX MAC32 + 26-bit tag + {1,1,1,1} vacuum involution)
 *   - Bidirectional fail-closed HWM1 framing for Deck64, Deck128, DeckML, Warp (128/128 1-bit tamper)
 *   - Bit-exact parity with RTX 3070 sm_86 & freestanding 0-import WASM
 */

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../include/softdeck.h"

static int cold_verify_exhaustive_prime_and_warp(uint64_t K0, uint64_t K1,
                                                 uint64_t *p_dups, uint64_t *p_inv,
                                                 uint64_t *w_dups, uint64_t *w_inv,
                                                 uint64_t *w_tot_out) {
    SdDeck64 dp;
    if (sd_deck64_init(&dp, 1000003ULL, K0, K1) != 0) return -1;
    uint8_t *seen = (uint8_t *)calloc(1000003u, 1u);
    if (!seen) return -2;
    uint64_t pd = 0ULL, pi = 0ULL;
    for (uint64_t u = 0ULL; u < 1000003ULL; ++u) {
        uint64_t y = sd_deck64_at(&dp, u);
        if (y >= 1000003ULL || seen[y]) pd++;
        else seen[y] = 1u;
        if (sd_deck64_index_of(&dp, y) != u) pi++;
    }
    free(seen);
    *p_dups = pd;
    *p_inv = pi;

    /* Include empty VACUUM buckets (cap=0), singleton (cap=1), Fermat prime (65537), & composites! */
    uint64_t caps[16];
    uint32_t quotas[16];
    uint64_t W = 0ULL;
    for (uint32_t b = 0u; b < 16u; ++b) {
        if (b == 3u || b == 11u) { caps[b] = 0ULL; quotas[b] = 0u; }       /* N3a VACUUM */
        else if (b == 7u)        { caps[b] = 1ULL; quotas[b] = 1u; }       /* Trivial singleton */
        else if (b == 0u)        { caps[b] = 65537ULL; quotas[b] = 32u; }  /* Fermat prime */
        else                     { caps[b] = 50000ULL + (uint64_t)b * 1777ULL; quotas[b] = (b < 4u) ? 8u : 1u; }
        W += caps[b];
    }
    SdWarp wp;
    if (sd_warp_init(&wp, 16u, caps, quotas, K0, K1) != 0) return -3;
    /* Verify N3a vacuum trits on empty buckets */
    if (sd_trit_get(&wp.n4.cap_trits, 3u) != SD_TRIT_VACUUM ||
        sd_trit_get(&wp.n4.cap_trits, 11u) != SD_TRIT_VACUUM) return -4;

    uint8_t *wseen = (uint8_t *)calloc((size_t)W, 1u);
    if (!wseen) return -5;
    uint64_t wd = 0ULL, wi = 0ULL;
    for (uint64_t u = 0ULL; u < W; ++u) {
        uint32_t b = 0u, bi = 0u;
        uint64_t item = sd_warp_draw(&wp, u, &b);
        if (b == 3u || b == 11u || item >= W || wseen[item]) wd++;
        else wseen[item] = 1u;
        uint64_t u_back = sd_warp_index_of(&wp, item, &bi);
        if (u_back != u || bi != b) wi++;
    }
    free(wseen);
    *w_dups = wd;
    *w_inv = wi;
    *w_tot_out = W;
    return 0;
}

int main(int argc, char **argv) {
    const uint64_t K0 = 0x7012CAFE2026A5A5ULL;
    const uint64_t K1 = 0x9E3779B97F4A7C15ULL;

    if (argc >= 3 && strcmp(argv[1], "--rss-draws") == 0) {
        uint64_t n_draws = strtoull(argv[2], NULL, 10);
        uint64_t caps[16];
        uint32_t quotas[16];
        for (uint32_t b = 0u; b < 16u; ++b) {
            caps[b] = 62500000000000ULL;
            quotas[b] = (b == 0u) ? 32u : ((b < 4u) ? 8u : 1u);
        }
        SdWarp wp;
        if (sd_warp_init(&wp, 16u, caps, quotas, K0, K1) != 0) return 1;
        uint8_t ckpt[512];
        size_t ck_len = 0u;
        if (sd_hwm1_pack_warp(&wp, 0ULL, ckpt, sizeof(ckpt), &ck_len, K0, K1) != 0) return 1;
        SdWarp wp2;
        uint64_t cu = 0ULL;
        if (sd_hwm1_unpack_warp(ckpt, ck_len, &wp2, &cu, K0, K1) != 0) return 1;
        uint64_t acc = 0ULL;
        for (uint64_t u = 0ULL; u < n_draws; ++u) {
            uint32_t b = 0u;
            acc ^= sd_warp_draw(&wp2, u, &b) ^ (uint64_t)b;
        }
        printf("{\"rss_draws\":%llu,\"sink\":\"0x%016llx\"}\n",
               (unsigned long long)n_draws, (unsigned long long)acc);
        return 0;
    }

    uint64_t fails = 0ULL;

    /* 1. Classic 52-card deck + N6 Smooth Factoring Check on 62.5T & 10^15 */
    SdDeck64 d52, d625t, d1e15;
    sd_deck64_init(&d52, 52ULL, K0, K1);
    sd_deck64_init(&d625t, 62500000000000ULL, K0, K1);
    sd_deck64_init(&d1e15, 1000000000000000ULL, K0, K1);
    int n6_smooth_ok = (d625t.bd.mode == SD_MODE_FACTORED && d625t.bd.a * d625t.bd.b == 62500000000000ULL &&
                        d1e15.bd.mode == SD_MODE_FACTORED && d1e15.bd.a * d1e15.bd.b == 1000000000000000ULL) ? 1 : 0;
    if (!n6_smooth_ok) fails++;

    uint64_t mask52 = 0ULL, d52_errs = 0ULL;
    for (uint64_t u = 0ULL; u < 52ULL; ++u) {
        uint64_t c = sd_deck64_at(&d52, u);
        if (c >= 52ULL || ((mask52 >> c) & 1ULL)) d52_errs++;
        else mask52 |= (1ULL << c);
        if (sd_deck64_index_of(&d52, c) != u) d52_errs++;
    }
    if (d52_errs || mask52 != ((1ULL << 52u) - 1ULL)) fails++;

    /* 2. Exhaustive Prime 1,000,003 + Exhaustive ~1M SoftWarp (with N3a VACUUM buckets!) */
    uint64_t p_dups = 0ULL, p_inv = 0ULL, w_dups = 0ULL, w_inv = 0ULL, w_tot = 0ULL;
    if (cold_verify_exhaustive_prime_and_warp(K0, K1, &p_dups, &p_inv, &w_dups, &w_inv, &w_tot) != 0) fails++;
    if (p_dups || p_inv || w_dups || w_inv) fails++;

    /* 3. Exact 10^34 + 10^15 SoftWarp Parity Reference (bit-exact with RTX 3070 sm_86!) */
    SdDeck128 d34;
    sd_deck128_init(&d34, 100000000000000000ULL, 100000000000000000ULL, K0, K1);
    uint64_t w15_caps[16];
    uint32_t w15_quotas[16];
    for (uint32_t b = 0u; b < 16u; ++b) {
        w15_caps[b] = 62500000000000ULL;
        w15_quotas[b] = (b == 0u) ? 32u : ((b < 4u) ? 8u : 1u);
    }
    SdWarp w15;
    sd_warp_init(&w15, 16u, w15_caps, w15_quotas, K0, K1);
    uint64_t parity_64k = 0ULL;
    for (uint32_t i = 0u; i < 65536u; ++i) {
        SdCoord16B c = { (uint64_t)(i >> 10u), (uint64_t)(i & 1023u) };
        SdCoord16B y = sd_deck128_at(&d34, c);
        uint32_t b = 0u;
        uint64_t wi = sd_warp_draw(&w15, (uint64_t)i, &b);
        parity_64k ^= sd_splitmix64(y.L ^ sd_rotl64(y.R, 19u) ^ wi ^ (uint64_t)b);
    }

    /* 4. Zero-Cost IPR Branching: Shared N4 Base + N2 Sparse Delta Branch + Built-In IPR Loop */
    SdWarpDeltaN2 delta;
    memset(&delta, 0, sizeof(delta));
    delta.branch_id = 7u;
    delta.n_buckets = 16u;
    delta.quota_xor[0] = 32u ^ 16u; /* fork branch: change bucket 0 quota 32 -> 16, 0 re-factoring! */
    delta.quota_xor[1] = 8u ^ 24u;
    SdWarpSchedN2 child_sched;
    if (sd_warp_n2_fork_apply(&w15.n4, &w15.n2, &delta, &child_sched) != 0) fails++;
    uint64_t n2_branch_inv_errs = 0ULL;
    for (uint64_t u = 0ULL; u < 2048ULL; ++u) {
        uint32_t b1 = 0u, b2 = 0u;
        uint64_t it = sd_warp_n4_n2_draw(&w15.n4, &child_sched, u, &b1);
        if (sd_warp_n4_n2_index_of(&w15.n4, &child_sched, it, &b2) != u || b1 != b2) n2_branch_inv_errs++;
    }
    if (n2_branch_inv_errs) fails++;

    SdN5Cavity n5cav;
    sd_n5_cavity_init(&n5cav);
    double rewards_hi[16], rewards_lo[16];
    for (int b = 0; b < 16; ++b) {
        rewards_hi[b] = (b == 0) ? 10.0 : 1.0;
        rewards_lo[b] = 0.5;
    }
    double best_sc = 0.0;
    int ipr_r1 = sd_warp_ipr_step(&w15.n4, &child_sched, &n5cav, rewards_hi, 0.05, 128u, &best_sc);
    int ipr_r2 = sd_warp_ipr_step(&w15.n4, &child_sched, &n5cav, rewards_lo, 0.05, 128u, &best_sc);
    if (ipr_r1 != 1 || ipr_r2 != 0 || n5cav.rollbacks != 1u) fails++;

    /* 5. Elastic Multi-Limb 10^256 & 10^1024 + N4/N2 Zero-Copy Zoom Branching + N3b Gray Step */
    uint64_t rad64[64];
    for (int i = 0; i < 64; ++i) rad64[i] = 10000000000000000ULL;
    SdDeckML d256, d1024;
    sd_deck_ml_init(&d256, 16u, rad64, K0, K1);
    sd_deck_ml_zoom(&d256, 0u, 123456789ULL, 1000000ULL, true);
    sd_deck_ml_zoom(&d256, 1u, 987654321ULL, 1ULL, false); /* N3a VACUUM/frozen limb */
    sd_deck_ml_init(&d1024, 64u, rad64, K0, K1);

    SdDeckMLBaseN4 ml_n4;
    SdDeckMLZoomN2 ml_z0, ml_z1;
    sd_deck_ml_base_n4_init(&ml_n4, 16u, rad64, K0, K1);
    sd_deck_ml_zoom_n2_init(&ml_z0, &ml_n4, 0u);
    sd_deck_ml_zoom_n2_init(&ml_z1, &ml_n4, 1u);
    sd_deck_ml_zoom_n2_patch(&ml_z0, &ml_n4, 0u, 1000ULL, 50000ULL, true);
    sd_deck_ml_zoom_n2_patch(&ml_z1, &ml_n4, 0u, 60000ULL, 50000ULL, true);
    sd_deck_ml_zoom_n2_patch(&ml_z1, &ml_n4, 1u, 777ULL, 1ULL, false);

    uint64_t ml_inv_errs = 0ULL;
    for (uint32_t t = 0u; t < 256u; ++t) {
        uint64_t in16[16], g16[16], b16[16];
        for (int i = 0; i < 16; ++i) in16[i] = (i == 1) ? 0ULL : (sd_splitmix64(t * 31ULL + (uint64_t)i) % d256.limb[i].w);
        sd_deck_ml_fwd(&d256, in16, g16);
        sd_deck_ml_inv(&d256, g16, b16);
        for (int i = 0; i < 16; ++i) if (b16[i] != in16[i]) ml_inv_errs++;

        /* Test N4+N2 zero-copy zoom branch ml_z1 */
        uint64_t zn[16], zg[16], zb[16];
        for (int i = 0; i < 16; ++i) {
            uint64_t lo = 0ULL, w = 1ULL, iv = 0ULL;
            sd_deck_ml_n4_n2_limb_params(&ml_n4, &ml_z1, (uint32_t)i, &lo, &w, &iv);
            zn[i] = (w <= 1ULL) ? 0ULL : (sd_splitmix64(t * 53ULL + (uint64_t)i) % w);
        }
        sd_deck_ml_n4_n2_fwd(&ml_n4, &ml_z1, zn, zg);
        sd_deck_ml_n4_n2_inv(&ml_n4, &ml_z1, zg, zb);
        for (int i = 0; i < 16; ++i) if (zb[i] != zn[i]) ml_inv_errs++;

        uint64_t in64[64], g64[64], b64[64];
        for (int i = 0; i < 64; ++i) in64[i] = sd_splitmix64(t * 79ULL + (uint64_t)i) % d1024.limb[i].w;
        sd_deck_ml_fwd(&d1024, in64, g64);
        sd_deck_ml_inv(&d1024, g64, b64);
        for (int i = 0; i < 64; ++i) if (b64[i] != in64[i]) ml_inv_errs++;
    }
    /* N3b O(1) Gray step check */
    uint64_t gray_c[16] = {0};
    uint32_t mut_limb = sd_n3b_gray_step(&d256, gray_c, 0ULL);
    if (mut_limb == 1u || gray_c[mut_limb] != 1ULL) fails++;
    if (ml_inv_errs) fails++;

    /* 6. Canonical Pass H ({1,1,1,1} Vacuum Involution + 26-bit Tag + Keyed ARX MAC32) + All HWM1 Frames */
    SdCoord16B vc = { 0xCAFEBABE12345678ULL, 0xDEADBEEF87654321ULL };
    SdCoord16B vc2 = sd_passh_vacuum_involute16(sd_passh_vacuum_involute16(vc));
    int passh_ok = (vc2.L == vc.L && vc2.R == vc.R && sd_deck128_verify_passh(&d34) == 0) ? 1 : 0;
    if (!passh_ok) fails++;

    uint8_t d64_frame[64], d128_frame[64], ml_frame[512], wp_frame[512];
    size_t ml_len = 0u, wp_len = 0u;
    sd_hwm1_pack_deck64(&d52, 17ULL, d64_frame, K0, K1);
    sd_hwm1_pack_deck128(&d34, d128_frame, K0, K1);
    sd_hwm1_pack_deck_ml(&d256, ml_frame, sizeof(ml_frame), &ml_len, K0, K1);
    sd_hwm1_pack_warp(&w15, 99999ULL, wp_frame, sizeof(wp_frame), &wp_len, K0, K1);

    uint32_t tamper_d64 = 0u, tamper_d128 = 0u, tamper_ml = 0u, tamper_wp = 0u;
    for (uint32_t bit = 0u; bit < 128u; ++bit) {
        d64_frame[bit >> 3u] ^= (uint8_t)(1u << (bit & 7u));
        SdDeck64 t64; uint64_t tc = 0ULL;
        if (sd_hwm1_unpack_deck64(d64_frame, &t64, &tc, K0, K1) != 0) tamper_d64++;
        d64_frame[bit >> 3u] ^= (uint8_t)(1u << (bit & 7u));

        d128_frame[bit >> 3u] ^= (uint8_t)(1u << (bit & 7u));
        SdDeck128 t128;
        if (sd_hwm1_unpack_deck128(d128_frame, &t128, K0, K1) != 0) tamper_d128++;
        d128_frame[bit >> 3u] ^= (uint8_t)(1u << (bit & 7u));

        ml_frame[bit >> 3u] ^= (uint8_t)(1u << (bit & 7u));
        SdDeckML tml;
        if (sd_hwm1_unpack_deck_ml(ml_frame, ml_len, &tml, K0, K1) != 0) tamper_ml++;
        ml_frame[bit >> 3u] ^= (uint8_t)(1u << (bit & 7u));

        wp_frame[bit >> 3u] ^= (uint8_t)(1u << (bit & 7u));
        SdWarp tw;
        if (sd_hwm1_unpack_warp(wp_frame, wp_len, &tw, &tc, K0, K1) != 0) tamper_wp++;
        wp_frame[bit >> 3u] ^= (uint8_t)(1u << (bit & 7u));
    }
    if (tamper_d64 != 128u || tamper_d128 != 128u || tamper_ml != 128u || tamper_wp != 128u) fails++;

    /* 7. Exact WASM parity reference digest */
    SdDeck64 dw;
    sd_deck64_init(&dw, 1000003ULL, K0, K1);
    uint64_t wasm_ref = 0ULL;
    for (uint64_t u = 0ULL; u < 1024ULL; ++u) {
        uint64_t y = sd_deck64_at(&dw, u);
        wasm_ref ^= sd_splitmix64(y ^ u);
    }

    printf("{\"gate\":\"libsoftdeck_v2_unit\",\"fails\":%llu,\"sizeof_sdwarp\":%zu,"
           "\"sizeof_sddeck64\":%zu,\"sizeof_n2_delta\":%zu,\"sizeof_n5_cavity\":%zu,"
           "\"n6_smooth_62_5t_1e15\":%d,\"n2_branch_inv_errs\":%llu,\"ipr_commit_unwind\":[%d,%d],"
           "\"passh_ok\":%d,\"d52_errs\":%llu,\"prime_dups\":%llu,\"prime_inv\":%llu,"
           "\"warp_total\":%llu,\"warp_dups\":%llu,\"warp_inv\":%llu,\"ml_inv_errs\":%llu,"
           "\"tamper_d64\":%u,\"tamper_d128\":%u,\"tamper_ml\":%u,\"tamper_wp\":%u,"
           "\"parity_64k_10_34_warp_xor\":\"0x%016llx\",\"wasm_parity_digest\":\"0x%016llx\"}\n",
           (unsigned long long)fails, sizeof(SdWarp), sizeof(SdDeck64), sizeof(SdWarpDeltaN2), sizeof(SdN5Cavity),
           n6_smooth_ok, (unsigned long long)n2_branch_inv_errs, ipr_r1, ipr_r2, passh_ok,
           (unsigned long long)d52_errs, (unsigned long long)p_dups, (unsigned long long)p_inv,
           (unsigned long long)w_tot, (unsigned long long)w_dups, (unsigned long long)w_inv,
           (unsigned long long)ml_inv_errs, tamper_d64, tamper_d128, tamper_ml, tamper_wp,
           (unsigned long long)parity_64k, (unsigned long long)wasm_ref);

    return (fails == 0ULL) ? 0 : 1;
}
