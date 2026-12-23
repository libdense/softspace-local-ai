/* softdeck.c — Compiled C11 ABI & Freestanding WebAssembly Export Unit for libsoftdeck v2
 *
 * Exports clean C symbols for libsoftdeck.so / libsoftdeck.a, Python ctypes (batched),
 * and freestanding 0-import WebAssembly v1 (wasm32).
 * Enforces N4+N2 zero-copy IPR branching, N3a vacuum skipping, canonical Pass H,
 * bidirectional fail-closed HWM1 framing, and zero hot heap/LUTs.
 */

#include "../include/softdeck.h"

#define SD_API __attribute__((visibility("default")))

SD_API size_t sd_abi_sizeof_deck64(void)       { return sizeof(SdDeck64); }
SD_API size_t sd_abi_sizeof_deck128(void)      { return sizeof(SdDeck128); }
SD_API size_t sd_abi_sizeof_deck_ml(void)      { return sizeof(SdDeckML); }
SD_API size_t sd_abi_sizeof_warp(void)         { return sizeof(SdWarp); }
SD_API size_t sd_abi_sizeof_warp_n4(void)      { return sizeof(SdWarpBaseN4); }
SD_API size_t sd_abi_sizeof_warp_n2(void)      { return sizeof(SdWarpSchedN2); }
SD_API size_t sd_abi_sizeof_warp_delta(void)   { return sizeof(SdWarpDeltaN2); }
SD_API size_t sd_abi_sizeof_n5_cavity(void)    { return sizeof(SdN5Cavity); }

SD_API int sd_abi_deck64_init(SdDeck64 *d, uint64_t n, uint64_t k0, uint64_t k1) {
    return sd_deck64_init(d, n, k0, k1);
}

SD_API uint64_t sd_abi_deck64_at(const SdDeck64 *d, uint64_t u) {
    return sd_deck64_at(d, u);
}

SD_API uint64_t sd_abi_deck64_index_of(const SdDeck64 *d, uint64_t item) {
    return sd_deck64_index_of(d, item);
}

SD_API void sd_abi_deck64_batch(const SdDeck64 *d, uint64_t start_u, uint32_t count, uint64_t *out) {
    for (uint32_t i = 0u; i < count; ++i) out[i] = sd_deck64_at(d, start_u + (uint64_t)i);
}

SD_API int sd_abi_deck128_init(SdDeck128 *d, uint64_t A, uint64_t B, uint64_t k0, uint64_t k1) {
    return sd_deck128_init(d, A, B, k0, k1);
}

SD_API void sd_abi_deck128_at(const SdDeck128 *d, uint64_t in_L, uint64_t in_R,
                              uint64_t *out_L, uint64_t *out_R) {
    SdCoord16B c = { in_L, in_R };
    SdCoord16B y = sd_deck128_at(d, c);
    *out_L = y.L;
    *out_R = y.R;
}

SD_API void sd_abi_deck128_index_of(const SdDeck128 *d, uint64_t in_L, uint64_t in_R,
                                    uint64_t *out_L, uint64_t *out_R) {
    SdCoord16B c = { in_L, in_R };
    SdCoord16B x = sd_deck128_index_of(d, c);
    *out_L = x.L;
    *out_R = x.R;
}

SD_API void sd_abi_deck128_shard_at(const SdDeck128 *d, uint32_t node_id, uint32_t n_nodes,
                                    uint64_t local_u, uint64_t *out_L, uint64_t *out_R) {
    SdCoord16B y = sd_deck128_shard_at(d, node_id, n_nodes, local_u);
    *out_L = y.L;
    *out_R = y.R;
}

SD_API void sd_abi_deck128_shard_batch(const SdDeck128 *d, uint32_t node_id, uint32_t n_nodes,
                                       uint64_t start_local_u, uint32_t count,
                                       uint64_t *out_L, uint64_t *out_R) {
    for (uint32_t i = 0u; i < count; ++i) {
        SdCoord16B y = sd_deck128_shard_at(d, node_id, n_nodes, start_local_u + (uint64_t)i);
        out_L[i] = y.L;
        out_R[i] = y.R;
    }
}

SD_API int sd_abi_deck_ml_init(SdDeckML *d, uint32_t k, const uint64_t *radices,
                               uint64_t k0, uint64_t k1) {
    return sd_deck_ml_init(d, k, radices, k0, k1);
}

SD_API void sd_abi_deck_ml_zoom(SdDeckML *d, uint32_t idx, uint64_t lo, uint64_t w, uint32_t active) {
    sd_deck_ml_zoom(d, idx, lo, w, active != 0u);
}

SD_API void sd_abi_deck_ml_fwd(const SdDeckML *d, const uint64_t *local_in, uint64_t *global_out) {
    sd_deck_ml_fwd(d, local_in, global_out);
}

SD_API void sd_abi_deck_ml_inv(const SdDeckML *d, const uint64_t *global_in, uint64_t *local_out) {
    sd_deck_ml_inv(d, global_in, local_out);
}

SD_API int sd_abi_warp_init(SdWarp *w, uint32_t B, const uint64_t *caps, const uint32_t *quotas,
                            uint64_t k0, uint64_t k1) {
    return sd_warp_init(w, B, caps, quotas, k0, k1);
}

SD_API int sd_abi_warp_init_weights(SdWarp *w, uint32_t B, const uint64_t *caps,
                                    const double *weights, double tail_floor_eps,
                                    uint32_t max_epoch_stride, uint64_t k0, uint64_t k1) {
    return sd_warp_init_weights(w, B, caps, weights, tail_floor_eps, max_epoch_stride, k0, k1);
}

SD_API uint64_t sd_abi_warp_draw(const SdWarp *w, uint64_t u, uint32_t *bucket_out) {
    return sd_warp_draw(w, u, bucket_out);
}

SD_API void sd_abi_warp_draw_batch(const SdWarp *w, uint64_t start_u, uint32_t count,
                                   uint64_t *items_out, uint32_t *buckets_out) {
    for (uint32_t i = 0u; i < count; ++i) {
        uint32_t b = 0u;
        items_out[i] = sd_warp_draw(w, start_u + (uint64_t)i, &b);
        if (buckets_out) buckets_out[i] = b;
    }
}

SD_API uint64_t sd_abi_warp_index_of(const SdWarp *w, uint64_t global_item, uint32_t *bucket_out) {
    return sd_warp_index_of(w, global_item, bucket_out);
}

SD_API void sd_abi_warp_index_of_batch(const SdWarp *w, const uint64_t *items_in, uint32_t count,
                                       uint64_t *u_out, uint32_t *buckets_out) {
    for (uint32_t i = 0u; i < count; ++i) {
        uint32_t b = 0u;
        u_out[i] = sd_warp_index_of(w, items_in[i], &b);
        if (buckets_out) buckets_out[i] = b;
    }
}

SD_API int sd_abi_warp_ipr_step(SdWarp *w, SdN5Cavity *cav, const double *bucket_rewards,
                                double tail_floor_eps, uint32_t max_epoch_stride,
                                double *best_score_io) {
    if (!w) return -2;
    return sd_warp_ipr_step(&w->n4, &w->n2, cav, bucket_rewards, tail_floor_eps, max_epoch_stride, best_score_io);
}

SD_API void sd_abi_n5_cavity_init(SdN5Cavity *cav) {
    sd_n5_cavity_init(cav);
}

SD_API uint32_t sd_abi_passh_tag26(uint64_t w0, uint64_t w1, uint64_t k0, uint64_t k1) {
    return sd_passh_tag26(w0, w1, k0, k1);
}

SD_API int sd_abi_hwm1_pack_deck64(const SdDeck64 *d, uint64_t cursor_u, uint8_t out64[64],
                                   uint64_t ak0, uint64_t ak1) {
    return sd_hwm1_pack_deck64(d, cursor_u, out64, ak0, ak1);
}

SD_API int sd_abi_hwm1_unpack_deck64(const uint8_t in64[64], SdDeck64 *d_out, uint64_t *cursor_out,
                                     uint64_t ak0, uint64_t ak1) {
    return sd_hwm1_unpack_deck64(in64, d_out, cursor_out, ak0, ak1);
}

SD_API int sd_abi_hwm1_pack_deck128(const SdDeck128 *d, uint8_t out64[64], uint64_t ak0, uint64_t ak1) {
    return sd_hwm1_pack_deck128(d, out64, ak0, ak1);
}

SD_API int sd_abi_hwm1_unpack_deck128(const uint8_t in64[64], SdDeck128 *d_out, uint64_t ak0, uint64_t ak1) {
    return sd_hwm1_unpack_deck128(in64, d_out, ak0, ak1);
}

SD_API int sd_abi_hwm1_pack_warp(const SdWarp *w, uint64_t cursor_u, uint8_t *buf, size_t cap,
                                 size_t *out_len, uint64_t ak0, uint64_t ak1) {
    return sd_hwm1_pack_warp(w, cursor_u, buf, cap, out_len, ak0, ak1);
}

SD_API int sd_abi_hwm1_unpack_warp(const uint8_t *buf, size_t len, SdWarp *w_out,
                                   uint64_t *cursor_out, uint64_t ak0, uint64_t ak1) {
    return sd_hwm1_unpack_warp(buf, len, w_out, cursor_out, ak0, ak1);
}

/* Freestanding stateless WASM helper: computes deterministic 64-bit check over prime+PassH+HWM1 */
SD_API uint64_t sd_abi_wasm_parity_digest(uint64_t k0, uint64_t k1) {
    SdDeck64 d;
    if (sd_deck64_init(&d, 1000003ULL, k0, k1) != 0) return 0ULL;
    uint8_t frame[64];
    if (sd_hwm1_pack_deck64(&d, 42ULL, frame, k0, k1) != 0) return 0ULL;
    SdDeck64 d2;
    uint64_t c2 = 0ULL;
    if (sd_hwm1_unpack_deck64(frame, &d2, &c2, k0, k1) != 0 || c2 != 42ULL) return 0ULL;
    uint64_t acc = 0ULL;
    for (uint64_t u = 0ULL; u < 1024ULL; ++u) {
        uint64_t y = sd_deck64_at(&d2, u);
        if (sd_deck64_index_of(&d2, y) != u) return 0ULL;
        acc ^= sd_splitmix64(y ^ u);
    }
    return acc;
}
