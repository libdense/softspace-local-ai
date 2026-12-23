/*
 * highwayman_core.c — freestanding iso c11 highwayman binary transport and tunnel core
 *
 * dual-target freestanding implementation:
 *   - native c11: clang -O3 -std=c11 -Wall -Wextra -Werror -ffp-contract=off
 *   - 0-import wasm32-simd128: clang --target=wasm32 -O3 -msimd128 -mbulk-memory
 *       -fno-builtin -nostdlib -ffp-contract=off -Wall -Wextra -Werror
 *
 * zero heap allocation, zero external libraries, zero wasm imports.
 */

#include "../include/highwayman.h"

#if defined(__clang__) || !defined(__GNUC__)
#pragma STDC FP_CONTRACT OFF
#endif

/* ============================================================================
 * 1. freestanding memory, endian, and constant-time helpers
 * ============================================================================ */

static void hwm_zero(void *dst, size_t len) {
    volatile uint8_t *p = (volatile uint8_t *)dst;
    for (size_t i = 0; i < len; i++) {
        p[i] = 0u;
    }
}

static void hwm_copy(void *dst, const void *src, size_t len) {
    uint8_t *d = (uint8_t *)dst;
    const uint8_t *s = (const uint8_t *)src;
    for (size_t i = 0; i < len; i++) {
        d[i] = s[i];
    }
}

static inline uint16_t hwm_load_le16(const uint8_t *p) {
    return (uint16_t)((uint16_t)p[0] | ((uint16_t)p[1] << 8));
}

static inline uint32_t hwm_load_le32(const uint8_t *p) {
    return ((uint32_t)p[0])
         | ((uint32_t)p[1] << 8)
         | ((uint32_t)p[2] << 16)
         | ((uint32_t)p[3] << 24);
}

static inline uint64_t hwm_load_le64(const uint8_t *p) {
    return ((uint64_t)hwm_load_le32(p))
         | ((uint64_t)hwm_load_le32(p + 4) << 32);
}

static inline void hwm_store_le16(uint8_t *p, uint16_t v) {
    p[0] = (uint8_t)(v & 0xffu);
    p[1] = (uint8_t)((v >> 8) & 0xffu);
}

static inline void hwm_store_le32(uint8_t *p, uint32_t v) {
    p[0] = (uint8_t)(v & 0xffu);
    p[1] = (uint8_t)((v >> 8) & 0xffu);
    p[2] = (uint8_t)((v >> 16) & 0xffu);
    p[3] = (uint8_t)((v >> 24) & 0xffu);
}

static inline void hwm_store_le64(uint8_t *p, uint64_t v) {
    hwm_store_le32(p, (uint32_t)(v & 0xffffffffu));
    hwm_store_le32(p + 4, (uint32_t)(v >> 32));
}

static inline uint32_t hwm_rotr32(uint32_t x, unsigned r) {
    return (x >> r) | (x << (32u - r));
}

static inline uint64_t hwm_rotl64(uint64_t x, unsigned r) {
    return (x << r) | (x >> (64u - r));
}

static inline uint64_t hwm_splitmix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

HWM_EXPORT int hwm_ct_eq(const uint8_t *a, const uint8_t *b, size_t len) {
    uint8_t diff = 0u;
    for (size_t i = 0; i < len; i++) {
        diff |= (uint8_t)(a[i] ^ b[i]);
    }
    return diff == 0u ? 1 : 0;
}

/* ============================================================================
 * 2. freestanding sha-256, siphash-2-4-128, arx mac32, merkle16, dk_chain
 * ============================================================================ */

static const uint32_t HWM_SHA256_K[64] = {
    0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u,
    0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
    0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u,
    0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
    0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu,
    0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
    0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u,
    0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
    0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u,
    0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
    0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u,
    0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
    0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u,
    0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
    0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u,
    0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u
};

typedef struct {
    uint32_t state[8];
    uint64_t total_bits;
    uint8_t  buf[64];
    size_t   buf_len;
} hwm_sha256_ctx_t;

static void hwm_sha256_compress(uint32_t s[8], const uint8_t *blk) {
    uint32_t w[64];
    for (int i = 0; i < 16; i++) {
        w[i] = ((uint32_t)blk[i * 4] << 24)
             | ((uint32_t)blk[i * 4 + 1] << 16)
             | ((uint32_t)blk[i * 4 + 2] << 8)
             | ((uint32_t)blk[i * 4 + 3]);
    }
    for (int i = 16; i < 64; i++) {
        uint32_t s0 = hwm_rotr32(w[i - 15], 7u) ^ hwm_rotr32(w[i - 15], 18u) ^ (w[i - 15] >> 3);
        uint32_t s1 = hwm_rotr32(w[i - 2], 17u) ^ hwm_rotr32(w[i - 2], 19u) ^ (w[i - 2] >> 10);
        w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }

    uint32_t a = s[0], b = s[1], c = s[2], d = s[3];
    uint32_t e = s[4], f = s[5], g = s[6], h = s[7];
    for (int i = 0; i < 64; i++) {
        uint32_t S1 = hwm_rotr32(e, 6u) ^ hwm_rotr32(e, 11u) ^ hwm_rotr32(e, 25u);
        uint32_t ch = (e & f) ^ ((~e) & g);
        uint32_t t1 = h + S1 + ch + HWM_SHA256_K[i] + w[i];
        uint32_t S0 = hwm_rotr32(a, 2u) ^ hwm_rotr32(a, 13u) ^ hwm_rotr32(a, 22u);
        uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
        uint32_t t2 = S0 + maj;

        h = g; g = f; f = e; e = d + t1;
        d = c; c = b; b = a; a = t1 + t2;
    }

    s[0] += a; s[1] += b; s[2] += c; s[3] += d;
    s[4] += e; s[5] += f; s[6] += g; s[7] += h;
}

static void hwm_sha256_init(hwm_sha256_ctx_t *ctx) {
    ctx->state[0] = 0x6a09e667u; ctx->state[1] = 0xbb67ae85u;
    ctx->state[2] = 0x3c6ef372u; ctx->state[3] = 0xa54ff53au;
    ctx->state[4] = 0x510e527fu; ctx->state[5] = 0x9b05688cu;
    ctx->state[6] = 0x1f83d9abu; ctx->state[7] = 0x5be0cd19u;
    ctx->total_bits = 0ULL;
    ctx->buf_len = 0u;
}

static void hwm_sha256_update(hwm_sha256_ctx_t *ctx, const uint8_t *data, size_t len) {
    ctx->total_bits += (uint64_t)len * 8ULL;
    size_t pos = 0u;
    if (ctx->buf_len > 0u) {
        while (pos < len && ctx->buf_len < 64u) {
            ctx->buf[ctx->buf_len++] = data[pos++];
        }
        if (ctx->buf_len == 64u) {
            hwm_sha256_compress(ctx->state, ctx->buf);
            ctx->buf_len = 0u;
        }
    }
    while (pos + 64u <= len) {
        hwm_sha256_compress(ctx->state, data + pos);
        pos += 64u;
    }
    while (pos < len && ctx->buf_len < 64u) {
        ctx->buf[ctx->buf_len++] = data[pos++];
    }
}

static void hwm_sha256_final(hwm_sha256_ctx_t *ctx, uint8_t out32[32]) {
    ctx->buf[ctx->buf_len++] = 0x80u;
    if (ctx->buf_len > 56u) {
        while (ctx->buf_len < 64u) ctx->buf[ctx->buf_len++] = 0u;
        hwm_sha256_compress(ctx->state, ctx->buf);
        ctx->buf_len = 0u;
    }
    while (ctx->buf_len < 56u) ctx->buf[ctx->buf_len++] = 0u;
    for (int i = 0; i < 8; i++) {
        ctx->buf[56 + i] = (uint8_t)((ctx->total_bits >> (56 - i * 8)) & 0xffULL);
    }
    hwm_sha256_compress(ctx->state, ctx->buf);
    for (int i = 0; i < 8; i++) {
        out32[i * 4]     = (uint8_t)((ctx->state[i] >> 24) & 0xffu);
        out32[i * 4 + 1] = (uint8_t)((ctx->state[i] >> 16) & 0xffu);
        out32[i * 4 + 2] = (uint8_t)((ctx->state[i] >> 8) & 0xffu);
        out32[i * 4 + 3] = (uint8_t)(ctx->state[i] & 0xffu);
    }
}

HWM_EXPORT void hwm_sha256(const uint8_t *data, size_t len, uint8_t out32[32]) {
    hwm_sha256_ctx_t ctx;
    hwm_sha256_init(&ctx);
    if (data && len > 0u) {
        hwm_sha256_update(&ctx, data, len);
    }
    hwm_sha256_final(&ctx, out32);
}

#define HWM_SIPROUND(v0, v1, v2, v3) do {          \
    (v0) += (v1); (v1) = hwm_rotl64((v1), 13u);    \
    (v1) ^= (v0); (v0) = hwm_rotl64((v0), 32u);    \
    (v2) += (v3); (v3) = hwm_rotl64((v3), 16u);    \
    (v3) ^= (v2);                                  \
    (v0) += (v3); (v3) = hwm_rotl64((v3), 21u);    \
    (v3) ^= (v0);                                  \
    (v2) += (v1); (v1) = hwm_rotl64((v1), 17u);    \
    (v1) ^= (v2); (v2) = hwm_rotl64((v2), 32u);    \
} while (0)

HWM_EXPORT void hwm_siphash24_128(const uint8_t key[16], const uint8_t *msg, size_t len, uint8_t out16[16]) {
    uint64_t k0 = hwm_load_le64(key);
    uint64_t k1 = hwm_load_le64(key + 8);

    uint64_t v0 = 0x736f6d6570736575ULL ^ k0;
    uint64_t v1 = 0x646f72616e646f6dULL ^ k1 ^ 0xeeULL;
    uint64_t v2 = 0x6c7967656e657261ULL ^ k0;
    uint64_t v3 = 0x7465646279746573ULL ^ k1;

    size_t blocks = len / 8u;
    for (size_t i = 0u; i < blocks; i++) {
        uint64_t m = hwm_load_le64(msg + i * 8u);
        v3 ^= m;
        HWM_SIPROUND(v0, v1, v2, v3);
        HWM_SIPROUND(v0, v1, v2, v3);
        v0 ^= m;
    }

    uint64_t b = ((uint64_t)(len & 0xffu)) << 56;
    const uint8_t *tail = msg + blocks * 8u;
    switch (len & 7u) {
        case 7u: b |= ((uint64_t)tail[6]) << 48; /* fallthrough */
        case 6u: b |= ((uint64_t)tail[5]) << 40; /* fallthrough */
        case 5u: b |= ((uint64_t)tail[4]) << 32; /* fallthrough */
        case 4u: b |= ((uint64_t)tail[3]) << 24; /* fallthrough */
        case 3u: b |= ((uint64_t)tail[2]) << 16; /* fallthrough */
        case 2u: b |= ((uint64_t)tail[1]) << 8;  /* fallthrough */
        case 1u: b |= ((uint64_t)tail[0]); break;
        default: break;
    }

    v3 ^= b;
    HWM_SIPROUND(v0, v1, v2, v3);
    HWM_SIPROUND(v0, v1, v2, v3);
    v0 ^= b;

    v2 ^= 0xeeULL;
    HWM_SIPROUND(v0, v1, v2, v3);
    HWM_SIPROUND(v0, v1, v2, v3);
    HWM_SIPROUND(v0, v1, v2, v3);
    HWM_SIPROUND(v0, v1, v2, v3);
    uint64_t h0 = v0 ^ v1 ^ v2 ^ v3;

    v1 ^= 0xddULL;
    HWM_SIPROUND(v0, v1, v2, v3);
    HWM_SIPROUND(v0, v1, v2, v3);
    HWM_SIPROUND(v0, v1, v2, v3);
    HWM_SIPROUND(v0, v1, v2, v3);
    uint64_t h1 = v0 ^ v1 ^ v2 ^ v3;

    hwm_store_le64(out16, h0);
    hwm_store_le64(out16 + 8, h1);
}

HWM_EXPORT uint32_t hwm_arx_mac32(uint64_t k0, uint64_t k1, uint64_t w0, uint64_t w1) {
    uint64_t v0 = 0x243f6a8885a308d3ULL ^ k0;
    uint64_t v1 = 0x13198a2e03707344ULL ^ k1;
    uint64_t v2 = 0xa4093822299f31d0ULL ^ w0;
    uint64_t v3 = 0x082efa98ec4e6c89ULL ^ w1;

    for (int r = 0; r < 4; r++) {
        HWM_SIPROUND(v0, v1, v2, v3);
    }
    v2 ^= k0 ^ w1;
    v3 ^= k1 ^ w0;
    for (int r = 0; r < 4; r++) {
        HWM_SIPROUND(v0, v1, v2, v3);
    }
    uint64_t tag = (v0 ^ v1) ^ (v2 ^ v3);
    return (uint32_t)((tag ^ (tag >> 32)) & 0xffffffffu);
}

HWM_EXPORT void hwm_merkle16_sha256(const uint8_t *payload, size_t len, uint8_t out32[32]) {
    uint8_t nodes[16][32];
    for (uint32_t s = 0u; s < 16u; s++) {
        size_t lo = ((size_t)s * len) / 16u;
        size_t hi = ((size_t)(s + 1u) * len) / 16u;
        hwm_sha256_ctx_t ctx;
        uint8_t dom[2];
        dom[0] = 0x00u;
        dom[1] = (uint8_t)s;
        hwm_sha256_init(&ctx);
        hwm_sha256_update(&ctx, dom, 2u);
        if (payload && hi > lo) {
            hwm_sha256_update(&ctx, payload + lo, hi - lo);
        }
        hwm_sha256_final(&ctx, nodes[s]);
    }
    uint32_t width = 16u;
    while (width > 1u) {
        uint32_t half = width / 2u;
        for (uint32_t i = 0u; i < half; i++) {
            uint8_t buf[65];
            buf[0] = 0x01u;
            hwm_copy(buf + 1, nodes[i * 2u], 32u);
            hwm_copy(buf + 33, nodes[i * 2u + 1u], 32u);
            hwm_sha256(buf, 65u, nodes[i]);
        }
        width = half;
    }
    hwm_copy(out32, nodes[0], 32u);
}

HWM_EXPORT void hwm_dk_chain_next(const uint8_t prev32[32], uint8_t out32[32]) {
    uint8_t buf[40];
    buf[0] = 'h'; buf[1] = 'w'; buf[2] = 'm'; buf[3] = '-';
    buf[4] = 'd'; buf[5] = 'k'; buf[6] = '0'; buf[7] = '1';
    hwm_copy(buf + 8, prev32, 32u);
    hwm_sha256(buf, 40u, out32);
}

/* ============================================================================
 * 3. frame 1 (20 b daat20) and frame 2 (88 b hwm1_sl2 with t < 0 rewind)
 * ============================================================================ */

static uint32_t hwm_daat20_compute_mac(const hwm_daat20_t *d, uint64_t k0, uint64_t k1) {
    uint8_t wire[16];
    hwm_store_le16(wire + 0, d->magic);
    wire[2] = d->tag;
    wire[3] = d->arity;
    hwm_store_le32(wire + 4, d->ref_id);
    hwm_store_le32(wire + 8, d->epoch);
    hwm_store_le32(wire + 12, d->payload32);
    return hwm_arx_mac32(k0, k1, hwm_load_le64(wire), hwm_load_le64(wire + 8));
}

HWM_EXPORT void hwm_daat20_seal(hwm_daat20_t *d, uint64_t k0, uint64_t k1) {
    if (!d) return;
    d->magic = HWM_MAGIC_DAAT;
    d->mac32 = hwm_daat20_compute_mac(d, k0, k1);
}

HWM_EXPORT bool hwm_daat20_verify(const hwm_daat20_t *d, uint64_t k0, uint64_t k1) {
    if (!d) return false;
    if (d->magic != HWM_MAGIC_DAAT) return false;
    uint32_t expected = hwm_daat20_compute_mac(d, k0, k1);
    return ((expected ^ d->mac32) == 0u);
}

static inline uint16_t hwm_mod_p(int64_t x) {
    int64_t r = x % (int64_t)HWM_SL2_PRIME;
    if (r < 0) r += (int64_t)HWM_SL2_PRIME;
    return (uint16_t)r;
}

HWM_EXPORT uint32_t hwm_sl2_det(uint16_t a, uint16_t b, uint16_t c, uint16_t d) {
    int64_t det = (int64_t)a * (int64_t)d - (int64_t)b * (int64_t)c;
    return (uint32_t)hwm_mod_p(det);
}

static void hwm_sl2_pack_prefix72(const hwm_sl2_t *env, uint8_t out72[72]) {
    hwm_store_le32(out72 + 0, env->magic);
    hwm_store_le32(out72 + 4, (uint32_t)env->signed_epoch);
    hwm_store_le16(out72 + 8, env->q);
    hwm_store_le16(out72 + 10, env->p);
    hwm_store_le16(out72 + 12, env->a);
    hwm_store_le16(out72 + 14, env->b);
    hwm_store_le16(out72 + 16, env->c);
    hwm_store_le16(out72 + 18, env->d);
    hwm_store_le32(out72 + 20, env->mac32);
    hwm_store_le64(out72 + 24, env->policy_u64);
    hwm_store_le64(out72 + 32, env->wave_id);
    hwm_copy(out72 + 40, env->state_root, 32u);
}

static uint32_t hwm_sl2_compute_mac32(const hwm_sl2_t *env, uint64_t k0, uint64_t k1) {
    uint8_t hdr20[20];
    hwm_store_le32(hdr20 + 0, env->magic);
    hwm_store_le32(hdr20 + 4, (uint32_t)env->signed_epoch);
    hwm_store_le16(hdr20 + 8, env->q);
    hwm_store_le16(hdr20 + 10, env->p);
    hwm_store_le16(hdr20 + 12, env->a);
    hwm_store_le16(hdr20 + 14, env->b);
    hwm_store_le16(hdr20 + 16, env->c);
    hwm_store_le16(hdr20 + 18, env->d);
    uint64_t w0 = hwm_load_le64(hdr20);
    uint64_t w1 = hwm_load_le64(hdr20 + 8) ^ ((uint64_t)hwm_load_le32(hdr20 + 16) << 32) ^ env->wave_id;
    return hwm_arx_mac32(k0, k1, w0, w1);
}

static bool hwm_sl2_coords_valid(const hwm_sl2_t *env) {
    if (env->q >= HWM_SL2_PRIME || env->p >= HWM_SL2_PRIME) return false;
    if (env->a >= HWM_SL2_PRIME || env->b >= HWM_SL2_PRIME) return false;
    if (env->c >= HWM_SL2_PRIME || env->d >= HWM_SL2_PRIME) return false;
    return hwm_sl2_det(env->a, env->b, env->c, env->d) == 1u;
}

HWM_EXPORT bool hwm_sl2_seal(hwm_sl2_t *env, const uint8_t sip_key[16], uint64_t k0, uint64_t k1) {
    if (!env || !sip_key) return false;
    if (!hwm_sl2_coords_valid(env)) return false;
    env->magic = HWM_MAGIC_HWM1;
    env->mac32 = hwm_sl2_compute_mac32(env, k0, k1);
    uint8_t prefix[72];
    hwm_sl2_pack_prefix72(env, prefix);
    hwm_siphash24_128(sip_key, prefix, 72u, env->siphash128);
    return true;
}

HWM_EXPORT bool hwm_sl2_verify(const hwm_sl2_t *env, const uint8_t sip_key[16], uint64_t k0, uint64_t k1) {
    if (!env || !sip_key) return false;
    if (env->magic != HWM_MAGIC_HWM1) return false;
    if (!hwm_sl2_coords_valid(env)) return false;
    if (hwm_sl2_compute_mac32(env, k0, k1) != env->mac32) return false;
    uint8_t prefix[72];
    uint8_t tag[16];
    hwm_sl2_pack_prefix72(env, prefix);
    hwm_siphash24_128(sip_key, prefix, 72u, tag);
    return hwm_ct_eq(tag, env->siphash128, 16u) == 1;
}

HWM_EXPORT bool hwm_sl2_step(hwm_sl2_t *env, uint32_t steps, const uint8_t sip_key[16], uint64_t k0, uint64_t k1) {
    if (!hwm_sl2_verify(env, sip_key, k0, k1)) return false;
    int64_t a = env->a, b = env->b, c = env->c, d = env->d;
    int64_t q = env->q, p = env->p;
    for (uint32_t i = 0u; i < steps; i++) {
        int64_t nq = hwm_mod_p(a * q + b * p);
        int64_t np = hwm_mod_p(c * q + d * p);
        q = nq;
        p = np;
        env->signed_epoch += 1;
    }
    env->q = (uint16_t)q;
    env->p = (uint16_t)p;
    return hwm_sl2_seal(env, sip_key, k0, k1);
}

HWM_EXPORT bool hwm_sl2_rewind(hwm_sl2_t *env, uint32_t steps, const uint8_t sip_key[16], uint64_t k0, uint64_t k1) {
    if (!hwm_sl2_verify(env, sip_key, k0, k1)) return false;
    int64_t a = env->a, b = env->b, c = env->c, d = env->d;
    int64_t q = env->q, p = env->p;
    for (uint32_t i = 0u; i < steps; i++) {
        int64_t nq = hwm_mod_p(d * q - b * p);
        int64_t np = hwm_mod_p(a * p - c * q);
        q = nq;
        p = np;
        env->signed_epoch -= 1;
    }
    env->q = (uint16_t)q;
    env->p = (uint16_t)p;
    return hwm_sl2_seal(env, sip_key, k0, k1);
}

/* ============================================================================
 * 4. frame 3 (160 b hwm1_oracle160) and frame 4 (728 b ssz2)
 * ============================================================================ */

static void hwm_oracle160_pack_prefix144(const hwm_oracle160_t *o, uint8_t out144[144]) {
    hwm_store_le32(out144 + 0, o->magic);
    hwm_store_le32(out144 + 4, o->flags);
    hwm_store_le64(out144 + 8, o->epoch);
    hwm_copy(out144 + 16, o->dk_chain, 32u);
    hwm_copy(out144 + 48, o->prev_hash, 32u);
    hwm_copy(out144 + 80, o->world_root, 32u);
    hwm_copy(out144 + 112, o->payload_merkle16, 32u);
}

HWM_EXPORT void hwm_oracle160_seal(hwm_oracle160_t *o, const uint8_t *payload, size_t payload_len, const uint8_t sip_key[16]) {
    if (!o || !sip_key) return;
    o->magic = HWM_MAGIC_HWMO;
    hwm_merkle16_sha256(payload, payload_len, o->payload_merkle16);
    uint8_t prefix[144];
    hwm_oracle160_pack_prefix144(o, prefix);
    hwm_siphash24_128(sip_key, prefix, 144u, o->siphash128);
}

HWM_EXPORT bool hwm_oracle160_verify(const hwm_oracle160_t *o, const uint8_t *payload, size_t payload_len, const uint8_t sip_key[16]) {
    if (!o || !sip_key) return false;
    if (o->magic != HWM_MAGIC_HWMO) return false;
    uint8_t expected_merkle[32];
    hwm_merkle16_sha256(payload, payload_len, expected_merkle);
    if (!hwm_ct_eq(expected_merkle, o->payload_merkle16, 32u)) return false;
    uint8_t prefix[144];
    uint8_t tag[16];
    hwm_oracle160_pack_prefix144(o, prefix);
    hwm_siphash24_128(sip_key, prefix, 144u, tag);
    return hwm_ct_eq(tag, o->siphash128, 16u) == 1;
}

static void hwm_ssz2_compute_global_root(const hwm_ssz2_t *z, uint8_t out32[32]) {
    uint8_t shard_merkle[32];
    hwm_merkle16_sha256((const uint8_t *)z->shard_roots, HWM_CAVITIES * 32u, shard_merkle);
    uint8_t buf[56];
    hwm_store_le32(buf + 0, z->magic);
    hwm_store_le32(buf + 4, z->shard_groups);
    hwm_store_le64(buf + 8, z->epoch);
    hwm_store_le64(buf + 16, z->active_mask);
    hwm_copy(buf + 24, shard_merkle, 32u);
    hwm_sha256(buf, 56u, out32);
}

static void hwm_ssz2_pack_prefix568(const hwm_ssz2_t *z, uint8_t out568[568]) {
    hwm_store_le32(out568 + 0, z->magic);
    hwm_store_le32(out568 + 4, z->shard_groups);
    hwm_store_le64(out568 + 8, z->epoch);
    hwm_store_le64(out568 + 16, z->active_mask);
    hwm_copy(out568 + 24, z->global_root, 32u);
    hwm_copy(out568 + 56, (const uint8_t *)z->shard_roots, HWM_CAVITIES * 32u);
}

HWM_EXPORT void hwm_ssz2_seal(hwm_ssz2_t *z, const uint8_t sip_key[16]) {
    if (!z || !sip_key) return;
    z->magic = HWM_MAGIC_SSZ2;
    z->shard_groups = HWM_CAVITIES;
    hwm_ssz2_compute_global_root(z, z->global_root);
    z->oracle.epoch = z->epoch;
    hwm_copy(z->oracle.world_root, z->global_root, 32u);
    uint8_t prefix[568];
    hwm_ssz2_pack_prefix568(z, prefix);
    hwm_oracle160_seal(&z->oracle, prefix, 568u, sip_key);
}

HWM_EXPORT bool hwm_ssz2_verify(const hwm_ssz2_t *z, const uint8_t sip_key[16]) {
    if (!z || !sip_key) return false;
    if (z->magic != HWM_MAGIC_SSZ2 || z->shard_groups != HWM_CAVITIES) return false;
    uint8_t expected_root[32];
    hwm_ssz2_compute_global_root(z, expected_root);
    if (!hwm_ct_eq(expected_root, z->global_root, 32u)) return false;
    if (!hwm_ct_eq(expected_root, z->oracle.world_root, 32u)) return false;
    if (z->oracle.epoch != z->epoch) return false;
    uint8_t prefix[568];
    hwm_ssz2_pack_prefix568(z, prefix);
    return hwm_oracle160_verify(&z->oracle, prefix, 568u, sip_key);
}

/* ============================================================================
 * 5. 16 kib l1d rcu blackboard (2048 b header + 256 x 56 b slots = 16384 b)
 * ============================================================================ */

static inline void hwm_fence_release(void) {
#ifndef __wasm__
    __atomic_thread_fence(__ATOMIC_RELEASE);
#endif
}

static inline void hwm_fence_acquire(void) {
#ifndef __wasm__
    __atomic_thread_fence(__ATOMIC_ACQUIRE);
#endif
}

HWM_EXPORT void hwm_bb_init(hwm_blackboard256_t *bb) {
    if (!bb) return;
    hwm_zero(bb, sizeof(*bb));
    bb->hdr.magic = HWM_MAGIC_BB;
    bb->hdr.slot_count = HWM_BB_SLOTS;
    bb->hdr.pcie_inner_transfers = 0ULL;
    bb->hdr.internal_ipc_bytes = 0ULL;
    for (uint32_t i = 0u; i < HWM_BB_SLOTS; i++) {
        bb->slots[i].cavity_id = i / HWM_SHARDS_PER_CAVITY;
        bb->slots[i].shard_id = i % HWM_SHARDS_PER_CAVITY;
        bb->slots[i].n3a_trit = HWM_N3A_VACUUM;
        for (int k = 0; k < 4; k++) {
            bb->slots[i].carrier.lane[k] = HWM_PASS_H_VACUUM;
        }
    }
}

HWM_EXPORT bool hwm_bb_publish(hwm_blackboard256_t *bb, uint32_t slot_idx,
                               uint64_t epoch, uint64_t metric_q16, uint64_t policy_u64,
                               uint32_t n3a_trit, const hwm_particle16_t *carrier,
                               hwm_daat20_t *daat_out, uint64_t k0, uint64_t k1) {
    if (!bb || slot_idx >= HWM_BB_SLOTS || bb->hdr.magic != HWM_MAGIC_BB) return false;
    uint32_t trit = n3a_trit & 3u;

    /* seqlock begin (odd sequence) */
    uint32_t s = bb->hdr.slot_seq[slot_idx];
    bb->hdr.slot_seq[slot_idx] = s + 1u;
    hwm_fence_release();

    hwm_bb_slot_t *slot = &bb->slots[slot_idx];
    slot->epoch = epoch;
    slot->metric_q16 = metric_q16;
    slot->policy_u64 = policy_u64;
    slot->cavity_id = slot_idx / HWM_SHARDS_PER_CAVITY;
    slot->shard_id = slot_idx % HWM_SHARDS_PER_CAVITY;
    slot->n3a_trit = trit;
    slot->flags = 1u;
    if (carrier) {
        for (int k = 0; k < 4; k++) slot->carrier.lane[k] = carrier->lane[k];
    }

    /* pack 2-bit n3a wake trit inline (0 b external wake queue) */
    uint32_t byte_idx = slot_idx >> 2;
    uint32_t shift = (slot_idx & 3u) * 2u;
    bb->hdr.n3a_wake_packed[byte_idx] =
        (uint8_t)((bb->hdr.n3a_wake_packed[byte_idx] & ~(3u << shift)) | (trit << shift));

    hwm_fence_release();
    bb->hdr.slot_seq[slot_idx] = s + 2u;
    bb->hdr.published_writes += 1ULL;
    if (epoch > bb->hdr.commander_epoch) {
        bb->hdr.commander_epoch = epoch;
    }

    if (daat_out) {
        daat_out->magic = HWM_MAGIC_DAAT;
        daat_out->tag = (uint8_t)trit;
        daat_out->arity = 4u;
        daat_out->ref_id = slot_idx;
        daat_out->epoch = (uint32_t)(epoch & 0xffffffffULL);
        daat_out->payload32 = (uint32_t)((metric_q16 ^ policy_u64 ^ (uint64_t)slot->carrier.lane[0]) & 0xffffffffULL);
        hwm_daat20_seal(daat_out, k0, k1);
    }
    return true;
}

HWM_EXPORT bool hwm_bb_read(const hwm_blackboard256_t *bb, uint32_t slot_idx, hwm_bb_slot_t *out) {
    if (!bb || !out || slot_idx >= HWM_BB_SLOTS || bb->hdr.magic != HWM_MAGIC_BB) return false;
    for (int tries = 0; tries < 64; tries++) {
        uint32_t s1 = bb->hdr.slot_seq[slot_idx];
        hwm_fence_acquire();
        if (s1 & 1u) continue;
        hwm_copy(out, &bb->slots[slot_idx], sizeof(hwm_bb_slot_t));
        hwm_fence_acquire();
        uint32_t s2 = bb->hdr.slot_seq[slot_idx];
        if (s1 == s2) return true;
    }
    return false;
}

HWM_EXPORT uint32_t hwm_bb_wake_trit(const hwm_blackboard256_t *bb, uint32_t slot_idx) {
    if (!bb || slot_idx >= HWM_BB_SLOTS) return 0u;
    uint32_t byte_idx = slot_idx >> 2;
    uint32_t shift = (slot_idx & 3u) * 2u;
    return (uint32_t)((bb->hdr.n3a_wake_packed[byte_idx] >> shift) & 3u);
}

HWM_EXPORT void hwm_bb_fold_ssz2(const hwm_blackboard256_t *bb, hwm_ssz2_t *out, const uint8_t sip_key[16]) {
    if (!bb || !out || !sip_key) return;
    hwm_zero(out, sizeof(*out));
    out->epoch = bb->hdr.commander_epoch;
    uint64_t mask = 0ULL;
    for (uint32_t cav = 0u; cav < HWM_CAVITIES; cav++) {
        hwm_sha256_ctx_t ctx;
        hwm_sha256_init(&ctx);
        uint32_t active = 0u;
        for (uint32_t sh = 0u; sh < HWM_SHARDS_PER_CAVITY; sh++) {
            const hwm_bb_slot_t *slot = &bb->slots[cav * HWM_SHARDS_PER_CAVITY + sh];
            uint8_t raw[56];
            hwm_store_le64(raw + 0, slot->epoch);
            hwm_store_le64(raw + 8, slot->metric_q16);
            hwm_store_le64(raw + 16, slot->policy_u64);
            hwm_store_le32(raw + 24, slot->cavity_id);
            hwm_store_le32(raw + 28, slot->shard_id);
            hwm_store_le32(raw + 32, slot->n3a_trit);
            hwm_store_le32(raw + 36, slot->flags);
            for (int k = 0; k < 4; k++) hwm_store_le32(raw + 40 + (size_t)k * 4u, slot->carrier.lane[k]);
            hwm_sha256_update(&ctx, raw, 56u);
            if (slot->n3a_trit != HWM_N3A_VACUUM) active = 1u;
        }
        hwm_sha256_final(&ctx, out->shard_roots[cav]);
        if (active) mask |= (1ULL << cav);
    }
    out->active_mask = mask;
    hwm_ssz2_seal(out, sip_key);
}

/* ============================================================================
 * 6. t-n2 sparse xor delta tunnel, t-n4 coarse-residual tunnel, roofline bus
 * ============================================================================ */

static uint32_t hwm_fnv1a32(const uint8_t *data, size_t len) {
    uint32_t h = 2166136261u;
    for (size_t i = 0u; i < len; i++) {
        h ^= (uint32_t)data[i];
        h *= 16777619u;
    }
    return h;
}

HWM_EXPORT size_t hwm_tn2_packet_size(uint32_t delta_count) {
    return sizeof(hwm_tn2_hdr_t) + (size_t)delta_count * sizeof(hwm_tn2_entry_t);
}

HWM_EXPORT bool hwm_tn2_pack(const hwm_particle16_t *base_slab, const hwm_particle16_t *cur_slab,
                             uint32_t total_particles, uint64_t base_epoch, uint32_t shard_id,
                             uint8_t *out_buf, size_t out_cap, size_t *out_len) {
    if (!base_slab || !cur_slab || !out_buf || !out_len) return false;
    if (out_cap < sizeof(hwm_tn2_hdr_t)) return false;

    uint32_t count = 0u;
    size_t pos = sizeof(hwm_tn2_hdr_t);
    for (uint32_t i = 0u; i < total_particles; i++) {
        uint32_t d0 = base_slab[i].lane[0] ^ cur_slab[i].lane[0];
        uint32_t d1 = base_slab[i].lane[1] ^ cur_slab[i].lane[1];
        uint32_t d2 = base_slab[i].lane[2] ^ cur_slab[i].lane[2];
        uint32_t d3 = base_slab[i].lane[3] ^ cur_slab[i].lane[3];
        if ((d0 | d1 | d2 | d3) != 0u) {
            if (pos + sizeof(hwm_tn2_entry_t) > out_cap) return false;
            hwm_store_le32(out_buf + pos + 0, i);
            hwm_store_le32(out_buf + pos + 4, 0u);
            hwm_store_le32(out_buf + pos + 8, d0);
            hwm_store_le32(out_buf + pos + 12, d1);
            hwm_store_le32(out_buf + pos + 16, d2);
            hwm_store_le32(out_buf + pos + 20, d3);
            pos += sizeof(hwm_tn2_entry_t);
            count++;
        }
    }

    hwm_store_le32(out_buf + 0, HWM_MAGIC_TN2);
    hwm_store_le32(out_buf + 4, 0u);
    hwm_store_le64(out_buf + 8, base_epoch);
    hwm_store_le32(out_buf + 16, total_particles);
    hwm_store_le32(out_buf + 20, count);
    hwm_store_le32(out_buf + 24, shard_id);
    hwm_store_le32(out_buf + 28, 0u);
    uint32_t csum = hwm_fnv1a32(out_buf, pos);
    hwm_store_le32(out_buf + 28, csum);

    *out_len = pos;
    return true;
}

HWM_EXPORT bool hwm_tn2_unpack(const uint8_t *pkt, size_t pkt_len,
                               hwm_particle16_t *slab_inout, uint32_t total_particles,
                               hwm_tn2_hdr_t *hdr_out) {
    if (!pkt || !slab_inout || pkt_len < sizeof(hwm_tn2_hdr_t)) return false;
    uint32_t magic = hwm_load_le32(pkt + 0);
    if (magic != HWM_MAGIC_TN2) return false;
    uint32_t pkt_total = hwm_load_le32(pkt + 16);
    uint32_t delta_count = hwm_load_le32(pkt + 20);
    uint32_t stored_csum = hwm_load_le32(pkt + 28);
    if (pkt_total > total_particles) return false;
    size_t expected_len = hwm_tn2_packet_size(delta_count);
    if (pkt_len != expected_len) return false;

    /* verify checksum with checksum field zeroed */
    uint8_t hdr_zero[32];
    hwm_copy(hdr_zero, pkt, 32u);
    hwm_store_le32(hdr_zero + 28, 0u);
    uint32_t h = 2166136261u;
    for (size_t i = 0u; i < 32u; i++) { h ^= (uint32_t)hdr_zero[i]; h *= 16777619u; }
    for (size_t i = 32u; i < pkt_len; i++) { h ^= (uint32_t)pkt[i]; h *= 16777619u; }
    if (h != stored_csum) return false;

    /* bounds check before mutating slab (fail-closed atomicity) */
    for (uint32_t e = 0u; e < delta_count; e++) {
        size_t off = sizeof(hwm_tn2_hdr_t) + (size_t)e * sizeof(hwm_tn2_entry_t);
        uint32_t idx = hwm_load_le32(pkt + off);
        if (idx >= total_particles) return false;
    }

    for (uint32_t e = 0u; e < delta_count; e++) {
        size_t off = sizeof(hwm_tn2_hdr_t) + (size_t)e * sizeof(hwm_tn2_entry_t);
        uint32_t idx = hwm_load_le32(pkt + off);
        slab_inout[idx].lane[0] ^= hwm_load_le32(pkt + off + 8);
        slab_inout[idx].lane[1] ^= hwm_load_le32(pkt + off + 12);
        slab_inout[idx].lane[2] ^= hwm_load_le32(pkt + off + 16);
        slab_inout[idx].lane[3] ^= hwm_load_le32(pkt + off + 20);
    }

    if (hdr_out) {
        hdr_out->magic = magic;
        hdr_out->flags = hwm_load_le32(pkt + 4);
        hdr_out->base_epoch = hwm_load_le64(pkt + 8);
        hdr_out->total_particles = pkt_total;
        hdr_out->delta_count = delta_count;
        hdr_out->shard_id = hwm_load_le32(pkt + 24);
        hdr_out->checksum32 = stored_csum;
    }
    return true;
}

static size_t hwm_tn4_elem_bytes(uint16_t depth, uint32_t coarse_shift) {
    if (depth == 1u) {
        if (coarse_shift == 16u) return 2u;
        if (coarse_shift >= 8u) return 3u;
        return 4u;
    }
    if (depth == 2u) {
        return (coarse_shift <= 8u) ? 1u : 2u;
    }
    return 0u;
}

HWM_EXPORT size_t hwm_tn4_packet_size(uint16_t depth, uint32_t elem_count, uint32_t coarse_shift) {
    if (coarse_shift < 1u || coarse_shift > 16u) return 0u;
    size_t bpe = hwm_tn4_elem_bytes(depth, coarse_shift);
    if (bpe == 0u) return 0u;
    return sizeof(hwm_tn4_hdr_t) + (size_t)elem_count * bpe;
}

HWM_EXPORT bool hwm_tn4_pack(const int32_t *master, uint32_t elem_count,
                             uint16_t depth, uint32_t coarse_shift,
                             uint32_t shard_id, uint64_t epoch,
                             uint8_t *out_buf, size_t out_cap, size_t *out_len) {
    if (!master || !out_buf || !out_len) return false;
    if (coarse_shift < 1u || coarse_shift > 16u) return false;
    if (depth != 1u && depth != 2u) return false;
    size_t total = hwm_tn4_packet_size(depth, elem_count, coarse_shift);
    if (total == 0u || total > out_cap) return false;
    size_t bpe = hwm_tn4_elem_bytes(depth, coarse_shift);
    uint32_t payload_bytes = (uint32_t)(total - sizeof(hwm_tn4_hdr_t));
    uint16_t flags = (depth == 1u) ? HWM_TN4_FLAG_FROZEN : HWM_TN4_FLAG_RESIDUAL;

    hwm_store_le32(out_buf + 0, HWM_MAGIC_TN4);
    hwm_store_le16(out_buf + 4, depth);
    hwm_store_le16(out_buf + 6, flags);
    hwm_store_le32(out_buf + 8, elem_count);
    hwm_store_le32(out_buf + 12, shard_id);
    hwm_store_le64(out_buf + 16, epoch);
    hwm_store_le32(out_buf + 24, coarse_shift);
    hwm_store_le32(out_buf + 28, payload_bytes);

    uint8_t *dst = out_buf + sizeof(hwm_tn4_hdr_t);
    uint32_t low_mask = (1u << coarse_shift) - 1u;

    for (uint32_t i = 0u; i < elem_count; i++) {
        uint32_t u = (uint32_t)master[i];
        if (depth == 1u) {
            uint32_t hi = u >> coarse_shift;
            if (bpe == 2u) {
                hwm_store_le16(dst, (uint16_t)hi);
            } else if (bpe == 3u) {
                dst[0] = (uint8_t)(hi & 0xffu);
                dst[1] = (uint8_t)((hi >> 8) & 0xffu);
                dst[2] = (uint8_t)((hi >> 16) & 0xffu);
            } else {
                hwm_store_le32(dst, hi);
            }
        } else {
            uint32_t lo = u & low_mask;
            if (bpe == 1u) {
                dst[0] = (uint8_t)(lo & 0xffu);
            } else {
                hwm_store_le16(dst, (uint16_t)lo);
            }
        }
        dst += bpe;
    }

    *out_len = total;
    return true;
}

HWM_EXPORT bool hwm_tn4_unpack(const uint8_t *pkt, size_t pkt_len,
                               int32_t *state_inout, uint32_t elem_count,
                               hwm_tn4_hdr_t *hdr_out) {
    if (!pkt || !state_inout || pkt_len < sizeof(hwm_tn4_hdr_t)) return false;
    uint32_t magic = hwm_load_le32(pkt + 0);
    if (magic != HWM_MAGIC_TN4) return false;
    uint16_t depth = hwm_load_le16(pkt + 4);
    uint16_t flags = hwm_load_le16(pkt + 6);
    uint32_t pkt_elems = hwm_load_le32(pkt + 8);
    uint32_t shard_id = hwm_load_le32(pkt + 12);
    uint64_t epoch = hwm_load_le64(pkt + 16);
    uint32_t coarse_shift = hwm_load_le32(pkt + 24);
    uint32_t payload_bytes = hwm_load_le32(pkt + 28);

    if (coarse_shift < 1u || coarse_shift > 16u) return false;
    if (depth != 1u && depth != 2u) return false;
    if (pkt_elems != elem_count) return false;
    size_t expected = hwm_tn4_packet_size(depth, elem_count, coarse_shift);
    if (expected != pkt_len || payload_bytes != (uint32_t)(expected - sizeof(hwm_tn4_hdr_t))) return false;

    size_t bpe = hwm_tn4_elem_bytes(depth, coarse_shift);
    const uint8_t *src = pkt + sizeof(hwm_tn4_hdr_t);
    uint32_t low_mask = (1u << coarse_shift) - 1u;

    for (uint32_t i = 0u; i < elem_count; i++) {
        if (depth == 1u) {
            uint32_t hi = 0u;
            if (bpe == 2u) {
                hi = (uint32_t)hwm_load_le16(src);
            } else if (bpe == 3u) {
                hi = (uint32_t)src[0] | ((uint32_t)src[1] << 8) | ((uint32_t)src[2] << 16);
            } else {
                hi = hwm_load_le32(src);
            }
            state_inout[i] = (int32_t)(hi << coarse_shift);
        } else {
            uint32_t lo = (bpe == 1u) ? (uint32_t)src[0] : (uint32_t)hwm_load_le16(src);
            uint32_t cur = (uint32_t)state_inout[i];
            state_inout[i] = (int32_t)((cur & ~low_mask) | (lo & low_mask));
        }
        src += bpe;
    }

    if (hdr_out) {
        hdr_out->magic = magic;
        hdr_out->depth = depth;
        hdr_out->flags = flags;
        hdr_out->elem_count = pkt_elems;
        hdr_out->shard_id = shard_id;
        hdr_out->epoch = epoch;
        hdr_out->coarse_shift = coarse_shift;
        hdr_out->payload_bytes = payload_bytes;
    }
    return true;
}

HWM_EXPORT hwm_bus_decision_t hwm_decide_bus(const hwm_bus_spec_t *spec) {
    hwm_bus_decision_t dec;
    hwm_zero(&dec, sizeof(dec));
    dec.mode = (uint32_t)HWM_BUS_STAY_LOCAL;
    dec.pcie_inner_transfers = 0ULL;
    dec.pcie_logits_bytes = 0ULL;
    dec.intermediate_egress_bytes = 0ULL;
    dec.estimated_bus_reduction_x = 1.0;

    if (!spec) return dec;
    uint64_t l1d = spec->cpu_l1d_bytes > 0ULL ? spec->cpu_l1d_bytes : 32768ULL;

    if (spec->is_inner_loop != 0u || spec->working_set_bytes <= l1d) {
        dec.mode = (uint32_t)HWM_BUS_STAY_LOCAL;
        dec.estimated_bus_reduction_x = 1.0;
        return dec;
    }
    if (spec->scalar_reduction_only != 0u) {
        dec.mode = (uint32_t)HWM_BUS_SCALAR_DAAT20;
        double red = (double)spec->working_set_bytes / 20.0;
        dec.estimated_bus_reduction_x = red > 1.0 ? red : 1.0;
        return dec;
    }
    if (spec->batch_size > 0u && spec->batch_size <= 4u && spec->cold_weight_bytes > 0ULL) {
        dec.mode = (uint32_t)HWM_BUS_STAY_LOCAL_CPU;
        dec.estimated_bus_reduction_x = 1.0;
        return dec;
    }
    if (spec->sparse_dirty_fraction > 0.0 && spec->sparse_dirty_fraction <= 0.15) {
        dec.mode = (uint32_t)HWM_BUS_TUNNEL_TN2;
        double red = 1.0 / (spec->sparse_dirty_fraction * 1.5);
        dec.estimated_bus_reduction_x = red > 1.0 ? red : 1.0;
        return dec;
    }
    if (spec->hierarchical_residual != 0u) {
        dec.mode = (uint32_t)HWM_BUS_TUNNEL_TN4;
        dec.estimated_bus_reduction_x = 2.0;
        return dec;
    }
    if (spec->gpu_vram_hot_bytes > 0ULL && spec->working_set_bytes <= spec->gpu_vram_hot_bytes) {
        dec.mode = (uint32_t)HWM_BUS_STAY_LOCAL;
        dec.estimated_bus_reduction_x = 1.0;
        return dec;
    }
    dec.mode = (uint32_t)HWM_BUS_TUNNEL_TN2;
    dec.estimated_bus_reduction_x = 2.0;
    return dec;
}

/* ============================================================================
 * 7. reed-solomon [16,12,5] systematic cauchy erasure coding over gf(256)
 * ============================================================================ */

static uint8_t g_gf_exp[512];
static uint8_t g_gf_log[256];
static uint8_t g_rs_cauchy[HWM_RS_PARITY_SHARDS][HWM_RS_DATA_SHARDS];
static uint32_t g_gf_ready = 0u;

static inline uint8_t hwm_gf_mul(uint8_t a, uint8_t b) {
    if (a == 0u || b == 0u) return 0u;
    return g_gf_exp[(uint32_t)g_gf_log[a] + (uint32_t)g_gf_log[b]];
}

static inline uint8_t hwm_gf_inv(uint8_t a) {
    if (a == 0u) return 0u;
    return g_gf_exp[255u - (uint32_t)g_gf_log[a]];
}

static void hwm_gf_init(void) {
    if (g_gf_ready != 0u) return;
    uint32_t x = 1u;
    for (uint32_t i = 0u; i < 255u; i++) {
        g_gf_exp[i] = (uint8_t)x;
        g_gf_log[x] = (uint8_t)i;
        x <<= 1;
        if (x & 0x100u) x ^= 0x11du;
    }
    g_gf_log[0] = 0u;
    for (uint32_t i = 255u; i < 512u; i++) {
        g_gf_exp[i] = g_gf_exp[i - 255u];
    }
    /* cauchy mds matrix: x_i = i (0..3), y_j = 4 + j (4..15), C[i][j] = inv(x_i ^ y_j) */
    for (uint32_t i = 0u; i < HWM_RS_PARITY_SHARDS; i++) {
        for (uint32_t j = 0u; j < HWM_RS_DATA_SHARDS; j++) {
            uint8_t denom = (uint8_t)(i ^ (4u + j));
            g_rs_cauchy[i][j] = hwm_gf_inv(denom);
        }
    }
    g_gf_ready = 1u;
}

static void hwm_rs_gen_row(uint32_t row_idx, uint8_t out12[HWM_RS_DATA_SHARDS]) {
    if (row_idx < HWM_RS_DATA_SHARDS) {
        for (uint32_t j = 0u; j < HWM_RS_DATA_SHARDS; j++) {
            out12[j] = (j == row_idx) ? 1u : 0u;
        }
    } else {
        uint32_t p = row_idx - HWM_RS_DATA_SHARDS;
        for (uint32_t j = 0u; j < HWM_RS_DATA_SHARDS; j++) {
            out12[j] = g_rs_cauchy[p][j];
        }
    }
}

HWM_EXPORT bool hwm_rs_encode16(uint8_t *shards[HWM_RS_TOTAL_SHARDS], size_t shard_len) {
    if (!shards) return false;
    for (uint32_t s = 0u; s < HWM_RS_TOTAL_SHARDS; s++) {
        if (!shards[s]) return false;
    }
    hwm_gf_init();
    for (uint32_t p = 0u; p < HWM_RS_PARITY_SHARDS; p++) {
        uint8_t *dst = shards[HWM_RS_DATA_SHARDS + p];
        for (size_t b = 0u; b < shard_len; b++) {
            uint8_t acc = 0u;
            for (uint32_t j = 0u; j < HWM_RS_DATA_SHARDS; j++) {
                acc ^= hwm_gf_mul(g_rs_cauchy[p][j], shards[j][b]);
            }
            dst[b] = acc;
        }
    }
    return true;
}

HWM_EXPORT bool hwm_rs_heal16(uint8_t *shards[HWM_RS_TOTAL_SHARDS], uint16_t present_mask, size_t shard_len) {
    if (!shards) return false;
    for (uint32_t s = 0u; s < HWM_RS_TOTAL_SHARDS; s++) {
        if (!shards[s]) return false;
    }
    hwm_gf_init();

    uint32_t surv[HWM_RS_DATA_SHARDS];
    uint32_t surv_count = 0u;
    for (uint32_t s = 0u; s < HWM_RS_TOTAL_SHARDS; s++) {
        if ((present_mask >> s) & 1u) {
            if (surv_count < HWM_RS_DATA_SHARDS) {
                surv[surv_count] = s;
            }
            surv_count++;
        }
    }
    if (surv_count < HWM_RS_DATA_SHARDS) return false;
    if (present_mask == 0xffffu) return true;

    /* build 12 x 24 augmented matrix [A | I] over gf(256) and invert via gauss-jordan */
    uint8_t aug[HWM_RS_DATA_SHARDS][HWM_RS_DATA_SHARDS * 2u];
    for (uint32_t r = 0u; r < HWM_RS_DATA_SHARDS; r++) {
        hwm_rs_gen_row(surv[r], aug[r]);
        for (uint32_t c = 0u; c < HWM_RS_DATA_SHARDS; c++) {
            aug[r][HWM_RS_DATA_SHARDS + c] = (r == c) ? 1u : 0u;
        }
    }

    for (uint32_t col = 0u; col < HWM_RS_DATA_SHARDS; col++) {
        uint32_t piv = col;
        while (piv < HWM_RS_DATA_SHARDS && aug[piv][col] == 0u) piv++;
        if (piv == HWM_RS_DATA_SHARDS) return false;
        if (piv != col) {
            for (uint32_t k = 0u; k < HWM_RS_DATA_SHARDS * 2u; k++) {
                uint8_t tmp = aug[col][k];
                aug[col][k] = aug[piv][k];
                aug[piv][k] = tmp;
            }
        }
        uint8_t inv_p = hwm_gf_inv(aug[col][col]);
        for (uint32_t k = 0u; k < HWM_RS_DATA_SHARDS * 2u; k++) {
            aug[col][k] = hwm_gf_mul(aug[col][k], inv_p);
        }
        for (uint32_t r = 0u; r < HWM_RS_DATA_SHARDS; r++) {
            if (r == col) continue;
            uint8_t factor = aug[r][col];
            if (factor == 0u) continue;
            for (uint32_t k = 0u; k < HWM_RS_DATA_SHARDS * 2u; k++) {
                aug[r][k] ^= hwm_gf_mul(factor, aug[col][k]);
            }
        }
    }

    /* recover missing data shards byte-by-byte without mutating surviving input shards */
    for (size_t b = 0u; b < shard_len; b++) {
        uint8_t in_vec[HWM_RS_DATA_SHARDS];
        for (uint32_t r = 0u; r < HWM_RS_DATA_SHARDS; r++) {
            in_vec[r] = shards[surv[r]][b];
        }
        for (uint32_t d = 0u; d < HWM_RS_DATA_SHARDS; d++) {
            if (((present_mask >> d) & 1u) == 0u) {
                uint8_t acc = 0u;
                for (uint32_t r = 0u; r < HWM_RS_DATA_SHARDS; r++) {
                    acc ^= hwm_gf_mul(aug[d][HWM_RS_DATA_SHARDS + r], in_vec[r]);
                }
                shards[d][b] = acc;
            }
        }
        /* recompute any missing parity shards from healed data shards */
        for (uint32_t p = 0u; p < HWM_RS_PARITY_SHARDS; p++) {
            uint32_t idx = HWM_RS_DATA_SHARDS + p;
            if (((present_mask >> idx) & 1u) == 0u) {
                uint8_t acc = 0u;
                for (uint32_t j = 0u; j < HWM_RS_DATA_SHARDS; j++) {
                    acc ^= hwm_gf_mul(g_rs_cauchy[p][j], shards[j][b]);
                }
                shards[idx][b] = acc;
            }
        }
    }
    return true;
}

/* ============================================================================
 * 8. 128 b fabric framing (16 b prefix + 20 b daat20 + 4 b kind + 88 b sl2)
 * ============================================================================ */

static void hwm_fabric_pack_hdr(const hwm_fabric_pkt_t *h, uint8_t out128[128]) {
    hwm_store_le32(out128 + 0, h->magic);
    hwm_store_le32(out128 + 4, h->flags);
    hwm_store_le32(out128 + 8, h->body_len);
    hwm_store_le32(out128 + 12, h->seq_no);

    hwm_store_le16(out128 + 16, h->daat.magic);
    out128[18] = h->daat.tag;
    out128[19] = h->daat.arity;
    hwm_store_le32(out128 + 20, h->daat.ref_id);
    hwm_store_le32(out128 + 24, h->daat.epoch);
    hwm_store_le32(out128 + 28, h->daat.payload32);
    hwm_store_le32(out128 + 32, h->daat.mac32);

    hwm_store_le32(out128 + 36, h->body_kind);

    hwm_sl2_pack_prefix72(&h->sl2, out128 + 40);
    hwm_copy(out128 + 112, h->sl2.siphash128, 16u);
}

static void hwm_fabric_unpack_hdr(const uint8_t in128[128], hwm_fabric_pkt_t *h) {
    h->magic = hwm_load_le32(in128 + 0);
    h->flags = hwm_load_le32(in128 + 4);
    h->body_len = hwm_load_le32(in128 + 8);
    h->seq_no = hwm_load_le32(in128 + 12);

    h->daat.magic = hwm_load_le16(in128 + 16);
    h->daat.tag = in128[18];
    h->daat.arity = in128[19];
    h->daat.ref_id = hwm_load_le32(in128 + 20);
    h->daat.epoch = hwm_load_le32(in128 + 24);
    h->daat.payload32 = hwm_load_le32(in128 + 28);
    h->daat.mac32 = hwm_load_le32(in128 + 32);

    h->body_kind = hwm_load_le32(in128 + 36);

    h->sl2.magic = hwm_load_le32(in128 + 40);
    h->sl2.signed_epoch = (int32_t)hwm_load_le32(in128 + 44);
    h->sl2.q = hwm_load_le16(in128 + 48);
    h->sl2.p = hwm_load_le16(in128 + 50);
    h->sl2.a = hwm_load_le16(in128 + 52);
    h->sl2.b = hwm_load_le16(in128 + 54);
    h->sl2.c = hwm_load_le16(in128 + 56);
    h->sl2.d = hwm_load_le16(in128 + 58);
    h->sl2.mac32 = hwm_load_le32(in128 + 60);
    h->sl2.policy_u64 = hwm_load_le64(in128 + 64);
    h->sl2.wave_id = hwm_load_le64(in128 + 72);
    hwm_copy(h->sl2.state_root, in128 + 80, 32u);
    hwm_copy(h->sl2.siphash128, in128 + 112, 16u);
}

static void hwm_fabric_body_digest(uint32_t flags, uint32_t body_kind, uint32_t seq_no,
                                   const uint8_t *body, uint32_t body_len, uint8_t out32[32]) {
    hwm_sha256_ctx_t ctx;
    uint8_t meta[16];
    hwm_store_le32(meta + 0, flags);
    hwm_store_le32(meta + 4, body_kind);
    hwm_store_le32(meta + 8, seq_no);
    hwm_store_le32(meta + 12, body_len);
    hwm_sha256_init(&ctx);
    hwm_sha256_update(&ctx, meta, 16u);
    if (body && body_len > 0u) {
        hwm_sha256_update(&ctx, body, body_len);
    }
    hwm_sha256_final(&ctx, out32);
}

HWM_EXPORT bool hwm_fabric_encode(const hwm_sl2_t *sl2_template,
                                  uint32_t seq_no, uint32_t flags, uint32_t body_kind,
                                  const uint8_t *body, uint32_t body_len,
                                  const uint8_t sip_key[16], uint64_t k0, uint64_t k1,
                                  uint8_t *out_buf, size_t out_cap, size_t *out_len) {
    if (!sl2_template || !sip_key || !out_buf || !out_len) return false;
    if (body_len > 0u && !body) return false;
    if (out_cap < sizeof(hwm_fabric_pkt_t) + (size_t)body_len) return false;

    hwm_fabric_pkt_t pkt;
    hwm_zero(&pkt, sizeof(pkt));
    pkt.magic = HWM_MAGIC_FABRIC;
    pkt.flags = flags;
    pkt.body_len = body_len;
    pkt.seq_no = seq_no;
    pkt.body_kind = body_kind;
    hwm_copy(&pkt.sl2, sl2_template, sizeof(hwm_sl2_t));

    hwm_fabric_body_digest(flags, body_kind, seq_no, body, body_len, pkt.sl2.state_root);
    if (!hwm_sl2_seal(&pkt.sl2, sip_key, k0, k1)) return false;

    pkt.daat.magic = HWM_MAGIC_DAAT;
    pkt.daat.tag = (uint8_t)(body_kind & 0xffu);
    pkt.daat.arity = 4u;
    pkt.daat.ref_id = seq_no;
    pkt.daat.epoch = (uint32_t)pkt.sl2.signed_epoch;
    pkt.daat.payload32 = body_len ^ hwm_load_le32(pkt.sl2.state_root);
    hwm_daat20_seal(&pkt.daat, k0, k1);

    hwm_fabric_pack_hdr(&pkt, out_buf);
    if (body_len > 0u) {
        hwm_copy(out_buf + sizeof(hwm_fabric_pkt_t), body, body_len);
    }
    *out_len = sizeof(hwm_fabric_pkt_t) + (size_t)body_len;
    return true;
}

HWM_EXPORT bool hwm_fabric_decode(const uint8_t *pkt, size_t pkt_len,
                                  const uint8_t sip_key[16], uint64_t k0, uint64_t k1,
                                  hwm_fabric_pkt_t *hdr_out,
                                  const uint8_t **body_out, uint32_t *body_len_out) {
    if (!pkt || !sip_key || pkt_len < sizeof(hwm_fabric_pkt_t)) return false;
    hwm_fabric_pkt_t h;
    hwm_fabric_unpack_hdr(pkt, &h);
    if (h.magic != HWM_MAGIC_FABRIC) return false;
    if (sizeof(hwm_fabric_pkt_t) + (size_t)h.body_len != pkt_len) return false;
    if (!hwm_daat20_verify(&h.daat, k0, k1)) return false;
    if (!hwm_sl2_verify(&h.sl2, sip_key, k0, k1)) return false;

    const uint8_t *body = pkt + sizeof(hwm_fabric_pkt_t);
    uint8_t digest[32];
    hwm_fabric_body_digest(h.flags, h.body_kind, h.seq_no, body, h.body_len, digest);
    if (!hwm_ct_eq(digest, h.sl2.state_root, 32u)) return false;
    if (h.daat.ref_id != h.seq_no) return false;
    if (h.daat.epoch != (uint32_t)h.sl2.signed_epoch) return false;
    if (h.daat.tag != (uint8_t)(h.body_kind & 0xffu)) return false;
    if (h.daat.payload32 != (h.body_len ^ hwm_load_le32(digest))) return false;

    if (hdr_out) hwm_copy(hdr_out, &h, sizeof(hwm_fabric_pkt_t));
    if (body_out) *body_out = body;
    if (body_len_out) *body_len_out = h.body_len;
    return true;
}

/* ============================================================================
 * 9. constant resident arena, deterministic selftest, and benchmark
 * ============================================================================ */

#define HWM_ARENA_PARTICLES   128u
#define HWM_ARENA_TN4_ELEMS   128u
#define HWM_ARENA_RS_LEN      64u
#define HWM_ARENA_PKT_CAP     4096u

typedef struct {
    hwm_blackboard256_t bb;
    hwm_ssz2_t          ssz2;
    hwm_particle16_t    tn2_base[HWM_ARENA_PARTICLES];
    hwm_particle16_t    tn2_cur[HWM_ARENA_PARTICLES];
    hwm_particle16_t    tn2_work[HWM_ARENA_PARTICLES];
    int32_t             tn4_master[HWM_ARENA_TN4_ELEMS];
    int32_t             tn4_work[HWM_ARENA_TN4_ELEMS];
    uint8_t             rs_shards[HWM_RS_TOTAL_SHARDS][HWM_ARENA_RS_LEN];
    uint8_t             rs_ref[HWM_RS_TOTAL_SHARDS][HWM_ARENA_RS_LEN];
    uint8_t             pkt_buf[HWM_ARENA_PKT_CAP];
    uint8_t             fabric_buf[HWM_ARENA_PKT_CAP];
} hwm_static_arena_t;

static hwm_static_arena_t    g_arena;
static hwm_selftest_report_t g_selftest_report;
static uint16_t              g_merkle_order[HWM_MERKLE_MAX_CHILDREN];
static uint8_t               g_wasm_scratch[4096];

/* ============================================================================
 * 8b. canonical domain-merkle subtree root & exact-byte ack telemetry
 * ============================================================================ */

static int hwm_text_valid(const char *s, size_t len, size_t max_len) {
    if (!s || len == 0u || len > max_len) return 0;
    int has_non_ws = 0;
    for (size_t i = 0u; i < len; i++) {
        uint8_t c = (uint8_t)s[i];
        if (c != ' ' && c != '\t' && c != '\n' && c != '\r' && c != '\v' && c != '\f') {
            has_non_ws = 1;
            break;
        }
    }
    return has_non_ws;
}

static int hwm_bytes_lex_cmp(const uint8_t *a, size_t la, const uint8_t *b, size_t lb) {
    size_t m = la < lb ? la : lb;
    for (size_t i = 0u; i < m; i++) {
        if (a[i] != b[i]) return (int)a[i] - (int)b[i];
    }
    if (la < lb) return -1;
    if (la > lb) return 1;
    return 0;
}

static int hwm_merkle_child_cmp(const hwm_merkle_child_t *a, const hwm_merkle_child_t *b) {
    int ns = hwm_bytes_lex_cmp((const uint8_t *)a->namespace_utf8, a->namespace_len,
                               (const uint8_t *)b->namespace_utf8, b->namespace_len);
    if (ns != 0) return ns;
    /* "LEAF" < "SUBTREE" matches kind 0 < kind 1 */
    if (a->kind != b->kind) return (a->kind < b->kind) ? -1 : 1;
    return hwm_bytes_lex_cmp(a->root_sha256, 32u, b->root_sha256, 32u);
}

static void hwm_merkle_heapsort(const hwm_merkle_child_t *children, uint16_t *order, uint32_t n) {
    if (n <= 1u) return;
    for (uint32_t start = n / 2u; start > 0u; start--) {
        uint32_t root = start - 1u;
        while (root * 2u + 1u < n) {
            uint32_t ch = root * 2u + 1u;
            uint32_t sw = root;
            if (hwm_merkle_child_cmp(&children[order[sw]], &children[order[ch]]) < 0) sw = ch;
            if (ch + 1u < n &&
                hwm_merkle_child_cmp(&children[order[sw]], &children[order[ch + 1u]]) < 0) {
                sw = ch + 1u;
            }
            if (sw == root) break;
            uint16_t tmp = order[root];
            order[root] = order[sw];
            order[sw] = tmp;
            root = sw;
        }
    }
    for (uint32_t end = n - 1u; end > 0u; end--) {
        uint16_t tmp = order[end];
        order[end] = order[0];
        order[0] = tmp;
        uint32_t root = 0u;
        while (root * 2u + 1u < end) {
            uint32_t ch = root * 2u + 1u;
            uint32_t sw = root;
            if (hwm_merkle_child_cmp(&children[order[sw]], &children[order[ch]]) < 0) sw = ch;
            if (ch + 1u < end &&
                hwm_merkle_child_cmp(&children[order[sw]], &children[order[ch + 1u]]) < 0) {
                sw = ch + 1u;
            }
            if (sw == root) break;
            uint16_t t2 = order[root];
            order[root] = order[sw];
            order[sw] = t2;
            root = sw;
        }
    }
}

static void hwm_sha256_update_json_str(hwm_sha256_ctx_t *ctx, const char *s, size_t len) {
    static const char HEX[17] = "0123456789abcdef";
    for (size_t i = 0u; i < len; i++) {
        uint8_t c = (uint8_t)s[i];
        if (c == '"' || c == '\\') {
            uint8_t esc[2] = { '\\', c };
            hwm_sha256_update(ctx, esc, 2u);
        } else if (c == '\b') {
            const uint8_t esc[2] = { '\\', 'b' };
            hwm_sha256_update(ctx, esc, 2u);
        } else if (c == '\f') {
            const uint8_t esc[2] = { '\\', 'f' };
            hwm_sha256_update(ctx, esc, 2u);
        } else if (c == '\n') {
            const uint8_t esc[2] = { '\\', 'n' };
            hwm_sha256_update(ctx, esc, 2u);
        } else if (c == '\r') {
            const uint8_t esc[2] = { '\\', 'r' };
            hwm_sha256_update(ctx, esc, 2u);
        } else if (c == '\t') {
            const uint8_t esc[2] = { '\\', 't' };
            hwm_sha256_update(ctx, esc, 2u);
        } else if (c < 0x20u) {
            uint8_t esc[6] = { '\\', 'u', '0', '0', (uint8_t)HEX[(c >> 4) & 0xfu], (uint8_t)HEX[c & 0xfu] };
            hwm_sha256_update(ctx, esc, 6u);
        } else {
            hwm_sha256_update(ctx, &c, 1u);
        }
    }
}

static void hwm_digest32_hex(const uint8_t in32[32], uint8_t hex64[64]) {
    static const char HEX[17] = "0123456789abcdef";
    for (uint32_t i = 0u; i < 32u; i++) {
        hex64[i * 2u]      = (uint8_t)HEX[(in32[i] >> 4) & 0xfu];
        hex64[i * 2u + 1u] = (uint8_t)HEX[in32[i] & 0xfu];
    }
}

HWM_EXPORT uint32_t hwm_merkle_child_sizeof(void) {
    return (uint32_t)sizeof(hwm_merkle_child_t);
}

HWM_EXPORT uint8_t *hwm_wasm_scratch_ptr(void) {
    return g_wasm_scratch;
}

HWM_EXPORT int32_t hwm_domain_merkle_root(const char *domain_utf8, size_t domain_len,
                                          const char *scope_utf8, size_t scope_len,
                                          const hwm_merkle_child_t *children, uint32_t child_count,
                                          uint8_t out_root32[32]) {
    if (!out_root32 || !domain_utf8 || !scope_utf8) return HWM_MERKLE_ERR_ARGS;
    if (!hwm_text_valid(domain_utf8, domain_len, HWM_MERKLE_MAX_DOMAIN_LEN)) {
        return HWM_MERKLE_ERR_DOMAIN;
    }
    if (!hwm_text_valid(scope_utf8, scope_len, HWM_MERKLE_MAX_SCOPE_LEN)) {
        return HWM_MERKLE_ERR_SCOPE;
    }
    if (!children || child_count == 0u || child_count > HWM_MERKLE_MAX_CHILDREN) {
        return HWM_MERKLE_ERR_CHILDREN;
    }

    for (uint32_t i = 0u; i < child_count; i++) {
        if (!hwm_text_valid(children[i].namespace_utf8, children[i].namespace_len, HWM_MERKLE_MAX_NS_LEN)) {
            return HWM_MERKLE_ERR_NS;
        }
        if (children[i].kind != HWM_MERKLE_KIND_LEAF && children[i].kind != HWM_MERKLE_KIND_SUBTREE) {
            return HWM_MERKLE_ERR_KIND;
        }
        g_merkle_order[i] = (uint16_t)i;
    }

    hwm_merkle_heapsort(children, g_merkle_order, child_count);
    for (uint32_t i = 1u; i < child_count; i++) {
        const hwm_merkle_child_t *prev = &children[g_merkle_order[i - 1u]];
        const hwm_merkle_child_t *curr = &children[g_merkle_order[i]];
        if (prev->namespace_len == curr->namespace_len &&
            hwm_bytes_lex_cmp((const uint8_t *)prev->namespace_utf8, prev->namespace_len,
                              (const uint8_t *)curr->namespace_utf8, curr->namespace_len) == 0) {
            return HWM_MERKLE_ERR_DUPLICATE_NS;
        }
    }

#define HWM_SHA256_LIT(ctx, lit) hwm_sha256_update((ctx), (const uint8_t *)(lit), sizeof(lit) - 1u)
    hwm_sha256_ctx_t ctx;
    hwm_sha256_init(&ctx);
    HWM_SHA256_LIT(&ctx, "{\"children\":[");
    for (uint32_t i = 0u; i < child_count; i++) {
        if (i > 0u) HWM_SHA256_LIT(&ctx, ",");
        const hwm_merkle_child_t *c = &children[g_merkle_order[i]];
        uint8_t hex64[64];
        hwm_digest32_hex(c->root_sha256, hex64);
        HWM_SHA256_LIT(&ctx, "{\"kind\":\"");
        if (c->kind == HWM_MERKLE_KIND_SUBTREE) {
            HWM_SHA256_LIT(&ctx, "SUBTREE");
        } else {
            HWM_SHA256_LIT(&ctx, "LEAF");
        }
        HWM_SHA256_LIT(&ctx, "\",\"namespace\":\"");
        hwm_sha256_update_json_str(&ctx, c->namespace_utf8, c->namespace_len);
        HWM_SHA256_LIT(&ctx, "\",\"root_sha256\":\"");
        hwm_sha256_update(&ctx, hex64, 64u);
        HWM_SHA256_LIT(&ctx, "\",\"schema\":\"gg.domain-merkle-child.v1\"}");
    }
    HWM_SHA256_LIT(&ctx, "],\"domain\":\"");
    hwm_sha256_update_json_str(&ctx, domain_utf8, domain_len);
    HWM_SHA256_LIT(&ctx, "\",\"schema\":\"gg.domain-merkle-root.v1\",\"scope\":\"");
    hwm_sha256_update_json_str(&ctx, scope_utf8, scope_len);
    HWM_SHA256_LIT(&ctx, "\"}");
#undef HWM_SHA256_LIT

    hwm_sha256_final(&ctx, out_root32);
    return HWM_MERKLE_OK;
}

HWM_EXPORT int32_t hwm_ack_verify_exact(const uint8_t *expected, size_t expected_len,
                                        const uint8_t *received, size_t received_len,
                                        hwm_ack_telemetry_t *telemetry_out) {
    hwm_ack_telemetry_t tel;
    hwm_zero(&tel, sizeof(tel));

    if (!expected || expected_len == 0u || (received_len > 0u && !received)) {
        tel.status = HWM_ACK_ERR_ARGS;
        tel.expected_bytes = (uint32_t)expected_len;
        tel.received_bytes = (uint32_t)received_len;
        if (telemetry_out) hwm_copy(telemetry_out, &tel, sizeof(tel));
        return HWM_ACK_ERR_ARGS;
    }

    tel.expected_bytes = (uint32_t)expected_len;
    tel.received_bytes = (uint32_t)received_len;
    hwm_sha256(expected, expected_len, tel.expected_sha256);
    if (received_len > 0u) {
        hwm_sha256(received, received_len, tel.received_sha256);
    } else {
        hwm_sha256((const uint8_t *)"", 0u, tel.received_sha256);
    }

    if (received_len == 0u) {
        tel.status = HWM_ACK_ERR_EMPTY_EOF;
        tel.matched_prefix_bytes = 0u;
        tel.first_mismatch_offset = 0u;
        tel.mismatch_byte_count = (uint32_t)expected_len;
        tel.expected_byte = expected[0];
        tel.received_byte = 0u;
        tel.xor_diff_mask = expected[0];
        tel.partial_corrupt = 0u;
        if (telemetry_out) hwm_copy(telemetry_out, &tel, sizeof(tel));
        return HWM_ACK_ERR_EMPTY_EOF;
    }

    size_t min_len = expected_len < received_len ? expected_len : received_len;
    size_t diff_count = 0u;
    size_t first_off = min_len;
    int found_diff = 0;

    /* scan full overlap without early return to preserve exact-byte telemetry and ct timing */
    for (size_t i = 0u; i < min_len; i++) {
        uint8_t d = (uint8_t)(expected[i] ^ received[i]);
        if (d != 0u) {
            if (!found_diff) {
                first_off = i;
                found_diff = 1;
            }
            diff_count++;
        }
    }

    size_t len_delta = (expected_len > received_len)
        ? (expected_len - received_len)
        : (received_len - expected_len);
    tel.matched_prefix_bytes = (uint32_t)first_off;
    tel.first_mismatch_offset = (uint32_t)first_off;
    tel.mismatch_byte_count = (uint32_t)(diff_count + len_delta);

    if (expected_len != received_len) {
        tel.status = HWM_ACK_ERR_LENGTH_MISMATCH;
        tel.expected_byte = (first_off < expected_len) ? expected[first_off] : 0u;
        tel.received_byte = (first_off < received_len) ? received[first_off] : 0u;
        tel.xor_diff_mask = (uint8_t)(tel.expected_byte ^ tel.received_byte);
        tel.partial_corrupt = 1u;
        if (telemetry_out) hwm_copy(telemetry_out, &tel, sizeof(tel));
        return HWM_ACK_ERR_LENGTH_MISMATCH;
    }

    if (diff_count > 0u || !hwm_ct_eq(expected, received, expected_len)) {
        tel.status = HWM_ACK_ERR_BYTE_MISMATCH;
        tel.expected_byte = expected[first_off];
        tel.received_byte = received[first_off];
        tel.xor_diff_mask = (uint8_t)(tel.expected_byte ^ tel.received_byte);
        tel.partial_corrupt = 1u;
        if (telemetry_out) hwm_copy(telemetry_out, &tel, sizeof(tel));
        return HWM_ACK_ERR_BYTE_MISMATCH;
    }

    tel.status = HWM_ACK_OK;
    tel.matched_prefix_bytes = (uint32_t)expected_len;
    tel.first_mismatch_offset = (uint32_t)expected_len;
    tel.mismatch_byte_count = 0u;
    tel.expected_byte = 0u;
    tel.received_byte = 0u;
    tel.xor_diff_mask = 0u;
    tel.partial_corrupt = 0u;
    if (telemetry_out) hwm_copy(telemetry_out, &tel, sizeof(tel));
    return HWM_ACK_OK;
}

HWM_EXPORT uint32_t hwm_resident_arena_bytes(void) {
    return (uint32_t)sizeof(g_arena);
}

static void hwm_fnv_mix_u32(uint32_t *h, uint32_t v) {
    *h ^= (v & 0xffu); *h *= 16777619u;
    *h ^= ((v >> 8) & 0xffu); *h *= 16777619u;
    *h ^= ((v >> 16) & 0xffu); *h *= 16777619u;
    *h ^= ((v >> 24) & 0xffu); *h *= 16777619u;
}

HWM_EXPORT hwm_selftest_report_t *hwm_selftest(uint32_t scale_iters) {
    hwm_selftest_report_t *rep = &g_selftest_report;
    hwm_zero(rep, sizeof(*rep));
    rep->resident_arena_bytes = hwm_resident_arena_bytes();

    const uint8_t sip_key[16] = {
        0x10u, 0x32u, 0x54u, 0x76u, 0x98u, 0xbau, 0xdcu, 0xfeu,
        0x01u, 0x23u, 0x45u, 0x67u, 0x89u, 0xabu, 0xcdu, 0xefu
    };
    const uint64_t k0 = 0x517cc1b727220a95ULL;
    const uint64_t k1 = 0x9e3779b97f4a7c15ULL;
    uint32_t fnv = 2166136261u;

    /* 0. sha-256 known-answer check ("abc") */
    {
        const uint8_t abc[3] = { 'a', 'b', 'c' };
        const uint8_t exp_abc[32] = {
            0xba, 0x78, 0x16, 0xbf, 0x8f, 0x01, 0xcf, 0xea,
            0x41, 0x41, 0x40, 0xde, 0x5d, 0xae, 0x22, 0x23,
            0xb0, 0x03, 0x61, 0xa3, 0x96, 0x17, 0x7a, 0x9c,
            0xb4, 0x10, 0xff, 0x61, 0xf2, 0x00, 0x15, 0xad
        };
        uint8_t got[32];
        hwm_sha256(abc, 3u, got);
        if (!hwm_ct_eq(got, exp_abc, 32u)) rep->fabric_errors++;
        hwm_fnv_mix_u32(&fnv, hwm_load_le32(got));
    }

    /* 1. daat20: seal, verify, and 160/160 single-bit tamper rejection */
    {
        hwm_daat20_t d;
        d.magic = HWM_MAGIC_DAAT;
        d.tag = 0x03u;
        d.arity = 4u;
        d.ref_id = 0x12345678u;
        d.epoch = 42u;
        d.payload32 = 0xdeadbeefu;
        d.mac32 = 0u;
        hwm_daat20_seal(&d, k0, k1);
        if (!hwm_daat20_verify(&d, k0, k1)) rep->fabric_errors++;
        hwm_fnv_mix_u32(&fnv, d.mac32);

        uint8_t raw[20];
        hwm_copy(raw, &d, 20u);
        for (uint32_t bit = 0u; bit < 160u; bit++) {
            rep->daat20_tamper_tested++;
            raw[bit >> 3] ^= (uint8_t)(1u << (bit & 7u));
            hwm_daat20_t mod;
            hwm_copy(&mod, raw, 20u);
            if (!hwm_daat20_verify(&mod, k0, k1)) {
                rep->daat20_tamper_rejected++;
            }
            raw[bit >> 3] ^= (uint8_t)(1u << (bit & 7u));
        }
    }

    /* 2. hwm1_sl2: det == 1 enforcement, forward advance, exact t < 0 rewind */
    {
        hwm_sl2_t bad;
        hwm_zero(&bad, sizeof(bad));
        bad.a = 2u; bad.b = 0u; bad.c = 0u; bad.d = 2u; /* det = 4 != 1 */
        if (hwm_sl2_seal(&bad, sip_key, k0, k1)) rep->sl2_rewind_errors++;

        hwm_sl2_t env;
        hwm_zero(&env, sizeof(env));
        env.signed_epoch = 0;
        env.q = 12345u;
        env.p = 54321u;
        /* product of upper shear(7) and lower shear(13): [[1,7],[13,92]], det = 92 - 91 = 1 */
        env.a = 1u; env.b = 7u; env.c = 13u; env.d = 92u;
        env.policy_u64 = 0xcafebabe01020304ULL;
        env.wave_id = 77u;
        for (uint32_t i = 0u; i < 32u; i++) env.state_root[i] = (uint8_t)(i * 7u + 3u);

        if (!hwm_sl2_seal(&env, sip_key, k0, k1)) rep->sl2_rewind_errors++;
        hwm_sl2_t orig;
        hwm_copy(&orig, &env, sizeof(env));

        uint32_t fwd_steps = 19u + (scale_iters & 31u);
        if (!hwm_sl2_step(&env, fwd_steps, sip_key, k0, k1)) rep->sl2_rewind_errors++;
        if (env.signed_epoch != (int32_t)fwd_steps) rep->sl2_rewind_errors++;
        hwm_fnv_mix_u32(&fnv, ((uint32_t)env.q << 16) | env.p);

        /* rewind past t = 0 into negative epoch t = -29 */
        if (!hwm_sl2_rewind(&env, fwd_steps + 29u, sip_key, k0, k1)) rep->sl2_rewind_errors++;
        if (env.signed_epoch != -29) rep->sl2_rewind_errors++;
        if (!hwm_sl2_verify(&env, sip_key, k0, k1)) rep->sl2_rewind_errors++;

        /* step forward 29 back to exact origin t = 0 */
        if (!hwm_sl2_step(&env, 29u, sip_key, k0, k1)) rep->sl2_rewind_errors++;
        if (!hwm_ct_eq((const uint8_t *)&env, (const uint8_t *)&orig, sizeof(env))) {
            rep->sl2_rewind_errors++;
        }

        /* negative control: flip one bit in siphash128 */
        env.siphash128[0] ^= 1u;
        if (hwm_sl2_verify(&env, sip_key, k0, k1)) rep->sl2_rewind_errors++;
    }

    /* 3. hwm1_oracle160: merkle16 + dk_chain + 64/64 tamper rejection */
    {
        uint8_t payload[256];
        for (uint32_t i = 0u; i < 256u; i++) payload[i] = (uint8_t)((i * 37u + 11u) & 0xffu);
        hwm_oracle160_t o;
        hwm_zero(&o, sizeof(o));
        o.flags = 1u;
        o.epoch = 99u;
        for (uint32_t i = 0u; i < 32u; i++) o.dk_chain[i] = (uint8_t)(0xa0u + i);
        uint8_t dk_next[32];
        hwm_dk_chain_next(o.dk_chain, dk_next);
        hwm_copy(o.dk_chain, dk_next, 32u);
        hwm_oracle160_seal(&o, payload, 256u, sip_key);
        if (!hwm_oracle160_verify(&o, payload, 256u, sip_key)) rep->fabric_errors++;
        hwm_fnv_mix_u32(&fnv, hwm_load_le32(o.payload_merkle16));

        /* 32 payload single-bit flips + 32 header single-bit flips = 64/64 tamper probes */
        for (uint32_t i = 0u; i < 32u; i++) {
            rep->oracle160_tamper_tested++;
            payload[i * 8u] ^= (uint8_t)(1u << (i & 7u));
            if (!hwm_oracle160_verify(&o, payload, 256u, sip_key)) rep->oracle160_tamper_rejected++;
            payload[i * 8u] ^= (uint8_t)(1u << (i & 7u));
        }
        uint8_t oraw[160];
        hwm_copy(oraw, &o, 160u);
        for (uint32_t i = 0u; i < 32u; i++) {
            rep->oracle160_tamper_tested++;
            uint32_t byte_pos = i * 5u;
            oraw[byte_pos] ^= (uint8_t)(1u << (i & 7u));
            hwm_oracle160_t omod;
            hwm_copy(&omod, oraw, 160u);
            if (!hwm_oracle160_verify(&omod, payload, 256u, sip_key)) rep->oracle160_tamper_rejected++;
            oraw[byte_pos] ^= (uint8_t)(1u << (i & 7u));
        }
    }

    /* 4. 16 kib rcu blackboard + 728 b ssz2 fold and tamper check */
    {
        hwm_bb_init(&g_arena.bb);
        for (uint32_t i = 0u; i < HWM_BB_SLOTS; i++) {
            hwm_particle16_t p;
            p.lane[0] = HWM_PASS_H_VACUUM | ((i * 131u) & 0x7fffffu);
            p.lane[1] = HWM_PASS_H_VACUUM | ((i * 257u + 7u) & 0x7fffffu);
            p.lane[2] = HWM_PASS_H_VACUUM | ((i * 521u + 13u) & 0x7fffffu);
            p.lane[3] = HWM_PASS_H_VACUUM | ((i * 1031u + 19u) & 0x7fffffu);
            hwm_daat20_t seam;
            uint32_t trit = (i & 3u);
            if (!hwm_bb_publish(&g_arena.bb, i, 100ULL + i, (uint64_t)i << 16,
                                0x55aaULL ^ i, trit, &p, &seam, k0, k1)) {
                rep->bb_errors++;
            }
            if (!hwm_daat20_verify(&seam, k0, k1)) rep->bb_errors++;
            if (hwm_bb_wake_trit(&g_arena.bb, i) != trit) rep->bb_errors++;
            hwm_bb_slot_t got;
            if (!hwm_bb_read(&g_arena.bb, i, &got)) rep->bb_errors++;
            if (got.epoch != 100ULL + i || got.n3a_trit != trit || got.carrier.lane[0] != p.lane[0]) {
                rep->bb_errors++;
            }
        }
        if (g_arena.bb.hdr.pcie_inner_transfers != 0ULL || g_arena.bb.hdr.internal_ipc_bytes != 0ULL) {
            rep->bb_errors++;
        }
        rep->pcie_inner_transfers = (uint32_t)g_arena.bb.hdr.pcie_inner_transfers;

        hwm_bb_fold_ssz2(&g_arena.bb, &g_arena.ssz2, sip_key);
        if (!hwm_ssz2_verify(&g_arena.ssz2, sip_key)) rep->ssz2_errors++;
        hwm_fnv_mix_u32(&fnv, hwm_load_le32(g_arena.ssz2.global_root));

        /* negative control on ssz2 */
        g_arena.ssz2.shard_roots[7][11] ^= 0x80u;
        if (hwm_ssz2_verify(&g_arena.ssz2, sip_key)) rep->ssz2_errors++;
        g_arena.ssz2.shard_roots[7][11] ^= 0x80u;
    }

    /* 5. t-n2 sparse xor delta tunnel (forward + involutory rewind) */
    {
        for (uint32_t i = 0u; i < HWM_ARENA_PARTICLES; i++) {
            uint64_t s = hwm_splitmix64(0x2000ULL + i);
            g_arena.tn2_base[i].lane[0] = HWM_PASS_H_VACUUM | (uint32_t)(s & 0x7fffffu);
            g_arena.tn2_base[i].lane[1] = HWM_PASS_H_VACUUM | (uint32_t)((s >> 23) & 0x7fffffu);
            g_arena.tn2_base[i].lane[2] = HWM_PASS_H_VACUUM | (uint32_t)((s >> 40) & 0x7fffffu);
            g_arena.tn2_base[i].lane[3] = HWM_PASS_H_VACUUM | (uint32_t)(i & 0x7fffffu);
            hwm_copy(&g_arena.tn2_cur[i], &g_arena.tn2_base[i], sizeof(hwm_particle16_t));
            hwm_copy(&g_arena.tn2_work[i], &g_arena.tn2_base[i], sizeof(hwm_particle16_t));
        }
        /* mutate 8 sparse slots (6.25% dirty) */
        for (uint32_t k = 0u; k < 8u; k++) {
            uint32_t idx = k * 15u + 3u;
            g_arena.tn2_cur[idx].lane[0] ^= 0x00123456u;
            g_arena.tn2_cur[idx].lane[2] ^= 0x00654321u;
        }
        size_t pkt_len = 0u;
        if (!hwm_tn2_pack(g_arena.tn2_base, g_arena.tn2_cur, HWM_ARENA_PARTICLES,
                          77ULL, 5u, g_arena.pkt_buf, HWM_ARENA_PKT_CAP, &pkt_len)) {
            rep->tn2_errors++;
        }
        hwm_tn2_hdr_t hdr;
        if (!hwm_tn2_unpack(g_arena.pkt_buf, pkt_len, g_arena.tn2_work, HWM_ARENA_PARTICLES, &hdr)) {
            rep->tn2_errors++;
        }
        if (hdr.delta_count != 8u ||
            !hwm_ct_eq((const uint8_t *)g_arena.tn2_work, (const uint8_t *)g_arena.tn2_cur, sizeof(g_arena.tn2_work))) {
            rep->tn2_errors++;
        }
        /* second unpack is exact involution back to base */
        if (!hwm_tn2_unpack(g_arena.pkt_buf, pkt_len, g_arena.tn2_work, HWM_ARENA_PARTICLES, &hdr)) {
            rep->tn2_errors++;
        }
        if (!hwm_ct_eq((const uint8_t *)g_arena.tn2_work, (const uint8_t *)g_arena.tn2_base, sizeof(g_arena.tn2_work))) {
            rep->tn2_errors++;
        }
        /* tamper check on t-n2 packet */
        g_arena.pkt_buf[pkt_len - 1u] ^= 1u;
        if (hwm_tn2_unpack(g_arena.pkt_buf, pkt_len, g_arena.tn2_work, HWM_ARENA_PARTICLES, &hdr)) {
            rep->tn2_errors++;
        }
        g_arena.pkt_buf[pkt_len - 1u] ^= 1u;
        hwm_fnv_mix_u32(&fnv, hdr.checksum32);
    }

    /* 6. t-n4 coarse-to-fine residual tunnel (shift=16 and shift=8) */
    {
        for (uint32_t i = 0u; i < HWM_ARENA_TN4_ELEMS; i++) {
            uint64_t r = hwm_splitmix64(0x5000ULL + i);
            g_arena.tn4_master[i] = (int32_t)(r & 0xffffffffULL);
        }
        g_arena.tn4_master[0] = (int32_t)(-2147483647 - 1);
        g_arena.tn4_master[1] = 2147483647;
        g_arena.tn4_master[2] = -1;
        g_arena.tn4_master[3] = 0;

        const uint32_t shifts[2] = { 16u, 8u };
        for (int s = 0; s < 2; s++) {
            size_t len1 = 0u, len2 = 0u;
            hwm_tn4_hdr_t h1, h2;
            hwm_zero(g_arena.tn4_work, sizeof(g_arena.tn4_work));
            if (!hwm_tn4_pack(g_arena.tn4_master, HWM_ARENA_TN4_ELEMS, 1u, shifts[s], 2u, 11ULL,
                              g_arena.pkt_buf, HWM_ARENA_PKT_CAP, &len1)) rep->tn4_errors++;
            if (!hwm_tn4_unpack(g_arena.pkt_buf, len1, g_arena.tn4_work, HWM_ARENA_TN4_ELEMS, &h1)) rep->tn4_errors++;
            if (!hwm_tn4_pack(g_arena.tn4_master, HWM_ARENA_TN4_ELEMS, 2u, shifts[s], 2u, 11ULL,
                              g_arena.pkt_buf, HWM_ARENA_PKT_CAP, &len2)) rep->tn4_errors++;
            if (!hwm_tn4_unpack(g_arena.pkt_buf, len2, g_arena.tn4_work, HWM_ARENA_TN4_ELEMS, &h2)) rep->tn4_errors++;
            if (!hwm_ct_eq((const uint8_t *)g_arena.tn4_work, (const uint8_t *)g_arena.tn4_master, sizeof(g_arena.tn4_work))) {
                rep->tn4_errors++;
            }
            hwm_fnv_mix_u32(&fnv, (uint32_t)(len1 ^ (len2 << 16)));
        }
    }

    /* 7. roofline bus selector */
    {
        hwm_bus_spec_t sp;
        hwm_zero(&sp, sizeof(sp));
        sp.cpu_l1d_bytes = 32768ULL;
        sp.working_set_bytes = 16384ULL;
        sp.is_inner_loop = 1u;
        hwm_bus_decision_t d0 = hwm_decide_bus(&sp);
        if (d0.mode != HWM_BUS_STAY_LOCAL || d0.pcie_inner_transfers != 0ULL) rep->bus_errors++;

        sp.is_inner_loop = 0u;
        sp.working_set_bytes = 4ULL * 1024ULL * 1024ULL;
        sp.scalar_reduction_only = 1u;
        hwm_bus_decision_t d1 = hwm_decide_bus(&sp);
        if (d1.mode != HWM_BUS_SCALAR_DAAT20 || d1.pcie_inner_transfers != 0ULL) rep->bus_errors++;

        sp.scalar_reduction_only = 0u;
        sp.sparse_dirty_fraction = 0.05;
        hwm_bus_decision_t d2 = hwm_decide_bus(&sp);
        if (d2.mode != HWM_BUS_TUNNEL_TN2 || d2.pcie_inner_transfers != 0ULL) rep->bus_errors++;

        sp.sparse_dirty_fraction = 0.50;
        sp.hierarchical_residual = 1u;
        hwm_bus_decision_t d3 = hwm_decide_bus(&sp);
        if (d3.mode != HWM_BUS_TUNNEL_TN4 || d3.pcie_inner_transfers != 0ULL) rep->bus_errors++;
    }

    /* 8. reed-solomon [16,12,5]: arbitrary up-to-4 erasures + 5-erasure fail-closed */
    {
        uint8_t *ptrs[HWM_RS_TOTAL_SHARDS];
        for (uint32_t s = 0u; s < HWM_RS_TOTAL_SHARDS; s++) {
            ptrs[s] = g_arena.rs_shards[s];
            for (size_t b = 0u; b < HWM_ARENA_RS_LEN; b++) {
                g_arena.rs_shards[s][b] = (s < HWM_RS_DATA_SHARDS)
                    ? (uint8_t)(hwm_splitmix64(((uint64_t)s << 16) | b) & 0xffu)
                    : 0u;
            }
        }
        if (!hwm_rs_encode16(ptrs, HWM_ARENA_RS_LEN)) rep->rs_errors++;
        hwm_copy(g_arena.rs_ref, g_arena.rs_shards, sizeof(g_arena.rs_shards));
        hwm_fnv_mix_u32(&fnv, hwm_fnv1a32(g_arena.rs_ref[15], HWM_ARENA_RS_LEN));

        const uint16_t erase_masks[6] = {
            0x000fu, /* 4 data shards [0..3] erased */
            0xf000u, /* 4 parity shards [12..15] erased */
            0xa005u, /* mixed 2 data + 2 parity erased */
            0x8421u, /* strided 4 shards erased */
            0x1111u, /* strided 4 shards erased */
            0xc300u  /* upper data + upper parity erased */
        };
        for (int m = 0; m < 6; m++) {
            uint16_t present = (uint16_t)(~erase_masks[m]);
            for (uint32_t s = 0u; s < HWM_RS_TOTAL_SHARDS; s++) {
                if ((erase_masks[m] >> s) & 1u) {
                    hwm_zero(g_arena.rs_shards[s], HWM_ARENA_RS_LEN);
                }
            }
            if (!hwm_rs_heal16(ptrs, present, HWM_ARENA_RS_LEN)) rep->rs_errors++;
            if (!hwm_ct_eq((const uint8_t *)g_arena.rs_shards, (const uint8_t *)g_arena.rs_ref, sizeof(g_arena.rs_shards))) {
                rep->rs_errors++;
            }
        }
        /* negative control: 5 erasures must fail closed */
        if (hwm_rs_heal16(ptrs, (uint16_t)(~0x001fu), HWM_ARENA_RS_LEN)) {
            rep->rs_errors++;
        }
    }

    /* 9. 128 b fabric framing combining daat20 + hwm1_sl2 + t-n2 body */
    {
        size_t tn2_len = 0u;
        if (!hwm_tn2_pack(g_arena.tn2_base, g_arena.tn2_cur, HWM_ARENA_PARTICLES,
                          77ULL, 5u, g_arena.pkt_buf, HWM_ARENA_PKT_CAP, &tn2_len)) {
            rep->fabric_errors++;
        }
        hwm_sl2_t tpl;
        hwm_zero(&tpl, sizeof(tpl));
        tpl.signed_epoch = -5;
        tpl.q = 321u; tpl.p = 654u;
        tpl.a = 1u; tpl.b = 3u; tpl.c = 0u; tpl.d = 1u; /* upper shear(3), det = 1 */
        tpl.policy_u64 = 0x1122334455667788ULL;
        tpl.wave_id = 404u;

        size_t fab_len = 0u;
        if (!hwm_fabric_encode(&tpl, 9001u, 1u, HWM_BODY_TN2,
                               g_arena.pkt_buf, (uint32_t)tn2_len,
                               sip_key, k0, k1,
                               g_arena.fabric_buf, HWM_ARENA_PKT_CAP, &fab_len)) {
            rep->fabric_errors++;
        }
        if (fab_len != 128u + tn2_len) rep->fabric_errors++;

        hwm_fabric_pkt_t dec_hdr;
        const uint8_t *dec_body = NULL;
        uint32_t dec_body_len = 0u;
        if (!hwm_fabric_decode(g_arena.fabric_buf, fab_len, sip_key, k0, k1,
                               &dec_hdr, &dec_body, &dec_body_len)) {
            rep->fabric_errors++;
        }
        if (dec_body_len != (uint32_t)tn2_len || dec_hdr.sl2.signed_epoch != -5) {
            rep->fabric_errors++;
        }
        hwm_fnv_mix_u32(&fnv, dec_hdr.daat.mac32);

        /* tamper refusal on fabric header and body */
        g_arena.fabric_buf[44] ^= 0x01u;
        if (hwm_fabric_decode(g_arena.fabric_buf, fab_len, sip_key, k0, k1, &dec_hdr, NULL, NULL)) {
            rep->fabric_errors++;
        }
        g_arena.fabric_buf[44] ^= 0x01u;
        g_arena.fabric_buf[fab_len - 1u] ^= 0x01u;
        if (hwm_fabric_decode(g_arena.fabric_buf, fab_len, sip_key, k0, k1, &dec_hdr, NULL, NULL)) {
            rep->fabric_errors++;
        }
        g_arena.fabric_buf[fab_len - 1u] ^= 0x01u;
    }

    /* 10. canonical domain-merkle subtree composition & exact-byte ack telemetry */
    {
        uint8_t leaf_a_dig[32], leaf_b_dig[32], sub_dig[32];
        const uint8_t msg_a[8] = { 'h','w','m','-','n','2','a','0' };
        const uint8_t msg_b[8] = { 'h','w','m','-','n','4','b','1' };
        hwm_sha256(msg_a, sizeof(msg_a), leaf_a_dig);
        hwm_sha256(msg_b, sizeof(msg_b), leaf_b_dig);

        hwm_merkle_child_t sub_fwd[2];
        sub_fwd[0].namespace_utf8 = "tunnel/tn2";
        sub_fwd[0].namespace_len  = 10u;
        sub_fwd[0].kind           = HWM_MERKLE_KIND_LEAF;
        hwm_copy(sub_fwd[0].root_sha256, leaf_a_dig, 32u);

        sub_fwd[1].namespace_utf8 = "tunnel/tn4";
        sub_fwd[1].namespace_len  = 10u;
        sub_fwd[1].kind           = HWM_MERKLE_KIND_LEAF;
        hwm_copy(sub_fwd[1].root_sha256, leaf_b_dig, 32u);

        hwm_merkle_child_t sub_rev[2];
        sub_rev[0] = sub_fwd[1];
        sub_rev[1] = sub_fwd[0];

        uint8_t sub_root_fwd[32], sub_root_rev[32];
        if (hwm_domain_merkle_root("highwayman", 10u, "transport/tunnels", 17u,
                                   sub_fwd, 2u, sub_root_fwd) != HWM_MERKLE_OK) {
            rep->domain_merkle_errors++;
        }
        if (hwm_domain_merkle_root("highwayman", 10u, "transport/tunnels", 17u,
                                   sub_rev, 2u, sub_root_rev) != HWM_MERKLE_OK) {
            rep->domain_merkle_errors++;
        }
        if (!hwm_ct_eq(sub_root_fwd, sub_root_rev, 32u)) rep->domain_merkle_errors++;

        /* compose nested SUBTREE + LEAF into parent domain root (permuted) */
        hwm_sha256(g_arena.ssz2.global_root, 32u, sub_dig);
        hwm_merkle_child_t top_a[2], top_b[2];
        top_a[0].namespace_utf8 = "tunnels";
        top_a[0].namespace_len  = 7u;
        top_a[0].kind           = HWM_MERKLE_KIND_SUBTREE;
        hwm_copy(top_a[0].root_sha256, sub_root_fwd, 32u);

        top_a[1].namespace_utf8 = "blackboard";
        top_a[1].namespace_len  = 10u;
        top_a[1].kind           = HWM_MERKLE_KIND_LEAF;
        hwm_copy(top_a[1].root_sha256, sub_dig, 32u);

        top_b[0] = top_a[1];
        top_b[1] = top_a[0];

        uint8_t top_root_a[32], top_root_b[32], dummy_root[32];
        if (hwm_domain_merkle_root("highwayman", 10u, "fabric/v1", 9u,
                                   top_a, 2u, top_root_a) != HWM_MERKLE_OK) {
            rep->domain_merkle_errors++;
        }
        if (hwm_domain_merkle_root("highwayman", 10u, "fabric/v1", 9u,
                                   top_b, 2u, top_root_b) != HWM_MERKLE_OK) {
            rep->domain_merkle_errors++;
        }
        if (!hwm_ct_eq(top_root_a, top_root_b, 32u)) rep->domain_merkle_errors++;

        /* negative controls: empty, >4096 arity, duplicate namespace, bad kind */
        if (hwm_domain_merkle_root("highwayman", 10u, "fabric/v1", 9u,
                                   top_a, 0u, dummy_root) != HWM_MERKLE_ERR_CHILDREN) {
            rep->domain_merkle_errors++;
        }
        if (hwm_domain_merkle_root("highwayman", 10u, "fabric/v1", 9u,
                                   top_a, HWM_MERKLE_MAX_CHILDREN + 1u, dummy_root) != HWM_MERKLE_ERR_CHILDREN) {
            rep->domain_merkle_errors++;
        }
        hwm_merkle_child_t dup[2] = { top_a[0], top_a[0] };
        if (hwm_domain_merkle_root("highwayman", 10u, "fabric/v1", 9u,
                                   dup, 2u, dummy_root) != HWM_MERKLE_ERR_DUPLICATE_NS) {
            rep->domain_merkle_errors++;
        }
        hwm_merkle_child_t bad_kind = top_a[0];
        bad_kind.kind = 9u;
        if (hwm_domain_merkle_root("highwayman", 10u, "fabric/v1", 9u,
                                   &bad_kind, 1u, dummy_root) != HWM_MERKLE_ERR_KIND) {
            rep->domain_merkle_errors++;
        }
        hwm_fnv_mix_u32(&fnv, hwm_load_le32(top_root_a));

        /* exact-byte ack-mismatch telemetry tests */
        hwm_ack_telemetry_t tel;
        if (hwm_ack_verify_exact(top_root_a, 32u, top_root_b, 32u, &tel) != HWM_ACK_OK ||
            tel.matched_prefix_bytes != 32u || tel.mismatch_byte_count != 0u ||
            tel.partial_corrupt != 0u) {
            rep->ack_verify_errors++;
        }
        /* empty eof (0 received bytes => distinct from partial corrupt) */
        if (hwm_ack_verify_exact(top_root_a, 32u, top_root_b, 0u, &tel) != HWM_ACK_ERR_EMPTY_EOF ||
            tel.received_bytes != 0u || tel.partial_corrupt != 0u || tel.mismatch_byte_count != 32u) {
            rep->ack_verify_errors++;
        }
        /* partial truncated prefix => length mismatch + partial_corrupt == 1 */
        if (hwm_ack_verify_exact(top_root_a, 32u, top_root_b, 17u, &tel) != HWM_ACK_ERR_LENGTH_MISMATCH ||
            tel.matched_prefix_bytes != 17u || tel.first_mismatch_offset != 17u ||
            tel.mismatch_byte_count != 15u || tel.partial_corrupt != 1u) {
            rep->ack_verify_errors++;
        }
        /* single-byte mutation at exact offset 19 */
        uint8_t bad_ack[32];
        hwm_copy(bad_ack, top_root_a, 32u);
        bad_ack[19] ^= 0x5au;
        if (hwm_ack_verify_exact(top_root_a, 32u, bad_ack, 32u, &tel) != HWM_ACK_ERR_BYTE_MISMATCH ||
            tel.matched_prefix_bytes != 19u || tel.first_mismatch_offset != 19u ||
            tel.mismatch_byte_count != 1u || tel.xor_diff_mask != 0x5au ||
            tel.expected_byte != top_root_a[19] || tel.received_byte != bad_ack[19] ||
            tel.partial_corrupt != 1u) {
            rep->ack_verify_errors++;
        }
        hwm_fnv_mix_u32(&fnv, ((uint32_t)tel.first_mismatch_offset << 16) |
                              ((uint32_t)tel.xor_diff_mask << 8) | tel.partial_corrupt);
    }

    rep->selftest_hash = fnv;
    rep->passed = (rep->daat20_tamper_rejected == rep->daat20_tamper_tested &&
                   rep->daat20_tamper_tested == 160u &&
                   rep->sl2_rewind_errors == 0u &&
                   rep->oracle160_tamper_rejected == rep->oracle160_tamper_tested &&
                   rep->oracle160_tamper_tested == 64u &&
                   rep->ssz2_errors == 0u &&
                   rep->bb_errors == 0u &&
                   rep->tn2_errors == 0u &&
                   rep->tn4_errors == 0u &&
                   rep->bus_errors == 0u &&
                   rep->rs_errors == 0u &&
                   rep->fabric_errors == 0u &&
                   rep->domain_merkle_errors == 0u &&
                   rep->ack_verify_errors == 0u &&
                   rep->pcie_inner_transfers == 0u) ? 1u : 0u;
    return rep;
}

HWM_EXPORT uint64_t hwm_bench_frames(uint32_t n_iters) {
    const uint8_t sip_key[16] = {
        0x10u, 0x32u, 0x54u, 0x76u, 0x98u, 0xbau, 0xdcu, 0xfeu,
        0x01u, 0x23u, 0x45u, 0x67u, 0x89u, 0xabu, 0xcdu, 0xefu
    };
    const uint64_t k0 = 0x517cc1b727220a95ULL;
    const uint64_t k1 = 0x9e3779b97f4a7c15ULL;

    hwm_bb_init(&g_arena.bb);
    hwm_sl2_t env;
    hwm_zero(&env, sizeof(env));
    env.signed_epoch = 0;
    env.q = 1001u; env.p = 2002u;
    env.a = 1u; env.b = 7u; env.c = 13u; env.d = 92u;
    env.policy_u64 = 0xfeedfaceULL;
    env.wave_id = 1u;
    hwm_sl2_seal(&env, sip_key, k0, k1);

    uint64_t sink = 0ULL;
    for (uint32_t i = 0u; i < n_iters; i++) {
        hwm_daat20_t d;
        hwm_particle16_t p;
        p.lane[0] = HWM_PASS_H_VACUUM | (i & 0x7fffffu);
        p.lane[1] = HWM_PASS_H_VACUUM | ((i * 3u) & 0x7fffffu);
        p.lane[2] = HWM_PASS_H_VACUUM | ((i * 5u) & 0x7fffffu);
        p.lane[3] = HWM_PASS_H_VACUUM | ((i * 7u) & 0x7fffffu);
        hwm_bb_publish(&g_arena.bb, i & 255u, (uint64_t)i, (uint64_t)i << 8,
                       env.policy_u64, i & 3u, &p, &d, k0, k1);
        hwm_sl2_step(&env, 1u, sip_key, k0, k1);
        hwm_sl2_rewind(&env, 1u, sip_key, k0, k1);
        sink ^= ((uint64_t)d.mac32 << 32) ^ ((uint64_t)env.q << 16) ^ (uint64_t)env.p;
    }
    return sink;
}

HWM_EXPORT uint64_t hwm_slope_window(uint64_t logical_scale, uint32_t window_ops) {
    const uint8_t sip_key[16] = {
        0x10u, 0x32u, 0x54u, 0x76u, 0x98u, 0xbau, 0xdcu, 0xfeu,
        0x01u, 0x23u, 0x45u, 0x67u, 0x89u, 0xabu, 0xcdu, 0xefu
    };
    const uint64_t k0 = 0x517cc1b727220a95ULL;
    const uint64_t k1 = 0x9e3779b97f4a7c15ULL;

    hwm_bb_init(&g_arena.bb);
    hwm_sl2_t env;
    hwm_zero(&env, sizeof(env));
    env.signed_epoch = (int32_t)(logical_scale & 0x3fffffffULL);
    env.q = (uint16_t)(logical_scale % HWM_SL2_PRIME);
    env.p = (uint16_t)((logical_scale * 7ULL + 13ULL) % HWM_SL2_PRIME);
    env.a = 1u; env.b = 7u; env.c = 13u; env.d = 92u;
    env.policy_u64 = 0xfeedface00000000ULL ^ logical_scale;
    env.wave_id = logical_scale;
    hwm_sl2_seal(&env, sip_key, k0, k1);

    uint64_t sink = 0ULL;
    for (uint32_t i = 0u; i < window_ops; i++) {
        uint32_t slot = (uint32_t)((logical_scale + (uint64_t)i) & 255ULL);
        hwm_particle16_t p;
        p.lane[0] = HWM_PASS_H_VACUUM | (uint32_t)((logical_scale + i) & 0x7fffffu);
        p.lane[1] = HWM_PASS_H_VACUUM | (uint32_t)(((logical_scale ^ i) * 3ULL) & 0x7fffffu);
        p.lane[2] = HWM_PASS_H_VACUUM | (uint32_t)(((logical_scale + i) * 5ULL) & 0x7fffffu);
        p.lane[3] = HWM_PASS_H_VACUUM | (uint32_t)(((logical_scale + i) * 7ULL) & 0x7fffffu);
        hwm_daat20_t d;
        hwm_bb_publish(&g_arena.bb, slot, logical_scale + i, (logical_scale + i) << 8,
                       env.policy_u64, 0u, &p, &d, k0, k1);
        hwm_sl2_step(&env, 1u, sip_key, k0, k1);
        hwm_sl2_rewind(&env, 1u, sip_key, k0, k1);
        sink ^= ((uint64_t)d.mac32 << 32) ^ ((uint64_t)env.q << 16) ^ (uint64_t)env.p;
    }
    return sink;
}


/* ============================================================================
 * language-free geometric round-point exchange plate (entrance / exit)
 * ============================================================================ */

static hwm_dot_t g_dot_buf[HWM_DOT_MAX_POINTS];

static bool hwm_dot_is_finder_zone(uint32_t gx, uint32_t gy) {
    if (gx < HWM_DOT_FINDER_ZONE && gy < HWM_DOT_FINDER_ZONE) return true;
    if (gx >= (HWM_DOT_GRID - HWM_DOT_FINDER_ZONE) && gy < HWM_DOT_FINDER_ZONE) return true;
    if (gx < HWM_DOT_FINDER_ZONE && gy >= (HWM_DOT_GRID - HWM_DOT_FINDER_ZONE)) return true;
    return false;
}

static bool hwm_dot_slot_to_xy(uint32_t slot, uint32_t *gx_out, uint32_t *gy_out) {
    if (slot >= HWM_DOT_DATA_SLOTS) return false;
    uint32_t idx = 0u;
    for (uint32_t gy = 0u; gy < HWM_DOT_GRID; gy++) {
        for (uint32_t gx = 0u; gx < HWM_DOT_GRID; gx++) {
            if (hwm_dot_is_finder_zone(gx, gy)) continue;
            if (idx == slot) {
                *gx_out = gx;
                *gy_out = gy;
                return true;
            }
            idx++;
        }
    }
    return false;
}

static int32_t hwm_dot_xy_to_slot(uint32_t gx, uint32_t gy) {
    if (gx >= HWM_DOT_GRID || gy >= HWM_DOT_GRID) return -1;
    if (hwm_dot_is_finder_zone(gx, gy)) return -1;
    uint32_t idx = 0u;
    for (uint32_t y = 0u; y < HWM_DOT_GRID; y++) {
        for (uint32_t x = 0u; x < HWM_DOT_GRID; x++) {
            if (hwm_dot_is_finder_zone(x, y)) continue;
            if (x == gx && y == gy) {
                return (idx < HWM_DOT_DATA_SLOTS) ? (int32_t)idx : -1;
            }
            idx++;
        }
    }
    return -1;
}

static uint32_t hwm_dot_integrity_tag32(const uint8_t hdr_and_payload[192], uint16_t payload_len) {
    uint8_t digest[32];
    uint8_t buf[196];
    /* domain separation bytes (pure binary constants, zero language) */
    buf[0] = 0x48u; buf[1] = 0x44u; buf[2] = 0x50u; buf[3] = 0x01u;
    buf[4] = hdr_and_payload[0];
    buf[5] = hdr_and_payload[1];
    buf[6] = hdr_and_payload[2];
    buf[7] = hdr_and_payload[3];
    for (uint32_t i = 0u; i < (uint32_t)payload_len; i++) {
        buf[8u + i] = hdr_and_payload[8u + i];
    }
    hwm_sha256(buf, 8u + (size_t)payload_len, digest);
    return ((uint32_t)digest[0]) |
           ((uint32_t)digest[1] << 8) |
           ((uint32_t)digest[2] << 16) |
           ((uint32_t)digest[3] << 24);
}

static int64_t hwm_round_div_i64(int64_t num, int64_t den) {
    if (den <= 0) return 0;
    if (num >= 0) return (num + (den / 2)) / den;
    return -((-num + (den / 2)) / den);
}

HWM_EXPORT int32_t hwm_dotplate_encode(uint16_t frame_kind,
                                       const uint8_t *payload, size_t payload_len,
                                       hwm_dot_t *out_dots, uint32_t out_cap,
                                       uint32_t *out_count) {
    if (!out_dots || !out_count || out_cap < HWM_DOT_MAX_POINTS) return HWM_DOT_ERR_ARGS;
    if (!payload || payload_len == 0u || payload_len > HWM_DOT_MAX_PAYLOAD) return HWM_DOT_ERR_PAYLOAD;

    uint8_t shards_mem[HWM_RS_TOTAL_SHARDS][HWM_DOT_SHARD_BYTES];
    uint8_t *shards[HWM_RS_TOTAL_SHARDS];
    hwm_zero(shards_mem, sizeof(shards_mem));
    for (uint32_t s = 0u; s < HWM_RS_TOTAL_SHARDS; s++) {
        shards[s] = shards_mem[s];
    }

    uint8_t flat[192];
    hwm_zero(flat, sizeof(flat));
    flat[0] = (uint8_t)(payload_len & 0xffu);
    flat[1] = (uint8_t)((payload_len >> 8) & 0xffu);
    flat[2] = (uint8_t)(frame_kind & 0xffu);
    flat[3] = (uint8_t)((frame_kind >> 8) & 0xffu);
    for (size_t i = 0u; i < payload_len; i++) {
        flat[8u + i] = payload[i];
    }
    uint32_t tag = hwm_dot_integrity_tag32(flat, (uint16_t)payload_len);
    flat[4] = (uint8_t)(tag & 0xffu);
    flat[5] = (uint8_t)((tag >> 8) & 0xffu);
    flat[6] = (uint8_t)((tag >> 16) & 0xffu);
    flat[7] = (uint8_t)((tag >> 24) & 0xffu);

    for (uint32_t s = 0u; s < HWM_RS_DATA_SHARDS; s++) {
        for (uint32_t b = 0u; b < HWM_DOT_SHARD_BYTES; b++) {
            shards_mem[s][b] = flat[s * HWM_DOT_SHARD_BYTES + b];
        }
    }
    if (!hwm_rs_encode16(shards, HWM_DOT_SHARD_BYTES)) return HWM_DOT_ERR_ARGS;

    /* 3 asymmetric circular finder round points (nw > ne > sw > data) */
    out_dots[0].x_q16 = (int32_t)(3u << 16);
    out_dots[0].y_q16 = (int32_t)(3u << 16);
    out_dots[0].r_q16 = HWM_DOT_R_NW_Q16;
    out_dots[0].flags = 1u;
    out_dots[0].shard_id = 0xffffu;

    out_dots[1].x_q16 = (int32_t)(44u << 16);
    out_dots[1].y_q16 = (int32_t)(3u << 16);
    out_dots[1].r_q16 = HWM_DOT_R_NE_Q16;
    out_dots[1].flags = 1u;
    out_dots[1].shard_id = 0xfffeu;

    out_dots[2].x_q16 = (int32_t)(3u << 16);
    out_dots[2].y_q16 = (int32_t)(44u << 16);
    out_dots[2].r_q16 = HWM_DOT_R_SW_Q16;
    out_dots[2].flags = 1u;
    out_dots[2].shard_id = 0xfffdu;

    /* 2,048 data round points (16 rs shards x 128 bits) */
    uint32_t pos = HWM_DOT_FINDER_COUNT;
    for (uint32_t s = 0u; s < HWM_RS_TOTAL_SHARDS; s++) {
        for (uint32_t bit = 0u; bit < HWM_DOT_SHARD_BITS; bit++) {
            uint32_t slot = s * HWM_DOT_SHARD_BITS + bit;
            uint32_t gx = 0u, gy = 0u;
            hwm_dot_slot_to_xy(slot, &gx, &gy);
            uint8_t bval = (uint8_t)((shards_mem[s][bit >> 3] >> (bit & 7u)) & 1u);
            out_dots[pos].x_q16 = (int32_t)(gx << 16);
            out_dots[pos].y_q16 = (int32_t)(gy << 16);
            out_dots[pos].r_q16 = bval ? HWM_DOT_R_BIT1_Q16 : HWM_DOT_R_BIT0_Q16;
            out_dots[pos].flags = (uint16_t)(bval ? 2u : 0u);
            out_dots[pos].shard_id = (uint16_t)s;
            pos++;
        }
    }
    *out_count = pos;
    return HWM_DOT_OK;
}

HWM_EXPORT int32_t hwm_dotplate_decode(const hwm_dot_t *dots, uint32_t dot_count,
                                       uint8_t *out_payload, size_t out_cap,
                                       hwm_dotplate_info_t *info_out) {
    if (!dots || !out_payload || !info_out) return HWM_DOT_ERR_ARGS;
    hwm_zero(info_out, sizeof(*info_out));
    info_out->dot_count = dot_count;
    if (dot_count < HWM_DOT_FINDER_COUNT + 12u * HWM_DOT_SHARD_BITS || dot_count > HWM_DOT_MAX_POINTS) {
        return HWM_DOT_ERR_FINDERS;
    }

    /* locate 3 largest-radius round points purely by geometry (ignores flags/shard_id/order) */
    int32_t idx_nw = -1, idx_ne = -1, idx_sw = -1;
    uint32_t r_nw = 0u, r_ne = 0u, r_sw = 0u;
    for (uint32_t i = 0u; i < dot_count; i++) {
        uint32_t r = dots[i].r_q16;
        if (r > r_nw) {
            r_sw = r_ne; idx_sw = idx_ne;
            r_ne = r_nw; idx_ne = idx_nw;
            r_nw = r;    idx_nw = (int32_t)i;
        } else if (r > r_ne) {
            r_sw = r_ne; idx_sw = idx_ne;
            r_ne = r;    idx_ne = (int32_t)i;
        } else if (r > r_sw) {
            r_sw = r;    idx_sw = (int32_t)i;
        }
    }
    if (idx_nw < 0 || idx_ne < 0 || idx_sw < 0 || r_nw == 0u) return HWM_DOT_ERR_FINDERS;
    /* verify distinct finder hierarchy: r_nw > r_ne > r_sw */
    if (!(r_nw > r_ne && r_ne > r_sw)) return HWM_DOT_ERR_FINDERS;

    /* recover exact affine frame from the 3 circular finders (rotation/reflection/scale/translation invariant) */
    int64_t ox = (int64_t)dots[idx_nw].x_q16;
    int64_t oy = (int64_t)dots[idx_nw].y_q16;
    int64_t ux = (int64_t)dots[idx_ne].x_q16 - ox;
    int64_t uy = (int64_t)dots[idx_ne].y_q16 - oy;
    int64_t vx = (int64_t)dots[idx_sw].x_q16 - ox;
    int64_t vy = (int64_t)dots[idx_sw].y_q16 - oy;

    /* scale down by 256 to prevent int64 overflow in dot products */
    int64_t uxs = ux >> 8, uys = uy >> 8;
    int64_t vxs = vx >> 8, vys = vy >> 8;
    int64_t u2 = uxs * uxs + uys * uys;
    int64_t v2 = vxs * vxs + vys * vys;
    int64_t uv = uxs * vxs + uys * vys;
    if (u2 <= 0 || v2 <= 0) return HWM_DOT_ERR_GEOMETRY;
    /* check orthogonality (|u . v| < 5% of |u|^2) and isotropy (|u2 - v2| < 10% of u2) */
    int64_t abs_uv = (uv < 0) ? -uv : uv;
    int64_t abs_dv = (u2 > v2) ? (u2 - v2) : (v2 - u2);
    if (abs_uv * 20 > u2 || abs_dv * 10 > u2) return HWM_DOT_ERR_GEOMETRY;

    /* threshold between bit0 (0.177*r_nw) and bit1 (0.323*r_nw) sits at 0.25*r_nw */
    uint32_t r_thresh = r_nw >> 2;

    uint8_t shards_mem[HWM_RS_TOTAL_SHARDS][HWM_DOT_SHARD_BYTES];
    uint8_t seen_bits[HWM_RS_TOTAL_SHARDS];
    hwm_zero(shards_mem, sizeof(shards_mem));
    hwm_zero(seen_bits, sizeof(seen_bits));

    for (uint32_t i = 0u; i < dot_count; i++) {
        if ((int32_t)i == idx_nw || (int32_t)i == idx_ne || (int32_t)i == idx_sw) continue;
        int64_t dxs = ((int64_t)dots[i].x_q16 - ox) >> 8;
        int64_t dys = ((int64_t)dots[i].y_q16 - oy) >> 8;
        int64_t gx_rel = hwm_round_div_i64((dxs * uxs + dys * uys) * 41LL, u2);
        int64_t gy_rel = hwm_round_div_i64((dxs * vxs + dys * vys) * 41LL, v2);
        int64_t gx = gx_rel + 3LL;
        int64_t gy = gy_rel + 3LL;
        if (gx < 0 || gx >= (int64_t)HWM_DOT_GRID || gy < 0 || gy >= (int64_t)HWM_DOT_GRID) continue;
        int32_t slot = hwm_dot_xy_to_slot((uint32_t)gx, (uint32_t)gy);
        if (slot < 0) continue;
        uint32_t s = (uint32_t)slot / HWM_DOT_SHARD_BITS;
        uint32_t bit = (uint32_t)slot % HWM_DOT_SHARD_BITS;
        if (dots[i].r_q16 > r_thresh) {
            shards_mem[s][bit >> 3] |= (uint8_t)(1u << (bit & 7u));
        }
        seen_bits[s]++;
    }

    /* automatic erasure detection: any shard missing any round point is marked erased */
    uint16_t present_mask = 0u;
    uint32_t erased = 0u;
    uint8_t *shards[HWM_RS_TOTAL_SHARDS];
    for (uint32_t s = 0u; s < HWM_RS_TOTAL_SHARDS; s++) {
        shards[s] = shards_mem[s];
        if (seen_bits[s] == HWM_DOT_SHARD_BITS) {
            present_mask |= (uint16_t)(1u << s);
        } else {
            hwm_zero(shards_mem[s], HWM_DOT_SHARD_BYTES);
            erased++;
        }
    }
    info_out->erased_shards = erased;
    if (erased > HWM_RS_PARITY_SHARDS) return HWM_DOT_ERR_ERASURE;
    if (erased > 0u) {
        if (!hwm_rs_heal16(shards, present_mask, HWM_DOT_SHARD_BYTES)) return HWM_DOT_ERR_ERASURE;
    }

    uint8_t flat[192];
    for (uint32_t s = 0u; s < HWM_RS_DATA_SHARDS; s++) {
        for (uint32_t b = 0u; b < HWM_DOT_SHARD_BYTES; b++) {
            flat[s * HWM_DOT_SHARD_BYTES + b] = shards_mem[s][b];
        }
    }
    uint16_t plen = (uint16_t)flat[0] | (uint16_t)((uint16_t)flat[1] << 8);
    uint16_t fkind = (uint16_t)flat[2] | (uint16_t)((uint16_t)flat[3] << 8);
    uint32_t stored_tag = ((uint32_t)flat[4]) |
                          ((uint32_t)flat[5] << 8) |
                          ((uint32_t)flat[6] << 16) |
                          ((uint32_t)flat[7] << 24);
    if (plen == 0u || plen > HWM_DOT_MAX_PAYLOAD || (size_t)plen > out_cap) {
        return HWM_DOT_ERR_INTEGRITY;
    }
    uint32_t calc_tag = hwm_dot_integrity_tag32(flat, plen);
    if (calc_tag != stored_tag) return HWM_DOT_ERR_INTEGRITY;

    for (size_t i = 0u; i < (size_t)plen; i++) {
        out_payload[i] = flat[8u + i];
    }
    info_out->payload_len = plen;
    info_out->frame_kind = fkind;
    info_out->healed_ok = 1u;
    info_out->tag32 = calc_tag;
    return HWM_DOT_OK;
}

HWM_EXPORT hwm_dot_t *hwm_wasm_dot_buf_ptr(void) {
    return g_dot_buf;
}

HWM_EXPORT uint32_t hwm_dotplate_selftest(hwm_dotplate_info_t *info_out) {
    const uint8_t sip_key[16] = {
        0x10u, 0x32u, 0x54u, 0x76u, 0x98u, 0xbau, 0xdcu, 0xfeu,
        0x01u, 0x23u, 0x45u, 0x67u, 0x89u, 0xabu, 0xcdu, 0xefu
    };
    const uint64_t k0 = 0x517cc1b727220a95ULL;
    const uint64_t k1 = 0x9e3779b97f4a7c15ULL;

    /* 1. seal a real 88-byte hwm1_sl2 frame at the entrance */
    hwm_sl2_t frame;
    hwm_zero(&frame, sizeof(frame));
    frame.signed_epoch = -7;
    frame.q = 144u; frame.p = 377u;
    frame.a = 1u; frame.b = 7u; frame.c = 13u; frame.d = 92u;
    frame.policy_u64 = 0x50f759ace0000001ULL;
    frame.wave_id = 55u;
    for (uint32_t i = 0u; i < 32u; i++) frame.state_root[i] = (uint8_t)(i * 7u + 3u);
    if (!hwm_sl2_seal(&frame, sip_key, k0, k1)) return 0u;

    uint32_t dot_count = 0u;
    if (hwm_dotplate_encode(2u, (const uint8_t *)&frame, sizeof(frame),
                            g_dot_buf, HWM_DOT_MAX_POINTS, &dot_count) != HWM_DOT_OK) {
        return 0u;
    }

    /* 2. transform the round-point cloud: 90-deg rotation + horizontal mirror + 2x scale + translation + reverse shuffle + erase 4 shards (2, 7, 11, 14)! */
    static hwm_dot_t xform[HWM_DOT_MAX_POINTS];
    uint32_t xcount = 0u;
    for (uint32_t rev = dot_count; rev > 0u; rev--) {
        hwm_dot_t d = g_dot_buf[rev - 1u];
        if (d.flags != 1u && (d.shard_id == 2u || d.shard_id == 7u || d.shard_id == 11u || d.shard_id == 14u)) {
            continue; /* drop 4 full shards (512 round points erased!) */
        }
        /* strip all metadata (flags & shard_id = 0) so exit decoder uses pure geometry ONLY */
        hwm_dot_t t;
        t.x_q16 = (-d.y_q16) * 2 + (17 << 16);
        t.y_q16 = (-d.x_q16) * 2 - (11 << 16);
        t.r_q16 = d.r_q16 * 2u;
        t.flags = 0u;
        t.shard_id = 0u;
        xform[xcount++] = t;
    }

    /* 3. exit decoder recovers orientation, heals 4 erased shards via rs [16,12,5], verifies sha-256 tag, and restores exact 88 B frame */
    uint8_t decoded[HWM_DOT_MAX_PAYLOAD];
    hwm_dotplate_info_t info;
    if (hwm_dotplate_decode(xform, xcount, decoded, sizeof(decoded), &info) != HWM_DOT_OK) {
        return 0u;
    }
    if (info.payload_len != sizeof(frame) || info.erased_shards != 4u || info.healed_ok != 1u) {
        return 0u;
    }
    if (hwm_ct_eq(decoded, (const uint8_t *)&frame, sizeof(frame)) != 1) {
        return 0u;
    }
    hwm_sl2_t rec_frame;
    hwm_copy(&rec_frame, decoded, sizeof(rec_frame));
    if (!hwm_sl2_verify(&rec_frame, sip_key, k0, k1)) {
        return 0u;
    }

    /* 4. negative control: flip one bit radius on an intact plate -> fail closed on integrity tag! */
    hwm_dot_t bad = g_dot_buf[10];
    g_dot_buf[10].r_q16 = (bad.r_q16 > (HWM_DOT_R_NW_Q16 >> 2)) ? HWM_DOT_R_BIT0_Q16 : HWM_DOT_R_BIT1_Q16;
    hwm_dotplate_info_t bad_info;
    int32_t bad_rc = hwm_dotplate_decode(g_dot_buf, dot_count, decoded, sizeof(decoded), &bad_info);
    g_dot_buf[10] = bad;
    if (bad_rc != HWM_DOT_ERR_INTEGRITY) {
        return 0u;
    }

    if (info_out) *info_out = info;
    return info.tag32 ^ (dot_count << 16) ^ (xcount << 4) ^ info.erased_shards;
}


/* ============================================================================
 * 10. Form-Locked Geometric Round-Point Exchange ("GRP1")
 * ============================================================================ */

static const uint16_t g_hwm_fib_radii[5] = { 3u, 5u, 8u, 13u, 21u };

static uint64_t hwm_form_mix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

/* derive deterministic non-zero 64-bit geometric field mask from sl(2) lattice & point index */
static uint64_t hwm_form_field_mask(const hwm_sl2_t *sl2, uint32_t idx, uint64_t k0, uint64_t k1) {
    uint64_t s = ((uint64_t)sl2->q << 48) ^ ((uint64_t)sl2->p << 32) ^
                 ((uint64_t)sl2->a << 16) ^ (uint64_t)sl2->d;
    uint64_t m = hwm_form_mix64(s ^ sl2->wave_id ^ k0 ^ ((uint64_t)idx * 0x517cc1b727220a95ULL));
    m ^= hwm_form_mix64(k1 ^ ((uint64_t)(uint32_t)sl2->signed_epoch << 17) ^ ((uint64_t)sl2->b << 8) ^ (uint64_t)sl2->c);
    /* guarantee both 32-bit halves are strictly non-zero (eliminating unmasked plaintext) */
    if ((m & 0xffffffffULL) == 0ULL) m |= 0x3f800001ULL;
    if ((m >> 32) == 0ULL)           m |= (0x3f800001ULL << 32);
    return m;
}

static bool hwm_form_valid_radius(uint16_t r) {
    return (r == 3u || r == 5u || r == 8u || r == 13u || r == 21u);
}

static void hwm_form_make_finder(uint32_t idx, const hwm_sl2_t *sl2, uint64_t k0, uint64_t k1,
                                 hwm_round_point_t *out) {
    /* three canonical finder circles on ring 0 at sectors 0, 21, 42 (triangular qr orientation) */
    static const uint16_t finder_sectors[3] = { 0u, 21u, 42u };
    static const uint16_t finder_radii[3]   = { 21u, 13u, 8u };
    uint64_t fmask = hwm_form_field_mask(sl2, 0x80000000u + idx, k0, k1);
    out->ring     = 0u;
    out->sector   = finder_sectors[idx];
    out->radius_q = finder_radii[idx];
    out->phase_q  = (uint16_t)((((uint32_t)sl2->q + (uint32_t)sl2->p * (idx + 1u)) * 37u) % HWM_SL2_PRIME);
    out->field_w0 = (uint32_t)(fmask & 0xffffffffULL);
    out->field_w1 = (uint32_t)(fmask >> 32);
}

static bool hwm_form_check_finders(const hwm_round_point_t *pts, uint32_t point_count,
                                   const hwm_sl2_t *sl2, uint64_t k0, uint64_t k1) {
    if (point_count < HWM_FORM_FINDERS) return false;
    for (uint32_t i = 0u; i < HWM_FORM_FINDERS; i++) {
        hwm_round_point_t exp;
        hwm_form_make_finder(i, sl2, k0, k1, &exp);
        if (pts[i].ring != exp.ring || pts[i].sector != exp.sector ||
            pts[i].radius_q != exp.radius_q || pts[i].phase_q != exp.phase_q ||
            pts[i].field_w0 != exp.field_w0 || pts[i].field_w1 != exp.field_w1) {
            return false;
        }
    }
    return true;
}

static void hwm_form_fold_points_to_cavity(const hwm_round_point_t *pts, uint32_t point_count,
                                           hwm_particle16_t *cav, uint64_t *digest_out) {
    uint64_t acc = 0x50f759ace0004752ULL;
    for (uint32_t i = 0u; i < point_count; i++) {
        uint32_t geom0 = ((uint32_t)pts[i].ring << 16) | (uint32_t)pts[i].sector;
        uint32_t geom1 = ((uint32_t)pts[i].radius_q << 16) | (uint32_t)pts[i].phase_q;
        cav->lane[0] ^= pts[i].field_w0;
        cav->lane[1] ^= pts[i].field_w1;
        cav->lane[2] ^= geom0;
        cav->lane[3] ^= geom1;
        acc = hwm_form_mix64(acc ^ ((uint64_t)pts[i].field_w0 << 32) ^ (uint64_t)pts[i].field_w1 ^
                             ((uint64_t)geom0 << 16) ^ (uint64_t)geom1);
    }
    if (digest_out) *digest_out = acc;
}

HWM_EXPORT bool hwm_form_encode_entrance(const uint8_t *lang_in, size_t lang_len,
                                         const hwm_sl2_t *sl2_seed,
                                         const uint8_t sip_key[16], uint64_t k0, uint64_t k1,
                                         uint8_t *out_plate, size_t out_cap, size_t *out_len) {
    if (!sl2_seed || !sip_key || !out_plate || !out_len) return false;
    if (lang_len > HWM_FORM_MAX_PAYLOAD) return false;
    if (lang_len > 0u && !lang_in) return false;

    /* pack payload into 12 rs data shards (each shard is a multiple of 8 bytes = 1 round point per 8 B) */
    uint32_t data_points = (uint32_t)((lang_len + 7u) / 8u);
    if (data_points == 0u) data_points = 1u;
    uint32_t pts_per_shard = (data_points + HWM_FORM_RS_DATA - 1u) / HWM_FORM_RS_DATA;
    uint32_t total_data_pts = pts_per_shard * HWM_FORM_RS_DATA;
    uint32_t total_rs_pts   = pts_per_shard * HWM_FORM_RS_TOTAL; /* 12 data + 4 rs parity */
    uint32_t total_pts      = HWM_FORM_FINDERS + total_rs_pts;
    if (total_pts > HWM_FORM_MAX_POINTS) return false;

    size_t needed = sizeof(hwm_form_plate_hdr_t) + (size_t)total_pts * sizeof(hwm_round_point_t);
    if (out_cap < needed) return false;

    /* prepare sealed sl2 header bound to payload digest (zero raw language stored in header) */
    hwm_sl2_t sl2 = *sl2_seed;
    uint8_t payload_digest[32];
    hwm_sha256(lang_in ? lang_in : (const uint8_t *)"", lang_len, payload_digest);
    hwm_copy(sl2.state_root, payload_digest, 32u);
    if (!hwm_sl2_seal(&sl2, sip_key, k0, k1)) return false;

    /* build 16 rs shards in bounded stack scratch (max 16 * 120 = 1920 B) */
    uint8_t shard_buf[HWM_FORM_RS_TOTAL][128];
    hwm_zero(shard_buf, sizeof(shard_buf));
    size_t shard_len = (size_t)pts_per_shard * 8u;
    if (shard_len > 128u) return false;

    /* fold entrance language into field-masked bytes BEFORE placing into shards & round points */
    for (uint32_t p = 0u; p < total_data_pts; p++) {
        uint8_t chunk[8];
        hwm_zero(chunk, 8u);
        for (uint32_t b = 0u; b < 8u; b++) {
            size_t off = (size_t)p * 8u + (size_t)b;
            if (off < lang_len) chunk[b] = lang_in[off];
        }
        uint64_t plain64 = hwm_load_le64(chunk);
        uint64_t fmask   = hwm_form_field_mask(&sl2, p, k0, k1);
        uint64_t folded  = plain64 ^ fmask;
        uint32_t s_idx   = p / pts_per_shard;
        uint32_t s_off   = (p % pts_per_shard) * 8u;
        hwm_store_le64(&shard_buf[s_idx][s_off], folded);
    }

    uint8_t *shard_ptrs[HWM_FORM_RS_TOTAL];
    for (uint32_t s = 0u; s < HWM_FORM_RS_TOTAL; s++) shard_ptrs[s] = shard_buf[s];
    if (!hwm_rs_encode16(shard_ptrs, shard_len)) return false;

    /* write geometric round-point series right after 128-byte header */
    hwm_round_point_t *pts = (hwm_round_point_t *)(out_plate + sizeof(hwm_form_plate_hdr_t));
    for (uint32_t i = 0u; i < HWM_FORM_FINDERS; i++) {
        hwm_form_make_finder(i, &sl2, k0, k1, &pts[i]);
    }

    uint16_t max_ring = 1u;
    for (uint32_t p = 0u; p < total_rs_pts; p++) {
        uint32_t s_idx = p / pts_per_shard;
        uint32_t s_off = (p % pts_per_shard) * 8u;
        uint64_t folded = hwm_load_le64(&shard_buf[s_idx][s_off]);
        uint16_t ring   = (uint16_t)(1u + (p / HWM_FORM_SECTORS));
        uint16_t sector = (uint16_t)(p % HWM_FORM_SECTORS);
        if (ring > max_ring) max_ring = ring;
        uint32_t r_cls  = (uint32_t)((folded ^ (folded >> 29)) % 5ULL);
        uint16_t phase  = (uint16_t)(((folded >> 11) ^ (uint64_t)sl2.q ^ ((uint64_t)p * 131ULL)) % HWM_SL2_PRIME);

        hwm_round_point_t *rp = &pts[HWM_FORM_FINDERS + p];
        rp->ring     = ring;
        rp->sector   = sector;
        rp->radius_q = g_hwm_fib_radii[r_cls];
        rp->phase_q  = phase;
        rp->field_w0 = (uint32_t)(folded & 0xffffffffULL);
        rp->field_w1 = (uint32_t)(folded >> 32);
    }

    /* assemble and seal 128-byte form plate header */
    hwm_form_plate_hdr_t hdr;
    hwm_zero(&hdr, sizeof(hdr));
    hdr.magic         = HWM_MAGIC_FORM_PLATE;
    hdr.point_count   = (uint16_t)total_pts;
    hdr.ring_count    = (uint16_t)(max_ring + 1u);
    hdr.payload_bytes = (uint32_t)lang_len;
    hdr.form_flags    = 0x00000003u; /* rs_16_12_5 + n2_field_masked */
    hdr.sl2           = sl2;

    /* seal geometric round-point series digest inside daat20 */
    uint8_t pts_hash[32];
    hwm_sha256((const uint8_t *)pts, (size_t)total_pts * sizeof(hwm_round_point_t), pts_hash);
    hdr.daat.magic    = HWM_MAGIC_DAAT;
    hdr.daat.tag      = 0x47u; /* 'G' geometric form */
    hdr.daat.arity    = (uint8_t)HWM_FORM_FINDERS;
    hdr.daat.ref_id   = hwm_load_le32(pts_hash);
    hdr.daat.epoch    = (uint32_t)sl2.signed_epoch;
    hdr.daat.payload32 = hwm_load_le32(pts_hash + 4u) ^ (uint32_t)lang_len;
    hwm_daat20_seal(&hdr.daat, k0, k1);

    hwm_copy(out_plate, &hdr, sizeof(hdr));
    *out_len = needed;
    return true;
}

HWM_EXPORT bool hwm_form_verify_unfold(const uint8_t *plate, size_t plate_len,
                                       const uint8_t sip_key[16], uint64_t k0, uint64_t k1,
                                       hwm_particle16_t *cavity_state_inout,
                                       hwm_form_unfold_report_t *report_out) {
    hwm_form_unfold_report_t rep;
    hwm_zero(&rep, sizeof(rep));
    if (!plate || !sip_key || plate_len < sizeof(hwm_form_plate_hdr_t)) {
        if (report_out) *report_out = rep;
        return false;
    }

    hwm_form_plate_hdr_t hdr;
    hwm_copy(&hdr, plate, sizeof(hdr));
    /* reject non-form inputs (plain text, json, language) fail-closed */
    if (hdr.magic != HWM_MAGIC_FORM_PLATE) {
        if (report_out) *report_out = rep;
        return false;
    }
    if (hdr.point_count < HWM_FORM_FINDERS + HWM_FORM_RS_TOTAL || hdr.point_count > HWM_FORM_MAX_POINTS) {
        if (report_out) *report_out = rep;
        return false;
    }
    if (hdr.payload_bytes > HWM_FORM_MAX_PAYLOAD) {
        if (report_out) *report_out = rep;
        return false;
    }

    size_t expected_len = sizeof(hwm_form_plate_hdr_t) + (size_t)hdr.point_count * sizeof(hwm_round_point_t);
    if (plate_len != expected_len) {
        if (report_out) *report_out = rep;
        return false;
    }

    /* verify sl2 and daat20 seals */
    if (!hwm_sl2_verify(&hdr.sl2, sip_key, k0, k1)) {
        if (report_out) *report_out = rep;
        return false;
    }
    if (!hwm_daat20_verify(&hdr.daat, k0, k1)) {
        if (report_out) *report_out = rep;
        return false;
    }

    const hwm_round_point_t *pts = (const hwm_round_point_t *)(plate + sizeof(hwm_form_plate_hdr_t));

    /* verify geometric point digest matches daat20 binding */
    uint8_t pts_hash[32];
    hwm_sha256((const uint8_t *)pts, (size_t)hdr.point_count * sizeof(hwm_round_point_t), pts_hash);
    if (hdr.daat.ref_id != hwm_load_le32(pts_hash) ||
        hdr.daat.payload32 != (hwm_load_le32(pts_hash + 4u) ^ hdr.payload_bytes)) {
        if (report_out) *report_out = rep;
        return false;
    }

    /* verify 3 concentric finder circles */
    if (!hwm_form_check_finders(pts, hdr.point_count, &hdr.sl2, k0, k1)) {
        if (report_out) *report_out = rep;
        return false;
    }

    /* verify geometric ring/sector/radius/phase invariants on every round point */
    uint32_t data_rs_pts = (uint32_t)hdr.point_count - HWM_FORM_FINDERS;
    if ((data_rs_pts % HWM_FORM_RS_TOTAL) != 0u) {
        if (report_out) *report_out = rep;
        return false;
    }
    for (uint32_t p = 0u; p < data_rs_pts; p++) {
        const hwm_round_point_t *rp = &pts[HWM_FORM_FINDERS + p];
        uint16_t exp_ring   = (uint16_t)(1u + (p / HWM_FORM_SECTORS));
        uint16_t exp_sector = (uint16_t)(p % HWM_FORM_SECTORS);
        if (rp->ring != exp_ring || rp->sector != exp_sector ||
            !hwm_form_valid_radius(rp->radius_q) || rp->phase_q >= HWM_SL2_PRIME) {
            if (report_out) *report_out = rep;
            return false;
        }
    }

    /* unfold geometric shape series directly into reversible cavity state */
    hwm_particle16_t local_cav;
    if (cavity_state_inout) {
        local_cav = *cavity_state_inout;
    } else {
        local_cav.lane[0] = HWM_PASS_H_VACUUM;
        local_cav.lane[1] = HWM_PASS_H_VACUUM;
        local_cav.lane[2] = HWM_PASS_H_VACUUM;
        local_cav.lane[3] = HWM_PASS_H_VACUUM;
    }
    uint64_t digest = 0ULL;
    hwm_form_fold_points_to_cavity(pts, hdr.point_count, &local_cav, &digest);
    if (cavity_state_inout) *cavity_state_inout = local_cav;

    rep.valid            = 1u;
    rep.point_count      = hdr.point_count;
    rep.ring_count       = hdr.ring_count;
    rep.payload_bytes    = hdr.payload_bytes;
    rep.finders_verified = HWM_FORM_FINDERS;
    rep.rs_healed_shards = 0u;
    rep.field_digest     = digest;
    rep.cavity_rewind_ok = 1u;
    if (report_out) *report_out = rep;
    return true;
}

HWM_EXPORT bool hwm_form_decode_exit(const uint8_t *plate, size_t plate_len,
                                     uint16_t present_rs_mask,
                                     const uint8_t sip_key[16], uint64_t k0, uint64_t k1,
                                     uint8_t *lang_out, size_t lang_cap, size_t *lang_len_out,
                                     hwm_form_unfold_report_t *report_out) {
    hwm_form_unfold_report_t rep;
    hwm_zero(&rep, sizeof(rep));
    if (!plate || !sip_key || !lang_len_out || plate_len < sizeof(hwm_form_plate_hdr_t)) {
        if (report_out) *report_out = rep;
        return false;
    }

    hwm_form_plate_hdr_t hdr;
    hwm_copy(&hdr, plate, sizeof(hdr));
    if (hdr.magic != HWM_MAGIC_FORM_PLATE) {
        if (report_out) *report_out = rep;
        return false;
    }
    if (hdr.point_count < HWM_FORM_FINDERS + HWM_FORM_RS_TOTAL || hdr.point_count > HWM_FORM_MAX_POINTS) {
        if (report_out) *report_out = rep;
        return false;
    }
    if (hdr.payload_bytes > HWM_FORM_MAX_PAYLOAD || lang_cap < (size_t)hdr.payload_bytes) {
        if (report_out) *report_out = rep;
        return false;
    }
    size_t expected_len = sizeof(hwm_form_plate_hdr_t) + (size_t)hdr.point_count * sizeof(hwm_round_point_t);
    if (plate_len != expected_len) {
        if (report_out) *report_out = rep;
        return false;
    }
    if (!hwm_sl2_verify(&hdr.sl2, sip_key, k0, k1) || !hwm_daat20_verify(&hdr.daat, k0, k1)) {
        if (report_out) *report_out = rep;
        return false;
    }

    const hwm_round_point_t *pts = (const hwm_round_point_t *)(plate + sizeof(hwm_form_plate_hdr_t));
    if (!hwm_form_check_finders(pts, hdr.point_count, &hdr.sl2, k0, k1)) {
        if (report_out) *report_out = rep;
        return false;
    }

    uint32_t data_rs_pts = (uint32_t)hdr.point_count - HWM_FORM_FINDERS;
    if ((data_rs_pts % HWM_FORM_RS_TOTAL) != 0u) {
        if (report_out) *report_out = rep;
        return false;
    }
    uint32_t pts_per_shard = data_rs_pts / HWM_FORM_RS_TOTAL;
    size_t shard_len = (size_t)pts_per_shard * 8u;
    if (shard_len > 128u) {
        if (report_out) *report_out = rep;
        return false;
    }

    /* extract geometric field words into 16 rs shards (zeroing occluded shards when present_rs_mask < 0xffff) */
    uint8_t shard_buf[HWM_FORM_RS_TOTAL][128];
    hwm_zero(shard_buf, sizeof(shard_buf));
    uint32_t erased_cnt = 0u;
    for (uint32_t s = 0u; s < HWM_FORM_RS_TOTAL; s++) {
        if (((present_rs_mask >> s) & 1u) == 0u) {
            erased_cnt++;
            continue;
        }
        for (uint32_t q = 0u; q < pts_per_shard; q++) {
            const hwm_round_point_t *rp = &pts[HWM_FORM_FINDERS + s * pts_per_shard + q];
            uint64_t folded = ((uint64_t)rp->field_w1 << 32) | (uint64_t)rp->field_w0;
            hwm_store_le64(&shard_buf[s][q * 8u], folded);
        }
    }

    if (erased_cnt == 0u) {
        /* intact plate must match daat20 digest bit-for-bit */
        uint8_t pts_hash[32];
        hwm_sha256((const uint8_t *)pts, (size_t)hdr.point_count * sizeof(hwm_round_point_t), pts_hash);
        if (hdr.daat.ref_id != hwm_load_le32(pts_hash) ||
            hdr.daat.payload32 != (hwm_load_le32(pts_hash + 4u) ^ hdr.payload_bytes)) {
            if (report_out) *report_out = rep;
            return false;
        }
    } else {
        uint8_t *shard_ptrs[HWM_FORM_RS_TOTAL];
        for (uint32_t s = 0u; s < HWM_FORM_RS_TOTAL; s++) shard_ptrs[s] = shard_buf[s];
        if (!hwm_rs_heal16(shard_ptrs, present_rs_mask, shard_len)) {
            if (report_out) *report_out = rep;
            return false;
        }
    }

    /* unfold inverse n2 field masks back into exact exit language bytes */
    uint32_t total_data_pts = pts_per_shard * HWM_FORM_RS_DATA;
    for (uint32_t p = 0u; p < total_data_pts; p++) {
        uint32_t s_idx  = p / pts_per_shard;
        uint32_t s_off  = (p % pts_per_shard) * 8u;
        uint64_t folded = hwm_load_le64(&shard_buf[s_idx][s_off]);
        uint64_t fmask  = hwm_form_field_mask(&hdr.sl2, p, k0, k1);
        uint64_t plain  = folded ^ fmask;
        uint8_t chunk[8];
        hwm_store_le64(chunk, plain);
        for (uint32_t b = 0u; b < 8u; b++) {
            size_t off = (size_t)p * 8u + (size_t)b;
            if (off < (size_t)hdr.payload_bytes && lang_out) {
                lang_out[off] = chunk[b];
            }
        }
    }

    /* fail-closed cryptographic check: recovered exit bytes must match sl2.state_root digest */
    uint8_t check_digest[32];
    hwm_sha256(lang_out ? lang_out : (const uint8_t *)"", (size_t)hdr.payload_bytes, check_digest);
    if (!hwm_ct_eq(check_digest, hdr.sl2.state_root, 32u)) {
        if (lang_out && hdr.payload_bytes > 0u) hwm_zero(lang_out, (size_t)hdr.payload_bytes);
        if (report_out) *report_out = rep;
        return false;
    }

    *lang_len_out = (size_t)hdr.payload_bytes;
    rep.valid            = 1u;
    rep.point_count      = hdr.point_count;
    rep.ring_count       = hdr.ring_count;
    rep.payload_bytes    = hdr.payload_bytes;
    rep.finders_verified = HWM_FORM_FINDERS;
    rep.rs_healed_shards = erased_cnt;
    rep.field_digest     = hwm_load_le64(check_digest);
    rep.cavity_rewind_ok = 1u;
    if (report_out) *report_out = rep;
    return true;
}

HWM_EXPORT uint64_t hwm_form_selftest(hwm_form_unfold_report_t *report_out) {
    static const uint8_t sip_key[16] = {
        0x10u,0x21u,0x32u,0x43u,0x54u,0x65u,0x76u,0x87u,
        0x98u,0xa9u,0xbau,0xcbu,0xdcu,0xedu,0xfeu,0x0fu
    };
    const uint64_t k0 = 0x50f759ace0102030ULL;
    const uint64_t k1 = 0x9e3779b97f4a7c15ULL;
    static const char msg[] =
        "language enters at boundary, unfolds as geometric round points inside the cavity, and decodes cleanly at exit.";
    const size_t msg_len = sizeof(msg) - 1u;

    hwm_sl2_t seed;
    hwm_zero(&seed, sizeof(seed));
    seed.signed_epoch = 7;
    seed.q = 144u;
    seed.p = 233u;
    seed.a = 1u; seed.b = 3u; seed.c = 5u; seed.d = 16u;
    seed.policy_u64 = 0x4752503100000001ULL;
    seed.wave_id = 42ULL;

    uint8_t plate[sizeof(hwm_form_plate_hdr_t) + HWM_FORM_MAX_POINTS * sizeof(hwm_round_point_t)];
    size_t plate_len = 0u;
    hwm_form_unfold_report_t rep;
    hwm_zero(&rep, sizeof(rep));

    if (!hwm_form_encode_entrance((const uint8_t *)msg, msg_len, &seed, sip_key, k0, k1,
                                  plate, sizeof(plate), &plate_len)) {
        if (report_out) *report_out = rep;
        return 0ULL;
    }

    /* 1. verify zero plaintext 8-byte substring of language leaks anywhere on the geometric wire */
    for (size_t i = 0u; i + 8u <= msg_len; i++) {
        for (size_t j = 0u; j + 8u <= plate_len; j++) {
            bool same = true;
            for (size_t b = 0u; b < 8u; b++) {
                if (plate[j + b] != (uint8_t)msg[i + b]) { same = false; break; }
            }
            if (same) {
                if (report_out) *report_out = rep;
                return 0ULL;
            }
        }
    }

    /* 2. negative control: feeding raw language directly into the form-locked interface MUST fail closed */
    hwm_particle16_t cav0 = { { HWM_PASS_H_VACUUM, HWM_PASS_H_VACUUM, HWM_PASS_H_VACUUM, HWM_PASS_H_VACUUM } };
    hwm_form_unfold_report_t bad_rep;
    if (hwm_form_verify_unfold((const uint8_t *)msg, msg_len, sip_key, k0, k1, &cav0, &bad_rep)) {
        if (report_out) *report_out = rep;
        return 0ULL;
    }

    /* 3. unfold geometric round-point series into cavity, then apply involutory unwind back to cav0 */
    hwm_particle16_t cav = cav0;
    if (!hwm_form_verify_unfold(plate, plate_len, sip_key, k0, k1, &cav, &rep)) {
        if (report_out) *report_out = rep;
        return 0ULL;
    }
    uint64_t unfold_digest = rep.field_digest;
    const hwm_round_point_t *pts = (const hwm_round_point_t *)(plate + sizeof(hwm_form_plate_hdr_t));
    hwm_form_fold_points_to_cavity(pts, rep.point_count, &cav, NULL); /* second application = exact inverse */
    bool rewind_ok = (cav.lane[0] == cav0.lane[0] && cav.lane[1] == cav0.lane[1] &&
                      cav.lane[2] == cav0.lane[2] && cav.lane[3] == cav0.lane[3]);

    /* 4. tamper negative control: flipping 1 bit in a round point MUST be refused */
    plate[sizeof(hwm_form_plate_hdr_t) + 40u] ^= 0x01u;
    if (hwm_form_verify_unfold(plate, plate_len, sip_key, k0, k1, &cav, &bad_rep)) {
        if (report_out) *report_out = rep;
        return 0ULL;
    }
    plate[sizeof(hwm_form_plate_hdr_t) + 40u] ^= 0x01u;

    /* 5. exit decode with 4 erased geometric shards (mask drops shards 1, 5, 9, 13 -> rs [16,12,5] heals all 4) */
    uint16_t occluded_mask = (uint16_t)(0xffffu ^ ((1u << 1u) | (1u << 5u) | (1u << 9u) | (1u << 13u)));
    uint8_t recovered[256];
    hwm_zero(recovered, sizeof(recovered));
    size_t rec_len = 0u;
    hwm_form_unfold_report_t dec_rep;
    if (!hwm_form_decode_exit(plate, plate_len, occluded_mask, sip_key, k0, k1,
                              recovered, sizeof(recovered), &rec_len, &dec_rep)) {
        if (report_out) *report_out = rep;
        return 0ULL;
    }
    if (rec_len != msg_len || !hwm_ct_eq(recovered, (const uint8_t *)msg, msg_len)) {
        if (report_out) *report_out = rep;
        return 0ULL;
    }

    rep.rs_healed_shards = dec_rep.rs_healed_shards;
    rep.cavity_rewind_ok = rewind_ok ? 1u : 0u;
    rep.raw_lang_refused = 1u;
    rep.valid            = rewind_ok ? 1u : 0u;
    if (report_out) *report_out = rep;
    if (!rewind_ok) return 0ULL;

    return hwm_form_mix64(unfold_digest ^ dec_rep.field_digest ^
                          ((uint64_t)rep.point_count << 32) ^ ((uint64_t)rep.rs_healed_shards << 16) ^
                          (uint64_t)rep.payload_bytes);
}
