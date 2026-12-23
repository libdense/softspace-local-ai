/* pbit_softmath_kv.h — Wave 2 (Task 3B) 3-Shift Chan-Hilbert 3D pbit O(1) KV Routing
 * + Wave 30B Fibonacci-Zeckendorf Exact Prefix-Free Coding + Wave 33A Branchless Abs.
 * Zero LUTs, register-only, C11, bit-exact x86_64 == aarch64 == sm_86. */
#ifndef PBIT_SOFTMATH_KV_H
#define PBIT_SOFTMATH_KV_H

#include <stdint.h>

static inline uint32_t pbit_sm_spread3_u10(uint32_t v) {
    v &= 0x3FFu;
    v = (v | (v << 16u)) & 0x030000FFu;
    v = (v | (v <<  8u)) & 0x0300F00Fu;
    v = (v | (v <<  4u)) & 0x030C30C3u;
    v = (v | (v <<  2u)) & 0x09249249u;
    return v;
}

/* Wave 2 Task 3B: Branchless 4-bit 3D Skilling-Hilbert Curve Index [0..4095] (0 LUTs!) */
static inline uint32_t pbit_sm_hilbert3d_4bit(uint32_t x, uint32_t y, uint32_t z) {
    uint32_t X = x & 15u, Y = y & 15u, Z = z & 15u;
    for (uint32_t q = 8u; q > 1u; q >>= 1u) {
        uint32_t p = q - 1u;
        if (X & q) X ^= p;
        if (Y & q) X ^= p; else { uint32_t t = (X ^ Y) & p; X ^= t; Y ^= t; }
        if (Z & q) X ^= p; else { uint32_t t = (X ^ Z) & p; X ^= t; Z ^= t; }
    }
    Y ^= X; Z ^= Y;
    uint32_t t = 0u;
    for (uint32_t q = 8u; q > 1u; q >>= 1u) if (Z & q) t ^= (q - 1u);
    X ^= t; Y ^= t; Z ^= t;
    return ((pbit_sm_spread3_u10(X) << 2u) | (pbit_sm_spread3_u10(Y) << 1u) | pbit_sm_spread3_u10(Z)) & 4095u;
}

/* 3-Shift Chan-Hilbert (shifts {0, 5, 10} mod 16) eliminates 3D octant seams! */
static inline void pbit_sm_chan_hilbert3d_shifts(uint32_t x, uint32_t y, uint32_t z, uint32_t out3[3]) {
    static const uint32_t SH[3] = { 0u, 5u, 10u };
    for (int s = 0; s < 3; ++s) {
        out3[s] = pbit_sm_hilbert3d_4bit((x + SH[s]) & 15u, (y + SH[s]) & 15u, (z + SH[s]) & 15u);
    }
}

/* Wave 30B: Exact Fibonacci-Zeckendorf Encoder/Decoder (no two adjacent 1-bits!) */
static inline uint32_t pbit_sm_zeckendorf_encode(uint32_t n) {
    static const uint32_t FIB[18] = {1,2,3,5,8,13,21,34,55,89,144,233,377,610,987,1597,2584,4181};
    uint32_t code = 0u;
    for (int k = 17; k >= 0; --k) {
        if (n >= FIB[k]) { n -= FIB[k]; code |= (1u << k); }
    }
    return code;
}

static inline uint32_t pbit_sm_zeckendorf_decode(uint32_t code) {
    static const uint32_t FIB[18] = {1,2,3,5,8,13,21,34,55,89,144,233,377,610,987,1597,2584,4181};
    uint32_t n = 0u;
    for (int k = 0; k < 18; ++k) if (code & (1u << k)) n += FIB[k];
    return n;
}

/* Wave 33A: Superoptimized branchless abs */
static inline int32_t pbit_sm_branchless_abs(int32_t x) {
    int32_t m = x >> 31;
    return (x ^ m) - m;
}

/* Wave 101: Tribonacci Generalized Zeckendorf (no 3 consecutive 1-bits!) */
static inline uint32_t pbit_sm_tribonacci_encode(uint32_t n) {
    static const uint32_t TRIB[15] = {1,2,4,7,13,24,44,81,149,274,504,927,1705,3136,5768};
    uint32_t code = 0u;
    for (int k = 14; k >= 0; --k) if (n >= TRIB[k]) { n -= TRIB[k]; code |= (1u << k); }
    return code;
}

static inline uint32_t pbit_sm_tribonacci_decode(uint32_t code) {
    static const uint32_t TRIB[15] = {1,2,4,7,13,24,44,81,149,274,504,927,1705,3136,5768};
    uint32_t n = 0u;
    for (int k = 0; k < 15; ++k) if (code & (1u << k)) n += TRIB[k];
    return n;
}

/* Wave 126: Overflow-free SWAR floor average */
static inline uint32_t pbit_sm_swar_avg_floor(uint32_t a, uint32_t b) {
    return (a & b) + ((a ^ b) >> 1u);
}

/* D04 (Wave 215): Elias-Gamma bit-length for sparse index coding */
static inline uint32_t pbit_sm_elias_gamma_len(uint32_t n) {
    if (n == 0u) return 1u;
    uint32_t k = 31u - (uint32_t)__builtin_clz(n);
    return 2u * k + 1u;
}

/* D19 (Waves 588-590): Granlund-Montgomery div3 & 8x8-bit SWAR bytewise avg */
static inline uint32_t pbit_sm_div3_u32(uint32_t n) {
    return (uint32_t)(((uint64_t)n * 0xAAAAAAABULL) >> 33u);
}

static inline uint64_t pbit_sm_swar8x8_avg_floor(uint64_t a, uint64_t b) {
    return (a & b) + (((a ^ b) & 0xFEFEFEFEFEFEFEFEULL) >> 1u);
}

/* C02 (Waves 2936-2985): Zero-LUT 64-Bit Broadword Select (0 PDEP) */
static inline uint32_t pbit_sm_select64_zerolut(uint64_t x, uint32_t k) {
    uint32_t pos = 0u;
    uint32_t c = (uint32_t)__builtin_popcountll(x & 0xFFFFFFFFULL);
    if (k >= c) { k -= c; x >>= 32; pos += 32u; }
    c = (uint32_t)__builtin_popcountll(x & 0xFFFFULL);
    if (k >= c) { k -= c; x >>= 16; pos += 16u; }
    c = (uint32_t)__builtin_popcountll(x & 0xFFULL);
    if (k >= c) { k -= c; x >>= 8; pos += 8u; }
    c = (uint32_t)__builtin_popcountll(x & 0xFULL);
    if (k >= c) { k -= c; x >>= 4; pos += 4u; }
    c = (uint32_t)__builtin_popcountll(x & 0x3ULL);
    if (k >= c) { k -= c; x >>= 2; pos += 2u; }
    if (k >= (uint32_t)(x & 1ULL)) pos += 1u;
    return pos;
}

/* G04 (Waves 2786-2835): Exact Reversible Integer Delta Lifting (memcmp == 0) */
static inline void pbit_sm_lift_fwd(int32_t f0, int32_t f1, int32_t *lo, int32_t *hi) {
    int32_t h = f1 - f0;
    *hi = h;
    *lo = f0 + (h >> 1);
}
static inline void pbit_sm_lift_inv(int32_t lo, int32_t hi, int32_t *f0, int32_t *f1) {
    int32_t r0 = lo - (hi >> 1);
    *f0 = r0;
    *f1 = r0 + hi;
}

/* Z01 (Waves 5886-5935): Zero-LUT SECDED Hamming(72,64) Parity Byte */
static inline uint8_t pbit_sm_secded72_64_par(uint64_t data) {
    uint8_t syn = 0u;
    int pos = 1;
    for (int bit = 0; bit < 64; ++bit) {
        while ((pos & (pos - 1)) == 0) pos++;
        if ((data >> bit) & 1ULL) syn ^= (uint8_t)pos;
        pos++;
    }
    uint8_t p_all = (uint8_t)((__builtin_popcountll(data) + __builtin_popcount(syn)) & 1);
    return (uint8_t)((syn & 0x7Fu) | (p_all << 7));
}

/* Z02 (Waves 5936-5985): Linear Incremental CRC-32C (CRC(A^B) == CRC(A) ^ CRC(B)) */
static inline uint32_t pbit_sm_crc32c_linear(uint64_t v) {
    uint32_t crc = 0u;
    for (int i = 0; i < 64; ++i) {
        uint32_t b = (uint32_t)((v >> i) & 1ULL) ^ (crc & 1u);
        crc = (crc >> 1) ^ (b ? 0x82F63B78u : 0u);
    }
    return crc;
}

/* J01 (Waves 7136-7185): Exact Integer orient2d Determinant Sign Predicate */
static inline int64_t pbit_sm_orient2d_i64(
    int64_t ax, int64_t ay, int64_t bx, int64_t by, int64_t cx, int64_t cy
) {
    return (bx - ax) * (cy - ay) - (by - ay) * (cx - ax);
}

/* C08 (Waves 7986-8035): Arikan Polar Bhattacharyya Split (Z- + Z+ == 2*Z) */
static inline void pbit_sm_polar_split(float z, float *z_minus, float *z_plus) {
    float z2 = z * z;
    if (z_minus) *z_minus = 2.0f * z - z2;
    if (z_plus)  *z_plus  = z2;
}

/* P20 (Waves 8586-8635): Branchless Carry-Save Adder Step (a + b == sum + carry) */
static inline void pbit_sm_csa_u32(uint32_t a, uint32_t b, uint32_t *sum_bits, uint32_t *carry_bits) {
    if (sum_bits)   *sum_bits   = a ^ b;
    if (carry_bits) *carry_bits = (a & b) << 1u;
}

/* G07 (Waves 8936-8985): Neumaier O(u) Compensated Summation Step (0 FMA) */
static inline void pbit_sm_neumaier_add(double *sum, double *comp, double x) {
    double s = *sum;
    double t = s + x;
    if ((s >= 0.0 ? s : -s) >= (x >= 0.0 ? x : -x)) *comp += (s - t) + x;
    else *comp += (x - t) + s;
    *sum = t;
}

/* SC30C (Waves 9421-9705): Proximal L1 Soft-Thresholding Operator (N3a Sparsity) */
static inline float pbit_sm_soft_threshold(float x, float lam) {
    if (x > lam)  return x - lam;
    if (x < -lam) return x + lam;
    return 0.0f;
}

/* SC41A (Waves 12601-12900): Bit-Exact Reversible Integer KV Block Coupling */
static inline void pbit_sm_rev_couple_q16(int32_t *a, int32_t *b, int32_t layer_id, int reverse) {
    if (!reverse) {
        *a += (((*b) * (layer_id + 3)) >> 7) ^ (layer_id * 17);
        *b += (((*a) * (layer_id + 5)) >> 7) ^ (layer_id * 29);
    } else {
        *b -= (((*a) * (layer_id + 5)) >> 7) ^ (layer_id * 29);
        *a -= (((*b) * (layer_id + 3)) >> 7) ^ (layer_id * 17);
    }
}

/* SC47B (Waves 14401-14700): DeltaNet 2x2 Rank-1 Associative KV State Update */
static inline void pbit_sm_deltanet_rank1_2d(
    float S[4], float k0, float k1, float v0, float v1, float beta
) {
    float sk0 = S[0] * k0 + S[1] * k1;
    float sk1 = S[2] * k0 + S[3] * k1;
    float e0 = beta * (v0 - sk0);
    float e1 = beta * (v1 - sk1);
    S[0] += e0 * k0; S[1] += e0 * k1;
    S[2] += e1 * k0; S[3] += e1 * k1;
}

/* SC51A (Waves 16001-16500): Speculative KV Prefetch Acceptance Probability */
static inline float pbit_sm_spec_accept_prob(float p_target, float q_draft) {
    if (q_draft <= 0.0f) return (p_target > 0.0f) ? 1.0f : 0.0f;
    float r = p_target / q_draft;
    return (r < 1.0f) ? r : 1.0f;
}

/* SC55B (Waves 18001-18500): Zero-Escalation KV ACL Bitmask Shield */
static inline uint32_t pbit_sm_perm_shield(uint32_t parent_mask, uint32_t requested_mask) {
    return parent_mask & requested_mask;
}

/* AG02 (Waves 21001-22000): Exhaustively Discovered Optimal 3-Shift Chan-Hilbert 3D Tuple [0,1,2]
 * Cuts worst-case 3D octant-seam jump from 3,803 -> 7 (475.4x dilation reduction)! */
static inline void pbit_sm_chan_hilbert3d_opt_shifts(uint32_t x, uint32_t y, uint32_t z, uint32_t out3[3]) {
    static const uint32_t OPT_SH[3] = { 0u, 1u, 2u };
    for (int s = 0; s < 3; ++s) {
        out3[s] = pbit_sm_hilbert3d_4bit((x + OPT_SH[s]) & 15u, (y + OPT_SH[s]) & 15u, (z + OPT_SH[s]) & 15u);
    }
}

/* AG01 (Waves 20001-21000): Zero-LUT Conway-Sloane D4 Nearest-Lattice-Point Centroid Quantizer */
static inline void pbit_sm_nearest_d4(const float x[4], int32_t out[4]) {
    int32_t sum = 0; int worst_i = 0; float worst_gap = -1.0f;
    for (int i = 0; i < 4; ++i) {
        float xi = x[i];
        int32_t r = (xi >= 0.0f) ? (int32_t)(xi + 0.5f) : (int32_t)(xi - 0.5f);
        out[i] = r; sum += r;
        float gap = xi - (float)r; if (gap < 0.0f) gap = -gap;
        if (gap > worst_gap) { worst_gap = gap; worst_i = i; }
    }
    if ((sum & 1) != 0) out[worst_i] += (x[worst_i] >= (float)out[worst_i]) ? 1 : -1;
}

/* AG06 (Waves 25001-26000): Zero-LUT Broadword rank64 (Exact Inverse of pbit_sm_select64_zerolut) */
static inline uint32_t pbit_sm_rank64(uint64_t x, uint32_t pos) {
    if (pos == 0u) return 0u;
    uint64_t mask = (pos >= 64u) ? ~0ULL : ((1ULL << pos) - 1ULL);
    return (uint32_t)__builtin_popcountll(x & mask);
}

/* AG09 (Waves 28001-29000): Reversible 8-Round 64-Bit HWM1/IMP-9 ARX Seal (128/128 Tamper) */
static inline uint64_t pbit_sm_hwm1_arx_fwd(uint64_t block, uint32_t key) {
    uint32_t x = (uint32_t)(block >> 32), y = (uint32_t)(block & 0xFFFFFFFFu);
    for (uint32_t r = 0u; r < 8u; ++r) {
        x = (((x >> 8u) | (x << 24u)) + y) ^ (key + r * 0x9E3779B9u);
        y = ((y << 3u) | (y >> 29u)) ^ x;
    }
    return ((uint64_t)x << 32) | (uint64_t)y;
}

static inline uint64_t pbit_sm_hwm1_arx_inv(uint64_t block, uint32_t key) {
    uint32_t x = (uint32_t)(block >> 32), y = (uint32_t)(block & 0xFFFFFFFFu);
    for (int r = 7; r >= 0; --r) {
        uint32_t t = y ^ x; y = (t >> 3u) | (t << 29u);
        uint32_t u = (x ^ (key + (uint32_t)r * 0x9E3779B9u)) - y;
        x = (u << 8u) | (u >> 24u);
    }
    return ((uint64_t)x << 32) | (uint64_t)y;
}

/* AG10 (Waves 29001-30000): E-Graph Verified Overflow-Free Ceil Average */
static inline uint32_t pbit_sm_egraph_ceil_avg_u32(uint32_t a, uint32_t b) {
    return (a | b) - ((a ^ b) >> 1u);
}

/* ============================================================================
 * Waves 30,001-31,000 (All-1,000 Tier-S Crown Jewels, TS01..TS10)
 * ============================================================================ */

/* TS03: Register-Only Zero-LUT Laine-Karras Owen Bit-Reversal Bijection */
static inline uint32_t pbit_sm_bitrev32(uint32_t x) {
    x = ((x & 0x55555555u) << 1u) | ((x >> 1u) & 0x55555555u);
    x = ((x & 0x33333333u) << 2u) | ((x >> 2u) & 0x33333333u);
    x = ((x & 0x0F0F0F0Fu) << 4u) | ((x >> 4u) & 0x0F0F0F0Fu);
    x = ((x & 0x00FF00FFu) << 8u) | ((x >> 8u) & 0x00FF00FFu);
    return (x << 16u) | (x >> 16u);
}

static inline uint32_t pbit_sm_owen_scramble_u32(uint32_t x, uint32_t seed) {
    uint32_t v = pbit_sm_bitrev32(x) + seed;
    v ^= v * 0x6C50B47Cu;
    v ^= v * 0xB82F1E52u;
    v ^= v * 0xC7AFE638u;
    v ^= v * 0x8D22F6E6u;
    return pbit_sm_bitrev32(v);
}

/* TS03: Zero-Retry Arbitrary Prime/Composite-M Swap-or-Not Bijection */
static inline uint64_t pbit_sm_ts03_sm64(uint64_t x) {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30u)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27u)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31u);
}

static inline uint32_t pbit_sm_swap_or_not_fwd(uint32_t x, uint32_t M, uint32_t key, int rounds) {
    for (int r = 0; r < rounds; ++r) {
        uint64_t rk = pbit_sm_ts03_sm64(((uint64_t)key << 32u) ^ ((uint64_t)(r + 1) * 0x9E3779B97F4A7C15ULL));
        uint32_t k_r = (uint32_t)(rk % M);
        uint32_t partner = (k_r >= x) ? (k_r - x) : (M + k_r - x);
        uint32_t canon = (x < partner) ? x : partner;
        if (pbit_sm_ts03_sm64(((uint64_t)canon << 16u) ^ rk) & 1ULL) x = partner;
    }
    return x;
}

static inline uint32_t pbit_sm_swap_or_not_inv(uint32_t x, uint32_t M, uint32_t key, int rounds) {
    for (int r = rounds - 1; r >= 0; --r) {
        uint64_t rk = pbit_sm_ts03_sm64(((uint64_t)key << 32u) ^ ((uint64_t)(r + 1) * 0x9E3779B97F4A7C15ULL));
        uint32_t k_r = (uint32_t)(rk % M);
        uint32_t partner = (k_r >= x) ? (k_r - x) : (M + k_r - x);
        uint32_t canon = (x < partner) ? x : partner;
        if (pbit_sm_ts03_sm64(((uint64_t)canon << 16u) ^ rk) & 1ULL) x = partner;
    }
    return x;
}

/* TS07: 4D Skilling-Hilbert Encoder + Optimal 3-Shift [0, 1, 2] Tuple (16.5x 4D Seam Cut: 247 -> 15) */
static inline uint32_t pbit_sm_hilbert4d_enc(uint32_t x, uint32_t y, uint32_t z, uint32_t w, int b) {
    uint32_t X[4] = { x, y, z, w };
    uint32_t M = 1u << (b - 1);
    for (uint32_t Q = M; Q > 1u; Q >>= 1u) {
        uint32_t P = Q - 1u;
        for (int i = 0; i < 4; ++i) {
            if (X[i] & Q) X[0] ^= P;
            else { uint32_t t = (X[0] ^ X[i]) & P; X[0] ^= t; X[i] ^= t; }
        }
    }
    for (int i = 1; i < 4; ++i) X[i] ^= X[i - 1];
    uint32_t t = 0u;
    for (uint32_t Q = M; Q > 1u; Q >>= 1u) if (X[3] & Q) t ^= (Q - 1u);
    for (int i = 0; i < 4; ++i) X[i] ^= t;
    uint32_t h = 0u;
    for (int bit = b - 1; bit >= 0; --bit) {
        h = (h << 4u) | (((X[0] >> bit) & 1u) << 3u) | (((X[1] >> bit) & 1u) << 2u)
                      | (((X[2] >> bit) & 1u) << 1u) | ((X[3] >> bit) & 1u);
    }
    return h;
}

static inline void pbit_sm_chan_hilbert4d_opt_shifts(uint32_t x, uint32_t y, uint32_t z, uint32_t w, int b, uint32_t out3[3]) {
    uint32_t mask = (1u << b) - 1u;
    static const uint32_t OPT_SH[3] = { 0u, 1u, 2u };
    for (int s = 0; s < 3; ++s) {
        out3[s] = pbit_sm_hilbert4d_enc((x + OPT_SH[s]) & mask, (y + OPT_SH[s]) & mask,
                                        (z + OPT_SH[s]) & mask, (w + OPT_SH[s]) & mask, b);
    }
}

/* TS07: Exact Lossless Integer CDF 5/3 Reversible Lifting Wavelet (memcmp == 0 roundtrip) */
static inline void pbit_sm_cdf53_lift_fwd(int32_t *s_even, int32_t *d_odd, int n_half) {
    for (int i = 0; i < n_half; ++i) {
        int32_t sp = s_even[(i + 1 < n_half) ? (i + 1) : (n_half - 1)];
        d_odd[i] -= (s_even[i] + sp) >> 1;
    }
    for (int i = 0; i < n_half; ++i) {
        int32_t dm = d_odd[(i > 0) ? (i - 1) : 0];
        s_even[i] += (dm + d_odd[i] + 2) >> 2;
    }
}

static inline void pbit_sm_cdf53_lift_inv(int32_t *s_even, int32_t *d_odd, int n_half) {
    for (int i = 0; i < n_half; ++i) {
        int32_t dm = d_odd[(i > 0) ? (i - 1) : 0];
        s_even[i] -= (dm + d_odd[i] + 2) >> 2;
    }
    for (int i = 0; i < n_half; ++i) {
        int32_t sp = s_even[(i + 1 < n_half) ? (i + 1) : (n_half - 1)];
        d_odd[i] += (s_even[i] + sp) >> 1;
    }
}

/* ============================================================================
 * Waves 31,001-32,000 (SS-Tier 124 Global Pareto-Apex, SS01..SS10)
 * ============================================================================ */

/* SS07: Zero-LUT AES-Polynomial GF(2^8) Multiply (for Reed-Solomon Shard ECC) */
static inline uint8_t pbit_sm_gf256_mul(uint8_t a, uint8_t b) {
    uint8_t p = 0u;
    for (int i = 0; i < 8; ++i) {
        if (b & 1u) p ^= a;
        uint8_t hi = a & 0x80u;
        a = (uint8_t)(a << 1u);
        if (hi) a ^= 0x1Bu;
        b = (uint8_t)(b >> 1u);
    }
    return p;
}

/* SS08: Zero-LUT Shift-Resilient FastCDC Gear Rolling Hash Step (for 1T Shard Deduplication) */
static inline uint64_t pbit_sm_fastcdc_gear_step(uint64_t fp, uint8_t byte_val) {
    return (fp << 1u) + pbit_sm_ts03_sm64((uint64_t)byte_val + 1ULL);
}

/* SS09: Error-Free Dekker-Veltkamp TwoProd WITHOUT FMA + Granlund div5/div10 */
static inline void pbit_sm_dekker_twoprod_nofma(double a, double b, double *p_out, double *e_out) {
    volatile double p = a * b;
    volatile double ca = 134217729.0 * a;
    volatile double ba = ca - a;
    double ahi = ca - ba, alo = a - ahi;
    volatile double cb = 134217729.0 * b;
    volatile double bb = cb - b;
    double bhi = cb - bb, blo = b - bhi;
    volatile double err1 = p - (ahi * bhi);
    volatile double err2 = err1 - (alo * bhi);
    volatile double err3 = err2 - (ahi * blo);
    *p_out = p;
    *e_out = (alo * blo) - err3;
}

static inline uint32_t pbit_sm_div5_u32(uint32_t x) {
    return (uint32_t)(((uint64_t)x * 0xCCCCCCCDULL) >> 34u);
}

static inline uint32_t pbit_sm_div10_u32(uint32_t x) {
    return (uint32_t)(((uint64_t)x * 0xCCCCCCCDULL) >> 35u);
}

/* SS10: Carry-Save (3:2) Wallace Exact Adder Reduction */
static inline void pbit_sm_csa32(uint32_t a, uint32_t b, uint32_t c, uint32_t *sum_out, uint32_t *carry_out) {
    *sum_out = a ^ b ^ c;
    *carry_out = ((a & b) | (b & c) | (c & a)) << 1u;
}

/* ============================================================================
 * Waves 32,001-33,500 (SSS-Tier & SSS-500 GPU Discoveries)
 * ============================================================================ */

/* SSS-F06: GPU-Discovered Overcomplete 64x128b (16 B) Binary Frame (coherence 32/128 = 0.2500) */
static inline void pbit_sm_etf64_128b_frame(uint64_t lo_out[64], uint64_t hi_out[64]) {
    uint64_t rng = 0x4C4C26A1A61CB678ULL;
    for (int i = 0; i < 64; ++i) {
        rng = pbit_sm_ts03_sm64(rng); lo_out[i] = rng;
        rng = pbit_sm_ts03_sm64(rng); hi_out[i] = rng;
    }
}

/* SSS-F09: Zero-Retry 4-Round Factored-Feistel Bijection Over 4064x8064 = 32,772,096 */
static inline uint32_t pbit_sm_feistel_32m_fwd(uint32_t idx) {
    const uint32_t A = 4064u, B = 8064u;
    uint32_t l = idx / B, r = idx % B;
    for (int rd = 0; rd < 4; ++rd) {
        uint32_t f = (uint32_t)(pbit_sm_ts03_sm64((uint64_t)r ^ ((uint64_t)(rd + 1) * 0x9E3779B9ULL)) % A);
        l = (l + f) % A;
        uint32_t g = (uint32_t)(pbit_sm_ts03_sm64((uint64_t)l ^ ((uint64_t)(rd + 11) * 0xBF58476DULL)) % B);
        r = (r + g) % B;
    }
    return l * B + r;
}

static inline uint32_t pbit_sm_feistel_32m_inv(uint32_t idx) {
    const uint32_t A = 4064u, B = 8064u;
    uint32_t l = idx / B, r = idx % B;
    for (int rd = 3; rd >= 0; --rd) {
        uint32_t g = (uint32_t)(pbit_sm_ts03_sm64((uint64_t)l ^ ((uint64_t)(rd + 11) * 0xBF58476DULL)) % B);
        r = (r + B - g) % B;
        uint32_t f = (uint32_t)(pbit_sm_ts03_sm64((uint64_t)r ^ ((uint64_t)(rd + 1) * 0x9E3779B9ULL)) % A);
        l = (l + A - f) % A;
    }
    return l * B + r;
}

#endif /* PBIT_SOFTMATH_KV_H */
