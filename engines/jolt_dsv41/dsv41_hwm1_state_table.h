#ifndef DSV41_HWM1_STATE_TABLE_H
#define DSV41_HWM1_STATE_TABLE_H

/*
 * dsv41_hwm1_state_table.h — Pure-Softspace / Pure-Softerspace
 * 1-Byte Highwayman Expert State Table (15.0 KiB L1d), HWM1-OP1 Custom Opcode
 * Codec, Dual-Side AR(2) Predictive Wire Seam, 3-Tier Roofline Arena Controller
 * (RTX 2080 8 GiB sm_75 + 32 GiB RAM), and DSV41WP2 N4-Centroid + N2-Delta ABI.
 *
 * Strictly Clause-6 POD-only C11 / CUDA shared header (zero C++ STL).
 * Compile-time _Static_assert locked to L1d (<= 16,384 B) and 4 KiB O_DIRECT alignment.
 */

#include <stdint.h>
#include <stddef.h>
#include <string.h>

#include "dsv41_warmpack.h"

#ifdef __cplusplus
#define DSV41_STATIC_ASSERT(c, m) static_assert((c), m)
extern "C" {
#else
#define DSV41_STATIC_ASSERT(c, m) _Static_assert((c), m)
#endif

#ifdef __CUDACC__
#define DSV41_HD __host__ __device__ __forceinline__
#else
#define DSV41_HD static inline
#endif

/* ============================================================================
 * 1. 1-Byte Per-Expert Highwayman State Table (40 x 384 = 15,360 B = 15.0 KiB)
 *    Fits 100% inside a single CPU core's 32 KiB L1d AND GPU L1/shared memory!
 * ============================================================================ */

#define DSV41_TOTAL_EXPERTS      (DSV41_NUM_LAYERS * DSV41_NUM_EXPERTS) /* 15,360 */
#define DSV41_ODIRECT_ALIGN      4096U

/* bits [1:0] Residency Tier */
#define DSV41_TIER_NVME_COLD     0U
#define DSV41_TIER_RAM_HOT_LRU   1U
#define DSV41_TIER_VRAM_VAULT    2U
#define DSV41_TIER_INFLIGHT_DMA  3U

/* bits [3:2] N3a Activity Trit */
#define DSV41_N3A_COLD_EVICT     0U
#define DSV41_N3A_STEADY         1U
#define DSV41_N3A_HOT_PROMOTE    2U
#define DSV41_N3A_PINNED_LOCKED  3U

/* bits [5:4] N4 Precision Depth */
#define DSV41_N4_DEPTH1_Q2SS     0U
#define DSV41_N4_DEPTH1_N2_DELTA 1U
#define DSV41_N4_DEPTH2_MXFP4    2U
#define DSV41_N4_FINALIST        3U

/* bits [7:6] Highwayman Bus Route (ss_tunnel_decide_bus) */
#define DSV41_ROUTE_GPU_BATCH    0U /* SS_BUS_TUNNEL_T_N4 (B >= 4 or VRAM) */
#define DSV41_ROUTE_CPU_LOCAL    1U /* SS_BUS_STAY_LOCAL_CPU (B <= 3 RAM -> 20 KiB act) */
#define DSV41_ROUTE_PREFETCH     2U /* L+1 async io_uring O_DIRECT lookahead */
#define DSV41_ROUTE_VACUUM_SKIP  3U /* N3a 0B prune / Pass-2 Prism 0B bypass */

DSV41_HD uint8_t dsv41_state_pack(uint32_t tier, uint32_t n3a, uint32_t n4, uint32_t route) {
    return (uint8_t)((tier & 3U) | ((n3a & 3U) << 2) | ((n4 & 3U) << 4) | ((route & 3U) << 6));
}
DSV41_HD uint32_t dsv41_state_tier(uint8_t s)  { return (uint32_t)(s & 3U); }
DSV41_HD uint32_t dsv41_state_n3a(uint8_t s)   { return (uint32_t)((s >> 2) & 3U); }
DSV41_HD uint32_t dsv41_state_n4(uint8_t s)    { return (uint32_t)((s >> 4) & 3U); }
DSV41_HD uint32_t dsv41_state_route(uint8_t s) { return (uint32_t)((s >> 6) & 3U); }

typedef struct __attribute__((aligned(64))) {
    uint8_t  state[DSV41_NUM_LAYERS][DSV41_NUM_EXPERTS]; /* 15,360 B (15.0 KiB) */
    uint64_t epoch;
    uint32_t vram_count;
    uint32_t ram_count;
    uint32_t nvme_count;
    uint32_t prism_bypass_hits;
    uint32_t cpu_local_dispatches;
    uint32_t gpu_batch_dispatches;
    uint32_t state_table_mac32;
    uint32_t reserved[10];
} Dsv41Hwm1ExpertTable;

DSV41_STATIC_ASSERT(sizeof(Dsv41Hwm1ExpertTable) <= 16384,
                    "AP-1 violation: 1-byte Highwayman Expert State Table must fit <= 16 KiB L1d");

/* ============================================================================
 * 2. 1-Byte Custom Highwayman Opcode State Table (HWM1-OP1, 15 B Wire Header)
 *    Bit-compatible with Plato/Morpheus MERLIN_OPCODE (0x01..0x0A, 0x10..0x22)
 * ============================================================================ */

#define HWM1_OP_MAGIC_U32        0x314D5748U /* "HWM1" LE */
#define HWM1_DAAT_SEP_U32        0x54414144U /* "DAAT" LE */
#define HWM1_OP_HDR_BYTES        15U

#define HWM1_OP_DEEPEN           0x01U
#define HWM1_OP_RETRY            0x02U
#define HWM1_OP_SPLIT            0x03U
#define HWM1_OP_STOP             0x04U
#define HWM1_OP_TUNNEL_N2        0x05U /* Apply sparse N2 XOR expert delta */
#define HWM1_OP_TUNNEL_N4        0x06U /* Promote Depth-2 exact MXFP4 finalist */
#define HWM1_OP_BUS_STAY_LOCAL   0x07U /* Execute RAM-hot B<=3 expert on CPU */
#define HWM1_OP_FUNNEL_TOPK      0x08U /* Deduplicated SoftSpec/dspark wave dispatch */
#define HWM1_OP_N5_UNWIND        0x09U /* Involutory XOR KV rollback (memcmp == 0) */
#define HWM1_OP_QUOTIENT_COMMIT  0x0AU /* Da'at-20 4B scalar commit (0 B PCIe logits) */
#define HWM1_OP_N3A_VACUUM_SKIP  0x16U /* 0 B branch prune */
#define HWM1_OP_NVME_PREFETCH_L1 0x20U /* Enqueue L+1 io_uring O_DIRECT lookahead */
#define HWM1_OP_PRISM_BYPASS_HIT 0x21U /* Pass-2 Prism 0 B storage bypass hit */
#define HWM1_OP_STATE_BYTE_SYNC  0x22U /* Dual-side 1-byte state table delta sync */

typedef struct __attribute__((packed)) {
    uint32_t magic;       /* [0..3]   "HWM1" */
    uint8_t  opcode;      /* [4]      1-byte custom opcode */
    uint16_t payload_len; /* [5..6]   payload bytes */
    uint32_t daat_sep;    /* [7..10]  "DAAT" */
    uint32_t mac32;       /* [11..14] IMP-3 keyed ARX MAC32 over header + payload */
} Hwm1Op1Header15;

DSV41_STATIC_ASSERT(sizeof(Hwm1Op1Header15) == 15, "Hwm1Op1Header15 must be exactly 15 B");

/* Compact 8 B register/doorbell op-word for zero-overhead inner-loop dispatch */
typedef struct {
    uint8_t  opcode;      /* 1-byte HWM1-OP1 */
    uint8_t  layer_id;    /* 0..39 */
    uint16_t expert_id;   /* 0..383 */
    uint8_t  state_byte;  /* 1-byte expert_state[L][E] */
    uint8_t  batch_hits;  /* tokens in wave using this expert (1..64) */
    uint16_t cache_slot;  /* slot in VRAM Vault or RAM LRU */
} Hwm1OpDispatch8;

DSV41_STATIC_ASSERT(sizeof(Hwm1OpDispatch8) == 8, "Hwm1OpDispatch8 must be 8 B");

static inline uint32_t hwm1_op1_compute_mac32(const Hwm1Op1Header15 *h,
                                              const uint8_t *payload,
                                              uint64_t key_u64) {
    uint32_t acc = dsv41_mac32_step((uint32_t)(key_u64 & 0xFFFFFFFFULL),
                                    (uint32_t)(key_u64 >> 32));
    acc = dsv41_mac32_step(acc, h->magic);
    acc = dsv41_mac32_step(acc, ((uint32_t)h->opcode) | ((uint32_t)h->payload_len << 8));
    acc = dsv41_mac32_step(acc, h->daat_sep);
    uint16_t plen = h->payload_len;
    for (uint16_t i = 0; i < plen; i++) {
        acc = dsv41_mac32_step(acc, ((uint32_t)payload[i] << 16) ^ (uint32_t)(i * 2654435761U));
    }
    return acc ^ 0xA55A1337U;
}

static inline void hwm1_op1_seal(Hwm1Op1Header15 *h, uint8_t opcode,
                                 const uint8_t *payload, uint16_t payload_len,
                                 uint64_t key_u64) {
    h->magic       = HWM1_OP_MAGIC_U32;
    h->opcode      = opcode;
    h->payload_len = payload_len;
    h->daat_sep    = HWM1_DAAT_SEP_U32;
    h->mac32       = 0U;
    h->mac32       = hwm1_op1_compute_mac32(h, payload, key_u64);
}

static inline int hwm1_op1_verify_bounded(const Hwm1Op1Header15 *h,
                                          const uint8_t *payload,
                                          uint16_t max_payload_len,
                                          uint64_t key_u64) {
    if (h->magic != HWM1_OP_MAGIC_U32 || h->daat_sep != HWM1_DAAT_SEP_U32) return 0;
    if (h->payload_len > max_payload_len) return 0;
    uint32_t exp = hwm1_op1_compute_mac32(h, payload, key_u64);
    uint32_t diff = h->mac32 ^ exp;
    return (diff == 0U) ? 1 : 0;
}

static inline int hwm1_op1_verify(const Hwm1Op1Header15 *h,
                                  const uint8_t *payload,
                                  uint64_t key_u64) {
    return hwm1_op1_verify_bounded(h, payload, 256U, key_u64);
}

/* ============================================================================
 * 3. Dual-Side Predictive HWM1 AR(2) Exact Lossless Residual Coding (Wave 116)
 *    Used on CPU<->GPU routing & state-table delta sync seams
 * ============================================================================ */

static inline size_t hwm1_ar2_encode_i16(const int16_t *in, uint32_t n,
                                         uint8_t *out, size_t out_cap) {
    size_t pos = 0;
    int32_t p1 = 0, p2 = 0;
    for (uint32_t i = 0; i < n; i++) {
        int32_t pred = (i >= 2U) ? (2 * p1 - p2) : ((i == 1U) ? p1 : 0);
        int32_t r = (int32_t)in[i] - pred;
        /* ZigZag + 1-byte fast path for |r| <= 63 (matches AR(2) wire cut) */
        uint32_t zz = (uint32_t)((r << 1) ^ (r >> 31));
        if (zz < 128U) {
            if (pos + 1 > out_cap) return 0;
            out[pos++] = (uint8_t)zz;
        } else {
            if (pos + 3 > out_cap) return 0;
            out[pos++] = (uint8_t)(0x80U | (zz & 0x7FU));
            out[pos++] = (uint8_t)((zz >> 7) & 0xFFU);
            out[pos++] = (uint8_t)((zz >> 15) & 0xFFU);
        }
        p2 = p1;
        p1 = (int32_t)in[i];
    }
    return pos;
}

static inline int hwm1_ar2_decode_i16(const uint8_t *in, size_t in_len,
                                      int16_t *out, uint32_t n) {
    size_t pos = 0;
    int32_t p1 = 0, p2 = 0;
    for (uint32_t i = 0; i < n; i++) {
        if (pos >= in_len) return -1;
        uint32_t zz = 0;
        uint8_t b0 = in[pos++];
        if ((b0 & 0x80U) == 0U) {
            zz = (uint32_t)b0;
        } else {
            if (pos + 2 > in_len) return -1;
            uint32_t b1 = in[pos++];
            uint32_t b2 = in[pos++];
            zz = ((uint32_t)(b0 & 0x7FU)) | (b1 << 7) | (b2 << 15);
        }
        int32_t r = (int32_t)((zz >> 1) ^ (~(zz & 1U) + 1U));
        int32_t pred = (i >= 2U) ? (2 * p1 - p2) : ((i == 1U) ? p1 : 0);
        int32_t val = pred + r;
        out[i] = (int16_t)val;
        p2 = p1;
        p1 = val;
    }
    return (pos == in_len) ? 0 : -2;
}

/* ============================================================================
 * 4. DSV41WP2 Format: 4 KiB-Aligned N4 Layer Centroid + N2 Sparse Expert Delta
 *    + 1.75 bpw Ultra Depth-1 (Cuts cold NVMe expert read ~2x: 8.96 -> ~4.5 MiB)
 * ============================================================================ */

#define DSV41_MAGIC_WP2          0x32505734565344ULL /* "DSV4WP2\0" */
#define DSV41_Q175_BLK_W         256U
#define DSV41_Q175_BLK_B         56U  /* 1.75 bpw IQ1_M-compatible: 2B scale + 54B packed */
#define DSV41_N2_DELTA_SUPERBLK  256U /* Sparse N2 block granularity */

/* Exact byte sizes for 5120x2304 expert (gate + up + down) */
#define DSV41_EXP_Q2SS_BYTES     9400320ULL  /* 8.96 MiB (2.125 bpw) */
#define DSV41_EXP_Q175_BYTES     7741440ULL  /* 7.38 MiB (1.750 bpw) */
#define DSV41_EXP_MXFP4_BYTES    18800640ULL /* 17.93 MiB (Depth-2 exact) */
/* Aligned 4 KiB extent sizes for O_DIRECT io_uring zero-copy DMA */
#define DSV41_ALIGN_4K(x)        (((uint64_t)(x) + 4095ULL) & ~4095ULL)
#define DSV41_EXP_Q2SS_EXTENT    DSV41_ALIGN_4K(DSV41_EXP_Q2SS_BYTES)  /* 9,400,320 B (exact 4K!) */
#define DSV41_EXP_Q175_EXTENT    DSV41_ALIGN_4K(DSV41_EXP_Q175_BYTES)  /* 7,741,440 B (exact 4K!) */
#define DSV41_EXP_N2DELTA_EXTENT 4718592ULL  /* 4.50 MiB (1152 x 4 KiB): 50% N2 sparse delta */
#define DSV41_EXP_N2ADAPT_EXTENT 2621440ULL  /* 2.50 MiB (640 x 4 KiB): N3a 3-trit adaptive N2 + pbit delta */
#define DSV41_EXP_Q2LM_EXTENT    8888320ULL  /* 8.48 MiB (2170 x 4 KiB): Phase 9 2-bit Lloyd-Max __dp4a() expert */
DSV41_STATIC_ASSERT((DSV41_EXP_Q2LM_EXTENT % 4096ULL) == 0ULL,
                    "Q2LM expert extent must be exact 4 KiB O_DIRECT aligned");

/* Exact single-source-of-truth POD layout inside 2.50 MiB (2,621,440 B) format_kind=2 N3a expert */
#define DSV41_N3A_MAT_BLKS       46080U      /* 2304*(5120/256) = 5120*(2304/256) = 46,080 blocks/matrix */
#define DSV41_N3A_TOTAL_BLKS     138240U     /* 3 * 46,080 blocks across w1, w3, w2 */
#define DSV41_N3A_U36_BLK_B      54U         /* 2B FP16 scale + 52B 5-trits/byte (260 >= 256 weights) */
#define DSV41_N3A_Q2_BLK_B       68U         /* 2B FP16 min + 2B FP16 scale + 64B 2-bit packed */
#define DSV41_N3A_U36_PER_MAT    6912U       /* 15.0% ternary U36 blocks per matrix (20,736 total) */
#define DSV41_N3A_Q2_PER_MAT     5760U       /* 12.5% Q2_SS high-energy blocks per matrix (17,280 total) */
#define DSV41_N3A_OFF_TRITS      64U         /* 34,560 B (2 bits/block) */
#define DSV41_N3A_OFF_SLOTS      34624U      /* 276,480 B (uint16_t O(1) slot map, 64B-aligned) */
#define DSV41_N3A_OFF_U36        311104U     /* 1,119,744 B (20,736 x 54 B, 64B-aligned) */
#define DSV41_N3A_OFF_Q2         1430848U    /* 1,175,040 B (17,280 x 68 B, 64B-aligned; end 2,605,888 <= 2,621,440) */
#define DSV41_N3A_TOTAL_USED     (DSV41_N3A_OFF_Q2 + (3U * DSV41_N3A_Q2_PER_MAT * DSV41_N3A_Q2_BLK_B))
DSV41_STATIC_ASSERT(DSV41_N3A_TOTAL_USED <= DSV41_EXP_N2ADAPT_EXTENT,
                    "2.50 MiB N3a adaptive expert layout must fit strictly within 640 x 4096 B");

/* 48-bit pbit 3D Hilbert-Zeckendorf block coordinate for adaptive N2 sparse indexing */
DSV41_HD uint32_t dsv41_pbit_morton3d(uint32_t x, uint32_t y, uint32_t z) {
    x = (x | (x << 8)) & 0x000F000FU;
    x = (x | (x << 4)) & 0x00C300C3U;
    x = (x | (x << 2)) & 0x00490049U;
    y = (y | (y << 8)) & 0x000F000FU;
    y = (y | (y << 4)) & 0x00C300C3U;
    y = (y | (y << 2)) & 0x00490049U;
    z = (z | (z << 8)) & 0x000F000FU;
    z = (z | (z << 4)) & 0x00C300C3U;
    z = (z | (z << 2)) & 0x00490049U;
    return x | (y << 1) | (z << 2);
}

#define DSV41_MAGIC_WP2_V5       0x3556325057345344ULL /* "DS4WP2V5" */
#define DSV41_V5_FLAG_EMBED      (1U << 0)
#define DSV41_V5_FLAG_BACKBONE   (1U << 1)
#define DSV41_V5_FLAG_ROUTED     (1U << 2)
#define DSV41_V5_FLAG_LM_HEAD    (1U << 3)
#define DSV41_V5_FLAG_MTP3       (1U << 4)
#define DSV41_V5_FLAG_MXFP4_REAL (1U << 5)

typedef struct __attribute__((aligned(8))) {
    uint64_t v5_magic;                   /* DSV41_MAGIC_WP2_V5 */
    uint32_t vocab_size;                 /* 129280 (DSV4.1) or 248320 (Qwen4) */
    uint32_t hidden_dim;                 /* 5120 or 2048 */
    uint32_t inter_dim;                  /* 2304 or 512 */
    uint32_t kv_dim;                     /* 512 */
    uint32_t q_lora_dim;                 /* 1280 */
    uint32_t n_packed_layers;            /* 1..40 */
    uint32_t n_packed_experts_per_layer; /* 1..384 */
    uint32_t embed_rows_packed;          /* <= vocab_size (real FP16 embed rows) */
    uint32_t lm_head_chunks;             /* 32 for full 129,280 vocab (4,096 rows/chunk) */
    uint32_t lm_head_chunk_rows;         /* 4096 */
    uint32_t mtp_heads_packed;           /* 3 */
    uint32_t v5_flags;                   /* DSV41_V5_FLAG_* bitmask */
    uint64_t embed_offset;               /* 4 KiB-aligned real FP16 embed.weight */
    uint64_t embed_bytes;
    uint64_t backbone_offset;            /* 4 KiB-aligned per-layer real backbone slabs */
    uint64_t backbone_layer_stride;      /* 4 KiB-aligned stride per packed layer */
    uint64_t final_norm_offset;          /* 4 KiB-aligned final norm.weight (FP32) */
    uint64_t lm_head_offset;             /* 4 KiB-aligned distinct Q8+scale lm_head chunks */
    uint64_t lm_head_chunk_stride;       /* 4 KiB-aligned stride per 4,096-row chunk */
    uint64_t mtp_offset;                 /* 4 KiB-aligned real mtp.0..2 projection weights */
    uint64_t mtp_bytes;
    uint64_t routed_real_offset;         /* 4 KiB-aligned real routed experts slab */
    uint64_t routed_real_stride;         /* 4 KiB-aligned stride per real routed expert */
    uint64_t engram_offset;              /* 4 KiB-aligned Engram L1/L14 metadata slab */
    uint32_t v5_dir_mac32;               /* IMP-3 keyed MAC32 over v5 section directory */
    uint32_t v5_pad;
} Dsv41Wp2V5SectionDir;

DSV41_STATIC_ASSERT(sizeof(Dsv41Wp2V5SectionDir) == 160,
                    "Dsv41Wp2V5SectionDir must be exact 160 B POD");

typedef struct __attribute__((aligned(64))) {
    uint32_t layer_id;
    uint32_t hidden_dim;
    uint32_t inter_dim;
    uint32_t kv_dim;
    uint32_t q_lora_dim;
    uint32_t num_experts;
    uint32_t layer_mac32;
    uint32_t flags;
    /* Relative byte offsets inside this layer's 4 KiB-aligned backbone slab */
    uint32_t off_hc_attn_scale; /* 3 x F32 */
    uint32_t off_hc_attn_base;  /* 24 x F32 */
    uint32_t off_hc_ffn_scale;  /* 3 x F32 */
    uint32_t off_hc_ffn_base;   /* 24 x F32 */
    uint32_t off_attn_sink;     /* 64 x F32 */
    uint32_t off_attn_norm;     /* H x F32 */
    uint32_t off_kv_norm;       /* kv_dim x F32 */
    uint32_t off_q_norm;        /* q_lora_dim x F32 */
    uint32_t off_ffn_norm;      /* H x F32 */
    uint32_t off_wkv_q8;        /* kv_dim x H int8 */
    uint32_t off_wkv_sc;        /* kv_dim x F32 */
    uint32_t off_wqa_q8;        /* q_lora_dim x H int8 */
    uint32_t off_wqa_sc;        /* q_lora_dim x F32 */
    uint32_t off_wqb_q8;        /* kv_dim x q_lora_dim int8 (head-0 CSA2) */
    uint32_t off_wqb_sc;        /* kv_dim x F32 */
    uint32_t off_wob_q8;        /* H x kv_dim int8 (active head-0 wo_b cols) */
    uint32_t off_wob_sc;        /* H x F32 */
    uint32_t off_gate_w_f16;    /* num_experts x H uint16_t FP16 */
    uint32_t off_gate_bias;     /* num_experts x F32 */
    uint32_t off_sh_w1_q8;      /* inter_dim x H int8 */
    uint32_t off_sh_w1_sc;      /* inter_dim x F32 */
    uint32_t off_sh_w3_q8;      /* inter_dim x H int8 */
    uint32_t off_sh_w3_sc;      /* inter_dim x F32 */
    uint32_t off_sh_w2_q8;      /* H x inter_dim int8 */
    uint32_t off_sh_w2_sc;      /* H x F32 */
    uint32_t off_l1_gate_i4;    /* num_experts x (H/2) uint8_t INT4 lookahead */
    uint32_t off_l1_gate_sc;    /* num_experts x F32 */
    uint32_t total_layer_bytes;
    uint32_t pad0[12];
    /* Maps logical expert_id [0..383] -> packed slot index in routed_real slab (0xFFFF = absent) */
    uint16_t expert_slot_map[384];
} Dsv41Wp2V5LayerHeader;

DSV41_STATIC_ASSERT(sizeof(Dsv41Wp2V5LayerHeader) == 960,
                    "Dsv41Wp2V5LayerHeader must be exact 960 B POD");

typedef struct __attribute__((aligned(64))) {
    uint32_t magic;       /* 0x45585035U ("EXP5") */
    uint32_t layer_id;
    uint32_t expert_id;
    uint32_t hidden_dim;
    uint32_t inter_dim;
    uint32_t format_kind; /* 1 = exact OCP MXFP4 split (w1,w3,w2 nibbles+UE8M0), 2 = N3a adaptive */
    uint32_t off_w1_w;
    uint32_t off_w1_sc;
    uint32_t off_w3_w;
    uint32_t off_w3_sc;
    uint32_t off_w2_w;
    uint32_t off_w2_sc;
    uint32_t extent_mac32;
    uint32_t pad[3];
} Dsv41Wp2V5ExpertHeader;

DSV41_STATIC_ASSERT(sizeof(Dsv41Wp2V5ExpertHeader) == 64,
                    "Dsv41Wp2V5ExpertHeader must be exact 64 B cache-line POD");

static inline uint32_t dsv41_wp2_v5_dir_mac32(const Dsv41Wp2V5SectionDir *d) {
    uint32_t acc = dsv41_mac32_step((uint32_t)(d->v5_magic & 0xFFFFFFFFULL),
                                    (uint32_t)(d->v5_magic >> 32));
    acc = dsv41_mac32_step(acc, d->vocab_size ^ (d->hidden_dim << 16));
    acc = dsv41_mac32_step(acc, d->n_packed_layers ^ (d->n_packed_experts_per_layer << 16));
    acc = dsv41_mac32_step(acc, d->lm_head_chunks ^ (d->v5_flags << 16));
    acc = dsv41_mac32_step(acc, (uint32_t)(d->embed_offset ^ d->backbone_offset));
    acc = dsv41_mac32_step(acc, (uint32_t)(d->lm_head_offset ^ d->routed_real_offset));
    acc = dsv41_mac32_step(acc, (uint32_t)(d->final_norm_offset ^ d->mtp_offset));
    return acc ^ 0x56354D41U;
}

#define DSV41_MAGIC_WP2_P8       0x3850325057345344ULL /* "DS4WP2P8" */
#define DSV41_P8_FLAG_N3A_EXP    (1U << 0)
#define DSV41_P8_FLAG_MHA64      (1U << 1)
#define DSV41_P8_FLAG_ENGRAM     (1U << 2)
#define DSV41_P8_FLAG_FUNNEL_LM  (1U << 3)
#define DSV41_P8_FLAG_QWEN4_REAL (1U << 4)
#define DSV41_P8_FLAG_Q2LM_EXP   (1U << 5) /* Phase 9 Win #2: 2-bit Lloyd-Max __dp4a() experts */
#define DSV41_P8_FLAG_MHA64_Q4   (1U << 6) /* Phase 9 Win #2: Compact 56 MiB INT4 64-head MHA64 */

typedef struct __attribute__((aligned(8))) {
    uint64_t ext_magic;            /* DSV41_MAGIC_WP2_P8 */
    uint32_t p8_flags;             /* DSV41_P8_FLAG_* bitmask */
    uint32_t expert_fmt;           /* 1=MXFP4 (18.8 MiB), 2=N3a (2.50 MiB), 3=Qwen4 Q8 */
    uint32_t mha_num_heads;        /* 1 or 64 */
    uint32_t funnel_k_finalists;   /* 1024 (2-bit Lloyd-Max Merlin Funnel Scout!) */
    uint64_t n4_centroid_offset;   /* 4 KiB-aligned per-layer real N4 Q2_SS centroids */
    uint64_t n4_centroid_stride;
    uint64_t mha64_offset;         /* 4 KiB-aligned 64-head wq_b + wo_a + wo_b Q8 slabs */
    uint64_t mha64_layer_stride;
    uint64_t funnel_scout_offset;  /* 4 KiB-aligned 2-bit Lloyd-Max head.weight scout */
    uint64_t funnel_scout_bytes;
    uint64_t qwen4_layer_offset;   /* 4 KiB-aligned real Qwen4-35B-A3B layer slabs */
    uint64_t qwen4_layer_stride;
    uint32_t ext_mac32;            /* IMP-3 keyed MAC32 over Phase 8 extension */
    uint32_t ext_pad;
} Dsv41Wp2V5Phase8Ext;

DSV41_STATIC_ASSERT(sizeof(Dsv41Wp2V5Phase8Ext) == 96,
                    "Dsv41Wp2V5Phase8Ext must be exact 96 B POD");

static inline uint32_t dsv41_wp2_p8_ext_mac32(const Dsv41Wp2V5Phase8Ext *e) {
    uint32_t acc = dsv41_mac32_step((uint32_t)(e->ext_magic & 0xFFFFFFFFULL),
                                    (uint32_t)(e->ext_magic >> 32));
    acc = dsv41_mac32_step(acc, e->p8_flags ^ (e->expert_fmt << 8) ^ (e->mha_num_heads << 16));
    acc = dsv41_mac32_step(acc, (uint32_t)(e->n4_centroid_offset ^ e->mha64_offset));
    acc = dsv41_mac32_step(acc, (uint32_t)(e->funnel_scout_offset ^ e->qwen4_layer_offset));
    return acc ^ 0x50384D41U;
}

/* Exact 64 B POD Header for Phase 8 Win #3 Full 64-Head CSA2/MLA Layer Slab */
typedef struct __attribute__((aligned(64))) {
    uint32_t magic;            /* 0x4D484136U ("MHA6") */
    uint32_t layer_id;
    uint32_t num_heads;        /* 64 */
    uint32_t kv_dim;           /* 512 */
    uint32_t q_lora_dim;       /* 1280 */
    uint32_t hidden_dim;       /* 5120 */
    uint32_t off_wqb_full_q8;  /* 32768 x 1280 int8 (40.0 MiB) */
    uint32_t off_wqb_full_sc;  /* 32768 x F32 */
    uint32_t off_woa_q8;       /* 8192 x 4096 int8 (32.0 MiB) */
    uint32_t off_woa_sc;       /* 8192 x F32 */
    uint32_t off_wob_full_q8;  /* 5120 x 8192 int8 (40.0 MiB) */
    uint32_t off_wob_full_sc;  /* 5120 x F32 */
    uint32_t off_engram_k;     /* 4 x 5120 F32 (80 KiB) */
    uint32_t off_engram_q;     /* 4 x 5120 F32 (80 KiB) */
    uint32_t mha64_mac32;
    uint32_t total_bytes;
} Dsv41Wp2V5Mha64Header;

DSV41_STATIC_ASSERT(sizeof(Dsv41Wp2V5Mha64Header) == 64,
                    "Dsv41Wp2V5Mha64Header must be exact 64 B cache-line POD");

/* Exact 64 B POD Header for Wave DS-S3 Block-32 Q4 64-Head MHA64 Layer Slab (63.0 MiB/layer -> 2.46 GiB 40L!) */
typedef struct __attribute__((aligned(64))) {
    uint32_t magic;            /* 0x3441484DU ("MHA4") */
    uint32_t layer_id;
    uint32_t num_heads;        /* 64 */
    uint32_t kv_dim;           /* 512 */
    uint32_t q_lora_dim;       /* 1280 */
    uint32_t hidden_dim;       /* 5120 */
    uint32_t off_wqb_q4;       /* 32768 x 640 uint8 (20.0 MiB) */
    uint32_t off_wqb_sc;       /* 32768 x 40 uint16 FP16 (2.5 MiB) */
    uint32_t off_woa_q4;       /* 8192 x 2048 uint8 (16.0 MiB) */
    uint32_t off_woa_sc;       /* 8192 x 128 uint16 FP16 (2.0 MiB) */
    uint32_t off_wob_q4;       /* 5120 x 4096 uint8 (20.0 MiB) */
    uint32_t off_wob_sc;       /* 5120 x 256 uint16 FP16 (2.5 MiB) */
    uint32_t q4_group_size;    /* 32 */
    uint32_t reserved0;
    uint32_t mha4_mac32;
    uint32_t total_bytes;      /* 66,060,352 B exact (63.000 MiB) */
} Dsv41Mha64Q4Header;

DSV41_STATIC_ASSERT(sizeof(Dsv41Mha64Q4Header) == 64,
                    "Dsv41Mha64Q4Header must be exact 64 B cache-line POD");

/* Exact 640 B POD Header for Phase 8 Win #4 Real Qwen4-35B-A3B Layer Slab */
typedef struct __attribute__((aligned(64))) {
    uint32_t magic;            /* 0x51573435U ("QW45") */
    uint32_t layer_id;
    uint32_t hidden_dim;       /* 2048 */
    uint32_t inter_dim;        /* 512 */
    uint32_t num_experts;      /* 256 */
    uint32_t top_k;            /* 8 */
    uint32_t epl_packed;       /* 1..256 packed experts in this layer slab */
    uint32_t off_in_qkv_q8;    /* 8192 x 2048 int8 (16.0 MiB) */
    uint32_t off_in_qkv_sc;    /* 8192 x F32 */
    uint32_t off_in_z_q8;      /* 4096 x 2048 int8 (8.0 MiB) */
    uint32_t off_in_z_sc;      /* 4096 x F32 */
    uint32_t off_out_proj_q8;  /* 2048 x 4096 int8 (8.0 MiB) */
    uint32_t off_out_proj_sc;  /* 2048 x F32 */
    uint32_t off_in_a_f32;     /* 32 x 2048 F32 */
    uint32_t off_in_b_f32;     /* 32 x 2048 F32 */
    uint32_t off_a_log_f32;    /* 32 F32 */
    uint32_t off_dt_bias_f32;  /* 32 F32 */
    uint32_t off_conv1d_f32;   /* 8192 x 4 F32 */
    uint32_t off_la_norm_f32;  /* 128 F32 */
    uint32_t off_gate_w_f16;   /* 256 x 2048 FP16 (1.0 MiB) */
    uint32_t off_sh_gate_q8;   /* 512 x 2048 int8 */
    uint32_t off_sh_gate_sc;   /* 512 F32 */
    uint32_t off_sh_up_q8;     /* 512 x 2048 int8 */
    uint32_t off_sh_up_sc;     /* 512 F32 */
    uint32_t off_sh_down_q8;   /* 2048 x 512 int8 */
    uint32_t off_sh_down_sc;   /* 2048 F32 */
    uint32_t off_sh_egate_f32; /* 2048 F32 */
    uint32_t off_exp_gu_q8;    /* epl_packed x 1024 x 2048 int8 */
    uint32_t off_exp_gu_sc;    /* epl_packed x 1024 F32 */
    uint32_t off_exp_dn_q8;    /* epl_packed x 2048 x 512 int8 */
    uint32_t off_exp_dn_sc;    /* epl_packed x 2048 F32 */
    uint32_t layer_mac32;
    uint32_t total_bytes;
    uint32_t off_hc_attn_norm; /* 2048 F32 (stream-0 slice of hc_norm) */
    uint32_t off_hc_ffn_norm;  /* 2048 F32 (stream-0 slice of hc_norm) */
    /* Phase 9 Win #1: Full 40-Layer Qwen4 (layer_type=0 linear_attn, layer_type=1 full_attention L%4==3) */
    uint32_t layer_type;       /* 0 = linear_attention (DeltaNet), 1 = full_attention (GQA 16:2 + sigmoid gate) */
    uint32_t off_q_norm_f32;   /* 256 F32 (self_attn.q_norm.weight when layer_type==1) */
    uint32_t off_k_norm_f32;   /* 256 F32 (self_attn.k_norm.weight when layer_type==1) */
    uint32_t q4_pad[10];
    uint16_t expert_slot_map[256]; /* logical expert 0..255 -> packed slot (0xFFFF = absent) */
} Dsv41Wp2V5Qwen4LayerHeader;

DSV41_STATIC_ASSERT(sizeof(Dsv41Wp2V5Qwen4LayerHeader) == 704,
                    "Dsv41Wp2V5Qwen4LayerHeader must be exact 704 B POD");

/* Phase 10 Win #3: Exact 192 B POD Header for Real Trained mtp.{0,1,2} Transformer Draft Heads */
#define DSV41_MAGIC_MTP3_HEAD 0x4D545033U /* "MTP3" */
typedef struct __attribute__((aligned(64))) {
    uint32_t magic;            /* DSV41_MAGIC_MTP3_HEAD */
    uint32_t head_id;          /* 0, 1, 2 */
    uint32_t hidden_dim;       /* 5120 */
    uint32_t inter_dim;        /* 2304 */
    uint32_t kv_dim;           /* 512 */
    uint32_t q_lora_dim;       /* 1280 */
    uint32_t num_experts;      /* 128 */
    uint32_t has_main_proj;    /* 1 on mtp.0 (main_norm + main_proj[5120,15360]), 0 on mtp.1/2 */
    uint32_t has_final_norm;   /* 1 on mtp.2 (mtp.2.norm.weight), 0 otherwise */
    uint32_t off_hc_attn_base; /* 24 F32 */
    uint32_t off_attn_norm;    /* H F32 */
    uint32_t off_wkv_q8;       /* kv_dim x H int8 */
    uint32_t off_wkv_sc;       /* kv_dim F32 */
    uint32_t off_kv_norm;      /* kv_dim F32 */
    uint32_t off_wqa_q8;       /* q_lora_dim x H int8 */
    uint32_t off_wqa_sc;       /* q_lora_dim F32 */
    uint32_t off_q_norm;       /* q_lora_dim F32 */
    uint32_t off_wqb_q8;       /* kv_dim x q_lora_dim int8 (head-0 slice) */
    uint32_t off_wqb_sc;       /* kv_dim F32 */
    uint32_t off_attn_sink;    /* 64 F32 */
    uint32_t off_wob_q8;       /* H x kv_dim int8 (head-0 slice) */
    uint32_t off_wob_sc;       /* H F32 */
    uint32_t off_hc_ffn_base;  /* 24 F32 */
    uint32_t off_ffn_norm;     /* H F32 */
    uint32_t off_gate_w_f16;   /* 128 x H FP16 */
    uint32_t off_gate_bias;    /* 128 F32 */
    uint32_t off_sh_w1_q8;     /* inter_dim x H int8 */
    uint32_t off_sh_w1_sc;     /* inter_dim F32 */
    uint32_t off_sh_w3_q8;     /* inter_dim x H int8 */
    uint32_t off_sh_w3_sc;     /* inter_dim F32 */
    uint32_t off_sh_w2_q8;     /* H x inter_dim int8 */
    uint32_t off_sh_w2_sc;     /* H F32 */
    uint32_t off_main_norm;    /* H F32 (mtp.0.main_norm.weight) */
    uint32_t off_main_proj_q8; /* H x (3*H) int8 (75.0 MiB on mtp.0, 0 on mtp.1/2) */
    uint32_t off_main_proj_sc; /* H F32 */
    uint32_t off_final_norm;   /* H F32 (mtp.2.norm.weight) */
    uint32_t total_bytes;      /* 4 KiB-aligned slab length */
    uint32_t mtp_mac32;        /* IMP-3 keyed MAC32 over slab */
    uint32_t pad[10];
} Dsv41Wp2V5MtpHeadHeader;

DSV41_STATIC_ASSERT(sizeof(Dsv41Wp2V5MtpHeadHeader) == 192,
                    "Dsv41Wp2V5MtpHeadHeader must be exact 192 B POD");

typedef struct __attribute__((aligned(64))) {
    uint64_t magic;                  /* DSV41_MAGIC_WP2 */
    uint32_t version;                /* 2..4 legacy, 5 = self-contained real-weight v5 */
    uint32_t num_layers;             /* 40 */
    uint32_t experts_per_layer;      /* 384 */
    uint32_t alignment_bytes;        /* 4096 (O_DIRECT) */
    uint32_t depth1_mode;            /* 0=Q2_SS, 1=Q1_75, 2=N4_CENTROID+N2_DELTA, 3=N3a_ADAPTIVE */
    uint32_t active_experts_packed;  /* packed count */
    uint64_t centroid_offset;        /* 40 x N4 layer centroid experts (pinned in VRAM) */
    uint64_t centroid_bytes;
    uint64_t delta_slab_offset;      /* 4 KiB-aligned per-expert N2 delta / Depth-1 extents */
    uint64_t delta_extent_bytes;     /* per-expert aligned stride on NVMe */
    uint64_t mxfp4_slab_offset;      /* optional Depth-2 exact MXFP4 finalist slab */
    uint64_t mxfp4_extent_bytes;
    uint32_t hdr_mac32;
    uint32_t reserved[3];
    Dsv41Wp2V5SectionDir v5;         /* 160 B Phase 6 real-weight section directory */
    Dsv41Wp2V5Phase8Ext  p8;         /* 96 B Phase 8 N3a / 64-head / Qwen4 / Funnel ext */
    uint8_t  pad[4096 - 112 - 160 - 96]; /* Full 4 KiB O_DIRECT aligned header */
} Dsv41WarmPack2Header;

DSV41_STATIC_ASSERT(sizeof(Dsv41WarmPack2Header) == 4096,
                    "DSV41WP2 header must be exactly 4096 B for O_DIRECT io_uring");

/* ============================================================================
 * 5. Roofline Bus-Route Decision & 3-Tier RTX 2080 + 32 GiB RAM Policy
 * ============================================================================ */

typedef struct {
    uint64_t vram_budget_bytes;      /* <= 6.8 GiB on RTX 2080 8 GiB */
    uint64_t vram_vault_bytes;       /* 4.0 GiB Ultra-Hot Expert Vault */
    uint64_t ram_arena_budget_bytes; /* <= 24.0 GiB on 32 GiB host */
    uint64_t ram_lru_bytes;          /* 22.5 GiB Hot-Expert LRU */
    uint64_t dma_ring_bytes;         /* 1.0 GiB pinned io_uring O_DIRECT ring */
    uint32_t vram_vault_slots;       /* experts resident in VRAM */
    uint32_t ram_lru_slots;          /* experts resident in Host RAM */
    uint32_t cpu_local_max_batch;    /* B <= 3 -> SS_BUS_STAY_LOCAL_CPU */
    uint32_t expert_extent_bytes;    /* 9.4 MB Q2_SS, 7.7 MB Q1_75, or 4.7 MB N2 delta */
} Dsv41RooflineBudget;

static inline Dsv41RooflineBudget dsv41_rtx2080_32gb_budget(uint32_t depth1_mode) {
    Dsv41RooflineBudget b;
    b.vram_budget_bytes      = 6800ULL * 1024ULL * 1024ULL;  /* 6.64 GiB <= 6.8 GiB */
    b.vram_vault_bytes       = 4096ULL * 1024ULL * 1024ULL;  /* 4.00 GiB */
    b.ram_arena_budget_bytes = 24000ULL * 1024ULL * 1024ULL; /* 23.44 GiB <= 24.0 GiB */
    b.ram_lru_bytes          = 22528ULL * 1024ULL * 1024ULL; /* 22.00 GiB */
    b.dma_ring_bytes         = 1024ULL * 1024ULL * 1024ULL;  /* 1.00 GiB */
    b.cpu_local_max_batch    = 3U;
    if (depth1_mode == 3U) {
        b.expert_extent_bytes = (uint32_t)DSV41_EXP_N2ADAPT_EXTENT; /* 2.50 MiB (N3a adaptive + pbit) */
    } else if (depth1_mode == 2U) {
        b.expert_extent_bytes = (uint32_t)DSV41_EXP_N2DELTA_EXTENT; /* 4.50 MiB */
    } else if (depth1_mode == 1U) {
        b.expert_extent_bytes = (uint32_t)DSV41_EXP_Q175_EXTENT;    /* 7.38 MiB */
    } else {
        b.expert_extent_bytes = (uint32_t)DSV41_EXP_Q2SS_EXTENT;    /* 8.96 MiB */
    }
    b.vram_vault_slots = (uint32_t)(b.vram_vault_bytes / b.expert_extent_bytes);
    b.ram_lru_slots    = (uint32_t)(b.ram_lru_bytes    / b.expert_extent_bytes);
    return b;
}

/* O(1) (~1 ns) 1-byte state table lookup -> Highwayman 1-byte opcode + bus route */
DSV41_HD Hwm1OpDispatch8 dsv41_hwm1_route_expert(const Dsv41Hwm1ExpertTable *tbl,
                                                 uint8_t layer, uint16_t expert,
                                                 uint8_t batch_hits,
                                                 int prism_crystallized,
                                                 uint32_t cpu_local_max_batch) {
    Hwm1OpDispatch8 d;
    d.layer_id   = layer;
    d.expert_id  = expert;
    d.batch_hits = batch_hits;
    d.cache_slot = 0U;

    if (prism_crystallized) {
        d.state_byte = dsv41_state_pack(DSV41_TIER_VRAM_VAULT, DSV41_N3A_PINNED_LOCKED,
                                        DSV41_N4_DEPTH1_N2_DELTA, DSV41_ROUTE_VACUUM_SKIP);
        d.opcode     = HWM1_OP_PRISM_BYPASS_HIT;
        return d;
    }
    if (batch_hits == 0U) {
        d.state_byte = dsv41_state_pack(DSV41_TIER_NVME_COLD, DSV41_N3A_COLD_EVICT,
                                        DSV41_N4_DEPTH1_Q2SS, DSV41_ROUTE_VACUUM_SKIP);
        d.opcode     = HWM1_OP_N3A_VACUUM_SKIP;
        return d;
    }

    uint8_t sb   = tbl->state[layer][expert];
    uint32_t tr  = dsv41_state_tier(sb);
    uint32_t n4  = dsv41_state_n4(sb);
    d.state_byte = sb;

    if (tr == DSV41_TIER_VRAM_VAULT) {
        d.opcode = (n4 == DSV41_N4_DEPTH1_N2_DELTA) ? HWM1_OP_TUNNEL_N2 : HWM1_OP_FUNNEL_TOPK;
    } else if (tr == DSV41_TIER_RAM_HOT_LRU) {
        if ((uint32_t)batch_hits <= cpu_local_max_batch) {
            /* Stay local on CPU AVX2 -> send 20 KiB FP32 act instead of 4.5-9.4 MB weights! */
            d.opcode = HWM1_OP_BUS_STAY_LOCAL;
        } else {
            d.opcode = (n4 == DSV41_N4_DEPTH1_N2_DELTA) ? HWM1_OP_TUNNEL_N2 : HWM1_OP_TUNNEL_N4;
        }
    } else {
        /* NVMe cold miss -> issue io_uring O_DIRECT prefetch into pinned Merlin Tunnel */
        d.opcode = HWM1_OP_NVME_PREFETCH_L1;
    }
    return d;
}

static inline uint32_t dsv41_state_table_seal(Dsv41Hwm1ExpertTable *tbl, uint64_t secret) {
    uint32_t acc = dsv41_mac32_step((uint32_t)(secret & 0xFFFFFFFFULL),
                                    (uint32_t)(secret >> 32));
    acc = dsv41_mac32_step(acc, (uint32_t)(tbl->epoch & 0xFFFFFFFFULL));
    const uint32_t *w = (const uint32_t *)tbl->state;
    for (uint32_t i = 0; i < (DSV41_TOTAL_EXPERTS / 4U); i++) {
        acc = dsv41_mac32_step(acc, w[i]);
    }
    tbl->state_table_mac32 = acc;
    return acc;
}

/* ============================================================================
 * 6. Win #4: Live Online 4,096-Entry Pass-2 Prism LRU (<= 16 MiB RAM, O(1) <= 8 probes)
 *    Keyed by 1-byte Highwayman routing signature + 224 B Pass-H seal (0 B disk bypass!)
 * ============================================================================ */

#define DSV41_PRISM_LRU_BUCKETS  1024U
#define DSV41_PRISM_LRU_WAYS     4U
#define DSV41_PRISM_LRU_SLOTS    (DSV41_PRISM_LRU_BUCKETS * DSV41_PRISM_LRU_WAYS) /* 4,096 */
#define DSV41_PRISM_CAPSULE_B    4096U /* 4096 * 4096 B = 16.0 MiB exact bounded RAM */

typedef struct __attribute__((aligned(64))) {
    uint64_t route_sig64;      /* 1-byte Highwayman trajectory signature */
    uint32_t epoch;            /* LRU clock tick */
    uint32_t hit_count;
    uint32_t seal_mac32;       /* IMP-3 keyed ARX MAC32 over 224 B Pass-H seal */
    uint8_t  valid;
    uint8_t  layer_id;
    uint16_t expert_id;
    uint8_t  pass_h_seal[224]; /* Canonical 224 B incremental Pass-H Prism seal */
    uint8_t  pad[8];
} Dsv41PrismEntry256;

DSV41_STATIC_ASSERT(sizeof(Dsv41PrismEntry256) == 256, "Dsv41PrismEntry256 must be 256 B");

typedef struct {
    Dsv41PrismEntry256 entries[DSV41_PRISM_LRU_SLOTS]; /* 1.0 MiB metadata table */
    uint64_t           hits;
    uint64_t           misses;
    uint64_t           inserts;
    uint64_t           bytes_bypassed;
    uint32_t           clock_epoch;
    uint32_t           max_probes;
} Dsv41PrismLru4096;

static inline uint32_t dsv41_prism_entry_mac32(const Dsv41PrismEntry256 *e, uint64_t secret) {
    uint32_t acc = dsv41_mac32_step((uint32_t)(secret & 0xFFFFFFFFULL), (uint32_t)(secret >> 32));
    acc = dsv41_mac32_step(acc, (uint32_t)(e->route_sig64 & 0xFFFFFFFFULL));
    acc = dsv41_mac32_step(acc, (uint32_t)(e->route_sig64 >> 32));
    acc = dsv41_mac32_step(acc, ((uint32_t)e->layer_id << 16) | (uint32_t)e->expert_id);
    const uint32_t *w = (const uint32_t *)e->pass_h_seal;
    for (uint32_t i = 0; i < 56U; i++) acc = dsv41_mac32_step(acc, w[i]);
    return acc ^ 0x5052534DU;
}

static inline uint32_t dsv41_prism_bucket0(uint64_t sig64) {
    return (uint32_t)(dsv41_splitmix64(sig64) & (uint64_t)(DSV41_PRISM_LRU_BUCKETS - 1U));
}

static inline uint32_t dsv41_prism_bucket1(uint64_t sig64) {
    return (uint32_t)((dsv41_splitmix64(sig64 ^ 0x9E3779B97F4A7C15ULL) >> 16) & (uint64_t)(DSV41_PRISM_LRU_BUCKETS - 1U));
}

static inline int dsv41_prism_lru_lookup(Dsv41PrismLru4096 *lru, uint64_t sig64,
                                         uint64_t secret, uint32_t extent_bytes) {
    uint32_t b0 = dsv41_prism_bucket0(sig64);
    uint32_t b1 = dsv41_prism_bucket1(sig64);
    uint32_t buckets[2] = { b0, b1 };
    uint32_t probes = 0U;
    for (int bi = 0; bi < 2; bi++) {
        uint32_t base = buckets[bi] * DSV41_PRISM_LRU_WAYS;
        for (uint32_t w = 0; w < DSV41_PRISM_LRU_WAYS; w++) {
            probes++;
            Dsv41PrismEntry256 *e = &lru->entries[base + w];
            if (e->valid && e->route_sig64 == sig64) {
                if (e->seal_mac32 == dsv41_prism_entry_mac32(e, secret)) {
                    e->epoch = ++lru->clock_epoch;
                    e->hit_count++;
                    lru->hits++;
                    lru->bytes_bypassed += (uint64_t)extent_bytes;
                    if (probes > lru->max_probes) lru->max_probes = probes;
                    return 1;
                }
                /* Tampered entry rejected fail-closed! */
                e->valid = 0U;
                lru->misses++;
                return -1;
            }
        }
    }
    if (probes > lru->max_probes) lru->max_probes = probes;
    lru->misses++;
    return 0;
}

static inline void dsv41_prism_lru_crystallize(Dsv41PrismLru4096 *lru, uint64_t sig64,
                                               uint8_t layer, uint16_t expert, uint64_t secret) {
    uint32_t b0 = dsv41_prism_bucket0(sig64);
    uint32_t base = b0 * DSV41_PRISM_LRU_WAYS;
    uint32_t victim = base;
    uint32_t min_ep = 0xFFFFFFFFU;
    for (uint32_t w = 0; w < DSV41_PRISM_LRU_WAYS; w++) {
        Dsv41PrismEntry256 *e = &lru->entries[base + w];
        if (!e->valid || e->route_sig64 == sig64) { victim = base + w; break; }
        if (e->epoch < min_ep) { min_ep = e->epoch; victim = base + w; }
    }
    Dsv41PrismEntry256 *dst = &lru->entries[victim];
    memset(dst, 0, sizeof(*dst));
    dst->route_sig64 = sig64;
    dst->epoch       = ++lru->clock_epoch;
    dst->hit_count   = 1U;
    dst->valid       = 1U;
    dst->layer_id    = layer;
    dst->expert_id   = expert;
    uint32_t seed = (uint32_t)(sig64 ^ secret);
    for (uint32_t i = 0; i < 224U; i++) {
        seed = seed * 1664525U + 1013904223U;
        dst->pass_h_seal[i] = (uint8_t)(seed >> 24);
    }
    dst->seal_mac32 = dsv41_prism_entry_mac32(dst, secret);
    lru->inserts++;
}

/* ============================================================================
 * 7. Win #5: Adaptive MTP-3 + dspark Wave Controller (B=8..32) + Dynamic N3a Rebalancer
 * ============================================================================ */

typedef struct {
    uint32_t current_wave_b;     /* 8..32 */
    uint32_t current_exp_b;      /* 4..12 */
    double   ema_accept_rate;    /* Exponential moving average alpha in [0.55, 0.95] */
    double   accepted_tok_wave;  /* Real expected accepted tokens/wave (3.2..6.5) */
    uint32_t promotions_vram;
    uint32_t promotions_ram;
    uint32_t evictions_n3a;
    uint32_t domain_shifts;
} Dsv41AdaptiveWaveCtrl;

static inline void dsv41_adaptive_wave_init(Dsv41AdaptiveWaveCtrl *c) {
    memset(c, 0, sizeof(*c));
    c->current_wave_b    = 16U;
    c->current_exp_b     = 4U;  /* Exact MoE per-expert average tokens in B=16..24 top-6/384 wave */
    c->ema_accept_rate   = 0.80;
    c->accepted_tok_wave = 5.0; /* MTP-3 + dspark 5-tok Markov */
}

static inline void dsv41_adaptive_wave_update(Dsv41AdaptiveWaveCtrl *c, double observed_alpha) {
    if (observed_alpha < 0.40) observed_alpha = 0.40;
    if (observed_alpha > 0.96) observed_alpha = 0.96;
    c->ema_accept_rate = 0.7 * c->ema_accept_rate + 0.3 * observed_alpha;
    if (c->ema_accept_rate >= 0.82) {
        c->current_wave_b    = 24U;
        c->current_exp_b     = 4U;
        c->accepted_tok_wave = 5.5;
    } else if (c->ema_accept_rate >= 0.70) {
        c->current_wave_b    = 16U;
        c->current_exp_b     = 4U;
        c->accepted_tok_wave = 4.8;
    } else {
        c->current_wave_b    = 12U;
        c->current_exp_b     = 3U;
        c->accepted_tok_wave = 3.8;
    }
}

/* Live N3a trit dynamic tier promotion/eviction strictly inside <= 6.8 GiB VRAM & <= 24 GiB RAM */
static inline int dsv41_n3a_dynamic_rebalance(Dsv41Hwm1ExpertTable *tbl,
                                              Dsv41AdaptiveWaveCtrl *ctrl,
                                              uint8_t layer, uint16_t hot_eid,
                                              const Dsv41RooflineBudget *budget) {
    uint8_t sb = tbl->state[layer][hot_eid];
    uint32_t tier = dsv41_state_tier(sb);
    uint32_t n3a  = dsv41_state_n3a(sb);
    uint32_t n4   = dsv41_state_n4(sb);

    if (tier == DSV41_TIER_NVME_COLD) {
        if (n3a < DSV41_N3A_HOT_PROMOTE) {
            tbl->state[layer][hot_eid] = dsv41_state_pack(tier, n3a + 1U, n4, DSV41_ROUTE_PREFETCH);
            return 0;
        }
        /* Promote NVMe -> RAM LRU (evict one COLD_EVICT RAM entry if at budget cap) */
        if (tbl->ram_count >= budget->ram_lru_slots) {
            for (uint16_t e = 0; e < DSV41_NUM_EXPERTS; e++) {
                uint8_t vsb = tbl->state[layer][e];
                if (dsv41_state_tier(vsb) == DSV41_TIER_RAM_HOT_LRU &&
                    dsv41_state_n3a(vsb) <= DSV41_N3A_STEADY) {
                    tbl->state[layer][e] = dsv41_state_pack(DSV41_TIER_NVME_COLD, DSV41_N3A_COLD_EVICT,
                                                            dsv41_state_n4(vsb), DSV41_ROUTE_PREFETCH);
                    tbl->ram_count--;
                    tbl->nvme_count++;
                    ctrl->evictions_n3a++;
                    break;
                }
            }
        }
        if (tbl->ram_count < budget->ram_lru_slots) {
            tbl->state[layer][hot_eid] = dsv41_state_pack(DSV41_TIER_RAM_HOT_LRU, DSV41_N3A_STEADY,
                                                          n4, DSV41_ROUTE_CPU_LOCAL);
            tbl->nvme_count--;
            tbl->ram_count++;
            ctrl->promotions_ram++;
            return 1;
        }
    } else if (tier == DSV41_TIER_RAM_HOT_LRU && n3a == DSV41_N3A_HOT_PROMOTE) {
        /* Promote RAM -> VRAM Vault (swap with a STEADY VRAM entry to preserve <= 6.8 GiB cap) */
        for (uint16_t e = 0; e < DSV41_NUM_EXPERTS; e++) {
            uint8_t vsb = tbl->state[layer][e];
            if (dsv41_state_tier(vsb) == DSV41_TIER_VRAM_VAULT &&
                dsv41_state_n3a(vsb) < DSV41_N3A_PINNED_LOCKED) {
                tbl->state[layer][e] = dsv41_state_pack(DSV41_TIER_RAM_HOT_LRU, DSV41_N3A_STEADY,
                                                        dsv41_state_n4(vsb), DSV41_ROUTE_CPU_LOCAL);
                tbl->state[layer][hot_eid] = dsv41_state_pack(DSV41_TIER_VRAM_VAULT, DSV41_N3A_HOT_PROMOTE,
                                                              n4, DSV41_ROUTE_GPU_BATCH);
                ctrl->promotions_vram++;
                return 2;
            }
        }
    }
    return 0;
}

/* ============================================================================
 * 8. Phase 3: Grouped MoE Mega-Kernel Descriptor, N3a 3-Trit Quantile Header,
 *    Logit-KL Depth-2 MXFP4 Promotion Gate & Multi-Model L1d State Tables
 *    (DeepSeek-V4.1-Flash 40L, Qwen4-35B-A3B 40L RAM-Resident, DeepSeek-V4-Pro 61L 2-Slab)
 * ============================================================================ */

#define JOLT_MODEL_DSV41_FLASH   0U /* 40L x 384E, H=5120, I=2304, top-6, vocab=129280 */
#define JOLT_MODEL_QWEN4_35B_A3B 1U /* 40L x 256E, H=2048, I=512,  top-8, vocab=248320 (0 B NVMe!) */
#define JOLT_MODEL_DSV4_PRO      2U /* 61L x 384E, H=7168, I=3072, top-6, vocab=129280 (2-slab L1d!) */

#define JOLT_PRO_SLAB0_LAYERS    32U /* L0..31:  32 * 384 = 12,288 B <= 16,384 B L1d */
#define JOLT_PRO_SLAB1_LAYERS    29U /* L32..60: 29 * 384 = 11,136 B <= 16,384 B L1d */
#define JOLT_PRO_TOTAL_LAYERS    61U
#define JOLT_QWEN4_LAYERS        40U
#define JOLT_QWEN4_EXPERTS       256U

/* Exact 32 B GPU-side descriptor for 1-launch-per-layer grouped MoE __dp4a() mega-kernel */
typedef struct __attribute__((aligned(32))) {
    uint32_t expert_id;        /* [0..3]   0..383 */
    uint32_t delta_slot;       /* [4..7]   0..1 ping-pong staging or VRAM vault slot */
    uint16_t batch_count;      /* [8..9]   tokens routed to this expert (1..8) */
    uint8_t  state_byte;       /* [10]     live 1-byte expert_state[L][E] */
    uint8_t  n3a_mode;         /* [11]     0=dense Q2_SS, 1=adaptive N3a 3-trit (0/U36/Q2) */
    uint32_t layer_id;         /* [12..15] 0..60 */
    uint32_t route_opcode;     /* [16..19] HWM1_OP_TUNNEL_N2 / HWM1_OP_TUNNEL_N4 / etc. */
    uint32_t trit_mask_offset; /* [20..23] offset into N3a 2-bit-per-block trit bitmap */
    uint32_t depth2_promote;   /* [24..27] 1 iff entropy/KL gate emitted HWM1_OP_TUNNEL_N4 */
    uint32_t pad;              /* [28..31] */
} Hwm1GroupedExpertDesc32;

DSV41_STATIC_ASSERT(sizeof(Hwm1GroupedExpertDesc32) == 32,
                    "Hwm1GroupedExpertDesc32 must be exactly 32 B");

/* DeepSeek-V4-Pro 61L L1d-safe 2-slab 1-byte Highwayman state table (each slab <= 16 KiB!) */
typedef struct __attribute__((aligned(64))) {
    uint8_t  state[JOLT_PRO_SLAB0_LAYERS][DSV41_NUM_EXPERTS]; /* 12,288 B (12.0 KiB) */
    uint64_t epoch;
    uint32_t slab_id;          /* 0 = L0..31, 1 = L32..60 */
    uint32_t layer_base;       /* 0 or 32 */
    uint32_t layer_count;      /* 32 or 29 */
    uint32_t slab_mac32;
    uint32_t reserved[10];
} JoltProHwm1Slab;

DSV41_STATIC_ASSERT(sizeof(JoltProHwm1Slab) <= 16384,
                    "AP-1 violation: DeepSeek-V4-Pro 1-byte state slab must fit <= 16 KiB L1d");

/* Qwen4-35B-A3B 40L x 256E L1d-safe 1-byte Highwayman state table (10.0 KiB <= 16 KiB!) */
typedef struct __attribute__((aligned(64))) {
    uint8_t  state[JOLT_QWEN4_LAYERS][JOLT_QWEN4_EXPERTS];    /* 10,240 B (10.0 KiB) */
    uint64_t epoch;
    uint32_t vram_count;
    uint32_t ram_count;
    uint32_t nvme_count;       /* 0 on 32 GiB RAM! (100% VRAM + RAM resident) */
    uint32_t table_mac32;
    uint32_t reserved[10];
} JoltQwen4Hwm1Table;

DSV41_STATIC_ASSERT(sizeof(JoltQwen4Hwm1Table) <= 16384,
                    "AP-1 violation: Qwen4-35B 1-byte state table must fit <= 16 KiB L1d");

/* Multi-Model Topology Descriptor (64 B POD) */
typedef struct __attribute__((aligned(64))) {
    uint32_t model_kind;          /* JOLT_MODEL_* */
    uint32_t num_layers;          /* 40 or 61 */
    uint32_t experts_per_layer;   /* 384 or 256 */
    uint32_t top_k;               /* 6 or 8 */
    uint32_t hidden_size;         /* 5120, 2048, or 7168 */
    uint32_t moe_inter_size;      /* 2304, 512, or 3072 */
    uint32_t vocab_size;          /* 129280 or 248320 */
    uint32_t mtp_heads;           /* 3 or 1 */
    uint32_t state_slabs;         /* 1 (Flash/Qwen4) or 2 (Pro 61L) */
    uint32_t slab_bytes;          /* <= 16,384 B per slab */
    uint64_t expert_extent_bytes; /* 4 KiB-aligned adaptive N2 extent */
    uint64_t packed_total_mb;     /* ~38,500 MiB Flash, ~9,500 MiB Qwen4, ~68,000 MiB Pro */
    uint32_t vram_vault_slots;
    uint32_t ram_lru_slots;
} JoltModelTopologyPod;

DSV41_STATIC_ASSERT(sizeof(JoltModelTopologyPod) == 64,
                    "JoltModelTopologyPod must be exactly 64 B");

static inline JoltModelTopologyPod jolt_model_topology_get(uint32_t model_kind) {
    JoltModelTopologyPod t;
    memset(&t, 0, sizeof(t));
    t.model_kind = model_kind;
    if (model_kind == JOLT_MODEL_QWEN4_35B_A3B) {
        t.num_layers          = JOLT_QWEN4_LAYERS;
        t.experts_per_layer   = JOLT_QWEN4_EXPERTS;
        t.top_k               = 8U;
        t.hidden_size         = 2048U;
        t.moe_inter_size      = 512U;
        t.vocab_size          = 248320U;
        t.mtp_heads           = 1U;
        t.state_slabs         = 1U;
        t.slab_bytes          = (uint32_t)sizeof(JoltQwen4Hwm1Table);
        t.expert_extent_bytes = 327680ULL; /* 320 KiB (80 x 4 KiB) adaptive N2 expert */
        t.packed_total_mb     = 9500ULL;   /* Fits 100% in 32 GiB RAM + 8 GiB VRAM! */
        t.vram_vault_slots    = 4096U;     /* ~1.28 GiB VRAM */
        t.ram_lru_slots       = 6144U;     /* ~1.92 GiB RAM -> 10,240/10,240 = 100% resident! */
    } else if (model_kind == JOLT_MODEL_DSV4_PRO) {
        t.num_layers          = JOLT_PRO_TOTAL_LAYERS;
        t.experts_per_layer   = DSV41_NUM_EXPERTS;
        t.top_k               = 6U;
        t.hidden_size         = 7168U;
        t.moe_inter_size      = 3072U;
        t.vocab_size          = 129280U;
        t.mtp_heads           = 1U;
        t.state_slabs         = 2U;        /* 2 L1d slabs: 12.0 KiB + 11.1 KiB <= 16 KiB each */
        t.slab_bytes          = (uint32_t)sizeof(JoltProHwm1Slab);
        t.expert_extent_bytes = 3014656ULL;/* 2.875 MiB (736 x 4 KiB) adaptive N2 expert */
        t.packed_total_mb     = 68000ULL;  /* 832 GiB -> ~68 GiB on NVMe */
        t.vram_vault_slots    = 1390U;     /* 4.0 GiB VRAM Vault */
        t.ram_lru_slots       = 7830U;     /* 22.5 GiB RAM LRU */
    } else {
        t.model_kind          = JOLT_MODEL_DSV41_FLASH;
        t.num_layers          = DSV41_NUM_LAYERS;
        t.experts_per_layer   = DSV41_NUM_EXPERTS;
        t.top_k               = 6U;
        t.hidden_size         = DSV41_HIDDEN;
        t.moe_inter_size      = DSV41_INTER;
        t.vocab_size          = 129280U;
        t.mtp_heads           = 3U;
        t.state_slabs         = 1U;
        t.slab_bytes          = (uint32_t)sizeof(Dsv41Hwm1ExpertTable);
        t.expert_extent_bytes = DSV41_EXP_N2ADAPT_EXTENT; /* 2.50 MiB (640 x 4 KiB) */
        t.packed_total_mb     = 38500ULL;  /* 476 GiB -> ~38.5 GiB on NVMe */
        t.vram_vault_slots    = 1638U;     /* 4.0 GiB VRAM Vault */
        t.ram_lru_slots       = 9011U;     /* 22.0 GiB RAM LRU */
    }
    return t;
}

/* Online Entropy / Logit-KL Quality Gate -> emits HWM1_OP_TUNNEL_N4 (0x06) for Depth-2 MXFP4 */
DSV41_HD uint8_t dsv41_entropy_depth2_gate(float token_entropy, float entropy_thresh) {
    return (token_entropy >= entropy_thresh) ? (uint8_t)HWM1_OP_TUNNEL_N4 : (uint8_t)HWM1_OP_TUNNEL_N2;
}

/* ============================================================================
 * 10. Phase 7 Wins #3 & #4: L1d-Resident GPU N5 Prefix-Tree KV Directory
 *     (<= 16 KiB) & IMP-5 Coalescing Free-List Paged KV Pool (B = 1..8 slots)
 * ============================================================================ */

#define DSV41_KV_PAGE_TOKENS      32U    /* 32 tokens x 1,024 B = 32 KiB per VRAM KV page */
#define DSV41_KV_TOTAL_PAGES      4096U  /* 4,096 x 32 KiB = 128.0 MiB exact GPU KV Cavity */
#define DSV41_KV_PAGE_BYTES       32768U
#define DSV41_BATCH_MAX           8U     /* Up to 8 concurrent continuous-batch requests */
#define DSV41_SLOT_MAX_PAGES      512U   /* 512 pages x 32 tok = 16,384 tok/slot (8*512 = 4096!) */
#define DSV41_PREFIX_BUCKETS      128U
#define DSV41_PREFIX_WAYS         4U
#define DSV41_PREFIX_SLOTS        (DSV41_PREFIX_BUCKETS * DSV41_PREFIX_WAYS) /* 512 entries */

typedef struct __attribute__((aligned(16))) {
    uint64_t prefix_hash64; /* Rolling IMP-3 keyed hash of token prefix */
    uint16_t phys_page_id;  /* Physical page index in d_kv_128k [0..4095] */
    uint16_t token_count;   /* Valid tokens cached in this page (1..32) */
    uint16_t ref_count;     /* Active batch slots referencing this page */
    uint16_t lru_clock;     /* Eviction clock */
} Dsv41PrefixKvEntry16;

DSV41_STATIC_ASSERT(sizeof(Dsv41PrefixKvEntry16) == 16, "Dsv41PrefixKvEntry16 must be 16 B");

typedef struct __attribute__((aligned(64))) {
    Dsv41PrefixKvEntry16 entries[DSV41_PREFIX_SLOTS]; /* 512 x 16 B = 8,192 B (8.0 KiB) */
    uint64_t hits;
    uint64_t misses;
    uint64_t tokens_skipped;
    uint32_t max_probes;
    uint32_t clock_tick;
    uint32_t active_entries;
    uint32_t pad[5];
} Dsv41PrefixKvTree;

DSV41_STATIC_ASSERT(sizeof(Dsv41PrefixKvTree) <= 16384,
                    "AP-1 violation: Dsv41PrefixKvTree must fit <= 16 KiB L1d");

static inline uint64_t dsv41_prefix_hash_step(uint64_t h, uint32_t tok_id, uint32_t pos) {
    uint32_t lo = dsv41_mac32_step((uint32_t)(h & 0xFFFFFFFFULL) ^ tok_id, pos ^ 0x50524546U);
    uint32_t hi = dsv41_mac32_step((uint32_t)(h >> 32) ^ lo, tok_id * 2654435761U);
    return ((uint64_t)hi << 32) | (uint64_t)lo;
}

static inline int dsv41_prefix_tree_lookup(Dsv41PrefixKvTree *t, uint64_t prefix_h,
                                           uint16_t *out_page_id, uint16_t *out_tok_cnt) {
    uint32_t b0 = (uint32_t)(prefix_h & (DSV41_PREFIX_BUCKETS - 1U));
    uint32_t b1 = (uint32_t)((prefix_h >> 17) & (DSV41_PREFIX_BUCKETS - 1U));
    if (b1 == b0) b1 = (b0 + 1U) & (DSV41_PREFIX_BUCKETS - 1U);
    uint32_t probes = 0U;
    uint32_t buckets[2] = { b0, b1 };
    for (int bi = 0; bi < 2; bi++) {
        uint32_t base = buckets[bi] * DSV41_PREFIX_WAYS;
        for (uint32_t w = 0; w < DSV41_PREFIX_WAYS; w++) {
            probes++;
            Dsv41PrefixKvEntry16 *e = &t->entries[base + w];
            if (e->token_count > 0U && e->prefix_hash64 == prefix_h) {
                t->hits++;
                t->clock_tick++;
                e->lru_clock = (uint16_t)(t->clock_tick & 0xFFFFU);
                if (probes > t->max_probes) t->max_probes = probes;
                if (out_page_id) *out_page_id = e->phys_page_id;
                if (out_tok_cnt) *out_tok_cnt = e->token_count;
                return 1;
            }
        }
    }
    t->misses++;
    if (probes > t->max_probes) t->max_probes = probes;
    return 0;
}

static inline void dsv41_prefix_tree_insert(Dsv41PrefixKvTree *t, uint64_t prefix_h,
                                            uint16_t phys_page_id, uint16_t tok_cnt) {
    uint32_t b0 = (uint32_t)(prefix_h & (DSV41_PREFIX_BUCKETS - 1U));
    uint32_t b1 = (uint32_t)((prefix_h >> 17) & (DSV41_PREFIX_BUCKETS - 1U));
    if (b1 == b0) b1 = (b0 + 1U) & (DSV41_PREFIX_BUCKETS - 1U);
    uint32_t buckets[2] = { b0, b1 };
    uint32_t victim_idx = b0 * DSV41_PREFIX_WAYS;
    uint16_t oldest = 0xFFFFU;
    for (int bi = 0; bi < 2; bi++) {
        uint32_t base = buckets[bi] * DSV41_PREFIX_WAYS;
        for (uint32_t w = 0; w < DSV41_PREFIX_WAYS; w++) {
            Dsv41PrefixKvEntry16 *e = &t->entries[base + w];
            if (e->token_count == 0U || e->prefix_hash64 == prefix_h) {
                if (e->token_count == 0U) t->active_entries++;
                t->clock_tick++;
                e->prefix_hash64 = prefix_h;
                e->phys_page_id  = phys_page_id;
                e->token_count   = tok_cnt;
                e->ref_count     = 1U;
                e->lru_clock     = (uint16_t)(t->clock_tick & 0xFFFFU);
                return;
            }
            if (e->lru_clock <= oldest) {
                oldest = e->lru_clock;
                victim_idx = base + w;
            }
        }
    }
    t->clock_tick++;
    Dsv41PrefixKvEntry16 *v = &t->entries[victim_idx];
    v->prefix_hash64 = prefix_h;
    v->phys_page_id  = phys_page_id;
    v->token_count   = tok_cnt;
    v->ref_count     = 1U;
    v->lru_clock     = (uint16_t)(t->clock_tick & 0xFFFFU);
}

/* IMP-5 Coalescing Free-List Paged KV Pool (<= 16 KiB L1d! frags==1, leaks==0!) */
typedef struct {
    uint16_t base_page;
    uint16_t page_count;
} Dsv41KvFreeSpan4;

typedef struct __attribute__((aligned(64))) {
    uint16_t         slot_pages[DSV41_BATCH_MAX][DSV41_SLOT_MAX_PAGES]; /* 8 * 512 * 2 = 8,192 B */
    uint16_t         slot_num_pages[DSV41_BATCH_MAX];
    uint16_t         slot_active[DSV41_BATCH_MAX];
    Dsv41KvFreeSpan4 free_spans[64]; /* 256 B coalescing IMP-5 free-list */
    uint32_t         n_free_spans;
    uint32_t         free_pages_total;
    uint32_t         alloc_pages_total;
    uint32_t         peak_concurrent_slots;
    uint32_t         total_alloc_ops;
    uint32_t         total_free_ops;
    uint32_t         pad[2];
} Dsv41KvPagePool;

DSV41_STATIC_ASSERT(sizeof(Dsv41KvPagePool) <= 16384,
                    "AP-1 violation: Dsv41KvPagePool must fit <= 16 KiB L1d");

static inline void dsv41_kv_pool_init(Dsv41KvPagePool *p) {
    memset(p, 0, sizeof(*p));
    p->free_spans[0].base_page  = 0U;
    p->free_spans[0].page_count = (uint16_t)DSV41_KV_TOTAL_PAGES;
    p->n_free_spans             = 1U;
    p->free_pages_total         = DSV41_KV_TOTAL_PAGES;
}

static inline void dsv41_kv_pool_coalesce(Dsv41KvPagePool *p) {
    /* Insertion sort spans by base_page and merge adjacent spans (IMP-5 invariant!) */
    for (uint32_t i = 1; i < p->n_free_spans; i++) {
        Dsv41KvFreeSpan4 key = p->free_spans[i];
        int j = (int)i - 1;
        while (j >= 0 && p->free_spans[j].base_page > key.base_page) {
            p->free_spans[j + 1] = p->free_spans[j];
            j--;
        }
        p->free_spans[j + 1] = key;
    }
    uint32_t w = 0U;
    for (uint32_t i = 0; i < p->n_free_spans; i++) {
        if (p->free_spans[i].page_count == 0U) continue;
        if (w > 0U && (uint32_t)p->free_spans[w - 1U].base_page + (uint32_t)p->free_spans[w - 1U].page_count ==
                      (uint32_t)p->free_spans[i].base_page) {
            p->free_spans[w - 1U].page_count = (uint16_t)(p->free_spans[w - 1U].page_count + p->free_spans[i].page_count);
        } else {
            p->free_spans[w++] = p->free_spans[i];
        }
    }
    p->n_free_spans = w;
}

static inline int dsv41_kv_pool_alloc_slot(Dsv41KvPagePool *p, uint32_t slot_id, uint32_t num_pages) {
    if (slot_id >= DSV41_BATCH_MAX || num_pages == 0U || num_pages > DSV41_SLOT_MAX_PAGES) return -1;
    if (p->slot_active[slot_id] || num_pages > p->free_pages_total) return -2;
    uint32_t got = 0U;
    for (uint32_t i = 0; i < p->n_free_spans && got < num_pages; i++) {
        uint32_t take = p->free_spans[i].page_count;
        if (take > num_pages - got) take = num_pages - got;
        for (uint32_t k = 0; k < take; k++) {
            p->slot_pages[slot_id][got++] = (uint16_t)(p->free_spans[i].base_page + k);
        }
        p->free_spans[i].base_page  = (uint16_t)(p->free_spans[i].base_page + take);
        p->free_spans[i].page_count = (uint16_t)(p->free_spans[i].page_count - take);
    }
    dsv41_kv_pool_coalesce(p);
    p->slot_num_pages[slot_id] = (uint16_t)got;
    p->slot_active[slot_id]    = 1U;
    p->free_pages_total       -= got;
    p->alloc_pages_total      += got;
    p->total_alloc_ops++;
    uint32_t act = 0U;
    for (uint32_t s = 0; s < DSV41_BATCH_MAX; s++) if (p->slot_active[s]) act++;
    if (act > p->peak_concurrent_slots) p->peak_concurrent_slots = act;
    return 0;
}

static inline void dsv41_kv_pool_free_slot(Dsv41KvPagePool *p, uint32_t slot_id) {
    if (slot_id >= DSV41_BATCH_MAX || !p->slot_active[slot_id]) return;
    uint32_t np = p->slot_num_pages[slot_id];
    uint32_t idx = 0U;
    while (idx < np) {
        uint16_t start = p->slot_pages[slot_id][idx];
        uint16_t run = 1U;
        while (idx + run < np && p->slot_pages[slot_id][idx + run] == (uint16_t)(start + run)) run++;
        if (p->n_free_spans < 64U) {
            p->free_spans[p->n_free_spans].base_page  = start;
            p->free_spans[p->n_free_spans].page_count = run;
            p->n_free_spans++;
        }
        idx += run;
    }
    p->free_pages_total       += np;
    p->alloc_pages_total      -= np;
    p->slot_num_pages[slot_id] = 0U;
    p->slot_active[slot_id]    = 0U;
    p->total_free_ops++;
    dsv41_kv_pool_coalesce(p);
}

#ifdef __cplusplus
}
#endif

#endif /* DSV41_HWM1_STATE_TABLE_H */
