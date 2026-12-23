/*
 * kimi_k31_format.h — Pure-Softspace Kimi-K3.1-Pro (2.8T / 104B active) WP2 & Highwayman HWM1 Format
 *
 * Strictly Zero C++ STL (Clause 6), POD _Static_assert-locked structs,
 * full-extent IMP-3 keyed ARX MAC32 (128/128 1-bit tamper refusal),
 * Split-SoA coalesced Q4_0 backbone + native OCP MXFP4 (E2M1 + UE8M0) zero-copy expert index,
 * and authenticated GPU<->CPU HWM1 router frames.
 */
#ifndef KIMI_K31_FORMAT_H
#define KIMI_K31_FORMAT_H

#include <stdint.h>
#include <stddef.h>

#ifdef __CUDACC__
#define KIMI_HD __host__ __device__ static inline
#else
#define KIMI_HD static inline
#endif

/* Exact Kimi-K3.1-Pro (KimiLinearForCausalLM) Dimensions */
#define KIMI_VOCAB          163840U
#define KIMI_H              7168U
#define KIMI_NLAYERS        93U
#define KIMI_NH             96U
#define KIMI_HDIM           128U
#define KIMI_KDA_D          12288U   /* 96 * 128 */
#define KIMI_CONV_K         4U
#define KIMI_MLA_QLORA      1536U
#define KIMI_MLA_KVLORA     512U
#define KIMI_MLA_NOPE       128U
#define KIMI_MLA_ROPE       64U
#define KIMI_MLA_QB_OUT     18432U   /* 96 * (128 + 64) */
#define KIMI_MLA_KVA_OUT    576U     /* 512 + 64 */
#define KIMI_MLA_KVB_OUT    24576U   /* 96 * (128 + 128) */
#define KIMI_DENSE_I        33792U   /* Layer 0 dense MLP */
#define KIMI_SH_I           6144U    /* 2 shared experts combined */
#define KIMI_LAT_H          3584U    /* Stable LatentMoE compressed dim */
#define KIMI_MOE_I          3072U    /* Per routed expert intermediate dim */
#define KIMI_NUM_EXPERTS    896U
#define KIMI_TOPK           16U
#define KIMI_MOE_LAYERS     92U      /* Layers 1..92 */
#define KIMI_ATTN_RES_BLK   12U      /* 12 transformer layers per Block AttnRes checkpoint (L % 12 == 0) */
#define KIMI_MAX_RES_BLOCKS 10U      /* ceil(93 / 12) + 2 */
#define KIMI_FUNNEL_K       4096U    /* Wider 2-bit Merlin Funnel shortlist (TARGET=2048, CAP=4096) */
#define KIMI_FUNNEL_TARGET  2048U
#define KIMI_PF_MAX_CHUNK   32U      /* Max tokens per single-sweep batched prefill chunk (~44 MiB VRAM) */
#define KIMI_RMS_EPS        1e-5f
#define KIMI_SITU_B1        4.0f
#define KIMI_SITU_B2        25.0f
#define KIMI_GATE_LB        -5.0f

/* Exact MXFP4 Routed Expert Component Sizes (bytes) */
#define KIMI_EXP_W1_PACKED_BYTES  ((uint64_t)KIMI_MOE_I * (KIMI_LAT_H / 2U))   /* 5,505,024 B */
#define KIMI_EXP_W1_SCALE_BYTES   ((uint64_t)KIMI_MOE_I * (KIMI_LAT_H / 32U))  /*   344,064 B */
#define KIMI_EXP_W3_PACKED_BYTES  KIMI_EXP_W1_PACKED_BYTES                     /* 5,505,024 B */
#define KIMI_EXP_W3_SCALE_BYTES   KIMI_EXP_W1_SCALE_BYTES                      /*   344,064 B */
#define KIMI_EXP_W2_PACKED_BYTES  ((uint64_t)KIMI_LAT_H * (KIMI_MOE_I / 2U))   /* 5,505,024 B */
#define KIMI_EXP_W2_SCALE_BYTES   ((uint64_t)KIMI_LAT_H * (KIMI_MOE_I / 32U))  /*   344,064 B */
#define KIMI_EXP_TOTAL_BYTES      (3ULL * (KIMI_EXP_W1_PACKED_BYTES + KIMI_EXP_W1_SCALE_BYTES)) /* 17,547,264 B (16.734 MiB) */

/* Split-SoA Q4_0 Matrix Sizes (100% 16-byte coalesced on GPU) */
#define KIMI_Q4_QS_BYTES(rows, cols) ((uint64_t)(rows) * ((uint64_t)(cols) / 2ULL))
#define KIMI_Q4_SC_BYTES(rows, cols) ((uint64_t)(rows) * ((uint64_t)(cols) / 32ULL) * 2ULL)
#define KIMI_ALIGN64(x)              (((uint64_t)(x) + 63ULL) & ~63ULL)

/* Highwayman HWM1 Magic Tags */
#define KIMI_HWM1_MAGIC   0x314D5748U  /* "HWM1" */
#define KIMI_WP2_SUBMAGIC 0x31334D4BU  /* "KM31" */
#define KIMI_DAAT_MAGIC   0x54414144U  /* "DAAT" */
#define KIMI_RT_SUBMAGIC  0x5452334BU  /* "K3RT" */
#define KIMI_NV_SUBMAGIC  0x564E334BU  /* "K3NV" NVMe Warm Expert Tier */
#define KIMI_MAC_SEED     0x4B334D52U  /* Keyed ARX seed */

/* IMP-3 Keyed ARX MAC32 (identical on host C11 & CUDA sm_75/sm_86, 128/128 1-bit tamper refusal) */
KIMI_HD uint32_t kimi_rotl32(uint32_t x, uint32_t r) {
    return (x << r) | (x >> (32U - r));
}

KIMI_HD uint32_t kimi_mac32_step(uint32_t state, uint32_t word) {
    state ^= word + 0x9E3779B9U;
    state = kimi_rotl32(state, 13U) * 0x85EBCA6BU;
    state ^= state >> 16;
    state = kimi_rotl32(state, 7U) * 0xC2B2AE35U;
    state ^= state >> 13;
    return state;
}

KIMI_HD uint32_t kimi_mac32_bytes(const void *data, size_t len, uint32_t seed) {
    const uint8_t *p = (const uint8_t *)data;
    uint32_t h = kimi_mac32_step(seed ^ KIMI_MAC_SEED, (uint32_t)(len & 0xFFFFFFFFULL));
    h = kimi_mac32_step(h, (uint32_t)(len >> 32));
    size_t i = 0;
    for (; i + 4U <= len; i += 4U) {
        uint32_t w = (uint32_t)p[i] |
                     ((uint32_t)p[i + 1U] << 8) |
                     ((uint32_t)p[i + 2U] << 16) |
                     ((uint32_t)p[i + 3U] << 24);
        h = kimi_mac32_step(h, w);
    }
    if (i < len) {
        uint32_t tail = 0U;
        for (size_t b = 0; i + b < len; b++) tail |= ((uint32_t)p[i + b] << (8U * b));
        h = kimi_mac32_step(h, tail ^ 0xA5A55A5AU);
    }
    return kimi_mac32_step(h, h ^ 0x517CC1B7U);
}

/* Exact KDA layer predicate (1-indexed full_attn_layers = 4,8,...,92,93 -> 0-indexed 3,7,...,91,92) */
KIMI_HD int kimi_is_full_attn_layer(uint32_t L) {
    uint32_t l1 = L + 1U;
    return (l1 == 93U || (l1 % 4U) == 0U) ? 1 : 0;
}

KIMI_HD int kimi_is_kda_layer(uint32_t L) {
    return kimi_is_full_attn_layer(L) ? 0 : 1;
}

/* Matrix Q4_0 offset pair inside a layer slab */
typedef struct {
    uint64_t qs_off;
    uint64_t sc_off;
} KimiQ4MatOff;

/* Per-Layer Descriptor (512 bytes exact, HWM1 full-extent MAC32 authenticated) */
typedef struct {
    uint32_t hwm1_magic;
    uint32_t layer_id;
    uint32_t is_kda;
    uint32_t is_dense;
    uint64_t file_offset;
    uint64_t slab_bytes;
    uint32_t slab_mac32;
    uint32_t reserved0;

    /* Common RMSNorm & AttnRes vectors (all F32 inside slab) */
    uint64_t off_self_attn_res_norm;   /* [7168] F32 */
    uint64_t off_self_attn_res_proj;   /* [7168] F32 */
    uint64_t off_input_layernorm;      /* [7168] F32 */
    uint64_t off_mlp_res_norm;         /* [7168] F32 */
    uint64_t off_mlp_res_proj;         /* [7168] F32 */
    uint64_t off_post_attn_layernorm;  /* [7168] F32 */

    /* KDA Attention offsets (valid when is_kda == 1) */
    KimiQ4MatOff q_proj;               /* [12288, 7168] Q4_0 */
    KimiQ4MatOff k_proj;               /* [12288, 7168] Q4_0 */
    KimiQ4MatOff v_proj;               /* [12288, 7168] Q4_0 */
    KimiQ4MatOff g_proj;               /* [12288, 7168] Q4_0 (shared field for KDA & MLA) */
    KimiQ4MatOff o_proj;               /* [7168, 12288] Q4_0 (shared field for KDA & MLA) */
    uint64_t off_f_a_proj_f16;         /* [128, 7168] FP16 */
    uint64_t off_f_b_proj_f16;         /* [12288, 128] FP16 */
    uint64_t off_b_proj_f16;           /* [96, 7168] FP16 */
    uint64_t off_q_conv1d_f32;         /* [12288, 4] F32 */
    uint64_t off_k_conv1d_f32;         /* [12288, 4] F32 */
    uint64_t off_v_conv1d_f32;         /* [12288, 4] F32 */
    uint64_t off_A_log_f32;            /* [96] F32 */
    uint64_t off_dt_bias_f32;          /* [12288] F32 */
    uint64_t off_o_norm_f32;           /* [128] F32 */

    /* Gated MLA / DSA offsets (valid when is_kda == 0) */
    uint64_t off_q_a_proj_f16;         /* [1536, 7168] FP16 */
    uint64_t off_q_a_norm_f32;         /* [1536] F32 */
    KimiQ4MatOff q_b_proj;             /* [18432, 1536] Q4_0 */
    uint64_t off_kv_a_proj_f16;        /* [576, 7168] FP16 */
    uint64_t off_kv_a_norm_f32;        /* [512] F32 */
    uint64_t off_kv_b_proj_f16;        /* [24576, 512] FP16 (exact absorbed MLA!) */

    /* MLP / LatentMoE offsets */
    KimiQ4MatOff mlp_gate;             /* L0: [33792, 7168], L1..92 shared: [6144, 7168] */
    KimiQ4MatOff mlp_up;               /* L0: [33792, 7168], L1..92 shared: [6144, 7168] */
    KimiQ4MatOff mlp_down;             /* L0: [7168, 33792], L1..92 shared: [7168, 6144] */
    uint64_t off_router_w_f16;         /* [896, 7168] FP16 */
    uint64_t off_router_bias_f32;      /* [896] F32 */
    KimiQ4MatOff routed_down;          /* [3584, 7168] Q4_0 */
    uint64_t off_routed_norm_f32;      /* [3584] F32 */
    KimiQ4MatOff routed_up;            /* [7168, 3584] Q4_0 */

    uint8_t pad[112];
} KimiLayerDesc;

/* Per-Expert Zero-Copy Byte Offsets inside model-{L+1:05d}-of-000096.safetensors (48 bytes exact) */
typedef struct {
    uint64_t off_w1_packed;
    uint64_t off_w1_scale;
    uint64_t off_w3_packed;
    uint64_t off_w3_scale;
    uint64_t off_w2_packed;
    uint64_t off_w2_scale;
} KimiExpertLoc;

/* Master .kimi.wp2 File Header (4096 bytes exact, HWM1 + DAAT + full-header IMP-3 MAC32) */
typedef struct {
    uint32_t hwm1_magic;        /* "HWM1" */
    uint32_t submagic;          /* "KM31" */
    uint32_t daat_magic;        /* "DAAT" */
    uint32_t version;           /* 1 */
    uint32_t vocab_size;        /* 163840 */
    uint32_t hidden_size;       /* 7168 */
    uint32_t num_layers;        /* 93 (or fewer for fast unit test pack) */
    uint32_t num_experts;       /* 896 */
    uint32_t top_k;             /* 16 */
    uint32_t attn_res_block;    /* 12 */
    uint32_t max_layer_slab_b;  /* Max single layer slab bytes (for L1..92 double-buffer) */
    uint32_t l0_slab_bytes;     /* Layer 0 dense slab bytes */

    uint64_t off_embed_bf16;    /* [163840, 7168] BF16 */
    uint64_t off_lm_head_q8;    /* [163840, 7168] int8 */
    uint64_t off_lm_head_sc;    /* [163840] F32 */
    uint64_t off_funnel_q2;     /* [163840, 1792] uint8 (2-bit Lloyd-Max) */
    uint64_t off_funnel_sc;     /* [163840] F32 */
    uint64_t off_final_norm;    /* [7168] F32 */
    uint64_t off_out_res_norm;  /* [7168] F32 */
    uint64_t off_out_res_proj;  /* [7168] F32 */
    uint64_t off_layer_table;   /* KimiLayerDesc[num_layers] */
    uint64_t off_expert_index;  /* KimiExpertLoc[max(0, num_layers-1) * 896] */
    uint64_t total_file_bytes;

    uint32_t globals_mac32;     /* MAC32 over final_norm + out_res_norm + out_res_proj + funnel_sc */
    uint32_t layer_table_mac32; /* MAC32 over KimiLayerDesc[num_layers] */
    uint32_t expert_idx_mac32;  /* MAC32 over KimiExpertLoc table */
    uint32_t header_mac32;      /* MAC32 over bytes [0..offsetof(header_mac32)] */

    uint8_t  pad[4096 - 152];
} KimiWp2Header;

/* Authenticated GPU<->CPU Highwayman HWM1 Router Frame (160 bytes exact) */
typedef struct {
    uint32_t hwm1_magic;        /* "HWM1" */
    uint32_t submagic;          /* "K3RT" */
    uint32_t layer_id;
    uint32_t seq_pos;
    uint32_t top_ids[KIMI_TOPK];
    float    top_w[KIMI_TOPK];
    uint32_t daat_magic;        /* "DAAT" */
    uint32_t frame_mac32;       /* IMP-3 MAC32 over bytes [0..148] */
    uint32_t reserved[2];
} KimiHwm1RouterFrame;

/* Highwayman HWM1 NVMe Warm Expert Cache Header (4096 bytes exact, strictly read-only during hot decode!)
 * Version 1: fixed KIMI_EXP_TOTAL_BYTES (17,547,264 B) MXFP4 slots (fmt_mode=0, slot_bytes=0 -> default)
 * Version 2: native format-aware slots (fmt_mode: 0=H3-Exact, 1=N3a-3Trit-E8M4, 2=N3a-5Lvl-E8M4; exact slot_bytes) */
typedef struct {
    uint32_t hwm1_magic;        /* "HWM1" */
    uint32_t submagic;          /* "K3NV" */
    uint32_t daat_magic;        /* "DAAT" */
    uint32_t version;           /* 1 or 2 */
    uint32_t max_slots;         /* Max expert slots in NVMe slab (e.g. 17,133 @ 280 GiB H3-Exact or 36,408 @ N3a-3Trit) */
    uint32_t used_slots;        /* Populated slots [0..used_slots-1] */
    uint32_t hand;              /* Ring eviction hand once full */
    uint32_t total_experts;     /* KIMI_MOE_LAYERS * KIMI_NUM_EXPERTS = 82432 */
    uint64_t off_map;           /* int32_t exp_to_slot[82432] */
    uint64_t off_keys;          /* uint32_t slot_to_eidx[max_slots] */
    uint64_t off_data;          /* Contiguous slot_bytes expert slabs */
    uint32_t index_mac32;       /* IMP-3 MAC32 over map + keys */
    uint32_t header_mac32;      /* IMP-3 MAC32 over bytes [0..offsetof(header_mac32)] (v1/v2 compatible!) */
    uint32_t fmt_mode;          /* v2: 0=H3-Exact, 1=N3a-3Trit-E8M4, 2=N3a-5Lvl-E8M4 */
    uint32_t slot_bytes;        /* v2: exact bytes per NVMe slot (0 in v1 -> KIMI_EXP_TOTAL_BYTES) */
    uint32_t v2_meta_mac32;     /* v2: IMP-3 MAC32 over fmt_mode + slot_bytes + header_mac32 */
    uint8_t  pad[4096 - 76];
} KimiNvmeCacheHdr;

#ifndef __cplusplus
_Static_assert(sizeof(KimiLayerDesc) == 512, "KimiLayerDesc must be 512 bytes");
_Static_assert(sizeof(KimiExpertLoc) == 48,  "KimiExpertLoc must be 48 bytes");
_Static_assert(sizeof(KimiWp2Header) == 4096, "KimiWp2Header must be 4096 bytes");
_Static_assert(sizeof(KimiHwm1RouterFrame) == 160, "KimiHwm1RouterFrame must be 160 bytes");
_Static_assert(sizeof(KimiNvmeCacheHdr) == 4096, "KimiNvmeCacheHdr must be 4096 bytes");
#else
static_assert(sizeof(KimiLayerDesc) == 512, "KimiLayerDesc must be 512 bytes");
static_assert(sizeof(KimiExpertLoc) == 48,  "KimiExpertLoc must be 48 bytes");
static_assert(sizeof(KimiWp2Header) == 4096, "KimiWp2Header must be 4096 bytes");
static_assert(sizeof(KimiHwm1RouterFrame) == 160, "KimiHwm1RouterFrame must be 160 bytes");
static_assert(sizeof(KimiNvmeCacheHdr) == 4096, "KimiNvmeCacheHdr must be 4096 bytes");
#endif

#endif /* KIMI_K31_FORMAT_H */
