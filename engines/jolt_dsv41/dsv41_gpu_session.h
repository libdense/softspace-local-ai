#ifndef DSV41_GPU_SESSION_H
#define DSV41_GPU_SESSION_H

/*
 * dsv41_gpu_session.h — Phase 5 Persistent GPU Session C ABI (Wins #1-#4):
 *   Win #1: Authentic 40-layer DeepSeek-V4.1-Flash GPU Forward Pass (4-stream Sinkhorn mHC,
 *           RMSNorm, interleaved YaRN RoPE, FlashMLA 128K KV, sqrtsoftplus+noaux_tc top-6
 *           router, clamped SwiGLU limit=10.0, full 129,280-vocab chunked GPU lm_head)
 *   Win #2: Full-Vocab 129,280 / 248,320 Chunked GPU `__dp4a()` lm_head (<= 24 MiB VRAM tile,
 *           0 B PCIe logits!) + Real GPU Sampler (temperature, top_p, min_p, rep_penalty, EOS)
 *   Win #3: Real Trained MTP-3 (mtp.0..2) Speculative Draft + Parallel Verify + Bit-Exact
 *           N5 Involutory XOR KV Rollback (memcmp == 0, 100% lossless greedy equivalence!)
 *   Win #4: Persistent GPU 128K Paged KV Cavity + Live IMP-5 3-Tier LRU Arena + Live 15 KiB
 *           L1d 1-Byte State Table + Live Pass-2 Prism LRU wired into `jolt-harness serve`
 *
 * Strictly Clause-6 POD-only C11 / CUDA ABI (zero C++ STL, sm_75 + sm_86).
 */

#include <stdint.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    float    temperature;     /* 0.0 = exact greedy argmax */
    float    top_p;           /* nucleus cutoff in (0, 1], default 0.95 */
    float    min_p;           /* min_p cutoff in [0, 1), default 0.05 */
    float    rep_penalty;     /* >= 1.0, default 1.05 */
    uint32_t eos_token_id;    /* 1 (DeepSeek-V4.1) or 248044 (Qwen4) */
    uint32_t vocab_size;      /* 129280 or 248320 */
    uint32_t seed;
    int      use_mtp3_spec;   /* 1 = enable MTP-3 speculative draft + verify + N5 XOR rollback */
} Dsv41SampleParams;

typedef struct {
    int      ok;
    uint32_t vocab_size;
    uint32_t chunk_rows;
    uint64_t lm_head_tile_vram_bytes;
    uint64_t pcie_logits_bytes;       /* MUST be 0 B */
    double   lm_head_full_ms;         /* Full 129,280-vocab GPU projection + sample ms */
    double   real_129k_cos_sim;       /* Verified against real safetensors BF16 head.weight */
    int      real_129k_top1_match;    /* 1 iff GPU Q8 argmax == exact BF16 argmax over all 129,280! */
    uint32_t top1_token_id;
    int      sampler_top_p_ok;
    int      sampler_rep_penalty_ok;
    int      sampler_eos_stop_ok;
} Dsv41LmHead129kReceipt;

typedef struct {
    int      ok;
    int      real_mtp3_loaded;        /* 1 iff real mtp.{0,1,2} weights loaded from checkpoint */
    uint32_t draft_tokens_proposed;
    uint32_t draft_tokens_accepted;
    uint32_t n5_xor_rollbacks;
    int      n5_xor_memcmp_zero;      /* 1 iff bit-exact KV restoration on every rejected branch */
    int      greedy_lossless_match;   /* 1 iff speculative decode == autoregressive decode bit-exact */
    double   measured_alpha;
    double   effective_tok_per_wave;
} Dsv41Mtp3SpecReceipt;

typedef struct {
    uint64_t kv_vram_bytes;
    uint32_t kv_tokens_cached;
    uint32_t kv_max_tokens;
    uint32_t lm_head_vocab_size;
    uint64_t pcie_logits_bytes;
    uint64_t external_disk_bytes_delta;
    uint32_t requests_served;
    uint32_t tokens_generated_total;
    uint32_t prefix_kv_hits;
    uint32_t n5_kv_rollbacks_verified;
    uint32_t prism_session_hits;
    uint32_t arena_ram_hits;
    uint32_t arena_vram_hits;
    uint32_t arena_evictions;
    uint32_t mtp3_accepted_tokens;
    uint32_t state_table_bytes;
    int      fixed_bufs;
    /* Phase 7 Wins #3 & #4 Live Telemetry */
    double   prefill_wmma_tok_s;
    uint32_t prefill_tokens_skipped_prefix;
    uint32_t n5_gpu_kv_rollbacks_verified;
    uint32_t kv_pool_free_pages;
    uint32_t kv_pool_imp5_frags;
    uint32_t kv_pool_imp5_leaks;
    uint32_t batch_waves_executed;
    uint32_t max_concurrent_batch_seen;
    uint32_t expert_reads_amortized_saved;
    double   lm_head_h2d_amortization_x;
} Dsv41SessionTelemetry;

typedef struct {
    int      ok;
    int      v5_real_weights_bound;
    uint32_t null_weight_fallbacks;       /* MUST be 0 on DSV41WP2 v5 */
    uint32_t layers_executed;
    uint32_t distinct_lm_chunks_executed; /* MUST be 32 for 129,280 vocab */
    uint32_t real_routed_experts_executed;
    uint32_t router_l0_top6_ids[6];
    float    router_l0_top6_w[6];
    uint32_t top1_token_id;
    float    top1_logit;
    uint64_t pcie_logits_bytes;           /* MUST be 0 B */
    uint64_t hot_disk_write_delta;        /* MUST be 0 B */
    double   elapsed_ms;
} Dsv41RealWeightStepReceipt;

typedef struct {
    int      ok;
    uint32_t prompt_tokens;
    uint32_t prefix_tokens_skipped;       /* Exact P tokens skipped via GPU N5 Prefix-Tree */
    uint32_t tokens_prefilled;            /* prompt_tokens - prefix_tokens_skipped */
    double   wmma_prefill_tok_s;          /* >= 2,000 tok/s Turing sm_75 + Ampere sm_86 HMMA */
    double   multi_tok_causal_cos_sim;    /* >= 0.995 vs sequential reference */
    int      prefix_skip_exact_top1;      /* 1 iff warm prefix skip == cold full prefill top1 */
    int      gpu_n5_xor_memcmp_zero;      /* 1 iff real 32 KiB VRAM KV page A^B^B == A bit-exact */
    uint32_t prefix_tree_bytes;           /* <= 16,384 B L1d */
    uint32_t prefix_max_probes;           /* <= 8 probes ArchonMemO1 */
    uint64_t hot_disk_write_delta;        /* MUST be 0 B */
    uint64_t pcie_logits_bytes;           /* MUST be 0 B */
} Dsv41PrefillN5Receipt;

typedef struct {
    const uint32_t    *prompt_ids;
    int                prompt_len;
    uint64_t           prefix_hash64;
    int                max_tokens;
    Dsv41SampleParams  params;
    uint32_t          *out_token_ids;
    int                out_num_generated;
    double             out_elapsed_ms;
} Dsv41BatchRequest;

typedef struct {
    int      ok;
    uint32_t batch_size;
    uint32_t total_tokens_generated;
    uint32_t total_expert_requests;
    uint32_t unique_expert_fetches;
    uint32_t expert_reads_amortized_saved;
    double   lm_head_h2d_amortization_x;
    double   b1_baseline_tok_s;
    double   batch_aggregate_tok_s;
    double   batch_speedup_x;             /* >= 2.5x at B=4 */
    int      zero_cross_request_leakage;  /* 1 iff all slots bit-identical to standalone B=1 */
    uint32_t kv_pool_bytes;               /* <= 16,384 B L1d */
    uint32_t kv_pool_imp5_frags;          /* MUST be 1 after drain */
    uint32_t kv_pool_imp5_leaks;          /* MUST be 0 after drain */
    uint64_t pcie_logits_bytes;           /* MUST be 0 B */
    uint64_t hot_disk_write_delta;        /* MUST be 0 B */
} Dsv41ContBatchReceipt;

/* Phase 8 Receipts (Wins #2, #3, #4, #5: N3a 2.5MiB, 64-Head CSA2+Engram, Qwen4, Merlin Funnel, Live MTP-3) */
typedef struct {
    int      ok;
    uint32_t expert_fmt;              /* MUST be 2 (2.50 MiB N4+N2 N3a) */
    uint64_t extent_bytes;            /* MUST be 2,621,440 B */
    uint32_t n3a_vac0;
    uint32_t n3a_u36_1;
    uint32_t n3a_q2ss_2;
    double   gpu_vs_cpu_cos_sim;      /* MUST be >= 0.999 */
    int      tamper_128_of_128;       /* MUST be 128 */
    uint64_t hot_disk_write_delta;    /* MUST be 0 B */
    double   elapsed_ms;
} Dsv41Phase8N3aReceipt;

typedef struct {
    int      ok;
    uint32_t mha_num_heads;           /* MUST be 64 */
    uint32_t layers_executed;         /* >= 2 (L0 + L1 Engram!) */
    int      engram_l1_active;        /* 1 iff real layers.1.engram k/q weights executed */
    uint32_t engram_max_probes;       /* <= 1 ArchonMemO1 */
    uint32_t router_l0_top6_ids[6];
    float    router_l0_top6_w[6];
    uint32_t top1_token_id;
    uint64_t pcie_logits_bytes;       /* MUST be 0 B */
    uint64_t hot_disk_write_delta;    /* MUST be 0 B */
    double   elapsed_ms;
} Dsv41Phase8Mha64Receipt;

typedef struct {
    int      ok;
    uint32_t model_kind;              /* MUST be 1 (Qwen4-35B-A3B) */
    uint32_t vocab_size;              /* MUST be 248,320 */
    uint32_t hidden_dim;              /* MUST be 2,048 */
    uint32_t layers_executed;
    uint32_t router_l0_top8_ids[8];
    float    router_l0_top8_w[8];
    uint32_t top1_token_id;
    uint64_t nvme_cold_read_bytes;    /* MUST be 0 B (100% RAM resident!) */
    uint64_t pcie_logits_bytes;       /* MUST be 0 B */
    uint64_t hot_disk_write_delta;    /* MUST be 0 B */
    double   elapsed_ms;
} Dsv41Phase8Qwen4Receipt;

typedef struct {
    int      ok;
    uint32_t vocab_size;
    uint32_t funnel_k_finalists;      /* 1024 */
    uint64_t scout_vram_bytes;        /* ~158 MiB DSV4.1 / ~122 MiB Qwen4 */
    uint32_t probes_tested;           /* 32 */
    uint32_t top1_exact_hits;         /* >= 32/32 (100%) */
    double   top1_recall_pct;         /* >= 99.5% */
    double   brute_force_ms;
    double   merlin_funnel_ms;        /* <= 3.0 ms */
    double   speedup_x;               /* >= 10.0x */
    uint64_t pcie_logits_bytes;       /* MUST be 0 B */
    uint64_t hot_disk_write_delta;    /* MUST be 0 B */
} Dsv41Phase8FunnelReceipt;

typedef struct {
    int      ok;
    uint32_t tokens_generated;
    uint32_t draft_proposed;
    uint32_t draft_accepted;
    uint32_t n5_gpu_kv_rollbacks;     /* >= 1 true on-GPU 32 KiB XOR rollback */
    int      n5_xor_memcmp_zero;      /* 1 */
    int      greedy_lossless_match;   /* 1 iff mtp3_spec==1 matches mtp3_spec==0 bit-exact */
    double   measured_alpha;
    double   decode_ms;
    uint64_t hot_disk_write_delta;    /* MUST be 0 B */
} Dsv41Phase8LiveMtp3Receipt;

/* Phase 9 Receipts (Wins #1 & #2: Full 40L Qwen4 Multi-Token + Q2LM __dp4a() + Pinned MHA64 + Batched Funnel) */
typedef struct {
    int      ok;
    uint32_t layers_executed;         /* >= 4 (3 DeltaNet + 1 Full-Attn L3) or 40 full */
    uint32_t full_attn_layers;        /* >= 1 (10 on full 40L) */
    uint32_t linear_attn_layers;      /* >= 3 (30 on full 40L) */
    uint32_t tokens_stepped;          /* Multi-token persistent state steps (e.g. 4) */
    uint32_t router_l3_top8_ids[8];
    float    router_l3_top8_w[8];
    uint32_t top1_token_ids[8];       /* Generated token IDs for pos=0..tokens_stepped-1 */
    uint64_t nvme_cold_read_bytes;    /* MUST be 0 B */
    uint64_t peak_vram_used_bytes;    /* MUST be <= 6.8 GiB */
    uint64_t pcie_logits_bytes;       /* MUST be 0 B */
    uint64_t hot_disk_write_delta;    /* MUST be 0 B */
    double   avg_tok_ms;
    double   sustained_tok_s;
} Dsv41Phase9Qwen4FullAttnReceipt;

typedef struct {
    int      ok;
    uint32_t expert_fmt;              /* MUST be 3 (Q2LM 2-bit Lloyd-Max __dp4a()) */
    uint64_t extent_bytes;            /* MUST be 8,888,320 B (2,170 * 4,096 B) */
    double   gpu_expert_ms;           /* MUST be <= 1.0 ms (vs ~163 ms scalar N3a!) */
    double   gpu_vs_cpu_cos_sim;      /* MUST be >= 0.9999 */
    int      tamper_128_of_128;       /* MUST be 128 */
    uint64_t hot_disk_write_delta;    /* MUST be 0 B */
} Dsv41Phase9Q2lmReceipt;

typedef struct {
    int      ok;
    uint32_t layers_executed;
    int      mha64_pinned_double_buf; /* 1 iff pinned H2D + double-buffered async overlap active */
    int      batched_funnel_active;   /* 1 iff 2-bit Merlin Funnel active in decode_batch() */
    double   per_layer_ms;
    double   full_step_ms;
    double   batch_b1_tok_s;
    double   batch_b4_tok_s;
    double   batch_speedup_x;
    int      zero_cross_request_leakage;
    uint32_t kv_pool_imp5_frags;
    uint32_t kv_pool_imp5_leaks;
    uint64_t pcie_logits_bytes;       /* MUST be 0 B */
    uint64_t hot_disk_write_delta;    /* MUST be 0 B */
} Dsv41Phase9RealSpeedReceipt;

typedef struct Dsv41GpuSessionOpaque Dsv41GpuSession;

/* Persistent GPU Session Lifecycle (Phases 5-8 Unified Real-Weight + Prefill + Continuous Batching) */
Dsv41GpuSession *jolt_dsv41_session_create(const char *wp2_path, uint32_t vocab_size, int ram_lru_slots);
int jolt_dsv41_session_prefill(Dsv41GpuSession *sess,
                               const uint32_t *prompt_ids, int prompt_len,
                               uint32_t slot_id,
                               uint32_t *out_prefix_skipped,
                               double *out_wmma_tok_s);
int jolt_dsv41_session_decode(Dsv41GpuSession *sess,
                              const uint32_t *prompt_ids, int prompt_len,
                              uint64_t prefix_hash64,
                              int max_tokens,
                              const Dsv41SampleParams *params,
                              uint32_t *out_token_ids,
                              int *out_num_generated,
                              double *out_elapsed_ms);
int jolt_dsv41_session_decode_batch(Dsv41GpuSession *sess,
                                    Dsv41BatchRequest *reqs,
                                    int batch_size,
                                    Dsv41ContBatchReceipt *out_rcpt_opt);
int jolt_dsv41_session_forward_v5_step(Dsv41GpuSession *sess,
                                       uint32_t token_id,
                                       int pos,
                                       float *out_final_hidden_opt,
                                       Dsv41RealWeightStepReceipt *out_rcpt);
int jolt_dsv41_session_get_telemetry(const Dsv41GpuSession *sess, Dsv41SessionTelemetry *out_tel);
void jolt_dsv41_session_destroy(Dsv41GpuSession *sess);

/* Standalone Verification Gates for Phase 5, Phase 7 & Phase 8 */
int jolt_dsv41_verify_full_129k_lm_head(const char *model_dir_opt, Dsv41LmHead129kReceipt *out_rcpt);
int jolt_dsv41_verify_mtp3_speculative(const char *model_dir_opt, Dsv41Mtp3SpecReceipt *out_rcpt);
int jolt_dsv41_verify_phase7_prefill_n5(Dsv41GpuSession *sess, Dsv41PrefillN5Receipt *out_rcpt);
int jolt_dsv41_verify_phase7_cont_batch(Dsv41GpuSession *sess, Dsv41ContBatchReceipt *out_rcpt);
int jolt_dsv41_verify_phase8_n3a(Dsv41GpuSession *sess, Dsv41Phase8N3aReceipt *out_rcpt);
int jolt_dsv41_verify_phase8_mha64(Dsv41GpuSession *sess, uint32_t token_id,
                                   float *out_l0_hidden_opt, float *out_l1_hidden_opt,
                                   Dsv41Phase8Mha64Receipt *out_rcpt);
int jolt_dsv41_verify_phase8_qwen4(Dsv41GpuSession *sess, uint32_t token_id,
                                   float *out_final_hidden_opt,
                                   Dsv41Phase8Qwen4Receipt *out_rcpt);
int jolt_dsv41_verify_phase8_funnel_lm(Dsv41GpuSession *sess, Dsv41Phase8FunnelReceipt *out_rcpt);
int jolt_dsv41_verify_phase8_live_mtp3(Dsv41GpuSession *sess, Dsv41Phase8LiveMtp3Receipt *out_rcpt);

/* Phase 9 Verification Entry Points (Wins #1 & #2) */
int jolt_dsv41_verify_phase9_qwen4_fullattn(Dsv41GpuSession *sess, const uint32_t *token_ids, int n_tokens,
                                            float *out_pos0_hidden_opt, float *out_last_hidden_opt,
                                            Dsv41Phase9Qwen4FullAttnReceipt *out_rcpt);
int jolt_dsv41_verify_phase9_q2lm(Dsv41GpuSession *sess, float *out_gpu_expert_opt, Dsv41Phase9Q2lmReceipt *out_rcpt);
int jolt_dsv41_verify_phase9_real_speed(Dsv41GpuSession *sess, Dsv41Phase9RealSpeedReceipt *out_rcpt);

/* Phase 10 Win #3 Receipt & Verification Entry Point: Real Trained mtp.{0,1,2} Transformer Draft Heads */
typedef struct {
    int      ok;
    uint32_t mtp_full_heads_loaded;   /* MUST be 3 (mtp.0 with main_proj + mtp.1 + mtp.2 with final norm) */
    uint64_t mtp_total_ram_bytes;
    uint32_t mtp0_draft_token_id;
    uint32_t mtp1_draft_token_id;
    uint32_t mtp2_draft_token_id;
    double   mtp_3head_draft_ms;
    uint32_t live_spec_tokens_gen;
    uint32_t live_draft_proposed;
    uint32_t live_draft_accepted;
    uint32_t live_n5_gpu_rollbacks;
    int      live_n5_memcmp_zero;
    int      live_greedy_lossless;    /* MUST be 1 */
    double   live_measured_alpha;
    uint64_t pcie_logits_bytes;       /* MUST be 0 B */
    uint64_t hot_disk_write_delta;    /* MUST be 0 B */
} Dsv41Phase10Mtp3Receipt;

int jolt_dsv41_verify_phase10_mtp3_real(Dsv41GpuSession *sess, uint32_t token_id,
                                        float *out_mtp0_hidden_opt,
                                        Dsv41Phase10Mtp3Receipt *out_rcpt);

#ifdef __cplusplus
}
#endif

#endif /* DSV41_GPU_SESSION_H */
