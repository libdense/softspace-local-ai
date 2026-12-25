/*
 * kimi_k31_session.h — Pure-Softspace C API for Kimi-K3.1-Pro (2.8T / 104B active)
 */
#ifndef KIMI_K31_SESSION_H
#define KIMI_K31_SESSION_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct KimiK31Session KimiK31Session;

typedef struct {
    float    temperature;
    float    top_p;
    float    rep_penalty;
    uint32_t eos_token_id;
    uint32_t seed;
    int      exact_lm_head;   /* 0 = 2-bit Merlin Funnel (CAP=4096, default), 1 = full 163,840 Q8 scan */
    int      spec_draft_k;    /* 0 = standard decode, 1..16 = ScCavityTree16K zero-cost IPR speculative tree decode */
    int      expert_fmt_mode; /* 0=H3-Exact, 1=N3a-3Trit, 2=N3a-5Lvl, 3=H32-D4-2B, 4=H32-E8V-2B, 5=H32-E8V-2.5B */
    float    sleep_rel_tau;   /* Campaign P3: N3a=0 quiet sleep threshold w_k < tau * w_0 (0.0 = off, exact!) */
    float    sleep_cum_mass;  /* Campaign P3: N3a=0 cumulative router mass cutoff (0.0 = off, e.g. 0.90..0.95) */
    int      sleep_late_k;    /* Campaign P3: N3a=0 late-layer (L>=61) active expert cap (0 = off, e.g. 10..12) */
    int      disable_code_pld;/* Wave C4: 0 = CodePLD-N6 + 2-way forks ON (default), 1 = legacy linear scan */
} KimiSampleParams;

typedef struct {
    uint32_t tokens_generated;
    uint32_t prompt_tokens;
    uint64_t vram_exp_hits;
    uint64_t ram_exp_hits;
    uint64_t nvme_exp_hits;
    uint64_t hdd_exp_reads;
    uint64_t hwm1_frames_verified;
    uint64_t pcie_logits_bytes;
    uint64_t hot_disk_write_delta;
    double   prefill_ms;
    double   decode_ms;
    double   backbone_h2d_ms;
    double   nvme_io_ms;
    double   expert_io_ms;
    double   funnel_lm_ms;
    uint64_t vram_used_bytes;
    uint64_t prefill_unique_experts;
    uint64_t prefill_total_expert_reqs;
    uint64_t spec_drafts_proposed;
    uint64_t spec_drafts_accepted;
    uint64_t spec_verify_sweeps;
    uint64_t spec_n5_rewinds;
    uint64_t vac_blocks_skipped;
    uint64_t n3a_experts_slept;         /* Campaign P3: experts kept asleep at n3a=0 (0 I/O, 0 PCIe, 0 FLOPs!) */
    uint64_t backbone_ram_pinned_bytes; /* Campaign P1: 100% RAM-pinned H32+Q3 backbone bytes */
    uint64_t ssd2_exp_hits;             /* Tier 2b: Read-Only 2nd SSD overflow HWM1 slab hits (100% zero-HDD 2.8T!) */
    uint64_t code_pld_hits;             /* Wave C4: 16 KiB L1d CodePLD-N6 tree hits */
    uint64_t code_pld_forks;            /* Wave C4: 2-way competing code continuation forks injected */
} KimiRunStats;

int             jolt_kimi_session_attach_code_crystal(KimiK31Session *s, const char *crystal_path);
int             jolt_kimi_session_set_external_drafts(KimiK31Session *s, const uint8_t *hwm1_frame, uint32_t frame_bytes);

KimiK31Session *jolt_kimi_session_create(const char *wp2_path, const char *model_dir, int ram_exp_cache_gb);
int             jolt_kimi_session_set_expert_mode(KimiK31Session *s, int fmt_mode);
int             jolt_kimi_session_attach_nvme_cache(KimiK31Session *s, const char *nvme_cache_path, int max_nvme_gb);
int             jolt_kimi_session_attach_ssd2_cache(KimiK31Session *s, const char *ssd2_cache_path);
int             jolt_kimi_session_attach_pimg_backbone(KimiK31Session *s, const char *pimg_backbone_path);
int             jolt_kimi_session_flush_nvme_cache(KimiK31Session *s);
void            jolt_kimi_session_reset(KimiK31Session *s);
void            jolt_kimi_session_destroy(KimiK31Session *s);

/* Campaign P6: Token-Free Cymatic Inner-Thought Step (0 tokens, 0 embed/lm_head, H_32+Split-Spike D4 + L0 KDA N5 rewind!) */
int jolt_kimi_session_cymatic_thought_step(KimiK31Session *s,
                                           const float *h_in, float *h_out,
                                           int inner_steps,
                                           uint32_t *out_comp_bytes,
                                           uint32_t *out_tokens_touched,
                                           float *out_cos);

/* Hosted Warm-Unfold into Pulsar: zero-disk snapshot of live Layer-92 hidden state,
 * exact on-GPU lm_head scoring of Pulsar-unfolded hidden state (0 B PCIe logits),
 * and zero-disk RAM-pinned backbone layer slice export (MAC32-verified). */
int jolt_kimi_session_get_last_hidden(KimiK31Session *s, float *out_h, uint32_t cap);
int jolt_kimi_session_score_hidden(KimiK31Session *s, const float *h_in, int exact_lm_head,
                                   uint32_t *out_top_tok, float *out_top_logit);
int jolt_kimi_session_export_layer_weights(KimiK31Session *s, uint32_t layer_idx,
                                           uint32_t matrix_kind,
                                           uint32_t max_rows, uint32_t max_cols,
                                           float *out_f32, uint32_t *out_rows, uint32_t *out_cols);

/* Full 93-layer + 5-global + 82,432-expert + 8-depth multi-layer capture API for persistent Pulsar Hosted Image */
#define KIMI_DEPTH_TAP_COUNT  8U
#define KIMI_LAYER_GLOBAL     0xFFFFFFFFU

int jolt_kimi_session_set_depth_capture(KimiK31Session *s, int enable);
int jolt_kimi_session_get_depth_tap(KimiK31Session *s, uint32_t tap_idx,
                                    uint32_t *out_layer_id, float *out_h, uint32_t cap);
int jolt_kimi_session_layer_info(KimiK31Session *s, uint32_t layer_idx,
                                 uint32_t *out_is_kda, uint32_t *out_is_dense);
int jolt_kimi_session_export_tensor_rows(KimiK31Session *s, uint32_t layer_idx,
                                         uint32_t tensor_id,
                                         uint32_t row_start, uint32_t max_rows,
                                         float *out_f32,
                                         uint32_t *out_total_rows,
                                         uint32_t *out_cols,
                                         uint32_t *out_rows_written);
int jolt_kimi_session_read_solidstate_expert(KimiK31Session *s, uint32_t layer_idx, uint32_t eid,
                                             uint8_t *out_slab, uint64_t cap,
                                             uint64_t *out_bytes, uint32_t *out_tier,
                                             uint32_t *out_imp9_ok);
int jolt_kimi_unpack_p2_expert_mat_rows(const uint8_t *slab, uint32_t mat_idx,
                                        uint32_t row_start, uint32_t max_rows,
                                        float *out_f32, uint32_t *out_rows_written,
                                        uint32_t *out_cols);

int jolt_kimi_session_decode(KimiK31Session *s,
                             const uint32_t *prompt_ids, int prompt_len,
                             int max_new_tokens,
                             const KimiSampleParams *params,
                             uint32_t *out_tokens,
                             int *out_num_generated,
                             KimiRunStats *out_stats);

#ifdef __cplusplus
}
#endif

#endif /* KIMI_K31_SESSION_H */
