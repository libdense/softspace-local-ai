#ifndef DSV41_CPU_AVX2_LOCAL_H
#define DSV41_CPU_AVX2_LOCAL_H

/*
 * dsv41_cpu_avx2_local.h — Phase 4 Win #4:
 *   1. Explicit AVX2 `_mm256_maddubs_epi16` + `_mm256_madd_epi16` CPU-Local Q2_SS/U36 Kernel
 *      (SS_BUS_STAY_LOCAL_CPU -> <= 0.35 ms on 6 pinned cores, cos >= 0.9999 vs FP32!)
 *   2. Live IMP-5 Coalescing 3-Tier Host-RAM LRU + VRAM Vault Slab Manager
 *      (0 hot malloc, imp5_frags == 1, imp5_leaks == 0, PeakRSS(240)/PeakRSS(24) <= 1.05!)
 *
 * Strictly isolated from jolt_ss_u60_nofma.c (which stays -mno-fma).
 */

#include <stdint.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Pre-packed de-interleaved int8 activation vector for blazing fast AVX2 maddubs */
typedef struct __attribute__((aligned(32))) {
    int8_t p0[64]; /* lanes 0, 4, 8, ..., 252 */
    int8_t p1[64]; /* lanes 1, 5, 9, ..., 253 */
    int8_t p2[64]; /* lanes 2, 6, 10,..., 254 */
    int8_t p3[64]; /* lanes 3, 7, 11,..., 255 */
    float  scale;
    float  sum_x;
    uint32_t pad[6];
} Dsv41Avx2ActBlk;

void dsv41_cpu_avx2_quantize_x(const float *x, Dsv41Avx2ActBlk *out_blks, int cols);

void dsv41_cpu_avx2_q2ss_gemv_slice(const uint8_t *mat,
                                    const Dsv41Avx2ActBlk *x_blks,
                                    float *y,
                                    int r0, int r1, int cols);

/* Verify AVX2 maddubs Q2_SS kernel against exact FP32 scalar reference (cos >= 0.9999) */
double dsv41_cpu_avx2_verify_parity(const uint8_t *mat, const float *x, int rows, int cols);

/* ============================================================================
 * Live IMP-5 Coalescing 3-Tier Host-RAM LRU + VRAM Vault Arena Manager
 * ============================================================================ */

typedef struct {
    uint32_t start;
    uint32_t len;
} Imp5FreeSpan;

typedef struct {
    uint8_t      *ram_slab_base;
    size_t        ram_slab_bytes;
    uint32_t      ram_slot_cap;
    uint32_t      vram_slot_cap;
    uint32_t      extent_bytes;
    uint32_t     *ram_slot_owner;   /* (layer<<16)|expert or 0xFFFFFFFFU */
    uint32_t     *ram_slot_epoch;
    uint32_t     *vram_slot_owner;
    uint32_t     *vram_slot_epoch;
    Imp5FreeSpan *free_spans;
    uint32_t      free_span_cnt;
    uint32_t      free_span_cap;
    uint32_t      clock_epoch;
    uint32_t      hot_alloc_calls;
    uint32_t      evictions;
    uint32_t      promotions;
    uint32_t      allocated_slots;
} Dsv41ArenaLru3Tier;

int  dsv41_arena_lru_init(Dsv41ArenaLru3Tier *a, uint32_t ram_slots, uint32_t vram_slots, uint32_t extent_bytes);
uint32_t dsv41_arena_lru_touch_ram(Dsv41ArenaLru3Tier *a, uint8_t layer, uint16_t expert, const uint8_t *src_extent);
void dsv41_arena_lru_release_all_and_coalesce(Dsv41ArenaLru3Tier *a, uint32_t *out_frags, uint32_t *out_leaks);
void dsv41_arena_lru_destroy(Dsv41ArenaLru3Tier *a);

/* Run 240-wave continuous domain-shift arena stress test verifying PeakRSS(240)/PeakRSS(24) <= 1.05 */
typedef struct {
    int      ok;
    double   peak_rss_24_mb;
    double   peak_rss_240_mb;
    double   rss_growth_ratio;
    uint32_t imp5_frags;
    uint32_t imp5_leaks;
    uint32_t hot_alloc_calls;
    uint32_t total_evictions;
    uint32_t total_promotions;
} Dsv41Arena240Receipt;

int dsv41_arena_run_240_wave_proof(uint32_t ram_slots, uint32_t vram_slots, uint32_t extent_bytes,
                                   Dsv41Arena240Receipt *out_rcpt);

/* Wave DS-S3: 5-Core Condvar-Sleeping AVX2 Exact MXFP4 Cold-Expert Pool (0 B PCIe expert traffic!) */
int  dsv41_cpu_mxfp4_pool_init(int n_threads);
void dsv41_cpu_mxfp4_pool_destroy(void);
void dsv41_cpu_mxfp4_eval_layer_experts(const uint8_t * const *exp_ptrs,
                                        const float *route_weights,
                                        int n_experts,
                                        const float *x_f32,
                                        int hidden_dim,
                                        int inter_dim,
                                        float *out_ffn_accum);
void dsv41_cpu_mxfp4_eval_batch_one_expert(const uint8_t *exp_ptr,
                                           const float *x_batch_f32,
                                           const float *route_w_batch,
                                           int batch_n,
                                           int hidden_dim,
                                           int inter_dim,
                                           float *out_batch_accum);
typedef struct {
    const uint8_t *exp_ptr;
    uint8_t        cnt;
    uint8_t        tok_idx[8];
    float          route_w[8];
} Dsv41DedupExpTask;

void dsv41_cpu_mxfp4_eval_dedup_layer(const Dsv41DedupExpTask *tasks,
                                      int n_tasks,
                                      const float *x_batch_f32,
                                      int n_tokens,
                                      int hidden_dim,
                                      int inter_dim,
                                      float *out_batch_accum);
double dsv41_cpu_mxfp4_verify_parity(const uint8_t *exp_slab, const float *x_f32, int hidden_dim, int inter_dim);

#ifdef __cplusplus
}
#endif

#endif /* DSV41_CPU_AVX2_LOCAL_H */
