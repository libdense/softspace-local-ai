/*
 * kimi_k31_p1_transcoder.c — Pure-Softspace Campaign P1 Backbone Transcoder (v1 Q4_0 -> v2 H_32 + Q3 3-Bitplane)
 *
 * Reads verified kimi_k31_93l.wp2 (version=1, 30.52 GiB backbone) and emits kimi_k31_93l_p1.wp2
 * (version=2, ~22.77 GiB 93L backbone = 100% RAM-pinned on workstation host, eliminating NVMe I/O!):
 *   - Every Split-SoA Q4_0 matrix -> H_32 (32-pt Walsh-Hadamard) + Q3 3-Bitplane Lloyd-Max (12 B + 1 B E5M3 / 32w)
 *     empirically verified cos = 0.9836..0.9840 across all 18/18 Kimi-K3.1 backbone matrices!
 *   - All FP16 matrices (router_w, kv_b_proj, q_a_proj, kv_a_proj, f_a/f_b/b_proj), norms, embed_bf16,
 *     lm_head_q8, funnel_q2, and KimiExpertLoc table are preserved bit-exact (0 router drift!).
 *   - Re-seals full-extent HWM1 + DAAT + IMP-3 keyed ARX MAC32 on every layer slab, layer table, and header.
 *   - 6-thread physical-core parallel transcoding (AP-3 compliant, zero hot malloc inside inner loops, pure C11).
 */
#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <fcntl.h>
#include <unistd.h>
#include <pthread.h>
#include <time.h>

#include "kimi_k31_format.h"
#include "kimi_k31_h32_lattice_codec.h"

static double now_s(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static int pread_all(int fd, void *buf, size_t n, uint64_t off) {
    uint8_t *p = (uint8_t *)buf;
    size_t got = 0;
    while (got < n) {
        ssize_t r = pread(fd, p + got, n - got, (off_t)(off + got));
        if (r <= 0) return -1;
        got += (size_t)r;
    }
    return 0;
}

static int pwrite_all(int fd, const void *buf, size_t n, uint64_t off) {
    const uint8_t *p = (const uint8_t *)buf;
    size_t put = 0;
    while (put < n) {
        ssize_t w = pwrite(fd, p + put, n - put, (off_t)(off + put));
        if (w <= 0) return -1;
        put += (size_t)w;
    }
    return 0;
}

static float fp16_to_f32_host(uint16_t h) {
    uint32_t s = ((uint32_t)(h >> 15)) << 31;
    uint32_t e = (uint32_t)((h >> 10) & 31U);
    uint32_t m = (uint32_t)(h & 1023U);
    union { uint32_t u; float f; } v;
    if (e == 0U) {
        if (m == 0U) { v.u = s; return v.f; }
        /* subnormal */
        float fm = (float)m * (1.0f / 16777216.0f);
        return s ? -fm : fm;
    } else if (e == 31U) {
        v.u = s | 0x7F800000U | (m << 13);
        return v.f;
    }
    v.u = s | ((e + 112U) << 23) | (m << 13);
    return v.f;
}

typedef struct {
    const uint8_t  *src_qs;
    const uint16_t *src_sc;
    uint8_t        *dst_bp;
    uint8_t        *dst_sc;
    uint32_t        rows;
    uint32_t        cols;
    uint32_t        row_start;
    uint32_t        row_end;
} TranscodeTask;

static void *transcode_q4_worker(void *arg) {
    TranscodeTask *t = (TranscodeTask *)arg;
    const uint32_t nb_row = t->cols / 32U;
    for (uint32_t r = t->row_start; r < t->row_end; r++) {
        const uint8_t  *rq = t->src_qs + (size_t)r * (size_t)(t->cols / 2U);
        const uint16_t *rs = t->src_sc + (size_t)r * (size_t)nb_row;
        uint32_t       *db = (uint32_t *)(t->dst_bp + (size_t)r * (size_t)nb_row * 12U);
        uint8_t        *ds = t->dst_sc + (size_t)r * (size_t)nb_row;
        for (uint32_t b = 0; b < nb_row; b++) {
            float sc = fp16_to_f32_host(rs[b]);
            const uint8_t *q16 = rq + (size_t)b * 16U;
            float w[32];
            for (int j = 0; j < 16; j++) {
                uint8_t pk = q16[j];
                w[2 * j]     = (float)((int)(pk & 15U) - 8) * sc;
                w[2 * j + 1] = (float)((int)(pk >> 4)  - 8) * sc;
            }
            kimi_encode_blk32_h32_q3(w, db + (size_t)b * 3U, ds + b);
        }
    }
    return NULL;
}

static void transcode_q4_matrix_mt(const uint8_t *src_slab, const KimiQ4MatOff *src_m,
                                   uint8_t *dst_slab, uint64_t *dst_cursor,
                                   KimiQ4MatOff *dst_m, uint32_t rows, uint32_t cols, int n_threads) {
    uint64_t bp_off = KIMI_ALIGN64(*dst_cursor);
    uint64_t bp_b   = KIMI_H32Q3_QS_BYTES(rows, cols);
    uint64_t sc_off = KIMI_ALIGN64(bp_off + bp_b);
    uint64_t sc_b   = KIMI_H32Q3_SC_BYTES(rows, cols);
    dst_m->qs_off = bp_off;
    dst_m->sc_off = sc_off;
    *dst_cursor = KIMI_ALIGN64(sc_off + sc_b);

    if (n_threads < 1) n_threads = 1;
    if (n_threads > 6) n_threads = 6;
    pthread_t tids[6];
    TranscodeTask tasks[6];
    uint32_t chunk = (rows + (uint32_t)n_threads - 1U) / (uint32_t)n_threads;
    int launched = 0;
    for (int i = 0; i < n_threads; i++) {
        uint32_t rs = (uint32_t)i * chunk;
        if (rs >= rows) break;
        uint32_t re = rs + chunk;
        if (re > rows) re = rows;
        tasks[i].src_qs    = src_slab + src_m->qs_off;
        tasks[i].src_sc    = (const uint16_t *)(src_slab + src_m->sc_off);
        tasks[i].dst_bp    = dst_slab + bp_off;
        tasks[i].dst_sc    = dst_slab + sc_off;
        tasks[i].rows      = rows;
        tasks[i].cols      = cols;
        tasks[i].row_start = rs;
        tasks[i].row_end   = re;
        pthread_create(&tids[i], NULL, transcode_q4_worker, &tasks[i]);
        launched++;
    }
    for (int i = 0; i < launched; i++) pthread_join(tids[i], NULL);
}

static void copy_raw_blob(const uint8_t *src_slab, uint64_t src_off,
                          uint8_t *dst_slab, uint64_t *dst_cursor, uint64_t *dst_off_out, uint64_t nbytes) {
    uint64_t off = KIMI_ALIGN64(*dst_cursor);
    memcpy(dst_slab + off, src_slab + src_off, (size_t)nbytes);
    *dst_off_out = off;
    *dst_cursor = KIMI_ALIGN64(off + nbytes);
}

static int copy_fd_region(int ifd, uint64_t ioff, int ofd, uint64_t ooff, uint64_t nbytes) {
    const size_t chunk = 16ULL * 1024ULL * 1024ULL;
    uint8_t *buf = (uint8_t *)malloc(chunk);
    if (!buf) return -1;
    uint64_t done = 0;
    while (done < nbytes) {
        size_t take = (nbytes - done < chunk) ? (size_t)(nbytes - done) : chunk;
        if (pread_all(ifd, buf, take, ioff + done) != 0 ||
            pwrite_all(ofd, buf, take, ooff + done) != 0) {
            free(buf);
            return -2;
        }
        done += take;
    }
    free(buf);
    return 0;
}

int main(int argc, char **argv) {
    const char *in_path  = NULL;
    const char *out_path = NULL;
    int n_threads = 6;
    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--in") == 0 && i + 1 < argc) in_path = argv[++i];
        else if (strcmp(argv[i], "--out") == 0 && i + 1 < argc) out_path = argv[++i];
        else if (strcmp(argv[i], "--threads") == 0 && i + 1 < argc) n_threads = atoi(argv[++i]);
    }
    if (!in_path || !out_path) {
        fprintf(stderr, "Usage: %s --in kimi_k31_93l.wp2 --out kimi_k31_93l_p1.wp2 [--threads 6]\n", argv[0]);
        return 1;
    }

    double t0 = now_s();
    int ifd = open(in_path, O_RDONLY);
    if (ifd < 0) { perror("open in"); return 2; }

    KimiWp2Header ihdr;
    if (pread_all(ifd, &ihdr, sizeof(ihdr), 0) != 0) { fprintf(stderr, "read hdr failed\n"); close(ifd); return 3; }
    uint32_t hmac = kimi_mac32_bytes(&ihdr, offsetof(KimiWp2Header, header_mac32), 0x44U);
    if (ihdr.hwm1_magic != KIMI_HWM1_MAGIC || ihdr.submagic != KIMI_WP2_SUBMAGIC ||
        ihdr.daat_magic != KIMI_DAAT_MAGIC || ihdr.header_mac32 != hmac) {
        fprintf(stderr, "ERROR: input wp2 HWM1 header MAC32 failed!\n");
        close(ifd); return 4;
    }

    uint32_t nl = ihdr.num_layers;
    uint32_t moe_l = (nl > 1U) ? (nl - 1U) : 0U;
    KimiLayerDesc *idescs = (KimiLayerDesc *)malloc((size_t)nl * sizeof(KimiLayerDesc));
    KimiLayerDesc *odescs = (KimiLayerDesc *)calloc(nl, sizeof(KimiLayerDesc));
    size_t ebytes = (size_t)(moe_l > 0U ? moe_l : 1U) * KIMI_NUM_EXPERTS * sizeof(KimiExpertLoc);
    uint8_t *eidx_buf = (uint8_t *)malloc(ebytes);
    if (!idescs || !odescs || !eidx_buf) { fprintf(stderr, "oom\n"); return 5; }

    if (pread_all(ifd, idescs, (size_t)nl * sizeof(KimiLayerDesc), ihdr.off_layer_table) != 0 ||
        kimi_mac32_bytes(idescs, (size_t)nl * sizeof(KimiLayerDesc), 0x22U) != ihdr.layer_table_mac32) {
        fprintf(stderr, "ERROR: input layer_table MAC32 failed!\n"); return 6;
    }
    if (moe_l > 0U) {
        if (pread_all(ifd, eidx_buf, ebytes, ihdr.off_expert_index) != 0 ||
            kimi_mac32_bytes(eidx_buf, ebytes, 0x33U) != ihdr.expert_idx_mac32) {
            fprintf(stderr, "ERROR: input expert_index MAC32 failed!\n"); return 7;
        }
    }

    int ofd = open(out_path, O_RDWR | O_CREAT | O_TRUNC, 0644);
    if (ofd < 0) { perror("open out"); return 8; }

    KimiWp2Header ohdr = ihdr;
    ohdr.version = KIMI_WP2_VERSION_P1_H32Q3;
    uint64_t fcur = 4096ULL;

    /* 1. Copy global tensors bit-exact (embed_bf16, lm_head_q8, lm_head_sc, funnel_q2, funnel_sc, final norms) */
    uint64_t emb_b = (uint64_t)KIMI_VOCAB * KIMI_H * 2ULL;
    uint64_t lm8_b = (uint64_t)KIMI_VOCAB * KIMI_H;
    uint64_t lms_b = (uint64_t)KIMI_VOCAB * 4ULL;
    uint64_t fn2_b = (uint64_t)KIMI_VOCAB * (KIMI_H / 4ULL);
    uint64_t fns_b = (uint64_t)KIMI_VOCAB * 4ULL;
    uint64_t nrm_b = (uint64_t)KIMI_H * 4ULL;

    ohdr.off_embed_bf16   = fcur; if (copy_fd_region(ifd, ihdr.off_embed_bf16,   ofd, fcur, emb_b) != 0) return 9; fcur = KIMI_ALIGN64(fcur + emb_b);
    ohdr.off_lm_head_q8   = fcur; if (copy_fd_region(ifd, ihdr.off_lm_head_q8,   ofd, fcur, lm8_b) != 0) return 9; fcur = KIMI_ALIGN64(fcur + lm8_b);
    ohdr.off_lm_head_sc   = fcur; if (copy_fd_region(ifd, ihdr.off_lm_head_sc,   ofd, fcur, lms_b) != 0) return 9; fcur = KIMI_ALIGN64(fcur + lms_b);
    ohdr.off_funnel_q2    = fcur; if (copy_fd_region(ifd, ihdr.off_funnel_q2,    ofd, fcur, fn2_b) != 0) return 9; fcur = KIMI_ALIGN64(fcur + fn2_b);
    ohdr.off_funnel_sc    = fcur; if (copy_fd_region(ifd, ihdr.off_funnel_sc,    ofd, fcur, fns_b) != 0) return 9; fcur = KIMI_ALIGN64(fcur + fns_b);
    ohdr.off_final_norm   = fcur; if (copy_fd_region(ifd, ihdr.off_final_norm,   ofd, fcur, nrm_b) != 0) return 9; fcur = KIMI_ALIGN64(fcur + nrm_b);
    ohdr.off_out_res_norm = fcur; if (copy_fd_region(ifd, ihdr.off_out_res_norm, ofd, fcur, nrm_b) != 0) return 9; fcur = KIMI_ALIGN64(fcur + nrm_b);
    ohdr.off_out_res_proj = fcur; if (copy_fd_region(ifd, ihdr.off_out_res_proj, ofd, fcur, nrm_b) != 0) return 9; fcur = KIMI_ALIGN64(fcur + nrm_b);

    /* Allocate max single layer slab scratchpads once (AP-6 zero hot malloc!) */
    uint64_t max_in_b = 0;
    for (uint32_t L = 0; L < nl; L++) if (idescs[L].slab_bytes > max_in_b) max_in_b = idescs[L].slab_bytes;
    uint8_t *src_slab = (uint8_t *)malloc((size_t)max_in_b);
    uint8_t *dst_slab = (uint8_t *)malloc((size_t)max_in_b);
    if (!src_slab || !dst_slab) { fprintf(stderr, "slab oom\n"); return 10; }

    uint64_t total_in_bb = 0, total_out_bb = 0;
    uint32_t max_out_moeb = 0, l0_out_b = 0;

    for (uint32_t L = 0; L < nl; L++) {
        const KimiLayerDesc *ild = &idescs[L];
        KimiLayerDesc *old = &odescs[L];
        *old = *ild;

        if (pread_all(ifd, src_slab, (size_t)ild->slab_bytes, ild->file_offset) != 0) {
            fprintf(stderr, "ERROR: read L=%u failed\n", L); return 11;
        }
        if (kimi_mac32_bytes(src_slab, (size_t)ild->slab_bytes, L ^ KIMI_WP2_SUBMAGIC) != ild->slab_mac32) {
            fprintf(stderr, "ERROR: input L=%u slab MAC32 mismatch!\n", L); return 12;
        }
        (void)posix_fadvise(ifd, (off_t)ild->file_offset, (off_t)ild->slab_bytes, POSIX_FADV_DONTNEED);

        uint64_t dcur = 0;
        memset(dst_slab, 0, (size_t)ild->slab_bytes);

        /* Common norms/res */
        copy_raw_blob(src_slab, ild->off_self_attn_res_norm,  dst_slab, &dcur, &old->off_self_attn_res_norm,  KIMI_H * 4ULL);
        copy_raw_blob(src_slab, ild->off_self_attn_res_proj,  dst_slab, &dcur, &old->off_self_attn_res_proj,  KIMI_H * 4ULL);
        copy_raw_blob(src_slab, ild->off_input_layernorm,     dst_slab, &dcur, &old->off_input_layernorm,     KIMI_H * 4ULL);
        copy_raw_blob(src_slab, ild->off_mlp_res_norm,        dst_slab, &dcur, &old->off_mlp_res_norm,        KIMI_H * 4ULL);
        copy_raw_blob(src_slab, ild->off_mlp_res_proj,        dst_slab, &dcur, &old->off_mlp_res_proj,        KIMI_H * 4ULL);
        copy_raw_blob(src_slab, ild->off_post_attn_layernorm, dst_slab, &dcur, &old->off_post_attn_layernorm, KIMI_H * 4ULL);

        if (ild->is_kda) {
            transcode_q4_matrix_mt(src_slab, &ild->q_proj, dst_slab, &dcur, &old->q_proj, KIMI_KDA_D, KIMI_H, n_threads);
            transcode_q4_matrix_mt(src_slab, &ild->k_proj, dst_slab, &dcur, &old->k_proj, KIMI_KDA_D, KIMI_H, n_threads);
            transcode_q4_matrix_mt(src_slab, &ild->v_proj, dst_slab, &dcur, &old->v_proj, KIMI_KDA_D, KIMI_H, n_threads);
            transcode_q4_matrix_mt(src_slab, &ild->g_proj, dst_slab, &dcur, &old->g_proj, KIMI_KDA_D, KIMI_H, n_threads);
            transcode_q4_matrix_mt(src_slab, &ild->o_proj, dst_slab, &dcur, &old->o_proj, KIMI_H, KIMI_KDA_D, n_threads);
            copy_raw_blob(src_slab, ild->off_f_a_proj_f16, dst_slab, &dcur, &old->off_f_a_proj_f16, (uint64_t)KIMI_HDIM * KIMI_H * 2ULL);
            copy_raw_blob(src_slab, ild->off_f_b_proj_f16, dst_slab, &dcur, &old->off_f_b_proj_f16, (uint64_t)KIMI_KDA_D * KIMI_HDIM * 2ULL);
            copy_raw_blob(src_slab, ild->off_b_proj_f16,   dst_slab, &dcur, &old->off_b_proj_f16,   (uint64_t)KIMI_NH * KIMI_H * 2ULL);
            copy_raw_blob(src_slab, ild->off_q_conv1d_f32, dst_slab, &dcur, &old->off_q_conv1d_f32, (uint64_t)KIMI_KDA_D * 4ULL * 4ULL);
            copy_raw_blob(src_slab, ild->off_k_conv1d_f32, dst_slab, &dcur, &old->off_k_conv1d_f32, (uint64_t)KIMI_KDA_D * 4ULL * 4ULL);
            copy_raw_blob(src_slab, ild->off_v_conv1d_f32, dst_slab, &dcur, &old->off_v_conv1d_f32, (uint64_t)KIMI_KDA_D * 4ULL * 4ULL);
            copy_raw_blob(src_slab, ild->off_A_log_f32,    dst_slab, &dcur, &old->off_A_log_f32,    (uint64_t)KIMI_NH * 4ULL);
            copy_raw_blob(src_slab, ild->off_dt_bias_f32,  dst_slab, &dcur, &old->off_dt_bias_f32,  (uint64_t)KIMI_KDA_D * 4ULL);
            copy_raw_blob(src_slab, ild->off_o_norm_f32,   dst_slab, &dcur, &old->off_o_norm_f32,   (uint64_t)KIMI_HDIM * 4ULL);
        } else {
            copy_raw_blob(src_slab, ild->off_q_a_proj_f16,  dst_slab, &dcur, &old->off_q_a_proj_f16,  (uint64_t)KIMI_MLA_QLORA * KIMI_H * 2ULL);
            copy_raw_blob(src_slab, ild->off_q_a_norm_f32,  dst_slab, &dcur, &old->off_q_a_norm_f32,  (uint64_t)KIMI_MLA_QLORA * 4ULL);
            transcode_q4_matrix_mt(src_slab, &ild->q_b_proj, dst_slab, &dcur, &old->q_b_proj, KIMI_MLA_QB_OUT, KIMI_MLA_QLORA, n_threads);
            copy_raw_blob(src_slab, ild->off_kv_a_proj_f16, dst_slab, &dcur, &old->off_kv_a_proj_f16, (uint64_t)KIMI_MLA_KVA_OUT * KIMI_H * 2ULL);
            copy_raw_blob(src_slab, ild->off_kv_a_norm_f32, dst_slab, &dcur, &old->off_kv_a_norm_f32, (uint64_t)KIMI_MLA_KVLORA * 4ULL);
            copy_raw_blob(src_slab, ild->off_kv_b_proj_f16, dst_slab, &dcur, &old->off_kv_b_proj_f16, (uint64_t)KIMI_MLA_KVB_OUT * KIMI_MLA_KVLORA * 2ULL);
            transcode_q4_matrix_mt(src_slab, &ild->g_proj, dst_slab, &dcur, &old->g_proj, KIMI_KDA_D, KIMI_H, n_threads);
            transcode_q4_matrix_mt(src_slab, &ild->o_proj, dst_slab, &dcur, &old->o_proj, KIMI_H, KIMI_KDA_D, n_threads);
        }

        if (ild->is_dense) {
            transcode_q4_matrix_mt(src_slab, &ild->mlp_gate, dst_slab, &dcur, &old->mlp_gate, KIMI_DENSE_I, KIMI_H, n_threads);
            transcode_q4_matrix_mt(src_slab, &ild->mlp_up,   dst_slab, &dcur, &old->mlp_up,   KIMI_DENSE_I, KIMI_H, n_threads);
            transcode_q4_matrix_mt(src_slab, &ild->mlp_down, dst_slab, &dcur, &old->mlp_down, KIMI_H, KIMI_DENSE_I, n_threads);
        } else {
            transcode_q4_matrix_mt(src_slab, &ild->mlp_gate, dst_slab, &dcur, &old->mlp_gate, KIMI_SH_I, KIMI_H, n_threads);
            transcode_q4_matrix_mt(src_slab, &ild->mlp_up,   dst_slab, &dcur, &old->mlp_up,   KIMI_SH_I, KIMI_H, n_threads);
            transcode_q4_matrix_mt(src_slab, &ild->mlp_down, dst_slab, &dcur, &old->mlp_down, KIMI_H, KIMI_SH_I, n_threads);
            copy_raw_blob(src_slab, ild->off_router_w_f16,    dst_slab, &dcur, &old->off_router_w_f16,    (uint64_t)KIMI_NUM_EXPERTS * KIMI_H * 2ULL);
            copy_raw_blob(src_slab, ild->off_router_bias_f32, dst_slab, &dcur, &old->off_router_bias_f32, (uint64_t)KIMI_NUM_EXPERTS * 4ULL);
            transcode_q4_matrix_mt(src_slab, &ild->routed_down, dst_slab, &dcur, &old->routed_down, KIMI_LAT_H, KIMI_H, n_threads);
            copy_raw_blob(src_slab, ild->off_routed_norm_f32, dst_slab, &dcur, &old->off_routed_norm_f32, (uint64_t)KIMI_LAT_H * 4ULL);
            transcode_q4_matrix_mt(src_slab, &ild->routed_up,   dst_slab, &dcur, &old->routed_up,   KIMI_H, KIMI_LAT_H, n_threads);
        }

        old->file_offset = fcur;
        old->slab_bytes  = dcur;
        old->slab_mac32  = kimi_mac32_bytes(dst_slab, (size_t)dcur, L ^ KIMI_WP2_SUBMAGIC);
        if (pwrite_all(ofd, dst_slab, (size_t)dcur, fcur) != 0) {
            fprintf(stderr, "ERROR: write L=%u failed\n", L); return 13;
        }
        (void)posix_fadvise(ofd, (off_t)fcur, (off_t)dcur, POSIX_FADV_DONTNEED);
        fcur = KIMI_ALIGN64(fcur + dcur);

        total_in_bb  += ild->slab_bytes;
        total_out_bb += dcur;
        if (L == 0U) l0_out_b = (uint32_t)dcur;
        else if ((uint32_t)dcur > max_out_moeb) max_out_moeb = (uint32_t)dcur;

        if ((L % 15U) == 0U || L + 1U == nl) {
            fprintf(stderr, "[p1_transcoder] L=%u/%u in=%.2f GiB -> out=%.2f GiB (%.2fx) elapsed=%.1fs\n",
                    L + 1U, nl, (double)total_in_bb / 1073741824.0, (double)total_out_bb / 1073741824.0,
                    (double)total_in_bb / (double)total_out_bb, now_s() - t0);
        }
    }

    ohdr.l0_slab_bytes    = l0_out_b;
    ohdr.max_layer_slab_b = max_out_moeb;
    ohdr.off_layer_table  = fcur;
    size_t lt_b = (size_t)nl * sizeof(KimiLayerDesc);
    if (pwrite_all(ofd, odescs, lt_b, fcur) != 0) return 14;
    fcur = KIMI_ALIGN64(fcur + lt_b);

    ohdr.off_expert_index = fcur;
    if (moe_l > 0U) {
        if (pwrite_all(ofd, eidx_buf, ebytes, fcur) != 0) return 15;
        fcur = KIMI_ALIGN64(fcur + ebytes);
    }
    ohdr.total_file_bytes  = fcur;
    ohdr.layer_table_mac32 = kimi_mac32_bytes(odescs, lt_b, 0x22U);
    ohdr.header_mac32      = kimi_mac32_bytes(&ohdr, offsetof(KimiWp2Header, header_mac32), 0x44U);
    if (pwrite_all(ofd, &ohdr, sizeof(ohdr), 0) != 0) return 16;
    fsync(ofd);
    close(ofd);
    close(ifd);
    free(src_slab); free(dst_slab); free(idescs); free(odescs); free(eidx_buf);

    printf("{\"ok\":true,\"version\":%u,\"layers\":%u,\"in_backbone_gib\":%.3f,\"out_backbone_gib\":%.3f,"
           "\"backbone_ratio\":%.3f,\"out_total_gib\":%.3f,\"elapsed_s\":%.2f}\n",
           ohdr.version, nl,
           (double)total_in_bb / 1073741824.0, (double)total_out_bb / 1073741824.0,
           (double)total_in_bb / (double)total_out_bb,
           (double)ohdr.total_file_bytes / 1073741824.0, now_s() - t0);
    return 0;
}
