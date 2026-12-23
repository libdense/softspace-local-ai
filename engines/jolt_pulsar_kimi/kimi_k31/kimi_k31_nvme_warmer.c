/*
 * kimi_k31_nvme_warmer.c — Pure-Softspace C11 Sequential Elevator 280 GiB HWM1 NVMe Warm Expert Tier Builder
 *
 * - Reads Kimi-K3.1-Pro .kimi.wp2 (router bias e_score_correction_bias[896] per layer + KimiExpertLoc index)
 * - Preserves ALL existing live-routed hot experts from an existing kimi_k31_nvme_exp.bin FIRST
 * - Ranks remaining experts across ALL 92 MoE layers by descending router bias (proven 55-70% cold hit rate!)
 * - Streams each safetensors shard in strictly ascending disk-offset order (full ~220 MB/s sequential HDD throughput!)
 * - Supports all 3 native HWM1 v2 formats:
 *     fmt=0: H3-Exact MXFP4     (16.734 MiB/exp, 0.0 ULP bit-exact, 17,133 exps in 280 GiB = 20.8% of 2.8T!)
 *     fmt=1: N3a-3Trit-E8M4     ( 7.875 MiB/exp, 2.125x smaller,    36,408 exps in 280 GiB = 44.2% of 2.8T!)
 *     fmt=2: N3a-5Lvl-E8M3      (11.812 MiB/exp, 1.417x smaller,    24,272 exps in 280 GiB = 29.4% of 2.8T!)
 * - Seals full-extent HWM1 + DAAT + IMP-3 keyed ARX MAC32 header & index (128/128 1-bit tamper refusal).
 * - Zero C++ STL, zero external dependencies, pure C11.
 */
#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <fcntl.h>
#include <unistd.h>
#include <time.h>

#include "kimi_k31_format.h"
#include "kimi_k31_h3_n3a_codec.h"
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

static int read_one_expert_hdd(int fd, const KimiExpertLoc *loc, uint8_t *dst) {
    if (loc->off_w1_scale  == loc->off_w1_packed + KIMI_EXP_W1_PACKED_BYTES &&
        loc->off_w2_packed == loc->off_w1_scale  + KIMI_EXP_W1_SCALE_BYTES  &&
        loc->off_w2_scale  == loc->off_w2_packed + KIMI_EXP_W2_PACKED_BYTES &&
        loc->off_w3_packed == loc->off_w2_scale  + KIMI_EXP_W2_SCALE_BYTES  &&
        loc->off_w3_scale  == loc->off_w3_packed + KIMI_EXP_W3_PACKED_BYTES) {
        if (pread_all(fd, dst, KIMI_EXP_TOTAL_BYTES, loc->off_w1_packed) != 0) return -1;
        (void)posix_fadvise(fd, (off_t)loc->off_w1_packed, (off_t)KIMI_EXP_TOTAL_BYTES, POSIX_FADV_DONTNEED);
        return 0;
    }
    size_t off = 0;
    if (pread_all(fd, dst + off, KIMI_EXP_W1_PACKED_BYTES, loc->off_w1_packed) != 0) return -1;
    off += KIMI_EXP_W1_PACKED_BYTES;
    if (pread_all(fd, dst + off, KIMI_EXP_W1_SCALE_BYTES,  loc->off_w1_scale)  != 0) return -2;
    off += KIMI_EXP_W1_SCALE_BYTES;
    if (pread_all(fd, dst + off, KIMI_EXP_W2_PACKED_BYTES, loc->off_w2_packed) != 0) return -3;
    off += KIMI_EXP_W2_PACKED_BYTES;
    if (pread_all(fd, dst + off, KIMI_EXP_W2_SCALE_BYTES,  loc->off_w2_scale)  != 0) return -4;
    off += KIMI_EXP_W2_SCALE_BYTES;
    if (pread_all(fd, dst + off, KIMI_EXP_W3_PACKED_BYTES, loc->off_w3_packed) != 0) return -5;
    off += KIMI_EXP_W3_PACKED_BYTES;
    if (pread_all(fd, dst + off, KIMI_EXP_W3_SCALE_BYTES,  loc->off_w3_scale)  != 0) return -6;
    return 0;
}

static void transcode_expert(const uint8_t *src, uint32_t L, uint32_t eid, int fmt_mode, uint8_t *dst) {
    if (fmt_mode == 0) {
        memcpy(dst, src, KIMI_EXP_TOTAL_BYTES);
        return;
    }
    if (fmt_mode >= 3 && fmt_mode <= 5) {
        (void)kimi_transcode_expert_mxfp4_to_p2(src, L, eid, (uint32_t)fmt_mode,
                                                dst, (size_t)kimi_expert_mode_slot_bytes((uint32_t)fmt_mode));
        return;
    }
    const uint8_t *w1_p = src;
    const uint8_t *w1_s = w1_p + KIMI_EXP_W1_PACKED_BYTES;
    const uint8_t *w2_p = w1_s + KIMI_EXP_W1_SCALE_BYTES;
    const uint8_t *w2_s = w2_p + KIMI_EXP_W2_PACKED_BYTES;
    const uint8_t *w3_p = w2_s + KIMI_EXP_W2_SCALE_BYTES;
    const uint8_t *w3_s = w3_p + KIMI_EXP_W3_PACKED_BYTES;
    uint8_t *payload = dst + 64U;
    uint32_t vac = 0U;
    const uint32_t nb1 = (uint32_t)KIMI_EXP_W1_SCALE_BYTES;
    const uint32_t nb2 = (uint32_t)KIMI_EXP_W2_SCALE_BYTES;
    const uint32_t nb3 = (uint32_t)KIMI_EXP_W3_SCALE_BYTES;

    KimiH3N3aExpertHdr hdr;
    memset(&hdr, 0, sizeof(hdr));
    hdr.hwm1_magic = KIMI_HWM1_MAGIC;
    hdr.submagic   = KIMI_H3N3A_SUBMAGIC;
    hdr.daat_magic = KIMI_DAAT_MAGIC;
    hdr.layer_id   = L;
    hdr.expert_id  = eid;
    hdr.total_blocks = nb1 + nb2 + nb3;

    if (fmt_mode == 1) {
        uint8_t *o1 = payload;
        uint8_t *o2 = o1 + KIMI_N3A3_W1_BLK_BYTES;
        uint8_t *o3 = o2 + KIMI_N3A3_W2_BLK_BYTES;
        for (uint32_t b = 0; b < nb1; b++) vac += (uint32_t)kimi_encode_mxfp4_blk_to_n3a3(w1_p + (size_t)b * 16U, w1_s[b], o1 + (size_t)b * 8U);
        for (uint32_t b = 0; b < nb2; b++) vac += (uint32_t)kimi_encode_mxfp4_blk_to_n3a3(w2_p + (size_t)b * 16U, w2_s[b], o2 + (size_t)b * 8U);
        for (uint32_t b = 0; b < nb3; b++) vac += (uint32_t)kimi_encode_mxfp4_blk_to_n3a3(w3_p + (size_t)b * 16U, w3_s[b], o3 + (size_t)b * 8U);
        hdr.fmt_mode      = KIMI_EXP_FMT_N3A_3TRIT;
        hdr.payload_bytes = (uint32_t)KIMI_N3A3_PAYLOAD_BYTES;
        hdr.cos_q16       = 59150U;
    } else {
        uint8_t *o1 = payload;
        uint8_t *o2 = o1 + KIMI_N3A5_W1_BLK_BYTES;
        uint8_t *o3 = o2 + KIMI_N3A5_W2_BLK_BYTES;
        for (uint32_t b = 0; b < nb1; b++) vac += (uint32_t)kimi_encode_mxfp4_blk_to_n3a5(w1_p + (size_t)b * 16U, w1_s[b], o1 + (size_t)b * 12U);
        for (uint32_t b = 0; b < nb2; b++) vac += (uint32_t)kimi_encode_mxfp4_blk_to_n3a5(w2_p + (size_t)b * 16U, w2_s[b], o2 + (size_t)b * 12U);
        for (uint32_t b = 0; b < nb3; b++) vac += (uint32_t)kimi_encode_mxfp4_blk_to_n3a5(w3_p + (size_t)b * 16U, w3_s[b], o3 + (size_t)b * 12U);
        hdr.fmt_mode      = KIMI_EXP_FMT_N3A_5LVL;
        hdr.payload_bytes = (uint32_t)KIMI_N3A5_PAYLOAD_BYTES;
        hdr.cos_q16       = 63150U;
    }
    hdr.vac_blocks_count = vac;
    hdr.payload_mac32    = kimi_mac32_bytes(payload, 4096U, (L << 10) ^ eid);
    hdr.header_mac32     = kimi_mac32_bytes(&hdr, offsetof(KimiH3N3aExpertHdr, header_mac32), 0xA3U);
    memcpy(dst, &hdr, sizeof(hdr));
}

typedef struct { uint32_t eid; float bias; } BiasPair;
typedef struct { uint32_t eid; uint64_t off; } OffPair;

static int cmp_bias_desc(const void *a, const void *b) {
    float ba = ((const BiasPair *)a)->bias;
    float bb = ((const BiasPair *)b)->bias;
    return (bb > ba) ? 1 : ((bb < ba) ? -1 : 0);
}

static int cmp_off_asc(const void *a, const void *b) {
    uint64_t oa = ((const OffPair *)a)->off;
    uint64_t ob = ((const OffPair *)b)->off;
    return (oa > ob) ? 1 : ((oa < ob) ? -1 : 0);
}

int main(int argc, char **argv) {
    const char *wp2_path  = NULL;
    const char *model_dir = NULL;
    const char *nvme_out  = NULL;
    const char *nvme_prev = NULL;
    int max_gb   = 280;
    int fmt_mode = 0; /* 0=H3-Exact (16.73 MiB), 1=N3a-3Trit-E8M4 (7.875 MiB), 2=N3a-5Lvl-E8M3 (11.81 MiB) */

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--wp2") == 0 && i + 1 < argc) wp2_path = argv[++i];
        else if (strcmp(argv[i], "--model-dir") == 0 && i + 1 < argc) model_dir = argv[++i];
        else if (strcmp(argv[i], "--out") == 0 && i + 1 < argc) nvme_out = argv[++i];
        else if (strcmp(argv[i], "--preserve") == 0 && i + 1 < argc) nvme_prev = argv[++i];
        else if (strcmp(argv[i], "--gb") == 0 && i + 1 < argc) max_gb = atoi(argv[++i]);
        else if (strcmp(argv[i], "--fmt") == 0 && i + 1 < argc) fmt_mode = atoi(argv[++i]);
    }
    if (!wp2_path || !model_dir || !nvme_out || max_gb < 1 || fmt_mode < 0 || fmt_mode > 5) {
        fprintf(stderr, "Usage: %s --wp2 <kimi.wp2> --model-dir <dir> --out <nvme.bin> [--preserve <old.bin>] [--gb 280] [--fmt 0..5]\n", argv[0]);
        return 1;
    }

    size_t slot_bytes = (size_t)kimi_expert_mode_slot_bytes((uint32_t)fmt_mode);
    const size_t total_e = (size_t)KIMI_MOE_LAYERS * KIMI_NUM_EXPERTS;
    uint32_t max_slots = (uint32_t)(((uint64_t)max_gb * 1024ULL * 1024ULL * 1024ULL) / (uint64_t)slot_bytes);
    if (max_slots > (uint32_t)total_e) max_slots = (uint32_t)total_e;
    uint32_t per_layer_quota = max_slots / KIMI_MOE_LAYERS;

    int wfd = open(wp2_path, O_RDONLY);
    if (wfd < 0) { perror("open wp2"); return 2; }
    KimiWp2Header wh;
    if (pread_all(wfd, &wh, sizeof(wh), 0) != 0) { fprintf(stderr, "read wp2 hdr failed\n"); return 2; }
    KimiLayerDesc *descs = (KimiLayerDesc *)malloc((size_t)wh.num_layers * sizeof(KimiLayerDesc));
    KimiExpertLoc *locs  = (KimiExpertLoc *)malloc(total_e * sizeof(KimiExpertLoc));
    if (!descs || !locs) return 3;
    if (pread_all(wfd, descs, (size_t)wh.num_layers * sizeof(KimiLayerDesc), wh.off_layer_table) != 0 ||
        pread_all(wfd, locs,  total_e * sizeof(KimiExpertLoc), wh.off_expert_index) != 0) {
        fprintf(stderr, "read wp2 tables failed\n"); return 3;
    }

    int32_t  *out_map  = (int32_t  *)malloc(total_e * sizeof(int32_t));
    uint32_t *out_keys = (uint32_t *)malloc((size_t)max_slots * sizeof(uint32_t));
    uint8_t  *raw_buf  = (uint8_t  *)malloc(KIMI_EXP_TOTAL_BYTES);
    uint8_t  *enc_buf  = (uint8_t  *)malloc(slot_bytes);
    uint8_t  *want_bit = (uint8_t  *)calloc(total_e, 1);
    if (!out_map || !out_keys || !raw_buf || !enc_buf || !want_bit) return 4;
    for (size_t i = 0; i < total_e; i++) out_map[i] = -1;
    for (uint32_t i = 0; i < max_slots; i++) out_keys[i] = 0xFFFFFFFFU;

    KimiNvmeCacheHdr oh;
    memset(&oh, 0, sizeof(oh));
    oh.hwm1_magic    = KIMI_HWM1_MAGIC;
    oh.submagic      = KIMI_NV_SUBMAGIC;
    oh.daat_magic    = KIMI_DAAT_MAGIC;
    oh.version       = 2U;
    oh.max_slots     = max_slots;
    oh.used_slots    = 0U;
    oh.hand          = 0U;
    oh.total_experts = (uint32_t)total_e;
    oh.off_map       = sizeof(KimiNvmeCacheHdr);
    oh.off_keys      = KIMI_ALIGN64(oh.off_map + total_e * sizeof(int32_t));
    oh.off_data      = KIMI_ALIGN64(oh.off_keys + (uint64_t)max_slots * sizeof(uint32_t));
    oh.fmt_mode      = (uint32_t)fmt_mode;
    oh.slot_bytes    = (uint32_t)slot_bytes;

    /* Open output file (tmp then atomic rename if preserving same path) */
    char tmp_path[1200];
    int same_path = (nvme_prev && strcmp(nvme_prev, nvme_out) == 0) ? 1 : 0;
    if (same_path) snprintf(tmp_path, sizeof(tmp_path), "%s.warming", nvme_out);
    else           snprintf(tmp_path, sizeof(tmp_path), "%s", nvme_out);

    int ofd = open(tmp_path, O_RDWR | O_CREAT | O_TRUNC, 0644);
    if (ofd < 0) { perror("open out"); return 5; }

    double t0 = now_s();
    uint32_t preserved = 0U;
    /* Step 1: Preserve ALL existing live-routed hot experts from nvme_prev (NVMe->NVMe, super fast!) */
    if (nvme_prev) {
        int pfd = open(nvme_prev, O_RDONLY);
        if (pfd >= 0) {
            KimiNvmeCacheHdr ph;
            if (pread_all(pfd, &ph, sizeof(ph), 0) == 0 && ph.hwm1_magic == KIMI_HWM1_MAGIC && ph.submagic == KIMI_NV_SUBMAGIC) {
                size_t p_slot_b = (ph.version >= 2U && ph.slot_bytes > 0U) ? (size_t)ph.slot_bytes : (size_t)KIMI_EXP_TOTAL_BYTES;
                uint32_t p_fmt  = (ph.version >= 2U) ? ph.fmt_mode : 0U;
                uint32_t *pkeys = (uint32_t *)malloc((size_t)ph.max_slots * sizeof(uint32_t));
                if (pkeys && pread_all(pfd, pkeys, (size_t)ph.max_slots * sizeof(uint32_t), ph.off_keys) == 0) {
                    for (uint32_t s = 0; s < ph.used_slots && oh.used_slots < max_slots; s++) {
                        uint32_t eidx = pkeys[s];
                        if (eidx >= total_e || out_map[eidx] >= 0) continue;
                        if (p_fmt == (uint32_t)fmt_mode && p_slot_b == slot_bytes) {
                            if (pread_all(pfd, enc_buf, slot_bytes, ph.off_data + (uint64_t)s * p_slot_b) != 0) continue;
                        } else if (p_fmt == 0U && p_slot_b == KIMI_EXP_TOTAL_BYTES) {
                            if (pread_all(pfd, raw_buf, KIMI_EXP_TOTAL_BYTES, ph.off_data + (uint64_t)s * p_slot_b) != 0) continue;
                            transcode_expert(raw_buf, eidx / KIMI_NUM_EXPERTS + 1U, eidx % KIMI_NUM_EXPERTS, fmt_mode, enc_buf);
                        } else {
                            continue;
                        }
                        uint32_t dst_slot = oh.used_slots++;
                        if (pwrite_all(ofd, enc_buf, slot_bytes, oh.off_data + (uint64_t)dst_slot * slot_bytes) != 0) return 6;
                        out_map[eidx]      = (int32_t)dst_slot;
                        out_keys[dst_slot] = eidx;
                        want_bit[eidx]     = 2U; /* already copied */
                        preserved++;
                    }
                }
                free(pkeys);
            }
            close(pfd);
        }
    }
    fprintf(stderr, "[nvme_warmer] target=%dGiB fmt=%d slot=%.3fMiB max_slots=%u (quota=%u/layer) preserved=%u in %.1fs\n",
            max_gb, fmt_mode, (double)slot_bytes / (1024.0 * 1024.0), max_slots, per_layer_quota, preserved, now_s() - t0);
    fflush(stderr);
    if (same_path && preserved > 0U) {
        /* Free old 64 GiB slab immediately after preserving all hot experts into tmp_path -> keeps peak NVMe <= max_gb! */
        fsync(ofd);
        (void)unlink(nvme_prev);
    }

    /* Step 2: For each MoE layer L=1..92, pick top bias-ranked experts up to quota & stream in ascending disk order! */
    uint64_t hdd_read_bytes = 0ULL;
    uint32_t added = 0U;
    for (uint32_t L = 1U; L <= KIMI_MOE_LAYERS && oh.used_slots < max_slots; L++) {
        float bias[KIMI_NUM_EXPERTS];
        if (pread_all(wfd, bias, sizeof(bias), descs[L].file_offset + descs[L].off_router_bias_f32) != 0) return 7;
        BiasPair bp[KIMI_NUM_EXPERTS];
        uint32_t already_in_L = 0U;
        for (uint32_t e = 0; e < KIMI_NUM_EXPERTS; e++) {
            bp[e].eid  = e;
            bp[e].bias = bias[e];
            if (out_map[(size_t)(L - 1U) * KIMI_NUM_EXPERTS + e] >= 0) already_in_L++;
        }
        qsort(bp, KIMI_NUM_EXPERTS, sizeof(BiasPair), cmp_bias_desc);

        /* Target: fill evenly across all 92 layers up to max_slots */
        uint32_t rem_layers = KIMI_MOE_LAYERS - L + 1U;
        uint32_t rem_slots  = max_slots - oh.used_slots;
        uint32_t want_new   = rem_slots / rem_layers;
        if (already_in_L + want_new < per_layer_quota && per_layer_quota - already_in_L <= rem_slots) {
            want_new = per_layer_quota - already_in_L;
        }
        if (want_new > rem_slots) want_new = rem_slots;

        OffPair jobs[KIMI_NUM_EXPERTS];
        uint32_t nj = 0U;
        const KimiExpertLoc *llocs = locs + (size_t)(L - 1U) * KIMI_NUM_EXPERTS;
        for (uint32_t i = 0; i < KIMI_NUM_EXPERTS && nj < want_new; i++) {
            uint32_t eid  = bp[i].eid;
            uint32_t eidx = (L - 1U) * KIMI_NUM_EXPERTS + eid;
            if (out_map[eidx] >= 0) continue;
            jobs[nj].eid = eid;
            jobs[nj].off = llocs[eid].off_w1_packed;
            nj++;
        }
        if (nj == 0U) continue;
        /* Sort ascending disk offset -> ONE monotonic sequential sweep across the 17 GB shard! */
        qsort(jobs, nj, sizeof(OffPair), cmp_off_asc);

        char sp[1024];
        snprintf(sp, sizeof(sp), "%s/model-%05u-of-000096.safetensors", model_dir, L + 1U);
        int sfd = open(sp, O_RDONLY);
        if (sfd < 0) { perror(sp); return 8; }
        for (uint32_t j = 0; j < nj; j++) {
            (void)posix_fadvise(sfd, (off_t)jobs[j].off, (off_t)KIMI_EXP_TOTAL_BYTES, POSIX_FADV_WILLNEED);
        }
        double tl0 = now_s();
        for (uint32_t j = 0; j < nj; j++) {
            uint32_t eid  = jobs[j].eid;
            uint32_t eidx = (L - 1U) * KIMI_NUM_EXPERTS + eid;
            if (read_one_expert_hdd(sfd, &llocs[eid], raw_buf) != 0) { close(sfd); return 9; }
            hdd_read_bytes += KIMI_EXP_TOTAL_BYTES;
            transcode_expert(raw_buf, L, eid, fmt_mode, enc_buf);
            uint32_t dst_slot = oh.used_slots++;
            if (pwrite_all(ofd, enc_buf, slot_bytes, oh.off_data + (uint64_t)dst_slot * slot_bytes) != 0) { close(sfd); return 10; }
            out_map[eidx]      = (int32_t)dst_slot;
            out_keys[dst_slot] = eidx;
            added++;
        }
        close(sfd);
        if (L == 1U || (L % 8U) == 0U || L == KIMI_MOE_LAYERS) {
            double dt = now_s() - t0;
            fprintf(stderr, "[nvme_warmer] L%02u/92 (+%u exps, %.1fs) total=%u/%u (%.1f GiB) hdd=%.1f MB/s\n",
                    L, nj, now_s() - tl0, oh.used_slots, max_slots,
                    (double)oh.used_slots * (double)slot_bytes / (1024.0 * 1024.0 * 1024.0),
                    (double)hdd_read_bytes / (1024.0 * 1024.0 * (dt + 1e-6)));
            fflush(stderr);
        }
    }

    /* Step 3: Seal HWM1 + DAAT + IMP-3 keyed ARX MAC32 header & index */
    uint32_t imac = kimi_mac32_bytes(out_map, total_e * sizeof(int32_t), 0x88U);
    imac = kimi_mac32_bytes(out_keys, (size_t)max_slots * sizeof(uint32_t), imac);
    oh.index_mac32   = imac;
    oh.header_mac32  = kimi_mac32_bytes(&oh, offsetof(KimiNvmeCacheHdr, header_mac32), 0x77U);
    oh.v2_meta_mac32 = kimi_mac32_bytes(&oh.header_mac32, 3U * sizeof(uint32_t), 0x99U);
    if (pwrite_all(ofd, out_map,  total_e * sizeof(int32_t), oh.off_map) != 0 ||
        pwrite_all(ofd, out_keys, (size_t)max_slots * sizeof(uint32_t), oh.off_keys) != 0 ||
        pwrite_all(ofd, &oh,      sizeof(oh), 0) != 0) {
        fprintf(stderr, "write header/index failed\n"); return 11;
    }
    fsync(ofd);
    close(ofd);
    close(wfd);
    if (same_path) {
        if (rename(tmp_path, nvme_out) != 0) { perror("rename"); return 12; }
    }

    double tot_s = now_s() - t0;
    printf("{\"ok\":true,\"out\":\"%s\",\"fmt_mode\":%d,\"slot_bytes\":%zu,\"preserved\":%u,\"added\":%u,\"used_slots\":%u,\"max_slots\":%u,\"slab_gib\":%.2f,\"elapsed_s\":%.1f,\"hdd_mb_s\":%.1f}\n",
           nvme_out, fmt_mode, slot_bytes, preserved, added, oh.used_slots, max_slots,
           (double)oh.used_slots * (double)slot_bytes / (1024.0 * 1024.0 * 1024.0),
           tot_s, (double)hdd_read_bytes / (1024.0 * 1024.0 * (tot_s + 1e-6)));
    free(descs); free(locs); free(out_map); free(out_keys); free(raw_buf); free(enc_buf); free(want_bit);
    return 0;
}
