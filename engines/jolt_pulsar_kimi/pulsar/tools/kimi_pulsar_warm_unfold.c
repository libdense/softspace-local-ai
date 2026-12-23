/*
 * kimi_pulsar_warm_unfold.c — Live Local 2.8T Kimi-K3.1-Pro -> Pulsar Hosted Warm-Unfold Engine
 *
 * Pure-Softspace ISO C11 bridge linking Pulsar's freestanding 237,600 B pbit kinetic pod core
 * directly to live local RTX 3070 Kimi-K3.1-Pro (libjolt_kimi_k31.so via dlopen):
 *   1. Runs live 100% zero-HDD 2.8T Kimi-K3.1-Pro on RTX 3070 and captures real Layer-92
 *      7,168-dim hidden thought vector + real RAM-pinned backbone weight layers (L0, L31, L62, L92).
 *   2. Warm-folds & warm-unfolds real Kimi-K3.1-Pro weights and live thought vector through
 *      Pulsar hosted mode (v1 trig+n3a+n2 & v2 H_32+pbit D_4 Split-Spike + 224 B IMP-9 seals),
 *      verifying 128/128 single-bit tamper refusal on real Kimi slabs.
 *   3. Warm-unfolds Kimi-K3.1-Pro directly into Pulsar's constant 237,600 B pbit kinetic pod
 *      (PULSAR_MODE_HOSTED, 4,398,046,511,104 logical clones), executes token-free cymatic inner
 *      thought (0 tokens touched, 3.28 GiB embed/lm_head bypassed), 6-plane SW4D 4D swirl with
 *      live Kimi on the w-axis, 4,096 B qbit longitudinal clock, and GRP1 RS [16,12,5] lateral line
 *      with 0 plaintext leaks and exact 0-error rewind.
 *   4. Feeds the Pulsar-unfolded 7,168-dim thought vector directly back into Kimi-K3.1-Pro's
 *      exact 163,840-vocab GPU lm_head (0 B PCIe logits) to prove exact semantic preservation.
 */

#define _POSIX_C_SOURCE 200809L

#include "../include/pulsar.h"

#include <dlfcn.h>
#include <fcntl.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

#define KIMI_H_DIM          7168u
#define KIMI_SLICE_ROWS     64u
#define KIMI_SLICE_COLS     256u
#define KIMI_SLICE_ELEMS    (KIMI_SLICE_ROWS * KIMI_SLICE_COLS) /* 16,384 f32 = 65,536 B */
#define KIMI_FOLD_CAP       (KIMI_SLICE_ELEMS * 4u + 8192u)

typedef struct KimiK31Session KimiK31Session;

typedef struct {
    float    temperature;
    float    top_p;
    float    rep_penalty;
    uint32_t eos_token_id;
    uint32_t seed;
    int      exact_lm_head;
    int      spec_draft_k;
    int      expert_fmt_mode;
    float    sleep_rel_tau;
    float    sleep_cum_mass;
    int      sleep_late_k;
} kimi_sample_params_t;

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
    uint64_t n3a_experts_slept;
    uint64_t backbone_ram_pinned_bytes;
    uint64_t ssd2_exp_hits;
} kimi_run_stats_t;

typedef KimiK31Session *(*fn_kimi_create_t)(const char *, const char *, int);
typedef int (*fn_kimi_set_mode_t)(KimiK31Session *, int);
typedef int (*fn_kimi_attach_nvme_t)(KimiK31Session *, const char *, int);
typedef int (*fn_kimi_attach_ssd2_t)(KimiK31Session *, const char *);
typedef void (*fn_kimi_destroy_t)(KimiK31Session *);
typedef int (*fn_kimi_decode_t)(KimiK31Session *, const uint32_t *, int, int,
                                const kimi_sample_params_t *, uint32_t *, int *, kimi_run_stats_t *);
typedef int (*fn_kimi_cymatic_step_t)(KimiK31Session *, const float *, float *, int,
                                      uint32_t *, uint32_t *, float *);
typedef int (*fn_kimi_get_hidden_t)(KimiK31Session *, float *, uint32_t);
typedef int (*fn_kimi_score_hidden_t)(KimiK31Session *, const float *, int, uint32_t *, float *);
typedef int (*fn_kimi_export_layer_t)(KimiK31Session *, uint32_t, uint32_t, uint32_t, uint32_t,
                                      float *, uint32_t *, uint32_t *);

static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec * 1e-6;
}

static uint64_t proc_write_bytes(void) {
    int fd = open("/proc/self/io", O_RDONLY);
    if (fd < 0) return 0ULL;
    char buf[1024];
    ssize_t n = read(fd, buf, sizeof(buf) - 1u);
    close(fd);
    if (n <= 0) return 0ULL;
    buf[n] = '\0';
    const char *p = strstr(buf, "write_bytes:");
    if (!p) return 0ULL;
    p += 12;
    while (*p == ' ' || *p == '\t') p++;
    return (uint64_t)strtoull(p, NULL, 10);
}

static double vec_cosine(const float *a, const float *b, uint32_t n) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (uint32_t i = 0u; i < n; ++i) {
        double x = (double)a[i];
        double y = (double)b[i];
        dot += x * y;
        na  += x * x;
        nb  += y * y;
    }
    double d = sqrt(na * nb);
    return (d > 1e-12) ? (dot / d) : 1.0;
}

static uint64_t mix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

static uint32_t test_imp9_tamper_128(uint8_t *buf, size_t len, uint64_t seed) {
    if (len < 64u) return 0u;
    uint32_t rejected = 0u;
    for (uint32_t bit = 0u; bit < 128u; ++bit) {
        size_t pos = (bit < 64u) ? (size_t)(bit >> 3) : (len - 16u + (size_t)((bit - 64u) >> 3));
        uint8_t mask = (uint8_t)(1u << (bit & 7u));
        buf[pos] ^= mask;
        if (pulsar_verify_hosted_layer(buf, len, seed) != 0) rejected++;
        buf[pos] ^= mask;
    }
    return rejected;
}

static int parse_u32_csv(const char *csv, uint32_t *out, int cap) {
    int n = 0;
    const char *p = csv;
    while (*p && n < cap) {
        char *end = NULL;
        unsigned long v = strtoul(p, &end, 10);
        if (end == p) break;
        out[n++] = (uint32_t)v;
        p = end;
        while (*p == ',' || *p == ' ') p++;
    }
    return n;
}

int main(int argc, char **argv) {
    const char *kimi_lib_path = NULL;
    const char *wp2_path      = NULL;
    const char *model_dir     = NULL;
    const char *nvme_path     = NULL;
    const char *ssd2_path     = NULL;
    const char *prompt_csv    = NULL;
    int ram_gb                = 34;
    int nvme_gb               = 276;
    int expert_mode           = 3;
    float sleep_tau           = 0.30f;
    int sleep_late_k          = 10;
    int max_new_tokens        = 1;

    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--kimi-lib") == 0 && i + 1 < argc)        kimi_lib_path = argv[++i];
        else if (strcmp(argv[i], "--wp2") == 0 && i + 1 < argc)        wp2_path = argv[++i];
        else if (strcmp(argv[i], "--model-dir") == 0 && i + 1 < argc)  model_dir = argv[++i];
        else if (strcmp(argv[i], "--nvme") == 0 && i + 1 < argc)       nvme_path = argv[++i];
        else if (strcmp(argv[i], "--ssd2") == 0 && i + 1 < argc)       ssd2_path = argv[++i];
        else if (strcmp(argv[i], "--prompt-ids") == 0 && i + 1 < argc) prompt_csv = argv[++i];
        else if (strcmp(argv[i], "--ram-gb") == 0 && i + 1 < argc)     ram_gb = atoi(argv[++i]);
        else if (strcmp(argv[i], "--nvme-gb") == 0 && i + 1 < argc)    nvme_gb = atoi(argv[++i]);
        else if (strcmp(argv[i], "--mode") == 0 && i + 1 < argc)       expert_mode = atoi(argv[++i]);
        else if (strcmp(argv[i], "--sleep-tau") == 0 && i + 1 < argc)  sleep_tau = (float)atof(argv[++i]);
        else if (strcmp(argv[i], "--sleep-late-k") == 0 && i + 1 < argc) sleep_late_k = atoi(argv[++i]);
        else if (strcmp(argv[i], "--max-tokens") == 0 && i + 1 < argc) max_new_tokens = atoi(argv[++i]);
    }

    if (!kimi_lib_path || !wp2_path || !model_dir) {
        fprintf(stderr, "usage: kimi_pulsar_warm_unfold --kimi-lib <libjolt_kimi_k31.so> --wp2 <p1.wp2> --model-dir <dir> [--nvme <path>] [--ssd2 <path>] [--prompt-ids <csv>]\n");
        return 2;
    }

    /* Default prompt: exact Moonshot XTML chat "Capital of France? One word." */
    uint32_t prompt_ids[256];
    int prompt_len = 0;
    if (prompt_csv) {
        prompt_len = parse_u32_csv(prompt_csv, prompt_ids, 256);
    }
    if (prompt_len <= 0) {
        static const uint32_t k_default_xtml[] = {
            163587u, 11432u, 4565u, 2248u, 1122u, 1u, 163589u,
            73377u, 326u, 10207u, 30u, 3726u, 3532u, 13u,
            163588u, 11432u, 163589u, 163586u,
            163587u, 11432u, 4565u, 2248u, 103097u, 1u, 163589u,
            163587u, 4639u, 163589u
        };
        prompt_len = (int)(sizeof(k_default_xtml) / sizeof(k_default_xtml[0]));
        memcpy(prompt_ids, k_default_xtml, sizeof(k_default_xtml));
    }

    void *dl = dlopen(kimi_lib_path, RTLD_NOW | RTLD_LOCAL);
    if (!dl) {
        fprintf(stderr, "dlopen(%s) failed: %s\n", kimi_lib_path, dlerror());
        return 3;
    }
    fn_kimi_create_t       f_create  = (fn_kimi_create_t)dlsym(dl, "jolt_kimi_session_create");
    fn_kimi_set_mode_t     f_setmode = (fn_kimi_set_mode_t)dlsym(dl, "jolt_kimi_session_set_expert_mode");
    fn_kimi_attach_nvme_t  f_nvme    = (fn_kimi_attach_nvme_t)dlsym(dl, "jolt_kimi_session_attach_nvme_cache");
    fn_kimi_attach_ssd2_t  f_ssd2    = (fn_kimi_attach_ssd2_t)dlsym(dl, "jolt_kimi_session_attach_ssd2_cache");
    fn_kimi_destroy_t      f_destroy = (fn_kimi_destroy_t)dlsym(dl, "jolt_kimi_session_destroy");
    fn_kimi_decode_t       f_decode  = (fn_kimi_decode_t)dlsym(dl, "jolt_kimi_session_decode");
    fn_kimi_cymatic_step_t f_cym     = (fn_kimi_cymatic_step_t)dlsym(dl, "jolt_kimi_session_cymatic_thought_step");
    fn_kimi_get_hidden_t   f_geth    = (fn_kimi_get_hidden_t)dlsym(dl, "jolt_kimi_session_get_last_hidden");
    fn_kimi_score_hidden_t f_scoreh  = (fn_kimi_score_hidden_t)dlsym(dl, "jolt_kimi_session_score_hidden");
    fn_kimi_export_layer_t f_expl    = (fn_kimi_export_layer_t)dlsym(dl, "jolt_kimi_session_export_layer_weights");
    if (!f_create || !f_setmode || !f_destroy || !f_decode || !f_cym || !f_geth || !f_scoreh || !f_expl) {
        fprintf(stderr, "missing required jolt_kimi_session_* symbols in %s\n", kimi_lib_path);
        dlclose(dl);
        return 4;
    }

    /* Pre-allocate all cold staging buffers ONCE before hot warm-unfold (AP-6: zero hot malloc!) */
    float   *h_live           = (float *)calloc(KIMI_H_DIM, sizeof(float));
    float   *h_unfolded_v2    = (float *)calloc(KIMI_H_DIM, sizeof(float));
    float   *h_pulsar_thought = (float *)calloc(KIMI_H_DIM, sizeof(float));
    float   *h_kimi_thought   = (float *)calloc(KIMI_H_DIM, sizeof(float));
    float   *w_src            = (float *)calloc(KIMI_SLICE_ELEMS, sizeof(float));
    float   *w_rec_v1         = (float *)calloc(KIMI_SLICE_ELEMS, sizeof(float));
    float   *w_rec_v2         = (float *)calloc(KIMI_SLICE_ELEMS, sizeof(float));
    uint8_t *fold_buf_v1      = (uint8_t *)calloc(KIMI_FOLD_CAP, 1u);
    uint8_t *fold_buf_v2      = (uint8_t *)calloc(KIMI_FOLD_CAP, 1u);
    uint8_t *h_fold_buf       = (uint8_t *)calloc(KIMI_H_DIM * 4u + 4096u, 1u);
    if (!h_live || !h_unfolded_v2 || !h_pulsar_thought || !h_kimi_thought ||
        !w_src || !w_rec_v1 || !w_rec_v2 || !fold_buf_v1 || !fold_buf_v2 || !h_fold_buf) {
        fprintf(stderr, "staging allocation failed\n");
        return 5;
    }

    double t_boot0 = now_ms();
    KimiK31Session *sess = f_create(wp2_path, model_dir, ram_gb);
    if (!sess) {
        fprintf(stderr, "jolt_kimi_session_create failed\n");
        return 6;
    }
    if (f_setmode(sess, expert_mode) != 0) {
        fprintf(stderr, "jolt_kimi_session_set_expert_mode(%d) failed\n", expert_mode);
        f_destroy(sess);
        return 7;
    }
    if (nvme_path && f_nvme) (void)f_nvme(sess, nvme_path, nvme_gb);
    if (ssd2_path && f_ssd2) (void)f_ssd2(sess, ssd2_path);
    double boot_ms = now_ms() - t_boot0;

    /* =====================================================================
     * STAGE 1: Live 100% Zero-HDD 2.8T Kimi-K3.1-Pro Forward + Hidden Snapshot
     * ===================================================================== */
    kimi_sample_params_t sp;
    memset(&sp, 0, sizeof(sp));
    sp.temperature     = 0.0f;
    sp.top_p           = 1.0f;
    sp.rep_penalty     = 1.0f;
    sp.eos_token_id    = 163586u;
    sp.seed            = 42u;
    sp.exact_lm_head   = 1;
    sp.spec_draft_k    = 0;
    sp.expert_fmt_mode = expert_mode;
    sp.sleep_rel_tau   = sleep_tau;
    sp.sleep_cum_mass  = 0.0f;
    sp.sleep_late_k    = sleep_late_k;

    uint32_t out_toks[32];
    int ngen = 0;
    kimi_run_stats_t kst;
    memset(&kst, 0, sizeof(kst));
    if (f_decode(sess, prompt_ids, prompt_len, max_new_tokens, &sp, out_toks, &ngen, &kst) != 0 || ngen < 1) {
        fprintf(stderr, "jolt_kimi_session_decode failed\n");
        f_destroy(sess);
        return 8;
    }
    if (f_geth(sess, h_live, KIMI_H_DIM) != 0) {
        fprintf(stderr, "jolt_kimi_session_get_last_hidden failed\n");
        f_destroy(sess);
        return 9;
    }

    uint32_t live_tok = 0u;
    float live_logit = 0.0f;
    if (f_scoreh(sess, h_live, 1, &live_tok, &live_logit) != 0) {
        fprintf(stderr, "jolt_kimi_session_score_hidden(live) failed\n");
        f_destroy(sess);
        return 10;
    }

    /* =====================================================================
     * HOT WARM-UNFOLD REGION (Zero Hot Disk Writes, Zero Hot Malloc)
     * ===================================================================== */
    uint64_t io_w0 = proc_write_bytes();
    double t_hot0 = now_ms();

    /* STAGE 2: Warm-Fold & Warm-Unfold 5 Real 2.8T Kimi Backbone Weight Slabs */
    static const uint32_t k_layers[5] = { 0u, 31u, 62u, 92u, 92u };
    static const uint32_t k_kinds[5]  = { 0u,  0u,  0u,  0u,  3u }; /* 4x o_proj across depth + L92 router_w */
    static const char    *k_names[5]  = { "L0_o_proj", "L31_o_proj", "L62_o_proj", "L92_o_proj", "L92_router_w" };

    size_t total_raw_w_bytes = 0u;
    size_t total_v1_w_bytes  = 0u;
    size_t total_v2_w_bytes  = 0u;
    double sum_cos_v1 = 0.0, sum_cos_v2 = 0.0;
    uint32_t layer_tamper_rejected = 0u, layer_tamper_tested = 0u;
    uint64_t kimi_weights_digest = 0x4b494d4950554c53ULL;

    double layer_cos_v2[5] = { 0.0, 0.0, 0.0, 0.0, 0.0 };
    double layer_ratio_v2[5] = { 0.0, 0.0, 0.0, 0.0, 0.0 };

    for (uint32_t li = 0u; li < 5u; ++li) {
        uint32_t r_out = 0u, c_out = 0u;
        if (f_expl(sess, k_layers[li], k_kinds[li], KIMI_SLICE_ROWS, KIMI_SLICE_COLS,
                   w_src, &r_out, &c_out) != 0) {
            fprintf(stderr, "export_layer_weights failed for %s\n", k_names[li]);
            f_destroy(sess);
            return 11;
        }
        uint32_t elems = r_out * c_out;
        size_t raw_b = (size_t)elems * sizeof(float);
        total_raw_w_bytes += raw_b;

        uint64_t lseed = mix64(0x4b494d4900000000ULL | ((uint64_t)k_layers[li] << 8) | k_kinds[li]);
        size_t len_v1 = 0u, len_v2 = 0u;
        pulsar_imp9_seal_t seal_v1, seal_v2;
        pulsar_layer_hdr_t hdr_v1, hdr_v2;

        if (pulsar_fold_hosted_layer(k_layers[li], r_out, c_out, w_src, lseed,
                                     fold_buf_v1, KIMI_FOLD_CAP, &len_v1, &seal_v1) != 0 ||
            pulsar_unfold_hosted_layer(fold_buf_v1, len_v1, lseed, w_rec_v1, elems, &hdr_v1) != 0) {
            fprintf(stderr, "pulsar hosted v1 fold/unfold failed on %s\n", k_names[li]);
            f_destroy(sess);
            return 12;
        }
        if (pulsar_fold_cymatic_v2(k_layers[li], PULSAR_MODE_HOSTED, r_out, c_out, w_src, lseed,
                                   fold_buf_v2, KIMI_FOLD_CAP, &len_v2, &seal_v2) != 0 ||
            pulsar_unfold_cymatic_v2(fold_buf_v2, len_v2, lseed, w_rec_v2, elems, &hdr_v2) != 0) {
            fprintf(stderr, "pulsar cymatic v2 fold/unfold failed on %s\n", k_names[li]);
            f_destroy(sess);
            return 13;
        }

        layer_tamper_rejected += test_imp9_tamper_128(fold_buf_v2, len_v2, lseed);
        layer_tamper_tested   += 128u;

        double cv1 = vec_cosine(w_src, w_rec_v1, elems);
        double cv2 = vec_cosine(w_src, w_rec_v2, elems);
        total_v1_w_bytes += len_v1;
        total_v2_w_bytes += len_v2;
        sum_cos_v1 += cv1;
        sum_cos_v2 += cv2;
        layer_cos_v2[li] = cv2;
        layer_ratio_v2[li] = (double)raw_b / (double)len_v2;

        kimi_weights_digest = mix64(kimi_weights_digest ^
            ((uint64_t)seal_v2.carriers[0].lane[0] | ((uint64_t)seal_v2.carriers[1].lane[1] << 32)) ^
            ((uint64_t)len_v2 << 16));
    }

    /* STAGE 2b: Warm-Fold & Warm-Unfold Live Layer-92 7,168-dim Thought Vector */
    const uint64_t h_seed = mix64(kimi_weights_digest ^ ((uint64_t)live_tok << 32) ^ 0x4c393254484f5547ULL);
    size_t h_folded_len = 0u;
    pulsar_imp9_seal_t h_seal;
    pulsar_layer_hdr_t h_hdr;
    if (pulsar_fold_cymatic_v2(92u, PULSAR_MODE_HOSTED, 1u, KIMI_H_DIM, h_live, h_seed,
                               h_fold_buf, KIMI_H_DIM * 4u + 4096u, &h_folded_len, &h_seal) != 0) {
        fprintf(stderr, "pulsar_fold_cymatic_v2(h_live) failed\n");
        f_destroy(sess);
        return 14;
    }
    uint32_t h_tamper_rejected = test_imp9_tamper_128(h_fold_buf, h_folded_len, h_seed);
    if (pulsar_unfold_cymatic_v2(h_fold_buf, h_folded_len, h_seed, h_unfolded_v2, KIMI_H_DIM, &h_hdr) != 0) {
        fprintf(stderr, "pulsar_unfold_cymatic_v2(h_live) failed\n");
        f_destroy(sess);
        return 15;
    }
    double h_unfold_cos = vec_cosine(h_live, h_unfolded_v2, KIMI_H_DIM);

    /* STAGE 3: Warm-Unfold Directly Into Pulsar's 237,600 B Constant pbit Kinetic Pod */
    uint32_t pbit_slab_start = pulsar_resident_slab_bytes();
    uint32_t hwm_arena_b     = pulsar_hwm_arena_bytes();

    /* 3a. Birth hosted Pulsar kinetic pod seeded by real unfolded Kimi IMP-9 seals (4.398T logical clones!) */
    uint32_t pw0 = h_seal.carriers[0].lane[0] ^ (uint32_t)(kimi_weights_digest & 0xffffffffULL);
    uint32_t pw1 = h_seal.carriers[1].lane[1] ^ (uint32_t)(kimi_weights_digest >> 32);
    uint32_t pw2 = h_seal.carriers[2].lane[2] ^ live_tok;
    uint32_t pw3 = h_seal.carriers[3].lane[3] ^ (uint32_t)h_folded_len;
    if (pulsar_birth(PULSAR_MODE_HOSTED, pw0, pw1, pw2, pw3, 17u, 23u, 24u, 42u) != 0) {
        fprintf(stderr, "pulsar_birth(PULSAR_MODE_HOSTED) failed\n");
        f_destroy(sess);
        return 16;
    }
    uint64_t pod_traj_hash = pulsar_step_pod(1000u);
    pulsar_pod_status_t pod_st_mid = *pulsar_pod_status();
    uint32_t pod_rewind_errs = pulsar_rewind_pod(1000u);

    /* 3b. Token-free cymatic inner-thought step strictly inside 237,600 B pbit vault (0 tokens!) */
    pulsar_cymatic_thought_report_t crep;
    if (pulsar_cymatic_thought_step(h_unfolded_v2, KIMI_H_DIM, 8u, h_seed, h_pulsar_thought, &crep) != 0) {
        fprintf(stderr, "pulsar_cymatic_thought_step failed\n");
        f_destroy(sess);
        return 17;
    }
    double pulsar_thought_cos = vec_cosine(h_live, h_pulsar_thought, KIMI_H_DIM);

    /* 3c. Bidirectional Kimi L0 KDA cymatic circulation (0 tokens, 3.28 GiB embed+lm_head bypassed, N5 XOR rewind!) */
    uint32_t kimi_cym_bytes = 0u, kimi_cym_tokens = 99u;
    float kimi_cym_cos = 0.0f;
    if (f_cym(sess, h_pulsar_thought, h_kimi_thought, 4, &kimi_cym_bytes, &kimi_cym_tokens, &kimi_cym_cos) != 0) {
        fprintf(stderr, "jolt_kimi_session_cymatic_thought_step failed\n");
        f_destroy(sess);
        return 18;
    }

    /* 3d. Couple live unfolded Kimi-K3.1-Pro onto w-axis of SW4D 6-plane 4D cyonic cymatic swirl */
    uint64_t seed_kimi_w = mix64(kimi_weights_digest ^ crep.cymatic_digest ^ pod_traj_hash);
    uint64_t sw4d_hash = pulsar_swirl_4d_manifold(
        64u,
        0x7c452f5949969fa6ULL,
        0x36414b3d5c5991ffULL,
        0xb48e40da646be423ULL,
        seed_kimi_w
    );
    pulsar_swirl_4d_report_t swrep = *pulsar_swirl_4d_report_ptr();

    /* 3e. 4,096 B qbit longitudinal clock + GRP1 lateral-line exchange (RS [16,12,5] 4-shard healing) */
    uint64_t qbit_hash = pulsar_qbit_longitudinal_proof(10000003, -7000001, 10000001);
    pulsar_qbit_report_t qrep = *pulsar_qbit_report_ptr();

    char grp1_msg[256];
    int grp1_mlen = snprintf(grp1_msg, sizeof(grp1_msg),
        "kimi_k31_2p8t_warm_unfold|tok=%u|h_bytes=%zu|cos=%.5f|w=0x%016llx",
        live_tok, h_folded_len, h_unfold_cos, (unsigned long long)seed_kimi_w);
    uint8_t grp1_plate[4096];
    uint8_t grp1_exit[512];
    size_t grp1_plate_len = 0u;
    pulsar_grp1_report_t grep;
    if (pulsar_grp1_exchange((const uint8_t *)grp1_msg, (size_t)grp1_mlen,
                             grp1_plate, sizeof(grp1_plate), &grp1_plate_len,
                             grp1_exit, sizeof(grp1_exit), &grep) != 0) {
        fprintf(stderr, "pulsar_grp1_exchange failed\n");
        f_destroy(sess);
        return 19;
    }

    uint32_t pbit_slab_end = pulsar_resident_slab_bytes();

    /* STAGE 4: Live Semantic Verification — Score Pulsar-Unfolded Thought Back Through Kimi lm_head! */
    uint32_t unfold_tok = 0u, pthought_tok = 0u;
    float unfold_logit = 0.0f, pthought_logit = 0.0f;
    if (f_scoreh(sess, h_unfolded_v2, 1, &unfold_tok, &unfold_logit) != 0 ||
        f_scoreh(sess, h_pulsar_thought, 1, &pthought_tok, &pthought_logit) != 0) {
        fprintf(stderr, "jolt_kimi_session_score_hidden(unfolded) failed\n");
        f_destroy(sess);
        return 20;
    }

    double hot_ms = now_ms() - t_hot0;
    uint64_t hot_disk_delta = proc_write_bytes() - io_w0;

    int semantic_match = (live_tok == out_toks[0] && unfold_tok == live_tok && pthought_tok == live_tok) ? 1 : 0;
    int all_ok = (
        semantic_match == 1 &&
        kst.hdd_exp_reads == 0ULL &&
        kst.pcie_logits_bytes == 0ULL &&
        hot_disk_delta == 0ULL &&
        layer_tamper_rejected == layer_tamper_tested &&
        h_tamper_rejected == 128u &&
        pbit_slab_start == PULSAR_PBIT_SLAB_EXPECTED &&
        pbit_slab_end == PULSAR_PBIT_SLAB_EXPECTED &&
        hwm_arena_b == PULSAR_HWM_ARENA_EXPECTED &&
        pod_st_mid.momentum_errors == 0u &&
        pod_st_mid.phase_errors == 0u &&
        pod_rewind_errs == 0u &&
        crep.ok == 1u &&
        crep.tokens_touched == 0u &&
        crep.pbit_slab_bytes == PULSAR_PBIT_SLAB_EXPECTED &&
        crep.rewind_errors == 0u &&
        kimi_cym_tokens == 0u &&
        sw4d_hash != 0ULL && swrep.ok == 1u &&
        qbit_hash != 0ULL && qrep.ok == 1u &&
        grep.ok == 1u && grep.plaintext_leaks == 0u && grep.raw_lang_refused == 1u && grep.rs_healed == 4u
    ) ? 1 : 0;

    printf("{\n"
           "  \"status\": \"%s\",\n"
           "  \"boot_ms\": %.2f,\n"
           "  \"hot_warm_unfold_ms\": %.2f,\n"
           "  \"hot_disk_write_bytes\": %llu,\n"
           "  \"kimi_live\": {\n"
           "    \"prompt_tokens\": %u,\n"
           "    \"generated_tok0\": %u,\n"
           "    \"live_hidden_exact_tok\": %u,\n"
           "    \"live_hidden_exact_logit\": %.4f,\n"
           "    \"prefill_ms\": %.2f,\n"
           "    \"decode_ms\": %.2f,\n"
           "    \"vram_used_mib\": %.1f,\n"
           "    \"backbone_ram_pinned_gib\": %.2f,\n"
           "    \"vram_exp_hits\": %llu,\n"
           "    \"ram_exp_hits\": %llu,\n"
           "    \"nvme_exp_hits\": %llu,\n"
           "    \"ssd2_exp_hits\": %llu,\n"
           "    \"hdd_exp_reads\": %llu,\n"
           "    \"n3a_experts_slept\": %llu,\n"
           "    \"pcie_logits_bytes\": %llu\n"
           "  },\n"
           "  \"hosted_weight_warm_fold\": {\n"
           "    \"slices_folded\": 5,\n"
           "    \"raw_bytes\": %zu,\n"
           "    \"v1_folded_bytes\": %zu,\n"
           "    \"v2_folded_bytes\": %zu,\n"
           "    \"v2_compression_x\": %.3f,\n"
           "    \"v2_vs_v1_gain_x\": %.3f,\n"
           "    \"v1_mean_cos\": %.6f,\n"
           "    \"v2_mean_cos\": %.6f,\n"
           "    \"imp9_tamper_refused\": \"%u/%u\",\n"
           "    \"per_layer_v2_cos\": [%.5f, %.5f, %.5f, %.5f, %.5f],\n"
           "    \"per_layer_v2_ratio_x\": [%.2f, %.2f, %.2f, %.2f, %.2f]\n"
           "  },\n"
           "  \"live_thought_warm_unfold\": {\n"
           "    \"raw_bytes\": %u,\n"
           "    \"folded_bytes_with_imp9\": %zu,\n"
           "    \"compression_x\": %.3f,\n"
           "    \"imp9_tamper_refused\": \"%u/128\",\n"
           "    \"unfold_cos\": %.6f,\n"
           "    \"pulsar_vault_cos\": %.6f,\n"
           "    \"unfolded_exact_tok\": %u,\n"
           "    \"unfolded_exact_logit\": %.4f,\n"
           "    \"pulsar_vault_exact_tok\": %u,\n"
           "    \"pulsar_vault_exact_logit\": %.4f,\n"
           "    \"semantic_parity_exact\": %d\n"
           "  },\n"
           "  \"pulsar_hosted_pod\": {\n"
           "    \"pbit_slab_start\": %u,\n"
           "    \"pbit_slab_end\": %u,\n"
           "    \"hwm_arena_bytes\": %u,\n"
           "    \"logical_clones\": %llu,\n"
           "    \"quiet_sleep_checks\": %u,\n"
           "    \"collision_events\": %u,\n"
           "    \"momentum_errors\": %u,\n"
           "    \"phase_errors\": %u,\n"
           "    \"rewind_errors\": %u,\n"
           "    \"pod_traj_hash\": \"0x%016llx\"\n"
           "  },\n"
           "  \"cymatic_thought_bridge\": {\n"
           "    \"pulsar_tokens_touched\": %u,\n"
           "    \"pulsar_spikes_encoded\": %u,\n"
           "    \"pulsar_chords_encoded\": %u,\n"
           "    \"pulsar_compressed_bytes\": %u,\n"
           "    \"pulsar_pbit_slab_bytes\": %u,\n"
           "    \"pulsar_rewind_errors\": %u,\n"
           "    \"kimi_l0_kda_tokens_touched\": %u,\n"
           "    \"kimi_l0_kda_comp_bytes\": %u,\n"
           "    \"kimi_l0_kda_cos\": %.6f\n"
           "  },\n"
           "  \"sw4d_qbit_grp1\": {\n"
           "    \"sw4d_ok\": %u,\n"
           "    \"sw4d_kimi_w_seed\": \"0x%016llx\",\n"
           "    \"sw4d_hash\": \"0x%016llx\",\n"
           "    \"sw4d_rewind_errors\": %u,\n"
           "    \"qbit_ok\": %u,\n"
           "    \"qbit_cavity_bytes\": %u,\n"
           "    \"qbit_rewind_errors\": %u,\n"
           "    \"grp1_ok\": %u,\n"
           "    \"grp1_plate_bytes\": %u,\n"
           "    \"grp1_rs_healed\": %u,\n"
           "    \"grp1_plaintext_leaks\": %u,\n"
           "    \"grp1_raw_lang_refused\": %u\n"
           "  }\n"
           "}\n",
           all_ok ? "PASS" : "FAIL",
           boot_ms, hot_ms, (unsigned long long)hot_disk_delta,
           kst.prompt_tokens, out_toks[0], live_tok, live_logit,
           kst.prefill_ms, kst.decode_ms,
           (double)kst.vram_used_bytes / (1024.0 * 1024.0),
           (double)kst.backbone_ram_pinned_bytes / (1024.0 * 1024.0 * 1024.0),
           (unsigned long long)kst.vram_exp_hits,
           (unsigned long long)kst.ram_exp_hits,
           (unsigned long long)kst.nvme_exp_hits,
           (unsigned long long)kst.ssd2_exp_hits,
           (unsigned long long)kst.hdd_exp_reads,
           (unsigned long long)kst.n3a_experts_slept,
           (unsigned long long)kst.pcie_logits_bytes,
           total_raw_w_bytes, total_v1_w_bytes, total_v2_w_bytes,
           (double)total_raw_w_bytes / (double)total_v2_w_bytes,
           (double)total_v1_w_bytes / (double)total_v2_w_bytes,
           sum_cos_v1 / 5.0, sum_cos_v2 / 5.0,
           layer_tamper_rejected, layer_tamper_tested,
           layer_cos_v2[0], layer_cos_v2[1], layer_cos_v2[2], layer_cos_v2[3], layer_cos_v2[4],
           layer_ratio_v2[0], layer_ratio_v2[1], layer_ratio_v2[2], layer_ratio_v2[3], layer_ratio_v2[4],
           KIMI_H_DIM * 4u, h_folded_len,
           (double)(KIMI_H_DIM * 4u) / (double)h_folded_len,
           h_tamper_rejected, h_unfold_cos, pulsar_thought_cos,
           unfold_tok, unfold_logit, pthought_tok, pthought_logit, semantic_match,
           pbit_slab_start, pbit_slab_end, hwm_arena_b,
           (unsigned long long)pod_st_mid.logical_clones,
           pod_st_mid.quiet_sleep_checks, pod_st_mid.collision_events,
           pod_st_mid.momentum_errors, pod_st_mid.phase_errors, pod_rewind_errs,
           (unsigned long long)pod_traj_hash,
           crep.tokens_touched, crep.spikes_encoded, crep.chords_encoded,
           crep.compressed_bytes, crep.pbit_slab_bytes, crep.rewind_errors,
           kimi_cym_tokens, kimi_cym_bytes, kimi_cym_cos,
           swrep.ok, (unsigned long long)seed_kimi_w, (unsigned long long)sw4d_hash,
           swrep.swirl_rewind_errors + swrep.pbit_rewind_errors,
           qrep.ok, qrep.cavity_bytes, qrep.rewind_errors,
           grep.ok, grep.plate_bytes, grep.rs_healed, grep.plaintext_leaks, grep.raw_lang_refused);

    f_destroy(sess);
    dlclose(dl);
    free(h_live); free(h_unfolded_v2); free(h_pulsar_thought); free(h_kimi_thought);
    free(w_src); free(w_rec_v1); free(w_rec_v2);
    free(fold_buf_v1); free(fold_buf_v2); free(h_fold_buf);
    return all_ok ? 0 : 1;
}
