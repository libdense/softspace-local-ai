/*
 * kimi_k31_packer.c — Pure-C11 Multi-Threaded Kimi-K3.1-Pro (2.8T / 104B) Softspace WP2 Packer
 *
 * - Zero Python/PyTorch/NumPy/C++ STL dependencies
 * - Reads ONLY the ~96 GiB dense backbone + embed + lm_head across 94 shards (6 parallel workers)
 * - Indexes all 82,432 native OCP MXFP4 routed experts (1.35 TB) with ZERO expert payload copy!
 * - Builds 2-bit Lloyd-Max Merlin Funnel Scout (280 MiB) + Q8 lm_head (1.10 GiB) + Split-SoA Q4_0 backbone (~29 GiB)
 * - Authenticates header, layer table, expert index, and EVERY packed layer slab with full-extent IMP-3 MAC32 (HWM1)
 */
#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <fcntl.h>
#include <unistd.h>
#include <pthread.h>
#include <sys/stat.h>
#include <time.h>

#include "kimi_k31_format.h"

static double now_sec(void) {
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

/* Fast exact BF16 <-> F32 & IEEE FP16 conversion (zero FMA, C11 portable) */
static inline float bf16_to_f32(uint16_t b) {
    union { uint32_t u; float f; } v;
    v.u = (uint32_t)b << 16;
    return v.f;
}

static inline uint16_t f32_to_fp16(float x) {
    union { float f; uint32_t u; } v;
    v.f = x;
    uint32_t u = v.u;
    uint32_t sign = (u >> 16) & 0x8000U;
    int32_t exp = (int32_t)((u >> 23) & 0xFFU) - 127 + 15;
    uint32_t mant = u & 0x7FFFFFU;
    if (exp <= 0) {
        if (exp < -10) return (uint16_t)sign;
        mant |= 0x800000U;
        uint32_t shift = (uint32_t)(14 - exp);
        uint32_t r = (mant >> shift) + ((mant >> (shift - 1U)) & 1U);
        return (uint16_t)(sign | r);
    }
    if (exp >= 31) return (uint16_t)(sign | 0x7BFFU);
    uint32_t r = (mant + 0x1000U) >> 13;
    if (r >= 0x400U) { exp++; r = 0; if (exp >= 31) return (uint16_t)(sign | 0x7BFFU); }
    return (uint16_t)(sign | ((uint32_t)exp << 10) | r);
}

/* Minimal, fast safetensors header parser (hash table of tensor name -> data_offsets) */
typedef struct {
    char    *name;
    uint64_t off0;
    uint64_t off1;
    uint32_t dtype_id; /* 1=BF16, 2=F32, 3=U8 */
} StEntry;

typedef struct {
    char    *json_buf;
    uint64_t data_base;
    StEntry *entries;
    uint32_t count;
    uint32_t cap;
    int32_t *hash_tbl;
    uint32_t hash_mask;
} StShard;

static uint32_t fnv1a_str(const char *s) {
    uint32_t h = 2166136261U;
    while (*s) { h ^= (uint8_t)(*s++); h *= 16777619U; }
    return h;
}

static void st_free(StShard *sh) {
    free(sh->json_buf);
    free(sh->entries);
    free(sh->hash_tbl);
    memset(sh, 0, sizeof(*sh));
}

static int st_load_header(int fd, StShard *sh) {
    memset(sh, 0, sizeof(*sh));
    uint64_t hdr_len = 0;
    if (pread_all(fd, &hdr_len, 8, 0) != 0) return -1;
    if (hdr_len == 0 || hdr_len > 128ULL * 1024ULL * 1024ULL) return -2;
    sh->json_buf = (char *)malloc((size_t)hdr_len + 1U);
    if (!sh->json_buf) return -3;
    if (pread_all(fd, sh->json_buf, (size_t)hdr_len, 8) != 0) { st_free(sh); return -4; }
    sh->json_buf[hdr_len] = '\0';
    sh->data_base = 8ULL + hdr_len;

    sh->cap = 8192U;
    sh->entries = (StEntry *)malloc((size_t)sh->cap * sizeof(StEntry));
    if (!sh->entries) { st_free(sh); return -5; }

    /* Parse top-level JSON object: "tensor_name": { "dtype": "...", "shape": [...], "data_offsets": [a, b] } */
    char *p = sh->json_buf;
    while (*p && *p != '{') p++;
    if (*p != '{') { st_free(sh); return -6; }
    p++;

    while (*p) {
        while (*p && (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r' || *p == ',')) p++;
        if (*p == '}' || *p == '\0') break;
        if (*p != '"') { st_free(sh); return -7; }
        p++;
        char *key = p;
        while (*p && *p != '"') { if (*p == '\\' && p[1]) p += 2; else p++; }
        if (*p != '"') { st_free(sh); return -8; }
        *p++ = '\0';

        while (*p && *p != '{') p++;
        if (*p != '{') { st_free(sh); return -9; }
        char *obj_start = p;
        int depth = 0;
        int in_str = 0;
        while (*p) {
            if (*p == '"' && (p == obj_start || p[-1] != '\\')) in_str = !in_str;
            else if (!in_str) {
                if (*p == '{') depth++;
                else if (*p == '}') { depth--; if (depth == 0) { p++; break; } }
            }
            p++;
        }
        char *obj_end = p;

        if (strcmp(key, "__metadata__") == 0) continue;

        /* Temporarily null-terminate object to locate dtype & data_offsets */
        char saved = *obj_end;
        *obj_end = '\0';
        uint32_t dt = 0;
        char *dp = strstr(obj_start, "\"dtype\"");
        if (dp) {
            if (strstr(dp, "\"BF16\"")) dt = 1;
            else if (strstr(dp, "\"F32\"")) dt = 2;
            else if (strstr(dp, "\"U8\"")) dt = 3;
        }
        char *op = strstr(obj_start, "\"data_offsets\"");
        uint64_t o0 = 0, o1 = 0;
        if (op) {
            char *lb = strchr(op, '[');
            if (lb) {
                char *end1 = NULL;
                o0 = strtoull(lb + 1, &end1, 10);
                if (end1) {
                    char *cm = strchr(end1, ',');
                    if (cm) o1 = strtoull(cm + 1, NULL, 10);
                }
            }
        }
        *obj_end = saved;

        if (sh->count == sh->cap) {
            sh->cap *= 2U;
            StEntry *ne = (StEntry *)realloc(sh->entries, (size_t)sh->cap * sizeof(StEntry));
            if (!ne) { st_free(sh); return -10; }
            sh->entries = ne;
        }
        sh->entries[sh->count].name = key;
        sh->entries[sh->count].off0 = o0;
        sh->entries[sh->count].off1 = o1;
        sh->entries[sh->count].dtype_id = dt;
        sh->count++;
    }

    uint32_t hsz = 1U;
    while (hsz < sh->count * 2U + 16U) hsz <<= 1;
    sh->hash_mask = hsz - 1U;
    sh->hash_tbl = (int32_t *)malloc((size_t)hsz * sizeof(int32_t));
    if (!sh->hash_tbl) { st_free(sh); return -11; }
    for (uint32_t i = 0; i < hsz; i++) sh->hash_tbl[i] = -1;
    for (uint32_t i = 0; i < sh->count; i++) {
        uint32_t slot = fnv1a_str(sh->entries[i].name) & sh->hash_mask;
        while (sh->hash_tbl[slot] != -1) slot = (slot + 1U) & sh->hash_mask;
        sh->hash_tbl[slot] = (int32_t)i;
    }
    return 0;
}

static const StEntry *st_find(const StShard *sh, const char *name) {
    uint32_t slot = fnv1a_str(name) & sh->hash_mask;
    while (sh->hash_tbl[slot] != -1) {
        const StEntry *e = &sh->entries[sh->hash_tbl[slot]];
        if (strcmp(e->name, name) == 0) return e;
        slot = (slot + 1U) & sh->hash_mask;
    }
    return NULL;
}

/* Read a BF16 or F32 tensor into F32 destination */
static int read_tensor_as_f32(int fd, const StShard *sh, const char *name, float *dst, size_t n_elems) {
    const StEntry *e = st_find(sh, name);
    if (!e) { fprintf(stderr, "MISSING tensor: %s\n", name); return -1; }
    uint64_t bytes = e->off1 - e->off0;
    if (e->dtype_id == 2U && bytes >= n_elems * 4U) {
        return pread_all(fd, dst, n_elems * 4U, sh->data_base + e->off0);
    } else if (e->dtype_id == 1U && bytes >= n_elems * 2U) {
        uint16_t *tmp = (uint16_t *)malloc(n_elems * 2U);
        if (!tmp) return -2;
        int rc = pread_all(fd, tmp, n_elems * 2U, sh->data_base + e->off0);
        if (rc == 0) {
            for (size_t i = 0; i < n_elems; i++) dst[i] = bf16_to_f32(tmp[i]);
        }
        free(tmp);
        return rc;
    }
    fprintf(stderr, "BAD dtype/size for %s: dt=%u bytes=%llu expect=%zu\n",
            name, e->dtype_id, (unsigned long long)bytes, n_elems);
    return -3;
}

/* Read a BF16 matrix into FP16 destination */
static int read_bf16_as_fp16(int fd, const StShard *sh, const char *name, uint16_t *dst, size_t n_elems) {
    const StEntry *e = st_find(sh, name);
    if (!e || e->dtype_id != 1U || (e->off1 - e->off0) != n_elems * 2U) {
        fprintf(stderr, "BAD BF16->FP16 tensor: %s\n", name);
        return -1;
    }
    const size_t chunk = 4U * 1024U * 1024U;
    uint16_t *tmp = (uint16_t *)malloc(chunk * 2U);
    if (!tmp) return -2;
    size_t done = 0;
    while (done < n_elems) {
        size_t take = (n_elems - done > chunk) ? chunk : (n_elems - done);
        if (pread_all(fd, tmp, take * 2U, sh->data_base + e->off0 + done * 2U) != 0) {
            free(tmp);
            return -3;
        }
        for (size_t i = 0; i < take; i++) dst[done + i] = f32_to_fp16(bf16_to_f32(tmp[i]));
        done += take;
    }
    free(tmp);
    return 0;
}

/* Read BF16 [rows, cols] and quantize to Split-SoA Q4_0 (group_size=32, symmetric [-7..7]) */
static int read_bf16_to_q4(int fd, const StShard *sh, const char *name,
                           uint32_t rows, uint32_t cols,
                           uint8_t *dst_qs, uint16_t *dst_sc) {
    const StEntry *e = st_find(sh, name);
    size_t n_elems = (size_t)rows * (size_t)cols;
    if (!e || e->dtype_id != 1U || (e->off1 - e->off0) != n_elems * 2U) {
        fprintf(stderr, "BAD BF16->Q4 tensor: %s (got %llu vs %zu)\n",
                name, e ? (unsigned long long)(e->off1 - e->off0) : 0ULL, n_elems * 2U);
        return -1;
    }
    const uint32_t row_chunk = 512U;
    uint16_t *buf = (uint16_t *)malloc((size_t)row_chunk * (size_t)cols * 2U);
    if (!buf) return -2;
    uint32_t nb = cols / 32U;
    uint32_t r = 0;
    while (r < rows) {
        uint32_t take = (rows - r > row_chunk) ? row_chunk : (rows - r);
        uint64_t off = sh->data_base + e->off0 + (uint64_t)r * (uint64_t)cols * 2ULL;
        if (pread_all(fd, buf, (size_t)take * (size_t)cols * 2U, off) != 0) {
            free(buf);
            return -3;
        }
        for (uint32_t dr = 0; dr < take; dr++) {
            const uint16_t *row_bf = buf + (size_t)dr * (size_t)cols;
            uint8_t  *out_q = dst_qs + (size_t)(r + dr) * (size_t)(cols / 2U);
            uint16_t *out_s = dst_sc + (size_t)(r + dr) * (size_t)nb;
            for (uint32_t b = 0; b < nb; b++) {
                float vals[32];
                float amax = 0.0f;
                for (int j = 0; j < 32; j++) {
                    float v = bf16_to_f32(row_bf[b * 32U + (uint32_t)j]);
                    vals[j] = v;
                    float av = fabsf(v);
                    if (av > amax) amax = av;
                }
                float sc = amax / 7.0f;
                float inv = (sc > 1e-12f) ? (1.0f / sc) : 0.0f;
                out_s[b] = f32_to_fp16(sc);
                for (int j = 0; j < 16; j++) {
                    int q0 = (int)lrintf(vals[2 * j] * inv);
                    int q1 = (int)lrintf(vals[2 * j + 1] * inv);
                    if (q0 < -8) q0 = -8;
                    else if (q0 > 7) q0 = 7;
                    if (q1 < -8) q1 = -8;
                    else if (q1 > 7) q1 = 7;
                    out_q[b * 16U + (uint32_t)j] = (uint8_t)(((q0 + 8) & 0xF) | (((q1 + 8) & 0xF) << 4));
                }
            }
        }
        r += take;
    }
    free(buf);
    return 0;
}

/* Compute exact packed slab layout for Layer L */
static void plan_layer_desc(uint32_t L, KimiLayerDesc *d) {
    memset(d, 0, sizeof(*d));
    d->hwm1_magic = KIMI_HWM1_MAGIC;
    d->layer_id   = L;
    d->is_kda     = (uint32_t)kimi_is_kda_layer(L);
    d->is_dense   = (L == 0U) ? 1U : 0U;

    uint64_t off = 0;
    #define ALLOC_BYTES(field, nbytes) do { (field) = off; off = KIMI_ALIGN64(off + (uint64_t)(nbytes)); } while (0)
    #define ALLOC_Q4(mat, rows, cols) do { \
        ALLOC_BYTES((mat).qs_off, KIMI_Q4_QS_BYTES((rows), (cols))); \
        ALLOC_BYTES((mat).sc_off, KIMI_Q4_SC_BYTES((rows), (cols))); \
    } while (0)

    ALLOC_BYTES(d->off_self_attn_res_norm,  KIMI_H * 4ULL);
    ALLOC_BYTES(d->off_self_attn_res_proj,  KIMI_H * 4ULL);
    ALLOC_BYTES(d->off_input_layernorm,     KIMI_H * 4ULL);
    ALLOC_BYTES(d->off_mlp_res_norm,        KIMI_H * 4ULL);
    ALLOC_BYTES(d->off_mlp_res_proj,        KIMI_H * 4ULL);
    ALLOC_BYTES(d->off_post_attn_layernorm, KIMI_H * 4ULL);

    if (d->is_kda) {
        ALLOC_Q4(d->q_proj, KIMI_KDA_D, KIMI_H);
        ALLOC_Q4(d->k_proj, KIMI_KDA_D, KIMI_H);
        ALLOC_Q4(d->v_proj, KIMI_KDA_D, KIMI_H);
        ALLOC_Q4(d->g_proj, KIMI_KDA_D, KIMI_H);
        ALLOC_Q4(d->o_proj, KIMI_H, KIMI_KDA_D);
        ALLOC_BYTES(d->off_f_a_proj_f16, (uint64_t)KIMI_HDIM * KIMI_H * 2ULL);
        ALLOC_BYTES(d->off_f_b_proj_f16, (uint64_t)KIMI_KDA_D * KIMI_HDIM * 2ULL);
        ALLOC_BYTES(d->off_b_proj_f16,   (uint64_t)KIMI_NH * KIMI_H * 2ULL);
        ALLOC_BYTES(d->off_q_conv1d_f32, (uint64_t)KIMI_KDA_D * KIMI_CONV_K * 4ULL);
        ALLOC_BYTES(d->off_k_conv1d_f32, (uint64_t)KIMI_KDA_D * KIMI_CONV_K * 4ULL);
        ALLOC_BYTES(d->off_v_conv1d_f32, (uint64_t)KIMI_KDA_D * KIMI_CONV_K * 4ULL);
        ALLOC_BYTES(d->off_A_log_f32,    (uint64_t)KIMI_NH * 4ULL);
        ALLOC_BYTES(d->off_dt_bias_f32,  (uint64_t)KIMI_KDA_D * 4ULL);
        ALLOC_BYTES(d->off_o_norm_f32,   (uint64_t)KIMI_HDIM * 4ULL);
    } else {
        ALLOC_BYTES(d->off_q_a_proj_f16,  (uint64_t)KIMI_MLA_QLORA * KIMI_H * 2ULL);
        ALLOC_BYTES(d->off_q_a_norm_f32,  (uint64_t)KIMI_MLA_QLORA * 4ULL);
        ALLOC_Q4(d->q_b_proj, KIMI_MLA_QB_OUT, KIMI_MLA_QLORA);
        ALLOC_BYTES(d->off_kv_a_proj_f16, (uint64_t)KIMI_MLA_KVA_OUT * KIMI_H * 2ULL);
        ALLOC_BYTES(d->off_kv_a_norm_f32, (uint64_t)KIMI_MLA_KVLORA * 4ULL);
        ALLOC_BYTES(d->off_kv_b_proj_f16, (uint64_t)KIMI_MLA_KVB_OUT * KIMI_MLA_KVLORA * 2ULL);
        ALLOC_Q4(d->g_proj, KIMI_KDA_D, KIMI_H);
        ALLOC_Q4(d->o_proj, KIMI_H, KIMI_KDA_D);
    }

    if (d->is_dense) {
        ALLOC_Q4(d->mlp_gate, KIMI_DENSE_I, KIMI_H);
        ALLOC_Q4(d->mlp_up,   KIMI_DENSE_I, KIMI_H);
        ALLOC_Q4(d->mlp_down, KIMI_H, KIMI_DENSE_I);
    } else {
        ALLOC_Q4(d->mlp_gate, KIMI_SH_I, KIMI_H);
        ALLOC_Q4(d->mlp_up,   KIMI_SH_I, KIMI_H);
        ALLOC_Q4(d->mlp_down, KIMI_H, KIMI_SH_I);
        ALLOC_BYTES(d->off_router_w_f16,    (uint64_t)KIMI_NUM_EXPERTS * KIMI_H * 2ULL);
        ALLOC_BYTES(d->off_router_bias_f32, (uint64_t)KIMI_NUM_EXPERTS * 4ULL);
        ALLOC_Q4(d->routed_down, KIMI_LAT_H, KIMI_H);
        ALLOC_BYTES(d->off_routed_norm_f32, (uint64_t)KIMI_LAT_H * 4ULL);
        ALLOC_Q4(d->routed_up,   KIMI_H, KIMI_LAT_H);
    }

    #undef ALLOC_Q4
    #undef ALLOC_BYTES
    d->slab_bytes = KIMI_ALIGN64(off);
}

typedef struct {
    const char    *model_dir;
    int            out_fd;
    uint32_t       num_layers;
    KimiLayerDesc *descs;
    KimiExpertLoc *exp_locs;
    pthread_mutex_t next_mu;
    pthread_mutex_t write_mu;
    uint32_t       next_layer;
    uint32_t       done_layers;
    int            had_err;
    double         t_start;
} PackCtx;

static void *pack_layer_worker(void *arg) {
    PackCtx *ctx = (PackCtx *)arg;
    for (;;) {
        pthread_mutex_lock(&ctx->next_mu);
        if (ctx->had_err || ctx->next_layer >= ctx->num_layers) {
            pthread_mutex_unlock(&ctx->next_mu);
            break;
        }
        uint32_t L = ctx->next_layer++;
        pthread_mutex_unlock(&ctx->next_mu);

        KimiLayerDesc *d = &ctx->descs[L];
        char shard_path[1024];
        snprintf(shard_path, sizeof(shard_path), "%s/model-%05u-of-000096.safetensors",
                 ctx->model_dir, L + 1U);
        int fd = open(shard_path, O_RDONLY);
        if (fd < 0) {
            fprintf(stderr, "ERROR: cannot open %s\n", shard_path);
            ctx->had_err = 1;
            break;
        }
        StShard sh;
        if (st_load_header(fd, &sh) != 0) {
            fprintf(stderr, "ERROR: bad safetensors header in %s\n", shard_path);
            close(fd);
            ctx->had_err = 1;
            break;
        }

        uint8_t *slab = (uint8_t *)calloc(1, (size_t)d->slab_bytes);
        if (!slab) { st_free(&sh); close(fd); ctx->had_err = 1; break; }

        char tname[256];
        int rc = 0;
        #define LD_F32(off_f, suff, n) do { \
            if (rc == 0) { \
                snprintf(tname, sizeof(tname), "language_model.model.layers.%u.%s", L, (suff)); \
                rc = read_tensor_as_f32(fd, &sh, tname, (float *)(slab + (off_f)), (n)); \
            } \
        } while (0)
        #define LD_F16(off_f, suff, n) do { \
            if (rc == 0) { \
                snprintf(tname, sizeof(tname), "language_model.model.layers.%u.%s", L, (suff)); \
                rc = read_bf16_as_fp16(fd, &sh, tname, (uint16_t *)(slab + (off_f)), (n)); \
            } \
        } while (0)
        #define LD_Q4(mat, suff, rows, cols) do { \
            if (rc == 0) { \
                snprintf(tname, sizeof(tname), "language_model.model.layers.%u.%s", L, (suff)); \
                rc = read_bf16_to_q4(fd, &sh, tname, (rows), (cols), \
                                     slab + (mat).qs_off, (uint16_t *)(slab + (mat).sc_off)); \
            } \
        } while (0)

        LD_F32(d->off_self_attn_res_norm,  "self_attention_res_norm.weight", KIMI_H);
        LD_F32(d->off_self_attn_res_proj,  "self_attention_res_proj.weight", KIMI_H);
        LD_F32(d->off_input_layernorm,     "input_layernorm.weight",         KIMI_H);
        LD_F32(d->off_mlp_res_norm,        "mlp_res_norm.weight",            KIMI_H);
        LD_F32(d->off_mlp_res_proj,        "mlp_res_proj.weight",            KIMI_H);
        LD_F32(d->off_post_attn_layernorm, "post_attention_layernorm.weight",KIMI_H);

        if (d->is_kda) {
            LD_Q4(d->q_proj, "self_attn.q_proj.weight", KIMI_KDA_D, KIMI_H);
            LD_Q4(d->k_proj, "self_attn.k_proj.weight", KIMI_KDA_D, KIMI_H);
            LD_Q4(d->v_proj, "self_attn.v_proj.weight", KIMI_KDA_D, KIMI_H);
            LD_Q4(d->g_proj, "self_attn.g_proj.weight", KIMI_KDA_D, KIMI_H);
            LD_Q4(d->o_proj, "self_attn.o_proj.weight", KIMI_H, KIMI_KDA_D);
            LD_F16(d->off_f_a_proj_f16, "self_attn.f_a_proj.weight", (size_t)KIMI_HDIM * KIMI_H);
            LD_F16(d->off_f_b_proj_f16, "self_attn.f_b_proj.weight", (size_t)KIMI_KDA_D * KIMI_HDIM);
            LD_F16(d->off_b_proj_f16,   "self_attn.b_proj.weight",   (size_t)KIMI_NH * KIMI_H);
            LD_F32(d->off_q_conv1d_f32, "self_attn.q_conv1d.weight", (size_t)KIMI_KDA_D * KIMI_CONV_K);
            LD_F32(d->off_k_conv1d_f32, "self_attn.k_conv1d.weight", (size_t)KIMI_KDA_D * KIMI_CONV_K);
            LD_F32(d->off_v_conv1d_f32, "self_attn.v_conv1d.weight", (size_t)KIMI_KDA_D * KIMI_CONV_K);
            /* A_log is padded [128] on disk; first 96 entries are the real 96 heads */
            LD_F32(d->off_A_log_f32,    "self_attn.A_log",           KIMI_NH);
            LD_F32(d->off_dt_bias_f32,  "self_attn.dt_bias",         KIMI_KDA_D);
            LD_F32(d->off_o_norm_f32,   "self_attn.o_norm.weight",   KIMI_HDIM);
        } else {
            LD_F16(d->off_q_a_proj_f16,  "self_attn.q_a_proj.weight",          (size_t)KIMI_MLA_QLORA * KIMI_H);
            LD_F32(d->off_q_a_norm_f32,  "self_attn.q_a_layernorm.weight",     KIMI_MLA_QLORA);
            LD_Q4(d->q_b_proj,           "self_attn.q_b_proj.weight",          KIMI_MLA_QB_OUT, KIMI_MLA_QLORA);
            LD_F16(d->off_kv_a_proj_f16, "self_attn.kv_a_proj_with_mqa.weight",(size_t)KIMI_MLA_KVA_OUT * KIMI_H);
            LD_F32(d->off_kv_a_norm_f32, "self_attn.kv_a_layernorm.weight",    KIMI_MLA_KVLORA);
            LD_F16(d->off_kv_b_proj_f16, "self_attn.kv_b_proj.weight",         (size_t)KIMI_MLA_KVB_OUT * KIMI_MLA_KVLORA);
            LD_Q4(d->g_proj,             "self_attn.g_proj.weight",            KIMI_KDA_D, KIMI_H);
            LD_Q4(d->o_proj,             "self_attn.o_proj.weight",            KIMI_H, KIMI_KDA_D);
        }

        if (d->is_dense) {
            LD_Q4(d->mlp_gate, "mlp.gate_proj.weight", KIMI_DENSE_I, KIMI_H);
            LD_Q4(d->mlp_up,   "mlp.up_proj.weight",   KIMI_DENSE_I, KIMI_H);
            LD_Q4(d->mlp_down, "mlp.down_proj.weight", KIMI_H, KIMI_DENSE_I);
        } else {
            LD_Q4(d->mlp_gate, "block_sparse_moe.shared_experts.gate_proj.weight", KIMI_SH_I, KIMI_H);
            LD_Q4(d->mlp_up,   "block_sparse_moe.shared_experts.up_proj.weight",   KIMI_SH_I, KIMI_H);
            LD_Q4(d->mlp_down, "block_sparse_moe.shared_experts.down_proj.weight", KIMI_H, KIMI_SH_I);
            LD_F16(d->off_router_w_f16,    "block_sparse_moe.gate.weight",                  (size_t)KIMI_NUM_EXPERTS * KIMI_H);
            LD_F32(d->off_router_bias_f32, "block_sparse_moe.gate.e_score_correction_bias", KIMI_NUM_EXPERTS);
            LD_Q4(d->routed_down,          "block_sparse_moe.routed_expert_down_proj.weight", KIMI_LAT_H, KIMI_H);
            LD_F32(d->off_routed_norm_f32, "block_sparse_moe.routed_expert_norm.weight",      KIMI_LAT_H);
            LD_Q4(d->routed_up,            "block_sparse_moe.routed_expert_up_proj.weight",   KIMI_H, KIMI_LAT_H);

            /* Index all 896 native MXFP4 routed experts (0 B payload read!) */
            if (rc == 0) {
                KimiExpertLoc *locs = ctx->exp_locs + (size_t)(L - 1U) * KIMI_NUM_EXPERTS;
                for (uint32_t e = 0; e < KIMI_NUM_EXPERTS; e++) {
                    const StEntry *ew1p, *ew1s, *ew3p, *ew3s, *ew2p, *ew2s;
                    snprintf(tname, sizeof(tname), "language_model.model.layers.%u.block_sparse_moe.experts.%u.w1.weight_packed", L, e);
                    ew1p = st_find(&sh, tname);
                    snprintf(tname, sizeof(tname), "language_model.model.layers.%u.block_sparse_moe.experts.%u.w1.weight_scale", L, e);
                    ew1s = st_find(&sh, tname);
                    snprintf(tname, sizeof(tname), "language_model.model.layers.%u.block_sparse_moe.experts.%u.w3.weight_packed", L, e);
                    ew3p = st_find(&sh, tname);
                    snprintf(tname, sizeof(tname), "language_model.model.layers.%u.block_sparse_moe.experts.%u.w3.weight_scale", L, e);
                    ew3s = st_find(&sh, tname);
                    snprintf(tname, sizeof(tname), "language_model.model.layers.%u.block_sparse_moe.experts.%u.w2.weight_packed", L, e);
                    ew2p = st_find(&sh, tname);
                    snprintf(tname, sizeof(tname), "language_model.model.layers.%u.block_sparse_moe.experts.%u.w2.weight_scale", L, e);
                    ew2s = st_find(&sh, tname);
                    if (!ew1p || !ew1s || !ew3p || !ew3s || !ew2p || !ew2s) {
                        fprintf(stderr, "ERROR: missing MXFP4 expert L=%u E=%u\n", L, e);
                        rc = -20;
                        break;
                    }
                    locs[e].off_w1_packed = sh.data_base + ew1p->off0;
                    locs[e].off_w1_scale  = sh.data_base + ew1s->off0;
                    locs[e].off_w3_packed = sh.data_base + ew3p->off0;
                    locs[e].off_w3_scale  = sh.data_base + ew3s->off0;
                    locs[e].off_w2_packed = sh.data_base + ew2p->off0;
                    locs[e].off_w2_scale  = sh.data_base + ew2s->off0;
                }
            }
        }
        #undef LD_Q4
        #undef LD_F16
        #undef LD_F32

        if (rc == 0) {
            /* Full-extent IMP-3 MAC32 over EVERY byte of the packed layer slab */
            d->slab_mac32 = kimi_mac32_bytes(slab, (size_t)d->slab_bytes, L ^ KIMI_WP2_SUBMAGIC);
            pthread_mutex_lock(&ctx->write_mu);
            rc = pwrite_all(ctx->out_fd, slab, (size_t)d->slab_bytes, d->file_offset);
            ctx->done_layers++;
            uint32_t done = ctx->done_layers;
            pthread_mutex_unlock(&ctx->write_mu);
            if (rc == 0 && (done == 1U || done == ctx->num_layers || (done % 10U) == 0U)) {
                fprintf(stderr, "[kimi_k31_packer] packed %u/%u layers (L%u %s %.1f MiB) in %.1fs\n",
                        done, ctx->num_layers, L, d->is_kda ? "KDA" : "MLA",
                        (double)d->slab_bytes / (1024.0 * 1024.0), now_sec() - ctx->t_start);
            }
        }
        free(slab);
        st_free(&sh);
        close(fd);
        if (rc != 0) { ctx->had_err = 1; break; }
    }
    return NULL;
}

/* Pack Shard 94: embed_bf16 + Q8 lm_head + 2-bit Lloyd-Max Merlin Funnel + global norms */
static int pack_globals_shard94(const char *model_dir, int out_fd, KimiWp2Header *hdr) {
    char shard_path[1024];
    snprintf(shard_path, sizeof(shard_path), "%s/model-00094-of-000096.safetensors", model_dir);
    int fd = open(shard_path, O_RDONLY);
    if (fd < 0) { fprintf(stderr, "ERROR: cannot open %s\n", shard_path); return -1; }
    StShard sh;
    if (st_load_header(fd, &sh) != 0) { close(fd); return -2; }

    /* 1. Copy embed_tokens BF16 directly */
    const StEntry *e_emb = st_find(&sh, "language_model.model.embed_tokens.weight");
    const StEntry *e_lm  = st_find(&sh, "language_model.lm_head.weight");
    size_t mat_elems = (size_t)KIMI_VOCAB * (size_t)KIMI_H;
    if (!e_emb || !e_lm || (e_emb->off1 - e_emb->off0) != mat_elems * 2U || (e_lm->off1 - e_lm->off0) != mat_elems * 2U) {
        fprintf(stderr, "ERROR: embed/lm_head size mismatch in shard 94\n");
        st_free(&sh); close(fd); return -3;
    }

    const uint32_t row_chunk = 4096U;
    uint16_t *bf_buf = (uint16_t *)malloc((size_t)row_chunk * KIMI_H * 2U);
    int8_t   *q8_buf = (int8_t   *)malloc((size_t)row_chunk * KIMI_H);
    float    *sc_q8  = (float    *)malloc((size_t)KIMI_VOCAB * 4U);
    uint8_t  *q2_buf = (uint8_t  *)malloc((size_t)row_chunk * (KIMI_H / 4U));
    float    *sc_q2  = (float    *)malloc((size_t)KIMI_VOCAB * 4U);
    if (!bf_buf || !q8_buf || !sc_q8 || !q2_buf || !sc_q2) {
        free(bf_buf); free(q8_buf); free(sc_q8); free(q2_buf); free(sc_q2);
        st_free(&sh); close(fd); return -4;
    }

    /* Stream embed_bf16 */
    for (uint32_t r = 0; r < KIMI_VOCAB; r += row_chunk) {
        uint32_t take = (KIMI_VOCAB - r > row_chunk) ? row_chunk : (KIMI_VOCAB - r);
        size_t bytes = (size_t)take * KIMI_H * 2U;
        if (pread_all(fd, bf_buf, bytes, sh.data_base + e_emb->off0 + (uint64_t)r * KIMI_H * 2ULL) != 0 ||
            pwrite_all(out_fd, bf_buf, bytes, hdr->off_embed_bf16 + (uint64_t)r * KIMI_H * 2ULL) != 0) {
            free(bf_buf); free(q8_buf); free(sc_q8); free(q2_buf); free(sc_q2);
            st_free(&sh); close(fd); return -5;
        }
    }

    /* Stream lm_head -> Q8 + 2-bit Lloyd-Max Merlin Funnel Scout */
    const float th0 = -0.981599f, th1 = 0.0f, th2 = 0.981599f;
    for (uint32_t r = 0; r < KIMI_VOCAB; r += row_chunk) {
        uint32_t take = (KIMI_VOCAB - r > row_chunk) ? row_chunk : (KIMI_VOCAB - r);
        size_t bf_bytes = (size_t)take * KIMI_H * 2U;
        if (pread_all(fd, bf_buf, bf_bytes, sh.data_base + e_lm->off0 + (uint64_t)r * KIMI_H * 2ULL) != 0) {
            free(bf_buf); free(q8_buf); free(sc_q8); free(q2_buf); free(sc_q2);
            st_free(&sh); close(fd); return -6;
        }
        for (uint32_t dr = 0; dr < take; dr++) {
            const uint16_t *row_bf = bf_buf + (size_t)dr * KIMI_H;
            int8_t  *rq8 = q8_buf + (size_t)dr * KIMI_H;
            uint8_t *rq2 = q2_buf + (size_t)dr * (KIMI_H / 4U);
            float amax = 0.0f;
            double sum2 = 0.0;
            for (uint32_t j = 0; j < KIMI_H; j++) {
                float v = bf16_to_f32(row_bf[j]);
                float av = fabsf(v);
                if (av > amax) amax = av;
                sum2 += (double)v * (double)v;
            }
            float s8 = amax / 127.0f;
            float inv8 = (s8 > 1e-12f) ? (1.0f / s8) : 0.0f;
            sc_q8[r + dr] = s8;

            float sigma = (float)sqrt(sum2 / (double)KIMI_H);
            float inv_sig = (sigma > 1e-12f) ? (1.0f / sigma) : 0.0f;
            sc_q2[r + dr] = sigma;

            for (uint32_t j = 0; j < KIMI_H; j += 4U) {
                uint8_t pack2 = 0U;
                for (uint32_t sub = 0; sub < 4U; sub++) {
                    float v = bf16_to_f32(row_bf[j + sub]);
                    int qv = (int)lrintf(v * inv8);
                    if (qv < -127) qv = -127;
                    else if (qv > 127) qv = 127;
                    rq8[j + sub] = (int8_t)qv;

                    float z = v * inv_sig;
                    uint8_t c2 = (z < th1) ? ((z < th0) ? 0U : 1U) : ((z < th2) ? 2U : 3U);
                    pack2 |= (uint8_t)(c2 << (sub * 2U));
                }
                rq2[j >> 2] = pack2;
            }
        }
        if (pwrite_all(out_fd, q8_buf, (size_t)take * KIMI_H, hdr->off_lm_head_q8 + (uint64_t)r * KIMI_H) != 0 ||
            pwrite_all(out_fd, q2_buf, (size_t)take * (KIMI_H / 4U), hdr->off_funnel_q2 + (uint64_t)r * (KIMI_H / 4U)) != 0) {
            free(bf_buf); free(q8_buf); free(sc_q8); free(q2_buf); free(sc_q2);
            st_free(&sh); close(fd); return -7;
        }
    }

    float *fnorm = (float *)malloc(KIMI_H * 4U);
    float *ornorm = (float *)malloc(KIMI_H * 4U);
    float *orproj = (float *)malloc(KIMI_H * 4U);
    int rc = 0;
    if (!fnorm || !ornorm || !orproj) rc = -8;
    if (rc == 0) rc = read_tensor_as_f32(fd, &sh, "language_model.model.norm.weight", fnorm, KIMI_H);
    if (rc == 0) rc = read_tensor_as_f32(fd, &sh, "language_model.model.output_attn_res_norm.weight", ornorm, KIMI_H);
    if (rc == 0) rc = read_tensor_as_f32(fd, &sh, "language_model.model.output_attn_res_proj.weight", orproj, KIMI_H);
    if (rc == 0) rc = pwrite_all(out_fd, sc_q8, (size_t)KIMI_VOCAB * 4U, hdr->off_lm_head_sc);
    if (rc == 0) rc = pwrite_all(out_fd, sc_q2, (size_t)KIMI_VOCAB * 4U, hdr->off_funnel_sc);
    if (rc == 0) rc = pwrite_all(out_fd, fnorm,  KIMI_H * 4U, hdr->off_final_norm);
    if (rc == 0) rc = pwrite_all(out_fd, ornorm, KIMI_H * 4U, hdr->off_out_res_norm);
    if (rc == 0) rc = pwrite_all(out_fd, orproj, KIMI_H * 4U, hdr->off_out_res_proj);
    if (rc == 0) {
        uint32_t gm = kimi_mac32_bytes(fnorm, KIMI_H * 4U, 0x11U);
        gm = kimi_mac32_bytes(ornorm, KIMI_H * 4U, gm);
        gm = kimi_mac32_bytes(orproj, KIMI_H * 4U, gm);
        gm = kimi_mac32_bytes(sc_q2, (size_t)KIMI_VOCAB * 4U, gm);
        hdr->globals_mac32 = gm;
    }
    free(fnorm); free(ornorm); free(orproj);
    free(bf_buf); free(q8_buf); free(sc_q8); free(q2_buf); free(sc_q2);
    st_free(&sh);
    close(fd);
    return rc;
}

int main(int argc, char **argv) {
    const char *model_dir = NULL;
    const char *out_path  = NULL;
    uint32_t num_layers = KIMI_NLAYERS;
    int threads = 6;

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--model-dir") == 0 && i + 1 < argc) model_dir = argv[++i];
        else if (strcmp(argv[i], "--out") == 0 && i + 1 < argc) out_path = argv[++i];
        else if (strcmp(argv[i], "--layers") == 0 && i + 1 < argc) num_layers = (uint32_t)atoi(argv[++i]);
        else if (strcmp(argv[i], "--threads") == 0 && i + 1 < argc) threads = atoi(argv[++i]);
    }
    if (!model_dir || !out_path || num_layers == 0U || num_layers > KIMI_NLAYERS) {
        fprintf(stderr, "Usage: %s --model-dir <kimi_dir> --out <kimi.wp2> [--layers 93] [--threads 6]\n", argv[0]);
        return 1;
    }
    if (threads < 1) threads = 1;
    if (threads > 12) threads = 12;

    double t0 = now_sec();
    int out_fd = open(out_path, O_RDWR | O_CREAT | O_TRUNC, 0644);
    if (out_fd < 0) { perror("open out_path"); return 2; }

    KimiWp2Header hdr;
    memset(&hdr, 0, sizeof(hdr));
    hdr.hwm1_magic     = KIMI_HWM1_MAGIC;
    hdr.submagic       = KIMI_WP2_SUBMAGIC;
    hdr.daat_magic     = KIMI_DAAT_MAGIC;
    hdr.version        = 1U;
    hdr.vocab_size     = KIMI_VOCAB;
    hdr.hidden_size    = KIMI_H;
    hdr.num_layers     = num_layers;
    hdr.num_experts    = KIMI_NUM_EXPERTS;
    hdr.top_k          = KIMI_TOPK;
    hdr.attn_res_block = KIMI_ATTN_RES_BLK;

    KimiLayerDesc *descs = (KimiLayerDesc *)calloc(num_layers, sizeof(KimiLayerDesc));
    uint32_t moe_layers = (num_layers > 1U) ? (num_layers - 1U) : 0U;
    KimiExpertLoc *exp_locs = (KimiExpertLoc *)calloc((size_t)(moe_layers > 0 ? moe_layers : 1U) * KIMI_NUM_EXPERTS, sizeof(KimiExpertLoc));
    if (!descs || !exp_locs) { fprintf(stderr, "OOM\n"); close(out_fd); return 3; }

    /* Plan deterministic file layout */
    uint64_t off = sizeof(KimiWp2Header);
    hdr.off_embed_bf16 = off; off = KIMI_ALIGN64(off + (uint64_t)KIMI_VOCAB * KIMI_H * 2ULL);
    hdr.off_lm_head_q8 = off; off = KIMI_ALIGN64(off + (uint64_t)KIMI_VOCAB * KIMI_H);
    hdr.off_lm_head_sc = off; off = KIMI_ALIGN64(off + (uint64_t)KIMI_VOCAB * 4ULL);
    hdr.off_funnel_q2  = off; off = KIMI_ALIGN64(off + (uint64_t)KIMI_VOCAB * (KIMI_H / 4ULL));
    hdr.off_funnel_sc  = off; off = KIMI_ALIGN64(off + (uint64_t)KIMI_VOCAB * 4ULL);
    hdr.off_final_norm = off; off = KIMI_ALIGN64(off + (uint64_t)KIMI_H * 4ULL);
    hdr.off_out_res_norm = off; off = KIMI_ALIGN64(off + (uint64_t)KIMI_H * 4ULL);
    hdr.off_out_res_proj = off; off = KIMI_ALIGN64(off + (uint64_t)KIMI_H * 4ULL);
    hdr.off_layer_table  = off; off = KIMI_ALIGN64(off + (uint64_t)num_layers * sizeof(KimiLayerDesc));
    hdr.off_expert_index = off; off = KIMI_ALIGN64(off + (uint64_t)moe_layers * KIMI_NUM_EXPERTS * sizeof(KimiExpertLoc));

    for (uint32_t L = 0; L < num_layers; L++) {
        plan_layer_desc(L, &descs[L]);
        descs[L].file_offset = off;
        off = KIMI_ALIGN64(off + descs[L].slab_bytes);
        if (L == 0U) hdr.l0_slab_bytes = (uint32_t)descs[L].slab_bytes;
        else if (descs[L].slab_bytes > hdr.max_layer_slab_b) hdr.max_layer_slab_b = (uint32_t)descs[L].slab_bytes;
    }
    hdr.total_file_bytes = off;

    fprintf(stderr, "[kimi_k31_packer] planning %u layers -> %.2f GiB (L0=%.1f MiB, max_moe_L=%.1f MiB, %u experts zero-copy indexed)\n",
            num_layers, (double)hdr.total_file_bytes / (1024.0 * 1024.0 * 1024.0),
            (double)hdr.l0_slab_bytes / (1024.0 * 1024.0),
            (double)hdr.max_layer_slab_b / (1024.0 * 1024.0),
            moe_layers * KIMI_NUM_EXPERTS);

    if (pack_globals_shard94(model_dir, out_fd, &hdr) != 0) {
        fprintf(stderr, "ERROR: pack_globals_shard94 failed\n");
        free(descs); free(exp_locs); close(out_fd); return 4;
    }
    fprintf(stderr, "[kimi_k31_packer] packed Shard 94 (embed + Q8 lm_head + 2-bit Merlin Funnel) in %.1fs\n", now_sec() - t0);

    PackCtx ctx;
    memset(&ctx, 0, sizeof(ctx));
    ctx.model_dir  = model_dir;
    ctx.out_fd     = out_fd;
    ctx.num_layers = num_layers;
    ctx.descs      = descs;
    ctx.exp_locs   = exp_locs;
    ctx.t_start    = t0;
    pthread_mutex_init(&ctx.next_mu, NULL);
    pthread_mutex_init(&ctx.write_mu, NULL);

    pthread_t tids[12];
    int nth = (threads > (int)num_layers) ? (int)num_layers : threads;
    for (int t = 0; t < nth; t++) pthread_create(&tids[t], NULL, pack_layer_worker, &ctx);
    for (int t = 0; t < nth; t++) pthread_join(tids[t], NULL);
    pthread_mutex_destroy(&ctx.next_mu);
    pthread_mutex_destroy(&ctx.write_mu);

    if (ctx.had_err) {
        fprintf(stderr, "ERROR: packing aborted due to worker error\n");
        free(descs); free(exp_locs); close(out_fd); return 5;
    }

    /* Write authenticated layer table, expert index, and HWM1 header */
    hdr.layer_table_mac32 = kimi_mac32_bytes(descs, (size_t)num_layers * sizeof(KimiLayerDesc), 0x22U);
    hdr.expert_idx_mac32  = (moe_layers > 0U)
        ? kimi_mac32_bytes(exp_locs, (size_t)moe_layers * KIMI_NUM_EXPERTS * sizeof(KimiExpertLoc), 0x33U)
        : 0U;
    hdr.header_mac32 = kimi_mac32_bytes(&hdr, offsetof(KimiWp2Header, header_mac32), 0x44U);

    if (pwrite_all(out_fd, descs, (size_t)num_layers * sizeof(KimiLayerDesc), hdr.off_layer_table) != 0 ||
        (moe_layers > 0U && pwrite_all(out_fd, exp_locs, (size_t)moe_layers * KIMI_NUM_EXPERTS * sizeof(KimiExpertLoc), hdr.off_expert_index) != 0) ||
        pwrite_all(out_fd, &hdr, sizeof(KimiWp2Header), 0) != 0) {
        fprintf(stderr, "ERROR: failed writing tables/header\n");
        free(descs); free(exp_locs); close(out_fd); return 6;
    }

    fsync(out_fd);
    close(out_fd);
    double elapsed = now_sec() - t0;
    printf("{\"ok\":true,\"tool\":\"kimi_k31_packer\",\"layers\":%u,\"total_gib\":%.3f,\"experts_indexed\":%u,\"l0_mib\":%.2f,\"max_moe_layer_mib\":%.2f,\"elapsed_s\":%.2f,\"hwm1_header_mac32\":\"0x%08x\"}\n",
           num_layers, (double)hdr.total_file_bytes / (1024.0 * 1024.0 * 1024.0),
           moe_layers * KIMI_NUM_EXPERTS,
           (double)hdr.l0_slab_bytes / (1024.0 * 1024.0),
           (double)hdr.max_layer_slab_b / (1024.0 * 1024.0),
           elapsed, hdr.header_mac32);
    free(descs);
    free(exp_locs);
    return 0;
}
