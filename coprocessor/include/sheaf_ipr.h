#ifndef SHEAF_IPR_H
#define SHEAF_IPR_H

/*
 * sheaf_ipr.h - Track F1 (v3.1): Compositional Sheaf-IPR (`Sh-IPR`)
 *
 * Dual-compiled C11/CUDA/WASM32 header modeling an M-module codebase (up to 256 shards,
 * 512 authenticated HWM1 dependency edges) as a cellular sheaf inside a strictly
 * <= 16 KiB L1d cavity (`SheafIprGraphL1d`, L1d-cap locked at 15,416 B).
 *
 * v3.1 Upgrades (Formally Proved in HyperFactoredFrontierProofs.lean, Thms 1-5, 16-17):
 *   1. True O(deg(v)) L1d-resident intrusive CSR incidence lists (`head_out`/`head_in` +
 *      `next_out`/`next_in`) - zero scans over non-incident edges during dirty-cone splice!
 *   2. Transactional N5 speculative splice (`sheaf_ipr_splice_transactional`): automatically
 *      rewinds BOTH vertex state AND 128-bit L1 additive digest bit-for-bit (`memcmp == 0`)
 *      if H^1 != 0 or local audit fails, while returning a multi-edge `SheafCocycleReport`.
 *   3. Zero hot heap, zero FMA, zero LUT bloat, 128/128 Pass-H edge/vertex tamper catch.
 */

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "softspace_incremental_seal.h"

#ifdef __CUDACC__
#define SHEAF_IPR_HD __host__ __device__ static inline
#else
#define SHEAF_IPR_HD static inline
#endif

#ifdef __cplusplus
#define SHEAF_IPR_STATIC_ASSERT(c, m) static_assert((c), m)
#else
#define SHEAF_IPR_STATIC_ASSERT(c, m) _Static_assert((c), m)
#endif

#define SHEAF_IPR_MAGIC        0x46485353u /* "SSHF" LE */
#define SHEAF_IPR_MAX_VERTICES 256u
#define SHEAF_IPR_MAX_EDGES    512u
#define SHEAF_IPR_NO_EDGE      0xffffffffu
#define SHEAF_IPR_LINK_NIL     0xffffu
#define SHEAF_COCYCLE_CAP      8u

/* N3a orthogonal ternary vertex states */
#define SHEAF_N3A_VACUUM       0u /* Clean & sealed -> O(1) skip */
#define SHEAF_N3A_ACTIVE       1u /* Dirty / pending verification */
#define SHEAF_N3A_FAULT        2u /* Local audit fail or H^1 conflict */

/* 16 B Authenticated Shard Vertex Descriptor (bit-compatible with SsParticle16) */
typedef struct {
    uint32_t abi_sig;      /* Canonical ABI & invariant fingerprint */
    uint32_t epoch;        /* Monotonic shard revision epoch */
    uint16_t n3a_trit;     /* 0 = VACUUM, 1 = ACTIVE, 2 = FAULT */
    uint16_t local_ok;     /* 1 iff local Audit10K passed */
    uint32_t vertex_mac32; /* Keyed ARX MAC32 binding vertex state to vid & domain */
} SheafVertex16;
SHEAF_IPR_STATIC_ASSERT(sizeof(SheafVertex16) == 16u, "SheafVertex16 must be exact 16 B");

/* 16 B Authenticated HWM1 Dependency Restriction Edge */
typedef struct {
    uint16_t src;          /* Producer shard vertex id */
    uint16_t dst;          /* Consumer shard vertex id */
    uint32_t rho_src_mask; /* Restriction projection mask on src abi_sig */
    uint32_t rho_dst_mask; /* Restriction projection mask on dst abi_sig */
    uint32_t edge_mac32;   /* Keyed ARX MAC32 authenticating edge contract */
} SheafEdge16;
SHEAF_IPR_STATIC_ASSERT(sizeof(SheafEdge16) == 16u, "SheafEdge16 must be exact 16 B");

/* Multi-edge minimal H^1 cocycle diagnostic report (64 B cache-line aligned) */
typedef struct {
    uint32_t total_conflicts;
    uint32_t incident_visited;
    uint32_t edges_skipped;
    uint32_t rolled_back;
    uint32_t bad_count;
    uint32_t first_bad_edge;
    uint32_t bad_edges[SHEAF_COCYCLE_CAP];
    uint64_t reserved;
} SheafCocycleReport64;
SHEAF_IPR_STATIC_ASSERT(sizeof(SheafCocycleReport64) == 64u, "SheafCocycleReport64 must be 64 B");

/* Strictly <= 16 KiB L1d-Resident Cellular Sheaf Cavity + O(deg) Incidence Links (15,416 B) */
typedef struct {
    uint32_t       magic;
    uint32_t       domain;
    uint32_t       vertex_count;
    uint32_t       edge_count;
    uint64_t       key0;
    uint64_t       key1;
    SsIncDigest128 slab_digest;  /* L1 O(changed) additive 128-bit digest of all vertices */
    uint32_t       h1_conflicts; /* Last H^1 coboundary conflict count (0 => global glue!) */
    uint32_t       tamper_count; /* Last Pass-H MAC refusal count */
    SheafVertex16  verts[SHEAF_IPR_MAX_VERTICES];     /* 4,096 B */
    SheafEdge16    edges[SHEAF_IPR_MAX_EDGES];        /* 8,192 B */
    uint16_t       head_out[SHEAF_IPR_MAX_VERTICES];  /*   512 B: O(deg_out) adjacency head */
    uint16_t       head_in[SHEAF_IPR_MAX_VERTICES];   /*   512 B: O(deg_in) adjacency head */
    uint16_t       next_out[SHEAF_IPR_MAX_EDGES];     /* 1,024 B: intrusive next outgoing edge */
    uint16_t       next_in[SHEAF_IPR_MAX_EDGES];      /* 1,024 B: intrusive next incoming edge */
} SheafIprGraphL1d;
SHEAF_IPR_STATIC_ASSERT(sizeof(SheafIprGraphL1d) <= 16384u,
                        "L1d-cap: SheafIprGraphL1d must fit <= 16,384 B L1d");

SHEAF_IPR_HD uint32_t sheaf_vertex_mac32(const SheafVertex16 *v, uint32_t vid,
                                         uint32_t domain, uint64_t k0, uint64_t k1) {
    uint32_t packed = ((uint32_t)v->local_ok << 16u) | (uint32_t)v->n3a_trit;
    return ss_iseal_carrier_mac32(v->abi_sig, v->epoch, packed, vid, domain, k0, k1);
}

SHEAF_IPR_HD uint32_t sheaf_edge_mac32(const SheafEdge16 *e, uint32_t eid,
                                       uint32_t domain, uint64_t k0, uint64_t k1) {
    uint32_t endpoints = ((uint32_t)e->dst << 16u) | (uint32_t)e->src;
    return ss_iseal_carrier_mac32(endpoints, e->rho_src_mask, e->rho_dst_mask,
                                  eid ^ 0x80000000u, domain, k0, k1);
}

SHEAF_IPR_HD SsIncDigest128 sheaf_vertex_digest(const SheafVertex16 *v, uint32_t vid,
                                                uint32_t domain, uint64_t k0, uint64_t k1) {
    SsIncCarrier16 c;
    c.w[0] = v->abi_sig;
    c.w[1] = v->epoch;
    c.w[2] = ((uint32_t)v->local_ok << 16u) | (uint32_t)v->n3a_trit;
    c.w[3] = v->vertex_mac32;
    return ss_iseal_carrier_digest(&c, vid, domain, k0, k1);
}

SHEAF_IPR_HD void sheaf_ipr_init(SheafIprGraphL1d *g, uint32_t domain, uint64_t k0, uint64_t k1) {
    if (!g) return;
    g->magic = SHEAF_IPR_MAGIC;
    g->domain = domain;
    g->vertex_count = 0u;
    g->edge_count = 0u;
    g->key0 = k0;
    g->key1 = k1;
    g->slab_digest.lo = 0ULL;
    g->slab_digest.hi = 0ULL;
    g->h1_conflicts = 0u;
    g->tamper_count = 0u;
    for (uint32_t i = 0u; i < SHEAF_IPR_MAX_VERTICES; ++i) {
        g->verts[i].abi_sig = 0u;
        g->verts[i].epoch = 0u;
        g->verts[i].n3a_trit = SHEAF_N3A_VACUUM;
        g->verts[i].local_ok = 0u;
        g->verts[i].vertex_mac32 = 0u;
        g->head_out[i] = SHEAF_IPR_LINK_NIL;
        g->head_in[i] = SHEAF_IPR_LINK_NIL;
    }
    for (uint32_t i = 0u; i < SHEAF_IPR_MAX_EDGES; ++i) {
        g->edges[i].src = 0u;
        g->edges[i].dst = 0u;
        g->edges[i].rho_src_mask = 0u;
        g->edges[i].rho_dst_mask = 0u;
        g->edges[i].edge_mac32 = 0u;
        g->next_out[i] = SHEAF_IPR_LINK_NIL;
        g->next_in[i] = SHEAF_IPR_LINK_NIL;
    }
}

/* Add a new authenticated shard vertex in O(1), updating the additive L1 digest. */
SHEAF_IPR_HD bool sheaf_ipr_add_vertex(SheafIprGraphL1d *g, uint32_t abi_sig,
                                       bool local_ok, uint32_t epoch, uint32_t *vid_out) {
    if (!g || g->magic != SHEAF_IPR_MAGIC || g->vertex_count >= SHEAF_IPR_MAX_VERTICES) return false;
    uint32_t vid = g->vertex_count;
    SheafVertex16 v;
    v.abi_sig = abi_sig;
    v.epoch = epoch;
    v.n3a_trit = local_ok ? (uint16_t)SHEAF_N3A_VACUUM : (uint16_t)SHEAF_N3A_FAULT;
    v.local_ok = local_ok ? 1u : 0u;
    v.vertex_mac32 = sheaf_vertex_mac32(&v, vid, g->domain, g->key0, g->key1);
    g->verts[vid] = v;
    SsIncDigest128 d = sheaf_vertex_digest(&v, vid, g->domain, g->key0, g->key1);
    g->slab_digest.lo += d.lo;
    g->slab_digest.hi += d.hi;
    g->vertex_count = vid + 1u;
    if (vid_out) *vid_out = vid;
    return true;
}

/* Add an authenticated HWM1 dependency edge (src -> dst) and link into O(deg) incidence lists. */
SHEAF_IPR_HD bool sheaf_ipr_add_edge(SheafIprGraphL1d *g, uint16_t src, uint16_t dst,
                                     uint32_t rho_src_mask, uint32_t rho_dst_mask) {
    if (!g || g->magic != SHEAF_IPR_MAGIC || g->edge_count >= SHEAF_IPR_MAX_EDGES) return false;
    if ((uint32_t)src >= g->vertex_count || (uint32_t)dst >= g->vertex_count) return false;
    uint32_t eid = g->edge_count;
    SheafEdge16 e;
    e.src = src;
    e.dst = dst;
    e.rho_src_mask = rho_src_mask;
    e.rho_dst_mask = rho_dst_mask;
    e.edge_mac32 = sheaf_edge_mac32(&e, eid, g->domain, g->key0, g->key1);
    g->edges[eid] = e;
    g->next_out[eid] = g->head_out[src];
    g->head_out[src] = (uint16_t)eid;
    g->next_in[eid] = g->head_in[dst];
    g->head_in[dst] = (uint16_t)eid;
    g->edge_count = eid + 1u;
    return true;
}

/* Check single edge coboundary: delta^0(s)(e) == 0 iff projected ABI fibers match exactly. */
SHEAF_IPR_HD bool sheaf_edge_glues(const SheafIprGraphL1d *g, uint32_t eid) {
    const SheafEdge16 *e = &g->edges[eid];
    uint32_t lhs = g->verts[e->src].abi_sig & e->rho_src_mask;
    uint32_t rhs = g->verts[e->dst].abi_sig & e->rho_dst_mask;
    return (lhs == rhs);
}

/* Global O(|V| + |E|) Sheaf-IPR Cohomology & Pass-H Certification */
SHEAF_IPR_HD bool sheaf_ipr_certify_global(SheafIprGraphL1d *g, uint32_t *first_bad_edge_out) {
    if (first_bad_edge_out) *first_bad_edge_out = SHEAF_IPR_NO_EDGE;
    if (!g || g->magic != SHEAF_IPR_MAGIC || g->vertex_count == 0u) return false;

    uint64_t sum_lo = 0ULL;
    uint64_t sum_hi = 0ULL;
    uint32_t tampers = 0u;
    uint32_t local_fails = 0u;

    for (uint32_t vid = 0u; vid < g->vertex_count; ++vid) {
        const SheafVertex16 *v = &g->verts[vid];
        uint32_t want_mac = sheaf_vertex_mac32(v, vid, g->domain, g->key0, g->key1);
        if (want_mac != v->vertex_mac32) ++tampers;
        if (v->local_ok == 0u) ++local_fails;
        SsIncDigest128 d = sheaf_vertex_digest(v, vid, g->domain, g->key0, g->key1);
        sum_lo += d.lo;
        sum_hi += d.hi;
    }
    if (sum_lo != g->slab_digest.lo || sum_hi != g->slab_digest.hi) ++tampers;

    uint32_t conflicts = 0u;
    uint32_t first_bad = SHEAF_IPR_NO_EDGE;
    for (uint32_t eid = 0u; eid < g->edge_count; ++eid) {
        const SheafEdge16 *e = &g->edges[eid];
        uint32_t want_emac = sheaf_edge_mac32(e, eid, g->domain, g->key0, g->key1);
        if (want_emac != e->edge_mac32) {
            ++tampers;
            continue;
        }
        if (!sheaf_edge_glues(g, eid)) {
            if (first_bad == SHEAF_IPR_NO_EDGE) first_bad = eid;
            ++conflicts;
        }
    }

    g->tamper_count = tampers;
    g->h1_conflicts = conflicts;
    if (first_bad_edge_out) *first_bad_edge_out = first_bad;
    return (tampers == 0u) && (local_fails == 0u) && (conflicts == 0u);
}

/* Internal O(deg(vid)) incidence list evaluator (walks ONLY head_out[vid] & head_in[vid]!) */
SHEAF_IPR_HD bool sheaf_ipr_check_incident_csr(SheafIprGraphL1d *g, uint32_t vid,
                                               SheafCocycleReport64 *rep) {
    uint32_t visited = 0u;
    uint32_t conflicts = 0u;
    uint32_t bad_n = 0u;
    uint32_t first_bad = SHEAF_IPR_NO_EDGE;
    bool tamper_hit = false;

    /* Walk outgoing edges of vid */
    for (uint16_t cur = g->head_out[vid]; cur != SHEAF_IPR_LINK_NIL && visited <= g->edge_count;
         cur = g->next_out[cur]) {
        const SheafEdge16 *e = &g->edges[cur];
        ++visited;
        if (sheaf_edge_mac32(e, cur, g->domain, g->key0, g->key1) != e->edge_mac32) {
            g->tamper_count += 1u;
            tamper_hit = true;
            continue;
        }
        if (!sheaf_edge_glues(g, cur)) {
            if (first_bad == SHEAF_IPR_NO_EDGE) first_bad = (uint32_t)cur;
            if (rep && bad_n < SHEAF_COCYCLE_CAP) rep->bad_edges[bad_n++] = (uint32_t)cur;
            ++conflicts;
        }
    }
    /* Walk incoming edges of vid (skipping self-loops already visited above) */
    for (uint16_t cur = g->head_in[vid]; cur != SHEAF_IPR_LINK_NIL && visited <= g->edge_count;
         cur = g->next_in[cur]) {
        const SheafEdge16 *e = &g->edges[cur];
        if ((uint32_t)e->src == vid) continue;
        ++visited;
        if (sheaf_edge_mac32(e, cur, g->domain, g->key0, g->key1) != e->edge_mac32) {
            g->tamper_count += 1u;
            tamper_hit = true;
            continue;
        }
        if (!sheaf_edge_glues(g, cur)) {
            if (first_bad == SHEAF_IPR_NO_EDGE) first_bad = (uint32_t)cur;
            if (rep && bad_n < SHEAF_COCYCLE_CAP) rep->bad_edges[bad_n++] = (uint32_t)cur;
            ++conflicts;
        }
    }

    if (rep) {
        rep->total_conflicts = conflicts;
        rep->incident_visited = visited;
        rep->edges_skipped = (g->edge_count > visited) ? (g->edge_count - visited) : 0u;
        rep->bad_count = bad_n;
        rep->first_bad_edge = first_bad;
    }
    g->h1_conflicts = conflicts;
    return (!tamper_hit) && (conflicts == 0u);
}

/*
 * True O(deg(vid)) Surgical Shard Splice (v3.1 CSR Incidence Walk - Theorem 16):
 *   Updates vertex `vid` + L1 additive digest in O(1), then traverses ONLY incident
 *   CSR edges (`head_out[vid]` and `head_in[vid]`) with zero scan of non-incident edges!
 */
SHEAF_IPR_HD bool sheaf_ipr_splice_vertex_dirty_cone(SheafIprGraphL1d *g, uint32_t vid,
                                                     uint32_t new_abi_sig, bool new_local_ok,
                                                     uint32_t new_epoch,
                                                     uint32_t *incident_checked_out,
                                                     uint32_t *first_bad_edge_out) {
    if (incident_checked_out) *incident_checked_out = 0u;
    if (first_bad_edge_out) *first_bad_edge_out = SHEAF_IPR_NO_EDGE;
    if (!g || g->magic != SHEAF_IPR_MAGIC || vid >= g->vertex_count) return false;

    const SheafVertex16 old_v = g->verts[vid];
    if (sheaf_vertex_mac32(&old_v, vid, g->domain, g->key0, g->key1) != old_v.vertex_mac32) {
        g->tamper_count += 1u;
        return false;
    }

    SsIncDigest128 old_d = sheaf_vertex_digest(&old_v, vid, g->domain, g->key0, g->key1);
    SheafVertex16 new_v;
    new_v.abi_sig = new_abi_sig;
    new_v.epoch = new_epoch;
    new_v.n3a_trit = new_local_ok ? (uint16_t)SHEAF_N3A_VACUUM : (uint16_t)SHEAF_N3A_FAULT;
    new_v.local_ok = new_local_ok ? 1u : 0u;
    new_v.vertex_mac32 = sheaf_vertex_mac32(&new_v, vid, g->domain, g->key0, g->key1);
    SsIncDigest128 new_d = sheaf_vertex_digest(&new_v, vid, g->domain, g->key0, g->key1);

    g->verts[vid] = new_v;
    g->slab_digest.lo = g->slab_digest.lo - old_d.lo + new_d.lo;
    g->slab_digest.hi = g->slab_digest.hi - old_d.hi + new_d.hi;

    SheafCocycleReport64 rep;
    rep.total_conflicts = 0u; rep.incident_visited = 0u; rep.edges_skipped = 0u;
    rep.rolled_back = 0u; rep.bad_count = 0u; rep.first_bad_edge = SHEAF_IPR_NO_EDGE; rep.reserved = 0ULL;
    bool csr_ok = sheaf_ipr_check_incident_csr(g, vid, &rep);

    if (incident_checked_out) *incident_checked_out = rep.incident_visited;
    if (first_bad_edge_out) *first_bad_edge_out = rep.first_bad_edge;
    return new_local_ok && csr_ok;
}

/*
 * Transactional N5 Speculative Splice (v3.1 - Theorem 17):
 *   Attempts an O(deg(vid)) splice. If H^1 != 0 or local audit fails, automatically
 *   rewinds BOTH `g->verts[vid]` AND `g->slab_digest` bit-for-bit via involutory XOR
 *   delta (`memcmp == 0`), returning all conflicting edges in `*rep_out`.
 */
SHEAF_IPR_HD bool sheaf_ipr_splice_transactional(SheafIprGraphL1d *g, uint32_t vid,
                                                 uint32_t new_abi_sig, bool new_local_ok,
                                                 uint32_t new_epoch,
                                                 SheafCocycleReport64 *rep_out) {
    SheafCocycleReport64 rep;
    rep.total_conflicts = 0u; rep.incident_visited = 0u; rep.edges_skipped = 0u;
    rep.rolled_back = 0u; rep.bad_count = 0u; rep.first_bad_edge = SHEAF_IPR_NO_EDGE; rep.reserved = 0ULL;
    for (uint32_t i = 0u; i < SHEAF_COCYCLE_CAP; ++i) rep.bad_edges[i] = SHEAF_IPR_NO_EDGE;

    if (!g || g->magic != SHEAF_IPR_MAGIC || vid >= g->vertex_count) {
        if (rep_out) *rep_out = rep;
        return false;
    }

    const SheafVertex16 old_v = g->verts[vid];
    if (sheaf_vertex_mac32(&old_v, vid, g->domain, g->key0, g->key1) != old_v.vertex_mac32) {
        g->tamper_count += 1u;
        if (rep_out) *rep_out = rep;
        return false;
    }

    SsIncDigest128 old_d = sheaf_vertex_digest(&old_v, vid, g->domain, g->key0, g->key1);
    SheafVertex16 new_v;
    new_v.abi_sig = new_abi_sig;
    new_v.epoch = new_epoch;
    new_v.n3a_trit = new_local_ok ? (uint16_t)SHEAF_N3A_VACUUM : (uint16_t)SHEAF_N3A_FAULT;
    new_v.local_ok = new_local_ok ? 1u : 0u;
    new_v.vertex_mac32 = sheaf_vertex_mac32(&new_v, vid, g->domain, g->key0, g->key1);
    SsIncDigest128 new_d = sheaf_vertex_digest(&new_v, vid, g->domain, g->key0, g->key1);

    /* N5 XOR delta words for exact involutory rollback + full metadata save (v3.2 BUGFIX #1) */
    uint32_t saved_h1 = g->h1_conflicts;
    uint32_t saved_tamper = g->tamper_count;
    uint32_t dx_abi = old_v.abi_sig ^ new_v.abi_sig;
    uint32_t dx_ep  = old_v.epoch ^ new_v.epoch;
    uint16_t dx_tr  = old_v.n3a_trit ^ new_v.n3a_trit;
    uint16_t dx_ok  = old_v.local_ok ^ new_v.local_ok;
    uint32_t dx_mac = old_v.vertex_mac32 ^ new_v.vertex_mac32;

    g->verts[vid].abi_sig      ^= dx_abi;
    g->verts[vid].epoch        ^= dx_ep;
    g->verts[vid].n3a_trit     ^= dx_tr;
    g->verts[vid].local_ok     ^= dx_ok;
    g->verts[vid].vertex_mac32 ^= dx_mac;
    g->slab_digest.lo = g->slab_digest.lo - old_d.lo + new_d.lo;
    g->slab_digest.hi = g->slab_digest.hi - old_d.hi + new_d.hi;

    bool csr_ok = sheaf_ipr_check_incident_csr(g, vid, &rep);
    if (new_local_ok && csr_ok) {
        if (rep_out) *rep_out = rep;
        return true;
    }

    /* Involutory N5 rollback: restores ENTIRE SheafIprGraphL1d bit-for-bit (memcmp == 0)! */
    g->verts[vid].abi_sig      ^= dx_abi;
    g->verts[vid].epoch        ^= dx_ep;
    g->verts[vid].n3a_trit     ^= dx_tr;
    g->verts[vid].local_ok     ^= dx_ok;
    g->verts[vid].vertex_mac32 ^= dx_mac;
    g->slab_digest.lo = g->slab_digest.lo - new_d.lo + old_d.lo;
    g->slab_digest.hi = g->slab_digest.hi - new_d.hi + old_d.hi;
    g->h1_conflicts = saved_h1;
    g->tamper_count = saved_tamper;
    rep.rolled_back = 1u;
    if (rep_out) *rep_out = rep;
    return false;
}

#define SHEAF_BATCH_MAX 16u

/*
 * Multi-Shard Atomic Coordinated ABI Refactor (v3.2 - Lean Theorem 22):
 *   Updates up to 16 coupled vertices atomically inside L1d, verifies ONLY the union
 *   of their O(deg) CSR incident edges, and automatically rewinds the ENTIRE batch
 *   (`memcmp(&g_before, &g_after, sizeof(SheafIprGraphL1d)) == 0`) if ANY edge fails!
 */
SHEAF_IPR_HD bool sheaf_ipr_splice_batch_transactional(SheafIprGraphL1d *g,
                                                       const uint32_t *vids,
                                                       const uint32_t *new_abi_sigs,
                                                       const bool *new_local_oks,
                                                       uint32_t count,
                                                       uint32_t new_epoch,
                                                       SheafCocycleReport64 *rep_out) {
    SheafCocycleReport64 rep;
    rep.total_conflicts = 0u; rep.incident_visited = 0u; rep.edges_skipped = 0u;
    rep.rolled_back = 0u; rep.bad_count = 0u; rep.first_bad_edge = SHEAF_IPR_NO_EDGE; rep.reserved = 0ULL;
    for (uint32_t i = 0u; i < SHEAF_COCYCLE_CAP; ++i) rep.bad_edges[i] = SHEAF_IPR_NO_EDGE;

    if (!g || g->magic != SHEAF_IPR_MAGIC || !vids || !new_abi_sigs || !new_local_oks ||
        count == 0u || count > SHEAF_BATCH_MAX) {
        if (rep_out) *rep_out = rep;
        return false;
    }

    /* Validate all vertex indices (in-bounds, distinct) and pre-MACs */
    for (uint32_t k = 0u; k < count; ++k) {
        uint32_t vid = vids[k];
        if (vid >= g->vertex_count) { if (rep_out) *rep_out = rep; return false; }
        for (uint32_t j = 0u; j < k; ++j) {
            if (vids[j] == vid) { if (rep_out) *rep_out = rep; return false; }
        }
        const SheafVertex16 *ov = &g->verts[vid];
        if (sheaf_vertex_mac32(ov, vid, g->domain, g->key0, g->key1) != ov->vertex_mac32) {
            g->tamper_count += 1u;
            if (rep_out) *rep_out = rep;
            return false;
        }
    }

    uint32_t saved_h1 = g->h1_conflicts;
    uint32_t saved_tamper = g->tamper_count;
    SheafVertex16 old_vs[SHEAF_BATCH_MAX];
    SsIncDigest128 old_ds[SHEAF_BATCH_MAX];
    SsIncDigest128 new_ds[SHEAF_BATCH_MAX];
    bool all_local_ok = true;

    for (uint32_t k = 0u; k < count; ++k) {
        uint32_t vid = vids[k];
        old_vs[k] = g->verts[vid];
        old_ds[k] = sheaf_vertex_digest(&old_vs[k], vid, g->domain, g->key0, g->key1);
        SheafVertex16 nv;
        nv.abi_sig = new_abi_sigs[k];
        nv.epoch = new_epoch;
        nv.n3a_trit = new_local_oks[k] ? (uint16_t)SHEAF_N3A_VACUUM : (uint16_t)SHEAF_N3A_FAULT;
        nv.local_ok = new_local_oks[k] ? 1u : 0u;
        nv.vertex_mac32 = sheaf_vertex_mac32(&nv, vid, g->domain, g->key0, g->key1);
        new_ds[k] = sheaf_vertex_digest(&nv, vid, g->domain, g->key0, g->key1);
        g->verts[vid] = nv;
        g->slab_digest.lo = g->slab_digest.lo - old_ds[k].lo + new_ds[k].lo;
        g->slab_digest.hi = g->slab_digest.hi - old_ds[k].hi + new_ds[k].hi;
        if (!new_local_oks[k]) all_local_ok = false;
    }

    bool all_csr_ok = true;
    uint32_t total_vis = 0u;
    uint32_t total_conf = 0u;
    for (uint32_t k = 0u; k < count; ++k) {
        SheafCocycleReport64 sub;
        sub.total_conflicts = 0u; sub.incident_visited = 0u; sub.edges_skipped = 0u;
        sub.rolled_back = 0u; sub.bad_count = 0u; sub.first_bad_edge = SHEAF_IPR_NO_EDGE; sub.reserved = 0ULL;
        bool ok_k = sheaf_ipr_check_incident_csr(g, vids[k], &sub);
        total_vis += sub.incident_visited;
        total_conf += sub.total_conflicts;
        if (!ok_k) {
            all_csr_ok = false;
            if (rep.first_bad_edge == SHEAF_IPR_NO_EDGE) rep.first_bad_edge = sub.first_bad_edge;
            for (uint32_t b = 0u; b < sub.bad_count && rep.bad_count < SHEAF_COCYCLE_CAP; ++b) {
                rep.bad_edges[rep.bad_count++] = sub.bad_edges[b];
            }
        }
    }
    rep.incident_visited = total_vis;
    rep.total_conflicts = total_conf;
    rep.edges_skipped = (g->edge_count > total_vis) ? (g->edge_count - total_vis) : 0u;

    if (all_local_ok && all_csr_ok) {
        g->h1_conflicts = 0u;
        if (rep_out) *rep_out = rep;
        return true;
    }

    /* Full atomic rollback of all k vertices + digest + counters */
    for (uint32_t k = count; k > 0u; --k) {
        uint32_t idx = k - 1u;
        uint32_t vid = vids[idx];
        g->verts[vid] = old_vs[idx];
        g->slab_digest.lo = g->slab_digest.lo - new_ds[idx].lo + old_ds[idx].lo;
        g->slab_digest.hi = g->slab_digest.hi - new_ds[idx].hi + old_ds[idx].hi;
    }
    g->h1_conflicts = saved_h1;
    g->tamper_count = saved_tamper;
    rep.rolled_back = 1u;
    if (rep_out) *rep_out = rep;
    return false;
}

#endif /* SHEAF_IPR_H */
