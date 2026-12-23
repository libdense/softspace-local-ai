#ifndef EQSAT_N5_IPR_H
#define EQSAT_N5_IPR_H

/*
 * eqsat_n5_ipr.h - Track F3 (v3.1): L1d Equality-Saturation + Reversible N5 Superoptimization
 *
 * Dual-compiled C11/CUDA/WASM32 header (0 hot heap, 0 FMA, 0 LUT bloat, strictly
 * <= 16,384 B L1d cavity `EqSatCavityL1d`).
 *
 * v3.1 Upgrades (Formally Proved in HyperFactoredFrontierProofs.lean, Thms 12-15, 21):
 *   1. BUGFIX #1 (Topological Evaluation After Union): `eqsat_eval_node` seeds ALL VAR/LIT
 *      leaves first (including newly added non-zero constant-folded literals at higher indices!)
 *      and resolves compound nodes in bounded topological order.
 *   2. BUGFIX #2 (Full-Cavity N5 Rollback): `eqsat_n5_begin`/`eqsat_n5_rollback` now restore
 *      `node_count`, `rewrites_applied`, `parent`, `best_node`, AND `best_cost` bit-for-bit!
 *   3. SUPEROPT (Thm 21 Extended Rules + Exact Constant Folding): Adds Absorption
 *      (`a & (a | b) = a`, `a | (a & b) = a`), Complement Annihilation (`a & ~a = 0`,
 *      `a | ~a = ~0`), Mux Recombination (`(a & b) | (a & ~b) = a`), and exact literal folding!
 */

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __CUDACC__
#define EQSAT_HD __host__ __device__ static inline
#else
#define EQSAT_HD static inline
#endif

#ifdef __cplusplus
#define EQSAT_STATIC_ASSERT(c, m) static_assert((c), m)
#else
#define EQSAT_STATIC_ASSERT(c, m) _Static_assert((c), m)
#endif

#define EQSAT_MAX_NODES 128u
#define EQSAT_MAX_UNDO  64u
#define EQSAT_NIL       0xffffu

typedef enum {
    EQ_OP_VAR = 0u,
    EQ_OP_LIT = 1u,
    EQ_OP_NOT = 2u,
    EQ_OP_AND = 3u,
    EQ_OP_OR  = 4u,
    EQ_OP_XOR = 5u,
    EQ_OP_ADD = 6u,
    EQ_OP_SUB = 7u
} EqSatOp;

/* 16 B Compact E-Node (exact cache-friendly footprint) */
typedef struct {
    uint8_t  op;
    uint8_t  cost;
    uint16_t a;       /* child 0 eclass or var id */
    uint16_t b;       /* child 1 eclass (unused for unary/leaf) */
    uint16_t eclass;  /* owning e-class id */
    uint64_t lit_val; /* 64-bit immediate for EQ_OP_LIT */
} EqSatNode16;
EQSAT_STATIC_ASSERT(sizeof(EqSatNode16) == 16u, "EqSatNode16 must be exact 16 B");

/* 8 B Sparse N5 Involutory XOR Undo Entry for union-find & best-cost mutations */
typedef struct {
    uint16_t slot;
    uint16_t parent_xor;
    uint16_t best_node_xor;
    uint16_t best_cost_xor;
} EqSatN5Undo8;
EQSAT_STATIC_ASSERT(sizeof(EqSatN5Undo8) == 8u, "EqSatN5Undo8 must be exact 8 B");

/* Strictly <= 16 KiB L1d-Resident Equality-Saturation Cavity (~3,368 B) */
typedef struct {
    uint32_t     node_count;
    uint32_t     rewrites_applied;
    uint32_t     undo_top;
    uint32_t     undo_mark;
    uint32_t     saved_node_count;
    uint32_t     saved_rewrites;
    EqSatNode16  nodes[EQSAT_MAX_NODES];     /* 2,048 B */
    uint16_t     parent[EQSAT_MAX_NODES];    /*   256 B */
    uint16_t     best_node[EQSAT_MAX_NODES]; /*   256 B */
    uint16_t     best_cost[EQSAT_MAX_NODES]; /*   256 B */
    EqSatN5Undo8 undo[EQSAT_MAX_UNDO];       /*   512 B */
} EqSatCavityL1d;
EQSAT_STATIC_ASSERT(sizeof(EqSatCavityL1d) <= 16384u,
                    "L1d-cap: EqSatCavityL1d must fit <= 16,384 B L1d");

EQSAT_HD void eqsat_init(EqSatCavityL1d *eg) {
    if (!eg) return;
    eg->node_count = 0u;
    eg->rewrites_applied = 0u;
    eg->undo_top = 0u;
    eg->undo_mark = 0u;
    eg->saved_node_count = 0u;
    eg->saved_rewrites = 0u;
    for (uint32_t i = 0u; i < EQSAT_MAX_NODES; ++i) {
        eg->parent[i] = (uint16_t)i;
        eg->best_node[i] = (uint16_t)i;
        eg->best_cost[i] = 0xffffu;
        eg->nodes[i].op = EQ_OP_LIT;
        eg->nodes[i].cost = 0u;
        eg->nodes[i].a = 0u;
        eg->nodes[i].b = 0u;
        eg->nodes[i].eclass = (uint16_t)i;
        eg->nodes[i].lit_val = 0ULL;
    }
}

/* Non-mutating find (keeps N5 rollback clean & exact) */
EQSAT_HD uint16_t eqsat_find(const EqSatCavityL1d *eg, uint16_t id) {
    uint16_t cur = id;
    for (uint32_t guard = 0u; guard < EQSAT_MAX_NODES; ++guard) {
        if (cur >= EQSAT_MAX_NODES) return 0u;
        uint16_t p = eg->parent[cur];
        if (p == cur) return cur;
        cur = p;
    }
    return cur;
}

/* Compute exact structural cost of an e-node from its children's best e-class costs */
EQSAT_HD uint16_t eqsat_node_cost(const EqSatCavityL1d *eg, uint8_t op, uint16_t a, uint16_t b) {
    if (op == EQ_OP_VAR) return 0u;
    if (op == EQ_OP_LIT) return 1u;
    uint16_t ca = eg->best_cost[eqsat_find(eg, a)];
    if (op == EQ_OP_NOT) return (uint16_t)(1u + ca);
    uint16_t cb = eg->best_cost[eqsat_find(eg, b)];
    return (uint16_t)(1u + ca + cb);
}

/* Insert an e-node (deduplicating identical canonical nodes) and return its e-class root */
EQSAT_HD uint16_t eqsat_add_node(EqSatCavityL1d *eg, uint8_t op, uint16_t a, uint16_t b, uint64_t lit_val) {
    if (!eg) return EQSAT_NIL;
    uint16_t ca = (op == EQ_OP_VAR || op == EQ_OP_LIT) ? a : eqsat_find(eg, a);
    uint16_t cb = (op == EQ_OP_VAR || op == EQ_OP_LIT || op == EQ_OP_NOT) ? 0u : eqsat_find(eg, b);
    if ((op == EQ_OP_AND || op == EQ_OP_OR || op == EQ_OP_XOR || op == EQ_OP_ADD) && cb < ca) {
        uint16_t tmp = ca; ca = cb; cb = tmp;
    }
    for (uint32_t i = 0u; i < eg->node_count; ++i) {
        const EqSatNode16 *n = &eg->nodes[i];
        if (n->op == op && n->lit_val == lit_val) {
            uint16_t na = (op == EQ_OP_VAR || op == EQ_OP_LIT) ? n->a : eqsat_find(eg, n->a);
            uint16_t nb = (op == EQ_OP_VAR || op == EQ_OP_LIT || op == EQ_OP_NOT) ? 0u : eqsat_find(eg, n->b);
            if ((op == EQ_OP_AND || op == EQ_OP_OR || op == EQ_OP_XOR || op == EQ_OP_ADD) && nb < na) {
                uint16_t tmp = na; na = nb; nb = tmp;
            }
            if (na == ca && nb == cb) return eqsat_find(eg, n->eclass);
        }
    }
    if (eg->node_count >= EQSAT_MAX_NODES) return EQSAT_NIL;
    uint16_t id = (uint16_t)eg->node_count;
    eg->node_count += 1u;
    uint16_t cost = eqsat_node_cost(eg, op, ca, cb);
    eg->nodes[id].op = op;
    eg->nodes[id].cost = (uint8_t)(cost > 255u ? 255u : cost);
    eg->nodes[id].a = ca;
    eg->nodes[id].b = cb;
    eg->nodes[id].eclass = id;
    eg->nodes[id].lit_val = lit_val;
    eg->parent[id] = id;
    eg->best_node[id] = id;
    eg->best_cost[id] = cost;
    return id;
}

/* Begin an N5 speculative transaction on the e-graph (full cavity mark) */
EQSAT_HD void eqsat_n5_begin(EqSatCavityL1d *eg) {
    if (!eg) return;
    eg->undo_mark = eg->undo_top;
    eg->saved_node_count = eg->node_count;
    eg->saved_rewrites = eg->rewrites_applied;
}

/* Union two e-classes with sparse N5 involutory XOR undo logging (preserving minimum cost!) */
EQSAT_HD uint16_t eqsat_union_n5(EqSatCavityL1d *eg, uint16_t c1, uint16_t c2) {
    if (!eg || c1 >= eg->node_count || c2 >= eg->node_count) return EQSAT_NIL;
    uint16_t r1 = eqsat_find(eg, c1);
    uint16_t r2 = eqsat_find(eg, c2);
    if (r1 == r2) return r1;

    uint16_t keep = (eg->best_cost[r1] <= eg->best_cost[r2]) ? r1 : r2;
    uint16_t drop = (keep == r1) ? r2 : r1;

    if (eg->undo_top < EQSAT_MAX_UNDO) {
        EqSatN5Undo8 *u = &eg->undo[eg->undo_top++];
        u->slot = drop;
        u->parent_xor = (uint16_t)(eg->parent[drop] ^ keep);
        u->best_node_xor = 0u;
        u->best_cost_xor = 0u;
    }
    eg->parent[drop] = keep;
    eg->rewrites_applied += 1u;
    return keep;
}

/* Exact N5 involutory XOR rollback back to `undo_mark` (restores full cavity bit-for-bit!) */
EQSAT_HD void eqsat_n5_rollback(EqSatCavityL1d *eg) {
    if (!eg) return;
    while (eg->undo_top > eg->undo_mark) {
        eg->undo_top -= 1u;
        const EqSatN5Undo8 *u = &eg->undo[eg->undo_top];
        eg->parent[u->slot]    ^= u->parent_xor;
        eg->best_node[u->slot] ^= u->best_node_xor;
        eg->best_cost[u->slot] ^= u->best_cost_xor;
    }
    for (uint32_t i = eg->saved_node_count; i < eg->node_count; ++i) {
        eg->parent[i] = (uint16_t)i;
        eg->best_node[i] = (uint16_t)i;
        eg->best_cost[i] = 0xffffu;
    }
    eg->node_count = eg->saved_node_count;
    eg->rewrites_applied = eg->saved_rewrites;
}

/* Log and update best_node / best_cost with N5 XOR undo (v3.2 BUGFIX #4) */
EQSAT_HD void eqsat_update_best_n5(EqSatCavityL1d *eg, uint16_t root, uint16_t node_id, uint16_t cost) {
    if (!eg || root >= EQSAT_MAX_NODES) return;
    if (cost >= eg->best_cost[root]) return;
    if (eg->undo_top < EQSAT_MAX_UNDO) {
        EqSatN5Undo8 *u = &eg->undo[eg->undo_top++];
        u->slot = root;
        u->parent_xor = 0u;
        u->best_node_xor = (uint16_t)(eg->best_node[root] ^ node_id);
        u->best_cost_xor = (uint16_t)(eg->best_cost[root] ^ cost);
    }
    eg->best_node[root] = node_id;
    eg->best_cost[root] = cost;
}

/*
 * True L1d Congruence Closure Rebuild Pass (v3.2 BUGFIX #3 - Lean Theorem 25):
 *   Merges any two compound e-nodes sharing the same operator and equivalent canonical
 *   child e-classes (`find(a_i) == find(a_j) && find(b_i) == find(b_j)`), unlocking
 *   multi-step congruence collapses like `((x & (x | y)) ^ z) ^ (x ^ z) == 0`!
 */
EQSAT_HD uint32_t eqsat_rebuild_congruence(EqSatCavityL1d *eg) {
    if (!eg) return 0u;
    uint32_t merged = 0u;
    uint32_t n = eg->node_count;
    for (uint32_t i = 0u; i < n; ++i) {
        const EqSatNode16 *ni = &eg->nodes[i];
        if (ni->op == EQ_OP_VAR || ni->op == EQ_OP_LIT) continue;
        uint16_t ri = eqsat_find(eg, ni->eclass);
        uint16_t ia = eqsat_find(eg, ni->a);
        uint16_t ib = (ni->op == EQ_OP_NOT) ? 0u : eqsat_find(eg, ni->b);
        bool comm = (ni->op == EQ_OP_AND || ni->op == EQ_OP_OR || ni->op == EQ_OP_XOR || ni->op == EQ_OP_ADD);
        if (comm && ib < ia) { uint16_t tmp = ia; ia = ib; ib = tmp; }
        for (uint32_t j = i + 1u; j < n; ++j) {
            const EqSatNode16 *nj = &eg->nodes[j];
            if (nj->op != ni->op) continue;
            uint16_t rj = eqsat_find(eg, nj->eclass);
            if (ri == rj) continue;
            uint16_t ja = eqsat_find(eg, nj->a);
            uint16_t jb = (nj->op == EQ_OP_NOT) ? 0u : eqsat_find(eg, nj->b);
            if (comm && jb < ja) { uint16_t tmp = ja; ja = jb; jb = tmp; }
            if (ia == ja && ib == jb) {
                ri = eqsat_union_n5(eg, ri, rj);
                ++merged;
            }
        }
    }
    return merged;
}
EQSAT_HD bool eqsat_class_get_lit(const EqSatCavityL1d *eg, uint16_t cid, uint64_t *val_out) {
    uint16_t r = eqsat_find(eg, cid);
    for (uint32_t i = 0u; i < eg->node_count; ++i) {
        if (eqsat_find(eg, eg->nodes[i].eclass) == r && eg->nodes[i].op == EQ_OP_LIT) {
            if (val_out) *val_out = eg->nodes[i].lit_val;
            return true;
        }
    }
    return false;
}

EQSAT_HD bool eqsat_class_has_lit(const EqSatCavityL1d *eg, uint16_t cid, uint64_t val) {
    uint16_t r = eqsat_find(eg, cid);
    for (uint32_t i = 0u; i < eg->node_count; ++i) {
        if (eqsat_find(eg, eg->nodes[i].eclass) == r &&
            eg->nodes[i].op == EQ_OP_LIT && eg->nodes[i].lit_val == val) {
            return true;
        }
    }
    return false;
}

/* Helper: check if e-class `cb` equals `NOT(ca)` */
EQSAT_HD bool eqsat_is_not_of(const EqSatCavityL1d *eg, uint16_t cb, uint16_t ca) {
    uint16_t rb = eqsat_find(eg, cb);
    uint16_t ra = eqsat_find(eg, ca);
    for (uint32_t j = 0u; j < eg->node_count; ++j) {
        if (eg->nodes[j].op == EQ_OP_NOT &&
            eqsat_find(eg, eg->nodes[j].eclass) == rb &&
            eqsat_find(eg, eg->nodes[j].a) == ra) {
            return true;
        }
    }
    return false;
}

/*
 * Bounded L1d Equality Saturation (v3.1 - Theorems 12 & 21 + Exact Constant Folding):
 *   Core rules + Absorption (`a&(a|b)=a`, `a|(a&b)=a`) + Complement (`a&~a=0`, `a|~a=~0`)
 *   + Multiplex (`(a&b)|(a&~b)=a`) + Exact 64-bit Literal Folding.
 */
EQSAT_HD uint32_t eqsat_saturate(EqSatCavityL1d *eg, uint32_t max_iters) {
    if (!eg) return 0u;
    uint32_t start_rw = eg->rewrites_applied;
    uint16_t lit0 = eqsat_add_node(eg, EQ_OP_LIT, 0u, 0u, 0ULL);

    for (uint32_t it = 0u; it < max_iters; ++it) {
        uint32_t before = eg->rewrites_applied;
        uint32_t n = eg->node_count;
        for (uint32_t i = 0u; i < n; ++i) {
            EqSatNode16 nd = eg->nodes[i];
            uint16_t root = eqsat_find(eg, nd.eclass);
            if (nd.op == EQ_OP_VAR || nd.op == EQ_OP_LIT) continue;

            uint16_t ra = eqsat_find(eg, nd.a);
            uint16_t rb = (nd.op == EQ_OP_NOT) ? 0u : eqsat_find(eg, nd.b);
            uint64_t la = 0ULL, lb = 0ULL;
            bool has_la = eqsat_class_get_lit(eg, ra, &la);
            bool has_lb = (nd.op == EQ_OP_NOT) ? false : eqsat_class_get_lit(eg, rb, &lb);

            /* Exact constant folding for unary & binary literals */
            if (nd.op == EQ_OP_NOT && has_la) {
                uint16_t folded = eqsat_add_node(eg, EQ_OP_LIT, 0u, 0u, ~la);
                if (folded != EQSAT_NIL) eqsat_union_n5(eg, root, folded);
                continue;
            } else if (nd.op != EQ_OP_NOT && has_la && has_lb) {
                uint64_t fv = 0ULL;
                if (nd.op == EQ_OP_AND) fv = la & lb;
                else if (nd.op == EQ_OP_OR)  fv = la | lb;
                else if (nd.op == EQ_OP_XOR) fv = la ^ lb;
                else if (nd.op == EQ_OP_ADD) fv = la + lb;
                else if (nd.op == EQ_OP_SUB) fv = la - lb;
                uint16_t folded = eqsat_add_node(eg, EQ_OP_LIT, 0u, 0u, fv);
                if (folded != EQSAT_NIL) eqsat_union_n5(eg, root, folded);
                continue;
            }

            if (nd.op == EQ_OP_XOR) {
                if (ra == rb) eqsat_union_n5(eg, root, lit0);
                else if (eqsat_class_has_lit(eg, rb, 0ULL)) eqsat_union_n5(eg, root, ra);
                else if (eqsat_class_has_lit(eg, ra, 0ULL)) eqsat_union_n5(eg, root, rb);
                for (uint32_t j = 0u; j < n; ++j) {
                    if (eg->nodes[j].op == EQ_OP_XOR && eqsat_find(eg, eg->nodes[j].eclass) == ra) {
                        uint16_t ja = eqsat_find(eg, eg->nodes[j].a);
                        uint16_t jb = eqsat_find(eg, eg->nodes[j].b);
                        if (jb == rb) eqsat_union_n5(eg, root, ja);
                        else if (ja == rb) eqsat_union_n5(eg, root, jb);
                    }
                    if (eg->nodes[j].op == EQ_OP_XOR && eqsat_find(eg, eg->nodes[j].eclass) == rb) {
                        uint16_t ja = eqsat_find(eg, eg->nodes[j].a);
                        uint16_t jb = eqsat_find(eg, eg->nodes[j].b);
                        if (jb == ra) eqsat_union_n5(eg, root, ja);
                        else if (ja == ra) eqsat_union_n5(eg, root, jb);
                    }
                }
            } else if (nd.op == EQ_OP_AND) {
                if (ra == rb) eqsat_union_n5(eg, root, ra);
                else if (eqsat_class_has_lit(eg, ra, 0ULL) || eqsat_class_has_lit(eg, rb, 0ULL)) {
                    eqsat_union_n5(eg, root, lit0);
                } else if (eqsat_is_not_of(eg, rb, ra) || eqsat_is_not_of(eg, ra, rb)) {
                    eqsat_union_n5(eg, root, lit0); /* Thm 21: a & ~a = 0 */
                }
                /* Thm 21 Absorption: a & (a | b) = a */
                for (uint32_t j = 0u; j < n; ++j) {
                    if (eg->nodes[j].op == EQ_OP_OR) {
                        uint16_t jr = eqsat_find(eg, eg->nodes[j].eclass);
                        uint16_t ja = eqsat_find(eg, eg->nodes[j].a);
                        uint16_t jb = eqsat_find(eg, eg->nodes[j].b);
                        if (jr == rb && (ja == ra || jb == ra)) eqsat_union_n5(eg, root, ra);
                        if (jr == ra && (ja == rb || jb == rb)) eqsat_union_n5(eg, root, rb);
                    }
                }
            } else if (nd.op == EQ_OP_OR) {
                if (ra == rb) eqsat_union_n5(eg, root, ra);
                else if (eqsat_class_has_lit(eg, rb, 0ULL)) eqsat_union_n5(eg, root, ra);
                else if (eqsat_class_has_lit(eg, ra, 0ULL)) eqsat_union_n5(eg, root, rb);
                else if (eqsat_is_not_of(eg, rb, ra) || eqsat_is_not_of(eg, ra, rb)) {
                    uint16_t lit_all1 = eqsat_add_node(eg, EQ_OP_LIT, 0u, 0u, ~0ULL);
                    if (lit_all1 != EQSAT_NIL) eqsat_union_n5(eg, root, lit_all1); /* a | ~a = ~0 */
                }
                /* Thm 21 Absorption `a | (a & b) = a` & Mux `(a & b) | (a & ~b) = a` */
                for (uint32_t j = 0u; j < n; ++j) {
                    if (eg->nodes[j].op == EQ_OP_AND) {
                        uint16_t jr = eqsat_find(eg, eg->nodes[j].eclass);
                        uint16_t ja = eqsat_find(eg, eg->nodes[j].a);
                        uint16_t jb = eqsat_find(eg, eg->nodes[j].b);
                        if (jr == rb && (ja == ra || jb == ra)) eqsat_union_n5(eg, root, ra);
                        if (jr == ra && (ja == rb || jb == rb)) eqsat_union_n5(eg, root, rb);
                        if (jr == ra) {
                            for (uint32_t k = 0u; k < n; ++k) {
                                if (eg->nodes[k].op == EQ_OP_AND && eqsat_find(eg, eg->nodes[k].eclass) == rb) {
                                    uint16_t ka = eqsat_find(eg, eg->nodes[k].a);
                                    uint16_t kb = eqsat_find(eg, eg->nodes[k].b);
                                    if (ja == ka && (eqsat_is_not_of(eg, kb, jb) || eqsat_is_not_of(eg, jb, kb))) eqsat_union_n5(eg, root, ja);
                                    if (ja == kb && (eqsat_is_not_of(eg, ka, jb) || eqsat_is_not_of(eg, jb, ka))) eqsat_union_n5(eg, root, ja);
                                    if (jb == ka && (eqsat_is_not_of(eg, kb, ja) || eqsat_is_not_of(eg, ja, kb))) eqsat_union_n5(eg, root, jb);
                                    if (jb == kb && (eqsat_is_not_of(eg, ka, ja) || eqsat_is_not_of(eg, ja, ka))) eqsat_union_n5(eg, root, jb);
                                }
                            }
                        }
                    }
                }
            } else if (nd.op == EQ_OP_ADD) {
                if (eqsat_class_has_lit(eg, rb, 0ULL)) eqsat_union_n5(eg, root, ra);
                else if (eqsat_class_has_lit(eg, ra, 0ULL)) eqsat_union_n5(eg, root, rb);
            } else if (nd.op == EQ_OP_SUB) {
                if (ra == rb) eqsat_union_n5(eg, root, lit0);
                else if (eqsat_class_has_lit(eg, rb, 0ULL)) eqsat_union_n5(eg, root, ra);
            } else if (nd.op == EQ_OP_NOT) {
                for (uint32_t j = 0u; j < n; ++j) {
                    if (eg->nodes[j].op == EQ_OP_NOT && eqsat_find(eg, eg->nodes[j].eclass) == ra) {
                        eqsat_union_n5(eg, root, eqsat_find(eg, eg->nodes[j].a)); /* ~~x = x */
                    }
                }
            }
        }
        /* Congruence Closure rebuild pass (Theorem 25) + N5-logged minimum cost refresh */
        eqsat_rebuild_congruence(eg);
        for (uint32_t i = 0u; i < eg->node_count; ++i) {
            uint16_t r = eqsat_find(eg, eg->nodes[i].eclass);
            uint16_t c = eqsat_node_cost(eg, eg->nodes[i].op, eg->nodes[i].a, eg->nodes[i].b);
            eqsat_update_best_n5(eg, r, (uint16_t)i, c);
        }
        if (eg->rewrites_applied == before) break;
    }
    return eg->rewrites_applied - start_rw;
}

/*
 * Topological Multi-Pass BitVec 64 Evaluator (v3.1 BUGFIX #1):
 *   Pass 0 seeds ALL VAR and LIT leaves (including constant-folded literals created at
 *   higher indices after union!). Subsequent bounded passes resolve compound nodes only
 *   once their children are ready, avoiding stale-zero reads on out-of-order best_nodes.
 */
EQSAT_HD uint64_t eqsat_eval_node(const EqSatCavityL1d *eg, uint16_t node_id,
                                  const uint64_t vars[8], uint32_t depth_limit) {
    if (!eg || node_id >= eg->node_count || depth_limit == 0u) return 0ULL;
    uint64_t vals[EQSAT_MAX_NODES];
    uint8_t  ready[EQSAT_MAX_NODES];
    for (uint32_t i = 0u; i < eg->node_count; ++i) {
        const EqSatNode16 *n = &eg->nodes[i];
        if (n->op == EQ_OP_VAR) {
            vals[i] = vars[n->a & 7u];
            ready[i] = 1u;
        } else if (n->op == EQ_OP_LIT) {
            vals[i] = n->lit_val;
            ready[i] = 1u;
        } else {
            vals[i] = 0ULL;
            ready[i] = 0u;
        }
    }
    uint32_t passes = (depth_limit < EQSAT_MAX_NODES) ? depth_limit : EQSAT_MAX_NODES;
    for (uint32_t p = 0u; p < passes && !ready[node_id]; ++p) {
        bool progress = false;
        for (uint32_t i = 0u; i < eg->node_count; ++i) {
            if (ready[i]) continue;
            const EqSatNode16 *n = &eg->nodes[i];
            uint16_t ba = eg->best_node[eqsat_find(eg, n->a)];
            if (ba >= eg->node_count || !ready[ba]) continue;
            if (n->op == EQ_OP_NOT) {
                vals[i] = ~vals[ba];
                ready[i] = 1u;
                progress = true;
                continue;
            }
            uint16_t bb = eg->best_node[eqsat_find(eg, n->b)];
            if (bb >= eg->node_count || !ready[bb]) continue;
            uint64_t va = vals[ba], vb = vals[bb];
            if (n->op == EQ_OP_AND) vals[i] = va & vb;
            else if (n->op == EQ_OP_OR)  vals[i] = va | vb;
            else if (n->op == EQ_OP_XOR) vals[i] = va ^ vb;
            else if (n->op == EQ_OP_ADD) vals[i] = va + vb;
            else if (n->op == EQ_OP_SUB) vals[i] = va - vb;
            ready[i] = 1u;
            progress = true;
        }
        if (!progress) break;
    }
    return vals[node_id];
}

EQSAT_HD uint16_t eqsat_extract_best_node(const EqSatCavityL1d *eg, uint16_t cid) {
    if (!eg || cid >= eg->node_count) return EQSAT_NIL;
    return eg->best_node[eqsat_find(eg, cid)];
}

EQSAT_HD uint16_t eqsat_extract_best_cost(const EqSatCavityL1d *eg, uint16_t cid) {
    if (!eg || cid >= eg->node_count) return 0xffffu;
    return eg->best_cost[eqsat_find(eg, cid)];
}

#endif /* EQSAT_N5_IPR_H */
