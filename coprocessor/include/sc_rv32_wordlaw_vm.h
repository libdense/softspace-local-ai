#ifndef SC_RV32_WORDLAW_VM_H
#define SC_RV32_WORDLAW_VM_H

/*
 * sc_rv32_wordlaw_vm.h - Track L4: Freestanding L1d-Resident RV32I Word-Law VM,
 * Fused RV32 Fused Seal Verification, & content-addressed U58 Content-Addressed Result Cache
 *
 * Eliminates compiler-in-the-loop inside HyperFactored-IPR by executing real freestanding
 * RV32I register-word bytecode directly inside <= 16 KiB L1d cavities and GPU registers
 * (dual-compiled C11/CUDA/WASM32, 0 heap, 0 FMA, 0 sm_75 LDGSTS).
 *
 * Negative Controls Built-In:
 *   - Illegal RV32 opcode trap (SC_RV32_TRAP_ILLEGAL_OP)
 *   - Out-of-bounds scratchpad memory trap (SC_RV32_TRAP_MEM_OOB)
 *   - Cycle-budget exhaustion / infinite-loop trap (SC_RV32_TRAP_CYCLE_LIMIT)
 */

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "softspace_incremental_seal.h"

#ifdef __CUDACC__
#define SC_RV32_HD __host__ __device__ static inline
#else
#define SC_RV32_HD static inline
#endif

#ifdef __cplusplus
#define SC_RV32_STATIC_ASSERT(c, m) static_assert((c), m)
#else
#define SC_RV32_STATIC_ASSERT(c, m) _Static_assert((c), m)
#endif

#define SC_RV32_MAX_INSNS   128u  /* 512 B instruction window */
#define SC_RV32_MEM_WORDS   256u  /* 1,024 B bounded scratchpad memory */
#define SC_RV32_CACHE_SLOTS 256u  /* 256 x 24 B = 6,144 B content-addressed word-law cache */

typedef enum {
    SC_RV32_OK             = 0,
    SC_RV32_TRAP_ILLEGAL   = -1,
    SC_RV32_TRAP_MEM_OOB   = -2,
    SC_RV32_TRAP_CYCLES    = -3,
    SC_RV32_TRAP_NULL      = -4
} ScRv32Status;

typedef struct {
    uint64_t key_hash;
    uint32_t out_a0;
    uint32_t out_a1;
    uint32_t cycles;
    uint32_t valid;
} ScRv32CacheEntry24;
SC_RV32_STATIC_ASSERT(sizeof(ScRv32CacheEntry24) == 24u, "ScRv32CacheEntry24 must be 24 B");

/* Strictly <= 16 KiB L1d-resident RV32I Word-Law Cavity + Content-Addressed Result Cache (~7.9 KiB total) */
typedef struct {
    uint32_t          regs[32];                    /*   128 B */
    uint32_t          mem[SC_RV32_MEM_WORDS];      /* 1,024 B */
    ScRv32CacheEntry24 cache[SC_RV32_CACHE_SLOTS]; /* 6,144 B */
    uint64_t          cache_hits;
    uint64_t          cache_misses;
    uint32_t          last_cycles;
    uint32_t          traps_caught;
} ScRv32CavityL1d;
SC_RV32_STATIC_ASSERT(sizeof(ScRv32CavityL1d) <= 16384u,
                      "L1d-cap: ScRv32CavityL1d must fit <= 16,384 B L1d");

SC_RV32_HD void sc_rv32_cavity_init(ScRv32CavityL1d *vm) {
    if (!vm) return;
    for (uint32_t i = 0u; i < 32u; ++i) vm->regs[i] = 0u;
    for (uint32_t i = 0u; i < SC_RV32_MEM_WORDS; ++i) vm->mem[i] = 0u;
    for (uint32_t i = 0u; i < SC_RV32_CACHE_SLOTS; ++i) {
        vm->cache[i].key_hash = 0ULL;
        vm->cache[i].out_a0 = 0u;
        vm->cache[i].out_a1 = 0u;
        vm->cache[i].cycles = 0u;
        vm->cache[i].valid = 0u;
    }
    vm->cache_hits = 0ULL;
    vm->cache_misses = 0ULL;
    vm->last_cycles = 0u;
    vm->traps_caught = 0u;
}

/* Sign-extend helper */
SC_RV32_HD int32_t sc_rv32_sext(uint32_t val, uint32_t bits) {
    uint32_t shift = 32u - bits;
    return (int32_t)(val << shift) >> shift;
}

/* RV32I Word-Law Program Hash (content-addressed key for content-addressed word-law cache) */
SC_RV32_HD uint64_t sc_rv32_prog_key(const uint32_t *insns, uint32_t n_insns,
                                     uint32_t arg0, uint32_t arg1) {
    uint64_t h = ss_iseal_mix64(((uint64_t)arg1 << 32u) | (uint64_t)arg0,
                                0x9e3779b97f4a7c15ULL ^ (uint64_t)n_insns);
    for (uint32_t i = 0u; i < n_insns && i < SC_RV32_MAX_INSNS; ++i) {
        h = ss_iseal_mix64(h ^ (uint64_t)insns[i], 0xbf58476d1ce4e5b9ULL ^ ((uint64_t)i << 32u));
    }
    return h;
}

/*
 * Fused RV32 Seal Verification Helper:
 * Validates a batch of 16 B carriers in a single fused register pass without libc memcpy.
 */
SC_RV32_HD uint32_t sc_rv32_fused_seal_verify_batch(const SsIncCarrier16 *slab, uint32_t start_idx,
                                                    uint32_t count, uint32_t domain,
                                                    uint64_t k0, uint64_t k1,
                                                    SsIncDigest128 *digest_acc) {
    uint32_t invalid = 0u;
    uint64_t lo = digest_acc ? digest_acc->lo : 0ULL;
    uint64_t hi = digest_acc ? digest_acc->hi : 0ULL;
    for (uint32_t j = 0u; j < count; ++j) {
        uint32_t idx = start_idx + j;
        SsIncCarrier16 q = slab[idx];
        uint32_t mac = ss_iseal_carrier_mac32(q.w[0], q.w[1], q.w[2], idx, domain, k0, k1);
        invalid |= ((q.w[3] ^ mac) != 0u) ? 1u : 0u;
        SsIncDigest128 d = ss_iseal_carrier_digest(&q, idx, domain, k0, k1);
        lo += d.lo;
        hi += d.hi;
    }
    if (digest_acc) {
        digest_acc->lo = lo;
        digest_acc->hi = hi;
    }
    return invalid;
}

/*
 * Execute freestanding RV32I word-law bytecode with content-addressed cache:
 *   Inputs passed in x10 (a0) = arg0, x11 (a1) = arg1; halts cleanly on ECALL (0x00000073)
 *   or PC == n_insns; returns outputs in *out_a0, *out_a1.
 */
SC_RV32_HD int sc_rv32_exec_wordlaw(ScRv32CavityL1d *vm, const uint32_t *insns, uint32_t n_insns,
                                    uint32_t arg0, uint32_t arg1, uint32_t max_cycles,
                                    bool use_cache, uint32_t *out_a0, uint32_t *out_a1) {
    if (!vm || !insns || n_insns == 0u || n_insns > SC_RV32_MAX_INSNS || max_cycles == 0u) {
        if (vm) vm->traps_caught += 1u;
        return SC_RV32_TRAP_NULL;
    }

    uint64_t ckey = 0ULL;
    uint32_t cslot = 0u;
    if (use_cache) {
        ckey = sc_rv32_prog_key(insns, n_insns, arg0, arg1);
        cslot = (uint32_t)(ckey & (SC_RV32_CACHE_SLOTS - 1u));
        if (vm->cache[cslot].valid && vm->cache[cslot].key_hash == ckey) {
            vm->cache_hits += 1ULL;
            vm->last_cycles = 1u;
            if (out_a0) *out_a0 = vm->cache[cslot].out_a0;
            if (out_a1) *out_a1 = vm->cache[cslot].out_a1;
            return SC_RV32_OK;
        }
        vm->cache_misses += 1ULL;
    }

    for (uint32_t i = 0u; i < 32u; ++i) vm->regs[i] = 0u;
    vm->regs[10] = arg0; /* a0 */
    vm->regs[11] = arg1; /* a1 */

    uint32_t pc = 0u;
    uint32_t cyc = 0u;
    while (pc < n_insns) {
        if (cyc >= max_cycles) {
            vm->traps_caught += 1u;
            vm->last_cycles = cyc;
            return SC_RV32_TRAP_CYCLES;
        }
        uint32_t insn = insns[pc];
        uint32_t op = insn & 0x7fu;
        uint32_t rd = (insn >> 7u) & 0x1fu;
        uint32_t funct3 = (insn >> 12u) & 0x7u;
        uint32_t rs1 = (insn >> 15u) & 0x1fu;
        uint32_t rs2 = (insn >> 20u) & 0x1fu;
        uint32_t funct7 = (insn >> 25u) & 0x7fu;
        uint32_t next_pc = pc + 1u;

        if (insn == 0x00000073u) { /* ECALL = clean halt */
            ++cyc;
            break;
        } else if (op == 0x13u) { /* OP-IMM: ADDI, XORI, ORI, ANDI, SLLI, SRLI, SRAI, SLTIU */
            int32_t imm = sc_rv32_sext(insn >> 20u, 12u);
            uint32_t v1 = vm->regs[rs1];
            uint32_t sh = rs2;
            uint32_t res = 0u;
            if (funct3 == 0u) res = v1 + (uint32_t)imm;
            else if (funct3 == 3u) res = (v1 < (uint32_t)imm) ? 1u : 0u;
            else if (funct3 == 4u) res = v1 ^ (uint32_t)imm;
            else if (funct3 == 6u) res = v1 | (uint32_t)imm;
            else if (funct3 == 7u) res = v1 & (uint32_t)imm;
            else if (funct3 == 1u && funct7 == 0u) res = v1 << sh;
            else if (funct3 == 5u && funct7 == 0u) res = v1 >> sh;
            else if (funct3 == 5u && funct7 == 0x20u) res = (uint32_t)((int32_t)v1 >> sh);
            else { vm->traps_caught += 1u; return SC_RV32_TRAP_ILLEGAL; }
            if (rd != 0u) vm->regs[rd] = res;
        } else if (op == 0x33u) { /* OP: ADD, SUB, XOR, OR, AND, SLL, SRL, SRA, MUL */
            uint32_t v1 = vm->regs[rs1];
            uint32_t v2 = vm->regs[rs2];
            uint32_t res = 0u;
            if (funct7 == 0x00u && funct3 == 0u) res = v1 + v2;
            else if (funct7 == 0x20u && funct3 == 0u) res = v1 - v2;
            else if (funct7 == 0x01u && funct3 == 0u) res = v1 * v2; /* RV32M MUL */
            else if (funct7 == 0x00u && funct3 == 1u) res = v1 << (v2 & 31u);
            else if (funct7 == 0x00u && funct3 == 4u) res = v1 ^ v2;
            else if (funct7 == 0x00u && funct3 == 5u) res = v1 >> (v2 & 31u);
            else if (funct7 == 0x20u && funct3 == 5u) res = (uint32_t)((int32_t)v1 >> (v2 & 31u));
            else if (funct7 == 0x00u && funct3 == 6u) res = v1 | v2;
            else if (funct7 == 0x00u && funct3 == 7u) res = v1 & v2;
            else { vm->traps_caught += 1u; return SC_RV32_TRAP_ILLEGAL; }
            if (rd != 0u) vm->regs[rd] = res;
        } else if (op == 0x37u) { /* LUI */
            if (rd != 0u) vm->regs[rd] = insn & 0xfffff000u;
        } else if (op == 0x03u && funct3 == 2u) { /* LW (word-addressed bounded scratchpad) */
            int32_t imm = sc_rv32_sext(insn >> 20u, 12u);
            uint32_t addr = vm->regs[rs1] + (uint32_t)imm;
            if ((addr & 3u) != 0u || (addr >> 2u) >= SC_RV32_MEM_WORDS) {
                vm->traps_caught += 1u;
                return SC_RV32_TRAP_MEM_OOB;
            }
            if (rd != 0u) vm->regs[rd] = vm->mem[addr >> 2u];
        } else if (op == 0x23u && funct3 == 2u) { /* SW */
            uint32_t imm_u = ((insn >> 7u) & 0x1fu) | (((insn >> 25u) & 0x7fu) << 5u);
            int32_t imm = sc_rv32_sext(imm_u, 12u);
            uint32_t addr = vm->regs[rs1] + (uint32_t)imm;
            if ((addr & 3u) != 0u || (addr >> 2u) >= SC_RV32_MEM_WORDS) {
                vm->traps_caught += 1u;
                return SC_RV32_TRAP_MEM_OOB;
            }
            vm->mem[addr >> 2u] = vm->regs[rs2];
        } else if (op == 0x63u) { /* BRANCH: BEQ, BNE, BLTU, BGEU (byte offset / 4 = word delta) */
            uint32_t b_imm = (((insn >> 8u) & 0xfu) << 1u) |
                             (((insn >> 25u) & 0x3fu) << 5u) |
                             (((insn >> 7u) & 1u) << 11u) |
                             (((insn >> 31u) & 1u) << 12u);
            int32_t off_bytes = sc_rv32_sext(b_imm, 13u);
            uint32_t v1 = vm->regs[rs1];
            uint32_t v2 = vm->regs[rs2];
            bool take = false;
            if (funct3 == 0u) take = (v1 == v2);
            else if (funct3 == 1u) take = (v1 != v2);
            else if (funct3 == 6u) take = (v1 < v2);
            else if (funct3 == 7u) take = (v1 >= v2);
            else { vm->traps_caught += 1u; return SC_RV32_TRAP_ILLEGAL; }
            if (take) {
                int32_t target = (int32_t)pc + (off_bytes >> 2);
                if (target < 0 || (uint32_t)target > n_insns) {
                    vm->traps_caught += 1u;
                    return SC_RV32_TRAP_MEM_OOB;
                }
                next_pc = (uint32_t)target;
            }
        } else {
            vm->traps_caught += 1u;
            return SC_RV32_TRAP_ILLEGAL;
        }
        vm->regs[0] = 0u;
        pc = next_pc;
        ++cyc;
    }

    vm->last_cycles = cyc;
    if (use_cache) {
        vm->cache[cslot].key_hash = ckey;
        vm->cache[cslot].out_a0 = vm->regs[10];
        vm->cache[cslot].out_a1 = vm->regs[11];
        vm->cache[cslot].cycles = cyc;
        vm->cache[cslot].valid = 1u;
    }
    if (out_a0) *out_a0 = vm->regs[10];
    if (out_a1) *out_a1 = vm->regs[11];
    return SC_RV32_OK;
}

#endif /* SC_RV32_WORDLAW_VM_H */
