#ifndef SC_HWM1_OPCODE_BUS_H
#define SC_HWM1_OPCODE_BUS_H

/*
 * sc_hwm1_opcode_bus.h - Track L4: Extended 18-Opcode 1-Byte HWM1 Binary Bus
 *
 * Dual-compiled C11/CUDA/WASM32 header unifying Compact 1-byte Merlin opcode
 * table (1-byte binary wire protocol: 0x01..0x0a legacy + 0x10..0x17 HyperFactored-IPR extensions)
 * with Pass-H keyed ARX MAC32 authentication and 128/128 1-bit tamper refusal.
 *
 * Formally Proved in lean/HyperFactoredCoreUnificationProofs.lean
 * (`l4_hwm1_opcode_bus_roundtrip_bijection`, 0 axioms, 0 sorryAx).
 */

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "softspace_incremental_seal.h"

#ifdef __CUDACC__
#define SC_BUS_HD __host__ __device__ static inline
#else
#define SC_BUS_HD static inline
#endif

#ifdef __cplusplus
#define SC_BUS_STATIC_ASSERT(c, m) static_assert((c), m)
#else
#define SC_BUS_STATIC_ASSERT(c, m) _Static_assert((c), m)
#endif

#define SC_BUS_MAGIC 0x31425748u /* "HWB1" LE */

/* Exact 18 valid 1-byte opcodes (matches MerlinOpcodeBijection.lean & HyperFactoredCoreUnificationProofs.lean) */
typedef enum {
    SC_OP_DEEPEN          = 0x01u,
    SC_OP_RETRY           = 0x02u,
    SC_OP_SPLIT           = 0x03u,
    SC_OP_STOP            = 0x04u,
    SC_OP_TUNNEL_N2       = 0x05u,
    SC_OP_TUNNEL_N4       = 0x06u,
    SC_OP_BUS_STAY_LOCAL  = 0x07u,
    SC_OP_FUNNEL_TOP_K    = 0x08u,
    SC_OP_N5_UNWIND       = 0x09u,
    SC_OP_QUOTIENT_COMMIT = 0x0au,
    SC_OP_AUDIT_10K       = 0x10u,
    SC_OP_INC_SEAL_PATCH  = 0x11u,
    SC_OP_RG_SPLICE       = 0x12u,
    SC_OP_PLATO_N5_REPAIR = 0x13u,
    SC_OP_KPOLE_MEET      = 0x14u,
    SC_OP_RV32_EXEC       = 0x15u,
    SC_OP_ORACLE_V5_CHECK = 0x16u,
    SC_OP_DAAT_COMMIT     = 0x17u
} ScHwm1BusOp18;

/* 32 B Cache-Friendly Binary Agent<->HyperFactored-IPR Bus Command Frame (Zero JSON) */
typedef struct {
    uint32_t magic;      /* "HWB1" */
    uint8_t  opcode;     /* 1-byte op in {0x01..0x0a, 0x10..0x17} */
    uint8_t  flags;      /* N3a trit & priority bits */
    uint16_t shard_id;   /* Target codebase/cavity shard */
    uint32_t epoch;      /* Monotonic causal epoch */
    uint32_t arg0;       /* Compact immediate (slot / patch count / cycle budget) */
    uint64_t payload64;  /* State/digest/XOR delta payload */
    uint32_t seq_no;     /* Replay-protection sequence */
    uint32_t mac32;      /* Keyed ARX MAC32 */
} ScHwm1BusFrame32;
SC_BUS_STATIC_ASSERT(sizeof(ScHwm1BusFrame32) == 32u, "ScHwm1BusFrame32 must be exact 32 B");

/* Fail-closed 1-byte opcode validator (bijective domain check) */
SC_BUS_HD bool sc_bus_opcode_valid(uint8_t op) {
    return ((op >= 0x01u && op <= 0x0au) || (op >= 0x10u && op <= 0x17u));
}

SC_BUS_HD uint32_t sc_bus_frame_mac32(const ScHwm1BusFrame32 *f, uint64_t k0, uint64_t k1) {
    uint64_t w0 = ((uint64_t)f->magic << 32u) |
                  ((uint64_t)f->shard_id << 16u) |
                  ((uint64_t)f->flags << 8u) |
                  (uint64_t)f->opcode;
    uint64_t w1 = ((uint64_t)f->epoch << 32u) | (uint64_t)f->arg0;
    uint64_t m = ss_iseal_mix64(w0, k0);
    m ^= ss_iseal_mix64(w1, k1);
    m ^= ss_iseal_mix64(f->payload64, k0 ^ 0x9e3779b97f4a7c15ULL);
    m ^= ss_iseal_mix64((uint64_t)f->seq_no, k1 ^ 0xbf58476d1ce4e5b9ULL);
    return (uint32_t)(m ^ (m >> 32u));
}

SC_BUS_HD bool sc_bus_frame_seal(ScHwm1BusFrame32 *f, uint8_t op, uint8_t flags,
                                 uint16_t shard_id, uint32_t epoch, uint32_t arg0,
                                 uint64_t payload64, uint32_t seq_no,
                                 uint64_t k0, uint64_t k1) {
    if (!f || !sc_bus_opcode_valid(op)) return false;
    f->magic = SC_BUS_MAGIC;
    f->opcode = op;
    f->flags = flags;
    f->shard_id = shard_id;
    f->epoch = epoch;
    f->arg0 = arg0;
    f->payload64 = payload64;
    f->seq_no = seq_no;
    f->mac32 = sc_bus_frame_mac32(f, k0, k1);
    return true;
}

SC_BUS_HD bool sc_bus_frame_verify(const ScHwm1BusFrame32 *f, uint64_t k0, uint64_t k1) {
    if (!f || f->magic != SC_BUS_MAGIC || !sc_bus_opcode_valid(f->opcode)) return false;
    return (sc_bus_frame_mac32(f, k0, k1) == f->mac32);
}

#endif /* SC_HWM1_OPCODE_BUS_H */
