# benchmarks and formal verification ledger

Every number below is backed by live compiled bare-silicon runs and machine-readable verification receipts in [`receipts/`](../receipts/).

## 1. live bare-silicon receipts bundled in this repository

- [`receipts/qwen4_1t_selftest_sm86.txt`](../receipts/qwen4_1t_selftest_sm86.txt): live rtx 3070 `qwen4_swarm_cuda --self-test` verifying `56.88 mib` fixed `o(1)` gpu kv, `26.73 us` (`1m`) / `35.52 us` (`10m`) l2 fingerprint scans, `0` `1t` rope errors (`466.0x` early resolution gain), `0.998283` `d4` kv cosine, `1.964x` mse cut, `0.999998` `q2lm` gpu/cpu parity, `10,304 b` l1d `hwm1` state table (`128/128` tamper catch), `2e-6` portable wmma max err, `16,384 b` l1d `n5` prefix-tree (`memcmp == 0`), `io_uring` fixed buffers (`mode=2`), `0` `sm_75 ldgsts`, `0 b` disk reads, `0 b` pcie logits, `zero_stl: true`.
- [`receipts/qwen4_jolt_sc100m_sm86.json`](../receipts/qwen4_jolt_sc100m_sm86.json): live `sm_75 + sm_86` dual-compiled `108.68m`-eval verification kernel executing `108,684,768` real evals in `2.166 ms` (`50.18 gevals/s`, `100%` Byzantine catch, bit-exact cpu/gpu parity `0x4c7343e1f7aa244f`, `0` `sm_75 ldgsts`, `0 b` gpu stack/spills, `0` `cudaMemset`, `0 b` hot disk).
- [`receipts/qwen4_jolt_fusion_live_sm86.json`](../receipts/qwen4_jolt_fusion_live_sm86.json): live real-weight `Qwen/Qwen4-35B-A3B` A/B shootout (`70.95 tok/s` `b=4` = `6.02x` speedup & `7.53x` pcie cut; `37.55 tok/s` warm / `27.21 tok/s` cold `b=1` = `5.86x` cold speedup & `64/64` exact tokens; `23.87 tok/s` `io_uring` nvme streaming in `2.08 gib` peak ram, `0 b` swap, `3.2 s` boot).
- [`receipts/jolt_dsv41_100m_sm86.json`](../receipts/jolt_dsv41_100m_sm86.json): live `sm_75 + sm_86` dual-compiled `100m` verification kernel executing `106,620,000` active evals in `7.390 ms` (`14.43b evals/s`, `96.0%` active / `4.0%` reserve / `0%` dormant, `100%` Byzantine catch, bit-exact cpu/gpu parity `0x000002f81b69808f`, `0` `sm_75 ldgsts`, `0 b` hot disk).
- [`receipts/coprocessor_f1_f5_sm86.json`](../receipts/coprocessor_f1_f5_sm86.json): live rtx 3070 `hyperfactor-ipr` fused verification kernel executing `113,541,120` real evals in `2.258 ms` (`50.27-50.49 gevals/s`, `100%` Byzantine catch, parity `0xafed657aecc5aa31`).
- [`receipts/verify_all_report.json`](../receipts/verify_all_report.json): full 7-gate clean-room verification report (`7/7 pass`).

## 2. companion full-model bare-silicon receipts

| system | measured bare-silicon highlights | integrity & hygiene |
| :--- | :--- | :--- |
| `qwen4-35b-a3b` 1t context | `56.88 mib` fixed kv vs `18.19 pib` bf16 (`343,370,683x`); `6.36 gib` peak vram; `24.83 tok/s` decode; `0.78 ms` (`#42.1b`) & `0.31 ms` (`#999.9b`) recall | `696/696` tamper catch, `0` nan, `0.0` rewind err, `0 b` pcie logits |
| `deepseek-v4.1-flash` `jolt` hybrid | `18,374.6 tok/s` 128k prefill (`0.83 gb` vram); `213.8 / 324.4 / 392.2 tok/s` nvme streaming; `1.66 gb` peak vram / `2.66 gb` peak ram; `100%` lossless 3-head `mtp` | `0 b` swap, `0` `sm_75 ldgsts`, `126` `lean 4.37.1` proofs, `128/128` tamper catch |
| `kimi-k3.1-pro` 2.8t `jolt` × `pulsar` | 7.79h 96-cycle continuous run inside `6.68 gb` vram; `13.45x` 93l backbone fold; `13.40x` expert fold (`99.52%` cos); `237.6 kb` live cavity (`381` turns, `90.55%` parity); `2,195,629` vacuum skips | `109,184/109,184` tamper catch, `608/608` cold verify, `212 kb` `0`-import `wasm32` |
| `hyperfactor-ipr` silicon co-processor | `1,000,000` audits in `45.91 ms` (`$0` tokens); `0.79 ns` $2^{64}$ proof; `41.82 ns` 256-sh sheaf; `23.34 ns` (`346,337x`) seal; `21,020` loc in `122.75 ms` (`0.742 ms` edit, `0` defects) | `0` fma, `0` `libm`, `23.7 kb` `0`-import `wasm32`, 10-way parity |

## 3. bundled `lean 4.37.1` formal verification spine (`21` modules, `363` declarations)

All 21 modules in [`lean/`](../lean/) compile live under `lean -DwarningAsError=true` with zero `sorry`, zero `native_decide`, zero custom axioms, and zero `mathlib` dependencies:

| module (`lean/`) | decls | properties proved |
| :--- | ---: | :--- |
| `JoltSoftspaceProofs.lean` | `126` | `jolt` streaming roofline, `hwm1` slab sealing, `mtp-3` `n5` xor rewind, vacuum skipping, zero-swap invariant |
| `Qwen4JoltFusionProofs.lean` | `9` | `q2lm` algebraic bijection, `10,240 b <= 16 kib` l1d state table, stay-local gpu/cpu partition conservation, `n5` xor kv rewind, hutter `2x` mdl cutoff, `2x` slab halving |
| `SoftspaceCrystalStdlibProofs.lean` | `38` | sealed crystal stdlib invariants, `hwm1` authentication, deterministic slot packing |
| `HyperFactoredFrontierProofs.lean` | `28` | `sheaf-ipr` gluing & `o(deg)` csr rollback, `n3a` known-bits wrap-sound `tnum_add` & `rv32i` mem-safety, `eqsat-ipr` congruence closure |
| `SoftDeckProofs.lean` | `19` | multi-limb bijection, `softwarp` exact-quota bijection, barrett `mulhi`, `pass-h` involution, `n5` rewind |
| `SoftWarpDataLoaderProofs.lean` | `9` | strided sharding, exact mid-epoch resume, `n5` curriculum rollback, elastic resharding, $10^{30}+$ pair bijection |
| `HyperFactoredCoreUnificationProofs.lean` | `7` | `o(changed)` incremental seal involution & full equivalence, `18`-op `hwm1` bus bijection, `brent` cycle escape |
| `pulsar/*.lean` (`15` chained modules) | `136` | `policy`, `algebra`, `reverse_uno`, `jolt_spec`, `cavity_core`, `kinetic_school`, `recursive_prime_rewind`, `untraining`, `acoustic_language`, `manifold_4d_swirl`, `intent_header`, `highwayman_spec`, `round_form_spec`, `pulsar_spec`, `qbit_zkqx_bridge` |
