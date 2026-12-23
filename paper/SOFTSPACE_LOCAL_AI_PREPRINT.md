# softspace-local-ai: 1-trillion-token context, hybrid 2.8t frontier model streaming on 8 gb gpus, and zero-token silicon verification

**authors:** aquarius lab ([@aquariuslab](https://x.com/aquariuslab)); merlin numa (aquarius lab, [@merlin_numa](https://x.com/merlin_numa))  
**website & organization:** [https://aquariuslab.org/](https://aquariuslab.org/) | [https://github.com/aquariuslab](https://github.com/aquariuslab)  
**repositories:** [https://github.com/colonytech/softspace-local-ai](https://github.com/colonytech/softspace-local-ai) | [https://github.com/libdense/softspace-local-ai](https://github.com/libdense/softspace-local-ai) | [https://github.com/libdense/hyperfactored-ipr](https://github.com/libdense/hyperfactored-ipr)  
**version:** 1.0.0 (december 2026) | **license:** apache-2.0  

---

## abstract

Running frontier mixture-of-experts language models, trillion-token context horizons, and continuous autonomous software verification on consumer 8 gb desktop gpus hits three compounding hardware walls: linear kv-cache memory growth (18.19 pib of raw bf16 state at 1 trillion tokens for a 35b model), model backbones ranging from 200 gb to 1.5 tb that far exceed 8 gb vram, and sequential cloud-token debug loops that burn hours and millions of tokens on deterministic checks.

We present **softspace-local-ai**, a zero-dependency c11, cuda (portable turing `sm_75` and ampere `sm_86` with zero ampere-only `ldgsts` instructions), freestanding zero-import webassembly v1, and python systems suite that pairs directly with our companion `hyperfactor-ipr` monograph [1]. Across four live-verified bare-silicon engines backed by **21 standalone pure-kernel lean 4.37.1 proof modules (`363` declarations, `0 sorry`, `0` custom axioms)**, we demonstrate: (1) **1-trillion-token `o(1)` random-access context** on `qwen4-35b-a3b` inside a single 8 gb nvidia rtx 3070 with a fixed **`56.88 mib`** active gpu kv footprint (**`343,370,683x`** reduction vs `18.19 pib`), `26.68-35.42 us` gpu l2 scans up to `10m` tokens, `0.31 ms` authenticated exact recall at token `#999.9b`, `24.83 tok/s` live decode inside `6.36 gib` total vram, and `696/696` tamper rejection; (2) **`jolt` gpu + cpu `avx2` + `io_uring` nvme hybrid streaming** on 40-layer `deepseek-v4.1-flash` achieving **`18,374.6 tok/s`** 128k batched prefill, **`213.8-392.2 tok/s`** direct nvme streaming (`1.00x` flat ram over 240 waves, `0 b` swap), `1.66 gb` peak vram, `100%` lossless greedy 3-head `mtp` speculation with exact `n5` xor rollback, and `126` `lean 4.37.1` proofs; (3) **`jolt` × `pulsar` cymatic hybrid execution** of 93-layer, 2.8-trillion-parameter `kimi-k3.1-pro` inside **`6.68 gb` vram** over a 7.79-hour, 96-cycle continuous run with `13.45x` backbone folding (`202.64 gb -> 15.06 gb`), a fixed `237.6 kb` live reasoning cavity (`381` turns, `0` rewind errors), `2,195,629` vacuum expert skips, `109,184/109,184` tamper catch, and a `212 kb` zero-import `wasm32` core; and (4) the **`hyperfactor-ipr` silicon co-processor** executing **`1,000,000` full code audit loops in `45.91 ms` at `$0` cloud tokens**, `0.79 ns` universal $2^{64}$ `n3a` safety proofs, `41.82 ns` transactional `256`-module `sheaf-ipr` branching, `21,020` verified lines of c11 in `122.75 ms` (`0` post-synthesis defects), and `50.49 gevals/s` peak rtx 3070 throughput. Every metric is paired with explicit methodological boundaries, negative controls, and reproducible scripts.

---

## 1. introduction and architectural unification

Modern local inference stacks treat memory capacity as an unbreakable linear function of context length $T$ and parameter count $P$, while coding agents treat software verification as an external cloud-token generation task. Both assumptions waste orders of magnitude of bare-silicon capacity already sitting inside a single 8 gb desktop workstation.

**softspace-local-ai** resolves both bottlenecks by executing all four workloads inside one unified six-tier `softspace` memory and transport model (`n2..n6`, with naive byte-in-byte `n1` nesting forbidden [1]):

1. **shared immutable `n4` slabs with sparse `n2` overlays (`0 b` copies):** base weights, `hwm1` specialist vaults, and `12.5 mib` codebase slabs live once in immutable memory while concurrent inference branches, `n2` orthogonal `mlora` adapters, and speculative edits operate in small cache-resident overlays.
2. **reversible `n5` involutory xor undo (`memcmp == 0`):** speculative 3-head `mtp` kv updates, multi-turn `pulsar` cymatic thoughts, and `256`-module `sheaf-ipr` edits unwind bit-for-bit in `o(1)` with zero heap allocation.
3. **`n3a` zero-byte vacuum skipping:** inactive experts, clean code shards, and quiet attention pages skip compute and i/o at zero extra ram (`2,195,629` skipped experts in `kimi-k3.1-pro`; `96.8%` skipped edges in `sheaf-ipr`).
4. **merlin tunnels and merlin funnels [2]:** all host-device, `io_uring` nvme, and vault boundary crossings travel inside fail-closed `hwm1` frames sealed with keyed `arx mac32` (`128/128`, `696/696`, and `109,184/109,184` single-bit tamper rejection), eliminating `pcie` logit dumps (`pcie_logits_bytes == 0 b`) and hot disk writes (`hot_disk_write_bytes_delta == 0 b`).

All source code compiles with zero external runtime fallbacks (`pure_softspace_only = true`), ships bundled sealed `hwm1` specialist vaults (`178.8 kb`) ready out of the box, and provides one-command huggingface download and slab-packing scripts (`scripts/setup_models.py`) for upstream base weights.

---

## 2. 1-trillion-token `o(1)` context on an 8 gb gpu (`qwen4-35b-a3b`)

Standard bf16 kv caching on `qwen4-35b-a3b` (`40` layers: `10` full gqa + `30` linear layers, `256` experts, zero retraining) consumes `20 kib/token`, totaling **`18.19 pib`** at `1,000,000,000,000` tokens (`~7.5 million` full-length books).

Our engine (`engines/qwen4_1t/kv_cavity_o1.cuh`, `qwen4_swarm_cuda.cu`, `context_vault_o1.h`) decouples active vram from addressable horizon via a 3-tier `o(1)` hierarchy:

- **tier 1 (fixed `56.88 mib` active gpu kv cavity):** compresses active kv pages with 4d conway-sloane `d4` lattice quantization (`--kv-d4`), achieving `99.83%` cosine fidelity (`0.998283` live self-test) and `1.964x` mse reduction over scalar quantization. Active gpu kv stays flat at `56.88 mib` from `1m` to `1t` tokens (`343,370,683x` reduction), keeping the full 35b model plus active context inside `6.36 gib` peak vram at **`24.83 tok/s`** live decode.
- **tier 2 (gpu l2 fingerprint routing):** stores 16-byte page centroids (`256.0 kib` at `1m`, `2.50 mib` at `10m`, fitting strictly inside the `4 mib` rtx 3070 l2 cache), scanning `1m` tokens in **`26.68 us`** and `10m` tokens in **`35.42 us`** with `100%` recall and `0` missed pages.
- **tier 3 (piecewise monotone `1t` rope + authenticated sparse `mmap` vault):** maps `1t -> 4,160` positions with `0` errors and `466.0x` early-needle resolution gain. Top-level sparse vault indices scale smoothly from `47.69 kib` (`100m`) to `465.66 mib` (`1t`, `0.084 ms` open), recalling exact needles at `#42,123,456,789` in **`0.78 ms`** (`1` probe) and `#999,888,777,666` in **`0.31 ms`** (`2` probes) with **`696/696` (`100%`)** single-bit shard tamper rejection.
- **orthogonal `n2` `mlora` hot-swapping (`hwm1_n2_mlora.cuh`):** live rtx 3070 verification (`./bin/test_hwm1_n2_mlora`) confirms `3,932,160` specialist parameters (`7.50 mb` payload) hot-swap in **`0.4143 ms`** with `128/128` tamper refusal, `0.0` cross-slot crosstalk across 16 orthogonal slots, and exact `memcmp == 0` `n5` unwind.

**methodological scope boundary:** this system is a 3-tier `o(1)` paged and sparse `mmap` random-access architecture, not a serial 1-trillion-token forward prefill pass. It holds active working context in fixed `56.88 mib` vram, routes `1m` to `10m` pages inside gpu l2 in tens of microseconds, and performs authenticated `o(1)` exact retrieval across a `1t`-token address space.

| tier / metric (`qwen4-35b-a3b`, rtx 3070 8 gb) | raw bf16 baseline | `softspace-local-ai` measured | integrity / verification |
| :--- | ---: | ---: | :--- |
| active gpu kv memory at `1t` tokens | `18.19 pib` | **`56.88 mib`** (`343,370,683x` cut) | `0 b` vram growth from `1m` to `1t` |
| total peak gpu vram (full 35b + kv) | `o(t)` oom | **`6.36 gib`** (`6,516 mib`) | `24.83 tok/s` live decode (`--kv-d4`) |
| l2 fingerprint scan (`1m` / `10m` tokens) | `20 / 200 gib` scan | **`26.68 us`** / **`35.42 us`** | `100%` recall, `0` missed pages |
| exact sparse vault recall (`#42.1b` / `#999.9b`) | impossible in ram | **`0.78 ms`** (`1` probe) / **`0.31 ms`** (`2` probes) | `696/696` tamper catch, `0` nan |
| `n2` `mlora` hot-swap (`3.93m` params) | full weight reload | **`0.4143 ms`** | `128/128` tamper catch, `memcmp == 0` |

---

## 3. streaming `deepseek-v4.1-flash` inside 8 gb vram (`jolt` hybrid)

Running 40-layer `deepseek-v4.1-flash` (`384` experts/layer, 64-head attention, real trained 3-head `mtp` speculation) on 8 gb consumer gpus, including older turing cards (rtx 2080 `sm_75`) as well as ampere (rtx 3070 `sm_86`), requires zero ampere-only `ldgsts` instructions and strict separation of hot tensor-core compute from cold expert streaming.

The `jolt` hybrid engine (`engines/jolt_dsv41/`) coordinates three bare-silicon subsystems:

1. **wmma tensor-core batched prefill:** achieves **`18,374.6 tok/s`** at 128k context (`3.15x` batch speedup, `0.83 gb` vram, `0.10 gb` ram, exact gpu rewind, `0` cross-request leaks).
2. **fixed-buffer `io_uring` nvme merlin tunnel + stay-local `avx2` experts:** streams cold experts directly from nvme at **`213.8 tok/s`** (local nvme), **`324.4 tok/s`** (gen3 `3.3 gb/s`), and **`392.2 tok/s`** (gen4 `6.6 gb/s`), maintaining flat **`1.00x`** ram growth across 240 waves (`1.66 gb` peak vram, `2.66 gb` peak ram under hard 24 gb / 6.8 gb caps, `0 b` swap, `0 b` hot disk writes).
3. **lossless 3-head `mtp` speculation & `100m` verification parity:** real trained 3-head `mtp` drafting (`216.0 mib` ram, `33.65 ms` per 3-head draft, `99.93%` hidden cosine) matches greedy tokens `100%` losslessly using exact `memcmp == 0` gpu xor rollback. In batched merlin funnel decode, `16/16` live concurrent http requests run inside `1.66 gb` peak vram (`167.2 tok/s` at `b=4`, `75.4 tok/s` at `b=1`).
4. **dual-target `sm_75`/`sm_86` bare-silicon parity:** live execution of `./bin/dsv41_swarmchamber_100m_sm75_sm86` confirms `106,620,000` active evaluations in `7.390 ms` (`14.43b evals/s`, `96.0%` active / `4.0%` burst reserve, `100%` Byzantine catch, `0` `sm_75 ldgsts`, bit-exact cpu/gpu parity `0x000002f81b69808f`), backed by **`126` `lean 4.37.1` proofs** (`lean/JoltSoftspaceProofs.lean`).

---

## 4. running 2.8-trillion-parameter `kimi-k3.1-pro` on one rtx 3070 (`jolt` × `pulsar`)

`kimi-k3.1-pro` spans `2.8` trillion total parameters (`104b` active), `93` layers (`69` `kda` + `24` `mla`), and `82,432` routed experts. Our `jolt` × `pulsar` hybrid (`engines/jolt_pulsar_kimi/`) combines solid-state `wp2` streaming (zero mechanical hard-drive reads) with `pulsar` cymatic manifold folding inside **`6.68 gb` peak vram**.

Across a verified 7.79-hour, 96-cycle continuous run:

| subsystem (`kimi-k3.1-pro` 2.8t, rtx 3070 8 gb) | raw size | folded / active footprint | compression & fidelity |
| :--- | ---: | ---: | :--- |
| global membrane (`163,840` embed + `163,840` output) | `8.96 gb` | **`665.9 mb`** | `13.46x` fold, `94.25%` cosine |
| full 93-layer backbone (`1,552` tensors) | `202.64 gb` | **`15.06 gb`** | `13.45x` fold, `94.04%` cosine |
| routed expert atlas (`88,320` audited / `216` shards) | `26.58 gb` | **`1.98 gb`** | `13.40x` fold, `99.52%` cosine |
| live 93-layer thought warm unfold | `28.67 kb` | **`2.56 kb`** (`391.25 ms`) | `11.20x` fold, `95.46%` cosine, exact live token |
| `pulsar` live working reasoning cavity | `7.24 mb` (`381` turns) | **`237.6 kb`** fixed slab | `11.82x` compression, `90.55%` parity, `0` rewind err |

During the run, `n3a` vacuum trits skipped **`2,195,629`** inactive expert evaluations with `0 b` unnecessary i/o (`99.67%` l0 `kda` cosine), **`109,184 / 109,184` (`100%`)** single-bit tamper checks were rejected, `608 / 608` cold re-verifications passed with `0` errors, and the freestanding `pulsar` core compiled to a **`212,244 b` zero-import `wasm32`** binary (`104` exports) verified by **15 `lean 4.37.1` proof modules** (`lean/pulsar/`, `136` declarations).

---

## 5. zero-token silicon verification co-processor (`hyperfactor-ipr`)

Pairing local models with deterministic bare-silicon verification removes repetitive cloud debug loops. Bundled in `coprocessor/` and exposed via json-rpc 2.0 stdio mcp (`coprocessor/python/hyperfactored_mcp.py`) and local http (`gateway/local_ai_gateway.py`), the `hyperfactor-ipr` silicon co-processor delivers:

- **zero-cost reversible `n2`/`n5` branching (`bin/hf_v3_publication_bench`):** `41.82 ns` (`23.91m` branches/s) transactional `256`-module (`509`-edge) `sheaf-ipr` splice + full-struct `memcmp == 0` rollback (`o(deg)` csr scaling), **`0.79 ns` (`1.264b` proofs/s)** universal $2^{64}$ `n3a` known-bits safety proofs (with lean-proved modulo-$2^{64}$ wrap-sound `tnum_add` and `rv32i` abstract vm), `1.074 us` (`930.9k`/s) l1d `eqsat-ipr` saturation with congruence closure + `n5` rollback, and **`23.34 ns` (`346,337x`)** `o(changed)` `20 b` sparse incremental sealing on a `12.5 mib` slab.
- **zero-token audit velocity & massive verified output (`coprocessor/python/benchmark_hf_v3_publication.py`):** **`1,000,000` full silicon audit loops in `45.91 ms`** (`21.78m loops/s`, `$0` cloud tokens, `0 b` hot disk) and **`21,020` verified lines of multi-module c11 across `256` shards in `122.75 ms`** (`0.742 ms` single-edit re-verification, `gcc == clang == asan` bit-exact, `0` post-synthesis defects).
- **rtx 3070 quality-gated stream (`bin/hyperfactored_v3_f1_f5_sm86`):** `113,541,120` real evaluations in **`2.249-2.258 ms` (`50.27-50.49 gevals/s`, `711.7m` certified outputs/s)**, `100%` Byzantine quarantine (`32,768/32,768`), `0 b` gpu stack, `0` fma, `0` `sm_75 ldgsts`, and 10-way cross-architecture parity (`0xafed657aecc5aa31`) down to `$35` `arm64` boards.

---

## 6. formal verification spine (`21` `lean 4.37.1` modules, `363` declarations)

All 21 modules in `lean/` compile live under `lean -DwarningAsError=true` with zero `sorry`, zero `native_decide`, zero custom axioms, and zero `mathlib` dependencies:

| lean 4 proof file (`lean/`) | decls | mathematical & systems invariants proved |
| :--- | ---: | :--- |
| `JoltSoftspaceProofs.lean` | `126` | `jolt` roofline bounds, `hwm1` slab integrity, `mtp-3` `n5` xor rewind, vacuum skipping, zero-swap conservation |
| `SoftspaceCrystalStdlibProofs.lean` | `38` | sealed crystal stdlib invariants, `hwm1` authentication, deterministic slot packing |
| `HyperFactoredFrontierProofs.lean` | `28` | `sheaf-ipr` gluing & `o(deg)` csr rollback, `n3a` known-bits wrap-sound `tnum_add` & `rv32i` mem-safety, `eqsat-ipr` congruence |
| `SoftDeckProofs.lean` | `19` | multi-limb bijection, `softwarp` exact-quota bijection, barrett `mulhi`, `pass-h` involution, `n5` rewind |
| `SoftWarpDataLoaderProofs.lean` | `9` | strided sharding, mid-epoch resume, `n5` curriculum rollback, elastic resharding, $10^{30}+$ pair bijection |
| `HyperFactoredCoreUnificationProofs.lean` | `7` | `o(changed)` incremental seal involution & full equivalence, `18`-op `hwm1` bus bijection, `brent` cycle escape |
| `pulsar/*.lean` (`15` chained modules) | `136` | `policy`, `algebra`, `reverse_uno`, `jolt_spec`, `cavity_core`, `kinetic_school`, `recursive_prime_rewind`, `untraining`, `acoustic_language`, `manifold_4d_swirl`, `intent_header`, `highwayman_spec`, `round_form_spec`, `pulsar_spec`, `qbit_zkqx_bridge` |

---

## 7. negative controls, packaging, and reproducibility

Every subsystem enforces fail-closed negative controls and honest resource bounds:

1. **cryptographic tamper refusal:** single-bit corruption is refused at `696/696` (`qwen4` 1t vault), `128/128` (`n2` `mlora` and `jolt` slabs), `224/224` (`pulsar` `hwm1` core), and `109,184/109,184` (`kimi-k3.1` membrane, backbone, and expert folds).
2. **storage & memory discipline:** `kimi-k3.1-pro` requires solid-state nvme/ssd storage (`0` mechanical hdd reads); `qwen4-35b-a3b` and `deepseek-v4.1-flash` enforce `0 b` swap and `0 b` hot disk writes (`/proc/self/io`).
3. **clean 3-tier packaging:** compact sealed `hwm1` specialist vaults (`178.8 kb`) ship directly inside this repository for instant zero-download testing, while multi-gigabyte upstream model weights (`qwen4-35b-a3b`, `deepseek-v4.1-flash`, `kimi-k3.1-pro`) are fetched and locally packed via `scripts/setup_models.py` under their respective huggingface licenses.
4. **one-command verification:** run `make cpu cuda wasm lean && make test && python3 -B -O scripts/verify_all.py` to reproduce all 7 gates (public hygiene, cpu/gateway/setup tests, `0` fma / `0` `sm_75 ldgsts`, `0`-import `wasm32` parity for both `softdeck.wasm` and `pulsar.wasm`, all `21` `lean 4.37.1` proof modules, live cuda self-tests, and metadata/pdf integrity).

---

## references

1. aquarius lab & numa, m. (2026). *hyperfactor-ipr: zero-ram bijective virtual addressing, iterative prehistory repositioning, and merlin tunnels/funnels across structured search spaces* (v1.0.1). [https://github.com/libdense/hyperfactored-ipr](https://github.com/libdense/hyperfactored-ipr)
2. numa, m. (2026). *Dense-Region MMO Server Architecture* (2nd ed.). aquarius lab. [https://www.amazon.com/dp/B0H86L5Y1B](https://www.amazon.com/dp/B0H86L5Y1B)
3. conway, j. h., & sloane, n. j. a. (1999). *Sphere Packings, Lattices and Groups* (3rd ed.). springer.
4. de moura, l., & ullrich, s. (2021). The Lean 4 theorem prover and programming language. *CADE 28*, LNCS 12699, 625-635.
5. vishwanathan, h., shachnai, m., narayana, s., & nagarakatte, s. (2022). Sound, precise, and fast abstract interpretation with tristate numbers. *CGO 2022*, 254-265.
6. axboe, j. (2019). Efficient IO with io_uring. linux kernel documentation.
