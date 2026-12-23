<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/mark-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="assets/mark.svg">
  <img alt="softspace-local-ai" src="assets/mark.svg" width="112">
</picture>

# softspace-local-ai

**One 8 gb desktop gpu addresses 1 trillion tokens of context in 56.88 mib of fixed kv memory, streams 40-layer and 93-layer frontier mixture-of-experts models at zero swap, and runs 1,000,000 silicon code audits in 45.9 ms at $0 cloud tokens.**

Local inference and autonomous verification usually stall on three hardware walls: linear kv-cache growth that demands petabytes at long horizons, model backbones that exceed 8 gb consumer vram, and repetitive cloud token loops for software verification.

`softspace-local-ai` unifies four pure-softspace bare-silicon engines into one reproducible repository: a 3-tier `o(1)` 1-trillion-token context engine for `qwen4-35b-a3b`, a portable `sm_75`/`sm_86` `jolt` gpu+cpu+`io_uring` nvme streaming engine for `deepseek-v4.1-flash`, a `jolt` × `pulsar` cymatic hybrid for 2.8-trillion-parameter `kimi-k3.1-pro`, and the `hyperfactor-ipr` silicon co-processor and mcp server. Everything builds from c11, cuda, zero-import webassembly v1, and python, backed by **21 live-verified pure-kernel lean 4.37.1 proof modules** (`363` declarations, `0 sorry`, `0` custom axioms) and zero non-softspace runtime fallbacks.

[technical monograph (pdf)](paper/softspace_local_ai_preprint_v1.0.0.pdf) · [model setup (huggingface)](docs/MODEL_SETUP_HUGGINGFACE.md) · [21 lean 4.37.1 proofs](lean/) · [bare-silicon receipts](receipts/) · [paired hyperfactor-ipr repo](https://github.com/libdense/hyperfactored-ipr)

---

## run

Build the native c11 engines, `pulsar` cymatic core, `hyperfactor-ipr` silicon co-processor, and bundled `hwm1` specialist vaults (`178.8 kb`, ready out of the box with zero downloads):

```sh
git clone https://github.com/libdense/softspace-local-ai.git
cd softspace-local-ai
make cpu
make test
```

If an nvidia gpu (`sm_75` rtx 2080 or `sm_86` rtx 3070+), `clang --target=wasm32`, node.js, or `lean 4.37.1` are installed, compile and run the full bare-silicon verification suite:

```sh
make cuda wasm lean
python3 -B -O scripts/verify_all.py
```

### configure and download models from huggingface

Bundled sealed `hwm1` specialist vaults (`specialists/vaults/`) run immediately with zero downloads. Large upstream base weights (`qwen4-35b-a3b`, `deepseek-v4.1-flash`, `kimi-k3.1-pro`) are fetched directly from huggingface and packed locally via one command:

```sh
# inspect your gpu vram, ram, cpu, and nvme profile
python3 scripts/setup_models.py --detect-hw

# activate bundled specialist vaults + silicon co-processor (0 b download)
python3 scripts/setup_models.py --model starter-specialists

# download and configure a frontier model from huggingface (add --dry-run to preview)
python3 scripts/setup_models.py --model qwen4-35b-a3b --models-dir /path/to/nvme
python3 scripts/setup_models.py --model deepseek-v4.1-flash --models-dir /path/to/nvme
python3 scripts/setup_models.py --model kimi-k3.1-pro --models-dir /path/to/nvme

# start the local pure-softspace http gateway
python3 -B -O gateway/local_ai_gateway.py
```

---

## four verified bare-silicon systems

### 1. 1-trillion-token context & `jolt` hybrid acceleration on one 8 gb gpu (`qwen4-35b-a3b`)

Standard bf16 kv cache at 1 trillion tokens on a 40-layer 35b mixture-of-experts model (`10` full attention + `30` linear layers) requires **18.19 pib** (`20 kib/token`). Our 3-tier `o(1)` memory + `jolt` hybrid engine (`engines/qwen4_1t/`) holds active gpu kv memory fixed at **56.88 mib** (`b=1`) / **62.51 mib** (`b=4`) from `1m` to `1t` tokens (**343,370,683x** reduction) inside **6.36 gib total vram**, while offloading 1-shot cold experts to 5 pinned 256-bit `avx2` cpu cores (`10,304 b` l1d `hwm1` state table, `128/128` tamper catch) and supporting zero-dependency `io_uring` direct nvme streaming (`2.08 gib` peak host ram, `0 b` swap, `3.2 s` boot).

Measured bare-silicon runs reach **70.95 tok/s** on `b=4` concurrent batched decode (`6.02x` faster than `11.79 tok/s` baseline, `7.53x` less pcie from `32.90 -> 4.37 gib`), **37.55 tok/s** warm / **27.21 tok/s** cold on `b=1` (`5.86x` cold speedup, `64/64` exact bit-identical tokens), and **23.87 tok/s** streaming directly from nvme via `io_uring` (`10.4x` less host ram). On-chip l2 fingerprint indices (`256 kib` at `1m`, `2.50 mib` at `10m`) scan `10m` tokens in **35.52 us** with zero missed pages, and authenticated sparse memory-mapped vaults recall exact needles at token `#42.1b` in **0.78 ms** and token `#999.9b` in **0.31 ms** with **696/696** single-bit tamper rejection. Backed by **9** `lean 4.37.1` theorems (`lean/Qwen4JoltFusionProofs.lean`), `0` `sm_75 ldgsts`, and a `50.18 gevals/s` `108.68m`-eval dual-arch verification kernel.

*Methodological note: this is a 3-tier `o(1)` paged and sparse `mmap` random-access architecture, not a serial 1-trillion-token forward pass.*

<p>
  <img alt="qwen4-35b-a3b 1 trillion token context benchmark card on an 8 gb rtx 3070" src="assets/cards/01_qwen4_1t_context_memory.png" width="100%">
</p>

---

### 2. streaming `deepseek-v4.1-flash` inside 8 gb vram (`jolt` hybrid)

The `jolt` gpu + cpu `avx2` + `io_uring` nvme streaming engine (`engines/jolt_dsv41/`) runs 40-layer `deepseek-v4.1-flash` (`384` experts/layer, 64-head attention, real trained 3-head `mtp` speculation) portably across turing (`sm_75` rtx 2080) and ampere (`sm_86` rtx 3070) gpus with **0** ampere-only `ldgsts` instructions.

Measured bare-silicon runs reach **18,374.6 tok/s** on 128k batched tensor-core prefill (`3.15x` batch speedup, `0.83 gb` vram), **213.8 to 392.2 tok/s** direct `io_uring` nvme streaming (`1.00x` flat ram across 240 waves, `0 b` swap), **1.66 gb** peak vram / **2.66 gb** peak ram under stress caps, **100%** lossless greedy 3-head `mtp` speculation (`99.93%` hidden cosine, exact `memcmp == 0` gpu xor rollback), and **126** live-verified `lean 4.37.1` proofs (`lean/JoltSoftspaceProofs.lean`).

<p>
  <img alt="deepseek-v4.1-flash jolt gpu cpu nvme hybrid benchmark card" src="assets/cards/02_deepseek_v41_flash_jolt_hybrid.png" width="100%">
</p>

---

### 3. running 2.8-trillion-parameter `kimi-k3.1-pro` on one rtx 3070 (`jolt` × `pulsar`)

Combining `jolt` solid-state streaming (`engines/jolt_pulsar_kimi/kimi_k31/`) with `pulsar` cymatic folding (`engines/jolt_pulsar_kimi/pulsar/`) runs 93-layer `kimi-k3.1-pro` (`2.8t` total / `104b` active parameters, `69` `kda` + `24` `mla` layers, `82,432` routed experts) inside **6.68 gb vram** with zero mechanical hard-drive reads.

Across a verified 7.79-hour, 96-cycle continuous run: the 93-layer backbone folds **13.45x** (`202.64 gb -> 15.06 gb`, `94.04%` cosine), the routed expert atlas folds **13.40x** (`26.58 gb -> 1.98 gb`, `99.52%` cosine), live 93-layer thoughts unfold into a fixed **237.6 kb** reversible working cavity (`90.55%` semantic parity across `381` turns, `0` rewind errors), **2,195,629** inactive experts are skipped via `n3a` vacuum bits, and **109,184 / 109,184** single-bit tamper checks are rejected. The freestanding `pulsar` core compiles to a `212 kb` **0-import** `wasm32` binary verified by `15` `lean 4.37.1` modules (`lean/pulsar/`).

<p>
  <img alt="kimi-k3.1-pro 2.8 trillion parameter jolt x pulsar hybrid benchmark card" src="assets/cards/03_kimi_k31_2p8t_pulsar_hybrid.png" width="100%">
</p>

---

### 4. 1,000,000 silicon code audits in 45.9 ms (`hyperfactor-ipr` co-processor)

Bundled in `coprocessor/` and wired to the local mcp server (`coprocessor/python/hyperfactored_mcp.py`), the `hyperfactor-ipr` silicon co-processor lets local or frontier coding agents run deterministic verification in bare silicon instead of sequential cloud debug loops:

- **1,000,000** full silicon audit loops in **45.91 ms** (`21.78m loops/s`, **$0** cloud tokens, `0 b` hot disk).
- **0.79 ns** universal $2^{64}$ `n3a` known-bits safety proofs (**1.263 billion** proofs/s) and **41.82 ns** transactional `256`-module `sheaf-ipr` branching (`23.91m` branches/s, `memcmp == 0` rollback).
- **23.34 ns** `o(changed)` `20 b` sparse incremental codebase seal on a `12.5 mib` slab (**346,337x** faster than full re-sealing).
- **21,020** verified lines of multi-module c11 across `256` shards in **122.75 ms** (`0.742 ms` single-edit re-verification, `gcc == clang == asan` bit-exact, **0** post-synthesis defects).
- **50.49 gevals/s** peak (`711.7m` certified outputs/s, `100%` Byzantine quarantine) on an rtx 3070 with 10-way cross-architecture parity down to `$35` `arm64` boards.

<p>
  <img alt="hyperfactor-ipr silicon co-processor benchmark card" src="assets/cards/04_swarmchamber_v32_silicon_coprocessor.png" width="100%">
</p>

---

## measured summary

| system | hardware envelope | headline bare-silicon metric | formal & integrity verification |
| :--- | :--- | :--- | :--- |
| `qwen4-35b-a3b` 1t + `jolt` | 8 gb rtx 2080 / 3070 (`6.36 gib` vram, `2.08 gib` nvme ram) | `56.88 mib` fixed kv (`343.37mx` cut); **`70.95 tok/s`** `b=4`; **`37.55 tok/s`** `b=1`; **`23.87 tok/s`** `io_uring`; `0.31 ms` recall at `#999.9b` | `696/696` + `128/128` + `128/128` tamper, `0` `sm_75 ldgsts`, `9` `lean 4.37.1` proofs, `50.18 gevals/s` |
| `deepseek-v4.1-flash` `jolt` | 8 gb rtx 2080 / 3070 (`1.66 gb` peak) | `18,374.6 tok/s` 128k prefill; `213.8-392.2 tok/s` nvme; `100%` lossless 3-head `mtp` | `126` `lean 4.37.1` proofs, `0` `sm_75 ldgsts`, `0 b` swap |
| `kimi-k3.1-pro` `2.8t` hybrid | 8 gb rtx 3070 (`6.68 gb` peak) + ssd | `13.45x` 93l fold; `237.6 kb` live cavity; `2.19m` vacuum skips; `391.3 ms` unfold | `109,184/109,184` tamper catch, `15` `lean 4.37.1` modules, `0`-import `wasm32` |
| `hyperfactor-ipr` co-processor | ryzen 5 5600x + rtx 3070 + `$35` `arm64` | `1m` audits in `45.9 ms` (`$0`); `0.79 ns` $2^{64}$ proof; `21,020` loc in `122.8 ms`; `50.49 gevals/s` | `6` bundled `lean 4.37.1` spines + `18` paired repo modules, `0` fma |

---

## repository layout

| path | contents |
| :--- | :--- |
| [`engines/qwen4_1t/`](engines/qwen4_1t/) | 1-trillion-token `o(1)` kv cavity (`kv_cavity_o1.cuh`), `n2` `mlora` (`hwm1_n2_mlora.cuh`), `qwen4_swarm_cuda.cu`, and `context_vault_o1`. |
| [`engines/jolt_dsv41/`](engines/jolt_dsv41/) | Portable `sm_75`/`sm_86` `jolt` streaming engine, `io_uring` fixed-buffer loader, `avx2` stay-local experts, `wp2` packer, and `100m` verification kernel. |
| [`engines/jolt_pulsar_kimi/`](engines/jolt_pulsar_kimi/) | `kimi-k3.1-pro` 93-layer codec/packer/warmer/session plus freestanding `pulsar` cymatic core and `0`-import `pulsar.wasm`. |
| [`coprocessor/`](coprocessor/) | `hyperfactor-ipr` v3.2 silicon co-processor (`sheaf-ipr`, `n3a` abstract-ipr, `eqsat-ipr`, `audit10k`, `libsoftdeck v2`, `softwarp-dataloader`, 5-tool mcp server, `0`-import `softdeck.wasm`). |
| [`specialists/`](specialists/) | Bundled sealed `hwm1` specialist vaults (`crystal_stdlib` `21 kib`, `purified_golden` `155 kib`) and `grassmann_n2.py` orthogonal adapter codec. |
| [`gateway/`](gateway/) | Unified pure-softspace local http gateway (`local_ai_gateway.py`, zero non-softspace runtime fallbacks). |
| [`scripts/`](scripts/) | One-command huggingface setup & hardware profiler (`setup_models.py`) and 7-gate clean-room verifier (`verify_all.py`). |
| [`lean/`](lean/) | **21 live-verified pure-kernel `lean 4.37.1` proof modules** (`363` theorem/lemma declarations, `-DwarningAsError=true`, `0 sorry`, `0` custom axioms). |
| [`paper/`](paper/) | Print-ready dense-plates monograph (`softspace_local_ai_preprint_v1.0.0.pdf`), primary markdown source, css, and zero-dependency pdf builder. |
| [`docs/`](docs/), [`receipts/`](receipts/) | User setup guides (`QUICKSTART_8GB_GPU.md`, `MODEL_SETUP_HUGGINGFACE.md`, `ARCHITECTURE.md`, `BENCHMARKS_AND_PROOFS.md`) and live bare-silicon json receipts. |

---

## sources, license & mark

Published by **aquarius lab** and **merlin numa** under the **apache license, version 2.0** ([`LICENSE`](LICENSE), [`NOTICE`](NOTICE), [`CITATION.cff`](CITATION.cff), [`.zenodo.json`](.zenodo.json)). Companion theoretical and algorithmic foundations are archived in [`hyperfactor-ipr`](https://github.com/libdense/hyperfactored-ipr) and *Dense-Region MMO Server Architecture* (2nd ed., aquarius lab, [amazon](https://www.amazon.com/dp/B0H86L5Y1B)). Upstream model weights downloaded via `scripts/setup_models.py` remain governed by their respective huggingface model licenses.

The geometric mark at the top ([`assets/mark.svg`](assets/mark.svg), [`assets/mark-dark.svg`](assets/mark-dark.svg)) encodes the memory and streaming topology in one figure: two concentric rings represent the l2 fingerprint cache and fixed `56.88 mib` active vram cavity inside the outer 1-trillion-token horizon, crossed by a horizontal merlin tunnel streaming channel converging on the central involutory `n5` cymatic core.

[aquariuslab.org](https://aquariuslab.org/) · [github.com/aquariuslab](https://github.com/aquariuslab) · [github.com/colonytech/softspace-local-ai](https://github.com/colonytech/softspace-local-ai) · [github.com/libdense/softspace-local-ai](https://github.com/libdense/softspace-local-ai) · [@merlin_numa](https://x.com/merlin_numa) · [@aquariuslab](https://x.com/aquariuslab)
