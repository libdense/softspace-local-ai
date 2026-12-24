# draft openevals local-llm-leaderboard evaluation request (unsent)

> status: **draft only (unsent)**. held locally pending user review and explicit publication sign-off before opening any external huggingface discussion or pull request.

## strict openevals compliance ("same harness, same budget")

- all leaderboard evaluations run with `--strict-openevals` enabled by default in `scripts/serve_softspace_dsv41.sh`.
- under `--strict-openevals`: `0` server-side prompt injection, `0` shadow sandbox execution, `0` hidden retries, `0` undisclosed multi-branching (`branches=1`), exact `usage` reporting, and `1` forward pass per Pi 1.10.0 turn.
- local multi-branch pulsar/vault features remain strictly opt-in outside openevals mode.

## model and runtime submission

- **model id (`MODEL_ID`):** `dsv41-softspace-shadow`
- **harness / provider (`PROVIDER`):** `jolt` (replaces `ollama`)
- **display name:** `dsv41-softspace-shadow (pure-softspace jolt + pbit x pulsar mixed-lattice)`
- **naming note:** `-shadow` denotes offline pure-softspace fp32 `n4` shadow-master weight baking only; under `--strict-openevals`, server-side shadow sandbox execution is disabled (`0` hidden retries, `1` forward pass per turn).
- **base checkpoint:** `deepseek-ai/DeepSeek-V4.1-Flash` (40 layers, 384 routed experts, 6 active per token, 129,280 vocab, `262,144` context)
- **runtime:** pure-softspace `jolt` (`bin/dsv41_gpu_session`, portable `sm_75`/`sm_86` + `compute_86` ptx for `sm_90` h200 and `sm_120` rtx pro 6000, `SM75_LDGSTS=0`, zero ollama/vllm/llama.cpp/pytorch)
- **memory footprint & scaling:**
  - `<= 6.59 GiB` peak vram on an 8 gb consumer gpu (`6,583.9 MiB` engine vram, `8` hot `mxfp4` vram slots, `0 B` swap)
  - auto-scales up to `6,144` hot expert vram slots on 96 gb rtx pro 6000 / 141 gb h200 cloud gpus
  - `pbit x pulsar` mixed-lattice salience folding (`15,424 B <= 16 KiB l1d` `hwm1` routing table) compresses `275.4 GiB -> 89.38 GiB` (`3.081x`, fitting 100% inside a single 96 gb rtx pro 6000 with `> 6 GiB` kv headroom and 100% inside 125.7 GiB host ram)
- **harness compatibility:** `pi 1.10.0` / `harbor-hf-jobs` via `scripts/serve_softspace_dsv41.sh` (`PORT=8080`, `SERVE_EXPOSED=1 -> MODEL_RELAY_UPSTREAM`, `/apply-template`, `LLAMA_BENCH=1 -> probe_chat.py`, `run_benchmark.sh "$@"`)

## local verification summary

- **strict gateway & live probe (`receipts/wave_p1_dsv41_probe_chat.json`):** `engine_vram_mib = 6,583.9 <= 6,800`, `context_length = 262,144`, `/apply-template` exact official deepseek-v4.1-flash format (`Reasoning Effort: 75`), live coherent turn 1, `0` `<think>` leaks in `content`.
- **`pbit x pulsar` zero-lut lattice certification (`receipts/wave_p2_pbit_pulsar_lattice_gpu.json` & `receipts/wave_p2_real_dsv41_weight_codec.json`):** `0.529 ms` gpu (`20.684 Gevals/s`), `0 B` gpu stack/spills, `SM75_LDGSTS=0`, `SM75_FMA=0`, `SM86_FMA=0`, `256/256` hwm1 bus tamper, `128/128` imp-9 tamper, `64/64` hutter `2x` mdl reject, `0.992318 -> 0.992464` cosine lift on `524,288` real bf16 deepseek weights (`0.1999%` outlier rate).
- **lean 4.37.1 formal spine:** `lean/Dsv41LeaderboardProofs.lean` + `lean/WavesP1P2Proofs.lean` (`100%` pass under `make lean`, `0 sorry`, `0` custom axioms, `0 native_decide`).
- **oracle audit:** `SoftspaceOracle v6 --strict-zero-lut` `100%` pass (`purity=1.0`, `v=[]`, `bn=[]`).
