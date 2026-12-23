# da'at gate-2 certification receipt - deepseek-v4.1-flash zenith-85 v4 (`waves ds-s1..s6`)

- **repository:** `softspace-local-ai` (`libdense`)
- **target entry:** single-model `openevals/local-llm-leaderboard` contender (`deepseek-v4.1-flash-softspace`, pure-softspace `c11` + portable `sm_75`/`sm_86` cuda + `jolt` `mhc`/`csa2`/`mxfp4` + `pulsar` `ipr`, zero external inference runtime fallbacks)
- **status:** `VERIFIED` (exact coherence, `49.09x` warm ram prefill speedup, `2.22x` lockstep `b=4` speedup, `22/22` lean `4.37.1` theorems PASS, `100%` `SoftspaceOracle v6` PASS on v4 gateway & harness upgrades)

---

## 1. verified bare-silicon engine & weapon receipts (rtx 3070 8 gb `sm_86`)

- **engine configuration (`bin/dsv41_gpu_session`):** `40` layers, `csa2_sidecar = true`, `mhc_fn = true`, `mha64 = true`, `mha4_vram_layers = 40` (`100%` vram-pinned vectorized `q4 mha64`), `mxfp4_exact = true`, `cpu_cold_mxfp4 = true` (`5`-core pinned avx2, `cpu_fma = 0`, `sm_75 ldgsts = 0`), `vram_used_mib = 6,547.9..6,559.8` at boot.
- **exact coherence parity (`w0` + `receipts/wave_w4_dsv41_zenith_v4.json`):**
  - `france_cold`: `'The capital of France is Paris.'` (`pf_ms = 549,850.93`, `dec_ms = 157,640.68` on `73 mb/s` usb hdd).
  - `france_warm`: `'The capital of France is Paris.'` (`pf_ms = 11,200.75`, `dec_ms = 14,441.51`, `misses = 25` -> **`49.09x` prefill speedup** and **`10.92x` decode speedup** when ram-cached).
  - `math_17x23`: `'391'`.
  - `coding_fix`: `'Change the loop condition to \`while lo <= hi:\` so the final remaining element is checked.'`
- **lockstep `b=4` shared-weight ipr decode (`receipts/wave_w4_dsv41_zenith_v4.json`):**
  - `b=1` (`20` tok): `0.132 tok/s` (`4,615` cold usb-hdd misses under `--ram-lru 1536`).
  - `b=4` (`78` tok): `0.293 tok/s` (**`2.22x` aggregate speedup**, `dedup_expert_ratio = 1.617`, `swap_kb = 0`).
- **zenith-85 v4 harbor & evaluation upgrades (`gateway/dsv41_openai_harbor_server.py`, `leaderboard_dsv41/eval_dsv41_local_ab.py`, `leaderboard_dsv41/run_dsv41_w4_verify.py`):**
  - added surgical `edit_file` + `pi 1.10.0` tool aliases (`read`/`write`/`edit`/`bash`), `z1` premature-stop guard (`z1_blocks_premature_stop = true`, `z1_allows_verified_stop = true`), `edit_file_preflight_valid = true`, and `s4` turn-0 coalesced workspace context.
  - `leaderboard_dsv41/shadow_sandbox_v1.py`: `5/5` isolated multi-language syntax/path-confinement checks PASS (`0.02 s`).
- **formal & static gates:**
  - `make lean`: **`22/22`** pure-kernel lean `4.37.1` proof modules PASS (`0 sorry`, `0` custom axioms, `0 native_decide`, including `6/6` theorems in `lean/Dsv41LeaderboardProofs.lean`).
  - `softspaceoracle v6 --strict-zero-lut`: **3/3 `PASS`** (`purity=1.0`, `v=[]`, `bn=[]`) across `dsv41_openai_harbor_server.py`, `eval_dsv41_local_ab.py`, and `run_dsv41_w4_verify.py`.

---

## 2. documented hardware scope boundary (usb hdd vs nvme / cloud leaderboard runner)

- on desktop3070, the `478 gb` `deepseek-v4.1-flash` safetensors archive resides on a spinning `73 mb/s` usb hdd (`18.80 mb` per `mxfp4` expert), so cold expert misses serialize at `~0.25 s/expert`. on a gen4 nvme ssd (`7 gb/s`) or an `openevals` `96 gb` rtx pro 6000 / `141 gb` h200 host, cold misses accelerate by `~95x` (or fit in vram/ram), unlocking full 24-task `eval_dsv41_local_ab.py` execution in minutes.
- single-model compliance strictly preserved; no `git push` or external `openevals` submission executed without explicit user sign-off.
