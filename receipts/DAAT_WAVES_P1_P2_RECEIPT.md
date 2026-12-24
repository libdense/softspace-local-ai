# daat receipt: campaign 1 (waves p1 + p2)

scope: strict openevals compliance, forward-portable `compute_86` ptx (`sm_90` h200 / `sm_120` rtx pro 6000), upstream `NielsRogge/harbor-hf-jobs/scripts/probe_chat.py` verification, and zero-lut `pbit x pulsar` conway-sloane $e_8$ voronoi + pre-hadamard sparse-outlier mixed-lattice weight compression across `softspace-local-ai` and `qwen4-35b-a3b-softspace-1t`.

## 1. executive gate verdict

| gate | result | verified evidence |
| :--- | :--- | :--- |
| lean `4.37.1` formal spine | pass (`0 sorry`, `0` custom axioms, `0 native_decide`) | `softspace-local-ai/lean/WavesP1P2Proofs.lean` (`5/5` theorems) + full `make lean` in both repos (`37/37` in `qwen4`, full suite in `softspace-local-ai`) |
| `SoftspaceOracle v6 --strict-zero-lut` | pass (`100%`, `purity=1.0`, `v=[]`, `bn=[]`) | all new and modified c11, cuda, lean, and python files audited |
| cuda forward-portability (`compute_86` ptx) | pass (`SM75_LDGSTS=0`, `0` fma on lattice kernel) | `dsv41_gpu_session`, `qwen4_swarm_cuda`, `qwen4_jolt_sc100m_sm75_sm86`, `sc_boundary_fuzzer_sm75_sm86`, `test_pulsar_pbit_lattice_sm75_sm86` |
| wave p1 upstream `probe_chat.py` (qwen4 strict) | pass (`4/4` turns, `6,510 MiB <= 6,800 MiB`) | `qwen4-35b-a3b-softspace-1t/receipts/wave_p1_qwen4_probe_chat.json` (`132.5 s`, `all_turns_parse: true`, `zero_think_tag_in_content: true`, `total_cjk_leaks: 0`) |
| wave p1 strict live probe (deepseek-v4.1-flash) | pass (`6,583.9 MiB <= 6,800 MiB`, `8` vram slots) | `softspace-local-ai/receipts/wave_p1_dsv41_probe_chat.json` (`/apply-template ok`, `ctx=262144`, live turn 1 coherent `493.5 s`, `0` think leaks; fixed `6,812.2 -> 6,583.9 MiB` vram cap) |
| wave p2 gpu `pbit x pulsar` lattice certifier | pass (`0.529 ms` gpu, `20.684 Gevals/s`) | `softspace-local-ai/receipts/wave_p2_pbit_pulsar_lattice_gpu.json` (`0 B` gpu stack/spills, `36` regs `sm_86`, `SM75_FMA=0`, `SM86_FMA=0`, `256/256` hwm1, `128/128` imp-9, `64/64` mdl reject, `0 B` hot disk) |
| wave p2 3-way cpu parity (`gcc == clang == asan`) | pass (`exact match`) | `test_pulsar_pbit_cpu_ref`: `128/128` imp-9 tamper, `64/64` mdl reject, `0.99671 -> 0.99900` outlier cosine lift |
| wave p2 real safetensor weights & sidecar packer | pass (`0.993620` qwen4 / `0.992464` dsv41) | `524,288` real bf16 weights each (`0.2151%` / `0.1999%` outlier rate); sidecar `65,536 B -> 13,128 B` (`4.992x` vs bf16, `128/128` imp-9 tamper) |
| wave p2 `15,424 B` l1d salience tables | pass (`fits 1x 96 gb rtx pro 6000`) | qwen4 `36.0 -> 14.60 GiB` (`2.466x`); deepseek-v4.1-flash `275.4 -> 89.38 GiB` (`3.081x`, `> 6 GiB` kv headroom on 96 gb gpu) |

## 2. silicon laws, split timing & conservation accounting

- `test_pulsar_pbit_lattice_sm75_sm86` (`262,144` x `32`-weight blocks = `8,388,608` weights, fused cuda graph, warp-butterfly `H_32` + 8-lane sub-warp $e_8$ voronoi):
  - `T_hot_GPU_ms = 0.529 ms`, `T_hot_wall_ms = 2.448 ms`, `throughput_gevals_s = 20.684`, `total_evals = 10,944,512`.
  - exact candidate conservation: `196,608` clean + `49,152` `pbit` outlier-rescued + `16,384` quarantined byzantine nc = `262,144` (`merlin_warp_skips = 196,608`, `gpu_mean_certified_cosine = 0.99465`).
  - hard zeros: `hot_disk_write_bytes_delta = 0`, `h2d_law_upload_bytes = 0`, `gpu_stack_frame_bytes = 0`, `gpu_spill_bytes = 0`, `SM75_LDGSTS = 0`, `SM75_FMA = 0`, `SM86_FMA = 0`.
  - hutter `2x` mdl law: `64/64` dummy uncoupled expansions rejected (`bits_saved == 0, delta_bits > 0`).

## 3. strict openevals compliance boundary

- both `serve_softspace_qwen4.sh` and `serve_softspace_dsv41.sh` now mirror `NielsRogge/harbor-hf-jobs/scripts/serve_{llama,vllm,tabby}.sh` (`PORT=8080`, `SERVE_EXPOSED=1 -> HOST=0.0.0.0 + MODEL_RELAY_UPSTREAM`, `LLAMA_BENCH=1 -> probe_chat.py`, `run_benchmark.sh "$@"`, auto vram scaling for `8 GB` vs `96-141 GB` gpus, `--strict-openevals` default on).
- under `--strict-openevals`, server-side prompt injection, shadow sandbox compilation, hidden retries, and undisclosed multi-branching are provably disabled (`p1_strict_openevals_zero_harness_mutation` in `WavesP1P2Proofs.lean`), while full pulsar/shadow/vault local agent mode remains opt-in behind explicit flags.
- push gate: commits are staged locally only; no `git push`, `hf upload`, or external pr/discussion submission has been executed.
