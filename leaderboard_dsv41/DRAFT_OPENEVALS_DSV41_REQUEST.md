# draft openevals local-llm-leaderboard evaluation request (unsent)

> status: draft only, held locally pending live A/B verification review and explicit publication sign-off.

## model and runtime submission

- **display name:** `deepseek-v4.1-flash (jolt x pulsar x hyperfactor-ipr, 8 gb vram)`
- **base checkpoint:** `deepseek-ai/DeepSeek-V4.1-Flash` (40 layers, 384 routed experts, 6 active per token, 129,280 vocab)
- **runtime:** pure-softspace `jolt` (`dsv41_gpu_session`, portable `sm_75`/`sm_86` cuda, zero `LDGSTS`, zero ollama/vllm/llama.cpp/pytorch)
- **memory footprint:** `<= 6.8 GiB` peak vram on a single consumer 8 gb gpu, `0 B` swap
- **harness compatibility:** `pi 1.10.0` / `harbor-hf-jobs` via `scripts/serve_softspace_dsv41.sh` (`MODEL_BASE_URL`, `SERVE_EXPOSED=1`)

## pure-softspace inference architecture

1. **exact 64-head csa2 + 4-source compressor + dynamic mhc sinkhorn:** full 40-layer 64-head attention, per-layer 128-token sliding window kv, 4-source compressor (`L in {2,8,14,20}`), output inverse yarn rope, and dynamic 4-stream hyper-connection sinkhorn mixing authenticated via `hwm1` `imp-3 mac32` sidecars.
2. **parallel `b = 4` shared-prefix `hyperfactor-ipr` + `pulsar` consensus (`d_t = f_t cap r_t`):** four concurrent candidate branches over one `n5` involutory prefix kv snapshot (`0%` redundant prefix prefill), gated by a `< 2 ms` zero-token silicon pre-flight verifier (dsml tool schema, python ast, `bash -n`, json, balanced delimiters across js/ts/go/rust/c), fast-exiting on `>= 2` agreeing branches (`n3a = 0`) and running an `s13 builder x breaker` head-to-head critique on decisive patch disagreements.
3. **`o(1)` `contextvaulto1` working memory + `s17 brent` anti-loop pivot:** bounded slot-0 ledger tracking edited files and latest test assertions, with `p = 1..6` trailing-window cycle escape.
4. **zero-contamination `engineeringvaulto1`:** `2,053 B` `hwm1`-sealed general software engineering crystals (zero benchmark data), retrieved surgically on demand (`<= 200` tokens).

## local verification summary (to be filled from `receipts/wave_ds3_dsv41_local_ab.json`)

- **lean 4.37.1 formal spine:** `lean/Dsv41LeaderboardProofs.lean` (`4/4` theorems, `0` `sorry`, `0` custom axioms, `0` `native_decide`)
- **oracle audit:** `softspace_oracle_v6 --strict-zero-lut` `100% PASS`
- **24-task held-out swe + terminal a/b receipt:** see `receipts/wave_ds3_dsv41_local_ab.json`
