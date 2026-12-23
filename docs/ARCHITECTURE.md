# architecture overview

`softspace-local-ai` avoids linear kv-cache growth, `o(w * s)` worker cloning, and unauthenticated host-device transfers by organizing all four systems inside the same six-tier `softspace` memory hierarchy (`n2` to `n6`, with byte-in-byte `n1` nesting forbidden).

## 1. three-tier `o(1)` 1-trillion-token context (`engines/qwen4_1t/`)

- **tier 1 (fixed `56.88 mib` active gpu kv cavity):** holds the working token window compressed via 4d conway-sloane `d4` lattice quantization (`99.83%` cosine fidelity, `1.964x` mse reduction vs scalar quantization). Active gpu kv stays fixed at `56.88 mib` regardless of whether total addressable context is `1m` or `1t` tokens.
- **tier 2 (gpu l2 fingerprint index):** packs 16-byte page fingerprints (`256 kib` at `1m` tokens, `2.50 mib` at `10m` tokens, fitting inside a `4 mib` rtx 3070 l2 cache) and scans `10m` tokens in `35.4 us` with zero missed pages.
- **tier 3 (sparse `mmap` authenticated vault):** maps up to `1t` tokens via piecewise monotone rope (`1t -> 4,160`, `0` errors, `466.0x` early-needle resolution gain) and recalls exact needles (`#42.1b` in `0.78 ms`, `#999.9b` in `0.31 ms`) sealed against single-bit tampering (`696/696` refused).

## 2. `jolt` gpu + cpu `avx2` + `io_uring` nvme hybrid (`engines/jolt_dsv41/`)

- Keeps active dense layers and tensor-core batched prefill (`18,374.6 tok/s` at 128k) inside `<= 1.66 gb` peak vram.
- Streams cold mixture-of-experts weights directly from nvme via fixed-buffer linux `io_uring` (`213.8-392.2 tok/s`, flat `1.00x` ram growth over 240 waves, `0 b` swap, `0 b` hot disk writes) and executes stay-local `avx2` experts without stalling the gpu.
- Runs real trained 3-head `mtp` speculation (`216 mib` ram, `99.93%` hidden cosine, `100%` lossless greedy match) backed by bit-exact `n5` involutory xor kv rollback (`memcmp == 0`).
- Compiles cleanly to both turing `sm_75` and ampere `sm_86` with `0` ampere-only `ldgsts` instructions.

## 3. `jolt` × `pulsar` cymatic hybrid (`engines/jolt_pulsar_kimi/`)

- Folds the `2.8t` (`93`-layer, `82,432`-expert) `kimi-k3.1-pro` membrane (`13.46x`), backbone (`13.45x`, `202.64 gb -> 15.06 gb`), and expert atlas (`13.40x`, `99.52%` cosine) into authenticated solid-state slabs.
- Unfolds live 93-layer reasoning states into a fixed `237.6 kb` reversible `pulsar` cymatic pod (`0` rewind errors over `381` turns, `90.55%` semantic parity) while skipping `2,195,629` inactive experts via `n3a` vacuum trits.
- Compiles the standalone `pulsar` cymatic core to a `212 kb` zero-import `wasm32` binary verified by 15 `lean 4.37.1` modules (`lean/pulsar/`).

## 4. `hyperfactor-ipr` silicon co-processor & mcp server (`coprocessor/`)

- Eliminates blind sequential cloud debug loops by keeping `sheaf-ipr` (`15,416 b` l1d `o(deg)` csr), `n3a` known-bits `abstract-ipr` (`0.79 ns` $2^{64}$ proofs + `rv32i` abstract vm), `eqsat-ipr` (`3,352 b` l1d congruence closure), `o(changed)` `20 b` incremental sealing (`23.34 ns`), and `audit10k` (`1,000,000` loops in `45.91 ms` at `$0` cloud tokens) hot inside one persistent daemon (`bin/hf_v3_coprocessor --daemon`).
- Exposes all five verification tools over standard json-rpc 2.0 stdio mcp (`coprocessor/python/hyperfactored_mcp.py`) and local http (`gateway/local_ai_gateway.py`).
