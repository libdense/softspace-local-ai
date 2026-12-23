# quickstart on an 8 gb gpu (or cpu-only host)

This guide takes you from a fresh clone to running the bundled specialist vaults, the `hyperfactor-ipr` silicon co-processor, `pulsar` `wasm32`, and live cuda bare-silicon self-tests in under two minutes.

## 1. prerequisites

- **Required (CPU / co-processor / specialist vaults):** `gcc` or `clang` (`c11`), `make`, `python 3.10+`. Zero third-party python packages are needed.
- **Optional GPU engines:** `cuda` toolkit (`nvcc`, `sm_75` rtx 2080 or `sm_86` rtx 3070+ with 8 gb vram).
- **Optional WebAssembly & formal proofs:** `clang --target=wasm32`, `node.js 20+`, and `lean 4.37.1`.

## 2. build and run out-of-the-box tests (`0 b` model download)

```sh
git clone https://github.com/libdense/softspace-local-ai.git
cd softspace-local-ai

# build all c11 engines, pulsar cymatic core, and hyperfactor-ipr co-processor
make cpu
make test

# configure bundled hwm1 specialist vaults (178.8 kb, zero downloads)
python3 -B -O scripts/setup_models.py --model starter-specialists
```

## 3. run bare-silicon gpu self-tests (8 gb rtx 2080 / 3070+)

```sh
make cuda
./bin/qwen4_swarm_cuda --self-test
./bin/test_hwm1_n2_mlora
./bin/dsv41_swarmchamber_100m_sm75_sm86
./bin/hyperfactored_v3_f1_f5_sm86
```

Each self-test executes directly on-device with zero external model files required and verifies `56.88 mib` fixed `o(1)` kv memory, `10m`-token l2 fingerprint scanning, `128/128` tamper refusal, `0 b` hot disk writes, and bit-exact cpu/gpu parity.

## 4. start the local pure-softspace gateway

```sh
python3 -B -O gateway/local_ai_gateway.py --host 127.0.0.1 --port 8080
```

Query health or run `10,000` silicon audit loops over http:

```sh
curl -s http://127.0.0.1:8080/health
curl -s -X POST http://127.0.0.1:8080/v1/coprocessor/audit10k \
  -H 'Content-Type: application/json' -d '{"loops": 10000}'
```

To connect a coding agent directly to the 5-tool json-rpc 2.0 stdio mcp server:

```sh
python3 -B -O coprocessor/python/hyperfactored_mcp.py
```
