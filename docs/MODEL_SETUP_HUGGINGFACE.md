# downloading and configuring frontier models from huggingface

Bundled `hwm1` specialist vaults (`specialists/vaults/`) ship inside this repository and work with zero downloads. Large upstream base weights (`qwen4-35b-a3b`, `deepseek-v4.1-flash`, and `kimi-k3.1-pro`) are fetched from huggingface into a local directory you choose and converted into authenticated `softspace` slabs.

## 1. inspect local hardware

```sh
python3 scripts/setup_models.py --detect-hw
python3 scripts/setup_models.py --list
```

The hardware profiler reports your gpu name, vram, compute capability (`sm_75` / `sm_86`+), system ram, cpu cores, linux `io_uring` support, and available nvme space.

## 2. install huggingface cli (only needed for large downloads)

```sh
pip install -U huggingface_hub
```

If a target repository is gated, export your token in your shell (never commit tokens to the repository):

```sh
export HF_TOKEN="hf_..."
```

## 3. model footprints & setup commands

| model profile | default huggingface repo | disk needed | min vram | min ram | command |
| :--- | :--- | ---: | ---: | ---: | :--- |
| `starter-specialists` | bundled (`0 b`) | `< 1 mb` | `0 gb` | `1 gb` | `python3 scripts/setup_models.py --model starter-specialists` |
| `qwen4-35b-a3b` | `Qwen/Qwen4-35B-A3B` | `~72 gb` | `8 gb` | `36 gb` | `python3 scripts/setup_models.py --model qwen4-35b-a3b --models-dir /nvme/models` |
| `deepseek-v4.1-flash` | `deepseek-ai/DeepSeek-V4.1-Flash` | `~220 gb` | `8 gb` | `16 gb` | `python3 scripts/setup_models.py --model deepseek-v4.1-flash --models-dir /nvme/models` |
| `kimi-k3.1-pro` | `moonshotai/Kimi-K3.1-Pro` | `~1.55 tb` | `8 gb` | `48 gb` | `python3 scripts/setup_models.py --model kimi-k3.1-pro --models-dir /nvme/models` |

Pass `--dry-run` to preview the exact download command and target directory before fetching any bytes. Pass `--hf-repo <org/repo>` if you maintain a custom mirror or fine-tune.

## 4. packing and serving

Once downloaded, `setup_models.py` writes `config/models.local.json` (git-ignored) and points the native engines at your chosen directory:

- **`qwen4-35b-a3b` (1-trillion-token `o(1)` context):**
  ```sh
  SOFTSPACE_QWEN4_DIR=/nvme/models/qwen4-35b-a3b ./bin/qwen4_swarm_cuda --kv-d4 --serve
  ```
- **`deepseek-v4.1-flash` (`jolt` `io_uring` nvme hybrid):**
  Build the `wp2` nvme streaming slab with `engines/jolt_dsv41/dsv41_warmpack2.c` and run on any 8 gb rtx 2080 (`sm_75`) or rtx 3070 (`sm_86`) with `0 b` swap.
- **`kimi-k3.1-pro` (`2.8t` `jolt` × `pulsar` hybrid):**
  Requires solid-state nvme/ssd storage (zero mechanical hdd reads). Pack with `./bin/kimi_k31_packer`, transcode with `./bin/kimi_k31_p1_transcoder`, warm with `./bin/kimi_k31_nvme_warmer`, and run `./bin/kimi_k31_session`.
