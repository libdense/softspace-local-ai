#!/usr/bin/env bash
# Drop-in harbor-hf-jobs / OpenEvals serve script for DeepSeek-V4.1-Flash
# Pure-Softspace Jolt + Pulsar x HyperFactored-IPR (zero Ollama/vLLM/llama.cpp).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

BINARY="${DSV41_BINARY:-${REPO_ROOT}/bin/dsv41_gpu_session}"
MODEL_DIR="${DSV41_MODEL_DIR:-}"
WP2_PATH="${DSV41_WP2_PATH:-}"
MHA64_SIDECAR="${DSV41_MHA64_SIDECAR:-}"
MHA64_Q4_SIDECAR="${DSV41_MHA64_Q4_SIDECAR:-}"
CSA2_SIDECAR="${DSV41_CSA2_SIDECAR:-}"
MXFP4_INDEX="${DSV41_MXFP4_INDEX:-}"
CPU_COLD_MXFP4="${DSV41_CPU_COLD_MXFP4:-1}"
VRAM_MXFP4_SLOTS="${DSV41_VRAM_MXFP4_SLOTS:--1}"
ENTROPY_THRESH="${DSV41_ENTROPY_THRESH:-0.75}"
ENABLE_MTP3="${DSV41_MTP3:-0}"
RAM_LRU="${DSV41_RAM_LRU:-2048}"
BRANCHES="${DSV41_IPR_BRANCHES:-4}"
HOST="${SERVE_HOST:-127.0.0.1}"
PORT="${SERVE_PORT:-8081}"
MODEL_ID="${DSV41_MODEL_ID:-deepseek-v4.1-flash-softspace-jolt}"

if [[ "${SERVE_EXPOSED:-0}" == "1" ]]; then
  HOST="0.0.0.0"
fi

if [[ -z "${MODEL_DIR}" || -z "${WP2_PATH}" || -z "${CSA2_SIDECAR}" || ( -z "${MHA64_Q4_SIDECAR}" && -z "${MHA64_SIDECAR}" ) ]]; then
  echo "ERROR: Set DSV41_MODEL_DIR, DSV41_WP2_PATH, DSV41_CSA2_SIDECAR, and DSV41_MHA64_Q4_SIDECAR (or DSV41_MHA64_SIDECAR)" >&2
  exit 2
fi

export MODEL_BASE_URL="http://${HOST}:${PORT}/v1"

ARGS=(
  --binary "${BINARY}"
  --model-dir "${MODEL_DIR}"
  --wp2 "${WP2_PATH}"
  --csa2-sidecar "${CSA2_SIDECAR}"
  --ram-lru "${RAM_LRU}"
  --branches "${BRANCHES}"
  --vram-mxfp4-slots "${VRAM_MXFP4_SLOTS}"
  --entropy-thresh "${ENTROPY_THRESH}"
  --host "${HOST}"
  --port "${PORT}"
  --model-id "${MODEL_ID}"
)
if [[ -n "${MHA64_Q4_SIDECAR}" ]]; then
  ARGS+=(--mha64-q4-sidecar "${MHA64_Q4_SIDECAR}")
else
  ARGS+=(--mha64-sidecar "${MHA64_SIDECAR}")
fi
if [[ -n "${MXFP4_INDEX}" ]]; then
  ARGS+=(--mxfp4-index "${MXFP4_INDEX}")
fi
if [[ "${CPU_COLD_MXFP4}" == "1" ]]; then
  ARGS+=(--cpu-cold-mxfp4)
fi
if [[ "${ENABLE_MTP3}" == "1" ]]; then
  ARGS+=(--mtp3)
fi

exec python3 -B -O "${REPO_ROOT}/gateway/dsv41_openai_harbor_server.py" "${ARGS[@]}"
