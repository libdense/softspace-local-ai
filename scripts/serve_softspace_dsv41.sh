#!/usr/bin/env bash
# serve_softspace_dsv41.sh - Exact harbor-hf-jobs / Pi 1.10.0 orchestrator script
# Mirrors NielsRogge/harbor-hf-jobs/scripts/serve_{llama,vllm,tabby}.sh for DeepSeek-V4.1-Flash.
# Defaults to --strict-openevals (0 prompt mutation, 0 shadow sandbox, 0 hidden retries, 1 pass/turn).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SOFTSPACE_REPO="${SOFTSPACE_LOCAL_AI_DIR:-$(cd "${SCRIPT_DIR}/.." && pwd)}"
HARBOR_ROOT="${HARBOR_ROOT:-${SOFTSPACE_REPO}}"

PORT="${PORT:-8080}"
HOST="${HOST:-127.0.0.1}"
if [[ "${SERVE_EXPOSED:-0}" == "1" ]]; then
    : "${HF_JOB_ID:?SERVE_EXPOSED=1 requires HF_JOB_ID (set in every HF job)}"
    HOST="0.0.0.0"
    export MODEL_RELAY_UPSTREAM="${HF_JOB_ID}--${PORT}.hf.jobs"
fi

BINARY="${DSV41_BINARY:-${SOFTSPACE_REPO}/bin/dsv41_gpu_session}"
MODEL_DIR="${DSV41_MODEL_DIR:?Set DSV41_MODEL_DIR to DeepSeek-V4.1-Flash HF directory}"
WP2_PATH="${DSV41_WP2_PATH:?Set DSV41_WP2_PATH to dsv41_flash_40l_n3a.wp2}"
MHA64_SIDECAR="${DSV41_MHA64_SIDECAR:-}"
MHA64_Q4_SIDECAR="${DSV41_MHA64_Q4_SIDECAR:-}"
CSA2_SIDECAR="${DSV41_CSA2_SIDECAR:?Set DSV41_CSA2_SIDECAR to dsv41_csa2_sidecar.hwm1}"
MXFP4_INDEX="${DSV41_MXFP4_INDEX:-}"
CPU_COLD_MXFP4="${DSV41_CPU_COLD_MXFP4:-1}"
VRAM_MXFP4_SLOTS="${DSV41_VRAM_MXFP4_SLOTS:--1}"
ENTROPY_THRESH="${DSV41_ENTROPY_THRESH:-0.0}"
ENABLE_MTP3="${DSV41_MTP3:-0}"
RAM_LRU="${DSV41_RAM_LRU:-2048}"
BRANCHES="${DSV41_IPR_BRANCHES:-1}"
STRICT_OPENEVALS="${STRICT_OPENEVALS:-1}"
MODEL_ID="${MODEL_ID:-deepseek-v4.1-flash-softspace-jolt}"

if [[ -z "${MHA64_Q4_SIDECAR}" && -z "${MHA64_SIDECAR}" ]]; then
    echo "ERROR: Set DSV41_MHA64_Q4_SIDECAR (or DSV41_MHA64_SIDECAR)" >&2
    exit 2
fi

nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader || true

if [[ ! -x "${BINARY}" ]]; then
    echo "[serve_softspace_dsv41] Building dsv41_gpu_session (sm_75/sm_86 + compute_86 PTX)..." >&2
    make -C "${SOFTSPACE_REPO}" bin/dsv41_gpu_session >&2
fi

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
if [[ "${STRICT_OPENEVALS}" == "1" ]]; then
    ARGS+=(--strict-openevals)
fi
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

export OMP_NUM_THREADS="${OMP_NUM_THREADS:-6}"
export OMP_PROC_BIND="${OMP_PROC_BIND:-close}"
export OMP_PLACES="${OMP_PLACES:-cores}"
export OMP_WAIT_POLICY="${OMP_WAIT_POLICY:-PASSIVE}"

if [[ "${RUN_BENCHMARK:-1}" == "0" ]] || [[ ! -f "${HARBOR_ROOT}/scripts/run_benchmark.sh" && "${LLAMA_BENCH:-0}" != "1" ]]; then
    echo "[serve_softspace_dsv41] MODEL_BASE_URL=http://${HOST}:${PORT}/v1 (strict_openevals=${STRICT_OPENEVALS})" >&2
    exec python3 -B -O "${SOFTSPACE_REPO}/gateway/dsv41_openai_harbor_server.py" "${ARGS[@]}"
fi

LOG="${SOFTSPACE_LOG:-/tmp/softspace-dsv41-server.log}"
python3 -B -O "${SOFTSPACE_REPO}/gateway/dsv41_openai_harbor_server.py" "${ARGS[@]}" >"${LOG}" 2>&1 &
SERVER_PID=$!
trap 'kill "${SERVER_PID}" 2>/dev/null || true' EXIT

health() {
    python3 -B -O -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:${PORT}/health', timeout=5)" 2>/dev/null
}
echo "[serve_softspace_dsv41] Waiting for server (pid=${SERVER_PID}, port=${PORT}, strict=${STRICT_OPENEVALS})" >&2
for _ in $(seq 1 180); do
    if health; then break; fi
    if ! kill -0 "${SERVER_PID}" 2>/dev/null; then
        echo "[serve_softspace_dsv41] Server exited unexpectedly:" >&2
        tail -60 "${LOG}" >&2
        exit 1
    fi
    sleep 2
done
health || { echo "[serve_softspace_dsv41] Not healthy after 360s" >&2; tail -60 "${LOG}" >&2; exit 1; }

export MODEL_BASE_URL="http://127.0.0.1:${PORT}/v1" MODEL_ID="${MODEL_ID}" PROVIDER="softspace"
export PATH="${HARBOR_VENV:+${HARBOR_VENV}/bin:}${PATH}"

if [[ "${LLAMA_BENCH:-0}" == "1" ]]; then
    BENCH_SCRIPT="${LLAMA_BENCH_SCRIPT:-${HARBOR_ROOT}/scripts/probe_chat.py}"
    python3 -B -O "${BENCH_SCRIPT}" --url "http://127.0.0.1:${PORT}" "$@"
    exit $?
fi

status=0
bash "${HARBOR_ROOT}/scripts/run_benchmark.sh" "$@" || status=$?
exit "${status}"
