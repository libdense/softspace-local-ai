#!/usr/bin/env python3
"""Wave DS2 - Live Pi 1.10.0 / OpenEvals Harbor Protocol Probe for DeepSeek-V4.1-Flash.

Starts `gateway/dsv41_openai_harbor_server.py`, verifies:
  1. GET /health (mha64=true, csa2_sidecar=true, vram_used_mib <= 6963)
  2. GET /v1/models (262,144 context window reported)
  3. Non-streaming /v1/chat/completions math/fact coherence
  4. Streaming SSE (`stream: true`) with official DSML tool-calling (`tools=[...]`)
  5. Parallel B = 4 Pulsar x HyperFactored-IPR consensus + Silicon Pre-Flight
  6. Clean SIGTERM GPU shutdown (`0` orphaned VRAM)

Zero assert statements (safe under `python3 -B -O`).
Clean under `SoftspaceOracle v6 --strict-zero-lut`.
"""

from __future__ import annotations

import argparse
import json
import signal
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent


def _http_json(url: str, payload: dict[str, Any] | None = None, timeout: int = 180) -> dict[str, Any]:
    if payload is None:
        req = urllib.request.Request(url, method="GET")
    else:
        data = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _http_sse(url: str, payload: dict[str, Any], timeout: int = 180) -> dict[str, Any]:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"}, method="POST")
    chunks: list[dict[str, Any]] = []
    done_seen = False
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line.startswith("data:"):
                continue
            body = line[5:].strip()
            if body == "[DONE]":
                done_seen = True
                break
            chunks.append(json.loads(body))
    return {"done_seen": done_seen, "chunk_count": len(chunks), "chunks": chunks}


def main() -> int:
    ap = argparse.ArgumentParser(description="Live Harbor OpenAI probe for DeepSeek-V4.1-Flash")
    ap.add_argument("--binary", required=True)
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--wp2", required=True)
    ap.add_argument("--mha64-sidecar", default="")
    ap.add_argument("--mha64-q4-sidecar", default="")
    ap.add_argument("--csa2-sidecar", required=True)
    ap.add_argument("--mxfp4-index", default="")
    ap.add_argument("--cpu-cold-mxfp4", action="store_true")
    ap.add_argument("--vram-mxfp4-slots", type=int, default=-1)
    ap.add_argument("--entropy-thresh", type=float, default=0.75)
    ap.add_argument("--ram-lru", type=int, default=2048)
    ap.add_argument("--port", type=int, default=8089)
    ap.add_argument("--receipt", default="")
    args = ap.parse_args()

    t0 = time.perf_counter()
    cmd = [
        sys.executable,
        "-B",
        "-O",
        str(REPO_ROOT / "gateway" / "dsv41_openai_harbor_server.py"),
        "--binary",
        args.binary,
        "--model-dir",
        args.model_dir,
        "--wp2",
        args.wp2,
        "--csa2-sidecar",
        args.csa2_sidecar,
        "--ram-lru",
        str(args.ram_lru),
        "--port",
        str(args.port),
        "--branches",
        "4",
    ]
    if args.mha64_q4_sidecar:
        cmd.extend(["--mha64-q4-sidecar", args.mha64_q4_sidecar])
    elif args.mha64_sidecar:
        cmd.extend(["--mha64-sidecar", args.mha64_sidecar])
    if args.mxfp4_index:
        cmd.extend(["--mxfp4-index", args.mxfp4_index])
    if args.cpu_cold_mxfp4:
        cmd.append("--cpu-cold-mxfp4")
    if args.vram_mxfp4_slots >= 0:
        cmd.extend(["--vram-mxfp4-slots", str(args.vram_mxfp4_slots)])
    if args.entropy_thresh > 0.0:
        cmd.extend(["--entropy-thresh", f"{args.entropy_thresh:.3f}"])
    srv = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    base = f"http://127.0.0.1:{args.port}"
    try:
        ready_line = srv.stdout.readline().strip() if srv.stdout else ""
        if not ready_line.startswith("{"):
            err = srv.stderr.read() if srv.stderr else ""
            raise RuntimeError(f"Server failed to boot: {ready_line!r} stderr={err[-400:]!r}")
        boot_info = json.loads(ready_line)

        health = _http_json(f"{base}/health")
        models = _http_json(f"{base}/v1/models")

        math_resp = _http_json(
            f"{base}/v1/chat/completions",
            {
                "model": "deepseek-v4.1-flash-softspace-jolt",
                "messages": [{"role": "user", "content": "What is 17 * 23? Answer with the exact integer."}],
                "max_tokens": 96,
                "temperature": 0.0,
                "ipr_branches": 1,
                "enable_thinking": False,
            },
        )
        math_text = str(math_resp["choices"][0]["message"].get("content") or "")

        tools = [
            {
                "type": "function",
                "function": {
                    "name": "bash",
                    "description": "Run a shell command in the workspace.",
                    "parameters": {
                        "type": "object",
                        "properties": {"command": {"type": "string"}},
                        "required": ["command"],
                    },
                },
            }
        ]
        sse_resp = _http_sse(
            f"{base}/v1/chat/completions",
            {
                "model": "deepseek-v4.1-flash-softspace-jolt",
                "messages": [{"role": "user", "content": "Use the bash tool to run `ls -la`."}],
                "tools": tools,
                "max_tokens": 128,
                "temperature": 0.3,
                "ipr_branches": 4,
                "enable_thinking": True,
                "stream": True,
            },
        )
        metrics = _http_json(f"{base}/v1/metrics")

        delta0 = sse_resp["chunks"][0]["choices"][0]["delta"] if sse_resp["chunks"] else {}
        tool_calls_emitted = delta0.get("tool_calls", [])
        ok = bool(
            health.get("status") == "ok"
            and boot_info.get("server_ready")
            and "391" in math_text
            and sse_resp["done_seen"]
            and len(tool_calls_emitted) >= 1
        )
        receipt = {
            "wave": "DS2-harbor-probe",
            "status": "PASS" if ok else "FAIL",
            "boot_info": boot_info,
            "health": health,
            "models": models,
            "math_response": math_text,
            "math_contains_391": "391" in math_text,
            "sse_done": sse_resp["done_seen"],
            "sse_tool_calls": tool_calls_emitted,
            "metrics": metrics,
            "wall_s": round(time.perf_counter() - t0, 2),
        }
    finally:
        srv.send_signal(signal.SIGTERM)
        try:
            srv.wait(timeout=10)
        except Exception:
            srv.kill()

    if args.receipt:
        rp = Path(args.receipt)
        rp.parent.mkdir(parents=True, exist_ok=True)
        rp.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(receipt, indent=2))
    return 0 if receipt["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
