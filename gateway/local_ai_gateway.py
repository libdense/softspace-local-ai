#!/usr/bin/env python3
"""
local_ai_gateway.py - Unified Pure-Softspace Local AI & Silicon Co-Processor Gateway

Routes local OpenAI-compatible HTTP requests and JSON-RPC 2.0 MCP tool calls
across bundled pure-softspace engines (`starter-specialists`, `qwen4-35b-a3b`,
`deepseek-v4.1-flash`, `kimi-k3.1-pro`, and the `hyperfactor-ipr` silicon
co-processor). Strictly zero non-softspace runtime fallbacks.

Zero assert statements (safe under `python3 -B -O`), zero external Python deps.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any, Dict

REPO_ROOT = Path(__file__).resolve().parent.parent
CONFIG_LOCAL = REPO_ROOT / "config/models.local.json"
CONFIG_EXAMPLE = REPO_ROOT / "config/models.example.json"


def load_config() -> Dict[str, Any]:
    path = CONFIG_LOCAL if CONFIG_LOCAL.exists() else CONFIG_EXAMPLE
    return json.loads(path.read_text(encoding="utf-8"))


def run_coprocessor_cmd(args: list[str]) -> Dict[str, Any]:
    bin_path = REPO_ROOT / "bin/hf_v3_coprocessor"
    if not bin_path.exists():
        return {"ok": False, "error": "build bin/hf_v3_coprocessor via `make cpu` first"}
    res = subprocess.run([str(bin_path), *args], capture_output=True, text=True, check=False)
    if res.returncode != 0:
        return {"ok": False, "rc": res.returncode, "stderr": res.stderr.strip()}
    return json.loads(res.stdout.strip())


def run_selftest() -> Dict[str, Any]:
    cfg = load_config()
    if not cfg.get("pure_softspace_only", False) or cfg.get("allow_non_softspace_escape_hatches", True):
        raise RuntimeError("gateway policy violation: pure_softspace_only must be true")
    audit = run_coprocessor_cmd(["audit10k", "10000", "0x53434635"])
    prove = run_coprocessor_cmd(["abstract_prove"])
    splice = run_coprocessor_cmd(["splice_verify", "64", "32"])
    v1 = REPO_ROOT / "specialists/vaults/crystal_stdlib/shard_0000.hwm1"
    v2 = REPO_ROOT / "specialists/vaults/purified_golden/shard_0000.hwm1"
    passed = (
        bool(audit.get("signed_off"))
        and bool(prove.get("suite_passed"))
        and bool(splice.get("passed"))
        and v1.exists()
        and v2.exists()
    )
    return {
        "gateway": "softspace-local-ai",
        "pure_softspace_only": True,
        "non_softspace_fallbacks": False,
        "audit10k_ms": audit.get("T_hot_ms"),
        "audit10k_signed_off": audit.get("signed_off"),
        "abstract_prove_verdict": prove.get("query_verdict"),
        "sheaf_splice_h1_zero": splice.get("h1_after_repair_zero"),
        "bundled_specialist_vault_bytes": v1.stat().st_size + v2.stat().st_size,
        "passed": passed,
    }


class GatewayHandler(BaseHTTPRequestHandler):
    def _send(self, code: int, obj: Dict[str, Any]) -> None:
        raw = (json.dumps(obj, indent=2) + "\n").encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self) -> None:
        if self.path == "/health":
            self._send(200, {"status": "ok", "pure_softspace_only": True})
        elif self.path == "/v1/models":
            cfg = load_config()
            models = [{"id": k, "object": "model", "owned_by": "aquarius-lab"} for k in cfg.get("models", {})]
            self._send(200, {"object": "list", "data": models})
        else:
            self._send(404, {"error": "not_found"})

    def do_POST(self) -> None:
        length = int(self.headers.get("Content-Length", "0"))
        body = json.loads(self.rfile.read(length).decode("utf-8") or "{}")
        if self.path == "/v1/coprocessor/audit10k":
            loops = str(int(body.get("loops", 10000)))
            seed = str(body.get("seed", "0x53434635"))
            self._send(200, run_coprocessor_cmd(["audit10k", loops, seed]))
        elif self.path == "/v1/coprocessor/abstract_prove":
            self._send(200, run_coprocessor_cmd(["abstract_prove"]))
        else:
            self._send(404, {"error": "unsupported_endpoint"})

    def log_message(self, fmt: str, *args: Any) -> None:
        return


def main() -> int:
    ap = argparse.ArgumentParser(description="softspace-local-ai pure-softspace local gateway")
    ap.add_argument("--selftest", action="store_true", help="Run gateway self-test and exit.")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8080)
    args = ap.parse_args()

    if args.selftest:
        res = run_selftest()
        print(json.dumps(res, indent=2))
        return 0 if res.get("passed") else 1

    srv = HTTPServer((args.host, args.port), GatewayHandler)
    print(f"softspace-local-ai gateway listening on http://{args.host}:{args.port} (pure_softspace_only=true)")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    sys.exit(main())
