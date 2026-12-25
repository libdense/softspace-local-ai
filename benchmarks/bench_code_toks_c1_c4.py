#!/usr/bin/env python3
"""Standardized 8-Prompt Code-Output A/B Benchmark & 100% Greedy Parity Harness (Waves C1-C4).

Benchmarks lossless code-output tok/s across:
  - 4 novel code generation prompts (C11, CUDA, Rust, Go)
  - 4 edit/refactor/boilerplate prompts (C11 refactor, Python CLI edit, TS API refactor, CUDA kernel port)

Enforces:
  - Zero `assert` statements (`python3 -B -O` safe)
  - Zero hardcoded user/media paths (all paths passed via CLI/env)
  - 100.0% exact token-for-token greedy parity check (`temp=0.0`) between baseline and CodePLD/MTP modes
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import subprocess
import sys
import time
from pathlib import Path

PROMPTS: list[dict[str, str]] = [
    {
        "id": "novel_c11_ring",
        "kind": "novel",
        "lang": "c11",
        "text": (
            "Write a strict C11 header-only lock-free single-producer single-consumer ring buffer "
            "with exact power-of-two masking, _Static_assert size checks, and zero heap allocation:\n```c\n"
        ),
    },
    {
        "id": "novel_cuda_reduce",
        "kind": "novel",
        "lang": "cuda",
        "text": (
            "Write a portable sm_75/sm_86 CUDA warp-shuffle block reduction kernel with __launch_bounds__(256) "
            "and zero shared-memory bank conflicts for FP32 dot products:\n```cuda\n"
        ),
    },
    {
        "id": "novel_rust_frame",
        "kind": "novel",
        "lang": "rust",
        "text": (
            "Write a zero-copy Rust parser and constant-time MAC32 verifier for a 64-byte binary frame "
            "header with no unsafe blocks:\n```rust\n"
        ),
    },
    {
        "id": "novel_go_worker",
        "kind": "novel",
        "lang": "go",
        "text": (
            "Write a Go bounded worker pool with context cancellation, deterministic result ordering, "
            "and zero goroutine leaks:\n```go\n"
        ),
    },
    {
        "id": "edit_c11_hwm1",
        "kind": "edit",
        "lang": "c11",
        "text": (
            "Refactor the following C11 struct and verifier to add an `epoch` field while preserving "
            "exact 32-byte alignment and constant-time comparison. Return the complete updated code:\n"
            "```c\n"
            "typedef struct {\n"
            "    uint32_t magic;\n"
            "    uint32_t version;\n"
            "    uint32_t flags;\n"
            "    uint32_t payload_bytes;\n"
            "    uint64_t digest64;\n"
            "    uint32_t pad;\n"
            "    uint32_t mac32;\n"
            "} Frame32;\n"
            "_Static_assert(sizeof(Frame32) == 32u, \"exact 32 B\");\n"
            "static inline bool verify_frame(const Frame32 *f, uint32_t want_mac) {\n"
            "    if (!f) return false;\n"
            "    uint32_t bad = (f->magic ^ 0x314D5748u) | (f->version ^ 1u) | (f->mac32 ^ want_mac);\n"
            "    return bad == 0u;\n"
            "}\n```\nUpdated C11 code:\n```c\n"
        ),
    },
    {
        "id": "edit_py_cli",
        "kind": "edit",
        "lang": "python",
        "text": (
            "Update this Python CLI script to add a `--strict` flag and emit JSON lines with timing "
            "fields while keeping zero assert statements. Return the full updated script:\n"
            "```python\n"
            "import argparse\nimport json\nimport sys\nfrom pathlib import Path\n\n"
            "def run_check(paths: list[Path]) -> int:\n"
            "    ok = True\n"
            "    for p in paths:\n"
            "        exists = p.exists()\n"
            "        if not exists:\n"
            "            ok = False\n"
            "        print(json.dumps({\"path\": str(p), \"exists\": exists}))\n"
            "    return 0 if ok else 1\n\n"
            "def main() -> int:\n"
            "    ap = argparse.ArgumentParser()\n"
            "    ap.add_argument(\"paths\", nargs=\"+\", type=Path)\n"
            "    args = ap.parse_args()\n"
            "    return run_check(args.paths)\n```\nUpdated Python script:\n```python\n"
        ),
    },
    {
        "id": "edit_ts_api",
        "kind": "edit",
        "lang": "typescript",
        "text": (
            "Refactor this TypeScript API client to add request timeout handling and typed retry "
            "backoff without changing the public interface. Return the complete updated file:\n"
            "```ts\n"
            "export interface RequestOpts {\n"
            "  readonly endpoint: string;\n"
            "  readonly token: string;\n"
            "}\n"
            "export interface ApiResult<T> {\n"
            "  readonly ok: boolean;\n"
            "  readonly status: number;\n"
            "  readonly data?: T;\n"
            "}\n"
            "export async function fetchJson<T>(opts: RequestOpts): Promise<ApiResult<T>> {\n"
            "  const res = await fetch(opts.endpoint, {\n"
            "    headers: { Authorization: `Bearer ${opts.token}` },\n"
            "  });\n"
            "  if (!res.ok) return { ok: false, status: res.status };\n"
            "  return { ok: true, status: res.status, data: (await res.json()) as T };\n"
            "}\n```\nUpdated TypeScript file:\n```ts\n"
        ),
    },
    {
        "id": "edit_cuda_kernel",
        "kind": "edit",
        "lang": "cuda",
        "text": (
            "Refactor this CUDA kernel to add bounds checking, __launch_bounds__(256), and a scale "
            "parameter `alpha` with zero FMA contraction. Return the complete updated kernel:\n"
            "```cuda\n"
            "__global__ void vec_add_f32(\n"
            "    const float * __restrict__ a,\n"
            "    const float * __restrict__ b,\n"
            "    float * __restrict__ out,\n"
            "    int n\n"
            ") {\n"
            "    int idx = blockIdx.x * blockDim.x + threadIdx.x;\n"
            "    if (idx < n) {\n"
            "        out[idx] = a[idx] + b[idx];\n"
            "    }\n"
            "}\n```\nUpdated CUDA kernel:\n```cuda\n"
        ),
    },
]


_TIKTOKEN_CACHE: dict[Path, dict[bytes, int]] = {}


def load_tiktoken_ranks(path: Path) -> dict[bytes, int]:
    if path not in _TIKTOKEN_CACHE:
        ranks: dict[bytes, int] = {}
        with path.open("rb") as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) == 2:
                    ranks[base64.b64decode(parts[0])] = int(parts[1])
        _TIKTOKEN_CACHE[path] = ranks
    return _TIKTOKEN_CACHE[path]


def bpe_encode_bytes(data: bytes, ranks: dict[bytes, int]) -> list[int]:
    """Exact byte-level BPE merge using tiktoken mergeable ranks (0 external deps!)."""
    if not data:
        return []
    parts = [bytes([b]) for b in data]
    while len(parts) > 1:
        best_rank = 1 << 30
        best_idx = -1
        for i in range(len(parts) - 1):
            r = ranks.get(parts[i] + parts[i + 1])
            if r is not None and r < best_rank:
                best_rank = r
                best_idx = i
        if best_idx < 0:
            break
        parts[best_idx : best_idx + 2] = [parts[best_idx] + parts[best_idx + 1]]
    return [ranks[p] for p in parts if p in ranks]


def tokenize_prompt(tok_path: Path, text: str) -> list[int]:
    if tok_path.is_dir():
        tt = tok_path / "tiktoken.model"
        if tt.exists():
            ranks = load_tiktoken_ranks(tt)
            # Chunk on whitespace/newlines to match standard BPE pre-tokenization speed & boundaries
            ids: list[int] = []
            cur: list[str] = []
            for ch in text:
                if ch in (" ", "\n", "\t") and cur:
                    ids.extend(bpe_encode_bytes("".join(cur).encode("utf-8"), ranks))
                    cur = [ch]
                else:
                    cur.append(ch)
            if cur:
                ids.extend(bpe_encode_bytes("".join(cur).encode("utf-8"), ranks))
            return ids
        cand = tok_path / "tokenizer.json"
        if cand.exists():
            tok_path = cand
    if tok_path.name == "tiktoken.model":
        return bpe_encode_bytes(text.encode("utf-8"), load_tiktoken_ranks(tok_path))
    try:
        from tokenizers import Tokenizer
        return [int(x) for x in Tokenizer.from_file(str(tok_path)).encode(text, add_special_tokens=False).ids]
    except ImportError:
        raw = json.loads(tok_path.read_text(encoding="utf-8"))
        vocab = raw.get("model", {}).get("vocab", {})
        if not isinstance(vocab, dict) or not vocab:
            return [100 + (b & 0xFF) for b in text.encode("utf-8")]
        use_gpt2 = "\u0120" in vocab or "\u010a" in vocab
        s = text.replace(" ", "\u0120").replace("\n", "\u010a") if use_gpt2 else text
        max_l = min(32, max((len(k) for k in vocab), default=1))
        ids = []
        i = 0
        n = len(s)
        while i < n:
            matched = -1
            for j in range(min(n, i + max_l), i, -1):
                sub = s[i:j]
                if sub in vocab:
                    matched = int(vocab[sub])
                    i = j
                    break
            if matched >= 0:
                ids.append(matched)
            else:
                i += 1
        return ids


def run_qwen4_serve_suite(
    bin_path: Path,
    base_args: list[str],
    prompt_toks: list[tuple[dict[str, str], list[int]]],
    max_tokens: int,
) -> list[dict]:
    proc = subprocess.Popen(
        [str(bin_path), "--serve", *base_args],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        bufsize=1,
    )
    if proc.stdin is None or proc.stdout is None:
        raise RuntimeError("Failed to open subprocess pipes")
    ready_line = proc.stdout.readline()
    if not ready_line or "\"ready\":true" not in ready_line:
        err = proc.stderr.read() if proc.stderr else ""
        proc.kill()
        raise RuntimeError(f"Qwen4 --serve failed ready handshake: {ready_line!r} err={err[:400]!r}")

    results: list[dict] = []
    # Warm up 1 short prompt (discarded) so GPU clocks (P0) and OS page cache are apples-to-apples!
    if prompt_toks:
        w_csv = ",".join(str(t) for t in prompt_toks[0][1][:32])
        proc.stdin.write(f"RUN 1|16|0.0|{w_csv}\n")
        proc.stdin.flush()
        _ = proc.stdout.readline()
    for meta, toks in prompt_toks:
        proc.stdin.write("RESET_N4 ALL\n")
        proc.stdin.flush()
        _ = proc.stdout.readline()
        csv = ",".join(str(t) for t in toks)
        t0 = time.monotonic()
        proc.stdin.write(f"RUN 1|{max_tokens}|0.0|{csv}\n")
        proc.stdin.flush()
        resp = proc.stdout.readline()
        dt = time.monotonic() - t0
        obj = json.loads(resp)
        out_toks = obj["outputs"][0]["tokens"]
        decode_s = float(obj.get("decode_s", dt))
        tok_s = (len(out_toks) / decode_s) if decode_s > 0.0 else 0.0
        results.append({
            "id": meta["id"],
            "kind": meta["kind"],
            "lang": meta["lang"],
            "n_gen": len(out_toks),
            "decode_s": round(decode_s, 4),
            "tok_s": round(tok_s, 3),
            "spec_accept_rate": obj.get("spec_accept_rate", 0.0),
            "code_pld_hits": obj.get("code_pld_hits", 0),
            "code_pld_accepted": obj.get("code_pld_accepted", 0),
            "tokens": out_toks,
        })
    proc.stdin.write("QUIT\n")
    proc.stdin.flush()
    proc.wait(timeout=15)
    return results


def compare_ab(base: list[dict], opt: list[dict]) -> dict:
    parity_matches = 0
    rows = []
    for b, o in zip(base, opt):
        exact = (b["tokens"] == o["tokens"])
        if exact:
            parity_matches += 1
        speedup = (o["tok_s"] / b["tok_s"]) if b["tok_s"] > 0.0 else 0.0
        rows.append({
            "id": b["id"],
            "kind": b["kind"],
            "base_tok_s": b["tok_s"],
            "opt_tok_s": o["tok_s"],
            "speedup": round(speedup, 3),
            "parity_exact": exact,
            "code_pld_hits": o.get("code_pld_hits", 0),
            "code_pld_accepted": o.get("code_pld_accepted", 0),
        })
    novel_base = [r["base_tok_s"] for r in rows if r["kind"] == "novel"]
    novel_opt = [r["opt_tok_s"] for r in rows if r["kind"] == "novel"]
    edit_base = [r["base_tok_s"] for r in rows if r["kind"] == "edit"]
    edit_opt = [r["opt_tok_s"] for r in rows if r["kind"] == "edit"]
    avg = lambda xs: round(sum(xs) / len(xs), 3) if xs else 0.0
    return {
        "parity_exact_count": parity_matches,
        "parity_total": len(rows),
        "parity_100pct": parity_matches == len(rows),
        "novel_base_avg_tok_s": avg(novel_base),
        "novel_opt_avg_tok_s": avg(novel_opt),
        "edit_base_avg_tok_s": avg(edit_base),
        "edit_opt_avg_tok_s": avg(edit_opt),
        "rows": rows,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Waves C1-C4 8-Prompt Code tok/s & 100% Parity Harness")
    ap.add_argument("--dry-run", action="store_true", help="Validate prompt suite and tokenizer without GPU")
    ap.add_argument("--engine", choices=["qwen4"], default="qwen4")
    ap.add_argument("--bin", type=Path, help="Engine binary path")
    ap.add_argument("--model-dir", type=Path, help="Model directory path")
    ap.add_argument("--tokenizer", type=Path, help="Optional tokenizer.json path")
    ap.add_argument("--extra-arg", action="append", default=[], help="Extra engine args")
    ap.add_argument("--spec-k", type=int, default=8, help="CodePLD speculative depth K")
    ap.add_argument("--max-tokens", type=int, default=128)
    ap.add_argument("--out-json", type=Path)
    args = ap.parse_args()

    prompt_toks: list[tuple[dict[str, str], list[int]]] = []
    for p in PROMPTS:
        if args.tokenizer and args.tokenizer.exists():
            toks = tokenize_prompt(args.tokenizer, p["text"])
        else:
            toks = [100 + (b & 0xFF) for b in p["text"].encode("utf-8")]
        prompt_toks.append((p, toks))

    if args.dry_run:
        summary = {
            "ok": True,
            "mode": "dry_run",
            "n_prompts": len(prompt_toks),
            "novel": sum(1 for p, _ in prompt_toks if p["kind"] == "novel"),
            "edit": sum(1 for p, _ in prompt_toks if p["kind"] == "edit"),
            "prompt_token_lens": {p["id"]: len(t) for p, t in prompt_toks},
        }
        print(json.dumps(summary, indent=2))
        return 0

    if not args.bin or not args.model_dir:
        raise SystemExit("--bin and --model-dir are required unless --dry-run is set")

    common = ["--model-dir", str(args.model_dir), "--branches", "1", "--max-seq", "2048", "--max-prefill", "1024", *args.extra_arg]
    base_res = run_qwen4_serve_suite(args.bin, [*common, "--spec-draft", "0"], prompt_toks, args.max_tokens)
    opt_res = run_qwen4_serve_suite(args.bin, [*common, "--spec-draft", str(args.spec_k), "--code-pld"], prompt_toks, args.max_tokens)
    report = {
        "ok": True,
        "engine": args.engine,
        "spec_k": args.spec_k,
        "max_tokens": args.max_tokens,
        "ab": compare_ab(base_res, opt_res),
    }
    if args.out_json:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0 if report["ab"]["parity_100pct"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
