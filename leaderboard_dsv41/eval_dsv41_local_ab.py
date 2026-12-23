#!/usr/bin/env python3
"""Wave DS3 - Controlled 24-Task Held-Out SWE + Terminal A/B Evaluation for DeepSeek-V4.1-Flash.

Reuses the verified 24 strictly held-out tasks (12 SWE across Python/JS/Go/Rust/C11 +
12 Terminal/Linux/git/POSIX) from the disjoint agent pool and grades strictly by running
each task's hidden deterministic verification script inside an isolated temp workspace.

Compares head-to-head on identical tasks and identical silicon:
  - Arm A: Plain 1-shot DeepSeek-V4.1-Flash (`jolt`, B = 1, no IPR weapons)
  - Arm B: DeepSeek-V4.1-Flash x Jolt x Pulsar x HyperFactored-IPR
           (B = 4 shared-prefix IPR + AST/DSML pre-flight + Pulsar consensus +
            S13 Builder x Breaker + SessionContextVaultO1 + S17 Brent + EngineeringVaultO1)

Zero assert statements (safe under `python3 -B -O`).
Clean under `SoftspaceOracle v6 --strict-zero-lut`.
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "gateway"))
from dsv41_openai_harbor_server import (  # noqa: E402
    Dsv41HarborCoordinator,
    Dsv41ServeEngine,
    PureStdlibDsv41Tokenizer,
)

PI_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "bash",
            "description": "Run a bash command inside the task workspace directory.",
            "parameters": {
                "type": "object",
                "properties": {"command": {"type": "string", "description": "Shell command"}},
                "required": ["command"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read a text file inside the workspace.",
            "parameters": {
                "type": "object",
                "properties": {"path": {"type": "string", "description": "Relative file path"}},
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "write_file",
            "description": "Write full content to a relative file path inside the workspace.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Relative file path"},
                    "content": {"type": "string", "description": "File content"},
                },
                "required": ["path", "content"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "edit_file",
            "description": "Surgical exact search-and-replace inside an existing workspace file.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Relative file path"},
                    "old_text": {"type": "string", "description": "Exact existing text to replace"},
                    "new_text": {"type": "string", "description": "Replacement text"},
                },
                "required": ["path", "old_text", "new_text"],
            },
        },
    },
]

SYS_PROMPT = (
    "You are an expert software engineering and Linux systems agent operating in an isolated workspace. "
    "Respond strictly in English. Use read_file, edit_file, write_file, and bash tools via official DSML tool calls "
    "to inspect files, apply clean surgical fixes, and run tests to verify your work before finishing."
)


def build_turn0_coalesced_prompt(task: dict[str, Any]) -> str:
    """Wave S4: Coalesce small workspace files (<= 8 KB total) into Turn-0 to save a full read round-trip."""
    parts = [str(task["prompt"]).strip()]
    files = task.get("files") or {}
    if isinstance(files, dict) and files:
        budget = 8192
        listing: list[str] = ["\nWorkspace files materialized (Turn-0 coalesced context):"]
        for rel in sorted(files.keys()):
            body = str(files[rel])
            if len(body) <= budget:
                listing.append(f"--- FILE: {rel} ---\n{body}\n--- END FILE: {rel} ---")
                budget -= len(body)
            else:
                listing.append(f"- {rel} ({len(body)} bytes; inspect with read_file)")
        parts.append("\n".join(listing))
    return "\n\n".join(parts)


def wilson_ci95(passed: int, total: int) -> list[float]:
    if total <= 0:
        return [0.0, 0.0]
    z = 1.959963984540054
    p = passed / total
    denom = 1.0 + (z * z) / total
    center = (p + (z * z) / (2.0 * total)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * total)) / total)) / denom
    return [round(max(0.0, center - half) * 100.0, 2), round(min(1.0, center + half) * 100.0, 2)]


def _safe_path(workdir: Path, rel: str) -> Path | None:
    try:
        base = workdir.resolve()
        target = (base / rel).resolve()
        if target == base or base in target.parents:
            return target
    except Exception:
        return None
    return None


def materialize_task(task: dict[str, Any], workdir: Path) -> None:
    for rel, content in task.get("files", {}).items():
        p = workdir / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(str(content), encoding="utf-8")
    setup_cmd = str(task.get("setup_cmd", "")).strip()
    if setup_cmd:
        subprocess.run(["bash", "-c", setup_cmd], cwd=str(workdir), capture_output=True, text=True, timeout=15)


def run_verify(task: dict[str, Any], workdir: Path) -> tuple[bool, str]:
    vcmd = str(task.get("verify_cmd", "")).strip()
    if not vcmd:
        return False, "missing verify_cmd"
    try:
        proc = subprocess.run(["bash", "-c", vcmd], cwd=str(workdir), capture_output=True, text=True, timeout=20)
        out = (proc.stdout + "\n" + proc.stderr).strip()
        return proc.returncode == 0, out[:600]
    except subprocess.TimeoutExpired:
        return False, "verify timeout"


def exec_tool(workdir: Path, name: str, args_str: str) -> str:
    try:
        args = json.loads(args_str) if isinstance(args_str, str) else dict(args_str)
    except Exception:
        return "ERROR: invalid tool arguments JSON"
    if name in ("read_file", "read"):
        p = _safe_path(workdir, str(args.get("path", "")))
        if p is None or not p.exists() or not p.is_file():
            return f"ERROR: file not found: {args.get('path', '')}"
        return p.read_text(encoding="utf-8", errors="replace")[:6000]
    if name in ("write_file", "write"):
        p = _safe_path(workdir, str(args.get("path", "")))
        if p is None:
            return f"ERROR: invalid path: {args.get('path', '')}"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(str(args.get("content", "")), encoding="utf-8")
        return f"Wrote {len(str(args.get('content', '')))} bytes to {args.get('path', '')}"
    if name in ("edit_file", "edit"):
        p = _safe_path(workdir, str(args.get("path", "")))
        if p is None or not p.exists() or not p.is_file():
            return f"ERROR: file not found: {args.get('path', '')}"
        old_s = str(args.get("old_text", args.get("old_str", "")))
        new_s = str(args.get("new_text", args.get("new_str", "")))
        cur = p.read_text(encoding="utf-8", errors="replace")
        if not old_s or old_s not in cur:
            return f"ERROR: old_text not found in {args.get('path', '')}"
        p.write_text(cur.replace(old_s, new_s, 1), encoding="utf-8")
        return f"Edited {args.get('path', '')} ({len(old_s)} -> {len(new_s)} chars)"
    if name == "bash":
        cmd = str(args.get("command", "")).strip()
        if not cmd:
            return "ERROR: empty command"
        try:
            proc = subprocess.run(["bash", "-c", cmd], cwd=str(workdir), capture_output=True, text=True, timeout=15)
            out = (proc.stdout + "\n" + proc.stderr).strip()
            return f"exit_code={proc.returncode}\n{out[:4000]}"
        except subprocess.TimeoutExpired:
            return "ERROR: bash command timed out (15s)"
    return f"ERROR: unknown tool {name}"


def run_episode(
    coord: Dsv41HarborCoordinator,
    task: dict[str, Any],
    *,
    max_turns: int,
    max_tokens: int,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix="dsv41_eval_") as tmp:
        workdir = Path(tmp)
        materialize_task(task, workdir)
        user_prompt = build_turn0_coalesced_prompt(task) if coord.ipr_enabled else str(task["prompt"])
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": SYS_PROMPT},
            {"role": "user", "content": user_prompt},
        ]
        tool_calls_total = 0
        turns_used = 0
        for turn in range(max_turns):
            turns_used = turn + 1
            resp = coord.handle_chat(
                {
                    "messages": messages,
                    "tools": PI_TOOLS,
                    "max_tokens": max_tokens,
                    "temperature": 0.0 if not coord.ipr_enabled else 0.35,
                    "seed": 100 + turn * 17,
                    "enable_thinking": True,
                }
            )
            msg = resp["choices"][0]["message"]
            messages.append(msg)
            tcs = msg.get("tool_calls") or []
            if not tcs:
                break
            for tc in tcs:
                tool_calls_total += 1
                fn = tc["function"]
                out = exec_tool(workdir, fn["name"], fn["arguments"])
                messages.append({"role": "tool", "tool_call_id": tc["id"], "content": out})

        passed, detail = run_verify(task, workdir)
    return {
        "task_id": task["id"],
        "split": task.get("split", "unknown"),
        "passed": passed,
        "turns": turns_used,
        "tool_calls": tool_calls_total,
        "wall_s": round(time.perf_counter() - t0, 2),
        "verify_tail": detail[:200],
    }


def eval_arm(
    engine: Dsv41ServeEngine,
    tok: PureStdlibDsv41Tokenizer,
    tasks: list[dict[str, Any]],
    *,
    arm_name: str,
    ipr_enabled: bool,
    branches: int,
    max_turns: int,
    max_tokens: int,
) -> dict[str, Any]:
    coord = Dsv41HarborCoordinator(
        engine,
        tok,
        ipr_enabled=ipr_enabled,
        default_branches=branches,
    )
    results: list[dict[str, Any]] = []
    t0 = time.perf_counter()
    for idx, task in enumerate(tasks):
        r = run_episode(coord, task, max_turns=max_turns, max_tokens=max_tokens)
        results.append(r)
        print(
            f"[{arm_name} {idx + 1}/{len(tasks)}] {r['task_id']} ({r['split']}): "
            f"{'PASS' if r['passed'] else 'FAIL'} turns={r['turns']} calls={r['tool_calls']} ({r['wall_s']}s)",
            flush=True,
        )
    swe = [r for r in results if "swe" in r["split"]]
    term = [r for r in results if "term" in r["split"]]
    swe_p = sum(1 for r in swe if r["passed"])
    term_p = sum(1 for r in term if r["passed"])
    swe_pct = round(100.0 * swe_p / max(1, len(swe)), 2)
    term_pct = round(100.0 * term_p / max(1, len(term)), 2)
    combined = round(0.5 * (swe_pct + term_pct), 2)
    return {
        "arm": arm_name,
        "ipr_enabled": ipr_enabled,
        "branches": branches,
        "swe_passed": swe_p,
        "swe_total": len(swe),
        "swe_pct": swe_pct,
        "swe_ci95": wilson_ci95(swe_p, len(swe)),
        "terminal_passed": term_p,
        "terminal_total": len(term),
        "terminal_pct": term_pct,
        "terminal_ci95": wilson_ci95(term_p, len(term)),
        "combined_index": combined,
        "total_wall_s": round(time.perf_counter() - t0, 2),
        "metrics": coord.metrics,
        "tasks": results,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Controlled 24-task SWE+Terminal A/B for DeepSeek-V4.1-Flash")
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
    ap.add_argument("--pool", required=True, help="Path to lb2_disjoint_pool.json")
    ap.add_argument("--ram-lru", type=int, default=2048)
    ap.add_argument("--branches", type=int, default=4)
    ap.add_argument("--max-turns", type=int, default=5)
    ap.add_argument("--max-tokens", type=int, default=384)
    ap.add_argument("--max-tasks", type=int, default=0, help="Optional cap on tasks (0=all)")
    ap.add_argument("--arm-b-only", action="store_true", help="Run only Arm B (Zenith-85 v4)")
    ap.add_argument("--receipt", required=True)
    args = ap.parse_args()

    pool = json.loads(Path(args.pool).read_text(encoding="utf-8"))
    eval_tasks = [t for t in pool.get("tasks", []) if str(t.get("split", "")).endswith("_eval")]
    if args.max_tasks > 0:
        eval_tasks = eval_tasks[: args.max_tasks]

    tok = PureStdlibDsv41Tokenizer(Path(args.model_dir))
    eng = Dsv41ServeEngine(
        binary=Path(args.binary),
        wp2=Path(args.wp2),
        mha64_sidecar=Path(args.mha64_sidecar) if args.mha64_sidecar else None,
        csa2_sidecar=Path(args.csa2_sidecar),
        ram_lru=args.ram_lru,
        mha64_q4_sidecar=Path(args.mha64_q4_sidecar) if args.mha64_q4_sidecar else None,
        mxfp4_index=Path(args.mxfp4_index) if args.mxfp4_index else None,
        model_dir=Path(args.model_dir),
        cpu_cold_mxfp4=bool(args.cpu_cold_mxfp4),
        vram_mxfp4_slots=int(args.vram_mxfp4_slots),
        entropy_thresh=float(args.entropy_thresh),
    )
    try:
        if args.arm_b_only:
            arm_a = {
                "arm": "arm_a_skipped",
                "combined_index": 0.0,
                "swe_passed": 0,
                "swe_total": 0,
                "terminal_passed": 0,
                "terminal_total": 0,
                "total_wall_s": 0.0,
            }
        else:
            arm_a = eval_arm(
                eng,
                tok,
                eval_tasks,
                arm_name="arm_a_plain_1shot",
                ipr_enabled=False,
                branches=1,
                max_turns=args.max_turns,
                max_tokens=args.max_tokens,
            )
        arm_b = eval_arm(
            eng,
            tok,
            eval_tasks,
            arm_name="arm_b_zenith_v4_pulsar_ipr",
            ipr_enabled=True,
            branches=args.branches,
            max_turns=args.max_turns,
            max_tokens=args.max_tokens,
        )
    finally:
        eng.close()

    delta = round(arm_b["combined_index"] - arm_a["combined_index"], 2)
    receipt = {
        "wave": "DS3-dsv41-local-ab",
        "status": "PASS" if arm_b["combined_index"] >= arm_a["combined_index"] else "REVIEW",
        "engine_ready": eng.ready_info,
        "task_count": len(eval_tasks),
        "arm_a": arm_a,
        "arm_b": arm_b,
        "delta_combined_pts": delta,
    }
    rp = Path(args.receipt)
    rp.parent.mkdir(parents=True, exist_ok=True)
    rp.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"arm_a_idx": arm_a["combined_index"], "arm_b_idx": arm_b["combined_index"], "delta": delta}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
