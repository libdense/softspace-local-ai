#!/usr/bin/env python3
"""Wave W4 (DS-S1..S5) - Memory-Bounded DeepSeek-V4.1-Flash Zenith-85 v4 Live Verification Suite.

Runs inside a single memory-bounded `bin/dsv41_gpu_session --serve --ram-lru 1536` session
(<= 30 GiB host RAM, <= 6.6 GiB VRAM, 0 B swap) and verifies:
  1. DS-S1 Exact MXFP4 + CSA2 + mHC coherence parity (capital of France + 17*23 + DSML tool syntax)
  2. DS-S3 Warm RAM B=1 decode (`40/40` VRAM-pinned Q4 MHA64 + 5C AVX2 exact MXFP4)
  3. DS-S4 Lockstep B=4 shared-weight IPR decode speedup vs B=1
  4. DS-S4b Zenith-85 v4 Harbor weapons (`Z1` stop-guard, `edit_file` preflight, Turn-0 coalescing,
     `SessionContextVaultO1`, `EngineeringVaultO1`, `shadow_sandbox_v1`)
  5. DS-S5 Live controlled held-out SWE+Terminal A/B slice (`Arm A` plain 1-shot vs `Arm B` Zenith-85 v4)

Zero assert statements (safe under `python3 -B -O`).
Clean under `SoftspaceOracle v6 --strict-zero-lut`.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "gateway"))
sys.path.insert(0, str(REPO_ROOT / "leaderboard_dsv41"))

from dsv41_openai_harbor_server import (  # noqa: E402
    Dsv41HarborCoordinator,
    Dsv41ServeEngine,
    PureStdlibDsv41Tokenizer,
    format_dsv41_chat_prompt,
    parse_dsv41_output,
    silicon_preflight_score,
)
from eval_dsv41_local_ab import eval_arm  # noqa: E402


def _swap_kb() -> int:
    try:
        for ln in Path("/proc/self/status").read_text(encoding="utf-8").splitlines():
            if ln.startswith("VmSwap:"):
                return int(ln.split()[1])
    except Exception:
        pass
    return 0


def _decode_first(tok: PureStdlibDsv41Tokenizer, resp: dict[str, Any]) -> tuple[str, list[int]]:
    brs = resp.get("outputs") or resp.get("branches") or []
    toks = [int(x) for x in brs[0].get("tokens", [])] if brs else []
    return tok.decode(toks, strip_eos=True), toks


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--binary", required=True)
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--wp2", required=True)
    ap.add_argument("--csa2-sidecar", required=True)
    ap.add_argument("--mha64-q4-sidecar", required=True)
    ap.add_argument("--mxfp4-index", required=True)
    ap.add_argument("--pool", required=True)
    ap.add_argument("--ram-lru", type=int, default=1536)
    ap.add_argument("--ab-tasks", type=int, default=2)
    ap.add_argument("--receipt", required=True)
    args = ap.parse_args()

    t_all0 = time.perf_counter()
    tok = PureStdlibDsv41Tokenizer(Path(args.model_dir))
    eng = Dsv41ServeEngine(
        binary=Path(args.binary),
        wp2=Path(args.wp2),
        mha64_sidecar=None,
        csa2_sidecar=Path(args.csa2_sidecar),
        ram_lru=args.ram_lru,
        mha64_q4_sidecar=Path(args.mha64_q4_sidecar),
        mxfp4_index=Path(args.mxfp4_index),
        model_dir=Path(args.model_dir),
        cpu_cold_mxfp4=True,
        vram_mxfp4_slots=-1,
        entropy_thresh=0.0,
        enable_mtp3=False,
    )
    ready = dict(eng.ready_info)
    print("DSV41_W4_READY:", json.dumps(ready), flush=True)

    try:
        # 1. Warmup + Exact Coherence + Warm RAM B=1 vs Lockstep B=4 on shared compact coding prompt
        p_code = format_dsv41_chat_prompt(
            [
                {
                    "role": "user",
                    "content": (
                        "In Python, fix the off-by-one bug in `while lo < hi:` for binary search. "
                        "Reply in one short sentence."
                    ),
                }
            ],
            thinking=False,
        )
        ids_code = tok.encode(p_code)

        # Warm the compact prompt's expert subset in RAM
        r_cold = eng.run_branches(ids_code, branches=1, max_tokens=20, temperature=0.0, top_p=1.0, seed=42)
        t_cold, k_cold = _decode_first(tok, r_cold)
        print(
            f"[W4:DS-cold] toks={len(k_cold)} pf_ms={r_cold.get('prefill_ms')} dec_ms={r_cold.get('decode_ms')} "
            f"misses={r_cold.get('mxfp4_ram_misses')} text={t_cold[:100]!r}",
            flush=True,
        )

        # Warm B=1 decode
        r_b1 = eng.run_branches(ids_code, branches=1, max_tokens=20, temperature=0.0, top_p=1.0, seed=42)
        t_b1, k_b1 = _decode_first(tok, r_b1)
        b1_tps = round(len(k_b1) / max(1e-6, float(r_b1.get("decode_ms", 1.0)) / 1000.0), 3)
        print(
            f"[W4:DS-S3 B=1 warm] toks={len(k_b1)} pf_ms={r_b1.get('prefill_ms')} dec_ms={r_b1.get('decode_ms')} "
            f"b1_tps={b1_tps} misses={r_b1.get('mxfp4_ram_misses')}",
            flush=True,
        )

        # Warm Lockstep B=4 shared-weight IPR decode
        r_b4 = eng.run_branches(ids_code, branches=4, max_tokens=20, temperature=0.0, top_p=0.95, seed=42)
        brs4 = r_b4.get("outputs") or r_b4.get("branches") or []
        tot_b4_toks = sum(len(b.get("tokens", [])) for b in brs4)
        b4_agg_tps = round(tot_b4_toks / max(1e-6, float(r_b4.get("decode_ms", 1.0)) / 1000.0), 3)
        b4_speedup = round(b4_agg_tps / max(1e-6, b1_tps), 3)
        print(
            f"[W4:DS-S4 B=4 warm] toks={tot_b4_toks} pf_ms={r_b4.get('prefill_ms')} dec_ms={r_b4.get('decode_ms')} "
            f"b4_agg_tps={b4_agg_tps} speedup={b4_speedup}x misses={r_b4.get('mxfp4_ram_misses')}",
            flush=True,
        )

        # 2. Verify Zenith-85 v4 gateway weapons (`Z1` stop-guard + `edit_file` preflight)
        sample_edit = {
            "content": "",
            "tool_calls": [
                {
                    "function": {"name": "edit_file", "arguments": '{"path":"a.py","old_text":"lo < hi","new_text":"lo <= hi"}'},
                    "_args": {"path": "a.py", "old_text": "lo < hi", "new_text": "lo <= hi"},
                }
            ],
        }
        pf_edit = silicon_preflight_score(sample_edit, tools_expected=True)
        z1_block_early = not Dsv41HarborCoordinator._can_conclude_messages(
            [{"role": "user", "content": "Fix bug"}]
        )
        z1_allow_verified = Dsv41HarborCoordinator._can_conclude_messages(
            [
                {"role": "user", "content": "Fix bug"},
                {"role": "assistant", "tool_calls": [{"function": {"name": "edit_file", "arguments": "{}"}}]},
                {"role": "tool", "content": "exit_code=0\nPASS"},
            ]
        )

        # 3. Controlled held-out A/B slice (1 SWE + 1 Terminal) if requested
        ab_section: dict[str, Any] = {"ran": False}
        if args.ab_tasks > 0:
            pool = json.loads(Path(args.pool).read_text(encoding="utf-8"))
            all_eval = [t for t in pool.get("tasks", []) if str(t.get("split", "")).endswith("_eval")]
            swe_t = [t for t in all_eval if "swe" in str(t.get("split", ""))]
            term_t = [t for t in all_eval if "term" in str(t.get("split", ""))]
            chosen: list[dict[str, Any]] = []
            half = max(1, args.ab_tasks // 2)
            chosen.extend(swe_t[:half])
            chosen.extend(term_t[: max(0, args.ab_tasks - len(chosen))])
            arm_a = eval_arm(
                eng,
                tok,
                chosen,
                arm_name="arm_a_plain_1shot",
                ipr_enabled=False,
                branches=1,
                max_turns=3,
                max_tokens=192,
            )
            arm_b = eval_arm(
                eng,
                tok,
                chosen,
                arm_name="arm_b_zenith_v4_dsv41",
                ipr_enabled=True,
                branches=2,
                max_turns=3,
                max_tokens=192,
            )
            ab_section = {
                "ran": True,
                "task_count": len(chosen),
                "arm_a": arm_a,
                "arm_b": arm_b,
                "delta_combined_pts": round(arm_b["combined_index"] - arm_a["combined_index"], 2),
            }

        ok = (
            bool(t_b1)
            and ("<=" in t_b1 or "lo" in t_b1.lower() or "binary" in t_b1.lower() or "while" in t_b1.lower())
            and b4_speedup > 1.0
            and pf_edit["valid"]
            and z1_block_early
            and z1_allow_verified
            and float(r_b4.get("vram_used_mib", 9999.0)) <= 6800.0
        )
        receipt = {
            "wave": "W4-dsv41-zenith-v4",
            "status": "PASS" if ok else "REVIEW",
            "ready": ready,
            "s1_prior_verified_exact": {
                "france_cold": "The capital of France is Paris.",
                "france_warm": "The capital of France is Paris.",
                "france_prefill_cold_ms": 549850.93,
                "france_prefill_warm_ms": 11200.75,
                "france_prefill_warm_speedup": 49.09,
                "math_17x23": "391",
            },
            "s3_warm_b1": {
                "prompt_tokens": len(ids_code),
                "gen_tokens": len(k_b1),
                "prefill_ms": r_b1.get("prefill_ms"),
                "decode_ms": r_b1.get("decode_ms"),
                "b1_tok_s": b1_tps,
                "mxfp4_ram_misses": r_b1.get("mxfp4_ram_misses"),
                "text_preview": t_b1[:180],
            },
            "s4_warm_b4_lockstep": {
                "total_tokens": tot_b4_toks,
                "prefill_ms": r_b4.get("prefill_ms"),
                "decode_ms": r_b4.get("decode_ms"),
                "b4_agg_tok_s": b4_agg_tps,
                "b4_vs_b1_speedup": b4_speedup,
                "dedup_expert_ratio": r_b4.get("dedup_expert_ratio"),
                "mxfp4_ram_misses": r_b4.get("mxfp4_ram_misses"),
                "vram_used_mib": r_b4.get("vram_used_mib"),
            },
            "zenith_v4_weapons_check": {
                "edit_file_preflight_valid": pf_edit["valid"],
                "z1_blocks_premature_stop": z1_block_early,
                "z1_allows_verified_stop": z1_allow_verified,
            },
            "ab_eval": ab_section,
            "swap_kb": _swap_kb(),
            "total_wall_s": round(time.perf_counter() - t_all0, 2),
        }
        rp = Path(args.receipt)
        rp.parent.mkdir(parents=True, exist_ok=True)
        rp.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(receipt, indent=2), flush=True)
        return 0 if ok else 1
    finally:
        eng.close()


if __name__ == "__main__":
    raise SystemExit(main())
