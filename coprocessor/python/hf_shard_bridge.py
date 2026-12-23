#!/usr/bin/env python3
"""
hf_shard_bridge.py - Track L5: Shard Bridge for HyperFactored-IPR

Zero `assert` statements (safe under `python3 -B -O`), pure Python 3 stdlib, zero
hardcoded absolute user paths.

Integrates:
  1. `ContextVaultO1` (`<= 1 ms` U58 content-addressed crystal lookup)
  2. `BrFold` surgical span patching (patches ONLY failing line spans + N5 involutory rewind)
  3. `Brent p=1..6` repair cycle-breaker (detects and escapes periodic repair loops!)
"""

from __future__ import annotations

import hashlib
import json
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple


@dataclass
class BrFoldPatch:
    start_line: int
    end_line: int
    before_lines: List[str]
    after_lines: List[str]


class ContextVaultO1Bridge:
    """O(1) hashed crystal registry indexing Pure-Softspace headers (< 1 ms lookup)."""

    def __init__(self, include_dirs: List[Path]) -> None:
        self._by_symbol: Dict[str, Tuple[str, str]] = {}
        self._by_file: Dict[str, str] = {}
        t0 = time.perf_counter_ns()
        for inc in include_dirs:
            if not inc.exists():
                continue
            for hdr in sorted(inc.glob("*.h")):
                try:
                    txt = hdr.read_text(encoding="utf-8", errors="ignore")
                except OSError:
                    continue
                digest = hashlib.sha256(txt.encode("utf-8")).hexdigest()[:16]
                self._by_file[hdr.name] = digest
                for tok in ("ss_iseal_", "hf3_", "sc_bus_", "sc_rv32_", "sc_apex100_", "fmmz_", "bb144_"):
                    if tok in txt:
                        self._by_symbol[tok] = (hdr.name, digest)
        self.index_ms = (time.perf_counter_ns() - t0) / 1e6

    def lookup(self, prefix: str) -> Optional[Tuple[str, str]]:
        return self._by_symbol.get(prefix)

    @property
    def indexed_headers(self) -> int:
        return len(self._by_file)


class BrentCycleBreakerPy:
    """Detects and escapes repair cycles of period p in 1..6."""

    def __init__(self) -> None:
        self._history: List[str] = []
        self.escapes: int = 0

    def observe(self, state_text: str) -> int:
        dig = hashlib.sha256(state_text.encode("utf-8")).hexdigest()[:16]
        max_p = min(6, len(self._history))
        period = 0
        for p in range(1, max_p + 1):
            if self._history[-p] == dig:
                period = p
                self.escapes += 1
                break
        self._history.append(dig)
        return period


def brfold_apply(lines: List[str], patch: BrFoldPatch) -> List[str]:
    return lines[: patch.start_line] + patch.after_lines + lines[patch.end_line :]


def brfold_n5_unwind(lines: List[str], patch: BrFoldPatch) -> List[str]:
    new_end = patch.start_line + len(patch.after_lines)
    return lines[: patch.start_line] + patch.before_lines + lines[new_end:]


def run_selftest(repo_root: Path) -> Dict[str, object]:
    vault = ContextVaultO1Bridge([repo_root / "include"])
    t0 = time.perf_counter_ns()
    hit_l1 = vault.lookup("ss_iseal_")
    hit_l2 = vault.lookup("hf3_")
    hit_l4 = vault.lookup("sc_rv32_")
    hit_l5 = vault.lookup("sc_apex100_")
    lookup_us = (time.perf_counter_ns() - t0) / 1e3

    if not (hit_l1 and hit_l2 and hit_l4 and hit_l5):
        raise RuntimeError("ContextVaultO1Bridge missing expected HyperFactored-IPR crystals")

    # Simulate a period-3 repair cycle + Brent escape + N5 involutory rollback verification
    orig = [
        "uint32_t f(uint32_t x) {",
        "    return x + 1u; /* BUG_A */",
        "}",
    ]
    cycle_variants = [
        ["    return x + 2u; /* CYCLE_0 */"],
        ["    return x + 3u; /* CYCLE_1 */"],
        ["    return x + 1u; /* CYCLE_2 */"],
    ]
    brent = BrentCycleBreakerPy()
    cur = list(orig)
    detected_period = 0
    for step in range(9):
        p = BrFoldPatch(1, 2, [cur[1]], cycle_variants[step % 3])
        nxt = brfold_apply(cur, p)
        # Verify N5 unwind is bit-exact before advancing
        rewound = brfold_n5_unwind(nxt, p)
        if rewound != cur:
            raise RuntimeError("BrFold N5 unwind mismatch")
        cur = nxt
        per = brent.observe("\n".join(cur))
        if per > 0:
            detected_period = per
            # Escape cycle via surgical repair patch
            esc = BrFoldPatch(1, 2, [cur[1]], ["    return x ^ (x >> 1u); /* FIXED */"])
            cur = brfold_apply(cur, esc)
            break

    if detected_period != 3 or "/* FIXED */" not in cur[1]:
        raise RuntimeError(f"Expected period-3 Brent escape, got period={detected_period}")

    return {
        "indexed_headers": vault.indexed_headers,
        "index_ms": round(vault.index_ms, 3),
        "lookup_us": round(lookup_us, 3),
        "lookup_hits": {
            "L1": hit_l1[0],
            "L2": hit_l2[0],
            "L4": hit_l4[0],
            "L5": hit_l5[0],
        },
        "brent_detected_period": detected_period,
        "brent_escapes": brent.escapes,
        "brfold_n5_unwind_exact": True,
        "passed": True,
    }


if __name__ == "__main__":
    root = Path(__file__).resolve().parent.parent
    print(json.dumps(run_selftest(root), indent=2))
