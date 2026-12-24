#!/usr/bin/env python3
"""Wave DS2 - Pure-Softspace OpenAI /v1/chat/completions Server for DeepSeek-V4.1-Flash.

Compatible with Pi 1.10.0 and harbor-hf-jobs (OpenEvals/local-llm-leaderboard).
Drives native `bin/dsv41_gpu_session --serve` (Jolt 40-layer N3a + 64-head CSA2 + exact
4-source Compressor + exact mHC Sinkhorn + N5 prefix KV snapshots) amplified by all three
inference-time Pulsar x HyperFactored-IPR weapons:

  1. Parallel B = 1..4 shared-prefix IPR branching + Pulsar consensus fast-exit
     (`d_t = f_t cap r_t`, n3a = 0) + multi-language AST/Bash/JSON/DSML pre-flight
     + S13 Builder x Breaker head-to-head critique on decisive patch disagreements.
  2. O(1) SessionContextVaultO1 working-memory ledger + S17 Brent (p = 1..6) anti-loop pivot.
  3. Zero-contamination HWM1-sealed EngineeringVaultO1 surgical domain crystals.

Zero PyTorch, zero transformers, zero tiktoken, zero Ollama/vLLM/llama.cpp.
Zero assert statements (safe under `python3 -B -O`).
Clean under `SoftspaceOracle v6 --strict-zero-lut`.
"""

from __future__ import annotations

import argparse
import ast
import atexit
import hashlib
import json
import os
import re
import signal
import subprocess
import sys
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "leaderboard_dsv41"))
from engineering_vault_o1 import EngineeringVaultO1, SessionContextVaultO1  # noqa: E402
from shadow_sandbox_v1 import verify_patch_in_shadow_sandbox  # noqa: E402

DSML_TOK = "\uff5cDSML\uff5c"
BOS_TOK = "<\uff5cbegin\u2581of\u2581sentence\uff5c>"
EOS_TOK = "<\uff5cend\u2581of\u2581sentence\uff5c>"
SYS_TOK = "<\uff5cSystem\uff5c>"
USR_TOK = "<\uff5cUser\uff5c>"
AST_TOK = "<\uff5cAssistant\uff5c>"
THINK_OPEN = "<think>"
THINK_CLOSE = "</think>"

DSML_CALLS_RE = re.compile(
    r"<\uff5cDSML\uff5c\s*calls>(.*?)</\uff5cDSML\uff5c\s*calls>",
    re.DOTALL,
)
DSML_INVOKE_RE = re.compile(
    r"<\uff5cDSML\uff5c\s*invoke\s+name=\"([^\"]+)\"\s*>(.*?)</\uff5cDSML\uff5c\s*invoke>",
    re.DOTALL,
)
DSML_PARAM_RE = re.compile(
    r"<\uff5cDSML\uff5c\s*parameter\s+name=\"([^\"]+)\"\s+string=\"(true|false)\"\s*>(.*?)</\uff5cDSML\uff5c\s*parameter>",
    re.DOTALL,
)
FALLBACK_TOOL_CALL_RE = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.DOTALL)
CJK_RE = re.compile(r"[\u4e00-\u9fff\u3400-\u4dbf]")

# Pre-tokenization regex matching DeepSeek-V4.1 tokenizer.json sequence
_NUM_RE = re.compile(r"[0-9]{1,3}")
_CJK_SPLIT_RE = re.compile(r"[\u4e00-\u9fa5\u3040-\u309f\u30a0-\u30ff]+")
_WORD_SPLIT_RE = re.compile(
    r'[!"#$%&\'()*+,\-./:;<=>?@\[\\\]^_`{|}~][A-Za-z]+'
    r'|[^\r\nA-Za-z0-9!"#$%&\'()*+,\-./:;<=>?@\[\\\]^_`{|}~]?[A-Za-z]+'
    r'| ?[!"#$%&\'()*+,\-./:;<=>?@\[\\\]^_`{|}~]+[\r\n]*'
    r'|\s*[\r\n]+|\s+(?!\S)|\s+'
)


def _gpt2_bytes_to_unicode() -> tuple[dict[int, str], dict[str, int]]:
    bs = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
    cs = list(bs)
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    b2u = {b: chr(c) for b, c in zip(bs, cs)}
    u2b = {chr(c): b for b, c in zip(bs, cs)}
    return b2u, u2b


class PureStdlibDsv41Tokenizer:
    """Self-contained DeepSeek-V4.1-Flash ByteLevel BPE tokenizer reading tokenizer.json."""

    def __init__(self, model_dir: Path) -> None:
        tok_path = model_dir / "tokenizer.json"
        if not tok_path.exists():
            raise FileNotFoundError(f"tokenizer.json not found in {model_dir}")
        data = json.loads(tok_path.read_text(encoding="utf-8"))
        self.vocab: dict[str, int] = {str(k): int(v) for k, v in data["model"]["vocab"].items()}
        self.id_to_tok: dict[int, str] = {v: k for k, v in self.vocab.items()}
        self.special_to_id: dict[str, int] = {}
        self.id_to_special: dict[int, str] = {}
        for item in data.get("added_tokens", []):
            content = str(item["content"])
            tid = int(item["id"])
            self.special_to_id[content] = tid
            self.id_to_special[tid] = content
            self.id_to_tok[tid] = content

        self.bpe_ranks: dict[tuple[str, str], int] = {}
        for rank, merge in enumerate(data["model"].get("merges", [])):
            if isinstance(merge, str):
                parts = merge.split(" ", 1)
                if len(parts) == 2:
                    self.bpe_ranks[(parts[0], parts[1])] = rank
            elif isinstance(merge, list) and len(merge) == 2:
                self.bpe_ranks[(str(merge[0]), str(merge[1]))] = rank

        self.b2u, self.u2b = _gpt2_bytes_to_unicode()
        self._bpe_cache: dict[str, tuple[str, ...]] = {}

        # Active special tokens needed for chat/DSML encoding (sorted longest-first)
        active_specials = [
            tok
            for tok in self.special_to_id
            if "place\u2581holder" not in tok and "place_holder" not in tok
        ]
        active_specials.sort(key=len, reverse=True)
        self._special_re = re.compile("(" + "|".join(re.escape(s) for s in active_specials) + ")") if active_specials else None

    def _split_isolated(self, text: str, pattern: re.Pattern[str]) -> list[str]:
        out: list[str] = []
        pos = 0
        for m in pattern.finditer(text):
            if m.start() > pos:
                out.append(text[pos : m.start()])
            out.append(m.group(0))
            pos = m.end()
        if pos < len(text):
            out.append(text[pos:])
        return out

    def _pretokenize(self, text: str) -> list[str]:
        chunks = [text]
        for pat in (_NUM_RE, _CJK_SPLIT_RE, _WORD_SPLIT_RE):
            nxt: list[str] = []
            for ch in chunks:
                if not ch:
                    continue
                nxt.extend(self._split_isolated(ch, pat))
            chunks = nxt
        return chunks

    def _bpe(self, token_u: str) -> tuple[str, ...]:
        cached = self._bpe_cache.get(token_u)
        if cached is not None:
            return cached
        word = list(token_u)
        if len(word) <= 1:
            res = tuple(word)
            self._bpe_cache[token_u] = res
            return res
        while len(word) > 1:
            best_rank = None
            best_pair = None
            for i in range(len(word) - 1):
                pair = (word[i], word[i + 1])
                rk = self.bpe_ranks.get(pair)
                if rk is not None and (best_rank is None or rk < best_rank):
                    best_rank = rk
                    best_pair = pair
            if best_pair is None:
                break
            first, second = best_pair
            merged: list[str] = []
            i = 0
            n = len(word)
            while i < n:
                if i + 1 < n and word[i] == first and word[i + 1] == second:
                    merged.append(first + second)
                    i += 2
                else:
                    merged.append(word[i])
                    i += 1
            word = merged
        res = tuple(word)
        if len(self._bpe_cache) < 65536:
            self._bpe_cache[token_u] = res
        return res

    def encode(self, text: str) -> list[int]:
        if not text:
            return []
        segments = self._special_re.split(text) if self._special_re is not None else [text]
        ids: list[int] = []
        for seg in segments:
            if not seg:
                continue
            sid = self.special_to_id.get(seg)
            if sid is not None:
                ids.append(sid)
                continue
            for piece in self._pretokenize(seg):
                piece_u = "".join(self.b2u[b] for b in piece.encode("utf-8"))
                for sub in self._bpe(piece_u):
                    tid = self.vocab.get(sub)
                    if tid is not None:
                        ids.append(tid)
                    else:
                        for ch in sub:
                            cid = self.vocab.get(ch)
                            if cid is not None:
                                ids.append(cid)
        return ids

    def decode(self, ids: list[int], strip_eos: bool = True) -> str:
        byte_buf = bytearray()
        out_parts: list[str] = []
        for tid in ids:
            if tid in self.id_to_special:
                if byte_buf:
                    out_parts.append(byte_buf.decode("utf-8", errors="replace"))
                    byte_buf.clear()
                sp = self.id_to_special[tid]
                if strip_eos and sp in (EOS_TOK, BOS_TOK, "<|EOT|>", "<\uff5c\u2581pad\u2581\uff5c>"):
                    continue
                out_parts.append(sp)
            else:
                tok = self.id_to_tok.get(tid, "")
                for ch in tok:
                    b = self.u2b.get(ch)
                    if b is not None:
                        byte_buf.append(b)
                    else:
                        if byte_buf:
                            out_parts.append(byte_buf.decode("utf-8", errors="replace"))
                            byte_buf.clear()
                        out_parts.append(ch)
        if byte_buf:
            out_parts.append(byte_buf.decode("utf-8", errors="replace"))
        return "".join(out_parts)


def _content_to_str(content: Any) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for blk in content:
            if isinstance(blk, str):
                parts.append(blk)
            elif isinstance(blk, dict) and blk.get("type") == "text":
                parts.append(str(blk.get("text", "")))
        return "\n\n".join(parts)
    return str(content)


def render_dsv41_tools_block(tools: list[dict[str, Any]]) -> str:
    schemas: list[str] = []
    for t in tools:
        fn = t.get("function", t) if isinstance(t, dict) else {}
        schemas.append(json.dumps(fn, ensure_ascii=False, separators=(",", ":")))
    return (
        "## Tools\n\n"
        'You have access to a set of tools to help answer the user\'s question. '
        f'You can invoke tools by writing a "<{DSML_TOK} calls>" block like the following:\n\n'
        f"<{DSML_TOK} calls>\n"
        f'<{DSML_TOK} invoke name="$TOOL_NAME">\n'
        f'<{DSML_TOK} parameter name="$PARAMETER_NAME" string="true|false">$PARAMETER_VALUE</{DSML_TOK} parameter>\n'
        "...\n"
        f"</{DSML_TOK} invoke>\n"
        f"</{DSML_TOK} calls>\n\n"
        'String parameters should be specified as is and set `string="true"`. '
        'For all other types (numbers, booleans, arrays, objects), pass the value in JSON format and set `string="false"`.\n\n'
        "If thinking_mode is enabled (triggered by <think>), you MUST output your complete reasoning "
        "inside <think>...</think> BEFORE any tool calls or final response.\n\n"
        "Otherwise, output directly after </think> with tool calls or final response.\n\n"
        "### Available Tool Schemas\n\n"
        + "\n".join(schemas)
        + "\n\nYou MUST strictly follow the above defined tool name and parameter schemas to invoke tool calls.\n"
    )


def format_dsv41_chat_prompt(
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]] | None = None,
    *,
    thinking: bool = True,
    reasoning_effort: str | int = "high",
    extra_system_hint: str = "",
) -> str:
    """Render OpenAI messages + tools into exact official DeepSeek-V4.1-Flash DSML prompt."""
    effort_map = {"none": 75, "minimal": 50, "low": 50, "medium": 75, "high": 75, "xhigh": 75, "max": 100}
    if isinstance(reasoning_effort, int):
        budget = max(1, min(100, reasoning_effort))
    else:
        budget = effort_map.get(str(reasoning_effort).lower(), 75)
        if str(reasoning_effort).lower() == "none":
            thinking = False

    # Merge tool responses into preceding/new user turns matching chat_template.jinja
    merged: list[dict[str, Any]] = []
    for m in messages:
        role = str(m.get("role", "user"))
        if role == "tool":
            tc = f"<tool_result>{_content_to_str(m.get('content', ''))}</tool_result>"
            if merged and merged[-1]["role"] == "user":
                merged[-1]["parts"].append(tc)
            else:
                merged.append({"role": "user", "parts": [tc]})
        elif role == "user":
            txt = _content_to_str(m.get("content", ""))
            if merged and merged[-1]["role"] == "user":
                merged[-1]["parts"].append(txt)
            else:
                merged.append({"role": "user", "parts": [txt]})
        elif role == "system":
            merged.append({"role": "system", "content": _content_to_str(m.get("content", ""))})
        else:
            merged.append(dict(m))

    has_tools = bool(tools)
    sys_content = ""
    if merged and merged[0]["role"] == "system":
        sys_content = merged[0]["content"]
        body_msgs = merged[1:]
    else:
        body_msgs = merged

    if extra_system_hint:
        sys_content = (sys_content + "\n\n" + extra_system_hint).strip() if sys_content else extra_system_hint

    out: list[str] = [BOS_TOK]
    if thinking or sys_content or has_tools:
        out.append(SYS_TOK)
        if thinking:
            out.append(f"Reasoning Effort: {budget} (range 1-100, the higher the value, the more thorough the reasoning)\n\n")
        if sys_content:
            out.append(sys_content)
        if has_tools and tools:
            if sys_content:
                out.append("\n\n")
            out.append(render_dsv41_tools_block(tools))

    for idx, m in enumerate(body_msgs):
        role = m["role"]
        if role == "system":
            out.append(SYS_TOK)
            out.append(m.get("content", ""))
        elif role == "user":
            out.append(USR_TOK)
            out.append("\n\n".join(p for p in m.get("parts", []) if p))
            if idx + 1 < len(body_msgs) and body_msgs[idx + 1]["role"] == "assistant":
                out.append(AST_TOK + (THINK_OPEN if thinking else THINK_CLOSE))
        elif role == "assistant":
            rc = m.get("reasoning_content") or m.get("thinking") or ""
            if thinking and (has_tools or idx == len(body_msgs) - 1):
                out.append(str(rc) + THINK_CLOSE)
            out.append(_content_to_str(m.get("content", "")))
            tcs = m.get("tool_calls") or []
            if tcs:
                invokes: list[str] = []
                for tc in tcs:
                    fn = tc.get("function", {}) if isinstance(tc, dict) else {}
                    fname = str(fn.get("name", ""))
                    raw_args = fn.get("arguments", {})
                    if isinstance(raw_args, str):
                        try:
                            args_d = json.loads(raw_args)
                        except Exception:
                            args_d = {}
                    elif isinstance(raw_args, dict):
                        args_d = raw_args
                    else:
                        args_d = {}
                    plines: list[str] = []
                    for k, v in args_d.items():
                        is_s = isinstance(v, str)
                        val_s = v if is_s else json.dumps(v, ensure_ascii=False)
                        plines.append(
                            f'<{DSML_TOK} parameter name="{k}" string="{"true" if is_s else "false"}">{val_s}</{DSML_TOK} parameter>'
                        )
                    invokes.append(
                        f'<{DSML_TOK} invoke name="{fname}">\n' + "\n".join(plines) + f"\n</{DSML_TOK} invoke>"
                    )
                out.append(f"\n\n<{DSML_TOK} calls>\n" + "\n".join(invokes) + f"\n</{DSML_TOK} calls>")
            out.append(EOS_TOK)

    # Generation prompt for next assistant turn
    out.append(AST_TOK + (THINK_OPEN if thinking else THINK_CLOSE))
    return "".join(out)


def parse_dsv41_output(raw_text: str, allowed_tools: set[str] | None = None) -> dict[str, Any]:
    """Parse <think>...</think> and official DSML calls (plus <tool_call> JSON fallback)."""
    text = raw_text
    reasoning = ""
    tc_idx = text.find(THINK_CLOSE)
    if tc_idx != -1:
        to_idx = text.find(THINK_OPEN)
        if to_idx != -1 and to_idx < tc_idx:
            reasoning = text[to_idx + len(THINK_OPEN) : tc_idx].strip()
        else:
            reasoning = text[:tc_idx].strip()
        text = text[tc_idx + len(THINK_CLOSE) :].lstrip()
    elif THINK_OPEN in text:
        to_idx = text.find(THINK_OPEN)
        reasoning = text[to_idx + len(THINK_OPEN) :].strip()
        text = text[:to_idx].strip()

    tool_calls: list[dict[str, Any]] = []
    clean_text = text.replace(THINK_OPEN, "").replace(THINK_CLOSE, "").strip()

    for blk_m in DSML_CALLS_RE.finditer(text):
        blk = blk_m.group(1)
        for inv_m in DSML_INVOKE_RE.finditer(blk):
            fname = inv_m.group(1).strip()
            if allowed_tools and fname not in allowed_tools:
                continue
            args_d: dict[str, Any] = {}
            for pm in DSML_PARAM_RE.finditer(inv_m.group(2)):
                pname = pm.group(1).strip()
                is_str = pm.group(2) == "true"
                pval = pm.group(3)
                if is_str:
                    args_d[pname] = pval
                else:
                    try:
                        args_d[pname] = json.loads(pval.strip())
                    except Exception:
                        args_d[pname] = pval.strip()
            tool_calls.append(
                {
                    "id": f"call_{uuid.uuid4().hex[:16]}",
                    "type": "function",
                    "function": {"name": fname, "arguments": json.dumps(args_d, ensure_ascii=False)},
                    "_args": args_d,
                }
            )
    clean_text = DSML_CALLS_RE.sub("", clean_text).strip()

    if not tool_calls:
        for fm in FALLBACK_TOOL_CALL_RE.finditer(clean_text):
            try:
                obj = json.loads(fm.group(1))
                fname = str(obj.get("name", "")).strip()
                if allowed_tools and fname not in allowed_tools:
                    continue
                args_d = obj.get("arguments", {})
                if isinstance(args_d, str):
                    args_d = json.loads(args_d)
                if isinstance(args_d, dict) and fname:
                    tool_calls.append(
                        {
                            "id": f"call_{uuid.uuid4().hex[:16]}",
                            "type": "function",
                            "function": {"name": fname, "arguments": json.dumps(args_d, ensure_ascii=False)},
                            "_args": args_d,
                        }
                    )
            except Exception:
                pass
        if tool_calls:
            clean_text = FALLBACK_TOOL_CALL_RE.sub("", clean_text).strip()

    return {
        "reasoning_content": reasoning,
        "content": clean_text,
        "tool_calls": tool_calls,
    }


def _check_balanced_delims(code: str) -> bool:
    stack: list[str] = []
    pairs = {")": "(", "]": "[", "}": "{"}
    in_str = ""
    esc = False
    for ch in code:
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == in_str:
                in_str = ""
            continue
        if ch in ('"', "'"):
            in_str = ch
        elif ch in "([{":
            stack.append(ch)
        elif ch in ")]}":
            if not stack or stack[-1] != pairs[ch]:
                return False
            stack.pop()
    return not stack and not in_str


def silicon_preflight_score(parsed: dict[str, Any], tools_expected: bool) -> dict[str, Any]:
    """Zero-token Silicon Pre-Flight Verifier (< 2 ms) over DSML schema + multi-lang syntax/AST."""
    tcs = parsed["tool_calls"]
    content = parsed["content"]
    score = 0
    valid = True
    reasons: list[str] = []

    if tools_expected and not tcs and not content:
        return {"valid": False, "score": -100, "action_hash": 0, "reasons": ["empty_output"]}

    if tcs:
        score += 40
        canon_parts: list[str] = []
        for tc in tcs:
            fn = tc["function"]["name"]
            args = tc.get("_args", {})
            canon_parts.append(f"{fn}:{json.dumps(args, sort_keys=True, separators=(',', ':'))}")
            if fn in ("write_file", "write"):
                path = str(args.get("path", ""))
                body = str(args.get("content", ""))
                if not path or not body:
                    valid = False
                    score -= 60
                    reasons.append("empty_write")
                else:
                    sb = verify_patch_in_shadow_sandbox(path, body, timeout_s=3.0)
                    if sb["ok"]:
                        score += 30
                    else:
                        valid = False
                        score -= 80
                        reasons.append(f"shadow_{sb['check']}")
                    if path.endswith((".ts", ".go")) and not _check_balanced_delims(body):
                        valid = False
                        score -= 60
                        reasons.append("unbalanced_braces")
            elif fn in ("edit_file", "edit"):
                path = str(args.get("path", ""))
                old_s = str(args.get("old_text", args.get("old_str", "")))
                new_s = str(args.get("new_text", args.get("new_str", "")))
                if path and old_s and old_s != new_s:
                    score += 32
                else:
                    valid = False
                    score -= 60
                    reasons.append("invalid_edit")
            elif fn == "bash":
                cmd = str(args.get("command", "")).strip()
                if not cmd:
                    valid = False
                    score -= 60
                    reasons.append("empty_bash")
                else:
                    proc = subprocess.run(["bash", "-n", "-c", cmd], capture_output=True, text=True, timeout=2)
                    if proc.returncode == 0:
                        score += 25
                    else:
                        valid = False
                        score -= 70
                        reasons.append("bash_syntax_err")
            elif fn in ("read_file", "read"):
                if str(args.get("path", "")).strip():
                    score += 15
                else:
                    valid = False
                    score -= 50
        action_key = "|".join(canon_parts)
    else:
        if len(content) >= 2:
            score += 20
        action_key = "text:" + content[:160].strip()

    if len(CJK_RE.findall(content)) > 0:
        score -= 10
        reasons.append("cjk_leak")

    ahash = int.from_bytes(hashlib.blake2b(action_key.encode("utf-8"), digest_size=8).digest(), "little")
    return {"valid": valid, "score": score, "action_hash": ahash, "reasons": reasons}


def pulsar_consensus_collapse(scored_branches: list[dict[str, Any]]) -> dict[str, Any]:
    """Pulsar d_t = f_t cap r_t consensus gate with n3a = 0 fast-exit & Breaker trigger."""
    valid_idxs = [i for i, b in enumerate(scored_branches) if b["preflight"]["valid"]]
    if not valid_idxs:
        best = max(range(len(scored_branches)), key=lambda i: scored_branches[i]["preflight"]["score"])
        return {"winner_idx": best, "runner_up_idx": best, "mode": "fallback_best", "consensus_votes": 0}

    votes: dict[int, int] = {}
    for i in valid_idxs:
        hi = scored_branches[i]["preflight"]["action_hash"]
        votes[i] = sum(1 for j in valid_idxs if scored_branches[j]["preflight"]["action_hash"] == hi)

    best = max(valid_idxs, key=lambda i: (scored_branches[i]["preflight"]["score"] + 25 * votes[i], -i))
    best_h = scored_branches[best]["preflight"]["action_hash"]
    distinct = [i for i in valid_idxs if scored_branches[i]["preflight"]["action_hash"] != best_h]
    runner = max(distinct, key=lambda i: (scored_branches[i]["preflight"]["score"] + 25 * votes[i], -i)) if distinct else best

    if votes[best] >= 2:
        mode = "pulsar_fast_exit_n3a_0"
    elif not distinct:
        mode = "single_survivor"
    else:
        mode = "breaker_critique"
    return {
        "winner_idx": best,
        "runner_up_idx": runner,
        "mode": mode,
        "consensus_votes": votes[best],
    }


class Dsv41ServeEngine:
    """Persistent subprocess wrapper over `bin/dsv41_gpu_session --serve` with synchronous cleanup."""

    def __init__(
        self,
        binary: Path,
        wp2: Path,
        mha64_sidecar: Path | None,
        csa2_sidecar: Path,
        ram_lru: int = 2048,
        *,
        mha64_q4_sidecar: Path | None = None,
        mxfp4_index: Path | None = None,
        model_dir: Path | None = None,
        cpu_cold_mxfp4: bool = False,
        vram_mxfp4_slots: int = -1,
        entropy_thresh: float = 0.0,
        enable_mtp3: bool = False,
    ) -> None:
        self._lock = threading.Lock()
        self.cmd = [
            str(binary),
            "--serve",
            "--wp2",
            str(wp2),
            "--csa2-sidecar",
            str(csa2_sidecar),
            "--ram-lru",
            str(ram_lru),
        ]
        if mha64_q4_sidecar is not None:
            self.cmd.extend(["--mha64-q4-sidecar", str(mha64_q4_sidecar)])
        elif mha64_sidecar is not None:
            self.cmd.extend(["--mha64-sidecar", str(mha64_sidecar)])
        if mxfp4_index is not None and model_dir is not None:
            self.cmd.extend(["--mxfp4-index", str(mxfp4_index), "--model-dir", str(model_dir)])
        if cpu_cold_mxfp4:
            self.cmd.append("--cpu-cold-mxfp4")
        if vram_mxfp4_slots >= 0:
            self.cmd.extend(["--vram-mxfp4-slots", str(int(vram_mxfp4_slots))])
        if entropy_thresh > 0.0:
            self.cmd.extend(["--entropy-thresh", f"{float(entropy_thresh):.3f}"])
        if enable_mtp3:
            self.cmd.append("--mtp3")
        self.proc = subprocess.Popen(
            self.cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
        )
        ready_line = self.proc.stdout.readline().strip() if self.proc.stdout else ""
        if not ready_line.startswith("{"):
            err = self.proc.stderr.read() if self.proc.stderr else ""
            raise RuntimeError(f"dsv41_gpu_session failed to start: {ready_line!r} stderr={err[-400:]!r}")
        self.ready_info = json.loads(ready_line)
        atexit.register(self.close)

    def run_branches(
        self,
        prompt_ids: list[int],
        *,
        branches: int = 1,
        max_tokens: int = 256,
        temperature: float = 0.0,
        top_p: float = 0.95,
        seed: int = 42,
    ) -> dict[str, Any]:
        branches = max(1, min(4, int(branches)))
        tok_csv = ",".join(str(int(t)) for t in prompt_ids)
        line = f"RUN {branches}|{int(max_tokens)}|{float(temperature):.4f}|{float(top_p):.4f}|{int(seed)}|{tok_csv}\n"
        with self._lock:
            if self.proc.stdin is None or self.proc.stdout is None:
                raise RuntimeError("dsv41_gpu_session pipes closed")
            self.proc.stdin.write(line)
            self.proc.stdin.flush()
            resp = self.proc.stdout.readline().strip()
            if not resp.startswith("{"):
                raise RuntimeError(f"dsv41_gpu_session returned invalid response: {resp!r}")
            return json.loads(resp)

    def close(self) -> None:
        proc = getattr(self, "proc", None)
        if proc is None or proc.poll() is not None:
            return
        try:
            if proc.stdin:
                proc.stdin.write("QUIT\n")
                proc.stdin.flush()
            proc.wait(timeout=5)
        except Exception:
            try:
                proc.terminate()
                proc.wait(timeout=3)
            except Exception:
                proc.kill()


class Dsv41HarborCoordinator:
    """Executes plain 1-shot OR full 4-weapon Pulsar x HyperFactored-IPR turns."""

    def __init__(
        self,
        engine: Dsv41ServeEngine,
        tokenizer: PureStdlibDsv41Tokenizer,
        *,
        model_id: str = "deepseek-v4.1-flash-softspace-jolt",
        ipr_enabled: bool = True,
        default_branches: int = 4,
        strict_openevals: bool = False,
    ) -> None:
        self.engine = engine
        self.tokenizer = tokenizer
        self.model_id = model_id
        self.strict_openevals = bool(strict_openevals)
        self.ipr_enabled = False if self.strict_openevals else ipr_enabled
        self.default_branches = 1 if self.strict_openevals else max(1, min(4, default_branches))
        self.vault = EngineeringVaultO1()
        self.metrics: dict[str, Any] = {
            "requests": 0,
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "pulsar_fast_exits": 0,
            "breaker_critiques": 0,
            "brent_pivots": 0,
            "crystals_injected": 0,
            "preflight_pruned_branches": 0,
            "z1_stop_guard_recoveries": 0,
            "wall_ms_total": 0.0,
        }

    @staticmethod
    def _can_conclude_messages(messages: list[dict[str, Any]]) -> bool:
        """Wave Z1: Allow prose-only stop only after a mutating action followed by a passing check."""
        mutated = False
        verified_after = False
        for m in messages:
            role = m.get("role")
            if role == "assistant":
                for tc in (m.get("tool_calls") or []):
                    fn = str((tc.get("function") or {}).get("name", ""))
                    if fn in ("write_file", "write", "edit_file", "edit"):
                        mutated = True
                        verified_after = False
                    elif fn == "bash":
                        raw_a = str((tc.get("function") or {}).get("arguments", ""))
                        if not any(ro in raw_a for ro in ("cat ", "ls ", "head ", "tail ", "grep ", "find ")):
                            mutated = True
                            verified_after = False
            elif role == "tool":
                body = _content_to_str(m.get("content", ""))
                if mutated and ("exit_code=0" in body or "PASS" in body or "ok" in body.lower()):
                    verified_after = True
        return mutated and verified_after

    def handle_chat(self, req: dict[str, Any]) -> dict[str, Any]:
        t0 = time.perf_counter()
        messages = list(req.get("messages", []))
        tools = req.get("tools") or None
        allowed_tools = {
            str((t.get("function") or t).get("name", ""))
            for t in (tools or [])
            if isinstance(t, dict)
        } or None

        max_tokens = int(req.get("max_tokens") or req.get("max_completion_tokens") or 512)
        max_tokens = max(1, min(max_tokens, 32768))
        temperature = float(req.get("temperature", 0.0 if not self.ipr_enabled else 0.35))
        top_p = float(req.get("top_p", 0.95))
        seed = int(req.get("seed", 42))
        reasoning_effort = req.get("reasoning_effort", "high")
        thinking = bool(req.get("enable_thinking", True))
        branches = 1 if self.strict_openevals else int(req.get("ipr_branches", self.default_branches if self.ipr_enabled else 1))
        if not self.ipr_enabled or self.strict_openevals:
            branches = 1

        extra_hints: list[str] = []
        brent_period = 0
        if self.ipr_enabled:
            ledger = SessionContextVaultO1()
            ledger.ingest_messages(messages)
            brent_period = ledger.detect_brent_period(max_period=6)
            slot0 = ledger.render_slot0_hint()
            if slot0:
                extra_hints.append(slot0)
                if brent_period > 0:
                    self.metrics["brent_pivots"] += 1
            joined_user = "\n".join(_content_to_str(m.get("content", "")) for m in messages if m.get("role") in ("user", "tool"))
            crystal = self.vault.retrieve_surgical(joined_user, max_crystals=2)
            if crystal:
                extra_hints.append(crystal)
                self.metrics["crystals_injected"] += 1

        prompt_str = format_dsv41_chat_prompt(
            messages,
            tools=tools,
            thinking=thinking,
            reasoning_effort=reasoning_effort,
            extra_system_hint="\n".join(extra_hints),
        )
        prompt_ids = self.tokenizer.encode(prompt_str)
        raw_out = self.engine.run_branches(
            prompt_ids,
            branches=branches,
            max_tokens=max_tokens,
            temperature=temperature if branches > 1 else float(req.get("temperature", 0.0)),
            top_p=top_p,
            seed=seed,
        )

        scored: list[dict[str, Any]] = []
        for br in (raw_out.get("outputs") or raw_out.get("branches") or []):
            toks = [int(t) for t in br.get("tokens", [])]
            txt = self.tokenizer.decode(toks, strip_eos=True)
            parsed = parse_dsv41_output(txt, allowed_tools=allowed_tools)
            pf = silicon_preflight_score(parsed, tools_expected=bool(tools))
            if not pf["valid"]:
                self.metrics["preflight_pruned_branches"] += 1
            scored.append({"tokens": toks, "text": txt, "parsed": parsed, "preflight": pf})

        if not scored:
            scored.append(
                {
                    "tokens": [],
                    "text": "",
                    "parsed": {"reasoning_content": "", "content": "", "tool_calls": []},
                    "preflight": {"valid": False, "score": -100, "action_hash": 0, "reasons": ["no_branch"]},
                }
            )

        decision = pulsar_consensus_collapse(scored)
        winner_idx = decision["winner_idx"]

        if self.ipr_enabled and decision["mode"] == "pulsar_fast_exit_n3a_0":
            self.metrics["pulsar_fast_exits"] += 1
        elif self.ipr_enabled and decision["mode"] == "breaker_critique" and len(scored) >= 2:
            # S13 Builder x Breaker concise head-to-head verification on decisive write/edit disagreement
            a_idx = decision["winner_idx"]
            b_idx = decision["runner_up_idx"]
            a_tcs = scored[a_idx]["parsed"]["tool_calls"]
            b_tcs = scored[b_idx]["parsed"]["tool_calls"]
            if a_tcs and b_tcs and any(tc["function"]["name"] in ("write_file", "bash") for tc in a_tcs + b_tcs):
                self.metrics["breaker_critiques"] += 1
                crit_prompt = (
                    "Two candidate tool actions were proposed for the current step.\n"
                    f"Candidate A: {json.dumps(a_tcs[0]['function'], ensure_ascii=False)[:600]}\n"
                    f"Candidate B: {json.dumps(b_tcs[0]['function'], ensure_ascii=False)[:600]}\n"
                    "Reply with ONLY a single character: A or B, selecting the more accurate, bug-free action."
                )
                crit_msgs = messages[-2:] + [{"role": "user", "content": crit_prompt}]
                crit_ids = self.tokenizer.encode(
                    format_dsv41_chat_prompt(crit_msgs, tools=None, thinking=False, reasoning_effort="none")
                )
                crit_raw = self.engine.run_branches(crit_ids, branches=1, max_tokens=8, temperature=0.0, top_p=1.0, seed=seed + 99)
                c_brs = crit_raw.get("outputs") or crit_raw.get("branches") or [{}]
                c_toks = c_brs[0].get("tokens", [])
                c_txt = self.tokenizer.decode([int(t) for t in c_toks], strip_eos=True).strip().upper()
                if c_txt.startswith("B"):
                    winner_idx = b_idx

        win = scored[winner_idx]
        parsed_win = win["parsed"]
        # Wave Z1 Premature-Stop Guard: if tools are enabled and the agent tries to finish without
        # mutating + verifying the workspace, execute one surgical tool-enforcement recovery turn.
        if (
            self.ipr_enabled
            and bool(tools)
            and (not parsed_win["tool_calls"])
            and (not self._can_conclude_messages(messages))
        ):
            self.metrics["z1_stop_guard_recoveries"] += 1
            rec_msgs = list(messages) + [
                {
                    "role": "user",
                    "content": (
                        "You have not yet applied and verified the fix via tool calls. "
                        "Do NOT reply with prose only: emit an official DSML tool call (`edit_file`, `write_file`, or `bash`) "
                        "to apply the fix or run the verification test right now."
                    ),
                }
            ]
            rec_prompt = format_dsv41_chat_prompt(
                rec_msgs,
                tools=tools,
                thinking=False,
                reasoning_effort="none",
                extra_system_hint="\n".join(extra_hints),
            )
            rec_ids = self.tokenizer.encode(rec_prompt)
            rec_raw = self.engine.run_branches(
                rec_ids, branches=1, max_tokens=min(max_tokens, 384), temperature=0.0, top_p=1.0, seed=seed + 131
            )
            r_brs = rec_raw.get("outputs") or rec_raw.get("branches") or []
            if r_brs:
                r_toks = [int(t) for t in r_brs[0].get("tokens", [])]
                r_txt = self.tokenizer.decode(r_toks, strip_eos=True)
                r_parsed = parse_dsv41_output(r_txt, allowed_tools=allowed_tools)
                if r_parsed["tool_calls"]:
                    win = {"tokens": r_toks, "text": r_txt, "parsed": r_parsed, "preflight": silicon_preflight_score(r_parsed, tools_expected=True)}
                    parsed_win = r_parsed
        clean_tcs = [
            {"id": tc["id"], "type": tc["type"], "function": tc["function"]}
            for tc in parsed_win["tool_calls"]
        ]
        wall_ms = (time.perf_counter() - t0) * 1000.0
        comp_toks = len(win["tokens"])
        self.metrics["requests"] += 1
        self.metrics["prompt_tokens"] += len(prompt_ids)
        self.metrics["completion_tokens"] += comp_toks
        self.metrics["wall_ms_total"] += wall_ms

        msg_out: dict[str, Any] = {
            "role": "assistant",
            "content": parsed_win["content"] if parsed_win["content"] or not clean_tcs else None,
        }
        if parsed_win["reasoning_content"]:
            msg_out["reasoning_content"] = parsed_win["reasoning_content"]
        if clean_tcs:
            msg_out["tool_calls"] = clean_tcs

        return {
            "id": f"chatcmpl-{uuid.uuid4().hex[:20]}",
            "object": "chat.completion",
            "created": int(time.time()),
            "model": str(req.get("model", self.model_id)),
            "choices": [
                {
                    "index": 0,
                    "message": msg_out,
                    "finish_reason": "tool_calls" if clean_tcs else "stop",
                }
            ],
            "usage": {
                "prompt_tokens": len(prompt_ids),
                "completion_tokens": comp_toks,
                "total_tokens": len(prompt_ids) + comp_toks,
            },
            "softspace_meta": {
                "ipr_enabled": self.ipr_enabled,
                "branches_executed": len(scored),
                "decision_mode": decision["mode"],
                "consensus_votes": decision["consensus_votes"],
                "brent_period": brent_period,
                "wall_ms": round(wall_ms, 2),
                "engine_tok_s": raw_out.get("tok_s", 0.0),
            },
        }


def make_handler(coord: Dsv41HarborCoordinator):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            return

        def _send_json(self, code: int, payload: dict[str, Any]) -> None:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            if self.path == "/health":
                self._send_json(200, {"status": "ok", "engine": coord.engine.ready_info})
            elif self.path == "/v1/models":
                self._send_json(
                    200,
                    {
                        "object": "list",
                        "data": [
                            {
                                "id": coord.model_id,
                                "object": "model",
                                "owned_by": "aquarius-lab",
                                "context_length": 262144,
                            }
                        ],
                    },
                )
            elif self.path == "/v1/metrics":
                self._send_json(200, {"metrics": coord.metrics, "vault": coord.vault.metadata()})
            else:
                self._send_json(404, {"error": "not_found"})

        def do_POST(self) -> None:
            path = self.path.split("?", 1)[0]
            if path == "/apply-template":
                clen = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(clen) if clen > 0 else b"{}"
                req = json.loads(raw.decode("utf-8"))
                rendered = format_dsv41_chat_prompt(
                    list(req.get("messages", [])),
                    tools=req.get("tools") or None,
                    thinking=bool(req.get("enable_thinking", True)),
                    reasoning_effort=req.get("reasoning_effort", "high"),
                )
                self._send_json(200, {"prompt": rendered})
                return
            if path != "/v1/chat/completions":
                self._send_json(404, {"error": "not_found"})
                return
            clen = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(clen) if clen > 0 else b"{}"
            req = json.loads(raw.decode("utf-8"))
            resp = coord.handle_chat(req)
            if bool(req.get("stream", False)):
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-cache")
                self.end_headers()
                choice = resp["choices"][0]
                msg = choice["message"]
                delta: dict[str, Any] = {"role": "assistant"}
                if msg.get("reasoning_content"):
                    delta["reasoning_content"] = msg["reasoning_content"]
                if msg.get("content") is not None:
                    delta["content"] = msg["content"]
                if msg.get("tool_calls"):
                    delta["tool_calls"] = [
                        {"index": idx, **tc} for idx, tc in enumerate(msg["tool_calls"])
                    ]
                chunk1 = {
                    "id": resp["id"],
                    "object": "chat.completion.chunk",
                    "created": resp["created"],
                    "model": resp["model"],
                    "choices": [{"index": 0, "delta": delta, "finish_reason": None}],
                }
                chunk2 = {
                    "id": resp["id"],
                    "object": "chat.completion.chunk",
                    "created": resp["created"],
                    "model": resp["model"],
                    "choices": [{"index": 0, "delta": {}, "finish_reason": choice["finish_reason"]}],
                    "usage": resp["usage"],
                }
                self.wfile.write(f"data: {json.dumps(chunk1, ensure_ascii=False)}\n\n".encode("utf-8"))
                self.wfile.write(f"data: {json.dumps(chunk2, ensure_ascii=False)}\n\n".encode("utf-8"))
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()
            else:
                self._send_json(200, resp)

    return Handler


def main() -> int:
    ap = argparse.ArgumentParser(description="Pure-Softspace DeepSeek-V4.1-Flash OpenAI Harbor server")
    ap.add_argument("--binary", required=True, help="Path to bin/dsv41_gpu_session")
    ap.add_argument("--model-dir", required=True, help="DeepSeek-V4.1-Flash tokenizer.json directory")
    ap.add_argument("--wp2", required=True, help="Path to 40-layer .wp2 pack")
    ap.add_argument("--mha64-sidecar", default="", help="Path to 40-layer Q8 MHA64 .hwm1 sidecar")
    ap.add_argument("--mha64-q4-sidecar", default="", help="Path to 40-layer Q4 MHA64 .hwm1 sidecar (full VRAM resident)")
    ap.add_argument("--csa2-sidecar", required=True, help="Path to CSA2 + mHC .hwm1 sidecar")
    ap.add_argument("--mxfp4-index", default="", help="Path to HWM1MXI4 exact MXFP4 expert index")
    ap.add_argument("--cpu-cold-mxfp4", action="store_true", help="Run RAM-resident MXFP4 experts on 5 pinned AVX2 cores")
    ap.add_argument("--vram-mxfp4-slots", type=int, default=-1, help="Spare-VRAM hot exact MXFP4 cache slots (-1=auto)")
    ap.add_argument("--entropy-thresh", type=float, default=0.75, help="Wave V2 entropy threshold for B=1->B=4 dynamic forking")
    ap.add_argument("--mtp3", action="store_true", help="Enable lossless MTP-3 batched verification for B=1")
    ap.add_argument("--ram-lru", type=int, default=2048, help="Host RAM expert LRU cache slots")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--model-id", default="deepseek-v4.1-flash-softspace-jolt")
    ap.add_argument("--branches", type=int, default=4)
    ap.add_argument("--disable-ipr", action="store_true", help="Plain 1-shot mode (Arm A baseline)")
    ap.add_argument(
        "--strict-openevals",
        action="store_true",
        default=False,
        help="Strict OpenEvals mode: 0 prompt mutation, 0 shadow sandbox, 0 hidden retries, 1 pass/turn",
    )
    args = ap.parse_args()
    if os.environ.get("SERVE_EXPOSED") == "1" and args.host == "127.0.0.1":
        args.host = "0.0.0.0"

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
        entropy_thresh=0.0 if args.strict_openevals else float(args.entropy_thresh),
        enable_mtp3=bool(args.mtp3),
    )
    coord = Dsv41HarborCoordinator(
        eng,
        tok,
        model_id=args.model_id,
        ipr_enabled=(not args.disable_ipr) and (not args.strict_openevals),
        default_branches=1 if args.strict_openevals else args.branches,
        strict_openevals=bool(args.strict_openevals),
    )

    httpd = ThreadingHTTPServer((args.host, args.port), make_handler(coord))

    def _shutdown(_sig: int, _frame: Any) -> None:
        eng.close()
        os._exit(0)

    signal.signal(signal.SIGTERM, _shutdown)
    signal.signal(signal.SIGINT, _shutdown)

    print(
        json.dumps(
            {
                "server_ready": True,
                "url": f"http://{args.host}:{args.port}/v1",
                "model_id": args.model_id,
                "ipr_enabled": coord.ipr_enabled,
                "branches": coord.default_branches,
                "engine": eng.ready_info,
            }
        ),
        flush=True,
    )
    try:
        httpd.serve_forever()
    finally:
        eng.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
