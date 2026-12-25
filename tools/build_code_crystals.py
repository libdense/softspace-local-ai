#!/usr/bin/env python3
"""Cold builder for HWM1-sealed `.pldc.hwm1` code syntax crystals (Wave C1).

Generates compact per-tokenizer code syntax transition tables (`ScCodeCrystalHdr64`
+ sorted `ScCodeCrystalEntry32` records) verified fail-closed by `sc_code_spec_16k.h`.
Zero `assert` statements (`python3 -B -O` safe), zero hardcoded user/media paths.
"""

from __future__ import annotations

import argparse
import collections
import json
import os
import struct
import sys
from pathlib import Path

SC_PLD_HWM1_MAGIC = 0x314D5748
SC_PLD_CRYSTAL_KIND = 0x43444C50
SC_PLD_KEY0 = 0x504C444E36433131
SC_PLD_KEY1 = 0x434F444553504543
MASK64 = 0xFFFFFFFFFFFFFFFF
MASK32 = 0xFFFFFFFF

CANONICAL_CODE_SNIPPETS = [
    # C11 / CUDA idioms
    "static inline uint32_t fn(const uint32_t *a, size_t n) {\n"
    "    uint32_t acc = 0u;\n"
    "    for (size_t i = 0u; i < n; ++i) {\n"
    "        acc ^= a[i];\n"
    "    }\n"
    "    return acc;\n"
    "}\n",
    "__global__ void __launch_bounds__(256) k_run(const float * __restrict__ x, float * __restrict__ y, int n) {\n"
    "    int tid = blockIdx.x * blockDim.x + threadIdx.x;\n"
    "    if (tid >= n) return;\n"
    "    y[tid] = x[tid];\n"
    "}\n",
    "typedef struct {\n"
    "    uint32_t magic;\n"
    "    uint32_t version;\n"
    "    uint32_t flags;\n"
    "    uint32_t mac32;\n"
    "} Hwm1Frame;\n"
    "_Static_assert(sizeof(Hwm1Frame) == 16u, \"exact 16 B\");\n",
    "#include <stdint.h>\n#include <stddef.h>\n#include <stdbool.h>\n#include <string.h>\n",
    "if (!ptr || len == 0u) {\n    return false;\n}\n",
    # Python idioms
    "from __future__ import annotations\nimport argparse\nimport json\nimport os\nimport sys\nfrom pathlib import Path\n",
    "def main() -> int:\n    parser = argparse.ArgumentParser()\n    args = parser.parse_args()\n    return 0\n\n"
    "if __name__ == \"__main__\":\n    raise SystemExit(main())\n",
    "for idx, item in enumerate(items):\n    if item is None:\n        continue\n    out.append(item)\n",
    # Rust idioms
    "pub fn verify_frame(buf: &[u8]) -> Result<u32, &'static str> {\n"
    "    if buf.len() < 16 {\n        return Err(\"short frame\");\n    }\n"
    "    Ok(0)\n}\n",
    # Go idioms
    "func VerifyFrame(buf []byte) (uint32, error) {\n"
    "    if len(buf) < 16 {\n        return 0, fmt.Errorf(\"short frame\")\n    }\n"
    "    return 0, nil\n}\n",
    # TypeScript idioms
    "export interface FrameHeader {\n  readonly magic: number;\n  readonly version: number;\n}\n"
    "export function verifyHeader(h: FrameHeader): boolean {\n  return h.magic === 0x314d5748;\n}\n",
]


def rotl64(x: int, r: int) -> int:
    r &= 63
    if r == 0:
        return x & MASK64
    return ((x << r) | (x >> (64 - r))) & MASK64


def sc_pld_arx_mac32(k0: int, k1: int, w0: int, w1: int) -> int:
    v0 = (0x243F6A8885A308D3 ^ k0) & MASK64
    v1 = (0x13198A2E03707344 ^ k1) & MASK64
    v2 = (0xA4093822299F31D0 ^ w0) & MASK64
    v3 = (0x082EFA98EC4E6C89 ^ w1) & MASK64
    for _ in range(4):
        v0 = (v0 + v1) & MASK64
        v1 = rotl64(v1, 13) ^ v0
        v0 = rotl64(v0, 32)
        v2 = (v2 + v3) & MASK64
        v3 = rotl64(v3, 16) ^ v2
        v0 = (v0 + v3) & MASK64
        v3 = rotl64(v3, 21) ^ v0
        v2 = (v2 + v1) & MASK64
        v1 = rotl64(v1, 17) ^ v2
        v2 = rotl64(v2, 32)
    v2 ^= (k0 ^ w1) & MASK64
    v3 ^= (k1 ^ w0) & MASK64
    for _ in range(4):
        v0 = (v0 + v1) & MASK64
        v1 = rotl64(v1, 13) ^ v0
        v0 = rotl64(v0, 32)
        v2 = (v2 + v3) & MASK64
        v3 = rotl64(v3, 16) ^ v2
        v0 = (v0 + v3) & MASK64
        v3 = rotl64(v3, 21) ^ v0
        v2 = (v2 + v1) & MASK64
        v1 = rotl64(v1, 17) ^ v2
        v2 = rotl64(v2, 32)
    h = (v0 ^ v1 ^ v2 ^ v3) & MASK64
    return ((h ^ (h >> 32)) & MASK32)


def sc_pld_sponge_bytes(data: bytes, k0: int, k1: int, dom: int) -> int:
    acc = dom & MASK32
    nbytes = len(data)
    n_u32 = nbytes >> 2
    i = 0
    while i + 3 < n_u32:
        u0, u1, u2, u3 = struct.unpack_from("<IIII", data, i * 4)
        w0 = u0 | (u1 << 32)
        w1 = u2 | (u3 << 32)
        acc = sc_pld_arx_mac32((k0 ^ acc) & MASK64, (k1 ^ (i << 32)) & MASK64, w0, w1)
        i += 4
    if i < n_u32 or (nbytes & 3) != 0:
        w0 = 0
        w1 = 0
        if i < n_u32:
            w0 |= struct.unpack_from("<I", data, i * 4)[0]
        if i + 1 < n_u32:
            w0 |= struct.unpack_from("<I", data, (i + 1) * 4)[0] << 32
        if i + 2 < n_u32:
            w1 |= struct.unpack_from("<I", data, (i + 2) * 4)[0]
        rem_off = n_u32 << 2
        tail = 0
        for b in range(nbytes - rem_off):
            tail |= data[rem_off + b] << (b * 8)
        w1 ^= ((tail << 32) ^ nbytes) & MASK64
        acc = sc_pld_arx_mac32((k0 ^ acc) & MASK64, (k1 ^ (nbytes << 32)) & MASK64, w0, w1)
    return acc


def sc_pld_hash_ngram(toks: list[int], end_pos: int, order: int, salt: int) -> int:
    h = (salt ^ ((order * 0x9E3779B97F4A7C15) & MASK64)) & MASK64
    for k in range(order):
        t = toks[end_pos + 1 - order + k] & MASK64
        h ^= (t + 0x9E3779B97F4A7C15 + ((h << 6) & MASK64) + (h >> 2)) & MASK64
        h = ((h ^ (h >> 30)) * 0xBF58476D1CE4E5B9) & MASK64
    h = ((h ^ (h >> 27)) * 0x94D049BB133111EB) & MASK64
    return (h ^ (h >> 31)) & MASK64


class StdlibVocabTokenizer:
    """Zero-dependency pure-stdlib greedy longest-match fallback for HF tokenizer.json."""

    def __init__(self, vocab: dict[str, int]) -> None:
        self.vocab = vocab
        self.max_len = min(32, max((len(k) for k in vocab), default=1))

    def encode_ids(self, text: str) -> list[int]:
        # Map leading space to GPT2/BPE Ġ (\u0120) and newline to Ċ (\u010a) when present in vocab
        use_gpt2 = "\u0120" in self.vocab or "\u010a" in self.vocab
        s = text.replace(" ", "\u0120").replace("\n", "\u010a") if use_gpt2 else text
        ids: list[int] = []
        i = 0
        n = len(s)
        while i < n:
            matched = -1
            end = min(n, i + self.max_len)
            for j in range(end, i, -1):
                tok = s[i:j]
                if tok in self.vocab:
                    matched = self.vocab[tok]
                    i = j
                    break
            if matched >= 0:
                ids.append(matched)
            else:
                i += 1
        return ids


def encode_corpus(tok_path: Path, texts: list[str]) -> list[list[int]]:
    """Tokenize texts via `tokenizers` if available, else pure-stdlib tokenizer.json loader."""
    try:
        from tokenizers import Tokenizer
        tok = Tokenizer.from_file(str(tok_path))
        return [tok.encode(t, add_special_tokens=False).ids for t in texts]
    except ImportError:
        raw = json.loads(tok_path.read_text(encoding="utf-8"))
        vocab = raw.get("model", {}).get("vocab", {})
        if not isinstance(vocab, dict) or not vocab:
            raise RuntimeError(f"tokenizer.json missing model.vocab: {tok_path}")
        print(
            f"[WARN] `tokenizers` package unavailable; using stdlib longest-match vocab fallback for {tok_path}",
            file=sys.stderr,
        )
        fb = StdlibVocabTokenizer({str(k): int(v) for k, v in vocab.items()})
        return [fb.encode_ids(t) for t in texts]


def collect_corpus_texts(corpus_dirs: list[Path], max_files: int) -> list[str]:
    texts = list(CANONICAL_CODE_SNIPPETS)
    exts = {".c", ".h", ".cu", ".cuh", ".py", ".rs", ".go", ".ts", ".lean"}
    seen = 0
    for root in corpus_dirs:
        if not root.exists():
            continue
        for dirpath, dirnames, filenames in os.walk(root):
            dirnames[:] = sorted(d for d in dirnames if not d.startswith(".") and d not in {"build", "__pycache__", "node_modules"})
            for fn in sorted(filenames):
                if Path(fn).suffix not in exts:
                    continue
                fp = Path(dirpath) / fn
                try:
                    raw = fp.read_text(encoding="utf-8", errors="ignore")
                except OSError:
                    continue
                if raw:
                    texts.append(raw[:32768])
                    seen += 1
                    if seen >= max_files:
                        return texts
    return texts


def build_crystal_bytes(
    token_streams: list[list[int]],
    tokenizer_id: int,
    max_entries: int,
    key_salt: int = 0xC0DEC10000000001,
) -> tuple[bytes, int]:
    """Extract highest-confidence 2-gram and 3-gram -> 4-token continuations and seal HWM1."""
    counts: dict[tuple[int, int, int], collections.Counter[tuple[int, ...]]] = collections.defaultdict(collections.Counter)
    for toks in token_streams:
        n = len(toks)
        for order in (2, 3):
            for end_p in range(order - 1, n - 1):
                hv = sc_pld_hash_ngram(toks, end_p, order, SC_PLD_KEY0)
                ph = hv & MASK32
                pt = (hv >> 32) & MASK32
                cont_len = min(4, n - (end_p + 1))
                cont = tuple(toks[end_p + 1 : end_p + 1 + cont_len])
                counts[(order, ph, pt)][cont] += 1

    ranked: list[tuple[int, int, int, int, tuple[int, ...]]] = []
    for (order, ph, pt), ctr in counts.items():
        best_cont, best_cnt = ctr.most_common(1)[0]
        total_cnt = sum(ctr.values())
        # Keep deterministic or dominant transitions (conf >= 50%)
        if best_cnt * 2 >= total_cnt and best_cnt >= 1:
            ranked.append((best_cnt, order, ph, pt, best_cont))

    ranked.sort(key=lambda r: (-r[0], -r[1], r[2], r[3]))
    selected = ranked[:max_entries]
    # Sort strictly by (prefix_hash, order, prefix_tag) for O(log N) binary search in C11
    selected.sort(key=lambda r: (r[2], r[1], r[3]))

    payload_parts = []
    for _cnt, order, ph, pt, cont in selected:
        c = list(cont) + [0] * (4 - len(cont))
        payload_parts.append(struct.pack("<IIIIIIII", ph, pt, len(cont), order, c[0], c[1], c[2], c[3]))
    payload = b"".join(payload_parts)
    n_entries = len(selected)
    payload_bytes = len(payload)
    payload_mac = sc_pld_sponge_bytes(payload, (SC_PLD_KEY0 ^ key_salt) & MASK64, SC_PLD_KEY1, 0x43525953)

    hdr_60 = struct.pack(
        "<IIIIIIIIQIIIIII",
        SC_PLD_HWM1_MAGIC,
        SC_PLD_CRYSTAL_KIND,
        1,
        tokenizer_id,
        n_entries,
        payload_bytes,
        1,
        0,
        key_salt,
        0, 0, 0, 0,
        payload_mac,
        0,
    )[:60]
    header_mac = sc_pld_sponge_bytes(hdr_60, SC_PLD_KEY0, SC_PLD_KEY1, 0x43524844)
    hdr_64 = hdr_60 + struct.pack("<I", header_mac)
    return hdr_64 + payload, n_entries


def main() -> int:
    ap = argparse.ArgumentParser(description="Build HWM1-sealed `.pldc.hwm1` code syntax crystals (Wave C1)")
    ap.add_argument("--tokenizer", type=Path, required=True, help="Path to tokenizer.json")
    ap.add_argument("--tokenizer-id", type=int, required=True, choices=[1, 2, 3], help="1=Qwen4, 2=DeepSeek-V4.1, 3=Kimi-K3.1")
    ap.add_argument("--out", type=Path, required=True, help="Output `.pldc.hwm1` path")
    ap.add_argument("--corpus-dir", type=Path, action="append", default=[], help="Optional local source dirs to mine code idioms")
    ap.add_argument("--max-files", type=int, default=64, help="Max corpus files to scan")
    ap.add_argument("--max-entries", type=int, default=4096, help="Max crystal entries (32 B each)")
    args = ap.parse_args()

    if args.max_entries < 1 or args.max_entries > 524286:
        raise SystemExit("--max-entries must be in [1, 524286] (16 MiB loader ceiling)")
    texts = collect_corpus_texts(args.corpus_dir, args.max_files)
    streams = encode_corpus(args.tokenizer, texts)
    blob, n_entries = build_crystal_bytes(streams, args.tokenizer_id, args.max_entries)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_bytes(blob)
    print(json.dumps({
        "ok": True,
        "out": str(args.out),
        "tokenizer_id": args.tokenizer_id,
        "n_entries": n_entries,
        "bytes": len(blob),
    }))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
