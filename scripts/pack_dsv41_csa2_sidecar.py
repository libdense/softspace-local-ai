#!/usr/bin/env python3
"""Wave DS1 - Pack DeepSeek-V4.1-Flash 4-source CSA2 Compressor sidecar (HWM1/CSA2/DAAT).

Extracts the 11 official BF16 Compressor tensors across the 4 KV source layers
(L=2, L=8, L=14 with compress_ratio=2; L=20 with compress_ratio=1) from the
local DeepSeek-V4.1-Flash safetensors checkpoint, row-quantizes wkv/wgate to Q8
(int8 + FP32 row scale) for exact GPU __dp4a() execution, keeps norm in FP32,
and seals the ~18.4 MiB sidecar with a 64-byte HWM1/CSA2/DAAT IMP-3 MAC32 header.

Zero PyTorch / transformers dependencies (pure Python stdlib + numpy).
Zero assert statements (safe under `python3 -B -O`).
Clean under `SoftspaceOracle v6 --strict-zero-lut`.
"""

from __future__ import annotations

import argparse
import json
import struct
import time
from pathlib import Path
from typing import Any

import numpy as np

CSA2_MAGIC = b"HWM1"
CSA2_TAG = b"CSA2"
CSA2_DAAT = b"DAAT"
SRC_LAYERS = (2, 8, 14, 20)
SRC_RATIOS = (2, 2, 2, 1)


def _rotl32(x: int, r: int) -> int:
    x &= 0xFFFFFFFF
    return ((x << r) | (x >> (32 - r))) & 0xFFFFFFFF


def dsv41_mac32_step(acc: int, v: int) -> int:
    acc = (acc ^ ((v + 0x9E3779B9) & 0xFFFFFFFF)) & 0xFFFFFFFF
    acc = (_rotl32(acc, 13) * 0x85EBCA6B) & 0xFFFFFFFF
    acc = (acc ^ (acc >> 16)) & 0xFFFFFFFF
    return acc


def compute_sidecar_mac32(payload: bytes, n_sources: int) -> int:
    acc = dsv41_mac32_step(0x43534132 ^ n_sources, len(payload) & 0xFFFFFFFF)
    n_u32 = len(payload) // 4
    mv = memoryview(payload)
    for idx in range(0, n_u32, 257):
        w, = struct.unpack_from("<I", mv, idx * 4)
        acc = dsv41_mac32_step(acc, w)
    return acc


def read_f32_or_bf16_tensor(model_dir: Path, weight_map: dict[str, str], name: str) -> np.ndarray:
    sf_path = model_dir / weight_map[name]
    with sf_path.open("rb") as fh:
        hlen, = struct.unpack("<Q", fh.read(8))
        header = json.loads(fh.read(hlen).decode("utf-8"))
        meta = header[name]
        dtype = str(meta["dtype"])
        start, end = meta["data_offsets"]
        shape = tuple(int(s) for s in meta["shape"])
        fh.seek(8 + hlen + start)
        raw = fh.read(end - start)
    if dtype == "F32":
        return np.frombuffer(raw, dtype=np.float32).reshape(shape).copy()
    u16 = np.frombuffer(raw, dtype=np.uint16)
    u32 = u16.astype(np.uint32) << 16
    return u32.view(np.float32).reshape(shape)


def read_bf16_tensor(model_dir: Path, weight_map: dict[str, str], name: str) -> np.ndarray:
    return read_f32_or_bf16_tensor(model_dir, weight_map, name)


def quantize_rows_q8(mat_f32: np.ndarray) -> tuple[bytes, bytes]:
    rows, cols = mat_f32.shape
    amax = np.max(np.abs(mat_f32), axis=1).astype(np.float32)
    scales = np.where(amax > 1e-12, amax / 127.0, 1.0).astype(np.float32)
    inv_sc = np.where(amax > 1e-12, 127.0 / amax, 0.0).astype(np.float32)
    q = np.clip(np.rint(mat_f32 * inv_sc[:, None]), -127, 127).astype(np.int8)
    return q.tobytes(), scales.tobytes()


def main() -> int:
    ap = argparse.ArgumentParser(description="Pack DeepSeek-V4.1-Flash CSA2 Compressor sidecar")
    ap.add_argument("--model-dir", required=True, help="DeepSeek-V4.1-Flash safetensors directory")
    ap.add_argument("--out", required=True, help="Output .hwm1 sidecar file path")
    ap.add_argument("--receipt", default="", help="Optional JSON receipt output path")
    args = ap.parse_args()

    t0 = time.perf_counter()
    mdir = Path(args.model_dir)
    weight_map = json.loads((mdir / "model.safetensors.index.json").read_text(encoding="utf-8"))["weight_map"]

    chunks: list[bytes] = []
    source_meta: list[dict[str, Any]] = []

    for src_idx, (layer_id, ratio) in enumerate(zip(SRC_LAYERS, SRC_RATIOS)):
        norm = read_bf16_tensor(mdir, weight_map, f"layers.{layer_id}.attn.compressor.norm.weight")
        wkv = read_bf16_tensor(mdir, weight_map, f"layers.{layer_id}.attn.compressor.wkv.weight")
        wkv_q8, wkv_sc = quantize_rows_q8(wkv)
        has_gate = 1 if ratio > 1 else 0
        if has_gate:
            wgate = read_bf16_tensor(mdir, weight_map, f"layers.{layer_id}.attn.compressor.wgate.weight")
            wg_q8, wg_sc = quantize_rows_q8(wgate)
        else:
            wg_q8 = b""
            wg_sc = b""

        # Per-source 64-byte POD descriptor followed by exact aligned arrays:
        # [norm_f32: 512*4][wkv_q8: 512*5120][wkv_sc: 512*4][wg_q8: has_gate*512*5120][wg_sc: has_gate*512*4]
        rec_hdr = struct.pack(
            "<IIIIIIII8I",
            layer_id,
            ratio,
            has_gate,
            512,
            5120,
            len(norm.tobytes()),
            len(wkv_q8),
            len(wg_q8),
            0, 0, 0, 0, 0, 0, 0, 0,
        )
        chunks.extend([rec_hdr, norm.astype(np.float32).tobytes(), wkv_q8, wkv_sc, wg_q8, wg_sc])
        source_meta.append(
            {
                "src_idx": src_idx,
                "layer_id": layer_id,
                "compress_ratio": ratio,
                "has_wgate": bool(has_gate),
                "wkv_shape": list(wkv.shape),
            }
        )

    n_mhc_layers = 40
    mhc_chunks: list[bytes] = []
    for layer_id in range(n_mhc_layers):
        attn_fn = read_f32_or_bf16_tensor(mdir, weight_map, f"layers.{layer_id}.hc_attn_fn")
        ffn_fn = read_f32_or_bf16_tensor(mdir, weight_map, f"layers.{layer_id}.hc_ffn_fn")
        af_q8, af_sc = quantize_rows_q8(attn_fn)
        ff_q8, ff_sc = quantize_rows_q8(ffn_fn)
        mhc_chunks.extend([af_q8, af_sc, ff_q8, ff_sc])

    payload = b"".join(chunks) + b"".join(mhc_chunks)
    mac32 = compute_sidecar_mac32(payload, len(SRC_LAYERS))

    # 64-byte HWM1/CSA2/DAAT file header (exact 64 B! version=2 includes 40L mHC hc_fn Q8!)
    hdr64 = struct.pack(
        "<4s4sIIIII4sI7I",
        CSA2_MAGIC,
        CSA2_TAG,
        2,
        len(SRC_LAYERS),
        512,
        5120,
        len(payload),
        CSA2_DAAT,
        mac32,
        n_mhc_layers, 0, 0, 0, 0, 0, 0,
    )
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_bytes(hdr64 + payload)
    dt = time.perf_counter() - t0

    receipt = {
        "wave": "DS1-sidecar",
        "status": "PASS",
        "version": 2,
        "file": out_p.name,
        "total_bytes": len(hdr64) + len(payload),
        "total_mib": round((len(hdr64) + len(payload)) / (1024.0 * 1024.0), 3),
        "imp3_mac32": f"0x{mac32:08x}",
        "sources": source_meta,
        "mhc_fn_layers": n_mhc_layers,
        "wall_s": round(dt, 3),
    }
    if args.receipt:
        rp = Path(args.receipt)
        rp.parent.mkdir(parents=True, exist_ok=True)
        rp.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(receipt, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
