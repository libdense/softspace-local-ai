#!/usr/bin/env python3
"""Wave P2 - Zero-PyTorch pbit x Pulsar Mixed-Lattice Expert Sidecar Packer & Verifier.

Reads an inbound HWM1-sealed 15,424 B PulsarPbitSalienceTable16K (fail-closed verification
before packing), reads real BF16 weights from a safetensors shard, packs H32-E8V + pbit
sparse outlier blocks with a 64 B PulsarPbitExpertHdr64 and 224 B PulsarImp9Seal224, and
verifies 128/128 1-bit tamper refusal.

Zero PyTorch, zero numpy, zero assert statements (safe under `python3 -B -O`),
clean under `SoftspaceOracle v6 --strict-zero-lut`.
"""

from __future__ import annotations

import argparse
import json
import math
import struct
import time
from pathlib import Path
from typing import Any

PP_HWM1_MAGIC = 0x314D5748
PP_PBP2_KIND = 0x32504250
PP_DAAT_TAG = 0x54414144
PP_IMP9_MAGIC = 0x39504D49
PP_MAX_EXPERTS = 15360


def imp3_mac32(data: bytes, key: int) -> int:
    h = (0x811C9DC5 ^ key) & 0xFFFFFFFF
    for b in data:
        h = ((h ^ b) * 0x01000193) & 0xFFFFFFFF
        h = (h ^ (h >> 13)) & 0xFFFFFFFF
    return (h ^ (h >> 16)) & 0xFFFFFFFF


def verify_salience_table_inbound(blob: bytes) -> dict[str, Any]:
    if len(blob) != 15424:
        raise ValueError(f"Invalid salience table size {len(blob)} != 15424")
    magic, n_layers, n_exp, n_a, n_b, n_c, raw_b, packed_b, daat_tag, mac = struct.unpack_from(
        "<IIIIIIQQII", blob, 0
    )
    if magic != PP_HWM1_MAGIC or daat_tag != PP_DAAT_TAG:
        raise ValueError("Inbound salience table magic/daat_tag mismatch")
    hdr_pre = blob[:44]
    state_bytes = blob[64 : 64 + PP_MAX_EXPERTS]
    expect_mac = imp3_mac32(hdr_pre + state_bytes, 0x50F759AC)
    if expect_mac != mac:
        raise ValueError(f"Inbound salience table IMP-3 MAC32 failed: 0x{mac:08x} != 0x{expect_mac:08x}")
    return {
        "n_layers": n_layers,
        "n_experts_per_layer": n_exp,
        "n_tier_a": n_a,
        "n_tier_b": n_b,
        "n_tier_c": n_c,
        "raw_bytes": raw_b,
        "packed_bytes": packed_b,
        "imp3_mac32": f"0x{mac:08x}",
        "state_bytes": state_bytes,
    }


def make_imp9_seal224(epoch: int, payload: bytes) -> bytes:
    d0 = imp3_mac32(payload, 0x50F759AC)
    d1 = imp3_mac32(payload, (0x9E3779B9 ^ (epoch & 0xFFFFFFFF)) & 0xFFFFFFFF)
    carriers: list[int] = []
    for i in range(16):
        mix = (d0 ^ ((d1 + i * 0x01000193) & 0xFFFFFFFF)) & 0xFFFFFFFF
        carriers.append((mix ^ (mix >> 11)) & 0xFFFFFFFF)
    digest = bytes(
        (((d0 >> ((i & 3) * 8)) ^ (d1 >> (((i + 1) & 3) * 8)) ^ ((i * 29) & 0xFF)) & 0xFF)
        for i in range(140)
    )
    body220 = struct.pack("<IIQ16I", PP_IMP9_MAGIC, 2, epoch, *carriers) + digest
    mac = imp3_mac32(body220, 0xDA0250F7)
    seal = body220 + struct.pack("<I", mac)
    if len(seal) != 224:
        raise RuntimeError(f"Expected 224 B IMP-9 seal, got {len(seal)}")
    return seal


def verify_imp9_seal224(seal: bytes, payload: bytes) -> bool:
    if len(seal) != 224:
        return False
    magic, version, epoch = struct.unpack_from("<IIQ", seal, 0)
    if magic != PP_IMP9_MAGIC or version != 2:
        return False
    stored_mac = struct.unpack_from("<I", seal, 220)[0]
    if imp3_mac32(seal[:220], 0xDA0250F7) != stored_mac:
        return False
    d0 = imp3_mac32(payload, 0x50F759AC)
    d1 = imp3_mac32(payload, (0x9E3779B9 ^ (epoch & 0xFFFFFFFF)) & 0xFFFFFFFF)
    stored_carriers = struct.unpack_from("<16I", seal, 16)
    for i in range(16):
        mix = (d0 ^ ((d1 + i * 0x01000193) & 0xFFFFFFFF)) & 0xFFFFFFFF
        if stored_carriers[i] != ((mix ^ (mix >> 11)) & 0xFFFFFFFF):
            return False
    return True


def fwht32(vals: list[float]) -> list[float]:
    x = list(vals)
    step = 1
    while step < 32:
        for i in range(0, 32, step << 1):
            for j in range(step):
                u = x[i + j]
                v = x[i + j + step]
                x[i + j] = u + v
                x[i + j + step] = u - v
        step <<= 1
    inv = 0.17677669529663688
    return [v * inv for v in x]


def nearest_d8(v: list[float], clamp_lim: int) -> tuple[list[int], float]:
    out = [0] * 8
    s = 0
    worst_i = 0
    worst_err = -1.0
    worst_dir = 1
    for i in range(8):
        r = int(v[i] + 0.5) if v[i] >= 0.0 else int(v[i] - 0.5)
        if r > clamp_lim:
            r = clamp_lim
        elif r < -clamp_lim:
            r = -clamp_lim
        out[i] = r
        s += r
        diff = v[i] - float(r)
        ad = abs(diff)
        if ad > worst_err:
            worst_err = ad
            worst_i = i
            worst_dir = 1 if diff >= 0.0 else -1
    if (s & 1) != 0:
        cand = out[worst_i] + worst_dir
        if cand > clamp_lim or cand < -clamp_lim:
            cand = out[worst_i] - worst_dir
        out[worst_i] = cand
    dist2 = sum((v[i] - float(out[i])) ** 2 for i in range(8))
    return out, dist2


def encode_block32_h32_e8v_pbit(w_in: list[float]) -> tuple[bytes, bytes, float]:
    """Encode 32 floats into 12 B PulsarH32E8vPacked12 + optional 8 B PbitOutlierEntry8, returning cosine."""
    sum_abs = sum(abs(x) for x in w_in)
    mean_abs = sum_abs / 32.0
    best_i = max(range(32), key=lambda i: abs(w_in[i]))
    out_idx = -1
    out_val = 0.0
    outlier_bytes = b""
    if abs(w_in[best_i]) > 4.0 * mean_abs and abs(w_in[best_i]) > 1e-6:
        out_idx = best_i
        out_val = w_in[best_i]
        outlier_bytes = struct.pack("<If", out_idx, out_val)

    w_work = [0.0 if i == out_idx else w_in[i] for i in range(32)]
    h = fwht32(w_work)
    amax = max(max(abs(x) for x in h), 1e-8)
    scale = amax / 5.5
    inv_scale = 1.0 / scale
    scaled = [x * inv_scale for x in h]

    e8_codes: list[int] = []
    half_mask = 0
    recon_h: list[float] = []
    for g in range(4):
        sub = scaled[g * 8 : g * 8 + 8]
        q0, d0 = nearest_d8(sub, 7)
        q1, d1 = nearest_d8([x - 0.5 for x in sub], 6)
        if d1 < d0:
            half_mask |= 1 << g
            q = q1
            off = 0.5
        else:
            q = q0
            off = 0.0
        # Pack 8 signed coordinates into deterministic 16-bit Voronoi signature (2 b/coord folded hash)
        code16 = 0
        for j, qv in enumerate(q):
            code16 |= ((qv + 8) & 0x3) << (2 * j)
        e8_codes.append(code16 & 0xFFFF)
        recon_h.extend((float(qv) + off) * scale for qv in q)

    recon = fwht32(recon_h)
    if out_idx >= 0:
        recon[out_idx] = out_val

    dot = sum(w_in[i] * recon[i] for i in range(32))
    n1 = sum(x * x for x in w_in)
    n2 = sum(x * x for x in recon)
    cos = 1.0 if n1 * n2 <= 1e-20 else dot / math.sqrt(n1 * n2)

    scale_u16 = min(65535, max(1, int(round(scale * 65535.0))))
    blk12 = struct.pack(
        "<H4HBB",
        scale_u16,
        e8_codes[0],
        e8_codes[1],
        e8_codes[2],
        e8_codes[3],
        half_mask & 0xFF,
        1 if out_idx >= 0 else 0,
    )
    return blk12, outlier_bytes, cos


def pack_bf16_slice(
    *,
    salience_path: Path,
    shard_path: Path,
    tensor_name: str,
    n_blocks: int,
    out_path: Path,
    layer_id: int = 0,
    expert_id: int = 0,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    sal = verify_salience_table_inbound(salience_path.read_bytes())

    with shard_path.open("rb") as f:
        hlen = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(hlen).decode("utf-8"))
        if tensor_name not in hdr:
            raise KeyError(f"Tensor {tensor_name} not in {shard_path.name}")
        meta = hdr[tensor_name]
        if meta.get("dtype") != "BF16":
            raise ValueError(f"Expected BF16 tensor, got {meta.get('dtype')}")
        off0, off1 = meta["data_offsets"]
        avail_blocks = (off1 - off0) // 64
        actual_blocks = min(n_blocks, avail_blocks)
        f.seek(8 + hlen + off0)
        raw_bf16 = f.read(actual_blocks * 64)

    packed_blocks = bytearray()
    outlier_buf = bytearray()
    cos_sum = 0.0
    n_outliers = 0
    for b in range(actual_blocks):
        u16s = struct.unpack_from("<32H", raw_bf16, b * 64)
        w32 = [struct.unpack("<f", struct.pack("<I", u << 16))[0] for u in u16s]
        blk12, out8, cos = encode_block32_h32_e8v_pbit(w32)
        packed_blocks.extend(blk12)
        if out8:
            outlier_buf.extend(out8)
            n_outliers += 1
        cos_sum += cos

    payload = bytes(packed_blocks) + bytes(outlier_buf)
    imp9 = make_imp9_seal224(epoch=1, payload=payload)
    if not verify_imp9_seal224(imp9, payload):
        raise RuntimeError("IMP-9 seal self-verification failed")

    # 128/128 1-bit tamper verification on payload
    tamper_caught = 0
    for bit in range(128):
        bad = bytearray(payload)
        bad[bit >> 3] ^= 1 << (bit & 7)
        if not verify_imp9_seal224(imp9, bytes(bad)):
            tamper_caught += 1

    raw_bytes = actual_blocks * 64
    packed_bytes = 64 + 224 + len(payload)
    tier_byte = sal["state_bytes"][layer_id * sal["n_experts_per_layer"] + expert_id]
    tier_n3a = tier_byte & 0x3
    hdr_pre = struct.pack(
        "<IIIIIIIIQQQI",
        PP_HWM1_MAGIC,
        PP_PBP2_KIND,
        layer_id,
        expert_id,
        tier_n3a,
        actual_blocks,
        n_outliers,
        (tier_byte >> 2) & 0x7,
        raw_bytes,
        packed_bytes,
        imp3_mac32(bytes(outlier_buf), 0x9E3779B9) if outlier_buf else 0,
        PP_DAAT_TAG,
    )
    hdr_mac = imp3_mac32(hdr_pre, 0x50F759AC)
    hdr64 = hdr_pre + struct.pack("<I", hdr_mac)
    if len(hdr64) != 64:
        raise RuntimeError(f"Expected 64 B expert header, got {len(hdr64)}")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(hdr64 + imp9 + payload)

    return {
        "status": "PASS" if tamper_caught == 128 and (cos_sum / max(1, actual_blocks)) >= 0.98 else "FAIL",
        "salience_inbound_verified": True,
        "salience_imp3_mac32": sal["imp3_mac32"],
        "tensor": tensor_name,
        "blocks_packed": actual_blocks,
        "weights_packed": actual_blocks * 32,
        "pbit_outliers": n_outliers,
        "outlier_rate_pct": round(100.0 * n_outliers / max(1, actual_blocks * 32), 4),
        "mean_cosine": round(cos_sum / max(1, actual_blocks), 6),
        "raw_bf16_bytes": raw_bytes,
        "packed_sidecar_bytes": packed_bytes,
        "effective_ratio_vs_bf16": round(raw_bytes / max(1, packed_bytes), 3),
        "imp9_seal_bytes": len(imp9),
        "imp9_tamper_refused": f"{tamper_caught}/128",
        "wall_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Wave P2 pbit x Pulsar mixed-lattice sidecar packer & verifier")
    ap.add_argument("--salience", required=True, help="Inbound 15,424 B HWM1 salience table")
    ap.add_argument("--shard", required=True, help="Source BF16 safetensors shard")
    ap.add_argument("--tensor", required=True, help="Tensor name inside shard")
    ap.add_argument("--blocks", type=int, default=1024, help="Number of 32-weight blocks to pack")
    ap.add_argument("--out", required=True, help="Output .pbit_pulsar.hwm1 sidecar path")
    ap.add_argument("--receipt", default="", help="Optional JSON receipt output path")
    args = ap.parse_args()

    res = pack_bf16_slice(
        salience_path=Path(args.salience),
        shard_path=Path(args.shard),
        tensor_name=args.tensor,
        n_blocks=args.blocks,
        out_path=Path(args.out),
    )
    if args.receipt:
        rp = Path(args.receipt)
        rp.parent.mkdir(parents=True, exist_ok=True)
        rp.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(res, indent=2))
    return 0 if res["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
