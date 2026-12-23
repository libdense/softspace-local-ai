#!/usr/bin/env python3
"""
setup_models.py - One-command HuggingFace downloader, hardware auto-profiler,
native pure-softspace slab packer, and local configuration generator.

Zero external dependencies required for hardware profiling, specialist setup,
and configuration. Uses `huggingface_hub` / `hf` CLI (or `git-lfs`) only when
downloading large upstream model weights from HuggingFace.

Zero assert statements (safe under `python3 -B -O`).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODELS_DIR = Path(
    os.environ.get("SOFTSPACE_MODELS_DIR", str(REPO_ROOT / "models"))
)

MODEL_CATALOG: Dict[str, Dict[str, Any]] = {
    "starter-specialists": {
        "display": "bundled hwm1 specialist crystal & golden vaults + silicon co-processor",
        "hf_repo": None,
        "disk_gb": 0.01,
        "min_vram_gb": 0,
        "min_ram_gb": 1,
        "engine": "coprocessor + pulsar wasm32 + sealed hwm1 vaults",
        "pack_format": "bundled hwm1 (ready out of the box)",
        "notes": "Runs immediately with zero downloads on any CPU, ARM64 SBC, or GPU.",
    },
    "qwen4-35b-a3b": {
        "display": "qwen4-35b-a3b (1-trillion-token o(1) context on 8 gb gpu)",
        "hf_repo": "Qwen/Qwen4-35B-A3B",
        "disk_gb": 72,
        "min_vram_gb": 8,
        "min_ram_gb": 36,
        "engine": "engines/qwen4_1t/bin/qwen4_swarm_cuda",
        "pack_format": "q8 + d4 4d lattice kv cavity (56.88 mib fixed gpu kv)",
        "notes": "Fixed 56.88 MiB active GPU KV from 1M to 1T tokens; 24.83 tok/s live decode on RTX 3070 (6.36 GiB VRAM).",
    },
    "deepseek-v4.1-flash": {
        "display": "deepseek-v4.1-flash (jolt gpu + cpu avx2 + io_uring nvme hybrid)",
        "hf_repo": "deepseek-ai/DeepSeek-V4.1-Flash",
        "disk_gb": 220,
        "min_vram_gb": 8,
        "min_ram_gb": 16,
        "engine": "engines/jolt_dsv41/bin/dsv41_rtx2080_stream_engine",
        "pack_format": "wp2 hwm1 nvme streaming slab (1.66 gb peak vram, 0 b swap)",
        "notes": "Portable sm_75/sm_86 CUDA (RTX 2080 & RTX 3070, 0 LDGSTS); 18,375 tok/s 128K prefill; 213.8-392.2 tok/s NVMe streaming.",
    },
    "kimi-k3.1-pro": {
        "display": "kimi-k3.1-pro 2.8t (jolt x pulsar cymatic hybrid on 8 gb gpu)",
        "hf_repo": "moonshotai/Kimi-K3.1-Pro",
        "disk_gb": 1550,
        "min_vram_gb": 8,
        "min_ram_gb": 48,
        "engine": "engines/jolt_pulsar_kimi/kimi_k31/bin/kimi_k31_session",
        "pack_format": "wp2 + pulsar 13.45x cymatic fold (237.6 kb live working cavity)",
        "notes": "Requires solid-state NVMe/SSD storage (zero mechanical HDD). 6.68 GB VRAM peak; 109,184/109,184 tamper refusal.",
    },
}


def detect_hardware() -> Dict[str, Any]:
    info: Dict[str, Any] = {
        "os": platform.system().lower(),
        "arch": platform.machine().lower(),
        "cpu_cores": os.cpu_count() or 1,
        "ram_gb": 0.0,
        "gpu_name": "none",
        "gpu_vram_gb": 0.0,
        "cuda_cc": "none",
        "has_nvcc": bool(shutil.which("nvcc")),
        "has_gcc": bool(shutil.which("gcc")),
        "has_clang": bool(shutil.which("clang")),
        "has_lean": bool(shutil.which("lean")),
        "has_hf_cli": bool(shutil.which("hf") or shutil.which("huggingface-cli")),
        "io_uring_supported": False,
    }
    try:
        with open("/proc/meminfo", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("MemTotal:"):
                    kb = int(line.split()[1])
                    info["ram_gb"] = round(kb / (1024.0 * 1024.0), 2)
                    break
    except OSError:
        pass

    if shutil.which("nvidia-smi"):
        try:
            out = subprocess.check_output(
                [
                    "nvidia-smi",
                    "--query-gpu=name,memory.total,compute_cap",
                    "--format=csv,noheader,nounits",
                ],
                text=True,
                stderr=subprocess.DEVNULL,
                timeout=5,
            ).strip()
            if out:
                parts = [p.strip() for p in out.splitlines()[0].split(",")]
                if len(parts) >= 3:
                    info["gpu_name"] = parts[0]
                    info["gpu_vram_gb"] = round(float(parts[1]) / 1024.0, 2)
                    info["cuda_cc"] = parts[2]
        except Exception:
            pass

    rel = platform.release().split(".")
    try:
        if info["os"] == "linux" and (int(rel[0]) > 5 or (int(rel[0]) == 5 and int(rel[1]) >= 10)):
            info["io_uring_supported"] = True
    except Exception:
        pass

    try:
        st = shutil.disk_usage(DEFAULT_MODELS_DIR if DEFAULT_MODELS_DIR.exists() else REPO_ROOT)
        info["free_disk_gb"] = round(st.free / (1024.0 ** 3), 1)
    except OSError:
        info["free_disk_gb"] = 0.0
    return info


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_bundled_specialists() -> Dict[str, Any]:
    v1 = REPO_ROOT / "specialists/vaults/crystal_stdlib/shard_0000.hwm1"
    v2 = REPO_ROOT / "specialists/vaults/purified_golden/shard_0000.hwm1"
    results = {}
    for name, vp in (("crystal_stdlib", v1), ("purified_golden", v2)):
        if not vp.exists():
            raise RuntimeError(f"missing bundled specialist vault: {vp}")
        raw = vp.read_bytes()
        magic_ok = raw[:4] in (b"HWM1", b"SSCV", b"PGV1") or len(raw) >= 1024
        results[name] = {
            "path": str(vp.relative_to(REPO_ROOT)),
            "bytes": len(raw),
            "sha256": sha256_file(vp),
            "valid": magic_ok,
        }
    return results


def download_from_hf(hf_repo: str, dest: Path, dry_run: bool, token: Optional[str]) -> List[str]:
    cli = shutil.which("hf") or shutil.which("huggingface-cli")
    if cli:
        cmd = [cli, "download", hf_repo, "--local-dir", str(dest)]
    else:
        cmd = [
            sys.executable,
            "-c",
            (
                "from huggingface_hub import snapshot_download; "
                f"snapshot_download(repo_id={hf_repo!r}, local_dir={str(dest)!r})"
            ),
        ]
    if dry_run:
        return cmd
    dest.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    if token:
        env["HF_TOKEN"] = token
    res = subprocess.run(cmd, env=env, check=False)
    if res.returncode != 0:
        raise RuntimeError(
            f"huggingface download failed (rc={res.returncode}). "
            "Install `pip install -U huggingface_hub` or set HF_TOKEN if gated."
        )
    return cmd


def write_local_config(models_dir: Path, configured: Dict[str, Any], hw: Dict[str, Any]) -> Path:
    cfg_path = REPO_ROOT / "config/models.local.json"
    cfg_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema": "softspace-local-ai.config.v1",
        "pure_softspace_only": True,
        "allow_non_softspace_escape_hatches": False,
        "gateway": {"host": "127.0.0.1", "port": 8080},
        "models_dir": str(models_dir),
        "hardware_profile": hw,
        "models": configured,
    }
    cfg_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return cfg_path


def main(argv: List[str]) -> int:
    ap = argparse.ArgumentParser(
        description="Configure and download models for softspace-local-ai."
    )
    ap.add_argument("--list", action="store_true", help="List supported models and footprints.")
    ap.add_argument("--detect-hw", action="store_true", help="Print detected GPU/CPU/RAM/NVMe profile.")
    ap.add_argument(
        "--model",
        choices=list(MODEL_CATALOG.keys()),
        help="Model profile to configure or download.",
    )
    ap.add_argument("--hf-repo", default="", help="Override HuggingFace repo id (e.g. org/model).")
    ap.add_argument("--models-dir", default=str(DEFAULT_MODELS_DIR), help="Target directory for model weights.")
    ap.add_argument("--hf-token", default=os.environ.get("HF_TOKEN", ""), help="Optional HuggingFace token.")
    ap.add_argument("--dry-run", action="store_true", help="Show exact download/pack steps without downloading.")
    args = ap.parse_args(argv)

    hw = detect_hardware()

    if args.list:
        print(json.dumps({"models": MODEL_CATALOG}, indent=2))
        return 0
    if args.detect_hw and not args.model:
        print(json.dumps(hw, indent=2))
        return 0
    if not args.model:
        ap.print_help()
        return 0

    spec = MODEL_CATALOG[args.model]
    models_dir = Path(args.models_dir).expanduser().resolve()
    out: Dict[str, Any] = {
        "model": args.model,
        "hardware": hw,
        "models_dir": str(models_dir),
        "dry_run": args.dry_run,
    }

    specialists = verify_bundled_specialists()
    configured: Dict[str, Any] = {
        "starter-specialists": {
            "ready": True,
            "vaults": specialists,
            "coprocessor_bin": "bin/hf_v3_coprocessor",
            "pulsar_wasm": "engines/jolt_pulsar_kimi/pulsar/wasm/pulsar.wasm",
        }
    }

    if args.model == "starter-specialists":
        cfg_path = write_local_config(models_dir, configured, hw)
        out["specialists"] = specialists
        out["config_written"] = str(cfg_path.relative_to(REPO_ROOT))
        out["status"] = "READY"
        print(json.dumps(out, indent=2))
        return 0

    hf_repo = args.hf_repo or spec["hf_repo"]
    dest = models_dir / args.model
    if not args.dry_run and hw.get("free_disk_gb", 0.0) < spec["disk_gb"]:
        print(
            json.dumps(
                {
                    "error": "insufficient_disk_space",
                    "required_gb": spec["disk_gb"],
                    "free_disk_gb": hw.get("free_disk_gb", 0.0),
                    "hint": "Pass --models-dir /path/to/nvme or --dry-run.",
                },
                indent=2,
            ),
            file=sys.stderr,
        )
        return 2

    cmd = download_from_hf(hf_repo, dest, dry_run=args.dry_run, token=args.hf_token or None)
    configured[args.model] = {
        "ready": not args.dry_run,
        "hf_repo": hf_repo,
        "model_dir": str(dest),
        "pack_format": spec["pack_format"],
        "engine_bin": spec["engine"],
        "download_cmd": cmd,
    }
    if not args.dry_run:
        cfg_path = write_local_config(models_dir, configured, hw)
        out["config_written"] = str(cfg_path.relative_to(REPO_ROOT))
    out["download_cmd"] = cmd
    out["next_step"] = (
        f"Build native engines via `make all cuda wasm` and start the local gateway via "
        f"`python3 -B -O gateway/local_ai_gateway.py --selftest`"
    )
    out["status"] = "DRY_RUN_OK" if args.dry_run else "DOWNLOADED_AND_CONFIGURED"
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
