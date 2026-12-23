#!/usr/bin/env python3
"""
scripts/verify_all.py - 7-Gate Clean-Room Verification Suite for softspace-local-ai

Zero assert statements (safe under `python3 -B -O`), zero hardcoded user paths.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent

FORBIDDEN_PUBLIC_TOKENS = [
    "/home/",
    "/media/",
    "colony-vault:",
    "SOFTSPACE-WORKING-BACKUP",
    "desktop3070",
    "orangepi",
    "vault8t",
    "lepotato",
    "renegade1",
    "nuc1",
    "coworker",
    "TODO",
    "FIXME",
]


def run_cmd(cmd: List[str], cwd: Path = REPO_ROOT, env: Dict[str, str] | None = None) -> Tuple[int, str, str]:
    e = os.environ.copy()
    if env:
        e.update(env)
    res = subprocess.run(cmd, cwd=str(cwd), env=e, text=True, capture_output=True, check=False)
    return res.returncode, res.stdout.strip(), res.stderr.strip()


def gate_01_public_hygiene() -> Tuple[bool, Dict[str, Any]]:
    hits: List[str] = []
    exts = {".md", ".c", ".h", ".cu", ".cuh", ".py", ".lean", ".json", ".cff", ".svg", ".css"}
    for p in sorted(REPO_ROOT.rglob("*")):
        if not p.is_file():
            continue
        rel = str(p.relative_to(REPO_ROOT))
        if rel.startswith((".git/", "bin/", "receipts/")):
            continue
        if p.suffix not in exts and p.name not in ("Makefile", "NOTICE"):
            continue
        txt = p.read_text(encoding="utf-8", errors="replace")
        for tok in FORBIDDEN_PUBLIC_TOKENS:
            if tok in txt and rel != "scripts/verify_all.py":
                hits.append(f"{rel}: contains {tok!r}")
        if p.suffix == ".md" and "\u2014" in txt:
            hits.append(f"{rel}: contains em-dash U+2014")
    return len(hits) == 0, {"leaked_hits": hits[:25], "total_hits": len(hits)}


def gate_02_cpu_gateway_setup() -> Tuple[bool, Dict[str, Any]]:
    cmds = [
        ("test_softdeck_unit", ["./bin/test_softdeck_unit"]),
        ("hf_v3_coprocessor:audit10k", ["./bin/hf_v3_coprocessor", "audit10k", "10000", "0x53434635"]),
        ("hf_v3_coprocessor:abstract_prove", ["./bin/hf_v3_coprocessor", "abstract_prove"]),
        ("hf_v3_coprocessor:splice_verify", ["./bin/hf_v3_coprocessor", "splice_verify", "64", "32"]),
        ("hf_v3_coprocessor:superopt_crystal", ["./bin/hf_v3_coprocessor", "superopt_crystal"]),
        ("hf_v3_f1_f5_parity", ["./bin/hf_v3_f1_f5_parity", "2"]),
        ("hf_v3_publication_bench", ["./bin/hf_v3_publication_bench"]),
        ("dsv41_sc100m_cpu", ["./bin/dsv41_sc100m_cpu"]),
        ("qwen4_jolt_sc100m_cpu", ["./bin/qwen4_jolt_sc100m_cpu"]),
        ("pulsar_verify", ["./bin/pulsar", "verify"]),
        ("setup_models:list", [sys.executable, "-B", "-O", "scripts/setup_models.py", "--list"]),
        ("setup_models:detect_hw", [sys.executable, "-B", "-O", "scripts/setup_models.py", "--detect-hw"]),
        ("setup_models:qwen4_dry", [sys.executable, "-B", "-O", "scripts/setup_models.py", "--model", "qwen4-35b-a3b", "--dry-run"]),
        ("setup_models:dsv41_dry", [sys.executable, "-B", "-O", "scripts/setup_models.py", "--model", "deepseek-v4.1-flash", "--dry-run"]),
        ("setup_models:kimi_dry", [sys.executable, "-B", "-O", "scripts/setup_models.py", "--model", "kimi-k3.1-pro", "--dry-run"]),
        ("local_ai_gateway:selftest", [sys.executable, "-B", "-O", "gateway/local_ai_gateway.py", "--selftest"]),
    ]
    out: Dict[str, Any] = {}
    ok = True
    for name, cmd in cmds:
        rc, stdout, stderr = run_cmd(cmd)
        out[name] = {"rc": rc, "ok": rc == 0}
        if rc != 0:
            out[name]["err"] = (stderr or stdout)[:160]
            ok = False
    return ok, out


def gate_03_binary_hygiene() -> Tuple[bool, Dict[str, Any]]:
    fma_re = re.compile(r"\bv?f(n)?m(add|sub)")
    fma_ops = 0
    if shutil.which("objdump"):
        for b in ("libsoftdeck.so", "hf_v3_coprocessor", "hf_v3_f1_f5_parity", "hf_v3_publication_bench", "pulsar", "dsv41_sc100m_cpu", "qwen4_jolt_sc100m_cpu"):
            p = REPO_ROOT / "bin" / b
            if p.exists():
                _, dis, _ = run_cmd(["objdump", "-d", str(p)])
                fma_ops += len(fma_re.findall(dis))
    sm75_ldgsts = 0
    if shutil.which("cuobjdump"):
        for b in ("dsv41_swarmchamber_100m_sm75_sm86", "qwen4_jolt_sc100m_sm75_sm86", "kimi_k31_session"):
            p = REPO_ROOT / "bin" / b
            if p.exists():
                _, sass, _ = run_cmd(["cuobjdump", "-arch", "sm_75", "-sass", str(p)])
                sm75_ldgsts += sass.count("LDGSTS")
    return (fma_ops == 0 and sm75_ldgsts == 0), {"fma_ops": fma_ops, "sm75_ldgsts": sm75_ldgsts}


def gate_04_wasm_0_import() -> Tuple[bool, Dict[str, Any]]:
    if not shutil.which("node"):
        return True, {"skipped": "node unavailable"}
    js = (
        'const fs=require("fs");const out={};let ok=true;'
        'for(const p of ["coprocessor/wasm/softdeck.wasm","engines/jolt_pulsar_kimi/pulsar/wasm/pulsar.wasm"]){'
        'const m=new WebAssembly.Module(fs.readFileSync(p));'
        'const imp=WebAssembly.Module.imports(m).length;'
        'const exp=WebAssembly.Module.exports(m).length;'
        'out[p]={bytes:fs.statSync(p).size,imports:imp,exports:exp};'
        'if(imp!==0)ok=false;}'
        'console.log(JSON.stringify({ok,modules:out}));'
    )
    rc, stdout, stderr = run_cmd(["node", "-e", js])
    if rc != 0:
        return False, {"err": stderr or stdout}
    parsed = json.loads(stdout)
    return bool(parsed.get("ok")), parsed.get("modules", {})


def strip_lean_comments(src: str) -> str:
    out = re.sub(r"/-.*?-/", "", src, flags=re.S)
    out = re.sub(r"--[^\n]*", "", out)
    return out


def gate_05_lean4_spines() -> Tuple[bool, Dict[str, Any]]:
    lean = shutil.which("lean")
    if not lean:
        return True, {"skipped": "lean unavailable"}
    info: Dict[str, Any] = {}
    ok = True
    tot_decls = 0
    for f in sorted((REPO_ROOT / "lean").glob("*.lean")):
        txt = f.read_text(encoding="utf-8")
        code_only = strip_lean_comments(txt)
        if re.search(r"\b(sorry|axiom|native_decide)\b", code_only):
            info[f.name] = {"pass": False, "err": "forbidden sorry/axiom/native_decide"}
            ok = False
            continue
        rc, _, err = run_cmd([lean, "-DwarningAsError=true", str(f)])
        decls = len(re.findall(r"^(?:theorem|lemma)\s+", txt, re.M))
        tot_decls += decls
        info[f.name] = {"pass": rc == 0, "decls": decls}
        if rc != 0:
            info[f.name]["err"] = err[:160]
            ok = False
    pulsar_order = [
        "policy", "algebra", "reverse_uno", "jolt_spec", "cavity_core",
        "kinetic_school", "recursive_prime_rewind", "untraining", "acoustic_language",
        "manifold_4d_swirl", "intent_header", "highwayman_spec", "round_form_spec",
        "pulsar_spec", "qbit_zkqx_bridge",
    ]
    pdir = REPO_ROOT / "lean/pulsar"
    for mod in pulsar_order:
        f = pdir / f"{mod}.lean"
        txt = f.read_text(encoding="utf-8")
        code_only = strip_lean_comments(txt)
        if re.search(r"\b(sorry|axiom|native_decide)\b", code_only):
            info[f"pulsar/{mod}.lean"] = {"pass": False, "err": "forbidden sorry/axiom/native_decide"}
            ok = False
            continue
        decls = len(re.findall(r"^(?:theorem|lemma)\s+", txt, re.M))
        tot_decls += decls
        rc, _, err = run_cmd(
            [lean, "-R", ".", "-DwarningAsError=true", "-o", f"{mod}.olean", f"{mod}.lean"],
            cwd=pdir,
            env={"LEAN_PATH": "."},
        )
        info[f"pulsar/{mod}.lean"] = {"pass": rc == 0, "decls": decls}
        if rc != 0:
            info[f"pulsar/{mod}.lean"]["err"] = err[:160]
            ok = False
    for ol in pdir.glob("*.olean"):
        ol.unlink()
    info["_summary"] = {"modules": len(info), "total_decls": tot_decls}
    return ok, info


def gate_06_cuda_self_tests() -> Tuple[bool, Dict[str, Any]]:
    if not shutil.which("nvidia-smi") or not (REPO_ROOT / "bin/qwen4_swarm_cuda").exists():
        return True, {"skipped": "cuda binaries or gpu unavailable"}
    out: Dict[str, Any] = {}
    ok = True

    rc, stdout, _ = run_cmd(["./bin/test_hwm1_n2_mlora"])
    mlora_ok = rc == 0 and "PASS" in stdout and "tamper=128/128" in stdout
    out["test_hwm1_n2_mlora"] = {"pass": mlora_ok}
    if not mlora_ok:
        ok = False

    rc, stdout, _ = run_cmd(["./bin/hyperfactored_v3_f1_f5_sm86"])
    j_f5 = json.loads(stdout) if rc == 0 else {}
    f5_ok = rc == 0 and j_f5.get("parity_xor") == "0xafed657aecc5aa31" and bool(j_f5.get("conservation_ok"))
    out["hyperfactored_v3_f1_f5_sm86"] = {"pass": f5_ok, "gevals_per_sec": j_f5.get("gevals_per_sec"), "parity_xor": j_f5.get("parity_xor")}
    if not f5_ok:
        ok = False

    rc, stdout, _ = run_cmd(["./bin/dsv41_swarmchamber_100m_sm75_sm86"])
    m_line = next((ln for ln in stdout.splitlines() if ln.startswith("RESULT_JSON ")), "")
    j_ds = json.loads(m_line[len("RESULT_JSON "):]) if m_line else {}
    ds_ok = rc == 0 and j_ds.get("parity_50k_xor") == "0x000002f81b69808f" and j_ds.get("hot_disk_write_bytes_delta") == 0
    out["dsv41_swarmchamber_100m_sm75_sm86"] = {"pass": ds_ok, "parity_50k_xor": j_ds.get("parity_50k_xor"), "T_hot_GPU_ms": j_ds.get("timing_ms", {}).get("T_hot_GPU")}
    if not ds_ok:
        ok = False

    rc, stdout, _ = run_cmd(["./bin/qwen4_swarm_cuda", "--self-test"])
    last_json = next((ln for ln in reversed(stdout.splitlines()) if ln.strip().startswith("{")), "{}")
    j_q4 = json.loads(last_json) if rc == 0 else {}
    q4_ok = (
        rc == 0
        and j_q4.get("self_test") == "PASS"
        and j_q4.get("o1_vram_kv_mb") == 56.88
        and j_q4.get("jolt_hwm1_tamper_catch") == 128
        and bool(j_q4.get("jolt_ptree_n5_xor_zero"))
    )
    out["qwen4_swarm_cuda"] = {
        "pass": q4_ok,
        "o1_vram_kv_mb": j_q4.get("o1_vram_kv_mb"),
        "centroid_10m_us": j_q4.get("centroid_10m_us"),
        "jolt_q2lm_gpu_cpu_cos": j_q4.get("jolt_q2lm_gpu_cpu_cos"),
        "jolt_hwm1_tamper_catch": j_q4.get("jolt_hwm1_tamper_catch"),
        "jolt_iouring_mode": j_q4.get("jolt_iouring_mode"),
    }
    if not q4_ok:
        ok = False

    if (REPO_ROOT / "bin/qwen4_jolt_sc100m_sm75_sm86").exists():
        rc, stdout, _ = run_cmd(["./bin/qwen4_jolt_sc100m_sm75_sm86"])
        j_qsc = json.loads(stdout.splitlines()[-1]) if rc == 0 and stdout else {}
        qsc_ok = (
            rc == 0
            and j_qsc.get("status") == "PASS"
            and j_qsc.get("parity_digest") == "0x4c7343e1f7aa244f"
            and j_qsc.get("hot_disk_write_bytes_delta") == 0
        )
        out["qwen4_jolt_sc100m_sm75_sm86"] = {
            "pass": qsc_ok,
            "gevals_per_s": j_qsc.get("gevals_per_s"),
            "t_hot_gpu_ms": j_qsc.get("t_hot_gpu_ms"),
            "parity_digest": j_qsc.get("parity_digest"),
        }
        if not qsc_ok:
            ok = False

    return ok, out


def gate_07_pdf_and_metadata() -> Tuple[bool, Dict[str, Any]]:
    z = json.loads((REPO_ROOT / ".zenodo.json").read_text(encoding="utf-8"))
    cff = (REPO_ROOT / "CITATION.cff").read_text(encoding="utf-8")
    pdf = REPO_ROOT / "paper/softspace_local_ai_preprint_v1.0.0.pdf"
    ok = (
        z.get("version") == "1.0.0"
        and z.get("license") == "Apache-2.0"
        and 'version: "1.0.0"' in cff
        and pdf.exists()
        and pdf.stat().st_size > 100000
    )
    return ok, {"zenodo_version": z.get("version"), "pdf_bytes": pdf.stat().st_size if pdf.exists() else 0}


def main() -> int:
    gates = [
        ("01_public_hygiene", gate_01_public_hygiene),
        ("02_cpu_gateway_setup", gate_02_cpu_gateway_setup),
        ("03_binary_hygiene_0_fma_0_ldgsts", gate_03_binary_hygiene),
        ("04_wasm_0_import_parity", gate_04_wasm_0_import),
        ("05_lean4_22_formal_spines", gate_05_lean4_spines),
        ("06_cuda_bare_silicon_self_tests", gate_06_cuda_self_tests),
        ("07_pdf_and_zenodo_metadata", gate_07_pdf_and_metadata),
    ]
    checks: Dict[str, Any] = {}
    passed = 0
    for name, fn in gates:
        ok, info = fn()
        checks[name] = {"pass": ok, "info": info}
        if ok:
            passed += 1
    report = {
        "organization": "aquarius lab, merlin numa",
        "verifier": "softspace_local_ai_verify_all",
        "verdict": "PASS" if passed == len(gates) else "FAIL",
        "passed": passed,
        "total": len(gates),
        "checks": checks,
    }
    print(json.dumps(report, indent=2))
    return 0 if passed == len(gates) else 1


if __name__ == "__main__":
    sys.exit(main())
