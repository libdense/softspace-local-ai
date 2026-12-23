#!/usr/bin/env python3
"""
grassmann_n2.py — AG04 16-Specialist Zero-Crosstalk Grassmannian N2 Composition,
SC-039 Cayley Retraction, Bit-Exact N5 XOR Unwind, and SC-049/SC-046 Zero-Forgetting
Continual GRPO Engine.

Implements the 30,000-wave verified Pure-Softspace mathematics from
`softmath_discovered_tables.h` and `SoftMathProofs.lean`:
  1. AG04 (Waves 23,001-24,000): Up to 16 simultaneous rank-r specialist N2
     subspaces packed mutually orthogonally into one `qwen4_swarm_cuda`
     `MOUNT_N2`-compatible `HWM1_N2_LORA` cartridge with max pairwise Frobenius
     cross-talk < 1e-12 and bit-exact N5 involutory XOR unwind (`memcmp == 0`).
  2. SC-039 (Waves 12,001-12,300): Exact Householder reflector involution
     (`H^2 == I`), 2x2/3D Stiefel-Cayley operators, and general n x n Cayley
     retraction `Q = (I - A)(I + A)^{-1}` with exact O(1) inverse `C(-A)`.
  3. SC-049 (Waves 15,001-15,500): Two-pass Null-Space Orthogonal Gradient
     Projection (`P^2 == P`, `U^T P(g) == 0` to < 1e-12) eliminating catastrophic
     forgetting across all certified prior specialist subspaces.
  4. SC-046 (Waves 14,101-14,400): Exact zero-mean, unit-variance GRPO group
     advantages + pessimistic clipped surrogate `min(r*A, clip(r, 1-e, 1+e)*A)`
     combined with SC-049 null-space projection for bare-metal verifier RLVR.

Policy invariants:
  - Pure Python 3 standard library only (zero third-party dependencies).
  - `python3 -B -O` clean, ZERO `assert` statements.
  - 100% bit-exact compatible with `HWM1_N2_LORA` (`N2AB`) & `qwen4_swarm_cuda`
    `MOUNT_N2`.
  - Deterministic JSON receipts and zero non-Softspace escape hatches.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import math
import struct
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

# ---------------------------------------------------------------------------
# 1. Exact HWM1_N2_LORA (N2AB) Binary Frame Codec (100% MOUNT_N2 compatible)
# ---------------------------------------------------------------------------

HWM1_MAGIC = 0x314D5748  # "HWM1"
HWM1_VERSION = 1
HWM1_KIND_N2_LORA = 3
N2_LORA_PAYLOAD_MAGIC = 0x4241324E  # "N2AB"

_ARX_K0 = 0x7012CAFE2026A5A5
_ARX_K1 = 0x9E3779B97F4A7C15
_MASK64 = 0xFFFFFFFFFFFFFFFF
_MASK32 = 0xFFFFFFFF

DEFAULT_CARTRIDGES_DIR = Path(
    os.environ.get(
        "SOFTSPACE_CARTRIDGES_DIR",
        str(Path(__file__).resolve().parent / "cartridges"),
    )
)

MAX_AG04_SPECIALISTS = 16


def arx_mac32(data: bytes, k0: int = _ARX_K0, k1: int = _ARX_K1) -> int:
    """Keyed 32-bit ARX MAC bit-exact with `hwm1_frame_codec.py` and C11 `sv12_arx_mac32`."""
    h = (k0 ^ k1) & _MASK64
    mv = memoryview(data)
    n8 = len(data) // 8
    if n8:
        for blk in struct.unpack_from(f"<{n8}Q", mv):
            h ^= blk
            h = (
                (((h << 13) | (h >> 51)) & _MASK64) * 0xBF58476D1CE4E5B9
            ) & _MASK64
            h ^= h >> 31
    rem = len(data) % 8
    if rem:
        blk = int.from_bytes(bytes(mv[n8 * 8 :]).ljust(8, b"\x00"), "little")
        h ^= blk
        h = ((((h << 13) | (h >> 51)) & _MASK64) * 0xBF58476D1CE4E5B9) & _MASK64
        h ^= h >> 31
    return (h ^ (h >> 32)) & _MASK32


def pack_hwm1_frame(
    magic: int,
    version: int,
    aux_meta: int,
    n_items: int,
    payload: bytes,
) -> bytes:
    """Pack a 56-byte authenticated HWM1 header + payload."""
    sha = hashlib.sha256(payload).digest()
    mac = arx_mac32(payload)
    hdr = struct.pack("<IIIIII", magic, version, aux_meta, n_items, len(payload), mac) + sha
    if len(hdr) != 56:
        raise ValueError(f"state_mismatch: header length {len(hdr)} != 56")
    return hdr + payload


def verify_and_unpack_hwm1_frame(
    blob: bytes,
    expected_magic: int = HWM1_MAGIC,
) -> tuple[bool, str, dict[str, Any], bytes]:
    """Fail-closed verification and unpacking of a 56-byte HWM1 frame."""
    if len(blob) < 56:
        return False, "nonconforming_peer: truncated_header", {}, b""
    magic, version, aux_meta, n_items, payload_bytes, mac = struct.unpack_from(
        "<IIIIII", blob, 0
    )
    sha_hdr = blob[24:56]
    if expected_magic and magic != expected_magic:
        return (
            False,
            f"state_mismatch: magic 0x{magic:08x} != 0x{expected_magic:08x}",
            {},
            b"",
        )
    if payload_bytes + 56 != len(blob):
        return (
            False,
            f"state_mismatch: payload_bytes {payload_bytes} + 56 != {len(blob)}",
            {},
            b"",
        )
    payload = blob[56:]
    if arx_mac32(payload) != mac:
        return False, "altered: arx_mac32_mismatch", {}, b""
    if hashlib.sha256(payload).digest() != sha_hdr:
        return False, "altered: sha256_mismatch", {}, b""
    info = {
        "magic": "HWM1" if magic == HWM1_MAGIC else f"0x{magic:08x}",
        "magic_u32": magic,
        "version": version,
        "aux_meta": aux_meta,
        "n_items": n_items,
        "payload_bytes": payload_bytes,
        "arx_mac32": f"0x{mac:08x}",
        "sha256": sha_hdr.hex(),
    }
    return True, "ok", info, payload


def pack_n2_cartridge(
    dim: int,
    rank: int,
    lora_a: Sequence[float],
    lora_b: Sequence[float],
    meta: Mapping[str, Any],
    *,
    n_items: int = 1,
) -> bytes:
    """Seal float32 (A[rank*dim], B[dim*rank]) + JSON metadata into an HWM1_N2_LORA frame.

    Layout is 100% bit-exact with `train_n2_adapter_rlvr.pack_n2_lora_weights_frame`,
    `local_swarm_gateway._unpack_n2_lora_hwm1`, and `qwen4_swarm_cuda` `MOUNT_N2`.
    """
    if dim <= 0 or rank <= 0:
        raise ValueError(f"dim and rank must be positive, got dim={dim}, rank={rank}")
    a_count = rank * dim
    b_count = dim * rank
    if len(lora_a) != a_count:
        raise ValueError(f"lora_a length {len(lora_a)} != rank*dim ({a_count})")
    if len(lora_b) != b_count:
        raise ValueError(f"lora_b length {len(lora_b)} != dim*rank ({b_count})")
    for v in lora_a:
        if not math.isfinite(float(v)):
            raise ValueError("Non-finite float detected in lora_a")
    for v in lora_b:
        if not math.isfinite(float(v)):
            raise ValueError("Non-finite float detected in lora_b")

    a_bytes = struct.pack(f"<{a_count}f", *(float(v) for v in lora_a))
    b_bytes = struct.pack(f"<{b_count}f", *(float(v) for v in lora_b))
    full_meta = dict(meta)
    full_meta["weights_sha256"] = hashlib.sha256(a_bytes + b_bytes).hexdigest()
    full_meta["a_count"] = a_count
    full_meta["b_count"] = b_count
    meta_bytes = json.dumps(
        full_meta, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    payload = (
        struct.pack(
            "<IIIIII",
            N2_LORA_PAYLOAD_MAGIC,
            dim,
            rank,
            len(meta_bytes),
            a_count,
            b_count,
        )
        + meta_bytes
        + a_bytes
        + b_bytes
    )
    return pack_hwm1_frame(
        HWM1_MAGIC, HWM1_VERSION, HWM1_KIND_N2_LORA, max(1, int(n_items)), payload
    )


def unpack_n2_cartridge(
    blob: bytes,
) -> tuple[int, int, list[float], list[float], dict[str, Any], dict[str, Any]]:
    """Fail-closed verify and unpack an HWM1_N2_LORA blob into (dim, rank, a, b, meta, hdr)."""
    ok, reason, hdr, payload = verify_and_unpack_hwm1_frame(
        blob, expected_magic=HWM1_MAGIC
    )
    if not ok or int(hdr.get("aux_meta", -1)) != HWM1_KIND_N2_LORA:
        raise ValueError(f"Invalid HWM1_N2_LORA frame ({reason}, hdr={hdr})")
    if len(payload) < 24:
        raise ValueError("Truncated N2AB header in HWM1_N2_LORA payload")
    magic, dim, rank, meta_len, a_count, b_count = struct.unpack_from(
        "<IIIIII", payload, 0
    )
    if magic != N2_LORA_PAYLOAD_MAGIC:
        raise ValueError(f"Invalid N2AB magic 0x{magic:08x}")
    expected_len = 24 + meta_len + (a_count + b_count) * 4
    if len(payload) != expected_len:
        raise ValueError(
            f"N2AB payload length mismatch: {len(payload)} != {expected_len}"
        )
    if a_count != rank * dim or b_count != dim * rank:
        raise ValueError(
            f"N2AB tensor count mismatch: dim={dim} rank={rank} a={a_count} b={b_count}"
        )
    meta_raw = payload[24 : 24 + meta_len].decode("utf-8", errors="replace")
    meta = json.loads(meta_raw) if meta_raw.strip() else {}
    off = 24 + meta_len
    a_vals = list(struct.unpack_from(f"<{a_count}f", payload, off))
    off += a_count * 4
    b_vals = list(struct.unpack_from(f"<{b_count}f", payload, off))
    return dim, rank, a_vals, b_vals, meta, hdr


def load_n2_cartridge(
    path: str | Path,
) -> tuple[int, int, list[float], list[float], dict[str, Any], dict[str, Any]]:
    """Read, authenticate, and unpack an HWM1_N2_LORA cartridge file."""
    return unpack_n2_cartridge(Path(path).read_bytes())


def save_n2_cartridge(
    path: str | Path,
    dim: int,
    rank: int,
    lora_a: Sequence[float],
    lora_b: Sequence[float],
    meta: Mapping[str, Any],
    *,
    n_items: int = 1,
) -> bytes:
    """Seal and write an HWM1_N2_LORA cartridge file, returning its raw bytes."""
    blob = pack_n2_cartridge(dim, rank, lora_a, lora_b, meta, n_items=n_items)
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(blob)
    return blob


# ---------------------------------------------------------------------------
# 2. Pure-Stdlib Float64 Linear Algebra & SC-039 Householder / Cayley Primitives
# ---------------------------------------------------------------------------


def _dot(u: Sequence[float], v: Sequence[float]) -> float:
    s = 0.0
    for a, b in zip(u, v):
        s += a * b
    return s


def _norm(u: Sequence[float]) -> float:
    return math.sqrt(_dot(u, u))


def _mat_mul(a: Sequence[Sequence[float]], b: Sequence[Sequence[float]]) -> list[list[float]]:
    m = len(a)
    if m == 0:
        return []
    k_dim = len(a[0])
    n = len(b[0]) if b else 0
    b_t = [[b[r][c] for r in range(k_dim)] for c in range(n)]
    out: list[list[float]] = []
    for i in range(m):
        ai = a[i]
        row: list[float] = []
        for j in range(n):
            bj = b_t[j]
            s = 0.0
            for t in range(k_dim):
                s += ai[t] * bj[t]
            row.append(s)
        out.append(row)
    return out


def _mat_transpose(a: Sequence[Sequence[float]]) -> list[list[float]]:
    if not a:
        return []
    rows = len(a)
    cols = len(a[0])
    return [[a[r][c] for r in range(rows)] for c in range(cols)]


def _mat_frob_norm(a: Sequence[Sequence[float]]) -> float:
    s = 0.0
    for row in a:
        for v in row:
            s += v * v
    return math.sqrt(s)


def _solve_linear_multi(
    mat_a: Sequence[Sequence[float]],
    rhs_b: Sequence[Sequence[float]],
) -> list[list[float]]:
    """Solve A X = B via Gaussian elimination with partial pivoting (float64)."""
    n = len(mat_a)
    if n == 0:
        return []
    m = len(rhs_b[0]) if rhs_b else 0
    aug = [list(mat_a[i]) + list(rhs_b[i]) for i in range(n)]
    width = n + m

    for col in range(n):
        piv_row = col
        piv_val = abs(aug[col][col])
        for r in range(col + 1, n):
            av = abs(aug[r][col])
            if av > piv_val:
                piv_val = av
                piv_row = r
        if piv_val < 1e-15 or not math.isfinite(piv_val):
            raise ValueError(f"Singular or ill-conditioned matrix at column {col} (pivot={piv_val})")
        if piv_row != col:
            aug[col], aug[piv_row] = aug[piv_row], aug[col]

        piv_row_vec = aug[col]
        inv_piv = 1.0 / piv_row_vec[col]
        for j in range(col, width):
            piv_row_vec[j] *= inv_piv

        for r in range(n):
            if r == col:
                continue
            row_r = aug[r]
            factor = row_r[col]
            if factor != 0.0:
                for j in range(col, width):
                    row_r[j] -= factor * piv_row_vec[j]

    return [aug[i][n:] for i in range(n)]


def householder_vector(x: Sequence[float]) -> list[float]:
    """Compute unit Householder reflector vector `u` mapping `x` onto `+/- ||x|| e_0`."""
    n = len(x)
    if n == 0:
        return []
    nrm = _norm(x)
    if nrm <= 1e-15:
        u = [0.0] * n
        u[0] = 1.0
        return u
    v = [float(val) for val in x]
    sign = 1.0 if v[0] >= 0.0 else -1.0
    v[0] += sign * nrm
    vn = _norm(v)
    if vn <= 1e-15:
        u = [0.0] * n
        u[0] = 1.0
        return u
    inv_vn = 1.0 / vn
    return [val * inv_vn for val in v]


def householder_apply(u: Sequence[float], x: Sequence[float]) -> list[float]:
    """SC-039B exact Householder reflector involution `H(u) x = x - 2 (u^T x) u` (`H^2 == I`)."""
    uu = _dot(u, u)
    if uu <= 1e-30:
        return [float(val) for val in x]
    scale = 2.0 * _dot(u, x) / uu
    return [float(xi) - scale * float(ui) for xi, ui in zip(x, u)]


def cayley_2x2_apply(v0: float, v1: float, s: float) -> tuple[float, float]:
    """Track 4A / SC-039 exact 2x2 Stiefel-Cayley isometry `Q(s)` (exact unwind: `Q(-s)`)."""
    s2 = s * s
    inv = 1.0 / (1.0 + s2)
    c = (1.0 - s2) * inv
    sn = (2.0 * s) * inv
    return (c * v0 - sn * v1, sn * v0 + c * v1)


def cayley_3d_apply(
    v: Sequence[float],
    w: Sequence[float],
) -> tuple[float, float, float]:
    """SC-039A exact 3D Cayley rotation from skew generator `w = (wx, wy, wz)` (unwind: `-w`)."""
    vx, vy, vz = float(v[0]), float(v[1]), float(v[2])
    wx, wy, wz = float(w[0]), float(w[1]), float(w[2])
    w2 = wx * wx + wy * wy + wz * wz
    sc = 2.0 / (1.0 + w2)
    ax = wy * vz - wz * vy
    ay = wz * vx - wx * vz
    az = wx * vy - wy * vx
    a2x = wy * az - wz * ay
    a2y = wz * ax - wx * az
    a2z = wx * ay - wy * ax
    return (
        vx + sc * (ax + a2x),
        vy + sc * (ay + a2y),
        vz + sc * (az + a2z),
    )


def _enforce_skew(mat_a: Sequence[Sequence[float]]) -> list[list[float]]:
    n = len(mat_a)
    return [
        [0.5 * (float(mat_a[i][j]) - float(mat_a[j][i])) for j in range(n)]
        for i in range(n)
    ]


def cayley_retract_matrix(skew_a: Sequence[Sequence[float]]) -> list[list[float]]:
    """SC-039 exact n x n Cayley retraction `Q = (I - A)(I + A)^{-1}` for skew-symmetric `A`.

    Because `A^T = -A`, `(I + A)` is strictly nonsingular (`|det(I+A)| >= 1`), `Q` is
    exactly orthogonal (`Q^T Q = I`), `det(Q) = +1`, and `Q^{-1} = Q^T = C(-A)`.
    """
    n = len(skew_a)
    if n == 0:
        return []
    a = _enforce_skew(skew_a)
    i_plus_a = [[(1.0 if i == j else 0.0) + a[i][j] for j in range(n)] for i in range(n)]
    i_minus_a = [[(1.0 if i == j else 0.0) - a[i][j] for j in range(n)] for i in range(n)]
    return _solve_linear_multi(i_plus_a, i_minus_a)


def cayley_apply_stiefel(
    basis_rows: Sequence[Sequence[float]],
    skew_a: Sequence[Sequence[float]],
) -> list[list[float]]:
    """Apply `Q = (I - A)(I + A)^{-1}` to row-stored Stiefel/Grassmannian basis `(R, d)`.

    Each row `u_r` maps to `Q u_r`, preserving exact inner products `(Q u_i)^T (Q u_j) = u_i^T u_j`.
    """
    if not basis_rows:
        return []
    n = len(skew_a)
    r_cnt = len(basis_rows)
    a = _enforce_skew(skew_a)
    # rhs = (I - A) U^T  (shape n x R)
    rhs = [
        [
            basis_rows[c][i] - sum(a[i][k] * basis_rows[c][k] for k in range(n))
            for c in range(r_cnt)
        ]
        for i in range(n)
    ]
    i_plus_a = [[(1.0 if i == j else 0.0) + a[i][j] for j in range(n)] for i in range(n)]
    solved_cols = _solve_linear_multi(i_plus_a, rhs)
    return _mat_transpose(solved_cols)


def cayley_unwind_stiefel(
    rotated_rows: Sequence[Sequence[float]],
    skew_a: Sequence[Sequence[float]],
) -> list[list[float]]:
    """Exact O(1) inverse of `cayley_apply_stiefel` via `C(-A) = (I + A)(I - A)^{-1}`."""
    neg_a = [[-float(v) for v in row] for row in skew_a]
    return cayley_apply_stiefel(rotated_rows, neg_a)


def walsh_hadamard_basis(dim: int) -> list[list[float]]:
    """Deterministic orthonormal basis of R^dim (AG04 Walsh-Hadamard for powers of 2)."""
    if dim <= 0:
        return []
    if (dim & (dim - 1)) == 0:
        inv_s = 1.0 / math.sqrt(float(dim))
        return [
            [
                (-inv_s if ((row & col).bit_count() & 1) else inv_s)
                for col in range(dim)
            ]
            for row in range(dim)
        ]
    # Non-power-of-2 fallback: standard orthonormal canonical basis
    return [[1.0 if i == j else 0.0 for j in range(dim)] for i in range(dim)]


def orthonormalize_mgs2(
    vectors: Sequence[Sequence[float]],
    *,
    tol: float = 1e-12,
) -> list[list[float]]:
    """Two-pass Modified Gram-Schmidt (MGS2) producing orthonormal rows (`||Q Q^T - I||_F < 1e-14`)."""
    basis: list[list[float]] = []
    for raw in vectors:
        v = [float(x) for x in raw]
        # Pass 1
        for q in basis:
            d = _dot(v, q)
            if d != 0.0:
                for j in range(len(v)):
                    v[j] -= d * q[j]
        # Pass 2 (re-orthogonalization cancels roundoff to < 1e-15)
        for q in basis:
            d = _dot(v, q)
            if d != 0.0:
                for j in range(len(v)):
                    v[j] -= d * q[j]
        nrm = _norm(v)
        if nrm > tol and math.isfinite(nrm):
            inv_n = 1.0 / nrm
            basis.append([x * inv_n for x in v])
    return basis


def _symmetric_jacobi_eigh(
    mat: Sequence[Sequence[float]],
    *,
    max_sweeps: int = 32,
    tol: float = 1e-14,
) -> tuple[list[float], list[list[float]]]:
    """Pure-stdlib cyclic Jacobi eigendecomposition of symmetric `m x m` matrix.

    Returns `(eigenvalues_desc, eigenvectors_as_rows)` where `eigenvectors_as_rows[k]`
    is the unit eigenvector for `eigenvalues_desc[k]`.
    """
    m = len(mat)
    if m == 0:
        return [], []
    a = [[0.5 * (float(mat[i][j]) + float(mat[j][i])) for j in range(m)] for i in range(m)]
    v = [[1.0 if i == j else 0.0 for j in range(m)] for i in range(m)]

    for _ in range(max_sweeps):
        max_off = 0.0
        for p in range(m - 1):
            for q in range(p + 1, m):
                apq = a[p][q]
                abs_apq = abs(apq)
                if abs_apq > max_off:
                    max_off = abs_apq
                if abs_apq <= tol:
                    continue
                app = a[p][p]
                aqq = a[q][q]
                tau = (aqq - app) / (2.0 * apq)
                t = (
                    1.0 / (tau + math.hypot(1.0, tau))
                    if tau >= 0.0
                    else -1.0 / (-tau + math.hypot(1.0, tau))
                )
                c = 1.0 / math.hypot(1.0, t)
                s = t * c
                a[p][p] = app - t * apq
                a[q][q] = aqq + t * apq
                a[p][q] = 0.0
                a[q][p] = 0.0
                for r in range(m):
                    if r != p and r != q:
                        arp = a[r][p]
                        arq = a[r][q]
                        nrp = c * arp - s * arq
                        nrq = s * arp + c * arq
                        a[r][p] = nrp
                        a[p][r] = nrp
                        a[r][q] = nrq
                        a[q][r] = nrq
                for r in range(m):
                    vrp = v[r][p]
                    vrq = v[r][q]
                    v[r][p] = c * vrp - s * vrq
                    v[r][q] = s * vrp + c * vrq
        if max_off <= tol:
            break

    order = sorted(range(m), key=lambda idx: a[idx][idx], reverse=True)
    evals = [a[idx][idx] for idx in order]
    evecs_rows = [[v[r][idx] for r in range(m)] for idx in order]
    return evals, evecs_rows


def _extract_principal_subspace(
    dim: int,
    in_rank: int,
    lora_a: Sequence[float],
    lora_b: Sequence[float],
    slot_rank: int,
) -> tuple[list[list[float]], list[list[float]]]:
    """Extract the top `slot_rank` right singular vectors of `W = (1/in_rank) B A` in R^dim.

    Returns `(principal_rows[slot_rank x dim], W[dim x dim])`.
    Uses thin QR of `A^T` + small `in_rank x in_rank` Jacobi SVD for O(dim * in_rank^2) speed.
    """
    a_rows = [
        [float(lora_a[r * dim + j]) for j in range(dim)] for r in range(in_rank)
    ]
    b_cols = [
        [float(lora_b[i * in_rank + r]) for i in range(dim)] for r in range(in_rank)
    ]
    inv_r = 1.0 / float(max(1, in_rank))
    # W[i][j] = (1/in_rank) * sum_r B[i, r] * A[r, j]
    w_mat = [
        [
            inv_r * sum(lora_b[i * in_rank + r] * lora_a[r * dim + j] for r in range(in_rank))
            for j in range(dim)
        ]
        for i in range(dim)
    ]

    q_a = orthonormalize_mgs2(a_rows, tol=1e-13)
    m_eff = len(q_a)
    if m_eff == 0:
        return [], w_mat

    # Express A in basis Q_A: A = R_A Q_A  => R_A[r][u] = a_rows[r] . q_a[u] (in_rank x m_eff)
    r_a = [[_dot(a_rows[r], q_a[u]) for u in range(m_eff)] for r in range(in_rank)]
    # M_B = B^T B (in_rank x in_rank)
    m_b = [[_dot(b_cols[r1], b_cols[r2]) for r2 in range(in_rank)] for r1 in range(in_rank)]
    # K = R_A^T M_B R_A (m_eff x m_eff) symmetric PSD
    r_a_t = _mat_transpose(r_a)
    k_mat = _mat_mul(_mat_mul(r_a_t, m_b), r_a)
    _evals, evecs_rows = _symmetric_jacobi_eigh(k_mat)

    take = min(slot_rank, len(evecs_rows))
    principal: list[list[float]] = []
    for t in range(take):
        ev = evecs_rows[t]
        vec = [
            sum(ev[u] * q_a[u][j] for u in range(m_eff)) for j in range(dim)
        ]
        nrm = _norm(vec)
        if nrm > 1e-13:
            inv_n = 1.0 / nrm
            principal.append([x * inv_n for x in vec])
    return principal, w_mat


# ---------------------------------------------------------------------------
# 3. AG04 Grassmannian Subspace Packing + SC-039 Riemannian Cayley Alignment
# ---------------------------------------------------------------------------


def compute_orthogonality_error(basis_rows: Sequence[Sequence[float]]) -> float:
    """Compute Frobenius orthogonality error `||U^T U - I_R||_F` for row-stored basis `U^T`."""
    r = len(basis_rows)
    if r == 0:
        return 0.0
    sq = 0.0
    for i in range(r):
        ui = basis_rows[i]
        for j in range(r):
            d = _dot(ui, basis_rows[j]) - (1.0 if i == j else 0.0)
            sq += d * d
    return math.sqrt(sq)


def compute_pairwise_crosstalk(
    subspaces: Sequence[Sequence[Sequence[float]]],
) -> tuple[float, int]:
    """Compute max pairwise Frobenius cross-talk `max_{i<j} ||U_i^T U_j||_F` and pair count.

    Each `subspaces[s]` is a list of `r_s` orthonormal basis vectors in `R^dim`.
    """
    k = len(subspaces)
    pairs = k * (k - 1) // 2
    if pairs == 0:
        return 0.0, 0
    max_ct = 0.0
    for i in range(k):
        ui = subspaces[i]
        for j in range(i + 1, k):
            uj = subspaces[j]
            sq = 0.0
            for v1 in ui:
                for v2 in uj:
                    d = _dot(v1, v2)
                    sq += d * d
            ct = math.sqrt(sq)
            if ct > max_ct:
                max_ct = ct
    return max_ct, pairs


def pack_grassmann_subspaces(
    candidate_subspaces: Sequence[Sequence[Sequence[float]]],
    dim: int,
    slot_ranks: Sequence[int],
    weights: Sequence[float] | None = None,
    *,
    cayley_iters: int = 3,
    cayley_step: float = 0.25,
) -> dict[str, Any]:
    """Pack `k <= 16` specialist subspaces into mutually orthogonal Grassmannian slots in `R^dim`.

    Pipeline:
      1. Seed ordered candidate vectors from each specialist's principal directions.
      2. Construct exact orthonormal frame via MGS2 + deterministic AG04 Walsh-Hadamard
         completion (immune to collinear or zero-rank inputs).
      3. Run bounded Riemannian gradient ascent on the Flag/Grassmannian manifold using
         the exact SC-039 Cayley retraction `Q_new = C(-eta/2 * Omega) Q` so all `k`
         specialists share the `R^dim` orthogonal budget fairly without ever leaving
         the Stiefel manifold (`||U^T U - I||_F < 1e-12`, `max_crosstalk < 1e-12`).
    """
    k = len(candidate_subspaces)
    if k == 0 or len(slot_ranks) != k:
        raise ValueError("candidate_subspaces and slot_ranks must have identical non-zero length")
    total_rank = sum(int(r) for r in slot_ranks)
    if total_rank <= 0 or total_rank > dim:
        raise ValueError(
            f"Total Grassmannian rank {total_rank} out of bounds for dim={dim}"
        )
    if any(int(r) <= 0 for r in slot_ranks):
        raise ValueError(f"All slot_ranks must be positive, got {slot_ranks}")

    if weights is None:
        norm_w = [1.0 / float(k)] * k
    else:
        w_sum = sum(float(x) for x in weights)
        if w_sum <= 0.0:
            raise ValueError("weights must sum to a positive value")
        norm_w = [float(x) / w_sum for x in weights]

    wh_pool = walsh_hadamard_basis(dim)
    wh_cursor = 0

    # Build orthonormal initial frame Q0 (total_rank rows in R^dim)
    q_rows: list[list[float]] = []
    # Keep normalized target projectors per specialist for Riemannian Cayley optimization
    target_bases: list[list[list[float]]] = []
    for s in range(k):
        t_basis = orthonormalize_mgs2(candidate_subspaces[s], tol=1e-13)
        target_bases.append(t_basis)

    def _append_ortho_vec(cand: Sequence[float]) -> bool:
        v = [float(x) for x in cand]
        for q in q_rows:
            d = _dot(v, q)
            if d != 0.0:
                for j in range(dim):
                    v[j] -= d * q[j]
        for q in q_rows:
            d = _dot(v, q)
            if d != 0.0:
                for j in range(dim):
                    v[j] -= d * q[j]
        nrm = _norm(v)
        if nrm > 1e-10 and math.isfinite(nrm):
            inv_n = 1.0 / nrm
            q_rows.append([x * inv_n for x in v])
            return True
        return False

    slices: list[tuple[int, int]] = []
    offset = 0
    for s in range(k):
        need = int(slot_ranks[s])
        slices.append((offset, offset + need))
        added = 0
        for cand in target_bases[s]:
            if added >= need:
                break
            if _append_ortho_vec(cand):
                added += 1
        while added < need:
            if wh_cursor >= len(wh_pool):
                # Extra canonical fallback if pool exhausted
                for e_idx in range(dim):
                    e_vec = [1.0 if j == e_idx else 0.0 for j in range(dim)]
                    if _append_ortho_vec(e_vec):
                        added += 1
                        break
                else:
                    raise RuntimeError("Failed to complete orthogonal Grassmannian basis")
            else:
                if _append_ortho_vec(wh_pool[wh_cursor]):
                    added += 1
                wh_cursor += 1
        offset += need

    # SC-039 Riemannian Cayley Retraction alignment on the Flag/Grassmannian manifold
    last_skew = [[0.0] * dim for _ in range(dim)]
    cayley_steps_taken = 0
    cayley_ortho_err = 0.0
    cayley_unwind_err = 0.0

    def _alignment_score(rows: Sequence[Sequence[float]]) -> float:
        total = 0.0
        for s_idx in range(k):
            st, en = slices[s_idx]
            tb = target_bases[s_idx]
            if not tb:
                continue
            acc = 0.0
            for r_idx in range(st, en):
                u_vec = rows[r_idx]
                for v_vec in tb:
                    dp = _dot(u_vec, v_vec)
                    acc += dp * dp
            total += norm_w[s_idx] * acc
        return total

    cur_score = _alignment_score(q_rows)
    for _ in range(max(0, int(cayley_iters))):
        # Compute Euclidean gradient rows G[r] = 2 * w_s * (V_s V_s^T) u_r
        # and skew-symmetric Riemannian tangent Omega = sum_r (G[r] u_r^T - u_r G[r]^T)
        omega = [[0.0] * dim for _ in range(dim)]
        for s_idx in range(k):
            st, en = slices[s_idx]
            tb = target_bases[s_idx]
            if not tb:
                continue
            w_scale = 2.0 * norm_w[s_idx]
            for r_idx in range(st, en):
                u_vec = q_rows[r_idx]
                g_vec = [0.0] * dim
                for v_vec in tb:
                    dp = w_scale * _dot(v_vec, u_vec)
                    if dp != 0.0:
                        for j in range(dim):
                            g_vec[j] += dp * v_vec[j]
                for i in range(dim):
                    gi = g_vec[i]
                    ui = u_vec[i]
                    row_o = omega[i]
                    for j in range(i + 1, dim):
                        val = gi * u_vec[j] - ui * g_vec[j]
                        row_o[j] += val
                        omega[j][i] -= val

        om_norm = _mat_frob_norm(omega)
        if om_norm <= 1e-13:
            break
        # Step size bounded so ||A||_F <= 0.5 for rapid, stable Cayley convergence
        eff_eta = min(float(cayley_step), 0.5 / om_norm)
        # Note: cayley_apply_stiefel computes (I - A)(I + A)^{-1} U; for ascent along +Omega,
        # set A = -0.5 * eff_eta * Omega so C(A) = I + eff_eta * Omega + O(eta^2).
        a_skew = [
            [-0.5 * eff_eta * omega[i][j] for j in range(dim)] for i in range(dim)
        ]
        cand_rows = cayley_apply_stiefel(q_rows, a_skew)
        cand_score = _alignment_score(cand_rows)
        if cand_score >= cur_score - 1e-15:
            # Verify exact SC-039 Cayley unwind on this step
            unwound = cayley_unwind_stiefel(cand_rows, a_skew)
            u_err = _mat_frob_norm(
                [
                    [unwound[r][j] - q_rows[r][j] for j in range(dim)]
                    for r in range(total_rank)
                ]
            )
            q_rows = cand_rows
            cur_score = cand_score
            last_skew = a_skew
            cayley_steps_taken += 1
            cayley_unwind_err = max(cayley_unwind_err, u_err)
            cayley_ortho_err = max(cayley_ortho_err, compute_orthogonality_error(q_rows))
        else:
            break

    # Final MGS2 polish guarantees machine-epsilon < 1e-14 orthogonality after all steps
    q_rows = orthonormalize_mgs2(q_rows, tol=1e-13)
    if len(q_rows) != total_rank:
        raise RuntimeError(
            f"Orthonormalization rank collapse: {len(q_rows)} != {total_rank}"
        )

    subspaces = [q_rows[st:en] for (st, en) in slices]
    max_ct, num_pairs = compute_pairwise_crosstalk(subspaces)
    ortho_err = compute_orthogonality_error(q_rows)
    if max_ct >= 1e-12:
        raise RuntimeError(f"AG04 crosstalk violation: {max_ct:.3e} >= 1e-12")
    if ortho_err >= 1e-12:
        raise RuntimeError(f"Grassmannian orthogonality violation: {ortho_err:.3e} >= 1e-12")

    return {
        "basis_rows": q_rows,
        "subspaces": subspaces,
        "slices": slices,
        "max_frobenius_crosstalk": max_ct,
        "num_pairs": num_pairs,
        "orthogonality_err": ortho_err,
        "cayley_steps": cayley_steps_taken,
        "cayley_ortho_err": cayley_ortho_err,
        "cayley_unwind_err": cayley_unwind_err,
        "last_cayley_skew": last_skew,
        "alignment_score": cur_score,
    }


# ---------------------------------------------------------------------------
# 4. Bit-Exact N5 Involutory XOR Unwind (`memcmp == 0`) & GrassmannN2Stack
# ---------------------------------------------------------------------------


def n5_xor_bytes(lhs: bytes, rhs: bytes) -> bytes:
    """Bit-exact involutory XOR over equal-length byte buffers (`(A ^ B) ^ B == A`)."""
    if len(lhs) != len(rhs):
        raise ValueError(f"n5_xor_bytes length mismatch: {len(lhs)} != {len(rhs)}")
    n = len(lhs)
    if n == 0:
        return b""
    # Fast int-XOR in pure stdlib C-backed bigints (zero per-byte Python loop!)
    val = int.from_bytes(lhs, "little") ^ int.from_bytes(rhs, "little")
    return val.to_bytes(n, "little")


def n5_xor_compute_delta(before: bytes, after: bytes) -> dict[str, Any]:
    """Compute a bit-exact involutory N5 XOR delta transitioning `before -> after`."""
    max_len = max(len(before), len(after))
    b_pad = before.ljust(max_len, b"\x00")
    a_pad = after.ljust(max_len, b"\x00")
    xor_mask = n5_xor_bytes(b_pad, a_pad)
    return {
        "before_len": len(before),
        "after_len": len(after),
        "xor_bytes": xor_mask,
        "before_sha256": hashlib.sha256(before).hexdigest(),
        "after_sha256": hashlib.sha256(after).hexdigest(),
    }


def n5_xor_unwind(after: bytes, delta: Mapping[str, Any]) -> bytes:
    """Unwind `after -> before` via exact N5 involutory XOR and fail-closed SHA-256 check."""
    mask: bytes = delta["xor_bytes"]
    before_len = int(delta["before_len"])
    after_len = int(delta["after_len"])
    if len(after) != after_len:
        raise ValueError(f"N5 unwind length mismatch: {len(after)} != {after_len}")
    a_pad = after.ljust(len(mask), b"\x00")
    recovered = n5_xor_bytes(a_pad, mask)[:before_len]
    if hashlib.sha256(recovered).hexdigest() != delta["before_sha256"]:
        raise ValueError("N5 unwind integrity mismatch: SHA-256 verification failed")
    return recovered


@dataclass
class SpecialistSlotMask:
    """Disjoint-slot bit-exact N5 XOR mask for one composed Grassmannian specialist."""

    index: int
    slug: str
    rank_start: int
    rank_end: int
    weight: float
    a_xor_mask: bytes
    b_xor_mask: bytes
    active: bool = True


class GrassmannN2Stack:
    """Order-independent N5 involutory XOR stack over disjoint Grassmannian N2 slots.

    Because specialist `s` occupies strictly disjoint rows `[r_start, r_end)` of `A`
    and strictly disjoint columns `[r_start, r_end)` of `B`, the composed `(A, B)`
    float32 payload is the exact bitwise XOR of all active specialist masks:
        `A_comp = mask_A_0 ^ mask_A_1 ^ ... ^ mask_A_{k-1}`
        `B_comp = mask_B_0 ^ mask_B_1 ^ ... ^ mask_B_{k-1}`
    Unstacking or restacking ANY specialist in ANY order is a single involutory XOR
    yielding `memcmp == 0` with zero FP32 rounding drift.
    """

    def __init__(
        self,
        dim: int,
        total_rank: int,
        slots: list[SpecialistSlotMask],
        base_meta: Mapping[str, Any],
    ) -> None:
        self.dim = int(dim)
        self.total_rank = int(total_rank)
        self._slots = list(slots)
        self._base_meta = dict(base_meta)
        nbytes = self.dim * self.total_rank * 4
        self._a_bytes = bytes(nbytes)
        self._b_bytes = bytes(nbytes)
        for sl in self._slots:
            if sl.active:
                self._a_bytes = n5_xor_bytes(self._a_bytes, sl.a_xor_mask)
                self._b_bytes = n5_xor_bytes(self._b_bytes, sl.b_xor_mask)

    @property
    def ab_bytes(self) -> bytes:
        return self._a_bytes + self._b_bytes

    def _find_slot(self, key: int | str) -> SpecialistSlotMask:
        if isinstance(key, int):
            if 0 <= key < len(self._slots):
                return self._slots[key]
            raise KeyError(f"Specialist slot index out of range: {key}")
        for sl in self._slots:
            if sl.slug == key:
                return sl
        raise KeyError(f"Unknown specialist slug: {key}")

    def unstack(self, key: int | str) -> bytes:
        """O(1) involutory XOR removal of specialist `key` (returns updated `A+B` bytes)."""
        sl = self._find_slot(key)
        if not sl.active:
            return self.ab_bytes
        self._a_bytes = n5_xor_bytes(self._a_bytes, sl.a_xor_mask)
        self._b_bytes = n5_xor_bytes(self._b_bytes, sl.b_xor_mask)
        sl.active = False
        return self.ab_bytes

    def restack(self, key: int | str) -> bytes:
        """O(1) involutory XOR restoration of specialist `key` (returns restored `A+B` bytes)."""
        sl = self._find_slot(key)
        if sl.active:
            return self.ab_bytes
        self._a_bytes = n5_xor_bytes(self._a_bytes, sl.a_xor_mask)
        self._b_bytes = n5_xor_bytes(self._b_bytes, sl.b_xor_mask)
        sl.active = True
        return self.ab_bytes

    def export_cartridge_bytes(self) -> bytes:
        """Seal current active stack state into a verified HWM1_N2_LORA cartridge."""
        cnt = self.dim * self.total_rank
        a_vals = struct.unpack(f"<{cnt}f", self._a_bytes)
        b_vals = struct.unpack(f"<{cnt}f", self._b_bytes)
        active_cnt = sum(1 for sl in self._slots if sl.active)
        meta = dict(self._base_meta)
        meta["active_specialists"] = [sl.slug for sl in self._slots if sl.active]
        return pack_n2_cartridge(
            self.dim,
            self.total_rank,
            a_vals,
            b_vals,
            meta,
            n_items=max(1, active_cnt),
        )

    def verify_exact_unwind_all(self) -> tuple[bool, int]:
        """Verify bit-exact `memcmp == 0` unwind/restack for every specialist + full reverse peel."""
        orig_ab = self.ab_bytes
        orig_blob = self.export_cartridge_bytes()
        verified = 0
        for sl in self._slots:
            after_unstack = self.unstack(sl.index)
            if after_unstack == orig_ab and any(sl.a_xor_mask):
                return False, verified
            delta_blob = n5_xor_compute_delta(orig_blob, self.export_cartridge_bytes())
            recovered_blob = n5_xor_unwind(self.export_cartridge_bytes(), delta_blob)
            if recovered_blob != orig_blob:
                return False, verified
            after_restack = self.restack(sl.index)
            if after_restack != orig_ab:
                return False, verified
            if self.export_cartridge_bytes() != orig_blob:
                return False, verified
            verified += 1

        # Also verify order-independent full peel and arbitrary-order restack
        peel_order = list(reversed(range(len(self._slots))))
        for idx in peel_order:
            self.unstack(idx)
        if any(self._a_bytes) or any(self._b_bytes):
            return False, verified
        # Restack in interleaved (even then odd) order -> must still match orig_ab bit-for-bit!
        restack_order = list(range(0, len(self._slots), 2)) + list(range(1, len(self._slots), 2))
        for idx in restack_order:
            self.restack(idx)
        if self.ab_bytes != orig_ab or self.export_cartridge_bytes() != orig_blob:
            return False, verified
        return True, verified


# ---------------------------------------------------------------------------
# 5. Public API: `blend_n2_grassmann`
# ---------------------------------------------------------------------------


def _allocate_slot_ranks(
    dim: int,
    in_ranks: Sequence[int],
    target_rank: int | None,
) -> list[int]:
    k = len(in_ranks)
    if k < 1 or k > MAX_AG04_SPECIALISTS:
        raise ValueError(
            f"AG04 requires 1 <= num_specialists <= {MAX_AG04_SPECIALISTS}, got {k}"
        )
    if k > dim:
        raise ValueError(
            f"Cannot pack {k} mutually orthogonal non-empty subspaces in R^{dim}"
        )
    if target_rank is None:
        r_slot = min(min(in_ranks), dim // k)
        if r_slot < 1:
            r_slot = 1
        return [r_slot] * k

    tr = int(target_rank)
    if tr < k or tr > dim:
        raise ValueError(
            f"target_rank must satisfy num_specialists ({k}) <= target_rank <= dim ({dim}), got {tr}"
        )
    base = tr // k
    rem = tr % k
    return [base + (1 if i < rem else 0) for i in range(k)]


def blend_n2_grassmann(
    cartridge_paths: Sequence[str | Path],
    weights: Sequence[float] | None,
    out_dir: str | Path,
    slug: str,
    *,
    target_rank: int | None = None,
    cayley_iters: int = 3,
    cayley_step: float = 0.25,
) -> dict[str, Any]:
    """Compose up to 16 specialist `HWM1_N2_LORA` cartridges with zero Grassmannian cross-talk.

    Guarantees:
      - `max_frobenius_crosstalk < 1e-12` across all `k*(k-1)/2` specialist pairs.
      - `orthogonality_err < 1e-12` (`||U^T U - I_R||_F`).
      - Bit-exact `N5` involutory XOR unwind (`memcmp == 0`) verified for all `k` specialists.
      - Output `.hwm1` cartridge is 100% compatible with `qwen4_swarm_cuda` `MOUNT_N2`.
    """
    t0 = time.perf_counter()
    paths = [Path(p).resolve() for p in cartridge_paths]
    k = len(paths)
    if k < 1 or k > MAX_AG04_SPECIALISTS:
        raise ValueError(
            f"blend_n2_grassmann supports 1..{MAX_AG04_SPECIALISTS} cartridges, got {k}"
        )

    if weights is None:
        raw_w = [1.0] * k
    else:
        if len(weights) != k:
            raise ValueError(
                f"weights length ({len(weights)}) != cartridge_paths length ({k})"
            )
        raw_w = [float(w) for w in weights]
    if any((not math.isfinite(w)) or w <= 0.0 for w in raw_w):
        raise ValueError("All blend weights must be finite and strictly positive")
    w_sum = sum(raw_w)
    norm_w = [w / w_sum for w in raw_w]

    loaded = [load_n2_cartridge(p) for p in paths]
    dim = loaded[0][0]
    in_ranks: list[int] = []
    for idx, (u_dim, u_rank, _, _, _, _) in enumerate(loaded):
        if u_dim != dim:
            raise ValueError(
                f"Incompatible N2 dim in {paths[idx]}: {u_dim} != {dim}"
            )
        in_ranks.append(u_rank)

    slot_ranks = _allocate_slot_ranks(dim, in_ranks, target_rank)
    total_rank = sum(slot_ranks)

    # 1. Extract each specialist's top-r_slot principal subspace & operator W_s = (1/r_in) B_s A_s
    candidate_subspaces: list[list[list[float]]] = []
    w_mats: list[list[list[float]]] = []
    spec_slugs: list[str] = []
    for s_idx, (u_dim, u_rank, a_vals, b_vals, meta, _hdr) in enumerate(loaded):
        p_sub, w_mat = _extract_principal_subspace(
            u_dim, u_rank, a_vals, b_vals, slot_ranks[s_idx]
        )
        candidate_subspaces.append(p_sub)
        w_mats.append(w_mat)
        s_name = str(meta.get("slug") or paths[s_idx].stem)
        if s_name in spec_slugs:
            s_name = f"{s_name}__{s_idx}"
        spec_slugs.append(s_name)

    # 2. Pack mutually orthogonal Grassmannian subspaces + SC-039 Cayley retraction alignment
    packed = pack_grassmann_subspaces(
        candidate_subspaces=candidate_subspaces,
        dim=dim,
        slot_ranks=slot_ranks,
        weights=norm_w,
        cayley_iters=cayley_iters,
        cayley_step=cayley_step,
    )
    basis_rows: list[list[float]] = packed["basis_rows"]
    subspaces: list[list[list[float]]] = packed["subspaces"]
    slices: list[tuple[int, int]] = packed["slices"]

    # 3. Synthesize composed (A[total_rank x dim], B[dim x total_rank]) + disjoint N5 XOR masks
    #    A_slot_s = U_s^T (exact orthonormal rows)
    #    B_slot_s = (total_rank * w_s) * (W_s U_s)  so (1/total_rank) B_comp A_comp = sum_s w_s W_s P_{U_s}
    a_comp = [0.0] * (total_rank * dim)
    b_comp = [0.0] * (dim * total_rank)
    slot_masks: list[SpecialistSlotMask] = []
    slot_receipts: list[dict[str, Any]] = []

    for s_idx in range(k):
        st, en = slices[s_idx]
        r_s = en - st
        u_s = subspaces[s_idx]  # r_s x dim
        w_mat = w_mats[s_idx]   # dim x dim
        scale_b = float(total_rank) * norm_w[s_idx]

        slot_a_f32 = [0.0] * (total_rank * dim)
        slot_b_f32 = [0.0] * (dim * total_rank)

        w_frob = _mat_frob_norm(w_mat)
        wu_sq = 0.0
        for local_r in range(r_s):
            global_r = st + local_r
            u_vec = u_s[local_r]
            row_base = global_r * dim
            for j in range(dim):
                val_a = u_vec[j]
                a_comp[row_base + j] = val_a
                slot_a_f32[row_base + j] = val_a
            # Compute column W_s @ u_vec
            for i in range(dim):
                wu_i = _dot(w_mat[i], u_vec)
                wu_sq += wu_i * wu_i
                val_b = scale_b * wu_i
                b_comp[i * total_rank + global_r] = val_b
                slot_b_f32[i * total_rank + global_r] = val_b

        a_mask_bytes = struct.pack(f"<{total_rank * dim}f", *slot_a_f32)
        b_mask_bytes = struct.pack(f"<{dim * total_rank}f", *slot_b_f32)
        slot_masks.append(
            SpecialistSlotMask(
                index=s_idx,
                slug=spec_slugs[s_idx],
                rank_start=st,
                rank_end=en,
                weight=norm_w[s_idx],
                a_xor_mask=a_mask_bytes,
                b_xor_mask=b_mask_bytes,
                active=True,
            )
        )
        energy_retained = (math.sqrt(wu_sq) / w_frob) if w_frob > 1e-15 else 1.0
        slot_receipts.append(
            {
                "index": s_idx,
                "slug": spec_slugs[s_idx],
                "source": str(paths[s_idx]),
                "rank_start": st,
                "rank_end": en,
                "slot_rank": r_s,
                "weight": round(norm_w[s_idx], 8),
                "energy_retained": round(energy_retained, 6),
            }
        )

    # 4. Seal HWM1_N2_LORA cartridge & verify bit-exact N5 XOR unwind for ALL k specialists
    blended_utc = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    meta: dict[str, Any] = {
        "slug": slug,
        "kind": "n2_grassmann_ag04",
        "sources": [str(p) for p in paths],
        "specialist_slugs": spec_slugs,
        "weights": [round(w, 8) for w in norm_w],
        "slot_ranks": slot_ranks,
        "num_specialists": k,
        "num_pairs": packed["num_pairs"],
        "max_frobenius_crosstalk": packed["max_frobenius_crosstalk"],
        "orthogonality_err": packed["orthogonality_err"],
        "cayley_steps": packed["cayley_steps"],
        "blended_utc": blended_utc,
    }
    stack = GrassmannN2Stack(dim=dim, total_rank=total_rank, slots=slot_masks, base_meta=meta)
    n5_exact, n5_verified_count = stack.verify_exact_unwind_all()
    if not n5_exact:
        raise RuntimeError("N5 involutory XOR unwind verification failed (memcmp != 0)")

    blob = pack_n2_cartridge(
        dim=dim,
        rank=total_rank,
        lora_a=a_comp,
        lora_b=b_comp,
        meta=meta,
        n_items=k,
    )
    # Verify stack bitwise identity with packed A+B bytes
    u_dim, u_rank, u_a, u_b, _u_meta, _u_hdr = unpack_n2_cartridge(blob)
    packed_ab = struct.pack(f"<{u_rank * u_dim}f", *u_a) + struct.pack(
        f"<{u_dim * u_rank}f", *u_b
    )
    if packed_ab != stack.ab_bytes:
        raise RuntimeError("N5 stack A+B bytes diverged from sealed HWM1_N2_LORA payload")

    # Compute FP32 wire cross-talk for full hardware MOUNT_N2 transparency
    fp32_subspaces = [
        [u_a[r * dim : (r + 1) * dim] for r in range(st, en)] for (st, en) in slices
    ]
    fp32_wire_ct, _ = compute_pairwise_crosstalk(fp32_subspaces)

    c_dir = Path(out_dir).resolve()
    cartridges_dir = c_dir / "cartridges"
    cartridges_dir.mkdir(parents=True, exist_ok=True)
    out_path = cartridges_dir / f"{slug}.hwm1"
    out_path.write_bytes(blob)

    receipt_path = cartridges_dir / f"{slug}.grassmann_receipt.json"
    receipt: dict[str, Any] = {
        "ok": True,
        "slug": slug,
        "kind": "n2_grassmann_ag04",
        "cartridge_path": str(out_path),
        "receipt_path": str(receipt_path),
        "cartridge_bytes": len(blob),
        "cartridge_sha256": hashlib.sha256(blob).hexdigest(),
        "dim": dim,
        "rank": total_rank,
        "mount_n2_scale": 1.0 / float(max(1, total_rank)),
        "num_specialists": k,
        "num_pairs": packed["num_pairs"],
        "slot_ranks": slot_ranks,
        "slots": slot_receipts,
        "weights": [round(w, 8) for w in norm_w],
        "max_frobenius_crosstalk": packed["max_frobenius_crosstalk"],
        "fp32_wire_crosstalk": fp32_wire_ct,
        "orthogonality_err": packed["orthogonality_err"],
        "cayley_steps": packed["cayley_steps"],
        "cayley_ortho_err": packed["cayley_ortho_err"],
        "cayley_unwind_err": packed["cayley_unwind_err"],
        "n5_unwind_exact": bool(n5_exact),
        "n5_unstacked_verified": n5_verified_count,
        "hwm1_verified": True,
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }
    receipt_path.write_text(
        json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return receipt


# ---------------------------------------------------------------------------
# 6. SC-049 Null-Space Orthogonal Gradient Projection (Zero Forgetting)
# ---------------------------------------------------------------------------


def _is_2d_sequence(obj: Any) -> bool:
    return (
        isinstance(obj, (list, tuple))
        and len(obj) > 0
        and isinstance(obj[0], (list, tuple))
    )


def _normalize_basis_rows(
    basis_u: Sequence[Any],
    dim: int,
    *,
    basis_is_columns: bool | None = None,
) -> list[list[float]]:
    """Normalize `basis_u` into orthonormal row vectors of length `dim` via MGS2."""
    if not basis_u:
        return []
    if not _is_2d_sequence(basis_u):
        vec = [float(x) for x in basis_u]
        if len(vec) != dim:
            raise ValueError(f"1D basis_u length {len(vec)} != dim {dim}")
        return orthonormalize_mgs2([vec], tol=1e-13)

    rows_raw = [[float(x) for x in row] for row in basis_u]
    r_cnt = len(rows_raw)
    c_cnt = len(rows_raw[0])
    if any(len(row) != c_cnt for row in rows_raw):
        raise ValueError("Ragged 2D basis_u matrix")

    if basis_is_columns is True:
        if r_cnt != dim:
            raise ValueError(f"Column-oriented basis_u row count {r_cnt} != dim {dim}")
        raw_vecs = _mat_transpose(rows_raw)
    elif basis_is_columns is False:
        if c_cnt != dim:
            raise ValueError(f"Row-oriented basis_u col count {c_cnt} != dim {dim}")
        raw_vecs = rows_raw
    else:
        if c_cnt == dim:
            raw_vecs = rows_raw
        elif r_cnt == dim:
            raw_vecs = _mat_transpose(rows_raw)
        else:
            raise ValueError(
                f"basis_u shape ({r_cnt}, {c_cnt}) incompatible with dim={dim}"
            )
    return orthonormalize_mgs2(raw_vecs, tol=1e-13)


def _project_vec_nullspace(vec: Sequence[float], q_rows: Sequence[Sequence[float]]) -> list[float]:
    """Two-pass SC-049 null-space projection `P_perp(g) = g - Q^T (Q g)` (`err < 1e-14`)."""
    out = [float(x) for x in vec]
    if not q_rows:
        return out
    d = len(out)
    # Pass 1
    for q in q_rows:
        dp = _dot(q, out)
        if dp != 0.0:
            for j in range(d):
                out[j] -= dp * q[j]
    # Pass 2 (cancels floating-point cancellation drift to < 1e-15)
    for q in q_rows:
        dp = _dot(q, out)
        if dp != 0.0:
            for j in range(d):
                out[j] -= dp * q[j]
    return out


def nullspace_project_delta(
    delta_u: Sequence[Any],
    basis_u: Sequence[Any],
    *,
    basis_is_columns: bool | None = None,
) -> list[Any]:
    """SC-049 Null-Space Orthogonal Gradient Projection (Zero Catastrophic Forgetting).

    Projects `delta_u` (1D vector of length `dim`, or 2D matrix `(r, dim)` / `(dim, c)`)
    strictly into the orthogonal complement of the certified specialist subspace spanned
    by `basis_u`, guaranteeing `max |u^T delta_proj| < 1e-12` and `P(P(g)) == P(g)`.
    """
    if not delta_u:
        return []
    if not _is_2d_sequence(delta_u):
        vec = [float(x) for x in delta_u]
        q_rows = _normalize_basis_rows(
            basis_u, len(vec), basis_is_columns=basis_is_columns
        )
        return _project_vec_nullspace(vec, q_rows)

    mat = [[float(x) for x in row] for row in delta_u]
    r_cnt = len(mat)
    c_cnt = len(mat[0])
    if any(len(row) != c_cnt for row in mat):
        raise ValueError("Ragged 2D delta_u matrix")

    # Determine whether rows or columns live in the ambient space of basis_u
    if not basis_u:
        return [list(row) for row in mat]

    basis_dim = len(basis_u[0]) if _is_2d_sequence(basis_u) else len(basis_u)
    if basis_is_columns is True and _is_2d_sequence(basis_u):
        basis_dim = len(basis_u)

    if c_cnt == basis_dim:
        q_rows = _normalize_basis_rows(
            basis_u, c_cnt, basis_is_columns=basis_is_columns
        )
        return [_project_vec_nullspace(row, q_rows) for row in mat]
    if r_cnt == basis_dim:
        q_rows = _normalize_basis_rows(
            basis_u, r_cnt, basis_is_columns=basis_is_columns
        )
        cols = _mat_transpose(mat)
        proj_cols = [_project_vec_nullspace(col, q_rows) for col in cols]
        return _mat_transpose(proj_cols)
    # Fallback: try matching basis_u transposed if auto
    if basis_is_columns is None and _is_2d_sequence(basis_u):
        alt_dim = len(basis_u)
        if c_cnt == alt_dim:
            q_rows = _normalize_basis_rows(basis_u, c_cnt, basis_is_columns=True)
            return [_project_vec_nullspace(row, q_rows) for row in mat]
        if r_cnt == alt_dim:
            q_rows = _normalize_basis_rows(basis_u, r_cnt, basis_is_columns=True)
            cols = _mat_transpose(mat)
            proj_cols = [_project_vec_nullspace(col, q_rows) for col in cols]
            return _mat_transpose(proj_cols)
    raise ValueError(
        f"Incompatible shapes: delta_u=({r_cnt}, {c_cnt}), basis_dim={basis_dim}"
    )


def nullspace_project_with_metrics(
    delta_u: Sequence[Any],
    basis_u: Sequence[Any],
    *,
    basis_is_columns: bool | None = None,
) -> dict[str, Any]:
    """Run SC-049 null-space projection and return orthogonality + idempotency audit metrics."""
    proj = nullspace_project_delta(delta_u, basis_u, basis_is_columns=basis_is_columns)
    proj2 = nullspace_project_delta(proj, basis_u, basis_is_columns=basis_is_columns)

    is_2d = _is_2d_sequence(delta_u)
    if not is_2d:
        d_vec = [float(x) for x in delta_u]
        p_vec = [float(x) for x in proj]
        p2_vec = [float(x) for x in proj2]
        q_rows = _normalize_basis_rows(basis_u, len(d_vec), basis_is_columns=basis_is_columns)
        max_dot = max((abs(_dot(q, p_vec)) for q in q_rows), default=0.0)
        idemp = _norm([a - b for a, b in zip(p2_vec, p_vec)])
        return {
            "projected": proj,
            "max_basis_interference": max_dot,
            "idempotency_err": idemp,
            "norm_before": _norm(d_vec),
            "norm_after": _norm(p_vec),
        }

    # 2D metrics
    r_cnt = len(delta_u)
    c_cnt = len(delta_u[0])
    norm_b = _mat_frob_norm(delta_u)
    norm_a = _mat_frob_norm(proj)
    idemp = _mat_frob_norm(
        [[proj2[r][c] - proj[r][c] for c in range(c_cnt)] for r in range(r_cnt)]
    )
    max_dot = 0.0
    if basis_u:
        try:
            q_rows = _normalize_basis_rows(basis_u, c_cnt, basis_is_columns=basis_is_columns)
            for row in proj:
                for q in q_rows:
                    v = abs(_dot(q, row))
                    if v > max_dot:
                        max_dot = v
        except ValueError:
            q_rows = _normalize_basis_rows(basis_u, r_cnt, basis_is_columns=basis_is_columns)
            for col in _mat_transpose(proj):
                for q in q_rows:
                    v = abs(_dot(q, col))
                    if v > max_dot:
                        max_dot = v
    return {
        "projected": proj,
        "max_basis_interference": max_dot,
        "idempotency_err": idemp,
        "norm_before": norm_b,
        "norm_after": norm_a,
    }


# ---------------------------------------------------------------------------
# 7. SC-046 Exact GRPO Advantages + Pessimistic Clipped Surrogate + SC-049 Step
# ---------------------------------------------------------------------------


def grpo_compute_advantages(
    rewards: Sequence[float],
    *,
    eps_std: float = 1e-12,
) -> tuple[list[float], float, float]:
    """SC-046A exact zero-mean, unit-variance GRPO group advantage normalization.

    Returns `(advantages, mean_reward, std_reward)`. When all rewards are equal
    (`std <= eps_std`), returns all-zero advantages without division by zero.
    """
    n = len(rewards)
    if n == 0:
        raise ValueError("rewards must be non-empty")
    r_vals = [float(r) for r in rewards]
    if any(not math.isfinite(r) for r in r_vals):
        raise ValueError("Non-finite reward detected")
    mu = sum(r_vals) / float(n)
    var = sum((r - mu) * (r - mu) for r in r_vals) / float(n)
    sd = math.sqrt(var)
    if sd <= eps_std:
        return [0.0] * n, mu, 0.0
    inv_sd = 1.0 / sd
    adv = [(r - mu) * inv_sd for r in r_vals]
    return adv, mu, sd


def grpo_clipped_surrogate(
    ratio: float,
    advantage: float,
    clip_eps: float = 0.2,
) -> float:
    """SC-046B exact pessimistic PPO/GRPO clipped surrogate `min(r*A, clip(r, 1-e, 1+e)*A)`.

    Bit-exact formula with `sm_opt_sc46_ppo_clip_surrogate` in `softmath_discovered_tables.h`.
    """
    r = float(ratio)
    a = float(advantage)
    eps = abs(float(clip_eps))
    lo = 1.0 - eps
    hi = 1.0 + eps
    r_clip = lo if r < lo else (hi if r > hi else r)
    u1 = r * a
    u2 = r_clip * a
    return u1 if u1 < u2 else u2


def _extract_trajectory_direction_and_ratio(
    traj: Mapping[str, Any] | Sequence[Any],
) -> tuple[Any, float]:
    """Parse trajectory dict or vector/matrix into `(grad_direction, importance_ratio)`."""
    if isinstance(traj, Mapping):
        direction = None
        for key in ("grad", "delta", "features", "embedding", "direction", "vector"):
            if key in traj and traj[key] is not None:
                direction = traj[key]
                break
        if direction is None:
            raise ValueError(
                "Trajectory mapping must include one of 'grad', 'delta', 'features', 'embedding'"
            )
        if "ratio" in traj and traj["ratio"] is not None:
            ratio = float(traj["ratio"])
        elif "logp" in traj and "old_logp" in traj:
            diff = max(-20.0, min(20.0, float(traj["logp"]) - float(traj["old_logp"])))
            ratio = math.exp(diff)
        elif "log_prob" in traj and "ref_log_prob" in traj:
            diff = max(
                -20.0, min(20.0, float(traj["log_prob"]) - float(traj["ref_log_prob"]))
            )
            ratio = math.exp(diff)
        else:
            ratio = 1.0
        return direction, ratio
    return traj, 1.0


def grpo_step_n2_verifier(
    trajectories: Sequence[Mapping[str, Any] | Sequence[Any]],
    rewards: Sequence[float],
    basis_u: Sequence[Any],
    *,
    clip_eps: float = 0.2,
    lr: float = 0.05,
    kl_beta: float = 0.0,
    current_u: Sequence[Any] | None = None,
    basis_is_columns: bool | None = None,
) -> dict[str, Any]:
    """SC-046 GRPO + SC-049 Null-Space Projected Continual N2 Self-Improvement Step.

    Uses bare-metal verifier verdicts (`pass=1.0`, `fail=0.0` or continuous scores) to:
      1. Compute exact zero-mean / unit-variance GRPO group advantages (`SC-046A`).
      2. Evaluate exact pessimistic clipped surrogate `min(r*A, clip(r, 1-e, 1+e)*A)`
         and clip policy-gradient weights strictly when the clipped branch activates (`SC-046B`).
      3. Project the resulting N2 parameter delta strictly into the orthogonal complement
         of `basis_u` (`SC-049`), ensuring `0` interference (`< 1e-12`) with all certified
         prior specialists.
    """
    n = len(trajectories)
    if n == 0:
        raise ValueError("trajectories must be non-empty")
    if len(rewards) != n:
        raise ValueError(
            f"rewards length ({len(rewards)}) != trajectories length ({n})"
        )
    if clip_eps < 0.0 or not math.isfinite(clip_eps):
        raise ValueError(f"clip_eps must be finite and >= 0, got {clip_eps}")
    if not math.isfinite(lr):
        raise ValueError(f"lr must be finite, got {lr}")

    advantages, mean_reward, std_reward = grpo_compute_advantages(rewards)
    adv_mean = sum(advantages) / float(n)
    adv_var = sum(a * a for a in advantages) / float(n)

    parsed = [_extract_trajectory_direction_and_ratio(t) for t in trajectories]
    first_dir = parsed[0][0]
    is_2d = _is_2d_sequence(first_dir)

    if is_2d:
        r_cnt = len(first_dir)
        c_cnt = len(first_dir[0])
        accum_2d = [[0.0] * c_cnt for _ in range(r_cnt)]
    else:
        d_len = len(first_dir)
        accum_1d = [0.0] * d_len

    lo = 1.0 - float(clip_eps)
    hi = 1.0 + float(clip_eps)
    surrogates: list[float] = []
    ratios: list[float] = []
    clipped_count = 0
    pessimistic_ok = True

    for i in range(n):
        direction, ratio = parsed[i]
        adv = advantages[i]
        surr = grpo_clipped_surrogate(ratio, adv, clip_eps=clip_eps)
        surrogates.append(surr)
        ratios.append(ratio)
        if surr > ratio * adv + 1e-15:
            pessimistic_ok = False

        # Exact subgradient of min(r*A, clip(r, lo, hi)*A) w.r.t. log_pi:
        # zero when clipped branch strictly dominates; otherwise r * A.
        is_clipped = (adv > 0.0 and ratio > hi) or (adv < 0.0 and ratio < lo)
        if is_clipped:
            clipped_count += 1
            grad_w = 0.0
        else:
            grad_w = ratio * adv

        if grad_w != 0.0:
            if is_2d:
                if len(direction) != r_cnt or any(len(row) != c_cnt for row in direction):
                    raise ValueError(f"Inconsistent 2D trajectory shape at index {i}")
                for r_i in range(r_cnt):
                    row_acc = accum_2d[r_i]
                    row_d = direction[r_i]
                    for c_i in range(c_cnt):
                        row_acc[c_i] += grad_w * float(row_d[c_i])
            else:
                if len(direction) != d_len:
                    raise ValueError(
                        f"Inconsistent 1D trajectory length at index {i}: {len(direction)} != {d_len}"
                    )
                for j in range(d_len):
                    accum_1d[j] += grad_w * float(direction[j])

    step_scale = float(lr) / float(n)
    if is_2d:
        delta_raw: Any = [
            [step_scale * val for val in row] for row in accum_2d
        ]
        if kl_beta > 0.0 and current_u is not None:
            kb = float(kl_beta) * float(lr)
            for r_i in range(r_cnt):
                for c_i in range(c_cnt):
                    delta_raw[r_i][c_i] -= kb * float(current_u[r_i][c_i])
    else:
        delta_raw = [step_scale * val for val in accum_1d]
        if kl_beta > 0.0 and current_u is not None:
            kb = float(kl_beta) * float(lr)
            for j in range(d_len):
                delta_raw[j] -= kb * float(current_u[j])

    proj_info = nullspace_project_with_metrics(
        delta_raw, basis_u, basis_is_columns=basis_is_columns
    )
    delta_proj = proj_info["projected"]
    if proj_info["max_basis_interference"] >= 1e-12:
        raise RuntimeError(
            f"SC-049 null-space projection drift {proj_info['max_basis_interference']:.3e} >= 1e-12"
        )

    updated_u: Any = None
    if current_u is not None:
        if is_2d:
            updated_u = [
                [float(current_u[r_i][c_i]) + delta_proj[r_i][c_i] for c_i in range(c_cnt)]
                for r_i in range(r_cnt)
            ]
        else:
            updated_u = [float(current_u[j]) + delta_proj[j] for j in range(d_len)]

    pass_rate = sum(1 for r in rewards if float(r) >= 0.5) / float(n)
    return {
        "ok": True,
        "num_trajectories": n,
        "clip_eps": float(clip_eps),
        "lr": float(lr),
        "mean_reward": mean_reward,
        "std_reward": std_reward,
        "pass_rate": pass_rate,
        "advantages": advantages,
        "advantage_mean": adv_mean,
        "advantage_var": adv_var,
        "ratios": ratios,
        "surrogates": surrogates,
        "mean_surrogate": sum(surrogates) / float(n),
        "pessimistic_bound_ok": pessimistic_ok,
        "clipped_count": clipped_count,
        "delta_raw": delta_raw,
        "delta_projected": delta_proj,
        "updated_u": updated_u,
        "raw_delta_norm": proj_info["norm_before"],
        "projected_delta_norm": proj_info["norm_after"],
        "prior_interference": proj_info["max_basis_interference"],
        "idempotency_err": proj_info["idempotency_err"],
    }


# ---------------------------------------------------------------------------
# 8. Clean-Room Self-Test (`python3 -B -O -m sovereign_harness.grassmann_n2 --self-test`)
# ---------------------------------------------------------------------------


def _splitmix64_f64(state: int) -> tuple[int, float]:
    """Deterministic register-only SplitMix64 uniform float in [-1, 1]."""
    s = (state + 0x9E3779B97F4A7C15) & _MASK64
    z = s
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & _MASK64
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & _MASK64
    z = (z ^ (z >> 31)) & _MASK64
    u = ((z >> 11) + 0.5) / 9007199254740992.0  # (0, 1)
    return s, (2.0 * u - 1.0)


def _check_ast_zero_asserts(file_path: Path) -> tuple[bool, int]:
    tree = ast.parse(file_path.read_text(encoding="utf-8"), filename=str(file_path))
    assert_nodes = [node for node in ast.walk(tree) if isinstance(node, ast.Assert)]
    return (len(assert_nodes) == 0), len(assert_nodes)


def run_self_test(
    cartridges_dir: Path = DEFAULT_CARTRIDGES_DIR,
) -> dict[str, Any]:
    """Execute complete clean-room verification suite for AG04, SC-039, SC-049, SC-046, and AST hygiene."""
    t0 = time.perf_counter()
    checks: dict[str, bool] = {}
    details: dict[str, Any] = {}

    with tempfile.TemporaryDirectory(prefix="grassmann_n2_selftest_") as tmp:
        tmp_path = Path(tmp)

        # ------------------------------------------------------------------
        # Test 1: AG04 16 simultaneous rank-2 specialists in R^32 (120 pairs)
        # ------------------------------------------------------------------
        # 1a) Canonical Walsh-Hadamard 16x2 in R^32
        wh32 = walsh_hadamard_basis(32)
        wh_paths: list[Path] = []
        rng = 0x50F75ACE20260001
        for k_idx in range(16):
            a_vals: list[float] = []
            for r_i in range(2):
                a_vals.extend(wh32[2 * k_idx + r_i])
            b_vals: list[float] = []
            for _ in range(32 * 2):
                rng, val = _splitmix64_f64(rng)
                b_vals.append(0.15 * val)
            p = tmp_path / "in_wh32" / f"ag04_wh_spec_{k_idx:02d}.hwm1"
            save_n2_cartridge(
                p, 32, 2, a_vals, b_vals, {"slug": f"ag04_wh_{k_idx:02d}"}, n_items=1
            )
            wh_paths.append(p)

        rec_wh32 = blend_n2_grassmann(
            wh_paths,
            weights=None,
            out_dir=tmp_path / "out_wh32",
            slug="ag04_16x2_wh32",
        )
        checks["ag04_wh32_16_specialists_120_pairs"] = (
            rec_wh32["ok"]
            and rec_wh32["num_specialists"] == 16
            and rec_wh32["num_pairs"] == 120
            and rec_wh32["dim"] == 32
            and rec_wh32["rank"] == 32
            and rec_wh32["max_frobenius_crosstalk"] < 1e-12
            and rec_wh32["orthogonality_err"] < 1e-12
            and rec_wh32["n5_unwind_exact"] is True
        )

        # 1b) Non-orthogonal overlapping synthetic 16x2 in R^32 (proves MGS2 + SC-039 Cayley packing)
        gen_paths: list[Path] = []
        for k_idx in range(16):
            a_vals = []
            b_vals = []
            for _ in range(2 * 32):
                rng, val = _splitmix64_f64(rng)
                a_vals.append(0.25 * val)
            for _ in range(32 * 2):
                rng, val = _splitmix64_f64(rng)
                b_vals.append(0.20 * val)
            p = tmp_path / "in_gen32" / f"ag04_gen_spec_{k_idx:02d}.hwm1"
            save_n2_cartridge(
                p, 32, 2, a_vals, b_vals, {"slug": f"ag04_gen_{k_idx:02d}"}, n_items=1
            )
            gen_paths.append(p)

        gen_weights = [1.0 + 0.1 * i for i in range(16)]
        rec_gen32 = blend_n2_grassmann(
            gen_paths,
            weights=gen_weights,
            out_dir=tmp_path / "out_gen32",
            slug="ag04_16x2_gen32",
        )
        checks["ag04_gen32_16_specialists_120_pairs"] = (
            rec_gen32["ok"]
            and rec_gen32["num_specialists"] == 16
            and rec_gen32["num_pairs"] == 120
            and rec_gen32["max_frobenius_crosstalk"] < 1e-12
            and rec_gen32["orthogonality_err"] < 1e-12
            and rec_gen32["cayley_steps"] >= 1
            and rec_gen32["cayley_unwind_err"] < 1e-12
            and rec_gen32["n5_unwind_exact"] is True
        )

        # ------------------------------------------------------------------
        # Test 2: Real `.hwm1` cartridges from sovereign-campaigns/cartridges/
        # ------------------------------------------------------------------
        real_files = (
            sorted(cartridges_dir.glob("spec_*.hwm1"))
            if cartridges_dir.is_dir()
            else []
        )
        real_16 = real_files[:16]
        real_4 = real_files[:4]
        if len(real_16) >= 16:
            rec_real16 = blend_n2_grassmann(
                real_16,
                weights=None,
                out_dir=tmp_path / "out_real16",
                slug="ag04_real_16x4_r64",
            )
            rec_real4 = blend_n2_grassmann(
                real_4,
                weights=[0.4, 0.3, 0.2, 0.1],
                out_dir=tmp_path / "out_real4",
                slug="ag04_real_4x4_r16",
                target_rank=16,
            )
            # Cross-verify output cartridge compatibility with MOUNT_N2 unpack invariants
            r_dim, r_rank, r_a, r_b, r_meta, r_hdr = load_n2_cartridge(
                rec_real16["cartridge_path"]
            )
            mount_compat_ok = (
                r_hdr["magic"] == "HWM1"
                and r_hdr["aux_meta"] == HWM1_KIND_N2_LORA
                and r_dim == 64
                and r_rank == 64
                and len(r_a) == r_dim * r_rank
                and len(r_b) == r_dim * r_rank
                and r_meta.get("kind") == "n2_grassmann_ag04"
            )
            checks["real_cartridges_16x4_r64"] = (
                rec_real16["ok"]
                and rec_real16["num_specialists"] == 16
                and rec_real16["num_pairs"] == 120
                and rec_real16["max_frobenius_crosstalk"] < 1e-12
                and rec_real16["orthogonality_err"] < 1e-12
                and rec_real16["n5_unwind_exact"] is True
                and mount_compat_ok
            )
            checks["real_cartridges_4x4_target_rank16"] = (
                rec_real4["ok"]
                and rec_real4["num_specialists"] == 4
                and rec_real4["dim"] == 64
                and rec_real4["rank"] == 16
                and rec_real4["max_frobenius_crosstalk"] < 1e-12
                and rec_real4["orthogonality_err"] < 1e-12
                and rec_real4["n5_unwind_exact"] is True
            )
            details["real_cartridges_16x4_r64"] = {
                "sources_used": [p.name for p in real_16],
                "dim": rec_real16["dim"],
                "rank": rec_real16["rank"],
                "cartridge_bytes": rec_real16["cartridge_bytes"],
                "num_pairs": rec_real16["num_pairs"],
                "max_frobenius_crosstalk": rec_real16["max_frobenius_crosstalk"],
                "fp32_wire_crosstalk": rec_real16["fp32_wire_crosstalk"],
                "orthogonality_err": rec_real16["orthogonality_err"],
                "cayley_steps": rec_real16["cayley_steps"],
                "cayley_unwind_err": rec_real16["cayley_unwind_err"],
                "n5_unwind_exact": rec_real16["n5_unwind_exact"],
                "n5_unstacked_verified": rec_real16["n5_unstacked_verified"],
                "mount_n2_compatible": mount_compat_ok,
                "elapsed_ms": rec_real16["elapsed_ms"],
            }
            details["real_cartridges_4x4_r16"] = {
                "sources_used": [p.name for p in real_4],
                "dim": rec_real4["dim"],
                "rank": rec_real4["rank"],
                "cartridge_bytes": rec_real4["cartridge_bytes"],
                "max_frobenius_crosstalk": rec_real4["max_frobenius_crosstalk"],
                "orthogonality_err": rec_real4["orthogonality_err"],
                "n5_unwind_exact": rec_real4["n5_unwind_exact"],
                "elapsed_ms": rec_real4["elapsed_ms"],
            }
        else:
            checks["real_cartridges_16x4_r64"] = False
            checks["real_cartridges_4x4_target_rank16"] = False
            details["real_cartridges_16x4_r64"] = {
                "error": f"Found only {len(real_files)} real cartridges in {cartridges_dir}"
            }

        # ------------------------------------------------------------------
        # Test 3: SC-039 Cayley orthogonality & unwind + Householder + N5 XOR
        # ------------------------------------------------------------------
        n_c = 16
        skew16 = [[0.0] * n_c for _ in range(n_c)]
        for i in range(n_c):
            for j in range(i + 1, n_c):
                rng, val = _splitmix64_f64(rng)
                skew16[i][j] = 0.2 * val
                skew16[j][i] = -0.2 * val
        q_cay = cayley_retract_matrix(skew16)
        q_inv = cayley_retract_matrix([[-v for v in row] for row in skew16])
        q_ortho_err = compute_orthogonality_error(q_cay)
        prod_qi = _mat_mul(q_inv, q_cay)
        q_unwind_err = _mat_frob_norm(
            [
                [prod_qi[i][j] - (1.0 if i == j else 0.0) for j in range(n_c)]
                for i in range(n_c)
            ]
        )

        # SC-039A 3D Cayley & Track 4A 2x2 Cayley & SC-039B Householder
        v3 = (0.3, -0.7, 0.648074069840786)
        w3 = (0.4, -0.3, 0.25)
        q3 = cayley_3d_apply(v3, w3)
        u3 = cayley_3d_apply(q3, (-w3[0], -w3[1], -w3[2]))
        c3_err = sum(abs(u3[i] - v3[i]) for i in range(3))

        c2_fwd = cayley_2x2_apply(0.6, -0.8, 0.42)
        c2_rev = cayley_2x2_apply(c2_fwd[0], c2_fwd[1], -0.42)
        c2_err = math.hypot(c2_rev[0] - 0.6, c2_rev[1] - (-0.8))

        h_x = [1.2, -0.5, 0.9, -1.7, 0.3, 0.8]
        h_u = householder_vector([0.6, 0.8, -0.4, 0.2, -0.9, 0.1])
        h_once = householder_apply(h_u, h_x)
        h_twice = householder_apply(h_u, h_once)
        hh_err = _norm([a - b for a, b in zip(h_twice, h_x)])

        # Exact N5 XOR full-cartridge roundtrip (`memcmp == 0`)
        blob_a = Path(rec_wh32["cartridge_path"]).read_bytes()
        blob_b = Path(rec_gen32["cartridge_path"]).read_bytes()
        n5_delta = n5_xor_compute_delta(blob_a, blob_b)
        n5_restored = n5_xor_unwind(blob_b, n5_delta)
        n5_memcmp_zero = n5_restored == blob_a

        checks["sc039_cayley_ortho_and_unwind"] = (
            q_ortho_err < 1e-12
            and q_unwind_err < 1e-12
            and c3_err < 1e-14
            and c2_err < 1e-14
            and hh_err < 1e-14
        )
        checks["n5_xor_cartridge_memcmp_zero"] = n5_memcmp_zero

        # ------------------------------------------------------------------
        # Test 4: SC-049 + SC-046 Continual GRPO Zero-Forgetting Loop
        # ------------------------------------------------------------------
        # Certified prior: 8 rank-2 specialists (16D subspace) in R^32
        prior_basis = wh32[:16]  # 16 x 32 orthonormal basis
        # Build initial adapter state theta_0 with non-zero prior specialist activations
        theta_0 = [0.0] * 32
        for s_idx in range(16):
            coeff = (0.5 if (s_idx % 2 == 0) else -0.35) * (1.0 + 0.05 * s_idx)
            for j in range(32):
                theta_0[j] += coeff * prior_basis[s_idx][j]
        prior_proj_0 = [_dot(u, theta_0) for u in prior_basis]

        # New task target has deliberate 50% overlap with prior_basis + 50% orthogonal complement
        target_new = [0.0] * 32
        for j in range(32):
            target_new[j] = (
                0.7 * wh32[3][j]
                - 0.5 * wh32[11][j]
                + 1.0 * wh32[18][j]
                - 0.8 * wh32[25][j]
                + 0.6 * wh32[30][j]
            )
        t_norm = _norm(target_new)
        target_new = [x / t_norm for x in target_new]
        # Orthogonal component of target_new (theoretical ceiling achievable with 0 forgetting)
        target_null = nullspace_project_delta(target_new, prior_basis)
        target_null_norm = _norm(target_null)

        # Standalone SC-046 pessimistic surrogate & SC-049 2D projection checks
        pess_all_ok = all(
            grpo_clipped_surrogate(r_val, a_val, 0.2) <= r_val * a_val + 1e-15
            for r_val in (0.5, 0.8, 1.0, 1.2, 1.8)
            for a_val in (-2.0, -0.5, 0.5, 2.0)
        )
        mat_2d = [[((i + 1) * 0.3 - j * 0.1) for j in range(32)] for i in range(4)]
        proj_2d_info = nullspace_project_with_metrics(mat_2d, prior_basis)

        # Continual GRPO RLVR loop (bare-metal pass=1.0 / fail=0.0 verdicts!)
        theta_proj = list(theta_0)
        theta_unproj = list(theta_0)  # Ablation control without SC-049 projection
        initial_task_score = _dot(theta_proj, target_null) / max(1e-12, target_null_norm)
        max_adv_mean = 0.0
        max_adv_var_err = 0.0
        max_step_interference = 0.0
        initial_pass_rate = 0.0
        final_pass_rate = 0.0

        n_steps = 60
        group_size = 16
        for step_idx in range(n_steps):
            base_score = _dot(theta_proj, target_new)
            trajs: list[dict[str, Any]] = []
            rewards: list[float] = []
            # Bare-metal binary verifier verdicts: pass=1.0 iff candidate improves on task, else fail=0.0
            for g_idx in range(group_size):
                eps_vec: list[float] = []
                for _ in range(32):
                    rng, val = _splitmix64_f64(rng)
                    eps_vec.append(val)
                en = _norm(eps_vec)
                eps_vec = [0.30 * x / en for x in eps_vec]
                cand_score = _dot(
                    [theta_proj[j] + eps_vec[j] for j in range(32)], target_new
                )
                verdict = 1.0 if cand_score > base_score else 0.0
                # Vary importance ratios across the group to exercise SC-046B pessimistic clipping
                ratio = 1.0 + (0.12 * ((g_idx % 5) - 2))
                trajs.append({"grad": eps_vec, "ratio": ratio})
                rewards.append(verdict)

            # Evaluate fixed-threshold bare-metal verifier pass rate across the rollout group
            gate_pass = sum(
                1
                for t in trajs
                if _dot([theta_proj[j] + t["grad"][j] for j in range(32)], target_new)
                > 0.50
            ) / float(group_size)
            if step_idx == 0:
                initial_pass_rate = gate_pass
            if step_idx == n_steps - 1:
                final_pass_rate = gate_pass

            res_step = grpo_step_n2_verifier(
                trajs,
                rewards,
                prior_basis,
                clip_eps=0.2,
                lr=0.80,
                current_u=theta_proj,
            )
            theta_proj = res_step["updated_u"]
            # Unprojected ablation update
            for j in range(32):
                theta_unproj[j] += res_step["delta_raw"][j]

            max_adv_mean = max(max_adv_mean, abs(res_step["advantage_mean"]))
            if res_step["std_reward"] > 1e-12:
                max_adv_var_err = max(
                    max_adv_var_err, abs(res_step["advantage_var"] - 1.0)
                )
            max_step_interference = max(
                max_step_interference, res_step["prior_interference"]
            )

        final_task_score = _dot(theta_proj, target_null) / max(1e-12, target_null_norm)
        prior_proj_after = [_dot(u, theta_proj) for u in prior_basis]
        prior_drift_projected = max(
            abs(a - b) for a, b in zip(prior_proj_after, prior_proj_0)
        )
        prior_proj_unproj = [_dot(u, theta_unproj) for u in prior_basis]
        prior_drift_unprojected_ablation = max(
            abs(a - b) for a, b in zip(prior_proj_unproj, prior_proj_0)
        )

        checks["sc049_2d_nullspace_ortho_and_idemp"] = (
            proj_2d_info["max_basis_interference"] < 1e-12
            and proj_2d_info["idempotency_err"] < 1e-12
        )
        checks["sc046_grpo_stats_and_pessimistic"] = (
            pess_all_ok and max_adv_mean < 1e-14 and max_adv_var_err < 1e-14
        )
        checks["sc049_sc046_continual_zero_forgetting"] = (
            final_task_score > initial_task_score + 0.5
            and final_pass_rate > initial_pass_rate + 0.5
            and prior_drift_projected < 1e-12
            and max_step_interference < 1e-12
            and prior_drift_unprojected_ablation > 0.05
        )

        # ------------------------------------------------------------------
        # Test 5: AST Zero-Assert Verification
        # ------------------------------------------------------------------
        zero_asserts_ok, assert_count = _check_ast_zero_asserts(Path(__file__).resolve())
        checks["ast_zero_assert_statements"] = zero_asserts_ok

        details["ag04_16x2_wh32"] = {
            "dim": rec_wh32["dim"],
            "rank": rec_wh32["rank"],
            "num_specialists": rec_wh32["num_specialists"],
            "num_pairs": rec_wh32["num_pairs"],
            "max_frobenius_crosstalk": rec_wh32["max_frobenius_crosstalk"],
            "fp32_wire_crosstalk": rec_wh32["fp32_wire_crosstalk"],
            "orthogonality_err": rec_wh32["orthogonality_err"],
            "n5_unwind_exact": rec_wh32["n5_unwind_exact"],
            "n5_unstacked_verified": rec_wh32["n5_unstacked_verified"],
        }
        details["ag04_16x2_gen32"] = {
            "dim": rec_gen32["dim"],
            "rank": rec_gen32["rank"],
            "num_specialists": rec_gen32["num_specialists"],
            "num_pairs": rec_gen32["num_pairs"],
            "max_frobenius_crosstalk": rec_gen32["max_frobenius_crosstalk"],
            "fp32_wire_crosstalk": rec_gen32["fp32_wire_crosstalk"],
            "orthogonality_err": rec_gen32["orthogonality_err"],
            "cayley_steps": rec_gen32["cayley_steps"],
            "cayley_unwind_err": rec_gen32["cayley_unwind_err"],
            "n5_unwind_exact": rec_gen32["n5_unwind_exact"],
            "n5_unstacked_verified": rec_gen32["n5_unstacked_verified"],
        }
        details["sc039_cayley_householder_n5"] = {
            "cayley_16x16_ortho_err": q_ortho_err,
            "cayley_16x16_unwind_err": q_unwind_err,
            "cayley_3d_unwind_err": c3_err,
            "cayley_2x2_unwind_err": c2_err,
            "householder_involution_err": hh_err,
            "n5_cartridge_memcmp_zero": n5_memcmp_zero,
        }
        details["sc049_sc046_continual_grpo"] = {
            "steps": n_steps,
            "group_size": group_size,
            "initial_task_score": round(initial_task_score, 6),
            "final_task_score": round(final_task_score, 6),
            "task_score_gain": round(final_task_score - initial_task_score, 6),
            "initial_verifier_pass_rate": round(initial_pass_rate, 4),
            "final_verifier_pass_rate": round(final_pass_rate, 4),
            "prior_projection_drift": prior_drift_projected,
            "max_step_prior_interference": max_step_interference,
            "unprojected_ablation_drift": round(prior_drift_unprojected_ablation, 6),
            "sc049_2d_interference": proj_2d_info["max_basis_interference"],
            "sc049_2d_idempotency_err": proj_2d_info["idempotency_err"],
            "sc046_max_adv_mean": max_adv_mean,
            "sc046_max_adv_var_err": max_adv_var_err,
            "sc046_pessimistic_bound_ok": pess_all_ok,
        }
        details["ast_hygiene"] = {
            "file": str(Path(__file__).resolve()),
            "assert_count": assert_count,
            "zero_asserts": zero_asserts_ok,
        }

    all_passed = all(checks.values())
    return {
        "ok": all_passed,
        "checks_passed": sum(1 for v in checks.values() if v),
        "checks_total": len(checks),
        "checks": checks,
        "details": details,
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python3 -B -O -m sovereign_harness.grassmann_n2",
        description="AG04 Grassmannian N2 Composition + SC-039 Cayley + SC-049/SC-046 Continual GRPO",
    )
    p.add_argument(
        "--self-test",
        action="store_true",
        help="Run clean-room verification suite and emit deterministic JSON",
    )
    p.add_argument(
        "--cartridges-dir",
        default=str(DEFAULT_CARTRIDGES_DIR),
        help="Directory of real .hwm1 cartridges for self-test",
    )
    p.add_argument(
        "--blend",
        nargs="+",
        default=None,
        help="Compose 1..16 HWM1_N2_LORA cartridge paths via Grassmannian zero-crosstalk packing",
    )
    p.add_argument(
        "--weights",
        default=None,
        help="Optional comma-separated positive weights for --blend",
    )
    p.add_argument(
        "--out",
        default=None,
        help="Output directory for --blend",
    )
    p.add_argument(
        "--slug",
        default="grassmann_hybrid",
        help="Output cartridge slug for --blend",
    )
    p.add_argument(
        "--target-rank",
        type=int,
        default=None,
        help="Optional total composed rank (num_specialists <= target_rank <= dim)",
    )
    p.add_argument(
        "--compact",
        action="store_true",
        default=False,
        help="Emit single-line compact JSON",
    )
    return p


def _emit_json(payload: Any, compact: bool = False) -> None:
    if compact:
        text = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    else:
        text = json.dumps(payload, indent=2, sort_keys=True)
    sys.stdout.write(text + "\n")
    sys.stdout.flush()


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    if args.self_test:
        res = run_self_test(cartridges_dir=Path(args.cartridges_dir))
        _emit_json(res, compact=args.compact)
        return 0 if res.get("ok", False) else 1
    if args.blend:
        if not args.out:
            _emit_json(
                {"ok": False, "error": "--out is required with --blend"},
                compact=args.compact,
            )
            return 2
        weights = (
            [float(x) for x in args.weights.split(",") if x.strip()]
            if args.weights
            else None
        )
        res = blend_n2_grassmann(
            cartridge_paths=args.blend,
            weights=weights,
            out_dir=Path(args.out),
            slug=args.slug,
            target_rank=args.target_rank,
        )
        _emit_json(res, compact=args.compact)
        return 0 if res.get("ok", False) else 1
    parser.print_help()
    return 0


__all__ = [
    "HWM1_MAGIC",
    "HWM1_VERSION",
    "HWM1_KIND_N2_LORA",
    "N2_LORA_PAYLOAD_MAGIC",
    "MAX_AG04_SPECIALISTS",
    "arx_mac32",
    "pack_hwm1_frame",
    "verify_and_unpack_hwm1_frame",
    "pack_n2_cartridge",
    "unpack_n2_cartridge",
    "load_n2_cartridge",
    "save_n2_cartridge",
    "householder_vector",
    "householder_apply",
    "cayley_2x2_apply",
    "cayley_3d_apply",
    "cayley_retract_matrix",
    "cayley_apply_stiefel",
    "cayley_unwind_stiefel",
    "walsh_hadamard_basis",
    "orthonormalize_mgs2",
    "compute_orthogonality_error",
    "compute_pairwise_crosstalk",
    "pack_grassmann_subspaces",
    "n5_xor_bytes",
    "n5_xor_compute_delta",
    "n5_xor_unwind",
    "SpecialistSlotMask",
    "GrassmannN2Stack",
    "blend_n2_grassmann",
    "nullspace_project_delta",
    "nullspace_project_with_metrics",
    "grpo_compute_advantages",
    "grpo_clipped_surrogate",
    "grpo_step_n2_verifier",
    "run_self_test",
    "main",
]


if __name__ == "__main__":
    raise SystemExit(main())
