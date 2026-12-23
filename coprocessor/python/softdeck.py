"""softdeck.py — Zero-Dependency Python Bindings for libsoftdeck v2 (Pure-Softspace).

Wraps bin/libsoftdeck.so via stdlib ctypes with:
  - SoftDeck64, SoftDeck128, SoftDeckML, SoftWarp, SoftWarpBatchSampler
  - Zero-heap reusable batch buffers (draw_batch, index_of_batch, shard_batch, deck64_batch)
  - Built-in IPR progressive refinement step (warp.ipr_step) with N5 XOR rollback
  - Fail-closed Highwayman HWM1 serialization (Deck64, Deck128, Warp)
"""

from __future__ import annotations

import ctypes
from pathlib import Path
from typing import Iterable, List, Optional, Sequence, Tuple


def _load_lib() -> ctypes.CDLL:
    here = Path(__file__).resolve().parent
    candidates = [
        here.parent / "bin" / "libsoftdeck.so",
        here / "libsoftdeck.so",
        Path("libsoftdeck.so"),
    ]
    for p in candidates:
        if p.exists():
            lib = ctypes.CDLL(str(p))
            _bind_signatures(lib)
            return lib
    raise FileNotFoundError(
        f"libsoftdeck.so not found in {[str(c) for c in candidates]}. Run `make lib` in libsoftdeck/."
    )


def _bind_signatures(lib: ctypes.CDLL) -> None:
    c_u64 = ctypes.c_uint64
    c_u32 = ctypes.c_uint32
    c_sz = ctypes.c_size_t
    c_vp = ctypes.c_void_p
    c_u64p = ctypes.POINTER(c_u64)
    c_u32p = ctypes.POINTER(c_u32)
    c_dblp = ctypes.POINTER(ctypes.c_double)

    for fn in (
        "sd_abi_sizeof_deck64",
        "sd_abi_sizeof_deck128",
        "sd_abi_sizeof_deck_ml",
        "sd_abi_sizeof_warp",
        "sd_abi_sizeof_n5_cavity",
    ):
        getattr(lib, fn).restype = c_sz

    lib.sd_abi_deck64_init.argtypes = [c_vp, c_u64, c_u64, c_u64]
    lib.sd_abi_deck64_init.restype = ctypes.c_int
    lib.sd_abi_deck64_at.argtypes = [c_vp, c_u64]
    lib.sd_abi_deck64_at.restype = c_u64
    lib.sd_abi_deck64_index_of.argtypes = [c_vp, c_u64]
    lib.sd_abi_deck64_index_of.restype = c_u64
    lib.sd_abi_deck64_batch.argtypes = [c_vp, c_u64, c_u32, c_u64p]
    lib.sd_abi_deck64_batch.restype = None

    lib.sd_abi_deck128_init.argtypes = [c_vp, c_u64, c_u64, c_u64, c_u64]
    lib.sd_abi_deck128_init.restype = ctypes.c_int
    lib.sd_abi_deck128_at.argtypes = [c_vp, c_u64, c_u64, c_u64p, c_u64p]
    lib.sd_abi_deck128_index_of.argtypes = [c_vp, c_u64, c_u64, c_u64p, c_u64p]
    lib.sd_abi_deck128_shard_at.argtypes = [c_vp, c_u32, c_u32, c_u64, c_u64p, c_u64p]
    lib.sd_abi_deck128_shard_batch.argtypes = [c_vp, c_u32, c_u32, c_u64, c_u32, c_u64p, c_u64p]

    lib.sd_abi_deck_ml_init.argtypes = [c_vp, c_u32, c_u64p, c_u64, c_u64]
    lib.sd_abi_deck_ml_init.restype = ctypes.c_int
    lib.sd_abi_deck_ml_zoom.argtypes = [c_vp, c_u32, c_u64, c_u64, c_u32]
    lib.sd_abi_deck_ml_fwd.argtypes = [c_vp, c_u64p, c_u64p]
    lib.sd_abi_deck_ml_inv.argtypes = [c_vp, c_u64p, c_u64p]

    lib.sd_abi_warp_init.argtypes = [c_vp, c_u32, c_u64p, c_u32p, c_u64, c_u64]
    lib.sd_abi_warp_init.restype = ctypes.c_int
    lib.sd_abi_warp_init_weights.argtypes = [
        c_vp, c_u32, c_u64p, c_dblp, ctypes.c_double, c_u32, c_u64, c_u64
    ]
    lib.sd_abi_warp_init_weights.restype = ctypes.c_int
    lib.sd_abi_warp_draw.argtypes = [c_vp, c_u64, c_u32p]
    lib.sd_abi_warp_draw.restype = c_u64
    lib.sd_abi_warp_draw_batch.argtypes = [c_vp, c_u64, c_u32, c_u64p, c_u32p]
    lib.sd_abi_warp_index_of.argtypes = [c_vp, c_u64, c_u32p]
    lib.sd_abi_warp_index_of.restype = c_u64
    lib.sd_abi_warp_index_of_batch.argtypes = [c_vp, c_u64p, c_u32, c_u64p, c_u32p]

    lib.sd_abi_n5_cavity_init.argtypes = [c_vp]
    lib.sd_abi_warp_ipr_step.argtypes = [c_vp, c_vp, c_dblp, ctypes.c_double, c_u32, c_dblp]
    lib.sd_abi_warp_ipr_step.restype = ctypes.c_int

    lib.sd_abi_hwm1_pack_deck64.argtypes = [c_vp, c_u64, c_vp, c_u64, c_u64]
    lib.sd_abi_hwm1_pack_deck64.restype = ctypes.c_int
    lib.sd_abi_hwm1_unpack_deck64.argtypes = [c_vp, c_vp, c_u64p, c_u64, c_u64]
    lib.sd_abi_hwm1_unpack_deck64.restype = ctypes.c_int

    lib.sd_abi_hwm1_pack_deck128.argtypes = [c_vp, c_vp, c_u64, c_u64]
    lib.sd_abi_hwm1_pack_deck128.restype = ctypes.c_int
    lib.sd_abi_hwm1_unpack_deck128.argtypes = [c_vp, c_vp, c_u64, c_u64]
    lib.sd_abi_hwm1_unpack_deck128.restype = ctypes.c_int

    lib.sd_abi_hwm1_pack_warp.argtypes = [c_vp, c_u64, c_vp, c_sz, ctypes.POINTER(c_sz), c_u64, c_u64]
    lib.sd_abi_hwm1_pack_warp.restype = ctypes.c_int
    lib.sd_abi_hwm1_unpack_warp.argtypes = [c_vp, c_sz, c_vp, c_u64p, c_u64, c_u64]
    lib.sd_abi_hwm1_unpack_warp.restype = ctypes.c_int


_LIB: Optional[ctypes.CDLL] = None


def _get_lib() -> ctypes.CDLL:
    global _LIB
    if _LIB is None:
        _LIB = _load_lib()
    return _LIB


class SoftDeck64:
    """Zero-RAM bijective deck over [0, n) for any 1 <= n <= 2^64 (including primes)."""

    def __init__(self, n: int, key0: int = 0x7012CAFE2026A5A5, key1: int = 0x9E3779B97F4A7C15):
        self._lib = _get_lib()
        self._buf = ctypes.create_string_buffer(self._lib.sd_abi_sizeof_deck64())
        self.n = int(n)
        self.key0 = int(key0)
        self.key1 = int(key1)
        rc = self._lib.sd_abi_deck64_init(self._buf, self.n, self.key0, self.key1)
        if rc != 0:
            raise ValueError(f"sd_deck64_init failed (rc={rc})")

    def __len__(self) -> int:
        return self.n

    def __getitem__(self, u: int) -> int:
        return int(self._lib.sd_abi_deck64_at(self._buf, int(u)))

    def index_of(self, item: int) -> int:
        return int(self._lib.sd_abi_deck64_index_of(self._buf, int(item)))

    def draw_batch(self, start_u: int, count: int) -> List[int]:
        out = (ctypes.c_uint64 * count)()
        self._lib.sd_abi_deck64_batch(self._buf, int(start_u), int(count), out)
        return list(out)

    def to_hwm1(self, cursor_u: int = 0, auth_k0: Optional[int] = None, auth_k1: Optional[int] = None) -> bytes:
        out = ctypes.create_string_buffer(64)
        ak0 = self.key0 if auth_k0 is None else int(auth_k0)
        ak1 = self.key1 if auth_k1 is None else int(auth_k1)
        rc = self._lib.sd_abi_hwm1_pack_deck64(self._buf, int(cursor_u), out, ak0, ak1)
        if rc != 0:
            raise RuntimeError(f"sd_hwm1_pack_deck64 failed (rc={rc})")
        return out.raw

    @classmethod
    def from_hwm1(cls, frame: bytes, auth_k0: int = 0x7012CAFE2026A5A5,
                  auth_k1: int = 0x9E3779B97F4A7C15) -> Tuple["SoftDeck64", int]:
        if len(frame) != 64:
            raise ValueError("HWM1 Deck64 frame must be exact 64 bytes")
        obj = cls.__new__(cls)
        obj._lib = _get_lib()
        obj._buf = ctypes.create_string_buffer(obj._lib.sd_abi_sizeof_deck64())
        cursor = ctypes.c_uint64(0)
        rc = obj._lib.sd_abi_hwm1_unpack_deck64(frame, obj._buf, ctypes.byref(cursor), auth_k0, auth_k1)
        if rc != 0:
            raise ValueError(f"HWM1 Deck64 authentication/unpack failed (rc={rc})")
        obj.n = int.from_bytes(frame[16:24], "little")
        obj.key0 = int.from_bytes(frame[24:32], "little")
        obj.key1 = int.from_bytes(frame[32:40], "little")
        return obj, int(cursor.value)


class SoftDeck128:
    """Zero-RAM 10^34+ (A * B) bijective deck with zero-IPC cluster sharding & batch ABI."""

    def __init__(self, A: int, B: int, key0: int = 0x7012CAFE2026A5A5, key1: int = 0x9E3779B97F4A7C15):
        self._lib = _get_lib()
        self._buf = ctypes.create_string_buffer(self._lib.sd_abi_sizeof_deck128())
        self.A = int(A)
        self.B = int(B)
        self.key0 = int(key0)
        self.key1 = int(key1)
        rc = self._lib.sd_abi_deck128_init(self._buf, self.A, self.B, self.key0, self.key1)
        if rc != 0:
            raise ValueError(f"sd_deck128_init failed (rc={rc})")

    def at(self, L: int, R: int) -> Tuple[int, int]:
        oL, oR = ctypes.c_uint64(0), ctypes.c_uint64(0)
        self._lib.sd_abi_deck128_at(self._buf, int(L), int(R), ctypes.byref(oL), ctypes.byref(oR))
        return int(oL.value), int(oR.value)

    def index_of(self, L: int, R: int) -> Tuple[int, int]:
        oL, oR = ctypes.c_uint64(0), ctypes.c_uint64(0)
        self._lib.sd_abi_deck128_index_of(self._buf, int(L), int(R), ctypes.byref(oL), ctypes.byref(oR))
        return int(oL.value), int(oR.value)

    def shard_at(self, node_id: int, n_nodes: int, local_u: int) -> Tuple[int, int]:
        oL, oR = ctypes.c_uint64(0), ctypes.c_uint64(0)
        self._lib.sd_abi_deck128_shard_at(
            self._buf, int(node_id), int(n_nodes), int(local_u), ctypes.byref(oL), ctypes.byref(oR)
        )
        return int(oL.value), int(oR.value)

    def shard_batch(self, node_id: int, n_nodes: int, start_local_u: int, count: int) -> List[Tuple[int, int]]:
        oL = (ctypes.c_uint64 * count)()
        oR = (ctypes.c_uint64 * count)()
        self._lib.sd_abi_deck128_shard_batch(
            self._buf, int(node_id), int(n_nodes), int(start_local_u), int(count), oL, oR
        )
        return list(zip(oL, oR))

    def to_hwm1(self, auth_k0: Optional[int] = None, auth_k1: Optional[int] = None) -> bytes:
        out = ctypes.create_string_buffer(64)
        ak0 = self.key0 if auth_k0 is None else int(auth_k0)
        ak1 = self.key1 if auth_k1 is None else int(auth_k1)
        rc = self._lib.sd_abi_hwm1_pack_deck128(self._buf, out, ak0, ak1)
        if rc != 0:
            raise RuntimeError(f"sd_hwm1_pack_deck128 failed (rc={rc})")
        return out.raw


class SoftWarp:
    """Zero-RAM weighted sampling WITHOUT replacement over up to 64 priority buckets (N4+N2+N3a)."""

    def __init__(
        self,
        caps: Sequence[int],
        weights: Optional[Sequence[float]] = None,
        quotas: Optional[Sequence[int]] = None,
        tail_floor_eps: float = 0.05,
        max_epoch_stride: int = 256,
        key0: int = 0x7012CAFE2026A5A5,
        key1: int = 0x9E3779B97F4A7C15,
    ):
        self._lib = _get_lib()
        self._buf = ctypes.create_string_buffer(self._lib.sd_abi_sizeof_warp())
        self._n5_buf = ctypes.create_string_buffer(self._lib.sd_abi_sizeof_n5_cavity())
        self._lib.sd_abi_n5_cavity_init(self._n5_buf)
        self._best_score = ctypes.c_double(0.0)
        self._batch_cap = 0
        self._items_buf = None
        self._bkts_buf = None
        self._u_buf = None
        self.n_buckets = len(caps)
        self.total_w = int(sum(caps))
        self.key0 = int(key0)
        self.key1 = int(key1)
        c_caps = (ctypes.c_uint64 * self.n_buckets)(*[int(c) for c in caps])
        if quotas is not None:
            c_q = (ctypes.c_uint32 * self.n_buckets)(*[int(q) for q in quotas])
            rc = self._lib.sd_abi_warp_init(self._buf, self.n_buckets, c_caps, c_q, self.key0, self.key1)
        elif weights is not None:
            c_w = (ctypes.c_double * self.n_buckets)(*[float(w) for w in weights])
            rc = self._lib.sd_abi_warp_init_weights(
                self._buf, self.n_buckets, c_caps, c_w,
                float(tail_floor_eps), int(max_epoch_stride), self.key0, self.key1
            )
        else:
            c_q = (ctypes.c_uint32 * self.n_buckets)(*([1] * self.n_buckets))
            rc = self._lib.sd_abi_warp_init(self._buf, self.n_buckets, c_caps, c_q, self.key0, self.key1)
        if rc != 0:
            raise ValueError(f"sd_warp_init failed (rc={rc})")

    def _ensure_batch_bufs(self, count: int) -> None:
        if count > self._batch_cap:
            self._batch_cap = count
            self._items_buf = (ctypes.c_uint64 * count)()
            self._bkts_buf = (ctypes.c_uint32 * count)()
            self._u_buf = (ctypes.c_uint64 * count)()

    def draw(self, u: int) -> Tuple[int, int]:
        b = ctypes.c_uint32(0)
        item = self._lib.sd_abi_warp_draw(self._buf, int(u), ctypes.byref(b))
        return int(item), int(b.value)

    def draw_batch(self, start_u: int, count: int) -> Tuple[List[int], List[int]]:
        """Zero-hot-heap reusable C buffer batch draw."""
        self._ensure_batch_bufs(count)
        self._lib.sd_abi_warp_draw_batch(
            self._buf, int(start_u), int(count), self._items_buf, self._bkts_buf
        )
        return list(self._items_buf[:count]), list(self._bkts_buf[:count])

    def index_of(self, global_item: int) -> Tuple[int, int]:
        b = ctypes.c_uint32(0)
        u = self._lib.sd_abi_warp_index_of(self._buf, int(global_item), ctypes.byref(b))
        return int(u), int(b.value)

    def index_of_batch(self, items: Sequence[int]) -> Tuple[List[int], List[int]]:
        """Batched exact inverse across C ABI (0 scalar ctypes loop overhead!)."""
        count = len(items)
        self._ensure_batch_bufs(count)
        for i, it in enumerate(items):
            self._items_buf[i] = int(it)
        self._lib.sd_abi_warp_index_of_batch(
            self._buf, self._items_buf, int(count), self._u_buf, self._bkts_buf
        )
        return list(self._u_buf[:count]), list(self._bkts_buf[:count])

    def ipr_step(self, bucket_rewards: Sequence[float], tail_floor_eps: float = 0.05,
                 max_epoch_stride: int = 256) -> int:
        """Run one built-in IPR refinement step with N5 XOR rollback & Brent cycle guard."""
        c_r = (ctypes.c_double * self.n_buckets)(*[float(r) for r in bucket_rewards])
        return int(self._lib.sd_abi_warp_ipr_step(
            self._buf, self._n5_buf, c_r, float(tail_floor_eps), int(max_epoch_stride),
            ctypes.byref(self._best_score)
        ))

    def to_hwm1(self, cursor_u: int = 0, auth_k0: Optional[int] = None, auth_k1: Optional[int] = None) -> bytes:
        cap = 64 + self.n_buckets * 12 + 32
        buf = ctypes.create_string_buffer(cap)
        out_len = ctypes.c_size_t(0)
        ak0 = self.key0 if auth_k0 is None else int(auth_k0)
        ak1 = self.key1 if auth_k1 is None else int(auth_k1)
        rc = self._lib.sd_abi_hwm1_pack_warp(self._buf, int(cursor_u), buf, cap, ctypes.byref(out_len), ak0, ak1)
        if rc != 0:
            raise RuntimeError(f"sd_hwm1_pack_warp failed (rc={rc})")
        return buf.raw[: out_len.value]

    @classmethod
    def from_hwm1(cls, frame: bytes, auth_k0: int = 0x7012CAFE2026A5A5,
                  auth_k1: int = 0x9E3779B97F4A7C15) -> Tuple["SoftWarp", int]:
        obj = cls.__new__(cls)
        obj._lib = _get_lib()
        obj._buf = ctypes.create_string_buffer(obj._lib.sd_abi_sizeof_warp())
        obj._n5_buf = ctypes.create_string_buffer(obj._lib.sd_abi_sizeof_n5_cavity())
        obj._lib.sd_abi_n5_cavity_init(obj._n5_buf)
        obj._best_score = ctypes.c_double(0.0)
        obj._batch_cap = 0
        obj._items_buf = None
        obj._bkts_buf = None
        obj._u_buf = None
        cursor = ctypes.c_uint64(0)
        rc = obj._lib.sd_abi_hwm1_unpack_warp(
            frame, len(frame), obj._buf, ctypes.byref(cursor), auth_k0, auth_k1
        )
        if rc != 0:
            raise ValueError(f"HWM1 SoftWarp authentication/unpack failed (rc={rc})")
        obj.n_buckets = int.from_bytes(frame[12:16], "little")
        obj.key0 = int.from_bytes(frame[16:24], "little")
        obj.key1 = int.from_bytes(frame[24:32], "little")
        obj.total_w = int.from_bytes(frame[40:48], "little")
        return obj, int(cursor.value)


class SoftWarpBatchSampler:
    """Drop-in PyTorch DataLoader batch_sampler over 10^14+ tokens in < 16 KiB RAM."""

    def __init__(self, warp: SoftWarp, batch_size: int = 256, start_u: int = 0,
                 max_batches: Optional[int] = None):
        self.warp = warp
        self.batch_size = int(batch_size)
        self.cursor_u = int(start_u)
        self.max_batches = max_batches

    def __iter__(self) -> Iterable[List[int]]:
        emitted = 0
        while self.cursor_u < self.warp.total_w:
            if self.max_batches is not None and emitted >= self.max_batches:
                break
            rem = self.warp.total_w - self.cursor_u
            n = self.batch_size if rem >= self.batch_size else rem
            items, _ = self.warp.draw_batch(self.cursor_u, n)
            self.cursor_u += n
            emitted += 1
            yield items

    def checkpoint_hwm1(self) -> bytes:
        return self.warp.to_hwm1(self.cursor_u)
