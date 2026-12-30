# Modified for RSI-3D Bench v1. Research adaptation or added implementation. See the FreeTimeGS++ notice in notices/freetimegs-training/.
"""Asynchronous parallel training-RGB prefetcher.

Per-slot condition variables coordinate a pinned-memory ring buffer with worker
threads reading via positional preadv (tensor-copy fallback). No shared lock
contention across slots and no busy CUDA event polling.
"""
from __future__ import annotations

import os
import threading
import time

import torch


class PrefetchRGB:
    def __init__(
        self,
        frame_rgb: torch.Tensor,
        samples: list[tuple[int, int]],
        device: torch.device | str = "cuda",
        ring_size: int = 256,
        num_workers: int = 20,
        logger=None,
    ):
        self.frame_rgb = frame_rgb
        self.samples = samples
        self.device = torch.device(device)
        self.total = len(samples)
        self.shape = tuple(frame_rgb[0, 0:1].shape)
        self.dtype = frame_rgb.dtype
        self.item_bytes = int(frame_rgb.element_size()) * int(
            torch.Size(self.shape).numel()
        )
        self.logger = logger

        ring_bytes = self.item_bytes * ring_size
        max_ring_bytes = int(2.0 * 1024**3)
        if ring_bytes > max_ring_bytes:
            ring_size = max(16, min(ring_size, max_ring_bytes // max(1, self.item_bytes)))
        self.ring_size = int(ring_size)
        self.num_workers = max(1, int(num_workers))

        self.ring = torch.empty(
            (self.ring_size, *self.shape), dtype=self.dtype, pin_memory=True
        )
        self.gpu_buf = torch.empty(self.shape, dtype=self.dtype, device=self.device)

        self.cond_lock = threading.Lock()
        self.next_s = 0
        self.error: BaseException | None = None
        self.stop = False
        self.threads: list[threading.Thread] = []

        self.slot_conds = [threading.Condition() for _ in range(self.ring_size)]
        self.ready_seq = [-1] * self.ring_size
        self.consumed_seq = [-1] * self.ring_size
        self.h2d_events = [torch.cuda.Event() for _ in range(self.ring_size)]
        self.main_wait_total_ms = 0.0

        self.fd = None
        self.views = None
        self.offsets = None
        self.preadv_plan = self._build_preadv_plan(frame_rgb)
        if self.preadv_plan is not None:
            try:
                fn, _ = self.preadv_plan
                self.offsets = self._offsets_for_samples()
                self.fd = os.open(fn, os.O_RDONLY)
                self.views = [
                    memoryview(self.ring[i].numpy()).cast("B")
                    for i in range(self.ring_size)
                ]
                for s in {0, self.total // 3, max(0, self.total - 1)}:
                    if 0 <= s < self.total:
                        os.preadv(self.fd, [self.views[0]], self.offsets[s])
                        f, c = samples[s]
                        ref = frame_rgb[f, c : c + 1].as_subclass(torch.Tensor)
                        if not torch.equal(self.ring[0], ref):
                            raise RuntimeError("preadv offset mismatch")
            except Exception:
                self._close_fd()
                self.views = None
                self.offsets = None

        self._spawn()

    @staticmethod
    def _build_preadv_plan(frame_rgb: torch.Tensor):
        try:
            if frame_rgb.dtype != torch.uint8 or frame_rgb.ndim != 5:
                return None
            fn = getattr(frame_rgb, "_filename", None)
            if not fn or not isinstance(fn, str) or not os.path.isfile(fn):
                return None
            h, w, ch = int(frame_rgb.shape[-3]), int(frame_rgb.shape[-2]), int(frame_rgb.shape[-1])
            if (
                frame_rgb.stride(2) != w * ch
                or frame_rgb.stride(3) != ch
                or frame_rgb.stride(4) != 1
            ):
                return None
            st = frame_rgb.untyped_storage()
            base_ptr = st.data_ptr()
            file_base = None
            real_fn = os.path.realpath(fn)
            with open("/proc/self/maps", "r") as f:
                for line in f:
                    if ".memmap" not in line and real_fn not in line and fn not in line:
                        continue
                    parts = line.split()
                    if len(parts) < 6:
                        continue
                    lo_s, hi_s = parts[0].split("-")
                    lo, hi = int(lo_s, 16), int(hi_s, 16)
                    if lo <= base_ptr < hi:
                        file_base = int(parts[2], 16) + (base_ptr - lo)
                        break
            if file_base is None:
                return None
            esize = frame_rgb.element_size()
            sb0 = frame_rgb.stride(0) * esize
            sb1 = frame_rgb.stride(1) * esize
            soff = frame_rgb.storage_offset() * esize
            return (fn, (sb0, sb1, file_base + soff))
        except Exception:
            return None

    def _offsets_for_samples(self):
        _, (sb0, sb1, base_off) = self.preadv_plan
        return [base_off + f * sb0 + c * sb1 for (f, c) in self.samples]

    def _spawn(self):
        for _ in range(self.num_workers):
            t = threading.Thread(target=self._worker, daemon=True)
            t.start()
            self.threads.append(t)

    def _fill_slot(self, slot: int, s: int):
        if self.fd is not None and self.views is not None and self.offsets is not None:
            view = self.views[slot]
            off = self.offsets[s]
            got = 0
            n = self.item_bytes
            while got < n:
                cnt = os.preadv(self.fd, [view[got:]], off + got)
                if cnt <= 0:
                    raise OSError("Unexpected EOF in preadv")
                got += cnt
        else:
            f, c = self.samples[s]
            src = self.frame_rgb[f, c : c + 1].as_subclass(torch.Tensor)
            self.ring[slot].copy_(src)

    def _worker(self):
        try:
            while True:
                with self.cond_lock:
                    if self.stop or self.error is not None or self.next_s >= self.total:
                        return
                    s = self.next_s
                    self.next_s += 1

                slot = s % self.ring_size
                sc = self.slot_conds[slot]
                if s >= self.ring_size:
                    with sc:
                        while self.consumed_seq[slot] < s - self.ring_size:
                            if self.stop or self.error is not None:
                                return
                            sc.wait(0.5)
                        if self.stop or self.error is not None:
                            return
                    self.h2d_events[slot].synchronize()

                self._fill_slot(slot, s)

                with sc:
                    self.ready_seq[slot] = s
                    sc.notify_all()
        except BaseException as exc:
            with self.cond_lock:
                if self.error is None:
                    self.error = exc
            for c in self.slot_conds:
                with c:
                    c.notify_all()

    def get(self, s: int) -> torch.Tensor:
        slot = s % self.ring_size
        sc = self.slot_conds[slot]
        with sc:
            while self.ready_seq[slot] != s:
                if self.error is not None:
                    raise RuntimeError("Prefetch worker failed") from self.error
                t0 = time.perf_counter()
                sc.wait(0.1)
                self.main_wait_total_ms += (time.perf_counter() - t0) * 1000.0
        self.gpu_buf.copy_(self.ring[slot], non_blocking=True)
        self.h2d_events[slot].record()
        with sc:
            self.consumed_seq[slot] = s
            sc.notify_all()
        return self.gpu_buf

    def _close_fd(self):
        if self.fd is not None:
            try:
                os.close(self.fd)
            except OSError:
                pass
            self.fd = None

    def close(self):
        with self.cond_lock:
            self.stop = True
        for c in self.slot_conds:
            with c:
                c.notify_all()
        for t in self.threads:
            t.join(timeout=2.0)
        self.threads.clear()
        if self.logger is not None:
            try:
                self.logger.info(
                    "Prefetch main_wait_total_s=%.3f", self.main_wait_total_ms / 1000.0
                )
            except Exception:
                pass
        self._close_fd()
