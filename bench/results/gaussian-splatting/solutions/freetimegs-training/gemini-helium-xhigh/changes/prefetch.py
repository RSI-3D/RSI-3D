# Modified for RSI-3D Bench v1. Research adaptation or added implementation. See the FreeTimeGS++ notice in notices/freetimegs-training/.
"""Adaptive frame prefetchers:
- AsyncFramePrefetcher: zero-copy pinned-ring + async H2D for warm-RAM or oversized datasets.
- SequentialFramePrefetcher: single-thread sequential full-frame HDD streamer into RAM
  with stratum-balanced online sampling (eliminates random HDD seek stalls on cold disks).
"""

import ctypes
import logging
import math
import os
import threading
import time

import torch


def _mem_available_bytes() -> int:
    try:
        with open("/proc/meminfo", "r") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) * 1024
    except Exception:
        pass
    return 0


def _file_cached_fraction(filename: str) -> tuple[float, str]:
    """Estimate OS page-cache residency in <1ms using Linux mincore (zero disk I/O)."""
    try:
        libc = ctypes.CDLL("libc.so.6")
        libc.mmap.restype = ctypes.c_void_p
        libc.mmap.argtypes = [
            ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int,
            ctypes.c_int, ctypes.c_int, ctypes.c_long,
        ]
        libc.munmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
        libc.mincore.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_char_p]
        sz = os.stat(filename).st_size
        if sz <= 0:
            return 1.0, "empty"
        npages = (sz + 4095) // 4096
        fd = os.open(filename, os.O_RDONLY)
        try:
            ptr = libc.mmap(None, sz, 1, 2, fd, 0)  # PROT_READ, MAP_PRIVATE
            if ptr in (None, ctypes.c_void_p(-1).value, (1 << 64) - 1):
                return -1.0, "mmap_fail"
            try:
                buf = ctypes.create_string_buffer(npages)
                rc = libc.mincore(ptr, sz, buf)
                if rc != 0:
                    return -1.0, f"mincore_rc={rc}"
                raw = buf.raw
                step = max(1, npages // 4096)
                sampled = raw[::step]
                return sum(1 for b in sampled if b & 1) / max(len(sampled), 1), "mincore"
            finally:
                libc.munmap(ptr, sz)
        finally:
            os.close(fd)
    except Exception as exc:
        return -1.0, f"err={type(exc).__name__}"


def build_sample_schedule(num_frames: int, num_cameras: int, start_iteration: int, iterations: int, batch_size: int, balanced: bool, view_rng):
    """Precompute exact (frame, batch_idxs) list matching train.py RNG order."""
    schedule = []
    if balanced:
        count = num_cameras
        stride = max(1, round(count * 0.61803398875))
        while math.gcd(stride, count) != 1:
            stride -= 1
        assert batch_size == 1
        bins = min(20, num_frames)
        for it in range(start_iteration, start_iteration + iterations):
            sweep, slot = divmod(it, count)
            cam = (stride * slot + sweep) % count
            stratum = (sweep + cam * 7) % bins
            frame = view_rng.randrange(
                stratum * num_frames // bins,
                (stratum + 1) * num_frames // bins,
            )
            schedule.append((frame, (cam,)))
    else:
        for _ in range(iterations):
            frame = view_rng.randrange(num_frames)
            batch_idxs = tuple(view_rng.choices(range(num_cameras), k=batch_size))
            schedule.append((frame, batch_idxs))
    return schedule


class AsyncFramePrefetcher:
    """Prefetches uint8 RGB frames from CPU memmap into pinned RAM and streams H2D asynchronously."""

    def __init__(self, frame_rgb, schedule, image_shape, num_workers: int = 6):
        assert len(schedule) > 0 and len(schedule[0][1]) == 1
        self.frame_rgb = frame_rgb
        self.schedule = schedule
        self.total = len(schedule)
        H, W = image_shape
        frame_bytes = H * W * 3
        q_size = min(128, max(8, (512 * 1024 * 1024) // max(frame_bytes, 1)))
        self.q_size = min(q_size, max(4, self.total))

        self.host_bufs = [
            torch.empty((H, W, 3), dtype=torch.uint8, pin_memory=True)
            for _ in range(self.q_size)
        ]
        self._lock = threading.Lock()
        self._cond_space = threading.Condition(self._lock)
        self._cond_ready = threading.Condition(self._lock)
        self._next_assign = 0
        self._next_consume = 0
        self._next_free = 0
        self._ready = [False] * self.q_size
        self._stop = False

        self.gpu_bufs = [
            torch.empty((H, W, 3), dtype=torch.uint8, device="cuda")
            for _ in range(2)
        ]
        self.copy_stream = torch.cuda.Stream()
        self.copy_done = [torch.cuda.Event() for _ in range(2)]
        self.host_copy_done = [None] * self.q_size
        self.use_done = [torch.cuda.Event() for _ in range(2)]
        self._prefetched_idx = -1
        self._waiting_idx = -1
        self.wait_s = 0.0
        self._meta = "async"

        self._threads = []
        n_workers = min(num_workers, self.q_size, self.total)
        for _ in range(n_workers):
            t = threading.Thread(target=self._worker, daemon=True)
            t.start()
            self._threads.append(t)

        self._submit_h2d(0)

    def _worker(self):
        while True:
            with self._lock:
                while not self._stop and (
                    self._next_assign >= self.total
                    or self._next_assign - self._next_consume >= self.q_size
                ):
                    if self._next_assign >= self.total:
                        return
                    self._cond_space.wait(timeout=0.05)
                if self._stop or self._next_assign >= self.total:
                    return
                idx = self._next_assign
                self._next_assign += 1

            slot = idx % self.q_size
            frame, batch_idxs = self.schedule[idx]
            cam = batch_idxs[0]
            src = self.frame_rgb[frame, cam]
            self.host_bufs[slot].copy_(src)

            with self._lock:
                self._ready[slot] = True
                if self._waiting_idx == idx:
                    self._cond_ready.notify_all()

    def _wait_host_ready(self, idx: int):
        slot = idx % self.q_size
        with self._lock:
            self._waiting_idx = idx
            if not self._ready[slot]:
                tw = time.perf_counter()
                while not self._ready[slot]:
                    if self._stop:
                        raise RuntimeError("Prefetcher stopped prematurely")
                    self._cond_ready.wait(timeout=0.05)
                self.wait_s += time.perf_counter() - tw
            self._waiting_idx = -1

    def _submit_h2d(self, idx: int):
        if idx >= self.total:
            return
        self._wait_host_ready(idx)
        gslot = idx & 1
        hslot = idx % self.q_size
        with torch.cuda.stream(self.copy_stream):
            if idx >= 2:
                self.copy_stream.wait_event(self.use_done[gslot])
            self.gpu_bufs[gslot].copy_(self.host_bufs[hslot], non_blocking=True)
            ev = torch.cuda.Event()
            ev.record(self.copy_stream)
            self.copy_done[gslot] = ev
            self.host_copy_done[hslot] = ev
        self._prefetched_idx = idx

    def get(self, idx: int) -> torch.Tensor:
        if self._prefetched_idx < idx:
            self._submit_h2d(idx)
        gslot = idx & 1
        cur_stream = torch.cuda.current_stream()
        cur_stream.wait_event(self.copy_done[gslot])
        if idx == self._prefetched_idx and idx + 1 < self.total:
            next_hslot = (idx + 1) % self.q_size
            with self._lock:
                next_ready = self._ready[next_hslot]
            if next_ready:
                self._submit_h2d(idx + 1)
        return self.gpu_bufs[gslot]

    def get_sample(self, idx: int):
        frame, batch_idxs = self.schedule[idx]
        return self.get(idx), frame, batch_idxs[0]

    def _reclaim_host_slots(self, up_to_exclusive: int, force: bool = False):
        freed = False
        while self._next_free < up_to_exclusive:
            hslot = self._next_free % self.q_size
            ev = self.host_copy_done[hslot]
            if ev is not None:
                if force:
                    ev.synchronize()
                elif not ev.query():
                    break
                self.host_copy_done[hslot] = None
            with self._lock:
                self._ready[hslot] = False
                self._next_free += 1
                self._next_consume = self._next_free
                freed = True
        if freed:
            with self._lock:
                self._cond_space.notify_all()

    def release(self, idx: int):
        gslot = idx & 1
        self.use_done[gslot].record()
        limit = max(0, idx - 1)
        self._reclaim_host_slots(limit, force=False)
        if idx - self._next_free >= self.q_size - 4:
            self._reclaim_host_slots(max(self._next_free + 1, idx - 2), force=True)

    def summary(self) -> str:
        return f"Async({self._meta},wait={self.wait_s:.2f}s)"

    def close(self):
        with self._lock:
            self._stop = True
            self._cond_space.notify_all()
            self._cond_ready.notify_all()
        for t in self._threads:
            t.join(timeout=2.0)
        try:
            self.copy_stream.synchronize()
        except Exception:
            pass


class SequentialFramePrefetcher:
    """Streams contiguous full-frame slices (all C cameras) sequentially from HDD into RAM.

    Pass 1 loads one frame per temporal stratum so training starts quickly with full
    temporal and camera coverage. Pass 2 streams all remaining frames in strict disk
    order with a single reader thread (eliminating random HDD head seeks), overlapping
    100% with GPU training.
    """

    def __init__(
        self,
        frame_rgb,
        num_frames: int,
        num_cameras: int,
        start_iteration: int,
        iterations: int,
        balanced: bool,
        view_rng,
        image_shape,
        logger: logging.Logger | None = None,
    ):
        self.frame_rgb = frame_rgb
        self.num_frames = num_frames
        self.num_cameras = num_cameras
        self.start_iteration = start_iteration
        self.total = iterations
        self.balanced = balanced
        self.view_rng = view_rng
        self.logger = logger
        H, W = image_shape

        self.bins = min(20, num_frames)
        self.cam_stride = max(1, round(num_cameras * 0.61803398875))
        while math.gcd(self.cam_stride, num_cameras) != 1:
            self.cam_stride -= 1

        # Precompute stratum assignment matching baseline balanced sampler.
        self._frame_stratum = [0] * num_frames
        self._stratum_members = [[] for _ in range(self.bins)]
        for s in range(self.bins):
            lo = s * num_frames // self.bins
            hi = (s + 1) * num_frames // self.bins
            for f in range(lo, hi):
                self._frame_stratum[f] = s
                self._stratum_members[s].append(f)

        # Build van-der-Corput stratum-interleaved load order so temporal coverage is
        # ALWAYS uniform across [0, num_frames) even while pass 2 streams in background.
        waves: list[list[int]] = []
        used = [False] * num_frames
        def _vdc_order(items: list[int]) -> list[int]:
            if len(items) <= 2:
                return items
            out = []
            # BFS binary subdivision starting from middle
            q = [(0, len(items))]
            while q:
                lo, hi = q.pop(0)
                if lo >= hi:
                    continue
                mid = (lo + hi) // 2
                out.append(items[mid])
                q.append((lo, mid))
                q.append((mid + 1, hi))
            return out
        s_orders = [_vdc_order(m) for m in self._stratum_members]
        max_len = max((len(o) for o in s_orders), default=0)
        for wi in range(max_len):
            for o in s_orders:
                if wi < len(o) and not used[o[wi]]:
                    waves.append(o[wi])
                    used[o[wi]] = True
        self._pass1_count = sum(1 for o in s_orders if len(o) > 0)
        self._load_order = waves
        self._num_readers = min(4, max(1, num_frames))
        self._next_pos = 0

        # Compute direct pread geometry for contiguous full-frame slices inside rgb.memmap.
        self._filename = getattr(frame_rgb, "filename", None)
        self._base_offset = None
        self._frame_stride_bytes = int(frame_rgb.stride(0))
        self._frame_nbytes = num_cameras * H * W * 3
        self._can_pread = False
        if (
            self._filename is not None
            and num_cameras > 0
            and int(frame_rgb.stride(1)) == H * W * 3
            and int(frame_rgb.stride(2)) == W * 3
            and int(frame_rgb.stride(3)) == 3
            and int(frame_rgb.stride(4)) == 1
        ):
            try:
                # Derive exact byte offset of train_set.rgb[0,0,0,0,0] inside rgb.memmap.
                self._base_offset = int(frame_rgb.storage_offset())
                file_sz = os.stat(self._filename).st_size
                end_off = self._base_offset + (num_frames - 1) * self._frame_stride_bytes + self._frame_nbytes
                if 0 <= self._base_offset and end_off <= file_sz:
                    self._can_pread = True
            except Exception:
                self._can_pread = False

        # Allocate per-frame RAM list on demand in reader thread (no upfront zero-fault cost).
        self._ram_frames: list[torch.Tensor | None] = [None] * num_frames
        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._strata_ready = [[] for _ in range(self.bins)]
        self._all_ready = []
        self._loaded_count = 0
        self._load_done = False
        self._error: BaseException | None = None
        self._stop = False
        self._t_init = time.perf_counter()

        # Double-buffered pinned staging + GPU uint8 tensors + dedicated H2D copy stream.
        self._host_pin = [
            torch.empty((H, W, 3), dtype=torch.uint8, pin_memory=True)
            for _ in range(2)
        ]
        self._gpu_bufs = [
            torch.empty((H, W, 3), dtype=torch.uint8, device="cuda")
            for _ in range(2)
        ]
        self._copy_stream = torch.cuda.Stream()
        self._copy_done = [torch.cuda.Event() for _ in range(2)]
        self._use_done = [torch.cuda.Event() for _ in range(2)]
        self._host_done = [torch.cuda.Event() for _ in range(2)]
        self._has_ev = [False, False]
        self._prefetched_idx = -1
        self._next_sample_cache: tuple[int, int] | None = None
        self._cur_sample: tuple[int, int] | None = None
        self.wait_s = 0.0
        self._load_elapsed_s = 0.0
        self._meta = "seq"
        self._pass1_s = 0.0

        self._readers = [
            threading.Thread(target=self._reader_loop, daemon=True)
            for _ in range(self._num_readers)
        ]
        for t in self._readers:
            t.start()

        # Wait for Pass 1 (1 frame per stratum) so step 0 has full temporal & camera coverage.
        with self._lock:
            while not self._stop and self._error is None and self._loaded_count < self._pass1_count:
                self._cond.wait(timeout=0.05)
            if self._error is not None:
                raise self._error
        self._pass1_s = time.perf_counter() - self._t_init
        if self.logger is not None:
            mb = self._pass1_count * self._frame_nbytes / 1e6
            self.logger.info(
                "SeqCache pass1 loaded %d/%d frames (%.1f MB) in %.2fs (%.1f MB/s)",
                self._pass1_count, self.num_frames, mb, self._pass1_s, mb / max(self._pass1_s, 1e-6),
            )

        self._submit_h2d(0)

    def _reader_loop(self):
        fobj = None
        try:
            if self._can_pread and self._filename is not None:
                fobj = open(self._filename, "rb", buffering=0)
            shape = (self.num_cameras, *self.frame_rgb.shape[2:])
            nbytes = self._frame_nbytes
            while True:
                with self._lock:
                    if self._stop or self._next_pos >= len(self._load_order):
                        return
                    idx_pos = self._next_pos
                    self._next_pos += 1
                f = self._load_order[idx_pos]
                buf = torch.empty(shape, dtype=torch.uint8)
                if fobj is not None and self._base_offset is not None:
                    off = self._base_offset + f * self._frame_stride_bytes
                    fobj.seek(off)
                    mv = memoryview(buf.numpy()).cast("B")
                    done = 0
                    while done < nbytes:
                        got = fobj.readinto(mv[done:])
                        if not got:
                            raise EOFError(f"Unexpected EOF reading {self._filename} at {off + done}")
                        done += got
                else:
                    buf.copy_(self.frame_rgb[f])

                s = self._frame_stratum[f]
                done_all = False
                with self._lock:
                    self._ram_frames[f] = buf
                    self._strata_ready[s].append(f)
                    self._all_ready.append(f)
                    self._loaded_count += 1
                    if self._loaded_count == self._pass1_count or self._loaded_count == self.num_frames:
                        self._cond.notify_all()
                    if self._loaded_count == self.num_frames:
                        self._load_done = True
                        done_all = True
                if done_all:
                    self._load_elapsed_s = time.perf_counter() - self._t_init
                    if self.logger is not None:
                        mb = self.num_frames * self._frame_nbytes / 1e6
                        self.logger.info(
                            "SeqCache (%d threads) finished all %d frames (%.1f MB) in %.2fs (%.1f MB/s)",
                            self._num_readers, self.num_frames, mb, self._load_elapsed_s,
                            mb / max(self._load_elapsed_s, 1e-6),
                        )
        except BaseException as exc:
            with self._lock:
                self._error = exc
                self._cond.notify_all()
        finally:
            if fobj is not None:
                fobj.close()

    def _pick_sample(self, local_idx: int) -> tuple[int, int]:
        it = self.start_iteration + local_idx
        if self.balanced:
            sweep, slot = divmod(it, self.num_cameras)
            cam = (self.cam_stride * slot + sweep) % self.num_cameras
            stratum = (sweep + cam * 7) % self.bins
            if self._load_done:
                members = self._stratum_members[stratum]
                frame = members[self.view_rng.randrange(len(members))]
            else:
                with self._lock:
                    members = list(self._strata_ready[stratum])
                frame = members[self.view_rng.randrange(len(members))]
            return frame, cam
        if self._load_done:
            frame = self.view_rng.randrange(self.num_frames)
        else:
            with self._lock:
                ready = list(self._all_ready)
            frame = ready[self.view_rng.randrange(len(ready))]
        cam = self.view_rng.randrange(self.num_cameras)
        return frame, cam

    def _submit_h2d(self, idx: int):
        if idx >= self.total:
            return
        frame, cam = self._pick_sample(idx)
        gslot = idx & 1
        # Wait until previous step using this pinned staging slot finishes DMA.
        if self._has_ev[gslot]:
            self._host_done[gslot].synchronize()
        src = self._ram_frames[frame]
        assert src is not None
        self._host_pin[gslot].copy_(src[cam])
        with torch.cuda.stream(self._copy_stream):
            if idx >= 2:
                self._copy_stream.wait_event(self._use_done[gslot])
            self._gpu_bufs[gslot].copy_(self._host_pin[gslot], non_blocking=True)
            ev = torch.cuda.Event()
            ev.record(self._copy_stream)
            self._copy_done[gslot] = ev
            self._host_done[gslot] = ev
            self._has_ev[gslot] = True
        self._prefetched_idx = idx
        if idx == 0:
            self._cur_sample = (frame, cam)
        else:
            self._next_sample_cache = (frame, cam)

    def get_sample(self, idx: int):
        if self._prefetched_idx < idx:
            self._submit_h2d(idx)
            frame, cam = self._next_sample_cache if idx > 0 else self._cur_sample
        elif idx == 0:
            frame, cam = self._cur_sample
        else:
            frame, cam = self._next_sample_cache
        gslot = idx & 1
        torch.cuda.current_stream().wait_event(self._copy_done[gslot])
        return self._gpu_bufs[gslot], frame, cam

    def release(self, idx: int):
        gslot = idx & 1
        self._use_done[gslot].record()
        # Pipeline next step's CPU->pinned->GPU copy while GPU runs rasterizer backward + Adam!
        if idx + 1 < self.total and self._prefetched_idx == idx:
            self._submit_h2d(idx + 1)

    def summary(self) -> str:
        ld = self._loaded_count
        dt = self._load_elapsed_s if self._load_done else (time.perf_counter() - self._t_init)
        mb = ld * self._frame_nbytes / 1e6
        return (
            f"Seq{self._num_readers}({self._meta},ld={ld}/{self.num_frames},p1={self._pass1_s:.1f}s,"
            f"t={dt:.1f}s,mbps={mb/max(dt,1e-6):.0f},wait={self.wait_s:.2f}s)"
        )

    def close(self):
        with self._lock:
            self._stop = True
            self._cond.notify_all()
        for t in self._readers:
            t.join(timeout=5.0)
        try:
            self._copy_stream.synchronize()
        except Exception:
            pass
        self._ram_frames.clear()


def build_prefetcher(
    frame_rgb,
    num_frames: int,
    num_cameras: int,
    start_iteration: int,
    iterations: int,
    balanced: bool,
    view_rng,
    image_shape,
    logger: logging.Logger | None = None,
):
    """Choose SequentialFramePrefetcher for cold disks that fit in RAM, else AsyncFramePrefetcher."""
    use_seq_env = os.environ.get("FTGS_SEQ_CACHE", "1")
    H, W = image_shape
    total_bytes = num_frames * num_cameras * H * W * 3
    filename = getattr(frame_rgb, "filename", None)
    meta = "no_file"
    if use_seq_env != "0" and filename is not None:
        mem_avail = _mem_available_bytes()
        cached_frac, probe_note = _file_cached_fraction(filename)
        if cached_frac < 0.0:
            t0 = time.perf_counter()
            tmp = torch.empty((H, W, 3), dtype=torch.uint8)
            tmp.copy_(frame_rgb[num_frames // 2, 0])
            dt_ms = (time.perf_counter() - t0) * 1000.0
            cached_frac = 0.0 if dt_ms > 5.0 else 1.0
            probe_note += f",t={dt_ms:.1f}ms"
        meta = f"c={cached_frac:.2f},mem={mem_avail/1e9:.0f}G,{probe_note}"
        if logger is not None:
            logger.info(
                "Prefetch probe: %.2f GB dataset, %.2f GB MemAvailable, %.1f%% cached (%s)",
                total_bytes / 1e9, mem_avail / 1e9, 100.0 * cached_frac, probe_note,
            )
        if use_seq_env == "force" or (cached_frac < 0.70 and total_bytes <= int(0.60 * mem_avail)):
            pf = SequentialFramePrefetcher(
                frame_rgb=frame_rgb,
                num_frames=num_frames,
                num_cameras=num_cameras,
                start_iteration=start_iteration,
                iterations=iterations,
                balanced=balanced,
                view_rng=view_rng,
                image_shape=image_shape,
                logger=logger,
            )
            pf._meta = meta
            return pf
    schedule = build_sample_schedule(
        num_frames=num_frames,
        num_cameras=num_cameras,
        start_iteration=start_iteration,
        iterations=iterations,
        batch_size=1,
        balanced=balanced,
        view_rng=view_rng,
    )
    pf = AsyncFramePrefetcher(frame_rgb, schedule, image_shape, num_workers=6)
    pf._meta = meta
    return pf
