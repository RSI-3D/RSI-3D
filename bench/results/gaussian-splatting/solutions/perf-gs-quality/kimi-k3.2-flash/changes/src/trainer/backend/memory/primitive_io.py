# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""Host <-> GPU transfer of primitive records in their reflected struct layout."""

from __future__ import annotations

import sys
import numpy as np

from trainer.backend.compute.gpu import CommandRecorder
from trainer.backend.compute.kernels import KernelLibrary
from trainer.backend.memory.buffers import PrimitiveStorage, SphericalHarmonicsResources
from trainer.common.sh import pack_features_rest, unpack_features_rest


def gaussian_records(dtype: np.dtype, *, means: np.ndarray, log_scales: np.ndarray,
                     rot_quats: np.ndarray, opacities: np.ndarray,
                     color_logits: np.ndarray) -> np.ndarray:
    """Gaussian3D records from per-field arrays; ``opacities`` are probabilities."""
    n = means.shape[0]
    assert means.shape == (n, 3), f"means shape {means.shape}"
    assert log_scales.shape == (n, 3), f"log_scales shape {log_scales.shape}"
    assert rot_quats.shape == (n, 4), f"rot_quats shape {rot_quats.shape}"
    assert opacities.shape == (n,), f"opacities shape {opacities.shape}"
    assert color_logits.shape == (n, 3), f"color_logits shape {color_logits.shape}"
    p = np.clip(opacities, 1e-5, 1.0 - 1e-5).astype(np.float32)
    records = np.zeros(n, dtype=dtype)
    records["mean"] = means
    records["log_scale"] = log_scales
    records["rot_quat"] = rot_quats
    records["opacity"] = np.log(p / (1.0 - p))
    records["sh0"] = color_logits
    return records


class _FastVulkanReadback:
    """Persistent mapped HOST_CACHED Vulkan buffer for active-prefix readback.

    Copies only active rows from device-local buffers via the device queue and maps
    them once into cached host memory, avoiding write-combined staging reads and
    full-capacity transfers. Resources are intentionally not destroyed at exit.
    """

    def __init__(self, device) -> None:
        import ctypes
        self.np = np
        self.ct = ct = ctypes
        vk = ct.CDLL("libvulkan.so.1")
        self.vk = vk

        c_u32 = ct.c_uint32
        c_u64 = ct.c_uint64
        c_vp = ct.c_void_p
        c_i32 = ct.c_int32

        def sig(name, restype, argtypes):
            f = getattr(vk, name)
            f.restype = restype
            f.argtypes = argtypes
            return f

        self.vkGetPhysicalDeviceMemoryProperties = sig(
            "vkGetPhysicalDeviceMemoryProperties", None, [c_vp, c_vp])
        self.vkGetPhysicalDeviceQueueFamilyProperties = sig(
            "vkGetPhysicalDeviceQueueFamilyProperties", None,
            [c_vp, ct.POINTER(c_u32), c_vp])
        self.vkGetDeviceQueue = sig(
            "vkGetDeviceQueue", None, [c_vp, c_u32, c_u32, ct.POINTER(c_vp)])
        self.vkCreateBuffer = sig(
            "vkCreateBuffer", c_i32, [c_vp, c_vp, c_vp, ct.POINTER(c_vp)])
        self.vkGetBufferMemoryRequirements = sig(
            "vkGetBufferMemoryRequirements", None, [c_vp, c_vp, c_vp])
        self.vkAllocateMemory = sig(
            "vkAllocateMemory", c_i32, [c_vp, c_vp, c_vp, ct.POINTER(c_vp)])
        self.vkBindBufferMemory = sig(
            "vkBindBufferMemory", c_i32, [c_vp, c_vp, c_vp, c_u64])
        self.vkMapMemory = sig(
            "vkMapMemory", c_i32, [c_vp, c_vp, c_u64, c_u64, c_u32, ct.POINTER(c_vp)])
        self.vkCreateCommandPool = sig(
            "vkCreateCommandPool", c_i32, [c_vp, c_vp, c_vp, ct.POINTER(c_vp)])
        self.vkAllocateCommandBuffers = sig(
            "vkAllocateCommandBuffers", c_i32, [c_vp, c_vp, c_vp])
        self.vkBeginCommandBuffer = sig("vkBeginCommandBuffer", c_i32, [c_vp, c_vp])
        self.vkEndCommandBuffer = sig("vkEndCommandBuffer", c_i32, [c_vp])
        self.vkResetCommandBuffer = sig("vkResetCommandBuffer", c_i32, [c_vp, c_u32])
        self.vkCmdCopyBuffer = sig(
            "vkCmdCopyBuffer", None, [c_vp, c_vp, c_vp, c_u32, c_vp])
        self.vkQueueSubmit = sig(
            "vkQueueSubmit", c_i32, [c_vp, c_u32, c_vp, c_vp])
        self.vkDeviceWaitIdle = sig("vkDeviceWaitIdle", c_i32, [c_vp])
        self.vkCreateFence = sig(
            "vkCreateFence", c_i32, [c_vp, c_vp, c_vp, ct.POINTER(c_vp)])
        self.vkWaitForFences = sig(
            "vkWaitForFences", c_i32,
            [c_vp, c_u32, ct.POINTER(c_vp), c_u32, c_u64])
        self.vkResetFences = sig(
            "vkResetFences", c_i32, [c_vp, c_u32, ct.POINTER(c_vp)])

        class BufCI(ct.Structure):
            _fields_ = [("sType", c_u32), ("pNext", c_vp), ("flags", c_u32),
                        ("size", c_u64), ("usage", c_u32), ("sharingMode", c_u32),
                        ("queueFamilyIndexCount", c_u32), ("pQueueFamilyIndices", c_vp)]
        self.BufCI = BufCI

        class MemAI(ct.Structure):
            _fields_ = [("sType", c_u32), ("pNext", c_vp),
                        ("allocationSize", c_u64), ("memoryTypeIndex", c_u32)]
        self.MemAI = MemAI

        class MemReq(ct.Structure):
            _fields_ = [("size", c_u64), ("alignment", c_u64), ("memoryTypeBits", c_u32)]
        self.MemReq = MemReq

        class PoolCI(ct.Structure):
            _fields_ = [("sType", c_u32), ("pNext", c_vp), ("flags", c_u32),
                        ("queueFamilyIndex", c_u32)]

        class CbAI(ct.Structure):
            _fields_ = [("sType", c_u32), ("pNext", c_vp), ("commandPool", c_vp),
                        ("level", c_u32), ("commandBufferCount", c_u32)]

        class CbBI(ct.Structure):
            _fields_ = [("sType", c_u32), ("pNext", c_vp), ("flags", c_u32),
                        ("pInheritanceInfo", c_vp)]
        self.CbBI = CbBI

        class SubInfo(ct.Structure):
            _fields_ = [("sType", c_u32), ("pNext", c_vp), ("waitSemaphoreCount", c_u32),
                        ("pWaitSemaphores", c_vp), ("pWaitDstStageMask", c_vp),
                        ("commandBufferCount", c_u32), ("pCommandBuffers", ct.POINTER(c_vp)),
                        ("signalSemaphoreCount", c_u32), ("pSignalSemaphores", c_vp)]
        self.SubInfo = SubInfo

        class FenceCI(ct.Structure):
            _fields_ = [("sType", c_u32), ("pNext", c_vp), ("flags", c_u32)]

        class BufCopy(ct.Structure):
            _fields_ = [("srcOffset", c_u64), ("dstOffset", c_u64), ("size", c_u64)]
        self.BufCopy = BufCopy

        self._cb_bi = CbBI(42, None, 1, None)
        self._c_vp = c_vp

        handles = device.native_handles
        self.vk_dev = [h.value for h in handles if "VkDevice" in str(h.type)][0]
        self.vk_phys = [h.value for h in handles if "VkPhysicalDevice" in str(h.type)][0]

        qf_count = c_u32(0)
        self.vkGetPhysicalDeviceQueueFamilyProperties(self.vk_phys, ct.byref(qf_count), None)
        qf_buf = (c_u32 * (int(qf_count.value) * 6))()
        self.vkGetPhysicalDeviceQueueFamilyProperties(self.vk_phys, ct.byref(qf_count), qf_buf)
        qfi = None
        for i in range(int(qf_count.value)):
            if (qf_buf[i * 6] & 0x2) and qf_buf[i * 6 + 1] > 0:
                qfi = i
                break
        if qfi is None:
            for i in range(int(qf_count.value)):
                if qf_buf[i * 6 + 1] > 0:
                    qfi = i
                    break
        if qfi is None:
            raise RuntimeError("no Vulkan queue family")

        queue = c_vp()
        self.vkGetDeviceQueue(self.vk_dev, qfi, 0, ct.byref(queue))
        if not queue.value:
            raise RuntimeError("no Vulkan queue")

        mp_buf = (c_u32 * 130)()
        self.vkGetPhysicalDeviceMemoryProperties(self.vk_phys, mp_buf)
        self.mem_type_count = int(mp_buf[0])
        self.mp_buf = mp_buf

        pool = c_vp()
        if self.vkCreateCommandPool(
                self.vk_dev, ct.byref(PoolCI(39, None, 0, qfi)), None, ct.byref(pool)) != 0:
            raise RuntimeError("vkCreateCommandPool failed")
        cb = c_vp()
        if self.vkAllocateCommandBuffers(
                self.vk_dev, ct.byref(CbAI(40, None, pool.value, 0, 1)), ct.byref(cb)) != 0:
            raise RuntimeError("vkAllocateCommandBuffers failed")
        fence = c_vp()
        if self.vkCreateFence(
                self.vk_dev, ct.byref(FenceCI(8, None, 0)), None, ct.byref(fence)) != 0:
            raise RuntimeError("vkCreateFence failed")
        self.queue = queue
        self.pool = pool
        self.cb = cb
        self.fence = fence
        self.host_buf = None
        self.host_mem = None
        self.host_ptr = None
        self.host_cap = 0

    def prefault(self, nbytes: int) -> None:
        ptr = self.ensure_host(nbytes)
        try:
            libc = self.ct.CDLL("libc.so.6")
            r = libc.madvise(self.ct.c_void_p(ptr), self.ct.c_size_t(self.host_cap), 23)
            if r != 0:
                arr = np.frombuffer((self.ct.c_char * self.host_cap).from_address(ptr), dtype=np.uint8)
                arr[::4096] = 0
        except Exception:
            pass

    def ensure_host(self, nbytes: int) -> int:
        ct = self.ct
        if self.host_cap >= nbytes and self.host_buf is not None:
            return self.host_ptr.value
        alloc_cap = max(int(nbytes), int(self.host_cap) * 2, 64 * 1024 * 1024)
        bci = self.BufCI(12, None, 0, alloc_cap, 0x2, 0, 0, None)
        vb = self._c_vp()
        if self.vkCreateBuffer(self.vk_dev, ct.byref(bci), None, ct.byref(vb)) != 0:
            raise RuntimeError("vkCreateBuffer failed")
        req = self.MemReq()
        self.vkGetBufferMemoryRequirements(self.vk_dev, vb, ct.byref(req))
        chosen = None
        for i in range(self.mem_type_count):
            if req.memoryTypeBits & (1 << i):
                pf = self.mp_buf[1 + 2 * i]
                if (pf & 0x2) and (pf & 0x8):
                    chosen = i
                    if pf & 0x4:
                        break
        if chosen is None:
            raise RuntimeError("no cached host-visible Vulkan memory")
        mai = self.MemAI(5, None, int(req.size), chosen)
        vm = self._c_vp()
        if self.vkAllocateMemory(self.vk_dev, ct.byref(mai), None, ct.byref(vm)) != 0:
            raise RuntimeError("vkAllocateMemory failed")
        if self.vkBindBufferMemory(self.vk_dev, vb, vm, 0) != 0:
            raise RuntimeError("vkBindBufferMemory failed")
        ptr = self._c_vp()
        if self.vkMapMemory(self.vk_dev, vm, 0, alloc_cap, 0, ct.byref(ptr)) != 0:
            raise RuntimeError("vkMapMemory failed")
        self.host_buf = vb
        self.host_mem = vm
        self.host_ptr = ptr
        self.host_cap = alloc_cap
        return ptr.value

    def copy_batch(self, items) -> int:
        """items: list of (src_vkbuf_int, dst_offset, nbytes). Returns mapped base pointer."""
        ct = self.ct
        n = len(items)
        total = max(off + size for _, off, size in items)
        base_ptr = self.ensure_host(total)
        arr = (self.BufCopy * n)()
        for i, (_, off, size) in enumerate(items):
            arr[i].srcOffset = 0
            arr[i].dstOffset = off
            arr[i].size = size

        self.vkDeviceWaitIdle(self.vk_dev)
        self.vkResetCommandBuffer(self.cb, 0)
        if self.vkBeginCommandBuffer(self.cb, ct.byref(self._cb_bi)) != 0:
            raise RuntimeError("vkBeginCommandBuffer failed")
        for i, (src, off, size) in enumerate(items):
            self.vkCmdCopyBuffer(
                self.cb, self._c_vp(src), self.host_buf, 1,
                ct.byref(arr, i * ct.sizeof(self.BufCopy)))
        if self.vkEndCommandBuffer(self.cb) != 0:
            raise RuntimeError("vkEndCommandBuffer failed")
        cb_arr = (self._c_vp * 1)(self.cb.value)
        si = self.SubInfo(4, None, 0, None, None, 1, cb_arr, 0, None)
        if self.vkQueueSubmit(self.queue, 1, ct.byref(si), self.fence) != 0:
            raise RuntimeError("vkQueueSubmit failed")
        if self.vkWaitForFences(self.vk_dev, 1, ct.byref(self.fence), 1, 10 ** 9) != 0:
            raise RuntimeError("vkWaitForFences timeout")
        self.vkResetFences(self.vk_dev, 1, ct.byref(self.fence))
        return base_ptr


class PrimitiveIO:
    """Uploads and reads back the live primitives and their SH coefficients."""

    KERNELS = {"clear_uint": ("optimizers/grad_utils.slang", "clearUintBuffer")}

    def __init__(self, commands: CommandRecorder, kernels: KernelLibrary,
                 storage: PrimitiveStorage, capacity: int,
                 sh: SphericalHarmonicsResources | None) -> None:
        self._commands = commands
        self._k = kernels.load(self.KERNELS)
        self.storage = storage
        self.capacity = capacity
        self.sh = sh
        self._fast_rb = None
        self._fast_rb_failed = False
        self._fr_copy = None  # (n, mapped_ptr, fr_nbytes)
        self._g_bufs = None
        self._fr_stage = None
        self._fr_out = None
        self._buf_idx = 0
        if not self._fast_rb_failed:
            try:
                cap = int(capacity)
                stride = int(self.dtype.itemsize)
                fr_floats = int(sh.rest_floats) if sh is not None else 0
                self._g_bufs = [np.empty(cap, dtype=self.dtype) for _ in range(2)]
                for b in self._g_bufs:
                    b.view(np.uint8)[::4096] = 1
                if fr_floats:
                    fr_bytes = cap * int(sh.feat_uints) * 4
                    self._fr_stage = np.empty(fr_bytes, dtype=np.uint8)
                    self._fr_stage[::4096] = 1
                    self._fr_out = np.empty((cap, fr_floats), dtype=np.float32)
                    self._fr_out.view(np.uint8)[::4096] = 1
            except Exception:
                self._g_bufs = None
                self._fr_stage = None
                self._fr_out = None
        try:
            self._fast_rb = _FastVulkanReadback(storage.values.device)
            fr_per = int(sh.feat_uints) * 4 if sh is not None else 0
            self._fast_rb.prefault(self.capacity * (int(self.dtype.itemsize) + fr_per) + 64)
        except Exception:
            self._fast_rb_failed = True
            self._fast_rb = None

    @property
    def dtype(self) -> np.dtype:
        return self.storage.layout.dtype

    def count(self) -> int:
        return int(self.storage.active_count.to_numpy().view(np.uint32)[0])

    def set_count(self, n: int) -> None:
        assert 0 <= n <= self.capacity, f"primitive count {n} out of range [0, {self.capacity}]"
        self.storage.active_count.copy_from_numpy(np.array([n], dtype=np.uint32))

    def write(self, records: np.ndarray) -> None:
        """Replace the live primitives with ``records`` (the layout dtype)."""
        assert records.dtype == self.dtype, f"records dtype {records.dtype} != {self.dtype}"
        n = records.shape[0]
        assert n <= self.capacity, f"{n} primitives exceed capacity {self.capacity}"
        self.storage.values.copy_from_numpy(
            np.ascontiguousarray(records).view(np.float32).reshape(-1))
        self.set_count(n)

    def read(self) -> np.ndarray:
        """The live primitives as layout-dtype records."""
        self._fr_copy = None
        if not self._fast_rb_failed and self._fast_rb is not None:
            try:
                rb = self._fast_rb
                ct = rb.ct
                cnt_buf = self.storage.active_count.storage
                cnt_ptr = rb.copy_batch([(int(cnt_buf.native_handle.value), 0, 4)])
                n = int(np.frombuffer((ct.c_char * 4).from_address(cnt_ptr), dtype=np.uint32)[0])
                if 0 < n <= self.capacity:
                    stride = int(self.dtype.itemsize)
                    vals_nbytes = n * stride
                    vals_buf = self.storage.values.storage
                    items = [(int(vals_buf.native_handle.value), 0, vals_nbytes)]
                    off_fr = (vals_nbytes + 63) & ~63
                    fr_nbytes = 0
                    if self.sh is not None:
                        sh = self.sh
                        fr_nbytes = n * int(sh.feat_uints) * 4
                        fr_buf = sh.features_rest.storage
                        items.append((int(fr_buf.native_handle.value), off_fr, fr_nbytes))
                    base_ptr = rb.copy_batch(items)
                    if self._g_bufs is not None:
                        self._buf_idx ^= 1
                        out = self._g_bufs[self._buf_idx][:n]
                    else:
                        out = np.empty(n, dtype=self.dtype)
                    ct.memmove(out.ctypes.data, base_ptr, vals_nbytes)
                    if self.sh is not None:
                        self._fr_copy = (n, base_ptr + off_fr, fr_nbytes)
                    return out
            except Exception:
                self._fast_rb_failed = True
        raw = self.storage.values.to_numpy()
        return np.frombuffer(raw, dtype=self.dtype)[:self.count()].copy()

    def clear_features_rest(self) -> None:
        count = self.capacity * self.sh.feat_uints
        self._commands.dispatch(self._k.clear_uint, "clear_features_rest",
            thread_count=[count, 1, 1],
            buffer=self.sh.features_rest.storage, count=count)

    def write_features_rest(self, features_rest: np.ndarray | None) -> None:
        """Upload ``(N, rest_floats)`` SH rest coefficients (coeff-major) for the first N slots."""
        if self.sh is None or features_rest is None or features_rest.size == 0:
            return
        assert features_rest.shape[1] == self.sh.rest_floats, (
            f"features_rest width {features_rest.shape[1]} != rest_floats {self.sh.rest_floats}")
        self.sh.features_rest.copy_from_numpy(
            pack_features_rest(np.ascontiguousarray(features_rest, dtype=np.float32)))

    def _unpack_mapped_fr(self, ptr: int, n: int, fr_nbytes: int) -> np.ndarray:
        import ctypes
        rest_floats = int(self.sh.rest_floats)
        fr_words = int(self.sh.feat_uints)
        # Stage once into a warm numpy byte buffer to avoid page/cache penalties on mapped pages.
        if self._fr_stage is not None and self._fr_out is not None:
            stage = self._fr_stage[:fr_nbytes]
            out = self._fr_out[:n]
        else:
            stage = np.empty(fr_nbytes, dtype=np.uint8)
            out = np.empty((n, rest_floats), dtype=np.float32)
        ctypes.memmove(stage.ctypes.data, ptr, fr_nbytes)
        halves = stage.view(np.float16).reshape(n, 2 * fr_words)
        torch = sys.modules.get("torch")
        if torch is not None:
            torch.from_numpy(out).copy_(torch.from_numpy(halves)[:, :rest_floats])
            return out
        np.copyto(out, halves[:, :rest_floats])
        return out

    def read_features_rest(self, n: int) -> np.ndarray:
        """``(n, rest_floats)`` SH rest coefficients of the first n slots."""
        if self._fr_copy is not None:
            cn, ptr, fr_nbytes = self._fr_copy
            self._fr_copy = None
            if cn == n:
                try:
                    return self._unpack_mapped_fr(ptr, n, fr_nbytes)
                except Exception:
                    pass
        if not self._fast_rb_failed and self._fast_rb is not None:
            try:
                rb = self._fast_rb
                ct = rb.ct
                fr_nbytes = n * int(self.sh.feat_uints) * 4
                fr_buf = self.sh.features_rest.storage
                ptr = rb.copy_batch([(int(fr_buf.native_handle.value), 0, fr_nbytes)])
                return self._unpack_mapped_fr(ptr, n, fr_nbytes)
            except Exception:
                self._fast_rb_failed = True
        packed = np.frombuffer(self.sh.features_rest.to_numpy(),
                               dtype=np.uint32)[:n * self.sh.feat_uints]
        return unpack_features_rest(packed, n, self.sh.rest_floats)
