# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""Ground-truth target images: upload, selection, and the streamed structure texture."""

from __future__ import annotations

import cv2
import numpy as np
import slangpy as spy

from trainer.backend.compute.gpu import CommandRecorder

_TEXTURE_USAGE = spy.TextureUsage.shader_resource | spy.TextureUsage.unordered_access


def srgb01_to_u8(rgba: np.ndarray) -> np.ndarray:
    """Quantize [0, 1] sRGB to contiguous uint8 (round to nearest); uint8 passes through."""
    if rgba.dtype == np.uint8:
        if not rgba.flags.c_contiguous or not rgba.flags.writeable:
            return np.array(rgba, dtype=np.uint8, copy=True, order="C")
        return rgba
    src = np.ascontiguousarray(rgba) if not rgba.flags.c_contiguous else rgba
    u8 = cv2.multiply(src, (255.0, 255.0, 255.0, 255.0), dtype=cv2.CV_8U)
    return np.ascontiguousarray(u8)


def pack_target_rgba8(image: np.ndarray, width: int, height: int) -> np.ndarray:
    """Pack ``(H, W, 3|4)`` sRGB into contiguous ``(H, W, 4)`` uint8 RGBA (thread-safe, GIL-free)."""
    if image.ndim == 3 and image.shape[2] == 4:
        assert image.shape[:2] == (height, width)
        return srgb01_to_u8(image)
    assert image.shape == (height, width, 3), (
        f"target shape {image.shape} != ({height}, {width}, 3)")
    u8_rgb = srgb01_to_u8(image)
    return np.ascontiguousarray(cv2.cvtColor(u8_rgb, cv2.COLOR_RGB2RGBA))


class TargetImages:
    """The rgba8_unorm (8-bit sRGB) target the next loss compares against.

    A pre-uploaded texture is bound by reference; a packed host image streams into the
    owned texture inside the next recorded step (or lazily populates a per-view GPU cache).
    """

    def __init__(self, device: spy.Device, commands: CommandRecorder,
                 owned: spy.Texture, width: int, height: int) -> None:
        self._device = device
        self._commands = commands
        self._owned = owned
        self.width = width
        self.height = height
        self.active: spy.Texture = owned
        self._pending: np.ndarray | None = None
        self._pending_target: spy.Texture | None = None
        self._structure: spy.Texture | None = None
        self.enable_lazy_cache: bool = False
        self._active_key: int | None = None
        self._gpu_cache: dict[int, spy.Texture] = {}
        self._structure_cache: dict[int, spy.Texture] = {}

    def set_image(self, rgb: np.ndarray) -> None:
        """Upload ``(H, W, 3)`` sRGB into the owned target and make it active."""
        assert rgb.shape == (self.height, self.width, 3), (
            f"target shape {rgb.shape} != ({self.height}, {self.width}, 3)")
        self._owned.copy_from_numpy(self.pack(rgb))
        self.active = self._owned
        self._active_key = None

    def pack(self, image: np.ndarray) -> np.ndarray:
        """CPU half of :meth:`create` (OpenCV SIMD, releases GIL on a thread pool)."""
        return pack_target_rgba8(image, self.width, self.height)

    def upload(self, packed: np.ndarray) -> spy.Texture:
        """GPU half of :meth:`create`; must run on the device's thread."""
        texture = self._device.create_texture(
            type=spy.TextureType.texture_2d,
            format=spy.Format.rgba8_unorm,
            width=self.width, height=self.height,
            usage=_TEXTURE_USAGE,
            label="target_image_cached",
        )
        texture.copy_from_numpy(packed)
        return texture

    def create(self, image: np.ndarray) -> spy.Texture:
        """A new target texture from ``(H, W, 3)`` RGB or ``(H, W, 4)`` RGBA."""
        return self.upload(self.pack(image))

    def select(self, target: spy.Texture | np.ndarray, key: int | None = None) -> None:
        """Bind a pre-uploaded texture, or stream/lazy-cache a packed image with the next loss."""
        self._active_key = key
        if isinstance(target, np.ndarray):
            if self.enable_lazy_cache and key is not None:
                cached = self._gpu_cache.get(key)
                if cached is not None:
                    self._pending = None
                    self._pending_target = None
                    self.active = cached
                    return
                tex = self._device.create_texture(
                    type=spy.TextureType.texture_2d,
                    format=spy.Format.rgba8_unorm,
                    width=self.width, height=self.height,
                    usage=_TEXTURE_USAGE,
                    label=f"target_lazy_{key}",
                )
                self._gpu_cache[key] = tex
                self._pending = target
                self._pending_target = tex
                self.active = tex
                return
            self._pending = target
            self._pending_target = self._owned
            self.active = self._owned
        else:
            self._pending = None
            self._pending_target = None
            self.active = target

    def flush(self) -> None:
        """Upload a streamed target into the target texture (inside the active batch)."""
        if self._pending is not None:
            dst = self._pending_target if self._pending_target is not None else self._owned
            self._commands.upload_texture(dst, self._pending)
            self._pending = None
            self._pending_target = None

    def structure_texture(self, builder) -> spy.Texture:
        """Structure field of the streamed active target, derived on the GPU (cached if enabled)."""
        if self.enable_lazy_cache and self._active_key is not None:
            cached = self._structure_cache.get(self._active_key)
            if cached is not None:
                return cached
            dst = self._device.create_texture(
                type=spy.TextureType.texture_2d, format=spy.Format.rgba16_float,
                width=self.width, height=self.height, usage=_TEXTURE_USAGE,
                label=f"structure_lazy_{self._active_key}")
            if builder.commands is self._commands:
                builder.record(self.active, dst)
            else:
                with builder.commands.attached(self._commands.batch):
                    builder.record(self.active, dst)
            self._structure_cache[self._active_key] = dst
            return dst
        if self._structure is None:
            self._structure = self._device.create_texture(
                type=spy.TextureType.texture_2d, format=spy.Format.rgba16_float,
                width=self.width, height=self.height, usage=_TEXTURE_USAGE,
                label="structure_tensor_streamed")
        if builder.commands is self._commands:
            builder.record(self.active, self._structure)
        else:
            with builder.commands.attached(self._commands.batch):
                builder.record(self.active, self._structure)
        return self._structure

    def _with_alpha(self, rgb: np.ndarray) -> np.ndarray:
        return np.concatenate([rgb, np.ones((self.height, self.width, 1), rgb.dtype)], axis=-1)
