# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""Ground-truth target images: upload, selection, and the streamed structure texture."""

from __future__ import annotations

import numpy as np
import slangpy as spy

from trainer.backend.compute.gpu import CommandRecorder

_TEXTURE_USAGE = spy.TextureUsage.shader_resource | spy.TextureUsage.unordered_access


def srgb01_to_u8(rgba: np.ndarray) -> np.ndarray:
    """Quantize [0, 1] sRGB to contiguous uint8 (round to nearest); uint8 passes through."""
    if rgba.dtype == np.uint8:
        return np.ascontiguousarray(rgba)
    u8 = np.clip(np.rint(rgba.astype(np.float32) * 255.0), 0, 255).astype(np.uint8)
    return np.ascontiguousarray(u8)


class TargetImages:
    """The rgba8_unorm (8-bit sRGB) target the next loss compares against.

    A pre-uploaded texture is bound by reference; a packed host image streams into the
    owned texture inside the next recorded step.
    """

    def __init__(self, device: spy.Device, commands: CommandRecorder,
                 owned: spy.Texture, width: int, height: int) -> None:
        self._device = device
        self._commands = commands
        self._owned = owned
        self.width = width
        self.height = height
        self.active: spy.Texture = owned
        self._training_sources: dict[int, np.ndarray] = {}
        self._resident: dict[int, spy.Texture] = {}
        self._image_capacity = 0
        self._pending: np.ndarray | None = None
        self._structure: spy.Texture | None = None

    def configure_training_cache(self, images, byte_budget: int) -> None:
        self._training_sources = {id(im): im for im in images if isinstance(im, np.ndarray)}
        self._resident.clear()
        self._image_capacity = byte_budget // max(1, 4 * self.width * self.height)

    def set_image(self, rgb: np.ndarray) -> None:
        """Upload ``(H, W, 3)`` sRGB into the owned target and make it active."""
        assert rgb.shape == (self.height, self.width, 3), (
            f"target shape {rgb.shape} != ({self.height}, {self.width}, 3)")
        self._owned.copy_from_numpy(srgb01_to_u8(self._with_alpha(rgb)))
        self.active = self._owned

    def pack(self, image: np.ndarray) -> np.ndarray:
        """CPU half of :meth:`create` (pure numpy, so it can run on a thread pool)."""
        assert image.shape[:2] == (self.height, self.width) and image.shape[2] in (3, 4)
        channels = image.shape[2]
        if image.dtype == np.uint8 and channels == 4:
            return np.ascontiguousarray(image)
        packed = np.empty((self.height, self.width, 4), dtype=np.uint8)
        if image.dtype == np.uint8:
            packed[..., :3] = image
            packed[..., 3] = 1
            return packed
        if channels == 3:
            packed[..., 3] = 255
        for y in range(0, self.height, 64):
            rows = slice(y, y + 64)
            tile = np.multiply(image[rows], 255, dtype=np.float32)
            np.rint(tile, out=tile)
            np.clip(tile, 0, 255, out=tile)
            packed[rows, :, :channels] = tile
        return packed

    def _new_texture(self) -> spy.Texture:
        texture = self._device.create_texture(
            type=spy.TextureType.texture_2d,
            format=spy.Format.rgba8_unorm,
            width=self.width, height=self.height,
            usage=_TEXTURE_USAGE,
            label="target_image_cached",
        )
        return texture

    def upload(self, packed: np.ndarray) -> spy.Texture:
        texture = self._new_texture()
        texture.copy_from_numpy(packed)
        return texture

    def create(self, image: np.ndarray) -> spy.Texture:
        """A new target texture from ``(H, W, 3)`` RGB or ``(H, W, 4)`` RGBA."""
        return self.upload(self.pack(image))

    def select(self, target: spy.Texture | np.ndarray) -> None:
        """Bind a pre-uploaded texture, or stream a packed image with the next loss."""
        if isinstance(target, np.ndarray):
            key = id(target)
            texture = self._resident.get(key)
            if texture is not None:
                self.active = texture
                self._pending = None
                return
            self.active = self._owned
            if key in self._training_sources and len(self._resident) < self._image_capacity:
                self.active = self._new_texture()
                self._resident[key] = self.active
            self._pending = target
        else:
            self._pending = None
            self.active = target

    def flush(self) -> None:
        """Upload a streamed target into the owned texture (inside the active batch)."""
        if self._pending is not None:
            self._commands.upload_texture(self.active, self._pending)
            self._pending = None

    def structure_texture(self, builder) -> spy.Texture:
        """Structure field of the streamed active target, derived on the GPU by
        ``builder.record(source, destination)``."""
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
