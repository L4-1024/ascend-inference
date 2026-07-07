from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

import torch
import torch.nn.functional as F

from .frame_loader import LoadedFrames


class VideoScorer(ABC):
    @staticmethod
    def _prepare_processor_pixel_values(
        loaded_frames: LoadedFrames,
        processor: Any,
        *,
        use_pil: bool,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
    ) -> torch.Tensor:
        images = loaded_frames.as_pil_images() if use_pil else loaded_frames.as_numpy_batch()
        pixel_values = processor(images=images, return_tensors="pt").pixel_values
        if device is not None or dtype is not None:
            pixel_values = pixel_values.to(device=device, dtype=dtype, non_blocking=False)
        return pixel_values

    @staticmethod
    def _prepare_tensor_pixel_values_resize(
        loaded_frames: LoadedFrames,
        *,
        height: int,
        width: int,
        image_mean: list[float] | tuple[float, ...],
        image_std: list[float] | tuple[float, ...],
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        pixel_values = loaded_frames.as_uint8_chw_tensor(device=device).float()
        if int(pixel_values.shape[2]) != height or int(pixel_values.shape[3]) != width:
            pixel_values = F.interpolate(
                pixel_values,
                size=(height, width),
                mode="bilinear",
                align_corners=False,
            )
        pixel_values = pixel_values * (1.0 / 255.0)
        mean = torch.tensor(image_mean, device=device, dtype=pixel_values.dtype).view(1, 3, 1, 1)
        std = torch.tensor(image_std, device=device, dtype=pixel_values.dtype).view(1, 3, 1, 1)
        pixel_values = (pixel_values - mean) / std
        if pixel_values.dtype != dtype:
            pixel_values = pixel_values.to(dtype=dtype, non_blocking=True)
        return pixel_values

    @staticmethod
    def _prepare_tensor_pixel_values_shortest_edge_center_crop(
        loaded_frames: LoadedFrames,
        *,
        size: int,
        crop_size: int,
        image_mean: list[float] | tuple[float, ...],
        image_std: list[float] | tuple[float, ...],
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        pixel_values = loaded_frames.as_uint8_chw_tensor(device=device).float()
        height = int(pixel_values.shape[2])
        width = int(pixel_values.shape[3])
        shortest = max(1, min(height, width))
        scale = float(size) / float(shortest)
        resized_height = max(size, int(round(height * scale)))
        resized_width = max(size, int(round(width * scale)))
        if resized_height != height or resized_width != width:
            pixel_values = F.interpolate(
                pixel_values,
                size=(resized_height, resized_width),
                mode="bilinear",
                align_corners=False,
            )

        top = max(0, (resized_height - crop_size) // 2)
        left = max(0, (resized_width - crop_size) // 2)
        pixel_values = pixel_values[:, :, top : top + crop_size, left : left + crop_size]
        pixel_values = pixel_values * (1.0 / 255.0)
        mean = torch.tensor(image_mean, device=device, dtype=pixel_values.dtype).view(1, 3, 1, 1)
        std = torch.tensor(image_std, device=device, dtype=pixel_values.dtype).view(1, 3, 1, 1)
        pixel_values = (pixel_values - mean) / std
        if pixel_values.dtype != dtype:
            pixel_values = pixel_values.to(dtype=dtype, non_blocking=True)
        return pixel_values

    @abstractmethod
    def score_frames(self, loaded_frames: LoadedFrames) -> dict[str, Any]:
        raise NotImplementedError

    def score(self, input_file: str, weights: dict[str, str] | None = None, **kwargs) -> dict[str, Any]:
        """Load video frames and score them.
        
        This method provides the interface expected by the scoring runner.
        Subclasses should implement score_frames() instead.
        """
        from .frame_loader import FrameLoader
        
        loaded_frames = FrameLoader().load_video(input_file)
        return self.score_frames(loaded_frames)
