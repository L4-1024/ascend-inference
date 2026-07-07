from __future__ import annotations

import os
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch
from PIL import Image

from ascend_inference.logging import global_logger, setup_global_logger

if global_logger is None:
    setup_global_logger()
    logger = setup_global_logger()
else:
    logger = global_logger

from .decoder.video_decoder import VideoDecoder, create_video_decoder

DEFAULT_INPUT_MODE = "video_path"
SUPPORTED_INPUT_MODES = {"frames", "video_path"}
DEFAULT_FRAMES_KEY = "frames"
DEFAULT_VIDEO_PATH_KEY = "video_path"
DEFAULT_SAMPLE_FRAMES = 5
DEFAULT_DECODE_BACKEND = "opencv"
INPUT_MODE_ENV = "FRAME_SOURCE_INPUT_MODE"
DECODE_BACKEND_ENV = "FRAME_SOURCE_VIDEO_DECODE_BACKEND"


@dataclass
class LoadedFrames:
    frames_rgb: list[np.ndarray]
    frame_indices: list[int]
    video_path: str
    frames_chw_uint8: torch.Tensor | None = field(default=None, repr=False)
    _numpy_batch: np.ndarray | None = field(init=False, default=None, repr=False)
    _float_tensor: torch.Tensor | None = field(init=False, default=None, repr=False)
    _pil_images: list[Image.Image] | None = field(init=False, default=None, repr=False)

    def is_empty(self) -> bool:
        if self.frames_rgb:
            return False
        if self.frames_chw_uint8 is not None:
            return int(self.frames_chw_uint8.shape[0]) == 0
        return True

    def as_numpy_batch(self) -> np.ndarray:
        if self._numpy_batch is None:
            if self.frames_rgb:
                self._numpy_batch = np.ascontiguousarray(np.stack(self.frames_rgb, axis=0))
            elif self.frames_chw_uint8 is not None:
                batch = self.frames_chw_uint8.detach()
                if batch.ndim != 4 or batch.shape[1] != 3:
                    raise ValueError(f"Expected uint8 CHW tensor with shape [N,3,H,W], got {tuple(batch.shape)}")
                if batch.dtype != torch.uint8:
                    batch = batch.clamp(0, 255).to(torch.uint8)
                batch = batch.permute(0, 2, 3, 1).contiguous()
                self._numpy_batch = np.ascontiguousarray(batch.cpu().numpy())
            else:
                raise ValueError("LoadedFrames has neither frames_rgb nor frames_chw_uint8")
        return self._numpy_batch

    def as_uint8_chw_tensor(self, device: torch.device | None = None) -> torch.Tensor:
        if self.frames_chw_uint8 is None:
            batch = self.as_numpy_batch()
            self.frames_chw_uint8 = torch.from_numpy(
                np.ascontiguousarray(batch.transpose(0, 3, 1, 2))
            ).contiguous()

        tensor = self.frames_chw_uint8
        if tensor.dtype != torch.uint8:
            tensor = tensor.clamp(0, 255).to(torch.uint8)
            self.frames_chw_uint8 = tensor
        if device is not None and tensor.device != device:
            return tensor.to(device=device, non_blocking=True)
        return tensor

    def as_float_tensor(
        self,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
    ) -> torch.Tensor:
        if self._float_tensor is None:
            self._float_tensor = self.as_uint8_chw_tensor().float() / 255.0
        tensor = self._float_tensor
        if device is not None and tensor.device != device:
            tensor = tensor.to(device=device, non_blocking=True)
        if dtype is not None and tensor.dtype != dtype:
            tensor = tensor.to(dtype=dtype, non_blocking=True)
        return tensor

    def as_pil_images(self) -> list[Image.Image]:
        if self._pil_images is None:
            self._pil_images = [Image.fromarray(frame) for frame in self.as_numpy_batch()]
        return self._pil_images

    def to_tensor(self) -> torch.Tensor:
        return self.as_float_tensor()


class FrameLoader:
    def __init__(
        self,
        *,
        decode_backend: str | None = None,
    ) -> None:
        self.frames_key = os.getenv("FRAME_SOURCE_FRAMES_KEY", DEFAULT_FRAMES_KEY)
        self.video_path_key = os.getenv("FRAME_SOURCE_VIDEO_PATH_KEY", DEFAULT_VIDEO_PATH_KEY)
        self.sample_frames = self._get_sample_frames()
        self.decode_backend = (
            decode_backend
            or os.getenv(DECODE_BACKEND_ENV)
            or os.getenv("VIDEO_DECODE_BACKEND")
            or DEFAULT_DECODE_BACKEND
        )
        self.input_mode = os.getenv(INPUT_MODE_ENV, DEFAULT_INPUT_MODE).strip().lower()
        if self.input_mode not in SUPPORTED_INPUT_MODES:
            logger.warning(
                "Invalid %s=%r, fallback to %s",
                INPUT_MODE_ENV,
                self.input_mode,
                DEFAULT_INPUT_MODE,
            )
            self.input_mode = DEFAULT_INPUT_MODE
        logger.info(
            "[FrameLoader] effective config: input_mode=%s decode_backend=%s frames_key=%s video_path_key=%s sample_frames=%s",
            self.input_mode,
            self.decode_backend,
            self.frames_key,
            self.video_path_key,
            self.sample_frames,
        )
        self._video_decoder: VideoDecoder | None = None
        self._video_decoder_lock = threading.Lock()
        self._decoder_executor: ThreadPoolExecutor | None = None
        self._decoder_executor_lock = threading.Lock()

    def _get_sample_frames(self) -> int:
        raw = os.getenv("FRAME_SOURCE_SAMPLE_FRAMES")
        if raw is None or raw == "":
            return DEFAULT_SAMPLE_FRAMES
        try:
            value = int(raw)
            if value <= 0:
                raise ValueError
            return value
        except ValueError:
            logger.warning("Invalid FRAME_SOURCE_SAMPLE_FRAMES=%r, using default=%s", raw, DEFAULT_SAMPLE_FRAMES)
            return DEFAULT_SAMPLE_FRAMES

    def load(self, item: dict[str, Any]) -> LoadedFrames:
        if self.input_mode == "frames":
            frame_entries = item.get(self.frames_key, [])
            if not frame_entries:
                logger.warning("No frames found in item with key=%s", self.frames_key)
                return LoadedFrames(frames_rgb=[], frame_indices=[], video_path="")
            frames_rgb = self._load_frame_entries(frame_entries)
            return LoadedFrames(frames_rgb=frames_rgb, frame_indices=list(range(len(frames_rgb))), video_path="")
        
        video_path = item.get(self.video_path_key)
        if not video_path:
            logger.warning("No video_path found in item with key=%s", self.video_path_key)
            return LoadedFrames(frames_rgb=[], frame_indices=[], video_path="")
        
        video_path = str(video_path)
        if not os.path.exists(video_path):
            logger.warning("Video file not found: %s", video_path)
            return LoadedFrames(frames_rgb=[], frame_indices=[], video_path=video_path)
        
        return self._load_video(video_path)

    def load_video(self, video_path: str) -> LoadedFrames:
        if not video_path or not os.path.exists(video_path):
            logger.warning("Video file not found: %s", video_path)
            return LoadedFrames(frames_rgb=[], frame_indices=[], video_path=video_path or "")
        return self._load_video(video_path)

    def _load_video(self, video_path: str) -> LoadedFrames:
        frames_rgb, frame_indices, frames_chw_uint8 = self._decode_video_frames(video_path)
        return LoadedFrames(
            frames_rgb=frames_rgb,
            frame_indices=frame_indices,
            video_path=str(video_path),
            frames_chw_uint8=frames_chw_uint8,
        )

    def _load_frame_entries(self, frame_entries: list[Any]) -> list[np.ndarray]:
        frames_rgb: list[np.ndarray] = []
        for frame_info in frame_entries:
            self._append_loaded_frames(frames_rgb, frame_info)
        return frames_rgb

    def _append_loaded_frames(self, frames_rgb: list[np.ndarray], frame_info: Any) -> None:
        if isinstance(frame_info, dict) and "path" in frame_info:
            frame_path = frame_info["path"]
            if not os.path.exists(frame_path):
                logger.warning("Frame file not found: %s", frame_path)
                return
            with Image.open(frame_path) as img:
                frames_rgb.append(np.array(img.convert("RGB")))

    def _get_video_decoder(self) -> VideoDecoder:
        if self._video_decoder is not None:
            return self._video_decoder
        with self._video_decoder_lock:
            if self._video_decoder is None:
                self._video_decoder = create_video_decoder(backend=self.decode_backend)
                logger.info("Loaded video scorer decoder backend=%s", self.decode_backend)
        return self._video_decoder

    def _decode_video_frames_sync(
        self,
        video_path: str,
    ) -> tuple[list[np.ndarray], list[int], torch.Tensor | None]:
        decoder = self._get_video_decoder()
        return decoder.decode_sampled_frames_with_tensor(video_path, self.sample_frames)

    def _decode_video_frames(
        self,
        video_path: str,
    ) -> tuple[list[np.ndarray], list[int], torch.Tensor | None]:
        return self._decode_video_frames_sync(video_path)

    def close(self) -> None:
        if self._video_decoder is None:
            logger.info("[FrameLoader] close skipped: no decoder initialized")
            return
        decoder_cls = self._video_decoder.__class__.__name__
        logger.info(
            "[FrameLoader] closing decoder backend=%s decoder_cls=%s",
            self.decode_backend,
            decoder_cls,
        )
        close_fn = getattr(self._video_decoder, "close", None)
        if callable(close_fn):
            close_fn()
        self._video_decoder = None
        if self._decoder_executor is not None:
            self._decoder_executor.shutdown(wait=False, cancel_futures=False)
            self._decoder_executor = None
