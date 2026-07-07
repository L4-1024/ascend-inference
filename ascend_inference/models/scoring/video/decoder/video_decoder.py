from __future__ import annotations

import os
from abc import ABC, abstractmethod

import numpy as np
import torch

DEFAULT_DECODE_BACKEND = "opencv"
PRIMARY_DECODE_BACKEND_ENV = "VIDEO_DECODE_BACKEND"


class VideoDecoder(ABC):
    @abstractmethod
    def decode_sampled_frames(
        self,
        video_path: str,
        sample_frames: int,
    ) -> tuple[list[np.ndarray], list[int]]:
        raise NotImplementedError

    def decode_sampled_frames_with_tensor(
        self,
        video_path: str,
        sample_frames: int,
    ) -> tuple[list[np.ndarray], list[int], torch.Tensor | None]:
        frames, frame_indices = self.decode_sampled_frames(video_path, sample_frames)
        return frames, frame_indices, None


def uniform_frame_indices(total_frames: int, sample_n: int) -> list[int]:
    sample_n = max(1, min(sample_n, total_frames))
    if sample_n == 1:
        return [0]
    indices = np.linspace(0, total_frames - 1, num=sample_n)
    return np.round(indices).astype(int).tolist()


def create_video_decoder(
    backend: str | None = None,
    device_id: int | None = None,
) -> VideoDecoder:
    env_backend = os.getenv(PRIMARY_DECODE_BACKEND_ENV)
    requested = (backend if backend is not None else env_backend if env_backend is not None else DEFAULT_DECODE_BACKEND)
    requested = requested.strip().lower()
    if requested == "opencv":
        from .opencv_decoder import VideoDecoderOpenCV
        return VideoDecoderOpenCV()
    raise ValueError(f"Unsupported video decode backend: {requested}")
