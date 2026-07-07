from __future__ import annotations

import cv2
import numpy as np
import torch

from ascend_inference.logging import global_logger, setup_global_logger

if global_logger is None:
    setup_global_logger()
    logger = setup_global_logger()
else:
    logger = global_logger

from .video_decoder import VideoDecoder, uniform_frame_indices


class VideoDecoderOpenCV(VideoDecoder):
    def __init__(self) -> None:
        logger.info("Initialized VideoDecoderOpenCV")

    def decode_sampled_frames(
        self,
        video_path: str,
        sample_frames: int,
    ) -> tuple[list[np.ndarray], list[int]]:
        frames, frame_indices, _ = self.decode_sampled_frames_with_tensor(video_path, sample_frames)
        return frames, frame_indices

    def decode_sampled_frames_with_tensor(
        self,
        video_path: str,
        sample_frames: int,
    ) -> tuple[list[np.ndarray], list[int], torch.Tensor | None]:
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise RuntimeError(f"Cannot open video: {video_path}")
        try:
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            if total_frames <= 0:
                raise RuntimeError(f"Cannot get frame count: {video_path}")

            targets = uniform_frame_indices(total_frames, sample_frames)
            frames: list[np.ndarray] = []
            selected_indices: list[int] = []
            current = 0
            for target in targets:
                while current < target:
                    if not cap.grab():
                        break
                    current += 1
                if current != target:
                    break
                ok, frame_bgr = cap.read()
                if not ok or frame_bgr is None:
                    break
                frames.append(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
                selected_indices.append(int(target))
                current += 1
            return frames, selected_indices, None
        finally:
            cap.release()

    def close(self) -> None:
        pass
