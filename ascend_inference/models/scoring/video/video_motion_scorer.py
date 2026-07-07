from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Any

import cv2 as cv
import numpy as np
import torch

from ascend_inference.logging import global_logger, setup_global_logger

if global_logger is None:
    setup_global_logger()
    logger = setup_global_logger()
else:
    logger = global_logger

from .frame_loader import LoadedFrames
from .runtime import DEVICE
from .video_scorer import VideoScorer

DEFAULT_MOTION_MODEL_NAME = "sea_raft_s"
DEFAULT_MOTION_CHECKPOINT = "sintel"
DEFAULT_MOTION_BATCH_SIZE = 8
DEFAULT_MOTION_DTYPE = "fp32"

TARGET_FPS = 4.0
MAX_FRAMES: int | None = None
RESIZE_SHORT = 480

MOTION_INIT_RESULT = {
    "score_motion_list": [],
    "score_motion_mean": -1.0,
    "score_motion_std": -1.0,
    "score_motion_min": -1.0,
    "score_motion_max": -1.0,
}


def _resolve_checkpoint_path(weights: dict[str, str]) -> str:
    if "checkpoint_file" in weights:
        path = Path(weights["checkpoint_file"]).expanduser()
        if path.is_file():
            return str(path.resolve())
        raise FileNotFoundError(f"Motion checkpoint file not found: {path}")

    if "checkpoint_dir" in weights:
        base = Path(weights["checkpoint_dir"]).expanduser()
        model_name = weights.get("model_name", DEFAULT_MOTION_MODEL_NAME)
        checkpoint = weights.get("checkpoint", DEFAULT_MOTION_CHECKPOINT)
        filename = f"{model_name}-{checkpoint}.ckpt"
        candidate = base / filename
        if candidate.is_file():
            return str(candidate.resolve())
        matches = sorted(base.glob(f"{model_name}-{checkpoint}*.ckpt"))
        for match in matches:
            if match.is_file():
                return str(match.resolve())
        raise FileNotFoundError(f"Motion checkpoint not found in {base}")

    raise ValueError("Motion weights must contain 'checkpoint_file' or 'checkpoint_dir'")


def _frames_to_device(frames_bgr_chw: torch.Tensor, device: torch.device, use_fp16: bool) -> torch.Tensor:
    tensor = frames_bgr_chw.to(device).float().div_(255.0)
    if use_fp16:
        tensor = tensor.half()
    return tensor.contiguous()


def _bgr_list_to_tensor(frames_bgr: list[np.ndarray]) -> torch.Tensor:
    batch = np.stack(frames_bgr, axis=0)
    return torch.from_numpy(np.ascontiguousarray(batch.transpose(0, 3, 1, 2))).contiguous()


@torch.no_grad()
def _score_motion_pairs(
    model: torch.nn.Module,
    frames_tensor: torch.Tensor,
    batch_size: int,
) -> list[float]:
    pair_count = int(frames_tensor.shape[0]) - 1
    if pair_count <= 0:
        return []

    scores: list[float] = []
    frames1 = frames_tensor[:-1]
    frames2 = frames_tensor[1:]
    for start in range(0, pair_count, batch_size):
        end = min(start + batch_size, pair_count)
        images = torch.stack([frames1[start:end], frames2[start:end]], dim=1).contiguous()
        flows = model({"images": images})["flows"].float()
        if flows.dim() == 5:
            flows = flows[:, 0]

        magnitude = torch.norm(flows, dim=1)
        flat = magnitude.view(magnitude.shape[0], -1)
        topk_count = max(1, int(flat.shape[1] * 0.05))
        batch_scores = flat.topk(topk_count, dim=1).values.mean(dim=1)
        scores.extend(float(value) for value in batch_scores.detach().cpu().tolist())
    return scores


def _resize_frames(frames: list[np.ndarray], short_side: int) -> list[np.ndarray]:
    if not frames:
        return frames
    height, width = frames[0].shape[:2]
    min_side = min(height, width)
    if min_side <= short_side:
        return frames
    scale = short_side / min_side
    resized_height = int(height * scale + 0.5)
    resized_width = int(width * scale + 0.5)
    return [cv.resize(frame, (resized_width, resized_height), interpolation=cv.INTER_AREA) for frame in frames]


def _decode_video_for_motion(video_path: str) -> list[np.ndarray]:
    cap = cv.VideoCapture(video_path)
    if not cap.isOpened():
        raise OSError(f"Cannot open video: {video_path}")

    native_fps = cap.get(cv.CAP_PROP_FPS)
    if native_fps <= 0:
        native_fps = 24.0
    interval = max(1, round(native_fps / TARGET_FPS)) if TARGET_FPS > 0 else 1

    frames: list[np.ndarray] = []
    frame_index = 0
    try:
        while True:
            if frame_index % interval == 0:
                ok, frame_bgr = cap.read()
                if not ok:
                    break
                frames.append(frame_bgr)
                if MAX_FRAMES is not None and len(frames) >= MAX_FRAMES:
                    break
            else:
                if not cap.grab():
                    break
            frame_index += 1
    finally:
        cap.release()

    if RESIZE_SHORT is not None and frames:
        frames = _resize_frames(frames, RESIZE_SHORT)

    return frames


def _stats_result(scores: list[float]) -> dict[str, Any]:
    rounded_scores = [round(score, 4) for score in scores]
    if not rounded_scores:
        return dict(MOTION_INIT_RESULT)
    return {
        "score_motion_list": [float(score) for score in rounded_scores],
        "score_motion_mean": float(np.mean(rounded_scores)),
        "score_motion_std": float(np.std(rounded_scores)),
        "score_motion_min": float(np.min(rounded_scores)),
        "score_motion_max": float(np.max(rounded_scores)),
    }


class MotionScorer(VideoScorer):
    _cache: dict[tuple[str, str, str, str], tuple[torch.nn.Module, float]] = {}

    def __init__(self, weights: dict[str, str]) -> None:
        self._device = DEVICE
        self._model_name = weights.get("model_name", DEFAULT_MOTION_MODEL_NAME)
        self._checkpoint = weights.get("checkpoint", DEFAULT_MOTION_CHECKPOINT)
        self._batch_size = max(1, int(weights.get("batch_size", DEFAULT_MOTION_BATCH_SIZE)))
        self._dtype = weights.get("dtype", DEFAULT_MOTION_DTYPE)
        self._use_fp16 = self._dtype == "fp16" and self._device.type in {"cuda", "npu"}
        self._checkpoint_path = _resolve_checkpoint_path(weights)
        self._model, self._load_time = self._get_or_load()

    def _get_or_load(self) -> tuple[torch.nn.Module, float]:
        cache_key = (self._model_name, self._checkpoint_path, str(self._device), self._dtype)
        if cache_key in self.__class__._cache:
            return self.__class__._cache[cache_key]

        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
        import ptlflow

        start = time.perf_counter()
        model = ptlflow.get_model(self._model_name, ckpt_path=self._checkpoint_path)
        model = model.eval().to(self._device)
        if self._use_fp16:
            model = model.half()
        load_time = time.perf_counter() - start
        self.__class__._cache[cache_key] = (model, load_time)
        logger.info(
            "Loaded motion scorer model on %s, model=%s, checkpoint=%s, dtype=%s, batch_size=%s",
            self._device,
            self._model_name,
            self._checkpoint_path,
            self._dtype,
            self._batch_size,
        )
        return self.__class__._cache[cache_key]

    def score_video(self, video_path: str) -> dict[str, Any]:
        if not video_path or not os.path.exists(video_path):
            logger.warning("Motion score skipped, video path not found: %s", video_path)
            return dict(MOTION_INIT_RESULT)

        frames_bgr = _decode_video_for_motion(video_path)
        if len(frames_bgr) < 2:
            return dict(MOTION_INIT_RESULT)
        frames_tensor = _bgr_list_to_tensor(frames_bgr)
        frames_tensor = _frames_to_device(frames_tensor, self._device, self._use_fp16)
        scores = _score_motion_pairs(self._model, frames_tensor, self._batch_size)
        return _stats_result(scores)

    def score_frames(self, loaded_frames: LoadedFrames) -> dict[str, Any]:
        return self.score_video(loaded_frames.video_path)
