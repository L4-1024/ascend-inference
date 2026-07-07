from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from ultralytics import YOLO
from ultralytics.models.yolo.detect import predict as yolo_detect_predict

from ascend_inference.logging import global_logger, setup_global_logger

if global_logger is None:
    setup_global_logger()
    logger = setup_global_logger()
else:
    logger = global_logger

from .frame_loader import LoadedFrames
from .runtime import DEVICE
from .video_scorer import VideoScorer

DEFAULT_WATERMARK_IMG_SIZE = 1280
DEFAULT_WATERMARK_CONF = 0.35
DEFAULT_WATERMARK_IOU = 0.7
DEFAULT_WATERMARK_MAX_DET = 300
DEFAULT_WATERMARK_MAX_BATCH_FRAMES = 1
DEFAULT_WATERMARK_MAX_NMS = 30_000
DEFAULT_WATERMARK_MAX_TIME_IMG = 0.05

WATERMARK_INIT_RESULT = {
    "watermark_list": [],
    "watermark_area_ratio_sum": -1.0,
}


def _letterbox_rgb_batch_tensor(
    batch_chw_uint8: torch.Tensor,
    imgsz: int,
    device: torch.device,
    dtype: torch.dtype,
) -> tuple[torch.Tensor, list[tuple[float, int, int, int, int]]]:
    if batch_chw_uint8.ndim != 4 or batch_chw_uint8.shape[1] != 3:
        raise ValueError(
            f"Expected uint8 CHW tensor with shape [N,3,H,W], got {tuple(batch_chw_uint8.shape)}"
        )
    h0, w0 = int(batch_chw_uint8.shape[2]), int(batch_chw_uint8.shape[3])
    x = batch_chw_uint8.to(device=device, non_blocking=True).to(dtype=dtype)
    x = x * (1.0 / 255.0)

    ratio = min(float(imgsz) / float(h0), float(imgsz) / float(w0))
    new_w = int(round(w0 * ratio))
    new_h = int(round(h0 * ratio))

    if new_h != h0 or new_w != w0:
        x = F.interpolate(x, size=(new_h, new_w), mode="bilinear", align_corners=False)

    pad_w = imgsz - new_w
    pad_h = imgsz - new_h
    left = pad_w // 2
    right = pad_w - left
    top = pad_h // 2
    bottom = pad_h - top
    if left or right or top or bottom:
        x = F.pad(x, (left, right, top, bottom), value=114.0 / 255.0)

    meta = [(ratio, left, top, w0, h0) for _ in range(int(batch_chw_uint8.shape[0]))]
    return x, meta


def _letterbox_rgb_tensor(
    rgb: np.ndarray,
    imgsz: int,
    device: torch.device,
    dtype: torch.dtype,
) -> tuple[torch.Tensor, float, int, int, int, int]:
    h0, w0 = int(rgb.shape[0]), int(rgb.shape[1])
    x = torch.from_numpy(rgb).permute(2, 0, 1).contiguous().unsqueeze(0)
    x = x.to(device=device, non_blocking=True).to(dtype=dtype)
    x = x * (1.0 / 255.0)

    ratio = min(float(imgsz) / float(h0), float(imgsz) / float(w0))
    new_w = int(round(w0 * ratio))
    new_h = int(round(h0 * ratio))

    if new_h != h0 or new_w != w0:
        x = F.interpolate(x, size=(new_h, new_w), mode="bilinear", align_corners=False)

    pad_w = imgsz - new_w
    pad_h = imgsz - new_h
    left = pad_w // 2
    right = pad_w - left
    top = pad_h // 2
    bottom = pad_h - top
    if left or right or top or bottom:
        x = F.pad(x, (left, right, top, bottom), value=114.0 / 255.0)

    return x, ratio, left, top, w0, h0


def _scale_boxes_back(
    det: torch.Tensor,
    ratio: float,
    pad_left: int,
    pad_top: int,
    w0: int,
    h0: int,
) -> torch.Tensor:
    det = det.clone()
    det[:, [0, 2]] -= float(pad_left)
    det[:, [1, 3]] -= float(pad_top)
    det[:, :4] /= float(ratio)
    det[:, [0, 2]] = det[:, [0, 2]].clamp_(0, float(w0))
    det[:, [1, 3]] = det[:, [1, 3]].clamp_(0, float(h0))
    return det


def _frame_dimensions(loaded_frames: LoadedFrames) -> tuple[int, int, int]:
    if loaded_frames.frames_chw_uint8 is not None:
        shape = loaded_frames.frames_chw_uint8.shape
        return int(shape[0]), int(shape[3]), int(shape[2])
    if loaded_frames.frames_rgb:
        frame = loaded_frames.frames_rgb[0]
        return len(loaded_frames.frames_rgb), int(frame.shape[1]), int(frame.shape[0])
    return 0, 0, 0


def calculate_watermark_area_ratio_sum(
    watermark_list: list[dict[str, Any]],
    *,
    frame_count: int,
    frame_width: int,
    frame_height: int,
) -> float:
    total_pixel_area = float(frame_count * frame_width * frame_height)
    if total_pixel_area <= 0.0:
        return -1.0

    watermark_area = 0.0
    for frame_entry in watermark_list:
        detections = frame_entry.get("detections", [])
        if not isinstance(detections, list):
            continue
        for detection in detections:
            if not isinstance(detection, dict):
                continue
            xyxy = detection.get("xyxy")
            if not isinstance(xyxy, (list, tuple)) or len(xyxy) < 4:
                continue
            try:
                x1, y1, x2, y2 = (float(value) for value in xyxy[:4])
            except (TypeError, ValueError):
                continue
            width = max(0.0, x2 - x1)
            height = max(0.0, y2 - y1)
            watermark_area += width * height

    return float(watermark_area / total_pixel_area)


class WatermarkScorer(VideoScorer):
    _yolo = None
    _model = None
    _dtype = None

    def __init__(
        self,
        weights: dict[str, str],
        imgsz: int = DEFAULT_WATERMARK_IMG_SIZE,
        conf: float = DEFAULT_WATERMARK_CONF,
        iou: float = DEFAULT_WATERMARK_IOU,
        max_det: int = DEFAULT_WATERMARK_MAX_DET,
        max_batch_frames: int = DEFAULT_WATERMARK_MAX_BATCH_FRAMES,
        max_nms: int = DEFAULT_WATERMARK_MAX_NMS,
        max_time_img: float = DEFAULT_WATERMARK_MAX_TIME_IMG,
    ) -> None:
        self._device = DEVICE
        self._imgsz = imgsz
        self._conf = conf
        self._iou = iou
        self._max_det = max_det
        self._max_batch_frames = max_batch_frames
        self._max_nms = max_nms
        self._max_time_img = max_time_img
        self._profile_enabled = bool(os.getenv("VIDEO_SCORER_WATERMARK_PROFILE", ""))
        self._yolo_model_path = Path(weights["yolo_model"]).expanduser()
        self._check_model_weight()
        self._ensure_loaded()

    def _check_model_weight(self) -> None:
        if not self._yolo_model_path.is_file():
            raise FileNotFoundError(f"Watermark YOLO model not found: {self._yolo_model_path}")

    def _ensure_loaded(self) -> None:
        if self.__class__._yolo is not None:
            return

        yolo = YOLO(str(self._yolo_model_path))
        model = yolo.model
        model_dtype = torch.float32
        model = model.to(device=self._device, dtype=model_dtype).eval()

        self.__class__._yolo = yolo
        self.__class__._model = model
        self.__class__._dtype = model_dtype

        logger.info(
            "Loaded watermark scorer model on %s, yolo=%s",
            self._device,
            self._yolo_model_path,
        )

    def _detect_frames(self, loaded_frames: LoadedFrames) -> list[list[dict[str, Any]]]:
        assert self.__class__._yolo is not None
        assert self.__class__._model is not None
        assert self.__class__._dtype is not None

        if loaded_frames.frames_chw_uint8 is not None:
            pixel_values, batch_meta = _letterbox_rgb_batch_tensor(
                loaded_frames.frames_chw_uint8,
                self._imgsz,
                self._device,
                self.__class__._dtype,
            )
        else:
            batch_inputs: list[torch.Tensor] = []
            batch_meta: list[tuple[float, int, int, int, int]] = []
            for frame in loaded_frames.frames_rgb:
                inp, ratio, left, top, w0, h0 = _letterbox_rgb_tensor(
                    frame,
                    self._imgsz,
                    self._device,
                    self.__class__._dtype,
                )
                batch_inputs.append(inp)
                batch_meta.append((ratio, left, top, w0, h0))
            pixel_values = torch.cat(batch_inputs, dim=0)

        preprocess_started_at = time.perf_counter()
        preprocess_elapsed = preprocess_started_at - preprocess_started_at
        infer_total = 0.0
        nms_total = 0.0

        with torch.inference_mode():
            det_list: list[torch.Tensor] = []
            preprocess_elapsed = time.perf_counter() - preprocess_started_at
            for start in range(0, int(pixel_values.shape[0]), self._max_batch_frames):
                end = min(start + self._max_batch_frames, int(pixel_values.shape[0]))
                infer_started_at = time.perf_counter()
                pred = self.__class__._model(pixel_values[start:end])
                infer_total += time.perf_counter() - infer_started_at
                if isinstance(pred, (tuple, list)):
                    pred = pred[0]
                nms_started_at = time.perf_counter()
                det_list.extend(
                    yolo_detect_predict.nms.non_max_suppression(
                        prediction=pred,
                        conf_thres=self._conf,
                        iou_thres=self._iou,
                        max_det=self._max_det,
                        max_nms=self._max_nms,
                        max_time_img=self._max_time_img,
                        nc=len(self.__class__._yolo.names),
                    )
                )
                nms_total += time.perf_counter() - nms_started_at

        if self._profile_enabled:
            logger.info(
                "Watermark profile: frames=%s preprocess_ms=%.2f infer_ms=%.2f nms_ms=%.2f",
                int(pixel_values.shape[0]),
                preprocess_elapsed * 1000.0,
                infer_total * 1000.0,
                nms_total * 1000.0,
            )

        results: list[list[dict[str, Any]]] = []
        names = self.__class__._yolo.names
        for det, meta in zip(det_list, batch_meta, strict=False):
            if det is None or det.shape[0] == 0:
                results.append([])
                continue

            ratio, pad_left, pad_top, w0, h0 = meta
            det = _scale_boxes_back(det, ratio, pad_left, pad_top, w0, h0)
            det_cpu = det.detach().float().cpu()

            records: list[dict[str, Any]] = []
            for row in det_cpu:
                x1, y1, x2, y2, conf_val, cls_id = row.tolist()
                cls_i = int(cls_id)
                label = names.get(cls_i, str(cls_i)) if isinstance(names, dict) else str(names[cls_i])
                records.append(
                    {
                        "label": label,
                        "class_id": cls_i,
                        "conf": float(conf_val),
                        "xyxy": [float(x1), float(y1), float(x2), float(y2)],
                    }
                )
            results.append(records)

        return results

    def score_frames(self, loaded_frames: LoadedFrames) -> dict[str, Any]:
        if loaded_frames.is_empty():
            return dict(WATERMARK_INIT_RESULT)

        detections_by_frame = self._detect_frames(loaded_frames)
        watermark_list = []
        for frame_index, detections in zip(loaded_frames.frame_indices, detections_by_frame, strict=False):
            if detections:
                watermark_list.append(
                    {
                        "frame_index": int(frame_index),
                        "detections": detections,
                    }
                )
        frame_count, frame_width, frame_height = _frame_dimensions(loaded_frames)
        return {
            "watermark_list": watermark_list,
            "watermark_area_ratio_sum": calculate_watermark_area_ratio_sum(
                watermark_list,
                frame_count=frame_count,
                frame_width=frame_width,
                frame_height=frame_height,
            ),
        }
