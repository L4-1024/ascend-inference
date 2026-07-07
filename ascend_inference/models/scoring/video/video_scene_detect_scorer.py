from __future__ import annotations

import importlib.util
import logging
import sys
from pathlib import Path
from typing import Any

import numpy as np
from scenedetect import ContentDetector, SceneManager, open_video
from scenedetect.scene_detector import FlashFilter

from ascend_inference.logging import global_logger, setup_global_logger

if global_logger is None:
    setup_global_logger()
    logger = setup_global_logger()
else:
    logger = global_logger

from .runtime import DEVICE


def _suppress_scene_detect_logs() -> None:
    for logger_name in ("pyscenedetect", "scenedetect"):
        scene_logger = logging.getLogger(logger_name)
        scene_logger.setLevel(logging.CRITICAL + 1)
        scene_logger.propagate = False
        scene_logger.disabled = True


PYSCENEDETECT_THRESHOLD = 20.0
PYSCENEDETECT_MIN_SCENE_LEN = 3
TRANSNET_THRESHOLD = 0.3
TRANSNET_MIN_SCENE_LEN = 3
TRANSNET_FILTER_MODE = "merge"
TRANSNET_PREDICTION_MODE = "single"

_suppress_scene_detect_logs()

SCENE_DETECT_INIT_RESULT = {
    "pyscenedetect_scene_list": [],
    "pyscenedetect_scene_count": -1,
    "transnet_scene_list": [],
    "transnet_scene_count": -1,
}


def _load_module_from_path(module_name: str, module_path: Path) -> Any:
    existing_module = sys.modules.get(module_name)
    if existing_module is not None:
        return existing_module

    spec = importlib.util.spec_from_file_location(module_name, module_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load module {module_name!r} from {module_path}")

    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def _load_transnet_runtime(transnet_filter_dir: Path) -> tuple[Any, Any]:
    _load_module_from_path("transnetv2_pytorch", transnet_filter_dir / "transnetv2_pytorch.py")
    transnet_filter = _load_module_from_path("transnet_filter", transnet_filter_dir / "transnet_filter.py")
    return transnet_filter.TransNetV2Runner, transnet_filter.select_predictions


def _scene_timecode_to_frame(timecode: Any) -> int:
    return int(timecode.get_frames())


def _close_video_stream(video: Any) -> None:
    for attr_name in ("_container", "_io"):
        handle = getattr(video, attr_name, None)
        close = getattr(handle, "close", None)
        if callable(close):
            close()


def _detect_pyscenedetect(video_path: str) -> list[list[int]]:
    _suppress_scene_detect_logs()
    video = open_video(video_path, backend="pyav")
    try:
        scene_manager = SceneManager()
        scene_manager.add_detector(
            ContentDetector(
                threshold=PYSCENEDETECT_THRESHOLD,
                min_scene_len=PYSCENEDETECT_MIN_SCENE_LEN,
            )
        )
        _suppress_scene_detect_logs()
        scene_manager.detect_scenes(video=video)
        return [
            [_scene_timecode_to_frame(start), _scene_timecode_to_frame(end)]
            for start, end in scene_manager.get_scene_list(start_in_scene=True)
        ]
    finally:
        _close_video_stream(video)


def _predictions_to_cut_frames(predictions: Any, threshold: float) -> list[int]:
    binary_predictions = (np.asarray(predictions).reshape(-1) > threshold).astype(np.uint8)
    cut_frames: list[int] = []
    prev = 0
    for frame_idx, current in enumerate(binary_predictions):
        if prev == 0 and current == 1 and frame_idx > 0:
            cut_frames.append(int(frame_idx))
        prev = int(current)
    return cut_frames


def _filter_cut_frames(cut_frames: list[int]) -> list[int]:
    mode = FlashFilter.Mode.MERGE if TRANSNET_FILTER_MODE == "merge" else FlashFilter.Mode.SUPPRESS
    flash_filter = FlashFilter(mode=mode, length=TRANSNET_MIN_SCENE_LEN)
    filtered_cut_frames: list[int] = []
    for cut_frame in cut_frames:
        filtered_cut_frames.extend(flash_filter.filter(int(cut_frame), True))
    return [int(cut_frame) for cut_frame in filtered_cut_frames]


def _cut_frames_to_scene_list(cut_frames: list[int], total_frames: int) -> list[list[int]]:
    filtered_cut_frames = sorted(
        {
            int(cut_frame)
            for cut_frame in cut_frames
            if 0 < int(cut_frame) < int(total_frames)
        }
    )
    boundaries = [0] + filtered_cut_frames + [int(total_frames)]
    return [[boundaries[idx], boundaries[idx + 1]] for idx in range(len(boundaries) - 1)]


def _detect_transnet(video_path: str, runner: Any, select_predictions: Any) -> list[list[int]]:
    _, single_frame_predictions, all_frame_predictions = runner.predict_video(video_path)
    predictions = select_predictions(
        single_frame_predictions,
        all_frame_predictions,
        TRANSNET_PREDICTION_MODE,
    )
    cut_frames = _predictions_to_cut_frames(predictions, TRANSNET_THRESHOLD)
    return _cut_frames_to_scene_list(_filter_cut_frames(cut_frames), len(predictions))


def _normalize_scene_list(value: Any) -> list[dict[str, int]]:
    if not isinstance(value, list):
        return []

    scenes: list[dict[str, int]] = []
    for entry in value:
        if isinstance(entry, dict):
            start = entry.get("start_frame")
            end = entry.get("end_frame")
        elif isinstance(entry, (list, tuple)) and len(entry) >= 2:
            start, end = entry[0], entry[1]
        else:
            continue

        try:
            scenes.append({"start_frame": int(start), "end_frame": int(end)})
        except (TypeError, ValueError):
            continue
    return scenes


class SceneDetectScorer:
    def __init__(self, weights: dict[str, str], device: str | None = None) -> None:
        _suppress_scene_detect_logs()
        self._device = device or str(DEVICE)
        self._transnet_weights_path = Path(weights["transnet_weights"]).expanduser()
        self._transnet_filter_dir = self._transnet_weights_path.parent
        if not self._transnet_weights_path.is_file():
            raise FileNotFoundError(f"TransNet weights not found: {self._transnet_weights_path}")
        runner_cls, _ = _load_transnet_runtime(self._transnet_filter_dir)
        self._transnet_runner = runner_cls(
            weights_path=self._transnet_weights_path,
            device=self._device,
        )
        _, self._select_predictions = _load_transnet_runtime(self._transnet_filter_dir)
        logger.info("Loaded scene detect scorer on %s", self._device)

    def score_video(self, video_path: str) -> dict[str, Any]:
        if not video_path:
            return dict(SCENE_DETECT_INIT_RESULT)

        _suppress_scene_detect_logs()
        resolved_video_path = str(Path(video_path).expanduser().resolve())
        pyscenedetect_scene_list = _normalize_scene_list(_detect_pyscenedetect(resolved_video_path))
        transnet_scene_list = _normalize_scene_list(
            _detect_transnet(resolved_video_path, self._transnet_runner, self._select_predictions)
        )
        return {
            "pyscenedetect_scene_list": pyscenedetect_scene_list,
            "pyscenedetect_scene_count": len(pyscenedetect_scene_list),
            "transnet_scene_list": transnet_scene_list,
            "transnet_scene_count": len(transnet_scene_list),
        }

    def score(self, input_file: str, weights: dict[str, str] | None = None, **kwargs) -> dict[str, Any]:
        """Score interface expected by the scoring runner."""
        return self.score_video(input_file)
