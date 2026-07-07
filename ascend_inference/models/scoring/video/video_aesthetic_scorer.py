from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch

from aesthetic_predictor_v2_5 import convert_v2_5_from_siglip

from ascend_inference.logging import global_logger, setup_global_logger

if global_logger is None:
    setup_global_logger()
    logger = setup_global_logger()
else:
    logger = global_logger

from .frame_loader import LoadedFrames
from .runtime import DEVICE
from .video_scorer import VideoScorer

AESTHETIC_INIT_RESULT = {
    "score_aes_list": [],
    "score_aes_mean": -1.0,
    "score_aes_std": -1.0,
    "score_aes_min": -1.0,
    "score_aes_max": -1.0,
}


class AestheticScorerV25(VideoScorer):
    _model = None
    _processor = None

    def __init__(self, weights: dict[str, str]) -> None:
        self._device = DEVICE
        self._predictor_path = Path(weights["predictor"]).expanduser()
        self._siglip_dir = Path(weights["siglip"]).expanduser()
        self._check_model_weight()
        self._ensure_loaded()

    def _check_model_weight(self) -> None:
        predictor_path = self._resolve_predictor_weights_path(self._predictor_path)
        if not predictor_path.is_file():
            raise FileNotFoundError(f"Aesthetic predictor weight not found: {predictor_path}")
        if not self._siglip_dir.is_dir():
            raise FileNotFoundError(f"Aesthetic SigLIP model dir not found: {self._siglip_dir}")

    def _resolve_predictor_weights_path(self, raw_path: Path) -> Path:
        expanded_path = raw_path.expanduser()
        if expanded_path.is_file():
            return expanded_path

        candidate_names = (
            "aesthetic_predictor_v2_5.pth",
            "model.pth",
            "pytorch_model.bin",
        )
        if expanded_path.is_dir():
            for name in candidate_names:
                candidate = expanded_path / name
                if candidate.is_file():
                    return candidate
            for name in candidate_names:
                matches = sorted(expanded_path.rglob(name))
                for match in matches:
                    if match.is_file():
                        return match
        return expanded_path

    def _ensure_loaded(self) -> None:
        if self.__class__._model is not None:
            return

        predictor_path = self._resolve_predictor_weights_path(self._predictor_path)
        model, processor = convert_v2_5_from_siglip(
            predictor_name_or_path=str(predictor_path),
            encoder_model_name=str(self._siglip_dir),
            low_cpu_mem_usage=True,
            trust_remote_code=True,
            local_files_only=True,
        )

        model_dtype = torch.float32
        self.__class__._model = model.to(device=self._device, dtype=model_dtype).eval()
        self.__class__._processor = processor

        logger.info(
            "Loaded aesthetic scorer model on %s, predictor=%s, siglip=%s",
            self._device,
            predictor_path,
            self._siglip_dir,
        )

    def _predict_scores(self, loaded_frames: LoadedFrames) -> list[float]:
        assert self.__class__._model is not None
        assert self.__class__._processor is not None

        pixel_values = self._prepare_processor_pixel_values(
            loaded_frames,
            processor=self.__class__._processor,
            use_pil=True,
            device=self._device,
            dtype=next(self.__class__._model.parameters()).dtype,
        )
        logits = self.__class__._model(pixel_values).logits.squeeze(-1)
        return logits.float().detach().cpu().view(-1).tolist()

    def score_frames(self, loaded_frames: LoadedFrames) -> dict[str, Any]:
        if loaded_frames.is_empty():
            return dict(AESTHETIC_INIT_RESULT)

        scores: list[float] = []
        with torch.no_grad():
            scores = self._predict_scores(loaded_frames)

        if not scores:
            return dict(AESTHETIC_INIT_RESULT)

        return {
            "score_aes_list": scores,
            "score_aes_mean": float(np.mean(scores)),
            "score_aes_std": float(np.std(scores)),
            "score_aes_min": float(np.min(scores)),
            "score_aes_max": float(np.max(scores)),
        }
