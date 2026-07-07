from __future__ import annotations

# MUST be first: sets HF_HUB_OFFLINE=1 to prevent network calls
import ascend_inference.offline_setup  # noqa: F401

import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
from transformers import CLIPModel, CLIPProcessor

from ascend_inference.logging import global_logger, setup_global_logger

if global_logger is None:
    setup_global_logger()
    logger = setup_global_logger()
else:
    logger = global_logger

from .frame_loader import LoadedFrames
from .runtime import DEVICE
from .video_scorer import VideoScorer

NATURAL_INIT_RESULT = {
    "score_natural_list": [],
    "score_natural_mean": -1.0,
    "score_natural_std": -1.0,
    "score_natural_min": -1.0,
    "score_natural_max": -1.0,
}


def _sigmoid(x: float) -> float:
    x = np.clip(x, -500, 500)
    return float(1.0 / (1.0 + np.exp(-x)))


class NaturalScorer(VideoScorer):
    _model = None
    _processor = None
    _coef = None
    _intercept = None

    def __init__(self, weights: dict[str, str]) -> None:
        self._device = DEVICE
        self._model_dtype = torch.float32
        self._clip_model_dir = Path(weights["clip_model"]).expanduser()
        self._weights_json_file = Path(weights["classifier_weights"]).expanduser()
        self._check_model_weight()
        self._ensure_loaded()

    def _check_model_weight(self) -> None:
        if not self._clip_model_dir.is_dir():
            raise FileNotFoundError(f"Natural scorer CLIP model dir not found: {self._clip_model_dir}")
        if not self._weights_json_file.is_file():
            raise FileNotFoundError(f"Natural scorer classifier weights not found: {self._weights_json_file}")

    def _ensure_loaded(self) -> None:
        if self.__class__._model is not None:
            return

        with open(self._weights_json_file, "r", encoding="utf-8") as f:
            meta = json.load(f)
        self.__class__._coef = np.array(meta["coef"], dtype=np.float32)
        self.__class__._intercept = np.float32(meta["intercept"])

        model = CLIPModel.from_pretrained(
            str(self._clip_model_dir),
            torch_dtype=self._model_dtype,
        ).to(self._device)
        self.__class__._model = model.eval()
        self.__class__._processor = CLIPProcessor.from_pretrained(
            str(self._clip_model_dir),
            use_fast=False,
        )

        logger.info(
            "Loaded natural scorer model on %s, clip=%s, weights=%s",
            self._device,
            self._clip_model_dir,
            self._weights_json_file,
        )

    def _predict_scores(self, loaded_frames: LoadedFrames) -> list[float]:
        assert self.__class__._model is not None
        assert self.__class__._processor is not None

        pixel_values = self._prepare_processor_pixel_values(
            loaded_frames,
            processor=self.__class__._processor,
            use_pil=True,
            device=self._device,
            dtype=self._model_dtype,
        )
        with torch.no_grad():
            feats = self.__class__._model.get_image_features(pixel_values=pixel_values)

        embeddings = self._extract_embeddings(feats)
        if embeddings.shape[1] != self._coef.shape[0]:
            raise ValueError(
                f"Feature dim mismatch: feature shape={embeddings.shape}, classifier shape={self._coef.shape}"
            )

        norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
        norms = np.clip(norms, 1e-12, None)
        embeddings = embeddings / norms
        logits = embeddings @ self.__class__._coef + self.__class__._intercept
        return [_sigmoid(float(logit)) for logit in logits.tolist()]

    def _extract_embeddings(cls, feats) -> np.ndarray:
        if hasattr(feats, "pooler_output") and feats.pooler_output is not None:
            embeddings = feats.pooler_output
        elif torch.is_tensor(feats):
            embeddings = feats
        elif isinstance(feats, tuple) and feats:
            embeddings = feats[0]
        else:
            raise TypeError(f"Unsupported feature output type: {type(feats)!r}")

        embeddings = embeddings.detach().cpu().float().numpy()
        if embeddings.ndim == 1:
            embeddings = embeddings[None, :]
        if embeddings.ndim != 2:
            raise ValueError(f"Expected 2D image embeddings, got shape {embeddings.shape}")
        return embeddings

    def score_frames(self, loaded_frames: LoadedFrames) -> dict[str, Any]:
        if loaded_frames.is_empty():
            return dict(NATURAL_INIT_RESULT)

        scores = self._predict_scores(loaded_frames)
        if not scores:
            return dict(NATURAL_INIT_RESULT)

        return {
            "score_natural_list": scores,
            "score_natural_mean": float(np.mean(scores)),
            "score_natural_std": float(np.std(scores)),
            "score_natural_min": float(np.min(scores)),
            "score_natural_max": float(np.max(scores)),
        }
