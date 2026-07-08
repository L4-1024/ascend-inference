"""Imaging quality scorer using MUSIQ (pyiqa).

Evaluates technical imaging quality using MUSIQ model.
This complements the existing LIQE-based image_quality scorer.

Based on VBench's imaging_quality dimension.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torchvision import transforms

from ascend_inference.logging import global_logger, setup_global_logger

# 添加 thirdparty/IQA-PyTorch 到 sys.path，优先使用 vendored pyiqa
_pyiqa_dir = Path(__file__).parent.parent.parent.parent / "thirdparty" / "IQA-PyTorch"
if _pyiqa_dir.exists() and str(_pyiqa_dir) not in sys.path:
    sys.path.insert(0, str(_pyiqa_dir))

if global_logger is None:
    setup_global_logger()
    logger = setup_global_logger()
else:
    logger = global_logger

from .frame_loader import LoadedFrames
from .runtime import DEVICE
from .video_scorer import VideoScorer

IMAGING_QUALITY_INIT_RESULT = {
    "imaging_quality_musiq": -1.0,
}


def _transform(images: torch.Tensor, mode: str = 'shorter') -> torch.Tensor:
    """Transform images for MUSIQ evaluation."""
    if mode.startswith('shorter'):
        _, _, h, w = images.size()
        if min(h, w) > 512:
            scale = 512.0 / min(h, w)
            images = transforms.Resize(size=(int(scale * h), int(scale * w)), antialias=False)(images)
            if mode == 'shorter_centercrop':
                images = transforms.CenterCrop(512)(images)
    elif mode == 'longer':
        _, _, h, w = images.size()
        if max(h, w) > 512:
            scale = 512.0 / max(h, w)
            images = transforms.Resize(size=(int(scale * h), int(scale * w)), antialias=False)(images)
    elif mode == 'None':
        return images / 255.0
    
    return images / 255.0


class ImagingQualityMUSIQScorer(VideoScorer):
    """Imaging quality scorer using MUSIQ model from pyiqa.
    
    Evaluates technical quality of video frames.
    """

    _model = None

    def __init__(self, weights: dict[str, str]) -> None:
        self._device = DEVICE
        self._weights = weights
        self._check_weights()
        self._ensure_loaded()

    def _check_weights(self) -> None:
        musiq_path = self._weights.get("musiq_model", "")
        if musiq_path and not os.path.exists(musiq_path):
            logger.warning(f"MUSIQ model not found: {musiq_path}")

    def _ensure_loaded(self) -> None:
        if self.__class__._model is not None:
            return

        try:
            from pyiqa.archs.musiq_arch import MUSIQ
            
            musiq_path = self._weights.get("musiq_model", "")
            
            if musiq_path and os.path.exists(musiq_path):
                self.__class__._model = MUSIQ(pretrained_model_path=musiq_path)
            else:
                self.__class__._model = MUSIQ()
            
            self.__class__._model = self.__class__._model.to(self._device)
            self.__class__._model.training = False
            self.__class__._model.eval()
            
            logger.info(f"Loaded MUSIQ model on {self._device}")
            
        except ImportError as e:
            logger.warning(f"pyiqa import failed: {e}, using fallback")
            self.__class__._model = "fallback"
        except Exception as e:
            logger.error(f"Failed to load MUSIQ model: {e}")
            import traceback
            logger.error(traceback.format_exc())
            self.__class__._model = "fallback"

    def _predict_scores(self, loaded_frames: LoadedFrames) -> float:
        """Compute average imaging quality score."""
        if self.__class__._model == "fallback":
            return 0.5
        
        frames_tensor = loaded_frames.as_float_tensor(device=self._device)
        frames_tensor = _transform(frames_tensor, mode='longer')
        
        scores = []
        with torch.no_grad():
            for i in range(frames_tensor.shape[0]):
                frame = frames_tensor[i].unsqueeze(0)
                score = self.__class__._model(frame)
                scores.append(float(score))
        
        avg_score = np.mean(scores) / 100.0 if scores else 0.0
        return avg_score

    def score_frames(self, loaded_frames: LoadedFrames) -> dict[str, Any]:
        if loaded_frames.is_empty():
            return dict(IMAGING_QUALITY_INIT_RESULT)
        
        try:
            score = self._predict_scores(loaded_frames)
            return {"imaging_quality_musiq": round(score, 4)}
        except Exception as e:
            logger.error(f"Imaging quality MUSIQ scoring failed: {e}")
            import traceback
            logger.error(traceback.format_exc())
            return dict(IMAGING_QUALITY_INIT_RESULT)
