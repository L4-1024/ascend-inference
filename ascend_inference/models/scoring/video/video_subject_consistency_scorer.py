"""Subject consistency scorer using DINO ViT-B/16.

Evaluates temporal subject consistency by computing DINO feature similarity
between consecutive frames and the first frame.

Based on VBench's subject_consistency dimension.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torchvision import transforms

from ascend_inference.logging import global_logger, setup_global_logger

if global_logger is None:
    setup_global_logger()
    logger = setup_global_logger()
else:
    logger = global_logger

from .frame_loader import LoadedFrames
from .runtime import DEVICE
from .video_scorer import VideoScorer

SUBJECT_CONSISTENCY_INIT_RESULT = {
    "subject_consistency": -1.0,
}

_THIRDPARTY_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                               "thirdparty")


def dino_transform(n_px: int):
    return transforms.Compose([
        transforms.Resize(size=n_px, antialias=False),
        transforms.Lambda(lambda x: x.float().div(255.0)),
        transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
    ])


class SubjectConsistencyScorer(VideoScorer):
    """Subject consistency scorer using DINO ViT-B/16.
    
    Evaluates how consistent the main subject is across video frames
    by computing DINO feature similarity.
    """

    _model = None

    def __init__(self, weights: dict[str, str]) -> None:
        self._device = DEVICE
        self._weights = weights
        self._check_weights()
        self._ensure_loaded()

    def _check_weights(self) -> None:
        dino_path = self._weights.get("dino_model", "")
        if dino_path and not os.path.exists(dino_path):
            logger.warning(f"DINO model not found: {dino_path}")

    def _ensure_loaded(self) -> None:
        if self.__class__._model is not None:
            return

        try:
            dino_path = self._weights.get("dino_model", "")
            
            # Try loading from local path first
            if dino_path and os.path.exists(dino_path):
                self.__class__._model = torch.hub.load(
                    repo_or_dir='facebookresearch/dino:main',
                    model='dino_vitb16',
                    source='github',
                    pretrained=False
                )
                state_dict = torch.load(dino_path, map_location="cpu")
                self.__class__._model.load_state_dict(state_dict)
            else:
                # Load from torch hub (requires network on first run)
                self.__class__._model = torch.hub.load(
                    repo_or_dir='facebookresearch/dino:main',
                    model='dino_vitb16',
                    source='github'
                )
            
            self.__class__._model = self.__class__._model.to(self._device).eval()
            logger.info(f"Loaded DINO ViT-B/16 on {self._device}")
            
        except Exception as e:
            logger.error(f"Failed to load DINO model: {e}")
            raise

    def _predict_scores(self, loaded_frames: LoadedFrames) -> float:
        """Compute subject consistency score."""
        assert self.__class__._model is not None
        
        frames_tensor = loaded_frames.as_float_tensor(device=self._device)
        transform = dino_transform(224)
        frames_tensor = transform(frames_tensor)
        
        sim = 0.0
        cnt = 0
        
        with torch.no_grad():
            first_image_features = None
            former_image_features = None
            
            for i in range(frames_tensor.shape[0]):
                image = frames_tensor[i].unsqueeze(0)
                image_features = self.__class__._model(image)
                image_features = F.normalize(image_features, dim=-1, p=2)
                
                if i == 0:
                    first_image_features = image_features
                else:
                    sim_pre = max(0.0, F.cosine_similarity(former_image_features, image_features).item())
                    sim_fir = max(0.0, F.cosine_similarity(first_image_features, image_features).item())
                    cur_sim = (sim_pre + sim_fir) / 2
                    sim += cur_sim
                    cnt += 1
                
                former_image_features = image_features
        
        return sim / cnt if cnt > 0 else 0.0

    def score_frames(self, loaded_frames: LoadedFrames) -> dict[str, Any]:
        if loaded_frames.is_empty():
            return dict(SUBJECT_CONSISTENCY_INIT_RESULT)
        
        try:
            score = self._predict_scores(loaded_frames)
            return {"subject_consistency": round(score, 4)}
        except Exception as e:
            logger.error(f"Subject consistency scoring failed: {e}")
            import traceback
            logger.error(traceback.format_exc())
            return dict(SUBJECT_CONSISTENCY_INIT_RESULT)
