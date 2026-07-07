from __future__ import annotations

import os
from pathlib import Path
from typing import Any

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

DOVER_INIT_RESULT = {
    "score_aesthetic": -1.0,
    "score_technical": -1.0,
    "score_overall": -1.0,
}


class DoverScorer(VideoScorer):
    """DOVER (Disentangled Video Quality Evaluator) scorer.
    
    Evaluates video quality with two branches:
    - Aesthetic quality (AQE): visual appeal
    - Technical quality (TQE): technical artifacts
    """
    
    _model = None

    def __init__(self, weights: dict[str, str]) -> None:
        self._device = DEVICE
        self._weights_dir = Path(weights.get("dover_weights", "")).expanduser()
        self._check_model_weight()
        self._ensure_loaded()

    def _check_model_weight(self) -> None:
        if not self._weights_dir.exists():
            raise FileNotFoundError(f"DOVER weights dir not found: {self._weights_dir}")
        
        # Look for pretrained weights
        weight_files = list(self._weights_dir.glob("*.pt")) + list(self._weights_dir.glob("*.pth"))
        if not weight_files:
            raise FileNotFoundError(f"No DOVER weight files found in: {self._weights_dir}")
        
        self._weight_file = weight_files[0]
        logger.info(f"Using DOVER weights: {self._weight_file}")

    def _ensure_loaded(self) -> None:
        if self.__class__._model is not None:
            return
        
        try:
            from dover.models import DOVER
            
            # Initialize DOVER model with correct config from dover.yml
            model = DOVER(
                backbone={
                    "technical": {
                        "type": "swin_tiny_grpb",
                        "checkpoint": True,
                        "pretrained": None,
                    },
                    "aesthetic": {
                        "type": "conv_tiny",
                    },
                },
                backbone_preserve_keys="technical,aesthetic",
                divide_head=True,
                vqa_head={
                    "in_channels": 768,
                    "hidden_channels": 64,
                },
            )
            
            # Load pretrained weights
            state_dict = torch.load(self._weight_file, map_location="cpu", weights_only=False)
            if "model_state_dict" in state_dict:
                state_dict = state_dict["model_state_dict"]
            model.load_state_dict(state_dict, strict=False)
            
            self.__class__._model = model.to(self._device).eval()
            logger.info(f"Loaded DOVER model on {self._device}")
            
        except Exception as e:
            logger.error(f"Failed to load DOVER model: {e}")
            raise

    def _predict_scores(self, loaded_frames: LoadedFrames) -> dict[str, float]:
        """Predict aesthetic and technical quality scores."""
        assert self.__class__._model is not None
        
        # Convert frames to tensor [T, H, W, C] -> [C, T, H, W]
        frames_tensor = loaded_frames.as_float_tensor(device=self._device)
        frames_tensor = frames_tensor.permute(1, 0, 2, 3)  # [C, T, H, W]
        
        # Add batch dimension
        frames_tensor = frames_tensor.unsqueeze(0)  # [1, C, T, H, W]
        
        with torch.no_grad():
            # DOVER expects input in specific format
            output = self.__class__._model({"technical": frames_tensor, "aesthetic": frames_tensor})
            
            # Handle different output formats
            if isinstance(output, dict):
                aesthetic = output.get("aesthetic", torch.tensor(0.0))
                technical = output.get("technical", torch.tensor(0.0))
            elif isinstance(output, (list, tuple)):
                # Output might be [technical_score, aesthetic_score]
                technical = output[0] if len(output) > 0 else torch.tensor(0.0)
                aesthetic = output[1] if len(output) > 1 else torch.tensor(0.0)
            else:
                aesthetic = technical = output
            
            # Convert to float
            if isinstance(aesthetic, torch.Tensor):
                aesthetic = aesthetic.mean().item()
            elif isinstance(aesthetic, (list, tuple)):
                aesthetic = float(np.mean(aesthetic))
            else:
                aesthetic = float(aesthetic)
                
            if isinstance(technical, torch.Tensor):
                technical = technical.mean().item()
            elif isinstance(technical, (list, tuple)):
                technical = float(np.mean(technical))
            else:
                technical = float(technical)
        
        return {
            "score_aesthetic": float(aesthetic),
            "score_technical": float(technical),
            "score_overall": float((aesthetic + technical) / 2),
        }

    def score_frames(self, loaded_frames: LoadedFrames) -> dict[str, Any]:
        if loaded_frames.is_empty():
            return dict(DOVER_INIT_RESULT)
        
        try:
            scores = self._predict_scores(loaded_frames)
            return scores
        except Exception as e:
            logger.error(f"DOVER scoring failed: {e}")
            import traceback
            logger.error(traceback.format_exc())
            return dict(DOVER_INIT_RESULT)
