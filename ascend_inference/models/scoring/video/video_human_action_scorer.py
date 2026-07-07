"""Human action scorer using UMT ViT-L/16.

Evaluates human action recognition in videos using UMT model
trained on Kinetics-400.

Based on VBench's human_action dimension.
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

if global_logger is None:
    setup_global_logger()
    logger = setup_global_logger()
else:
    logger = global_logger

from .frame_loader import LoadedFrames
from .runtime import DEVICE
from .video_scorer import VideoScorer

HUMAN_ACTION_INIT_RESULT = {
    "human_action_score": -1.0,
    "action_label": "unknown",
    "action_confidence": -1.0,
}

_THIRDPARTY_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                               "thirdparty")


def _setup_thirdparty_paths():
    """Add UMT to sys.path."""
    umt_path = os.path.join(_THIRDPARTY_DIR, "umt")
    if umt_path not in sys.path and os.path.exists(umt_path):
        sys.path.insert(0, umt_path)


def _build_category_dict() -> dict[str, str]:
    """Build Kinetics-400 category dictionary."""
    umt_path = os.path.join(_THIRDPARTY_DIR, "umt")
    cat_path = os.path.join(umt_path, "kinetics_400_categories.txt")
    
    if not os.path.exists(cat_path):
        return {}
    
    results = {}
    with open(cat_path, 'r') as f:
        for line in f:
            parts = line.strip().split('\t')
            if len(parts) >= 2:
                results[parts[1]] = parts[0].lower()
    return results


class HumanActionScorer(VideoScorer):
    """Human action scorer using UMT ViT-L/16.
    
    Evaluates human action recognition in videos.
    """

    _model = None
    _category_dict = None

    def __init__(self, weights: dict[str, str]) -> None:
        self._device = DEVICE
        self._weights = weights
        self._check_weights()
        _setup_thirdparty_paths()
        self._ensure_loaded()

    def _check_weights(self) -> None:
        umt_path = self._weights.get("umt_model", "")
        if umt_path and not os.path.exists(umt_path):
            logger.warning(f"UMT model not found: {umt_path}")

    def _ensure_loaded(self) -> None:
        if self.__class__._model is not None:
            return

        try:
            from timm.models import create_model
            from umt.models.modeling_finetune import vit_large_patch16_224
            
            umt_path = self._weights.get("umt_model", "")
            
            model = create_model(
                "vit_large_patch16_224",
                pretrained=False,
                num_classes=400,
                all_frames=16,
                tubelet_size=1,
                use_learnable_pos_emb=False,
                fc_drop_rate=0.,
                drop_rate=0.,
                drop_path_rate=0.2,
                attn_drop_rate=0.,
                drop_block_rate=None,
                use_checkpoint=False,
                checkpoint_num=16,
                use_mean_pooling=True,
                init_scale=0.001,
            )
            
            if umt_path and os.path.exists(umt_path):
                state_dict = torch.load(umt_path, map_location='cpu')
                model.load_state_dict(state_dict, strict=False)
            
            self.__class__._model = model.to(self._device).eval()
            self.__class__._category_dict = _build_category_dict()
            
            logger.info(f"Loaded UMT ViT-L/16 on {self._device}")
            
        except ImportError as e:
            logger.warning(f"UMT import failed: {e}, using fallback")
            self.__class__._model = "fallback"
        except Exception as e:
            logger.error(f"Failed to load UMT model: {e}")
            import traceback
            logger.error(traceback.format_exc())
            self.__class__._model = "fallback"

    def _predict_scores(self, loaded_frames: LoadedFrames) -> dict[str, Any]:
        """Predict human action."""
        if self.__class__._model == "fallback":
            return {
                "human_action_score": 0.0,
                "action_label": "unknown",
                "action_confidence": 0.0,
            }
        
        frames_tensor = loaded_frames.as_float_tensor(device=self._device)
        
        # Sample 16 frames
        num_frames = frames_tensor.shape[0]
        if num_frames >= 16:
            indices = torch.linspace(0, num_frames - 1, 16).long()
            sampled_frames = frames_tensor[indices]
        else:
            # Pad with last frame
            pad_count = 16 - num_frames
            last_frame = frames_tensor[-1:].expand(pad_count, -1, -1, -1)
            sampled_frames = torch.cat([frames_tensor, last_frame], dim=0)
        
        # Transform: [T, H, W, C] -> [C, T, H, W]
        sampled_frames = sampled_frames.permute(3, 0, 1, 2).float() / 255.0
        
        # Normalize
        mean = torch.tensor([0.485, 0.456, 0.406], device=self._device).view(3, 1, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225], device=self._device).view(3, 1, 1, 1)
        sampled_frames = (sampled_frames - mean) / std
        
        # Resize to 224x224
        sampled_frames = transforms.functional.resize(sampled_frames, [224, 224])
        
        # Add batch dimension
        sampled_frames = sampled_frames.unsqueeze(0)
        
        with torch.no_grad():
            output = self.__class__._model(sampled_frames)
            probs = torch.softmax(output, dim=-1)
            top_prob, top_idx = torch.topk(probs, 1)
            
            action_idx = str(top_idx.item())
            action_label = self.__class__._category_dict.get(action_idx, "unknown")
            action_confidence = float(top_prob.item())
        
        return {
            "human_action_score": round(action_confidence, 4),
            "action_label": action_label,
            "action_confidence": round(action_confidence, 4),
        }

    def score_frames(self, loaded_frames: LoadedFrames) -> dict[str, Any]:
        if loaded_frames.is_empty():
            return dict(HUMAN_ACTION_INIT_RESULT)
        
        try:
            scores = self._predict_scores(loaded_frames)
            return scores
        except Exception as e:
            logger.error(f"Human action scoring failed: {e}")
            import traceback
            logger.error(traceback.format_exc())
            return dict(HUMAN_ACTION_INIT_RESULT)
