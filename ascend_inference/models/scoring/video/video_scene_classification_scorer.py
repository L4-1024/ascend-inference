"""Scene classification scorer using Tag2Text.

Evaluates scene type in videos using Tag2Text model.
This complements the existing scene_detect scorer which detects scene cuts.

Based on VBench's scene dimension.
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

SCENE_CLASSIFICATION_INIT_RESULT = {
    "scene_score": -1.0,
    "detected_scene": "unknown",
    "scene_tags": [],
}

_THIRDPARTY_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                               "thirdparty")


def _setup_thirdparty_paths():
    """Add Tag2Text to sys.path."""
    tag2text_path = os.path.join(_THIRDPARTY_DIR, "tag2Text")
    if tag2text_path not in sys.path and os.path.exists(tag2text_path):
        sys.path.insert(0, tag2text_path)


def tag2text_transform(n_px: int):
    normalize = transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
    return transforms.Compose([
        transforms.ToPILImage(),
        transforms.Resize((n_px, n_px), antialias=False),
        transforms.ToTensor(),
        normalize,
    ])


class SceneClassificationScorer(VideoScorer):
    """Scene classification scorer using Tag2Text.
    
    Evaluates scene type in videos by generating captions and tags.
    """

    _model = None

    def __init__(self, weights: dict[str, str], target_scene: str = None) -> None:
        self._device = DEVICE
        self._weights = weights
        self._target_scene = target_scene
        self._check_weights()
        _setup_thirdparty_paths()
        self._ensure_loaded()

    def _check_weights(self) -> None:
        tag2text_path = self._weights.get("tag2text_model", "")
        if tag2text_path and not os.path.exists(tag2text_path):
            logger.warning(f"Tag2Text model not found: {tag2text_path}")

    def _ensure_loaded(self) -> None:
        if self.__class__._model is not None:
            return

        try:
            from tag2Text import tag2text_caption
            
            tag2text_path = self._weights.get("tag2text_model", "")
            
            self.__class__._model = tag2text_caption(
                image_size=384,
                vit='swin_b',
                vit_grad_ckpt=False,
                vit_ckpt_layer=0,
            )
            
            if tag2text_path and os.path.exists(tag2text_path):
                checkpoint = torch.load(tag2text_path, map_location="cpu")
                state_dict = checkpoint.get('model', checkpoint)
                self.__class__._model.load_state_dict(state_dict, strict=False)
            
            self.__class__._model = self.__class__._model.to(self._device).eval()
            
            logger.info(f"Loaded Tag2Text model on {self._device}")
            
        except ImportError as e:
            logger.warning(f"Tag2Text import failed: {e}, using fallback")
            self.__class__._model = "fallback"
        except Exception as e:
            logger.error(f"Failed to load Tag2Text model: {e}")
            import traceback
            logger.error(traceback.format_exc())
            self.__class__._model = "fallback"

    def _get_caption(self, frames: torch.Tensor) -> tuple[list[str], list[str]]:
        """Generate captions and tags from frames."""
        if self.__class__._model == "fallback":
            return [], []
        
        captions = []
        tags = []
        
        transform = tag2text_transform(384)
        
        with torch.no_grad():
            for i in range(frames.shape[0]):
                frame = frames[i].cpu().numpy().transpose(1, 2, 0)
                frame = (frame * 255).astype(np.uint8)
                frame_tensor = transform(frame).to(self._device).unsqueeze(0)
                
                caption, tag_pred = self.__class__._model.generate(
                    frame_tensor, tag_input=None, return_tag_predict=True
                )
                captions.append(caption)
                tags.extend(tag_pred)
        
        return captions, tags

    def _predict_scores(self, loaded_frames: LoadedFrames) -> dict[str, Any]:
        """Compute scene classification score."""
        if self.__class__._model == "fallback":
            return {
                "scene_score": 0.0,
                "detected_scene": "unknown",
                "scene_tags": [],
            }
        
        frames_tensor = loaded_frames.as_float_tensor(device=self._device)
        
        # Sample 16 frames
        num_frames = frames_tensor.shape[0]
        if num_frames >= 16:
            indices = torch.linspace(0, num_frames - 1, 16).long()
            sampled_frames = frames_tensor[indices]
        else:
            sampled_frames = frames_tensor
        
        captions, tags = self._get_caption(sampled_frames)
        
        # Compute scene score based on target scene matching
        if self._target_scene:
            match_count = 0
            for caption in captions:
                if self._target_scene.lower() in caption.lower():
                    match_count += 1
            scene_score = match_count / len(captions) if captions else 0.0
            detected_scene = self._target_scene
        else:
            # Use most common tag as detected scene
            from collections import Counter
            tag_counts = Counter(tags)
            detected_scene = tag_counts.most_common(1)[0][0] if tag_counts else "unknown"
            scene_score = 1.0
        
        # Get unique tags
        unique_tags = list(set(tags))[:10]  # Limit to top 10
        
        return {
            "scene_score": round(scene_score, 4),
            "detected_scene": detected_scene,
            "scene_tags": unique_tags,
        }

    def score_frames(self, loaded_frames: LoadedFrames) -> dict[str, Any]:
        if loaded_frames.is_empty():
            return dict(SCENE_CLASSIFICATION_INIT_RESULT)
        
        try:
            scores = self._predict_scores(loaded_frames)
            return scores
        except Exception as e:
            logger.error(f"Scene classification scoring failed: {e}")
            import traceback
            logger.error(traceback.format_exc())
            return dict(SCENE_CLASSIFICATION_INIT_RESULT)
