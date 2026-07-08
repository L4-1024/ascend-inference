"""Text-video alignment scorer using ViCLIP.

Evaluates how well the video content aligns with the text prompt
using ViCLIP (Video-CLIP) model.

Based on VBench's overall_consistency and temporal_style dimensions.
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

TEXT_ALIGNMENT_INIT_RESULT = {
    "text_video_alignment": -1.0,
    "temporal_style_consistency": -1.0,
}

_THIRDPARTY_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                               "thirdparty")


def _setup_thirdparty_paths():
    """Add ViCLIP to sys.path."""
    viclip_path = os.path.join(_THIRDPARTY_DIR, "ViCLIP")
    if viclip_path not in sys.path and os.path.exists(viclip_path):
        sys.path.insert(0, viclip_path)


def clip_transform(n_px: int):
    from torchvision.transforms import InterpolationMode
    return transforms.Compose([
        transforms.Resize(n_px, interpolation=InterpolationMode.BICUBIC, antialias=False),
        transforms.CenterCrop(n_px),
        transforms.Lambda(lambda x: x.float().div(255.0)),
        transforms.Normalize((0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711)),
    ])


class TextAlignmentScorer(VideoScorer):
    """Text-video alignment scorer using ViCLIP.
    
    Evaluates how well the video content matches the text prompt.
    Also computes temporal style consistency.
    """

    _model = None
    _tokenizer = None

    def __init__(self, weights: dict[str, str], prompt: str = None) -> None:
        self._device = DEVICE
        self._weights = weights
        self._prompt = prompt or "a video"
        self._check_weights()
        _setup_thirdparty_paths()
        self._ensure_loaded()

    def _check_weights(self) -> None:
        viclip_dir = self._weights.get("viclip_dir", "")
        if viclip_dir and not os.path.exists(viclip_dir):
            logger.warning(f"ViCLIP model dir not found: {viclip_dir}")

    def _ensure_loaded(self) -> None:
        if self.__class__._model is not None:
            return

        try:
            from viclip import ViCLIP
            from simple_tokenizer import SimpleTokenizer
            
            viclip_dir = self._weights.get("viclip_dir", "")
            tokenizer_path = self._weights.get("tokenizer_path", "")
            
            if not tokenizer_path:
                tokenizer_path = os.path.join(viclip_dir, "bpe_simple_vocab_16e6.txt.gz")
            
            self.__class__._tokenizer = SimpleTokenizer(tokenizer_path)

            # ViCLIP checkpoint: 优先用 weights.viclip_model；回退到 viclip_dir 下的标准文件名
            pretrain = self._weights.get("viclip_model", "") or os.path.join(viclip_dir, "ViClip-InternVid-10M-FLT.pth")
            self.__class__._model = ViCLIP(
                tokenizer=self.__class__._tokenizer,
                pretrain=pretrain,
            )
            self.__class__._model = self.__class__._model.to(self._device).eval()
            
            logger.info(f"Loaded ViCLIP on {self._device}")
            
        except ImportError as e:
            logger.warning(f"ViCLIP import failed: {e}, using fallback")
            self.__class__._model = "fallback"
        except Exception as e:
            logger.error(f"Failed to load ViCLIP model: {e}")
            import traceback
            logger.error(traceback.format_exc())
            self.__class__._model = "fallback"

    def _get_text_features(self, text: str) -> torch.Tensor:
        """Get text features from ViCLIP."""
        with torch.no_grad():
            text_features = self.__class__._model.encode_text(text).float()
            text_features /= text_features.norm(dim=-1, keepdim=True)
        return text_features

    def _get_video_features(self, frames: torch.Tensor) -> torch.Tensor:
        """Get video features from ViCLIP."""
        with torch.no_grad():
            video_features = self.__class__._model.encode_vision(frames.unsqueeze(0), test=True).float()
            video_features /= video_features.norm(dim=-1, keepdim=True)
        return video_features

    def _predict_scores(self, loaded_frames: LoadedFrames) -> dict[str, float]:
        """Compute text-video alignment and temporal style consistency."""
        if self.__class__._model == "fallback":
            return {"text_video_alignment": 0.5, "temporal_style_consistency": 0.5}
        
        frames_tensor = loaded_frames.as_float_tensor(device=self._device)
        transform = clip_transform(224)
        frames_tensor = transform(frames_tensor)
        
        # Sample 8 frames for ViCLIP
        num_frames = frames_tensor.shape[0]
        if num_frames >= 8:
            indices = torch.linspace(0, num_frames - 1, 8).long()
            sampled_frames = frames_tensor[indices]
        else:
            sampled_frames = frames_tensor
        
        # Get features
        text_features = self._get_text_features(self._prompt)
        video_features = self._get_video_features(sampled_frames)
        
        # Compute alignment score
        alignment_score = float((video_features @ text_features.T).item())
        
        # Compute temporal style consistency (frame-level alignment variance)
        frame_scores = []
        with torch.no_grad():
            for i in range(sampled_frames.shape[0]):
                frame_feat = self.__class__._model.encode_vision(
                    sampled_frames[i].unsqueeze(0).unsqueeze(0), test=True
                ).float()
                frame_feat /= frame_feat.norm(dim=-1, keepdim=True)
                score = float((frame_feat @ text_features.T).item())
                frame_scores.append(score)
        
        temporal_consistency = 1.0 - float(np.std(frame_scores)) if frame_scores else 0.5
        
        return {
            "text_video_alignment": round(alignment_score, 4),
            "temporal_style_consistency": round(temporal_consistency, 4),
        }

    def score_frames(self, loaded_frames: LoadedFrames) -> dict[str, Any]:
        if loaded_frames.is_empty():
            return dict(TEXT_ALIGNMENT_INIT_RESULT)
        
        try:
            scores = self._predict_scores(loaded_frames)
            return scores
        except Exception as e:
            logger.error(f"Text alignment scoring failed: {e}")
            import traceback
            logger.error(traceback.format_exc())
            return dict(TEXT_ALIGNMENT_INIT_RESULT)
