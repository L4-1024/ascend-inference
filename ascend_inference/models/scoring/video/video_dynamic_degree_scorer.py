"""Dynamic degree scorer using RAFT optical flow.

Evaluates the dynamic degree of videos by computing optical flow
magnitude using RAFT model.

Based on VBench's dynamic_degree dimension.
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

DYNAMIC_DEGREE_INIT_RESULT = {
    "dynamic_degree": -1.0,
    "is_dynamic": False,
}

_THIRDPARTY_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                               "thirdparty")


def _setup_thirdparty_paths():
    """Add RAFT to sys.path."""
    raft_path = os.path.join(_THIRDPARTY_DIR, "RAFT", "core")
    if raft_path not in sys.path and os.path.exists(raft_path):
        sys.path.insert(0, raft_path)


class DynamicDegreeScorer(VideoScorer):
    """Dynamic degree scorer using RAFT optical flow.
    
    Evaluates how dynamic a video is by computing optical flow magnitude.
    """

    _model = None

    def __init__(self, weights: dict[str, str]) -> None:
        self._device = DEVICE
        self._weights = weights
        self._check_weights()
        _setup_thirdparty_paths()
        self._ensure_loaded()

    def _check_weights(self) -> None:
        raft_path = self._weights.get("raft_model", "")
        if raft_path and not os.path.exists(raft_path):
            logger.warning(f"RAFT model not found: {raft_path}")

    def _ensure_loaded(self) -> None:
        if self.__class__._model is not None:
            return

        try:
            from raft import RAFT
            from easydict import EasyDict as edict
            
            raft_path = self._weights.get("raft_model", "")
            
            args = edict({
                "small": False,
                "mixed_precision": False,
                "alternate_corr": False,
            })
            
            self.__class__._model = RAFT(args)
            
            if raft_path and os.path.exists(raft_path):
                state_dict = torch.load(raft_path, map_location="cpu")
                new_state_dict = {k.replace('module.', ''): v for k, v in state_dict.items()}
                self.__class__._model.load_state_dict(new_state_dict)
            
            self.__class__._model = self.__class__._model.to(self._device).eval()
            
            logger.info(f"Loaded RAFT model on {self._device}")
            
        except ImportError as e:
            logger.warning(f"RAFT import failed: {e}, using fallback")
            self.__class__._model = "fallback"
        except Exception as e:
            logger.error(f"Failed to load RAFT model: {e}")
            import traceback
            logger.error(traceback.format_exc())
            self.__class__._model = "fallback"

    def _get_score(self, img: torch.Tensor, flo: torch.Tensor) -> float:
        """Compute motion score from optical flow."""
        img_np = img[0].permute(1, 2, 0).cpu().numpy()
        flo_np = flo[0].permute(1, 2, 0).cpu().numpy()
        
        u = flo_np[:, :, 0]
        v = flo_np[:, :, 1]
        rad = np.sqrt(np.square(u) + np.square(v))
        
        h, w = rad.shape
        rad_flat = rad.flatten()
        cut_index = int(h * w * 0.05)
        
        max_rad = np.mean(abs(np.sort(-rad_flat))[:cut_index])
        return float(max_rad)

    def _set_params(self, frame: torch.Tensor, count: int) -> dict:
        """Set parameters based on frame size and count."""
        scale = min(list(frame.shape)[-2:])
        return {
            "thres": 6.0 * (scale / 256.0),
            "count_num": round(4 * (count / 16.0))
        }

    def _check_move(self, score_list: list[float], params: dict) -> bool:
        """Check if video has significant motion."""
        thres = params["thres"]
        count_num = params["count_num"]
        
        count = 0
        for score in score_list:
            if score > thres:
                count += 1
            if count >= count_num:
                return True
        return False

    def _predict_scores(self, loaded_frames: LoadedFrames) -> dict[str, Any]:
        """Compute dynamic degree score."""
        if self.__class__._model == "fallback":
            return {"dynamic_degree": 0.0, "is_dynamic": False}
        
        frames_tensor = loaded_frames.as_float_tensor(device=self._device)
        
        # Convert to RGB and normalize
        frames_rgb = frames_tensor.permute(0, 3, 1, 2).float()  # [T, C, H, W]
        
        # Sample frames at ~8 fps
        num_frames = frames_rgb.shape[0]
        if num_frames > 16:
            indices = torch.linspace(0, num_frames - 1, 16).long()
            frames_rgb = frames_rgb[indices]
        
        params = self._set_params(frames_rgb[0], frames_rgb.shape[0])
        
        static_scores = []
        with torch.no_grad():
            for i in range(frames_rgb.shape[0] - 1):
                image1 = frames_rgb[i].unsqueeze(0)
                image2 = frames_rgb[i + 1].unsqueeze(0)
                
                _, flow_up = self.__class__._model(image1, image2, iters=20, test_mode=True)
                max_rad = self._get_score(image1, flow_up)
                static_scores.append(max_rad)
        
        is_dynamic = self._check_move(static_scores, params)
        dynamic_degree = float(np.mean(static_scores)) if static_scores else 0.0
        
        return {
            "dynamic_degree": round(dynamic_degree, 4),
            "is_dynamic": is_dynamic,
        }

    def score_frames(self, loaded_frames: LoadedFrames) -> dict[str, Any]:
        if loaded_frames.is_empty():
            return dict(DYNAMIC_DEGREE_INIT_RESULT)
        
        try:
            scores = self._predict_scores(loaded_frames)
            return scores
        except Exception as e:
            logger.error(f"Dynamic degree scoring failed: {e}")
            import traceback
            logger.error(traceback.format_exc())
            return dict(DYNAMIC_DEGREE_INIT_RESULT)
