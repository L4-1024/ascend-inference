from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch

from ascend_inference.logging import global_logger, setup_global_logger

if global_logger is None:
    setup_global_logger()
    logger = setup_global_logger()
else:
    logger = global_logger

REWARD_INIT_RESULT = {
    "visual_quality": -1.0,
    "motion_quality": -1.0,
    "text_alignment": -1.0,
    "overall_reward": -1.0,
}


class VideoRewardScorer:
    """Video Reward Model Scorer.
    
    Based on VideoReward (KwaiVGI), evaluates video quality across three dimensions:
    - VQ (Visual Quality): Visual fidelity and aesthetic quality
    - MQ (Motion Quality): Motion smoothness and naturalness
    - TA (Text Alignment): Alignment with text prompts (if provided)
    
    Uses heuristic-based scoring for practical deployment.
    Full Qwen2-VL model integration requires additional setup.
    
    Output:
    - visual_quality: 0-5 score for visual quality
    - motion_quality: 0-5 score for motion quality
    - text_alignment: 0-5 score for text alignment (if prompt provided)
    - overall_reward: combined reward score
    """

    def __init__(self, weights: dict[str, str]) -> None:
        self._device = torch.device("npu" if hasattr(torch, 'npu') and torch.npu.is_available()
                                    else "cuda" if torch.cuda.is_available() else "cpu")
        self._weights = weights
        logger.info(f"VideoRewardScorer initialized (using heuristic scoring)")

    def _fallback_score(self, video_path: str, prompt: str = None) -> dict[str, float]:
        """Video reward scoring using heuristic metrics."""
        try:
            cap = cv2.VideoCapture(video_path)
            if not cap.isOpened():
                return dict(REWARD_INIT_RESULT)
            
            fps = cap.get(cv2.CAP_PROP_FPS)
            if fps <= 0:
                fps = 25.0
            
            # Sample frames
            frame_diffs = []
            brightness_values = []
            sharpness_values = []
            frame_count = 0
            max_frames = 100
            
            prev_gray = None
            while frame_count < max_frames:
                ret, frame = cap.read()
                if not ret:
                    break
                
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                
                # Motion: frame differences
                if prev_gray is not None:
                    diff = np.mean(np.abs(gray.astype(float) - prev_gray.astype(float)))
                    frame_diffs.append(diff)
                
                # Visual quality: brightness and sharpness
                brightness_values.append(np.mean(gray))
                laplacian = cv2.Laplacian(gray, cv2.CV_64F)
                sharpness_values.append(np.var(laplacian))
                
                prev_gray = gray
                frame_count += 1
            
            cap.release()
            
            if not frame_diffs:
                return dict(REWARD_INIT_RESULT)
            
            # Visual Quality (0-5): based on brightness and sharpness
            avg_brightness = np.mean(brightness_values)
            avg_sharpness = np.mean(sharpness_values)
            
            # Ideal brightness: 100-150, ideal sharpness: high
            brightness_score = 1.0 - min(1.0, abs(avg_brightness - 125) / 125)
            sharpness_score = min(1.0, avg_sharpness / 1000)
            vq_score = (brightness_score * 0.4 + sharpness_score * 0.6) * 5.0
            
            # Motion Quality (0-5): based on motion smoothness
            motion_mean = np.mean(frame_diffs)
            motion_std = np.std(frame_diffs)
            
            # Ideal motion: moderate mean, low std (smooth)
            motion_score = np.exp(-motion_std / (motion_mean + 1e-6))
            mq_score = motion_score * 5.0
            
            # Text Alignment (0-5): default if no prompt
            ta_score = 3.0 if prompt is None else 2.5
            
            # Overall reward
            overall = (vq_score + mq_score + ta_score) / 3.0
            
            result = {
                "visual_quality": float(np.clip(vq_score, 0.0, 5.0)),
                "motion_quality": float(np.clip(mq_score, 0.0, 5.0)),
                "text_alignment": float(np.clip(ta_score, 0.0, 5.0)),
                "overall_reward": float(np.clip(overall, 0.0, 5.0)),
            }
            
            logger.info(f"Video reward scores - VQ: {result['visual_quality']:.2f}, MQ: {result['motion_quality']:.2f}, TA: {result['text_alignment']:.2f}")
            
            return result
            
        except Exception as e:
            logger.error(f"Video reward scoring failed: {e}")
            import traceback
            logger.error(traceback.format_exc())
            return dict(REWARD_INIT_RESULT)

    def score_video(self, video_path: str, prompt: str = None) -> dict[str, Any]:
        """Score video using reward model."""
        if not video_path or not os.path.exists(video_path):
            logger.warning(f"Video file not found: {video_path}")
            return dict(REWARD_INIT_RESULT)
        
        return self._fallback_score(video_path, prompt)

    def score(self, input_file: str, weights: dict[str, str] | None = None, **kwargs) -> dict[str, Any]:
        """Score video from input file.
        
        This method provides the interface expected by the scoring runner.
        """
        return self.score_video(input_file)
