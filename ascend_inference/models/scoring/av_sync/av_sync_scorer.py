"""AV-sync scorer using signal processing methods.

Evaluates audio-visual synchronization by:
1. Detecting audio onsets (energy peaks)
2. Detecting video motion onsets (frame differences)
3. Computing cross-correlation to find temporal offset
4. Scoring based on offset magnitude

Output:
- av_sync_score: 0-1 score (1 = perfect sync)
- av_sync_offset_ms: estimated offset in milliseconds
- av_sync_confidence: confidence of the measurement
"""
from __future__ import annotations

import os
import subprocess
import tempfile
from typing import Any

import cv2
import librosa
import numpy as np
import torch

from ascend_inference.core.env import is_npu_machine
from ascend_inference.logging import global_logger, setup_global_logger

if global_logger is None:
    setup_global_logger()
    logger = setup_global_logger()
else:
    logger = global_logger

# Apply NPU adaptation
_IS_NPU_MACHINE = is_npu_machine()
if _IS_NPU_MACHINE:
    try:
        import torch_npu  # noqa: F401
    except ImportError:
        pass
    try:
        from ascend_inference.npu_adapter import adapt_to_accelerator_device
        adapt_to_accelerator_device()
    except ImportError:
        pass

AVSYNC_INIT_RESULT = {
    "av_sync_score": -1.0,
    "av_sync_offset_ms": -1.0,
    "av_sync_confidence": -1.0,
}


def _resolve_device() -> torch.device:
    """Resolve device using unified runtime logic."""
    if _IS_NPU_MACHINE and hasattr(torch, 'npu') and torch.npu.is_available():
        return torch.device("npu")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


class AVSyncScorer:
    """Audio-Video Synchronization Scorer.
    
    Evaluates the synchronization between audio and video streams by:
    1. Detecting audio onsets (energy peaks)
    2. Detecting video motion onsets (frame differences)
    3. Computing cross-correlation to find temporal offset
    4. Scoring based on offset magnitude (0 = perfect sync, lower = worse)
    """

    def __init__(self, weights: dict[str, str]) -> None:
        self._device = _resolve_device()
        self._weights = weights
        logger.info(f"AVSyncScorer initialized (using signal processing method, device={self._device})")

    def _extract_audio_from_video(self, video_path: str) -> str:
        """Extract audio from video to temp WAV file."""
        tmp_audio = tempfile.NamedTemporaryFile(suffix='.wav', delete=False)
        tmp_audio_path = tmp_audio.name
        tmp_audio.close()
        
        cmd = [
            'ffmpeg', '-i', video_path,
            '-vn', '-acodec', 'pcm_s16le',
            '-ar', '16000', '-ac', '1',
            '-y', tmp_audio_path,
            '-loglevel', 'error'
        ]
        result = subprocess.run(cmd, capture_output=True, timeout=30)
        
        if result.returncode != 0:
            os.unlink(tmp_audio_path)
            return None
        
        return tmp_audio_path

    def _extract_audio_onsets(self, audio_path: str) -> tuple[np.ndarray, float]:
        """Extract audio onset times using energy-based detection."""
        try:
            y, sr = librosa.load(audio_path, sr=16000, mono=True)
            
            onset_env = librosa.onset.onset_strength(y=y, sr=sr)
            onset_env = librosa.util.normalize(onset_env)
            
            onset_times = librosa.onset.onset_detect(
                onset_envelope=onset_env, sr=sr, units='time'
            )
            
            return onset_times, float(sr)
        except Exception as e:
            logger.error(f"Failed to extract audio onsets: {e}")
            return np.array([]), 16000.0

    def _extract_video_onsets(self, video_path: str, max_frames: int = 300) -> np.ndarray:
        """Extract video motion onset times using frame differences."""
        try:
            cap = cv2.VideoCapture(video_path)
            if not cap.isOpened():
                raise ValueError(f"Cannot open video: {video_path}")
            
            fps = cap.get(cv2.CAP_PROP_FPS)
            if fps <= 0:
                fps = 25.0
            
            frame_diffs = []
            frame_times = []
            prev_gray = None
            frame_idx = 0
            
            while frame_idx < max_frames:
                ret, frame = cap.read()
                if not ret:
                    break
                
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                gray = cv2.resize(gray, (128, 128))
                
                if prev_gray is not None:
                    diff = np.mean(np.abs(gray.astype(float) - prev_gray.astype(float)))
                    frame_diffs.append(diff)
                    frame_times.append(frame_idx / fps)
                
                prev_gray = gray
                frame_idx += 1
            
            cap.release()
            
            if not frame_diffs:
                return np.array([])
            
            frame_diffs = np.array(frame_diffs)
            frame_diffs = (frame_diffs - frame_diffs.min()) / (frame_diffs.max() - frame_diffs.min() + 1e-8)
            
            threshold = np.mean(frame_diffs) + 0.5 * np.std(frame_diffs)
            onset_mask = frame_diffs > threshold
            
            onset_times = np.array(frame_times)[onset_mask]
            
            return onset_times
        except Exception as e:
            logger.error(f"Failed to extract video onsets: {e}")
            return np.array([])

    def _compute_sync_score(self, audio_onsets: np.ndarray, video_onsets: np.ndarray) -> dict[str, float]:
        """Compute synchronization score from audio and video onsets."""
        if len(audio_onsets) < 2 or len(video_onsets) < 2:
            return {
                "av_sync_score": 0.5,
                "av_sync_offset_ms": 0.0,
                "av_sync_confidence": 0.3,
            }
        
        max_offset = 0.5  # seconds
        offset_range = np.arange(-max_offset, max_offset, 0.01)
        correlations = []
        
        for offset in offset_range:
            shifted_audio = audio_onsets + offset
            matches = 0
            for a_time in shifted_audio:
                for v_time in video_onsets:
                    if abs(a_time - v_time) < 0.05:  # 50ms tolerance
                        matches += 1
                        break
            correlations.append(matches)
        
        correlations = np.array(correlations)
        best_idx = np.argmax(correlations)
        best_offset = offset_range[best_idx]
        best_matches = correlations[best_idx]
        
        max_possible = min(len(audio_onsets), len(video_onsets))
        match_ratio = best_matches / max_possible if max_possible > 0 else 0.0
        
        offset_penalty = np.exp(-abs(best_offset) / 0.1)  # 100ms decay
        sync_score = match_ratio * offset_penalty
        
        confidence = min(1.0, (len(audio_onsets) + len(video_onsets)) / 20.0)
        
        return {
            "av_sync_score": float(np.clip(sync_score, 0.0, 1.0)),
            "av_sync_offset_ms": float(best_offset * 1000),
            "av_sync_confidence": float(confidence),
        }

    def score_video(self, video_path: str) -> dict[str, Any]:
        """Score audio-video synchronization in a video file."""
        if not video_path or not os.path.exists(video_path):
            logger.warning(f"Video file not found: {video_path}")
            return dict(AVSYNC_INIT_RESULT)
        
        tmp_audio_path = None
        try:
            tmp_audio_path = self._extract_audio_from_video(video_path)
            if tmp_audio_path is None:
                logger.error("Failed to extract audio from video")
                return dict(AVSYNC_INIT_RESULT)
            
            audio_onsets, sr = self._extract_audio_onsets(tmp_audio_path)
            video_onsets = self._extract_video_onsets(video_path)
            
            result = self._compute_sync_score(audio_onsets, video_onsets)
            
            logger.info(f"AV-sync score: {result['av_sync_score']:.4f}, offset: {result['av_sync_offset_ms']:.1f}ms")
            
            return result
            
        except Exception as e:
            logger.error(f"AV-sync scoring failed: {e}")
            import traceback
            logger.error(traceback.format_exc())
            return dict(AVSYNC_INIT_RESULT)
        finally:
            if tmp_audio_path and os.path.exists(tmp_audio_path):
                os.unlink(tmp_audio_path)

    def score(self, input_file: str, weights: dict[str, str] | None = None, **kwargs) -> dict[str, Any]:
        """Score video from input file.
        
        This method provides the interface expected by the scoring runner.
        """
        return self.score_video(input_file)
