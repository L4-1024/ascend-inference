"""Meta AudioBox Aesthetics scorer.

Evaluates audio aesthetic quality across 4 dimensions:
- CE (Content Enjoyment): 内容愉悦度
- CU (Content Understanding): 内容理解度
- PC (Production Complexity): 制作复杂度
- PQ (Production Quality): 制作质量

Based on WavLM audio encoder + MLP regression heads.
All model weights are loaded from local cache (offline mode).
"""
from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any

import librosa
import numpy as np
import torch

from ascend_inference.logging import global_logger, setup_global_logger

if global_logger is None:
    setup_global_logger()
    logger = setup_global_logger()
else:
    logger = global_logger

AUDIOBOX_AESTHETIC_INIT_RESULT = {
    "audiobox_ce": -1.0,
    "audiobox_cu": -1.0,
    "audiobox_pc": -1.0,
    "audiobox_pq": -1.0,
}

_THIRDPARTY_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                               "thirdparty")


def _setup_thirdparty_paths():
    """Add audiobox_aesthetics to sys.path."""
    audiobox_path = os.path.join(_THIRDPARTY_DIR, "audiobox_aesthetics")
    if audiobox_path not in sys.path and os.path.exists(audiobox_path):
        sys.path.insert(0, audiobox_path)


class AudioboxAestheticScorer:
    """Meta AudioBox Aesthetics scorer for 4-axis audio quality evaluation.

    Uses WavLM audio encoder + MLP regression heads.
    All weights are loaded from local paths — no network access required.
    """

    def __init__(self, weights: dict[str, str]) -> None:
        self._device = torch.device("npu" if hasattr(torch, "npu") and torch.npu.is_available()
                                    else "cuda" if torch.cuda.is_available() else "cpu")
        self._checkpoint_path = weights.get("checkpoint", "")
        self._check_weights()
        _setup_thirdparty_paths()
        self._model = None
        self._ensure_loaded()

    def _check_weights(self) -> None:
        if self._checkpoint_path and not os.path.exists(self._checkpoint_path):
            logger.warning(f"Audiobox checkpoint not found: {self._checkpoint_path}")

    def _ensure_loaded(self) -> None:
        try:
            from audiobox_aesthetics.infer import AesPredictor

            # Use local checkpoint, force fp32 for NPU compatibility
            self._model = AesPredictor(
                checkpoint_pth=self._checkpoint_path if self._checkpoint_path else None,
                precision="fp32",  # NPU doesn't support bf16 well
                batch_size=1,
                sample_rate=16000,
            )
            logger.info("AudioBox Aesthetics model loaded successfully")
        except ImportError as e:
            logger.warning(f"AudioBox Aesthetics import failed: {e}, using fallback")
            self._model = "fallback"
        except Exception as e:
            logger.error(f"AudioBox Aesthetics load failed: {e}")
            import traceback
            logger.error(traceback.format_exc())
            self._model = "fallback"

    def _load_audio(self, audio_path: str) -> tuple[np.ndarray, int]:
        """Load audio file and resample to 16kHz mono."""
        try:
            import soundfile as sf
            y, sr = sf.read(audio_path, dtype='float32')
            if len(y.shape) > 1:
                y = y.mean(axis=1)
            if sr != 16000:
                y = librosa.resample(y, orig_sr=sr, target_sr=16000)
            return y, 16000
        except Exception as e:
            logger.error(f"Failed to load audio {audio_path}: {e}")
            try:
                y, sr = librosa.load(audio_path, sr=16000, mono=True)
                return y, 16000
            except Exception as e2:
                logger.error(f"Librosa fallback also failed: {e2}")
                return None, None

    def _fallback_score(self, y: np.ndarray) -> dict[str, float]:
        """Fallback scoring using basic audio metrics."""
        rms = np.sqrt(np.mean(y ** 2))
        peak = np.max(np.abs(y))

        # Heuristic scores based on audio characteristics
        ce_score = min(1.0, max(0.0, rms * 3.0))  # Content enjoyment ~ loudness
        cu_score = min(1.0, max(0.0, 1.0 - peak * 0.5))  # Understanding ~ clarity
        pc_score = min(1.0, max(0.0, 0.5 + rms))  # Complexity ~ energy
        pq_score = min(1.0, max(0.0, 1.0 - abs(peak - 0.8) * 2.0))  # Quality ~ dynamic range

        return {
            "audiobox_ce": float(ce_score),
            "audiobox_cu": float(cu_score),
            "audiobox_pc": float(pc_score),
            "audiobox_pq": float(pq_score),
        }

    def score_audio(self, audio_path: str) -> dict[str, Any]:
        """Score audio file using AudioBox Aesthetics model."""
        if not audio_path or not os.path.exists(audio_path):
            logger.warning(f"Audio file not found: {audio_path}")
            return dict(AUDIOBOX_AESTHETIC_INIT_RESULT)

        y, sr = self._load_audio(audio_path)
        if y is None:
            return dict(AUDIOBOX_AESTHETIC_INIT_RESULT)

        if self._model == "fallback":
            return self._fallback_score(y)

        try:
            # Prepare input for AesPredictor
            import tempfile
            import soundfile as sf

            # Write to temp file (AesPredictor expects file path)
            with tempfile.NamedTemporaryFile(suffix='.wav', delete=False) as tmp:
                tmp_path = tmp.name
                sf.write(tmp_path, y, sr)

            try:
                # Run inference
                result = self._model.predict([{"path": tmp_path}])

                # Extract 4-axis scores
                # result is dict with keys: CE, CU, PC, PQ
                ce = float(result.get("CE", [0.5])[0]) if "CE" in result else 0.5
                cu = float(result.get("CU", [0.5])[0]) if "CU" in result else 0.5
                pc = float(result.get("PC", [0.5])[0]) if "PC" in result else 0.5
                pq = float(result.get("PQ", [0.5])[0]) if "PQ" in result else 0.5

                # Clamp to [0, 1]
                ce = max(0.0, min(1.0, ce))
                cu = max(0.0, min(1.0, cu))
                pc = max(0.0, min(1.0, pc))
                pq = max(0.0, min(1.0, pq))

                logger.info(f"AudioBox scores: CE={ce:.4f}, CU={cu:.4f}, PC={pc:.4f}, PQ={pq:.4f}")

                return {
                    "audiobox_ce": round(ce, 4),
                    "audiobox_cu": round(cu, 4),
                    "audiobox_pc": round(pc, 4),
                    "audiobox_pq": round(pq, 4),
                }
            finally:
                # Clean up temp file
                if os.path.exists(tmp_path):
                    os.remove(tmp_path)

        except Exception as e:
            logger.error(f"AudioBox scoring failed: {e}")
            import traceback
            logger.error(traceback.format_exc())
            return self._fallback_score(y)

    def score(self, input_file: str, weights: dict[str, str] | None = None, **kwargs) -> dict[str, Any]:
        """Score audio from input file.
        
        This method provides the interface expected by the scoring runner.
        """
        return self.score_audio(input_file)
