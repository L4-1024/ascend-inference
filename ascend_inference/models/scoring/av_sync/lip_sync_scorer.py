"""Lip-sync scorer using SyncNet.

Evaluates audio-visual lip synchronization quality:
- LSE-D (Lip Sync Error - Distance): lower is better
- LSE-C (Lip Sync Error - Confidence): higher is better
"""
from __future__ import annotations

import glob
import os
import shutil
import subprocess
import sys
import tempfile
from types import SimpleNamespace
from typing import Any

import numpy as np

from ascend_inference.logging import global_logger, setup_global_logger

if global_logger is None:
    setup_global_logger()
    logger = setup_global_logger()
else:
    logger = global_logger

# S3FD face detector and SyncNet run on CPU for compatibility
# No NPU adaptation needed for these lightweight models

LIP_SYNC_INIT_RESULT = {
    "lse_d": -1.0,
    "lse_c": -1.0,
    "lip_sync_confidence": -1.0,
}

_THIRDPARTY_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                               "thirdparty")
_SYNCNET_PYTHON_DIR = os.path.join(_THIRDPARTY_DIR, "syncnet_python")


class LipSyncScorer:
    """Lip-sync quality scorer using SyncNet."""

    def __init__(self, weights: dict[str, str]) -> None:
        self._model_path = weights.get("syncnet_model", "")
        self._sfd_face_path = weights.get("sfd_face", "")
        self._check_weights()
        self._syncnet = None
        self._ensure_loaded()

    def _check_weights(self) -> None:
        if self._model_path and not os.path.exists(self._model_path):
            logger.warning(f"syncnet model not found: {self._model_path}")

    def _ensure_loaded(self) -> None:
        if not os.path.exists(_SYNCNET_PYTHON_DIR):
            logger.warning(f"syncnet_python dir not found: {_SYNCNET_PYTHON_DIR}")
            self._syncnet = "fallback"
            return
        try:
            if _SYNCNET_PYTHON_DIR not in sys.path:
                sys.path.insert(0, _SYNCNET_PYTHON_DIR)
            from SyncNetInstance import SyncNetInstance
            syncnet = SyncNetInstance()
            model_path = self._model_path or os.path.join(_SYNCNET_PYTHON_DIR, "data", "syncnet_v2.model")
            if os.path.exists(model_path):
                syncnet.loadParameters(model_path)
                self._syncnet = syncnet
                logger.info("SyncNet model loaded")
            else:
                logger.warning(f"SyncNet model file not found: {model_path}")
                self._syncnet = "fallback"
        except Exception as e:
            logger.warning(f"SyncNet load failed: {e}, using fallback")
            self._syncnet = "fallback"

    def _run_pipeline(self, video_path: str, tmp_root: str) -> bool:
        run_py = os.path.join(_SYNCNET_PYTHON_DIR, "run_pipeline.py")
        if not os.path.exists(run_py):
            logger.warning(f"run_pipeline.py not found: {run_py}")
            return False
        cmd = [
            sys.executable, run_py,
            "--videofile", video_path,
            "--reference", "wav2lip",
            "--data_dir", tmp_root,
            "--facedet_scale", "0.25",
            "--min_face_size", "100",
            "--conf_th", "0.9",

        ]
        sub_env = os.environ.copy()
        sub_env["MACHINE_TYPE"] = os.environ.get("MACHINE_TYPE", "")
        try:
            result = subprocess.run(cmd, check=True, capture_output=True, text=True, timeout=300,
                                    cwd=_SYNCNET_PYTHON_DIR, env=sub_env)
            return True
        except subprocess.CalledProcessError as e:
            logger.error(f"SyncNet pipeline failed (exit {e.returncode})")
            if e.stderr:
                logger.error(f"stderr: {e.stderr[-500:]}")
            if e.stdout:
                logger.error(f"stdout (tail): {e.stdout[-500:]}")
            return False

    def _compute_scores(self, tmp_root: str, batch_size: int = 20, vshift: int = 15):
        crop_dir = os.path.join(tmp_root, "pycrop", "wav2lip")
        tmp_dir = os.path.join(tmp_root, "pytmp")
        flist = sorted(glob.glob(os.path.join(crop_dir, "0*.avi")))
        if not flist:
            return None, None, None, None
        opt = SimpleNamespace(tmp_dir=tmp_dir, reference="wav2lip",
                              vshift=vshift, batch_size=batch_size)
        lse_ds, lse_cs = [], []
        max_c_minus_d = -100.0
        best_c, best_d = 0.0, 0.0
        for avi in flist:
            _offset, conf, dist = self._syncnet.evaluate(opt, videofile=avi)
            lse_ds.append(float(dist))
            lse_cs.append(float(conf))
            c_minus_d = float(conf) - float(dist)
            if c_minus_d > max_c_minus_d:
                max_c_minus_d = c_minus_d
                best_c = float(conf)
                best_d = float(dist)
        mean_d = float(np.mean(lse_ds)) if lse_ds else 0.0
        mean_c = float(np.mean(lse_cs)) if lse_cs else 0.0
        return mean_d, mean_c, best_c, best_d

    def score_video(self, video_path: str) -> dict[str, Any]:
        if not video_path or not os.path.exists(video_path):
            logger.warning(f"Video not found: {video_path}")
            return dict(LIP_SYNC_INIT_RESULT)
        if self._syncnet == "fallback":
            return self._fallback_score()
        tmp_root = tempfile.mkdtemp(prefix="lip_sync_")
        try:
            if not self._run_pipeline(video_path, tmp_root):
                return dict(LIP_SYNC_INIT_RESULT)
            mean_d, mean_c, best_c, best_d = self._compute_scores(tmp_root)
            if mean_d is None:
                return dict(LIP_SYNC_INIT_RESULT)
            return {
                "lse_d": round(mean_d, 4),
                "lse_c": round(mean_c, 4),
                "lip_sync_confidence": round(best_c, 4),
            }
        except Exception as e:
            logger.error(f"Lip sync scoring failed: {e}")
            return dict(LIP_SYNC_INIT_RESULT)
        finally:
            shutil.rmtree(tmp_root, ignore_errors=True)

    @staticmethod
    def _fallback_score() -> dict[str, Any]:
        return {"lse_d": -1.0, "lse_c": -1.0, "lip_sync_confidence": -1.0}

    def score(self, input_file: str, weights: dict[str, str] | None = None, **kwargs) -> dict[str, Any]:
        """Score video from input file.
        
        This method provides the interface expected by the scoring runner.
        """
        return self.score_video(input_file)
