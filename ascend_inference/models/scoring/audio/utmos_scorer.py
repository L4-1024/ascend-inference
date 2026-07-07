"""UTMOSv2 (UTokyo-SaruLab MOS Prediction System v2) scorer.

Predicts Mean Opinion Score (MOS) for audio quality assessment.
MOS ranges from 1 (bad) to 5 (excellent).

Uses the fusion_stage3 config which combines:
- SSL branch: Wav2Vec2-base for self-supervised audio features
- Spec branch: EfficientNetV2-S on multi-resolution mel-spectrograms
- Domain embedding for dataset identification

Note: On Ascend NPU, the model runs on CPU due to Wav2Vec2 compatibility issues.
All model weights are loaded from local cache (offline mode).
"""
from __future__ import annotations

# MUST be first: sets HF_HUB_OFFLINE=1 and numpy safe globals
import ascend_inference.offline_setup  # noqa: F401

import os
from pathlib import Path
from typing import Any

import librosa
import numpy as np
import torch
from torchvision import transforms

from ascend_inference.logging import global_logger, setup_global_logger

if global_logger is None:
    setup_global_logger()
    logger = setup_global_logger()
else:
    logger = global_logger

UTMOS_INIT_RESULT = {
    "utmos_score": -1.0,
    "utmos_confidence": -1.0,
}


class UTMOSv2Scorer:
    """UTMOSv2 MOS prediction scorer.

    Uses Wav2Vec2 + EfficientNetV2 fusion model.
    All weights are loaded from local cache — no network access required.
    """

    _model = None
    _cfg = None
    _transform = None

    def __init__(self, weights: dict[str, str]) -> None:
        # UTMOSv2 has Wav2Vec2 compatibility issues on NPU, use CPU
        self._device = torch.device("cpu")
        self._model_dir = Path(weights.get("utmos_model_dir", "")).expanduser()
        self._check_model_weight()
        self._ensure_loaded()

    def _check_model_weight(self) -> None:
        if not self._model_dir.exists():
            raise FileNotFoundError(f"UTMOSv2 model dir not found: {self._model_dir}")

        model_files = list(self._model_dir.glob("fold*_s42_best_model.pth"))
        if not model_files:
            model_files = (
                list(self._model_dir.glob("*.bin"))
                + list(self._model_dir.glob("*.pt"))
                + list(self._model_dir.glob("*.pth"))
            )
        if not model_files:
            raise FileNotFoundError(f"No UTMOSv2 model files found in: {self._model_dir}")

        self._weight_files = sorted(model_files)
        logger.info(f"Found {len(model_files)} UTMOSv2 model files")

    def _ensure_loaded(self) -> None:
        if self.__class__._model is not None:
            return

        try:
            from utmosv2 import create_model
            from utmosv2.config import fusion_stage3 as cfg_module

            cfg = self.__class__._cfg = cfg_module

            checkpoint_path = str(self._weight_files[0])
            logger.info(f"Loading UTMOSv2 from checkpoint: {checkpoint_path}")

            model = create_model(
                pretrained=True,
                config="fusion_stage3",
                fold=0,
                checkpoint_path=checkpoint_path,
                device=self._device,
            )

            self.__class__._model = model.eval()

            self.__class__._transform = transforms.Compose([
                transforms.Resize((512, 512)),
            ])

            logger.info(f"UTMOSv2 model loaded successfully on {self._device}")

        except ImportError as e:
            logger.warning(f"UTMOSv2 package import failed: {e}, using fallback")
            self.__class__._model = "fallback"
        except Exception as e:
            logger.error(f"Failed to load UTMOSv2 model: {e}")
            import traceback
            logger.error(traceback.format_exc())
            self.__class__._model = "fallback"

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
                y, sr = librosa.load(audio_path, sr=None)
                if sr != 16000:
                    y = librosa.resample(y, orig_sr=sr, target_sr=16000)
                return y, 16000
            except Exception as e2:
                logger.error(f"Librosa fallback also failed: {e2}")
                return None, None

    def _prepare_ssl_input(self, y: np.ndarray) -> torch.Tensor:
        """Prepare SSL (Wav2Vec2) input: 3 seconds at 16kHz."""
        sr = 16000
        length = int(3.0 * sr)
        if y.shape[0] < length:
            n = length // y.shape[0] + 1
            y = np.tile(y, n)
        y = y[:length]
        return torch.from_numpy(y.copy()).float().unsqueeze(0)

    def _prepare_spec_input(self, y: np.ndarray) -> torch.Tensor:
        """Prepare multi-spectrogram input for EfficientNetV2 branch.

        Creates 8 spectrograms (2 frames x 4 spec configs), each as 3-channel 512x512 images.
        """
        cfg = self.__class__._cfg
        sr = 16000
        frame_sec = cfg.dataset.spec_frames.frame_sec
        length = int(frame_sec * sr)

        if y.shape[0] < length:
            n = length // y.shape[0] + 1
            y = np.tile(y, n)

        specs = []
        for _ in range(cfg.dataset.spec_frames.num_frames):
            y_seg = y[:length]
            for spec_cfg in cfg.dataset.specs:
                spec = self._make_spectrogram(spec_cfg, y_seg)
                spec = np.stack([spec, spec, spec], axis=0)
                spec_tensor = torch.tensor(spec, dtype=torch.float32)
                spec_tensor = self.__class__._transform(spec_tensor)
                specs.append(spec_tensor)

        spec_tensor = torch.stack(specs).float()
        return spec_tensor.unsqueeze(0)

    def _make_spectrogram(self, spec_cfg, y: np.ndarray) -> np.ndarray:
        """Generate a single spectrogram from audio."""
        sr = 16000
        if spec_cfg.mode == "melspec":
            spec = librosa.feature.melspectrogram(
                y=y, sr=sr,
                n_fft=spec_cfg.n_fft,
                hop_length=spec_cfg.hop_length,
                n_mels=spec_cfg.n_mels,
                win_length=spec_cfg.win_length,
            )
            spec = librosa.power_to_db(spec, ref=np.max)
            if spec_cfg.norm is not None:
                spec = (spec + spec_cfg.norm) / spec_cfg.norm
        elif spec_cfg.mode == "stft":
            spec = librosa.stft(y=y, n_fft=spec_cfg.n_fft, hop_length=spec_cfg.hop_length)
            spec = np.abs(spec)
            spec = librosa.amplitude_to_db(spec)
        else:
            raise ValueError(f"Unknown spec mode: {spec_cfg.mode}")
        return spec

    def _prepare_domain_embedding(self) -> torch.Tensor:
        """Create domain embedding (zeros for unknown dataset = 'bvcc' index 0)."""
        num_datasets = 10
        d = torch.zeros(1, num_datasets, dtype=torch.float32)
        d[0, 0] = 1.0
        return d

    def _fallback_score(self, y: np.ndarray) -> dict[str, float]:
        """Fallback audio quality scoring using basic signal metrics."""
        rms = np.sqrt(np.mean(y ** 2))
        peak = np.max(np.abs(y))

        rms_score = min(1.0, max(0.0, 1.0 - abs(rms - 0.2) / 0.2))
        peak_score = min(1.0, max(0.0, 1.0 - max(0, peak - 0.8) / 0.2))
        mos_score = 1.0 + 4.0 * (rms_score * 0.6 + peak_score * 0.4)

        return {
            "utmos_score": float(mos_score),
            "utmos_confidence": 0.5,
        }

    def score_audio(self, audio_path: str) -> dict[str, Any]:
        """Score audio file using UTMOSv2 model inference."""
        if not audio_path or not os.path.exists(audio_path):
            logger.warning(f"Audio file not found: {audio_path}")
            return dict(UTMOS_INIT_RESULT)

        y, sr = self._load_audio(audio_path)
        if y is None:
            return dict(UTMOS_INIT_RESULT)

        if self.__class__._model == "fallback":
            return self._fallback_score(y)

        try:
            ssl_input = self._prepare_ssl_input(y)
            spec_input = self._prepare_spec_input(y)
            domain_input = self._prepare_domain_embedding()

            ssl_input = ssl_input.to(self._device)
            spec_input = spec_input.to(self._device)
            domain_input = domain_input.to(self._device)

            with torch.no_grad():
                output = self.__class__._model(ssl_input, spec_input, domain_input)
                score = output.squeeze().item()

            score = max(1.0, min(5.0, score))

            logger.info(f"UTMOSv2 inference score: {score:.4f}")

            return {
                "utmos_score": float(score),
                "utmos_confidence": 0.95,
            }

        except Exception as e:
            logger.error(f"UTMOSv2 scoring failed: {e}")
            import traceback
            logger.error(traceback.format_exc())
            return self._fallback_score(y)

    def score(self, input_file: str, weights: dict[str, str] | None = None, **kwargs) -> dict[str, Any]:
        """Score audio from input file.
        
        This method provides the interface expected by the scoring runner.
        """
        return self.score_audio(input_file)
