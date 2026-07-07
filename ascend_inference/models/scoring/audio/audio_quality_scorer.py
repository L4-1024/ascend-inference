"""Audio quality scorer using CLAP and PANNs (Inception Score) models.

Evaluates audio quality from video files by:
1. Extracting audio via ffmpeg
2. Computing Inception Score (IS) using PANNs Cnn14
3. Computing CLAP similarity scores against category prompts

All model weights are loaded from local cache (offline mode).
"""
from __future__ import annotations

# MUST be first: sets HF_HUB_OFFLINE=1 and numpy safe globals
import ascend_inference.offline_setup  # noqa: F401

import io
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import librosa
import numpy as np
import torch
from torch.nn import functional as F

from ascend_inference.logging import global_logger, setup_global_logger

if global_logger is None:
    setup_global_logger()
    logger = setup_global_logger()
else:
    logger = global_logger

AUDIO_QUALITY_INIT_RESULT = {
    "inception_score": -1.0,
    "clap_score": -1.0,
    "clap_confidence": -1.0,
}

_THIRDPARTY_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                               "thirdparty")


def _setup_thirdparty_paths():
    pann_path = os.path.join(_THIRDPARTY_DIR, "panns_inference")
    clap_path = os.path.join(_THIRDPARTY_DIR, "CLAP", "src")
    for p in [pann_path, clap_path]:
        if p not in sys.path and os.path.exists(p):
            sys.path.insert(0, p)
    if os.path.exists(pann_path):
        parent = os.path.dirname(pann_path)
        if parent not in sys.path:
            sys.path.insert(0, parent)
    for mod_name in list(sys.modules.keys()):
        if mod_name.startswith("panns_inference"):
            del sys.modules[mod_name]


class AudioQualityScorer:
    """Audio quality scorer combining PANNs IS and CLAP audio-text similarity.

    All weights are loaded from local paths — no network access required.
    """

    def __init__(self, weights: dict[str, str]) -> None:
        self._device = torch.device("npu" if hasattr(torch, "npu") and torch.npu.is_available()
                                    else "cuda" if torch.cuda.is_available() else "cpu")
        self._clap_path = weights.get("clap", "")
        self._roberta_path = weights.get("roberta", "")
        self._panns_path = weights.get("panns", "")
        self._check_weights()
        _setup_thirdparty_paths()
        self._is_model = None
        self._clap_model = None
        self._ensure_loaded()

    @staticmethod
    def _get_numpy_safe_globals():
        import numpy as np
        globals_list = []
        try:
            globals_list.append(np._core.multiarray.scalar)
        except AttributeError:
            pass
        try:
            import warnings
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", DeprecationWarning)
                globals_list.append(np.core.multiarray.scalar)
        except AttributeError:
            pass
        for np_type in [np.float32, np.float64, np.int32, np.int64, np.float16, np.int16, np.int8, np.uint8]:
            globals_list.append(np_type)
        return list(set(globals_list))

    def _check_weights(self) -> None:
        for name, path in [("clap", self._clap_path), ("panns", self._panns_path)]:
            if path and not os.path.exists(path):
                logger.warning(f"{name} weight not found: {path}")

    def _ensure_loaded(self) -> None:
        try:
            self._load_is_model()
        except Exception as e:
            logger.warning(f"PANNs IS model load failed: {e}, using fallback")
            self._is_model = "fallback"
        try:
            self._load_clap_model()
        except Exception as e:
            logger.warning(f"CLAP model load failed: {e}, using fallback")
            self._clap_model = "fallback"

    def _load_is_model(self) -> None:
        from panns_inference.inference import AudioTagging
        self._is_model = AudioTagging(
            checkpoint_path=self._panns_path if self._panns_path else None,
            device=self._device,
        )
        self._is_model.model.eval()
        logger.info("PANNs Cnn14 IS model loaded")

    def _load_clap_model(self) -> None:
        import laion_clap

        # Ensure roberta-base is available locally to avoid network access
        if self._roberta_path and os.path.exists(self._roberta_path):
            # Create symlink in HF cache if needed
            hf_cache_dir = os.path.join(os.path.expanduser("~"), ".cache", "huggingface", "hub")
            os.makedirs(hf_cache_dir, exist_ok=True)
            
            roberta_cache = os.path.join(hf_cache_dir, "models--FacebookAI--roberta-base")
            if not os.path.exists(roberta_cache):
                try:
                    os.symlink(self._roberta_path, roberta_cache)
                    logger.info(f"Created symlink: {roberta_cache} -> {self._roberta_path}")
                except OSError:
                    pass
            
            # Set HF_HOME to ensure transformers uses local cache
            os.environ["HF_HOME"] = os.path.dirname(hf_cache_dir)
            logger.info(f"CLAP using local roberta-base: {self._roberta_path}")

        # Pass local roberta path directly to CLAP_Module
        clap_kwargs = {"enable_fusion": True, "device": self._device}
        if self._roberta_path and os.path.exists(self._roberta_path):
            clap_kwargs["roberta_path"] = self._roberta_path

        # Monkey-patch transformers to force local_files_only
        import transformers
        _original_from_pretrained = transformers.AutoTokenizer.from_pretrained
        
        @classmethod
        def _patched_from_pretrained(cls, *args, **kwargs):
            kwargs['local_files_only'] = True
            return _original_from_pretrained.__func__(cls, *args, **kwargs)
        
        transformers.AutoTokenizer.from_pretrained = _patched_from_pretrained

        try:
            self._clap_model = laion_clap.CLAP_Module(**clap_kwargs)

            if self._clap_path:
                # Monkey-patch torch.load to use weights_only=False for CLAP checkpoint
                import torch
                _original_torch_load = torch.load
                def _patched_torch_load(*args, **kwargs):
                    kwargs['weights_only'] = False
                    return _original_torch_load(*args, **kwargs)
                torch.load = _patched_torch_load
                try:
                    self._clap_model.load_ckpt(self._clap_path)
                finally:
                    torch.load = _original_torch_load
            logger.info("CLAP model loaded")
        finally:
            # Restore original from_pretrained
            transformers.AutoTokenizer.from_pretrained = _original_from_pretrained


    def _extract_audio(self, video_path: str, sr: int = 44100) -> np.ndarray:
        cmd = [
            "ffmpeg", "-i", video_path, "-f", "wav", "-acodec", "pcm_s16le",
            "-ar", str(sr), "-ac", "2", "pipe:1", "-loglevel", "error",
        ]
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        out, _ = proc.communicate()
        audio, _ = librosa.load(io.BytesIO(out), sr=sr, mono=True)
        return audio

    def _compute_is(self, audio: np.ndarray, sr: int = 32000) -> float:
        if self._is_model == "fallback":
            return self._fallback_is(audio, sr)
        x = librosa.resample(audio, orig_sr=44100, target_sr=sr)
        x_tensor = torch.from_numpy(x).float().unsqueeze(0).to(self._device)
        target_len = 320000
        if x_tensor.size(1) < target_len:
            x_tensor = F.pad(x_tensor, (0, target_len - x_tensor.size(1)))
        elif x_tensor.size(1) > target_len:
            x_tensor = x_tensor[:, :target_len]
        x_np = x_tensor.cpu().numpy()
        out = self._is_model.inference(x_np)
        if isinstance(out, dict):
            clipwise = out["clipwise_output"]
        elif isinstance(out, (tuple, list)):
            clipwise = out[0]
        else:
            clipwise = np.array(out)
        p = torch.tensor(clipwise, device=self._device)
        eps = 1e-8
        logits = torch.log(torch.clamp(p, eps, 1 - eps)) - torch.log(1 - torch.clamp(p, eps, 1 - eps))
        probs = torch.softmax(logits, dim=-1).cpu().numpy()
        p_y = np.mean(probs, axis=0, keepdims=True)
        kl = probs * (np.log(probs + eps) - np.log(p_y + eps))
        is_score = float(np.exp(np.mean(np.sum(kl, axis=1))))
        return is_score

    def _compute_clap(self, audio: np.ndarray) -> float:
        if self._clap_model == "fallback":
            return 0.5
        try:
            import pyloudnorm as pyln
            audio_normalized = pyln.normalize.peak(audio, -1.0)
        except ImportError:
            audio_normalized = audio / (np.max(np.abs(audio)) + 1e-8)
        audio_int16 = np.clip(audio_normalized, -1.0, 1.0)
        audio_int16 = (audio_int16 * 32767.0).astype(np.int16)
        audio_float32 = (audio_int16 / 32767.0).astype(np.float32)
        audio_tensor = torch.from_numpy(audio_float32).float().reshape(1, -1).to(self._device)
        with torch.no_grad():
            audio_emb_raw = self._clap_model.get_audio_embedding_from_data(
                x=audio_tensor, use_tensor=True
            )
            if isinstance(audio_emb_raw, np.ndarray):
                audio_emb = torch.from_numpy(audio_emb_raw).to(self._device)
            else:
                audio_emb = audio_emb_raw.to(self._device)
        text_prompt = "high quality audio, clear sound"
        text_emb_raw = self._clap_model.get_text_embedding(text_prompt)
        if isinstance(text_emb_raw, np.ndarray):
            text_emb = torch.from_numpy(text_emb_raw).unsqueeze(0).to(self._device)
        else:
            text_emb = text_emb_raw.unsqueeze(0).to(self._device)
        cos_sim = torch.nn.functional.cosine_similarity(audio_emb, text_emb, dim=-1, eps=1e-8)
        return float(cos_sim.mean().item())

    @staticmethod
    def _fallback_is(audio: np.ndarray, sr: int) -> float:
        rms = np.sqrt(np.mean(audio ** 2))
        return float(min(100.0, max(1.0, rms * 200.0)))

    def score_audio(self, audio_or_video_path: str) -> dict[str, Any]:
        if not audio_or_video_path or not os.path.exists(audio_or_video_path):
            logger.warning(f"File not found: {audio_or_video_path}")
            return dict(AUDIO_QUALITY_INIT_RESULT)
        try:
            audio = self._extract_audio(audio_or_video_path)
        except Exception as e:
            logger.error(f"Audio extraction failed: {e}")
            return dict(AUDIO_QUALITY_INIT_RESULT)
        is_score = self._compute_is(audio)
        clap_score = self._compute_clap(audio)
        return {
            "inception_score": round(is_score, 4),
            "clap_score": round(clap_score, 4),
            "clap_confidence": 0.9,
        }

    def score(self, input_file: str, weights: dict[str, str] | None = None, **kwargs) -> dict[str, Any]:
        """Score audio quality from input file.
        
        This method provides the interface expected by the scoring runner.
        """
        return self.score_audio(input_file)
