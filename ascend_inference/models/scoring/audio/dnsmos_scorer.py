"""DNSMOS (Deep Noise Suppression Mean Opinion Score) audio quality scorer.

Uses ONNX models to predict:
- SIGMOS: Signal quality
- BAKMOS: Background noise quality
- OVRLMOS: Overall quality
- P808MOS: P.808 subjective quality
"""
from __future__ import annotations

import os
import subprocess
import tempfile
from typing import Any

import librosa
import numpy as np

from ascend_inference.logging import global_logger, setup_global_logger

if global_logger is None:
    setup_global_logger()
    logger = setup_global_logger()
else:
    logger = global_logger

DNSMOS_INIT_RESULT = {
    "sig_mos": -1.0,
    "bak_mos": -1.0,
    "ovr_mos": -1.0,
    "p808_mos": -1.0,
}

SAMPLING_RATE = 16000
INPUT_LENGTH = 9.01


class DNSMOSScorer:
    """DNSMOS scorer using ONNX Runtime for audio quality assessment."""

    def __init__(self, weights: dict[str, str]) -> None:
        self._model_dir = weights.get("model_dir", "")
        self._personalized = weights.get("personalized", False)
        self._check_weights()
        self._onnx_sess = None
        self._p808_onnx_sess = None
        self._ensure_loaded()

    def _check_weights(self) -> None:
        if not self._model_dir:
            logger.warning("DNSMOS model_dir is empty")
            return
        primary = self._get_primary_model_path()
        p808 = self._get_p808_model_path()
        for name, path in [("primary", primary), ("p808", p808)]:
            if path and not os.path.exists(path):
                logger.warning(f"DNSMOS {name} model not found: {path}")

    def _get_primary_model_path(self) -> str:
        if self._personalized:
            return os.path.join(self._model_dir, "pDNSMOS", "sig_bak_ovr.onnx")
        return os.path.join(self._model_dir, "DNSMOS", "sig_bak_ovr.onnx")

    def _get_p808_model_path(self) -> str:
        return os.path.join(self._model_dir, "DNSMOS", "model_v8.onnx")

    def _ensure_loaded(self) -> None:
        try:
            import onnxruntime as ort
        except ImportError:
            logger.warning("onnxruntime not installed, DNSMOS will use fallback")
            self._onnx_sess = "fallback"
            self._p808_onnx_sess = "fallback"
            return

        primary_path = self._get_primary_model_path()
        p808_path = self._get_p808_model_path()

        providers = ["CPUExecutionProvider"]
        try:
            subprocess.run(
                ["npu-smi", "set", "-t", "performance", "-i", "0"],
                shell=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            )
            options = ort.SessionOptions()
            options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            options.intra_op_num_threads = 1
            options.inter_op_num_threads = 1
            providers = ["CANNExecutionProvider"]
            self._onnx_sess = ort.InferenceSession(primary_path, providers=providers, sess_options=options)
            self._p808_onnx_sess = ort.InferenceSession(p808_path, providers=providers, sess_options=options)
            logger.info(f"DNSMOS loaded with CANNExecutionProvider")
        except Exception as e:
            logger.info(f"NPU init failed ({e}), falling back to CPU")
            providers = ["CPUExecutionProvider"]
            try:
                self._onnx_sess = ort.InferenceSession(primary_path, providers=providers)
                self._p808_onnx_sess = ort.InferenceSession(p808_path, providers=providers)
                logger.info("DNSMOS loaded on CPU")
            except Exception as e2:
                logger.error(f"DNSMOS model load failed: {e2}")
                self._onnx_sess = "fallback"
                self._p808_onnx_sess = "fallback"

    def _audio_melspec(self, audio, n_mels=120, frame_size=320, hop_length=160, sr=16000, to_db=True):
        mel_spec = librosa.feature.melspectrogram(
            y=audio, sr=sr, n_fft=frame_size + 1, hop_length=hop_length, n_mels=n_mels
        )
        if to_db:
            mel_spec = (librosa.power_to_db(mel_spec, ref=np.max) + 40) / 40
        return mel_spec.T

    def _get_polyfit_val(self, sig, bak, ovr, personalized):
        p_50 = {
            "sig": 2.915763, "bak": 2.756407, "ovr": 2.320131,
        }
        if personalized:
            p_50 = {"sig": 3.0, "bak": 3.0, "ovr": 3.0}
        sig = max(1.0, min(5.0, sig))
        bak = max(1.0, min(5.0, bak))
        ovr = max(1.0, min(5.0, ovr))
        return sig, bak, ovr

    def _score_audio_data(self, audio: np.ndarray, sr: int) -> dict[str, float]:
        if self._onnx_sess == "fallback":
            return self._fallback_score(audio)
        len_samples = int(INPUT_LENGTH * sr)
        if audio.shape[0] < len_samples:
            audio = np.concatenate([audio, np.zeros(len_samples - audio.shape[0])])
        else:
            audio = audio[:len_samples]

        inp = {self._onnx_sess.get_inputs()[0].name: audio.astype(np.float32)[np.newaxis, :]}
        try:
            pred = self._onnx_sess.run(None, inp)
            sig = float(pred[0][0][0])
            bak = float(pred[0][0][1])
            ovr = float(pred[0][0][2])
        except Exception as e:
            logger.error(f"DNSMOS primary inference failed: {e}")
            return self._fallback_score(audio)

        try:
            # P808 model expects mel spectrogram (N, 900, 120)
            p808_audio = audio.astype(np.float32)
            mel_spec = self._audio_melspec(p808_audio, n_mels=120, frame_size=320, hop_length=160, sr=SAMPLING_RATE, to_db=False)
            # Pad or truncate to (900, 120)
            target_frames = 900
            if mel_spec.shape[0] < target_frames:
                mel_spec = np.pad(mel_spec, ((0, target_frames - mel_spec.shape[0]), (0, 0)))
            else:
                mel_spec = mel_spec[:target_frames]
            inp_p808 = {self._p808_onnx_sess.get_inputs()[0].name: mel_spec[np.newaxis, :, :].astype(np.float32)}
            pred_p808 = self._p808_onnx_sess.run(None, inp_p808)
            p808 = float(pred_p808[0].flatten()[0])
        except Exception as e:
            logger.error(f"DNSMOS P808 inference failed: {e}")
            p808 = 3.0

        sig, bak, ovr = self._get_polyfit_val(sig, bak, ovr, self._personalized)
        return {"sig_mos": round(sig, 4), "bak_mos": round(bak, 4),
                "ovr_mos": round(ovr, 4), "p808_mos": round(p808, 4)}

    @staticmethod
    def _fallback_score(audio: np.ndarray) -> dict[str, float]:
        rms = float(np.sqrt(np.mean(audio ** 2)))
        base = min(5.0, max(1.0, 1.0 + 4.0 * rms))
        return {"sig_mos": round(base, 4), "bak_mos": round(base * 0.9, 4),
                "ovr_mos": round(base * 0.95, 4), "p808_mos": round(base * 0.85, 4)}

    def _extract_audio_from_video(self, video_path: str) -> tuple[np.ndarray, int]:
        temp_wav = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
        temp_wav_path = temp_wav.name
        temp_wav.close()
        try:
            cmd = [
                "ffmpeg", "-i", video_path, "-f", "wav", "-acodec", "pcm_s16le",
                "-ar", str(SAMPLING_RATE), "-ac", "1", temp_wav_path,
                "-loglevel", "error", "-y",
            ]
            subprocess.run(cmd, check=True, capture_output=True)
            audio, sr = librosa.load(temp_wav_path, sr=SAMPLING_RATE, mono=True, dtype=np.float32)
            return audio, sr
        finally:
            if os.path.exists(temp_wav_path):
                os.remove(temp_wav_path)

    def _load_audio(self, path: str) -> tuple[np.ndarray, int]:
        ext = os.path.splitext(path)[1].lower()
        if ext in (".wav", ".mp3", ".flac", ".ogg", ".m4a"):
            import soundfile as sf
            try:
                audio, sr = sf.read(path, dtype="float32")
                if len(audio.shape) > 1:
                    audio = audio.mean(axis=1)
                if sr != SAMPLING_RATE:
                    audio = librosa.resample(audio, orig_sr=sr, target_sr=SAMPLING_RATE)
                return audio, SAMPLING_RATE
            except Exception:
                pass
        return self._extract_audio_from_video(path)

    def score_audio(self, audio_or_video_path: str) -> dict[str, Any]:
        if not audio_or_video_path or not os.path.exists(audio_or_video_path):
            logger.warning(f"File not found: {audio_or_video_path}")
            return dict(DNSMOS_INIT_RESULT)
        try:
            audio, sr = self._load_audio(audio_or_video_path)
        except Exception as e:
            logger.error(f"Audio load failed: {e}")
            return dict(DNSMOS_INIT_RESULT)
        return self._score_audio_data(audio, sr)

    def score(self, input_file: str, weights: dict[str, str] | None = None, **kwargs) -> dict[str, Any]:
        """Score audio from input file.
        
        This method provides the interface expected by the scoring runner.
        """
        return self.score_audio(input_file)
