"""Emotion2Vec emotion recognition scorer.

Uses the emotion2vec_base_finetuned model from iic to predict emotions from audio.
Supports multiple emotion categories.

Note: On Ascend NPU, the model runs on CPU due to compatibility issues.
"""
from __future__ import annotations

import os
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

EMOTION2VEC_INIT_RESULT = {
    "emotion": "unknown",
    "confidence": -1.0,
}


class Emotion2VecScorer:
    """Emotion2Vec emotion recognition scorer.

    Uses the emotion2vec_base_finetuned model for audio emotion classification.
    """

    _model = None
    _processor = None

    def __init__(self):
        self.device = "cpu"  # Use CPU for compatibility

    def _load_model(self, model_path: str):
        """Load emotion2vec model and processor."""
        if self._model is None:
            logger.info(f"Loading emotion2vec model from {model_path}")
            try:
                from transformers import AutoModelForAudioClassification, AutoFeatureExtractor
                
                self._processor = AutoFeatureExtractor.from_pretrained(model_path)
                self._model = AutoModelForAudioClassification.from_pretrained(model_path)
                self._model.to(self.device)
                self._model.eval()
                logger.info("Emotion2vec model loaded successfully")
            except Exception as e:
                logger.error(f"Failed to load emotion2vec model: {e}")
                raise

    def score(self, audio_path: str, weights: dict[str, str] | str, **kwargs) -> dict[str, Any]:
        """Score audio file for emotion recognition.

        Args:
            audio_path: Path to audio file.
            weights: Model path (can be string or dict with 'model_path' key).
            **kwargs: Additional arguments.

        Returns:
            Dictionary with emotion predictions.
        """
        if not os.path.exists(audio_path):
            return {**EMOTION2VEC_INIT_RESULT, "error": f"Audio file not found: {audio_path}"}

        # Extract model path from weights
        if isinstance(weights, dict):
            model_path = weights.get("model_dir", weights.get("model_path", weights.get("_dir", "")))
        else:
            model_path = weights

        if not model_path:
            return {**EMOTION2VEC_INIT_RESULT, "error": "Model path not provided in weights"}

        try:
            self._load_model(model_path)

            # Load and preprocess audio
            logger.info(f"Processing audio: {audio_path}")
            audio, sr = librosa.load(audio_path, sr=16000, mono=True)
            
            # Extract features
            inputs = self._processor(audio, sampling_rate=16000, return_tensors="pt")
            inputs = {k: v.to(self.device) for k, v in inputs.items()}

            # Run inference
            with torch.no_grad():
                outputs = self._model(**inputs)
                logits = outputs.logits
                probs = torch.softmax(logits, dim=-1)
                
                # Get top prediction
                predicted_idx = probs.argmax(dim=-1).item()
                confidence = probs[0, predicted_idx].item()
                
                # Get label
                if hasattr(self._model.config, 'id2label'):
                    emotion = self._model.config.id2label[predicted_idx]
                else:
                    emotion = f"emotion_{predicted_idx}"

                result = {
                    "emotion": emotion,
                    "confidence": round(confidence, 4),
                    "all_emotions": self._model.config.id2label if hasattr(self._model.config, 'id2label') else {},
                    "all_scores": {
                        self._model.config.id2label.get(i, f"emotion_{i}"): round(p.item(), 4)
                        for i, p in enumerate(probs[0])
                    } if hasattr(self._model.config, 'id2label') else {},
                }

                logger.info(f"Emotion prediction: {emotion} (confidence: {confidence:.4f})")
                return result

        except Exception as e:
            logger.error(f"Emotion2vec scoring failed: {e}", exc_info=True)
            return {**EMOTION2VEC_INIT_RESULT, "error": str(e)}


# For backward compatibility
Emotion2vecScorer = Emotion2VecScorer
