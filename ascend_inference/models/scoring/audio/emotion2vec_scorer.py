"""Emotion2Vec emotion recognition scorer.

Uses the emotion2vec_base_finetuned model from iic to predict emotions from audio.
Supports multiple emotion categories.

Note: On Ascend NPU, the model runs on CPU due to compatibility issues.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any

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
        """Load emotion2vec model and processor.

        iic/emotion2vec_base_finetuned 是 ModelScope/FunASR 格式（config.yaml +
        emotion2vec_base.pt），须用 funasr.AutoModel 加载，而非 transformers
        AutoModelForAudioClassification（后者要求 HF preprocessor_config.json）。
        """
        if self._model is None:
            logger.info(f"Loading emotion2vec model from {model_path}")
            try:
                from funasr import AutoModel

                self._model = AutoModel(
                    model=model_path,
                    trust_remote_code=True,
                    disable_update=True,
                    device=self.device,
                )
                logger.info("Emotion2vec model loaded successfully (funasr)")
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

            # funasr emotion2vec 推理
            logger.info(f"Processing audio: {audio_path}")
            res = self._model.generate(
                audio_path, granularity="utterance", extract_embedding=False
            )
            if not res:
                return {**EMOTION2VEC_INIT_RESULT, "error": "funasr returned empty result"}

            labels = res[0].get("labels", [])
            # funasr emotion2vec 返回按概率降序排列的情绪标签列表
            if isinstance(labels, list) and labels:
                emotion = labels[0]
                result = {
                    "emotion": emotion,
                    "confidence": 1.0,
                    "all_emotions": labels,
                }
            elif isinstance(labels, dict) and labels:
                emotion = max(labels, key=labels.get)
                result = {
                    "emotion": emotion,
                    "confidence": round(float(labels[emotion]), 4),
                    "all_scores": {k: round(float(v), 4) for k, v in labels.items()},
                }
            else:
                return {**EMOTION2VEC_INIT_RESULT, "error": f"Unexpected labels: {labels!r}"}

            logger.info(f"Emotion prediction: {result['emotion']}")
            return result

        except Exception as e:
            logger.error(f"Emotion2vec scoring failed: {e}", exc_info=True)
            return {**EMOTION2VEC_INIT_RESULT, "error": str(e)}


# For backward compatibility
Emotion2vecScorer = Emotion2VecScorer
