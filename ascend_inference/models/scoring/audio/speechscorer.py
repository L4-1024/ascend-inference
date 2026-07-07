"""
SpeechScorer - 综合语音质量评分器
基于 UTMOS 等 MOS 预测模型的封装，提供综合语音质量评分
"""
import os
import json
import numpy as np
from typing import Any

DEVICE = "cpu"


class SpeechScorer:
    """综合语音质量评分器，融合多个 MOS 预测模型"""

    def __init__(self, weights: dict):
        self._weights = weights
        self._utmos_scorer = None
        self._ensure_loaded()

    def _ensure_loaded(self):
        """延迟加载底层评分器"""
        from ascend_inference.models.scoring.audio.utmos_scorer import UTMOSv2Scorer
        utmos_weights = {"utmos_model_dir": self._weights.get("utmos_model_dir", "")}
        self._utmos_scorer = UTMOSv2Scorer(weights=utmos_weights)

    def score_audio(self, audio_path: str) -> dict:
        """
        对音频文件进行综合质量评分
        
        Args:
            audio_path: 音频文件路径
            
        Returns:
            dict: 包含综合 MOS 评分和各维度评分
        """
        if not os.path.exists(audio_path):
            return {
                "error": f"Audio file not found: {audio_path}",
                "success": False,
            }

        # 获取 UTMOS 基础评分
        utmos_result = self._utmos_scorer.score_audio(audio_path)
        utmos_score = utmos_result.get("utmos_score", 0.0)
        utmos_confidence = utmos_result.get("utmos_confidence", 0.0)

        # 计算综合评分（基于 UTMOS 的加权评分）
        # SpeechScorer 提供标准化的 MOS 评分输出
        overall_mos = round(utmos_score, 4)
        
        # 根据 MOS 分数给出质量等级
        if overall_mos >= 4.0:
            quality_level = "excellent"
        elif overall_mos >= 3.0:
            quality_level = "good"
        elif overall_mos >= 2.0:
            quality_level = "fair"
        elif overall_mos >= 1.0:
            quality_level = "poor"
        else:
            quality_level = "bad"

        return {
            "speechscorer_overall_mos": overall_mos,
            "speechscorer_confidence": utmos_confidence,
            "speechscorer_quality_level": quality_level,
            "utmos_score": utmos_score,
            "utmos_confidence": utmos_confidence,
            "audio_file": os.path.basename(audio_path),
            "success": True,
        }

    def score(self, input_file: str, weights: dict[str, str] | None = None, **kwargs) -> dict[str, Any]:
        """Score audio from input file.
        
        This method provides the interface expected by the scoring runner.
        """
        return self.score_audio(input_file)
