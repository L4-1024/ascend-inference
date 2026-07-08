"""统一概念定义层。

定义 ascend-inference 和 ascend-test 共享的核心概念：
- Engine: 推理技术栈 (vllm, sglang, torch, onnx)
- Backend: 推理执行模式 (server, offline)
- Domain: 模型能力域 (llm, vision_language, ...)

所有外部使用者通过 `from ascend_inference.core.types import ...` 访问。
"""

from __future__ import annotations

from enum import Enum


class Engine(Enum):
    """推理引擎/技术栈。"""
    VLLM = "vllm"
    SGLANG = "sglang"
    TORCH = "torch"
    ONNX = "onnx"

    @classmethod
    def from_str(cls, value: str) -> Engine:
        """通过字符串获取对应的枚举值。"""
        try:
            return cls(value)
        except ValueError:
            raise ValueError(f"不支持的引擎类型: {value}。支持: {[e.value for e in cls]}")


class Backend(Enum):
    """推理执行模式。"""
    SERVER = "server"
    OFFLINE = "offline"

    @classmethod
    def from_str(cls, value: str) -> Backend:
        """通过字符串获取对应的枚举值。"""
        try:
            return cls(value)
        except ValueError:
            raise ValueError(f"不支持的推理模式: {value}。支持: {[b.value for b in cls]}")


class Domain(Enum):
    """模型能力域。"""
    LLM = "llm"
    VISION_LANGUAGE = "vision_language"
    IMAGE_GENERATION = "image_generation"
    VIDEO_GENERATION = "video_generation"
    AUDIO_GENERATION = "audio_generation"
    AUDIO_UNDERSTANDING = "audio_understanding"
    SCORING = "scoring"
    OMNI = "omni"

    @classmethod
    def from_str(cls, value: str) -> Domain:
        """通过字符串获取对应的枚举值。"""
        try:
            return cls(value)
        except ValueError:
            raise ValueError(f"不支持的能力域: {value}。支持: {[d.value for d in cls]}")


__all__ = [
    "Engine",
    "Backend",
    "Domain",
]
