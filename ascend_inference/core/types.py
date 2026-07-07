"""统一概念定义层。

定义 ascend-inference 和 ascend-test 共享的核心概念：
- Engine: 推理技术栈 (vllm, sglang, torch, onnx)
- Backend: 推理执行模式 (server, offline)
- Domain: 模型能力域 (nlp, vision_language, ...)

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
        """通过字符串获取对应的枚举值，支持旧名称映射。"""
        # 向后兼容: native → offline
        if value == "native":
            return cls.OFFLINE
        try:
            return cls(value)
        except ValueError:
            raise ValueError(f"不支持的推理模式: {value}。支持: {[b.value for b in cls]}")


class Domain(Enum):
    """模型能力域。"""
    NLP = "nlp"
    VISION_LANGUAGE = "vision_language"
    IMAGE_GENERATION = "image_generation"
    VIDEO_GENERATION = "video_generation"
    AUDIO_GENERATION = "audio_generation"
    AUDIO_UNDERSTANDING = "audio_understanding"
    SPEECH = "speech"
    SCORING = "scoring"
    OMNI = "omni"

    @classmethod
    def from_str(cls, value: str) -> Domain:
        """通过字符串获取对应的枚举值，支持旧名称映射。"""
        # 向后兼容映射
        legacy_map = {
            "llm": cls.NLP,
            "vlm": cls.VISION_LANGUAGE,
        }
        if value in legacy_map:
            return legacy_map[value]
        try:
            return cls(value)
        except ValueError:
            raise ValueError(f"不支持的能力域: {value}。支持: {[d.value for d in cls]}")


# ── 向后兼容映射 ─────────────────────────────────────────────────────

# 目录名映射: 旧目录名 → 新目录名
DIRECTORY_NAME_MAP = {
    "llm": "nlp",
    "vlm": "vision_language",
}

# Domain 值映射: 旧值 → 新值
DOMAIN_VALUE_MAP = {
    "llm": "nlp",
    "vlm": "vision_language",
}

# Engine 映射: ascend-test 旧引擎 → 新引擎
ENGINE_MAP = {
    "mindie-sd": "torch",
    "mindspeed-mm": "torch",
    "video-audio": "torch",
}

# Backend 映射: 旧值 → 新值
BACKEND_MAP = {
    "native": "offline",
}


def normalize_domain(value: str) -> str:
    """将 domain 值规范化为新名称。"""
    return DOMAIN_VALUE_MAP.get(value, value)


def normalize_engine(value: str) -> str:
    """将 engine 值规范化为新名称。"""
    return ENGINE_MAP.get(value, value)


def normalize_backend(value: str) -> str:
    """将 backend 值规范化为新名称。"""
    return BACKEND_MAP.get(value, value)


def normalize_dir_name(value: str) -> str:
    """将目录名规范化为新名称。"""
    return DIRECTORY_NAME_MAP.get(value, value)


__all__ = [
    "Engine",
    "Backend",
    "Domain",
    "DIRECTORY_NAME_MAP",
    "DOMAIN_VALUE_MAP",
    "ENGINE_MAP",
    "BACKEND_MAP",
    "normalize_domain",
    "normalize_engine",
    "normalize_backend",
    "normalize_dir_name",
]
