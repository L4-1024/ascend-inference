"""全局路径配置：模型/输出/媒体评测权重目录。

整合原 ascend-test 的 global_config.json 与 ascend-inference 的 MODEL_DIR 环境变量机制，
统一由 ascend-inference 管理。ascend-test 退化为消费方。
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from typing import Any


def _get_global_config_path() -> str:
    """全局配置文件路径：项目根目录下 configs/global.json。"""
    pkg_root = os.path.dirname(os.path.abspath(__file__))  # .../ascend_inference/core
    return os.path.join(os.path.dirname(os.path.dirname(pkg_root)), "configs", "global.json")


# 默认评分模型分类定义
DEFAULT_SCORING_CATEGORIES = {
    "audio": "audio-evaluation",
    "video": "video-evaluation",
    "av_sync": "av-evaluation",
    "reward": "reward-evaluation",
}


@dataclass
class GlobalConfig:
    """全局路径配置。"""
    models: str
    outputs: str
    media_eval_models: str = ""
    scoring_categories: dict[str, str] = field(default_factory=dict)


def get_global_config() -> GlobalConfig:
    """加载全局配置，应用环境变量覆盖与 media_eval_models 兜底。

    环境变量优先级（逐键覆盖）：
      - GLOBAL_MODELS / GLOBAL_OUTPUTS / GLOBAL_MEDIA_EVAL_MODELS（ascend-test 既有约定）
      - MODEL_DIR（ascend-inference 既有约定，仅作用于 models，向后兼容）

    media_eval_models 兜底：当其指向目录不存在时，回退到 <models>/video-audio-models。
    """
    with open(_get_global_config_path(), "r", encoding="utf-8") as f:
        data: dict[str, Any] = json.load(f)

    # ascend-test 约定：GLOBAL_ + 键名大写
    for key in ("models", "outputs", "media_eval_models"):
        env_key = f"GLOBAL_{key.upper()}"
        if os.environ.get(env_key):
            data[key] = os.environ[env_key]

    # ascend-inference 约定：MODEL_DIR 作用于 models（仅当 GLOBAL_MODELS 未设置时）
    if os.environ.get("MODEL_DIR") and not os.environ.get("GLOBAL_MODELS"):
        data["models"] = os.environ["MODEL_DIR"]

    # media_eval_models 兜底
    media_eval_dir = data.get("media_eval_models", "")
    if not media_eval_dir or not os.path.isdir(media_eval_dir):
        fallback = os.path.join(data.get("models", ""), "video-audio-models")
        if os.path.isdir(fallback):
            data["media_eval_models"] = fallback

    # 加载评分模型分类定义，使用默认值兜底
    scoring_categories = data.get("scoring_categories", DEFAULT_SCORING_CATEGORIES.copy())

    return GlobalConfig(
        models=data.get("models", ""),
        outputs=data.get("outputs", ""),
        media_eval_models=data.get("media_eval_models", ""),
        scoring_categories=scoring_categories,
    )


def get_scoring_weight_path(category: str, model_name: str) -> str:
    """获取评分模型权重路径。

    Args:
        category: 评分模型分类（audio/video/av_sync/reward）
        model_name: 模型名称

    Returns:
        完整的权重路径

    Raises:
        ValueError: 如果分类不存在
    """
    config = get_global_config()
    
    if category not in config.scoring_categories:
        available = ", ".join(config.scoring_categories.keys())
        raise ValueError(
            f"未知的评分模型分类: {category}。可用分类: {available}"
        )
    
    category_dir = config.scoring_categories[category]
    return os.path.join(config.media_eval_models, category_dir, model_name)


def list_scoring_categories() -> dict[str, str]:
    """列出所有评分模型分类。

    Returns:
        分类名称到目录名的映射
    """
    config = get_global_config()
    return config.scoring_categories.copy()
