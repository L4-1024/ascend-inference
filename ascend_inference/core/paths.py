"""全局路径配置：模型/输出/媒体评测权重目录。

整合原 ascend-test 的 global_config.json 与 ascend-inference 的 MODEL_DIR 环境变量机制，
统一由 ascend-inference 管理。ascend-test 退化为消费方。
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import Any


def _get_global_config_path() -> str:
    """全局配置文件路径：项目根目录下 configs/global.json。"""
    pkg_root = os.path.dirname(os.path.abspath(__file__))  # .../ascend_inference/core
    return os.path.join(os.path.dirname(os.path.dirname(pkg_root)), "configs", "global.json")


@dataclass
class GlobalConfig:
    """全局路径配置。"""
    models: str
    outputs: str
    media_eval_models: str = ""


def get_global_config() -> GlobalConfig:
    """加载全局配置，应用环境变量覆盖与 media_eval_models 兜底。

    环境变量优先级（逐键覆盖）：
      - GLOBAL_MODELS / GLOBAL_OUTPUTS / GLOBAL_MEDIA_EVAL_MODELS（ascend-test 既有约定）
      - MODEL_DIR（ascend-inference 既有约定，仅作用于 models，向后兼容）
      - ASCEND_MODEL_DIR（历史遗留，仅作用于 models，最低优先级）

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

    # 历史遗留：ASCEND_MODEL_DIR 作用于 models（最低优先级，仅当 GLOBAL_MODELS 与 MODEL_DIR 均未设置时）
    if os.environ.get("ASCEND_MODEL_DIR") and not os.environ.get("GLOBAL_MODELS") and not os.environ.get("MODEL_DIR"):
        data["models"] = os.environ["ASCEND_MODEL_DIR"]

    # media_eval_models 兜底
    media_eval_dir = data.get("media_eval_models", "")
    if not media_eval_dir or not os.path.isdir(media_eval_dir):
        fallback = os.path.join(data.get("models", ""), "video-audio-models")
        if os.path.isdir(fallback):
            data["media_eval_models"] = fallback

    return GlobalConfig(
        models=data.get("models", ""),
        outputs=data.get("outputs", ""),
        media_eval_models=data.get("media_eval_models", ""),
    )
