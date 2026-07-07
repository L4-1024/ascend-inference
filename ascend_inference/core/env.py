"""NPU 环境配置管理。

集中管理昇腾 NPU 相关的环境变量设置，避免在各处硬编码。
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Any


@dataclass
class NPUEnvironment:
    """NPU 环境配置。"""

    # ── 基础环境变量 ────────────────────────────────────────────────
    visible_devices: str = "0"
    """可见的 NPU 设备，如 '0' 或 '0,1,2,3'。"""

    # ── 内存管理 ────────────────────────────────────────────────────
    pytorch_npu_alloc_conf: str = "expandable_segments:True"
    """PyTorch NPU 内存分配配置。"""

    # ── 并行化控制 ──────────────────────────────────────────────────
    tokenizers_parallelism: str = "false"
    """Tokenizer 并行化开关。"""

    # ── 编译器配置 ──────────────────────────────────────────────────
    triton_ascend_disable: str = "1"
    """禁用 Triton Ascend（bisheng 编译器不可用时）。"""

    torchinductor_autograd_cache: str = "0"
    """禁用 torch AOT autograd 缓存。"""

    # ── 离线模式 ────────────────────────────────────────────────────
    hf_hub_offline: str = "1"
    """HuggingFace Hub 离线模式。"""

    transformers_offline: str = "1"
    """Transformers 离线模式。"""

    # ── 额外环境变量 ────────────────────────────────────────────────
    extra: dict[str, str] = field(default_factory=dict)
    """额外环境变量。"""

    def to_dict(self) -> dict[str, str]:
        """转换为环境变量字典。"""
        env = {
            "ASCEND_RT_VISIBLE_DEVICES": self.visible_devices,
            "PYTORCH_NPU_ALLOC_CONF": self.pytorch_npu_alloc_conf,
            "TOKENIZERS_PARALLELISM": self.tokenizers_parallelism,
            "TRITON_ASCEND_DISABLE": self.triton_ascend_disable,
            "TORCHINDUCTOR_AUTOGRAD_CACHE": self.torchinductor_autograd_cache,
            "HF_HUB_OFFLINE": self.hf_hub_offline,
            "TRANSFORMERS_OFFLINE": self.transformers_offline,
        }
        env.update(self.extra)
        return env

    def apply(self) -> None:
        """将环境变量应用到当前进程。"""
        for key, value in self.to_dict().items():
            os.environ[key] = value

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> NPUEnvironment:
        """从字典创建。"""
        return cls(
            visible_devices=data.get("ASCEND_RT_VISIBLE_DEVICES", "0"),
            pytorch_npu_alloc_conf=data.get("PYTORCH_NPU_ALLOC_CONF", "expandable_segments:True"),
            tokenizers_parallelism=data.get("TOKENIZERS_PARALLELISM", "false"),
            triton_ascend_disable=data.get("TRITON_ASCEND_DISABLE", "1"),
            torchinductor_autograd_cache=data.get("TORCHINDUCTOR_AUTOGRAD_CACHE", "0"),
            hf_hub_offline=data.get("HF_HUB_OFFLINE", "1"),
            transformers_offline=data.get("TRANSFORMERS_OFFLINE", "1"),
            extra={k: v for k, v in data.items() if k not in {
                "ASCEND_RT_VISIBLE_DEVICES",
                "PYTORCH_NPU_ALLOC_CONF",
                "TOKENIZERS_PARALLELISM",
                "TRITON_ASCEND_DISABLE",
                "TORCHINDUCTOR_AUTOGRAD_CACHE",
                "HF_HUB_OFFLINE",
                "TRANSFORMERS_OFFLINE",
            }},
        )


def build_process_env(model_env: dict[str, str] | None = None) -> dict[str, str]:
    """构建传递给子进程的环境变量。

    Args:
        model_env: 模型特定的环境变量（来自 ModelSpec.env）。

    Returns:
        合并后的环境变量字典。
    """
    env = os.environ.copy()

    # 应用默认 NPU 环境
    npu_env = NPUEnvironment()
    env.update(npu_env.to_dict())

    # 应用模型特定环境变量
    if model_env:
        env.update({str(k): str(v) for k, v in model_env.items()})

    return env
