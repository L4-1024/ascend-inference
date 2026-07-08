"""NPU 环境配置管理。

集中管理昇腾 NPU 相关的环境变量设置，避免在各处硬编码。
"""

from __future__ import annotations

import glob
import os
import shutil
import subprocess
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any


@lru_cache(maxsize=1)
def is_npu_machine() -> bool:
    """检测当前机器是否配备昇腾 NPU 硬件。

    不依赖 MACHINE_TYPE 等环境变量，而是通过硬件检测判定：
      1. 昇腾官方工具 npu-smi 可用且 `npu-smi info` 正常返回（主检测）
      2. /dev/davinci* 设备文件存在（兜底）

    结果进程内缓存。

    Returns:
        True 表示当前机器存在昇腾 NPU 硬件。
    """
    # 1. npu-smi 命令（昇腾官方检测工具）
    npu_smi = shutil.which("npu-smi")
    if npu_smi:
        try:
            result = subprocess.run(
                [npu_smi, "info"],
                capture_output=True,
                text=True,
                timeout=10,
            )
            if result.returncode == 0:
                return True
        except (OSError, subprocess.SubprocessError):
            pass

    # 2. /dev/davinci* 设备文件兜底
    if glob.glob("/dev/davinci[0-9]*"):
        return True

    return False


def detect_all_npu_devices() -> str:
    """自动检测当前机器所有可用的 NPU 设备。

    检测优先级：
    1. 已设置的 ASCEND_RT_VISIBLE_DEVICES 环境变量（尊重用户/调度器预设）
    2. 从 /dev/davinci* 设备文件自动发现
    3. 回退到 "0"

    Returns:
        逗号分隔的设备 ID 字符串，如 "0,1,2,3" 或 "0"。
    """
    # 已显式设置则直接使用
    existing = os.environ.get("ASCEND_RT_VISIBLE_DEVICES")
    if existing:
        return existing

    # 从 /dev/davinci<N> 设备文件自动发现
    devices = []
    for path in glob.glob("/dev/davinci[0-9]*"):
        basename = os.path.basename(path)
        try:
            device_id = int(basename[len("davinci"):])
            devices.append(device_id)
        except ValueError:
            continue

    if devices:
        devices.sort()
        return ",".join(str(d) for d in devices)

    return "0"


@dataclass
class NPUEnvironment:
    """NPU 环境配置。"""

    # ── 基础环境变量 ────────────────────────────────────────────────
    visible_devices: str = ""
    """可见的 NPU 设备，如 '0' 或 '0,1,2,3'。空字符串表示自动检测全部设备。"""

    def __post_init__(self):
        if not self.visible_devices:
            self.visible_devices = detect_all_npu_devices()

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
            visible_devices=data.get("ASCEND_RT_VISIBLE_DEVICES", detect_all_npu_devices()),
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
