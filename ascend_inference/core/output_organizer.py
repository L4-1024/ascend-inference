"""输出目录组织器：按日期和模型组织输出。

核心职责：
- 按日期组织输出目录：{outputs_root}/ascend-inference/{YYYY-MM-DD}/
- 输出文件以模型名命名，如 qwen-image.png
- 自动生成 metadata.json 记录推理元信息

目录结构：
    {outputs_root}/ascend-inference/{YYYY-MM-DD}/{domain}/
        ├── {model_name}.{ext}      # 推理产出文件
        └── {model_name}.json       # 推理元信息
"""

from __future__ import annotations

import json
import logging
import os
from dataclasses import dataclass, field, asdict
from datetime import datetime
from typing import Any

logger = logging.getLogger(__name__)


@dataclass
class InferenceMetadata:
    """单次推理的元信息记录。"""

    model_name: str
    model_id: str
    domain: str
    engine: str = ""
    backend: str = "offline"

    # 输入参数
    input_params: dict[str, Any] = field(default_factory=dict)

    # 输出信息
    output_files: list[str] = field(default_factory=list)

    # 时间信息
    timestamp: str = ""
    start_time: float = 0.0
    end_time: float = 0.0
    inference_time_sec: float = 0.0

    # 状态
    success: bool = True
    error_message: str = ""

    # 环境信息
    hostname: str = ""
    gpu_device: str = ""

    def to_dict(self) -> dict[str, Any]:
        """序列化为字典（排除空值）。"""
        d = asdict(self)
        return {k: v for k, v in d.items() if v not in (None, "", [], {})}


class OutputOrganizer:
    """管理推理输出的目录结构。

    输出目录：{outputs_root}/ascend-inference/{YYYY-MM-DD}/{domain}/
    输出文件：{model_name}.{ext}
    元信息：{model_name}.json
    """

    def __init__(
        self,
        outputs_root: str,
        domain: str,
        model_name: str,
    ):
        """初始化输出组织器。

        Args:
            outputs_root: 输出根目录（如 /data/outputs）。
            domain: 能力域（如 image_generation, scoring）。
            model_name: 模型名称（如 qwen-image）。
        """
        self.outputs_root = outputs_root
        self.domain = domain
        self.model_name = model_name
        
        now = datetime.now()
        self.date_str = now.strftime("%Y-%m-%d")
        self.timestamp = now.strftime("%H:%M:%S")

        # 计算目录路径：{outputs_root}/ascend-inference/{date}/{domain}/
        self.output_dir = os.path.join(outputs_root, "ascend-inference", self.date_str, domain)

    def prepare_output_dir(self) -> str:
        """创建输出目录。

        Returns:
            输出目录的绝对路径。
        """
        os.makedirs(self.output_dir, exist_ok=True)
        logger.info(f"输出目录：{self.output_dir}")
        return self.output_dir

    def get_output_path(self, extension: str = "") -> str:
        """获取输出文件的完整路径。

        Args:
            extension: 文件扩展名（含点号，如 .png）。

        Returns:
            输出文件的完整路径，文件名为 {model_name}{extension}。
        """
        return os.path.join(self.output_dir, f"{self.model_name}{extension}")

    def get_metadata_path(self) -> str:
        """获取元信息文件的完整路径。

        Returns:
            metadata.json 的完整路径，文件名为 {model_name}.json。
        """
        return os.path.join(self.output_dir, f"{self.model_name}.json")

    def write_metadata(self, metadata: InferenceMetadata) -> str:
        """将推理元信息写入 {model_name}.json。

        Args:
            metadata: 推理元信息。

        Returns:
            元信息文件的路径。
        """
        meta_path = self.get_metadata_path()
        with open(meta_path, "w", encoding="utf-8") as f:
            json.dump(metadata.to_dict(), f, indent=2, ensure_ascii=False)
        logger.info(f"元信息已保存：{meta_path}")
        return meta_path

    def finalize(self, metadata: InferenceMetadata) -> dict[str, str]:
        """完成本次推理的输出整理。

        写入元信息文件。

        Args:
            metadata: 推理元信息。

        Returns:
            包含 output_dir, metadata_path 的字典。
        """
        meta_path = self.write_metadata(metadata)
        return {
            "output_dir": self.output_dir,
            "metadata_path": meta_path,
        }


def create_organizer(
    outputs_root: str,
    domain: str,
    model_name: str,
) -> OutputOrganizer:
    """便捷工厂函数：创建输出组织器并准备输出目录。

    Args:
        outputs_root: 输出根目录。
        domain: 能力域。
        model_name: 模型名称。

    Returns:
        已准备好输出目录的 OutputOrganizer 实例。
    """
    organizer = OutputOrganizer(outputs_root, domain, model_name)
    organizer.prepare_output_dir()
    return organizer
