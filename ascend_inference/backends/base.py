"""后端抽象基类。"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

from ascend_inference.core.io import OutputMode
from ascend_inference.core.spec import ModelSpec


@dataclass
class InferenceResult:
    """推理结果。"""

    mode: OutputMode
    """输出模式。"""

    data: Any = None
    """输出数据：
    - TEXT 模式: str (响应文本)
    - FILE 模式: str (输出文件路径)
    - JSON 模式: dict (解析后的 JSON)
    - FILE_AND_JSON 模式: dict (包含 output_file 和元数据)
    """

    success: bool = True
    """推理是否成功。"""

    error_message: str = ""
    """错误消息（如果失败）。"""

    execution_time_sec: float = 0.0
    """执行耗时（秒）。"""

    metadata: dict[str, Any] = field(default_factory=dict)
    """额外元数据。"""


class Backend(ABC):
    """执行后端抽象基类。"""

    @abstractmethod
    def execute(self, spec: ModelSpec, inputs: dict[str, Any]) -> InferenceResult:
        """执行推理。

        Args:
            spec: 模型规格。
            inputs: 输入参数（来自 case.json 的 inputs 字段 + 运行时参数）。

        Returns:
            InferenceResult: 推理结果。
        """

    @abstractmethod
    def can_handle(self, spec: ModelSpec) -> bool:
        """判断是否能处理该模型规格。"""
