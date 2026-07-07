"""标准化 I/O 契约。

定义模型的输入输出规范，使得验证策略可以根据 OutputSchema.mode 自动选择，
无需 per-model-type 硬编码。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class InputMode(Enum):
    """输入模式。"""
    TEXT = "text"        # 纯文本 (LLM chat, TTS text)
    FILE = "file"        # 文件路径 (视频/音频/图片)
    MIXED = "mixed"      # 文本 + 文件 (VLM, TI2I)


class OutputMode(Enum):
    """输出模式。"""
    TEXT = "text"            # 文本响应 (LLM)
    FILE = "file"            # 文件产出 (图片/视频/音频)
    JSON = "json"            # 结构化评分 (scorers)
    FILE_AND_JSON = "both"   # 文件 + JSON 元数据 (TTS)


@dataclass(frozen=True)
class InputSchema:
    """声明模型需要什么输入。"""
    mode: InputMode
    required_fields: list[str] = field(default_factory=list)
    optional_fields: list[str] = field(default_factory=list)

    def validate_inputs(self, inputs: dict[str, Any]) -> list[str]:
        """校验输入是否满足要求，返回错误消息列表（空列表表示通过）。"""
        errors = []
        for f in self.required_fields:
            if f not in inputs or inputs[f] is None:
                errors.append(f"缺少必填输入字段: {f}")
        return errors


@dataclass(frozen=True)
class OutputSchema:
    """声明模型产出什么。"""
    mode: OutputMode
    expected_extensions: list[str] = field(default_factory=list)
    min_size_bytes: int = 1024
    required_json_keys: list[str] = field(default_factory=list)


# ── 预置的常用 Schema ──────────────────────────────────────────────

# 常见输入模式
TEXT_INPUT = InputSchema(mode=InputMode.TEXT, required_fields=["prompt"])
FILE_INPUT = InputSchema(mode=InputMode.FILE, required_fields=["input_file"])
MIXED_TEXT_FILE_INPUT = InputSchema(
    mode=InputMode.MIXED,
    required_fields=["prompt", "input_file"],
)

# 常见输出模式
TEXT_OUTPUT = OutputSchema(mode=OutputMode.TEXT)
FILE_OUTPUT_IMAGE = OutputSchema(
    mode=OutputMode.FILE,
    expected_extensions=[".jpg", ".jpeg", ".png", ".bmp"],
    min_size_bytes=1024,
)
FILE_OUTPUT_VIDEO = OutputSchema(
    mode=OutputMode.FILE,
    expected_extensions=[".mp4", ".avi", ".mov", ".mkv"],
    min_size_bytes=1024,
)
FILE_OUTPUT_AUDIO = OutputSchema(
    mode=OutputMode.FILE,
    expected_extensions=[".wav", ".mp3", ".flac", ".ogg"],
    min_size_bytes=512,
)
JSON_OUTPUT = OutputSchema(
    mode=OutputMode.JSON,
    expected_extensions=[".json"],
    min_size_bytes=1,
    required_json_keys=["success"],
)
FILE_AND_JSON_OUTPUT = OutputSchema(
    mode=OutputMode.FILE_AND_JSON,
    expected_extensions=[".json"],
    min_size_bytes=1,
    required_json_keys=["success"],
)
