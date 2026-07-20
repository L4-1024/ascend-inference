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
    expected_extensions=[".png", ".jpg", ".jpeg", ".bmp"],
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


def get_schema_for_domain(domain: str) -> tuple[InputSchema, OutputSchema]:
    """根据 domain 返回合适的 InputSchema 和 OutputSchema。
    
    Args:
        domain: 模型能力域（如 llm, vision_language, omni 等）
        
    Returns:
        (InputSchema, OutputSchema) 元组
    """
    # LLM 模型：纯文本输入，文本输出
    if domain == "llm":
        return TEXT_INPUT, TEXT_OUTPUT
    
    # 视觉语言模型：文本+图片输入，文本输出
    elif domain == "vision_language":
        return MIXED_TEXT_FILE_INPUT, TEXT_OUTPUT
    
    # 全模态模型：文本+多种文件输入，文本输出
    elif domain == "omni":
        omni_input = InputSchema(
            mode=InputMode.MIXED,
            required_fields=["prompt"],
            optional_fields=["input_file", "audio_path", "video_path"],
        )
        return omni_input, TEXT_OUTPUT
    
    # 图像生成模型：文本输入，图片输出
    elif domain == "image_generation":
        return TEXT_INPUT, FILE_OUTPUT_IMAGE
    
    # 视频生成模型：文本输入，视频输出
    elif domain == "video_generation":
        return TEXT_INPUT, FILE_OUTPUT_VIDEO
    
    # 音频生成模型（TTS）：文本输入，音频输出
    elif domain == "audio_generation":
        return TEXT_INPUT, FILE_OUTPUT_AUDIO
    
    # 音频理解模型：音频+文本输入，文本输出
    elif domain == "audio_understanding":
        audio_input = InputSchema(
            mode=InputMode.MIXED,
            required_fields=["audio_path"],
            optional_fields=["prompt"],
        )
        return audio_input, TEXT_OUTPUT
    
    # 评分模型：文件输入，JSON 输出
    elif domain == "scoring":
        return FILE_INPUT, JSON_OUTPUT
    
    # 默认：纯文本输入输出
    else:
        return TEXT_INPUT, TEXT_OUTPUT
