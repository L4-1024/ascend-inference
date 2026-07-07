"""ModelSpec: 统一模型规格定义。

每个模型通过 ModelSpec 声明式定义，包含：
- 模型元数据（name, model_id, domain）
- 执行配置（backend, entry, env）
- I/O 契约（input_schema, output_schema）
- 运行参数（default_args, num_cards）
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

from ascend_inference.core.io import InputSchema, OutputSchema


@dataclass
class ModelSpec:
    """一个模型的完整规格声明。"""

    # ── 模型元数据 ──────────────────────────────────────────────────
    name: str
    """唯一标识，如 'glm-image-t2i'。"""

    model_id: str
    """ModelScope/HuggingFace ID，如 'ZhipuAI/GLM-Image'。"""

    domain: str
    """能力域，如 'image_generation', 'video_generation', 'scoring.video'。"""

    # ── 执行配置 ────────────────────────────────────────────────────
    backend: Literal["server", "native"]
    """执行模式：server (HTTP 服务) 或 native (一次性 Python 执行)。"""

    entry: str
    """推理入口模块路径，如 'ascend_inference.models.image_generation.glm_image'。
    对于 server 模式，此字段指向引擎配置路径。"""

    # ── I/O 契约 ────────────────────────────────────────────────────
    input_schema: InputSchema
    output_schema: OutputSchema

    # ── 运行参数 ────────────────────────────────────────────────────
    env: dict[str, str] = field(default_factory=dict)
    """环境变量设置。"""

    default_args: dict[str, Any] = field(default_factory=dict)
    """默认推理参数。"""

    num_cards: int = 1
    """所需 NPU 卡数。"""

    # ── 引擎特定字段 (仅 server 模式) ───────────────────────────────
    engine: str | None = None
    """引擎名称，如 'vllm', 'sglang'。仅 server 模式使用。"""

    def to_dict(self) -> dict[str, Any]:
        """序列化为字典。"""
        return {
            "name": self.name,
            "model_id": self.model_id,
            "domain": self.domain,
            "backend": self.backend,
            "entry": self.entry,
            "input_schema": {
                "mode": self.input_schema.mode.value,
                "required_fields": self.input_schema.required_fields,
                "optional_fields": self.input_schema.optional_fields,
            },
            "output_schema": {
                "mode": self.output_schema.mode.value,
                "expected_extensions": self.output_schema.expected_extensions,
                "min_size_bytes": self.output_schema.min_size_bytes,
                "required_json_keys": self.output_schema.required_json_keys,
            },
            "env": self.env,
            "default_args": self.default_args,
            "num_cards": self.num_cards,
            "engine": self.engine,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ModelSpec:
        """从字典反序列化。"""
        from ascend_inference.core.io import InputMode, OutputMode

        input_data = data.get("input_schema", {})
        output_data = data.get("output_schema", {})

        return cls(
            name=data["name"],
            model_id=data["model_id"],
            domain=data["domain"],
            backend=data["backend"],
            entry=data["entry"],
            input_schema=InputSchema(
                mode=InputMode(input_data.get("mode", "text")),
                required_fields=input_data.get("required_fields", []),
                optional_fields=input_data.get("optional_fields", []),
            ),
            output_schema=OutputSchema(
                mode=OutputMode(output_data.get("mode", "file")),
                expected_extensions=output_data.get("expected_extensions", []),
                min_size_bytes=output_data.get("min_size_bytes", 1024),
                required_json_keys=output_data.get("required_json_keys", []),
            ),
            env=data.get("env", {}),
            default_args=data.get("default_args", {}),
            num_cards=data.get("num_cards", 1),
            engine=data.get("engine"),
        )
