"""核心抽象层：ModelSpec、I/O 契约、Registry、环境管理。"""

from ascend_inference.core.io import InputMode, OutputMode, InputSchema, OutputSchema
from ascend_inference.core.spec import ModelSpec
from ascend_inference.core.registry import ModelRegistry, registry

__all__ = [
    "InputMode", "OutputMode", "InputSchema", "OutputSchema",
    "ModelSpec", "ModelRegistry", "registry",
]
