"""核心抽象层：ModelSpec、I/O 契约、Registry、环境管理、统一类型定义。"""

from ascend_inference.core.io import InputMode, OutputMode, InputSchema, OutputSchema
from ascend_inference.core.spec import ModelSpec
from ascend_inference.core.registry import ModelRegistry, registry
from ascend_inference.core.types import (
    Engine, Backend, Domain,
    normalize_domain, normalize_engine, normalize_backend, normalize_dir_name,
)

__all__ = [
    "InputMode", "OutputMode", "InputSchema", "OutputSchema",
    "ModelSpec", "ModelRegistry", "registry",
    "Engine", "Backend", "Domain",
    "normalize_domain", "normalize_engine", "normalize_backend", "normalize_dir_name",
]
