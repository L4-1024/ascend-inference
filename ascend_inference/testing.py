"""ascend-test 稳定契约子模块。

本模块导出 ascend-test 依赖的全部公共符号，作为稳定契约入口。
改动需同步 ascend-test 侧代码。

使用方式::

    from ascend_inference.testing import (
        ModelInfo, ModelSpec, OutputSchema,
        get_model_info, list_models, get_model_labels,
        get_output_schema, get_schema_for_domain,
        get_required_cards, get_config_path,
        ServerBackend, build_process_env, OutputOrganizer,
        RESERVED_LABELS,
    )
"""

from ascend_inference.api import (
    ModelInfo,
    list_models,
    get_model_info,
    get_model_labels,
    get_output_schema,
    get_required_cards,
    get_config_path,
    RESERVED_LABELS,
)
from ascend_inference.core.io import (
    InputSchema,
    OutputSchema,
    InputMode,
    OutputMode,
    get_schema_for_domain,
)
from ascend_inference.core.spec import ModelSpec
from ascend_inference.backends.server_backend import ServerBackend
from ascend_inference.core.env import build_process_env
from ascend_inference.core.output_organizer import OutputOrganizer

__all__ = [
    "ModelInfo",
    "ModelSpec",
    "OutputSchema",
    "InputSchema",
    "InputMode",
    "OutputMode",
    "list_models",
    "get_model_info",
    "get_model_labels",
    "get_output_schema",
    "get_schema_for_domain",
    "get_required_cards",
    "get_config_path",
    "ServerBackend",
    "build_process_env",
    "OutputOrganizer",
    "RESERVED_LABELS",
]
