"""ascend: 昇腾 NPU 模型推理能力层。

公共 API 通过本模块导出，内部实现细节不对外暴露。

配置 API:
    - get_config_path: 解析配置引用为文件路径
    - list_configs: 列出可用配置
    - get_required_cards: 推断模型需要的 NPU 卡数

模型 API:
    - list_models: 列出可用模型（支持多维度过滤）
    - get_model_info: 获取单个模型详情
    - ModelInfo: 模型信息数据类

类型定义:
    - Engine: 推理引擎 (vllm, sglang, torch, onnx)
    - Backend: 推理模式 (server, offline)
    - Domain: 能力域 (llm, vision_language, ...)
"""

__version__ = "0.1.0"

# ── 公共 API 导出 ────────────────────────────────────────────────────────

from ascend_inference.api import (
    # 类型定义
    Engine, Backend, Domain,
    # 配置 API
    get_config_path,
    list_configs,
    get_required_cards,
    GlobalConfig,
    get_global_config,
    # 模型 API
    ModelInfo,
    list_models,
    get_model_info,
    get_model_labels,
    get_output_schema,
    # Labels
    RESERVED_LABELS,
    # 模型元数据 API
    get_model_release_date,
    get_model_meta_from_config,
    set_model_meta_in_config,
    fetch_and_update_model_meta,
    update_all_model_meta,
    validate_model_exists,
    get_model_url,
    clear_model_cache,
)

# ── 类型导出（供高级用户） ───────────────────────────────────────────────

from ascend_inference.core import (
    ModelSpec,
    InputSchema,
    OutputSchema,
    InputMode,
    OutputMode,
    get_schema_for_domain,
)

# ── 稳定契约导出（ascend-test 依赖） ─────────────────────────────────────
from ascend_inference.backends.server_backend import ServerBackend
from ascend_inference.core.env import build_process_env
from ascend_inference.core.output_organizer import OutputOrganizer

__all__ = [
    # 类型定义
    "Engine", "Backend", "Domain",
    # 配置 API
    "get_config_path",
    "list_configs",
    "get_required_cards",
    "GlobalConfig",
    "get_global_config",
    # 模型 API
    "ModelInfo",
    "list_models",
    "get_model_info",
    "get_model_labels",
    "get_output_schema",
    # Labels
    "RESERVED_LABELS",
    # 模型元数据 API
    "get_model_release_date",
    "get_model_meta_from_config",
    "set_model_meta_in_config",
    "fetch_and_update_model_meta",
    "update_all_model_meta",
    "validate_model_exists",
    "get_model_url",
    # 高级类型
    "ModelSpec",
    "InputSchema",
    "OutputSchema",
    "InputMode",
    "OutputMode",
    "get_schema_for_domain",
    # 稳定契约（ascend-test 依赖）
    "ServerBackend",
    "build_process_env",
    "OutputOrganizer",
]
