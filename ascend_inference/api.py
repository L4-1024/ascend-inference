"""ascend 公共 API 层。

定义所有对外暴露的接口，隔离内部实现细节。
外部使用者只需 from ascend_inference import ... 即可访问这些 API。
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ascend_inference.core.types import (
    Engine, Backend, Domain,
)
from ascend_inference.core.paths import GlobalConfig, get_global_config
from ascend_inference.core.model_metadata import (
    clear_model_cache,
    get_model_release_date as _orig_get_model_release_date,
    get_model_meta_from_config,
    set_model_meta_in_config,
    fetch_and_update_model_meta,
    update_all_model_meta,
    validate_model_exists as _orig_validate_model_exists,
    get_model_url as _orig_get_model_url,
)



# ── Labels 词汇表 ──────────────────────────────────────────────────────────
# labels 是测试/生命周期标签，与 meta.tags（ModelScope 业务标签）区分。
RESERVED_LABELS = ("broken", "sunset", "deprecated")
"""保留 labels 词汇：broken（跑不通）、sunset（已下线）、deprecated（已弃用）。"""

# ── 配置 API ─────────────────────────────────────────────────────────────

def _get_configs_root() -> str:
    """获取配置文件根目录（项目根目录下的 configs/）。"""
    pkg_root = os.path.dirname(os.path.abspath(__file__))
    return os.path.join(os.path.dirname(pkg_root), "configs")


def get_config_path(config_ref: str) -> str:
    """将配置引用解析为绝对文件路径。

    支持以下格式：
    - 点分路径: "configs.vllm.llm.qwen3.5-0.8b"
    - 向后兼容: "configs.vllm.llm.qwen3.5-0.8b" (nlp → llm)
    - 完整路径: "ascend.configs.vllm.llm.qwen3.5-0.8b"
    - 斜杠路径: "configs/vllm/llm/qwen3.5-0.8b"
    - 简化路径: "vllm.llm.qwen3.5-0.8b"

    Args:
        config_ref: 配置引用字符串。

    Returns:
        配置 JSON 文件的绝对路径。

    Raises:
        FileNotFoundError: 配置文件不存在。
    """
    ref = config_ref
    # 向后兼容：移除 ascend.configs / ascend. 前缀
    if ref.startswith("ascend.configs."):
        ref = ref[len("ascend.configs."):]
    elif ref.startswith("ascend."):
        ref = ref[len("ascend."):]
    # 移除 configs. 前缀
    if ref.startswith("configs."):
        ref = ref[len("configs."):]
    # 也支持斜杠格式
    ref = ref.replace("/", ".")
    if ref.startswith("configs/"):
        ref = ref[len("configs/"):]

    parts = ref.split(".")

    if len(parts) >= 2:
        pass  # 目录名已标准化

    configs_root = _get_configs_root()

    # 渐进式解析：尝试不同的目录/文件名分割点
    for split_idx in range(len(parts) - 1, 0, -1):
        dir_parts = parts[:split_idx]
        file_parts = parts[split_idx:]
        filename = ".".join(file_parts) + ".json"
        path = os.path.join(configs_root, *dir_parts, filename)
        if os.path.isfile(path):
            return path

    # 如果渐进式解析失败，尝试直接拼接所有部分为路径
    path = os.path.join(configs_root, *parts) + ".json"
    if os.path.isfile(path):
        return path

    raise FileNotFoundError(f"配置文件不存在 (引用: {config_ref})")


def list_configs(engine: str | None = None, model_type: str | None = None) -> list[str]:
    """列出可用的引擎配置。

    Args:
        engine: 引擎名称过滤 (如 'vllm', 'sglang', 'torch')。
        model_type: 模型类型过滤，支持新旧名称 (如 'llm' 或 'nlp')。

    Returns:
        配置引用列表（使用新目录名）。
    """
    configs_root = _get_configs_root()
    results = []

    normalized_engine = engine
    normalized_type = model_type

    for root, dirs, files in os.walk(configs_root):
        for f in files:
            if not f.endswith(".json"):
                continue
            rel = os.path.relpath(os.path.join(root, f), configs_root)
            rel_parts = rel.replace(os.sep, "/").split("/")

            # 规范化目录名
            normalized_parts = rel_parts
            normalized_parts[-1] = normalized_parts[-1].removesuffix(".json")
            ref = "configs." + ".".join(normalized_parts)

            parts = ref.split(".")
            if normalized_engine and len(parts) >= 2 and parts[1] != normalized_engine:
                continue
            if normalized_type and len(parts) >= 3 and parts[2] != normalized_type:
                continue

            results.append(ref)

    return sorted(results)


def get_required_cards(config_ref: str) -> int:
    """从配置中推断模型需要的 NPU 卡数。

    推断规则：
    - torch: 直接读取 num_cards 字段
    - vLLM: tensor-parallel-size × data-parallel-size
    - SGLang: tp-size × dp-size

    Args:
        config_ref: 配置引用字符串。

    Returns:
        需要的 NPU 卡数。
    """
    config_path = get_config_path(config_ref)
    with open(config_path, 'r', encoding='utf-8') as f:
        config = json.load(f)

    # torch 格式：直接指定 num_cards
    if "num_cards" in config:
        return config["num_cards"]

    server = config.get("server", {})

    # vLLM 格式
    tp = server.get("tensor-parallel-size", 1)
    dp = server.get("data-parallel-size", 1)

    # SGLang 格式（如果 vLLM 参数不存在）
    if tp == 1 and dp == 1:
        tp = server.get("tp-size", 1)
        dp = server.get("dp-size", 1)

    return tp * dp

# ── 模型 API ─────────────────────────────────────────────────────────────

@dataclass
class ModelInfo:
    """模型信息。"""
    name: str
    """模型名称（从配置引用推导）。"""
    config_ref: str
    """配置引用，如 'configs.vllm.llm.qwen3.5-0.8b'。"""
    engine: str
    """引擎名称，如 'vllm', 'sglang', 'torch'。"""
    domain: str
    """能力域，如 'llm', 'vision_language', 'omni'。"""
    num_cards: int
    """需要的 NPU 卡数。"""
    port: int | None = None
    """服务端口。"""
    model_id: str = ""
    """ModelScope/HuggingFace 模型 ID，如 'Qwen/Qwen3.5-27B'。"""
    trust_remote_code: bool = False
    """是否信任远程代码。"""
    labels: list[str] = field(default_factory=list)
    """测试/生命周期标签，如 ['broken']、['deprecated']。与 meta.tags 区分。"""

    @property
    def model_type(self) -> str:
        """向后兼容属性，等同于 domain。"""
        return self.domain

    def to_dict(self) -> dict[str, Any]:
        """序列化为字典。"""
        return {
            "name": self.name,
            "config_ref": self.config_ref,
            "engine": self.engine,
            "domain": self.domain,
            "model_type": self.domain,
            "num_cards": self.num_cards,
            "port": self.port,
            "model_id": self.model_id,
            "trust_remote_code": self.trust_remote_code,
            "labels": self.labels,
        }


def list_models(
    engine: str | None = None,
    model_type: str | None = None,
    domain: str | None = None,
    min_cards: int | None = None,
    max_cards: int | None = None,
) -> list[ModelInfo]:
    """列出可用模型。

    从配置文件中提取模型信息，支持多维度过滤。

    Args:
        engine: 引擎名称过滤 (如 'vllm', 'sglang', 'torch')。
        model_type: 模型类型过滤（向后兼容，等同于 domain 参数）。
        domain: 能力域过滤 (如 'llm', 'vision_language', 'omni')。
        min_cards: 最小卡数过滤。
        max_cards: 最大卡数过滤。

    Returns:
        ModelInfo 列表。
    """
    # model_type 和 domain 合并，优先使用 domain
    type_filter = domain or model_type
    config_refs = list_configs(engine=engine, model_type=type_filter)
    models = []

    for ref in config_refs:
        try:
            info = _parse_model_info(ref)
            if min_cards is not None and info.num_cards < min_cards:
                continue
            if max_cards is not None and info.num_cards > max_cards:
                continue
            models.append(info)
        except Exception:
            # 跳过无法解析的配置
            continue

    return models


def get_model_info(config_ref: str) -> ModelInfo:
    """获取单个模型的详细信息。

    Args:
        config_ref: 配置引用字符串。

    Returns:
        ModelInfo 实例。

    Raises:
        FileNotFoundError: 配置文件不存在。
    """
    return _parse_model_info(config_ref)


def _get_model_id(config: dict) -> str:
    """从配置中解析 model_id。

    model_id 统一来源于 meta.model_id（modelscope 元数据缓存），不再读取顶层 model_id。
    """
    meta = config.get('meta') or {}
    if isinstance(meta, dict):
        return meta.get('model_id', '') or ''
    return ''


def _parse_model_info(config_ref: str) -> ModelInfo:
    """从配置引用解析模型信息。"""
    config_path = get_config_path(config_ref)
    with open(config_path, 'r', encoding='utf-8') as f:
        config = json.load(f)

    # 解析配置引用获取 engine 和 domain
    # configs.vllm.llm.xxx -> engine=vllm, domain=llm
    parts = config_ref.split(".")
    engine = parts[1] if len(parts) >= 2 else "unknown"
    domain = parts[2] if len(parts) >= 3 else "unknown"

    # 从配置引用提取模型名称
    if len(parts) > 3:
        name = ".".join(parts[3:])
    elif parts:
        name = parts[-1]
    else:
        name = "unknown"

    server = config.get('server', {})
    num_cards = get_required_cards(config_ref)
    model_id = _get_model_id(config)

    # 读取 labels（测试/生命周期标签）
    meta = config.get('meta') or {}
    labels = meta.get('labels', []) if isinstance(meta, dict) else []
    if not isinstance(labels, list):
        labels = []

    return ModelInfo(
        name=name,
        config_ref=config_ref,
        engine=engine,
        domain=domain,
        num_cards=num_cards,
        model_id=model_id,
        port=server.get('port'),
        trust_remote_code=server.get('trust-remote-code', False),
        labels=labels,
    )



def get_model_labels(config_ref: str) -> list[str]:
    """获取模型的测试/生命周期标签。

    便捷 API，等价于 ``get_model_info(config_ref).labels``。

    Args:
        config_ref: 配置引用字符串。

    Returns:
        标签列表，如 ``['broken']``。
    """
    return get_model_info(config_ref).labels


def get_output_schema(config_ref: str) -> "OutputSchema":
    """获取模型的 OutputSchema（支持 per-config 覆盖）。

    查找顺序：
    1. config ``meta.output_schema`` 覆盖（字段：mode / expected_extensions / required_json_keys）
    2. 回退到 ``get_schema_for_domain(domain)`` 的域默认值

    Args:
        config_ref: 配置引用字符串。

    Returns:
        OutputSchema 实例。
    """
    from ascend_inference.core.io import (
        OutputSchema, OutputMode, get_schema_for_domain,
    )

    config_path = get_config_path(config_ref)
    with open(config_path, 'r', encoding='utf-8') as f:
        config = json.load(f)

    # 解析 domain
    parts = config_ref.split(".")
    domain = parts[2] if len(parts) >= 3 else "unknown"

    # 检查 meta.output_schema 覆盖
    meta = config.get('meta') or {}
    override = meta.get('output_schema') if isinstance(meta, dict) else None

    if override and isinstance(override, dict):
        _, default_output = get_schema_for_domain(domain)
        mode_str = override.get('mode', default_output.mode.value)
        try:
            mode = OutputMode(mode_str)
        except ValueError:
            mode = default_output.mode
        return OutputSchema(
            mode=mode,
            expected_extensions=override.get('expected_extensions', default_output.expected_extensions),
            min_size_bytes=override.get('min_size_bytes', default_output.min_size_bytes),
            required_json_keys=override.get('required_json_keys', default_output.required_json_keys),
        )

    # 回退到域默认
    _, default_output = get_schema_for_domain(domain)
    return default_output


def _resolve_to_model_id(model_id_or_config_ref: str) -> str:
    """将 config_ref 或 model_id 统一解析为 model_id。

    若入参含 ``.`` 且能解析为配置文件路径，则从 config 中提取 model_id；
    否则原样返回（视为 model_id）。

    Args:
        model_id_or_config_ref: model_id 或 config_ref。

    Returns:
        model_id 字符串。
    """
    value = model_id_or_config_ref
    # 含 . 且不是本地路径 → 尝试作为 config_ref
    if "." in value and not os.path.isabs(value) and not os.path.isfile(value):
        try:
            config_path = get_config_path(value)
            with open(config_path, "r", encoding="utf-8") as f:
                config = json.load(f)
            resolved = _get_model_id(config)
            if resolved:
                return resolved
        except (FileNotFoundError, Exception):
            pass
    return value


# ── 支持 config_ref 的元数据 API 包装 ────────────────────────────────────

def get_model_release_date(model_id_or_config_ref: str, **kwargs) -> str | None:
    """获取模型发布时间，同时接受 model_id 或 config_ref。

    若入参含 ``.`` 且能解析为配置，会先提取 model_id 再查询。

    Args:
        model_id_or_config_ref: model_id（如 ``'Qwen/Qwen3.5-0.8B'``）
            或 config_ref（如 ``'configs.vllm.llm.qwen3.5-0.8b'``）。

    Returns:
        发布时间字符串（``'YYYY-MM-DD'``），或 None。
    """
    model_id = _resolve_to_model_id(model_id_or_config_ref)
    return _orig_get_model_release_date(model_id, **kwargs)


def validate_model_exists(model_id_or_config_ref: str) -> bool:
    """验证模型是否存在，同时接受 model_id 或 config_ref。"""
    model_id = _resolve_to_model_id(model_id_or_config_ref)
    return _orig_validate_model_exists(model_id)


def get_model_url(model_id_or_config_ref: str, **kwargs) -> str:
    """获取模型 URL，同时接受 model_id 或 config_ref。"""
    model_id = _resolve_to_model_id(model_id_or_config_ref)
    return _orig_get_model_url(model_id, **kwargs)


# ── 公共 API 导出列表 ────────────────────────────────────────────────────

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
    "clear_model_cache",
]
