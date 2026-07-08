"""模型全量检查器。

对指定引擎下的所有模型执行静态检查：
1. 配置文件存在且为合法 JSON
2. model_id 字段存在
3. 模型权重目录存在且包含关键文件（根据 domain 自适应检查策略）
4. 配置中引用的输入文件（file:// URL）存在
"""

from __future__ import annotations

import json
import logging
import os
import re
from dataclasses import dataclass, field
from typing import Any

logger = logging.getLogger("ascend.check")


# ── 数据结构 ─────────────────────────────────────────────────────────

@dataclass
class CheckItem:
    """单条检查结果。"""
    name: str
    passed: bool
    message: str


@dataclass
class ModelCheckResult:
    """单个模型的检查结果。"""
    model_name: str
    config_ref: str
    domain: str
    items: list[CheckItem] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        return all(item.passed for item in self.items)

    @property
    def failed_items(self) -> list[CheckItem]:
        return [item for item in self.items if not item.passed]


@dataclass
class CheckReport:
    """全量检查报告。"""
    engine: str
    results: list[ModelCheckResult] = field(default_factory=list)

    @property
    def total(self) -> int:
        return len(self.results)

    @property
    def passed_count(self) -> int:
        return sum(1 for r in self.results if r.passed)

    @property
    def failed_count(self) -> int:
        return self.total - self.passed_count

    def summary_lines(self) -> list[str]:
        lines = []
        lines.append(f"引擎: {self.engine}")
        lines.append(f"模型总数: {self.total}  通过: {self.passed_count}  失败: {self.failed_count}")
        lines.append("=" * 70)
        for r in self.results:
            status = "PASS" if r.passed else "FAIL"
            lines.append(f"[{status}] {r.model_name} ({r.domain})")
            for item in r.items:
                mark = "  ok" if item.passed else "  !! "
                lines.append(f"    {mark} {item.name}: {item.message}")
            if r.failed_items:
                lines.append("")
        return lines


# ── 权重关键文件检测模式 ──────────────────────────────────────────────

_WEIGHT_CONFIG_FILES = ["config.json"]

_TOKENIZER_CANDIDATES = [
    "tokenizer.json",
    "tokenizer.model",
    "tokenizer_config.json",
    "vocab.json",
    "vocab.txt",
]

_WEIGHT_CANDIDATES = [
    "*.safetensors",
    "*.bin",
    "*.pt",
    "model*.safetensors",
    "pytorch_model*.bin",
    "model*.bin",
    "*.gguf",
    "*.onnx",
    "*.ckpt",
    "*.zip",
]

# 非 LLM 域：不需要 tokenizer 检查
_NON_LLM_DOMAINS = {
    "image_generation",
    "video_generation",
    "audio_generation",
    "scoring",
}

# 音频理解域：需要音频文件而非 tokenizer
_AUDIO_UNDERSTANDING_DOMAINS = {
    "audio_understanding",
}


# ── 辅助函数 ─────────────────────────────────────────────────────────

def _extract_file_urls(config: dict[str, Any]) -> list[str]:
    """递归提取配置 body 中所有 file:// URL。"""
    urls: list[str] = []

    def _walk(obj: Any):
        if isinstance(obj, dict):
            for key, value in obj.items():
                if key == "url" and isinstance(value, str) and value.startswith("file://"):
                    urls.append(value)
                elif key in ("image_url", "audio_url", "video_url", "input_file"):
                    if isinstance(value, str) and value.startswith("file://"):
                        urls.append(value)
                    elif isinstance(value, dict):
                        _walk(value)
                else:
                    _walk(value)
        elif isinstance(obj, list):
            for item in obj:
                _walk(item)

    _walk(config.get("body", {}))
    return urls


def _file_url_to_path(url: str) -> str:
    """将 file:// URL 转换为本地路径。"""
    if url.startswith("file:///"):
        return url[len("file://"):]
    return url[len("file://"):]


def _glob_match(directory: str, patterns: list[str]) -> list[str]:
    """在目录中匹配文件模式，返回匹配到的文件名列表。"""
    import fnmatch
    matched = []
    try:
        entries = os.listdir(directory)
    except OSError:
        return []
    for pattern in patterns:
        for entry in entries:
            if fnmatch.fnmatch(entry, pattern):
                matched.append(entry)
    return list(set(matched))


def _check_file_size(filepath: str, min_size_bytes: int = 1024) -> tuple[bool, str]:
    """检查文件大小是否有效。
    
    Args:
        filepath: 文件路径
        min_size_bytes: 最小文件大小（字节），默认 1KB
        
    Returns:
        (是否有效, 消息)
    """
    try:
        size = os.path.getsize(filepath)
        if size == 0:
            return False, f"文件大小为 0 字节（空文件）"
        elif size < min_size_bytes:
            return False, f"文件大小过小: {size} 字节（预期至少 {min_size_bytes} 字节）"
        return True, f"文件大小: {size / (1024*1024):.2f} MB"
    except OSError as e:
        return False, f"无法获取文件大小: {e}"


def _has_files_recursive(directory: str, patterns: list[str], max_depth: int = 3) -> list[str]:
    """递归搜索目录中的文件，返回匹配到的文件名列表。"""
    import fnmatch
    matched = []
    for root, dirs, files in os.walk(directory):
        depth = root.replace(directory, '').count(os.sep)
        if depth >= max_depth:
            dirs.clear()
            continue
        for pattern in patterns:
            for f in files:
                if fnmatch.fnmatch(f, pattern):
                    matched.append(os.path.join(root, f))
    return matched


def check_model_weights(model_path: str, domain: str = "") -> list[CheckItem]:
    """检查模型权重目录。

    根据 domain 自适应检查策略：
    - LLM/VLM/OMNI: 检查 config.json + tokenizer + 权重文件
    - image/video/audio_generation: 只检查目录存在 + 有权重/模型文件
    - audio_understanding: 检查目录存在 + 有模型文件
    - scoring: 检查目录存在 + 有模型文件
    """
    items: list[CheckItem] = []

    # 1. 目录存在
    if not os.path.isdir(model_path):
        items.append(CheckItem("权重目录", False, f"不存在: {model_path}"))
        return items
    items.append(CheckItem("权重目录", True, model_path))

    is_llm_like = domain in ("llm", "vision_language", "omni", "")

    if is_llm_like:
        # LLM 类模型：严格检查
        # 2. config.json
        config_json = os.path.join(model_path, "config.json")
        if os.path.isfile(config_json):
            items.append(CheckItem("模型配置", True, "config.json 存在"))
        else:
            items.append(CheckItem("模型配置", False, "config.json 不存在"))

        # 3. tokenizer
        tokenizer_found = False
        for candidate in _TOKENIZER_CANDIDATES:
            if os.path.isfile(os.path.join(model_path, candidate)):
                tokenizer_found = True
                items.append(CheckItem("Tokenizer", True, f"找到 {candidate}"))
                break
        if not tokenizer_found:
            items.append(CheckItem("Tokenizer", False, "未找到 tokenizer 相关文件"))

        # 4. 权重文件
        weight_files = _glob_match(model_path, _WEIGHT_CANDIDATES)
        if weight_files:
            # 验证权重文件大小
            invalid_weights = []
            valid_weights = []
            for fname in weight_files:
                fpath = os.path.join(model_path, fname)
                if os.path.isfile(fpath):
                    is_valid, msg = _check_file_size(fpath, min_size_bytes=1024)
                    if is_valid:
                        valid_weights.append(fname)
                    else:
                        invalid_weights.append(f"{fname} ({msg})")
            
            if invalid_weights:
                items.append(CheckItem("权重文件", False, f"权重文件无效: {', '.join(invalid_weights)}"))
            elif valid_weights:
                items.append(CheckItem("权重文件", True, f"找到 {len(valid_weights)} 个权重文件"))
        else:
            # 检查子目录
            weight_files = _has_files_recursive(model_path, _WEIGHT_CANDIDATES, max_depth=2)
            if weight_files:
                # 验证子目录中的权重文件
                invalid_weights = []
                valid_weights = []
                for fpath in weight_files:
                    if os.path.isfile(fpath):
                        is_valid, msg = _check_file_size(fpath, min_size_bytes=1024)
                        if is_valid:
                            valid_weights.append(os.path.basename(fpath))
                        else:
                            invalid_weights.append(f"{os.path.basename(fpath)} ({msg})")
                
                if invalid_weights:
                    items.append(CheckItem("权重文件", False, f"权重文件无效: {', '.join(invalid_weights)}"))
                elif valid_weights:
                    items.append(CheckItem("权重文件", True, f"在子目录中找到 {len(valid_weights)} 个权重文件"))
                else:
                    items.append(CheckItem("权重文件", False, "子目录中的权重文件无效"))
            else:
                items.append(CheckItem("权重文件", False, "未找到权重文件"))
    else:
        # 非 LLM 模型：宽松检查（只检查目录存在 + 有模型相关文件）
        # 查找模型文件（权重、配置、脚本等）
        model_file_patterns = ["*.safetensors", "*.bin", "*.pt", "*.onnx", "*.ckpt",
                              "*.zip", "*.yaml", "*.json", "*.py"]
        model_files = _has_files_recursive(model_path, model_file_patterns, max_depth=3)
        if model_files:
            # 验证模型文件大小（排除 0 字节文件）
            invalid_files = []
            valid_files = []
            for fpath in model_files:
                if os.path.isfile(fpath):
                    fname = os.path.basename(fpath)
                    # 对权重文件进行大小检查
                    if fname.endswith((".safetensors", ".bin", ".pt", ".onnx", ".ckpt")):
                        is_valid, msg = _check_file_size(fpath, min_size_bytes=1024)
                        if is_valid:
                            valid_files.append(fname)
                        else:
                            invalid_files.append(f"{fname} ({msg})")
                    else:
                        valid_files.append(fname)
            
            if invalid_files and not valid_files:
                items.append(CheckItem("模型文件", False, f"模型文件无效: {', '.join(invalid_files)}"))
            elif valid_files:
                if invalid_files:
                    items.append(CheckItem("模型文件", True, f"找到 {len(valid_files)} 个文件（{len(invalid_files)} 个无效文件已忽略）"))
                else:
                    items.append(CheckItem("模型文件", True, f"找到 {len(valid_files)} 个文件"))
            else:
                items.append(CheckItem("模型文件", False, "未找到有效的模型文件"))
        else:
            # 检查是否有 README 或脚本（代码仓库形式的模型）
            readme_or_script = False
            for f in ["README.md", "README.txt", "inference.py", "infer.py", "run.py"]:
                if os.path.isfile(os.path.join(model_path, f)):
                    readme_or_script = True
                    break
            if readme_or_script:
                items.append(CheckItem("模型文件", True, "找到推理脚本（权重可能需要下载）"))
            else:
                items.append(CheckItem("模型文件", False, "未找到模型相关文件"))

    return items


def check_model_inputs(config: dict[str, Any]) -> list[CheckItem]:
    """检查配置中引用的输入文件是否存在。
    
    检查两类输入：
    1. file:// URL（旧格式）
    2. default_args 中的 input_file, audio_path, image 等字段（新格式）
    """
    items: list[CheckItem] = []
    
    # 检查 default_args 中的输入文件字段
    default_args = config.get("default_args", {})
    input_fields = ["input_file", "audio_path", "image", "video_path"]
    
    import ascend_inference
    pkg_root = os.path.dirname(os.path.dirname(os.path.abspath(ascend_inference.__file__)))
    
    for field in input_fields:
        if field in default_args and default_args[field]:
            file_path = default_args[field]
            # 解析相对路径
            if not os.path.isabs(file_path):
                file_path = os.path.join(pkg_root, file_path)
            
            filename = os.path.basename(file_path)
            if os.path.isfile(file_path):
                # 显示相对路径（相对于项目根目录）
                rel_path = os.path.relpath(file_path, pkg_root)
                items.append(CheckItem(f"输入文件: {filename}", True, rel_path))
            else:
                items.append(CheckItem(f"输入文件: {filename}", False, f"不存在: {file_path}"))
    
    # 检查 file:// URL（旧格式兼容）
    file_urls = _extract_file_urls(config)
    for url in file_urls:
        path = _file_url_to_path(url)
        filename = os.path.basename(path)
        if os.path.isfile(path):
            items.append(CheckItem(f"输入文件: {filename}", True, path))
        else:
            items.append(CheckItem(f"输入文件: {filename}", False, f"不存在: {path}"))

    # 如果没有任何输入文件检查项，说明是纯文本输入
    if not items:
        items.append(CheckItem("输入文件", True, "无外部文件引用（纯文本输入）"))

    return items



def _looks_like_model_dir(directory: str) -> bool:
    """判断目录是否直接是模型目录（而非模型根目录）。
    
    如果目录下直接有权重文件或 config.json，则认为是模型目录。
    """
    indicators = ["config.json", "tokenizer.json", "tokenizer_config.json"]
    weight_patterns = ["*.safetensors", "*.bin", "*.pt"]
    import fnmatch
    try:
        entries = os.listdir(directory)
    except OSError:
        return False
    for ind in indicators:
        if ind in entries:
            return True
    for entry in entries:
        for pat in weight_patterns:
            if fnmatch.fnmatch(entry, pat):
                return True
    return False


def _check_scoring_weights(config: dict[str, Any]) -> list[CheckItem]:
    """检查 scoring 模型的 weights 是否存在于 media_eval_models 下。

    weights 来自 config["default_args"]["weights"]，可为 dict 或 str（相对 media_eval_models
    的路径）。weights 的值可为 str 或 dict（富化元数据，取其 path 字段）。
    
    检查内容：
    1. 权重路径存在性
    2. 文件类型：文件大小完整性（> 1KB）
    3. 目录类型：文件数量和总大小统计
    4. 结构化元数据：必填字段 path 和 url 存在性
    """
    items: list[CheckItem] = []

    default_args = config.get("default_args", {})
    scorer = default_args.get("scorer", "")
    if scorer:
        items.append(CheckItem("评分器", True, scorer))
    else:
        items.append(CheckItem("评分器", False, "配置缺少 scorer 字段"))

    weights = default_args.get("weights")
    if not weights:
        items.append(CheckItem("评分权重", False, "配置缺少 weights 字段"))
        return items

    from ascend_inference.core.paths import get_global_config
    media_root = get_global_config().media_eval_models

    def _weight_path(v):
        if isinstance(v, dict):
            return v.get('path', '') or ''
        return v if isinstance(v, str) else ''

    # 归一化为 {key: value}
    if isinstance(weights, dict):
        weight_pairs = list(weights.items())
    else:
        weight_pairs = [("_", str(weights))]

    missing: list[str] = []
    found_details: list[str] = []
    
    for key, val in weight_pairs:
        pv = _weight_path(val)
        if not pv:
            continue
        
        path = pv if os.path.isabs(pv) else os.path.join(media_root, pv)
        
        # 检查路径存在性
        if not os.path.exists(path):
            missing.append(f"{key} -> {path}")
            continue
        
        # 检查结构化元数据（如果是 dict 格式）
        if isinstance(val, dict):
            required_fields = ["path", "url"]
            missing_fields = [f for f in required_fields if not val.get(f)]
            if missing_fields:
                items.append(CheckItem(f"权重元数据: {key}", False, 
                                      f"缺少必填字段: {', '.join(missing_fields)}"))
        
        # 检查文件/目录完整性
        if os.path.isfile(path):
            # 文件类型：检查大小
            file_size = os.path.getsize(path)
            if file_size < 1024:
                items.append(CheckItem(f"权重文件: {key}", False, 
                                      f"{os.path.basename(path)} 文件过小 ({file_size} bytes)"))
            else:
                size_mb = file_size / (1024 * 1024)
                if size_mb >= 1024:
                    size_str = f"{size_mb/1024:.1f}GB"
                else:
                    size_str = f"{size_mb:.1f}MB"
                found_details.append(f"{os.path.basename(path)} ({size_str})")
        elif os.path.isdir(path):
            # 目录类型：统计文件数量和大小
            file_count = 0
            total_size = 0
            model_files = []
            
            for root, dirs, files in os.walk(path):
                # 限制递归深度为 3 层
                depth = root.replace(path, '').count(os.sep)
                if depth >= 3:
                    dirs.clear()
                    continue
                    
                for file in files:
                    file_path = os.path.join(root, file)
                    try:
                        file_size = os.path.getsize(file_path)
                        file_count += 1
                        total_size += file_size
                        
                        # 检查是否为模型文件
                        if file.endswith(('.bin', '.safetensors', '.pt', '.onnx', '.ckpt')):
                            model_files.append(file)
                    except OSError:
                        pass
            
            if file_count == 0:
                missing.append(f"{key} -> {path} (目录为空)")
            else:
                size_gb = total_size / (1024 * 1024 * 1024)
                if size_gb >= 1:
                    size_str = f"{size_gb:.1f}GB"
                else:
                    size_mb = total_size / (1024 * 1024)
                    size_str = f"{size_mb:.1f}MB"
                
                detail = f"{len(model_files)}个模型文件, {size_str}"
                found_details.append(f"{os.path.basename(path)} ({detail})")
    
    # 汇总结果
    if missing and not found_details:
        items.append(CheckItem("评分权重", False, f"全部缺失: {'; '.join(missing)}"))
    elif missing:
        items.append(CheckItem("评分权重", True, 
                              f"找到 {len(found_details)} 个，缺失 {len(missing)} 个"))
        for detail in found_details:
            items.append(CheckItem("  └─", True, detail))
        for m in missing:
            items.append(CheckItem("  └─", False, m))
    else:
        items.append(CheckItem("评分权重", True, f"找到 {len(found_details)} 个权重"))
        for detail in found_details:
            items.append(CheckItem("  └─", True, detail))

    return items


def check_single_model(
    model_name: str,
    config_ref: str,
    domain: str,
    model_id: str,
    model_dir: str,
    config: dict[str, Any],
) -> ModelCheckResult:
    """对单个模型执行全量检查。"""
    result = ModelCheckResult(
        model_name=model_name,
        config_ref=config_ref,
        domain=domain,
    )

    # scoring 域：模型权重在 media_eval_models 下（由 default_args.weights 指定），
    # 不走 <model_dir>/<model_id> 目录检查。
    if domain == "scoring":
        result.items.extend(_check_scoring_weights(config))
        result.items.extend(check_model_inputs(config))
        return result

    # 路径解析：优先 MODEL_DIR/model_id，回退 MODEL_DIR 本身
    model_path = os.path.join(model_dir, model_id)
    if not os.path.exists(model_path):
        # 尝试 MODEL_DIR 本身作为模型目录（仅当 MODEL_DIR 直接包含模型文件时）
        if os.path.exists(model_dir) and _looks_like_model_dir(model_dir):
            model_path = model_dir
        else:
            # 路径不存在，直接检查并报告
            result.items.append(CheckItem("权重目录", False, f"不存在: {model_path}"))
            result.items.extend(check_model_inputs(config))
            return result

    # 1. 检查权重（domain-aware）
    result.items.extend(check_model_weights(model_path, domain))

    # 2. 检查输入文件
    result.items.extend(check_model_inputs(config))

    return result


def check_all_models(
    engine: str,
    model_dir: str,
    model_type: str | None = None,
) -> CheckReport:
    """对指定引擎下的所有模型执行全量检查。"""
    import ascend_inference

    report = CheckReport(engine=engine)
    models = ascend_inference.list_models(engine=engine, model_type=model_type)

    if not models:
        logger.warning(f"引擎 {engine} 下没有可用模型")
        return report

    for model in models:
        logger.info(f"检查模型: {model.name} ...")

        try:
            config_path = ascend_inference.get_config_path(model.config_ref)
            with open(config_path, "r", encoding="utf-8") as f:
                config = json.load(f)
        except FileNotFoundError:
            result = ModelCheckResult(
                model_name=model.name,
                config_ref=model.config_ref,
                domain=model.domain,
            )
            result.items.append(CheckItem("配置文件", False, f"不存在: {model.config_ref}"))
            report.results.append(result)
            continue
        except json.JSONDecodeError as e:
            result = ModelCheckResult(
                model_name=model.name,
                config_ref=model.config_ref,
                domain=model.domain,
            )
            result.items.append(CheckItem("配置文件", False, f"JSON 解析失败: {e}"))
            report.results.append(result)
            continue

        # model_id 检查（统一来自 meta.model_id；scoring 域用 weights，不要求 model_id）
        model_id = model.model_id
        if not model_id and model.domain != "scoring":
            result = ModelCheckResult(
                model_name=model.name,
                config_ref=model.config_ref,
                domain=model.domain,
            )
            result.items.append(CheckItem("model_id", False, "配置中缺少 model_id 字段"))
            report.results.append(result)
            continue

        result = check_single_model(
            model_name=model.name,
            config_ref=model.config_ref,
            domain=model.domain,
            model_id=model_id,
            model_dir=model_dir,
            config=config,
        )
        report.results.append(result)

    return report
