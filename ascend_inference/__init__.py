"""ascend-inference: 昇腾 NPU 模型推理能力层。

提供统一的模型推理接口，封装各类模型在昇腾 NPU 上的推理逻辑。
不包含任何测试验证逻辑——测试验证由 ascend-test 负责。
"""

__version__ = "0.1.0"


def get_config_path(config_ref: str) -> str:
    """将配置引用解析为绝对文件路径。

    支持两种格式：
    - 点分路径: "configs.vllm.llm.qwen3.5-0.8b"
    - 完整路径: "ascend_inference.configs.vllm.llm.qwen3.5-0.8b"
    - 斜杠路径: "configs/vllm/llm/qwen3.5-0.8b"

    注意：文件名中可能包含点号（如 qwen3.5-0.8b），因此采用渐进式解析：
    从后往前尝试拼接，找到第一个存在的文件即返回。

    Returns:
        配置 JSON 文件的绝对路径。

    Raises:
        FileNotFoundError: 配置文件不存在。
    """
    import os

    ref = config_ref
    if ref.startswith("ascend_inference."):
        ref = ref[len("ascend_inference."):]
    # 也支持斜杠格式
    ref = ref.replace("/", ".")

    parts = ref.split(".")
    pkg_root = os.path.dirname(os.path.abspath(__file__))

    # 渐进式解析：尝试不同的目录/文件名分割点
    # 例如 ["vllm", "llm", "qwen3", "5-0", "8b"] 应该解析为
    # vllm/llm/qwen3.5-0.8b.json
    for split_idx in range(len(parts) - 1, 0, -1):
        dir_parts = parts[:split_idx]
        file_parts = parts[split_idx:]
        filename = ".".join(file_parts) + ".json"
        path = os.path.join(pkg_root, *dir_parts, filename)
        if os.path.isfile(path):
            return path

    # 如果渐进式解析失败，尝试直接拼接所有部分为路径
    path = os.path.join(pkg_root, *parts) + ".json"
    if os.path.isfile(path):
        return path

    raise FileNotFoundError(f"配置文件不存在 (引用: {config_ref})")


def list_configs(engine: str | None = None, model_type: str | None = None) -> list[str]:
    """列出可用的引擎配置。

    Args:
        engine: 引擎名称过滤 (如 'vllm', 'sglang')。
        model_type: 模型类型过滤 (如 'llm', 'vlm', 'omni')。

    Returns:
        配置引用列表。
    """
    import os

    pkg_root = os.path.dirname(os.path.abspath(__file__))
    configs_root = os.path.join(pkg_root, "configs")
    results = []

    for root, dirs, files in os.walk(configs_root):
        for f in files:
            if not f.endswith(".json"):
                continue
            rel = os.path.relpath(os.path.join(root, f), configs_root)
            # 转换为配置引用
            ref = "configs." + rel.replace(os.sep, ".").removesuffix(".json")

            # 过滤
            parts = ref.split(".")
            if engine and len(parts) >= 2 and parts[1] != engine:
                continue
            if model_type and len(parts) >= 3 and parts[2] != model_type:
                continue

            results.append(ref)

    return sorted(results)


def get_package_root() -> str:
    """返回 ascend_inference 包的根目录绝对路径。"""
    import os
    return os.path.dirname(os.path.abspath(__file__))
