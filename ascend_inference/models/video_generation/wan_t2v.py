"""Wan2.1-T2V: 文本到视频生成。

来源: Wan-AI/Wan2.1-T2V-1.3B-Diffusers
依赖: thirdparty/Wan2.1 或使用 diffusers
"""

from __future__ import annotations

import logging
import os
import shutil
import subprocess
import sys
from typing import Any

logger = logging.getLogger(__name__)


def _resolve_thirdparty_root() -> str:
    if os.environ.get("THIRDPARTY_ROOT"):
        return os.environ["THIRDPARTY_ROOT"]
    for c in ["/workspace/ascend-sact/thirdparty", "/workspace/thirdparty"]:
        if os.path.isdir(c):
            return c
    raise FileNotFoundError("thirdparty root not found")


def infer(
    model_path: str,
    output: str,
    prompt: str = "a curious raccoon peers through a vibrant field of yellow sunflowers",
    **kwargs: Any,
) -> str:
    """执行 Wan2.1-T2V 推理（使用 SGLang generate 模式）。

    Args:
        model_path: 模型权重路径。
        output: 输出视频文件路径。
        prompt: 文本提示。

    Returns:
        输出文件路径。
    """
    os.environ.setdefault("ASCEND_RT_VISIBLE_DEVICES", "0")
    os.environ.setdefault("PYTORCH_NPU_ALLOC_CONF", "expandable_segments:True")

    os.makedirs(os.path.dirname(os.path.abspath(output)), exist_ok=True)
    output_dir = os.path.dirname(output)
    output_name = os.path.basename(output)

    sglang_bin = shutil.which("sglang") or os.path.join(os.path.dirname(sys.executable), "sglang")
    cmd = [
        sglang_bin, "generate",
        "--model-path", model_path,
        "--text-encoder-cpu-offload=false",
        "--image-encoder-cpu-offload=false",
        "--pin-cpu-memory",
        "--prompt", prompt,
        "--output-path", output_dir,
        "--output-file-name", output_name,
        "--save-output",
    ]

    logger.info(f"执行 Wan2.1-T2V via SGLang: {' '.join(cmd[:5])}...")
    subprocess.run(cmd, check=True)
    logger.info(f"视频已保存: {output}")
    return output
