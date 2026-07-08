"""Qwen-Image: 文本到图像生成。

来源: Qwen/Qwen-Image-2512
依赖: thirdparty/Qwen-Image
"""

from __future__ import annotations

import logging
import os
import subprocess
import sys
import tempfile
from typing import Any

logger = logging.getLogger(__name__)


def _resolve_thirdparty_root() -> str:
    """解析 thirdparty 根目录。"""
    if os.environ.get("THIRDPARTY_ROOT"):
        return os.environ["THIRDPARTY_ROOT"]

    candidates = [
        "/workspace/ascend-sact/thirdparty",
        "/workspace/thirdparty",
    ]
    for c in candidates:
        if os.path.isdir(c):
            return c

    raise FileNotFoundError(
        "thirdparty root not found. Set THIRDPARTY_ROOT or place thirdparty "
        "under /workspace/ascend-sact/ or /workspace/"
    )


def infer(
    model_path: str,
    output: str,
    prompt: str = "",
    prompt_file: str = "",
    prompt_lang: str = "en",
    aspect_ratio: str = "16:9",
    num_inference_steps: int = 30,
    device_id: int = 0,
    **kwargs: Any,
) -> str:
    """执行 Qwen-Image 推理。

    Args:
        model_path: 模型权重路径。
        output: 输出图像文件路径（offline runner 约定：文件路径而非目录）。
        prompt: 文本提示（与 prompt_file 二选一；给定时写入临时提示词文件）。
        prompt_file: 提示词文件路径。
        prompt_lang: 提示词语言。
        aspect_ratio: 宽高比。
        num_inference_steps: 推理步数。
        device_id: NPU 设备 ID。

    Returns:
        输出图像文件路径。
    """
    thirdparty_root = _resolve_thirdparty_root()
    qwen_image_root = os.path.join(thirdparty_root, "Qwen-Image")

    if not os.path.isdir(qwen_image_root):
        raise FileNotFoundError(f"Qwen-Image 未找到: {qwen_image_root}")

    # 设置环境变量
    os.environ.setdefault("ROPE_FUSE", "1")
    os.environ.setdefault("ADALN_FUSE", "1")
    os.environ.setdefault("COND_CACHE", "1")
    os.environ.setdefault("UNCOND_CACHE", "1")
    os.environ.setdefault("PYTORCH_NPU_ALLOC_CONF", "expandable_segments:True")

    # output 是文件路径：用其父目录作为 run.py 的 output_dir，最后把生成图重命名到 output
    output = os.path.abspath(output)
    output_dir = os.path.dirname(output)
    os.makedirs(output_dir, exist_ok=True)

    # 解析提示词来源：显式 prompt_file > prompt（写临时文件）> 兜底 prompts.txt
    tmp_prompt = ""
    if not prompt_file:
        if prompt:
            fd, tmp_prompt = tempfile.mkstemp(suffix=".txt", dir=output_dir, text=True)
            os.close(fd)
            with open(tmp_prompt, "w", encoding="utf-8") as f:
                f.write(prompt)
            prompt_file = tmp_prompt
        else:
            pkg_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
            default_prompts = os.path.join(os.path.dirname(pkg_root), "assets", "prompts.txt")
            if os.path.isfile(default_prompts):
                prompt_file = default_prompts

    cmd = [
        sys.executable,
        os.path.join(qwen_image_root, "run.py"),
        "--model_path", model_path,
        "--device_id", str(device_id),
        "--aspect_ratio", aspect_ratio,
        "--num_inference_steps", str(num_inference_steps),
        "--prompt_lang", prompt_lang,
        "--output_dir", output_dir,
    ]

    if prompt_file:
        cmd.extend(["--prompt_file", prompt_file])

    logger.info(f"执行 Qwen-Image: {' '.join(cmd)}")
    try:
        subprocess.run(cmd, check=True)
    finally:
        if tmp_prompt and os.path.isfile(tmp_prompt):
            os.remove(tmp_prompt)

    # 定位生成的图像：output_dir 中最新的图像文件（排除提示词文件）
    image_exts = (".png", ".jpg", ".jpeg", ".webp", ".bmp")
    prompt_abs = os.path.abspath(prompt_file) if prompt_file else ""
    candidates = [
        os.path.join(output_dir, f)
        for f in os.listdir(output_dir)
        if f.lower().endswith(image_exts)
        and os.path.abspath(os.path.join(output_dir, f)) != prompt_abs
    ]
    if not candidates:
        raise FileNotFoundError(f"Qwen-Image 未在 {output_dir} 生成图像")
    generated = max(candidates, key=os.path.getmtime)

    # 重命名到期望的输出路径
    if os.path.abspath(generated) != os.path.abspath(output):
        os.replace(generated, output)

    logger.info(f"图像已保存: {output}")
    return output
