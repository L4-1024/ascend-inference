"""Wan2.2-TI2V: 文本+图像到视频生成。

来源: Wan-AI/Wan2.2-TI2V-5B
依赖: thirdparty/Wan2.2
"""

from __future__ import annotations

import logging
import os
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
    prompt: str = "Summer beach vacation style, a white cat wearing sunglasses sits on a surfboard.",
    width: int = 1280,
    height: int = 704,
    frame_num: int = 81,
    sample_steps: int = 50,
    base_seed: int = 0,
    image: str = "",
    task: str = "ti2v-5B",
    use_attentioncache: bool = True,
    start_step: int = 20,
    attentioncache_interval: int = 2,
    end_step: int = 47,
    **kwargs: Any,
) -> str:
    """执行 Wan2.2-TI2V 推理。

    Args:
        model_path: 模型权重路径。
        output: 输出视频文件路径。
        prompt: 文本提示。
        width: 视频宽度。
        height: 视频高度。
        frame_num: 帧数。
        sample_steps: 采样步数。
        base_seed: 随机种子。
        image: 输入图像路径。
        task: 任务类型。
        use_attentioncache: 是否使用注意力缓存。
        start_step: 缓存开始步数。
        attentioncache_interval: 缓存间隔。
        end_step: 缓存结束步数。

    Returns:
        输出文件路径。
    """
    thirdparty_root = _resolve_thirdparty_root()
    wan_root = os.path.join(thirdparty_root, "Wan2.2")

    if not os.path.isdir(wan_root):
        raise FileNotFoundError(f"Wan2.2 未找到: {wan_root}")

    # 设置环境变量
    os.environ.setdefault("ALGO", "0")
    os.environ.setdefault("PYTORCH_NPU_ALLOC_CONF", "expandable_segments:True")
    os.environ.setdefault("TASK_QUEUE_ENABLE", "2")
    os.environ.setdefault("CPU_AFFINITY_CONF", "1")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    os.environ.setdefault("HCCL_INTRA_ROCE_ENABLE", "1")

    os.makedirs(os.path.dirname(os.path.abspath(output)), exist_ok=True)

    # 如果没有指定图像，使用默认图像
    if not image:
        image = os.path.join(wan_root, "examples", "i2v_input.JPG")

    cmd = [
        sys.executable, os.path.join(wan_root, "generate.py"),
        "--task", task,
        "--size", f"{width}*{height}",
        "--frame_num", str(frame_num),
        "--sample_steps", str(sample_steps),
        "--base_seed", str(base_seed),
        "--ckpt_dir", model_path,
        "--image", image,
        "--prompt", prompt,
        "--save_file", output,
    ]

    if use_attentioncache:
        cmd.extend([
            "--use_attentioncache",
            "--start_step", str(start_step),
            "--attentioncache_interval", str(attentioncache_interval),
            "--end_step", str(end_step),
        ])

    logger.info(f"执行 Wan2.2-TI2V: {' '.join(cmd[:5])}...")
    subprocess.run(cmd, check=True)
    logger.info(f"视频已保存: {output}")
    return output
