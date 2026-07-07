"""MOVA: 文本驱动视频生成。

来源: OpenMoss/MOVA-360p, OpenMoss/MOVA-720p
依赖: thirdparty/MOVA
"""

from __future__ import annotations

import logging
import os
import subprocess
import sys
from typing import Any

logger = logging.getLogger(__name__)


def _resolve_thirdparty_root() -> str:
    """解析 thirdparty 根目录。"""
    if os.environ.get("THIRDPARTY_ROOT"):
        return os.environ["THIRDPARTY_ROOT"]
    if os.environ.get("MOVA_ROOT"):
        return os.path.dirname(os.environ["MOVA_ROOT"])

    candidates = [
        "/workspace/ascend-sact/thirdparty",
        "/workspace/thirdparty",
    ]
    for c in candidates:
        if os.path.isdir(c):
            return c

    raise FileNotFoundError("thirdparty root not found")


def infer(
    model_path: str,
    output: str,
    prompt: str = "A man in a blue blazer and glasses speaks in a formal indoor setting.",
    height: int = 352,
    width: int = 640,
    num_inference_steps: int = 25,
    cp_size: int = 8,
    seed: int = 42,
    offload: str = "cpu",
    ref_image: str = "",
    **kwargs: Any,
) -> str:
    """执行 MOVA 推理。

    Args:
        model_path: 模型权重路径。
        output: 输出视频文件路径。
        prompt: 文本提示。
        height: 视频高度。
        width: 视频宽度。
        num_inference_steps: 推理步数。
        cp_size: 上下文并行大小（NPU 卡数）。
        seed: 随机种子。
        offload: 卸载策略。
        ref_image: 参考图像路径。

    Returns:
        输出文件路径。
    """
    thirdparty_root = _resolve_thirdparty_root()
    mova_root = os.path.join(thirdparty_root, "MOVA")

    if not os.path.isdir(mova_root):
        raise FileNotFoundError(f"MOVA 未找到: {mova_root}")

    # 设置环境变量
    os.environ["ASCEND_RT_VISIBLE_DEVICES"] = ",".join(str(i) for i in range(cp_size))
    os.environ.setdefault("HCCL_HOST_SOCKET_PORT_RANGE", "auto")
    os.environ.setdefault("PYTORCH_NPU_ALLOC_CONF", "expandable_segments:True")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    os.environ.setdefault("TRITON_NPU_COMPILER_PATH", "/usr/local/Ascend/cann-9.0.0/tools/bisheng_compiler/bin/bisheng")

    os.makedirs(os.path.dirname(os.path.abspath(output)), exist_ok=True)

    # 如果没有指定参考图像，使用默认图像
    if not ref_image:
        ref_image = os.path.join(mova_root, "assets", "single_person.jpg")

    cmd = [
        sys.executable, "-m", "torch.distributed.run",
        f"--nproc_per_node={cp_size}",
        "scripts/inference_single.py",
        "--ckpt_path", model_path,
        "--cp_size", str(cp_size),
        "--height", str(height),
        "--width", str(width),
        "--prompt", prompt,
        "--ref_path", ref_image,
        "--output_path", output,
        "--offload", offload,
        "--seed", str(seed),
        "--num_inference_steps", str(num_inference_steps),
    ]

    logger.info(f"执行 MOVA: {' '.join(cmd[:5])}...")
    result = subprocess.run(cmd, cwd=mova_root, check=True)
    logger.info(f"视频已保存: {output}")
    return output
