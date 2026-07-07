"""GLM-Image: 文本到图像生成 + 图像条件生成。

来源: ZhipuAI/GLM-Image
支持模式:
  - t2i: 文本到图像 (text-to-image)
  - ti2i: 图像条件生成 (image-conditioned)
"""

from __future__ import annotations

import logging
import os
from typing import Any

import torch

logger = logging.getLogger(__name__)


def infer(
    model_path: str,
    output: str,
    prompt: str = "A cute comic-style typographic design featuring the word 'Hello'",
    image: str = "",
    height: int = 1152,
    width: int = 768,
    sample_steps: int = 30,
    base_seed: int = 42,
    guidance_scale: float = 1.5,
    **kwargs: Any,
) -> str:
    """执行 GLM-Image 推理。

    Args:
        model_path: 模型权重路径。
        output: 输出图像保存路径。
        prompt: 文本提示。
        image: 条件图像路径（为空时进行文本到图像生成）。
        height: 生成图像高度。
        width: 生成图像宽度。
        sample_steps: 采样步数。
        base_seed: 随机种子。
        guidance_scale: 引导尺度。

    Returns:
        输出文件路径。
    """
    from diffusers.pipelines.glm_image import GlmImagePipeline
    from PIL import Image

    # 设置环境变量
    os.environ.setdefault("PYTORCH_NPU_ALLOC_CONF", "expandable_segments:True")
    os.environ.setdefault("TASK_QUEUE_ENABLE", "2")
    os.environ.setdefault("CPU_AFFINITY_CONF", "1")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    os.environ.setdefault("HCCL_INTRA_ROCE_ENABLE", "1")

    logger.info(f"加载模型: {model_path}")
    pipe = GlmImagePipeline.from_pretrained(
        model_path,
        torch_dtype=torch.bfloat16,
        device_map="npu",
    )

    os.makedirs(os.path.dirname(os.path.abspath(output)), exist_ok=True)

    if image == "" or image is None:
        logger.info(f"文本到图像生成: prompt='{prompt[:50]}...'")
        result_image = pipe(
            prompt=prompt,
            height=height,
            width=width,
            num_inference_steps=sample_steps,
            guidance_scale=guidance_scale,
            generator=torch.Generator(device="npu").manual_seed(base_seed),
        ).images[0]
    else:
        logger.info(f"图像条件生成: prompt='{prompt[:50]}...', image={image}")
        cond_image = Image.open(image).convert("RGB")
        result_image = pipe(
            prompt=prompt,
            image=[cond_image],
            height=height,
            width=width,
            num_inference_steps=sample_steps,
            guidance_scale=guidance_scale,
            generator=torch.Generator(device="npu").manual_seed(base_seed),
        ).images[0]

    result_image.save(output)
    logger.info(f"图像已保存: {output}")
    return output
