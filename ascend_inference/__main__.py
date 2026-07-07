"""ascend-inference CLI 入口。

用法：
  # Native 模式
  python -m ascend_inference --module image_generation.glm_image \\
    --model_path /data/models/ZhipuAI/GLM-Image \\
    --output /tmp/output.jpg \\
    --prompt "hello" --height 1152 --width 768

  # Server 模式 (由 ascend-test 调用)
  python -m ascend_inference --backend server --engine vllm \\
    --config ascend_inference.configs.vllm.llm.qwen3.5-0.8b \\
    --model_path /data/models/Qwen/Qwen3.5-0.8B
"""

from __future__ import annotations

import argparse
import json
import logging
import sys

from ascend_inference.backends import NativeBackend, ServerBackend
from ascend_inference.core.io import InputMode, InputSchema, OutputMode, OutputSchema
from ascend_inference.core.spec import ModelSpec

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(description="ascend-inference CLI")
    parser.add_argument("--module", type=str, help="推理模块路径 (native 模式)")
    parser.add_argument("--backend", type=str, choices=["native", "server"], default="native", help="执行模式")
    parser.add_argument("--engine", type=str, choices=["vllm", "sglang"], help="引擎名称 (server 模式)")
    parser.add_argument("--config", type=str, help="配置路径 (server 模式)")
    parser.add_argument("--model_path", type=str, required=True, help="模型权重路径")
    parser.add_argument("--output", type=str, help="输出文件路径")
    parser.add_argument("--domain", type=str, default="unknown", help="能力域")

    # 通用推理参数
    parser.add_argument("--prompt", type=str, help="文本提示")
    parser.add_argument("--input_file", type=str, help="输入文件路径")
    parser.add_argument("--height", type=int, help="图像/视频高度")
    parser.add_argument("--width", type=int, help="图像/视频宽度")
    parser.add_argument("--num_inference_steps", type=int, help="推理步数")
    parser.add_argument("--num_frames", type=int, help="视频帧数")
    parser.add_argument("--fps", type=int, help="视频帧率")
    parser.add_argument("--weights", type=str, help="权重路径 (JSON 字符串或目录)")

    # 允许传递额外参数
    parser.add_argument("--extra_args", type=str, help="额外参数 (JSON 字符串)")

    args = parser.parse_args()

    # 构建输入参数
    inputs = {"model_path": args.model_path}
    if args.output:
        inputs["output"] = args.output
    if args.prompt:
        inputs["prompt"] = args.prompt
    if args.input_file:
        inputs["input_file"] = args.input_file
    if args.height is not None:
        inputs["height"] = args.height
    if args.width is not None:
        inputs["width"] = args.width
    if args.num_inference_steps is not None:
        inputs["num_inference_steps"] = args.num_inference_steps
    if args.num_frames is not None:
        inputs["num_frames"] = args.num_frames
    if args.fps is not None:
        inputs["fps"] = args.fps
    if args.weights:
        # 尝试解析为 JSON，否则作为字符串
        try:
            inputs["weights"] = json.loads(args.weights)
        except json.JSONDecodeError:
            inputs["weights"] = args.weights

    # 解析额外参数
    if args.extra_args:
        try:
            extra = json.loads(args.extra_args)
            inputs.update(extra)
        except json.JSONDecodeError as e:
            logger.error(f"extra_args 解析失败: {e}")
            sys.exit(1)

    # 构建 ModelSpec
    if args.backend == "native":
        if not args.module:
            logger.error("native 模式需要 --module 参数")
            sys.exit(1)

        # 推断输出模式
        if args.output:
            if args.output.endswith(".json"):
                output_mode = OutputMode.JSON
            else:
                output_mode = OutputMode.FILE
        else:
            output_mode = OutputMode.TEXT

        spec = ModelSpec(
            name=args.module.split(".")[-1],
            model_id=args.model_path,
            domain=args.domain,
            backend="native",
            entry=f"ascend_inference.models.{args.module}" if not args.module.startswith("ascend_inference.") else args.module,
            input_schema=InputSchema(mode=InputMode.MIXED if args.prompt and args.input_file else (InputMode.TEXT if args.prompt else InputMode.FILE)),
            output_schema=OutputSchema(mode=output_mode),
        )

        backend = NativeBackend()
    else:
        # Server 模式
        if not args.engine or not args.config:
            logger.error("server 模式需要 --engine 和 --config 参数")
            sys.exit(1)

        spec = ModelSpec(
            name=args.config.split(".")[-1],
            model_id=args.model_path,
            domain=args.domain,
            backend="server",
            entry=args.config,
            engine=args.engine,
            input_schema=InputSchema(mode=InputMode.TEXT),
            output_schema=OutputSchema(mode=OutputMode.TEXT),
        )

        backend = ServerBackend()

    # 执行推理
    logger.info(f"执行推理: {spec.name} (backend={spec.backend})")
    result = backend.execute(spec, inputs)

    # 输出结果
    if result.success:
        logger.info(f"推理成功 (耗时: {result.execution_time_sec:.2f}s)")
        if result.mode == OutputMode.TEXT:
            print(result.data)
        elif result.mode == OutputMode.FILE:
            print(f"输出文件: {result.data}")
        elif result.mode in (OutputMode.JSON, OutputMode.FILE_AND_JSON):
            print(json.dumps(result.data, indent=2, ensure_ascii=False))
        sys.exit(0)
    else:
        logger.error(f"推理失败: {result.error_message}")
        sys.exit(1)


if __name__ == "__main__":
    main()
