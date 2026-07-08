"""ascend-inference CLI 入口。

支持两种模式：

1. run 命令（新接口）：单模型推理，开箱即用
   run -e vllm --list
   run -e vllm qwen3.5-27b
   run -e vllm qwen3.5-27b --server

2. Native 模式（向后兼容，供 ascend-test batch_orchestrator 调用）：
   python -m ascend --module image_generation.glm_image --model_path /data/models/...
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("ascend.run")


# ── run 命令实现 ─────────────────────────────────────────────────────

def get_model_dir() -> str:
    """获取模型权重根目录（统一走 GlobalConfig，兼容 GLOBAL_MODELS/MODEL_DIR/ASCEND_MODEL_DIR env）。"""
    from ascend_inference.core.paths import get_global_config
    return get_global_config().models


def resolve_model_path(model_id: str) -> str:
    """从 model_id 解析模型权重路径。"""
    model_dir = get_model_dir()
    return os.path.join(model_dir, model_id)


def cmd_list(args):
    """列出指定引擎下的模型。"""
    import ascend_inference

    models = ascend_inference.list_models(engine=args.engine, model_type=args.type)

    if not models:
        logger.info(f"引擎 {args.engine} 下没有可用模型")
        return

    by_type = {}
    for m in models:
        by_type.setdefault(m.domain, []).append(m)

    print(f"{'=' * 60}")
    print(f"引擎: {args.engine}")
    print(f"可用模型数: {len(models)}")
    print(f"{'=' * 60}")

    idx = 1
    for model_type in sorted(by_type.keys()):
        type_models = by_type[model_type]
        print(f"\n--- {model_type} ({len(type_models)}) ---")
        for m in type_models:
            cards_info = f"{m.num_cards}卡"
            model_id_info = f" ({m.model_id})" if m.model_id else ""
            print(f"  {idx}. {m.name} [{cards_info}]{model_id_info}")
            idx += 1

    print()


def resolve_model(model_spec: str, engine: str, model_type: str | None = None):
    """通过序号或名称解析模型。"""
    import ascend_inference

    models = ascend_inference.list_models(engine=engine, model_type=model_type)
    if not models:
        return None, f"引擎 {engine} 下没有可用模型"

    try:
        idx = int(model_spec)
        if 1 <= idx <= len(models):
            return models[idx - 1], None
        return None, f"序号 {idx} 超出范围 (1-{len(models)})"
    except ValueError:
        pass

    name_lower = model_spec.lower()
    exact_matches = [m for m in models if m.name.lower() == name_lower]
    if exact_matches:
        return exact_matches[0], None

    fuzzy_matches = [m for m in models if name_lower in m.name.lower()]
    if len(fuzzy_matches) == 1:
        return fuzzy_matches[0], None
    elif len(fuzzy_matches) > 1:
        names = ", ".join(m.name for m in fuzzy_matches)
        return None, f"模型名称 '{model_spec}' 匹配到多个模型: {names}"

    return None, f"模型 '{model_spec}' 不存在。使用 --list 查看可用模型"


def cmd_run(args):
    """运行单个模型推理。"""
    import ascend_inference
    from ascend_inference.backends.server_backend import ServerBackend

    model, err = resolve_model(args.model, args.engine, args.type)
    if err:
        logger.error(err)
        sys.exit(1)

    if not model.model_id:
        logger.error(f"模型 {model.name} 的配置中缺少 model_id 字段")
        sys.exit(1)

    model_path = resolve_model_path(model.model_id)
    logger.info(f"模型: {model.name}")
    logger.info(f"引擎: {model.engine}")
    logger.info(f"配置: {model.config_ref}")
    logger.info(f"卡数: {model.num_cards}")
    logger.info(f"权重: {model_path}")

    if not os.path.exists(model_path):
        logger.error(f"模型权重路径不存在: {model_path}")
        logger.error(f"请设置 ASCEND_MODEL_DIR 环境变量指向模型根目录")
        sys.exit(1)

    from ascend_inference.core.spec import ModelSpec
    from ascend_inference.core.io import InputSchema, OutputSchema, InputMode, OutputMode

    spec = ModelSpec(
        name=model.name,
        model_id=model.model_id,
        domain=model.domain,
        backend="server",
        entry=model.config_ref,
        engine=model.engine,
        input_schema=InputSchema(mode=InputMode.TEXT),
        output_schema=OutputSchema(mode=OutputMode.TEXT),
    )

    backend = ServerBackend()
    inputs = {"model_path": model_path}

    if args.server:
        _run_server_mode(spec, inputs, model)
    else:
        _run_single_inference(backend, spec, inputs, model)


def _run_single_inference(backend, spec, inputs, model):
    """单次推理模式。"""
    logger.info("开始推理...")
    start_time = time.time()
    result = backend.execute(spec, inputs)
    elapsed = time.time() - start_time

    if result.success:
        logger.info(f"推理成功 (耗时: {elapsed:.1f}s)")
        if isinstance(result.data, dict):
            choices = result.data.get("choices", [])
            if choices:
                message = choices[0].get("message", {})
                content = message.get("content", "")
                print(f"\n{content}")
            else:
                print(json.dumps(result.data, indent=2, ensure_ascii=False))
        else:
            print(f"\n{result.data}")
    else:
        logger.error(f"推理失败: {result.error_message}")
        sys.exit(1)


def _run_server_mode(spec, inputs, model):
    """服务模式：启动服务并保持运行。"""
    import subprocess
    from ascend_inference.core.env import build_process_env
    from ascend_inference.api import get_config_path

    config_path = get_config_path(spec.entry)
    with open(config_path, "r", encoding="utf-8") as f:
        config = json.load(f)

    server_config = config.get("server", {})
    port = server_config.get("port", 9001)
    model_path = inputs["model_path"]

    if spec.engine == "vllm":
        exec_args = _build_vllm_serve_command(server_config, model_path, port)
    elif spec.engine == "sglang":
        exec_args = _build_sglang_serve_command(server_config, model_path, port)
    else:
        logger.error(f"服务模式不支持引擎: {spec.engine}")
        sys.exit(1)

    env = build_process_env(config.get("env", {}))

    logger.info(f"启动服务: {spec.engine} @ port {port}")
    logger.info(f"API 地址: http://localhost:{port}/v1")
    logger.info("按 Ctrl+C 停止服务")

    try:
        proc = subprocess.Popen(exec_args, env=env)
        proc.wait()
    except KeyboardInterrupt:
        logger.info("\n停止服务...")
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()


def _build_vllm_serve_command(server_config: dict, model_path: str, port: int) -> list[str]:
    """构建 vLLM 服务启动命令。"""
    cmd = [sys.executable, "-m", "vllm.entrypoints.openai.api_server", "--model", model_path]
    for k, v in server_config.items():
        if k in ("port", "served-model-name"):
            continue
        if v is None or v == "":
            continue
        if isinstance(v, bool):
            if v:
                cmd.append(f"--{k}")
        else:
            cmd.extend([f"--{k}", str(v)])
    if "--port" not in str(cmd):
        cmd.extend(["--port", str(port)])
    if "--shutdown-timeout" not in str(cmd):
        cmd.extend(["--shutdown-timeout", "5"])
    return cmd


def _build_sglang_serve_command(server_config: dict, model_path: str, port: int) -> list[str]:
    """构建 SGLang 服务启动命令。"""
    cmd = [sys.executable, "-m", "sglang.launch_server", "--model-path", model_path]
    for k, v in server_config.items():
        if k in ("port",):
            continue
        if v is None or v == "":
            continue
        if isinstance(v, bool):
            if v:
                cmd.append(f"--{k}")
        else:
            cmd.extend([f"--{k}", str(v)])
    if "--port" not in str(cmd):
        cmd.extend(["--port", str(port)])
    return cmd


# ── Native 模式（向后兼容） ────────────────────────────────────────────

def run_native_mode(args):
    """Native 模式推理（供 ascend-test batch_orchestrator 调用）。"""
    from ascend_inference.backends.native_backend import NativeBackend
    from ascend_inference.core.spec import ModelSpec
    from ascend_inference.core.io import InputSchema, OutputSchema, InputMode, OutputMode

    module = args.module
    if not module:
        logger.error("native 模式需要 --module 参数")
        sys.exit(1)

    # 构建 entry 路径
    entry = f"ascend_inference.models.{module}" if not module.startswith("ascend_inference.") else module

    # 推断输出模式
    output = args.output
    if output:
        if output.endswith(".json"):
            output_mode = OutputMode.JSON
        else:
            output_mode = OutputMode.FILE
    else:
        output_mode = OutputMode.TEXT

    # 推断输入模式
    if args.prompt and args.input_file:
        input_mode = InputMode.MIXED
    elif args.prompt:
        input_mode = InputMode.TEXT
    else:
        input_mode = InputMode.FILE

    spec = ModelSpec(
        name=module.split(".")[-1],
        model_id=args.model_path,
        domain=args.domain,
        backend="native",
        entry=entry,
        input_schema=InputSchema(mode=input_mode),
        output_schema=OutputSchema(mode=output_mode),
    )

    inputs = {"model_path": args.model_path}
    if output:
        inputs["output"] = output
    if args.prompt:
        inputs["prompt"] = args.prompt
    if args.input_file:
        inputs["input_file"] = args.input_file
    if hasattr(args, 'text') and args.text:
        inputs["text"] = args.text
    if hasattr(args, 'audio_path') and args.audio_path:
        inputs["audio_path"] = args.audio_path
    if hasattr(args, 'language') and args.language:
        inputs["language"] = args.language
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
        try:
            inputs["weights"] = json.loads(args.weights)
        except json.JSONDecodeError:
            inputs["weights"] = args.weights
    if hasattr(args, "scorer") and args.scorer:
        inputs["scorer"] = args.scorer
    if hasattr(args, "backend") and args.backend:
        inputs["backend"] = args.backend
    if args.extra_args:
        try:
            extra = json.loads(args.extra_args)
            inputs.update(extra)
        except json.JSONDecodeError as e:
            logger.error(f"extra_args 解析失败: {e}")
            sys.exit(1)

    backend = NativeBackend()
    logger.info(f"执行推理: {spec.name} (backend=native)")
    result = backend.execute(spec, inputs)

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


# ── 主入口 ───────────────────────────────────────────────────────────



def cmd_smoke(args):
    """冒烟测试：快速验证轻量级模型能力。"""
    import ascend_inference
    
    # 定义冒烟测试用例：选择轻量级、代表性模型
    smoke_cases = {
        'vllm': [
            'qwen3.5-0.8b',           # 最小 LLM
            'qwen3-embedding-0.6b',   # Embedding 模型
        ],
        'sglang': [
            'qwen3-32b',              # SGLang 代表性模型
        ],
    }
    
    engine = args.engine
    if engine not in smoke_cases:
        logger.error(f"引擎 {engine} 不支持冒烟测试")
        sys.exit(1)
    
    models_to_test = smoke_cases[engine]
    logger.info(f"开始冒烟测试: {engine} 引擎")
    logger.info(f"测试模型: {', '.join(models_to_test)}")
    logger.info("=" * 60)
    
    results = []
    for model_name in models_to_test:
        logger.info(f"\n测试模型: {model_name}")
        try:
            model, err = resolve_model(model_name, engine)
            if err:
                logger.error(f"  ❌ 模型解析失败: {err}")
                results.append((model_name, False, err))
                continue
            
            if not model.model_id:
                logger.error(f"  ❌ 模型配置缺少 model_id")
                results.append((model_name, False, "缺少 model_id"))
                continue
            
            model_path = resolve_model_path(model.model_id)
            if not os.path.exists(model_path):
                logger.warning(f"  ⚠️  模型权重不存在: {model_path}")
                logger.warning(f"     (跳过实际推理，仅验证配置)")
                results.append((model_name, True, "配置验证通过（权重不存在）"))
                continue
            
            # 执行单次推理
            from ascend_inference.core.spec import ModelSpec
            from ascend_inference.core.io import InputSchema, OutputSchema, InputMode, OutputMode
            from ascend_inference.backends.server_backend import ServerBackend
            
            spec = ModelSpec(
                name=model.name,
                model_id=model.model_id,
                domain=model.domain,
                backend="server",
                entry=model.config_ref,
                engine=model.engine,
                input_schema=InputSchema(mode=InputMode.TEXT),
                output_schema=OutputSchema(mode=OutputMode.TEXT),
            )
            
            backend = ServerBackend()
            inputs = {"model_path": model_path, "_smoke_timeout": 180}
            
            start_time = time.time()
            result = backend.execute(spec, inputs)
            elapsed = time.time() - start_time
            
            if result.success:
                logger.info(f"  ✅ 推理成功 (耗时: {elapsed:.1f}s)")
                results.append((model_name, True, f"推理成功 {elapsed:.1f}s"))
            else:
                logger.error(f"  ❌ 推理失败: {result.error_message}")
                results.append((model_name, False, result.error_message))
        
        except Exception as e:
            logger.error(f"  ❌ 异常: {e}")
            results.append((model_name, False, str(e)))
    
    # 输出汇总
    logger.info("\n" + "=" * 60)
    logger.info("冒烟测试汇总")
    logger.info("=" * 60)
    passed = sum(1 for _, success, _ in results if success)
    total = len(results)
    for model_name, success, msg in results:
        status = "✅" if success else "❌"
        logger.info(f"{status} {model_name}: {msg}")
    
    logger.info(f"\n总计: {passed}/{total} 通过")
    
    if passed < total:
        sys.exit(1)


def main():
    # 检测是否为 native 模式（向后兼容）
    if "--module" in sys.argv:
        parser = argparse.ArgumentParser(description="ascend-inference Native 模式")
        parser.add_argument("--module", type=str, required=True, help="推理模块路径")
        parser.add_argument("--model_path", type=str, required=True, help="模型权重路径")
        parser.add_argument("--output", type=str, help="输出文件路径")
        parser.add_argument("--domain", type=str, default="unknown", help="能力域")
        parser.add_argument("--prompt", type=str, help="文本提示")
        parser.add_argument("--input_file", type=str, help="输入文件路径")
        parser.add_argument("--text", type=str, help="文本输入（TTS 等）")
        parser.add_argument("--audio_path", type=str, help="音频文件路径")
        parser.add_argument("--language", type=str, help="语言参数")
        parser.add_argument("--height", type=int, help="图像/视频高度")
        parser.add_argument("--width", type=int, help="图像/视频宽度")
        parser.add_argument("--num_inference_steps", type=int, help="推理步数")
        parser.add_argument("--num_frames", type=int, help="视频帧数")
        parser.add_argument("--fps", type=int, help="视频帧率")
        parser.add_argument("--weights", type=str, help="权重路径")
        parser.add_argument("--scorer", type=str, help="评分器名称")
        parser.add_argument("--backend", type=str, help="推理后端名称")
        parser.add_argument("--extra_args", type=str, help="额外参数 (JSON)")
        args = parser.parse_args()
        run_native_mode(args)
        return

    # run 命令（新接口）
    parser = argparse.ArgumentParser(
        prog="run",
        description="ascend-inference: 昇腾 NPU 单模型推理",
    )
    parser.add_argument("-e", "--engine", type=str, choices=["vllm", "sglang", "torch"], help="推理引擎")
    parser.add_argument("-t", "--type", type=str, default=None, help="能力域过滤 (如 nlp, vision_language, omni; 也支持 llm, vlm)")
    parser.add_argument("--list", "-l", action="store_true", dest="show_list", help="查看可用模型列表")
    parser.add_argument("--server", "-s", action="store_true", help="启动服务模式（保持运行）")
    parser.add_argument("--smoke", action="store_true", help="冒烟测试：快速验证轻量级模型能力")
    parser.add_argument("model", nargs="?", type=str, help="模型序号或名称")

    args = parser.parse_args()

    if not args.engine:
        parser.error("请指定引擎: -e vllm, -e sglang 或 -e torch")

    if args.show_list:
        cmd_list(args)
        return

    if args.smoke:
        cmd_smoke(args)
        return

    if not args.model:
        parser.error("请指定模型: 序号或名称。使用 --list 查看可用模型")

    cmd_run(args)


if __name__ == "__main__":
    main()
