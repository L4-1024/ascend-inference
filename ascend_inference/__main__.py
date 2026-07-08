"""ascend-inference CLI 入口。

支持两种模式：

1. run 命令（新接口）：单模型推理，开箱即用
   run -e vllm --list
   run -e vllm qwen3.5-27b
   run -e torch glm-image

2. Offline 模式（向后兼容，供 ascend-test batch_orchestrator 调用）：
   python -m ascend --module image_generation.glm_image --model_path /data/models/...
"""

from __future__ import annotations

import argparse
import socket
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
    """获取模型权重根目录（统一走 GlobalConfig，兼容 GLOBAL_MODELS/MODEL_DIR env）。"""
    from ascend_inference.core.paths import get_global_config
    return get_global_config().models


def resolve_model_path(model_id: str) -> str:
    """从 model_id 解析模型权重路径。

    解析优先级：
    1. MODEL_DIR/model_id（标准路径）
    2. MODEL_DIR 本身作为模型目录（MODEL_DIR 直接指向模型）
    """
    model_dir = get_model_dir()
    # 优先尝试 MODEL_DIR/model_id
    path = os.path.join(model_dir, model_id)
    if os.path.exists(path):
        return path
    # 回退：MODEL_DIR 本身即为模型目录
    if os.path.exists(model_dir):
        return model_dir
    # 都不存在，返回标准路径（由调用方报错）
    return path


def cmd_list(args):
    """列出指定引擎下的模型。"""
    import ascend_inference

    models = ascend_inference.list_models(engine=args.engine, model_type=args.domain)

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


def find_available_port(start_port: int = 10000) -> int:
    """从指定端口开始查找可用端口。"""
    port = start_port
    while port < 65535:
        try:
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
                s.bind(('0.0.0.0', port))
                return port
        except OSError:
            port += 1
    raise RuntimeError(f"无法找到可用端口（从 {start_port} 开始）")


def cmd_run(args):
    """运行单个模型推理。"""
    import ascend_inference

    model, err = resolve_model(args.model, args.engine, args.domain)
    if err:
        logger.error(err)
        sys.exit(1)

    # scoring 域用 weights（不依赖 model_id / model_path）；其他域要求 model_id（来自 meta）
    _is_scoring = model.domain == "scoring"
    if not _is_scoring and not model.model_id:
        logger.error(f"模型 {model.name} 的配置中缺少 model_id 字段")
        sys.exit(1)

    model_path = resolve_model_path(model.model_id) if model.model_id else ""
    logger.info(f"模型: {model.name}")
    logger.info(f"引擎: {model.engine}")
    logger.info(f"配置: {model.config_ref}")
    logger.info(f"卡数: {model.num_cards}")
    if model.model_id:
        logger.info(f"权重: {model_path}")

    if not _is_scoring and not os.path.exists(model_path):
        logger.error(f"模型权重路径不存在: {model_path}")
        logger.error(f"请设置 MODEL_DIR 环境变量指向模型根目录")
        sys.exit(1)

    # 自动下载缺失的依赖
    from ascend_inference.core.auto_downloader import check_and_download_dependencies
    config_path = ascend_inference.get_config_path(model.config_ref)
    with open(config_path, 'r', encoding='utf-8') as f:
        config = json.load(f)
    
    if not check_and_download_dependencies(config):
        logger.error(f"依赖下载失败，无法运行模型: {model.name}")
        sys.exit(1)

    from ascend_inference.core.spec import ModelSpec
    from ascend_inference.core.io import get_schema_for_domain

    input_schema, output_schema = get_schema_for_domain(model.domain)

    # torch 引擎使用 offline 后端（一次性推理）
    if model.engine == "torch":
        # 收集 CLI 传入的额外参数
        extra_inputs = {}
        if hasattr(args, 'audio_path') and args.audio_path:
            extra_inputs['audio_path'] = args.audio_path
        if hasattr(args, 'input_file') and args.input_file:
            extra_inputs['input_file'] = args.input_file
        if hasattr(args, 'prompt') and args.prompt:
            extra_inputs['prompt'] = args.prompt
        if hasattr(args, 'text') and args.text:
            extra_inputs['text'] = args.text
        _run_offline_mode(model, model_path, input_schema, output_schema, extra_inputs)
    else:
        # vllm/sglang 使用 server 后端
        from ascend_inference.backends.server_backend import ServerBackend

        spec = ModelSpec(
            name=model.name,
            model_id=model.model_id,
            domain=model.domain,
            backend="server",
            entry=model.config_ref,
            engine=model.engine,
            input_schema=input_schema,
            output_schema=output_schema,
        )

        backend = ServerBackend()
        inputs = {"model_path": model_path}
        _run_server_mode(spec, inputs, model, args.port)


def _run_offline_mode(model, model_path, input_schema, output_schema, extra_inputs=None):
    """Offline 模式：一次性推理执行。
    
    Args:
        extra_inputs: 可选的额外输入参数（如 audio_path, input_file, prompt 等）
    """
    from ascend_inference.api import get_config_path
    from ascend_inference.core.env import build_process_env
    from ascend_inference.backends.offline_backend import OfflineBackend
    from ascend_inference.core.spec import ModelSpec
    from ascend_inference.core.output_organizer import create_organizer, InferenceMetadata

    config_path = get_config_path(model.config_ref)
    with open(config_path, "r", encoding="utf-8") as f:
        config = json.load(f)

    entry = config.get("entry", "")
    if not entry:
        logger.error(f"配置中缺少 entry 字段（推理模块路径）")
        sys.exit(1)

    default_args = config.get("default_args", {})
    env = build_process_env(config.get("env", {}))

    # 解析相对路径（相对于项目根目录）
    pkg_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    for key in ['audio_path', 'input_file', 'image', 'prompt_file', 'video_path']:
        if key in default_args and default_args[key]:
            path_val = default_args[key]
            if not os.path.isabs(path_val):
                # 相对路径，相对于项目根目录
                default_args[key] = os.path.join(pkg_root, path_val)
                logger.info(f"解析相对路径 {key}: {path_val} -> {default_args[key]}")

    # scoring 的 weights: 相对路径按 media_eval_models 解析
    # weights 值可为 str（相对路径）或 dict（富化元数据，取其 path 字段）
    from ascend_inference.core.paths import get_global_config
    global_config = get_global_config()
    weights_val = default_args.get("weights")
    if weights_val:
        media_root = global_config.media_eval_models

        def _weight_path(v):
            if isinstance(v, dict):
                return v.get('path', '') or ''
            return v if isinstance(v, str) else ''

        if isinstance(weights_val, dict):
            resolved = {}
            for wk, wv in weights_val.items():
                pv = _weight_path(wv)
                resolved[wk] = pv if (not pv or os.path.isabs(pv)) else os.path.join(media_root, pv)
            default_args["weights"] = resolved
            logger.info(f"解析评分权重 weights(dict) 相对于 media_eval_models: {media_root}")
        elif isinstance(weights_val, str) and not os.path.isabs(weights_val):
            default_args["weights"] = os.path.join(media_root, weights_val)
            logger.info(f"解析评分权重 weights(str) 相对于 media_eval_models: {media_root}")

    # 设置环境变量
    for key, value in env.items():
        os.environ[key] = value

    # 使用输出组织器创建隔离目录
    outputs_root = global_config.outputs or "/data/outputs"
    
    output_ext = _get_output_extension(model.domain)
    organizer = create_organizer(outputs_root, model.domain, model.name)
    output_path = organizer.get_output_path(output_ext)

    spec = ModelSpec(
        name=model.name,
        model_id=model.model_id,
        domain=model.domain,
        backend="offline",
        entry=entry,
        input_schema=input_schema,
        output_schema=output_schema,
        env=config.get("env", {}),
        default_args=default_args,
        num_cards=model.num_cards,
        engine="torch",
    )

    backend = OfflineBackend()
    inputs = {
        "model_path": model_path,
        "output": output_path,
        **default_args,
        **(extra_inputs or {}),
    }

    logger.info(f"推理模块：{entry}")
    logger.info(f"输出路径：{output_path}")

    start_time = time.time()
    result = backend.execute(spec, inputs)
    elapsed = time.time() - start_time

    # 写入元信息
    metadata = InferenceMetadata(
        model_name=model.name,
        model_id=model.model_id,
        domain=model.domain,
        engine="torch",
        backend="offline",
        input_params={k: v for k, v in default_args.items() if k != "output"},
        output_files=[output_path] if result.success else [],
        timestamp=organizer.timestamp,
        start_time=start_time,
        end_time=time.time(),
        inference_time_sec=elapsed,
        success=result.success,
        error_message=result.error_message or "",
        hostname=os.uname().nodename,
        gpu_device=os.environ.get("ASCEND_RT_VISIBLE_DEVICES", "0"),
    )
    
    # 对于 scoring 域，只保留分数结果，不写入包含敏感信息的元数据
    if model.domain == "scoring" and result.success and os.path.exists(output_path):
        try:
            # 读取已有的评分结果（由 runner.py 写入）
            with open(output_path, 'r', encoding='utf-8') as f:
                scoring_result = json.load(f)
            
            # 只添加必要的元信息，不包含绝对路径等敏感信息
            scoring_result['_metadata'] = {
                "model_name": model.name,
                "model_id": model.model_id,
                "domain": model.domain,
                "engine": "torch",
                "timestamp": organizer.timestamp,
                "inference_time_sec": round(elapsed, 3),
                "success": True,
            }
            
            # 写回清理后的结果
            with open(output_path, 'w', encoding='utf-8') as f:
                json.dump(scoring_result, f, indent=2, ensure_ascii=False)
            
            logger.info(f"评分结果已保存到：{output_path}")
        except Exception as e:
            logger.warning(f"保存评分结果失败：{e}")
    else:
        organizer.finalize(metadata)

    if result.success:
        logger.info(f"✅ 推理成功 (耗时：{elapsed:.1f}s)")
        if result.data:
            logger.info(f"输出：{result.data}")
    else:
        logger.error(f" 推理失败：{result.error_message}")
        sys.exit(1)


def _get_output_extension(domain: str) -> str:
    """根据 domain 返回输出文件扩展名。"""
    ext_map = {
        "image_generation": ".png",
        "video_generation": ".mp4",
        "audio_generation": ".wav",
        "audio_understanding": ".json",
        "scoring": ".json",
        "llm": ".json",
        "vision_language": ".json",
        "omni": ".json",
    }
    return ext_map.get(domain, ".json")


def _run_server_mode(spec, inputs, model, port: int = None):
    """服务模式：启动服务并保持运行。"""
    import subprocess
    from ascend_inference.core.env import build_process_env
    from ascend_inference.api import get_config_path

    config_path = get_config_path(spec.entry)
    with open(config_path, "r", encoding="utf-8") as f:
        config = json.load(f)

    server_config = config.get("server", {})
    if port is None:
        port = find_available_port(10000)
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

        # 等待服务就绪
        import requests
        server_timeout = config.get("client", {}).get("server-timeout", 300)
        logger.info(f"等待服务启动（超时: {server_timeout}秒）...")
        start_time = time.time()
        while time.time() - start_time < server_timeout:
            try:
                resp = requests.get(f"http://localhost:{port}/v1/models", timeout=5)
                if resp.status_code == 200:
                    logger.info("✅ 服务已就绪")
                    break
            except Exception:
                pass
            time.sleep(2)
        else:
            logger.warning("⚠️  服务启动超时，但进程仍在运行")

        # 打印请求示例
        body = config.get("body", {})
        if body:
            logger.info("\n" + "=" * 60)
            logger.info("请求示例:")
            logger.info("=" * 60)
            body_json = json.dumps(body, ensure_ascii=False)
            curl_cmd = f"curl http://localhost:{port}/v1/chat/completions \\\n  -H \"Content-Type: application/json\" \\\n  -d '{body_json}'"
            print(curl_cmd)
            logger.info("=" * 60 + "\n")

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


# ── check 命令 ───────────────────────────────────────────────────────

def _download_all_weights(engines: list[str], model_type: str | None) -> None:
    """对所有模型的缺失/无效权重触发自动下载。"""
    import ascend_inference
    from ascend_inference.core.auto_downloader import check_and_download_dependencies

    logger.info("下载模式：检查并下载缺失/无效权重")
    logger.info("=" * 70)
    for engine in engines:
        models = ascend_inference.list_models(engine=engine, model_type=model_type)
        for m in models:
            try:
                cfg_path = ascend_inference.get_config_path(m.config_ref)
                with open(cfg_path, "r", encoding="utf-8") as f:
                    config = json.load(f)
            except Exception as e:
                logger.warning(f"[{engine}] 跳过 {m.name}: 读取配置失败 {e}")
                continue
            logger.info(f"[{engine}] 检查依赖: {m.name}")
            check_and_download_dependencies(config)


def cmd_check(args):
    """全量检查：验证所有模型的权重和输入文件是否存在（跨所有引擎）。"""
    from ascend_inference.core.checker import check_all_models
    from ascend_inference.core.paths import get_global_config

    model_dir = get_model_dir()
    engines = ["vllm", "sglang", "torch"]

    # --download: 先对所有模型触发依赖下载（缺失/0字节/过小都会重下），再做检查
    if getattr(args, "download", False):
        _download_all_weights(engines, args.domain)

    total_passed = 0
    total_failed = 0

    # 收集所有失败模型的详细信息
    all_failures = []

    for engine in engines:
        logger.info(f"\n检查引擎: {engine}")
        logger.info("=" * 70)

        report = check_all_models(
            engine=engine,
            model_dir=model_dir,
            model_type=args.domain,
        )

        if report.total == 0:
            logger.info(f"引擎 {engine} 下没有可用模型")
            continue

        for line in report.summary_lines():
            print(line)

        total_failed += report.failed_count
        total_passed += report.passed_count

        # 收集失败模型的详细信息
        for r in report.results:
            if not r.passed:
                for item in r.failed_items:
                    all_failures.append({
                        "engine": engine,
                        "model_name": r.model_name,
                        "domain": r.domain,
                        "check_item": item.name,
                        "error_message": item.message,
                    })

    # 打印详细的失败汇总
    logger.info("\n" + "=" * 70)
    logger.info(f"总计: 通过 {total_passed}, 失败 {total_failed}")
    
    if all_failures:
        logger.info("\n" + "=" * 70)
        logger.info("失败模型详细汇总")
        logger.info("=" * 70)
        
        # 按模型分组
        from collections import defaultdict
        by_model = defaultdict(list)
        for failure in all_failures:
            key = f"{failure['engine']}|{failure['model_name']}|{failure['domain']}"
            by_model[key].append(failure)
        
        for model_key, failures in by_model.items():
            engine, model_name, domain = model_key.split('|', 2)
            logger.info(f"\n[{engine}] {model_name} ({domain})")
            logger.info("-" * 60)
            for f in failures:
                logger.info(f"  ✗ {f['check_item']}")
                logger.info(f"    原因: {f['error_message']}")
    
    sys.exit(0 if total_failed == 0 else 1)


# ── smoke 命令 ───────────────────────────────────────────────────────

def cmd_smoke(args):
    """冒烟测试：快速验证轻量级模型能力（跨所有引擎）。"""
    import ascend_inference

    smoke_cases = {
        'vllm': [
            'qwen3.5-0.8b',
            'qwen3-embedding-0.6b',
        ],
        'sglang': [
            'qwen3-32b',
        ],
        'torch': [
            'whisper-large-v3',
        ],
    }

    logger.info("开始冒烟测试（跨所有引擎）")
    logger.info("=" * 60)

    results = []
    for engine, models_to_test in smoke_cases.items():
        logger.info(f"\n引擎: {engine}")
        logger.info(f"测试模型: {', '.join(models_to_test)}")
        logger.info("-" * 60)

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

                # torch 引擎使用 offline 后端
                if model.engine == "torch":
                    from ascend_inference.core.spec import ModelSpec
                    from ascend_inference.core.io import get_schema_for_domain
                    from ascend_inference.backends.offline_backend import OfflineBackend

                    input_schema, output_schema = get_schema_for_domain(model.domain)
                    spec = ModelSpec(
                        name=model.name,
                        model_id=model.model_id,
                        domain=model.domain,
                        backend="offline",
                        entry="",
                        input_schema=input_schema,
                        output_schema=output_schema,
                        engine="torch",
                    )

                    # 读取 entry
                    from ascend_inference.api import get_config_path
                    config_path = get_config_path(model.config_ref)
                    with open(config_path, "r") as f:
                        config = json.load(f)
                    spec.entry = config.get("entry", "")
                    spec.default_args = config.get("default_args", {})

                    backend = OfflineBackend()
                    output_ext = _get_output_extension(model.domain)
                    from ascend_inference.core.paths import get_global_config
                    from ascend_inference.core.output_organizer import create_organizer, InferenceMetadata
                    global_config = get_global_config()
                    outputs_root = global_config.outputs or "/data/outputs"
                    organizer = create_organizer(outputs_root, model.domain, f"smoke_{model.name}")
                    output_path = organizer.get_output_path(output_ext)
                    inputs = {
                        "model_path": model_path,
                        "output": output_path,
                        **spec.default_args,
                    }

                    start_time = time.time()
                    result = backend.execute(spec, inputs)
                    elapsed = time.time() - start_time

                    if result.success:
                        logger.info(f"  ✅ 推理成功 (耗时: {elapsed:.1f}s)")
                        results.append((model_name, True, f"推理成功 {elapsed:.1f}s"))
                    else:
                        logger.error(f"  ❌ 推理失败: {result.error_message}")
                        results.append((model_name, False, result.error_message))
                else:
                    # vllm/sglang 使用 server 后端
                    from ascend_inference.core.spec import ModelSpec
                    from ascend_inference.core.io import get_schema_for_domain
                    from ascend_inference.backends.server_backend import ServerBackend

                    input_schema, output_schema = get_schema_for_domain(model.domain)
                    spec = ModelSpec(
                        name=model.name,
                        model_id=model.model_id,
                        domain=model.domain,
                        backend="server",
                        entry=model.config_ref,
                        engine=model.engine,
                        input_schema=input_schema,
                        output_schema=output_schema,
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


# ── Offline 模式（向后兼容） ──────────────────────────────────────────

def run_offline_mode(args):
    """Offline 模式入口（供 ascend-test batch_orchestrator 调用）。"""
    from ascend_inference.core.spec import ModelSpec
    from ascend_inference.core.io import get_schema_for_domain
    from ascend_inference.backends.offline_backend import OfflineBackend

    domain = getattr(args, 'domain', 'unknown')
    input_schema, output_schema = get_schema_for_domain(domain)

    default_args = {}
    for attr in ['prompt', 'input_file', 'text', 'audio_path', 'language',
                 'height', 'width', 'num_inference_steps', 'num_frames', 'fps']:
        val = getattr(args, attr, None)
        if val is not None:
            default_args[attr] = val
    if hasattr(args, 'weights') and args.weights:
        default_args['weights'] = args.weights
    if hasattr(args, 'scorer') and args.scorer:
        default_args['scorer'] = args.scorer
    if hasattr(args, 'backend') and args.backend:
        default_args['backend'] = args.backend

    spec = ModelSpec(
        name=os.path.basename(args.model_path),
        model_id=args.model_path,
        domain=domain,
        backend="offline",
        entry=args.module,
        input_schema=input_schema,
        output_schema=output_schema,
        default_args=default_args,
    )

    # 使用输出组织器
    from ascend_inference.core.output_organizer import create_organizer, InferenceMetadata
    from ascend_inference.core.paths import get_global_config
    
    outputs_root = get_global_config().outputs or "/data/outputs"
    
    if args.output:
        # 用户指定了输出路径，直接使用
        output_path = args.output
        os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
        organizer = None
    else:
        # 自动创建隔离目录
        organizer = create_organizer(outputs_root, domain, os.path.basename(args.model_path))
        output_ext = _get_output_extension(domain)
        output_path = organizer.get_output_path(output_ext)

    backend = OfflineBackend()
    inputs = {
        "model_path": args.model_path,
        "output": output_path,
        **default_args,
    }

    start_time = time.time()
    result = backend.execute(spec, inputs)
    elapsed = time.time() - start_time

    # 写入元信息（仅当使用了自动目录时）
    if organizer:
        metadata = InferenceMetadata(
            model_name=os.path.basename(args.model_path),
            model_id=args.model_path,
            domain=domain,
            engine="",
            backend="offline",
            input_params={k: v for k, v in default_args.items() if k != "output"},
            output_files=[output_path] if result.success else [],
            timestamp=organizer.timestamp,
            start_time=start_time,
            end_time=time.time(),
            inference_time_sec=elapsed,
            success=result.success,
            error_message=result.error_message or "",
            hostname=os.uname().nodename,
        )
        organizer.finalize(metadata)

    if result.success:
        print(f"✅ 推理成功")
        if organizer:
            print(f"输出目录：{organizer.output_dir}")
    else:
        print(f"❌ 推理失败：{result.error_message}")
        sys.exit(1)


def main():
    # 检测是否为 offline 模式（向后兼容）
    if "--module" in sys.argv:
        parser = argparse.ArgumentParser(description="ascend-inference Offline 模式")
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
        run_offline_mode(args)
        return

    # run 命令（新接口）
    parser = argparse.ArgumentParser(
        prog="run",
        description="ascend-inference: 昇腾 NPU 单模型推理",
    )
    parser.add_argument("-e", "--engine", type=str,
                        choices=["vllm", "sglang", "torch", "onnx"],
                        help="推理引擎")
    parser.add_argument("-d", "--domain", type=str, default=None,
                        help="能力域过滤 (可选值: llm, vision_language, image_generation, "
                             "video_generation, audio_generation, audio_understanding, "
                             "scoring, omni)")
    parser.add_argument("--list", "-l", action="store_true", dest="show_list",
                        help="查看可用模型列表")
    parser.add_argument("--port", "-p", type=int, default=None,
                        help="指定服务端口（默认从 10000 开始自动查找可用端口）")
    parser.add_argument("--smoke", action="store_true",
                        help="冒烟测试：快速验证轻量级模型能力（跨所有引擎）")
    parser.add_argument("--check", "-c", action="store_true",
                        help="全量检查：验证所有模型的权重和输入文件是否存在（跨所有引擎）")
    parser.add_argument("--download", action="store_true",
                        help="配合 --check 使用：对缺失/无效（含 0 字节）权重的模型自动下载")
    parser.add_argument("--update-meta", action="store_true",
                        help="更新所有模型的元数据（从 ModelScope 获取 created_at, download_count 等）")

    parser.add_argument("--prompt", type=str, default=None,
                        help="文本提示（用于 image_generation, video_generation 模型）")
    parser.add_argument("--text", type=str, default=None,
                        help="文本输入（用于 audio_generation TTS 模型，如 cosyvoice, bark 等）")
    parser.add_argument("--input-file", type=str, default=None,
                        help="输入文件路径（用于 audio_understanding, scoring 模型）")
    parser.add_argument("--audio-path", type=str, default=None,
                        help="音频文件路径（用于 audio_understanding 模型，如 beats, moss-audio 等）")
    parser.add_argument("model", nargs="?", type=str,
                        help="模型序号或名称")

    args = parser.parse_args()

    # --smoke 和 --check 不需要 engine 参数
    if args.smoke:
        cmd_smoke(args)
        return

    if args.check:
        cmd_check(args)
        return

    if args.update_meta:
        from ascend_inference.core.model_metadata import update_all_model_meta
        update_all_model_meta()
        return

    # 其他命令需要 engine 参数
    if not args.engine:
        parser.error("请指定引擎: -e vllm, -e sglang 或 -e torch")

    if args.show_list:
        cmd_list(args)
        return

    if not args.model:
        cmd_list(args)
        return

    cmd_run(args)


if __name__ == "__main__":
    main()
