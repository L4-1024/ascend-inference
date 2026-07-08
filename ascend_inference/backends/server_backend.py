"""Server 后端：HTTP 服务生命周期管理。

用于 vLLM/SGLang 等推理引擎。统一处理：
- 启动服务
- 等待就绪
- 调用 API
- 停止服务
"""

from __future__ import annotations

import json
import logging
import os
import subprocess
import sys
import time
from typing import Any

import requests

from ascend_inference.backends.base import Backend, InferenceResult
from ascend_inference.core.env import build_process_env
from ascend_inference.core.io import OutputMode
from ascend_inference.core.spec import ModelSpec

logger = logging.getLogger(__name__)


class ServerBackend(Backend):
    """Server 后端：启动 HTTP 服务 → 调用 API → 返回响应。"""

    def can_handle(self, spec: ModelSpec) -> bool:
        return spec.backend == "server"

    def execute(self, spec: ModelSpec, inputs: dict[str, Any]) -> InferenceResult:
        """执行推理。

        流程：
        1. 加载引擎配置
        2. 启动服务
        3. 等待就绪
        4. 调用 API
        5. 停止服务
        6. 返回 InferenceResult
        """
        start_time = time.time()
        proc = None

        try:
            # 加载引擎配置
            config = self._load_config(spec)
            model_path = inputs.get("model_path", "")
            if not model_path:
                raise ValueError("缺少 model_path 参数")

            # 构建启动命令
            exec_args, port, api_root, served_model_name = self._build_command(spec, config, model_path)

            # 设置环境变量
            env = build_process_env(config.get("env", {}))
            env.update(build_process_env(spec.env))

            # 启动服务
            logger.info(f"启动服务: {spec.engine} - {served_model_name}")
            proc = subprocess.Popen(
                exec_args,
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
            )

            # 等待就绪（支持冒烟测试短超时）
            smoke_timeout = inputs.pop("_smoke_timeout", None)
            server_timeout = smoke_timeout or config.get("client", {}).get("server-timeout", 120)
            ready, err_msg = self._wait_for_server(api_root, server_timeout, proc)
            if not ready:
                raise RuntimeError(err_msg)

            logger.info(f"服务已就绪: {api_root}")

            # 调用 API
            response_data = self._call_api(api_root, served_model_name, config)

            execution_time = time.time() - start_time

            return InferenceResult(
                mode=OutputMode.TEXT,
                data=response_data,
                success=True,
                execution_time_sec=execution_time,
                metadata={
                    "api_root": api_root,
                    "served_model_name": served_model_name,
                    "port": port,
                },
            )

        except Exception as e:
            execution_time = time.time() - start_time
            logger.error(f"推理失败: {spec.name} - {e}", exc_info=True)
            return InferenceResult(
                mode=OutputMode.TEXT,
                data=None,
                success=False,
                error_message=str(e),
                execution_time_sec=execution_time,
            )

        finally:
            # 停止服务
            if proc is not None:
                logger.info("停止服务")
                proc.terminate()
                try:
                    proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    proc.kill()

    def _load_config(self, spec: ModelSpec) -> dict[str, Any]:
        """加载引擎配置 JSON。"""
        import ascend_inference

        config_path = ascend_inference.get_config_path(spec.entry)
        with open(config_path, "r", encoding="utf-8") as f:
            return json.load(f)

    def _build_command(
        self, spec: ModelSpec, config: dict[str, Any], model_path: str
    ) -> tuple[list[str], int, str, str]:
        """构建服务启动命令。

        Returns:
            (exec_args, port, api_root, served_model_name)
        """
        engine = spec.engine
        server_config = config.get("server", {})

        port = server_config.get("port", 9001 if engine == "vllm" else 30111)
        meta = config.get("meta") or {}
        served_model_name = (
            server_config.get("served-model-name")
            or config.get("model_name")
            or (meta.get("model_id") if isinstance(meta, dict) else None)
            or os.path.basename(model_path)
        )

        if engine == "vllm":
            exec_args = self._build_vllm_command(server_config, model_path, port, served_model_name)
        elif engine == "sglang":
            exec_args = self._build_sglang_command(server_config, model_path, port, served_model_name)
        else:
            raise ValueError(f"不支持的引擎: {engine}")

        api_root = f"http://localhost:{port}/v1"
        return exec_args, port, api_root, served_model_name

    def _build_vllm_command(
        self, server_config: dict[str, Any], model_path: str, port: int, served_model_name: str
    ) -> list[str]:
        """构建 vLLM 启动命令。"""
        vllm_config = []
        for k, v in server_config.items():
            if k in ("port", "served-model-name"):
                continue
            if v is None or v == "":
                continue
            if isinstance(v, bool):
                if v:
                    vllm_config.append(f"--{k}")
            else:
                vllm_config.extend([f"--{k}", str(v)])

        if "--served-model-name" not in vllm_config and served_model_name:
            vllm_config += ["--served-model-name", served_model_name]
        if "--port" not in vllm_config:
            vllm_config += ["--port", str(port)]
        if "--shutdown-timeout" not in vllm_config:
            vllm_config += ["--shutdown-timeout", "5"]

        return [sys.executable, "-m", "vllm.entrypoints.openai.api_server", "--model", model_path] + vllm_config

    def _build_sglang_command(
        self, server_config: dict[str, Any], model_path: str, port: int, served_model_name: str
    ) -> list[str]:
        """构建 SGLang 启动命令。"""
        sglang_config = []
        for k, v in server_config.items():
            if k in ("port", "served-model-name"):
                continue
            if v is None or v == "":
                continue
            if isinstance(v, bool):
                if v:
                    sglang_config.append(f"--{k}")
            else:
                sglang_config.extend([f"--{k}", str(v)])

        if "--port" not in sglang_config:
            sglang_config += ["--port", str(port)]

        return [sys.executable, "-m", "sglang.launch_server", "--model-path", model_path] + sglang_config

    def _wait_for_server(self, api_root: str, timeout: int, proc: subprocess.Popen | None = None) -> tuple[bool, str]:
        """等待服务就绪。

        如果提供了 proc，会检测进程是否提前退出，避免无意义地等待完整超时。

        Returns:
            (ready, error_msg): ready 为 True 表示服务就绪；为 False 时 error_msg 说明原因。
        """
        health_url = f"{api_root}/models"
        start_time = time.time()

        while time.time() - start_time < timeout:
            # 提前检测进程是否已退出
            if proc is not None and proc.poll() is not None:
                return False, f"服务进程已退出 (退出码: {proc.returncode})"
            try:
                response = requests.get(health_url, timeout=5)
                if response.status_code == 200:
                    return True, ""
            except requests.RequestException:
                pass
            time.sleep(2)

        return False, f"服务启动超时 ({timeout}s)"

    def _call_api(self, api_root: str, model_name: str, config: dict[str, Any]) -> dict[str, Any]:
        """调用 API。"""
        body = config.get("body", {})

        if "messages" in body:
            # Chat 接口
            url = f"{api_root}/chat/completions"
            request_data = {
                "model": model_name,
                "messages": body["messages"],
                "temperature": body.get("temperature", 0.7),
                "top_p": body.get("top_p", 0.95),
                "max_tokens": body.get("max_completion_tokens", 2048),
                "stream": body.get("stream", False),
            }
        elif "input" in body:
            # Embedding 接口
            url = f"{api_root}/embeddings"
            request_data = {
                "model": model_name,
                "input": body["input"],
            }
        else:
            raise ValueError("body 中既没有 messages 也没有 input 字段")

        headers = {"Content-Type": "application/json"}
        response = requests.post(url, json=request_data, headers=headers, timeout=360)
        response.raise_for_status()

        return response.json()
