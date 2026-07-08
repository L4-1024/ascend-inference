"""Offline 后端：一次性 Python 执行。

用于图像/视频生成、评测打分、语音处理等所有非服务模型。
通过 import 推理模块并调用 infer() 函数执行推理。
"""

from __future__ import annotations

import importlib
import logging
import os
import time
from typing import Any

from ascend_inference.backends.base import Backend, InferenceResult
from ascend_inference.core.env import build_process_env
from ascend_inference.core.io import OutputMode
from ascend_inference.core.spec import ModelSpec

logger = logging.getLogger(__name__)


class OfflineBackend(Backend):
    """Offline 后端：import 推理模块 → 调用 infer() → 返回结果。"""

    def can_handle(self, spec: ModelSpec) -> bool:
        return spec.backend == "offline"

    def execute(self, spec: ModelSpec, inputs: dict[str, Any]) -> InferenceResult:
        """执行推理。

        流程：
        1. 设置环境变量
        2. import 推理模块
        3. 调用 infer() 函数
        4. 返回 InferenceResult
        """
        start_time = time.time()

        try:
            # 设置环境变量
            env = build_process_env(spec.env)
            for key, value in env.items():
                os.environ[key] = value

            # 加载推理模块
            module_path = spec.entry
            logger.info(f"加载推理模块: {module_path}")
            module = importlib.import_module(module_path)

            # 检查是否有 infer 函数
            if not hasattr(module, "infer"):
                raise AttributeError(f"模块 {module_path} 没有 infer() 函数")

            # 合并默认参数和输入参数
            merged_args = {**spec.default_args, **inputs}

            # 调用 infer()
            logger.info(f"执行推理: {spec.name}")
            result_data = module.infer(**merged_args)

            execution_time = time.time() - start_time

            # 根据输出模式构造结果
            if spec.output_schema.mode == OutputMode.TEXT:
                return InferenceResult(
                    mode=OutputMode.TEXT,
                    data=result_data if isinstance(result_data, str) else str(result_data),
                    success=True,
                    execution_time_sec=execution_time,
                )
            elif spec.output_schema.mode == OutputMode.FILE:
                # infer() 应该返回输出文件路径
                output_file = result_data if isinstance(result_data, str) else result_data.get("output_file", "")
                return InferenceResult(
                    mode=OutputMode.FILE,
                    data=output_file,
                    success=True,
                    execution_time_sec=execution_time,
                )
            elif spec.output_schema.mode == OutputMode.JSON:
                # infer() 应该返回 dict
                return InferenceResult(
                    mode=OutputMode.JSON,
                    data=result_data if isinstance(result_data, dict) else {"result": result_data},
                    success=True,
                    execution_time_sec=execution_time,
                )
            elif spec.output_schema.mode == OutputMode.FILE_AND_JSON:
                # infer() 应该返回 dict，包含 output_file 和其他元数据
                return InferenceResult(
                    mode=OutputMode.FILE_AND_JSON,
                    data=result_data if isinstance(result_data, dict) else {"result": result_data},
                    success=True,
                    execution_time_sec=execution_time,
                )
            else:
                raise ValueError(f"不支持的输出模式: {spec.output_schema.mode}")

        except Exception as e:
            execution_time = time.time() - start_time
            logger.error(f"推理失败: {spec.name} - {e}", exc_info=True)
            return InferenceResult(
                mode=spec.output_schema.mode,
                data=None,
                success=False,
                error_message=str(e),
                execution_time_sec=execution_time,
            )
