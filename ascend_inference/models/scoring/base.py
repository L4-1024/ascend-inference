"""Scorer 基类：评测打分模型的统一接口。"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any


class ScorerBase(ABC):
    """评测打分模型基类。"""

    @abstractmethod
    def score(self, input_path: str, weights: dict[str, str] | str, **kwargs: Any) -> dict[str, Any]:
        """执行评分。

        Args:
            input_path: 输入文件路径（视频/音频）。
            weights: 权重路径（字典或目录）。
            **kwargs: 额外参数。

        Returns:
            评分结果字典，必须包含 'success' 字段。
        """

    def infer(
        self,
        input_file: str,
        output: str,
        weights: dict[str, str] | str,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """统一推理入口（供 OfflineBackend 调用）。

        Args:
            input_file: 输入文件路径。
            output: 输出 JSON 文件路径。
            weights: 权重路径。
            **kwargs: 额外参数。

        Returns:
            评分结果字典。
        """
        import json
        import os
        import time

        start_time = time.time()

        try:
            result = self.score(input_file, weights, **kwargs)
            result.setdefault("success", True)
            result["inference_time_sec"] = round(time.time() - start_time, 3)
        except Exception as e:
            result = {
                "success": False,
                "error": str(e),
                "inference_time_sec": round(time.time() - start_time, 3),
            }

        # 保存结果到 JSON
        os.makedirs(os.path.dirname(os.path.abspath(output)), exist_ok=True)
        with open(output, "w", encoding="utf-8") as f:
            json.dump(result, f, indent=2, ensure_ascii=False)

        return result
