"""模型注册表：name → ModelSpec 映射。

提供全局注册表，支持：
- 注册模型规格
- 按 name 查询
- 按 domain 过滤
- 按 backend 过滤
"""

from __future__ import annotations

from typing import Iterator

from ascend_inference.core.spec import ModelSpec


class ModelRegistry:
    """模型注册表。"""

    def __init__(self):
        self._specs: dict[str, ModelSpec] = {}

    def register(self, spec: ModelSpec) -> None:
        """注册一个模型规格。

        Args:
            spec: 模型规格。

        Raises:
            ValueError: 名称已存在。
        """
        if spec.name in self._specs:
            raise ValueError(f"模型名称已存在: {spec.name}")
        self._specs[spec.name] = spec

    def get(self, name: str) -> ModelSpec | None:
        """按名称获取模型规格，不存在返回 None。"""
        return self._specs.get(name)

    def get_or_raise(self, name: str) -> ModelSpec:
        """按名称获取模型规格，不存在抛出异常。"""
        spec = self.get(name)
        if spec is None:
            raise KeyError(f"模型不存在: {name}")
        return spec

    def list_all(self) -> list[ModelSpec]:
        """返回所有已注册模型。"""
        return list(self._specs.values())

    def filter_by_domain(self, domain: str) -> list[ModelSpec]:
        """按能力域过滤。支持前缀匹配，如 'scoring' 匹配 'scoring.video'。"""
        return [
            spec for spec in self._specs.values()
            if spec.domain == domain or spec.domain.startswith(domain + ".")
        ]

    def filter_by_backend(self, backend: str) -> list[ModelSpec]:
        """按执行模式过滤。"""
        return [spec for spec in self._specs.values() if spec.backend == backend]

    def __iter__(self) -> Iterator[ModelSpec]:
        return iter(self._specs.values())

    def __len__(self) -> int:
        return len(self._specs)

    def __contains__(self, name: str) -> bool:
        return name in self._specs


# 全局注册表实例
registry = ModelRegistry()
