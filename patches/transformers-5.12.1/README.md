# transformers 5.12.1 补丁

## fix-grouped-mm-fallback-registration/

**问题**：mindie-sd 引擎下 `qwen-image-t2i-1-npu-inference` / `qwen-image-t2i-8-npu-inference`
启动即失败（~9-21s），报错：

```
AttributeError: '_OpNamespace' 'transformers' object has no attribute 'grouped_mm_fallback'
ModuleNotFoundError: Could not import module 'Qwen2_5_VLForConditionalGeneration'.
```

**根因**：`transformers/integrations/moe.py` 在导入时执行：

```python
torch.library.custom_op("transformers::grouped_mm_fallback", ...)
torch.library.register_fake("transformers::grouped_mm_fallback", ...)
torch.library.register_autograd("transformers::grouped_mm_fallback", ...)
```

在 torch 2.11（NPU 构建）下，`custom_op` 并未真正把算子注册到 `transformers` 命名空间，
导致随后 `register_autograd` 内部 `lookup_op` 抛出 `AttributeError`，**整个 `transformers`
包导入失败**，进而 `from transformers import Qwen2_5_VLForConditionalGeneration` 失败。

**修复**：`0001-guard-grouped-mm-fallback-op-registration.patch` 将三步算子注册包进
`try/except (RuntimeError, AttributeError)`。`grouped_mm_fallback` 仅用于 MoE 的
grouped_mm 路径；Qwen-Image 使用的是 `Qwen2_5_VLForConditionalGeneration`（VL 模型，非 MoE），
运行期不会调用该 fallback，因此跳过注册不影响其推理。

**应用方法**：
```bash
cd /opt/mamba/lib/python3.13/site-packages
patch -p1 < /workspace/ascend-sact/ascend-test/patches/transformers-5.12.1/fix-grouped-mm-fallback-registration/0001-guard-grouped-mm-fallback-op-registration.patch
```

**影响范围**：仅放宽算子注册；MoE 模型若需 grouped_mm_fallback 仍需 torch 正确实现该算子（或在能正确注册的环境运行）。

**验证**：`python -c "from transformers import Qwen2_5_VLForConditionalGeneration"` 由 ImportError 转为正常导入。

**建议**：向 transformers 团队反馈 `custom_op` 在 torch 2.11 NPU 构建下的兼容性问题。
