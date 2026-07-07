# torch 2.11.0 补丁

## fix-device-supports-tma-none-guard/

**问题**：torch 引擎下 `mova-360p-8-npu-inference` / `mova-720p-8-npu-inference`
启动后 torch.compile (dynamo) 追踪阶段崩溃：

```
torch._dynamo.exc.InternalTorchDynamoError: TypeError: '>=' not supported
between instances of 'NoneType' and 'tuple'
  File ".../torch/utils/_triton.py", line 33, in _device_supports_tma
    and torch.cuda.get_device_capability() >= (9, 0)
```

**根因**：`torch/utils/_triton.py::_device_supports_tma()` 直接执行
`torch.cuda.get_device_capability() >= (9, 0)`。当 torch_npu 的 `transfer_to_npu`
被激活时，`torch.cuda.*` 被整体替换为 NPU 版本：`is_available()→True`、
`get_device_capability()→None`（NPU 无 CUDA capability 元组），于是 `None >= (9, 0)`
抛 TypeError，被 dynamo 包装成 `InternalTorchDynamoError`，导致 MOVA 推理脚本启动即失败。

**触发条件（重要，否则独立复现不到）**：`transfer_to_npu` 的激活方式是
`from torch_npu.contrib import transfer_to_npu`（仅 import 该模块即自动激活 monkey-patch，
MOVA 的 `thirdparty/MOVA/mova/utils/adapter.py:13` 正是这么做的；Wan2.2、msmodelslim 同理）。
仅 `import torch_npu`（不导入 `transfer_to_npu` 模块）时该 patch 不激活，
`is_available()` 仍为 False（torch 为 +cpu 构建），`_device_supports_tma` 在 `and` 处短路
返回 False，**不会崩**——这就是 `python -c "import torch_npu,torch; ..."` 单测看不到问题的原因。
复现命令：
```bash
python -c "import torch_npu; from torch_npu.contrib import transfer_to_npu; import torch; \
print(torch.cuda.is_available() and torch.cuda.get_device_capability() >= (9,0))"
# TypeError: '>=' not supported between instances of 'NoneType' and 'tuple'
```

**修复**：`0001-guard-device-supports-tma-against-None-capability.patch` 将单行
`return` 拆为先判 `is_available()/hip`，再 `try/except` 取 `get_device_capability()`，
并 `cap is not None` 兜底。NPU 不支持 CUDA TMA，返回 `False` 语义正确。

**应用方法**：
```bash
cd /opt/mamba/lib/python3.13/site-packages
patch -p1 < /workspace/ascend-sact/ascend-test/patches/torch-2.11.0/fix-device-supports-tma-none-guard/0001-guard-device-supports-tma-against-None-capability.patch
```

**影响范围**：仅 `_device_supports_tma` 的返回值；NPU/非 CUDA 设备由（可能抛 TypeError
或返回 None）改为稳定返回 `False`，不影响真 CUDA Hopper+ 设备的 TMA 判定。

**验证**：`python -c "import torch_npu,torch; from torch.utils._triton import _device_supports_tma; print(_device_supports_tma())"` 由 TypeError 转为返回 `False`。

**建议**：向 pytorch 团队反馈 `_device_supports_tma` 对 None capability 的鲁棒性。
