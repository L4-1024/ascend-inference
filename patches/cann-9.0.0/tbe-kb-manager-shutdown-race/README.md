# CANN TBE Knowledge Bank Manager 关闭时序竞争修复

## 问题描述

在使用 vLLM 推理引擎部署特定多模态模型（如 HunyuanOCR）时，服务关闭阶段会出现两个异常堆栈：

1. **ConnectionRefusedError**：`BaseManager.close()` 尝试连接已关闭的 SyncManager server
2. **EOFError**：`GlobalMgr.run()` 中的 daemon 线程在 Manager server 关闭后仍阻塞在 `task_q.get()`

## 触发条件

- 仅在使用 TBE（Tensor Boost Engine）运行时编译自定义算子的模型中出现
- 典型场景：HunyuanOCR 等包含特殊图像处理算子的多模态模型
- 标准模型（Qwen、GLM、Kimi 等）不会触发，因为它们的算子已预编译

## 根因分析

这是 **multiprocessing.SyncManager 关闭时序竞争**问题：

1. `RouteServer.finalize()` 先调用 `daemon_process.terminate()` 终止 Manager server
2. Python atexit 触发 `multiprocessing.util._run_finalizers`
3. `BaseManager.close()` 和 `GlobalMgr.run()` 尝试操作已关闭的 Manager server
4. 底层 socket 连接断开，抛出 `ConnectionRefusedError` 或 `EOFError`

## 修复内容

### Patch 1：base_manager.py

将 `close()` 方法整体包裹在 `try/except` 中，捕获 `ConnectionRefusedError`、`EOFError` 和 `OSError`。

**修改文件**：
```
cann-9.0.0/python/site-packages/tbe/common/repository_manager/cann_kb_manager/base_manager.py
```

### Patch 2：multiprocess_util.py

在 `GlobalMgr.run()` 方法中添加异常处理，捕获 daemon 线程在 Manager server 关闭时的异常。

**修改文件**：
```
cann-9.0.0/python/site-packages/tbe/common/repository_manager/utils/multiprocess_util.py
```

## 应用方法

```bash
cd /usr/local/Ascend/cann-9.0.0/python/site-packages/tbe/common/repository_manager

# 应用 patch 1
patch -p1 < /workspace/ascend-sact/ascend-test/patches/cann-9.0.0/tbe-kb-manager-shutdown-race/0001-fix-base-manager-close-connection-refused.patch

# 应用 patch 2
patch -p1 < /workspace/ascend-sact/ascend-test/patches/cann-9.0.0/tbe-kb-manager-shutdown-race/0002-fix-global-mgr-run-eof-error.patch

# 清除 Python 字节码缓存
find . -name "*.pyc" -delete
find . -name "__pycache__" -type d -exec rm -rf {} + 2>/dev/null || true
```

## 验证方法

重新运行 HunyuanOCR 测试，检查关闭时是否还有异常堆栈：

```bash
# 运行测试
python main.py --model hunyuan-ocr

# 检查日志
tail -50 outputs/ascend-test/*/logs/vllm/cases/hunyuan-ocr.log | grep -E "Exception|Error"
```

预期结果：关闭时无异常堆栈输出。

## 影响评估

- **推理功能**：无影响，推理结果完全正确
- **日志影响**：异常堆栈消除后，关闭过程干净无报错
- **其他模型**：无影响，修复仅在异常路径生效

## 相关文件

- `0001-fix-base-manager-close-connection-refused.patch` - 修复 `BaseManager.close()` 的 ConnectionRefusedError
- `0002-fix-global-mgr-run-eof-error.patch` - 修复 `GlobalMgr.run()` 的 EOFError
- `README.md` - 本文档

## 参考

- 工作归档：`/root/.codex/agents-work/2026-07-06/tbe_cann_kb_manager_shutdown_race_condition.md`
- 知识库：`/inspire/sj-ssd3/project/embodied-multimodality-ascend/zhangxiaolian-W25096/liaolile-npu/2-work/article/inference/01-基础概念.md`（问题 5）

## 更新日志

- **2026-07-06**：初始版本，基于 HunyuanOCR 推理测试的问题分析和修复
