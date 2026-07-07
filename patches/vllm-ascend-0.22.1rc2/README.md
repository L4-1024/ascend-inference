# vllm-ascend 0.22.1rc2 补丁

## fix_deepseek_ocr2_attention_type.patch

**问题**：DeepSeek-OCR-2 在昇腾 NPU 上启动失败，报错 `AttributeError: 'AscendQwen2DecoderLayer' object has no attribute 'attention_type'`

**根因**：`AscendQwen2Model.forward()` 在第 233 行访问 `decoder_layer.attention_type`，但 `AscendQwen2DecoderLayer` 没有定义这个属性。

**修复**：在 `AscendQwen2DecoderLayer.__init__()` 中添加 `self.attention_type = "full_attention"`

**应用方法**：
```bash
cd /opt/mamba/lib/python3.13/site-packages
patch -p1 < patches/vllm-ascend-0.22.1rc2/fix_deepseek_ocr2_attention_type.patch
```

**影响范围**：仅影响 DeepSeek-OCR-2 模型的视觉编码器（Qwen2 decoder as encoder）

**建议**：向 vllm_ascend 团队提交 PR 修复此问题

## fix-numba-eplb-import/ （numba/NumPy 不兼容导致 vllm 引擎全局启动失败）

**问题**：`run -e vllm <任意模型>`（非 fast_validation）全部启动失败，报错
`ImportError: Numba needs NumPy 2.4 or less. Got NumPy 2.5.` →
`WorkerProc initialization failed` / `Engine core initialization failed`。
导致 `run -m` 报告中 vllm 引擎 27 个模型 0% 通过。

**根因**：当前环境 numpy 2.5.1 + numba 0.65.1 不兼容（numba<0.66 不支持 numpy≥2.5）。
而 vllm_ascend 0.22.1rc2 在 worker 初始化链路上有 **三处顶层 `from numba import ...`**，
任意一处都会让 EngineCore 启动崩溃：
1. `vllm_ascend/eplb/core/policy/policy_flashlb.py:10`（EPLB 专家负载均衡策略，仅 MoE+EPLB 启用时调用）
2. `vllm_ascend/spec_decode/ngram_proposer.py:2` → `vllm/v1/spec_decode/ngram_proposer.py:7`（ngram 投推测，仅 method=="ngram" 时调用）
3. `vllm_ascend/spec_decode/__init__.py:28`（同上 ngram 的再导出）

这三处功能均属可选特性（非 MoE 模型 / 非 ngram 投推测时不会执行），不应在 import 阶段硬性依赖 numba。

**修复**（三个补丁，归档于 `fix-numba-eplb-import/`）：
- `0001-eplb-policy-flashlb-optional-numba-import.patch`：`policy_flashlb.py` 的 `from numba import njit` 改为 try/except，回退为无 JIT 的纯 Python 装饰器（`@njit` 与 `@njit(fastmath=True, cache=True)` 两种用法均兼容）。
- `0002-spec-decode-init-optional-ngram-import.patch`：`spec_decode/__init__.py` 的 ngram_proposer 导入改为 try/except，`AscendNgramProposer` 回退为 None，并在 `get_spec_decode_method(method="ngram")` 时给出清晰报错。
- `0003-spec-decode-ngram-proposer-optional-vllm-import.patch`：`vllm_ascend/spec_decode/ngram_proposer.py` 的 `from vllm.v1.spec_decode.ngram_proposer import NgramProposer` 改为 try/except，回退为占位基类。

**应用方法**：
```bash
cd /opt/mamba/lib/python3.13/site-packages
for p in 0001-eplb-policy-flashlb-optional-numba-import \
         0002-spec-decode-init-optional-ngram-import \
         0003-spec-decode-ngram-proposer-optional-vllm-import; do
  patch -p1 < /workspace/ascend-sact/ascend-test/patches/vllm-ascend-0.22.1rc2/fix-numba-eplb-import/$p.patch
done
```

**影响范围**：仅放宽三处 import；启用 ngram 投推测或 EPLB flashlb 策略时仍需安装兼容版本 numba（≥0.66 支持 numpy 2.5）。非 MoE / 非 ngram 模型无任何行为变化。

**验证**：`run -e vllm qwen3.5-0.8b`（非 -f）由失败(52s)转为通过(143s)，正常返回推理结果。

**建议**：向 vllm_ascend 团队提交 PR（numba 顶层 import 改为按需懒加载），或固定环境 numpy<2.5 / numba≥0.66。

