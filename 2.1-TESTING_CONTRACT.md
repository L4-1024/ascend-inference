# Testing Contract — ascend-test × ascend-inference

本文档声明 ascend-test 依赖的 ascend-inference 稳定公共 API 清单、labels 词汇表和卡数变体命名规范。
ascend-inference 侧对这些符号的改动（签名变更、删除、语义变更）须同步通知 ascend-test 并协调发版。

---

## 1. 稳定公共 API 清单

### 1.1 顶层导入（`from ascend_inference import ...`）

| 符号 | 类型 | 说明 |
|---|---|---|
| `ModelInfo` | dataclass | 模型信息，含 `name` / `config_ref` / `engine` / `domain` / `num_cards` / `model_id` / `labels` |
| `list_models` | function | 列出可用模型，支持 `engine` / `domain` / `min_cards` / `max_cards` 过滤 |
| `get_model_info` | function | 获取单个模型详情，入参 `config_ref` |
| `get_model_labels` | function | 获取模型 labels，入参 `config_ref` |
| `get_output_schema` | function | 获取模型 OutputSchema（支持 per-config 覆盖），入参 `config_ref` |
| `get_required_cards` | function | 推断模型所需 NPU 卡数，入参 `config_ref` |
| `get_config_path` | function | 将 config_ref 解析为绝对文件路径 |
| `get_model_release_date` | function | 获取模型发布时间，接受 model_id 或 config_ref |
| `validate_model_exists` | function | 验证模型是否存在，接受 model_id 或 config_ref |
| `get_model_url` | function | 获取模型 URL，接受 model_id 或 config_ref |
| `OutputSchema` | dataclass | I/O 契约输出侧声明 |
| `InputSchema` | dataclass | I/O 契约输入侧声明 |
| `OutputMode` | enum | 输出模式：`TEXT` / `FILE` / `JSON` / `FILE_AND_JSON` |
| `InputMode` | enum | 输入模式：`TEXT` / `FILE` / `MIXED` |
| `ModelSpec` | dataclass | 模型完整规格声明 |
| `get_schema_for_domain` | function | 按域返回默认 `(InputSchema, OutputSchema)` |
| `ServerBackend` | class | HTTP 服务后端（vLLM / SGLang） |
| `build_process_env` | function | 构建子进程环境变量 |
| `OutputOrganizer` | class | 推理输出目录组织器 |
| `RESERVED_LABELS` | tuple | 保留 labels 词汇表 |
| `Engine` | enum | 推理引擎：`vllm` / `sglang` / `torch` / `onnx` |
| `Domain` | enum | 能力域 |

### 1.2 testing 子模块（`from ascend_inference.testing import ...`）

`ascend_inference.testing` 是 ascend-test 的推荐导入入口，导出上述全部符号。

---

## 2. Labels 词汇表

Labels 是测试/生命周期标签，存放在 config `meta.labels` 字段中。
与 `meta.tags`（ModelScope 业务标签）区分。

### 2.1 保留词汇

| Label | 含义 | ascend-test 行为 |
|---|---|---|
| `broken` | ascend-inference 侧确认跑不通 | 跳过或标记 xfail |
| `sunset` | 模型已下线，不再维护 | 跳过 |
| `deprecated` | 模型已弃用，将被移除 | 跳过，计划清理 |

### 2.2 自定义标签

除保留词汇外，允许使用自定义标签（如 `flaky`、`slow`、`requires-network`）。
自定义标签的语义由 ascend-test 侧自行定义。

### 2.3 使用示例

```json
{
  "meta": {
    "model_id": "some/model",
    "labels": ["broken"]
  }
}
```

```python
from ascend_inference import get_model_labels, list_models

# 单模型
labels = get_model_labels("configs.torch.scoring.video-motion")

# 批量过滤
broken = [m for m in list_models() if "broken" in m.labels]
```

---

## 3. 卡数变体命名规范

当同一模型需要不同卡数配置时，拆分为独立 config 文件，文件名带卡数后缀。

### 3.1 命名格式

```
{model_name}-{N}c.json
```

- `{model_name}`: 模型名称（如 `wan2.2-ti2v-5b`）
- `{N}`: 卡数（如 `1`、`8`）

### 3.2 当前变体

| 模型 | 1 卡 | 8 卡 |
|---|---|---|
| wan2.2-ti2v-5b | `configs.torch.video_generation.wan2.2-ti2v-5b-1c` | `configs.torch.video_generation.wan2.2-ti2v-5b-8c` |

### 3.3 约束

- `list_models()` 返回的 `name` 在同 engine 内全局唯一。
- 每个变体 config 的 `num_cards` 必须与后缀一致。
- 变体间可共享 `model_id`、`entry` 等字段，但 `num_cards` 和 `env` 可不同。

---

## 4. Per-config OutputSchema 覆盖

默认 OutputSchema 由 `get_schema_for_domain(domain)` 按域返回。
若个别模型与域默认不符，可在 config `meta.output_schema` 中覆盖。

### 4.1 覆盖字段

```json
{
  "meta": {
    "output_schema": {
      "mode": "both",
      "expected_extensions": [".wav", ".json"],
      "required_json_keys": ["success", "audio_path"]
    }
  }
}
```

- `mode`: `text` / `file` / `json` / `both`
- `expected_extensions`: 预期文件扩展名列表
- `required_json_keys`: JSON 输出中必须存在的键

### 4.2 使用

```python
from ascend_inference import get_output_schema

schema = get_output_schema("configs.torch.audio_generation.some-tts")
# 先查 meta.output_schema 覆盖，无则回退域默认
```

---

## 5. config_ref 入参支持

以下 API 同时接受 `model_id` 和 `config_ref`：

- `get_model_release_date(model_id_or_config_ref)`
- `validate_model_exists(model_id_or_config_ref)`
- `get_model_url(model_id_or_config_ref)`

若入参含 `.` 且能解析为配置文件，会先提取 `model_id` 再执行原逻辑。

```python
# 两种写法等价
get_model_release_date("Qwen/Qwen3.5-0.8B")
get_model_release_date("configs.vllm.llm.qwen3.5-0.8b")
```

---

## 6. 变更政策

- 上述 API 的签名变更、删除、语义变更须提前通知 ascend-test。
- 新增字段必须带默认值，确保旧 config 兼容。
- 新增 labels 词汇须更新本文档 2.1 节。
- 新增卡数变体须遵循 3.1 命名格式。
