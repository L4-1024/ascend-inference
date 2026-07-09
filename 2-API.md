# ascend 公共 API 文档

ascend_inference 提供清晰的公共 API 层，分为配置 API、模型 API、模型元数据 API 三类。

---

## 场景工作流

### 工作流 1：查询可用模型

用户想知道当前有哪些模型可用，以及它们需要的资源。

```
┌─────────────┐     ┌──────────────┐     ┌──────────────────┐
│ list_models │────▶│ ModelInfo    │────▶│ get_required_    │
│ (过滤)      │     │ 列表         │     │ cards() 验证     │
└─────────────┘     └──────────────┘     └──────────────────┘
```

```python
import ascend_inference

# 1. 列出所有 vLLM LLM 模型
models = ascend_inference.list_models(engine="vllm", domain="llm")

# 2. 按卡数筛选（例如：只有 8 卡机器）
small_models = ascend_inference.list_models(max_cards=8)

# 3. 查看某个模型的详细信息
info = ascend_inference.get_model_info("configs.vllm.llm.qwen3.5-27b")
print(f"{info.name}: {info.num_cards} 卡, 端口 {info.port}")
```

### 工作流 2：运行模型推理（标准流程）

用户想运行某个模型进行推理。

```
┌─────────┐    ┌──────────────┐    ┌────────────────┐    ┌────────────────┐
│ import  │───▶│ get_config_  │───▶│ get_required_  │───▶│ 启动推理       │
│ ascend  │    │ path()       │    │ cards()        │    │                │
│_inference│   └──────────────┘    └────────────────┘    └────────────────┘
└─────────┘
```

```python
import ascend_inference  # 导入推理能力层

# 1. 获取模型配置路径
config_path = ascend_inference.get_config_path("configs.vllm.llm.qwen3.5-27b")

# 2. 获取模型需要的卡数
num_cards = ascend_inference.get_required_cards("configs.vllm.llm.qwen3.5-27b")
print(f"需要 {num_cards} 张 NPU 卡")

# 3. 启动推理（由 ascend-test 或其他框架调用）
# run -e vllm qwen3.5-27b --server
```

### 工作流 3：全局配置查询

用户想获取模型权重目录、输出目录等全局配置。

```
┌────────────────────┐    ┌──────────────────┐    ┌────────────────┐
│ get_global_        │───▶│ GlobalConfig     │───▶│ 获取 models /  │
│ config()           │    │ 数据类           │    │ outputs 路径   │
└────────────────────┘    └──────────────────┘    └────────────────┘
```

```python
import ascend_inference

# 1. 获取全局配置
config = ascend_inference.get_global_config()
print(f"模型目录: {config.models}")
print(f"输出目录: {config.outputs}")
print(f"评测权重: {config.media_eval_models}")

# 2. 环境变量覆盖（优先级高于配置文件）
# GLOBAL_MODELS=/custom/models  → 覆盖 config.models
# MODEL_DIR=/other/models       → 向后兼容，也覆盖 config.models
```

### 工作流 4：模型元数据管理

用户想查询或更新模型的元数据（发布日期、下载量等）。

```
┌─────────────────────┐     ┌──────────────────┐     ┌────────────────┐
│ get_model_release_  │───▶│ validate_model_   │───▶│ get_model_url()│
│ date()              │     │ exists()          │     │                │
└─────────────────────┘     └──────────────────┘     └────────────────┘
```

```python
import ascend_inference

# 1. 查询模型发布日期
date = ascend_inference.get_model_release_date("Qwen/Qwen3.5-27B")
print(f"发布日期: {date}")

# 2. 验证模型是否存在
exists = ascend_inference.validate_model_exists("Qwen/Qwen3.5-27B")
print(f"模型存在: {exists}")

# 3. 获取模型 URL
url = ascend_inference.get_model_url("Qwen/Qwen3.5-27B")
print(f"模型地址: {url}")

# 4. 读取/写入配置中的 meta 字段
meta = ascend_inference.get_model_meta_from_config("Qwen/Qwen3.5-27B")
ascend_inference.set_model_meta_in_config("Qwen/Qwen3.5-27B", {"created_at": "2025-01-01"})

# 5. 从 ModelScope 拉取并更新元数据
meta = ascend_inference.fetch_and_update_model_meta("Qwen/Qwen3.5-27B")

# 6. 批量更新所有模型元数据
count = ascend_inference.update_all_model_meta()
```

---

## 类型定义

### Engine

```python
class Engine(Enum):
    VLLM = "vllm"
    SGLANG = "sglang"
    TORCH = "torch"
    ONNX = "onnx"
```

推理引擎/技术栈枚举。

### Backend

```python
class Backend(Enum):
    SERVER = "server"
    OFFLINE = "offline"
```

推理执行模式枚举。

### Domain

```python
class Domain(Enum):
    LLM = "llm"
    VISION_LANGUAGE = "vision_language"
    IMAGE_GENERATION = "image_generation"
    VIDEO_GENERATION = "video_generation"
    AUDIO_GENERATION = "audio_generation"
    AUDIO_UNDERSTANDING = "audio_understanding"
    SCORING = "scoring"
    OMNI = "omni"
```

模型能力域枚举。

### GlobalConfig

```python
@dataclass
class GlobalConfig:
    models: str              # 模型权重根目录
    outputs: str             # 输出目录
    media_eval_models: str   # 媒体评测权重目录
    scoring_categories: dict[str, str]  # 评分模型分类映射
```

全局路径配置数据类。通过 `get_global_config()` 获取。

### ModelInfo

```python
@dataclass
class ModelInfo:
    name: str                # 模型名称（从配置引用推导）
    config_ref: str          # 配置引用，如 'configs.vllm.llm.qwen3.5-0.8b'
    engine: str              # 引擎名称，如 'vllm', 'sglang', 'torch'
    domain: str              # 能力域，如 'llm', 'vision_language', 'omni'
    num_cards: int           # 需要的 NPU 卡数
    port: int | None         # 服务端口
    model_id: str            # ModelScope/HuggingFace 模型 ID
    trust_remote_code: bool  # 是否信任远程代码
```

**方法：**
- `to_dict() -> dict[str, Any]` - 序列化为字典
- `model_type -> str` - 向后兼容属性，等同于 domain

---

## 配置 API

### get_config_path

```python
def get_config_path(config_ref: str) -> str
```

将配置引用解析为绝对文件路径。

**支持的格式：**
- 点分路径: `configs.vllm.llm.qwen3.5-0.8b`
- 完整路径: `ascend.configs.vllm.llm.qwen3.5-0.8b`（自动去除前缀）
- 斜杠路径: `configs/vllm/llm/qwen3.5-0.8b`

**参数：**
- `config_ref`: 配置引用字符串

**返回：** 配置 JSON 文件的绝对路径

**异常：** `FileNotFoundError` — 配置文件不存在

### list_configs

```python
def list_configs(engine: str | None = None, model_type: str | None = None) -> list[str]
```

列出可用的引擎配置。

**参数：**
- `engine`: 引擎名称过滤 (如 `'vllm'`, `'sglang'`, `'torch'`)
- `model_type`: 模型类型过滤 (如 `'llm'`, `'vision_language'`)

**返回：** 配置引用列表

### get_required_cards

```python
def get_required_cards(config_ref: str) -> int
```

从配置中推断模型需要的 NPU 卡数。

**推断规则：**
- torch: 直接读取 `num_cards` 字段
- vLLM: `tensor-parallel-size × data-parallel-size`
- SGLang: `tp-size × dp-size`

**参数：**
- `config_ref`: 配置引用字符串

**返回：** 需要的 NPU 卡数

### get_global_config

```python
def get_global_config() -> GlobalConfig
```

获取全局路径配置。

**环境变量优先级（逐键覆盖）：**
- `GLOBAL_MODELS` / `GLOBAL_OUTPUTS` / `GLOBAL_MEDIA_EVAL_MODELS`
- `MODEL_DIR`（向后兼容，仅作用于 models，当 `GLOBAL_MODELS` 未设置时生效）

**返回：** GlobalConfig 实例

---

## 模型 API

### list_models

```python
def list_models(
    engine: str | None = None,
    model_type: str | None = None,
    domain: str | None = None,
    min_cards: int | None = None,
    max_cards: int | None = None,
) -> list[ModelInfo]
```

列出可用模型，支持多维度过滤。

**参数：**
- `engine`: 引擎名称过滤 (如 `'vllm'`, `'sglang'`, `'torch'`)
- `model_type`: 模型类型过滤（向后兼容，等同于 `domain` 参数）
- `domain`: 能力域过滤 (如 `'llm'`, `'vision_language'`, `'omni'`)
- `min_cards`: 最小卡数过滤
- `max_cards`: 最大卡数过滤

**返回：** ModelInfo 列表

**示例：**
```python
import ascend_inference

# 列出所有 vLLM LLM 模型
models = ascend_inference.list_models(engine="vllm", domain="llm")

# 按卡数筛选
small_models = ascend_inference.list_models(max_cards=8)

# 跨引擎列出所有模型
all_models = ascend_inference.list_models()
```

### get_model_info

```python
def get_model_info(config_ref: str) -> ModelInfo
```

获取单个模型的详细信息。

**参数：**
- `config_ref`: 配置引用字符串

**返回：** ModelInfo 实例

**异常：** `FileNotFoundError` — 配置文件不存在

---

## 模型元数据 API

模型元数据来源于 ModelScope，缓存在 `configs/model_meta.json` 和各模型配置文件的 `meta` 字段中。

### get_model_release_date

```python
def get_model_release_date(model_name: str) -> str | None
```

获取模型发布日期。

**参数：**
- `model_name`: 模型名称 (如 `'Qwen/Qwen3.5-27B'`)

**返回：** 发布日期字符串 (YYYY-MM-DD)，未知返回 None

### get_model_meta_from_config

```python
def get_model_meta_from_config(model_id: str) -> dict[str, Any] | None
```

从模型配置文件中读取 meta 字段。

**参数：**
- `model_id`: 模型标识 (如 `'Qwen/Qwen3-32B'`)

**返回：** Meta 字典，未找到返回 None

### set_model_meta_in_config

```python
def set_model_meta_in_config(model_id: str, meta: dict[str, Any]) -> bool
```

将 meta 写入所有匹配 model_id 的模型配置文件。

**参数：**
- `model_id`: 模型标识
- `meta`: 要写入的 Meta 字典

**返回：** 是否成功

### fetch_and_update_model_meta

```python
def fetch_and_update_model_meta(model_id: str, force: bool = False) -> dict[str, Any] | None
```

从 ModelScope 拉取模型元数据并更新配置文件。

**参数：**
- `model_id`: 模型标识
- `force`: 是否强制重新拉取（即使已有缓存）

**返回：** 更新后的 Meta 字典，失败返回 None

### update_all_model_meta

```python
def update_all_model_meta(force: bool = False) -> int
```

批量更新所有模型的元数据。

**参数：**
- `force`: 是否强制重新拉取所有模型

**返回：** 成功更新的模型数量

### validate_model_exists

```python
def validate_model_exists(model_name: str) -> bool
```

验证模型是否存在（ModelScope 上可查）。

**参数：**
- `model_name`: 模型名称

**返回：** 是否存在

### get_model_url

```python
def get_model_url(model_name: str) -> str
```

获取模型的 ModelScope 页面 URL。

**参数：**
- `model_name`: 模型名称

**返回：** URL 字符串

---

## 高级类型（供自定义模型规格）

以下类型供高级用户自定义模型规格：

- `ModelSpec` - 模型规格声明
- `InputSchema` - 输入契约
- `OutputSchema` - 输出契约
- `InputMode` - 输入模式枚举 (`TEXT`, `FILE`, `MIXED`)
- `OutputMode` - 输出模式枚举 (`TEXT`, `FILE`, `JSON`, `FILE_AND_JSON`)

---

## 公共 API 列表

| API | 分类 | 说明 |
|-----|------|------|
| `get_config_path(ref)` | 配置 | 解析配置引用为文件路径 |
| `list_configs(engine, model_type)` | 配置 | 列出可用配置 |
| `get_required_cards(ref)` | 配置 | 推断模型需要的 NPU 卡数 |
| `GlobalConfig` | 配置 | 全局路径配置数据类 |
| `get_global_config()` | 配置 | 获取全局配置 |
| `list_models(engine, model_type, domain, min_cards, max_cards)` | 模型 | 列出可用模型 |
| `get_model_info(ref)` | 模型 | 获取单个模型详情 |
| `ModelInfo` | 模型 | 模型信息数据类 |
| `get_model_release_date(model_name)` | 元数据 | 获取模型发布日期 |
| `get_model_meta_from_config(model_id)` | 元数据 | 读取配置中的 meta |
| `set_model_meta_in_config(model_id, meta)` | 元数据 | 写入配置中的 meta |
| `fetch_and_update_model_meta(model_id, force)` | 元数据 | 从 ModelScope 拉取并更新 |
| `update_all_model_meta(force)` | 元数据 | 批量更新所有模型元数据 |
| `validate_model_exists(model_name)` | 元数据 | 验证模型是否存在 |
| `get_model_url(model_name)` | 元数据 | 获取模型 URL |
