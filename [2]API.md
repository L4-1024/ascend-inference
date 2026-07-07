# ascend 公共 API 文档

ascend 提供清晰的公共 API 层，分为配置 API、模型 API 和环境管理 API 三类。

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
import ascend

# 1. 列出所有 vLLM LLM 模型
models = ascend.list_models(engine="vllm", domain="nlp")

# 2. 按卡数筛选（例如：只有 8 卡机器）
small_models = ascend.list_models(max_cards=8)

# 3. 查看某个模型的详细信息
info = ascend.get_model_info("configs.vllm.nlp.qwen3.5-27b")
print(f"{info.name}: {info.num_cards} 卡, 端口 {info.port}")
```

### 工作流 2：运行模型推理（标准流程）

用户想运行某个模型进行推理。

```
┌─────────┐    ┌──────────────┐    ┌────────────────┐    ┌──────────────┐
│ import  │───▶│ 自动初始化   │───▶│ get_config_    │───▶│ 启动推理     │
│ ascend  │    │ (应用补丁)   │    │ path()         │    │              │
└─────────┘    └──────────────┘    └────────────────┘    └──────────────┘
```

```python
import ascend  # 自动检测环境并应用补丁

# 1. 获取模型配置路径
config_path = ascend.get_config_path("configs.vllm.nlp.qwen3.5-27b")

# 2. 获取模型需要的卡数
num_cards = ascend.get_required_cards("configs.vllm.nlp.qwen3.5-27b")
print(f"需要 {num_cards} 张 NPU 卡")

# 3. 启动推理（由 ascend-test 或其他框架调用）
# python -m ascend --backend server --engine vllm --config configs.vllm.nlp.qwen3.5-27b
```

### 工作流 3：环境诊断

用户想知道当前环境的软件版本和补丁状态。

```
┌────────────────────┐    ┌──────────────────┐    ┌────────────────┐
│ get_environment_   │───▶│ get_patch_       │───▶│ 展示环境状态   │
│ info()             │    │ status()         │    │                │
└────────────────────┘    └──────────────────┘    └────────────────┘
```

```python
import ascend

# 1. 查看环境软件版本
env = ascend.get_environment_info()
print("环境信息:")
for software, version in env.items():
    print(f"  {software}: {version}")

# 2. 查看补丁应用状态
status = ascend.get_patch_status()
print(f"\n已应用 {len(status.applied_patches)} 个补丁")
print(f"最后初始化: {status.last_initialized}")

# 3. 如果需要重新初始化（例如：手动更新了软件）
result = ascend.initialize_environment(force=True)
print(f"\n重新初始化完成:")
print(f"  应用: {result.patches_applied}")
print(f"  跳过: {result.patches_skipped}")
print(f"  失败: {result.patches_failed}")
```

### 工作流 4：自愈运行（Phase 4）

模型运行失败时，自动诊断并修复。

```
┌─────────────────────┐
│ run_with_self_      │
│ healing()           │
└──────────┬──────────┘
           │
           ▼
┌─────────────────────┐     失败      ┌──────────────────┐
│ 运行模型            │──────────────▶│ diagnose_error() │
│                     │               └────────┬─────────┘
└─────────────────────┘                        │
           ▲                                   ▼
           │                        ┌──────────────────┐
           │     重试               │ generate_patch() │
           └────────────────────────└────────┬─────────┘
                                             │
                                             ▼
                                  ┌──────────────────┐
                                  │ initialize_      │
                                  │ environment()    │
                                  └──────────────────┘
```

```python
import ascend

# 带自愈能力的运行
try:
    result = ascend.run_with_self_healing(
        "qwen3.5-27b",
        prompt="Hello, world!",
        max_tokens=100
    )
    print(f"输出: {result.output}")
except Exception as e:
    print(f"无法自动修复: {e}")
```

### 工作流 5：开发者新增模型配置

开发者想为 ascend-inference 添加新模型。

```
┌──────────────────┐    ┌──────────────────┐    ┌──────────────────┐
│ 创建 JSON 配置   │───▶│ 放入 configs/    │───▶│ list_models()    │
│ (参考模板)       │    │ vllm/llm/        │    │ 验证可见         │
└──────────────────┘    └──────────────────┘    └──────────────────┘
```

```python
# 1. 创建配置文件 configs/vllm/llm/new-model.json
# （参考现有配置格式）

# 2. 验证配置是否被识别
models = ascend.list_models(engine="vllm", domain="nlp")
new_model = [m for m in models if "new-model" in m.name]
assert len(new_model) == 1, "新模型未被识别"

# 3. 验证配置路径解析
config_path = ascend.get_config_path("configs.vllm.nlp.new-model")
print(f"配置路径: {config_path}")

# 4. 验证卡数推断
cards = ascend.get_required_cards("configs.vllm.nlp.new-model")
print(f"需要 {cards} 张卡")
```

### 工作流 6：多环境部署

同一套配置在不同软件版本的环境中部署。

```
环境 A (vllm 0.14.1)          环境 B (vllm 0.15.0)
┌──────────────────┐          ┌──────────────────┐
│ import ascend    │          │ import ascend    │
│ ↓                │          │ ↓                │
│ 检测 vllm 版本   │          │ 检测 vllm 版本   │
│ 0.14.1           │          │ 0.15.0           │
│ ↓                │          │ ↓                │
│ 应用 v0.14.1     │          │ 应用 v0.15.0     │
│ 的补丁           │          │ 的补丁           │
│ ↓                │          │ ↓                │
│ 运行模型         │          │ 运行模型         │
└──────────────────┘          └──────────────────┘
```

```python
# 同一套代码，不同环境自动适配
import ascend  # 自动检测并应用匹配的补丁

# 查看当前环境
env = ascend.get_environment_info()
print(f"vLLM 版本: {env.get('vllm')}")

# 运行模型（补丁已自动应用）
config_path = ascend.get_config_path("configs.vllm.nlp.qwen3.5-27b")
# ... 启动推理
```

---

## 配置 API

### list_configs

```python
def list_configs(engine: str | None = None, model_type: str | None = None) -> list[str]
```

列出可用的引擎配置。

**参数：**
- `engine`: 引擎名称过滤 (如 'vllm', 'sglang')
- `model_type`: 模型类型过滤 (如 'llm', 'vlm', 'omni')

**返回：** 配置引用列表

**示例：**
```python
import ascend

# 列出所有可用配置
all_configs = ascend.list_configs()

# 按引擎和模型类型过滤
vllm_llm_configs = ascend.list_configs(engine="vllm", model_type="llm")
```

### get_config_path

```python
def get_config_path(config_ref: str) -> str
```

将配置引用解析为绝对文件路径。

**参数：**
- `config_ref`: 配置引用字符串，支持多种格式：
  - 点分路径: `"configs.vllm.nlp.qwen3.5-0.8b"`
  - 完整路径: `"ascend.configs.vllm.nlp.qwen3.5-0.8b"` (向后兼容)
  - 斜杠路径: `"configs/vllm/llm/qwen3.5-0.8b"`
  - 简化路径: `"vllm.llm.qwen3.5-0.8b"`

**返回：** 配置 JSON 文件的绝对路径

**异常：** `FileNotFoundError` - 配置文件不存在

**示例：**
```python
config_path = ascend.get_config_path("configs.vllm.nlp.qwen3.5-0.8b")
```

### get_required_cards

```python
def get_required_cards(config_ref: str) -> int
```

从配置中推断模型需要的 NPU 卡数。

**推断规则：**
- vLLM: `tensor-parallel-size × data-parallel-size`
- SGLang: `tp-size × dp-size`

**参数：**
- `config_ref`: 配置引用

**返回：** 需要的 NPU 卡数

**示例：**
```python
cards = ascend.get_required_cards("configs.vllm.nlp.deepseek-v3.2-w8a8")  # 返回 16
```

---

## 模型 API

### list_models

```python
def list_models(
    engine: str | None = None,
    model_type: str | None = None,
    min_cards: int | None = None,
    max_cards: int | None = None,
) -> list[ModelInfo]
```

列出可用模型，支持多维度过滤。

**参数：**
- `engine`: 引擎名称过滤 (如 'vllm', 'sglang')
- `model_type`: 模型类型过滤 (如 'llm', 'vlm', 'omni')
- `min_cards`: 最小卡数过滤
- `max_cards`: 最大卡数过滤

**返回：** ModelInfo 列表

**示例：**
```python
# 列出所有可用模型
models = ascend.list_models()

# 按多维度过滤
large_vllm_models = ascend.list_models(
    engine="vllm",
    model_type="llm",
    min_cards=16
)
```

### get_model_info

```python
def get_model_info(config_ref: str) -> ModelInfo
```

获取单个模型的详细信息。

**参数：**
- `config_ref`: 配置引用

**返回：** ModelInfo 实例

**异常：** `FileNotFoundError` - 配置文件不存在

**示例：**
```python
info = ascend.get_model_info("configs.vllm.nlp.glm5.1-w8a8")
print(f"模型: {info.name}")
print(f"引擎: {info.engine}")
print(f"类型: {info.model_type}")
print(f"卡数: {info.num_cards}")
print(f"端口: {info.port}")
```

### ModelInfo

模型信息数据类。

**属性：**
- `name: str` - 模型名称（从配置引用推导）
- `config_ref: str` - 配置引用
- `engine: str` - 引擎名称 (如 'vllm', 'sglang')
- `domain: str` - 能力域 (如 'nlp', 'vision_language', 'omni')
- `model_type: str` - 向后兼容属性，等同于 domain
- `num_cards: int` - 需要的 NPU 卡数
- `port: int | None` - 服务端口
- `trust_remote_code: bool` - 是否信任远程代码

**方法：**
- `to_dict() -> dict[str, Any]` - 序列化为字典

---

## 环境管理 API

补丁与软件版本绑定，在 ascend-inference 启动时自动应用。详见 [[3.1]PATCH_MECHANISM.md]([3.1]PATCH_MECHANISM.md)。

### initialize_environment

```python
def initialize_environment(force: bool = False) -> InitResult
```

初始化环境：检测软件版本并应用所有匹配的补丁。

**参数：**
- `force`: 是否强制重新初始化（即使已经初始化过）

**返回：** InitResult 实例，包含：
- `detected_versions: dict[str, str]` - 检测到的软件版本
- `patches_applied: int` - 应用的补丁数量
- `patches_skipped: int` - 跳过的补丁数量（已应用）
- `patches_failed: int` - 失败的补丁数量

**示例：**
```python
# 首次运行时自动初始化（模块导入时）
import ascend  # 自动调用 initialize_environment()

# 手动强制重新初始化（例如：软件版本更新后）
result = ascend.initialize_environment(force=True)
print(f"Applied {result.patches_applied} patches")
```

### get_environment_info

```python
def get_environment_info() -> dict[str, str]
```

获取当前环境的软件版本信息。

**返回：** 软件名称到版本号的映射

**示例：**
```python
env_info = ascend.get_environment_info()
print(f"vLLM version: {env_info.get('vllm')}")
print(f"SGLang version: {env_info.get('sglang')}")
print(f"PyTorch version: {env_info.get('torch')}")
```

### get_patch_status

```python
def get_patch_status() -> PatchStatus
```

获取补丁应用状态。

**返回：** PatchStatus 实例，包含：
- `environment: dict[str, str]` - 环境软件版本
- `applied_patches: dict[str, dict[str, PatchInfo]]` - 已应用的补丁
- `last_initialized: str` - 最后初始化时间

**示例：**
```python
status = ascend.get_patch_status()
print(f"Environment: {status.environment}")
print(f"Applied patches: {len(status.applied_patches)}")
print(f"Last initialized: {status.last_initialized}")
```

### diagnose_error (Phase 2)

```python
def diagnose_error(model_id: str, error_log: str) -> Diagnosis
```

诊断模型运行错误。

**参数：**
- `model_id`: 模型标识
- `error_log`: 错误日志

**返回：** Diagnosis 实例

**示例：**
```python
try:
    run_model("qwen3.5-27b")
except ModelRuntimeError as e:
    diagnosis = ascend.diagnose_error("qwen3.5-27b", e.error_log)
    print(f"Error type: {diagnosis.error_type}")
    print(f"Suggested fix: {diagnosis.suggested_fix}")
```

### generate_patch (Phase 3)

```python
def generate_patch(diagnosis: Diagnosis) -> Optional[Patch]
```

基于诊断结果生成补丁。

**参数：**
- `diagnosis`: 错误诊断结果

**返回：** Patch 实例，如果无法生成则返回 None

**示例：**
```python
diagnosis = ascend.diagnose_error("qwen3.5-27b", error_log)
patch = ascend.generate_patch(diagnosis)
if patch:
    print(f"Generated patch: {patch.content[:100]}...")
```

### run_with_self_healing (Phase 4)

```python
def run_with_self_healing(model_id: str, **kwargs) -> InferenceResult
```

带自愈能力的模型运行。

**参数：**
- `model_id`: 模型标识
- `**kwargs`: 模型运行参数

**返回：** InferenceResult 实例

**示例：**
```python
result = ascend.run_with_self_healing(
    "qwen3.5-27b",
    prompt="Hello, world!",
    max_tokens=100
)
print(f"Output: {result.output}")
```

---

## 类型定义（高级用户）

以下类型供高级用户自定义模型规格：

- `ModelSpec` - 模型规格声明
- `InputSchema` - 输入契约
- `OutputSchema` - 输出契约
- `InputMode` - 输入模式枚举
- `OutputMode` - 输出模式枚举
- `InitResult` - 环境初始化结果
- `PatchStatus` - 补丁状态
- `Diagnosis` - 错误诊断结果
- `Patch` - 补丁定义
- `InferenceResult` - 推理结果

---

## 公共 API 列表

| API | 分类 | 阶段 | 说明 |
|-----|------|------|------|
| `get_config_path(ref)` | 配置 | - | 解析配置引用为文件路径 |
| `list_configs(engine, model_type)` | 配置 | - | 列出可用配置 |
| `get_required_cards(ref)` | 配置 | - | 推断模型需要的 NPU 卡数 |
| `list_models(engine, model_type, min_cards, max_cards)` | 模型 | - | 列出可用模型 |
| `get_model_info(ref)` | 模型 | - | 获取单个模型详情 |
| `ModelInfo` | 模型 | - | 模型信息数据类 |
| `initialize_environment(force)` | 环境 | Phase 1 | 初始化环境并应用补丁 |
| `get_environment_info()` | 环境 | Phase 1 | 获取软件版本信息 |
| `get_patch_status()` | 环境 | Phase 1 | 获取补丁应用状态 |
| `diagnose_error(model_id, error_log)` | 环境 | Phase 2 | 诊断错误 |
| `generate_patch(diagnosis)` | 环境 | Phase 3 | 生成补丁 |
| `run_with_self_healing(model_id, **kwargs)` | 环境 | Phase 4 | 自愈运行 |
