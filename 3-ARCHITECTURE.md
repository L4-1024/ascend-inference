# ascend-inference 架构设计文档

## 工程定位

**ascend-inference** 是昇腾 NPU 上的**单模型推理能力层**，提供最优开箱即用的模型推理体验。

**核心职责**：

- 封装各类模型在昇腾 NPU 上的推理逻辑
- 提供最优参数配置（从配置文件自动加载）
- 环境自适应（补丁自动检测和应用）
- 提供 `run` CLI 命令，支持单模型快速推理和服务启动
- **不包含**：测试验证、精度测试、性能测试、跨模型编排

**依赖方向**：被 ascend-test 依赖，但不依赖 ascend-test。

***

## 概念分层

ascend-inference 定义了三个核心概念，与 ascend-test 保持一致：

| 概念 | 枚举 | 说明 | 示例 |
|------|------|------|------|
| **Engine** | `vllm`, `sglang`, `torch`, `onnx` | 推理技术栈 | vLLM 推理引擎 |
| **Backend** | `server`, `offline` | 推理执行模式 | 服务端 HTTP 模式 |
| **Domain** | `llm`, `vision_language`, `image_generation`, ... | 模型能力域 | 自然语言处理 |

## CLI 设计

### `run` 命令

`run` 命令聚焦单模型推理，提供最优开箱即用体验。

**命令格式**：

```bash
run -e <engine> [options] <model_spec>
```

**核心能力**：

- 查询指定引擎下的模型列表（带序号）
- 通过序号或名称选择单个模型
- 启动推理服务（`--server`）或执行单次推理
- 冒烟测试（`--smoke`）和全量检查（`--check`）
- 所有参数从配置文件自动加载，**不支持用户自定义参数**

**使用示例**：

```bash
# 查询模型列表
run -e vllm --list
run -e vllm -d llm --list  # 按域过滤

# 运行单个模型
run -e vllm 1              # 通过序号
run -e vllm qwen3.5-27b    # 通过名称

# 启动推理服务
run -e vllm qwen3.5-27b --server

# 冒烟测试（跨所有引擎）
run --smoke

# 全量检查（权重/输入文件完整性）
run --check

# 自动下载缺失权重
run --check --download
```

**设计原则**：

- **零配置**：所有参数从配置文件读取，用户无需指定复杂参数
- **快速验证**：支持通过序号快速选择和运行模型
- **服务启动**：支持启动推理服务供外部调用

### 与 ascend-test 的 CLI 对比

| 维度 | ascend-inference (`run`) | ascend-test (`run_test`) |
|------|-------------------------|-------------------------|
| **定位** | 单模型推理 | 综合测试验证 |
| **参数** | 从配置文件自动加载 | 支持测试相关参数 |
| **能力** | 推理、服务启动 | 推理验证、精度测试、性能测试 |
| **输出** | 推理结果 | 测试报告 |
| **用户** | 开发者、运维 | QA、性能工程师 |

***

## 设计原则

### 1. 执行模式是第一抽象

模型推理按执行模式分为两类：

| 模式            | 特征                   | 典型场景              |
| ------------- | -------------------- | ----------------- |
| **Server 模式** | 启动 HTTP 服务，通过 API 调用 | vLLM/SGLang 推理引擎  |
| **Offline 模式** | 一次性 Python 执行，直接产出文件 | 图像/视频生成、评测打分、语音处理 |

### 2. 声明式模型规格

每个模型通过 `ModelSpec` 声明式定义，包含：

- 模型元数据（name, model_id, domain）
- 执行配置（backend, entry, env）
- I/O 契约（input_schema, output_schema）
- 运行参数（default_args, num_cards）

新增模型只需实现推理函数 + 添加声明，无需写 bash 脚本或修改框架代码。

### 3. 标准化 I/O 契约

所有模型遵循统一的输入输出规范：

**输入模式**：

- `TEXT`: 纯文本（LLM chat, TTS text）
- `FILE`: 文件路径（视频/音频/图片）
- `MIXED`: 文本 + 文件（VLM, TI2I）

**输出模式**：

- `TEXT`: 文本响应（LLM）
- `FILE`: 文件产出（图片/视频/音频）
- `JSON`: 结构化评分（scorers）
- `FILE_AND_JSON`: 文件 + JSON 元数据（TTS）

I/O 契约与 Domain 自动匹配（`get_schema_for_domain()`），无需 per-model-type 硬编码。

### 4. 推理实现与框架解耦

ascend-inference 不感知测试框架的存在。它只提供：

- 推理函数（`infer()` 入口）
- 模型配置（vLLM/SGLang JSON）
- 补丁和第三方依赖

测试框架通过 CLI 或 Python API 调用推理能力，ascend-inference 不关心调用方是谁。

***

## 目录结构

```
ascend-inference/
├── configs/                        # 引擎服务配置（与代码分离）
│   ├── global.json                # 全局路径配置 (models/outputs/media_eval_models)
│   ├── model_meta.json            # 模型元数据缓存（ModelScope）
│   ├── vllm/
│   │   ├── llm/                   # LLM 模型配置 JSON (26 个模型)
│   │   ├── vision_language/       # VLM 模型配置 JSON (6 个模型)
│   │   └── omni/                  # Omni 模型配置 JSON (3 个模型)
│   ├── sglang/
│   │   ├── llm/                   # LLM 模型配置 JSON (7 个模型)
│   │   └── vision_language/       # VLM 模型配置 JSON (1 个模型)
│   └── torch/                     # PyTorch 原生推理
│       ├── image_generation/      # 图像生成 (2 个模型)
│       ├── video_generation/      # 视频生成 (5 个模型)
│       ├── audio_generation/      # 音频生成/TTS (15 个模型)
│       ├── audio_understanding/   # 音频理解/ASR (10 个模型)
│       └── scoring/               # 评测打分 (22 个 scorer)
│
├── ascend_inference/              # Python 包
│   ├── api.py                     # 公共 API 层（配置/模型/元数据 API）
│   ├── __main__.py                # CLI 入口（run 命令 + offline 模式）
│   ├── __init__.py                # 包入口（导出公共 API）
│   │
│   ├── core/                      # 核心抽象层
│   │   ├── types.py               # Engine / Backend / Domain 枚举
│   │   ├── spec.py                # ModelSpec: 统一模型规格定义
│   │   ├── io.py                  # InputSchema / OutputSchema 标准契约
│   │   ├── registry.py            # 模型注册表 (name → ModelSpec)
│   │   ├── paths.py               # 配置路径解析 + GlobalConfig
│   │   ├── env.py                 # NPU 环境配置管理
│   │   ├── model_metadata.py      # 模型元数据缓存（ModelScope 抓取 + 本地缓存）
│   │   ├── checker.py             # 权重/输入文件检查
│   │   ├── auto_downloader.py     # 自动模型下载
│   │   └── output_organizer.py    # 输出目录组织
│   │
│   ├── backends/                  # 执行后端
│   │   ├── base.py                # Backend ABC + InferenceResult
│   │   ├── server_backend.py      # HTTP 服务生命周期 (vLLM + SGLang)
│   │   └── offline_backend.py     # 一次性 Python 执行
│   │
│   ├── models/                    # 模型推理实现
│   │   ├── image_generation/      # 图像生成 (GLM-Image, Qwen-Image)
│   │   ├── video_generation/      # 视频生成 (MOVA, Wan2.1/2.2)
│   │   ├── scoring/               # 评测打分
│   │   │   ├── base.py            # ScorerBase 基类
│   │   │   ├── runner.py          # Scoring 统一入口
│   │   │   ├── video/             # 视频评分 (DOVER, Aesthetic, ...)
│   │   │   ├── audio/             # 音频评分 (UTMOS, DNSMOS, ...)
│   │   │   ├── av_sync/           # 音视频同步评分
│   │   │   └── reward/            # 奖励模型评分
│   │   ├── audio_generation/      # 音频生成
│   │   │   ├── runner.py          # 统一入口
│   │   │   ├── tts/               # TTS (CosyVoice, MOSS-TTS, ...)
│   │   │   ├── enhancement/       # 语音增强 (MossFormer2)
│   │   │   └── omni_speech/       # 全功能语音
│   │   └── audio_understanding/   # 音频理解
│   │       ├── runner.py          # 统一入口
│   │       ├── asr/               # ASR (Whisper, SenseVoice, ...)
│   │       └── diarization/       # 说话人日志
│   │
│   └── thirdparty/                # 第三方依赖 (CLAP, umt, pytorchvideo...)
│
├── patches/                       # 软件适配补丁（按软件版本组织）
│   ├── meta.json                  # 补丁元数据（软件版本 → 补丁映射）
│   ├── apply_patch.py             # 补丁应用逻辑
│   ├── download_patch.py          # 补丁下载
│   ├── model_patch_mapping.json   # 模型-补丁映射
│   ├── vllm-0.14.1+empty/         # vLLM 补丁 (minimax-2.5, deepseek-ocr2, qwen3.5-0.8b)
│   ├── vllm-ascend-0.22.1rc2/     # vLLM-Ascend 补丁 (eplb, triton, ocr2)
│   ├── vllm_ascend-0.22.1rc2/     # vLLM_Ascend 补丁 (hunyuan-ocr)
│   ├── vllm_ascend-0.19.1rc2.../  # vLLM_Ascend 旧版补丁 (hunyuan-ocr)
│   ├── sglang-0.5.11/             # SGLang 补丁 (torch-npu profiler)
│   ├── torch-2.11.0/              # PyTorch 补丁 (TMA guard)
│   ├── transformers-5.12.1/       # Transformers 补丁 (grouped-mm)
│   ├── triton-ascend-3.2.1/       # Triton-Ascend 补丁 (CANN extension API)
│   ├── cann-9.0.0/                # CANN 补丁 (TBE KB manager)
│   └── mindiesd-3.0.0/            # MindIESD 补丁 (qwen-image register_fake)
│
├── assets/                        # 测试资源 (prompts, images)
├── tests/                         # 单元测试
├── pyproject.toml                 # 包定义
├── 1-README.md                    # 项目说明
├── 2-API.md                       # 公共 API 文档
├── 3-ARCHITECTURE.md              # 架构设计文档（本文件）
└── 3.1-PATCH_MECHANISM.md         # 补丁机制文档
```

***

## 核心模块

### 配置管理 (`core/paths.py`)

统一管理全局路径配置：

| 配置 | 文件 | API |
| --- | --- | --- |
| 全局路径 (models / outputs / media_eval_models) | `configs/global.json` | `get_global_config() -> GlobalConfig` |
| 模型元数据缓存 (发布日期 / 下载量) | `configs/model_meta.json` + 各配置 `meta` 字段 | `get_model_release_date()` / `validate_model_exists()` / `get_model_url()` |
| 快速验证覆盖 | 各引擎配置 `*.json` 的 `fast_validation` 字段 | 消费方读取 `model_config["fast_validation"]` |

环境变量优先级：`GLOBAL_MODELS > MODEL_DIR`（向后兼容），`media_eval_models` 兜底 `<models>/video-audio-models`。

### 模型规格 (`core/spec.py`)

```python
@dataclass
class ModelSpec:
    name: str                    # 唯一标识
    model_id: str                # ModelScope/HuggingFace ID
    domain: str                  # 能力域
    backend: Literal["server", "offline"]
    entry: str                   # 推理入口模块路径
    input_schema: InputSchema    # 输入契约
    output_schema: OutputSchema  # 输出契约
    env: dict[str, str]          # 环境变量
    default_args: dict[str, Any] # 默认推理参数
    num_cards: int = 1           # 所需 NPU 卡数
    engine: str | None = None    # 引擎名称 (server 模式)
```

### I/O 契约 (`core/io.py`)

```python
class InputMode(Enum):
    TEXT = "text"      # 纯文本 (LLM chat, TTS text)
    FILE = "file"      # 文件路径 (视频/音频/图片)
    MIXED = "mixed"    # 文本 + 文件 (VLM, TI2I)

class OutputMode(Enum):
    TEXT = "text"              # 文本响应 (LLM)
    FILE = "file"              # 文件产出 (图片/视频/音频)
    JSON = "json"              # 结构化评分 (scorers)
    FILE_AND_JSON = "both"     # 文件 + JSON 元数据 (TTS)
```

`get_schema_for_domain(domain)` 根据域自动匹配 I/O Schema。

### 执行后端 (`backends/`)

| 后端 | 文件 | 职责 |
|------|------|------|
| `ServerBackend` | `server_backend.py` | HTTP 服务生命周期：启动 → 等待就绪 → 调用 API → 停止 |
| `OfflineBackend` | `offline_backend.py` | 一次性 Python 执行：import 模块 → 调用 infer() |

vLLM 和 SGLang 的差异通过配置注入，共享 90% 代码。

***

## 与 ascend-test 的关系

### 依赖方向

```
ascend-test (验证框架)
  ├── 编排: ServerOrchestrator / BatchOrchestrator
  ├── 验证: ApiValidator / FileValidator / JsonValidator
  ├── 报告: Markdown / JSON
  └── 调用 → ascend-inference (推理能力层)
               ├── Server 模式: 读取 configs/*.json → 启动 vLLM/SGLang 服务
               └── Offline 模式: import 推理模块 → 调用 infer()
```

| 能力 | ascend-inference | ascend-test |
| --- | --- | --- |
| 推理执行    | ✅                | ❌           |
| 参数配置    | ✅                | ❌           |
| 补丁管理    | ✅                | ❌           |
| 测试验证    | ❌                | ✅           |
| 精度测试    | ❌                | ✅           |
| 性能测试    | ❌                | ✅           |
| 测试报告    | ❌                | ✅           |
| 断点续跑    | ❌                | ✅           |
| case 注册 | ❌                | ✅           |

### 调用方式

ascend-test 通过以下方式调用 ascend-inference：

1. **Offline 模式**：`subprocess` 调用 `python -m ascend_inference --module ...`
2. **Server 模式**：读取 `configs.*` 中的 JSON 配置，启动服务

### 依赖声明

```toml
# ascend-test/pyproject.toml
[project]
dependencies = [
    "ascend-inference @ file:///path/to/ascend-inference",
]
```

***

## 补丁机制

ascend-inference 通过补丁系统实现环境自适应。启动时自动检测软件版本，匹配并应用所有补丁。

**核心原则：**
1. 补丁与软件版本绑定，而非模型
2. 启动时自动应用，幂等性保证
3. 模型运行时不需要关心补丁

补丁按 `{software}-{version}/{patch-id}/` 组织，通过 `patches/meta.json` 声明映射关系。

详见 [3.1-PATCH_MECHANISM.md](3.1-PATCH_MECHANISM.md)。

***

## 设计决策记录

### 为什么不用 bash 脚本？

当前 60+ bash 脚本做且仅做三件事：

1. 解析参数到全局变量
2. export 环境变量
3. 调用 Python 脚本

这个 bash 层没有增加任何价值。环境变量设置、路径解析、参数传递都可以在 Python 中完成。

**决策**：全部转为 Python 模块，通过 ModelSpec 声明环境变量和参数。

### 为什么统一 Server 和 Offline 后端？

VllmRunner 和 SGLangRunner 90% 代码重复：启动服务 → 等待就绪 → 调用 API → 验证响应 → 停止服务。

**决策**：提取 ServerBackend 统一处理 HTTP 服务生命周期，vLLM/SGLang 差异通过配置注入。

### 为什么需要 I/O 契约？

每种模型的输入输出形态完全不同，导致验证逻辑必须为每种类型硬编码。

**决策**：定义 InputSchema 和 OutputSchema，验证策略根据 OutputSchema.mode 自动选择，无需 per-model-type 硬编码。

***

## 扩展指南

### 新增 vLLM 模型

1. 在 `configs/vllm/llm/` 创建 `new-model.json`
2. 在 ascend-test 的 `cases/vllm.json` 添加声明：
   ```json
   {
     "case": "new-model",
     "model_id": "Org/New-Model",
     "backend": "server",
     "engine": "vllm",
     "config": "configs.vllm.llm.new-model",
     "domain": "llm"
   }
   ```

### 新增 Offline 推理模型

1. 在 `ascend_inference/models/<domain>/` 创建推理模块，实现 `infer()` 函数
2. 在 `configs/torch/<domain>/` 创建配置文件
3. 在 ascend-test 的 `cases/torch/<domain>.json` 添加声明

### 新增评测 Scorer

1. 在 `ascend_inference/models/scoring/<type>/` 创建 scorer，继承 `ScorerBase`
2. 在 `configs/torch/scoring/` 创建配置文件
3. 在 ascend-test 的 `cases/torch/<domain>.json` 添加声明

***

## 总结

ascend-inference 通过以下设计实现高内聚、低耦合：

1. **执行模式抽象**：Server/Offline 两种后端覆盖所有场景
2. **声明式模型规格**：新增模型只需实现推理函数 + 添加配置
3. **标准化 I/O 契约**：验证策略自动适配，无需硬编码
4. **推理与测试解耦**：ascend-inference 不感知测试框架
5. **环境自适应**：补丁系统自动匹配软件版本

这套架构使得：

- 新增模型从 5 步减少到 2 步
- 消除 60+ bash 脚本
- 合并 VllmRunner + SGLangRunner 90% 重复代码
- 模型推理能力可独立复用（不依赖测试框架）
