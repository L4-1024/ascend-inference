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

## 概念分层

ascend-inference 定义了三个核心概念，与 ascend-test 保持一致：

| 概念 | 枚举 | 说明 | 示例 |
|------|------|------|------|
| **Engine** | `vllm`, `sglang`, `torch`, `onnx` | 推理技术栈 | vLLM 推理引擎 |
| **Backend** | `server`, `offline` | 推理执行模式 | 服务端 HTTP 模式 |
| **Domain** | `nlp`, `vision_language`, `image_generation`, ... | 模型能力域 | 自然语言处理 |

**向后兼容**：旧名称 `llm` → `nlp`，`vlm` → `vision_language`，`native` → `offline`。

## CLI 设计

### `run` 命令

`run` 命令聚焦单模型推理，提供最优开箱即用体验。

**命令格式**：

```bash
ascend run -e <engine> [options] <model_spec>
```

**核心能力**：

- 查询指定引擎下的模型列表（带序号）
- 通过序号或名称选择单个模型
- 启动推理服务（`--server`）或执行单次推理
- 所有参数从配置文件自动加载，**不支持用户自定义参数**

**使用示例**：

```bash
# 查询模型列表
ascend run -e vllm --list
ascend run -e vllm -t llm --list  # 按类型过滤

# 运行单个模型
ascend run -e vllm 1              # 通过序号
ascend run -e vllm qwen3.5-27b    # 通过名称

# 启动推理服务
ascend run -e vllm qwen3.5-27b --server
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

- 模型元数据（name, model\_id, domain）
- 执行配置（backend, entry, env）
- I/O 契约（input\_schema, output\_schema）
- 运行参数（default\_args, num\_cards）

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
├── configs/                       # 引擎服务配置（与代码分离）
│   ├── vllm/
│   │   ├── nlp/                 # NLP 模型配置 JSON (原 llm/)
│   │   ├── vision_language/     # VLM 模型配置 JSON (原 vlm/)
│   │   └── omni/                # Omni 模型配置 JSON
│   ├── sglang/
│   │   ├── nlp/
│   │   └── vision_language/
│   └── torch/                   # PyTorch 原生推理
│       ├── image_generation/
│       ├── video_generation/
│       ├── audio_generation/
│       ├── audio_understanding/
│       ├── speech/
│       └── scoring/
│
├── ascend/              # Python 包
│   │
│   ├── core/                      # 核心抽象层
│   │   ├── spec.py               # ModelSpec: 统一模型规格定义
│   │   ├── registry.py           # 模型注册表 (name → implementation)
│   │   ├── io.py                 # InferenceInput / InferenceOutput 标准信封
│   │   └── env.py                # NPU 环境配置管理
│   │
│   ├── backends/                  # 执行后端
│   │   ├── base.py               # Backend ABC: execute()
│   │   ├── server_backend.py     # HTTP 服务生命周期 (vLLM + SGLang)
│   │   └── offline_backend.py     # 一次性 Python 执行
│   │
│   ├── models/                    # 模型推理实现
│   │   ├── image_generation/     # 图像生成 (GLM-Image, Qwen-Image)
│   │   ├── video_generation/     # 视频生成 (MOVA, Wan2.1/2.2)
│   │   ├── scoring/              # 评测打分 (14 video + 7 audio + 2 av + reward)
│   │   │   ├── base.py          # ScorerBase ABC
│   │   │   ├── video/           # 视频 scorer (aesthetic, dover, motion...)
│   │   │   ├── audio/           # 音频 scorer (utmos, dnsmos...)
│   │   │   ├── av_sync/         # 音视频同步 (lip_sync, av_sync)
│   │   │   └── reward/          # 奖励模型
│   │   ├── speech/               # 语音全栈
│   │   │   ├── asr/             # 语音识别 (canary, whisper, sensevoice...)
│   │   │   ├── tts/             # 语音合成 (cosyvoice2, moss-tts...)
│   │   │   ├── enhancement/     # 语音增强 (mossformer2)
│   │   │   ├── diarization/     # 说话人日志
│   │   │   ├── separation/      # 音频分离
│   │   │   └── omni_speech/     # 端到端语音
│   │   ├── audio_generation/     # 音频生成 (mmaudio, stable-audio...)
│   │   ├── audio_understanding/  # 音频理解 (moss-audio)
│   │   └── nlp/                  # NLP (macbert embedding)
│   │
│   └── thirdparty/                # 第三方代码 (CLAP, umt, syncnet 等)
│
├── patches/                       # 模型适配补丁（独立工具，与代码分离）
│
├── pyproject.toml                 # pip 包定义
└── README.md
```

***

## 关键接口设计

### ModelSpec 定义

```python
@dataclass
class ModelSpec:
    name: str                                    # 唯一标识: "glm-image-t2i"
    model_id: str                                # ModelScope ID: "ZhipuAI/GLM-Image"
    domain: str                                  # 能力域: "image_generation"
    backend: Literal["server", "offline"]         # 执行模式
    entry: str                                   # 推理入口: "ascend.models.image_generation.glm_image"
    
    input_schema: InputSchema                    # 输入契约
    output_schema: OutputSchema                  # 输出契约
    
    env: dict[str, str]                          # 环境变量
    default_args: dict[str, Any]                 # 默认推理参数
    num_cards: int = 1                           # 所需 NPU 卡数
```

### 推理函数签名

所有 Offline 模式模型必须实现统一的 `infer()` 函数：

```python
def infer(
    model_path: str,
    output: str,
    **kwargs  # 来自 ModelSpec.default_args + 调用方 inputs
) -> InferenceResult:
    """
    执行推理并返回结果。
    
    Args:
        model_path: 模型权重路径
        output: 输出文件路径
        **kwargs: 模型特定参数 (prompt, height, width, weights 等)
    
    Returns:
        InferenceResult: 包含输出模式和数据的结果对象
    """
```

### CLI 入口

```bash
# Offline 模式
python -m ascend --module image_generation.glm_image \
  --model_path /data/models/ZhipuAI/GLM-Image \
  --output /tmp/output.jpg \
  --prompt "hello" --height 1152 --width 768

# Server 模式 (由 ascend-test 调用)
python -m ascend --backend server --engine vllm \
  --config configs.vllm.nlp.qwen3.5-0.8b
```

***

## 与 ascend-test 的协作

### 职责边界

| 职责      | ascend-inference | ascend-test |
| ------- | ---------------- | ----------- |
| 模型推理实现  | ✅                | ❌           |
| 推理接口封装  | ✅                | ❌           |
| 模型配置管理  | ✅                | ❌           |
| 补丁管理    | ✅                | ❌           |
| 第三方依赖   | ✅                | ❌           |
| 测试编排    | ❌                | ✅           |
| 验证逻辑    | ❌                | ✅           |
| 报告生成    | ❌                | ✅           |
| 断点续跑    | ❌                | ✅           |
| case 注册 | ❌                | ✅           |

### 调用方式

ascend-test 通过以下方式调用 ascend-inference：

1. **Offline 模式**：`subprocess` 调用 `python -m ascend --module ...`
2. **Server 模式**：读取 `configs.*` 中的 JSON 配置，启动服务

### 依赖声明

```toml
# ascend-test/pyproject.toml
[project]
dependencies = [
    "ascend-inference @ file:///path/to/ascend-inference",
    # ... 其他依赖
]
```

### 配置归属

`ascend-inference` 统一管理以下模型强相关配置，并通过公共 API 暴露给 `ascend-test` 等消费方：

| 配置 | 文件 | API |
| --- | --- | --- |
| 全局路径 (models / outputs / media_eval_models) | `configs/global.json` | `get_global_config() -> GlobalConfig`（env 优先级 `GLOBAL_MODELS > MODEL_DIR`，`media_eval_models` 兜底 `<models>/video-audio-models`） |
| 模型元数据缓存 (发布日期 / 下载量) | `configs/model_meta.json` | `get_model_release_date()` / `validate_model_exists()` / `get_model_url()`（`core/model_metadata.py`，ModelScope 抓取 + 本地缓存） |
| 快速验证覆盖 | 各引擎配置 `configs/{vllm,sglang,torch}/.../*.json` 的 `fast_validation` 顶层字段 | 消费方读取 `model_config["fast_validation"]` 合并进请求 `body`；未配置时由消费方回退默认（如 `max_tokens=min(.,32)`） |

`__main__.py` 的 `get_model_dir()` 已改走 `get_global_config().models`，统一模型目录来源。

***

## 迁移路径

### Phase 1: 骨架搭建 (已完成设计)

- 建立 Python 包结构
- 实现 core/ 抽象层
- 实现 backends/
- 迁入 configs/ 和 patches/

### Phase 2: 模型迁入

- image\_generation/ (GLM-Image, Qwen-Image)
- video\_generation/ (MOVA, Wan)
- scoring/ (4500 行 scorer 代码)
- speech/ (ASR, TTS, enhancement, diarization, separation, omni\_speech)
- audio\_generation/, audio\_understanding/, nlp/
- thirdparty/

### Phase 3: ascend-test 适配

- ascend-test 侧实现 orchestrator 调用 ascend-inference
- 删除 ascend-test 中的 bash 脚本和推理代码

***

## 设计决策记录

### 为什么不用 bash 脚本？

当前 60+ bash 脚本做且仅做三件事：

1. 解析参数到全局变量
2. export 环境变量
3. 调用 Python 脚本

这个 bash 层没有增加任何价值。环境变量设置、路径解析、参数传递都可以在 Python 中完成。每个 bash 脚本约 20-30 行，其中 80% 是复制粘贴。

**决策**：全部转为 Python 模块，通过 ModelSpec 声明环境变量和参数。

### 为什么统一 Server 和 Offline 后端？

VllmRunner 和 SGLangRunner 90% 代码重复：启动服务 → 等待就绪 → 调用 API → 验证响应 → 停止服务。逻辑完全一致，仅启动命令和配置格式不同。

**决策**：提取 ServerBackend 统一处理 HTTP 服务生命周期，vLLM/SGLang 差异通过配置注入。

### 为什么需要 I/O 契约？

当前每种模型的输入输出形态完全不同，导致验证逻辑必须为每种类型硬编码。没有统一的 I/O 规范，新增模型时需要修改验证代码。

**决策**：定义 InputSchema 和 OutputSchema，验证策略根据 OutputSchema.mode 自动选择，无需 per-model-type 硬编码。

***

## 扩展指南

### 新增图像生成模型

1. 在 `ascend/models/image_generation/` 创建 `new_model.py`
2. 实现 `infer()` 函数
3. 在 `ascend-test/cases/torch/<domain>.json` 添加声明：
   ```json
   {
     "case": "new-model-t2i",
     "model_id": "Org/New-Model",
     "backend": "offline",
     "entry": "ascend.models.image_generation.new_model",
     "domain": "image_generation",
     "inputs": { "prompt": "test", "height": 1024, "width": 1024 },
     "output": { "mode": "file", "extensions": [".png"] }
   }
   ```

### 新增视频评测 scorer

1. 在 `ascend/models/scoring/video/` 创建 `new_scorer.py`
2. 继承 `ScorerBase`，实现 `score()` 方法
3. 在 `ascend-test/cases/torch/<domain>.json` 添加声明

### 新增 vLLM 模型

1. 在 `configs/vllm/llm/` 创建 `new-model.json`
2. 在 `ascend-test/cases/vllm.json` 添加声明：
   ```json
   {
     "case": "new-model",
     "model_id": "Org/New-Model",
     "backend": "server",
     "engine": "vllm",
     "config": "configs.vllm.nlp.new-model",
     "domain": "llm"
   }
   ```

***

## 总结

ascend-inference 通过以下设计实现高内聚、低耦合：

1. **执行模式抽象**：Server/Offline 两种后端覆盖所有场景
2. **声明式模型规格**：新增模型只需实现推理函数 + 添加声明
3. **标准化 I/O 契约**：验证策略自动适配，无需硬编码
4. **推理与测试解耦**：ascend-inference 不感知测试框架

这套架构使得：

- 新增模型从 5 步减少到 2 步
- 消除 60+ bash 脚本
- 合并 VllmRunner + SGLangRunner 90% 重复代码
- 模型推理能力可独立复用（不依赖测试框架）

