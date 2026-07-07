# ascend-inference

[![License](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

`ascend-inference` 是昇腾 NPU 上的**单模型推理能力层**，提供最优开箱即用的模型推理体验。

**工程定位**：聚焦单个模型的推理能力，提供最优参数配置和环境自适应。被 [ascend-test](https://gitcode.com/Ascend-SACT/ascend-test) 依赖（单向），自身不包含测试、验证等功能。

## 快速开始

### CLI 使用

```bash
# 查询 vLLM 引擎支持的模型列表
run -e vllm --list

# 通过序号运行单个模型
run -e vllm 1

# 通过名称运行单个模型
run -e vllm qwen3.5-27b

# 启动推理服务
run -e vllm qwen3.5-27b --server
```

所有参数从配置文件自动加载，无需手动指定复杂参数。

### Python API

```python
import ascend

# 列出可用模型
models = ascend.list_models(engine="vllm", domain="nlp")

# 获取模型详情
info = ascend.get_model_info("configs.vllm.nlp.qwen3.5-27b")
print(f"需要 {info.num_cards} 张 NPU 卡")
```

详见 [[2]API.md]([2]API.md)。

## 核心特性

- **多引擎支持**：统一封装 vLLM、SGLang 推理引擎配置，以及 NPU 原生推理模式
- **多模态覆盖**：LLM/VLM/Omni、图像生成、视频生成、评测打分（20+ scorer）、语音全栈（ASR/TTS/增强/分离/说话人日志）、音频生成/理解
- **声明式模型规格**：通过 `ModelSpec` 声明式定义模型元数据、I/O 契约、执行配置
- **标准化 I/O 契约**：统一的 `InputSchema` / `OutputSchema`，验证策略自动适配
- **CLI + Python API**：支持命令行调用和编程式集成

## 相关项目

| 项目 | 定位 | 关系 |
|------|------|------|
| [ascend-test](https://gitcode.com/Ascend-SACT/ascend-test) | 综合测试验证框架（推理验证、精度测试、性能测试） | 依赖 ascend-inference |
| [Ascend-Params-Skill](https://gitcode.com/solin28825/Ascend-Params-Skill) | 昇腾 NPU 推理性能调优技能库 | LLM 推理最佳实践参考 |

> **Ascend-Params-Skill** 提供了大模型在昇腾 NPU 上的性能调优方案，包含 200+ 环境变量参数库、vLLM/SGLang 启动参数指南、以及 Qwen3.5-397B、DeepSeek-V3.2、GLM-5.1 等模型的真实调优案例。当需要优化 LLM 推理性能时，请参考该仓库的 `practice/` 和 `infer-env/` 目录。

## 支持的模型

### NLP（自然语言处理）— vLLM

| 模型 | 配置 | 卡数 |
|------|------|------|
| Qwen3.5-397B-A17B-W8A8 | `configs.vllm.nlp.qwen3.5-397b-a17b-w8a8` | 16 |
| Qwen3.5-35B-A3B-W8A8-MTP | `configs.vllm.nlp.qwen3.5-35b-a3b-w8a8-mtp` | 2 |
| Qwen3.5-27B | `configs.vllm.nlp.qwen3.5-27b` | 2 |
| Qwen3.5-0.8B | `configs.vllm.nlp.qwen3.5-0.8b` | 1 |
| Qwen3-235B-A22B | `configs.vllm.nlp.qwen3-235b-a22b` | 16 |
| Qwen3-30B-A3B-Instruct-2507 | `configs.vllm.nlp.qwen3-30b-a3b-instruct-2507` | 2 |
| Qwen3-Coder-Next | `configs.vllm.nlp.qwen3-coder-next` | 8 |
| Qwen3-Embedding-8B/4B/0.6B | `configs.vllm.nlp.qwen3-embedding-*` | 1-2 |
| Qwen2.5-72B/32B-Instruct | `configs.vllm.nlp.qwen2.5-*` | 4-8 |
| DeepSeek-V3.2-W8A8 | `configs.vllm.nlp.deepseek-v3.2-w8a8` | 16 |
| GLM-5.1-W8A8 | `configs.vllm.nlp.glm5.1` | 16 |
| GLM-5-W4A8 | `configs.vllm.nlp.glm5-w4a8-16c` | 16 |
| GLM-4.7 | `configs.vllm.nlp.glm4.7` | 8 |
| Kimi-K2.5 | `configs.vllm.nlp.kimi-k2.5` | 16 |
| MiniMax-M2.5 | `configs.vllm.nlp.minimax-m2.5` | 16 |
| DeepSeek-V4-Flash-W8A8 | `configs.vllm.nlp.deepseek-v4-flash-w8a8` | 16 |
| DeepSeek-V4-Pro-W4A8 | `configs.vllm.nlp.deepseek-v4-pro-w4a8` | 32 |
| GLM-5.1-W4A8 | `configs.vllm.nlp.glm5.1-w4a8` | 16 |
| GLM-5.2-W4A8 | `configs.vllm.nlp.glm5.2-w4a8` | 16 |
| GLM-5.2-W8A8 | `configs.vllm.nlp.glm5.2-w8a8` | 16 |
| Kimi-K2.6-W4A8 | `configs.vllm.nlp.kimi-k2.6-w4a8` | 16 |
| Kimi-K2.6 | `configs.vllm.nlp.kimi-k2.6` | 32 |
| MiniMax-M2.7-W8A8 | `configs.vllm.nlp.minimax-m2.7-w8a8` | 16 |
| Qwen3.6-27B | `configs.vllm.nlp.qwen3.6-27b` | 16 |
| Qwen3.6-27B-W8A8 | `configs.vllm.nlp.qwen3.6-27b-w8a8` | 16 |
| Qwen3.6-35B-A3B-W8A8 | `configs.vllm.nlp.qwen3.6-35b-a3b-w8a8` | 1 |
| GPT-OSS-120B | `configs.vllm.nlp.gpt-oss-120b` | 8 |
| Qwen3.5-397B-A17B-W4A8-MTP | `configs.vllm.nlp.qwen3.5-397b-a17b-w4a8-mtp` | 16 |
| Qwen3-235B-A22B-W8A8 | `configs.vllm.nlp.qwen3-235b-a22b-w8a8` | 16 |
| Qwen3-235B-A22B-Instruct-2507-W8A8-QuaRot | `configs.vllm.nlp.qwen3-235b-a22b-instruct-2507-w8a8-quotat` | 16 |

### NLP — SGLang

| 模型 | 配置 | 卡数 |
|------|------|------|
| Qwen3-32B | `configs.sglang.nlp.qwen3-32b` | 2 |
| Qwen3-32B-Eagle3 | `configs.sglang.nlp.qwen3-32b-eagle3` | 2 |
| Qwen3-32B-Nex-N1 | `configs.sglang.nlp.qwen3-32b-nex-n1` | 1 |
| Qwen3-30B-A3B | `configs.sglang.nlp.qwen3-30b-a3b` | 2 |
| Qwen3-235B-A22B | `configs.sglang.nlp.qwen3-235b-a22b` | 16 |
| Qwen3.5-397B-A17B-W8A8-MTP | `configs.sglang.nlp.qwen3.5-397b-a17b-w8a8-mtp` | 16 |
| GLM-5-W4A8 | `configs.sglang.nlp.glm5-w4a8-16c` | 16 |

### Vision Language（视觉语言模型）

| 模型 | 引擎 | 配置 |
|------|------|------|
| Qwen3-VL-235B-A22B-Instruct | vLLM | `configs.vllm.vlm.qwen3-vl-235b-a22b-instruct` |
| Qwen3-VL-Embedding-8B | vLLM | `configs.vllm.vlm.qwen3-vl-embedding-8b` |
| Qwen3-VL-8B-Instruct | SGLang | `configs.sglang.vlm.qwen3-vl-8b` |
| MiMo-VL-7B-RL-2508 | vLLM | `configs.vllm.vlm.mimo-vl-7b-rl-2508` |
| DeepSeek-OCR-2 | vLLM | `configs.vllm.vlm.deepseek-ocr-2` |
| HunyuanOCR | vLLM | `configs.vllm.vlm.hunyuan-ocr` |
| Kimi-VL-A3B-Instruct | vLLM | `configs.vllm.vlm.kimi-vl-a3b-instruct` |
| Qwen3-VL-235B-A22B-Instruct-W8A8-QuaRot | vLLM | `configs.vllm.vlm.qwen3-vl-235b-a22b-instruct-w8a8-quotat` |

### Omni（全模态模型）

| 模型 | 配置 |
|------|------|
| Qwen3-Omni-30B-A3B-Thinking | `configs.vllm.omni.qwen3-omni-30b-a3b-thinking` |
| Qwen3-Omni-30B-A3B-Instruct | `configs.vllm.omni.qwen3-omni-30b-a3b-instruct` |
| Qwen2.5-Omni-7B | `configs.vllm.omni.qwen2.5-omni-7b` |

### Native 模式模型

| 领域 | 模型 | 入口模块 |
|------|------|----------|
| 图像生成 | GLM-Image, Qwen-Image | `models.image_generation.*` |
| 视频生成 | MOVA-360p/720p, Wan2.1/2.2 系列 | `models.video_generation.*` |
| 视频评测 | 14 种 scorer (aesthetic, dover, motion...) | `models.scoring.video.*` |
| 音频评测 | 5 种 scorer (utmos, dnsmos, audiobox...) | `models.scoring.audio.*` |
| 音视频同步 | lip_sync, av_sync | `models.scoring.av_sync.*` |
| 语音识别 | canary, whisper, sensevoice... | `models.speech.asr.*` |
| 语音合成 | cosyvoice2, moss-tts 系列... | `models.speech.tts.*` |
| 语音增强 | mossformer2 | `models.speech.enhancement.*` |
| 说话人日志 | — | `models.speech.diarization.*` |
| 音频分离 | uvr-mdx-net | `models.speech.audio_separation.*` |
| 音频生成 | mmaudio, stable-audio, moss-sound-effect | `models.audio_generation.*` |
| 音频理解 | moss-audio-4b-instruct | `models.audio_understanding.*` |
| NLP | macbert-large embedding | `models.nlp.*` |

## 目录结构

```
ascend-inference/
├── configs/                       # 引擎服务配置（与代码分离）
│   ├── vllm/                     # vLLM: nlp/ vision_language/ omni/
│   ├── sglang/                   # SGLang: nlp/ vision_language/
│   └── torch/                    # PyTorch: image_generation/ video_generation/ speech/ ...
│
├── ascend/                        # Python 包
│   ├── core/                      # 核心抽象层
│   │   ├── spec.py               # ModelSpec: 统一模型规格定义
│   │   ├── registry.py           # 模型注册表 (name → ModelSpec)
│   │   ├── io.py                 # InputSchema / OutputSchema 标准契约
│   │   └── env.py                # NPU 环境配置管理
│   │
│   ├── backends/                  # 执行后端
│   │   ├── base.py               # Backend ABC + InferenceResult
│   │   ├── server_backend.py     # HTTP 服务生命周期 (vLLM + SGLang)
│   │   └── native_backend.py     # 一次性 Python 执行
│   │
│   ├── models/                    # 模型推理实现
│   │   ├── image_generation/     # 图像生成 (GLM-Image, Qwen-Image)
│   │   ├── video_generation/     # 视频生成 (MOVA, Wan2.1/2.2)
│   │   ├── scoring/              # 评测打分 (video/audio/av_sync/reward)
│   │   ├── speech/               # 语音全栈 (asr/tts/enhancement/...)
│   │   ├── audio_generation/     # 音频生成
│   │   ├── audio_understanding/  # 音频理解
│   │   └── nlp/                  # NLP embedding
│   │
│   └── thirdparty/                # 第三方依赖 (CLAP, umt, pytorchvideo...)
│
├── patches/                       # 模型适配补丁（独立工具，与代码分离）
├── assets/                        # 测试资源 (prompts, images)
├── pyproject.toml                 # 包定义
└── README.md
```

## 快速开始

### 环境要求

- Python >= 3.11
- 昇腾 NPU 驱动 (CANN 8.0+)
- PyTorch + torch_npu

### 安装

```bash
cd ascend-inference
pip install -e .
```

### CLI 使用

```bash
# Native 模式 — 图像生成
python -m ascend --module image_generation.glm_image \
  --model_path /data/models/ZhipuAI/GLM-Image \
  --output /tmp/output.jpg \
  --prompt "A beautiful landscape" --height 1152 --width 768

# Server 模式 — vLLM 推理
python -m ascend --backend server --engine vllm \
  --config configs.vllm.nlp.qwen3.5-0.8b \
  --model_path /data/models/Qwen/Qwen3.5-0.8B
```

### Python API

详见 [[2]API.md]([2]API.md)。

ascend 提供三类公共 API：
- **配置 API** — 配置查询、路径解析、卡数推断
- **模型 API** — 模型列表、详情查询、多维度过滤
- **补丁管理 API** — 补丁检查、应用、错误诊断、AI 补丁生成、自愈运行

## 架构设计

详见 [[3]ARCHITECTURE.md]([3]ARCHITECTURE.md)。

核心设计原则：

1. **执行模式抽象**：Server/Native 两种后端覆盖所有场景
2. **声明式模型规格**：新增模型只需实现推理函数 + 添加声明
3. **标准化 I/O 契约**：验证策略自动适配，无需硬编码
4. **推理与测试解耦**：ascend-inference 不感知测试框架

### 与 ascend-test 的协作

```
ascend-test (验证框架)
  ├── 编排: ServerOrchestrator / BatchOrchestrator
  ├── 验证: ApiValidator / FileValidator / JsonValidator
  ├── 报告: Markdown / JSON
  └── 调用 → ascend-inference (推理能力层)
               ├── Server 模式: 读取 configs/*.json → 启动 vLLM/SGLang 服务
               └── Native 模式: import 推理模块 → 调用 infer()
```

### 与 Ascend-Params-Skill 的关系

[Ascend-Params-Skill](https://gitcode.com/solin28825/Ascend-Params-Skill) 提供 LLM 推理性能调优的最佳实践：

- **参数配置**：200+ 昇腾环境变量、vLLM/SGLang 启动参数的系统化整理
- **调优案例**：Qwen3.5-397B、DeepSeek-V3.2/V4、GLM-5.1 等模型的真实性能数据
- **调优指南**：从"初学者配置"到"专家配置"的性能提升路径

ascend-inference 的 `configs/` 目录中的 JSON 配置可直接配合 Ascend-Params-Skill 中的参数指南使用，实现最优推理性能。

## 扩展指南

### 新增 vLLM 模型

1. 在 `configs/vllm/llm/` 创建 `new-model.json`
2. 在 ascend-test 的 `cases/vllm.json` 添加 case 声明

### 新增 Native 推理模型

1. 在 `ascend/models/<domain>/` 创建推理模块，实现 `infer()` 函数
2. 在 ascend-test 的 `cases/native.json` 添加 case 声明

### 新增评测 Scorer

1. 在 `ascend/models/scoring/<type>/` 创建 scorer，继承 `ScorerBase`
2. 在 ascend-test 的 `cases/native.json` 添加 case 声明

## 许可证

本项目采用 MIT 许可证。详见 [LICENSE](LICENSE) 文件。

## 联系方式

- GitHub Issues: [Submit Issue](https://gitcode.com/Ascend-SACT/ascend-inference/issues)
- Email: lileliao@foxmail.com
