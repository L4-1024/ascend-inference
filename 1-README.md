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
import ascend_inference

# 列出可用模型
models = ascend_inference.list_models(engine="vllm", domain="llm")

# 获取模型详情
info = ascend_inference.get_model_info("configs.vllm.llm.qwen3.5-27b")
print(f"需要 {info.num_cards} 张 NPU 卡")
```

详见 [2-API.md](2-API.md)。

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

## 支持的模型

### LLM（大语言模型）— vLLM

| 模型 | 配置 | 卡数 |
|------|------|------|
| Qwen3.5-397B-A17B-W8A8-MTP | `configs.vllm.llm.qwen3.5-397b-a17b-w8a8-mtp` | 16 |
| Qwen3.5-397B-A17B-W4A8-MTP | `configs.vllm.llm.qwen3.5-397b-a17b-w4a8-mtp` | 16 |
| Qwen3.5-35B-A3B-W8A8-MTP | `configs.vllm.llm.qwen3.5-35b-a3b-w8a8-mtp` | 16 |
| Qwen3.5-27B | `configs.vllm.llm.qwen3.5-27b` | 4 |
| Qwen3.5-0.8B | `configs.vllm.llm.qwen3.5-0.8b` | 1 |
| Qwen3.6-35B-A3B-W8A8 | `configs.vllm.llm.qwen3.6-35b-a3b-w8a8` | 1 |
| Qwen3-235B-A22B | `configs.vllm.llm.qwen3-235b-a22b` | 16 |
| Qwen3-30B-A3B-Instruct-2507 | `configs.vllm.llm.qwen3-30b-a3b-instruct-2507` | 2 |
| Qwen3-Coder-Next | `configs.vllm.llm.qwen3-coder-next` | 4 |
| Qwen3-Embedding-8B/4B/0.6B | `configs.vllm.llm.qwen3-embedding-*` | 1-8 |
| Qwen2.5-72B/32B-Instruct | `configs.vllm.llm.qwen2.5-*` | 2-4 |
| DeepSeek-V3.2-W8A8 | `configs.vllm.llm.deepseek-v3.2-w8a8` | 16 |
| DeepSeek-V4-Flash-W8A8-MTP | `configs.vllm.llm.deepseek-v4-flash-w8a8-mtp` | 16 |
| DeepSeek-V4-Pro-W4A8-MTP | `configs.vllm.llm.deepseek-v4-pro-w4a8-mtp` | 32 |
| GLM-5.1-W8A8 | `configs.vllm.llm.glm5.1-w8a8` | 16 |
| GLM-5.1-W4A8 | `configs.vllm.llm.glm5.1-w4a8` | 16 |
| GLM-5.2-W8A8 | `configs.vllm.llm.glm5.2-w8a8` | 16 |
| GLM-5-W4A8 | `configs.vllm.llm.glm5-w4a8` | 16 |
| GLM-4.7 | `configs.vllm.llm.glm4.7` | 16 |
| Kimi-K2.5 | `configs.vllm.llm.kimi-k2.5` | 8 |
| Kimi-K2.6 | `configs.vllm.llm.kimi-k2.6` | 32 |
| Kimi-K2.6-W4A8 | `configs.vllm.llm.kimi-k2.6-w4a8` | 16 |
| MiniMax-M2.5 | `configs.vllm.llm.minimax-m2.5` | 16 |

### LLM — SGLang

| 模型 | 配置 | 卡数 |
|------|------|------|
| Qwen3.5-397B-A17B-W8A8-MTP | `configs.sglang.llm.qwen3.5-397b-a17b-w8a8-mtp` | 8 |
| Qwen3-235B-A22B-Instruct-2507 | `configs.sglang.llm.qwen3-235b-a22b-instruct-2507` | 16 |
| Qwen3-32B | `configs.sglang.llm.qwen3-32b` | 4 |
| Qwen3-32B-Eagle3 | `configs.sglang.llm.qwen3-32b-eagle3` | 4 |
| Qwen3-32B-Nex-N1 | `configs.sglang.llm.qwen3-32b-nex-n1` | 4 |
| Qwen3-30B-A3B | `configs.sglang.llm.qwen3-30b-a3b` | 4 |
| GLM-5-W4A8 | `configs.sglang.llm.glm5-w4a8` | 16 |

### Vision Language（视觉语言模型）

| 模型 | 引擎 | 配置 | 卡数 |
|------|------|------|------|
| Qwen3-VL-235B-A22B-Instruct | vLLM | `configs.vllm.vision_language.qwen3-vl-235b-a22b-instruct` | 16 |
| Qwen3-VL-Embedding-8B | vLLM | `configs.vllm.vision_language.qwen3-vl-embedding-8b` | 1 |
| Qwen3-VL-8B-Instruct | SGLang | `configs.sglang.vision_language.qwen3-vl-8b-instruct` | 4 |
| DeepSeek-OCR-2 | vLLM | `configs.vllm.vision_language.deepseek-ocr-2` | 1 |
| Hunyuan-OCR | vLLM | `configs.vllm.vision_language.hunyuan-ocr` | 1 |
| Kimi-VL-A3B-Instruct | vLLM | `configs.vllm.vision_language.kimi-vl-a3b-instruct` | 1 |
| MiMo-VL-7B-RL-2508 | vLLM | `configs.vllm.vision_language.mimo-vl-7b-rl-2508` | 2 |

### Omni（全模态模型）

| 模型 | 配置 | 卡数 |
|------|------|------|
| Qwen3-Omni-30B-A3B-Instruct | `configs.vllm.omni.qwen3-omni-30b-a3b-instruct` | 4 |
| Qwen3-Omni-30B-A3B-Thinking | `configs.vllm.omni.qwen3-omni-30b-a3b-thinking` | 4 |
| Qwen2.5-Omni-7B | `configs.vllm.omni.qwen2.5-omni-7b` | 2 |

### Image Generation（图像生成）

| 模型 | 配置 | 卡数 |
|------|------|------|
| GLM-Image | `configs.torch.image_generation.glm-image` | 1 |
| Qwen-Image | `configs.torch.image_generation.qwen-image` | 1 |

### Video Generation（视频生成）

| 模型 | 配置 | 卡数 |
|------|------|------|
| MOVA-360p | `configs.torch.video_generation.mova-360p` | 8 |
| MOVA-720p | `configs.torch.video_generation.mova-720p` | 8 |
| Wan2.1-T2V-1.3B | `configs.torch.video_generation.wan2.1-t2v-1.3b` | 1 |
| Wan2.2-T2V-14B | `configs.torch.video_generation.wan2.2-t2v-14b` | 8 |
| Wan2.2-TI2V-5B | `configs.torch.video_generation.wan2.2-ti2v-5b` | 1 |

### Audio Generation（音频生成/TTS/增强）

| 模型 | 配置 | 卡数 |
|------|------|------|
| CosyVoice2-0.5B | `configs.torch.audio_generation.cosyvoice2-0.5b` | 1 |
| Qwen3-TTS-12Hz-1.7B-VoiceDesign | `configs.torch.audio_generation.qwen3-tts-12hz-1.7b-voice-design` | 1 |
| IndexTTS-2 | `configs.torch.audio_generation.index-tts-2` | 1 |
| GPT-SoVITS | `configs.torch.audio_generation.gpt-sovits` | 1 |
| Bark-OpenMind | `configs.torch.audio_generation.bark-openmind` | 1 |
| Stable-Audio-Open-1.0 | `configs.torch.audio_generation.stable-audio-open-1.0` | 1 |
| MMAudio | `configs.torch.audio_generation.mmaudio` | 1 |
| MOSS-TTS / TTS-Nano / TTS-Realtime / TTSD-v0.5 | `configs.torch.audio_generation.moss-tts*` | 1 |
| MOSS-Speech / SoundEffect / VoiceGenerator | `configs.torch.audio_generation.moss-*` | 1 |
| MossFormer2-SE-48K（语音增强） | `configs.torch.audio_generation.mossformer2-se-48k` | 1 |

### Audio Understanding（音频理解/ASR/说话人日志）

| 模型 | 配置 | 卡数 |
|------|------|------|
| Qwen3-ASR-1.7B | `configs.torch.audio_understanding.qwen3-asr-1.7b` | 1 |
| Whisper-Large-V3 | `configs.torch.audio_understanding.whisper-large-v3` | 1 |
| SenseVoice-Small | `configs.torch.audio_understanding.sensevoice-small` | 1 |
| FireRedASR | `configs.torch.audio_understanding.fireredasr` | 1 |
| Fun-ASR-Nano-2512 | `configs.torch.audio_understanding.fun-asr-nano-2512` | 1 |
| Canary-1B | `configs.torch.audio_understanding.canary-1b` | 1 |
| BEATS | `configs.torch.audio_understanding.beats` | 1 |
| MOSS-Audio-4B | `configs.torch.audio_understanding.moss-audio-4b` | 1 |
| DiariZen | `configs.torch.audio_understanding.diarizen` | 1 |
| Speaker-Diarization-3.1 | `configs.torch.audio_understanding.speaker-diarization-31` | 1 |

### Scoring（评测打分）

| 类别 | Scorer | 配置 |
|------|--------|------|
| **视频质量** | DOVER, Aesthetic, Image-Quality(LIQE), MUSIQ, Natural, Reward, Watermark | `configs.torch.scoring.video-*` |
| **视频结构** | Dynamic-Degree, Motion, Subject-Consistency, Facial-Consistency, Human-Action, Scene-Detect, Scene-Classification, Text-Alignment | `configs.torch.scoring.video-*` |
| **音频质量** | UTMOS, DNSMOS, Audio-Quality, Audiobox-Aesthetic, Emotion2Vec, SpeechScorer | `configs.torch.scoring.audio-*` |
| **音视频同步** | AV-Sync, Lip-Sync | `configs.torch.scoring.av-*` |

## 工程结构

```
ascend-inference/
├── configs/                        # 引擎服务配置（与代码分离）
│   ├── global.json                # 全局路径配置
│   ├── vllm/                      # vLLM: llm/ vision_language/ omni/
│   ├── sglang/                    # SGLang: llm/ vision_language/
│   └── torch/                     # PyTorch: image_generation/ video_generation/
│                                  #          audio_generation/ audio_understanding/ scoring/
│
├── ascend_inference/              # Python 包
│   ├── core/                      # 核心抽象层
│   │   ├── spec.py               # ModelSpec: 统一模型规格定义
│   │   ├── registry.py           # 模型注册表 (name → ModelSpec)
│   │   ├── io.py                 # InputSchema / OutputSchema 标准契约
│   │   ├── types.py              # Engine / Backend / Domain 枚举
│   │   ├── paths.py              # 配置路径解析 + GlobalConfig
│   │   ├── env.py                # NPU 环境配置管理
│   │   ├── model_metadata.py     # 模型元数据缓存（ModelScope）
│   │   ├── checker.py            # 权重/输入文件检查
│   │   ├── auto_downloader.py    # 自动模型下载
│   │   └── output_organizer.py   # 输出目录组织
│   │
│   ├── backends/                  # 执行后端
│   │   ├── base.py               # Backend ABC + InferenceResult
│   │   ├── server_backend.py     # HTTP 服务生命周期 (vLLM + SGLang)
│   │   └── offline_backend.py    # 一次性 Python 执行
│   │
│   ├── models/                    # 模型推理实现
│   │   ├── image_generation/     # 图像生成 (GLM-Image, Qwen-Image)
│   │   ├── video_generation/     # 视频生成 (MOVA, Wan2.1/2.2)
│   │   ├── scoring/              # 评测打分 (video/audio/av_sync/reward)
│   │   ├── audio_generation/     # 音频生成 (TTS/增强/omni_speech)
│   │   └── audio_understanding/  # 音频理解 (ASR/说话人日志)
│   │
│   ├── api.py                     # 公共 API 层
│   ├── __main__.py                # CLI 入口 (run 命令)
│   └── thirdparty/                # 第三方依赖 (CLAP, umt, pytorchvideo...)
│
├── patches/                       # 软件适配补丁（按软件版本组织）
│   ├── meta.json                  # 补丁元数据（软件版本 → 补丁映射）
│   ├── apply_patch.py            # 补丁应用逻辑
│   ├── vllm-0.14.1+empty/        # vLLM 补丁
│   ├── vllm-ascend-0.22.1rc2/    # vLLM-Ascend 补丁
│   ├── vllm_ascend-0.22.1rc2/    # vLLM_Ascend 补丁
│   ├── sglang-0.5.11/            # SGLang 补丁
│   ├── torch-2.11.0/             # PyTorch 补丁
│   ├── transformers-5.12.1/      # Transformers 补丁
│   ├── triton-ascend-3.2.1/      # Triton-Ascend 补丁
│   ├── cann-9.0.0/               # CANN 补丁
│   └── mindiesd-3.0.0/           # MindIESD 补丁
│
├── assets/                        # 测试资源 (prompts, images)
├── tests/                         # 单元测试
├── pyproject.toml                 # 包定义
├── 1-README.md                    # 项目说明（本文件）
├── 2-API.md                       # 公共 API 文档
├── 3-ARCHITECTURE.md              # 架构设计文档
└── 3.1-PATCH_MECHANISM.md         # 补丁机制文档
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
# Offline 模式 — 图像生成
python -m ascend_inference --module image_generation.glm_image \
  --model_path /data/models/ZhipuAI/GLM-Image \
  --output /tmp/output.jpg \
  --prompt "A beautiful landscape" --height 1152 --width 768

# run 命令 — vLLM 推理
run -e vllm qwen3.5-27b

# run 命令 — 启动推理服务
run -e vllm qwen3.5-0.8b --server

# 冒烟测试
run --smoke

# 全量检查（权重/输入文件完整性）
run --check
```

### Python API

详见 [2-API.md](2-API.md)。

ascend_inference 提供三类公共 API：
- **配置 API** — 配置查询、路径解析、卡数推断
- **模型 API** — 模型列表、详情查询、多维度过滤
- **模型元数据 API** — 模型发布日期、存在性验证、URL 获取

## 架构设计

详见 [3-ARCHITECTURE.md](3-ARCHITECTURE.md)。

核心设计原则：

1. **执行模式抽象**：Server/Offline 两种后端覆盖所有场景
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
               └── Offline 模式: import 推理模块 → 调用 infer()
```

## 扩展指南

### 新增 vLLM 模型

1. 在 `configs/vllm/llm/` 创建 `new-model.json`
2. 在 ascend-test 的 `cases/vllm.json` 添加 case 声明

### 新增 Offline 推理模型

1. 在 `ascend_inference/models/<domain>/` 创建推理模块，实现 `infer()` 函数
2. 在 ascend-test 的 `cases/torch/<domain>.json` 添加 case 声明

### 新增评测 Scorer

1. 在 `ascend_inference/models/scoring/<type>/` 创建 scorer，继承 `ScorerBase`
2. 在 ascend-test 的 `cases/torch/<domain>.json` 添加 case 声明

## 许可证

本项目采用 MIT 许可证。详见 [LICENSE](LICENSE) 文件。

## 联系方式

- GitHub Issues: [Submit Issue](https://gitcode.com/Ascend-SACT/ascend-inference/issues)
- Email: lileliao@foxmail.com
