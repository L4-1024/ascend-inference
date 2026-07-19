# ascend-inference

[![License](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

**昇腾 NPU 模型资源池 — 按需推理 · 行业组合 · 全栈供给**

`ascend-inference` 构建昇腾 NPU 上的**模型资源池**，将 98 个主流模型抽象为标准化的可调度资源，提供按需推理能力。当前聚焦**音视频领域**，为数据、训练、推理、评测全流程提供模型供给；未来面向各行各业，提供行业级的模型组合方案，屏蔽底层推理技术栈的复杂性。

---

## 愿景与定位

```
当前阶段                          未来演进
─────────────────────────────────────────────────────────
模型资源池                        行业解决方案
  ├─ 98 模型标准化封装              ├─ 音视频行业方案
  ├─ 按需推理，零配置交付             ├─ 智能驾驶方案
  └─ 环境自适应，跨版本兼容           ├─ 智能制造方案
                                     └─ ...
```

**核心抽象**：调用方只需声明"需要什么能力"（如"语音识别"、"视频生成"），无需关心底层是 vLLM、SGLang 还是 PyTorch 原生推理。模型资源池负责：

- **能力映射**：将模型能力域（LLM/VLM/ASR/TTS/Scoring...）映射为标准资源
- **按需调度**：根据硬件资源自动选择最优模型配置
- **环境适配**：自动检测软件版本并应用适配补丁，确保推理成功

**当前聚焦**：音视频领域全流程模型供给

| 流程环节 | 模型能力 | 典型场景 |
|---------|---------|---------|
| **数据** | ASR、说话人日志、音频理解 | 语音转写、说话人分离、音频内容理解 |
| **训练** | Embedding、Reward Model | 向量检索、偏好对齐 |
| **推理** | LLM、VLM、TTS、图像/视频生成 | 文本对话、图文理解、语音合成、内容生成 |
| **评测** | 23 个 Scorer（视频/音频/音视频同步） | 质量评估、一致性检测、同步校验 |

---

## 核心价值

| 能力 | 说明 |
|------|------|
| **模型资源池化** | 98 模型封装为标准化资源，按需调用，零配置交付 |
| **能力域抽象** | 8 大能力域（LLM/VLM/Omni/图像/视频/音频/评测），屏蔽底层技术栈 |
| **智能环境适配** | 补丁系统自动检测软件版本，跨 CANN/PyTorch/vLLM/SGLang 无缝运行 |
| **自动化运维** | 权重自动下载、环境冒烟测试、全量健康检查，降低运维成本 |
| **声明式接入** | 新增模型只需 JSON 配置 + 推理入口，2 步完成资源池扩展 |

---

## 快速开始

### 按需推理

```bash
# 查看资源池中的 LLM 模型
run -e vllm --list

# 按需调用单个模型（自动选择最优配置）
run -e vllm qwen3.5-27b

# 指定资源规格（端口）
run -e vllm qwen3.5-0.8b --port 8080

# 调用离线推理能力（torch 引擎）
run -e torch glm-image --prompt "A beautiful landscape"
```

### 资源池管理

```bash
# 冒烟测试：验证资源池基本能力
run --smoke

# 全量检查：验证所有模型资源可用性
run --check

# 自动补全缺失资源
run --check --download

# 同步模型元数据
run --update-meta
```

### Python API

```python
import ascend_inference

# 查询可用资源（按硬件规格过滤）
models = ascend_inference.list_models(max_cards=8)

# 获取资源详情
info = ascend_inference.get_model_info("configs.vllm.llm.qwen3.5-27b")
print(f"{info.name}: {info.num_cards} 卡, model_id: {info.model_id}")

# 获取全局配置
config = ascend_inference.get_global_config()
print(f"模型目录: {config.models}")
```

详见 [2-API.md](2-API.md)。

---

## 相关项目

| 项目 | 定位 | 关系 |
|------|------|------|
| [ascend-test](https://gitcode.com/Ascend-SACT/ascend-test) | 综合测试验证框架 | 依赖 ascend-inference |
| [ascend-docker](https://gitcode.com/Ascend-SACT/ascend-docker) | 昇腾 NPU 容器镜像构建 | 提供运行环境 |

**协作关系**：

```
ascend-docker (环境层)
  └── 构建包含特定版本软件栈的容器镜像
        ↓
ascend-inference (资源层)
  ├── 启动时自动检测环境版本
  ├── 应用匹配的适配补丁
  └── 提供 98 模型的标准资源
        ↓
ascend-test (验证层)
  ├── 调用资源池执行推理
  ├── 验证推理结果正确性
  └── 生成测试报告
```

---

## 模型资源池

### LLM — vLLM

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

### Vision Language — vLLM / SGLang

| 模型 | 引擎 | 配置 | 卡数 |
|------|------|------|------|
| Qwen3-VL-235B-A22B-Instruct | vLLM | `configs.vllm.vision_language.qwen3-vl-235b-a22b-instruct` | 16 |
| Qwen3-VL-Embedding-8B | vLLM | `configs.vllm.vision_language.qwen3-vl-embedding-8b` | 1 |
| Qwen3-VL-8B-Instruct | SGLang | `configs.sglang.vision_language.qwen3-vl-8b-instruct` | 4 |
| DeepSeek-OCR-2 | vLLM | `configs.vllm.vision_language.deepseek-ocr-2` | 1 |
| Hunyuan-OCR | vLLM | `configs.vllm.vision_language.hunyuan-ocr` | 1 |
| Kimi-VL-A3B-Instruct | vLLM | `configs.vllm.vision_language.kimi-vl-a3b-instruct` | 1 |
| MiMo-VL-7B-RL-2508 | vLLM | `configs.vllm.vision_language.mimo-vl-7b-rl-2508` | 2 |

### Omni — vLLM

| 模型 | 配置 | 卡数 |
|------|------|------|
| Qwen3-Omni-30B-A3B-Instruct | `configs.vllm.omni.qwen3-omni-30b-a3b-instruct` | 4 |
| Qwen3-Omni-30B-A3B-Thinking | `configs.vllm.omni.qwen3-omni-30b-a3b-thinking` | 4 |
| Qwen2.5-Omni-7B | `configs.vllm.omni.qwen2.5-omni-7b` | 2 |

### Image Generation — torch

| 模型 | 配置 | 卡数 |
|------|------|------|
| GLM-Image | `configs.torch.image_generation.glm-image` | 1 |
| Qwen-Image | `configs.torch.image_generation.qwen-image` | 1 |

### Video Generation — torch

| 模型 | 配置 | 卡数 |
|------|------|------|
| MOVA-360p | `configs.torch.video_generation.mova-360p` | 8 |
| MOVA-720p | `configs.torch.video_generation.mova-720p` | 8 |
| Wan2.1-T2V-1.3B | `configs.torch.video_generation.wan2.1-t2v-1.3b` | 1 |
| Wan2.2-T2V-14B | `configs.torch.video_generation.wan2.2-t2v-14b` | 8 |
| Wan2.2-TI2V-5B | `configs.torch.video_generation.wan2.2-ti2v-5b` | 1 |

### Audio Generation — torch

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

### Audio Understanding — torch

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

### Scoring — torch（23 个评测模型）

| 类别 | Scorer | 配置 |
|------|--------|------|
| **视频质量** | DOVER, Aesthetic, Image-Quality(LIQE), MUSIQ, Natural, Reward, Watermark | `configs.torch.scoring.video-*` |
| **视频结构** | Dynamic-Degree, Motion, Subject-Consistency, Facial-Consistency, Human-Action, Scene-Detect, Scene-Classification, Text-Alignment | `configs.torch.scoring.video-*` |
| **音频质量** | UTMOS, DNSMOS, Audio-Quality, Audiobox-Aesthetic, Emotion2Vec, SpeechScorer | `configs.torch.scoring.audio-*` |
| **音视频同步** | AV-Sync, Lip-Sync | `configs.torch.scoring.av-*` |

---

## 工程结构

```
ascend-inference/
├── configs/                        # 声明式模型配置（98 JSON）
│   ├── global.json                # 全局路径配置
│   ├── vllm/                      # vLLM: llm(26)/ vision_language(6)/ omni(3)
│   ├── sglang/                    # SGLang: llm(7)/ vision_language(1)
│   └── torch/                     # PyTorch: image_generation(2)/ video_generation(5)/
│                                  #          audio_generation(15)/ audio_understanding(10)/ scoring(23)/
│
├── ascend_inference/              # Python 包
│   ├── core/                      # 核心抽象层
│   │   ├── types.py               # Engine / Backend / Domain 枚举
│   │   ├── spec.py                # ModelSpec: 统一模型规格定义
│   │   ├── io.py                  # InputSchema / OutputSchema 标准契约
│   │   ├── paths.py               # 配置路径解析 + GlobalConfig
│   │   ├── model_metadata.py      # 模型元数据管理（ModelScope 同步）
│   │   ├── checker.py             # 全量健康检查
│   │   ├── auto_downloader.py     # 权重自动下载
│   │   └── output_organizer.py    # 输出目录组织 + 推理元信息
│   │
│   ├── backends/                  # 执行后端
│   │   ├── server_backend.py      # HTTP 服务（vLLM + SGLang 自动启动）
│   │   └── offline_backend.py     # 离线推理（一次性执行）
│   │
│   ├── models/                    # 模型推理实现
│   │   ├── image_generation/      # GLM-Image, Qwen-Image
│   │   ├── video_generation/      # MOVA, Wan2.1/2.2
│   │   ├── scoring/               # 23 个 Scorer（video/audio/av_sync/reward）
│   │   ├── audio_generation/      # TTS / 语音增强 / 全功能语音
│   │   └── audio_understanding/   # ASR / 说话人日志
│   │
│   ├── api.py                     # 公共 API 层
│   └── __main__.py                # CLI 入口
│
├── patches/                       # 软件适配补丁
│   ├── meta.json                  # 补丁元数据（软件版本 → 补丁映射）
│   ├── vllm-0.14.1+empty/         # vLLM 补丁
│   ├── vllm-ascend-0.22.1rc2/     # vLLM-Ascend 补丁
│   ├── sglang-0.5.11/             # SGLang 补丁
│   ├── torch-2.11.0/              # PyTorch 补丁
│   ├── transformers-5.12.1/       # Transformers 补丁
│   ├── triton-ascend-3.2.1/       # Triton-Ascend 补丁
│   ├── cann-9.0.0/                # CANN 补丁
│   └── mindiesd-3.0.0/            # MindIESD 补丁
│
├── assets/                        # 测试资源
├── tests/                         # 单元测试
├── 1-README.md                    # 项目说明（本文件）
├── 2-API.md                       # 公共 API 文档
├── 3-ARCHITECTURE.md              # 架构设计文档
└── 3.1-PATCH_MECHANISM.md         # 补丁机制文档
```

---

## 核心能力详解

### 智能环境适配

启动时自动检测当前软件栈版本（CANN、PyTorch、vLLM、SGLang、Transformers、Triton-Ascend 等），匹配并应用所有适配补丁：

- **幂等性**：已应用的补丁不会重复应用
- **版本绑定**：补丁与软件版本绑定，与模型解耦
- **跨版本兼容**：支持 CANN 9.0.0、PyTorch 2.11.0、vLLM 0.14.1、SGLang 0.5.11 等多版本

详见 [3.1-PATCH_MECHANISM.md](3.1-PATCH_MECHANISM.md)。

### 自动化运维

| 命令 | 能力 |
|------|------|
| `run --smoke` | 冒烟测试：快速验证资源池基本能力 |
| `run --check` | 全量检查：验证所有模型资源可用性 |
| `run --check --download` | 自动补全缺失或损坏的权重资源 |
| `run --update-meta` | 从 ModelScope 同步模型元数据 |

### 输出组织

推理产出自动按日期和模型组织，并生成推理元信息：

```
{outputs}/ascend-inference/{YYYY-MM-DD}/{domain}/
    ├── {model_name}.{ext}      # 推理产出文件
    └── {model_name}.json       # 推理元信息（模型、参数、耗时、状态）
```

---

## 安装

### 环境要求

- Python >= 3.11
- 昇腾 NPU 驱动 (CANN 8.0+)
- PyTorch + torch_npu

### 安装步骤

```bash
cd ascend-inference
pip install -e .
```

---

## 架构设计

详见 [3-ARCHITECTURE.md](3-ARCHITECTURE.md)。

**核心设计原则**：

1. **资源池抽象**：模型即资源，通过能力域（Domain）统一标识
2. **执行模式自动选择**：vLLM/SGLang 自动启动 HTTP 服务，torch 自动离线推理
3. **声明式规格**：新增模型只需添加 JSON 配置，2 步完成资源池扩展
4. **标准化契约**：InputSchema / OutputSchema 确保调用方与实现解耦

---

## 扩展指南

### 新增 vLLM 模型

1. 在 `configs/vllm/llm/` 创建 `new-model.json`
2. 在 ascend-test 的 `cases/vllm.json` 添加 case 声明

### 新增 Offline 推理模型

1. 在 `ascend_inference/models/<domain>/` 创建推理模块，实现 `infer()` 函数
2. 在 `configs/torch/<domain>/` 创建配置文件
3. 在 ascend-test 的 `cases/torch/<domain>.json` 添加 case 声明

### 新增评测 Scorer

1. 在 `ascend_inference/models/scoring/<type>/` 创建 scorer，继承 `ScorerBase`
2. 在 `configs/torch/scoring/` 创建配置文件
3. 在 ascend-test 的 `cases/torch/<domain>.json` 添加 case 声明

---

## 许可证

本项目采用 MIT 许可证。详见 [LICENSE](LICENSE) 文件。

## 联系方式

- GitHub Issues: [Submit Issue](https://gitcode.com/Ascend-SACT/ascend-inference/issues)
- Email: lileliao@foxmail.com
