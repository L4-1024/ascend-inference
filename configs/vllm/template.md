# vLLM Ascend 配置模板说明

> 本文档说明 vLLM 在昇腾 NPU 上的配置参数、约束关系和推荐值。

## 目录

1. [配置结构](#配置结构)
2. [环境配置 (env)](#环境配置-env)
3. [服务端配置 (server)](#服务端配置-server)
4. [客户端配置 (client)](#客户端配置-client)
5. [请求体配置 (body)](#请求体配置-body)
6. [参数约束关系](#参数约束关系)
7. [推荐配置模式](#推荐配置模式)

---

## 配置结构

```json
{
  "env": { ... },      // 环境变量配置
  "server": { ... },   // vLLM 服务端配置
  "client": { ... },   // 测试客户端配置
  "body": { ... }      // 测试请求体
}
```

---

## 环境配置 (env)

### ASCEND_RT_VISIBLE_DEVICES

**说明**：指定使用的 NPU 设备编号

**示例**：
```json
{
  "env": {
    "ASCEND_RT_VISIBLE_DEVICES": "10,11,12,13"
  }
}
```

**注意事项**：
- 设备编号从 0 开始
- 数量必须与 `tensor-parallel-size` 匹配
- 确保设备未被其他进程占用

---

## 服务端配置 (server)

### 基础参数

#### port

**说明**：vLLM 服务监听端口

**默认值**：无（必须指定）

**示例**：
```json
{
  "server": {
    "port": 9007
  }
}
```

**注意事项**：
- 确保端口未被占用
- 不同模型的端口不能冲突

#### tensor-parallel-size

**说明**：张量并行度，将模型切分到多个 NPU

**默认值**：1

**示例**：
```json
{
  "server": {
    "tensor-parallel-size": 4
  }
}
```

**推荐值**：

| 模型规模 | 推荐 TP | 说明 |
|---------|---------|------|
| ≤7B | 1 | 单卡可容纳 |
| 7B-14B | 2 | 双卡并行 |
| 14B-32B | 4 | 四卡并行 |
| 32B-72B | 8 | 八卡并行 |
| >72B | 16 | 十六卡并行 |

**约束**：
- 必须与 `ASCEND_RT_VISIBLE_DEVICES` 的设备数量一致
- 必须是 2 的幂次（1, 2, 4, 8, 16）

#### dtype

**说明**：模型数据类型

**默认值**：`"auto"`

**推荐值**：`"bfloat16"`（昇腾 NPU 推荐）

**示例**：
```json
{
  "server": {
    "dtype": "bfloat16"
  }
}
```

**可选值**：
- `"auto"`：自动选择（通常是 float16）
- `"float16"`：16 位浮点
- `"bfloat16"`：Brain Float 16（推荐，数值稳定性更好）

---

### 序列长度与显存参数

#### max-model-len

**说明**：模型支持的最大序列长度（输入 + 输出）

**默认值**：从模型 config.json 的 `max_position_embeddings` 推导

**示例**：
```json
{
  "server": {
    "max-model-len": 4096
  }
}
```

**推荐值**：

| 场景 | 推荐值 | 说明 |
|------|--------|------|
| 测试验证 | 2048-4096 | 快速启动，显存占用小 |
| 短文本对话 | 4096-8192 | 适合日常对话 |
| 长文本处理 | 16384-32768 | 适合文档分析 |
| 超长上下文 | 65536+ | 需要大量显存 |

**约束**：
- 不能超过模型的 `max_position_embeddings`
- 直接影响 KV Cache 显存占用
- 降低此值可显著减少显存需求

**KV Cache 显存计算公式**：
```
KV Cache 显存 = max_model_len 
              × max_num_seqs 
              × num_layers 
              × num_kv_heads 
              × head_dim 
              × dtype_size 
              × 2 (K+V)
```

#### gpu-memory-utilization

**说明**：GPU 显存使用比例（0-1）

**默认值**：0.92

**示例**：
```json
{
  "server": {
    "gpu-memory-utilization": 0.85
  }
}
```

**推荐值**：

| 场景 | 推荐值 | 说明 |
|------|--------|------|
| 多模态模型 | 0.80-0.85 | 需要额外显存处理图像 |
| 纯文本模型 | 0.90-0.92 | 默认值，适合大多数场景 |
| 显存紧张 | 0.95 | 最大化显存使用，可能 OOM |

**注意事项**：
- 昇腾平台会自动扣除 ACL Graph 的显存预留
- 日志中会显示等效值：`0.92 → 0.9076`
- 设置过高可能导致 OOM

#### max-num-seqs

**说明**：最大并发请求数

**默认值**：128

**示例**：
```json
{
  "server": {
    "max-num-seqs": 64
  }
}
```

**推荐值**：

| 场景 | 推荐值 | 说明 |
|------|--------|------|
| 多模态模型 | 32-64 | 每个请求包含图像 token |
| 纯文本模型 | 64-128 | 默认值 |
| 高并发场景 | 128-256 | 需要足够显存 |

**约束**：
- 与 `cudagraph_capture_sizes` 有关联（见[参数约束关系](#参数约束关系)）
- 影响 KV Cache 显存占用
- 多模态模型建议设置较小值

#### max-num-batched-tokens

**说明**：单次批处理的最大 token 数

**默认值**：2048

**示例**：
```json
{
  "server": {
    "max-num-batched-tokens": 2048
  }
}
```

**推荐值**：
- 通常设置为 `max-model-len` 的一半或相等
- 对于 `max-model-len=4096`，推荐 `2048-4096`

**约束**：
- `max(cudagraph_capture_sizes) ≤ max-num-batched-tokens`
- 影响 chunked prefill 的效率

---

### 功能开关参数

#### enable-prefix-caching

**说明**：启用前缀缓存，相同前缀的请求共享 KV Cache

**默认值**：true

**示例**：
```json
{
  "server": {
    "enable-prefix-caching": true
  }
}
```

**推荐值**：
- 多轮对话场景：`true`（显著提升性能）
- 独立请求场景：`false`（节省显存）

#### enable-chunked-prefill

**说明**：启用分块预填充，将长序列的 prefill 切分为多个块

**默认值**：true（vLLM v1）

**示例**：
```json
{
  "server": {
    "enable-chunked-prefill": true
  }
}
```

**推荐值**：`true`（几乎所有场景）

**优势**：
- 减少 prefill 阶段的显存峰值
- 提高长序列处理的稳定性

#### trust-remote-code

**说明**：是否信任并执行模型仓库中的自定义代码

**默认值**：false

**示例**：
```json
{
  "server": {
    "trust-remote-code": false
  }
}
```

**推荐值**：
- 官方模型：`false`（安全）
- 自定义模型：`true`（如果模型需要自定义代码）

**安全警告**：
- 设置为 `true` 会执行模型仓库中的 Python 代码
- 仅对可信的模型仓库使用

#### enforce-eager

**说明**：禁用 CUDAGraph 图捕获，使用动态图执行

**默认值**：false

**示例**：
```json
{
  "server": {
    "enforce-eager": false
  }
}
```

**推荐值**：`false`（启用图捕获，性能更好）

**何时设置为 true**：
- 调试模型时（快速启动）
- 图捕获失败时（临时绕过）
- 模型不支持图捕获时

**性能影响**：
- `enforce-eager=true`：启动快，推理慢 10-30%
- `enforce-eager=false`：启动慢，推理快

#### kv-cache-dtype

**说明**：KV Cache 的数据类型

**默认值**：`"auto"`

**示例**：
```json
{
  "server": {
    "kv-cache-dtype": "auto"
  }
}
```

**可选值**：
- `"auto"`：与模型 dtype 一致
- `"float16"`：16 位浮点
- `"bfloat16"`：Brain Float 16
- `"fp8"`：8 位浮点（显存减半，可能有精度损失）

**推荐值**：`"auto"`

---

### 多模态参数

#### allowed-local-media-path

**说明**：允许加载本地媒体文件的路径前缀

**默认值**：空（不允许本地文件）

**示例**：
```json
{
  "server": {
    "allowed-local-media-path": "/"
  }
}
```

**推荐值**：
- 测试环境：`"/"`（允许所有路径）
- 生产环境：`"/workspace/ascend-sact/ascend-test/examples/_samples"`（限制到特定目录）

**安全警告**：
- 设置为 `"/"` 允许加载任意本地文件
- 生产环境应限制到特定目录

---

### 图捕获配置

#### compilation-config

**说明**：编译配置，主要是 CUDAGraph 捕获策略

**默认值**：无（使用 vLLM 默认策略，可能生成 35 个 capture sizes）

**示例**：
```json
{
  "server": {
    "compilation-config": "{\"cudagraph_capture_sizes\": [1, 2, 4, 8, 16, 32, 64, 128]}"
  }
}
```

**推荐配置**：

**方式 1：显式指定 capture sizes（推荐）**
```json
{
  "compilation-config": "{\"cudagraph_capture_sizes\": [1, 2, 4, 8, 16, 32, 64, 128]}"
}
```
- 8 个 sizes，安全范围
- 避免默认 35 个导致 NPU stream 耗尽

**方式 2：FULL_DECODE_ONLY 模式**
```json
{
  "compilation-config": "{\"cudagraph_mode\": \"FULL_DECODE_ONLY\"}"
}
```
- 只捕获 decode 的 FULL 图
- 大幅减少捕获数量
- 适合 decode 为主的场景

**方式 3：不指定（使用默认）**
```json
// 不设置 compilation-config
```
- 使用 vLLM 默认策略
- 可能生成 35 个 capture sizes
- 在昇腾 NPU 上可能失败

**约束**：
- `max(cudagraph_capture_sizes) ≤ max-num-batched-tokens`
- capture sizes 数量 × 每个图的 piece 数量 < NPU stream 上限（约 12-16）

---

## 客户端配置 (client)

### server-timeout

**说明**：客户端等待服务端响应的超时时间（秒）

**默认值**：无

**示例**：
```json
{
  "client": {
    "server-timeout": 480
  }
}
```

**推荐值**：
- 测试环境：`480`（8 分钟，适合大模型启动）
- 生产环境：`60-120`（1-2 分钟）

**注意事项**：
- 大模型首次启动需要加载权重和捕获图，耗时较长
- 超时时间应大于模型启动时间

---

## 请求体配置 (body)

### messages

**说明**：对话消息列表

**示例**：
```json
{
  "body": {
    "messages": [
      {
        "role": "system",
        "content": "You are a helpful assistant."
      },
      {
        "role": "user",
        "content": [
          {
            "type": "image_url",
            "image_url": {
              "url": "file:///workspace/ascend-sact/ascend-test/examples/_samples/single_person.jpg"
            }
          },
          {
            "type": "text",
            "text": "Analyze this image and tell me what is in it."
          }
        ]
      }
    ]
  }
}
```

**说明**：
- `role` 可选值：`"system"`, `"user"`, `"assistant"`
- `content` 可以是字符串（纯文本）或数组（多模态）
- 多模态内容支持：`"image_url"`, `"text"`

### 采样参数

#### temperature

**说明**：采样温度，控制生成的随机性

**默认值**：0.7

**示例**：
```json
{
  "body": {
    "temperature": 0.7
  }
}
```

**推荐值**：

| 场景 | 推荐值 | 说明 |
|------|--------|------|
| 代码生成 | 0.0-0.2 | 确定性输出 |
| 事实问答 | 0.3-0.5 | 平衡准确性和多样性 |
| 创意写作 | 0.7-0.9 | 更多多样性 |
| 头脑风暴 | 1.0+ | 最大多样性 |

**注意事项**：
- `temperature=0` 使用 greedy 解码，结果确定性
- `temperature>0` 引入随机性，相同输入可能得到不同输出

#### top_p

**说明**：核采样参数，从概率累积达到 p 的 token 中采样

**默认值**：0.95

**示例**：
```json
{
  "body": {
    "top_p": 0.95
  }
}
```

**推荐值**：`0.9-0.95`

**说明**：
- 与 `temperature` 配合使用
- 较小的 `top_p` 使输出更集中

#### max_tokens

**说明**：最大生成 token 数

**默认值**：无（使用模型最大值）

**示例**：
```json
{
  "body": {
    "max_tokens": 2048
  }
}
```

**推荐值**：
- 短回复：`256-512`
- 标准回复：`1024-2048`
- 长文本生成：`4096+`

**约束**：
- `max_tokens` + 输入 token 数 ≤ `max-model-len`

#### stream

**说明**：是否启用流式输出

**默认值**：false

**示例**：
```json
{
  "body": {
    "stream": false
  }
}
```

**推荐值**：
- 测试用例：`false`（等待完整响应）
- 交互式应用：`true`（实时显示生成过程）

---

## 参数约束关系

### 1. max-num-seqs 与 cudagraph_capture_sizes

**约束公式**：
```
显式指定时：max(cudagraph_capture_sizes) ≤ max-num-batched-tokens
默认公式：max_cudagraph_capture_size = min(max_num_seqs × 2, 512)
```

**示例**：
```json
{
  "server": {
    "max-num-seqs": 64,
    "max-num-batched-tokens": 2048,
    "compilation-config": "{\"cudagraph_capture_sizes\": [1, 2, 4, 8, 16, 32, 64, 128]}"
  }
}
```

**验证**：
```
max(capture_sizes) = 128
max-num-batched-tokens = 2048
128 ≤ 2048 ✅
```

### 2. max-model-len 与 KV Cache

**显存计算公式**：
```
KV Cache 显存 = max_model_len 
              × max_num_seqs 
              × num_layers 
              × num_kv_heads 
              × head_dim 
              × dtype_size 
              × 2 (K+V)
```

**示例**（Qwen3-Omni-30B-A3B）：
```
max_model_len = 4096
max_num_seqs = 64
num_layers = 60
num_kv_heads = 8
head_dim = 128
dtype_size = 2 (bfloat16)

KV Cache = 4096 × 64 × 60 × 8 × 128 × 2 × 2
         = 4096 × 64 × 60 × 2048
         ≈ 32 GB
```

### 3. gpu-memory-utilization 与显存分配

**显存分配**：
```
总 GPU 显存
  ├── gpu_memory_utilization (0.85) 控制的部分
  │     ├── 模型权重（固定）
  │     ├── KV Cache（动态）
  │     └── ACL Graph workspace（图捕获开销）
  └── 剩余 15%（系统预留）
```

---

## 推荐配置模式

### 模式 1：快速验证

**适用场景**：模型适配、功能测试

**配置**：
```json
{
  "server": {
    "max-model-len": 2048,
    "gpu-memory-utilization": 0.80,
    "max-num-seqs": 32,
    "enforce-eager": true
  }
}
```

**特点**：
- 启动最快（禁用图捕获）
- 显存占用最小
- 推理性能略低

### 模式 2：标准测试

**适用场景**：功能验证、性能基准测试

**配置**：
```json
{
  "server": {
    "max-model-len": 4096,
    "gpu-memory-utilization": 0.85,
    "max-num-seqs": 64,
    "max-num-batched-tokens": 2048,
    "enable-prefix-caching": true,
    "enable-chunked-prefill": true,
    "compilation-config": "{\"cudagraph_capture_sizes\": [1, 2, 4, 8, 16, 32, 64, 128]}"
  }
}
```

**特点**：
- 平衡启动时间和推理性能
- 显式控制 capture sizes
- 适合大多数测试场景

### 模式 3：生产部署

**适用场景**：线上服务、高并发场景

**配置**：
```json
{
  "server": {
    "max-model-len": 8192,
    "gpu-memory-utilization": 0.90,
    "max-num-seqs": 128,
    "max-num-batched-tokens": 4096,
    "enable-prefix-caching": true,
    "enable-chunked-prefill": true,
    "compilation-config": "{\"cudagraph_mode\": \"FULL_DECODE_ONLY\"}"
  }
}
```

**特点**：
- 最大化显存利用
- 支持高并发
- FULL_DECODE_ONLY 模式减少捕获数量

### 模式 4：多模态专用

**适用场景**：图像/视频理解

**配置**：
```json
{
  "server": {
    "max-model-len": 4096,
    "gpu-memory-utilization": 0.85,
    "max-num-seqs": 64,
    "max-num-batched-tokens": 2048,
    "allowed-local-media-path": "/workspace/ascend-sact/ascend-test/examples/_samples",
    "compilation-config": "{\"cudagraph_capture_sizes\": [1, 2, 4, 8, 16, 32, 64, 128]}"
  }
}
```

**特点**：
- 限制本地媒体路径（安全）
- 较小的 max-num-seqs（图像 token 占用多）
- 显式 capture sizes

---

## 更新日志

- **2026-07-06**：初始版本，基于 qwen3-omni-30b-a3b-instruct.json 生成模板
