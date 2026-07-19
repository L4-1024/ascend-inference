# ascend-inference 文档索引

昇腾 NPU 模型资源池 — 按需推理 · 行业组合 · 全栈供给

---

## 文档目录

### 核心文档

- [项目说明](PROJECT.md) — 愿景定位、核心价值、快速开始、模型资源池清单
- [架构设计](ARCHITECTURE.md) — 概念分层、设计原则、模块结构、扩展指南
- [公共 API](API.md) — 配置 API、模型 API、元数据 API、使用示例

### 专项文档

- [补丁机制](PATCH_MECHANISM.md) — 环境自适应、补丁系统架构、自愈能力规划
- [测试契约](TESTING_CONTRACT.md) — ascend-test 依赖的稳定公共 API 清单

### 任务简报

- [CODEX_BRIEF_B.md](CODEX_BRIEF_B.md) — 补齐 ascend-test 去元数据化所需的能力

---

## 快速导航

| 我想... | 看这个 |
|---------|--------|
| 了解项目定位和价值 | [项目说明](PROJECT.md) |
| 快速上手使用 | [项目说明 → 快速开始](PROJECT.md#快速开始) |
| 查看可用模型 | [项目说明 → 模型资源池](PROJECT.md#模型资源池) |
| 理解架构设计 | [架构设计](ARCHITECTURE.md) |
| 调用 Python API | [公共 API](API.md) |
| 了解补丁系统 | [补丁机制](PATCH_MECHANISM.md) |
| 新增模型到资源池 | [架构设计 → 扩展指南](ARCHITECTURE.md#扩展指南) |
| 对接 ascend-test | [测试契约](TESTING_CONTRACT.md) |

---

## 相关项目

| 项目 | 定位 | 关系 |
|------|------|------|
| [ascend-test](https://gitcode.com/Ascend-SACT/ascend-test) | 综合测试验证框架 | 依赖 ascend-inference |
| [ascend-docker](https://gitcode.com/Ascend-SACT/ascend-docker) | 昇腾 NPU 容器镜像构建 | 提供运行环境 |

---

## 许可证

MIT License
