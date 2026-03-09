# ascend-inference

## 工程定位

ascend-inference 工程旨在聚合当前不基于vllm/sglang等推理引擎做模型推理的场景，实现在昇腾NPU上快速拉起模型推理。

## 功能特点

- **昇腾NPU原生支持**：直接利用昇腾NPU进行模型推理，无需依赖第三方推理引擎
- **多模态支持**：目前包含图像生成模型，后续将扩展更多模态
- **简洁易用**：提供简洁的推理脚本，快速上手
- **可配置性**：支持多种推理参数配置，满足不同场景需求

## 目录结构

```
ascend-inference/
├── assets/           # 测试资源文件
│   ├── prompts.txt   # 提示文本
│   ├── white_horse.jpg  # 测试图像
│   └── xiaoma.jpg    # 测试图像
├── tdvm/             # 模型推理代码
│   └── glm_image.py  # GLM-Image模型推理脚本
├── README.md         # 项目说明文档
├── LICENSE           # 许可证文件
└── pyproject.toml    # 项目配置文件
```

## 支持的模型

### GLM-Image
- **功能**：文本到图像生成、图像条件生成
- **来源**：ZhipuAI/GLM-Image
- **使用方式**：通过`tdvm/glm_image.py`脚本进行推理

## 环境要求

- Python >=3.8+
- PyTorch
- Diffusers
- 昇腾NPU驱动和相关依赖

## 使用示例

### GLM-Image 文本到图像生成

```bash
python tdvm/glm_image.py --prompt "A beautiful landscape with mountains and lake" --save_file output.png
```

### GLM-Image 图像条件生成

```bash
python tdvm/glm_image.py --prompt "A cat wearing sunglasses" --image assets/white_horse.jpg --save_file output_cond.png
```

## 配置参数

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| --task | str | glm-image-test | 任务名称 |
| --height | int | 1152 | 生成图像高度 |
| --width | int | 768 | 生成图像宽度 |
| --sample_steps | int | 30 | 采样步数 |
| --base_seed | int | 42 | 随机种子 |
| --ckpt_dir | str | ZhipuAI/GLM-Image | 模型 checkpoint 路径 |
| --image | str | "" | 条件图像路径（为空时进行文本到图像生成） |
| --prompt | str | "" | 生成提示文本 |
| --save_file | str | output_cond0.png | 输出图像保存路径 |

## 扩展计划

- [ ] 支持更多多模态模型
- [ ] 优化推理性能
- [ ] 提供更丰富的推理示例
- [ ] 添加模型量化支持

## 贡献指南

欢迎提交 issue 和 pull request 来帮助改进这个项目。

## 许可证

本项目采用 MIT 许可证，详情请见 LICENSE 文件。

