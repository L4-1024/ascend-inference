# Codex 任务简报 B（ascend-inference 侧）：补齐 ascend-test 去元数据化所需的能力

## 背景

ascend-test 正在薄层化，目标是 cases 里不再自定义任何元数据（`model_id`/`domain`/`engine`/`num_cards`/`output`/`labels` 全部从 ascend-inference 反查）。当前 ascend-inference 的 `get_model_info`/`list_models`/`get_required_cards`/`get_schema_for_domain` 已能覆盖大部分，但缺 **labels 打标** 和 **卡数变体独立表示**。本任务补齐这两个缺口，并把 ascend-test 依赖的内部 API 声明为稳定公共契约。

工作目录：`/workspace/ascend-sact/ascend-inference`（独立 git 仓）。

## 现状核查结论（已验证）

| ascend-test 诉求 | ascend-inference 现状 | 结论 |
|---|---|---|
| case 名 = ascend-inference 名 | `ModelInfo.name` 存在，`list_models()` 可枚举 | ✅ 可行，但卡数变体（1卡/8卡）共享一个 config → 撞名，需拆变体 |
| config 由 API 获取 | `get_model_info`/`get_config_path`/`list_models` 公共 API 齐全 | ✅ 已具备 |
| output 由模型类别推导 | `get_schema_for_domain(domain)` 返回 `OutputSchema`（mode/extensions/required_json_keys），已覆盖全部域（llm/vl/omni/image/video/audio_gen/audio_under/scoring） | ✅ 已具备（少数 per-model 偏差需 override） |
| labels 来自 ascend-inference | `meta.tags` 是空数组、无 broken/sunset 词汇，`ModelInfo` 不暴露 labels | ❌ 缺口，需新增 |
| model_id/domain/engine/num_cards 反查 | `get_model_info(config_ref)` 一次返回全部 | ✅ 已具备 |

所以 ascend-inference 主要缺两件：① labels 打标能力；② 卡数变体的独立 config 表示。output 推导已够用。

## 目标

1. 新增 labels 打标能力（config meta → ModelInfo → 公共 API）。
2. 卡数变体拆成独立命名 config，消除 case 名撞名。
3. （可选）支持 per-config OutputSchema 覆盖。
4. 把 ascend-test 依赖的内部 API 声明为稳定公共契约。
5. （可选）元数据 API 支持 config_ref 入参。

## 硬约束

- 不破坏现有公共 API 签名（`get_model_info`/`list_models`/`get_required_cards`/`get_schema_for_domain`/`get_config_path`）。
- 新字段都带默认值，旧 config 不加 labels 也能跑。
- 改动只在 `ascend-inference` 仓内提交。

## 任务

### B1. labels 打标能力（必做，ascend-test 强依赖）

1. 在 config `meta` 里新增 `labels: list[str]` 字段（与现有 `tags` 区分：`tags` 是 ModelScope 业务标签，`labels` 是测试/生命周期标签）。定义保留词汇：`broken`、`sunset`、`deprecated`，并允许自定义。
2. `ModelInfo`（`ascend_inference/api.py:172`）新增 `labels: list[str] = field(default_factory=list)` 字段；`_parse_model_info` 从 `meta.labels` 读取。
3. `list_models` 返回的 ModelInfo 自动带 labels。
4. 新增公共 API `get_model_labels(config_ref) -> list[str]`（或直接复用 `get_model_info(config_ref).labels`）。
5. 为现有需要标记的模型补 labels：参照 ascend-test 当前 32 个 broken case（scoring 16 + speech 12 + 其他 4），在对应 ascend-inference config 的 `meta.labels` 里打上 `broken`。这一步要逐个核对：是 ascend-inference 侧确实跑不通才打 `broken`，还是只是 ascend-test 侧验证逻辑问题——后者不打。

**验证门**：
```bash
python -c "from ascend_inference import get_model_info; print(get_model_info('configs.torch.scoring.video-motion-scoring').labels)"
# 应输出 ['broken']（若该模型确属 ascend-inference 侧跑不通）
python -c "from ascend_inference import list_models; print([m.name for m in list_models(engine='torch', domain='scoring') if 'broken' in m.labels])"
```
`pytest -q` 全过；旧 config（无 labels 字段）加载不报错。

### B2. 卡数变体拆成独立 config（必做，否则 case 名撞名）

当前 `wan2.2-ti2v-5b` 1卡/8卡 共享一个 config，但 `ModelInfo.name` 只有一个，ascend-test 无法用 name 区分变体。

1. 把卡数变体拆成独立 config 文件，命名带卡数后缀，如 `wan2.2-ti2v-5b-1c.json` / `wan2.2-ti2v-5b-8c.json`，各自 `num_cards`/`tensor-parallel-size` 不同。
2. 同理处理 image_generation 的 t2i/ti2i × 1卡/8卡 变体、其他共享 config 的变体。
3. 若变体间大部分字段相同，可考虑 config 支持 `extends`/`base` 继承机制（可选，降低重复），但 name 必须唯一。

**验证门**：`list_models()` 返回的 `name` 在同 engine 内全局唯一；`get_required_cards` 对每个变体返回不同卡数。

### B3. per-config OutputSchema 覆盖（可选）

`get_schema_for_domain` 是按域粗粒度的。少数模型与域默认不符（如 TTS 实际产 file+json，但 audio_generation 域默认 `FILE_OUTPUT_AUDIO`）。

1. 允许 config `meta.output_schema` 覆盖域默认（字段：mode/expected_extensions/required_json_keys）。
2. 新增 `get_output_schema(config_ref) -> OutputSchema`：先查 config meta 覆盖，无则回退 `get_schema_for_domain(domain)`。
3. ascend-test 改用 `get_output_schema(config_ref)` 而非 `get_schema_for_domain(domain)`。

**验证门**：对一个 TTS 模型设 `meta.output_schema.mode="both"`，`get_output_schema(config_ref).mode == OutputMode.FILE_AND_JSON`。

### B4. 声明稳定公共契约（必做）

ascend-test 当前深入 `core.spec.ModelSpec`/`core.io.get_schema_for_domain`/`backends.server_backend.ServerBackend._build_command`/`core.env.build_process_env`/`OutputOrganizer` 等内部 API。

1. 把 ascend-test 实际依赖的符号从 `ascend_inference` `__init__` 公共面导出（或新增 `ascend_inference.testing` 公共子模块）：`ModelSpec`、`get_schema_for_domain`（或 B3 的 `get_output_schema`）、`ServerBackend`、`build_process_env`、`OutputOrganizer`、`ModelInfo`、`OutputSchema`。
2. 在这些符号上加 docstring 标注「稳定契约，改动需同步 ascend-test」。
3. 加一个测试：ascend-test 依赖的公共符号都能从 `ascend_inference` 顶层 import。

**验证门**：
```bash
python -c "from ascend_inference import ModelInfo, OutputSchema, get_model_info, list_models, get_required_cards, get_schema_for_domain, get_config_path; print('public surface OK')"
```

### B5. 元数据 API 支持 config_ref 入参（可选，降低 ascend-test 侧 resolve 成本）

`validate_model_exists(model_id)`/`get_model_release_date(model_id)`/`get_model_url(model_id)` 当前只吃 model_id。改成同时接受 config_ref：若入参含 `.` 且能 `get_config_path`，则先 resolve 出 model_id 再走原逻辑。

**验证门**：`get_model_release_date('configs.vllm.llm.qwen3.5-0.8b')` 与 `get_model_release_date('Qwen/Qwen3.5-0.8B')` 返回一致。

## 交付物

- B1~B5 的 commit（分主题）；labels 已打到确认跑不通的模型上；变体 config 已拆分。
- 一份 `TESTING_CONTRACT.md`：列出 ascend-test 依赖的稳定公共 API 清单 + labels 词汇表 + 变体命名规范。

## 不要做

- 不要为兼容 ascend-test 旧字段而在 ascend-inference 侧加 hack；ascend-test 侧自己去降级。
- 不要动 vllm/sglang 推理实现去绕环境问题（那是独立 P0 线）。
