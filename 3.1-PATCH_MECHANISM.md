# [3.1] Patch 机制管理

## 设计理念

ascend-inference 作为推理能力层，需要能够在不同的容器镜像版本上运行。每个镜像包含特定版本的软件栈（CANN、PyTorch、vLLM、SGLang 等），而某些模型对这些软件版本有特定的适配需求。

**核心原则：**
1. **补丁与软件版本绑定，而非模型** — 补丁是针对特定软件版本的修复，不是针对特定模型的
2. **启动时自动应用** — ascend-inference 第一次运行时，自动检测环境并应用所有匹配的补丁
3. **幂等性** — 已应用的补丁不会重复应用，可以安全多次运行
4. **模型无关** — 模型运行时不需要关心补丁，补丁在环境层面已经就绪
5. **自愈能力** — 模型运行失败时，能够主动诊断并生成对应软件版本的补丁

## 架构分层

```
┌─────────────────────────────────────────────────────────┐
│                    ascend-inference                      │
├─────────────────────────────────────────────────────────┤
│  Layer 0: 环境初始化（启动时执行一次）                     │
│  - 检测所有软件版本（vllm, sglang, torch, torch_npu...）  │
│  - 匹配 meta.json 中的软件补丁                           │
│  - 应用所有匹配的补丁                                    │
│  - 记录已应用的补丁到 .patch_state.json                  │
├─────────────────────────────────────────────────────────┤
│  Layer 1: 模型推理                                       │
│  - 模型直接使用已打补丁的环境                             │
│  - 不需要关心补丁问题                                    │
├─────────────────────────────────────────────────────────┤
│  Layer 2: 错误诊断与自愈（可选）                          │
│  - 捕获模型运行错误                                       │
│  - 分析错误根因（API 变更、算子缺失、配置错误等）           │
│  - AI 辅助生成针对性补丁                                   │
│  - 验证补丁有效性                                         │
│  - 持久化成功补丁到 patches/                              │
└─────────────────────────────────────────────────────────┘
```

## Layer 0: 环境初始化

### 核心流程

```python
class PatchManager:
    def __init__(self, patches_dir: Path):
        self.patches_dir = patches_dir
        self.meta = self._load_meta()
        self.state_file = patches_dir / ".patch_state.json"
    
    def initialize_environment(self) -> InitResult:
        """初始化环境：检测软件版本并应用所有匹配的补丁"""
        
        # 1. 检测所有软件版本
        detected_versions = self._detect_all_software_versions()
        logger.info(f"Detected software versions: {detected_versions}")
        
        # 2. 匹配需要应用的补丁
        patches_to_apply = self._match_patches(detected_versions)
        logger.info(f"Found {len(patches_to_apply)} patches to apply")
        
        # 3. 应用补丁
        results = []
        for patch_info in patches_to_apply:
            if self._is_patch_applied(patch_info):
                results.append(PatchStatus.ALREADY_APPLIED)
                logger.info(f"Patch already applied: {patch_info['patch_file']}")
                continue
            
            success = self._apply_patch(patch_info)
            results.append(PatchStatus.APPLIED if success else PatchStatus.FAILED)
            if success:
                logger.info(f"Applied patch: {patch_info['patch_file']}")
            else:
                logger.error(f"Failed to apply patch: {patch_info['patch_file']}")
        
        return InitResult(
            detected_versions=detected_versions,
            patches_applied=len([r for r in results if r == PatchStatus.APPLIED]),
            patches_skipped=len([r for r in results if r == PatchStatus.ALREADY_APPLIED]),
            patches_failed=len([r for r in results if r == PatchStatus.FAILED])
        )
    
    def _detect_all_software_versions(self) -> dict[str, str]:
        """检测当前环境中的所有软件版本"""
        versions = {}
        
        software_list = ['vllm', 'vllm-ascend', 'sglang', 'torch', 'torch_npu', 
                        'cann', 'transformers', 'triton-ascend']
        
        for software in software_list:
            try:
                version = self._detect_software_version(software)
                versions[software] = version
            except Exception as e:
                logger.debug(f"Software {software} not found: {e}")
        
        return versions
    
    def _detect_software_version(self, software_name: str) -> str:
        """检测单个软件的版本"""
        version_commands = {
            'vllm': 'python -c "import vllm; print(vllm.__version__)"',
            'vllm-ascend': 'pip show vllm-ascend | grep Version | cut -d" " -f2',
            'sglang': 'python -c "import sglang; print(sglang.__version__)"',
            'torch': 'python -c "import torch; print(torch.__version__)"',
            'torch_npu': 'python -c "import torch_npu; print(torch_npu.__version__)"',
            'cann': 'cat /usr/local/Ascend/ascend-toolkit/latest/version.cfg | grep version | cut -d"=" -f2',
            'transformers': 'pip show transformers | grep Version | cut -d" " -f2',
            'triton-ascend': 'pip show triton-ascend | grep Version | cut -d" " -f2',
        }
        
        if software_name not in version_commands:
            raise ValueError(f"Unknown software: {software_name}")
        
        return subprocess.check_output(
            version_commands[software_name],
            shell=True,
            text=True,
            stderr=subprocess.DEVNULL
        ).strip()
    
    def _match_patches(self, detected_versions: dict[str, str]) -> list[dict]:
        """根据检测到的软件版本，匹配需要应用的补丁"""
        patches_to_apply = []
        
        for software_patch in self.meta.get('software_patches', []):
            software = software_patch['software']
            software_name = software['name']
            required_version = software['version']
            
            # 检查软件是否存在
            if software_name not in detected_versions:
                logger.debug(f"Software {software_name} not found in environment")
                continue
            
            # 检查版本是否匹配
            current_version = detected_versions[software_name]
            if current_version != required_version:
                logger.debug(
                    f"Version mismatch for {software_name}: "
                    f"required={required_version}, current={current_version}"
                )
                continue
            
            # 版本匹配，添加所有补丁
            for patch_file in software_patch.get('patches', []):
                patches_to_apply.append({
                    'software_name': software_name,
                    'software_version': required_version,
                    'patch_file': patch_file,
                    'patch_path': self.patches_dir / software['name'] / patch_file
                })
        
        return patches_to_apply
```

### meta.json 设计（软件版本绑定）

```json
{
    "software_patches": [
        {
            "software": {
                "name": "vllm",
                "version": "0.14.1+empty"
            },
            "patches": [
                "0001-Fix-Qwen3.5-27B-config-on-Ascend.diff",
                "0002-Support-hybrid-attention-for-Qwen3.5-27B.diff",
                "0003-Skip-MTP-weights-for-Qwen3.5-27B.diff",
                "0004-MiniMax-M2-adapt-Ascend-fp8-loading.diff"
            ]
        },
        {
            "software": {
                "name": "vllm-ascend",
                "version": "0.19.1rc2.dev0+gda421afad.d20260519"
            },
            "patches": [
                "0001-fix-hunyuan-ocr-startup-and-slot-mapping-fallback.patch"
            ]
        },
        {
            "software": {
                "name": "vllm",
                "version": "0.14.1+empty"
            },
            "patches": [
                "33165.diff",
                "33642.diff"
            ]
        },
        {
            "software": {
                "name": "sglang",
                "version": "0.5.11"
            },
            "patches": [
                "0001-use-torch-npu-apply-all-patches-for-profiler.patch"
            ]
        },
        {
            "software": {
                "name": "triton-ascend",
                "version": "3.2.1"
            },
            "patches": [
                "0001-export-cann-extension-vec-ops-from-triton-language.patch"
            ]
        }
    ]
}
```

**关键变化：**
- 移除了 `id`（模型 ID）和 `env` 字段
- 补丁直接与软件版本绑定
- 同一个软件版本可以有多个补丁
- 不同模型需要的补丁都合并到对应软件版本下

### 状态持久化

```json
// patches/.patch_state.json
{
    "environment": {
        "vllm": "0.14.1+empty",
        "vllm-ascend": "0.19.1rc2.dev0+gda421afad.d20260519",
        "sglang": "0.5.11",
        "torch": "2.11.0",
        "torch_npu": "2.11.0"
    },
    "applied_patches": {
        "vllm@0.14.1+empty": {
            "0001-Fix-Qwen3.5-27B-config-on-Ascend.diff": {
                "applied_at": "2026-07-07T10:30:00Z",
                "checksum": "abc123..."
            },
            "0002-Support-hybrid-attention-for-Qwen3.5-27B.diff": {
                "applied_at": "2026-07-07T10:30:01Z",
                "checksum": "def456..."
            }
        },
        "vllm-ascend@0.19.1rc2.dev0+gda421afad.d20260519": {
            "0001-fix-hunyuan-ocr-startup-and-slot-mapping-fallback.patch": {
                "applied_at": "2026-07-07T10:30:02Z",
                "checksum": "ghi789..."
            }
        }
    },
    "last_initialized": "2026-07-07T10:30:02Z"
}
```

### 运行时日志示例

```
[2026-07-07 10:30:00] Initializing ascend-inference environment...
[2026-07-07 10:30:00] Detecting software versions...
[2026-07-07 10:30:01] Detected versions:
  - vllm: 0.14.1+empty
  - vllm-ascend: 0.19.1rc2.dev0+gda421afad.d20260519
  - sglang: 0.5.11
  - torch: 2.11.0
  - torch_npu: 2.11.0
[2026-07-07 10:30:01] Matching patches for detected versions...
[2026-07-07 10:30:01] Found 5 patches to apply
[2026-07-07 10:30:01] Applying patches for vllm@0.14.1+empty...
[2026-07-07 10:30:02]   ✓ 0001-Fix-Qwen3.5-27B-config-on-Ascend.diff
[2026-07-07 10:30:02]   ✓ 0002-Support-hybrid-attention-for-Qwen3.5-27B.diff
[2026-07-07 10:30:03]   ✓ 0003-Skip-MTP-weights-for-Qwen3.5-27B.diff
[2026-07-07 10:30:03]   ✓ 0004-MiniMax-M2-adapt-Ascend-fp8-loading.diff
[2026-07-07 10:30:03] Applying patches for vllm-ascend@0.19.1rc2...
[2026-07-07 10:30:04]   ✓ 0001-fix-hunyuan-ocr-startup-and-slot-mapping-fallback.patch
[2026-07-07 10:30:04] Environment initialization complete:
  - 5 patches applied
  - 0 patches skipped (already applied)
  - 0 patches failed
[2026-07-07 10:30:04] Ready to run models
```

## 启动流程

### 入口点

```python
# ascend/__init__.py

import logging
from pathlib import Path

logger = logging.getLogger(__name__)

# 全局 PatchManager 实例
_patch_manager = None

def _initialize_on_first_run():
    """首次运行时自动初始化环境"""
    global _patch_manager
    
    if _patch_manager is not None:
        return  # 已初始化
    
    patches_dir = Path(__file__).parent / "patches"
    if not patches_dir.exists():
        logger.debug("No patches directory found, skipping initialization")
        return
    
    from ascend.patches.manager import PatchManager
    _patch_manager = PatchManager(patches_dir)
    
    # 检查是否需要初始化
    if not _patch_manager.is_initialized():
        logger.info("First run detected, initializing environment...")
        result = _patch_manager.initialize_environment()
        logger.info(
            f"Environment initialized: "
            f"{result.patches_applied} applied, "
            f"{result.patches_skipped} skipped, "
            f"{result.patches_failed} failed"
        )
    else:
        logger.debug("Environment already initialized")

# 模块导入时自动初始化
_initialize_on_first_run()
```

### 手动初始化（可选）

```python
import ascend
from ascend.patches import PatchManager

# 手动重新初始化（例如：软件版本更新后）
manager = PatchManager(Path("patches"))
result = manager.initialize_environment(force=True)
```

## Layer 2: 错误诊断与自愈（可选）

当模型运行失败时，可以进入自愈模式：

```python
def run_with_self_healing(model_id: str, **kwargs) -> InferenceResult:
    """带自愈能力的模型运行"""
    
    max_retries = 3
    for attempt in range(max_retries):
        try:
            # 运行模型（补丁已在启动时应用）
            result = run_model(model_id, **kwargs)
            return result
            
        except ModelRuntimeError as e:
            # 诊断错误
            diagnosis = diagnose_error(model_id, e.error_log)
            
            # 尝试生成补丁
            patch = generate_patch(model_id, diagnosis)
            
            if patch:
                # 保存补丁到对应软件版本
                save_patch_to_software(diagnosis.software, patch)
                
                # 重新初始化环境
                _patch_manager.initialize_environment(force=True)
                
                # 重试
                continue
            else:
                # 无法自动修复，上报人工介入
                report_unresolvable_error(model_id, diagnosis)
                raise
    
    raise MaxRetriesExceeded(model_id)
```

## 分阶段实现计划

### Phase 1: 基础补丁管理（1-2 周）

**目标：** 实现启动时自动检测软件版本并应用补丁

**任务：**
- [ ] 重构 `meta.json`，移除模型绑定，改为软件版本绑定
- [ ] 实现 `PatchManager` 类
- [ ] 实现软件版本检测（vllm, sglang, torch, torch_npu, cann, transformers, triton-ascend）
- [ ] 实现补丁匹配逻辑（基于软件版本）
- [ ] 实现补丁应用/跳过逻辑
- [ ] 实现补丁状态持久化（`.patch_state.json`）
- [ ] 实现启动时自动初始化（`_initialize_on_first_run()`）
- [ ] 添加运行时日志

**验收标准：**
- ascend-inference 首次导入时自动检测环境
- 能够根据 `meta.json` 为匹配的软件版本应用补丁
- 已应用的补丁不会重复应用
- 版本不匹配时优雅跳过

### Phase 2: 错误诊断（2-3 周）

**目标：** 实现错误捕获和分类

**任务：**
- [ ] 实现 `ErrorDiagnoser` 类
- [ ] 实现错误日志捕获
- [ ] 实现错误分类（API_CHANGED, OPERATOR_MISSING, CONFIG_ERROR, DEPENDENCY_MISSING）
- [ ] 实现错误上下文提取
- [ ] 实现已知模式匹配
- [ ] 实现 API：`diagnose_error()`

**验收标准：**
- 能够捕获模型运行时的错误日志
- 能够正确分类常见错误类型
- 能够提取错误上下文信息

### Phase 3: AI 辅助补丁生成（3-4 周）

**目标：** 实现基于模式库和 AI 的补丁生成

**任务：**
- [ ] 实现 `PatchGenerator` 类
- [ ] 创建错误模式知识库（`error_patterns.json`）
- [ ] 实现补丁模板系统（Jinja2）
- [ ] 实现基于模式的补丁生成
- [ ] 集成 LLM API（可选）
- [ ] 实现补丁验证机制
- [ ] 实现 API：`generate_patch()`

**验收标准：**
- 能够基于已知模式生成补丁
- 能够使用 AI 生成复杂补丁（如果集成 LLM）
- 生成的补丁能够通过验证

### Phase 4: 自愈闭环（2-3 周）

**目标：** 实现完整的自愈流程

**任务：**
- [ ] 实现 `run_with_self_healing()` API
- [ ] 实现自动重试机制
- [ ] 实现补丁持久化（保存到 `patches/`）
- [ ] 实现人工介入上报机制
- [ ] 实现完整的自愈流程集成测试

**验收标准：**
- 模型运行失败时能够自动诊断并生成补丁
- 生成的补丁能够自动应用并重试
- 无法自动修复时能够上报人工介入

## API 设计

```python
# ascend/api.py

# Phase 1
def initialize_environment(force: bool = False) -> InitResult:
    """初始化环境：检测软件版本并应用所有匹配的补丁"""
    pass

def get_environment_info() -> dict[str, str]:
    """获取当前环境的软件版本信息"""
    pass

def get_patch_status() -> PatchStatus:
    """获取补丁应用状态"""
    pass

# Phase 2
def diagnose_error(model_id: str, error_log: str) -> Diagnosis:
    """诊断模型运行错误"""
    pass

# Phase 3
def generate_patch(diagnosis: Diagnosis) -> Optional[Patch]:
    """基于诊断结果生成补丁"""
    pass

# Phase 4
def run_with_self_healing(model_id: str, **kwargs) -> InferenceResult:
    """带自愈能力的模型运行"""
    pass
```

## 关键设计决策

### 1. 补丁与软件版本绑定

**问题：** 为什么补丁要与软件版本绑定，而不是与模型绑定？

**答案：**
- 补丁本质上是针对特定软件版本的修复，不是针对特定模型的
- 同一个补丁可能被多个模型需要（如 vllm 的 API 变更影响所有模型）
- 启动时一次性应用所有补丁，模型运行时不需要关心补丁
- 更符合实际场景：镜像构建时打补丁，运行时直接使用

### 2. 启动时自动初始化

**问题：** 为什么在模块导入时自动初始化，而不是显式调用？

**答案：**
- 简化使用流程，用户不需要手动调用初始化
- 确保补丁在模型运行前已经就绪
- 幂等性保证：已初始化时不会重复执行
- 可选：提供手动初始化 API（`initialize_environment(force=True)`）

### 3. AI 集成方式

**选项：**
- **本地模型** — 使用本地部署的 LLM（如 Qwen、GLM）
- **云端 API** — 使用 OpenAI、Anthropic 等云端 API

**建议：** 优先使用本地模型，避免网络依赖和数据泄露风险。如果本地模型不可用，降级到云端 API。

### 4. 补丁安全性

**问题：** 如何确保生成的补丁不会引入新问题？

**方案：**
- 补丁生成后进行语法检查
- 在隔离环境中测试补丁
- 补丁应用前备份原始文件
- 提供补丁回滚机制

### 5. 补丁版本管理

**问题：** 生成的补丁如何与已有补丁共存？

**方案：**
- 生成的补丁保存到 `patches/generated/{software_name}/` 目录
- 补丁文件名包含时间戳和哈希值
- 更新 `meta.json` 添加新补丁的引用
- 提供补丁清理机制

### 6. 人工审核机制

**问题：** 哪些补丁需要人工确认？

**方案：**
- 基于模式的补丁：自动应用
- AI 生成的补丁：需要人工确认
- 提供审核界面，展示补丁内容和影响范围

## 与 ascend-docker 的关系

ascend-docker 负责构建容器镜像，包含特定版本的软件栈。ascend-inference 的 patch 机制与 ascend-docker 的关系：

1. **ascend-docker** 提供运行环境（软件版本）
2. **ascend-inference** 启动时检测环境版本，自动应用适配补丁
3. 两者通过软件版本松耦合关联
4. ascend-inference 可以独立发版，不受 patches 变更影响
5. ascend-docker 可以独立更新软件版本，ascend-inference 自动适配

## 总结

patch 机制让 ascend-inference 从"静态推理层"进化为"智能自适应推理层"，具备以下能力：

1. **启动时自动初始化** — 检测环境并应用所有匹配的补丁
2. **补丁与软件版本绑定** — 补丁与模型解耦，更符合实际场景
3. **幂等性** — 补丁应用是幂等的，可以安全多次运行
4. **模型无关** — 模型运行时不需要关心补丁
5. **自愈能力** — 模型运行失败时能够主动诊断并生成补丁

这个方案分四个阶段实现，预计总工期 8-12 周。建议从 Phase 1 开始，逐步迭代。
