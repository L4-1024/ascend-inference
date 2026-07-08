import torch

from ascend_inference.core.env import is_npu_machine
from ascend_inference.logging import global_logger, setup_global_logger

if global_logger is None:
    setup_global_logger()
    logger = setup_global_logger()
else:
    logger = global_logger

# 通过硬件检测判定是否为昇腾 NPU 环境（不再依赖 MACHINE_TYPE 环境变量）
_IS_NPU_MACHINE = is_npu_machine()

# Apply unified NPU adaptation before any device resolution
if _IS_NPU_MACHINE:
    try:
        import torch_npu  # noqa: F401
    except ImportError:
        logger.warning("[Runtime] torch_npu not found")

    try:
        from ascend_inference.npu_adapter import adapt_to_accelerator_device
        adapt_to_accelerator_device()
    except ImportError:
        logger.warning("[Runtime] npu_adapter not found, skipping NPU adaptation")

# Resolve DEVICE: prefer npu > cuda > cpu
DEVICE = torch.device("cpu")
try:
    if hasattr(torch, 'npu') and torch.npu.is_available():
        DEVICE = torch.device("npu")
    elif torch.cuda.is_available():
        DEVICE = torch.device("cuda")
except Exception:
    logger.warning(
        "[Runtime] Failed to initialize accelerator device, fallback to cpu",
        exc_info=True,
    )

logger.info("[Runtime] NPU machine detected: %s", _IS_NPU_MACHINE)
logger.info("[Runtime] Using device: %s", DEVICE)


def ensure_torchvision_npu_loaded():
    """按需加载 torchvision_npu，用于需要 NPU 加速的视频处理操作"""
    if not _IS_NPU_MACHINE:
        return
    
    try:
        import torchvision_npu  # noqa: F401
        logger.info("[Runtime] torchvision_npu loaded for NPU video processing")
    except Exception:
        logger.warning(
            "[Runtime] Failed to load torchvision_npu for NPU video processing",
            exc_info=True,
        )
