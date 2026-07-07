#!/bin/bash
# 应用 CANN TBE Knowledge Bank Manager 关闭时序竞争修复补丁

set -e

PATCH_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CANN_BASE="/usr/local/Ascend/cann-9.0.0/python/site-packages/tbe/common/repository_manager"

echo "=== 应用 CANN TBE KB Manager 关闭时序竞争修复 ==="
echo "Patch 目录: $PATCH_DIR"
echo "CANN 路径: $CANN_BASE"
echo ""

# 检查 patch 文件
if [[ ! -f "$PATCH_DIR/0001-fix-base-manager-close-connection-refused.patch" ]]; then
    echo "❌ 错误: 找不到 patch 文件 0001-fix-base-manager-close-connection-refused.patch"
    exit 1
fi

if [[ ! -f "$PATCH_DIR/0002-fix-global-mgr-run-eof-error.patch" ]]; then
    echo "❌ 错误: 找不到 patch 文件 0002-fix-global-mgr-run-eof-error.patch"
    exit 1
fi

# 应用 patch 1
echo ">>> 应用 patch 1: base_manager.py"
cd "$CANN_BASE"
patch -p1 < "$PATCH_DIR/0001-fix-base-manager-close-connection-refused.patch"
echo "✅ patch 1 应用成功"
echo ""

# 应用 patch 2
echo ">>> 应用 patch 2: multiprocess_util.py"
patch -p1 < "$PATCH_DIR/0002-fix-global-mgr-run-eof-error.patch"
echo "✅ patch 2 应用成功"
echo ""

# 清除 Python 字节码缓存
echo ">>> 清除 Python 字节码缓存"
find "$CANN_BASE" -name "*.pyc" -delete 2>/dev/null || true
find "$CANN_BASE" -name "__pycache__" -type d -exec rm -rf {} + 2>/dev/null || true
echo "✅ 缓存已清除"
echo ""

echo "=== 所有补丁应用成功 ==="
echo ""
echo "验证方法："
echo "  1. 运行 HunyuanOCR 测试"
echo "  2. 检查日志中是否还有 Exception/Error 堆栈"
