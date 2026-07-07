"""执行后端：Server 和 Native 模式。"""

from ascend_inference.backends.base import Backend, InferenceResult
from ascend_inference.backends.native_backend import NativeBackend
from ascend_inference.backends.server_backend import ServerBackend

__all__ = ["Backend", "InferenceResult", "NativeBackend", "ServerBackend"]
