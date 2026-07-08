"""执行后端：Server 和 Offline 模式。"""

from ascend_inference.backends.base import Backend, InferenceResult
from ascend_inference.backends.offline_backend import OfflineBackend
from ascend_inference.backends.server_backend import ServerBackend

__all__ = ["Backend", "InferenceResult", "OfflineBackend", "ServerBackend"]
