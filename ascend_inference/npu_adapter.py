"""Unified NPU adapter for CUDA→NPU transparent redirection.

On 昇腾 NPU machines (detected via hardware, see core.env.is_npu_machine),
this module monkey-patches torch so that code calling .cuda(), .to("cuda"),
or torch.device("cuda") transparently uses NPU. This avoids per-model NPU
adaptation for third-party code.
"""
import torch

from ascend_inference.core.env import is_npu_machine

_patched = False


def _replace_cuda_in_args(args, kwargs):
    """Replace 'cuda' device references with 'npu' in function arguments."""
    new_args = []
    for arg in args:
        if isinstance(arg, str) and arg.startswith("cuda"):
            arg = arg.replace("cuda", "npu")
        elif isinstance(arg, torch.device) and arg.type == "cuda":
            idx = arg.index if arg.index is not None else 0
            arg = torch.device(f"npu:{idx}")
        new_args.append(arg)

    new_kwargs = {}
    for key, val in kwargs.items():
        if isinstance(val, str) and val.startswith("cuda"):
            val = val.replace("cuda", "npu")
        elif isinstance(val, torch.device) and val.type == "cuda":
            idx = val.index if val.index is not None else 0
            val = torch.device(f"npu:{idx}")
        new_kwargs[key] = val

    return tuple(new_args), new_kwargs


def _patch_tensor_cuda():
    """Redirect torch.Tensor.cuda() → torch.Tensor.npu()."""
    _original_tensor_cuda = torch.Tensor.cuda

    def _tensor_npu(self, device=None, non_blocking=False):
        if device is None:
            return self.to("npu", non_blocking=non_blocking)
        if isinstance(device, int):
            return self.to(f"npu:{device}", non_blocking=non_blocking)
        if isinstance(device, (str, torch.device)):
            dev = torch.device(device)
            if dev.type == "cuda":
                npu_idx = dev.index if dev.index is not None else 0
                return self.to(f"npu:{npu_idx}", non_blocking=non_blocking)
            return self.to(device, non_blocking=non_blocking)
        return self.to("npu", non_blocking=non_blocking)

    torch.Tensor.cuda = _tensor_npu


def _patch_module_cuda():
    """Redirect torch.nn.Module.cuda() → torch.nn.Module.npu()."""
    _original_module_cuda = torch.nn.Module.cuda

    def _module_npu(self, device=None):
        if device is None:
            return self.to("npu")
        if isinstance(device, int):
            return self.to(f"npu:{device}")
        if isinstance(device, (str, torch.device)):
            dev = torch.device(device)
            if dev.type == "cuda":
                npu_idx = dev.index if dev.index is not None else 0
                return self.to(f"npu:{npu_idx}")
            return self.to(device)
        return self.to("npu")

    torch.nn.Module.cuda = _module_npu


def _patch_module_to():
    """Patch torch.nn.Module.to() to intercept 'cuda' device strings."""
    _original_module_to = torch.nn.Module.to

    def _patched_to(self, *args, **kwargs):
        new_args, new_kwargs = _replace_cuda_in_args(args, kwargs)
        return _original_module_to(self, *new_args, **new_kwargs)

    torch.nn.Module.to = _patched_to


def _patch_tensor_to():
    """Patch torch.Tensor.to() to intercept 'cuda' device strings."""
    _original_tensor_to = torch.Tensor.to

    def _patched_to(self, *args, **kwargs):
        new_args, new_kwargs = _replace_cuda_in_args(args, kwargs)
        return _original_tensor_to(self, *new_args, **new_kwargs)

    torch.Tensor.to = _patched_to


def _patch_torch_load():
    """Patch torch.load() to intercept map_location='cuda'."""
    _original_torch_load = torch.load

    def _patched_load(*args, **kwargs):
        new_args, new_kwargs = _replace_cuda_in_args(args, kwargs)
        return _original_torch_load(*new_args, **new_kwargs)

    torch.load = _patched_load


def adapt_to_accelerator_device():
    """Apply all CUDA→NPU patches. Safe to call multiple times."""
    global _patched
    if _patched:
        return
    if not is_npu_machine():
        return
    if not hasattr(torch, 'npu') or not torch.npu.is_available():
        return

    _patch_tensor_cuda()
    _patch_module_cuda()
    _patch_module_to()
    _patch_tensor_to()
    _patch_torch_load()
    _patched = True


def resolve_device(fallback: str = "cpu") -> torch.device:
    """Return the appropriate accelerator device.

    On NPU machines returns torch.device('npu').
    On CUDA machines returns torch.device('cuda').
    Otherwise returns the fallback device.
    """
    if is_npu_machine() and hasattr(torch, 'npu') and torch.npu.is_available():
        return torch.device("npu")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device(fallback)
