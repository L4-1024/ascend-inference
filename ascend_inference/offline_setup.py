"""Centralized offline mode setup for all scorers.

This module ensures that:
1. HuggingFace Hub operates in offline mode (no network calls)
2. Transformers library operates in offline mode
3. NumPy safe globals are registered for PyTorch 2.6+ compatibility

Import this module at the top of any scorer that loads models from HuggingFace
or uses torch.load with numpy-containing checkpoints.
"""
from __future__ import annotations

import os
import warnings

# ---------------------------------------------------------------------------
# 1. Force HuggingFace Hub offline — prevents ALL network calls for model
#    loading. Models must be pre-cached in HF_HOME (default: ~/.cache/huggingface)
# ---------------------------------------------------------------------------
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["DATASETS_OFFLINE"] = "1"

# ---------------------------------------------------------------------------
# 2. Register numpy safe globals for PyTorch 2.6+ (weights_only=True default)
#    Many checkpoints (e.g. CLAP) contain numpy scalar objects that are
#    blocked by default in the new safe loading mode.
#    The error: "Unsupported global: GLOBAL numpy.core.multiarray.scalar"
# ---------------------------------------------------------------------------
try:
    import numpy as np
    import torch

    if hasattr(torch, "serialization") and hasattr(torch.serialization, "add_safe_globals"):
        _numpy_safe_globals = []

        # numpy 2.x: numpy._core.multiarray.scalar (new path)
        try:
            _numpy_safe_globals.append(np._core.multiarray.scalar)
        except AttributeError:
            pass

        # numpy 2.x compat: numpy.core.multiarray.scalar (old path, still resolves)
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", DeprecationWarning)
                _numpy_safe_globals.append(np.core.multiarray.scalar)
        except AttributeError:
            pass

        # numpy scalar types that may appear in checkpoints
        for _np_type in [np.float32, np.float64, np.int32, np.int64,
                         np.float16, np.int16, np.int8, np.uint8]:
            _numpy_safe_globals.append(_np_type)

        # Deduplicate
        _numpy_safe_globals = list(set(_numpy_safe_globals))

        if _numpy_safe_globals:
            torch.serialization.add_safe_globals(_numpy_safe_globals)
except Exception as e:
    print(f"警告: 设置 numpy safe globals 失败: {e}")

# ---------------------------------------------------------------------------
# 3. Monkey-patch transformers to enforce local_files_only=True
#    This prevents any HEAD requests to HuggingFace Hub even when
#    HF_HUB_OFFLINE is not respected by some code paths.
# ---------------------------------------------------------------------------
try:
    import transformers

    _patched_models = set()

    def _patch_pretrained_method(cls, method_name="from_pretrained"):
        """Patch a class method to force local_files_only=True."""
        original = getattr(cls, method_name, None)
        if original is None or hasattr(original, '_offline_patched'):
            return

        @classmethod
        def patched_method(klass, *args, **kwargs):
            kwargs.setdefault('local_files_only', True)
            return original.__func__(klass, *args, **kwargs)

        patched_method._offline_patched = True
        setattr(cls, method_name, patched_method)

    # Patch common model/tokenizer classes
    for cls_name in ['AutoModel', 'AutoTokenizer', 'AutoConfig',
                     'AutoModelForCausalLM', 'AutoModelForSequenceClassification',
                     'AutoProcessor', 'AutoFeatureExtractor']:
        cls = getattr(transformers, cls_name, None)
        if cls is not None:
            _patch_pretrained_method(cls)
            _patched_models.add(cls_name)

except Exception as e:
    print(f"警告: patch transformers 离线模式失败: {e}")
