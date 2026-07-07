from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch.hub import set_dir as set_torch_hub_dir

from ascend_inference.logging import global_logger, setup_global_logger

if global_logger is None:
    setup_global_logger()
    logger = setup_global_logger()
else:
    logger = global_logger

from .frame_loader import LoadedFrames
from .runtime import DEVICE
from .video_scorer import VideoScorer

LIQE_QUALITY_LABELS = ["bad", "poor", "fair", "good", "perfect"]
LIQE_SCENE_LABELS = [
    "animal", "cityscape", "human", "indoor", "landscape",
    "night", "plant", "still_life", "others",
]
LIQE_DIST_LABELS = [
    "jpeg2000 compression", "jpeg compression", "noise", "blur",
    "color", "contrast", "overexposure", "underexposure",
    "spatial", "quantization", "other",
]

IMAGE_QUALITY_INIT_RESULT = {
    "score_blur_list": [],
    "score_blur_mean": -1.0,
    "score_blur_std": -1.0,
    "score_blur_min": -1.0,
    "score_blur_max": -1.0,
    "score_dark_list": [],
    "score_dark_mean": -1.0,
    "score_dark_std": -1.0,
    "score_dark_min": -1.0,
    "score_dark_max": -1.0,
    "score_overexposure_list": [],
    "score_overexposure_mean": -1.0,
    "score_overexposure_std": -1.0,
    "score_overexposure_min": -1.0,
    "score_overexposure_max": -1.0,
}


class ImageQualityScorer(VideoScorer):
    _metric = None
    _liqe_model = None
    _pyiqa_clip_load_patched = False

    def __init__(self, weights: dict[str, str]) -> None:
        self._clip_path = Path(weights["clip"]).expanduser()
        self._liqe_weights_path = Path(weights["liqe"]).expanduser()
        self._text_feat_path = Path(weights["text_feat"]).expanduser()
        self._check_model_weight()
        self._ensure_loaded()

    def _check_model_weight(self) -> None:
        if not self._clip_path.is_file():
            raise FileNotFoundError(f"Image quality CLIP weight not found: {self._clip_path}")
        if not self._text_feat_path.is_file():
            raise FileNotFoundError(f"Image quality text feature cache not found: {self._text_feat_path}")
        if not self._liqe_weights_path.is_file():
            raise FileNotFoundError(f"Image quality LIQE weight not found: {self._liqe_weights_path}")

        model_weights_dir = str(self._clip_path.parent.parent)
        set_torch_hub_dir(model_weights_dir)
        os.environ["TORCH_HOME"] = model_weights_dir
        os.environ["IMAGE_QUALITY_CLIP_PATH"] = str(self._clip_path)
        os.environ["IMAGE_QUALITY_LIQE_TEXT_FEAT_PATH"] = str(self._text_feat_path)

        import pyiqa.archs.clip_model as pyiqa_clip_model
        import pyiqa.archs.liqe_arch as pyiqa_liqe_arch
        import pyiqa.utils.download_util as pyiqa_download_util

        pyiqa_download_util.DEFAULT_CACHE_DIR = str(self._text_feat_path.parent)
        pyiqa_liqe_arch.DEFAULT_CACHE_DIR = str(self._text_feat_path.parent)
        self._patch_pyiqa_clip_load(pyiqa_clip_model, pyiqa_liqe_arch)

    def _patch_pyiqa_clip_load(self, pyiqa_clip_model: Any, pyiqa_liqe_arch: Any) -> None:
        if self.__class__._pyiqa_clip_load_patched:
            return

        original_load = pyiqa_clip_model.load

        def _load_local_first(
            name: str,
            device: str | torch.device = "cpu",
            jit: bool = False,
            download_root: str | None = None,
        ):
            if name == "ViT-B/32":
                return original_load(
                    str(self._clip_path),
                    device=device,
                    jit=jit,
                    download_root=download_root,
                )
            return original_load(name, device=device, jit=jit, download_root=download_root)

        pyiqa_clip_model.load = _load_local_first
        pyiqa_liqe_arch.load = _load_local_first
        self.__class__._pyiqa_clip_load_patched = True

    def _ensure_loaded(self) -> None:
        if self.__class__._liqe_model is not None:
            return

        import pyiqa

        metric = pyiqa.create_metric(
            "liqe_mix",
            device=DEVICE,
            pretrained_model_path=str(self._liqe_weights_path),
        )
        liqe_model = metric.net
        liqe_model.eval()

        self.__class__._metric = metric
        self.__class__._liqe_model = liqe_model

    def _liqe_dist_probs(self, model: Any, x: torch.Tensor) -> torch.Tensor:
        bs = x.size(0)
        h, w = x.size(2), x.size(3)
        assert h >= 224 and w >= 224, "Image short side must be >= 224"

        x = (x - model.default_mean.to(x)) / model.default_std.to(x)
        x = (
            x.unfold(2, 224, model.step)
            .unfold(3, 224, model.step)
            .permute(0, 2, 3, 1, 4, 5)
            .reshape(bs, -1, 3, 224, 224)
        )

        num_patch = min(x.size(1), model.num_patch)
        if model.training:
            sel = torch.randint(low=0, high=x.size(1), size=(num_patch,))
        else:
            sel_step = max(1, x.size(1) // num_patch)
            sel = torch.arange(num_patch) * sel_step
        x = x[:, sel.long(), ...]

        text_features = model.text_features.to(x)
        x_flat = x.reshape(bs * num_patch, 3, 224, 224)
        image_features = model.clip_model.encode_image(x_flat, pos_embedding=True)
        image_features = image_features / image_features.norm(dim=1, keepdim=True)

        logit_scale = model.clip_model.logit_scale.exp()
        logits = logit_scale * image_features @ text_features.t()
        logits = logits.view(bs, num_patch, -1).mean(1)
        logits = F.softmax(logits, dim=1)

        nq = len(LIQE_QUALITY_LABELS)
        ns = len(LIQE_SCENE_LABELS)
        nd = len(LIQE_DIST_LABELS)
        logits = logits.view(bs, nq, ns, nd)
        return logits.sum(2).sum(1)

    def score_frames(self, loaded_frames: LoadedFrames) -> dict[str, Any]:
        image_rgb_batch = loaded_frames.as_uint8_chw_tensor(device=DEVICE).float() / 255.0
        with torch.no_grad():
            dist_probs_batch = self._liqe_dist_probs(
                self._liqe_model,
                image_rgb_batch,
            ).cpu()
        dist_probs_list = [dist_probs_batch[idx] for idx in range(dist_probs_batch.shape[0])]

        result: dict[str, Any] = {}
        for dist_type in ("blur", "underexposure", "overexposure"):
            scores = [
                float(dist_probs[LIQE_DIST_LABELS.index(dist_type)].item())
                for dist_probs in dist_probs_list
            ]
            final_type = "dark" if dist_type == "underexposure" else dist_type
            result.update(
                {
                    f"score_{final_type}_list": scores,
                    f"score_{final_type}_mean": float(np.mean(scores)),
                    f"score_{final_type}_min": float(np.min(scores)),
                    f"score_{final_type}_max": float(np.max(scores)),
                    f"score_{final_type}_std": float(np.std(scores)),
                }
            )
        return result
