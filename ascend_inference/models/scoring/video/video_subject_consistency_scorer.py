"""Subject consistency scorer using DINO ViT-B/16.

Evaluates temporal subject consistency by computing DINO feature similarity
between consecutive frames and the first frame.

Based on VBench's subject_consistency dimension.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torchvision import transforms

from ascend_inference.logging import global_logger, setup_global_logger

if global_logger is None:
    setup_global_logger()
    logger = setup_global_logger()
else:
    logger = global_logger

from .frame_loader import LoadedFrames
from .runtime import DEVICE
from .video_scorer import VideoScorer

SUBJECT_CONSISTENCY_INIT_RESULT = {
    "subject_consistency": -1.0,
}

_THIRDPARTY_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                               "thirdparty")


def dino_transform(n_px: int):
    return transforms.Compose([
        transforms.Resize(size=n_px, antialias=False),
        transforms.Lambda(lambda x: x.float().div(255.0)),
        transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
    ])


def _remap_dino_state_dict(state_dict: dict) -> dict:
    """将旧版 transformers ViT state_dict 键名映射到 transformers 5.x 命名。

    旧版（HuggingFace facebook/dino-vitb16 pytorch_model.bin）:
        encoder.layer.{N}.attention.attention.{query,key,value}
        encoder.layer.{N}.attention.output.dense
        encoder.layer.{N}.intermediate.dense
        encoder.layer.{N}.{layernorm_before,layernorm_after}
    新版 transformers 5.x:
        layers.{N}.attention.{q,k,v}_proj
        layers.{N}.attention.o_proj
        layers.{N}.mlp.{fc1,fc2}
        layers.{N}.{layernorm_before,layernorm_after}
    embeddings.* / layernorm.* 键名不变。
    """
    attn_map = {"query": "q_proj", "key": "k_proj", "value": "v_proj"}
    remapped = {}
    for k, v in state_dict.items():
        nk = k
        if k.startswith("encoder.layer."):
            parts = k.split(".")
            # encoder.layer.{N}.<rest>
            n = parts[2]
            rest = ".".join(parts[3:])
            if rest.startswith("attention.attention."):
                proj = rest.split(".")[-2]  # query/key/value
                tail = rest.split(".")[-1]  # weight/bias
                nk = f"layers.{n}.attention.{attn_map[proj]}.{tail}"
            elif rest.startswith("attention.output.dense."):
                tail = rest.split(".")[-1]
                nk = f"layers.{n}.attention.o_proj.{tail}"
            elif rest.startswith("intermediate.dense."):
                tail = rest.split(".")[-1]
                nk = f"layers.{n}.mlp.fc1.{tail}"
            elif rest.startswith("output.dense."):
                tail = rest.split(".")[-1]
                nk = f"layers.{n}.mlp.fc2.{tail}"
            elif rest.startswith("layernorm_before."):
                tail = rest.split(".")[-1]
                nk = f"layers.{n}.layernorm_before.{tail}"
            elif rest.startswith("layernorm_after."):
                tail = rest.split(".")[-1]
                nk = f"layers.{n}.layernorm_after.{tail}"
        remapped[nk] = v
    return remapped


class SubjectConsistencyScorer(VideoScorer):
    """Subject consistency scorer using DINO ViT-B/16.
    
    Evaluates how consistent the main subject is across video frames
    by computing DINO feature similarity.
    """

    _model = None

    def __init__(self, weights: dict[str, str]) -> None:
        self._device = DEVICE
        self._weights = weights
        self._check_weights()
        self._ensure_loaded()

    def _check_weights(self) -> None:
        dino_path = self._weights.get("dino_model", "")
        if dino_path and not os.path.exists(dino_path):
            logger.warning(f"DINO model not found: {dino_path}")

    def _ensure_loaded(self) -> None:
        if self.__class__._model is not None:
            return

        try:
            dino_path = self._weights.get("dino_model", "")
            
            if not dino_path or not os.path.exists(dino_path):
                raise FileNotFoundError(
                    f"DINO model weights not found at: {dino_path}. "
                    f"Please download DINO ViT-B/16 weights from "
                    f"https://dl.fbaipublicfiles.com/dino/dino_vitb16_pretrain/dino_vitb16_pretrain.pth"
                )

            # DINO 预训练权重是 state_dict（OrderedDict），需先构建对应架构再加载，
            # 不能直接对 state_dict 调用 .to()。
            # 本仓库的 dino_vitb16_pretrain.pth 来源于 HuggingFace facebook/dino-vitb16
            # 的 pytorch_model.bin，键名为旧版 transformers.ViTModel 格式
            # （encoder.layer.N.attention.attention.query 等），无 pooler/classifier。
            # 当前 transformers 5.x 将 ViT 键名重命名为 layers.N.attention.q_proj 等，
            # 故需重映射后用 ViTModel(add_pooling_layer=False) 加载。
            from transformers import ViTConfig, ViTModel

            config = ViTConfig(
                hidden_size=768,
                num_hidden_layers=12,
                num_attention_heads=12,
                intermediate_size=3072,
                image_size=224,
                patch_size=16,
            )
            self.__class__._model = ViTModel(config, add_pooling_layer=False)

            state_dict = torch.load(dino_path, map_location="cpu")
            state_dict = _remap_dino_state_dict(state_dict)
            self.__class__._model.load_state_dict(state_dict, strict=True)

            self.__class__._model = self.__class__._model.to(self._device).eval()
            logger.info(f"DINO ViT-B/16 loaded on {self._device}")
            
        except Exception as e:
            logger.error(f"Failed to load DINO model: {e}")
            raise

    def _predict_scores(self, loaded_frames: LoadedFrames) -> float:
        """Compute subject consistency score."""
        assert self.__class__._model is not None
        
        frames_tensor = loaded_frames.as_float_tensor(device=self._device)
        transform = dino_transform(224)
        frames_tensor = transform(frames_tensor)
        
        sim = 0.0
        cnt = 0
        
        with torch.no_grad():
            first_image_features = None
            former_image_features = None
            
            for i in range(frames_tensor.shape[0]):
                image = frames_tensor[i].unsqueeze(0)
                # ViTModel 返回 BaseModelOutputWithPooling，取 CLS token (last_hidden_state[:,0])
                # interpolate_pos_encoding=True 以兼容 Resize(224) 保持长宽比的非方形输入
                image_features = self.__class__._model(
                    image, interpolate_pos_encoding=True
                ).last_hidden_state[:, 0]
                image_features = F.normalize(image_features, dim=-1, p=2)
                
                if i == 0:
                    first_image_features = image_features
                else:
                    sim_pre = max(0.0, F.cosine_similarity(former_image_features, image_features).item())
                    sim_fir = max(0.0, F.cosine_similarity(first_image_features, image_features).item())
                    cur_sim = (sim_pre + sim_fir) / 2
                    sim += cur_sim
                    cnt += 1
                
                former_image_features = image_features
        
        return sim / cnt if cnt > 0 else 0.0

    def score_frames(self, loaded_frames: LoadedFrames) -> dict[str, Any]:
        if loaded_frames.is_empty():
            return dict(SUBJECT_CONSISTENCY_INIT_RESULT)
        
        try:
            score = self._predict_scores(loaded_frames)
            return {"subject_consistency": round(score, 4)}
        except Exception as e:
            logger.error(f"Subject consistency scoring failed: {e}")
            import traceback
            logger.error(traceback.format_exc())
            return dict(SUBJECT_CONSISTENCY_INIT_RESULT)
