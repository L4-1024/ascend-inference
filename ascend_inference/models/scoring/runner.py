"""统一评测打分入口。

支持 14 种视频评分器、7 种音频评分器、2 种音视频同步评分器、奖励模型评分器。

用法：
  python -m ascend_inference.models.scoring.runner \\
    --scorer aesthetic \\
    --input_file /path/to/video.mp4 \\
    --output /path/to/result.json \\
    --weights '{"predictor":"/path/...","siglip":"/path/..."}'
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
from typing import Any

logger = logging.getLogger(__name__)


# 视频评分器映射
VIDEO_SCORERS = {
    "aesthetic": "ascend_inference.models.scoring.video.video_aesthetic_scorer",
    "image_quality": "ascend_inference.models.scoring.video.video_image_quality_scorer",
    "natural": "ascend_inference.models.scoring.video.video_natural_scorer",
    "motion": "ascend_inference.models.scoring.video.video_motion_scorer",
    "watermark": "ascend_inference.models.scoring.video.video_watermark_scorer",
    "scene_detect": "ascend_inference.models.scoring.video.video_scene_detect_scorer",
    "dover": "ascend_inference.models.scoring.video.video_dover_scorer",
    "facial_consistency": "ascend_inference.models.scoring.video.video_facial_consistency_scorer",
    "subject_consistency": "ascend_inference.models.scoring.video.video_subject_consistency_scorer",
    "text_video_alignment": "ascend_inference.models.scoring.video.video_text_alignment_scorer",
    "imaging_quality_musiq": "ascend_inference.models.scoring.video.video_imaging_quality_musiq_scorer",
    "human_action": "ascend_inference.models.scoring.video.video_human_action_scorer",
    "dynamic_degree": "ascend_inference.models.scoring.video.video_dynamic_degree_scorer",
    "scene_classification": "ascend_inference.models.scoring.video.video_scene_classification_scorer",
}

# 音频评分器映射
AUDIO_SCORERS = {
    "utmos": "ascend_inference.models.scoring.audio.utmos_scorer",
    "audio_quality": "ascend_inference.models.scoring.audio.audio_quality_scorer",
    "dnsmos": "ascend_inference.models.scoring.audio.dnsmos_scorer",
    "audiobox_aesthetic": "ascend_inference.models.scoring.audio.audiobox_aesthetic_scorer",
    "speechscorer": "ascend_inference.models.scoring.audio.speechscorer",
    "emotion2vec": "ascend_inference.models.scoring.audio.emotion2vec_scorer",
}

# 音视频同步评分器映射
AV_SYNC_SCORERS = {
    "av_sync": "ascend_inference.models.scoring.av_sync.av_sync_scorer",
    "lip_sync": "ascend_inference.models.scoring.av_sync.lip_sync_scorer",
}

# 奖励模型评分器映射
REWARD_SCORERS = {
    "video_reward": "ascend_inference.models.scoring.reward.video_reward_scorer",
}


def parse_weights(weights) -> dict[str, str]:
    """解析 weights 参数，支持 dict、JSON 字符串或目录路径。"""
    if not weights:
        raise ValueError("weights 参数不能为空")

    # 如果已经是 dict，直接返回
    if isinstance(weights, dict):
        return weights

    weights_str = str(weights).strip()
    if weights_str.startswith("{"):
        try:
            return json.loads(weights_str)
        except json.JSONDecodeError as e:
            raise ValueError(f"Invalid JSON in weights: {e}")
    else:
        return {"_dir": weights_str}


def run_scorer(
    scorer_name: str,
    input_file: str,
    output: str,
    weights: dict[str, str] | str,
    **kwargs: Any,
) -> dict[str, Any]:
    """运行指定的评分器。

    Args:
        scorer_name: 评分器名称。
        input_file: 输入文件路径。
        output: 输出 JSON 文件路径。
        weights: 权重路径。
        **kwargs: 额外参数。

    Returns:
        评分结果字典。
    """
    import importlib

    # 查找评分器模块
    all_scorers = {**VIDEO_SCORERS, **AUDIO_SCORERS, **AV_SYNC_SCORERS, **REWARD_SCORERS}
    if scorer_name not in all_scorers:
        raise ValueError(f"未知的评分器: {scorer_name}。支持的评分器: {list(all_scorers.keys())}")

    module_path = all_scorers[scorer_name]
    logger.info(f"加载评分器模块: {module_path}")

    try:
        module = importlib.import_module(module_path)
    except ImportError as e:
        raise ImportError(f"无法导入评分器模块 {module_path}: {e}")

    # 查找评分器类或函数
    # 尝试常见的类名模式，跳过抽象类
    import inspect
    scorer_class = None
    for attr_name in dir(module):
        attr = getattr(module, attr_name)
        if isinstance(attr, type) and "scorer" in attr_name.lower() and attr_name != "ScorerBase":
            # 跳过抽象类
            if inspect.isabstract(attr):
                continue
            scorer_class = attr
            break

    if scorer_class is None:
        raise AttributeError(f"模块 {module_path} 中没有找到评分器类")

    # 实例化并执行
    import inspect
    sig = inspect.signature(scorer_class.__init__)
    if 'weights' in sig.parameters:
        scorer = scorer_class(weights=weights)
    else:
        scorer = scorer_class()
    start_time = time.time()

    try:
        result = scorer.score(input_file, weights, **kwargs)
        result.setdefault("success", True)
        result["scorer"] = scorer_name
        result["inference_time_sec"] = round(time.time() - start_time, 3)
    except Exception as e:
        logger.error(f"评分失败: {e}", exc_info=True)
        result = {
            "success": False,
            "scorer": scorer_name,
            "error": str(e),
            "inference_time_sec": round(time.time() - start_time, 3),
        }

    # 保存结果
    os.makedirs(os.path.dirname(os.path.abspath(output)), exist_ok=True)
    with open(output, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)

    logger.info(f"评分结果已保存: {output}")
    return result


def main():
    parser = argparse.ArgumentParser(description="统一评测打分入口")
    parser.add_argument("--scorer", type=str, required=True, help="评分器名称")
    parser.add_argument("--input_file", type=str, required=True, help="输入文件路径")
    parser.add_argument("--output", type=str, required=True, help="输出 JSON 文件路径")
    parser.add_argument("--weights", type=str, required=True, help="权重路径 (JSON 字符串或目录)")

    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s")

    weights = parse_weights(args.weights)
    result = run_scorer(args.scorer, args.input_file, args.output, weights)

    if result.get("success"):
        print(json.dumps(result, indent=2, ensure_ascii=False))
        sys.exit(0)
    else:
        print(f"评分失败: {result.get('error')}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()


def infer(
    model_path: str,
    output: str,
    scorer: str = "",
    input_file: str = "",
    weights: str = "",
    **kwargs: Any,
) -> str:
    """执行评测打分推理。

    Args:
        model_path: 模型权重路径（未使用，评分器通过 weights 参数指定）。
        output: 输出 JSON 文件路径。
        scorer: 评分器名称。
        input_file: 输入文件路径。
        weights: 权重路径（JSON 字符串或目录）。
        **kwargs: 额外参数。

    Returns:
        输出文件路径。
    """
    if not scorer:
        raise ValueError("scorer 参数不能为空")
    if not input_file:
        raise ValueError("input_file 参数不能为空")
    if not weights:
        raise ValueError("weights 参数不能为空")

    weights_dict = parse_weights(weights)
    result = run_scorer(scorer, input_file, output, weights_dict, **kwargs)

    if result.get("success"):
        print(json.dumps(result, indent=2, ensure_ascii=False))
    else:
        print(f"评分失败: {result.get('error')}", file=sys.stderr)

    return output
