"""视频评分器模块。"""

from ascend_inference.models.scoring.runner import run_scorer


def infer(input_file: str, output: str, scorer: str, weights: dict | str, **kwargs):
    """视频评分统一入口。"""
    return run_scorer(scorer, input_file, output, weights, **kwargs)
