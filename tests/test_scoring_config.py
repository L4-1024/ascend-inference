"""scoring 配置相关测试：weights 相对路径解析 + checker scoring 分支。"""
import json
import os

import pytest


# ── checker: scoring 域走 weights 检查而非 model_path ──────────────────────

def test_checker_scoring_checks_weights_present(tmp_path, monkeypatch):
    """weights 存在时 checker 报“评分权重”为 True，且不检查 model_path。"""
    from ascend_inference.core import checker

    # 准备 media_eval_models 目录与权重文件
    media_root = tmp_path / "media"
    (media_root / "video-evaluation" / "dover").mkdir(parents=True)
    (media_root / "video-evaluation" / "dover" / "model.pt").write_bytes(b"x")
    monkeypatch.setenv("GLOBAL_MEDIA_EVAL_MODELS", str(media_root))

    config = {
        "default_args": {
            "scorer": "dover",
            "input_file": "assets/videos/sample.mp4",
            "weights": {"dover_weights": "video-evaluation/dover"},
        },
        "model_id": "teowu/DOVER",
    }
    result = checker.check_single_model(
        model_name="video-dover",
        config_ref="configs.torch.scoring.video-dover",
        domain="scoring",
        model_id="teowu/DOVER",
        model_dir=str(tmp_path / "models"),
        config=config,
    )
    names = {it.name: it for it in result.items}
    # 不应出现 “权重目录” 这一项（scoring 跳过 model_path 检查）
    assert "权重目录" not in names, f"scoring 不应检查权重目录: {names}"
    assert names["评分权重"].passed is True
    assert names["评分器"].passed is True


def test_checker_scoring_weights_missing(tmp_path, monkeypatch):
    """weights 不存在时 checker 报“评分权重”为 False。"""
    from ascend_inference.core import checker

    media_root = tmp_path / "media"
    media_root.mkdir()
    monkeypatch.setenv("GLOBAL_MEDIA_EVAL_MODELS", str(media_root))

    config = {
        "default_args": {
            "scorer": "motion",
            "input_file": "assets/videos/sample.mp4",
            "weights": {"checkpoint_dir": "video-evaluation/motion_model"},
        },
        "model_id": "sea-raft-s",
    }
    result = checker.check_single_model(
        model_name="video-motion",
        config_ref="configs.torch.scoring.video-motion",
        domain="scoring",
        model_id="sea-raft-s",
        model_dir=str(tmp_path / "models"),
        config=config,
    )
    names = {it.name: it for it in result.items}
    assert "权重目录" not in names
    assert names["评分权重"].passed is False


def test_checker_scoring_str_weights(tmp_path, monkeypatch):
    """weights 为字符串（emotion2vec）时也能解析检查。"""
    from ascend_inference.core import checker

    media_root = tmp_path / "media"
    (media_root / "iic" / "emotion2vec_base_finetuned").mkdir(parents=True)
    (media_root / "iic" / "emotion2vec_base_finetuned" / "config.json").write_text("{}")
    monkeypatch.setenv("GLOBAL_MEDIA_EVAL_MODELS", str(media_root))

    config = {
        "default_args": {
            "scorer": "emotion2vec",
            "input_file": "assets/audio/zh.mp3",
            "weights": "iic/emotion2vec_base_finetuned",
        },
        "model_id": "iic/emotion2vec_base_finetuned",
    }
    result = checker.check_single_model(
        model_name="emotion2vec",
        config_ref="configs.torch.scoring.emotion2vec",
        domain="scoring",
        model_id="iic/emotion2vec_base_finetuned",
        model_dir=str(tmp_path / "models"),
        config=config,
    )
    names = {it.name: it for it in result.items}
    assert names["评分权重"].passed is True


# ── 全部 scoring 配置可被加载且字段齐全 ─────────────────────────────────

def test_all_scoring_configs_wellformed():
    import ascend_inference as ai
    refs = [r for r in ai.list_configs(engine='torch') if r.startswith('configs.torch.scoring.')]
    assert len(refs) >= 16
    for r in refs:
        cfg = json.load(open(ai.get_config_path(r)))
        assert cfg["entry"] == "ascend_inference.models.scoring.runner"
        da = cfg["default_args"]
        assert da.get("scorer"), f"{r} 缺 scorer"
        assert da.get("input_file"), f"{r} 缺 input_file"
        assert da.get("weights"), f"{r} 缺 weights"


# ── _run_offline_mode: weights 相对路径按 media_eval_models 解析 ──────────

def test_run_offline_mode_resolves_scoring_weights(tmp_path, monkeypatch):
    """走 _run_offline_mode 时，scoring 的 weights 相对路径应被解析为
    media_eval_models 下的绝对路径，并随 inputs 传入 backend。"""
    import ascend_inference as ai
    from ascend_inference import __main__ as run
    from ascend_inference.core.io import get_schema_for_domain, OutputMode
    from ascend_inference.backends.base import InferenceResult

    # media_eval_models 下放一个权重文件
    media_root = tmp_path / "media"
    dover_dir = media_root / "video-evaluation" / "dover"
    dover_dir.mkdir(parents=True)
    (dover_dir / "model.pt").write_bytes(b"x")
    monkeypatch.setenv("GLOBAL_MEDIA_EVAL_MODELS", str(media_root))
    monkeypatch.setenv("GLOBAL_OUTPUTS", str(tmp_path / "outputs"))

    captured = {}

    class FakeBackend:
        def execute(self, spec, inputs):
            captured["weights"] = inputs.get("weights")
            return InferenceResult(
                mode=OutputMode.JSON, data=None, success=True, execution_time_sec=0.0
            )

    monkeypatch.setattr(
        "ascend_inference.backends.offline_backend.OfflineBackend", FakeBackend
    )

    model = ai.get_model_info("configs.torch.scoring.video-dover")
    input_schema, output_schema = get_schema_for_domain("scoring")
    run._run_offline_mode(model, "/nonexistent/model_path", input_schema, output_schema, {})

    weights = captured["weights"]
    assert isinstance(weights, dict)
    resolved = weights["dover_weights"]
    assert os.path.isabs(resolved), f"weights 未解析为绝对路径: {resolved}"
    assert resolved.startswith(str(media_root)), f"weights 未按 media_eval_models 解析: {resolved}"

