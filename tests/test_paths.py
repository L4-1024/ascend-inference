from ascend_inference.core.paths import GlobalConfig, get_global_config


def test_global_config_dataclass_fields():
    cfg = GlobalConfig(models="m", outputs="o", media_eval_models="me")
    assert cfg.models == "m"
    assert cfg.outputs == "o"
    assert cfg.media_eval_models == "me"
    # media_eval_models 默认空
    assert GlobalConfig(models="m", outputs="o").media_eval_models == ""


def test_get_global_config_reads_file_defaults(monkeypatch):
    monkeypatch.delenv("GLOBAL_MODELS", raising=False)
    monkeypatch.delenv("GLOBAL_OUTPUTS", raising=False)
    monkeypatch.delenv("GLOBAL_MEDIA_EVAL_MODELS", raising=False)
    monkeypatch.delenv("MODEL_DIR", raising=False)
    monkeypatch.delenv("ASCEND_MODEL_DIR", raising=False)
    cfg = get_global_config()
    # configs/global.json 中的默认值
    assert cfg.models == "/data/models"
    assert cfg.outputs == "/data/outputs"


def test_env_override_global_models_and_model_dir(monkeypatch):
    monkeypatch.delenv("MODEL_DIR", raising=False)  # GLOBAL_MODELS 优先于 MODEL_DIR
    monkeypatch.delenv("ASCEND_MODEL_DIR", raising=False)
    monkeypatch.setenv("GLOBAL_MODELS", "/from/global/env")
    cfg = get_global_config()
    assert cfg.models == "/from/global/env"


def test_model_dir_env_overrides_models(monkeypatch):
    monkeypatch.delenv("GLOBAL_MODELS", raising=False)
    monkeypatch.delenv("ASCEND_MODEL_DIR", raising=False)
    monkeypatch.setenv("MODEL_DIR", "/from/model_dir")
    cfg = get_global_config()
    assert cfg.models == "/from/model_dir"


def test_ascend_model_dir_legacy_fallback(monkeypatch):
    monkeypatch.delenv("GLOBAL_MODELS", raising=False)
    monkeypatch.delenv("MODEL_DIR", raising=False)
    monkeypatch.setenv("ASCEND_MODEL_DIR", "/from/ascend_model_dir")
    cfg = get_global_config()
    assert cfg.models == "/from/ascend_model_dir"


def test_media_eval_fallback_when_missing(monkeypatch, tmp_path):
    # models 指向一个真实目录，其下放 video-audio-models 子目录
    models_dir = tmp_path / "models"
    (models_dir / "video-audio-models").mkdir(parents=True)
    monkeypatch.delenv("MODEL_DIR", raising=False)
    monkeypatch.delenv("ASCEND_MODEL_DIR", raising=False)
    monkeypatch.setenv("GLOBAL_MODELS", str(models_dir))
    monkeypatch.setenv("GLOBAL_MEDIA_EVAL_MODELS", str(tmp_path / "no-such"))
    cfg = get_global_config()
    assert cfg.media_eval_models == str(models_dir / "video-audio-models")


def test_priority_global_models_beats_model_dir(monkeypatch):
    monkeypatch.delenv("ASCEND_MODEL_DIR", raising=False)
    monkeypatch.setenv("GLOBAL_MODELS", "/from/global")
    monkeypatch.setenv("MODEL_DIR", "/from/model_dir")
    cfg = get_global_config()
    assert cfg.models == "/from/global"


def test_priority_model_dir_beats_ascend_model_dir(monkeypatch):
    monkeypatch.delenv("GLOBAL_MODELS", raising=False)
    monkeypatch.setenv("MODEL_DIR", "/from/model_dir")
    monkeypatch.setenv("ASCEND_MODEL_DIR", "/from/ascend")
    cfg = get_global_config()
    assert cfg.models == "/from/model_dir"


def test_priority_global_models_beats_ascend_model_dir(monkeypatch):
    monkeypatch.setenv("GLOBAL_MODELS", "/from/global")
    monkeypatch.delenv("MODEL_DIR", raising=False)
    monkeypatch.setenv("ASCEND_MODEL_DIR", "/from/ascend")
    cfg = get_global_config()
    assert cfg.models == "/from/global"


def test_priority_all_three_global_wins(monkeypatch):
    monkeypatch.setenv("GLOBAL_MODELS", "/from/global")
    monkeypatch.setenv("MODEL_DIR", "/from/model_dir")
    monkeypatch.setenv("ASCEND_MODEL_DIR", "/from/ascend")
    cfg = get_global_config()
    assert cfg.models == "/from/global"
