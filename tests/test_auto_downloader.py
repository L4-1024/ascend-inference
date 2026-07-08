"""auto_downloader 测试：失败不留空文件、alternative_urls 回退、0 字节重下。"""
import os

import pytest


def test_download_direct_failure_leaves_no_file(tmp_path):
    """下载失败时不应留下 0 字节/部分文件。"""
    from ascend_inference.core import auto_downloader as ad

    dest = tmp_path / "should_not_exist.pth"
    # 不可达地址，快速失败（urllib/curl/wget 都会失败）
    ok = ad._download_direct("http://127.0.0.1:1/no-such-file", str(dest))
    assert ok is False
    assert not dest.exists(), "下载失败后不应残留文件"


def test_check_weights_alternative_urls_fallback(tmp_path, monkeypatch):
    """主 url 失败时应回退到 alternative_urls。"""
    from ascend_inference.core import auto_downloader as ad

    monkeypatch.setenv("GLOBAL_MEDIA_EVAL_MODELS", str(tmp_path))
    calls = []

    def fake_download_file(url, dest):
        calls.append(url)
        os.makedirs(os.path.dirname(dest), exist_ok=True)
        if "backup" in url:
            with open(dest, "wb") as f:
                f.write(b"x" * 2048)
            return True
        return False

    monkeypatch.setattr(ad, "_download_file", fake_download_file)

    config = {
        "default_args": {
            "weights": {
                "dino_model": {
                    "path": "dino/x.pth",
                    "url": "https://primary/x.pth",
                    "alternative_urls": ["https://backup/x.pth"],
                }
            }
        }
    }
    assert ad._check_and_download_weights(config) is True
    assert calls == ["https://primary/x.pth", "https://backup/x.pth"]


def test_check_weights_skips_valid_file(tmp_path, monkeypatch):
    """已存在且 >=1KB 的文件应跳过，不重复下载。"""
    from ascend_inference.core import auto_downloader as ad

    monkeypatch.setenv("GLOBAL_MEDIA_EVAL_MODELS", str(tmp_path))
    (tmp_path / "dino").mkdir()
    (tmp_path / "dino" / "x.pth").write_bytes(b"x" * 2048)

    calls = []
    monkeypatch.setattr(ad, "_download_file", lambda url, dest: calls.append(url) or True)

    config = {"default_args": {"weights": {"dino_model": {
        "path": "dino/x.pth", "url": "https://primary/x.pth",
    }}}}
    assert ad._check_and_download_weights(config) is True
    assert calls == [], "有效文件不应触发下载"


def test_check_weights_redownloads_zero_byte(tmp_path, monkeypatch):
    """0 字节文件应被识别为无效并重新下载。"""
    from ascend_inference.core import auto_downloader as ad

    monkeypatch.setenv("GLOBAL_MEDIA_EVAL_MODELS", str(tmp_path))
    (tmp_path / "dino").mkdir()
    (tmp_path / "dino" / "x.pth").write_bytes(b"")  # 0 字节

    calls = []

    def fake_download_file(url, dest):
        calls.append(url)
        with open(dest, "wb") as f:
            f.write(b"x" * 2048)
        return True

    monkeypatch.setattr(ad, "_download_file", fake_download_file)

    config = {"default_args": {"weights": {"dino_model": {
        "path": "dino/x.pth", "url": "https://primary/x.pth",
    }}}}
    assert ad._check_and_download_weights(config) is True
    assert calls == ["https://primary/x.pth"], "0 字节文件应触发重新下载"


def test_huggingface_blob_url_converted_to_resolve(monkeypatch):
    """HF /blob/ 网页页 URL 应自动转 /resolve/ 直链,并走 hf-mirror 镜像。"""
    from ascend_inference.core import auto_downloader as ad

    monkeypatch.delenv("HF_ENDPOINT", raising=False)
    captured = []
    monkeypatch.setattr(ad, "_download_direct", lambda url, dest: captured.append(url) or True)

    # blob → resolve，且 huggingface.co → hf-mirror.com
    ad._download_from_huggingface(
        "https://huggingface.co/ddrfan/RAFT/blob/main/raft-things.pth", "/tmp/x.pth"
    )
    assert captured == ["https://hf-mirror.com/ddrfan/RAFT/resolve/main/raft-things.pth"]

    # resolve 直链同样走镜像
    captured.clear()
    ad._download_from_huggingface(
        "https://huggingface.co/ddrfan/RAFT/resolve/main/raft-things.pth", "/tmp/x.pth"
    )
    assert captured == ["https://hf-mirror.com/ddrfan/RAFT/resolve/main/raft-things.pth"]


def test_hf_endpoint_overridable(monkeypatch):
    """HF_ENDPOINT 环境变量可覆盖默认镜像。"""
    from ascend_inference.core import auto_downloader as ad

    monkeypatch.setenv("HF_ENDPOINT", "https://huggingface.co")  # 显式走官方
    captured = []
    monkeypatch.setattr(ad, "_download_direct", lambda url, dest: captured.append(url) or True)

    ad._download_from_huggingface(
        "https://huggingface.co/ddrfan/RAFT/resolve/main/raft-things.pth", "/tmp/x.pth"
    )
    assert captured == ["https://huggingface.co/ddrfan/RAFT/resolve/main/raft-things.pth"]
