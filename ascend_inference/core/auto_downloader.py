"""自动下载缺失的权重和 thirdparty 依赖。

在模型运行前检查所需的权重文件和 thirdparty 依赖是否存在，
如果缺失则从配置的 URL 自动下载。
"""
from __future__ import annotations

import logging
import os
import shutil
import subprocess
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


# 权重文件扩展名：path 末尾是这些后缀时视为"应为文件"，若实际是目录则为残留
_WEIGHT_FILE_EXTS = (
    ".pth", ".pt", ".bin", ".safetensors", ".onnx", ".ckpt", ".gguf",
    ".zip", ".tar", ".gz", ".json",
)


def _looks_like_weight_file(path: str) -> bool:
    """path 的文件名是否带权重文件扩展名（用于识别"应为文件却建成目录"的残留）。"""
    return os.path.basename(path).lower().endswith(_WEIGHT_FILE_EXTS)


def _fmt_bytes(n: float) -> str:
    """可读字节数。"""
    if n >= 1024 ** 3:
        return f"{n / 1024 ** 3:.2f}GB"
    if n >= 1024 ** 2:
        return f"{n / 1024 ** 2:.2f}MB"
    if n >= 1024:
        return f"{n / 1024:.1f}KB"
    return f"{n}B"


def _stream_download(resp, f, label: str = "") -> int:
    """流式下载并周期性打印进度。返回已下载字节数。

    - 已知 Content-Length: 每 5% 或 30s 打印一次(百分比/已下/总量/速度/ETA)。
    - 未知 Content-Length: 每 50MB 打印一次(已下/速度)。
    """
    import time

    total = 0
    try:
        total = int(resp.headers.get("Content-Length", 0) or 0)
    except (ValueError, TypeError):
        total = 0

    downloaded = 0
    start = time.time()
    last_pct = -5.0          # 上次打印的百分比
    last_log_bytes = 0       # 未知总大小时, 上次打印的字节
    last_log_time = start

    while True:
        chunk = resp.read(1024 * 1024)
        if not chunk:
            break
        f.write(chunk)
        downloaded += len(chunk)
        now = time.time()
        elapsed = now - start
        speed = downloaded / elapsed if elapsed > 0 else 0

        should_log = False
        if total > 0:
            pct = downloaded * 100 / total
            if pct - last_pct >= 5 or (now - last_log_time) >= 30:
                should_log = True
                last_pct = pct
        else:
            if downloaded - last_log_bytes >= 50 * 1024 * 1024 or (now - last_log_time) >= 30:
                should_log = True
                last_log_bytes = downloaded

        if should_log:
            if total > 0:
                eta = (total - downloaded) / speed if speed > 0 else 0
                logger.info(
                    f"  下载进度{label}: {downloaded * 100 / total:.1f}% "
                    f"({_fmt_bytes(downloaded)}/{_fmt_bytes(total)}, "
                    f"{_fmt_bytes(speed)}/s, ETA {eta:.0f}s)"
                )
            else:
                logger.info(
                    f"  下载进度{label}: {_fmt_bytes(downloaded)} ({_fmt_bytes(speed)}/s, 未知总量)"
                )
            last_log_time = now

    return downloaded


def check_and_download_dependencies(config: dict[str, Any]) -> bool:
    """检查并下载模型所需的所有依赖。
    
    Args:
        config: 模型配置字典
        
    Returns:
        True 如果所有依赖都存在或下载成功，False  otherwise
    """
    success = True
    
    # 检查并下载权重
    if not _check_and_download_weights(config):
        success = False
    
    # 检查并下载 thirdparty 依赖
    if not _check_and_download_thirdparty(config):
        success = False
    
    return success


def _check_and_download_weights(config: dict[str, Any]) -> bool:
    """检查并下载缺失的权重文件。"""
    from ascend_inference.core.paths import get_global_config
    
    default_args = config.get("default_args", {})
    weights = default_args.get("weights")
    
    if not weights:
        return True
    
    if not isinstance(weights, dict):
        return True
    
    media_root = get_global_config().media_eval_models
    all_success = True
    
    for key, value in weights.items():
        if not isinstance(value, dict):
            continue

        path = value.get("path", "")
        url = value.get("url", "")
        alt_urls = value.get("alternative_urls", []) or []
        if not path:
            continue
        urls = [u for u in [url] + list(alt_urls) if u]
        if not urls:
            continue

        # 解析完整路径
        full_path = path if os.path.isabs(path) else os.path.join(media_root, path)

        # 检查是否已存在且有效（文件 > 1KB；目录非空）。与 checker 口径一致：<1KB 视为无效需重下。
        if os.path.exists(full_path):
            if os.path.isfile(full_path):
                if os.path.getsize(full_path) >= 1024:
                    logger.debug(f"权重已存在: {full_path}")
                    continue
                logger.warning(f"权重文件过小，重新下载: {full_path}")
                os.remove(full_path)
            else:
                # 路径是目录：若 path 像文件名(有权重扩展名)，说明是残留目录，删除重下
                if _looks_like_weight_file(full_path):
                    logger.warning(f"目标路径是目录但应为文件，删除重下: {full_path}")
                    shutil.rmtree(full_path)
                elif any(Path(full_path).iterdir()):
                    logger.debug(f"权重已存在: {full_path}")
                    continue
                else:
                    logger.warning(f"权重目录为空，重新下载: {full_path}")

        # 依次尝试 url + alternative_urls
        downloaded = False
        for u in urls:
            logger.info(f"权重缺失，开始下载: {key}")
            logger.info(f"  目标路径: {full_path}")
            logger.info(f"  下载来源: {u}")
            if _download_file(u, full_path):
                logger.info(f"下载成功: {key}")
                downloaded = True
                break
            logger.warning(f"下载失败，尝试下一个来源: {key}")
        if not downloaded:
            logger.error(f"所有来源均下载失败: {key} (尝试了 {len(urls)} 个 URL)")
            all_success = False

    return all_success


def _check_and_download_thirdparty(config: dict[str, Any]) -> bool:
    """检查并下载缺失的 thirdparty 依赖。"""
    thirdparty_deps = config.get("thirdparty_dependencies", [])
    
    if not thirdparty_deps:
        return True
    
    # 获取项目根目录
    pkg_root = Path(__file__).parent.parent.parent
    
    all_success = True
    
    for dep in thirdparty_deps:
        if not isinstance(dep, dict):
            continue
        
        name = dep.get("name", "")
        path = dep.get("path", "")
        url = dep.get("url", "")
        
        if not path or not url:
            continue
        
        # 解析完整路径
        full_path = pkg_root / path
        
        # 检查是否存在
        if full_path.exists() and any(full_path.iterdir()):
            logger.debug(f"thirdparty 已存在: {full_path}")
            continue
        
        # 下载
        logger.info(f"thirdparty 依赖缺失，开始克隆: {name}")
        logger.info(f"  目标路径: {full_path}")
        logger.info(f"  Git 仓库: {url}")
        
        if not _clone_repo(url, str(full_path)):
            logger.error(f"克隆失败: {name}")
            all_success = False
        else:
            logger.info(f"克隆成功: {name}")
    
    return all_success


def _download_file(url: str, dest_path: str) -> bool:
    """下载文件到指定路径。
    
    支持多种下载方式：
    - 直接 HTTP/HTTPS URL
    - HuggingFace 仓库（自动下载整个目录）
    - ModelScope 仓库（自动下载整个目录）
    
    Args:
        url: 下载 URL
        dest_path: 目标路径（文件或目录）
        
    Returns:
        True 如果下载成功
    """
    try:
        # 确保目标目录存在
        dest_dir = os.path.dirname(dest_path) if not os.path.isdir(dest_path) else dest_path
        os.makedirs(dest_dir, exist_ok=True)
        
        # 判断下载方式
        if "huggingface.co" in url or "hf-mirror.com" in url:
            return _download_from_huggingface(url, dest_path)
        elif "modelscope.cn" in url:
            return _download_from_modelscope(url, dest_path)
        else:
            return _download_direct(url, dest_path)
            
    except Exception as e:
        logger.error(f"下载异常: {e}")
        return False


def _download_direct(url: str, dest_path: str) -> bool:
    """直接下载文件到 dest_path。

    依次尝试 urllib(带 User-Agent) → curl -fL → wget；任一成功且文件非空即返回 True。
    失败时清理 dest_path，绝不留下 0 字节/错误页等假产物。
    """
    import urllib.request

    def _valid() -> bool:
        return os.path.isfile(dest_path) and os.path.getsize(dest_path) > 0

    def _remove_dest() -> None:
        try:
            if os.path.isfile(dest_path):
                os.remove(dest_path)
        except OSError:
            pass

    # 预处理 URL：dropbox 共享链接强制下载；HF resolve 加 ?download=true 利于 LFS
    dl_url = url
    if "dropbox.com" in dl_url and "dl=" not in dl_url:
        dl_url = dl_url + ("&" if "?" in dl_url else "?") + "dl=1"
    elif "huggingface.co" in dl_url and "/resolve/" in dl_url and "download=" not in dl_url:
        dl_url = dl_url + ("&" if "?" in dl_url else "?") + "download=true"

    os.makedirs(os.path.dirname(os.path.abspath(dest_path)) or ".", exist_ok=True)

    # 若 dest_path 是残留目录(以往把文件路径当 local-dir 误建),先删除再下文件
    if os.path.isdir(dest_path):
        logger.warning(f"  目标路径是目录(疑似残留),删除后重新下载: {dest_path}")
        shutil.rmtree(dest_path)

    logger.info(f"  直接下载: {dl_url}")

    # HF gated 仓: 带 HF_TOKEN 鉴权
    hf_token = os.environ.get("HF_TOKEN", "")
    auth_headers = {}
    if hf_token and ("huggingface.co" in dl_url or "hf-mirror.com" in dl_url):
        auth_headers["Authorization"] = f"Bearer {hf_token}"

    # 1) urllib + User-Agent（HTTP 4xx/5xx 会抛异常，不写文件）+ 进度
    try:
        headers = {"User-Agent": "Mozilla/5.0 (ascend-inference)"}
        headers.update(auth_headers)
        req = urllib.request.Request(dl_url, headers=headers)
        with urllib.request.urlopen(req, timeout=60) as resp, open(dest_path, "wb") as f:
            _stream_download(resp, f, label=f" {os.path.basename(dest_path)}")
        if _valid():
            logger.info(f"  下载完成 (urllib): {dest_path}")
            return True
        logger.warning("urllib 下载结果为空")
    except Exception as e:
        logger.warning(f"urllib 下载失败: {e}")
    _remove_dest()

    # 2) curl -fL（跟随重定向；HTTP 错误返回非 0，不写错误页）+ 进度条
    if shutil.which("curl"):
        try:
            cmd = ["curl", "-fL", "--connect-timeout", "30", "--progress-bar", "-o", dest_path, dl_url]
            if hf_token and ("huggingface.co" in dl_url or "hf-mirror.com" in dl_url):
                cmd += ["-H", f"Authorization: Bearer {hf_token}"]
            # 不捕获 stderr，让进度条直显终端
            subprocess.run(cmd, check=True, timeout=3600)
            if _valid():
                logger.info(f"  下载完成 (curl): {dest_path}")
                return True
            logger.warning("curl 下载结果为空")
        except Exception as e:
            logger.warning(f"curl 下载失败: {e}")
        _remove_dest()

    # 3) wget（最后兜底；失败后清理）+ 进度
    if shutil.which("wget"):
        try:
            cmd = ["wget", "--tries=3", "--show-progress", "-O", dest_path, dl_url]
            if hf_token and ("huggingface.co" in dl_url or "hf-mirror.com" in dl_url):
                cmd += ["--header", f"Authorization: Bearer {hf_token}"]
            subprocess.run(cmd, check=True, timeout=3600)
            if _valid():
                logger.info(f"  下载完成 (wget): {dest_path}")
                return True
            logger.warning("wget 下载结果为空")
        except Exception as e:
            logger.warning(f"wget 下载失败: {e}")
        _remove_dest()

    return False


def _hf_endpoint() -> str:
    """HF 下载使用的端点。

    - 设置了 HF_TOKEN 时走官方 huggingface.co(便于下载 gated 仓,镜像不代理 gated);
    - 否则默认 hf-mirror.com 镜像(国内可达);
    - 均可用 HF_ENDPOINT 显式覆盖。
    """
    if os.environ.get("HF_TOKEN"):
        return os.environ.get("HF_ENDPOINT", "https://huggingface.co").rstrip("/")
    return os.environ.get("HF_ENDPOINT", "https://hf-mirror.com").rstrip("/")


def _to_hf_mirror(url: str) -> str:
    """将 huggingface.co 的 URL 替换为镜像端点(hf-mirror.com)。已是镜像则原样返回。"""
    mirror = _hf_endpoint()
    if "huggingface.co" in url:
        return url.replace("https://huggingface.co", mirror, 1)
    return url


def _download_from_huggingface(url: str, dest_path: str) -> bool:
    """从 HuggingFace 下载(经 hf-mirror 镜像)。"""
    # 解析 HuggingFace URL
    # 格式: https://huggingface.co/<org>/<model>/resolve/main/<file>  (单文件直链)
    #   或: https://huggingface.co/<org>/<model>/blob/main/<file>     (网页页, 自动转 resolve)
    #   或: https://huggingface.co/<org>/<model>                       (整仓)

    # /blob/ 是网页查看页(返回 HTML), 自动转 /resolve/ 直链
    if "/blob/" in url:
        url = url.replace("/blob/", "/resolve/", 1)
        logger.info(f"  HF blob→resolve: {url}")

    # 走 hf-mirror 镜像(国内访问)
    url = _to_hf_mirror(url)

    if "/resolve/" in url:
        # 单文件下载
        return _download_direct(url, dest_path)

    # 整个仓库下载
    parts = url.rstrip("/").split("/")
    if len(parts) < 5:
        logger.error(f"无效的 HuggingFace URL: {url}")
        return False

    repo_id = f"{parts[3]}/{parts[4]}"
    mirror = _hf_endpoint()

    try:
        # 尝试使用 huggingface-cli(经镜像)
        logger.info(f"  使用 huggingface-cli 下载: {repo_id} (endpoint={mirror})")
        env = dict(os.environ, HF_ENDPOINT=mirror)
        subprocess.run(
            ["huggingface-cli", "download", repo_id, "--local-dir", dest_path],
            check=True,
            capture_output=True,
            env=env,
        )
        return True
    except subprocess.CalledProcessError as e:
        logger.warning(f"huggingface-cli 下载失败: {e.stderr.decode()}")
        # 回退到直接下载主要文件
        logger.info("  尝试直接下载主要文件...")
        base_url = f"{mirror}/{repo_id}/resolve/main"
        # 下载常见的模型文件
        for filename in ["pytorch_model.bin", "model.safetensors", "config.json"]:
            file_url = f"{base_url}/{filename}"
            file_dest = os.path.join(dest_path, filename)
            try:
                _download_direct(file_url, file_dest)
            except Exception:
                pass
        return os.path.exists(dest_path) and any(Path(dest_path).iterdir())


def _download_from_modelscope(url: str, dest_path: str) -> bool:
    """从 ModelScope 下载。"""
    # 解析 ModelScope URL
    # 格式: https://modelscope.cn/models/<org>/<model>
    
    if "/resolve/" in url:
        # 单文件下载
        return _download_direct(url, dest_path)
    
    # 整个仓库下载
    parts = url.rstrip("/").split("/")
    if len(parts) < 5:
        logger.error(f"无效的 ModelScope URL: {url}")
        return False
    
    repo_id = f"{parts[3]}/{parts[4]}"
    
    try:
        # 使用 modelscope 下载
        logger.info(f"  使用 modelscope 下载: {repo_id}")
        from modelscope import snapshot_download
        snapshot_download(repo_id, cache_dir=os.path.dirname(dest_path))
        return True
    except ImportError:
        logger.error("modelscope 未安装，无法下载")
        return False
    except Exception as e:
        logger.error(f"modelscope 下载失败: {e}")
        return False


def _clone_repo(url: str, dest_path: str) -> bool:
    """克隆 Git 仓库。"""
    try:
        # 确保父目录存在
        parent_dir = os.path.dirname(dest_path)
        os.makedirs(parent_dir, exist_ok=True)
        
        # 克隆仓库
        subprocess.run(
            ["git", "clone", "--depth", "1", url, dest_path],
            check=True,
            capture_output=True,
        )
        return True
    except subprocess.CalledProcessError as e:
        logger.error(f"Git 克隆失败: {e.stderr.decode()}")
        return False
    except Exception as e:
        logger.error(f"克隆异常: {e}")
        return False
