"""
模型元数据管理模块
提供从 ModelScope 获取模型信息的功能
"""
import os
import json
import requests
from datetime import datetime
from typing import Optional, Dict, Any

# 本地缓存文件路径
# 使用绝对路径，基于文件所在的目录
# 本地缓存文件路径：ascend-inference/configs/model_meta.json
_MODEL_CACHE_FILE = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "..", "configs", "model_meta.json")
)

# 缓存模型发布时间，避免重复请求
_model_release_date_cache: Dict[str, Optional[str]] = {}

# 已知不在 ModelScope 上发布的模型，跳过 API 请求
_NON_MODELSCOPE_MODELS = {
    "image-quality/liqe",
    "relaion2b-natural-scorer",
    "sea-raft-s",
    "yolo11x-watermark-detection",
    "transnetv2",
    "audio-quality-scorer",
    "dnsmos",
    "syncnet",
    "imagebind-synchformer",
    "video-reward",
    "TeraflopAI/aesthetic-predictor-v2.5",
    "facial-consistency",
}


def _load_model_cache() -> Dict[str, Dict[str, Any]]:
    """加载本地模型缓存"""
    if os.path.exists(_MODEL_CACHE_FILE):
        try:
            with open(_MODEL_CACHE_FILE, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception as e:
            print(f"警告: 加载模型缓存失败: {e}")
    return {}


def _save_model_cache(cache: Dict[str, Dict[str, Any]]) -> None:
    """保存模型缓存到本地"""
    try:
        os.makedirs(os.path.dirname(_MODEL_CACHE_FILE), exist_ok=True)
        with open(_MODEL_CACHE_FILE, "w", encoding="utf-8") as f:
            json.dump(cache, f, ensure_ascii=False, indent=2)
    except Exception as e:
        print(f"警告: 保存模型缓存失败: {e}")


def _fetch_model_info_from_api(model_name: str) -> Optional[Dict[str, Any]]:
    """从 ModelScope 获取模型信息"""
    try:
        # 使用用户提供的 API 端点获取模型信息
        url = f"https://modelscope.cn/api/v1/models/{model_name}"
        headers = {
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36',
            'Accept': 'application/json'
        }

        response = requests.get(url, timeout=15, headers=headers)

        if response.status_code == 200:
            data = response.json()
            # 检查响应数据结构
            if data.get("Code") == 200 and "Data" in data:
                model_data = data["Data"]

                # 构建模型信息
                model_info = {
                    "created_at": None,
                    "model_id": model_name,
                    "download_count": model_data.get("Downloads", 0),
                    "like_count": model_data.get("Stars", 0),
                    "tags": model_data.get("Tags", []) or [],
                    "origin": "modelscope",
                    "url": f"https://modelscope.cn/models/{model_name}"
                }

                # 处理 CreatedTime 字段（Linux时间戳）
                created_time = model_data.get("CreatedTime")
                if created_time:
                    try:
                        # 将 Linux 时间戳转换为日期格式
                        dt = datetime.fromtimestamp(created_time)
                        model_info["created_at"] = dt.strftime('%Y-%m-%d')
                    except Exception as e:
                        print(f"警告: 解析 CreatedTime 失败: {e}")

                # 处理 LastUpdatedTime 字段（如果 CreatedTime 不存在）
                if not model_info["created_at"]:
                    last_updated_time = model_data.get("LastUpdatedTime")
                    if last_updated_time:
                        try:
                            dt = datetime.fromtimestamp(last_updated_time)
                            model_info["created_at"] = dt.strftime('%Y-%m-%d')
                        except Exception as e:
                            print(f"警告: 解析 LastUpdatedTime 失败: {e}")

                return model_info

        # 如果 API 请求失败，返回基本信息
        return {
            "created_at": None,
            "model_id": model_name,
            "download_count": 0,
            "like_count": 0,
            "tags": [],
            "origin": "modelscope",
            "url": f"https://modelscope.cn/models/{model_name}"
        }

    except Exception as e:
        print(f"获取模型信息失败: {e}")
        return {
            "created_at": None,
            "model_id": model_name,
            "download_count": 0,
            "like_count": 0,
            "tags": [],
            "origin": "modelscope",
            "url": f"https://modelscope.cn/models/{model_name}"
        }


def update_model_metadata(model_name: str) -> bool:
    """
    更新单个模型的元数据

    Args:
        model_name: 模型名称

    Returns:
        bool: 是否更新成功
    """
    try:
        release_date = get_model_release_date(model_name, use_cache=False)
        return True
    except Exception:
        return False


def _parse_created_at(created_at: str) -> Optional[str]:
    """将 created_at 转换为 YYYY-MM-DD 格式"""
    if not created_at:
        return None
    try:
        dt = datetime.fromisoformat(created_at.replace('Z', '+00:00'))
        return dt.strftime('%Y-%m-%d')
    except Exception:
        return created_at.split('T')[0] if 'T' in created_at else created_at


def validate_model_exists(model_name: str) -> bool:
    """
    验证模型是否存在于ModelScope或本地路径

    Args:
        model_name: 模型名称，格式如 "Wan-AI/Wan2.1-T2V-1.3B-Diffusers" 或本地绝对路径

    Returns:
        bool: 模型是否存在
    """
    # 本地路径直接检查文件系统
    if os.path.isabs(model_name):
        return os.path.exists(model_name)

    try:
        url = f"https://modelscope.cn/models/{model_name}"
        response = requests.get(url, timeout=10, allow_redirects=True)

        # 检查响应状态码
        if response.status_code == 404:
            return False

        if response.status_code != 200:
            return False

        # 检查响应内容，看是否包含"模型不存在"或类似的提示
        content = response.text

        # 检查是否包含明确的"模型不存在"提示
        if "模型不存在" in content or "Model not found" in content:
            return False

        # 检查是否包含模型页面的典型元素
        # 只要包含 model_id 就说明模型存在
        if "model_id" in content:
            return True

        # 如果没有 model_id，说明页面可能有问题
        return False
    except requests.RequestException:
        return False


def get_model_url(model_name: str, validate: bool = True) -> str:
    """
    获取模型在ModelScope的URL

    Args:
        model_name: 模型名称
        validate: 是否验证模型存在

    Returns:
        str: Markdown格式的模型链接
    """
    if validate and not validate_model_exists(model_name):
        return f"❌ 模型不存在: {model_name}"

    return f"[modelscope.cn](https://modelscope.cn/models/{model_name})"


def get_model_release_date(model_name: str, use_cache: bool = True) -> Optional[str]:
    """
    获取模型发布时间，优先从模型配置文件读取，若不存在则从 ModelScope 接口获取

    Args:
        model_name: 模型名称，格式如 "Wan-AI/Wan2.1-T2V-1.3B-Diffusers"
        use_cache: 是否使用内存缓存，默认为 True

    Returns:
        Optional[str]: 模型发布时间，格式为 "YYYY-MM-DD"，如果获取失败则返回 None
    """
    global _model_release_date_cache

    # 如果使用内存缓存且已缓存，则直接返回
    if use_cache and model_name in _model_release_date_cache:
        return _model_release_date_cache[model_name]

    # 跳过已知不在 ModelScope 上发布的模型
    if model_name in _NON_MODELSCOPE_MODELS:
        if use_cache:
            _model_release_date_cache[model_name] = None
        return None

    # 优先从模型配置文件读取
    meta = get_model_meta_from_config(model_name)
    if meta and "created_at" in meta:
        created_at = meta["created_at"]
        release_date = _parse_created_at(created_at) if created_at else None
        
        # 缓存到内存
        if use_cache:
            _model_release_date_cache[model_name] = release_date
        
        return release_date

    # 从 API 获取模型信息
    print(f"正在从 ModelScope 获取模型 {model_name} 的信息...")
    data = _fetch_model_info_from_api(model_name)

    # 更新到模型配置文件
    if data:
        set_model_meta_in_config(model_name, data)

    # 返回解析后的日期
    created_at = data.get("created_at") if data else None
    release_date = _parse_created_at(created_at)

    # 缓存到内存
    if use_cache:
        _model_release_date_cache[model_name] = release_date

    print(f"获取模型 {model_name} 信息成功，发布日期: {release_date}")
    return release_date


def update_all_model_metadata():
    """
    更新所有模型的元数据
    从 model_meta.json 文件中读取模型列表，然后为每个模型获取最新的元数据
    """
    print("开始更新所有模型的元数据...")
    print("=" * 60)

    # 确保 _MODEL_CACHE_FILE 路径正确
    global _MODEL_CACHE_FILE

    # 检查文件是否存在
    if not os.path.exists(_MODEL_CACHE_FILE):
        print(f"model_meta.json 文件不存在，正在创建默认文件...")
        # 创建默认的模型列表
        default_models = {
            "Wan-AI/Wan2.1-T2V-1.3B-Diffusers": {
                "created_at": None,
                "model_id": "Wan-AI/Wan2.1-T2V-1.3B-Diffusers",
                "download_count": 0,
                "like_count": 0,
                "tags": []
            },
            "Qwen/Qwen3-32B": {
                "created_at": None,
                "model_id": "Qwen/Qwen3-32B",
                "download_count": 0,
                "like_count": 0,
                "tags": []
            },
            "OpenMoss/MOVA-360p": {
                "created_at": None,
                "model_id": "OpenMoss/MOVA-360p",
                "download_count": 0,
                "like_count": 0,
                "tags": []
            }
        }
        # 保存默认模型列表
        _save_model_cache(default_models)
        print(f"已创建默认的 model_meta.json 文件")

    # 加载模型列表
    cache = _load_model_cache()

    if not cache:
        print("模型列表为空")
        return

    # 更新每个模型的元数据
    for model_name in cache:
        print(f"\n更新模型: {model_name}")
        print("-" * 40)
        get_model_release_date(model_name, use_cache=False)

    print("\n" + "=" * 60)
    print("所有模型元数据更新完成！")



def clear_model_cache():
    """清空模型元数据缓存（包括内存和本地文件）"""
    global _model_release_date_cache
    _model_release_date_cache = {}

    # 清空本地文件缓存
    if os.path.exists(_MODEL_CACHE_FILE):
        try:
            os.remove(_MODEL_CACHE_FILE)
        except Exception as e:
            print(f"警告: 清空模型缓存文件失败: {e}")


# ============================================================================
# Individual Config File Meta Management
# ============================================================================

def _find_all_config_files_by_model_id(model_id: str) -> list:
    """Find all config file paths for a given model_id.
    
    Searches through all engine config directories.
    Returns a list of paths (may be empty).
    """
    configs_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "configs"))
    
    config_files = []
    # Search through all engine directories
    for engine_dir in ["vllm", "sglang", "torch"]:
        engine_path = os.path.join(configs_dir, engine_dir)
        if not os.path.isdir(engine_path):
            continue
        
        # Walk through all subdirectories
        for root, dirs, files in os.walk(engine_path):
            for filename in files:
                if not filename.endswith(".json"):
                    continue
                filepath = os.path.join(root, filename)
                try:
                    with open(filepath, "r", encoding="utf-8") as f:
                        config = json.load(f)
                    if config.get("model_id") == model_id:
                        config_files.append(filepath)
                except Exception:
                    continue
    
    return config_files


def _find_config_file_by_model_id(model_id: str) -> Optional[str]:
    """Find the first config file path for a given model_id (for backward compatibility)."""
    files = _find_all_config_files_by_model_id(model_id)
    return files[0] if files else None


def get_model_meta_from_config(model_id: str) -> Optional[Dict[str, Any]]:
    """Read meta from individual model config file.
    
    Args:
        model_id: Model identifier (e.g., "Qwen/Qwen3-32B")
    
    Returns:
        Meta dict if found, None otherwise
    """
    config_path = _find_config_file_by_model_id(model_id)
    if not config_path:
        return None
    
    try:
        with open(config_path, "r", encoding="utf-8") as f:
            config = json.load(f)
        return config.get("meta")
    except Exception:
        return None


def set_model_meta_in_config(model_id: str, meta: Dict[str, Any]) -> bool:
    """Write meta into all individual model config files with this model_id.
    
    Args:
        model_id: Model identifier
        meta: Meta dict to write
    
    Returns:
        True if successful, False otherwise
    """
    config_paths = _find_all_config_files_by_model_id(model_id)
    if not config_paths:
        return False
    
    success = True
    for config_path in config_paths:
        try:
            with open(config_path, "r", encoding="utf-8") as f:
                config = json.load(f)
            
            config["meta"] = meta
            
            with open(config_path, "w", encoding="utf-8") as f:
                json.dump(config, f, ensure_ascii=False, indent=2)
        except Exception as e:
            print(f"警告: 写入模型配置 meta 失败 ({config_path}): {e}")
            success = False
    
    return success


def fetch_and_update_model_meta(model_id: str, force: bool = False) -> Optional[Dict[str, Any]]:
    """Fetch model meta from ModelScope and update the config file.
    
    Args:
        model_id: Model identifier
        force: Force re-fetch even if meta already exists
    
    Returns:
        Updated meta dict, or None if failed
    """
    # Skip known non-ModelScope models
    if model_id in _NON_MODELSCOPE_MODELS:
        return None
    
    # Check if meta already exists (unless force)
    if not force:
        existing = get_model_meta_from_config(model_id)
        if existing and existing.get("created_at"):
            return existing
    
    # Fetch from API
    data = _fetch_model_info_from_api(model_id)
    if not data:
        return None
    
    # Update config file
    if set_model_meta_in_config(model_id, data):
        return data
    
    return None


def update_all_model_meta(force: bool = False) -> int:
    """Update meta for all models found in config files.
    
    Args:
        force: Force re-fetch for all models
    
    Returns:
        Number of models successfully updated
    """
    import ascend_inference
    
    configs_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "configs"))
    
    # Collect all unique model_ids from config files
    model_ids = set()
    for engine_dir in ["vllm", "sglang", "torch"]:
        engine_path = os.path.join(configs_dir, engine_dir)
        if not os.path.isdir(engine_path):
            continue
        
        for root, dirs, files in os.walk(engine_path):
            for filename in files:
                if not filename.endswith(".json"):
                    continue
                filepath = os.path.join(root, filename)
                try:
                    with open(filepath, "r", encoding="utf-8") as f:
                        config = json.load(f)
                    model_id = config.get("model_id")
                    if model_id:
                        model_ids.add(model_id)
                except Exception:
                    continue
    
    print(f"发现 {len(model_ids)} 个模型，开始更新元数据...")
    print("=" * 60)
    
    updated_count = 0
    for model_id in sorted(model_ids):
        print(f"\n更新模型: {model_id}")
        print("-" * 40)
        meta = fetch_and_update_model_meta(model_id, force=force)
        if meta:
            print(f"  ✓ 更新成功: created_at={meta.get('created_at')}, downloads={meta.get('download_count')}")
            updated_count += 1
        else:
            print(f"  ✗ 更新失败或跳过")
    
    print("\n" + "=" * 60)
    print(f"更新完成: {updated_count}/{len(model_ids)} 个模型")
    return updated_count
