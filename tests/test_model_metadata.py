#!/usr/bin/env python3
"""
测试 model_metadata.py 模块
"""
import sys
import os
import unittest
from unittest.mock import patch, MagicMock, mock_open

# 添加项目根目录到Python路径
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ascend_inference.core.model_metadata import (
    _load_model_cache,
    _save_model_cache,
    _fetch_model_info_from_api,
    update_model_metadata,
    _parse_created_at,
    validate_model_exists,
    get_model_url,
    get_model_release_date,
    update_all_model_metadata,
    clear_model_cache
)

class TestModelMetadata(unittest.TestCase):
    """测试 model_metadata.py 模块的函数"""

    @patch('os.path.exists')
    @patch('builtins.open', new_callable=mock_open, read_data='{"test-model": {"created_at": "2023-12-01", "model_id": "test-model", "download_count": 100, "like_count": 10, "tags": []}}')
    @patch('json.load')
    def test_load_model_cache(self, mock_json_load, mock_open_file, mock_exists):
        """测试加载模型缓存"""
        mock_exists.return_value = True
        mock_json_load.return_value = {"test-model": {"created_at": "2023-12-01", "model_id": "test-model", "download_count": 100, "like_count": 10, "tags": []}}

        result = _load_model_cache()

        self.assertEqual(result, {"test-model": {"created_at": "2023-12-01", "model_id": "test-model", "download_count": 100, "like_count": 10, "tags": []}})

    @patch('os.makedirs')
    @patch('builtins.open', new_callable=mock_open)
    @patch('json.dump')
    def test_save_model_cache(self, mock_json_dump, mock_open_file, mock_makedirs):
        """测试保存模型缓存"""
        cache_data = {"test-model": {"created_at": "2023-12-01", "model_id": "test-model"}}
        _save_model_cache(cache_data)

        mock_makedirs.assert_called_once()
        mock_open_file.assert_called_once()
        mock_json_dump.assert_called_once()

    @patch('requests.get')
    def test_fetch_model_info_from_api_success(self, mock_get):
        """测试从 ModelScope 获取模型信息成功"""
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "Code": 200,
            "Data": {
                "CreatedTime": 1701420000,  # 2023-12-01 10:00:00
                "Downloads": 100
            }
        }
        mock_get.return_value = mock_response

        result = _fetch_model_info_from_api("test-model")

        self.assertEqual(result["created_at"], "2023-12-01")
        self.assertEqual(result["model_id"], "test-model")
        self.assertEqual(result["download_count"], 100)

    @patch('requests.get')
    def test_fetch_model_info_from_api_error(self, mock_get):
        """测试从 ModelScope 获取模型信息失败"""
        mock_response = MagicMock()
        mock_response.status_code = 404
        mock_get.return_value = mock_response

        result = _fetch_model_info_from_api("test-model")

        self.assertEqual(result["model_id"], "test-model")
        self.assertEqual(result["download_count"], 0)

    @patch('ascend_inference.core.model_metadata.get_model_release_date')
    def test_update_model_metadata(self, mock_get_release_date):
        """测试更新模型元数据"""
        mock_get_release_date.return_value = "2023-12-01"

        result = update_model_metadata("test-model")

        self.assertTrue(result)

    def test_parse_created_at(self):
        """测试解析 created_at 字段"""
        # 测试 ISO 格式
        self.assertEqual(_parse_created_at("2023-12-01T10:00:00Z"), "2023-12-01")
        # 测试普通日期格式
        self.assertEqual(_parse_created_at("2023-12-01"), "2023-12-01")
        # 测试空值
        self.assertIsNone(_parse_created_at(None))

    @patch('requests.get')
    def test_validate_model_exists_success(self, mock_get):
        """测试验证模型存在成功"""
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.text = "model_id"
        mock_get.return_value = mock_response

        result = validate_model_exists("test-model")

        self.assertTrue(result)

    @patch('requests.get')
    def test_validate_model_exists_failure(self, mock_get):
        """测试验证模型存在失败"""
        mock_response = MagicMock()
        mock_response.status_code = 404
        mock_get.return_value = mock_response

        result = validate_model_exists("test-model")

        self.assertFalse(result)

    @patch('ascend_inference.core.model_metadata.validate_model_exists')
    def test_get_model_url_valid(self, mock_validate):
        """测试获取有效的模型 URL"""
        mock_validate.return_value = True

        result = get_model_url("test-model")

        self.assertEqual(result, "[modelscope.cn](https://modelscope.cn/models/test-model)")

    @patch('ascend_inference.core.model_metadata.validate_model_exists')
    def test_get_model_url_invalid(self, mock_validate):
        """测试获取无效的模型 URL"""
        mock_validate.return_value = False

        result = get_model_url("test-model")

        self.assertEqual(result, "❌ 模型不存在: test-model")

    @patch('ascend_inference.core.model_metadata._load_model_cache')
    @patch('ascend_inference.core.model_metadata._fetch_model_info_from_api')
    @patch('ascend_inference.core.model_metadata._save_model_cache')
    def test_get_model_release_date(self, mock_save_cache, mock_fetch_info, mock_load_cache):
        """测试获取模型发布日期"""
        mock_load_cache.return_value = {}
        mock_fetch_info.return_value = {"created_at": "2023-12-01", "model_id": "test-model", "download_count": 100, "like_count": 10, "tags": []}

        result = get_model_release_date("test-model", use_cache=False)

        self.assertEqual(result, "2023-12-01")

    def test_clear_model_cache(self):
        """测试清空模型缓存"""
        # 这个函数主要是清空全局变量和删除文件，这里只测试是否能正常执行
        # 将缓存文件指向临时路径，避免删除真实的 configs/model_meta.json
        from ascend_inference.core import model_metadata
        import tempfile
        tmp_cache = os.path.join(tempfile.gettempdir(), "_test_model_meta.json")
        with patch.object(model_metadata, "_MODEL_CACHE_FILE", tmp_cache):
            # 写入哨兵文件，使 os.remove 有文件可删
            with open(tmp_cache, "w") as f:
                f.write("{}")
            try:
                clear_model_cache()
                success = True
            except Exception:
                success = False
            self.assertTrue(success)
            self.assertFalse(os.path.exists(tmp_cache))

if __name__ == "__main__":
    unittest.main()
