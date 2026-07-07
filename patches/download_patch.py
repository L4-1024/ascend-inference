import os
import sys
import subprocess
import argparse
import requests

def generate_patch(input_value: str, download_dir: str) -> str:
    """
    根据 pull id 或 patch URL 生成/下载 patch 文件并保存到指定目录
    :param input_value: 拉取请求的 ID 或 patch URL
    :param download_dir: 保存 patch 文件的目录
    :return: 生成的 patch 文件路径
    """
    if not os.path.isdir(download_dir):
        os.makedirs(download_dir, exist_ok=True)

    # 检查是否是 URL
    if input_value.startswith("http"):
        # 从 URL 下载 patch
        return download_patch_from_url(input_value, download_dir)
    else:
        # 从 pull ID 生成 patch
        return generate_patch_from_pull_id(input_value, download_dir)

def download_patch_from_url(url: str, download_dir: str) -> str:
    """
    从 URL 下载 patch 文件并保存到指定目录
    :param url: patch 文件的 URL
    :param download_dir: 保存 patch 文件的目录
    :return: 下载的 patch 文件路径
    """
    # 从 URL 中提取文件名
    filename = os.path.basename(url)
    if not filename:
        filename = "downloaded_patch.patch"
    
    patch_file = os.path.join(download_dir, filename)
    
    try:
        response = requests.get(url, timeout=30)
        response.raise_for_status()  # 检查 HTTP 错误
    except requests.RequestException as e:
        raise RuntimeError(f"从 URL {url} 下载 patch 失败: {e}") from e

    with open(patch_file, "w", encoding="utf-8") as f:
        f.write(response.text)
    
    # 生成对应的 diff 文件（只包含核心差异内容）
    diff_content = response.text
    # 提取从 'diff --git' 开始的内容
    diff_start = diff_content.find('diff --git')
    if diff_start != -1:
        diff_content = diff_content[diff_start:]
    
    diff_file = os.path.join(download_dir, os.path.splitext(filename)[0] + ".diff")
    with open(diff_file, "w", encoding="utf-8") as f:
        f.write(diff_content)
    print(f"diff 文件已生成: {diff_file}")
    
    return patch_file

def generate_patch_from_pull_id(pull_id: str, download_dir: str) -> str:
    """
    根据 pull id 生成 patch 文件并保存到指定目录
    :param pull_id: 拉取请求的 ID
    :param download_dir: 保存 patch 文件的目录
    :return: 生成的 patch 文件路径
    """
    patch_file = os.path.join(download_dir, f"pull_{pull_id}.patch")
    # 使用 gh CLI 工具获取 patch 内容
    cmd = ["gh", "pr", "view", pull_id, "--json", "patch", "--jq", ".patch"]
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, check=True)
    except subprocess.CalledProcessError as e:
        raise RuntimeError(f"获取 pull {pull_id} 的 patch 失败: {e.stderr}") from e

    with open(patch_file, "w", encoding="utf-8") as f:
        f.write(result.stdout)
    
    # 生成对应的 diff 文件（只包含核心差异内容）
    diff_content = result.stdout
    # 提取从 'diff --git' 开始的内容
    diff_start = diff_content.find('diff --git')
    if diff_start != -1:
        diff_content = diff_content[diff_start:]
    
    diff_file = os.path.join(download_dir, f"pull_{pull_id}.diff")
    with open(diff_file, "w", encoding="utf-8") as f:
        f.write(diff_content)
    print(f"diff 文件已生成: {diff_file}")
    
    return patch_file

def main():
    parser = argparse.ArgumentParser(description="根据 pull id 或 patch URL 生成/下载 patch 文件")
    parser.add_argument("input_value", help="拉取请求的 ID 或 patch URL")
    parser.add_argument("download_dir", help="保存 patch 文件的目录")
    args = parser.parse_args()

    try:
        patch_path = generate_patch(args.input_value, args.download_dir)
        print(f"patch 文件已生成: {patch_path}")
    except Exception as e:
        print(f"错误: {e}", file=sys.stderr)
        sys.exit(1)

if __name__ == "__main__":
    main()