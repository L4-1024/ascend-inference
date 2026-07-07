#!/usr/bin/env python3
"""
根据 meta.json 文件中的配置，自动应用指定 ID 的补丁
"""
import os
import json
import argparse
import subprocess
import sys
import copy

PATCHES_DIR = os.path.dirname(os.path.abspath(__file__))
META_FILE = os.path.join(PATCHES_DIR, 'meta.json')

def load_meta():
    """加载 meta.json 文件"""
    if not os.path.exists(META_FILE):
        print(f"错误: 找不到 meta.json 文件: {META_FILE}")
        sys.exit(1)
    
    with open(META_FILE, 'r', encoding='utf-8') as f:
        try:
            return json.load(f)
        except json.JSONDecodeError as e:
            print(f"错误: meta.json 文件格式错误: {e}")
            sys.exit(1)

def get_patches_by_id(patch_id, meta_data):
    """根据 ID 获取对应的补丁文件列表"""
    for item in meta_data:
        if item.get('id') == patch_id:
            # 从software_patches中提取补丁文件和软件信息
            software_patches = item.get('software_patches', [])
            if software_patches:
                return normalize_software_patches(item)
    return []

def normalize_software_patches(item):
    """为 meta.json 中的 software_patches 补充 patch_id 和 env 信息"""
    normalized = []
    env = item.get('env')
    patch_id = item.get('id')

    for software_patch in item.get('software_patches', []):
        normalized_patch = copy.deepcopy(software_patch)
        normalized_patch['patch_id'] = patch_id
        normalized_patch.setdefault('software', {})
        normalized_patch['software']['env'] = env
        normalized.append(normalized_patch)

    return normalized

def get_all_software_patches(meta_data):
    """获取 meta.json 中配置的所有补丁"""
    software_patches = []
    for item in meta_data:
        software_patches.extend(normalize_software_patches(item))
    return software_patches

def filter_compatible_software_patches(software_patches):
    """过滤出软件已安装且版本匹配的补丁配置，不匹配时直接跳过"""
    compatible_patches = []

    for sp in software_patches:
        software_info = sp.get('software', {})
        software_name = software_info.get('name', '未知')
        software_version = software_info.get('version', '未知')
        patch_id = sp.get('patch_id', '未知')

        if check_software_installation(software_info):
            compatible_patches.append(sp)
        else:
            print(
                f"⚠️  跳过补丁配置 {patch_id}: "
                f"软件 {software_name} v{software_version} 未安装或版本不匹配"
            )

    return compatible_patches

def check_software_installation(software_info):
    """检查软件是否安装且版本匹配"""
    software_name = software_info.get('name')
    software_version = software_info.get('version')
    env_name = software_info.get('env')
    
    if not software_name:
        print("错误: 软件名称未指定")
        return False
    
    # 构建 pip show 命令，如果指定的 conda 环境不存在，使用当前环境
    if env_name:
        env_pip = f"/opt/mamba/envs/{env_name}/bin/pip"
        if os.path.exists(env_pip):
            pip_command = env_pip
        else:
            pip_command = "pip"
    else:
        pip_command = "pip"
    
    try:
        # 执行 pip show 命令
        result = subprocess.run(
            [pip_command, 'show', software_name],
            capture_output=True,
            text=True
        )
        
        if result.returncode != 0:
            print(f"错误: 软件 {software_name} 未安装")
            return False
        
        # 解析输出，检查版本
        output = result.stdout
        installed_version = None
        for line in output.split('\n'):
            if line.startswith('Version:'):
                installed_version = line.split(':', 1)[1].strip()
                break
        
        if not installed_version:
            print("错误: 无法获取已安装软件的版本")
            return False
        
        if software_version and installed_version != software_version:
            print(f"错误: 软件版本不匹配，期望: {software_version}, 实际: {installed_version}")
            return False
        
        print(f"✅ 软件 {software_name} v{installed_version} 已安装且版本匹配")
        return True
    except Exception as e:
        print(f"❌ 检查软件安装状态时发生错误: {e}")
        return False

def get_software_path(software_info):
    """获取软件安装路径"""
    software_name = software_info.get('name')
    env_name = software_info.get('env')
    
    # 构建 pip 命令，如果指定的 conda 环境不存在，使用当前环境
    if env_name:
        env_pip = f"/opt/mamba/envs/{env_name}/bin/pip"
        if os.path.exists(env_pip):
            pip_command = env_pip
        else:
            pip_command = sys.executable.replace('/bin/python', '/bin/pip') if os.path.exists(sys.executable.replace('/bin/python', '/bin/pip')) else "pip"
    else:
        pip_command = "pip"
    
    # 尝试使用 pip show 获取安装路径
    try:
        result = subprocess.run(
            [pip_command, 'show', software_name],
            capture_output=True,
            text=True
        )
        
        if result.returncode == 0:
            output = result.stdout
            locations = []
            editable_location = None
            
            # 解析输出，提取 Location 和 Editable project location
            for line in output.split('\n'):
                line = line.strip()
                if line.startswith('Location:'):
                    location = line.split(':', 1)[1].strip()
                    locations.append(location)
                elif line.startswith('Editable project location:'):
                    editable_location = line.split(':', 1)[1].strip()
            
            # 优先选择 Editable project location
            if editable_location:
                print(f"✅ 使用可编辑安装路径: {editable_location}")
                return editable_location
            # 否则使用第一个 Location
            elif locations:
                print(f"✅ 使用安装路径: {locations[0]}")
                return locations[0]
    except Exception as e:
        print(f"警告: 获取软件路径时发生错误: {e}")
    
    #  fallback to original logic
    if env_name:
        # 尝试从 conda 环境中查找
        conda_env_path = f"/opt/mamba/envs/{env_name}"
        if os.path.exists(conda_env_path):
            # 查找软件安装路径
            # 对于 vllm，通常安装在 site-packages 目录中
            site_packages = os.path.join(conda_env_path, 'lib', 'python3.11', 'site-packages')
            # 直接返回 site-packages 目录，因为补丁文件中的路径包含软件名称前缀
            software_path = site_packages
        else:
            print(f"警告: 找不到 conda 环境: {env_name}")
            software_path = os.getcwd()
    else:
        software_path = os.getcwd()
    
    print(f"使用默认路径: {software_path}")
    return software_path

def find_patch_path(patch_file, software_info, patch_id=None):
    """查找补丁文件路径"""
    software_name = software_info.get('name')
    software_version = software_info.get('version')

    if patch_id is None:
        meta_data = load_meta()
        for item in meta_data:
            software_patches = item.get('software_patches', [])
            for sp in software_patches:
                if sp.get('patches') and patch_file in sp.get('patches'):
                    patch_id = item.get('id')
                    break
            if patch_id:
                break

    possible_paths = [os.path.join(PATCHES_DIR, patch_file)]

    if patch_id:
        possible_paths.extend([
            # 按软件版本和 ID 组织的路径
            os.path.join(PATCHES_DIR, f"{software_name}-{software_version}", patch_id, patch_file),
        ])

    # 按软件版本组织的路径
    possible_paths.append(os.path.join(PATCHES_DIR, f"{software_name}-{software_version}", patch_file))

    if patch_id:
        possible_paths.extend([
            # 按 ID 组织的路径
            os.path.join(PATCHES_DIR, patch_id, patch_file),
            # 按 vllm 版本和 ID 组织的路径
            os.path.join(PATCHES_DIR, "vllm-0.14.1+empty", patch_id, patch_file)
        ])

    for path in possible_paths:
        if os.path.exists(path):
            return path, possible_paths

    return None, possible_paths

def apply_patch(patch_file, software_info, patch_id=None):
    """应用补丁到指定软件环境"""
    patch_path, possible_paths = find_patch_path(patch_file, software_info, patch_id)
    
    if not patch_path:
        print(f"错误: 找不到补丁文件: {patch_file}")
        print(f"尝试的路径: {possible_paths}")
        return False
    
    # 获取软件安装路径
    software_path = get_software_path(software_info)
    
    print(f"应用补丁到: {software_path}")
    print(f"使用补丁文件: {patch_path}")
    
    # 应用补丁
    try:
        # 首先检查补丁是否已经应用
        result = subprocess.run(
            ['git', 'apply', '--check', patch_path],
            cwd=software_path,
            capture_output=True,
            text=True
        )
        
        if result.returncode == 0:
            # 补丁可以应用，执行应用操作
            result = subprocess.run(
                ['git', 'apply', '--verbose', patch_path],
                cwd=software_path,
                capture_output=True,
                text=True
            )
            
            if result.returncode == 0:
                print(f"✅ 补丁 {patch_file} 应用成功")
                return True
            else:
                print(f"❌ 补丁 {patch_file} 应用失败:")
                print(f"错误输出: {result.stderr}")
                return False
        else:
            # 补丁已经应用或无法应用
            print(f"⚠️  补丁 {patch_file} 可能已经应用或与当前文件不匹配")
            print(f"检查输出: {result.stderr}")
            # 检查补丁是否已经生效
            if check_patch_applied(patch_file, software_info, patch_id=patch_id):
                print(f"✅ 补丁 {patch_file} 已经生效")
                return True
            else:
                print(f"❌ 补丁 {patch_file} 未生效")
                return False
    except Exception as e:
        print(f"❌ 应用补丁时发生错误: {e}")
        return False

def revert_patch(patch_file, software_info, patch_id=None):
    """回退已应用的补丁"""
    patch_path, possible_paths = find_patch_path(patch_file, software_info, patch_id)
    
    if not patch_path:
        print(f"错误: 找不到补丁文件: {patch_file}")
        print(f"尝试的路径: {possible_paths}")
        return False
    
    # 获取软件安装路径
    software_path = get_software_path(software_info)
    
    print(f"回退补丁: {software_path}")
    print(f"使用补丁文件: {patch_path}")
    
    # 回退补丁
    try:
        # 使用 git apply --reverse 命令回退补丁
        result = subprocess.run(
            ['git', 'apply', '--reverse', '--verbose', patch_path],
            cwd=software_path,
            capture_output=True,
            text=True
        )
        
        if result.returncode == 0:
            print(f"✅ 补丁 {patch_file} 回退成功")
            return True
        else:
            print(f"❌ 补丁 {patch_file} 回退失败:")
            print(f"错误输出: {result.stderr}")
            return False
    except Exception as e:
        print(f"❌ 回退补丁时发生错误: {e}")
        return False

def check_patch_applied(patch_file, software_info, check_revert=False, patch_id=None):
    """检查补丁是否生效或回退成功"""
    # 获取软件安装路径
    software_path = get_software_path(software_info)
    
    patch_path, _ = find_patch_path(patch_file, software_info, patch_id)
    
    if not patch_path:
        print(f"错误: 找不到补丁文件: {patch_file}")
        return False
    
    # 读取补丁文件内容，提取修改的文件和关键内容
    try:
        with open(patch_path, 'r', encoding='utf-8') as f:
            patch_content = f.read()
        
        # 提取修改的文件路径和关键内容
        modified_files = []
        file_changes = {}
        current_file = None
        for line in patch_content.split('\n'):
            if line.startswith('+++ b/'):
                file_path = line[6:]
                modified_files.append(os.path.join(software_path, file_path))
                current_file = os.path.join(software_path, file_path)
                file_changes.setdefault(current_file, {'added': [], 'removed': []})
            elif current_file and line.startswith('+') and not line.startswith('+++'):
                if line[1:].strip():
                    file_changes[current_file]['added'].append(line[1:])
            elif current_file and line.startswith('-') and not line.startswith('---'):
                if line[1:].strip():
                    file_changes[current_file]['removed'].append(line[1:])
        
        # 检查修改的文件是否存在
        if check_revert:
            print(f"检查补丁 {patch_file} 是否回退成功:")
        else:
            print(f"检查补丁 {patch_file} 是否生效:")
        
        for file_path in modified_files:
            if os.path.exists(file_path):
                print(f"✅ 文件 {file_path} 存在")
            else:
                print(f"❌ 文件 {file_path} 不存在")
                return False
        
        # 对于回退检查，我们只需要确认文件存在，因为git apply --reverse已经执行成功
        if check_revert:
            return True

        # 对于应用检查，确认新增内容已经进入目标文件，并且被删除的可执行代码不再保留。
        # 注释中的历史代码允许存在，方便记录兼容原因。
        for file_path, changes in file_changes.items():
            with open(file_path, 'r', encoding='utf-8') as f:
                file_lines = [content_line.strip() for content_line in f.readlines()]

            for added_line in changes['added']:
                stripped_added = added_line.strip()
                if stripped_added not in file_lines:
                    print(f"❌ 新增内容未生效: {file_path}: {stripped_added}")
                    return False

            for removed_line in changes['removed']:
                stripped_removed = removed_line.strip()
                if stripped_removed.startswith('#'):
                    continue
                if stripped_removed in file_lines:
                    print(f"❌ 旧内容仍作为可执行代码存在: {file_path}: {stripped_removed}")
                    return False

        return True
    except Exception as e:
        print(f"❌ 检查补丁时发生错误: {e}")
        return False

def load_model_patch_mapping():
    """加载 model_patch_mapping.json 文件"""
    mapping_file = os.path.join(PATCHES_DIR, 'model_patch_mapping.json')
    if not os.path.exists(mapping_file):
        return {}
    
    with open(mapping_file, 'r', encoding='utf-8') as f:
        try:
            return json.load(f)
        except json.JSONDecodeError as e:
            print(f"警告: model_patch_mapping.json 文件格式错误: {e}")
            return {}

def precheck_patches(software_patches):
    """预检查补丁是否能够成功应用或已经生效"""
    all_patches_valid = True
    patch_errors = {}

    for sp in software_patches:
        patch_id = sp.get('patch_id')
        software_info = sp.get('software', {})
        software_name = software_info.get('name')
        patches = sp.get('patches', [])

        for i, patch_file in enumerate(patches):
            print(f"\n检查补丁 {i+1}/{len(patches)}: {patch_file}")

            patch_path, _ = find_patch_path(patch_file, software_info, patch_id)
            if not patch_path:
                error_msg = f"找不到补丁文件: {patch_file}"
                print(f"❌ {error_msg}")
                patch_errors[patch_file] = error_msg
                all_patches_valid = False
                continue

            software_path = get_software_path(software_info)

            try:
                result = subprocess.run(
                    ['git', 'apply', '--check', patch_path],
                    cwd=software_path,
                    capture_output=True,
                    text=True
                )

                if result.returncode == 0:
                    print("✅ 补丁可以成功应用")
                    continue

                print("⚠️  补丁可能已经应用，检查是否生效")
                if check_patch_applied(patch_file, software_info, patch_id=patch_id):
                    print("✅ 补丁已经生效，预检查通过")
                    continue

                if software_name == "vllm-ascend":
                    print("⚠️  对于 vllm-ascend 补丁，直接检查文件是否存在")
                    if check_patch_applied(patch_file, software_info, patch_id=patch_id):
                        print("✅ 补丁已经生效，预检查通过")
                        continue

                error_msg = f"补丁无法应用: {result.stderr}"
                print(f"❌ {error_msg}")
                patch_errors[patch_file] = error_msg
                all_patches_valid = False
            except Exception as e:
                error_msg = f"检查补丁时发生错误: {e}"
                print(f"❌ {error_msg}")
                patch_errors[patch_file] = error_msg
                all_patches_valid = False

    return all_patches_valid, patch_errors

def run_patch_operation(software_patches, revert=False):
    """应用或回退补丁"""
    success = True

    for sp in software_patches:
        patch_id = sp.get('patch_id')
        software_info = sp.get('software', {})
        patches = sp.get('patches', [])

        for i, patch_file in enumerate(patches):
            print(f"\n{'='*60}")
            if revert:
                print(f"回退补丁 {i+1}/{len(patches)}: {patch_file}")
            else:
                print(f"处理补丁 {i+1}/{len(patches)}: {patch_file}")
            print(f"{'='*60}")

            if revert:
                if not revert_patch(patch_file, software_info, patch_id=patch_id):
                    success = False
            else:
                if not apply_patch(patch_file, software_info, patch_id=patch_id):
                    success = False

    return success

def verify_patch_operation(software_patches, revert=False):
    """验证补丁应用或回退状态"""
    success = True

    for sp in software_patches:
        patch_id = sp.get('patch_id')
        software_info = sp.get('software', {})
        patches = sp.get('patches', [])

        for i, patch_file in enumerate(patches):
            print(f"\n检查补丁 {i+1}/{len(patches)}: {patch_file}")
            if revert:
                if check_patch_applied(
                    patch_file,
                    software_info,
                    check_revert=True,
                    patch_id=patch_id
                ):
                    print("✅ 补丁回退成功")
                else:
                    print("❌ 补丁回退失败")
                    success = False
            else:
                if not check_patch_applied(patch_file, software_info, patch_id=patch_id):
                    print("❌ 补丁未生效")
                    success = False
                else:
                    print("✅ 补丁已生效")

    return success

def main():
    parser = argparse.ArgumentParser(description="根据 meta.json 自动应用补丁")
    parser.add_argument(
        'patch_id',
        nargs='?',
        help='补丁 ID 或模型名称（modelscope 的 id），如 minimax-2.5, MiniMax/MiniMax-M2.5'
    )
    parser.add_argument('--revert', action='store_true', help='回退已应用的补丁')
    parser.add_argument('--all', action='store_true', help='处理 meta.json 中的所有补丁配置')
    args = parser.parse_args()
    
    # 加载 meta.json
    meta_data = load_meta()
    
    # 加载模型补丁映射
    model_patch_mapping = load_model_patch_mapping()
    
    if args.all:
        patch_id = None
        software_patches = get_all_software_patches(meta_data)
    else:
        if not args.patch_id:
            parser.error("需要提供 patch_id，或使用 --all 处理所有补丁配置")

        # 检查输入是否是模型名称
        input_id = args.patch_id
        if input_id in model_patch_mapping:
            # 如果是模型名称，使用映射后的补丁 ID
            patch_id = model_patch_mapping[input_id]
            print(f"将模型名称 {input_id} 映射到补丁 ID: {patch_id}")
        else:
            # 否则，直接使用输入作为补丁 ID
            patch_id = input_id

        # 获取补丁文件列表和软件信息
        software_patches = get_patches_by_id(patch_id, meta_data)

    if not software_patches:
        if args.all:
            print("错误: meta.json 中没有可处理的补丁配置")
        else:
            print(f"错误: 找不到 ID 为 {patch_id} 的补丁配置")
        sys.exit(1)
    
    print("找到补丁配置:")
    if args.all:
        print("模式: 所有补丁配置")
    else:
        print(f"ID: {patch_id}")
    for i, sp in enumerate(software_patches, 1):
        software_info = sp.get('software', {})
        patches = sp.get('patches', [])
        print(
            f"软件 {i}: {software_info.get('name', '未知')} "
            f"v{software_info.get('version', '未知')} "
            f"(patch_id: {sp.get('patch_id', '未知')})"
        )
        print(f"环境: {software_info.get('env', '默认')}")
        print(f"补丁文件: {patches}")
    print()

    software_patches = filter_compatible_software_patches(software_patches)

    if not software_patches:
        print("⚠️  没有软件版本匹配的补丁配置，已跳过所有补丁")
        sys.exit(0)
    
    # 预检查所有补丁是否能够成功应用
    print(f"\n{'='*60}")
    print("预检查所有补丁是否能够成功应用:")
    print(f"{'='*60}")
    
    all_patches_valid, patch_errors = precheck_patches(software_patches)
    
    # 如果预检查失败，停止应用补丁
    if not all_patches_valid:
        print(f"\n{'='*60}")
        print("❌ 预检查失败，停止应用补丁")
        print("失败原因:")
        for patch_file, error_msg in patch_errors.items():
            print(f"- {patch_file}: {error_msg}")
        print(f"{'='*60}")
        sys.exit(1)
    
    # 预检查通过，执行操作
    print(f"\n{'='*60}")
    if args.revert:
        print("开始回退补丁:")
    else:
        print("开始应用补丁:")
    print(f"{'='*60}")
    
    success = run_patch_operation(software_patches, revert=args.revert)
    
    # 检查补丁状态
    if success:
        print(f"\n{'='*60}")
        if args.revert:
            print("检查补丁是否回退成功:")
        else:
            print("检查补丁是否生效:")
        print(f"{'='*60}")
        
        success = verify_patch_operation(software_patches, revert=args.revert)
    
    if success:
        if args.revert:
            print("\n✅ 所有补丁回退成功！")
        else:
            print("\n✅ 所有补丁应用成功且生效！")
        sys.exit(0)
    else:
        if args.revert:
            print("\n❌ 部分补丁回退失败！")
        else:
            print("\n❌ 部分补丁应用失败或未生效！")
        sys.exit(1)

if __name__ == "__main__":
    main()
