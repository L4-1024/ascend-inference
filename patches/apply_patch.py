#!/usr/bin/env python3
"""
补丁管理工具

根据 meta.json（按软件版本组织）自动检测环境、匹配软件版本、应用或回退补丁。

用法:
    # 自动检测当前环境，应用所有匹配当前已安装软件版本的补丁
    python apply_patch.py --all

    # 指定环境过滤
    python apply_patch.py --all --env ascend-infer

    # 应用某个补丁组（可能跨多个软件）
    python apply_patch.py -p minimax-2.5

    # 应用指定软件的所有补丁
    python apply_patch.py -s vllm

    # 回退某个补丁组
    python apply_patch.py -p minimax-2.5 --revert

    # 通过模型名称（ModelScope id）查找并应用对应补丁组
    python apply_patch.py MiniMax/MiniMax-M2.5
"""
import os
import json
import argparse
import subprocess
import sys

PATCHES_DIR = os.path.dirname(os.path.abspath(__file__))
META_FILE = os.path.join(PATCHES_DIR, 'meta.json')
MAPPING_FILE = os.path.join(PATCHES_DIR, 'model_patch_mapping.json')


# ---------------------------------------------------------------------------
# 数据加载
# ---------------------------------------------------------------------------

def load_meta():
    """加载 meta.json（软件版本维度）"""
    if not os.path.exists(META_FILE):
        print(f"错误: 找不到 meta.json: {META_FILE}")
        sys.exit(1)
    with open(META_FILE, 'r', encoding='utf-8') as f:
        try:
            return json.load(f)
        except json.JSONDecodeError as e:
            print(f"错误: meta.json 格式错误: {e}")
            sys.exit(1)


def load_model_mapping():
    """加载 model_patch_mapping.json（模型名称 → 补丁组 ID）"""
    if not os.path.exists(MAPPING_FILE):
        return {}
    with open(MAPPING_FILE, 'r', encoding='utf-8') as f:
        return json.load(f)


# ---------------------------------------------------------------------------
# 环境过滤
# ---------------------------------------------------------------------------

def filter_by_env(entries, env_name=None):
    """按环境名过滤 meta.json 条目。env_name 为 None 时不过滤。"""
    if env_name is None:
        return entries
    return [e for e in entries if e.get('env') == env_name]


# ---------------------------------------------------------------------------
# 软件版本检测与匹配
# ---------------------------------------------------------------------------

def get_pip_command(env_name):
    """获取指定 conda 环境的 pip 路径，不存在则回退到当前环境。"""
    if env_name:
        env_pip = f"/opt/mamba/envs/{env_name}/bin/pip"
        if os.path.exists(env_pip):
            return env_pip
    return sys.executable.replace('/bin/python', '/bin/pip')


def get_software_info(software_name, env_name=None):
    """
    查询指定软件的安装信息。
    返回 (version, location) 或 (None, None)。
    """
    pip_cmd = get_pip_command(env_name)
    try:
        result = subprocess.run(
            [pip_cmd, 'show', software_name],
            capture_output=True, text=True
        )
        if result.returncode != 0:
            return None, None
        version = None
        location = None
        for line in result.stdout.split('\n'):
            if line.startswith('Version:'):
                version = line.split(':', 1)[1].strip()
            elif line.startswith('Location:'):
                location = line.split(':', 1)[1].strip()
        return version, location
    except Exception:
        return None, None


def match_software_version(entry):
    """
    检查 meta.json 条目对应的软件是否已安装且版本匹配。
    返回 (matched: bool, installed_version: str|None, location: str|None)。
    """
    sw = entry.get('software', {})
    name = sw.get('name')
    expected = sw.get('version')
    env = entry.get('env')

    if not name:
        return False, None, None

    installed, location = get_software_info(name, env)
    if installed is None:
        return False, None, None

    if expected and installed != expected:
        return False, installed, location

    return True, installed, location


# ---------------------------------------------------------------------------
# 补丁路径解析
# ---------------------------------------------------------------------------

def resolve_patch_file(software_info, patch_group_id, patch_filename):
    """
    解析补丁文件的绝对路径。
    目录约定: patches/<name>-<version>/<patch_group_id>/<filename>
    """
    name = software_info['name']
    version = software_info['version']
    return os.path.join(PATCHES_DIR, f"{name}-{version}", patch_group_id, patch_filename)


# ---------------------------------------------------------------------------
# 目标数据结构
# ---------------------------------------------------------------------------

def build_targets(entries, patch_group=None, software_name=None):
    """
    从已过滤 + 版本匹配的条目中构建目标列表。
    每个目标包含完整的执行上下文（补丁文件路径、工作目录等）。
    返回 [{'entry', 'group', 'patch_files', 'cwd'}, ...]
    """
    targets = []
    for entry in entries:
        sw = entry['software']
        # 获取软件安装位置作为 patch 工作目录
        _, location = get_software_info(sw['name'], entry.get('env'))
        cwd = location or PATCHES_DIR

        for group in entry.get('patches', []):
            if patch_group and group['id'] != patch_group:
                continue
            if software_name and sw['name'] != software_name:
                continue

            patch_files = [
                resolve_patch_file(sw, group['id'], pf)
                for pf in group['patches']
            ]
            targets.append({
                'entry': entry,
                'group': group,
                'patch_files': patch_files,
                'cwd': cwd,
            })
    return targets


# ---------------------------------------------------------------------------
# 预检查
# ---------------------------------------------------------------------------

def precheck_patch(patch_file, cwd, revert=False):
    """
    通过 dry-run 检查补丁状态。
    apply 模式: 返回 True 表示可以应用（尚未应用）。
    revert 模式: 返回 True 表示可以回退（已经应用）。
    """
    flag = '-R' if revert else ''
    cmd = f"patch -p1 --dry-run {flag} < {patch_file}"
    result = subprocess.run(cmd, shell=True, capture_output=True, text=True, cwd=cwd)
    return result.returncode == 0


def precheck_all(targets, revert=False):
    """
    预检查所有待处理的补丁。
    返回 (all_ok, errors: dict[patch_file -> reason])。
    """
    errors = {}
    for t in targets:
        for pf in t['patch_files']:
            if not os.path.exists(pf):
                errors[pf] = "文件不存在"
                continue
            if not precheck_patch(pf, t['cwd'], revert=revert):
                if revert:
                    errors[pf] = "无法回退（可能未应用）"
                else:
                    errors[pf] = "无法应用（可能已应用或不兼容）"
    return len(errors) == 0, errors


# ---------------------------------------------------------------------------
# 执行 & 验证
# ---------------------------------------------------------------------------

def run_patch(patch_file, cwd, revert=False):
    """执行单个补丁的 apply 或 revert。"""
    flag = '-R' if revert else ''
    cmd = f"patch -p1 {flag} < {patch_file}"
    result = subprocess.run(cmd, shell=True, capture_output=True, text=True, cwd=cwd)
    return result.returncode == 0, result.stderr.strip()


def run_all(targets, revert=False):
    """对所有目标执行补丁操作。返回 (success, failures)。"""
    success = True
    failures = []
    for t in targets:
        sw = t['entry']['software']
        sw_label = f"{sw['name']}-{sw['version']}"
        group_id = t['group']['id']
        print(f"\n  软件: {sw_label}  补丁组: {group_id}  工作目录: {t['cwd']}")
        for pf in t['patch_files']:
            op = '回退' if revert else '应用'
            print(f"    {op}: {os.path.basename(pf)} ... ", end='', flush=True)
            ok, err = run_patch(pf, t['cwd'], revert)
            if ok:
                print("✅")
            else:
                print(f"❌ {err}")
                success = False
                failures.append((pf, err))
    return success, failures


def verify_all(targets, revert=False):
    """验证补丁操作结果。"""
    ok = True
    for t in targets:
        for pf in t['patch_files']:
            # 验证逻辑: 反向 dry-run 应该失败（说明补丁已生效/已回退）
            check = precheck_patch(pf, t['cwd'], revert=not revert)
            label = '回退' if revert else '应用'
            if not check:
                print(f"    ✅ {os.path.basename(pf)} 已{label}")
            else:
                print(f"    ❌ {os.path.basename(pf)} {label}失败")
                ok = False
    return ok


# ---------------------------------------------------------------------------
# 显示
# ---------------------------------------------------------------------------

def resolve_input_to_patch_group(input_id, mapping):
    """将用户输入解析为 patch_group id（支持模型名称映射）。"""
    if input_id in mapping:
        resolved = mapping[input_id]
        print(f"模型名称 {input_id} → 补丁组 {resolved}")
        return resolved
    return input_id


def print_targets(targets, mode_label):
    """打印将要处理的目标概览。"""
    print(f"\n模式: {mode_label}")
    print(f"共 {len(targets)} 个补丁组:\n")
    for i, t in enumerate(targets, 1):
        sw = t['entry']['software']
        print(f"  {i}. {sw['name']} v{sw['version']} "
              f"(env={t['entry'].get('env', '-')}) 组: {t['group']['id']}")
        for pf in t['patch_files']:
            print(f"     └─ {os.path.basename(pf)}")


def print_skipped(entries):
    """打印因版本不匹配而跳过的条目。"""
    for entry in entries:
        sw = entry['software']
        installed, _ = get_software_info(sw['name'], entry.get('env'))
        if installed is None:
            print(f"  ⚠️  跳过 {sw['name']} v{sw['version']}: 未安装")
        else:
            print(f"  ⚠️  跳过 {sw['name']}: 期望 v{sw['version']}, "
                  f"实际 v{installed}")


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="补丁管理工具 — 按软件版本组织，自动环境检测与版本匹配",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  %(prog)s --all                        应用所有匹配当前环境的补丁
  %(prog)s --all --env ascend-infer     指定环境过滤
  %(prog)s -p minimax-2.5              应用指定补丁组
  %(prog)s -s vllm                     应用 vllm 的所有补丁
  %(prog)s -p minimax-2.5 --revert     回退指定补丁组
  %(prog)s --all --revert              回退所有匹配补丁
  %(prog)s MiniMax/MiniMax-M2.5        通过模型名称应用补丁
        """
    )
    parser.add_argument('target', nargs='?',
                        help='补丁组 ID 或模型名称（ModelScope id）')
    parser.add_argument('--all', action='store_true',
                        help='处理所有匹配当前环境的补丁')
    parser.add_argument('-p', '--patch-group',
                        help='指定补丁组 ID')
    parser.add_argument('-s', '--software',
                        help='指定软件名称（如 vllm, sglang）')
    parser.add_argument('--env',
                        help='指定目标环境（如 ascend-infer, ascend-mind）')
    parser.add_argument('--revert', action='store_true',
                        help='回退已应用的补丁')
    parser.add_argument('--dry-run', action='store_true',
                        help='仅预检查，不实际执行')
    args = parser.parse_args()

    # 参数校验
    if not args.all and not args.target and not args.patch_group and not args.software:
        parser.error("需要指定 --all、补丁组 ID、--software 之一")

    # 加载数据
    meta = load_meta()
    mapping = load_model_mapping()

    # 确定操作目标
    patch_group = None
    if args.patch_group:
        patch_group = args.patch_group
    elif args.target:
        patch_group = resolve_input_to_patch_group(args.target, mapping)

    # Step 1: 环境过滤
    filtered = filter_by_env(meta, args.env)
    print(f"环境过滤: {args.env or '全部'} → {len(filtered)} 条软件版本记录")

    # Step 2: 软件版本匹配
    matched = []
    unmatched = []
    for entry in filtered:
        ok, installed, location = match_software_version(entry)
        if ok:
            matched.append(entry)
        else:
            unmatched.append(entry)

    print(f"版本匹配: {len(matched)} 条命中, {len(unmatched)} 条跳过")

    if unmatched:
        print("\n跳过的条目:")
        print_skipped(unmatched)

    if not matched:
        print("\n⚠️  没有匹配当前环境软件版本的补丁")
        sys.exit(0)

    # Step 3: 构建目标列表
    targets = build_targets(matched, patch_group=patch_group,
                            software_name=args.software)
    if not targets:
        if patch_group:
            scope = f"补丁组 '{patch_group}'"
        elif args.software:
            scope = f"软件 '{args.software}'"
        else:
            scope = "目标"
        print(f"\n❌ 未找到匹配的 {scope}")
        sys.exit(1)

    # 显示目标
    op = '回退' if args.revert else '应用'
    if args.all:
        mode = f"{op}所有匹配补丁"
    elif patch_group:
        mode = f"{op}补丁组: {patch_group}"
    else:
        mode = f"{op}软件: {args.software}"
    print_targets(targets, mode)

    # Step 4: 预检查
    print(f"\n{'=' * 60}")
    print("预检查:")
    print(f"{'=' * 60}")
    all_ok, errors = precheck_all(targets, revert=args.revert)
    if not all_ok:
        print("\n❌ 预检查失败:")
        for pf, reason in errors.items():
            print(f"  - {os.path.basename(pf)}: {reason}")
        if not args.dry_run:
            print("\n提示: 使用 --revert 回退已应用的补丁，或检查软件版本是否匹配")
        sys.exit(1)
    print("✅ 所有补丁预检查通过")

    if args.dry_run:
        print("\n--dry-run 模式，不实际执行")
        sys.exit(0)

    # Step 5: 执行
    print(f"\n{'=' * 60}")
    print(f"开始{op}补丁:")
    print(f"{'=' * 60}")
    success, failures = run_all(targets, revert=args.revert)

    # Step 6: 验证
    if success:
        print(f"\n{'=' * 60}")
        print(f"验证{op}结果:")
        print(f"{'=' * 60}")
        success = verify_all(targets, revert=args.revert)

    # 结果
    if success:
        print(f"\n✅ 所有补丁{op}成功！")
        sys.exit(0)
    else:
        print(f"\n❌ 部分补丁{op}失败:")
        for pf, err in failures:
            print(f"  - {os.path.basename(pf)}: {err}")
        sys.exit(1)


if __name__ == "__main__":
    main()
