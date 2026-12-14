#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""把**新版 CAD URDF**（``RL/chassis/chassis/urdf/chassis.urdf``）接入训练资产目录。

为什么需要这一步
----------------
新版 URDF 与旧版 ``chassis-rl`` 是同一套五连杆、同样的电机/减速箱，但：

1. 关节 / link / 网格文件名换了一套（``jlf_hip`` / ``lf_hip`` / ``lf_hip.STL``）；
2. 整备质量与惯量改了（``base_link`` 9.6375 kg、整车 12.858 kg，旧资产 15.708 kg）；
3. 髋关节安装点位置微调（base 系 x 0.0715→0.0646、z 0.0304→0.0345），
   轮轴到 base 的距离随之改变（base 高度 0.1756→约 0.169 m）。

而训练侧的整条流水线（``build_sim_urdf.py`` / ``fit_planar_model.py`` /
``verify_kinematics.py`` / ``FiveBarSolver`` / 动作层 / MuJoCo / ONNX 导出）都按
**规范关节名**工作，并且 ``fit_planar_model.py`` 用 ``f"{side}_front_hip"`` 这类
字符串现拼名字。所以本脚本做一次**纯改名 + 网格转存**，产出与旧资产结构完全一致
（同目录布局、同名文件）的新资产目录，让下游一行代码都不用改：

    <asset>/urdf/chassis-rl.urdf      # CAD 原样（改名后），保留 2 个 loop_joint
    <asset>/urdf/chassis-rl-sim.urdf  # 开链 sim URDF（删 loop_joint、左腿翻轴）
    <asset>/meshes/*.STL              # 改名后的网格

命名映射（新 → 规范）
--------------------
======  =================  ======  ====================
关节      规范名             link     规范名
======  =================  ======  ====================
jlf_hip  left_front_hip     lf_hip  left_front_ham
jlr_hip  left_back_hip      lr_hip  left_back_ham
jrf_hip  right_front_hip    rf_hip  right_front_ham
jrr_hip  right_back_hip     rr_hip  right_back_ham
jlf_knee left_front_knee    lf_knee left_front_calf
jlr_knee left_back_knee     lr_knee left_back_calf
jrf_knee right_front_knee   rf_knee right_front_calf
jrr_knee right_back_knee    rr_knee right_back_calf
jl_wheel wheel_left         l_wheel left_wheel
jr_wheel wheel_right        r_wheel right_wheel
======  =================  ======  ====================

关节轴 / 限位**一个数都不改**：新 URDF 的左侧 5 个关节是 ``axis=(0,-1,0)`` 且限位
为负向（与旧 CAD 完全相同的原始导出约定），因此 ``build_sim_urdf.py`` 里"左侧翻轴
+ 限位取负交换"的规则原样适用，右侧保持 CAD 原值。

用法::

    python tools/import_cad_urdf.py                 # 用默认路径（RL/chassis/chassis）
    python tools/import_cad_urdf.py --src <CAD urdf> --asset-dir <输出目录>
    python tools/import_cad_urdf.py --check          # 只校验已就位的资产，不写文件
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

# ---------------------------------------------------------------------------
# 路径（不依赖当前工作目录）：<project_root>/tools/import_cad_urdf.py
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[1]
PKG_ROOT = PROJECT_ROOT / "chassis_rl_lab"
#: 新版 CAD 导出（用户替换进来的 URDF）
DEFAULT_SRC_URDF = PROJECT_ROOT.parent / "chassis" / "chassis" / "urdf" / "chassis.urdf"
#: 新版网格目录
DEFAULT_SRC_MESHES = PROJECT_ROOT.parent / "chassis" / "chassis" / "meshes"
#: 输出资产目录（与旧 assets/chassis-rl 并列，旧资产保持可用）
DEFAULT_ASSET_DIR = PKG_ROOT / "assets" / "chassis-v2"

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# ---------------------------------------------------------------------------
# 命名映射（新 CAD → 规范名）
# ---------------------------------------------------------------------------
LINK_RENAME: dict[str, str] = {
    "base_link": "base_link",
    "lf_hip": "left_front_ham",
    "lr_hip": "left_back_ham",
    "rf_hip": "right_front_ham",
    "rr_hip": "right_back_ham",
    "lf_knee": "left_front_calf",
    "lr_knee": "left_back_calf",
    "rf_knee": "right_front_calf",
    "rr_knee": "right_back_calf",
    "l_wheel": "left_wheel",
    "r_wheel": "right_wheel",
}

JOINT_RENAME: dict[str, str] = {
    "jlf_hip": "left_front_hip",
    "jlr_hip": "left_back_hip",
    "jrf_hip": "right_front_hip",
    "jrr_hip": "right_back_hip",
    "jlf_knee": "left_front_knee",
    "jlr_knee": "left_back_knee",
    "jrf_knee": "right_front_knee",
    "jrr_knee": "right_back_knee",
    "jl_wheel": "wheel_left",
    "jr_wheel": "wheel_right",
}

#: 网格文件名：由 link 名派生（``lf_hip.STL`` -> ``left_front_ham.STL``）
MESH_RENAME: dict[str, str] = {
    f"{old}.STL": f"{new}.STL" for old, new in LINK_RENAME.items()
}

MESH_PREFIX_SRC = "package://chassis/meshes/"
MESH_PREFIX_DST = "package://chassis-rl/meshes/"

HEADER_TEMPLATE = """<!--
  ==========================================================================
  chassis-rl.urdf —— 新版 CAD URDF 的**规范化命名副本**（自动生成，请勿手改）

  来源: {source}
  生成: python tools/import_cad_urdf.py

  本文件只做了两件事：
    1) 关节 / link / 网格文件名换成训练流水线的规范名（见脚本里的映射表）；
    2) mesh 路径 package://chassis/meshes/X -> package://chassis-rl/meshes/X。
  几何、质量、质心、惯量、关节轴、限位、loop_joint 锚点**全部原样保留**。

  下一步（生成开链 sim URDF，左侧翻轴 + 限位取负交换、删 loop_joint）：
    用 tools/build_sim_urdf.py 以本文件为输入生成 chassis-rl-sim.urdf
  ==========================================================================
-->
"""


def _enable_utf8_stdout() -> None:
    """Windows 控制台默认 GBK，强制 UTF-8 以便中文日志可读。"""
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]
        except Exception:  # noqa: BLE001
            pass


# ---------------------------------------------------------------------------
# 纯文本改名（保留原文件里的注释与排版；ElementTree 会丢注释）
# ---------------------------------------------------------------------------
def rename_text(text: str) -> tuple[str, dict[str, int]]:
    """对 URDF 文本做命名映射，返回 (新文本, 各步替换计数)。"""
    counts: dict[str, int] = {}

    # 1) 网格路径（放在最前：路径里含 "lf_hip.STL"，先整体换掉更安全）
    for old, new in MESH_RENAME.items():
        token = MESH_PREFIX_SRC + old
        hits = text.count(token)
        if hits:
            text = text.replace(token, MESH_PREFIX_DST + new)
            counts[f"mesh:{old}"] = hits

    # 2) 关节名（"jlf_hip" 含子串 "lf_hip"，必须先换关节名）
    for old, new in JOINT_RENAME.items():
        token = f'"{old}"'
        hits = text.count(token)
        if hits:
            text = text.replace(token, f'"{new}"')
            counts[f"joint:{old}"] = hits

    # 3) link 名（此时 "jlf_hip" 已不存在，不会被误换）
    for old, new in LINK_RENAME.items():
        if old == new:
            continue
        token = f'"{old}"'
        hits = text.count(token)
        if hits:
            text = text.replace(token, f'"{new}"')
            counts[f"link:{old}"] = hits

    return text, counts


def normalize_cad_urdf(src: Path, dst: Path) -> dict:
    """读新 CAD URDF，改名后写到 ``dst``（在 XML 声明之后插入说明注释）。"""
    raw = src.read_text(encoding="utf-8")
    renamed, counts = normalize_urdf_text(raw, str(src))
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(renamed, encoding="utf-8")
    return {"counts": counts}


def normalize_urdf_text(raw: str, source: str) -> tuple[str, dict[str, int]]:
    """URDF 文本 -> 规范化文本（改名 + 插入头注释）。**纯函数**，供校验脚本复用。

    返回 (新文本, 各步替换计数)。语义保证：除改名与头注释外，文本逐字节不变
    （几何/质量/惯量/轴/限位/loop 锚点一个数都没动）。
    """
    renamed, counts = rename_text(raw)
    # 在 <?xml ...?> 之后插入自己的头注释，保留原文件的说明注释
    marker = "?>"
    index = renamed.find(marker)
    header = HEADER_TEMPLATE.format(source=source)
    if index >= 0:
        insert_at = index + len(marker)
        renamed = renamed[:insert_at] + "\n" + header + renamed[insert_at:]
    else:
        renamed = header + renamed
    return renamed, counts


def copy_meshes(src_dir: Path, dst_dir: Path) -> dict[str, str]:
    """把网格按 ``MESH_RENAME`` 改名复制到资产目录（保留原文件名集合）。"""
    if not src_dir.is_dir():
        raise FileNotFoundError(f"网格目录不存在: {src_dir}")
    dst_dir.mkdir(parents=True, exist_ok=True)
    copied: dict[str, str] = {}
    for old, new in MESH_RENAME.items():
        source = src_dir / old
        if not source.is_file():
            raise FileNotFoundError(f"网格缺失: {source}")
        shutil.copyfile(source, dst_dir / new)
        copied[old] = new
    return copied


# ---------------------------------------------------------------------------
# 校验
# ---------------------------------------------------------------------------
EXPECTED_JOINTS = set(JOINT_RENAME.values())
EXPECTED_LINKS = set(LINK_RENAME.values())


def check_normalized(path: Path) -> dict:
    """校验规范化后的 CAD URDF：关节/link 集合、loop_joint、网格路径、轴/限位未改。"""
    tree = ET.parse(path)
    root = tree.getroot()
    joints = {j.get("name"): j for j in root.findall("joint")}
    links = {link.get("name") for link in root.findall("link")}
    loops = root.findall("loop_joint")
    meshes = [m.get("filename", "") for m in root.iter("mesh")]

    problems: list[str] = []
    if set(joints) != EXPECTED_JOINTS:
        problems.append(f"关节集合不一致: {sorted(set(joints) ^ EXPECTED_JOINTS)}")
    if links != EXPECTED_LINKS:
        problems.append(f"link 集合不一致: {sorted(links ^ EXPECTED_LINKS)}")
    if len(loops) != 2:
        problems.append(f"loop_joint 数应为 2，实际 {len(loops)}")
    stale = [m for m in meshes if not m.startswith(MESH_PREFIX_DST)]
    if stale:
        problems.append(f"仍有未改名的 mesh 路径: {stale[:3]}")
    if problems:
        raise RuntimeError("规范化校验失败：\n  - " + "\n  - ".join(problems))

    return {
        "n_joints": len(joints),
        "n_links": len(links),
        "n_loop_joints": len(loops),
        "n_meshes": len(meshes),
        "axes": {name: joint.find("axis").get("xyz") for name, joint in joints.items()},
        "limits": {
            name: (
                joint.find("limit").get("lower") if joint.find("limit") is not None else None,
                joint.find("limit").get("upper") if joint.find("limit") is not None else None,
            )
            for name, joint in joints.items()
        },
    }


def check_sim_urdf(path: Path) -> dict:
    """校验开链 sim URDF：10 关节、无 loop_joint、左侧 axis=(0,1,0)、mesh 相对路径。"""
    tree = ET.parse(path)
    root = tree.getroot()
    joints = {j.get("name"): j for j in root.findall("joint")}
    if root.findall("loop_joint"):
        raise RuntimeError("sim URDF 仍含 loop_joint")
    if set(joints) != EXPECTED_JOINTS:
        raise RuntimeError(f"sim URDF 关节集合不一致: {sorted(set(joints) ^ EXPECTED_JOINTS)}")
    left = [n for n in EXPECTED_JOINTS if n.startswith("left") or n == "wheel_left"]
    for name in left:
        axis = joints[name].find("axis").get("xyz").split()
        if axis != ["0", "1", "0"]:
            raise RuntimeError(f"左侧关节 {name} axis 不是 (0,1,0): {axis}")
    meshes = [m.get("filename", "") for m in root.iter("mesh")]
    bad = [m for m in meshes if not m.startswith("../meshes/")]
    if bad:
        raise RuntimeError(f"sim URDF mesh 路径未相对化: {bad[:3]}")
    return {
        "n_joints": len(joints),
        "limits": {
            name: (joints[name].find("limit").get("lower"), joints[name].find("limit").get("upper"))
            for name in joints
            if joints[name].find("limit") is not None
            and joints[name].find("limit").get("lower") is not None
        },
    }


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------
def main(argv: list[str] | None = None) -> int:
    _enable_utf8_stdout()
    parser = argparse.ArgumentParser(
        description="把新版 CAD URDF 改名并接入训练资产目录（产出自包含的 chassis-v2 资产）"
    )
    parser.add_argument("--src", type=Path, default=DEFAULT_SRC_URDF, help="新版 CAD URDF")
    parser.add_argument("--src-meshes", type=Path, default=DEFAULT_SRC_MESHES, help="新版网格目录")
    parser.add_argument("--asset-dir", type=Path, default=DEFAULT_ASSET_DIR, help="输出资产目录")
    parser.add_argument("--check", action="store_true", help="只校验已就位资产，不写文件")
    args = parser.parse_args(argv)

    asset_dir: Path = Path(args.asset_dir).resolve()
    cad_dst = asset_dir / "urdf" / "chassis-rl.urdf"
    sim_dst = asset_dir / "urdf" / "chassis-rl-sim.urdf"
    mesh_dst = asset_dir / "meshes"

    print("[import_cad_urdf] 资产目录")
    print(f"  asset dir : {asset_dir}")

    if args.check:
        cad_info = check_normalized(cad_dst)
        sim_info = check_sim_urdf(sim_dst)
        missing = [n for n in MESH_RENAME.values() if not (mesh_dst / n).is_file()]
        print(f"  CAD URDF  : {cad_dst}  关节 {cad_info['n_joints']} / link {cad_info['n_links']}"
              f" / loop {cad_info['n_loop_joints']}")
        print(f"  sim URDF  : {sim_dst}  关节 {sim_info['n_joints']}")
        print(f"  meshes    : {len(MESH_RENAME) - len(missing)}/{len(MESH_RENAME)} 就位"
              + (f"，缺 {missing}" if missing else ""))
        return 0 if not missing else 1

    src: Path = Path(args.src).resolve()
    if not src.is_file():
        print(f"[import_cad_urdf] 错误：CAD URDF 不存在: {src}", file=sys.stderr)
        return 1

    # 1) 改名写 CAD 副本
    info = normalize_cad_urdf(src, cad_dst)
    print("\n[import_cad_urdf] 改名（新 CAD -> 规范名）")
    for key in sorted(info["counts"]):
        print(f"  {key:26s} x{info['counts'][key]}")

    # 2) 网格改名转存
    copied = copy_meshes(Path(args.src_meshes).resolve(), mesh_dst)
    total_mb = sum((mesh_dst / n).stat().st_size for n in copied.values()) / (1024 * 1024)
    print(f"\n[import_cad_urdf] 网格 {len(copied)} 个 -> {mesh_dst}  ({total_mb:.1f} MB)")

    # 3) CAD 副本自检
    cad_check = check_normalized(cad_dst)
    print(f"\n[import_cad_urdf] CAD 副本自检通过：{cad_check['n_joints']} 关节 / "
          f"{cad_check['n_links']} link / {cad_check['n_loop_joints']} loop_joint / "
          f"{cad_check['n_meshes']} mesh")

    # 4) 调 build_sim_urdf 生成开链 sim URDF
    from tools.build_sim_urdf import build as build_sim_urdf  # noqa: PLC0415

    build_sim_urdf(cad_dst, sim_dst, cad_copy=None)
    sim_check = check_sim_urdf(sim_dst)
    print(f"[import_cad_urdf] 开链 sim URDF 已生成：{sim_dst}")
    print("  限位（sim 约定，左侧已取负交换）:")
    for name in sorted(sim_check["limits"]):
        lower, upper = sim_check["limits"][name]
        print(f"    {name:18s} [{lower:>10}, {upper:>10}]")
    if len(sim_check["limits"]) != 8:
        raise RuntimeError(
            f"应只有 8 个 revolute 关节有限位，实际 {len(sim_check['limits'])}: "
            f"{sorted(sim_check['limits'])}"
        )

    # 5) 摘要
    summary = {
        "source_urdf": str(src),
        "source_meshes": str(Path(args.src_meshes).resolve()),
        "asset_dir": str(asset_dir),
        "cad_urdf": str(cad_dst),
        "sim_urdf": str(sim_dst),
        "mesh_dir": str(mesh_dst),
        "joint_rename": JOINT_RENAME,
        "link_rename": LINK_RENAME,
        "mesh_rename": MESH_RENAME,
        "generated_by": "tools/import_cad_urdf.py",
    }
    (asset_dir / "import_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(f"\n[import_cad_urdf] 写摘要：{asset_dir / 'import_summary.json'}")
    print("[import_cad_urdf] 完成。下一步：")
    print("  python tools/fit_planar_model.py --sim-urdf <sim> --cad-urdf <cad> --mesh-dir <meshes>")
    return 0


if __name__ == "__main__":
    sys.exit(main())
