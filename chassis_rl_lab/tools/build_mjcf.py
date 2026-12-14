#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""sim URDF -> MuJoCo MJCF 生成器（chassis-rl 轮腿机器人）。

用途
----
把 ``assets/chassis-rl/urdf/chassis-rl-sim.urdf``（由 ``tools/build_sim_urdf.py`` 生成，
统一"绕世界 +y 右手定则正转、左右同号"约定）转成 MuJoCo 可直接加载的 MJCF。

为什么不直接用 MuJoCo 的 URDF 导入
----------------------------------
MuJoCo 3.17 能解析 URDF，但按 URDF 语义**当固定基座**导入：``base_link`` 被并入 world、
没有自由关节（实测 ``nq=10``、``nbody=11``，base 的 11.3 kg 惯量丢失），``<loop_joint>``
被静默忽略。本生成器显式做四件事：

1. 加 ``<freejoint>``，让 base_link 成为真正的浮基；
2. 保留 URDF 的 body 树 / joint 原点 / axis / 限位（**与 Isaac 里的关节值逐位一致**）；
3. 几何：碰撞用基本几何（box / cylinder，由 STL 包围盒推算），视觉可选原 STL 网格
   （``base_link.STL`` 有 46 MB，用 ``--no-visual-meshes`` 可跳过）；
4. 执行器：4 髋 ``motor``（±20 Nm）+ 2 轮 ``motor``（±4.92 Nm）+ 4 膝 ``position``
   （kp=1000 / kv=25，±40 Nm），与训练配置 ``robots/chassis_rl_cfg.py`` 对齐。

闭链怎么办
----------
**不建闭链**：与训练（PhysX）完全同构——4 个 knee 是被动随动关节，每个控制步由
``chassis_rl_lab.kinematics.FiveBarSolver`` 用实测 hip 角解出 knee 目标，再作为位置目标下发。
真正闭链（``<equality><connect>``）会和 knee 位置执行器互相打架，留作后续可选项。

用法
----
    python tools/build_mjcf.py
    python tools/build_mjcf.py --no-visual-meshes --friction 0.8 --hip-torque 20
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Iterable

import numpy as np

# --------------------------------------------------------------------------- #
# 路径（不依赖当前工作目录）
# --------------------------------------------------------------------------- #
PROJECT_ROOT = Path(__file__).resolve().parents[1]          # ...\chassis_rl_lab
PKG_ROOT = PROJECT_ROOT / "chassis_rl_lab"                  # ...\chassis_rl_lab\chassis_rl_lab
#: 当前训练资产（新版 CAD，由 tools/import_cad_urdf.py 生成；旧版 chassis-rl 保留可回退）
DEFAULT_ASSET_DIR = PKG_ROOT / "assets" / "chassis-v2"
DEFAULT_SIM_URDF = DEFAULT_ASSET_DIR / "urdf" / "chassis-rl-sim.urdf"
DEFAULT_OUT = DEFAULT_ASSET_DIR / "mjcf" / "chassis-rl.xml"
#: CAD 网格（随资产一起转存，改名后与规范 link 名一致）
DEFAULT_MESH_DIR = DEFAULT_ASSET_DIR / "meshes"

#: 关节名 -> (执行器类型, 力矩上限)；顺序即 MJCF 里 actuator 的声明顺序
HIP_ACTUATOR_LIMIT = 20.0     # Hz 级持续力矩上限（与 HIP_EFFORT_LIMIT 一致）
WHEEL_ACTUATOR_LIMIT = 4.92   # 与 WHEEL_EFFORT_LIMIT 一致
KNEE_EFFORT_LIMIT = 40.0
KNEE_KP = 1000.0              # 膝位置执行器 kp（与 KNEE_STIFFNESS 一致）
KNEE_KV = 25.0                # 膝位置执行器阻尼（与 KNEE_DAMPING 一致）

#: 关节顺序（与 chassis_rl_lab.kinematics 一致；这里硬编码避免 import 整个包）
HIP_ORDER = ("left_front_hip", "left_back_hip", "right_front_hip", "right_back_hip")
KNEE_ORDER = ("left_front_knee", "left_back_knee", "right_front_knee", "right_back_knee")
WHEEL_ORDER = ("wheel_left", "wheel_right")


# --------------------------------------------------------------------------- #
# 数学工具
# --------------------------------------------------------------------------- #
def rpy_to_quat(roll: float, pitch: float, yaw: float) -> tuple[float, float, float, float]:
    """URDF 的 rpy -> 四元数 (w, x, y, z)，约定 R = Rz(yaw) @ Ry(pitch) @ Rx(roll)。

    与 Isaac Lab 的 ``quat_from_euler_xyz(roll, pitch, yaw)`` 一致，也与 MuJoCo 的
    ``euler`` 属性一致。
    """
    cr, sr = math.cos(roll * 0.5), math.sin(roll * 0.5)
    cp, sp = math.cos(pitch * 0.5), math.sin(pitch * 0.5)
    cy, sy = math.cos(yaw * 0.5), math.sin(yaw * 0.5)
    return (
        cr * cp * cy + sr * sp * sy,
        sr * cp * cy - cr * sp * sy,
        cr * sp * cy + sr * cp * sy,
        cr * cp * sy - sr * sp * cy,
    )


def _rpy_of(elem: ET.Element | None, attr: str = "rpy") -> tuple[float, float, float]:
    if elem is None:
        return (0.0, 0.0, 0.0)
    raw = elem.get(attr)
    if not raw:
        return (0.0, 0.0, 0.0)
    vals = [float(v) for v in raw.split()]
    if len(vals) != 3:
        raise ValueError(f"{attr} 应为 3 个数，收到 {raw!r}")
    return (vals[0], vals[1], vals[2])


def _xyz_of(elem: ET.Element | None, attr: str = "xyz") -> tuple[float, float, float]:
    if elem is None:
        return (0.0, 0.0, 0.0)
    raw = elem.get(attr)
    if not raw:
        return (0.0, 0.0, 0.0)
    vals = [float(v) for v in raw.split()]
    if len(vals) != 3:
        raise ValueError(f"{attr} 应为 3 个数，收到 {raw!r}")
    return (vals[0], vals[1], vals[2])


def fmt(vals: Iterable[float], nd: int = 8) -> str:
    """格式化一组数字（去掉多余的 0，保持文本紧凑可读）。"""
    out = []
    for v in vals:
        s = f"{float(v):.{nd}f}".rstrip("0").rstrip(".")
        out.append("0" if s in ("-0", "") else s)
    return " ".join(out)


# --------------------------------------------------------------------------- #
# STL 包围盒（碰撞几何由网格包围盒推算）
# --------------------------------------------------------------------------- #
def stl_bbox(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """读二进制/ASCII STL，返回 (min_xyz, max_xyz)。大文件走 numpy 批量解析。

    注意：二进制 STL 每条记录是 **50 字节**（12 字节法向 + 36 字节顶点 + 2 字节属性），
    不能直接 ``reshape(-1, 12)``——那会按 48 字节等距切分，每两条就错位 2 字节。
    """
    data = path.read_bytes()
    if len(data) >= 84:
        n_tri = int(np.frombuffer(data, dtype=np.uint32, count=1, offset=80)[0])
        if n_tri > 0 and 84 + 50 * n_tri == len(data):
            rec = np.frombuffer(data, dtype=np.uint8, count=n_tri * 50, offset=84).reshape(n_tri, 50)
            arr = np.ascontiguousarray(rec[:, :48]).view(np.float32).reshape(n_tri, 12)
            verts = arr[:, 3:12].reshape(-1, 3).astype(np.float64)
            verts = verts[np.isfinite(verts).all(axis=1)]
            if verts.size:
                return verts.min(axis=0), verts.max(axis=0)
    # ASCII STL
    verts = []
    for line in data.decode("utf-8", errors="ignore").splitlines():
        parts = line.split()
        if len(parts) == 4 and parts[0].lower() == "vertex":
            verts.append([float(p) for p in parts[1:]])
    if not verts:
        raise RuntimeError(f"无法解析 STL: {path}")
    arr = np.asarray(verts, dtype=np.float64)
    return arr.min(axis=0), arr.max(axis=0)


# --------------------------------------------------------------------------- #
# URDF 解析
# --------------------------------------------------------------------------- #
class Link:
    def __init__(self, elem: ET.Element) -> None:
        self.name = elem.get("name")
        self.mass = 0.0
        self.inertial_pos = (0.0, 0.0, 0.0)
        self.inertial_rpy = (0.0, 0.0, 0.0)
        self.inertia = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)  # ixx ixy ixz iyy iyz izz
        inert = elem.find("inertial")
        if inert is not None:
            mass = inert.find("mass")
            self.mass = float(mass.get("value")) if mass is not None else 0.0
            self.inertial_pos = _xyz_of(inert.find("origin"))
            self.inertial_rpy = _rpy_of(inert.find("origin"))
            it = inert.find("inertia")
            if it is not None:
                self.inertia = tuple(
                    float(it.get(k, 0.0)) for k in ("ixx", "ixy", "ixz", "iyy", "iyz", "izz")
                )
        #: 碰撞/视觉几何：[(kind, mesh_file, origin_xyz, origin_rpy), ...]
        self.collisions = self._geoms(elem, "collision")
        self.visuals = self._geoms(elem, "visual")

    @staticmethod
    def _geoms(link: ET.Element, tag: str) -> list[tuple[str, str, tuple, tuple]]:
        out = []
        for g in link.findall(tag):
            mesh = g.find("geometry/mesh")
            if mesh is None:
                continue
            out.append(
                (
                    tag,
                    mesh.get("filename") or mesh.get("url") or "",
                    _xyz_of(g.find("origin")),
                    _rpy_of(g.find("origin")),
                )
            )
        return out


class Joint:
    def __init__(self, elem: ET.Element) -> None:
        self.name = elem.get("name")
        self.type = elem.get("type")
        self.parent = elem.find("parent").get("link")
        self.child = elem.find("child").get("link")
        self.origin_xyz = _xyz_of(elem.find("origin"))
        self.origin_rpy = _rpy_of(elem.find("origin"))
        self.axis = _xyz_of(elem.find("axis"), "xyz")
        limit = elem.find("limit")
        self.lower = float(limit.get("lower")) if limit is not None and limit.get("lower") else None
        self.upper = float(limit.get("upper")) if limit is not None and limit.get("upper") else None


def parse_urdf(path: Path) -> tuple[dict[str, Link], list[Joint], str]:
    root = ET.parse(path).getroot()
    links = {l.get("name"): Link(l) for l in root.findall("link")}
    joints = [Joint(j) for j in root.findall("joint")]
    name = root.get("name") or "chassis"
    return links, joints, name


# --------------------------------------------------------------------------- #
# 几何：由网格包围盒生成 box / cylinder
# --------------------------------------------------------------------------- #
class MeshBBoxCache:
    def __init__(self, mesh_dir: Path) -> None:
        self.mesh_dir = mesh_dir
        self._cache: dict[str, tuple[np.ndarray, np.ndarray] | None] = {}
        self._faces: dict[str, int] = {}

    def get(self, filename: str) -> tuple[np.ndarray, np.ndarray] | None:
        """``filename`` 为 URDF 里的 ../meshes/X.STL；返回 mesh 自身坐标系下的包围盒。"""
        key = Path(filename).name
        if key not in self._cache:
            path = self.mesh_dir / key
            self._cache[key] = stl_bbox(path) if path.is_file() else None
        return self._cache[key]

    def faces(self, filename: str) -> int:
        """三角面数（MuJoCo 的 STL 解码器上限是 20 万面）。"""
        key = Path(filename).name
        if key not in self._faces:
            path = self.mesh_dir / key
            self._faces[key] = stl_face_count(path) if path.is_file() else 0
        return self._faces[key]


def stl_face_count(path: Path) -> int:
    data = path.read_bytes()
    if len(data) >= 84:
        n_tri = int(np.frombuffer(data, dtype=np.uint32, count=1, offset=80)[0])
        if n_tri > 0 and 84 + 50 * n_tri == len(data):
            return n_tri
    return data.count(b"facet normal")


def stl_to_obj(stl_path: Path, obj_path: Path, ndigits: int = 6) -> dict:
    """把二进制 STL 转成 OBJ（顶点去重）。

    为什么需要：MuJoCo 的 **STL 解码器**限制单文件 20 万面，而 ``base_link.STL`` 有 92 万面；
    但 OBJ 加载器没有这个限制（实测 92 万面 2.4 s 可加载）。转换后只用于**视觉**，
    碰撞仍是基本几何，所以不影响物理。
    """
    data = stl_path.read_bytes()
    n_tri = int(np.frombuffer(data, dtype=np.uint32, count=1, offset=80)[0])
    if 84 + 50 * n_tri != len(data):
        raise RuntimeError(f"{stl_path} 不是标准二进制 STL，无法转换")
    rec = np.frombuffer(data, dtype=np.uint8, count=n_tri * 50, offset=84).reshape(n_tri, 50)
    arr = np.ascontiguousarray(rec[:, :48]).view(np.float32).reshape(n_tri, 12)
    verts = arr[:, 3:12].reshape(-1, 3).astype(np.float64)
    key = np.round(verts, ndigits)
    uniq, inv = np.unique(key, axis=0, return_inverse=True)
    faces = inv.reshape(n_tri, 3)

    obj_path.parent.mkdir(parents=True, exist_ok=True)
    with open(obj_path, "w", encoding="ascii") as f:
        chunk = 100_000
        for start in range(0, len(uniq), chunk):
            block = uniq[start:start + chunk]
            f.write("".join(f"v {v[0]:.{ndigits}f} {v[1]:.{ndigits}f} {v[2]:.{ndigits}f}\n" for v in block))
        for start in range(0, len(faces), chunk):
            block = faces[start:start + chunk]
            f.write("".join(f"f {t[0] + 1} {t[1] + 1} {t[2] + 1}\n" for t in block))
    return {"obj": str(obj_path), "n_tri": int(n_tri), "n_vert": int(len(uniq)), "mb": obj_path.stat().st_size / 1e6}


def _wheel_geom(
    bbox: tuple[np.ndarray, np.ndarray], origin_xyz: tuple, origin_rpy: tuple
) -> tuple[str, str, str]:
    """轮子：绕 y 轴的圆柱。半径取 x/z 最大值，半长取 y 半宽。"""
    lo, hi = bbox
    half = (hi - lo) * 0.5
    center = (lo + hi) * 0.5
    radius = float(max(half[0], half[2]))
    half_len = float(half[1])
    pos = tuple(origin_xyz[i] + center[i] for i in range(3))
    # 圆柱默认沿 z 轴；绕 x 轴 -90° 把 z 轴转到 y 轴
    return (
        f'type="cylinder" size="{fmt([radius, half_len])}" pos="{fmt(pos)}" quat="0.7071068 -0.7071068 0 0"',
        radius,
        half_len,
    )


def _box_geom(
    bbox: tuple[np.ndarray, np.ndarray], origin_xyz: tuple, origin_rpy: tuple
) -> str:
    lo, hi = bbox
    half = np.maximum((hi - lo) * 0.5, 1e-4)
    center = (lo + hi) * 0.5
    pos = tuple(origin_xyz[i] + center[i] for i in range(3))
    quat = rpy_to_quat(*origin_rpy)
    if abs(quat[0] - 1.0) < 1e-9:
        return f'type="box" size="{fmt(half)}" pos="{fmt(pos)}"'
    return f'type="box" size="{fmt(half)}" pos="{fmt(pos)}" quat="{fmt(quat)}"'


# --------------------------------------------------------------------------- #
# MJCF 生成
# --------------------------------------------------------------------------- #
HEADER = """<!--
  chassis-rl.xml —— MuJoCo 模型（自动生成，请勿手改）

  生成来源 : chassis_rl_lab/assets/chassis-rl/urdf/chassis-rl-sim.urdf
  生成命令 : python tools/build_mjcf.py

  与训练（Isaac Lab / PhysX）的对应关系：
    * 浮基 + 10 个单轴关节（4 hip + 4 knee + 2 wheel），关节轴统一绕世界 +y、左右同号；
    * **没有闭链约束**：4 个 knee 是被动随动关节，由 FiveBarSolver 用实测 hip 解算后
      作为位置目标下发（与 PhysX 训练侧完全同构）；
    * 执行器：hip / wheel 为力矩（±20 / ±4.92 Nm），knee 为位置（kp=1000, kv=25, ±40 Nm）；
    * 机器人自身不互撞（contype/conaffinity 设为 2/1），与训练 enabled_self_collisions=False 一致。
-->
"""


def build_mjcf(
    urdf_path: Path,
    out_path: Path,
    mesh_dir: Path,
    *,
    visual_meshes: bool = True,
    friction: float = 0.8,
    hip_damping: float = 2.0,
    knee_kp: float = 1000.0,
    knee_kv: float = 25.0,
    hip_torque: float = HIP_ACTUATOR_LIMIT,
    wheel_torque: float = WHEEL_ACTUATOR_LIMIT,
    timestep: float = 1.0 / 200.0,
    max_mesh_faces: int = 200_000,
    leg_collision: str = "mesh",
    convert_big_meshes: bool = True,
    condim: int = 6,
) -> dict:
    links, joints, robot_name = parse_urdf(urdf_path)
    bboxes = MeshBBoxCache(mesh_dir)

    children: dict[str, list[Joint]] = {}
    for j in joints:
        children.setdefault(j.parent, []).append(j)
    #: 轮子对应的 **link** 名（joint 名是 wheel_left，link 名是 left_wheel，别混用）
    wheel_links = {j.child for j in joints if j.name in WHEEL_ORDER}
    if len(wheel_links) != len(WHEEL_ORDER):
        raise RuntimeError(f"未找全轮子 link: {wheel_links}")
    roots = [name for name in links if name not in {j.child for j in joints}]
    if len(roots) != 1:
        raise RuntimeError(f"URDF 应有唯一根链接，实际 {roots}")
    base = roots[0]

    # 关节按 HIP/KNEE/WHEEL 的顺序重排，保证 actuator 顺序固定
    order = {**{n: i for i, n in enumerate(HIP_ORDER)}, **{n: i for i, n in enumerate(WHEEL_ORDER)},
             **{n: 100 + i for i, n in enumerate(KNEE_ORDER)}}
    for name in list(order):
        if name not in {j.name for j in joints}:
            raise RuntimeError(f"URDF 缺少关节 {name!r}")

    lines: list[str] = []
    add = lines.append

    add(f'<mujoco model="{robot_name}_mujoco">')
    meshdir = _relpath(mesh_dir, out_path.parent)
    add(f'  <compiler angle="radian" meshdir="{meshdir}" autolimits="true"/>')
    add(
        f'  <option timestep="{fmt([timestep], 6)}" cone="elliptic" impratio="10"'
        f' solver="Newton" iterations="100" tolerance="1e-10"/>'
    )
    add('  <size njmax="2000" nconmax="200"/>')
    add("  <default>")
    add('    <default class="collision">')
    #: contype=2 / conaffinity=1 → 机器人自身两两不接触（2&1=0），但与地面(1/2)接触。
    #: **condim=6 很关键**：MuJoCo 默认 condim=3 只有滑动摩擦，轮-地接触没有滚动/自旋阻力，
    #: 机器人一旦在起立过程获得一点速度就会永远匀速滑下去（实测 20 s 漂移 2.79 m）。
    #: condim=6 启用摩擦向量的第 2/3 项（自旋/滚动），漂移降到 0.08 m，倾角也从 3.4° 回到 0.9°。
    add(f'      <geom group="3" contype="2" conaffinity="1" friction="{friction} 0.02 0.01"'
        f' condim="{condim}" solref="0.01 1"/>')
    add("    </default>")
    add('    <default class="visual">')
    add('      <geom group="2" contype="0" conaffinity="0" density="0"/>')
    add("    </default>")
    add("  </default>")

    # ---------------- asset ----------------
    mesh_names: dict[str, str] = {}
    skipped_meshes: list[dict] = []
    converted_meshes: list[dict] = []
    if leg_collision not in ("box", "mesh"):
        raise ValueError(f"leg_collision 必须是 'box' 或 'mesh'，收到 {leg_collision!r}")
    need_meshes = visual_meshes or leg_collision == "mesh"
    if need_meshes:
        add("  <asset>")
        for link_name, link in links.items():
            for _, filename, _, _ in link.visuals:
                key = Path(filename).name
                if key in mesh_names:
                    continue
                if not (mesh_dir / key).is_file():
                    raise FileNotFoundError(f"缺少网格 {mesh_dir / key}（用 --no-visual-meshes 跳过视觉网格）")
                n_faces = bboxes.faces(filename)
                if n_faces > max_mesh_faces:
                    # MuJoCo 的 STL 解码器上限 20 万面：转 OBJ 仅用于视觉（OBJ 无此限制）
                    if visual_meshes and convert_big_meshes:
                        obj_name = f"{Path(key).stem}_converted.obj"
                        obj_path = mesh_dir / obj_name
                        src = mesh_dir / key
                        if not obj_path.is_file() or obj_path.stat().st_mtime < src.stat().st_mtime:
                            info = stl_to_obj(src, obj_path)
                            converted_meshes.append(info)
                        else:
                            converted_meshes.append({"obj": str(obj_path), "n_tri": n_faces, "reused": True})
                        mesh_names[key] = f"mesh_{Path(key).stem}"
                        add(f'    <mesh name="{mesh_names[key]}" file="{obj_name}"/>')
                        continue
                    skipped_meshes.append({"mesh": key, "faces": n_faces})
                    continue
                mesh_names[key] = f"mesh_{Path(key).stem}"
                add(f'    <mesh name="{mesh_names[key]}" file="{key}"/>')
        add('    <texture name="grid" type="2d" builtin="checker" rgb1="0.2 0.3 0.4" rgb2="0.3 0.45 0.55" width="512" height="512"/>')
        add('    <material name="grid" texture="grid" texrepeat="8 8" reflectance="0.1"/>')
        add("  </asset>")

    # ---------------- worldbody ----------------
    add("  <worldbody>")
    if visual_meshes:
        add('    <geom name="floor" type="plane" size="0 0 0.05" material="grid" contype="1" conaffinity="2" friction="' + f'{friction} 0.02 0.01" condim="3"/>')
    else:
        add(f'    <geom name="floor" type="plane" size="0 0 0.05" contype="1" conaffinity="2" friction="{friction} 0.02 0.01" condim="3"/>')
    add('    <light name="key" pos="2 -2 3" dir="-0.4 0.4 -1" directional="true" diffuse="0.7 0.7 0.7"/>')

    geom_summary: list[dict] = []
    joint_summary: list[dict] = []

    def emit_contents(link_name: str, indent: int) -> None:
        """只输出 body 内部内容（inertial / geoms / 子 body）；body 标签由调用方负责开合。"""
        pad = "  " * indent
        link = links[link_name]
        if link_name == base:
            add(f"{pad}<freejoint name=\"root\"/>")
        # 惯量：已旋转到 body 系，故不带 quat（MJCF 不允许 quat + fullinertia 并存）
        add(
            f'{pad}  <inertial pos="{fmt(link.inertial_pos)}" mass="{fmt([link.mass], 6)}"'
            f' fullinertia="{fmt(inertia_in_body_frame(link))}"/>'
        )

        # 视觉：优先网格；网格面数超限（MuJoCo STL 上限 20 万面）时退化为基本几何
        emitted_visual = False
        if visual_meshes:
            for _, filename, xyz, rpy in link.visuals:
                key = Path(filename).name
                if key not in mesh_names:
                    continue
                quat = rpy_to_quat(*rpy)
                attrs = f'pos="{fmt(xyz)}"'
                if abs(quat[0] - 1.0) > 1e-9:
                    attrs += f' quat="{fmt(quat)}"'
                add(f'{pad}  <geom class="visual" type="mesh" mesh="{mesh_names[key]}" {attrs}/>')
                emitted_visual = True
            if not emitted_visual:
                for _, filename, xyz, rpy in link.collisions:
                    bbox = bboxes.get(filename)
                    if bbox is None:
                        continue
                    if link_name in wheel_links:
                        geom_attrs, _, _ = _wheel_geom(bbox, xyz, rpy)
                    else:
                        geom_attrs = _box_geom(bbox, xyz, rpy)
                    add(f'{pad}  <geom class="visual" {geom_attrs}/>')

        # 碰撞几何：轮子用圆柱；腿用网格凸包（box 包围盒的角会戳到轮子下方）；
        # base_link 网格 92 万面超出 MuJoCo 上限，只能用 box 近似
        for _, filename, xyz, rpy in link.collisions:
            bbox = bboxes.get(filename)
            if bbox is None:
                raise FileNotFoundError(f"缺少 STL: {mesh_dir / Path(filename).name}")
            key = Path(filename).name
            if link_name in wheel_links:
                geom_attrs, radius, half_len = _wheel_geom(bbox, xyz, rpy)
                geom_summary.append({"link": link_name, "type": "cylinder", "radius": radius, "half_len": half_len})
            elif link_name != base and leg_collision == "mesh" and key in mesh_names:
                quat = rpy_to_quat(*rpy)
                geom_attrs = f'type="mesh" mesh="{mesh_names[key]}" pos="{fmt(xyz)}"'
                if abs(quat[0] - 1.0) > 1e-9:
                    geom_attrs += f' quat="{fmt(quat)}"'
                geom_summary.append({"link": link_name, "type": "mesh", "mesh": key})
            else:
                geom_attrs = _box_geom(bbox, xyz, rpy)
                lo, hi = bbox
                geom_summary.append({"link": link_name, "type": "box", "size": ((hi - lo) / 2).tolist()})
            add(f'{pad}  <geom class="collision" name="{link_name}_collision" {geom_attrs}/>')

        # 关节 + 子 body
        for j in sorted(children.get(link_name, []), key=lambda jj: order.get(jj.name, 999)):
            attrs = f'pos="{fmt(j.origin_xyz)}"'
            quat = rpy_to_quat(*j.origin_rpy)
            if abs(quat[0] - 1.0) > 1e-9:
                attrs += f' quat="{fmt(quat)}"'
            add(f"{pad}  <body name=\"{j.child}\" {attrs}>")
            is_wheel = j.name in WHEEL_ORDER
            joint_attrs = f'name="{j.name}" type="hinge" pos="0 0 0" axis="{fmt(j.axis)}"'
            if is_wheel:
                joint_attrs += ' limited="false"'
            elif j.lower is not None and j.upper is not None:
                joint_attrs += f' range="{fmt([j.lower])} {fmt([j.upper])}"'
            if j.name in HIP_ORDER:
                joint_attrs += f' damping="{fmt([hip_damping])}"'
            add(f"{pad}    <joint {joint_attrs}/>")
            joint_summary.append(
                {"name": j.name, "body": j.child, "axis": list(j.axis),
                 "range": [j.lower, j.upper] if not is_wheel else None}
            )
            emit_contents(j.child, indent + 2)
            add(f"{pad}  </body>")

    # 浮基 body：初始高度取名义高度（运行脚本会按 reset 条件覆盖 qpos）
    add(f'  <body name="{base}" pos="0 0 0.17161">')
    emit_contents(base, 3)
    add("  </body>")
    add("  </worldbody>")

    # ---------------- actuator ----------------
    add("  <actuator>")
    for name in HIP_ORDER:
        add(f'    <motor name="hip_{name}" joint="{name}" ctrlrange="{-hip_torque:g} {hip_torque:g}" gear="1"/>')
    for name in WHEEL_ORDER:
        add(f'    <motor name="wheel_{name}" joint="{name}" ctrlrange="{-wheel_torque:g} {wheel_torque:g}" gear="1"/>')
    for name in KNEE_ORDER:
        lo, hi = _joint_range(joints, name)
        add(
            f'    <position name="knee_{name}" joint="{name}" kp="{knee_kp:g}" kv="{knee_kv:g}"'
            f' ctrlrange="{fmt([lo])} {fmt([hi])}" forcerange="{-KNEE_EFFORT_LIMIT:g} {KNEE_EFFORT_LIMIT:g}"/>'
        )
    add("  </actuator>")
    add("</mujoco>")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        '<?xml version="1.0" encoding="utf-8"?>\n' + HEADER + "\n".join(lines) + "\n", encoding="utf-8"
    )

    return {
        "urdf": str(urdf_path),
        "out": str(out_path),
        "meshdir": meshdir,
        "n_body": len(links),
        "n_joint": len(joints),
        "actuator_order": {
            "hip": list(HIP_ORDER),
            "wheel": list(WHEEL_ORDER),
            "knee": list(KNEE_ORDER),
            "ctrl_slices": {"hip": [0, 4], "wheel": [4, 6], "knee": [6, 10]},
        },
        "joints": joint_summary,
        "geoms": geom_summary,
        "visual_meshes": visual_meshes,
        "skipped_meshes": skipped_meshes,
        "converted_meshes": converted_meshes,
        "condim": condim,
    }


def _joint_range(joints: list[Joint], name: str) -> tuple[float, float]:
    for j in joints:
        if j.name == name:
            if j.lower is None or j.upper is None:
                raise RuntimeError(f"knee {name!r} 缺少限位")
            return j.lower, j.upper
    raise KeyError(name)


def rot_mat(rpy: tuple[float, float, float]) -> np.ndarray:
    """R = Rz(yaw) @ Ry(pitch) @ Rx(roll)。"""
    r, p, y = rpy
    cr, sr = math.cos(r), math.sin(r)
    cp, sp = math.cos(p), math.sin(p)
    cy, sy = math.cos(y), math.sin(y)
    rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
    ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
    rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
    return rz @ ry @ rx


def inertia_in_body_frame(link: "Link") -> tuple[float, float, float, float, float, float]:
    """把 URDF 的惯性张量（在 inertial 系、带 rpy）旋转到 body 系。

    MuJoCo 的 ``<inertial>`` 不允许 ``quat`` 与 ``fullinertia`` 同时出现，所以这里显式
    做 ``I_body = R @ I @ R^T``，输出不带朝向的 fullinertia（顺序 ixx iyy izz ixy ixz iyz）。
    """
    ixx, ixy, ixz, iyy, iyz, izz = link.inertia
    i_mat = np.array([[ixx, ixy, ixz], [ixy, iyy, iyz], [ixz, iyz, izz]], dtype=np.float64)
    rot = rot_mat(link.inertial_rpy)
    i_body = rot @ i_mat @ rot.T
    i_body = 0.5 * (i_body + i_body.T)  # 数值对称化
    return (
        float(i_body[0, 0]),
        float(i_body[1, 1]),
        float(i_body[2, 2]),
        float(i_body[0, 1]),
        float(i_body[0, 2]),
        float(i_body[1, 2]),
    )


def _relpath(target: Path, start: Path) -> str:
    """相对路径（MuJoCo 的 meshdir 相对 XML 所在目录）；不同盘符时退回绝对路径。"""
    try:
        rel = Path(target).resolve().relative_to(Path(start).resolve())
        return rel.as_posix()
    except ValueError:
        pass
    try:
        import os

        rel = os.path.relpath(Path(target).resolve(), Path(start).resolve())
        return Path(rel).as_posix()
    except ValueError:
        return Path(target).resolve().as_posix()


# --------------------------------------------------------------------------- #
# 主流程
# --------------------------------------------------------------------------- #
def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8")
        except Exception:  # noqa: BLE001
            pass

    parser = argparse.ArgumentParser(description="sim URDF -> MuJoCo MJCF（chassis-rl 轮腿机器人）")
    parser.add_argument("--urdf", type=Path, default=DEFAULT_SIM_URDF, help="sim URDF 路径")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT, help="输出 MJCF 路径")
    parser.add_argument("--mesh-dir", type=Path, default=DEFAULT_MESH_DIR, help="STL 目录（用于包围盒/视觉网格）")
    parser.add_argument("--no-visual-meshes", action="store_true", help="不引用 STL 网格（纯基本几何，加载更快）")
    parser.add_argument(
        "--leg-collision",
        choices=("mesh", "box"),
        default="mesh",
        help="腿部碰撞几何：mesh = 网格凸包（贴合真实形状），box = 包围盒（角的形状会戳到轮子下方）",
    )
    parser.add_argument(
        "--no-convert-big-meshes",
        action="store_true",
        help="不把超过 20 万面的 STL 转成 OBJ（关掉后 base_link 视觉退化为 box，加载更快）",
    )
    parser.add_argument("--friction", type=float, default=0.8, help="轮-地摩擦系数")
    parser.add_argument("--hip-damping", type=float, default=2.0, help="髋关节被动阻尼（与训练 damping=2.0 一致）")
    parser.add_argument("--knee-kp", type=float, default=KNEE_KP, help="膝位置执行器 kp")
    parser.add_argument("--knee-kv", type=float, default=KNEE_KV, help="膝位置执行器阻尼")
    parser.add_argument("--hip-torque", type=float, default=HIP_ACTUATOR_LIMIT, help="髋力矩上限 [Nm]")
    parser.add_argument("--wheel-torque", type=float, default=WHEEL_ACTUATOR_LIMIT, help="轮力矩上限 [Nm]")
    parser.add_argument(
        "--condim",
        type=int,
        choices=(3, 4, 6),
        default=6,
        help="接触维度：6 = 含自旋/滚动摩擦（推荐，否则轮子没有滚动阻力会一直滑）；3 = 只有滑动摩擦",
    )
    args = parser.parse_args(argv)

    info = build_mjcf(
        args.urdf,
        args.out,
        args.mesh_dir,
        visual_meshes=not args.no_visual_meshes,
        friction=args.friction,
        hip_damping=args.hip_damping,
        knee_kp=args.knee_kp,
        knee_kv=args.knee_kv,
        hip_torque=args.hip_torque,
        wheel_torque=args.wheel_torque,
        leg_collision=args.leg_collision,
        convert_big_meshes=not args.no_convert_big_meshes,
        condim=args.condim,
    )

    print("[build_mjcf] 完成")
    print(f"  输入 URDF : {info['urdf']}")
    print(f"  输出 MJCF : {info['out']}")
    print(f"  meshdir   : {info['meshdir']}  (视觉网格: {'开' if info['visual_meshes'] else '关'})")
    print(f"  body {info['n_body']} 个 / joint {info['n_joint']} 个")
    print(f"  actuator 顺序: hip{info['actuator_order']['ctrl_slices']['hip']} "
          f"wheel{info['actuator_order']['ctrl_slices']['wheel']} knee{info['actuator_order']['ctrl_slices']['knee']}")
    print("  碰撞几何:")
    for g in info["geoms"]:
        if g["type"] == "cylinder":
            print(f"    {g['link']:18s} cylinder r={g['radius']:.4f} half_len={g['half_len']:.4f}")
        elif g["type"] == "mesh":
            print(f"    {g['link']:18s} mesh     {g['mesh']}")
        else:
            size = g["size"]
            print(f"    {g['link']:18s} box half=({size[0]:.4f}, {size[1]:.4f}, {size[2]:.4f})")
    if info["skipped_meshes"]:
        for s in info["skipped_meshes"]:
            print(f"  跳过网格 {s['mesh']}（{s['faces']} 面 > MuJoCo 上限）：视觉/碰撞退回基本几何")
    for s in info["converted_meshes"]:
        if s.get("reused"):
            print(f"  复用已转换 OBJ: {Path(s['obj']).name}（{s['n_tri']} 面，仅视觉）")
        else:
            print(f"  STL -> OBJ: {Path(s['obj']).name}  {s['n_tri']} 面 / {s['n_vert']} 顶点 / {s['mb']:.1f} MB（仅视觉）")

    # 侧车 JSON：给运行脚本/工具用（关节顺序、执行器切片、几何摘要）
    sidecar = args.out.with_suffix(".json")
    sidecar.write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"  侧车 JSON : {sidecar}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
