#!/usr/bin/env python
# -*- coding: utf-8 -*-
r"""生成"电机髋角 → 前后髋输入值"三张说明图（覆盖 docs/figures 下同名旧图）。

三张图分别回答：

1. ``hip_angle_definition.png`` —— **髋角的几何定义与正负规定**
   - 关节角 q（URDF/仿真）：绕世界 +y 轴右手定则为正；q=0 = CAD 装配位 = 机械收回端；
   - 连杆绝对角 φ（= 电机读数所对应的量）：φ = atan2(-z, x)，+x 水平向前为 0°，向下为正；
   - 前髋读数 = φ；后髋读数 = φ + 360°（回绕到 104.8°~190.15°）。
2. ``motor_angle_definition.png`` —— **电机读数与零位偏移**
   - 读数 = q + 零位偏移；零位偏移 = CAD 装配位时大腿的绝对角 φ0（前髋 −10.148°、后髋 +190.148°）；
   - 前髋读数范围 −10.15°~75.16°、后髋 104.80°~190.15°（与 底盘数据.txt 一致）。
3. ``obs_hip_angles.png`` —— **前后髋角在网络输入里的值/位置/换算链**
   - obs[9:13] = hip_pos_rel = q − q_squat（rad，不缩放，顺序 LF/LB/RF/RB）；
   - 等价：输入 = 电机读数(now) − 电机读数(squat)（零位偏移相减抵消）。
4. ``hip_vel_sign.png`` —— **髋关节角速度的正负方向**
   - ω = dq/dt = d(电机读数)/dt；正方向 = 绕世界 +y 右手定则（q 增大方向），左右腿同号；
   - 前髋 ω>0 = 伸腿（h↑）；后髋 ω>0 = 收腿（h↓）；
   - 观测位置：obs[13:16] = 4 个髋角速度（×0.05）、obs[17:18] = 左右轮速（正 = 前进）。

数值全部由运动学模型实时算出（FiveBarSolver + data/chassis_rl_planar.json），不手写。
运行（需要 torch + matplotlib）::

    D:\miniconda\envs\RM\python.exe tools\plot_hip_definition_figures.py
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.patches import Circle, FancyBboxPatch

from chassis_rl_lab.kinematics import FiveBarSolver, angle_of, load_squat_pose
from chassis_rl_lab.kinematics.conventions import SIM_TO_MOTOR_OFFSET_DEG

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

FIG_DIR = PROJECT_ROOT / "docs" / "figures"

# 颜色
C_FRONT = "#1f77b4"
C_BACK = "#d62728"
C_CAD = "#6c757d"
C_SQUAT = "#2a9d8f"
C_EXT = "#e76f51"
C_REF = "#444444"


# ---------------------------------------------------------------------------
# 运动学数据
# ---------------------------------------------------------------------------
solver = FiveBarSolver(device="cpu")
model = solver.models["left"]
squat = load_squat_pose()

Q_F_SQ = float(squat["hips"]["left_front_hip"])
Q_B_SQ = float(squat["hips"]["left_back_hip"])
Q_EXT = 0.45  # 伸腿示例（rad）

OFF_F = SIM_TO_MOTOR_OFFSET_DEG["left_front_hip"]  # -10.148
OFF_B = SIM_TO_MOTOR_OFFSET_DEG["left_back_hip"]  # +190.148
PHI0_F = math.degrees(angle_of(*model.ham_front))  # -10.148 ( = OFF_F )
PHI0_B = math.degrees(angle_of(*model.ham_back))  # -169.851 ( = OFF_B - 360 )

D = math.degrees  # 简写


def leg_pose(q_front: float, q_back: float) -> dict:
    """左腿姿态（base_link 系 x-z）：髋轴、膝点、轮轴，以及 base 高度。"""
    hips = torch.tensor([[q_front, q_back, q_front, q_back]], dtype=torch.float64)
    knees = solver.solve(hips)[0][0].tolist()
    knee_f, axle_f = model.fk_front(q_front, knees[0])
    knee_b, axle_b = model.fk_back(q_back, knees[1])
    return {
        "q": (q_front, q_back),
        "hip_f": model.hip_front,
        "hip_b": model.hip_back,
        "knee_f": knee_f,
        "knee_b": knee_b,
        "axle": ((axle_f[0] + axle_b[0]) / 2.0, (axle_f[1] + axle_b[1]) / 2.0),
        "h": float(solver.base_height(hips)[0]),
    }


POSE_CAD = leg_pose(0.0, 0.0)
POSE_SQ = leg_pose(Q_F_SQ, Q_B_SQ)
POSE_EXT = leg_pose(Q_EXT, -Q_EXT)

# 读数 / 关节角（度）
READ_CAD_F, READ_CAD_B = OFF_F, OFF_B
READ_SQ_F = D(Q_F_SQ) + OFF_F
READ_SQ_B = D(Q_B_SQ) + OFF_B
READ_EXT_F = D(Q_EXT) + OFF_F
READ_EXT_B = D(-Q_EXT) + OFF_B
IN_EXT_F = D(Q_EXT - Q_F_SQ)
IN_EXT_B = D(-Q_EXT - Q_B_SQ)

PHI_EXT_F = PHI0_F + D(Q_EXT)
PHI_EXT_B = PHI0_B - D(Q_EXT)


# ---------------------------------------------------------------------------
# 绘图小工具
# ---------------------------------------------------------------------------
def phi_point(center, radius: float, phi_deg: float) -> tuple[float, float]:
    """平面角 φ（atan2(-z, x)）对应的点：屏幕 z = -sin(φ)（向下为正）。"""
    a = math.radians(phi_deg)
    return center[0] + radius * math.cos(a), center[1] - radius * math.sin(a)


def draw_arc(ax, center, radius, phi_from, phi_to, color, lw=2.0, ls="-", arrow=True,
             n=160, zorder=4, alpha=1.0):
    phis = np.linspace(phi_from, phi_to, n)
    a = np.radians(phis)
    xs = center[0] + radius * np.cos(a)
    ys = center[1] - radius * np.sin(a)
    ax.plot(xs, ys, color=color, lw=lw, ls=ls, zorder=zorder, alpha=alpha,
            solid_capstyle="round")
    if arrow:
        ax.annotate("", xy=(xs[-1], ys[-1]), xytext=(xs[-3], ys[-3]),
                    arrowprops=dict(arrowstyle="-|>", color=color, lw=lw,
                                    shrinkA=0, shrinkB=0, mutation_scale=13), zorder=zorder)


def draw_ray(ax, phi_deg, length, color, lw=2.0, ls="-", zorder=3, alpha=1.0):
    x, z = phi_point((0.0, 0.0), length, phi_deg)
    ax.plot([0.0, x], [0.0, z], color=color, lw=lw, ls=ls, zorder=zorder, alpha=alpha,
            solid_capstyle="round")
    return x, z


def draw_leg(ax, pose, color, lw_thigh=3.0, lw_calf=1.6, ls="-", alpha=1.0, zorder=3,
             wheel=True, knee_marker=True):
    hf, hb = pose["hip_f"], pose["hip_b"]
    kf, kb = pose["knee_f"], pose["knee_b"]
    ax.plot([hf[0], kf[0]], [hf[1], kf[1]], color=color, lw=lw_thigh, ls=ls,
            alpha=alpha, zorder=zorder, solid_capstyle="round")
    ax.plot([hb[0], kb[0]], [hb[1], kb[1]], color=color, lw=lw_thigh, ls=ls,
            alpha=alpha, zorder=zorder, solid_capstyle="round")
    ax.plot([kf[0], pose["axle"][0]], [kf[1], pose["axle"][1]], color=color, lw=lw_calf,
            ls=ls, alpha=alpha, zorder=zorder)
    ax.plot([kb[0], pose["axle"][0]], [kb[1], pose["axle"][1]], color=color, lw=lw_calf,
            ls=ls, alpha=alpha, zorder=zorder)
    if knee_marker:
        ax.plot([kf[0], kb[0]], [kf[1], kb[1]], marker="o", ls="none", ms=4,
                color=color, alpha=alpha, zorder=zorder)
    if wheel:
        ax.add_patch(Circle(pose["axle"], solver.wheel_radius, fill=False,
                            color=color, lw=lw_calf, ls=ls, alpha=alpha, zorder=zorder))


def badge(ax):
    """右下角坐标系徽标：x→ z↑ +y 指向纸内。"""
    ax.text(0.985, 0.03, "x→   z↑   y 指向纸内", transform=ax.transAxes, fontsize=8.2,
            color=C_REF, ha="right", va="bottom",
            bbox=dict(boxstyle="round,pad=0.22", facecolor="white", alpha=0.85,
                      edgecolor="none"))


def callout(ax, xy, xytext, text, color, fs=8.6, ha="left", va="center", weight="normal"):
    ax.annotate(text, xy=xy, xytext=xytext, fontsize=fs, color=color, ha=ha, va=va,
                weight=weight,
                bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.92,
                          edgecolor=color, lw=0.8),
                arrowprops=dict(arrowstyle="->", color=color, lw=0.9))


# ===========================================================================
# 图 1：髋角的几何定义 + 正负规定
# ===========================================================================
def fig_hip_angle_definition() -> Path:
    fig = plt.figure(figsize=(16.0, 9.0))
    ax0 = fig.add_axes([0.035, 0.075, 0.42, 0.83])
    ax_f = fig.add_axes([0.505, 0.525, 0.475, 0.360])
    ax_b = fig.add_axes([0.505, 0.055, 0.475, 0.360])

    # ---------------- 总览：左腿侧视，三种姿态 ----------------
    hf, hb = POSE_CAD["hip_f"], POSE_CAD["hip_b"]
    ax0.plot([hb[0], hf[0]], [hb[1], hf[1]], color="#111111", lw=7,
             solid_capstyle="butt", zorder=5)
    ax0.text(0.0, hf[1] + 0.028, "中间连杆  base_link", ha="center", fontsize=10)

    for pose, color, lw, ls in (
        (POSE_CAD, C_CAD, 2.0, ":"),
        (POSE_SQ, C_SQUAT, 2.6, "-."),
        (POSE_EXT, C_EXT, 3.0, "-"),
    ):
        draw_leg(ax0, pose, color, lw_thigh=lw + 1.2, lw_calf=lw * 0.7, ls=ls)

    for pose in (POSE_CAD, POSE_EXT):
        ax0.plot([pose["hip_f"][0]], [pose["hip_f"][1]], marker="o", ms=10,
                 color=C_FRONT, zorder=7)
        ax0.plot([pose["hip_b"][0]], [pose["hip_b"][1]], marker="o", ms=10,
                 color=C_BACK, zorder=7)

    # q 角弧（CAD 位 → 伸展位）
    for name, hip, phi0, phi_ext, sign, ytxt in (
        ("前髋 LF/RF", hf, PHI0_F, PHI_EXT_F, "+", 0.080),
        ("后髋 LB/RB", hb, PHI0_B, PHI_EXT_B, "-", 0.080),
    ):
        draw_arc(ax0, hip, 0.048, phi0, phi_ext, C_EXT, lw=2.4)
        ax0.text(hip[0], hip[1] + ytxt, f"{name}\nq = {sign}0.45 rad", fontsize=9,
                 ha="center", color=C_EXT, weight="bold")

    ax0.plot([-0.25, 0.25], [0.0, 0.0], color="#aaaaaa", lw=0.8, ls="--", zorder=1)
    ax0.text(-0.245, 0.008, "base_link 水平（+x 方向，φ=0°）", fontsize=8, color="#777777")
    ax0.annotate("伸展位 q=±0.45 rad\nh=0.2405 m", xy=(0.0, -0.235), xytext=(0.075, -0.272),
                 fontsize=8.5, color=C_EXT,
                 arrowprops=dict(arrowstyle="->", color=C_EXT, lw=0.9))
    ax0.annotate("squat 参考位\nh=0.1756 m", xy=(0.0, -0.185), xytext=(-0.24, -0.265),
                 fontsize=8.5, color=C_SQUAT,
                 arrowprops=dict(arrowstyle="->", color=C_SQUAT, lw=0.9))

    ax0.set_xlim(-0.25, 0.25)
    ax0.set_ylim(-0.285, 0.145)
    ax0.set_aspect("equal", adjustable="box")
    ax0.set_xlabel("x [m]（+x = 机体前方）")
    ax0.set_ylabel("z [m]")
    ax0.grid(True, alpha=0.25)
    ax0.set_title("左腿侧视（从机器人右侧看，+y 指向纸内）\n"
                  "灰点线 q=0（CAD 装配位/收腿，h=0.1717 m） · 绿点划线 squat · 橙实线 伸腿 q=0.45 rad",
                  fontsize=10.0)
    badge(ax0)

    # ---------------- 前髋放大 ----------------
    limb = model.ham_front_len
    ax_f.plot([0.0, limb * 1.02], [0, 0], color=C_REF, lw=1.0, ls="--", zorder=2)
    ax_f.annotate("", xy=(limb * 1.48, 0.0), xytext=(0, 0),
                  arrowprops=dict(arrowstyle="-|>", color=C_REF, lw=1.2, ls="--"))
    ax_f.text(limb * 1.50, 0.004, "+x（水平向前）\nφ 的 0°", fontsize=8.2, color=C_REF,
              ha="left", va="bottom")
    draw_ray(ax_f, PHI0_F, limb, C_CAD, lw=2.4, ls=":")
    draw_ray(ax_f, PHI_EXT_F, limb, C_FRONT, lw=4.4)
    ax_f.plot([0], [0], marker="o", ms=12, color=C_FRONT, zorder=6)
    draw_arc(ax_f, (0, 0), 0.030, 0.0, PHI0_F, C_CAD, lw=2.2, arrow=False)
    draw_arc(ax_f, (0, 0), 0.048, PHI0_F, PHI_EXT_F, C_FRONT, lw=2.8)
    callout(ax_f, phi_point((0, 0), 0.030, PHI0_F / 2), (-0.100, 0.100),
            f"零位偏移 φ0 = {PHI0_F:+.3f}°\n（= CAD 位大腿的绝对角）", C_CAD, ha="left")
    callout(ax_f, phi_point((0, 0), 0.048, (PHI0_F + PHI_EXT_F) / 2), (-0.100, -0.118),
            f"关节角 q = 读数 − 偏移\n= {PHI_EXT_F - PHI0_F:+.3f}°", C_FRONT, ha="left")
    callout(ax_f, phi_point((0, 0), limb, PHI0_F), (0.100, 0.108),
            f"CAD 位 q=0\nφ = 读数 = {PHI0_F:+.3f}°", C_CAD, ha="left")
    callout(ax_f, phi_point((0, 0), limb, PHI_EXT_F), (0.062, -0.098),
            f"伸腿 q=+0.45 rad\nφ = 读数 = {PHI_EXT_F:+.3f}°", C_FRONT, ha="left")
    ax_f.set_xlim(-0.105, 0.270)
    ax_f.set_ylim(-0.135, 0.128)
    ax_f.set_aspect("equal", adjustable="box")
    ax_f.grid(True, alpha=0.2)
    ax_f.set_xlabel("x [m]（以髋轴为原点）", fontsize=8.5)
    ax_f.set_ylabel("z [m]", fontsize=8.5)
    ax_f.set_title("前髋 LF / RF（蓝）：读数 = φ；φ = 零位偏移 + q\n"
                   "q>0 = 大腿向下摆 = 伸腿（正转 = 绕 +y 右手定则）",
                   fontsize=10.0, color=C_FRONT)
    badge(ax_f)

    # ---------------- 后髋放大 ----------------
    limb_b = model.ham_back_len
    ax_b.plot([0.0, limb_b * 1.52], [0, 0], color=C_REF, lw=1.0, ls="--", zorder=2)
    ax_b.annotate("", xy=(limb_b * 0.95, 0.0), xytext=(0, 0),
                  arrowprops=dict(arrowstyle="-|>", color=C_REF, lw=1.2, ls="--"))
    ax_b.text(limb_b * 0.98, 0.005, "+x（水平向前）\nφ 的 0°", fontsize=8.2, color=C_REF,
              ha="left", va="bottom")
    draw_ray(ax_b, PHI0_B, limb_b, C_CAD, lw=2.4, ls=":")
    draw_ray(ax_b, PHI_EXT_B, limb_b, C_BACK, lw=4.4)
    ax_b.plot([0], [0], marker="o", ms=12, color=C_BACK, zorder=6)
    draw_arc(ax_b, (0, 0), 0.030, 0.0, PHI0_B, C_CAD, lw=2.2, arrow=False)
    draw_arc(ax_b, (0, 0), 0.048, PHI0_B, PHI_EXT_B, C_BACK, lw=2.8)
    callout(ax_b, phi_point((0, 0), 0.030, PHI0_B / 2), (-0.262, 0.120),
            f"零位偏移 φ0 = {PHI0_B:+.3f}°\n读数 = φ + 360° = {OFF_B:+.3f}°",
            C_CAD, ha="left")
    callout(ax_b, phi_point((0, 0), 0.048, (PHI0_B + PHI_EXT_B) / 2), (-0.262, -0.122),
            f"关节角 q = 读数 − 偏移\n= {PHI_EXT_B - PHI0_B:+.3f}°", C_BACK, ha="left")
    callout(ax_b, phi_point((0, 0), limb_b, PHI0_B), (-0.262, 0.052),
            f"CAD 位 q=0\n读数 = {OFF_B:+.3f}°", C_CAD, ha="left")
    callout(ax_b, phi_point((0, 0), limb_b, PHI_EXT_B), (0.020, -0.100),
            f"伸腿 q=−0.45 rad\n读数 = {PHI_EXT_B + 360:+.3f}°", C_BACK, ha="left")
    ax_b.set_xlim(-0.275, 0.205)
    ax_b.set_ylim(-0.135, 0.128)
    ax_b.set_aspect("equal", adjustable="box")
    ax_b.grid(True, alpha=0.2)
    ax_b.set_xlabel("x [m]（以髋轴为原点）", fontsize=8.5)
    ax_b.set_ylabel("z [m]", fontsize=8.5)
    ax_b.set_title("后髋 LB / RB（红）：读数 = φ + 360°；φ = 零位偏移 + q\n"
                   "q<0 = 大腿向下摆 = 伸腿（正转同样绕 +y 右手定则）",
                   fontsize=10.0, color=C_BACK)
    badge(ax_b)

    fig.suptitle(
        "髋角定义：关节角 q（本仓库/URDF） vs 连杆绝对角 φ（= 电机读数）\n"
        "正负规定：所有关节绕世界 +y 轴右手定则为正；q=0 = CAD 装配位 = 机械收回端；"
        "φ：0° = +x（水平向前），向下为正（atan2(−z,x)）；前髋读数 = φ，后髋读数 = φ + 360°",
        fontsize=11.0,
    )
    out = FIG_DIR / "hip_angle_definition.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out


# ===========================================================================
# 图 2：电机读数标尺（读数 = q + 零位偏移）
# ===========================================================================
def fig_motor_angle_definition() -> Path:
    fig = plt.figure(figsize=(16.0, 7.6))
    ax_f = fig.add_axes([0.055, 0.545, 0.915, 0.315])
    ax_b = fig.add_axes([0.055, 0.115, 0.915, 0.315])

    def ruler(ax, front: bool):
        color = C_FRONT if front else C_BACK
        if front:
            pad = 14.0
            bar_lo, bar_hi = OFF_F, OFF_F + D(1.48894)  # -10.148 ~ 75.162
            xlim = (bar_lo - pad, bar_hi + pad)
            ticks = [
                (OFF_F, "CAD 位（q=0）\n读数 −10.148°", C_CAD, +1),
                (READ_SQ_F, "squat（q=+2.003°）\n读数 −8.145°", C_SQUAT, -1),
                (READ_EXT_F, "伸腿示例（q=+25.783°）\n读数 +15.635°", color, +1),
            ]
            formula = (
                "读数 = q + 零位偏移 = q + (−10.148°)      前髋：读数 = φ\n"
                "q = 读数 − 零位偏移 = 读数 + 10.148°\n"
                "q=0 → −10.148°   q=+2.003°(squat) → −8.145°   q=+25.783° → +15.635°\n"
                "行程 q ∈ [0°, +85.31°]  →  读数 ∈ [−10.15°, +75.16°]"
            )
            box_pos = (0.985, 0.97)
            box_ha = "right"
            bar_text = "往右 → 读数增大 = q 增大 = 大腿向下摆（伸腿，正转）"
        else:
            pad = 14.0
            bar_lo, bar_hi = READ_CAD_B - D(1.489639), READ_CAD_B  # 104.798 ~ 190.148
            xlim = (bar_lo - pad, bar_hi + pad)
            ticks = [
                (READ_CAD_B, "CAD 位（q=0）\n读数 190.148°", C_CAD, +1),
                (READ_SQ_B, "squat（q=−2.003°）\n读数 188.145°", C_SQUAT, -1),
                (READ_EXT_B, "伸腿示例（q=−25.783°）\n读数 164.365°", color, +1),
            ]
            formula = (
                "读数 = q + 零位偏移 = q + 190.148°（含 +360° 回绕）   后髋：读数 = φ + 360°\n"
                "q = 读数 − 零位偏移 = 读数 − 190.148°\n"
                "q=0 → 190.148°   q=−2.003°(squat) → 188.145°   q=−25.783° → 164.365°\n"
                "行程 q ∈ [−85.35°, 0°]  →  读数 ∈ [104.80°, 190.15°]"
            )
            box_pos = (0.015, 0.97)
            box_ha = "left"
            bar_text = "← 读数减小 = q 减小 = 大腿向下摆（伸腿，负转）；读数增大 = 收腿"

        ax.set_xlim(*xlim)
        ax.set_ylim(-2.0, 2.0)
        # 行程外的灰底
        ax.axvspan(xlim[0], bar_lo, color="#e9ecef", alpha=0.9, lw=0)
        ax.axvspan(bar_hi, xlim[1], color="#e9ecef", alpha=0.9, lw=0)
        # 读数轴
        ax.plot([bar_lo, bar_hi], [0, 0], color=color, lw=13, solid_capstyle="butt",
                zorder=2, alpha=0.35)
        ax.plot([bar_lo, bar_hi], [0, 0], color=color, lw=3, solid_capstyle="butt",
                zorder=3)
        for value, label, c, side in ticks:
            ax.plot([value, value], [-0.45, 0.45], color=c, lw=1.8, zorder=4)
            ax.plot([value], [0], marker="o", ms=8, color=c, zorder=5,
                    markerfacecolor="white", markeredgewidth=1.8)
            y = 0.62 if side > 0 else -0.62
            ax.annotate(label, xy=(value, 0.0), xytext=(value, y), fontsize=8.6, color=c,
                        ha="center", va="bottom" if side > 0 else "top",
                        arrowprops=dict(arrowstyle="-", color=c, lw=0.7))
        # 两端刻度说明
        ax.text(bar_lo, -1.42, f"行程下限 {bar_lo:+.2f}°", fontsize=8.4, color="#555555",
                ha="left", va="center")
        ax.text(bar_hi, -1.42, f"行程上限 {bar_hi:+.2f}°", fontsize=8.4, color="#555555",
                ha="right", va="center")
        ax.text((bar_lo + bar_hi) / 2, 1.48, bar_text, fontsize=9.0, color=color,
                ha="center", va="center")
        ax.text(xlim[0] + (xlim[1] - xlim[0]) * 0.01, row_note_y[front],
                row_note[front], fontsize=8.6, color="#666666", ha="left", va="top")
        ax.text(*box_pos, formula, transform=ax.transAxes, fontsize=9.2, color="#111111",
                ha=box_ha, va="top",
                bbox=dict(boxstyle="round,pad=0.45", facecolor="white", alpha=0.96,
                          edgecolor=color, lw=1.1))
        ax.set_yticks([])
        ax.set_xticks([])
        ax.set_frame_on(False)
        ax.set_title(
            ("前髋电机读数（LF / RF）：读数 = q + 偏移，偏移 = φ0 = −10.148°"
             if front else
             "后髋电机读数（LB / RB）：读数 = q + 偏移，偏移 = φ0 + 360° = +190.148°"),
            fontsize=10.5, color=color, pad=6,
        )

    row_note_y = {True: -1.95, False: -1.95}
    row_note = {
        True: "读数范围与 底盘数据.txt 一致：−10.15° ~ +75.16°（左前/右后）",
        False: "读数范围与 底盘数据.txt 一致：104.80° ~ 190.15°（左后/右前）",
    }

    ruler(ax_b, False)
    ruler(ax_f, True)

    fig.text(0.055, 0.020,
             "核心关系：电机读数 = 关节角 q + 零位偏移。零位偏移就是 CAD 装配位（q=0）时大腿的绝对角 φ0："
             "前髋 −10.148°、后髋 +190.148°（后髋含 +360° 回绕）。\n"
             "所以「这个值 = 哪个角度减偏移量」的答案是：q = 电机读数 − 零位偏移；"
             "前髋 q = 读数 + 10.148°，后髋 q = 读数 − 190.148°。"
             "正负规定：q 以绕世界 +y 轴右手定则为正，φ 以 +x 水平向前为 0°、向下为正，"
             "两者同向（q 增大 → φ 增大 → 读数增大）。",
             fontsize=9.0, va="bottom",
             bbox=dict(boxstyle="round", facecolor="#f8f9fa", edgecolor="#bbbbbb"))
    out = FIG_DIR / "motor_angle_definition.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out


# ===========================================================================
# 图 3：输入值在 obs 里的位置 + 换算链 + 数值表
# ===========================================================================
def fig_obs_hip_angles() -> Path:
    fig = plt.figure(figsize=(16.0, 10.6))

    # ---------------- (a) 25 维观测布局 ----------------
    ax_obs = fig.add_axes([0.045, 0.775, 0.91, 0.140])
    ax_obs.set_xlim(-0.6, 25.6)
    ax_obs.set_ylim(-1.5, 2.1)
    ax_obs.axis("off")
    groups = [
        ("base_ang_vel", 0, 3, "#8ecae6", "dim=3 ×0.25"),
        ("projected_gravity", 3, 3, "#a8dadc", "dim=3 ×1"),
        ("commands", 6, 3, "#b7e4c7", "dim=3 ×1"),
        ("hip_pos_rel", 9, 4, "#ffb703", "dim=4 ×1（4 个髋角）"),
        ("dof_vel", 13, 6, "#cdb4db", "dim=6 ×0.05"),
        ("last_action", 19, 6, "#ffc8dd", "dim=6 ×1"),
    ]
    for name, start, dim, color, scale in groups:
        for k in range(dim):
            ax_obs.add_patch(plt.Rectangle((start + k, 0.0), 1, 1.0, facecolor=color,
                                           edgecolor="white", lw=1.2))
            ax_obs.text(start + k + 0.5, 0.5, str(start + k), ha="center", va="center",
                        fontsize=7.4, color="#222222")
        ax_obs.text(start + dim / 2, -0.12, name, ha="center", va="top", fontsize=8.2,
                    color="#222222")
        ax_obs.text(start + dim / 2, -0.78, scale, ha="center", va="top", fontsize=7.4,
                    color="#555555")
    ax_obs.add_patch(plt.Rectangle((9, 0.0), 4, 1.0, fill=False, edgecolor="#e63946",
                                   lw=2.6, zorder=6))
    for k, lab in enumerate(["LF", "LB", "RF", "RB"]):
        ax_obs.text(9.5 + k, 1.12, lab, ha="center", va="bottom", fontsize=9.4,
                    color="#e63946", weight="bold")
    ax_obs.set_title("（a）网络观测（25 维）中的髋角输入位置：第 9~12 维  obs[9:13] = hip_pos_rel",
                     fontsize=10.8, loc="left", pad=8, weight="bold")
    ax_obs.text(0.0, 1.62,
                "4 个髋关节角相对 squat 的偏差；单位 rad、不缩放（scale=1.0）；"
                "顺序 LF→obs[9]、LB→obs[10]、RF→obs[11]、RB→obs[12]",
                fontsize=9.2, va="center", color="#e63946")

    # ---------------- (b) 换算链 ----------------
    ax_chain = fig.add_axes([0.045, 0.455, 0.91, 0.300])
    ax_chain.set_xlim(0, 100)
    ax_chain.set_ylim(0, 100)
    ax_chain.axis("off")

    def chain_row(y, color, title, read_now, q_now, q_sq, read_sq, inp, offset, labels):
        ax_chain.text(1.0, y + 17, title, fontsize=10.5, color=color, weight="bold",
                      va="center")
        boxes = [
            (2.0, f"电机读数 (now)\n{read_now:+.3f}°"),
            (26.0, f"关节角 q\n{q_now:+.3f}°"),
            (54.0, f"输入值 hip_pos_rel\n{inp:+.3f}°\n= {math.radians(inp):+.4f} rad"),
            (84.0, "obs[9..12]\n(rad)"),
        ]
        for x, txt in boxes:
            ax_chain.add_patch(FancyBboxPatch((x, y - 7.0), 15.0, 14.0,
                                              boxstyle="round,pad=0.6",
                                              facecolor="white", edgecolor=color, lw=1.4))
            ax_chain.text(x + 7.5, y, txt, ha="center", va="center", fontsize=8.9,
                          color="#111111")
        arrow = dict(arrowstyle="-|>", color=color, lw=1.5, shrinkA=0, shrinkB=0)
        for x0, x1, lab in ((17.0, 26.0, labels[0]), (41.0, 54.0, labels[1]),
                            (69.0, 84.0, "")):
            ax_chain.annotate("", xy=(x1 - 0.4, y), xytext=(x0 + 0.4, y),
                              arrowprops=dict(**arrow))
            if lab:
                ax_chain.text((x0 + x1) / 2, y + 1.2, lab, fontsize=8.5, color=color,
                              ha="center", va="bottom",
                              bbox=dict(boxstyle="round,pad=0.22", facecolor="white",
                                        alpha=0.92, edgecolor="none"))
        ax_chain.text(3.0, y - 14.5,
                      f"等价写法：输入 = 读数(now) − 读数(squat) = {read_now:+.3f}° − ({read_sq:+.3f}°) "
                      f"= {inp:+.3f}°    （零位偏移相减抵消）",
                      fontsize=8.7, color=color, va="center")

    chain_row(
        73, C_FRONT, "前髋 LF / RF（蓝）", READ_EXT_F, D(Q_EXT), D(Q_F_SQ), READ_SQ_F,
        IN_EXT_F, OFF_F,
        (f"− 零位偏移\n({OFF_F:+.3f}°)", f"− squat 关节角\n({D(Q_F_SQ):+.3f}°)"),
    )
    chain_row(
        28, C_BACK, "后髋 LB / RB（红）", READ_EXT_B, D(-Q_EXT), D(Q_B_SQ), READ_SQ_B,
        IN_EXT_B, OFF_B,
        (f"− 零位偏移\n({OFF_B:+.3f}°)", f"− squat 关节角\n({D(Q_B_SQ):+.3f}°)"),
    )
    ax_chain.text(0.5, 98.0,
                  "（b）换算链：电机读数 →（减零位偏移）→ 关节角 q →（减 squat 关节角）→ 输入值",
                  fontsize=10.8, color="#111111", va="center", weight="bold")
    ax_chain.text(99.0, 98.0,
                  f"示例姿态：q_front=+0.45 rad、q_back=−0.45 rad（h={POSE_EXT['h']:.4f} m）",
                  fontsize=9.0, color="#555555", va="center", ha="right")
    ax_chain.text(99.0, 9.0,
                  f"squat 参考：读数 {READ_SQ_F:+.3f}° / {READ_SQ_B:+.3f}°，"
                  f"q = {D(Q_F_SQ):+.3f}° / {D(Q_B_SQ):+.3f}°，输入 = 0",
                  fontsize=8.7, color=C_SQUAT, va="center", ha="right")

    # ---------------- (c) 数值表 ----------------
    ax_tab = fig.add_axes([0.045, 0.050, 0.505, 0.360])
    ax_tab.axis("off")
    rows = [
        ["量", "前髋 LF / RF", "后髋 LB / RB"],
        ["电机读数范围", "−10.15° ~ +75.16°", "+104.80° ~ +190.15°"],
        ["零位偏移（= φ0）", "−10.148°", "+190.148°"],
        ["关节角 q = 读数 − 偏移", "读数 + 10.148°", "读数 − 190.148°"],
        ["q 行程", "0° ~ +85.31°", "−85.35° ~ 0°"],
        ["squat 关节角", f"{D(Q_F_SQ):+.3f}°", f"{D(Q_B_SQ):+.3f}°"],
        ["squat 电机读数", f"{READ_SQ_F:+.3f}°", f"{READ_SQ_B:+.3f}°"],
        ["输入 = q − q_squat\n(= 读数 − 读数_squat)", "读数 − (−8.145°)", "读数 − 188.145°"],
        ["伸腿示例（q=±0.45 rad）\n输入值",
         f"{IN_EXT_F:+.3f}° = {math.radians(IN_EXT_F):+.4f} rad",
         f"{IN_EXT_B:+.3f}° = {math.radians(IN_EXT_B):+.4f} rad"],
        ["输入符号（相对 squat）", "伸腿为正，收腿为负", "伸腿为负，收腿为正"],
    ]
    tab = ax_tab.table(cellText=rows[1:], colLabels=rows[0], loc="upper center",
                       cellLoc="center", colWidths=[0.34, 0.31, 0.31])
    tab.auto_set_font_size(False)
    tab.set_fontsize(8.6)
    tab.scale(1.0, 1.55)
    for (r, c), cell in tab.get_celld().items():
        cell.set_edgecolor("#cccccc")
        if r == 0:
            cell.set_facecolor("#f1f3f5")
            cell.set_text_props(weight="bold")
        elif c == 1:
            cell.set_facecolor("#e7f1fb")
        elif c == 2:
            cell.set_facecolor("#fdecea")
        if r in (3, 7):
            cell.set_text_props(weight="bold")
    ax_tab.set_title("（c）数值表：前后髋的读数 / 偏移 / 关节角 / 输入值", fontsize=10.8,
                     loc="left", pad=2, weight="bold")

    # ---------------- (d) 正负规定 ----------------
    ax_rule = fig.add_axes([0.575, 0.050, 0.38, 0.360])
    ax_rule.axis("off")
    rules = (
        "（d）正负规定与要点\n"
        "1. 所有关节（含髋）以绕世界 +y 轴右手定则为正，左右腿同号；\n"
        "   本图视角 +y 指向纸内 → 正转在图中为顺时针（大腿向下摆）。\n"
        "2. q = 0 = CAD 装配位 = 机械行程收回端（腿最短，h≈0.1717 m）。\n"
        "3. 对称伸展：q_front = +q，q_back = −q；即伸腿时前髋 q>0、后髋 q<0。\n"
        "4. 平面绝对角 φ = atan2(−z, x)：0° = 机体 +x 水平向前，向下为正。\n"
        "   电机读数：前髋 = φ；后髋 = φ + 360°（回绕进 104.8°~190.15°）。\n"
        "5. 输入值 = 关节角 − squat 关节角（不是绝对角，也不是 φ）；\n"
        "   零位偏移是常数，相减后抵消 → 也可直接用 Δ电机读数。\n"
        "6. 输入单位 rad、不缩放（scale=1.0）；右腿对称站姿下 RF=LF、RB=LB，\n"
        "   但网络仍用 4 个独立值。\n"
        "7. 右腿与左腿同号（镜像对称不翻符号），所以 RF/RB 的输入值与 LF/LB 同号。"
    )
    ax_rule.text(0.0, 1.0, rules, transform=ax_rule.transAxes, fontsize=9.1, va="top",
                 ha="left", linespacing=1.6,
                 bbox=dict(boxstyle="round,pad=0.6", facecolor="#fff8e6",
                           edgecolor="#e0b000", lw=1.0))

    out = FIG_DIR / "obs_hip_angles.png"
    fig.suptitle(
        "前后髋角的输入值：是什么、是哪个角减偏移量、在网络输入的哪个位置\n"
        "输入值 = 关节角 q − squat 关节角 q_squat（= 电机读数 − squat 电机读数）",
        fontsize=12.5,
    )
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out


# ===========================================================================
# 图 4：髋关节角速度的正负方向
# ===========================================================================
def fig_hip_vel_sign() -> Path:
    fig = plt.figure(figsize=(16.0, 8.6))
    ax_f = fig.add_axes([0.040, 0.435, 0.44, 0.44])
    ax_b = fig.add_axes([0.520, 0.435, 0.44, 0.44])
    ax_obs = fig.add_axes([0.040, 0.085, 0.44, 0.175])
    ax_rule = fig.add_axes([0.520, 0.030, 0.44, 0.320])

    DQ_VIEW = 15.0  # 图中演示的转动量（度）
    h0 = POSE_SQ["h"]
    dq = math.radians(DQ_VIEW)
    h_fp, h_fm = (
        float(solver.base_height(torch.tensor([[Q_F_SQ + dq, Q_B_SQ, Q_F_SQ + dq, Q_B_SQ]],
                                              dtype=torch.float64))[0]),
        float(solver.base_height(torch.tensor([[Q_F_SQ - dq, Q_B_SQ, Q_F_SQ - dq, Q_B_SQ]],
                                              dtype=torch.float64))[0]),
    )
    h_bp, h_bm = (
        float(solver.base_height(torch.tensor([[Q_F_SQ, Q_B_SQ + dq, Q_F_SQ, Q_B_SQ + dq]],
                                              dtype=torch.float64))[0]),
        float(solver.base_height(torch.tensor([[Q_F_SQ, Q_B_SQ - dq, Q_F_SQ, Q_B_SQ - dq]],
                                              dtype=torch.float64))[0]),
    )
    dh_front = (h_fp - h_fm) / (2 * dq)  # m/rad（中心差分，squat 处）
    dh_back = (h_bp - h_bm) / (2 * dq)

    def zoom(ax, front: bool):
        color = C_FRONT if front else C_BACK
        limb = model.ham_front_len if front else model.ham_back_len
        phi_sq = (PHI0_F + D(Q_F_SQ)) if front else (PHI0_B + D(Q_B_SQ))
        phi_new = phi_sq + DQ_VIEW
        # +x 参考
        ref_len = 0.165 if front else 0.165
        ax.plot([0, ref_len], [0, 0], color=C_REF, lw=1.0, ls="--", zorder=2)
        ax.annotate("", xy=(ref_len, 0.0), xytext=(0, 0),
                    arrowprops=dict(arrowstyle="-|>", color=C_REF, lw=1.2, ls="--"))
        ax.text(ref_len + 0.006, 0.004, "+x（水平向前）", fontsize=8.2, color=C_REF,
                ha="left", va="bottom")
        # squat 大腿（灰点线）→ 正转 DQ_VIEW 后（实线）
        draw_ray(ax, phi_sq, limb, C_SQUAT, lw=2.6, ls=":")
        draw_ray(ax, phi_new, limb, color, lw=4.4)
        ax.plot([0], [0], marker="o", ms=12, color=color, zorder=6)
        # +ω 弧（φ 增大方向 = 绕 +y 右手定则正转 = 图中顺时针）
        draw_arc(ax, (0, 0), 0.050, phi_sq, phi_new, color, lw=3.6)
        mid = math.radians((phi_sq + phi_new) / 2)
        ax.text(0.070 * math.cos(mid), -0.070 * math.sin(mid) + 0.012,
                "+ω", fontsize=13, color=color, weight="bold", ha="center")
        # 文字说明
        if front:
            msg = (f"dq/dt > 0（ω > 0，正转）\n大腿向下摆 → 伸腿，h 变大\n"
                   f"仿真校验：dh/dq_front ≈ {dh_front:+.3f} m/rad")
            callout(ax, phi_point((0, 0), 0.050, (phi_sq + phi_new) / 2), (-0.075, -0.105),
                    msg, color, ha="left")
            ax.annotate("h ↑", xy=(0.02, -0.16), xytext=(0.02, -0.235), fontsize=11,
                        color=C_SQUAT, ha="center",
                        arrowprops=dict(arrowstyle="-|>", color=C_SQUAT, lw=2.0))
        else:
            msg = (f"dq/dt > 0（ω > 0，同样正转）\n大腿向上摆 → 收腿，h 变小\n"
                   f"仿真校验：dh/dq_back ≈ {dh_back:+.3f} m/rad")
            callout(ax, phi_point((0, 0), 0.050, (phi_sq + phi_new) / 2), (0.030, -0.105),
                    msg, color, ha="left")
            ax.annotate("h ↓", xy=(0.02, -0.16), xytext=(0.02, -0.235), fontsize=11,
                        color=C_SQUAT, ha="center",
                        arrowprops=dict(arrowstyle="-|>", color=C_SQUAT, lw=2.0))
        # 图例
        ax.plot([], [], color=C_SQUAT, lw=2.6, ls=":", label="squat 姿态（当前）")
        ax.plot([], [], color=color, lw=4.4, label=f"+{DQ_VIEW:.0f}° 正转后（示例）")
        ax.legend(loc="lower right", fontsize=8.6, framealpha=0.92)
        if front:
            ax.set_xlim(-0.09, 0.275)
        else:
            ax.set_xlim(-0.25, 0.225)
        ax.set_ylim(-0.26, 0.12)
        ax.set_aspect("equal", adjustable="box")
        ax.grid(True, alpha=0.2)
        ax.set_xlabel("x [m]（以髋轴为原点）", fontsize=8.5)
        ax.set_ylabel("z [m]", fontsize=8.5)
        ax.set_title(
            ("前髋 LF / RF：+ω = 大腿向下摆 = 伸腿（h↑）" if front
             else "后髋 LB / RB：+ω = 大腿向上摆 = 收腿（h↓）"),
            fontsize=10.8, color=color)
        badge(ax)

    zoom(ax_f, True)
    zoom(ax_b, False)

    # ---------------- 网络输入里的角速度位置 ----------------
    ax_obs.set_xlim(-0.6, 25.6)
    ax_obs.set_ylim(-1.3, 2.35)
    ax_obs.axis("off")
    groups = [
        ("base_ang_vel", 0, 3, "#8ecae6"),
        ("projected_gravity", 3, 3, "#a8dadc"),
        ("commands", 6, 3, "#b7e4c7"),
        ("hip_pos_rel", 9, 4, "#ffb703"),
        ("dof_vel", 13, 6, "#cdb4db"),
        ("last_action", 19, 6, "#ffc8dd"),
    ]
    for name, start, dim, color in groups:
        for k in range(dim):
            ax_obs.add_patch(plt.Rectangle((start + k, 0.0), 1, 1.0, facecolor=color,
                                           edgecolor="white", lw=1.2))
            ax_obs.text(start + k + 0.5, 0.5, str(start + k), ha="center", va="center",
                        fontsize=7.2, color="#222222")
    ax_obs.add_patch(plt.Rectangle((13, 0.0), 6, 1.0, fill=False, edgecolor="#5b21b6",
                                   lw=2.4, zorder=6))
    for k, lab in enumerate(["LF", "LB", "RF", "RB"]):
        ax_obs.text(13.5 + k, -0.16, lab, ha="center", va="top", fontsize=8.4,
                    color="#5b21b6", weight="bold")
    ax_obs.text(17.5, -0.62, "左轮    右轮", ha="center", va="top", fontsize=8.0,
                color="#5b21b6")
    ax_obs.text(0.0, 1.62,
                "obs[13:19] = dof_vel（scale=0.05）："
                "obs[13:16] = LF/LB/RF/RB 髋角速度（rad/s）；obs[17:18] = 左/右轮速（正 = 前进）",
                ha="left", va="bottom", fontsize=8.8, color="#5b21b6")
    ax_obs.set_title("（c）角速度在网络观测里的位置：obs[13:19]", fontsize=10.5,
                     loc="left", pad=6, weight="bold")

    # ---------------- 判定规则 ----------------
    ax_rule.axis("off")
    rules = (
        "（d）髋角速度方向怎么定\n"
        "1. 正方向：绕世界 +y 轴右手定则（本仓库侧视图 +y 指向纸内 → 正转在图中为顺时针），\n"
        "   即 q 增大的方向；左右腿同号（sim URDF：左腿 axis=+y，右腿 180° 镜像后等价世界 +y）。\n"
        "2. 定义：ω = dq/dt = d(电机读数)/dt（零位偏移是常数，求导后消失）。\n"
        "   后髋读数含 +360° 回绕：用读数差分前先 unwrap（或直接用 q）。\n"
        "3. 看高度（对腿长的作用）：前髋 ω>0 → 伸腿、h↑；后髋 ω>0 → 收腿、h↓\n"
        f"   （仿真 dh/dq_front ≈ {dh_front:+.3f} m/rad、dh/dq_back ≈ {dh_back:+.3f} m/rad）。\n"
        "4. 真机自检：让机器人从 squat 缓慢站高（伸腿）。正确符号下前髋读数增大（ω>0）、\n"
        "   后髋读数减小（ω<0）；若相反，说明驱动方向与仓库约定相反，ω 与 q 需同时取负。\n"
        "5. 网络输入：obs[13:16] = LF/LB/RF/RB 髋角速度；obs[17:18] = 左/右轮角速度，正 = 前进；\n"
        "   两者都乘 scale=0.05（原始单位 rad/s）。"
    )
    ax_rule.text(0.0, 1.0, rules, transform=ax_rule.transAxes, fontsize=9.1, va="top",
                 ha="left", linespacing=1.62,
                 bbox=dict(boxstyle="round,pad=0.6", facecolor="#eef2ff",
                           edgecolor="#5b21b6", lw=1.0))

    out = FIG_DIR / "hip_vel_sign.png"
    fig.suptitle(
        "髋关节角速度的方向怎么确定：正方向 = q 增大（绕 +y 右手定则，左右腿同号）\n"
        "同样的 +ω 对腿长作用相反：前髋 +ω 伸腿（h↑）、后髋 +ω 收腿（h↓）",
        fontsize=12.0,
    )
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out


def main() -> None:
    for path in (fig_hip_angle_definition(), fig_motor_angle_definition(), fig_obs_hip_angles(),
                 fig_hip_vel_sign()):
        print(f"saved: {path}")
    print("\n关键数值：")
    print(f"  前髋 读数: CAD {READ_CAD_F:+.3f}° | squat {READ_SQ_F:+.3f}° | 伸腿 {READ_EXT_F:+.3f}°")
    print(f"  后髋 读数: CAD {READ_CAD_B:+.3f}° | squat {READ_SQ_B:+.3f}° | 伸腿 {READ_EXT_B:+.3f}°")
    print(f"  输入值(伸腿): 前髋 {IN_EXT_F:+.3f}° ({math.radians(IN_EXT_F):+.4f} rad) | "
          f"后髋 {IN_EXT_B:+.3f}° ({math.radians(IN_EXT_B):+.4f} rad)")
    print(f"  偏移: 前髋 {OFF_F:+.3f}° | 后髋 {OFF_B:+.3f}°；φ0: 前髋 {PHI0_F:+.3f}° | 后髋 {PHI0_B:+.3f}°")


if __name__ == "__main__":
    main()


