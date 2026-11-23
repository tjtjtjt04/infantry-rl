"""放大标注"减去偏移量后的电机角 m 是哪个角"：docs/figures/motor_angle_zoom.png。

左/右两个面板（LF、LB），局部坐标（髋轴为原点）：
- 黑色箭头：中间连杆向外方向（角度参考 0°）；
- 灰色虚线：收腿姿态（q=0）的大腿连杆；
- 彩色实线：当前姿态大腿连杆（示例 q_ext=0.45 rad）；
- **粗弧线**：从中间连杆向外方向转到当前大腿连杆的角 = 电机角 m
  （= 电机读数减去偏移量后的那个角；逆时针为正；收腿时正、伸展时负）。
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

from chassis_rl_lab.kinematics import FiveBarSolver

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

OUT_PATH = PROJECT_ROOT / "docs" / "figures" / "motor_angle_zoom.png"


def hip_geometry(solver, is_front: bool, q_ext: float):
    """返回 (髋轴, 膝点) 的局部坐标（髋轴为原点；LB 已镜像到 +x'）。"""
    model = solver.models["left"]
    q = torch.tensor([[q_ext, -q_ext, q_ext, -q_ext]], dtype=torch.float64)
    knees = solver.solve(q)[0][0].tolist()
    if is_front:
        hip = model.hip_front
        knee, _ = model.fk_front(q_ext, knees[0])
        sign = 1.0
    else:
        hip = model.hip_back
        knee, _ = model.fk_back(-q_ext, knees[1])
        sign = -1.0
    # 局部坐标 + LB 镜像，使"中间连杆向外方向"始终是 +x'
    local_hip = (0.0, 0.0)
    local_knee = (sign * (knee[0] - hip[0]), knee[1] - hip[1])
    return local_hip, local_knee


def motor_deg(v) -> float:
    """相对中间连杆向外方向（+x'）的电机角，逆时针为正（度）。"""
    return math.degrees(math.atan2(v[1], v[0]))


def draw_hip(ax, knee_q0, knee_now, is_front: bool, color, title, obs_idx):
    m_q0 = motor_deg(knee_q0)
    m_now = motor_deg(knee_now)

    # 中间连杆向外方向（0°）
    ax.annotate("", xy=(0.055, 0.0), xytext=(0, 0),
                arrowprops=dict(arrowstyle="-|>", color="#222222", lw=3.2))
    ax.text(0.058, 0.006, "中间连杆向外方向 = 0°", fontsize=9, color="#222222")

    # 收腿大腿（q=0，灰虚线）与当前大腿（实线）
    ax.plot([0, knee_q0[0]], [0, knee_q0[1]], color="#8a8a8a", lw=2.6, ls="--")
    ax.plot([0, knee_now[0]], [0, knee_now[1]], color=color, lw=4.2)
    ax.plot([0], [0], marker="o", ms=13, color=color, zorder=5)

    r = 0.042
    # 弧 1：0° → 收腿大腿（灰）= 收腿时的电机角
    ang = np.deg2rad(np.linspace(0.0, m_q0, 40))
    ax.plot(r * np.cos(ang), r * np.sin(ang), color="#8a8a8a", lw=2.6)
    ax.annotate(
        f"m(收腿) = {m_q0:+.1f}°",
        xy=(r * math.cos(np.deg2rad(m_q0)), r * math.sin(np.deg2rad(m_q0))),
        xytext=(0.028, 0.036),
        fontsize=9, color="#666666",
        arrowprops=dict(arrowstyle="->", color="#8a8a8a", lw=1.0),
    )

    # 弧 2（重点）：0° → 当前大腿 = 电机角 m（当前）
    ang = np.deg2rad(np.linspace(0.0, m_now, 80))
    ax.plot(r * np.cos(ang), r * np.sin(ang), color=color, lw=3.6)
    ax.annotate("", xy=(r * math.cos(np.deg2rad(m_now)), r * math.sin(np.deg2rad(m_now))),
                xytext=(r * math.cos(np.deg2rad(m_now - 3.0)), r * math.sin(np.deg2rad(m_now - 3.0))),
                arrowprops=dict(arrowstyle="-|>", color=color, lw=3.6))
    mid = math.radians(m_now / 2)
    ax.annotate(
        f"电机角 m(当前) = {m_now:+.1f}°\n（= 电机读数 − 偏移量）",
        xy=(r * math.cos(mid), r * math.sin(mid)),
        xytext=(0.052, -0.038),
        fontsize=10, color=color,
        arrowprops=dict(arrowstyle="->", color=color, lw=1.2),
    )

    ax.set_xlim(-0.022, 0.115)
    ax.set_ylim(-0.062, 0.052)
    ax.set_aspect("equal", adjustable="box")
    ax.grid(True, alpha=0.3)
    ax.set_xlabel("x' 相对髋轴 [m]（中间连杆向外 = +x'）")
    ax.set_ylabel("z 相对髋轴 [m]")
    ax.set_title(title, fontsize=11.5)
    return m_q0, m_now


fig, axes = plt.subplots(1, 2, figsize=(14, 6.4))
solver = FiveBarSolver(device="cpu")

# 收腿（q=0，作为零位参考）与当前伸展（q_ext=0.45）
_, kf_q0 = hip_geometry(solver, True, 0.0)
_, kb_q0 = hip_geometry(solver, False, 0.0)
_, kf_now = hip_geometry(solver, True, 0.45)
_, kb_now = hip_geometry(solver, False, 0.45)

draw_hip(axes[0], kf_q0, kf_now, True, "#1f77b4",
         "左前髋 LF（left_front_hip）", 9)
draw_hip(axes[1], kb_q0, kb_now, False, "#d62728",
         "左后髋 LB（left_back_hip）", 10)

fig.suptitle(
    "要标注的角：电机角 m = 中间连杆向外方向（0°）与大腿连杆的夹角（逆时针为正，减偏移后的电机角）\n"
    "灰虚线 = 收腿姿态 q=0；彩色实线 = 当前姿态（示例 q_ext=0.45 rad）",
    fontsize=11.5,
)
fig.tight_layout(rect=(0, 0, 1, 0.90))
OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(OUT_PATH, dpi=160)
print(f"saved: {OUT_PATH}")
