"""标注"原始电机读数 β（减偏移之前）"是哪个角：docs/figures/motor_angle_raw.png。

两个面板（LF/LB），局部坐标（髋轴为原点，中间连杆向外为 +x'）：
- 黑色实线箭头：中间连杆向外方向；
- 灰色虚线：**电机零位方向**（原始读数 0° 的方向；由电机驱动/机械零位决定，图中以 β0 表示）；
- 彩色实线：大腿连杆（当前姿态，示例 q_ext=0.45 rad）；
- 橙色粗弧：**原始电机读数 β**（减偏移之前，= 从电机零位方向到大腿的夹角）；
- 蓝色/红色弧：**m**（减偏移之后，= 中间连杆向外方向到大腿的夹角）；
- 关系：β = m + β0，偏移常量 β0 由你的电机驱动零点决定。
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

OUT_PATH = PROJECT_ROOT / "docs" / "figures" / "motor_angle_raw.png"

# 示例偏移：零位方向相对中间连杆向外方向的角度（度，逆时针为正）
# 真实值 = 你的电机驱动零点对应的角度，可由"收腿时原始读数"标定。
BETA0_DEG = 10.148


def hip_geometry(solver, is_front: bool, q_ext: float):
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
    return (sign * (knee[0] - hip[0]), knee[1] - hip[1])


def ang_deg(v) -> float:
    return math.degrees(math.atan2(v[1], v[0]))


def draw_hip(ax, v_thigh, color, title):
    m = ang_deg(v_thigh)  # 中间连杆 -> 大腿（减偏移后）
    beta = m + BETA0_DEG  # 原始读数（减偏移前）= m + 偏移

    # 中间连杆向外方向（0°
    ax.annotate("", xy=(0.060, 0.0), xytext=(0, 0),
                arrowprops=dict(arrowstyle="-|>", color="#222222", lw=3.2))
    ax.text(0.062, 0.006, "中间连杆向外方向（m 的参考 0°）", fontsize=9, color="#222222")

    # 电机零位方向（β 的参考 0°）：方向角 = -β0（相对中间连杆）
    zero_ang = math.radians(-BETA0_DEG)
    ax.plot([0, 0.060 * math.cos(zero_ang)], [0, 0.060 * math.sin(zero_ang)],
            color="#e07b00", lw=2.4, ls="--")
    ax.text(0.062 * math.cos(zero_ang) - 0.002, 0.060 * math.sin(zero_ang) - 0.014,
            "电机零位方向（原始读数 0°）", fontsize=8.5, color="#e07b00")

    # 大腿
    ax.plot([0, v_thigh[0]], [0, v_thigh[1]], color=color, lw=4.2)
    ax.plot([0], [0], marker="o", ms=13, color=color, zorder=5)

    r = 0.043
    # m 弧（减偏移后）：中间连杆方向 -> 大腿
    ang = np.deg2rad(np.linspace(0.0, m, 60))
    ax.plot(r * np.cos(ang), r * np.sin(ang), color=color, lw=3.4)
    ax.annotate("", xy=(r * math.cos(np.deg2rad(m)), r * math.sin(np.deg2rad(m))),
                xytext=(r * math.cos(np.deg2rad(m - 3)), r * math.sin(np.deg2rad(m - 3))),
                arrowprops=dict(arrowstyle="-|>", color=color, lw=3.4))
    mid = math.radians(m / 2)
    ax.annotate(f"m（减偏移之后）= {m:+.1f}°",
                xy=(r * math.cos(mid), r * math.sin(mid)),
                xytext=(0.050, -0.006), fontsize=9.5, color=color,
                arrowprops=dict(arrowstyle="->", color=color, lw=1.1))

    # β 弧（原始读数）：电机零位方向 -> 大腿（用虚线圆半径区分）
    rb = 0.062
    ang = np.deg2rad(np.linspace(-BETA0_DEG, beta, 80))
    ax.plot(rb * np.cos(ang), rb * np.sin(ang), color="#e07b00", lw=3.0, ls="-")
    ax.annotate("", xy=(rb * math.cos(np.deg2rad(beta)), rb * math.sin(np.deg2rad(beta))),
                xytext=(rb * math.cos(np.deg2rad(beta - 3)), rb * math.sin(np.deg2rad(beta - 3))),
                arrowprops=dict(arrowstyle="-|>", color="#e07b00", lw=3.0))
    midb = math.radians((-BETA0_DEG + beta) / 2)
    ax.annotate(f"β 原始读数（减偏移之前）= {beta:+.1f}°",
                xy=(rb * math.cos(midb), rb * math.sin(midb)),
                xytext=(0.052, 0.044), fontsize=9.5, color="#e07b00",
                arrowprops=dict(arrowstyle="->", color="#e07b00", lw=1.1))

    ax.set_xlim(-0.030, 0.125)
    ax.set_ylim(-0.070, 0.062)
    ax.set_aspect("equal", adjustable="box")
    ax.grid(True, alpha=0.3)
    ax.set_xlabel("x' 相对髋轴 [m]（中间连杆向外 = +x'）")
    ax.set_ylabel("z 相对髋轴 [m]")
    ax.set_title(title, fontsize=11.5)


fig, axes = plt.subplots(1, 2, figsize=(14.5, 6.6))
solver = FiveBarSolver(device="cpu")
v_f = hip_geometry(solver, True, 0.45)
v_b = hip_geometry(solver, False, 0.45)

draw_hip(axes[0], v_f, "#1f77b4", "左前髋 LF（left_front_hip）")
draw_hip(axes[1], v_b, "#d62728", "左后髋 LB（left_back_hip）")

fig.suptitle(
    "原始电机读数 β（减偏移之前）= 电机零位方向 → 大腿连杆；m（减偏移之后）= 中间连杆方向 → 大腿\n"
    f"关系：β = m + β0；图中以示例偏移 β0 = {BETA0_DEG:.3f}° 画出（真实 β0 由你的电机驱动零点决定）",
    fontsize=11.5,
)
fig.tight_layout(rect=(0, 0, 1, 0.90))
OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(OUT_PATH, dpi=160)
print(f"saved: {OUT_PATH}")
print(f"example beta0={BETA0_DEG:.3f}, m(front)={ang_deg(v_f):+.2f}, beta(front)={ang_deg(v_f)+BETA0_DEG:+.2f}")
