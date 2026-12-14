"""关节角坐标转换：仿真/URDF 关节角 q ↔ 电机读数 ↔ 连杆绝对角 φ。

三种"角"（不要混）
------------------
1. **关节角 q**（本仓库/URDF/仿真/策略动作都用它）：相对零位（CAD 装配位 = 机械收回端）的
   关节坐标。前髋 [0, +85.31°]、后髋 [−85.35°, 0]、前膝 [−114.54°, 0]、后膝 [0, +114.54°]。
2. **电机读数**：驱动器回报的关节角。**本车当前装配下零点与模型零点一致**
   （`q = 电机读数`，不需要任何零位补偿）；历史版本曾存在 −10.148°/190.148° 的装配偏置，
   已随新装配消失。若以后重新装配电机或更换底座，用一次"摆到收腿端 q=0 → 读回四个电机读数"
   校准即可，把那 4 个数填进 :data:`SIM_TO_MOTOR_OFFSET_DEG`。
3. **连杆绝对角 φ**（= `atan2(-z, x)`，0° = 机体 +x 水平向前，向下为正）：这是**几何量**，
   与装配无关，由运动学模型给出：`φ = q + 零位偏置`，零位偏置就是 q=0 时该连杆的绝对角
   （前大腿 −10.148°、后大腿 190.148°、前小腿 143.747°、后小腿 36.253°）。
   用于画图/与五连杆绝对角对照，**不要**拿它当电机读数。

``底盘数据.txt`` 已删除，其中记录的连杆角/限位数据存在不一致（膝的数据宽度与机械限位不符），
本模块**不再引用它**；所有几何量来自 ``data/chassis_rl_planar.json``（由 URDF 精确提取）。

用法::

    from chassis_rl_lab.kinematics.conventions import sim_to_motor_deg, motor_deg_to_sim
    motor_deg = sim_to_motor_deg("left_front_hip", 0.0)   # -> 0.0（零点已对齐）
    sim_deg = motor_deg_to_sim("left_front_hip", 2.003)   # -> 2.003
"""

from __future__ import annotations

import math

from .planar_model import HIP_ORDER, KNEE_ORDER, load_planar_model

__all__ = [
    "SIM_TO_MOTOR_OFFSET_DEG",
    "SIM_TO_LINK_OFFSET_DEG",
    "sim_to_link_deg",
    "link_deg_to_sim",
    "JOINT_ALIASES",
    "sim_to_motor_deg",
    "motor_deg_to_sim",
    "sim_to_motor_rad",
    "motor_rad_to_sim",
    "motor_limits_deg",
    "print_conversion_table",
]

#: 仿真关节角 -> 电机读数 的零位偏置（度）：motor_deg = sim_deg + offset
#:
#: **当前装配为 0**：实测零点与模型零点（CAD 装配位 = 收腿端 q=0）一致，不需要补偿。
#: （历史值 −10.148 / 190.148 / 143.750 / 36.250 对应旧电机装配与旧几何，已作废。）
SIM_TO_MOTOR_OFFSET_DEG: dict[str, float] = {
    name: 0.0 for name in (*HIP_ORDER, *KNEE_ORDER)
}


def _link_zero_deg() -> dict[str, float]:
    """由运动学模型算 q=0 时各连杆的绝对角 φ0（度）——纯几何量，与装配无关。"""
    derived = load_planar_model()["sides"]["left"]["derived"]
    front_hip = math.degrees(derived["ham_front_zero"])
    back_hip = math.degrees(derived["ham_back_zero"])
    if back_hip < 0.0:
        back_hip += 360.0  # 后髋的连杆绝对角含 +360° 回绕，落在 104.8~190.2
    front_knee = math.degrees(derived["calf_front_zero"])
    back_knee = math.degrees(derived["calf_back_zero"])
    return {
        "left_front_hip": front_hip,
        "right_front_hip": front_hip,
        "left_back_hip": back_hip,
        "right_back_hip": back_hip,
        "left_front_knee": front_knee,
        "right_front_knee": front_knee,
        "left_back_knee": back_knee,
        "right_back_knee": back_knee,
    }


#: 连杆绝对角 = 关节角 + 该零位偏置（几何量，来自 URDF 提取的零位角，换 URDF 自动跟随）
SIM_TO_LINK_OFFSET_DEG: dict[str, float] = _link_zero_deg()

#: 关节名别名（前/后、左/右 简写）
JOINT_ALIASES: dict[str, str] = {
    "front_hip": "left_front_hip",
    "back_hip": "left_back_hip",
    "front_knee": "left_front_knee",
    "back_knee": "left_back_knee",
    "lf_hip": "left_front_hip",
    "lb_hip": "left_back_hip",
    "rf_hip": "right_front_hip",
    "rb_hip": "right_back_hip",
    "lf_knee": "left_front_knee",
    "lb_knee": "left_back_knee",
    "rf_knee": "right_front_knee",
    "rb_knee": "right_back_knee",
}


def _resolve(name: str) -> str:
    name = str(name)
    if name in SIM_TO_MOTOR_OFFSET_DEG:
        return name
    if name in JOINT_ALIASES:
        return JOINT_ALIASES[name]
    raise KeyError(f"未知关节名：{name!r}（可用：{[*SIM_TO_MOTOR_OFFSET_DEG, *JOINT_ALIASES]}）")


def sim_to_motor_deg(joint_name: str, sim_deg: float) -> float:
    """仿真关节角（度）-> 电机读数（度）。零点已对齐，当前即恒等映射。"""
    return float(sim_deg) + SIM_TO_MOTOR_OFFSET_DEG[_resolve(joint_name)]


def motor_deg_to_sim(joint_name: str, motor_deg: float) -> float:
    """电机读数（度）-> 仿真关节角（度）。零点已对齐，当前即恒等映射。"""
    return float(motor_deg) - SIM_TO_MOTOR_OFFSET_DEG[_resolve(joint_name)]


def sim_to_motor_rad(joint_name: str, sim_rad: float) -> float:
    """仿真关节角（rad）-> 电机读数（rad）。"""
    return float(sim_rad) + math.radians(SIM_TO_MOTOR_OFFSET_DEG[_resolve(joint_name)])


def motor_rad_to_sim(joint_name: str, motor_rad: float) -> float:
    """电机读数（rad）-> 仿真关节角（rad）。"""
    return float(motor_rad) - math.radians(SIM_TO_MOTOR_OFFSET_DEG[_resolve(joint_name)])


def motor_limits_deg(joint_name: str, sim_limits_rad: tuple[float, float]) -> tuple[float, float]:
    """把仿真的关节限位（rad）换算成电机读数范围（度）。"""
    lo = sim_to_motor_deg(joint_name, math.degrees(sim_limits_rad[0]))
    hi = sim_to_motor_deg(joint_name, math.degrees(sim_limits_rad[1]))
    return (lo, hi)


def sim_to_link_deg(joint_name: str, sim_deg: float) -> float:
    """仿真关节角（度）-> **连杆相对机体水平的绝对角 φ**（度）。

    φ = q + 零位偏置（零位偏置见 ``SIM_TO_LINK_OFFSET_DEG``，是 q=0 时的连杆绝对角）：
    前大腿 φ = q − 10.148°、后大腿 φ = q + 190.148°（mod 360）、
    前小腿 φ = q + 143.747°、后小腿 φ = q + 36.253°。
    """
    return float(sim_deg) + SIM_TO_LINK_OFFSET_DEG[_resolve(joint_name)]


def link_deg_to_sim(joint_name: str, link_deg: float) -> float:
    """连杆绝对角 φ（度）-> 仿真关节角（度）。"""
    return float(link_deg) - SIM_TO_LINK_OFFSET_DEG[_resolve(joint_name)]


def print_conversion_table() -> None:
    """打印"关节限位 ↔ 电机读数范围 ↔ 连杆绝对角范围"对照表（供部署核对）。"""
    data = load_planar_model()
    limits = data["joint_limits"]
    print(
        f"{'关节':<20}{'仿真限位(rad)':<24}{'仿真限位(deg)':<22}"
        f"{'电机读数(deg)':<22}{'连杆绝对角 φ(deg)':<22}"
    )
    print("-" * 112)
    for joint_name in (*HIP_ORDER, *KNEE_ORDER):
        sim_limits = limits[joint_name]
        lo, hi = float(sim_limits[0]), float(sim_limits[1])
        m_lo, m_hi = motor_limits_deg(joint_name, (lo, hi))
        l_lo = sim_to_link_deg(joint_name, math.degrees(lo))
        l_hi = sim_to_link_deg(joint_name, math.degrees(hi))
        print(
            f"{joint_name:<20}[{lo:+.5f}, {hi:+.5f}]".ljust(45)
            + f"[{math.degrees(lo):+7.2f}, {math.degrees(hi):+7.2f}]".ljust(22)
            + f"[{m_lo:+8.2f}, {m_hi:+8.2f}]".ljust(22)
            + f"[{l_lo:+8.2f}, {l_hi:+8.2f}]"
        )
    print()
    print("注：零点已对齐（电机读数 = 关节角 q），故“电机读数”列与“仿真(deg)”列相同；")
    print("     “连杆绝对角 φ”是几何量（q + 零位角），只用于对照五连杆绝对角，不要当电机读数。")
    print(f"     squat 关节角（策略观测的零点）见 data/squat_pose.json：{', '.join(HIP_ORDER)}")


if __name__ == "__main__":
    print_conversion_table()
