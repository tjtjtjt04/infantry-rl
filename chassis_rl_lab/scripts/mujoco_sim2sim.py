#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""在 MuJoCo 里回放/评估 chassis-rl 已训练策略（sim2sim 验证）。

为什么需要它
------------
训练在 Isaac Sim / PhysX 里跑，真机部署前想在**另一个物理引擎**上验证策略没有"过拟合 PhysX"。
本脚本不依赖 Isaac（只用 mujoco + torch + 纯 numpy 的运动学），直接读 rsl_rl 的 ``.pt``。

与训练对齐的四件事（任何一项不一致都会让策略失效）
----------------------------------------------------
1. **观测 25 维**，顺序 = ``[gyro×0.25, gravity, commands, hip_pos_rel, dof_vel×0.05, last_action]``；
2. **动作 6 维全力矩**：髋 ``×2.5 Nm`` 夹 ±20、轮 ``×1.0 Nm`` 夹 ±4.92（课程① ``Squat-Fixed``）；
3. **控制 500 Hz**：``sim.dt=1/1000`` + 每控制步 2 个物理步（本脚本用 2 kHz 物理 + 4 子步，
   见 ``DEFAULT_PHYSICS_HZ`` 的稳定性说明）；
4. **knee 不参与动作**：每个控制步用实测 hip 角经 ``FiveBarSolver`` 解算，作为位置目标下发
   （与 PhysX 侧完全同构；闭链残差由 knee 位置执行器 kp=1000 保证）。

用法
----
    # 无窗口跑 1 个 episode，打印存活时间/姿态统计
    python scripts/mujoco_sim2sim.py

    # 开窗口看（实时节奏）
    python scripts/mujoco_sim2sim.py --viewer --realtime

    # 指定 checkpoint / 多 episode / 逐步打印
    python scripts/mujoco_sim2sim.py --checkpoint logs\\...\\model_11695.pt --episodes 5 --trace

    # 打印 reset 后的 25 维观测（与 Isaac 侧对比"开环对齐"用）
    python scripts/mujoco_sim2sim.py --print-obs

注意
----
* ``--viewer`` 会开一个 MuJoCo 窗口，关掉窗口即结束；
* 模型 MJCF 由 ``tools/build_mjcf.py`` 从 sim URDF 生成，改资产后要重新生成；
* 训练期的鲁棒性随机化（动作延迟/力矩缩放/低通/IMU 噪声/推力）默认**全部关闭**，
  因为部署侧不存在这些；``--dr`` 可打开力矩缩放与动作延迟做压力测试。
"""

from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

# --------------------------------------------------------------------------- #
# 路径：把包内目录加入 sys.path，让 `import kinematics` 可用且不触发 isaaclab
# --------------------------------------------------------------------------- #
SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent                       # ...\chassis_rl_lab
PKG_INNER = PROJECT_ROOT / "chassis_rl_lab"            # ...\chassis_rl_lab\chassis_rl_lab
if str(PKG_INNER) not in sys.path:
    sys.path.insert(0, str(PKG_INNER))

import mujoco  # noqa: E402

from kinematics import (  # noqa: E402
    HIP_ORDER,
    KNEE_ORDER,
    WHEEL_ORDER,
    FiveBarSolver,
    load_planar_model,
    load_squat_pose,
)

# --------------------------------------------------------------------------- #
# 与训练对齐的常量（改动必须同步 stand_up_env_cfg.py / chassis_rl_cfg.py）
# --------------------------------------------------------------------------- #
#: 当前训练资产（新版 CAD）生成的 MJCF
DEFAULT_MJCF = PKG_INNER / "assets" / "chassis-v2" / "mjcf" / "chassis-rl.xml"
DEFAULT_LOG_ROOT = Path("logs") / "rsl_rl" / "chassis_rl_stand_up"

OBS_DIM = 25
ACT_DIM = 6
CLIP_ACTIONS = 8.0             # agent_cfg.clip_actions
HIP_TORQUE_SCALE = 2.5         # ActionsCfgSquat.hip_torque_scale
WHEEL_TORQUE_SCALE = 1.0       # ActionsCfgSquat.wheel_torque_scale
HIP_EFFORT_LIMIT = 20.0
WHEEL_EFFORT_LIMIT = 4.92
KNEE_MARGIN = 0.01             # ActionsCfgSquat.knee_margin
GYRO_SCALE = 0.25              # ObsTerm(base_ang_vel).scale
DOF_VEL_SCALE = 0.05           # ObsTerm(dof_vel).scale
HEIGHT_OBS_SCALE = 5.0         # commands_obs 内部 ×5
#: 训练 reset 的 base z（= SQUAT_BASE_HEIGHT - 0.004）与最低腿长高度，均从运动学模型读，
#: 换 URDF 后不用手改（旧版 chassis-rl：0.1716 / 0.171707）
_SQUAT_POSE = load_squat_pose()
_PLANAR = load_planar_model()
NOMINAL_HEIGHT = float(_SQUAT_POSE["base_height"]) - 0.004
HEIGHT_CMD = float(_PLANAR["cad_pose"]["base_height"])  # MIN_STANCE_HEIGHT（课程① 固定最低高度）
FALLEN_PITCH_RANGE = (0.24, 0.34)
CONTROL_HZ = 500.0
#: 物理子步数 = physics_hz / control_hz。Isaac 里 knee 的 PD 由 PhysX 隐式求解，
#: 而 MuJoCo 的 position 执行器是**显式力**：kp=1000 N·m/rad 作用在 ~0.01 kg·m² 的小腿上，
#: 显式积分只有在 dt 足够小时才稳定。实测（含接触冲击的压力测试）：
#:   1 kHz + implicitfast → 关节速度发散到 1400 rad/s（不可用）
#:   1 kHz + implicit       → 偶发 78 rad/s
#:   2 kHz + implicitfast   → 稳定在 10~15 rad/s（本默认值）
#: 因此物理步长取 1/2000（500 Hz 控制下 = 4 子步/控制步；100 Hz 时代是 20 子步）。
DEFAULT_PHYSICS_HZ = 2000.0
DEFAULT_INTEGRATOR = "implicitfast"

#: 终止判据（TerminationsCfg）
TILT_LIMIT = 0.50
GRACE_STEPS = 3000             # failed_to_recover 的 grace_steps（6 s @ 500 Hz）
MAX_LIN_VEL, MAX_ANG_VEL, MAX_JOINT_VEL = 30.0, 60.0, 200.0


# --------------------------------------------------------------------------- #
# 策略：直接从 rsl_rl checkpoint 重建（含 obs 归一化）
# --------------------------------------------------------------------------- #
class TorchPolicy:
    """rsl_rl 5.x actor：``obs_normalizer -> MLP``，输出动作分布均值（确定性）。"""

    def __init__(self, checkpoint: Path, device: str = "cpu") -> None:
        ckpt = torch.load(str(checkpoint), map_location="cpu", weights_only=False)
        if "actor_state_dict" not in ckpt:
            raise RuntimeError(f"{checkpoint} 里没有 actor_state_dict（不是 rsl_rl 5.x checkpoint？）")
        state = ckpt["actor_state_dict"]

        # ---- obs 归一化：rsl_rl 的 forward 是 (x - mean) / (std + eps)，eps 加在 std 上 ---- #
        self.mean = state["obs_normalizer._mean"].float()
        self.std = state["obs_normalizer._std"].float()
        self.eps = 1.0e-2
        self.obs_dim = int(self.mean.shape[-1])

        # ---- MLP：按 state_dict 的层形状重建（不硬编码 128/128/64） ---- #
        linear_keys = sorted(
            (k for k in state if k.startswith("mlp.") and k.endswith(".weight")),
            key=lambda k: int(k.split(".")[1]),
        )
        layers: list[nn.Module] = []
        for i, key in enumerate(linear_keys):
            idx = int(key.split(".")[1])
            out_dim, in_dim = state[key].shape
            layers.append(nn.Linear(int(in_dim), int(out_dim)))
            if out_dim and i < len(linear_keys) - 1:
                layers.append(nn.ELU())
        self.mlp = nn.Sequential(*layers)
        self.mlp.load_state_dict({k[4:]: v for k, v in state.items() if k.startswith("mlp.")})
        self.mlp.eval().to(device)
        self.device = device
        self.act_dim = int(state[linear_keys[-1]].shape[0])
        self.iter = ckpt.get("iter", None)

        if self.obs_dim != OBS_DIM:
            raise RuntimeError(f"checkpoint 的 obs 维度 {self.obs_dim} != 本脚本期望的 {OBS_DIM}")
        if self.act_dim != ACT_DIM:
            raise RuntimeError(f"checkpoint 的 act 维度 {self.act_dim} != 本脚本期望的 {ACT_DIM}")

    def __call__(self, obs: np.ndarray) -> np.ndarray:
        x = torch.as_tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0)
        with torch.no_grad():
            normed = (x - self.mean.to(self.device)) / (self.std.to(self.device) + self.eps)
            action = self.mlp(normed)[0]
        action = torch.nan_to_num(action, nan=0.0, posinf=CLIP_ACTIONS, neginf=-CLIP_ACTIONS)
        return np.clip(action.cpu().numpy(), -CLIP_ACTIONS, CLIP_ACTIONS)


# --------------------------------------------------------------------------- #
# MuJoCo 环境封装：reset / obs / step，语义对齐 Isaac Lab 侧
# --------------------------------------------------------------------------- #
class MujocoChassisEnv:
    """chassis-rl 轮腿机器人的 MuJoCo 封装（单环境）。"""

    def __init__(
        self,
        mjcf: Path,
        *,
    settle_steps: int = 200,
        lift_on_reset: bool = True,
        torque_scale_range: tuple[float, float] = (1.0, 1.0),
        action_delay_max: int = 0,
        friction: float | None = None,
        physics_hz: float = DEFAULT_PHYSICS_HZ,
        integrator: str = DEFAULT_INTEGRATOR,
        knee_armature: float = 0.0,
    ) -> None:
        self.model = mujoco.MjModel.from_xml_path(str(mjcf))
        self.data = mujoco.MjData(self.model)
        self.mjcf = Path(mjcf)

        # ---- 物理步长 / 积分器（见文件头关于 knee 显式 PD 的说明） ---- #
        self.model.opt.timestep = 1.0 / float(physics_hz)
        integrators = {
            "euler": mujoco.mjtIntegrator.mjINT_EULER,
            "implicitfast": mujoco.mjtIntegrator.mjINT_IMPLICITFAST,
            "implicit": mujoco.mjtIntegrator.mjINT_IMPLICIT,
            "rk4": mujoco.mjtIntegrator.mjINT_RK4,
        }
        if integrator not in integrators:
            raise ValueError(f"未知积分器 {integrator!r}，可选 {sorted(integrators)}")
        self.model.opt.integrator = integrators[integrator]
        self.physics_hz = float(physics_hz)
        self.integrator = integrator
        self.substeps = max(1, int(round(self.physics_hz / CONTROL_HZ)))

        self.settle_steps = int(settle_steps)
        self.lift_on_reset = bool(lift_on_reset)
        self.torque_scale_range = torque_scale_range
        self.action_delay_max = int(action_delay_max)
        if friction is not None:
            self.model.geom_friction[:, 0] = float(friction)

        # ---- 关节索引（全部按名字解析，绝不依赖内部顺序） ---- #
        def joint_id(name: str) -> int:
            idx = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, name)
            if idx < 0:
                raise RuntimeError(f"MJCF 里找不到关节 {name!r}")
            return idx

        self.hip_ids = [joint_id(n) for n in HIP_ORDER]
        self.knee_ids = [joint_id(n) for n in KNEE_ORDER]
        self.wheel_ids = [joint_id(n) for n in WHEEL_ORDER]
        self.hip_qadr = np.array([self.model.jnt_qposadr[i] for i in self.hip_ids])
        self.knee_qadr = np.array([self.model.jnt_qposadr[i] for i in self.knee_ids])
        self.wheel_qadr = np.array([self.model.jnt_qposadr[i] for i in self.wheel_ids])
        self.hip_dadr = np.array([self.model.jnt_dofadr[i] for i in self.hip_ids])
        self.knee_dadr = np.array([self.model.jnt_dofadr[i] for i in self.knee_ids])
        self.wheel_dadr = np.array([self.model.jnt_dofadr[i] for i in self.wheel_ids])
        self.ctrl_names = [
            mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, i) for i in range(self.model.nu)
        ]
        if self.model.nu != len(HIP_ORDER) + len(WHEEL_ORDER) + len(KNEE_ORDER):
            raise RuntimeError(f"执行器数量 {self.model.nu} 与 4 hip + 2 wheel + 4 knee 不符")
        #: 膝的等效转子惯量（kg·m²）。0 = 与 Isaac 资产一致；>0 可压住显式 PD 的数值冲击
        if knee_armature > 0:
            self.model.dof_armature[self.knee_dadr] = float(knee_armature)
        self.ctrl_slices = {
            "hip": slice(0, 4),
            "wheel": slice(4, 6),
            "knee": slice(6, 10),
        }

        self.base_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "base_link")
        if self.base_id < 0:
            raise RuntimeError("MJCF 里找不到 body 'base_link'")

        # ---- 运动学：squat 姿态 + 闭链解算器 + 关节限位 ---- #
        self.squat = load_squat_pose()
        self.planar = load_planar_model()
        self.squat_hips = np.array([self.squat["hips"][n] for n in HIP_ORDER], dtype=np.float64)
        self.squat_knees = np.array([self.squat["knees"][n] for n in KNEE_ORDER], dtype=np.float64)
        self.solver = FiveBarSolver(device="cpu")
        limits = self.planar["joint_limits"]
        self.knee_lo = np.array([limits[n][0] for n in KNEE_ORDER], dtype=np.float64)
        self.knee_hi = np.array([limits[n][1] for n in KNEE_ORDER], dtype=np.float64)
        self.hip_lo = np.array([limits[n][0] for n in HIP_ORDER], dtype=np.float64)
        self.hip_hi = np.array([limits[n][1] for n in HIP_ORDER], dtype=np.float64)
        self.wheel_radius = float(self.squat.get("wheel_radius", 0.068))
        self.retracted_height = float(self.planar["cad_pose"]["base_height"])

        # ---- 运行状态 ---- #
        self.step_idx = 0
        self.last_action = np.zeros(ACT_DIM, dtype=np.float64)
        self._prev_knees = self.squat_knees[None, :].copy()
        self._action_queue: list[np.ndarray] = []
        self._torque_scale = 1.0
        self._episode_seed = 0
        self._rng = np.random.default_rng(0)

    # ------------------------------------------------------------------ #
    # 观测 / 状态读取
    # ------------------------------------------------------------------ #
    def _gravity_body(self) -> np.ndarray:
        """机体系重力方向（竖直时 = (0,0,-1)）。MuJoCo 的 xmat 是 body->world 的旋转矩阵。"""
        rot = self.data.xmat[self.base_id].reshape(3, 3)
        return -(rot[2, :])

    def _ang_vel_body(self) -> np.ndarray:
        """机体系角速度（= Isaac 的 root_ang_vel_b / 陀螺仪读数）。

        注意：不要用 ``mj_objectVelocity(..., flg_local=1)``——实测该接口在纯 y 轴角速度下
        返回 (1,0,0) 而 ``xmat`` 是单位阵，局部/全局结果自相矛盾。这里用 ``cvel``（全局
        角速度，角速度与参考点无关）左乘 ``R^T`` 转到机体系，可逐项验证。
        """
        rot = self.data.xmat[self.base_id].reshape(3, 3)
        return rot.T @ self.data.cvel[self.base_id][0:3]

    def obs(self) -> np.ndarray:
        """25 维观测，顺序与 stand_up_env_cfg.ObservationsCfg 完全一致。"""
        qpos, qvel = self.data.qpos, self.data.qvel
        hip_rel = qpos[self.hip_qadr] - self.squat_hips
        dof_vel = np.concatenate([qvel[self.hip_dadr], qvel[self.wheel_dadr]])
        return np.concatenate(
            [
                self._ang_vel_body() * GYRO_SCALE,                       # [0:3]
                self._gravity_body(),                                     # [3:6]
                np.array([0.0, 0.0, HEIGHT_CMD * HEIGHT_OBS_SCALE]),      # [6:9]
                hip_rel,                                                  # [9:13]
                dof_vel * DOF_VEL_SCALE,                                  # [13:19]
                self.last_action,                                         # [19:25]
            ]
        ).astype(np.float64)

    def tilt(self) -> float:
        """机身相对竖直方向的倾角 [rad]（= acos(-g_z)，与 base_tilted 一致）。"""
        cos_tilt = float(np.clip(-self._gravity_body()[2], -1.0, 1.0))
        return math.acos(cos_tilt)

    def pitch_roll(self) -> tuple[float, float]:
        g = self._gravity_body()
        return (
            math.asin(float(np.clip(g[0], -1.0, 1.0))),
            -math.asin(float(np.clip(g[1], -1.0, 1.0))),
        )

    # ------------------------------------------------------------------ #
    # reset
    # ------------------------------------------------------------------ #
    def reset(self, seed: int = 0, fall_sign: int = 1) -> None:
        """按课程① 的 reset 事件采样初始状态（固定 +pitch 方向倒地、髋收回端）。"""
        self._episode_seed = int(seed)
        self._rng = np.random.default_rng(int(seed))
        rng = self._rng
        self.data.qpos[:] = 0.0
        self.data.qvel[:] = 0.0
        self.data.ctrl[:] = 0.0
        self.step_idx = 0
        self.last_action = np.zeros(ACT_DIM, dtype=np.float64)
        self._action_queue = []
        self._prev_knees = self.squat_knees[None, :].copy()
        lo, hi = self.torque_scale_range
        self._torque_scale = float(rng.uniform(lo, hi))

        # ---- 机身位姿：pitch 固定方向、其余小随机 ---- #
        pitch_mag = rng.uniform(*FALLEN_PITCH_RANGE)
        sign = 1.0 if fall_sign > 0 else (-1.0 if fall_sign < 0 else (1.0 if rng.random() < 0.5 else -1.0))
        pitch = sign * pitch_mag
        roll = rng.uniform(-0.05, 0.05)
        yaw = rng.uniform(-0.1, 0.1)
        self.data.qpos[0] = rng.uniform(-0.05, 0.05)
        self.data.qpos[1] = rng.uniform(-0.05, 0.05)
        self.data.qpos[2] = NOMINAL_HEIGHT + rng.uniform(-0.004, 0.004)
        self.data.qpos[3:7] = _quat_from_rpy(roll, pitch, yaw)

        # ---- 关节：髋收到收回端（q=0 + 噪声），膝由闭链解出 ---- #
        hips = rng.uniform(-0.01, 0.01, len(HIP_ORDER))
        knees, _ = self._solve_knees(hips)
        self.data.qpos[self.hip_qadr] = hips
        self.data.qpos[self.knee_qadr] = knees
        self.data.qpos[self.wheel_qadr] = 0.0

        # ---- 速度小随机 ---- #
        self.data.qvel[0:6] = rng.uniform(-0.05, 0.05, 6)
        self.data.qvel[self.hip_dadr] = rng.uniform(-0.05, 0.05, len(HIP_ORDER))

        mujoco.mj_forward(self.model, self.data)
        if self.lift_on_reset:
            self._lift_out_of_ground()

    def _lift_out_of_ground(self) -> None:
        """把初始穿地（倾斜姿态下机身角/轮子压进地面）抬到刚好接触，避免接触力爆炸。"""
        deepest = 0.0
        for c in self.data.contact[: self.data.ncon]:
            deepest = min(deepest, float(c.dist))
        if deepest < 0.0:
            self.data.qpos[2] -= deepest - 0.0005
            mujoco.mj_forward(self.model, self.data)

    # ------------------------------------------------------------------ #
    # 控制步
    # ------------------------------------------------------------------ #
    def _solve_knees(self, hips: np.ndarray) -> tuple[np.ndarray, float]:
        with torch.no_grad():
            q = torch.as_tensor(hips, dtype=torch.float32).reshape(1, -1)
            prev = torch.as_tensor(self._prev_knees, dtype=torch.float32)
            knees, residual = self.solver.solve(q, prev)
        knees_np = knees[0].numpy().astype(np.float64)
        self._prev_knees = knees_np[None, :].astype(np.float32)
        return knees_np, float(residual[0])

    def step(self, action: np.ndarray) -> dict:
        """执行一个控制步（2 个物理步）。``action`` 为策略原始输出（未缩放、已 clip ±8）。"""
        data = self.data
        action = np.nan_to_num(action, nan=0.0, posinf=CLIP_ACTIONS, neginf=-CLIP_ACTIONS)
        action = np.clip(action, -CLIP_ACTIONS, CLIP_ACTIONS)

        # ---- 鲁棒性（可选）：动作延迟 ---- #
        applied = action
        if self.action_delay_max > 0:
            self._action_queue.append(action.copy())
            if len(self._action_queue) > self.action_delay_max:
                applied = self._action_queue.pop(0)
            else:
                applied = self._action_queue[0]

        # ---- 动作 -> 力矩 ---- #
        hip_tau = np.clip(applied[:4] * HIP_TORQUE_SCALE, -HIP_EFFORT_LIMIT, HIP_EFFORT_LIMIT)
        wheel_tau = np.clip(applied[4:6] * WHEEL_TORQUE_SCALE, -WHEEL_EFFORT_LIMIT, WHEEL_EFFORT_LIMIT)
        hip_tau = hip_tau * self._torque_scale
        wheel_tau = wheel_tau * self._torque_scale

        # ---- 开局"收腿稳定"阶段：髋 PD 保持 q=0、轮子无力（与训练 settle_steps 一致） ---- #
        if self.step_idx < self.settle_steps:
            q = data.qpos[self.hip_qadr]
            qd = data.qvel[self.hip_dadr]
            hip_tau = np.clip(300.0 * (0.0 - q) - 10.0 * qd, -HIP_EFFORT_LIMIT, HIP_EFFORT_LIMIT)
            wheel_tau = np.zeros_like(wheel_tau)

        # ---- knee：用实测 hip 角解闭链，夹到限位内留 margin ---- #
        measured_hips = data.qpos[self.hip_qadr].copy()
        knees, residual = self._solve_knees(measured_hips)
        knee_cmd = np.clip(knees, self.knee_lo + KNEE_MARGIN, self.knee_hi - KNEE_MARGIN)

        data.ctrl[self.ctrl_slices["hip"]] = hip_tau
        data.ctrl[self.ctrl_slices["wheel"]] = wheel_tau
        data.ctrl[self.ctrl_slices["knee"]] = knee_cmd

        for _ in range(self.substeps):
            mujoco.mj_step(self.model, data)

        self.step_idx += 1
        self.last_action = action.astype(np.float64)
        return {
            "step": self.step_idx,
            "hip_tau": hip_tau,
            "wheel_tau": wheel_tau,
            "knee_cmd": knee_cmd,
            "closure_residual": residual,
        }

    # ------------------------------------------------------------------ #
    # 终止 / 指标
    # ------------------------------------------------------------------ #
    def termination(self, max_steps: int) -> str | None:
        data = self.data
        if not np.all(np.isfinite(data.qpos)) or not np.all(np.isfinite(data.qvel)):
            return "state_invalid"
        base = data.qpos[0:3]
        cvel = data.cvel[self.base_id]
        lin = float(np.linalg.norm(cvel[3:6]))
        ang = float(np.linalg.norm(cvel[0:3]))
        jvel = float(np.max(np.abs(data.qvel)))
        if lin > MAX_LIN_VEL or ang > MAX_ANG_VEL or jvel > MAX_JOINT_VEL:
            return "state_invalid"
        if self.step_idx >= GRACE_STEPS and self.tilt() > TILT_LIMIT:
            return "failed_to_recover"
        if self.step_idx >= max_steps:
            return "time_out"
        return None

    def base_height(self) -> float:
        return float(self.data.qpos[2])


def _quat_from_rpy(roll: float, pitch: float, yaw: float) -> np.ndarray:
    """(roll, pitch, yaw) -> (w, x, y, z)，R = Rz(yaw) @ Ry(pitch) @ Rx(roll)。"""
    cr, sr = math.cos(roll * 0.5), math.sin(roll * 0.5)
    cp, sp = math.cos(pitch * 0.5), math.sin(pitch * 0.5)
    cy, sy = math.cos(yaw * 0.5), math.sin(yaw * 0.5)
    return np.array(
        [
            cr * cp * cy + sr * sp * sy,
            sr * cp * cy - cr * sp * sy,
            cr * sp * cy + sr * cp * sy,
            cr * cp * sy - sr * sp * cy,
        ]
    )


# --------------------------------------------------------------------------- #
# 回合运行
# --------------------------------------------------------------------------- #
def run_episode(
    env: MujocoChassisEnv,
    policy: TorchPolicy,
    *,
    seed: int,
    fall_sign: int,
    max_steps: int,
    trace: bool = False,
    print_obs: bool = False,
    viewer=None,
    realtime: bool = False,
) -> dict:
    env.reset(seed=seed, fall_sign=fall_sign)
    tilt_hist: list[float] = []
    height_hist: list[float] = []
    resid_hist: list[float] = []
    reason = None
    wall_start = time.perf_counter()

    if print_obs:
        obs0 = env.obs()
        print("[obs] reset 后 25 维观测（应与 Isaac reset 后一致）：")
        labels = (
            ["gyro_x", "gyro_y", "gyro_z"]
            + ["grav_x", "grav_y", "grav_z"]
            + ["cmd_x", "cmd_y", "cmd_h"]
            + [f"hip_rel_{n}" for n in HIP_ORDER]
            + [f"dofvel_{n}" for n in [*HIP_ORDER, *WHEEL_ORDER]]
            + [f"last_a{i}" for i in range(ACT_DIM)]
        )
        for lbl, val in zip(labels, obs0):
            print(f"    {lbl:22s} {val:+.6f}")
        print()

    while True:
        obs = env.obs()
        action = policy(obs)
        info = env.step(action)
        tilt = env.tilt()
        tilt_hist.append(tilt)
        height_hist.append(env.base_height())
        resid_hist.append(info["closure_residual"])

        if trace and (env.step_idx % 10 == 0 or env.step_idx == 1):
            pitch, roll = env.pitch_roll()
            print(
                f"[trace] step={env.step_idx:4d} t={env.step_idx / CONTROL_HZ:5.2f}s  "
                f"pitch={math.degrees(pitch):+7.2f}°  roll={math.degrees(roll):+7.2f}°  "
                f"h={env.base_height():.4f}  tilt={math.degrees(tilt):6.2f}°  "
                f"hip_tau={np.round(info['hip_tau'], 2)}  wheel_tau={np.round(info['wheel_tau'], 2)}"
            )

        if viewer is not None:
            viewer.sync()
            if realtime:
                target = wall_start + env.step_idx / CONTROL_HZ
                sleep = target - time.perf_counter()
                if sleep > 0:
                    time.sleep(sleep)

        reason = env.termination(max_steps)
        if reason is not None:
            break

    n = len(tilt_hist)
    tilt_arr = np.asarray(tilt_hist, dtype=np.float64)
    height_arr = np.asarray(height_hist, dtype=np.float64)
    # 后 30% 步数视为"稳定段"（起立完成后）
    tail = slice(int(n * 0.7), n) if n >= 10 else slice(0, n)
    return {
        "seed": seed,
        "steps": n,
        "duration": n / CONTROL_HZ,
        "reason": reason,
        "tilt_mean_deg": math.degrees(float(tilt_arr.mean())),
        "tilt_tail_deg": math.degrees(float(tilt_arr[tail].mean())),
        "tilt_max_deg": math.degrees(float(tilt_arr.max())),
        "height_mean": float(height_arr.mean()),
        "height_tail": float(height_arr[tail].mean()),
        "residual_mm": float(np.max(resid_hist) * 1000.0),
        "recovered": bool(tilt_arr[-1] < TILT_LIMIT),
    }


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def _resolve_latest_checkpoint(log_root: Path, run_pattern: str = ".*") -> Path:
    import re

    runs = [p for p in log_root.iterdir() if p.is_dir() and re.match(run_pattern, p.name)]
    if not runs:
        raise FileNotFoundError(f"{log_root} 下没有匹配 {run_pattern!r} 的 run")
    run_dir = sorted(runs, key=lambda p: p.name)[-1]
    ckpts = sorted(
        (p for p in run_dir.glob("model_*.pt")),
        key=lambda p: int(re.search(r"(\d+)", p.name).group(1)) if re.search(r"(\d+)", p.name) else -1,
    )
    if not ckpts:
        raise FileNotFoundError(f"{run_dir} 下没有 checkpoint")
    return ckpts[-1]


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="在 MuJoCo 里回放 chassis-rl 已训练策略（sim2sim）",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--checkpoint", type=str, default=None, help="rsl_rl .pt 路径（默认取最新 run 的最新 checkpoint）")
    parser.add_argument("--load_run", type=str, default=".*", help="--checkpoint 省略时用于匹配 run 目录的正则")
    parser.add_argument("--log_root", type=Path, default=None, help=f"日志根目录（默认 {DEFAULT_LOG_ROOT}）")
    parser.add_argument("--mjcf", type=Path, default=DEFAULT_MJCF, help="MuJoCo 模型（由 tools/build_mjcf.py 生成）")
    parser.add_argument("--episodes", type=int, default=1, help="跑几个 episode")
    parser.add_argument("--steps", type=int, default=2000, help="每个 episode 最大控制步数（2000 = 20 s）")
    parser.add_argument("--seed", type=int, default=0, help="第 0 个 episode 的随机种子（之后 +1）")
    parser.add_argument("--fall-sign", type=int, default=1, choices=(-1, 0, 1), help="初始倒地方向：+1/-1/0=随机")
    parser.add_argument(
        "--settle-steps", type=int, default=200,
        help="开局收腿稳定步数（训练是 200 步 = 0.4 s @500 Hz；100 Hz 时代是 40 步）",
    )
    parser.add_argument("--torque-scale", type=float, nargs=2, default=(1.0, 1.0), metavar=("LO", "HI"),
                        help="力矩缩放范围（模拟电机标定误差，如 0.9 1.1）")
    parser.add_argument("--action-delay", type=int, default=0, help="动作延迟步数（模拟总线延迟，如 2）")
    parser.add_argument("--friction", type=float, default=None, help="覆盖轮-地摩擦系数（默认取 MJCF 里的值）")
    parser.add_argument("--physics-hz", type=float, default=DEFAULT_PHYSICS_HZ,
                        help="物理步进频率（控制仍 100 Hz；knee 是显式 PD，需 2 kHz 才稳）")
    parser.add_argument("--integrator", type=str, default=DEFAULT_INTEGRATOR,
                        choices=("euler", "implicitfast", "implicit", "rk4"), help="MuJoCo 积分器")
    parser.add_argument("--knee-armature", type=float, default=0.0,
                        help="膝的等效转子惯量 [kg·m²]（0 = 与训练资产一致；>0 可压住显式 PD 的数值冲击）")
    parser.add_argument("--no-lift", action="store_true", help="不修正初始穿地（默认会抬到刚好接触）")
    parser.add_argument("--viewer", action="store_true", help="打开 MuJoCo 窗口")
    parser.add_argument("--realtime", action="store_true", help="按真实时间节奏播放（配合 --viewer）")
    parser.add_argument("--trace", action="store_true", help="每 10 个控制步打印姿态/力矩")
    parser.add_argument("--print-obs", action="store_true", help="打印 reset 后的 25 维观测")
    parser.add_argument("--device", type=str, default="cpu", help="策略推理设备")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8")
        except Exception:  # noqa: BLE001
            pass

    args = parse_args(argv)

    # ---------------- checkpoint ---------------- #
    if args.checkpoint:
        ckpt_path = Path(args.checkpoint).resolve()
    else:
        log_root = args.log_root or (PROJECT_ROOT / DEFAULT_LOG_ROOT)
        ckpt_path = _resolve_latest_checkpoint(Path(log_root).resolve(), args.load_run)
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"checkpoint 不存在: {ckpt_path}")
    if not Path(args.mjcf).is_file():
        raise FileNotFoundError(f"MJCF 不存在: {args.mjcf}（先跑 tools/build_mjcf.py）")

    policy = TorchPolicy(ckpt_path, device=args.device)
    env = MujocoChassisEnv(
        args.mjcf,
        settle_steps=args.settle_steps,
        lift_on_reset=not args.no_lift,
        torque_scale_range=tuple(args.torque_scale),
        action_delay_max=args.action_delay,
        friction=args.friction,
        physics_hz=args.physics_hz,
        integrator=args.integrator,
        knee_armature=args.knee_armature,
    )

    print("=" * 84)
    print(f"[INFO] checkpoint   : {ckpt_path}")
    print(f"[INFO] 训练迭代     : {policy.iter}")
    print(f"[INFO] 网络           : obs {policy.obs_dim} -> mlp -> act {policy.act_dim}")
    print(f"[INFO] MuJoCo 模型   : {args.mjcf}")
    print(f"[INFO] 总质量         : {env.model.body_subtreemass[1]:.3f} kg"
          f"  执行器 {env.model.nu} 个  关节 {env.model.njnt - 1} 个")
    print(f"[INFO] 控制频率       : {CONTROL_HZ:.0f} Hz"
          f"（物理 {env.physics_hz:.0f} Hz / {env.substeps} 子步，{env.integrator}）")
    print(f"[INFO] settle 步数    : {env.settle_steps}（{env.settle_steps / CONTROL_HZ:.2f} s 收腿稳定）")
    print(f"[INFO] 力矩缩放       : {env.torque_scale_range}   动作延迟 {env.action_delay_max} 步")
    print(f"[INFO] episode 数     : {args.episodes}   每回合上限 {args.steps} 步（{args.steps / CONTROL_HZ:.1f} s）")
    print("=" * 84)

    results: list[dict] = []

    def run_all(viewer=None) -> None:
        for ep in range(args.episodes):
            seed = args.seed + ep
            res = run_episode(
                env,
                policy,
                seed=seed,
                fall_sign=args.fall_sign,
                max_steps=args.steps,
                trace=args.trace,
                print_obs=args.print_obs and ep == 0,
                viewer=viewer,
                realtime=args.realtime,
            )
            results.append(res)
            print(
                f"[ep {ep + 1:02d}] seed={seed}  steps={res['steps']:4d} ({res['duration']:5.2f}s)  "
                f"reason={res['reason']:18s}  recovered={res['recovered']}  "
                f"tilt(tail)={res['tilt_tail_deg']:5.2f}°  h(tail)={res['height_tail']:.4f}  "
                f"residual={res['residual_mm']:.2f}mm"
            )

    if args.viewer:
        import mujoco.viewer  # 延迟导入：无窗口环境不需要 Qt

        with mujoco.viewer.launch_passive(env.model, env.data) as viewer:
            run_all(viewer)
    else:
        run_all()

    # ---------------- 汇总 ---------------- #
    if results:
        import statistics

        print("=" * 84)
        print(f"[RESULT] episode 数       : {len(results)}")
        print(f"[RESULT] 平均存活         : {statistics.fmean(r['duration'] for r in results):.2f} s")
        print(f"[RESULT] 起立成功         : {sum(r['recovered'] for r in results)}/{len(results)}")
        print(f"[RESULT] 稳定段倾角       : {statistics.fmean(r['tilt_tail_deg'] for r in results):.2f}°")
        print(f"[RESULT] 稳定段高度       : {statistics.fmean(r['height_tail'] for r in results):.4f} m"
              f"（目标 squat {env.squat['base_height']:.4f} m）")
        print(f"[RESULT] 闭链残留         : 最大 {max(r['residual_mm'] for r in results):.2f} mm")
        print("=" * 84)
    return 0


if __name__ == "__main__":
    sys.exit(main())
