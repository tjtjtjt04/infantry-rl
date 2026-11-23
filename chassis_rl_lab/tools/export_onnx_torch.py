#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""把 rsl_rl 的 .pt 策略导出为 ONNX + 元数据 JSON（**不需要 Isaac Sim**）。

与 ``scripts/export_onnx.py`` 的区别
------------------------------------
``scripts/export_onnx.py`` 走官方路径（``OnPolicyRunner.export_policy_to_onnx``），
需要启动 Isaac Sim 并从 env cfg 里读观测/动作元数据，启动一次 1~2 分钟。
本脚本只用 ``torch + onnx``，直接读 checkpoint 里的
``actor_state_dict``（``obs_normalizer._mean/_std`` + ``mlp.*``），**2 秒内**完成导出；
该 checkpoint 所属 run 目录里的 ``env.yaml`` 会被解析，用来还原这个 run 真实的
动作模式（力矩/位置、scale、limit）与观测顺序/scale，因此不会因为默认任务 cfg 变了而导出错。

导出的图与官方一致：
    * 输入 ``obs``：**未归一化**的 25 维观测（按 metadata 里的 order/scale 拼好）；
      obs 归一化 ``(x - mean) / (std + eps)`` **在图内部**，部署侧不要再做一次；
    * 输出 ``actions``：动作分布**均值**（确定性推理，不采样），shape ``[1, 6]``；
    * opset 18、batch 固定 1（无 dynamic axes）。

用法
----
    # 最新 run 的最新 checkpoint -> exports/chassis_standup_policy.onnx(+.json)
    python tools/export_onnx_torch.py

    # 指定 checkpoint / 输出路径
    python tools/export_onnx_torch.py ^
        --checkpoint logs\\rsl_rl\\chassis_rl_stand_up\\<run>\\model_11695.pt ^
        --output exports\\chassis_standup_policy.onnx

注意
----
* 数值校验用 ``onnx.reference.ReferenceEvaluator``（本机没装 onnxruntime）；
  装了 onnxruntime 时会优先用它，结论一致；
* 不要在 Isaac Sim 进程内跑 ``onnx.checker``（Windows 已知崩溃），本脚本是独立进程，无此问题。
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from torch import nn

# --------------------------------------------------------------------------- #
# 路径
# --------------------------------------------------------------------------- #
PROJECT_ROOT = Path(__file__).resolve().parents[1]       # ...\chassis_rl_lab
PKG_INNER = PROJECT_ROOT / "chassis_rl_lab"
DEFAULT_LOG_ROOT = PROJECT_ROOT / "logs" / "rsl_rl" / "chassis_rl_stand_up"
DEFAULT_OUTPUT = PROJECT_ROOT / "exports" / "chassis_standup_policy.onnx"

#: obs 各 term 的维度（顺序从 run 的 env.yaml 里读，维度按 term 名查表）
OBS_TERM_DIMS = {
    "base_ang_vel": 3,
    "projected_gravity": 3,
    "commands": 3,
    "hip_pos_rel": 4,
    "knee_pos_rel": 4,
    "hip_vel": 4,
    "wheel_vel": 2,
    "dof_vel": 6,
    "base_height": 1,
    "height_command": 1,
    "last_action": 6,
}

#: 关节顺序 / 约定（与 chassis_rl_lab.kinematics 一致）
HIP_ORDER = ("left_front_hip", "left_back_hip", "right_front_hip", "right_back_hip")
KNEE_ORDER = ("left_front_knee", "left_back_knee", "right_front_knee", "right_back_knee")
WHEEL_ORDER = ("wheel_left", "wheel_right")

HIP_EFFORT_LIMIT = 20.0
WHEEL_EFFORT_LIMIT = 4.92
HIP_PEAK_EFFORT = 40.0


# --------------------------------------------------------------------------- #
# 策略网络：归一化 + MLP（与 rsl_rl 的 MLPModel 前向等价）
# --------------------------------------------------------------------------- #
class PolicyNet(nn.Module):
    """``(obs - mean) / (std + eps) -> MLP -> action mean``。

    rsl_rl 的 ``EmpiricalNormalization.forward`` 是 ``(x - mean) / (std + eps)``，
    ``eps`` 默认 1e-2，**加在 std 上**（不是 var 上）——写成 ``(x-mean)/std`` 会有偏差。
    """

    def __init__(self, mean: torch.Tensor, std: torch.Tensor, mlp: nn.Module, eps: float = 1e-2) -> None:
        super().__init__()
        self.register_buffer("mean", mean)
        self.register_buffer("std", std)
        self.eps = float(eps)
        self.mlp = mlp

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.mlp((obs - self.mean) / (self.std + self.eps))


def build_policy(checkpoint: Path, device: str = "cpu") -> tuple[PolicyNet, dict]:
    """从 rsl_rl 5.x checkpoint 重建 actor（归一化 + MLP），返回 (net, info)。"""
    ckpt = torch.load(str(checkpoint), map_location="cpu", weights_only=False)
    if "actor_state_dict" not in ckpt:
        raise RuntimeError(f"{checkpoint} 里没有 actor_state_dict（不是 rsl_rl 5.x checkpoint？）")
    state = ckpt["actor_state_dict"]

    mean = state["obs_normalizer._mean"].float().clone()
    std = state["obs_normalizer._std"].float().clone()

    linear_keys = sorted(
        (k for k in state if k.startswith("mlp.") and k.endswith(".weight")),
        key=lambda k: int(k.split(".")[1]),
    )
    layers: list[nn.Module] = []
    for i, key in enumerate(linear_keys):
        out_dim, in_dim = state[key].shape
        layers.append(nn.Linear(int(in_dim), int(out_dim)))
        if i < len(linear_keys) - 1:
            layers.append(nn.ELU())
    mlp = nn.Sequential(*layers)
    mlp.load_state_dict({k[4:]: v for k, v in state.items() if k.startswith("mlp.")})
    mlp.eval()

    net = PolicyNet(mean, std, mlp).to(device).eval()
    info = {
        "obs_dim": int(mean.shape[-1]),
        "act_dim": int(state[linear_keys[-1]].shape[0]),
        "hidden": [int(state[k].shape[0]) for k in linear_keys[:-1]],
        "activation": "elu",
        "iter": ckpt.get("iter"),
        "has_normalizer": True,
        "checkpoint": str(checkpoint),
    }
    return net, info


# --------------------------------------------------------------------------- #
# 从 run 的 env.yaml 还原该 checkpoint 的真实配置
# --------------------------------------------------------------------------- #
def load_run_config(checkpoint: Path) -> dict:
    """读 checkpoint 同级目录的 env.yaml（rsl_rl 训练时自动 dump 的完整 env 配置）。

    找不到时返回空 dict，调用方退回默认常量并给出 warning。
    """
    env_yaml = checkpoint.parent / "env.yaml"
    if not env_yaml.is_file():
        return {}
    try:
        import yaml
    except ImportError:
        return {}
    try:
        cfg = yaml.load(env_yaml.read_text(encoding="utf-8"), Loader=yaml.UnsafeLoader)
    except Exception:  # noqa: BLE001 - 配置解析失败不应阻断导出
        return {}
    if not isinstance(cfg, dict):
        return {}

    out: dict = {"env_yaml": str(env_yaml)}
    # ---- 动作项 ----
    actions = cfg.get("actions") or {}
    term = None
    for value in actions.values():
        if isinstance(value, dict) and "hip_control" in value:
            term = value
            break
    if term:
        out["action"] = {
            "hip_control": str(term.get("hip_control", "position")),
            "wheel_control": str(term.get("wheel_control", "velocity")),
            "use_hip_actions": bool(term.get("use_hip_actions", True)),
            "mask_hip_actions": bool(term.get("mask_hip_actions", False)),
            "hip_scale": float(term.get("hip_scale", 0.25)),
            "hip_torque_scale": float(term.get("hip_torque_scale", 5.0)),
            "wheel_scale": float(term.get("wheel_scale", 10.0)),
            "wheel_torque_scale": float(term.get("wheel_torque_scale", 1.0)),
            "clip_actions": term.get("clip_actions"),
            "knee_margin": float(term.get("knee_margin", 0.01)),
            "settle_steps": int(term.get("settle_steps", 0) or 0),
        }
    # ---- 观测项顺序（dict 顺序 = Isaac 的拼接顺序） ----
    obs = cfg.get("observations") or {}
    group = obs.get("policy") or {}
    terms = []
    for name, value in group.items():
        if name in ("concatenate_terms", "concatenate_dim", "enable_corruption",
                    "history_length", "flatten_history_dim"):
            continue
        if isinstance(value, dict):
            scale = value.get("scale", 1.0)
            terms.append({"name": name, "scale": float(scale) if isinstance(scale, (int, float)) else 1.0})
    if terms:
        out["obs_terms"] = terms
    # ---- 频率 ----
    sim = cfg.get("sim") or {}
    out["sim"] = {
        "dt": float(sim.get("dt", 1.0 / 200.0)),
        "decimation": int(cfg.get("decimation", 2)),
    }
    return out


def build_obs_metadata(run_cfg: dict, obs_dim: int) -> dict:
    """生成 observations 段（顺序/scale/维度），并校验维度与网络输入一致。"""
    terms_in = run_cfg.get("obs_terms")
    if not terms_in:
        # 没有 env.yaml：用当前 5 个任务通用的 25 维布局（见 usage.md §7.3）
        terms_in = [
            {"name": "base_ang_vel", "scale": 0.25},
            {"name": "projected_gravity", "scale": 1.0},
            {"name": "commands", "scale": 1.0},
            {"name": "hip_pos_rel", "scale": 1.0},
            {"name": "dof_vel", "scale": 0.05},
            {"name": "last_action", "scale": 1.0},
        ]
        note = "env.yaml 缺失，按项目通用 25 维布局填写"
    else:
        note = "顺序与 scale 来自该 run 的 env.yaml"

    terms = []
    for t in terms_in:
        name = t["name"]
        if name not in OBS_TERM_DIMS:
            raise RuntimeError(f"未知观测项 {name!r}，请把它补进 OBS_TERM_DIMS")
        terms.append({"name": name, "dim": OBS_TERM_DIMS[name], "scale": float(t["scale"])})
    total = sum(t["dim"] for t in terms)
    if total != obs_dim:
        raise RuntimeError(f"观测维度对不上：各 term 合计 {total}，网络输入是 {obs_dim}")

    return {
        "group": "policy",
        "dim": total,
        "order": [t["name"] for t in terms],
        "terms": terms,
        "note": (
            note
            + "；obs = 按 order 顺序把各 term 输出拼接（concatenate_terms=True），"
            "每个 term 先乘它自己的 scale，然后送进 ONNX（归一化在图内部）。"
        ),
    }


def build_actions_metadata(action_cfg: dict) -> dict:
    """生成 actions 段（该 run 的真实映射）。"""
    hip_control = action_cfg.get("hip_control", "torque")
    wheel_control = action_cfg.get("wheel_control", "torque")
    hip_scale = float(action_cfg.get("hip_scale", 0.25))
    wheel_scale = float(action_cfg.get("wheel_scale", 10.0))
    hip_torque_scale = float(action_cfg.get("hip_torque_scale", 5.0))
    wheel_torque_scale = float(action_cfg.get("wheel_torque_scale", 1.0))
    clip_actions = action_cfg.get("clip_actions")

    if hip_control == "torque":
        hip_map = (
            f"hip_torque[i] = clamp(hip_torque_scale * a[i], ±{HIP_EFFORT_LIMIT:g} Nm)"
            f"（顺序 = hip_order；hip_torque_scale = {hip_torque_scale:g} Nm/unit）"
        )
    else:
        hip_map = (
            f"hip_target[i] = squat_hip[i] + hip_scale * a[i]（顺序 = hip_order，最后 clamp 到关节限位；"
            f"hip_scale = {hip_scale:g} rad/unit）"
        )
    if wheel_control == "torque":
        wheel_map = (
            f"wheel_torque[i] = clamp(wheel_torque_scale * a[{4} + i], ±{WHEEL_EFFORT_LIMIT:g} Nm)"
            f"（顺序 = wheel_order；wheel_torque_scale = {wheel_torque_scale:g} Nm/unit；"
            "正力矩 = 车体 +x 前进）"
        )
    else:
        wheel_map = (
            f"wheel_target[i] = clamp(wheel_scale * a[{4} + i], ±wheel 速度上限)（顺序 = wheel_order，单位 rad/s）"
        )

    return {
        "dim": 6,
        "term_name": "wheel_leg",
        "term_type": "ChassisWheelLegAction",
        "use_hip_actions": bool(action_cfg.get("use_hip_actions", True)),
        "mask_hip_actions": bool(action_cfg.get("mask_hip_actions", False)),
        "hip_control": hip_control,
        "wheel_control": wheel_control,
        "hip_scale": hip_scale,
        "hip_torque_scale_nm_per_unit": hip_torque_scale,
        "wheel_scale": wheel_scale,
        "wheel_torque_scale_nm_per_unit": wheel_torque_scale,
        "hip_effort_limit_nm": HIP_EFFORT_LIMIT,
        "hip_peak_effort_nm": HIP_PEAK_EFFORT,
        "wheel_effort_limit_nm": WHEEL_EFFORT_LIMIT,
        "clip_actions": clip_actions,
        "knee_margin": action_cfg.get("knee_margin", 0.01),
        "settle_steps": action_cfg.get("settle_steps", 0),
        "mapping": {
            "a[0:4]": hip_map,
            "a[4:6]": wheel_map,
            "knee": (
                "knee 不在动作里：每个控制步用 FiveBarSolver 由实测 hip 解出 knee 目标"
                "（warm start + 限位内留 knee_margin）后作为位置目标下发"
            ),
        },
        "note": (
            f"策略动作先被 clip 到 ±{clip_actions if clip_actions is not None else '∞'}，"
            "再按上表映射为关节力矩/目标。"
        ),
    }


# --------------------------------------------------------------------------- #
# 导出 + 校验
# --------------------------------------------------------------------------- #
def export_onnx(net: PolicyNet, obs_dim: int, out_path: Path) -> None:
    dummy = torch.zeros(1, obs_dim, dtype=torch.float32)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        net,
        (dummy,),
        str(out_path),
        input_names=["obs"],
        output_names=["actions"],
        opset_version=18,
        do_constant_folding=True,
        dynamic_axes=None,  # batch 固定 1，与官方导出一致
        verbose=False,
    )


def verify_onnx(net: PolicyNet, out_path: Path, obs_dim: int, n_random: int = 8) -> dict:
    """onnx.checker + 数值对比（torch vs ONNX 推理）。

    判据用**相对误差**：随机输入下动作量级可能到几十，float32 matmul 的绝对误差
    1e-4 属于正常精度（相对 ~1e-6），用绝对阈值会误报。
    """
    import onnx

    model = onnx.load(str(out_path))
    onnx.checker.check_model(model)
    result = {"checker": "ok", "backend": "onnx.reference.ReferenceEvaluator", "max_abs_diff": None}

    sess = None
    try:  # 装了 onnxruntime 就优先用它（更快，且与部署侧一致）
        import onnxruntime as ort

        sess = ort.InferenceSession(str(out_path), providers=["CPUExecutionProvider"])
        result["backend"] = "onnxruntime"
    except Exception:  # noqa: BLE001 - 没装就退回 onnx 自带解释器
        from onnx.reference import ReferenceEvaluator

        sess = ReferenceEvaluator(model)

    rng = np.random.default_rng(0)
    # 零观测（= 理想静止 squat）+ 按归一化统计量采样的"在分布"观测（mean ± 2σ），
    # 这样校验落在策略实际工作区，而不是随机噪声推到远处的区域。
    mean = net.mean.detach().numpy().astype(np.float32)
    std = net.std.detach().numpy().astype(np.float32)
    inputs = [np.zeros((1, obs_dim), dtype=np.float32), mean.copy()]
    inputs += [(mean + std * rng.normal(0.0, 2.0, size=(1, obs_dim))).astype(np.float32) for _ in range(n_random)]

    max_diff = 0.0
    max_scale = 1.0
    for x in inputs:
        y_onnx = sess.run(None, {"obs": x})[0]
        with torch.no_grad():
            y_torch = net(torch.from_numpy(x)).numpy()
        max_diff = max(max_diff, float(np.max(np.abs(y_onnx - y_torch))))
        max_scale = max(max_scale, float(np.max(np.abs(y_torch))))
    result["max_abs_diff"] = max_diff
    result["max_action"] = max_scale
    result["max_rel_diff"] = max_diff / max_scale
    result["n_cases"] = len(inputs)
    return result


# --------------------------------------------------------------------------- #
# checkpoint 解析
# --------------------------------------------------------------------------- #
def resolve_checkpoint(log_root: Path, load_run: str = ".*") -> Path:
    runs = [p for p in log_root.iterdir() if p.is_dir() and re.match(load_run, p.name)]
    if not runs:
        raise FileNotFoundError(f"{log_root} 下没有匹配 {load_run!r} 的 run 目录")
    run_dir = sorted(runs, key=lambda p: p.name)[-1]
    ckpts = sorted(
        (p for p in run_dir.glob("model_*.pt")),
        key=lambda p: int(re.search(r"(\d+)", p.name).group(1)) if re.search(r"(\d+)", p.name) else -1,
    )
    if not ckpts:
        raise FileNotFoundError(f"{run_dir} 下没有 model_*.pt")
    return ckpts[-1]


# --------------------------------------------------------------------------- #
# 主流程
# --------------------------------------------------------------------------- #
def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8")
        except Exception:  # noqa: BLE001
            pass

    parser = argparse.ArgumentParser(
        description="把 rsl_rl .pt 导出为 ONNX + 元数据 JSON（不需要 Isaac Sim）",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--checkpoint", type=str, default=None, help=".pt 路径（默认取最新 run 的最新 checkpoint）")
    parser.add_argument("--load_run", type=str, default=".*", help="--checkpoint 省略时匹配 run 目录的正则")
    parser.add_argument("--log_root", type=Path, default=DEFAULT_LOG_ROOT, help="日志根目录")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT, help="ONNX 输出路径（同名 .json 写元数据）")
    parser.add_argument("--task", type=str, default=None, help="任务 id（只写进元数据，便于追溯）")
    parser.add_argument("--verify", action="store_true", default=True, help="导出后做 onnx.checker + 数值对比")
    parser.add_argument("--no-verify", dest="verify", action="store_false", help="跳过校验")
    args = parser.parse_args(argv)

    # ---------------- 1. checkpoint ---------------- #
    if args.checkpoint:
        ckpt_path = Path(args.checkpoint).resolve()
    else:
        ckpt_path = resolve_checkpoint(Path(args.log_root).resolve(), args.load_run)
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"checkpoint 不存在: {ckpt_path}")

    net, info = build_policy(ckpt_path)
    run_cfg = load_run_config(ckpt_path)
    action_cfg = run_cfg.get("action") or {}
    sim_cfg = run_cfg.get("sim") or {"dt": 1.0 / 200.0, "decimation": 2}

    obs_meta = build_obs_metadata(run_cfg, info["obs_dim"])
    act_meta = build_actions_metadata(action_cfg)

    # ---------------- 2. 导出 ---------------- #
    out_path = args.output if args.output.suffix.lower() == ".onnx" else args.output.with_suffix(".onnx")
    print("=" * 82)
    print(f"[INFO] checkpoint     : {ckpt_path}")
    print(f"[INFO] 训练迭代       : {info['iter']}")
    print(f"[INFO] 网络           : {info['obs_dim']} -> {info['hidden']} -> {info['act_dim']}（{info['activation']}）")
    print(f"[INFO] 配置来源       : {run_cfg.get('env_yaml', '（无 env.yaml，用默认常量）')}")
    dims_txt = ", ".join(f"{t['name']}({t['dim']})" for t in obs_meta["terms"])
    print(f"[INFO] 观测           : {obs_meta['dim']} 维 = {dims_txt}")
    print(f"[INFO] 动作           : hip={act_meta['hip_control']} / wheel={act_meta['wheel_control']}")
    print(f"[INFO] 输出           : {out_path}")
    print("=" * 82)

    export_onnx(net, info["obs_dim"], out_path)
    size_kb = out_path.stat().st_size / 1024.0
    print(f"[INFO] ONNX 已导出    : {out_path}  ({size_kb:.1f} KiB, opset 18, batch=1)")

    # ---------------- 3. 校验 ---------------- #
    check: dict = {"checker": "skipped"}
    if args.verify:
        check = verify_onnx(net, out_path, info["obs_dim"])
        tol = 1e-5
        ok = check["max_rel_diff"] is not None and check["max_rel_diff"] < tol
        print(f"[INFO] onnx.checker   : {check['checker']}")
        print(f"[INFO] 数值校验       : torch vs {check['backend']}  "
              f"max|Δ| = {check['max_abs_diff']:.3e}（相对 {check['max_rel_diff']:.2e}，"
              f"动作幅度 {check['max_action']:.1f}；{check['n_cases']} 组输入，容差 {tol:g}）"
              f"  -> {'通过' if ok else '失败'}")
        if not ok:
            raise RuntimeError("ONNX 与 torch 输出不一致，导出结果不可用")

    # ---------------- 4. 元数据 ---------------- #
    control_hz = 1.0 / (float(sim_cfg["dt"]) * int(sim_cfg["decimation"]))
    metadata = {
        "format": "chassis_rl_lab_policy_metadata",
        "format_version": 1,
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "task": args.task,
        "checkpoint": str(ckpt_path),
        "checkpoint_info": {
            "iter": info["iter"],
            "size_bytes": ckpt_path.stat().st_size,
            "sha256": _sha256(ckpt_path),
            "mtime": datetime.fromtimestamp(ckpt_path.stat().st_mtime).isoformat(timespec="seconds"),
        },
        "rsl_rl_version": _rsl_rl_version(),
        "exporter": "tools/export_onnx_torch.py（Isaac-free）",
        "config_source": run_cfg.get("env_yaml"),
        "onnx": {
            "file": out_path.name,
            "path": str(out_path),
            "checker": f"{check['checker']}" + (f" / max|Δ|={check['max_abs_diff']:.2e}" if check.get("max_abs_diff") is not None else ""),
            "input_names": ["obs"],
            "output_names": ["actions"],
            "obs_dim": obs_meta["dim"],
            "action_dim": act_meta["dim"],
            "batch": 1,
            "opset": 18,
            "output_is_mean": True,
            "obs_normalization_included": True,
            "normalization": "(obs - mean) / (std + eps)，eps=1e-2 加在 std 上（rsl_rl EmpiricalNormalization）",
            "note": "batch 固定 1（无 dynamic axes）；obs_normalization_included=True 表示图内已归一化，部署侧不得重复归一化。",
        },
        "observations": obs_meta,
        "actions": act_meta,
        "height_command": {
            "channel": "observations.order 里 commands 的第 3 维（commands = [lin_vel_x, ang_vel_yaw, height_cmd×5]）",
            "unit": "m（喂进去之前 ×5）",
            "note": "速度指令本任务不做跟踪，前两维固定 0；高度跟踪任务要把目标高度填第 3 维。",
        },
        "joints": {
            "hip_order": list(HIP_ORDER),
            "knee_order": list(KNEE_ORDER),
            "wheel_order": list(WHEEL_ORDER),
            "convention": {
                "frame": "base_link：x 前 / y 左 / z 上",
                "joint_positive": "所有关节绕世界 +y 轴右手定则旋转为正，左右同号",
                "wheel_positive": "轮子正转 = 车体 +x（前进）；前进需要正轮速",
                "q_zero": "q=0 = CAD 装配位 = 机械行程收回端",
            },
        },
        "squat_pose": _squat_pose_section(),
        "wheel": {"radius": _wheel_radius()},
        "sim": {
            "dt": float(sim_cfg["dt"]),
            "decimation": int(sim_cfg["decimation"]),
            "control_hz": control_hz,
            "physics_engine": "PhysX (Isaac Sim)",
            "note": "MuJoCo sim2sim 复现时用 tools/build_mjcf.py + scripts/mujoco_sim2sim.py",
        },
        "deployment_notes": [
            "观测：按 observations.order 顺序拼接各 term，并逐项乘 terms[i].scale。",
            "归一化：已在 ONNX 图内，部署端输入原始（乘过 scale 的）观测，不要再归一化。",
            "动作：输出为动作均值 [1,6]，先 clip 到 ±clip_actions，再按 actions.mapping 换算。",
            "knee 不参与动作：用与训练一致的解析闭链解算（同一份 chassis_rl_planar.json / squat_pose.json）。",
            "关节符号：绕世界 +y 右手定则正转，左右同号；轮子正转 = 车体前进。",
        ],
        "warnings": [] if run_cfg.get("env_yaml") else ["未找到 env.yaml，动作/频率元数据来自默认常量"],
    }
    meta_path = out_path.with_suffix(".json")
    meta_path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[INFO] 元数据已写入  : {meta_path}")
    print("-" * 82)
    print(f"[SUMMARY] obs {obs_meta['dim']} 维 | act {act_meta['dim']} 维 | 控制 {control_hz:.0f} Hz "
          f"| hip×{act_meta.get('hip_torque_scale_nm_per_unit')} Nm / wheel×{act_meta.get('wheel_torque_scale_nm_per_unit')} Nm")
    print("-" * 82)
    return 0


def _sha256(path: Path) -> str:
    """文件 sha256（687 KB 的 checkpoint 约 1 ms）。"""
    import hashlib

    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _rsl_rl_version() -> str | None:
    try:
        import importlib.metadata as metadata

        return metadata.version("rsl-rl-lib")
    except Exception:  # noqa: BLE001
        return None


def _squat_pose_section() -> dict:
    """squat 姿态（读数据文件；读不到就留空，不阻断导出）。"""
    path = PKG_INNER / "data" / "squat_pose.json"
    if not path.is_file():
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    return {
        "data": data,
        "base_height": data.get("base_height"),
        "note": "hips/knees 为 squat 姿态绝对关节角（rad），左右相同。",
    }


def _wheel_radius() -> float | None:
    path = PKG_INNER / "data" / "squat_pose.json"
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8")).get("wheel_radius")


if __name__ == "__main__":
    sys.exit(main())
