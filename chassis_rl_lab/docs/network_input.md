# RL 网络输入（策略观测）—— 25 维，按顺序

> 适用范围：`Chassis-Stand-Up-v0` / `Chassis-Stand-Up-Height-v0`（两阶段观测完全一致）。
> 网络只有一个输入向量：`obs`，形状 `[1, 25]`，`float32`。
> actor 与 critic 共用同一个观测组 `policy`（`obs_groups = {"actor": ["policy"], "critic": ["policy"]}`），
> 所以"网络需要输入什么"= 下表这 25 个数。

权威来源（改代码后以这些为准，不要手抄）：

| 来源 | 内容 |
| --- | --- |
| `chassis_rl_lab/tasks/stand_up/stand_up_env_cfg.py` → `ObservationsCfg.PolicyCfg` | 训练时 term 的**拼接顺序**与 `scale` |
| `exports/policy.json` → `observations` | 导出 ONNX 时写出的**部署用清单**（order / dim / scale） |
| `logs/rsl_rl/chassis_rl_stand_up/<run>/env.yaml` → `observations.policy` | 该 checkpoint **实际训练时**的观测配置 |
| `scripts/mujoco_sim2sim.py::obs()` | 独立复现的拼接实现（可对照） |

---

## 1. 输入顺序总表

`obs = concat([term0, term1, ... ])`，**每个 term 先乘它自己的 `scale`**，再按 `observations.order` 顺序拼接
（`concatenate_terms=True`、`concatenate_dim=-1`，无 history，无展平问题）。

| # | 索引 | term 名 | 维度 | 内容 | 单位 | scale | 数据来源 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | `obs[0:3]` | `base_ang_vel` | 3 | 机体系角速度（陀螺仪） | rad/s | **×0.25** | `imu_gyro` |
| 2 | `obs[3:6]` | `projected_gravity` | 3 | 机体系重力方向单位向量（加速度计） | g | ×1.0 | `imu_gravity` |
| 3 | `obs[6:9]` | `commands` | 3 | `[lin_vel_x_cmd, ang_vel_yaw_cmd, height_cmd×5]` | m/s, rad/s, m | ×1.0 | `commands_obs` |
| 4 | `obs[9:13]` | `hip_pos_rel` | 4 | 髋关节角 − squat 目标角 | rad | ×1.0 | `hip_pos_rel` |
| 5 | `obs[13:19]` | `dof_vel` | 6 | 4 个髋 + 2 个轮的关节角速度 | rad/s | **×0.05** | `actuated_dof_vel` |
| 6 | `obs[19:25]` | `last_action` | 6 | 上一控制步的策略动作（已 clip） | 无量纲 | ×1.0 | `isaaclab.envs.mdp.last_action` |

合计 **3+3+3+4+6+6 = 25**。导出脚本会校验 `sum(term.dim) == policy.obs_dim`，对不上直接报错。

---

## 2. 每个 term 的内部子顺序

### 2.1 `obs[0:3]` base_ang_vel

`[ω_x, ω_y, ω_z]`，**机体系（base_link）**，来自 `asset.data.root_ang_vel_b`。

- 训练期叠加陀螺仪零偏随机化（每 episode 常数）+ BMI088 噪声；
- 正方向：绕机体轴右手定则。

### 2.2 `obs[3:6]` projected_gravity

`[g_x, g_y, g_z]`，机体系下的重力方向（单位向量），来自 `asset.data.projected_gravity_b`。

- 机体**竖直站立**时 ≈ `(0, 0, -1)`；
- 训练期叠加 IMU 安装倾角偏置（每 episode 常数）+ 加速度计噪声。

### 2.3 `obs[6:9]` commands（3 维命令向量）

| 索引 | 内容 | 本任务取值 |
| --- | --- | --- |
| `obs[6]` | `lin_vel_x_cmd` 前进速度指令 | **固定 0**（本任务不做速度跟踪，预留给后续） |
| `obs[7]` | `ang_vel_yaw_cmd` 偏航角速度指令 | **固定 0** |
| `obs[8]` | `height_cmd` 目标机体高度 | 每 episode 在 `[0.16796, 0.26596] m` 内随机（= 收腿端 0.167660 + [0.3 mm, 98.3 mm]）；**函数内部已 ×5** |

> **部署要点**：第 3 个数是 `height_cmd × 5`，不是 `height_cmd`。即目标高度 0.20 m → `obs[8] = 1.00`。
> `ObsTerm` 的 `scale` 是 `null`（×1.0），×5 写在 `commands_obs()` 里，等价于 Fudan 的 `obs_scales.height_measurements=5.0`。

### 2.4 `obs[9:13]` hip_pos_rel（4 维髋角偏差）

顺序 = `HIP_ORDER`，**不是** articulation 内部顺序：

| 索引 | 关节 |
| --- | --- |
| `obs[9]` | `left_front_hip` (LF) |
| `obs[10]` | `left_back_hip` (LB) |
| `obs[11]` | `right_front_hip` (RF) |
| `obs[12]` | `right_back_hip` (RB) |

- 值 = `q_hip − q_hip,squat`（`data/squat_pose.json` 里的 squat 姿态），**rad，不缩放（×1.0）**；
- 因为是**差值**，CAD 零位偏置在差值里会**抵消**（推导见 §2.4.1）；但部署侧仍必须自己减，
  且基准要用**你自己电机坐标系下的 squat 读数**；
- `q = 0` = CAD 装配位 = 机械行程收回端；正转 = 前髋/后髋向下摆（腿伸长）。

> 图示见 `docs/figures/obs_hip_angles.png`（`tools/plot_hip_definition_figures.py` 生成）。

#### 2.4.1 这个偏移由谁减？——部署侧自己减，网络不会替你减

网络拿到的**就是差值**（`hip_pos_rel()` 在 `observations.py:124-129` 里已经 `joint_pos − target` 减完）。
ONNX 图内只有训练统计出来的 `(x − mean) / (std + eps)`，那是**数据分布统计量，不是机械零点**，
不会抵消你的安装零位（反过来：基准错了，那 4 维整体平移，相对训练分布变成十几 σ，策略直接饱和）。

部署侧写法：

```
obs[9+j] = a_j × (m_j − m_squat,j)          # j = LF, LB, RF, RB
```

| 符号 | 含义 |
| --- | --- |
| `m_j` | 该髋关节**当前**电机读数（rad） |
| `m_squat,j` | 该关节**在 squat 姿态下**的电机读数（4 个常数，逐关节标定，前/后通常不同） |
| `a_j` | `±1`（方向）× `1/减速比`（若返回的是电机轴角）；读数已是关节角且方向与仿真一致时 `a_j = ±1` |

为什么常数零位会抵消、标定却仍不可省：

```
q_sim,j − q_squat,j = (a_j·m_j + b_j) − (a_j·m_squat,j + b_j) = a_j·(m_j − m_squat,j)
```

- `b_j`（CAD 零位、`conventions.py` 里那套 −10.148° / +190.148° 偏置）在差值里**自动消失**——
  前提是 `m_j` 与 `m_squat,j` 用同一套坐标；
- 消失的只是 `b_j`；`m_squat,j` 本身必须实测，不能想当然。直接把 `squat_pose.json` 的
  `+0.03497 / −0.03497 rad` 当基准，只有当你的电机坐标系恰好与仿真一致时才成立。

**举例（你的场景）**：squat 时电机读 `0.5 rad`。`0.5 rad = 28.6°`，远大于 sim 的 `±0.035 rad (≈2°)`，
说明 0.5 是**你自己的安装零点**，不是仿真量。

- 若 4 个髋在 squat 时都读 0.5、且方向/单位与仿真一致 → 基准就是 0.5，`obs[9:13] ≈ 0` ✓（即减 0.5）；
- 若前髋读 0.5、后髋读 2.1（很常见）→ 必须各减各的，统一减 0.5 会让后髋常值偏 1.6 rad（≈92°），直接崩。

**标定步骤（4 个数，做一次）**：

1. 把腿摆到 squat 目标姿态（用与训练同一份 `squat_pose.json`），逐个读 4 个髋的电机值 → 这就是 `m_squat`；
2. 换一个明显不同的姿态（如髋再转 +10°），核对 `Δm_j` 与 `Δq_sim,j` 的**符号和比例** → 定出 `a_j`；
3. 把 4 个 `m_squat,j` 和 4 个 `a_j` 写进部署配置，运行时只算 `a_j·(m_j − m_squat,j)`。

> 另两点：① 基准永远是 **squat 姿态**，与阶段2 的"目标高度指令"无关；
> ② `dof_vel`（`obs[13:19]`）是角速度，无零位问题，但**符号与减速比同样要一致**。



### 2.5 `obs[13:19]` dof_vel（6 维关节角速度，先髋后轮）

| 索引 | 关节 |
| --- | --- |
| `obs[13]` | `left_front_hip` (LF) 髋角速度 |
| `obs[14]` | `left_back_hip` (LB) 髋角速度 |
| `obs[15]` | `right_front_hip` (RF) 髋角速度 |
| `obs[16]` | `right_back_hip` (RB) 髋角速度 |
| `obs[17]` | `wheel_left` 左轮角速度 |
| `obs[18]` | `wheel_right` 右轮角速度 |

- **先 4 个髋（`HIP_ORDER`）、再 2 个轮（`WHEEL_ORDER = (wheel_left, wheel_right)`）**；
- 单位 rad/s，**×0.05** 后喂网络（原始 rad/s 量级 ~10²，不缩放会淹没其它项）；
- 轮子**正转 = 车体 +x 前进**；
- 注意：机器人仿真里共 10 个关节（含 4 个被动 knee），这里**只取被驱动的 6 个**，维度与 Fudan 的 25 维布局对齐。knee 速度不进观测。

#### 2.5.1 轮速正负号怎么定（左右同号，`obs[17]` = 左、`obs[18]` = 右）

| 项 | 结论 |
| --- | --- |
| 正方向 | 绕**世界 +y** 轴右手定则 = **q 增大**；两轮**同号**，与左右无关 |
| 物理含义 | `+ω` = 轮子顶部向 +x 滚动 = **车体 +x 前进**；`−ω` = 后退 |
| 单位 / scale | rad/s × **0.05** 进网络；`v_x ≈ 0.068 × ω`（轮半径 0.068 m） |
| 差速 | 两轮同号同值 = 直行；`ω_right > ω_left` → 左转（`+yaw` 绕 +z）；反之右转 |

**为什么左右同号**（`assets/chassis-rl/urdf/chassis-rl-sim.urdf`）：左轮 `axis=(0,1,0)`；
右轮 `axis=(0,-1,0)`，但右侧关节系自带 `rpy 0 0 -3.1416`（绕 z 转 180°），
`R_z(180°)·(0,-1,0) = (0,+1,0)` —— 两者在**世界系里是同一个 +y 轴**。所以：

- **不要**在部署侧对右轮额外取负（那会把直行变成原地打转）；
- 代码链路里也没有任何取负：`actions.py` 的 `wheel_torque = wheel_torque_scale × a`、
  `observations.py::actuated_dof_vel` 直接取 `joint_vel`，正负号一路贯通。

**真机自检**：机器人静止时用手向前推（轮子自由前滚），`obs[17]`、`obs[18]` 应**都为正**；
若都为负 → 编码器/电调方向与 URDF 相反，此时**观测与动作必须同时取负**（只改一边会正反馈发散）。

> 同名 2 维 term `wheel_vel` 也存在于 `observations.py`，数值与 `obs[17:18]` 完全一致（都是原始 `joint_vel`），
> 当前 `stand_up` 任务用的是 6 维 `dof_vel`。


### 2.6 `obs[19:25]` last_action（6 维上一步动作）

上一控制步策略输出，顺序与动作接口一致：

| 索引 | 含义 |
| --- | --- |
| `obs[19:23]` | 4 个髋的上一动作（`HIP_ORDER`） |
| `obs[23:25]` | 2 个轮的上一动作（`WHEEL_ORDER`） |

- 是**已 clip 到 ±8.0 的原始动作**（单位"动作单位"，不是 Nm）；实际力矩换算：
  - 髋 `τ = clamp(2.5 × a, ±20 Nm)`（clip 8 → 持续上限 20 Nm，峰值 40 Nm）
  - 轮 `τ = clamp(1.0 × a, ±4.92 Nm)`
- 阶段1（`Chassis-Stand-Up-v0`）动作前 4 维被屏蔽（髋 PD 锁 squat），但 `last_action` 仍是完整 6 维。

---

## 3. 归一化：不要在部署侧重做

`exports/policy.onnx` 的 `obs_normalization_included = true`：
EmpiricalNormalization 已**在图内部**，公式 `(x - mean) / (std + eps)`，`eps = 1e-2` 加在 std 上。

因此部署端按下面顺序喂数即可：

```
原始传感量 → 逐 term 乘 scale（0.25 / 1.0 / 1.0 / 1.0 / 0.05 / 1.0）→ 拼成 25 维 → 送入 ONNX（图内归一化）
```

**不要**再手工做一次 `(x-mean)/std`，否则等于归一化两遍。

---

## 4. 观测噪声只在训练期存在

`ObservationsCfg.PolicyCfg.__post_init__` 里 `enable_corruption = True`（`ChassisStandUpEnvCfg_PLAY` 会置 `False`）。
噪声只加在两项上，且**不增加维度**（BMI088 实测标定值，1σ）：

| term | σ（x, y, z） | 说明 |
| --- | --- | --- |
| `base_ang_vel` | 0.009233, 0.005299, 0.005555 rad/s | 陀螺仪；在 ×0.25 **之前**施加，故噪声也被缩到 ×0.25 |
| `projected_gravity` | 0.031145, 0.034774, 0.041130 m/s² ÷ 9.81 | 加速度计，换算成单位 g |

其余 term（命令、髋角、关节速度、上一动作）**不加噪声**。部署时不叠加噪声。

---

## 5. 最小拼接示例（部署侧可直接照抄）

```python
import numpy as np

HIP_ORDER   = ("left_front_hip", "left_back_hip", "right_front_hip", "right_back_hip")
WHEEL_ORDER = ("wheel_left", "wheel_right")

def build_obs(ang_vel_b, proj_gravity_b, height_cmd_m,
              hip_q, squat_hip_q, hip_qd, wheel_qd, last_action,
              gyro_scale=0.25, dof_scale=0.05, height_scale=5.0):
    """按训练时的顺序拼 25 维观测。所有入参都是"机体/关节原始量"，scale 在这里乘。"""
    ang_vel = np.asarray(ang_vel_b, np.float32) * gyro_scale      # obs[0:3]，陀螺仪 ×0.25
    gravity = np.asarray(proj_gravity_b, np.float32)              # obs[3:6]，竖直时 ≈ (0,0,-1)
    cmds    = np.array([0.0, 0.0, float(height_cmd_m) * height_scale], np.float32)  # obs[6:9]
    hip_rel = (np.asarray([hip_q[j]        for j in HIP_ORDER], np.float32)
               - np.asarray([squat_hip_q[j] for j in HIP_ORDER], np.float32))       # obs[9:13]，rad
    dof_vel = np.concatenate([np.asarray([hip_qd[j]   for j in HIP_ORDER],  np.float32),
                              np.asarray([wheel_qd[j] for j in WHEEL_ORDER], np.float32)]) * dof_scale  # obs[13:19]
    act     = np.asarray(last_action, np.float32)                 # obs[19:25]，6 维，已 clip

    obs = np.concatenate([ang_vel, gravity, cmds, hip_rel, dof_vel, act])
    assert obs.shape == (25,), obs.shape
    return obs[None, :]                                           # [1, 25]
```

> 三个 scale 各管一项，别串：`gyro_scale=0.25` → `obs[0:3]`，`dof_scale=0.05` → `obs[13:19]`，
> `height_scale=5.0` → `obs[8]`；髋角 `obs[9:13]` 与动作 `obs[19:25]` 都 ×1.0。

---

## 6. 自检 / 复核命令

```powershell
# 1) 打印观测 order/dim/scale 并写出同名 metadata JSON（需 Isaac Sim）
#    正常导出即会在结尾打印 "[SUMMARY] obs dim = 25  terms = base_ang_vel(3), ..."
python scripts\export_onnx.py --checkpoint -1

# 2) 免 Isaac 导出（从 run 的 env.yaml 读观测配置，自带维度校验，约 2 s）
python tools\export_onnx_torch.py

# 3) MuJoCo sim2sim 打印 reset 后的 25 维观测，逐项对照
python scripts\mujoco_sim2sim.py --print-obs

# 4) 训练环境自检（观测维度、NaN、动作维度）
python tools\check_env.py
```

`tools/export_onnx_torch.py` 里 `OBS_TERM_DIMS` 是 term→维度的查表；新增观测项时必须同步补进去，否则报"未知观测项"。

---

## 7. 一句话总结

**输入 = 25 维向量：陀螺仪(×0.25, 3) → 投影重力(3) → 命令[0, 0, 高度×5](3) → 髋角相对 squat(LF,LB,RF,RB, 4) → 髋 4 + 轮 2 角速度(×0.05, 6) → 上一步动作(6)，归一化在 ONNX 图内。**

---

## 附录 A：网络输出（6 维动作）的顺序

`policy.onnx` 输出名 `actions`，形状 `[1, 6]`，`output_is_mean = true`（是动作均值，部署端**不再采样**）。

| 索引 | 含义 | 顺序 | 缩放 | 限幅 |
| --- | --- | --- | --- | --- |
| `a[0:4]` | 4 个**髋力矩** | `HIP_ORDER`：LF, LB, RF, RB | ×**2.5** Nm/unit | **±20 Nm** |
| `a[4:6]` | 2 个**轮力矩** | `WHEEL_ORDER`：`wheel_left`, `wheel_right` | ×**1.0** Nm/unit | **±4.92 Nm** |

处理次序：`clip(a, ±8.0)` → 乘各自 scale → `clamp` 到力矩上限。

- **符号**与观测同一套约定：正 = 绕世界 +y 右手定则。前髋 `+τ` → 髋角增大（伸腿方向）；
  后髋 `+τ` → 髋角增大（收腿方向）；轮 `+τ` → 车体 +x 前进。
- **knee 不在输出里**：每控制步用 `FiveBarSolver` 由实测 hip 解出 knee 目标（限位内留 `knee_margin=0.01` rad），
  位置伺服 kp=1000 / kv=25。
- **阶段1**（`Chassis-Stand-Up-v0`，`mask_hip_actions=True`）：`a[0:4]` **被忽略**，
  髋由 PD(300/10) 锁在 squat，只有 `a[4:6]` 生效（接口仍是 6 维，便于 stage2 resume）。
- **阶段2 前 40 步（0.4 s）**：settle 阶段——髋由 PD(300/10) 拉到收腿姿态 `q=0`、轮力矩强制 0，
  这段策略输出被丢弃；第 41 步起 6 维全部生效。
- 元数据里的 `hip_scale = 0.25` / `wheel_scale = 10.0` 是 **position / velocity 模式**的缩放，
  力矩模式下**不使用**；力矩模式只看 `hip_torque_scale` / `wheel_torque_scale`。
- 训练期还有动作延迟 0~20 控制步（0~40 ms @500 Hz）、力矩缩放 ±10%、力矩一阶低通 20~50 ms 等鲁棒化随机化；
  部署侧不必复现（真实总线延迟天然存在），但**不要**再做额外的反向处理。
- 输出端**没有**观测那样的归一化，不需要反归一化动作。

> 注：`actions.py:568` 的 docstring 写"夹到 ±HIP_EFFORT_LIMIT=40 Nm"是**过期注释**，
> 实际常量 `HIP_EFFORT_LIMIT = 20.0`（40 Nm 是执行器峰值，不是 clamp 上限）。
