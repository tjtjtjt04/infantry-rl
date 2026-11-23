# chassis_rl_lab 使用手册（训练 / 续训 / 回放 / 数据 / 部署）

> 所有命令都在**项目根**执行。8 GB 显存建议 `--num_envs 256`（更稳；1024 有 GPU TDR 崩溃风险）。
>
> ```powershell
> cd D:\Robomaster\RL\chassis_rl_lab
> ```
>
> 观测 **25 维** / 动作 **6 维**（4 髋力矩 + 2 轮力矩），所有任务维度一致，可互相 `--resume`。

## 1. 任务一览

| 任务 id | 用途 | 起点 | 髋关节 | 高度指令 |
|---|---|---|---|---|
| `Chassis-Stand-Up-Squat-Fixed-v0` | **课程①**：固定方向倒地→起立→蹲姿平衡 | 收腿倒地（pitch +14~19° 固定） | 全开放（6 维力矩） | 固定最低 0.1717 m |
| `Chassis-Stand-Up-Squat-v0` | **课程②**：随机方向倒地→起立→蹲姿平衡 | 收腿倒地（方向随机） | 全开放 | 固定最低 0.1717 m |
| `Chassis-Stand-Up-Height-v0` | **课程③**：变腿长（高度跟踪 0.172~0.270 m） | 收腿倒地（方向随机） | 全开放 | 每 episode 随机 |
| `Chassis-Stand-Up-Recovery-v0` | 旧版：倒地自起+平衡（不跟踪高度） | 收腿倒地（随机） | 全开放 | 固定名义 0.1716 m |
| `Chassis-Stand-Up-v0` | 旧版：屏蔽髋、纯轮平衡（阶段1预训练） | 倒地（squat 腿型） | **屏蔽**（腿不动） | 固定名义 0.1716 m |

**推荐训练顺序（课程 A）**：`Squat-Fixed` → `Squat` → `Height`，每段 `--resume` 上一段。

## 2. 最常用命令

### 2.1 课程① 固定方向倒地（最低腿长 + 髋全开放）

```powershell
# 从已有模型继续（推荐）：--resume --load_checkpoint <模型路径>
D:\miniconda\envs\RM\python.exe scripts\train.py --headless ^
  --task Chassis-Stand-Up-Squat-Fixed-v0 ^
  --resume --load_checkpoint "logs\rsl_rl\chassis_rl_stand_up\2026-11-07_20-46-35_squat_hips_cont\model_6698.pt" ^
  --num_envs 256 --max_iterations 500 --export_interval 100 --run_name c1_fixed

# 从头训练：去掉 --resume 那一行
```

### 2.2 课程② 随机方向倒地

```powershell
D:\miniconda\envs\RM\python.exe scripts\train.py --headless ^
  --task Chassis-Stand-Up-Squat-v0 ^
  --resume --load_run ".*c1_fixed" --load_checkpoint -1 ^
  --num_envs 256 --max_iterations 500 --export_interval 100 --run_name c2_random
```

### 2.3 课程③ 变腿长（0.172~0.270 m）

```powershell
D:\miniconda\envs\RM\python.exe scripts\train.py --headless ^
  --task Chassis-Stand-Up-Height-v0 ^
  --resume --load_run ".*c2_random" --load_checkpoint -1 ^
  --num_envs 256 --max_iterations 1500 --export_interval 100 --run_name c3_height
```

- 高度指令带 curriculum（1500 iter 内从名义高度慢慢放开到 0.270）；
- 奖励：`exp(-(h-h_cmd)²/0.0025)×3.0` + 误差平方惩罚 `-(h-h_cmd)²×40` + 高度变化率惩罚；
- 成功判据：`Episode_Reward/base_height_track` 上升、`Height/now` 跟随 0.172~0.270、`State/hip_split` < 0.05 rad。

### 2.4 既有模型的当前水平（参考）

| run / checkpoint | 行为 |
|---|---|
| `2026-11-07_20-46-35_squat_hips_cont\model_6698` | 蹲姿（最低腿长）起立+平衡：ep_len 1000、failed_to_recover 0、高度误差 +0.6 mm、劈叉 0.009 rad（**50 Hz 时代训练**） |
| `2026-11-07_18-35-00_stage2_sym027_v2\model_5899` | 变腿长：0.172~0.270 m 跟踪误差 ≤ 数 mm、劈叉 0.014 rad（**50 Hz 时代训练**） |

## 3. 回放 / 查看效果

### 3.1 回放（GUI 窗口）

```powershell
# 蹲姿模型（课程①②）：去掉 --headless 就会打开 Isaac Sim 视口
D:\miniconda\envs\RM\python.exe scripts\play.py --task Chassis-Stand-Up-Squat-v0 ^
  --load_run ".*c2_random" --checkpoint -1 --num_envs 1 --episodes 2 --no-assist --trace

# 变腿长模型（课程③）：--height_sweep 每 N 步在最低/最高高度间切换，肉眼可见起伏
D:\miniconda\envs\RM\python.exe scripts\play.py --task Chassis-Stand-Up-Height-v0 ^
  --load_run ".*c3_height" --checkpoint -1 --num_envs 1 --episodes 2 --no-assist ^
  --height_sweep --sweep_interval 100 --trace
```

- `--trace`：打印 `pitch/roll/base_z`；Height 任务额外打印 `h_cmd`（指令高度）/`h_err`；
- `--height_sweep` 的范围取任务 cfg（Height 任务为 0.172↔0.270）；
- 回放默认带观测噪声；平衡辅助**现在只有阶段1**（`Chassis-Stand-Up-v0`）还开着——蹲姿 / Squat-Fixed / Recovery / Height 任务默认已无辅助，判断真实水平加 `--no-noise` 即可（阶段1 的模型还需加 `--no-assist`）。

### 3.2 查看指定 run / 指定 .pt

```powershell
# 列出所有 checkpoint（按时间）
Get-ChildItem logs\rsl_rl\chassis_rl_stand_up -Recurse -Filter "model_*.pt" |
  Sort-Object LastWriteTime | Select-Object FullName, LastWriteTime

# 回放指定 .pt（完整路径最稳）
D:\miniconda\envs\RM\python.exe scripts\play.py --task Chassis-Stand-Up-Squat-v0 ^
  --checkpoint "logs\rsl_rl\chassis_rl_stand_up\<run>\model_XXXX.pt" --num_envs 1 --episodes 2 --no-assist

# 看 .pt 内容（迭代数/键名）
D:\miniconda\envs\RM\python.exe -c "import torch; d=torch.load(r'logs\rsl_rl\chassis_rl_stand_up\<run>\model_XXXX.pt', map_location='cpu', weights_only=False); print(list(d.keys())); print('iter =', d.get('iter'))"
```

### 3.3 量化检查（无窗口）

```powershell
# 高度跟踪：给 0.172 / 0.221 / 0.270 三档指令，打印实测高度/误差/劈叉（仅适合 Height 模型）
D:\miniconda\envs\RM\python.exe tools\check_height_tracking.py ^
  --checkpoint "logs\rsl_rl\chassis_rl_stand_up\<run>\model_XXXX.pt" --num_envs 3

# 环境自检（动作/观测维度、奖励有限性、基础高度）
D:\miniconda\envs\RM\python.exe tools\check_env.py --task Chassis-Stand-Up-Squat-v0 --num_envs 8 --steps 120
```

### 3.4 TensorBoard

```powershell
D:\miniconda\envs\RM\python.exe -m tensorboard.main --logdir logs\rsl_rl\chassis_rl_stand_up --port 6006
```

重点指标：`Height/target`、`Height/now`、`Height/error`、`State/hip_split`、`Episode_Reward/base_height_track`、
`Train/mean_episode_length`、`Episode_Termination/failed_to_recover`。

## 4. 训练数据（`data/`，按时间戳快照，不覆盖）

每 `--export_interval` 轮（默认 100）导出一次"从训练开始到当前"的累计数据，
**每次在 run 文件夹内新建一个时间戳快照**（历史全部保留）；训练结束 / Ctrl+C 再存最终快照：

```
data\<时间戳>_<run名>\
    snapshot_<YYYYmmdd_HHMMSS>\
        metrics.csv          全部指标（iteration,tag,value 长格式；含 Height/State/Joint/*）
        height_tracking.csv  高度跟踪宽表（height_target / height_now / height_error）
        summary.json         各指标 first/last/min/max + checkpoint 列表 + 训练配置
        README.md
        env.yaml / agent.yaml
        plots\
            00_height_tracking.png   目标 vs 当前高度 / 误差
            01_train.png             平均奖励 / episode 长度
            02_episode_reward.png    奖励分项
            03_termination.png       终止项比例
            04_losses.png            损失
            05_policy_lr.png         lr / action std
            06_perf.png              FPS / 耗时
            07_base_state.png        机体高度 / pitch-roll / 速度 / 劈叉
            08_joint_positions.png   各关节位置（4 hip + 4 knee + 2 wheel）
            09_joint_velocities.png  各关节速度
            10_joint_torques.png     各关节力矩
```

打开最新快照：

```powershell
$run  = Get-ChildItem data -Directory | Sort-Object Name | Select-Object -Last 1
$snap = Get-ChildItem $run.FullName -Directory | Sort-Object Name | Select-Object -Last 1
start "" "$($snap.FullName)\plots"
start "" "$($snap.FullName)\height_tracking.csv"
```

补导出已有 run：`... tools\export_training_data.py --log_dir <run 目录> [--data_root D:\rl_data]`

## 5. 指令替换对照表

### 5.1 训练 / 续训

| 我想… | 参数 |
|---|---|
| 换课程阶段 | `--task Chassis-Stand-Up-Squat-Fixed-v0 / Chassis-Stand-Up-Squat-v0 / Chassis-Stand-Up-Height-v0` |
| 并行环境数 | `--num_envs 256`（默认；1024 易触发驱动 TDR） |
| 训练长度 | `--max_iterations 500`（这是**追加**轮数；续训从 checkpoint 的 iter 接着算） |
| 区分实验 | `--run_name c1_fixed` |
| 续训最新 | `--resume`（自动找该实验最新 run 的最新 checkpoint） |
| 续训指定 run 的最新 | `--resume --load_run ".*c2_random" --load_checkpoint -1` |
| 续训指定 .pt | `--resume --load_checkpoint "logs\...\model_6698.pt"` |
| 数据保存频率 | `--export_interval 100`（0 = 只在结束时导出） |
| 不导出数据 | `--no_data_export` |
| 改数据根目录 | `--data_root D:\rl_data` |
| 随机种子 | `--seed 17`（默认） |
| 保存间隔 | `--save_interval 50`（默认） |

### 5.2 回放 / 导出

| 我想… | 命令 |
|---|---|
| 回放最新模型 | `... scripts\play.py --load_run ".*<run>" --checkpoint -1 --episodes 2 --no-assist` |
| 回放指定 .pt | `... scripts\play.py --checkpoint "logs\...\model_XXXX.pt" ...` |
| **MuJoCo sim2sim** | `... tools\build_mjcf.py` 然后 `... scripts\mujoco_sim2sim.py --steps 2000`（见 §10） |
| 看变腿高起伏 | 加 `--height_sweep --sweep_interval 100`（仅 Height 任务） |
| 打印逐步数值 | 加 `--trace` |
| GUI 窗口 | 去掉 `--headless`，`--num_envs 1` |
| 导出 ONNX（最新） | `... scripts\export_onnx.py --checkpoint -1`（**需要 Isaac Sim**，输出 `exports\chassis_standup_policy.onnx`，25 维输入） |
| **导出 ONNX（免 Isaac，推荐）** | `... tools\export_onnx_torch.py`（2 秒，读 run 的 env.yaml 定动作/观测元数据，自带数值校验） |
| 导出指定 .pt | `... scripts\export_onnx.py --task Chassis-Stand-Up-Height-v0 --checkpoint "logs\...\model_XXXX.pt"` |
| 校验 ONNX | 独立进程：`... -c "import onnx;m=onnx.load(r'exports\chassis_standup_policy.onnx');onnx.checker.check_model(m);print('OK')"` |
| 环境自检 | `... tools\check_env.py --task <任务 id> --num_envs 8 --steps 120` |
| 展示用 USD | `... tools\make_display_usd.py --verify` |

## 6. 鲁棒性（当前训练默认开启）

| 类别 | 内容 | 位置 |
|---|---|---|
| 观测噪声 | BMI088 陀螺/加速度计噪声 | `sensor_noise.py` + ObsTerm |
| IMU 零偏/安装误差 | 陀螺零偏 ±0.01 rad/s、倾角偏置 ±1°（每 episode） | `EventCfg.reset_sensor_bias` |
| 动作延迟 | 每 env 随机 0~4 控制步（≈0~40 ms，100 Hz） | `ActionsCfg*.wheel_leg.action_delay_max` |
| 力矩误差/滞后 | 缩放 ±10%、一阶低通 20~50 ms | `torque_scale_range / torque_lpf_tau_range` |
| 物理参数 DR | 轮-地摩擦 0.3~1.2、机身质量 ±0.5 kg、质心 ±1 cm、关节摩擦 0~0.05、执行器增益 0.8~1.2 | `EventCfg.randomize_*`（startup） |
| 随机推力 | 每 1.5~3 s，±0.25 m/s / yaw ±0.3；强冲击每 6~10 s，±0.45 m/s | `EventCfg.push_robot / push_robot_strong` |
| 起始随机 | 倒地方向/姿态/速度、髋初始角、高度指令 | `EventCfg.reset_*` |
| 行为约束 | 左右对称（hip_symmetry −2.0 / wheel_symmetry −0.02）、倒地方向课程 | `RewardsCfg` |
| 安全 | 动作限幅、NaN 防护、异常状态终止 | `actions.py / wrappers.py / terminations.py` |

关闭个别项：把对应 `EventTerm` 设为 `None`（如 `EventCfg.push_robot_strong = None`）或把参数调温和。

## 7. 真机部署要点

### 7.1 高度 / 腿长 / 髋角 换算

完整公式、对照表与电机角换算见独立文档 **[interface.md](interface.md)**（§3）。

速记：

- `h = L0 + 0.0376 m`（L0 = 轮轴到髋电机轴的竖直距离；`0.0376 = r − z_hip`）；
- 相对 squat：`Δh = ΔL0`（常数抵消）；
- squat 参考：`h = 0.17561 m`、`L0 = 138.0 mm`；
- 精确计算：`FiveBarSolver.base_height(q)`（见 interface.md §3.4）。

### 7.2 关节角坐标：仿真 vs 电机返回角

仿真/URDF 用 **CAD 零位关节角**（q=0 = 机械收回端）；你最初填写的 `底盘数据.txt` 是**电机返回角**，
两者只差常数零位偏置（范围宽度一致）：

| 关节 | 仿真关节角范围 | 电机返回角范围 | 换算 |
|---|---|---|---|
| 前髋 | 0 ~ +85.31° | −10.15° ~ +75.16° | motor = sim − 10.148° |
| 后髋 | −85.35° ~ 0 | +104.80° ~ +190.15° | motor = sim + 190.148° |
| 前膝 | −114.54° ~ 0 | — | motor = sim + 143.75° |
| 后膝 | 0 ~ +114.56° | — | motor = sim + 36.25° |

- 代码：`chassis_rl_lab/kinematics/conventions.py`（`sim_to_motor_deg / motor_deg_to_sim / print_conversion_table`）；
- 策略观测 `hip_pos_rel = 关节角 − squat 关节角`，**零位偏置会抵消**
  （电机读数与 q 的换算、以及"输入值 = 读数 − squat 读数"的推导见 §7.5 / §7.6）：
  `hip_pos_rel = motor_deg − motor_squat_deg`，其中 `motor_squat = [−8.145°, +188.145°, −8.145°, +188.145°]`（顺序 LF/LB/RF/RB）；
- 力矩动作正方向 = 电机角增大方向，符号不翻转。

### 7.3 ONNX 部署接口

- 输入：25 维观测（ang_vel×0.25 → gravity → commands(3) → hip_pos_rel(4) → dof_vel(6)×0.05 → last_action(6)）；
- 输出：6 维动作 → 髋力矩 `×2.5` 夹 ±20 Nm（连续上限）、轮力矩 `×1` 夹 ±4.92 Nm；
- 完整的 **25 维观测顺序** 与 **6 维动作映射** 见 [interface.md](interface.md) §1/§2；
- 高度指令必须由外部给（`commands[2] = height_cmd × 5`），否则策略只会保持默认高度。
- **观测归一化在 ONNX 图内部**（`(x-mean)/(std+1e-2)`），部署端喂"按 scale 缩放后的原始观测"，
  不要重复归一化；
- 导出时同名的 `.json` 是权威清单（观测 order/scale、动作映射、关节顺序、squat 姿态、控制频率），
  直接照它实现即可；两种导出器（`scripts/export_onnx.py` 需要 Isaac Sim、
  `tools/export_onnx_torch.py` 不需要）产出的图语义一致，后者会额外做
  `onnx.checker` + 与 torch 的数值对比（相对误差 ~1e-7）。

### 7.4 髋关节角定义与正负规定（图例）

![髋角定义](figures/hip_angle_definition.png)

（图由 `tools/plot_hip_definition_figures.py` 生成，`docs/figures/hip_angle_definition.png`）

- **三种"角"要区分**：
  - **关节角 q（本仓库/URDF/仿真用）**：相对**零位（CAD 装配位）**的关节坐标；
  - **连杆绝对角 φ（= 电机读数对应的量）**：`φ = atan2(−z, x)`，**0° = +x（机体水平向前），向下为正**；
  - **电机读数**：前髋读数 = φ（−10.15° ~ +75.16°）；后髋读数 = φ + 360°（+104.80° ~ +190.15°，含回绕）；
- **正方向**：所有关节绕世界 **+y 轴右手定则**旋转为正（左右同号；本仓库侧视图 +y 指向纸内，
  故图中正转表现为顺时针、大腿向下摆）；
- **零点 q=0**：CAD 装配位 = **机械行程收回端**（腿最短，L0≈0.104 m，h≈0.1717 m）；
- **正方向含义 / 对称伸展**：`q_front = +q, q_back = −q`；
  前髋 +q = 大腿向下摆 = **伸腿**；后髋 −q 同样使腿伸长；
- **范围**：前髋 `[0°, +85.31°]`、后髋 `[−85.35°, 0]`；squat 姿态 `q = ±0.034966 rad = ±2.003°`；
  训练高度 0.172~0.270 m 对应 q≈0~0.60 rad（0~34.4°）；
- **换算函数**：`sim_to_link_deg / link_deg_to_sim`（`chassis_rl_lab/kinematics/conventions.py`）；
- **几何关系**：L0 = 轮轴到髋电机轴的平面距离，`h = L0 + r`（r = 0.068 m；误差 <0.1 mm）。

### 7.5 电机髋角（电机读数）与零位偏移

![电机角定义](figures/motor_angle_definition.png)

（图由 `tools/plot_hip_definition_figures.py` 生成，`docs/figures/motor_angle_definition.png`）

- **核心关系**：`电机读数 = 关节角 q + 零位偏移`，所以

  **`q = 电机读数 − 零位偏移`**（前髋 `q = 读数 + 10.148°`；后髋 `q = 读数 − 190.148°`）；
- **零位偏移** = CAD 装配位（q=0）时大腿的绝对角 φ0：前髋 **−10.148°**、
  后髋 **+190.148°**（= −169.851° + 360°）；
- **前后髋关键数值**（与 `底盘数据.txt` 一致，已用运动学模型数值验证）：

| 量 | 前髋 LF / RF | 后髋 LB / RB |
|---|---|---|
| 电机读数范围 | −10.15° ~ +75.16° | +104.80° ~ +190.15° |
| 零位偏移（= φ0） | −10.148° | +190.148° |
| 关节角 q = 读数 − 偏移 | 读数 + 10.148° | 读数 − 190.148° |
| q 行程 | 0° ~ +85.31° | −85.35° ~ 0° |
| squat 关节角 | +2.003° | −2.003° |
| squat 电机读数 | −8.145° | +188.145° |

- 真机换算建议：站成 squat 时记录 4 个电机读数作为 `读数_squat`；
  之后每帧用 `Δ = 读数(now) − 读数(squat)`，**零位偏移在相减中抵消**，Δ 即输入值变化；
- 力矩动作正方向 = 电机角增大方向（关节 q 增大方向），符号不翻转。

### 7.6 网络输入里的 4 个髋角：数值、位置与换算链

![网络输入的髋角](figures/obs_hip_angles.png)

（图由 `tools/plot_hip_definition_figures.py` 生成，`docs/figures/obs_hip_angles.png`）

- **位置**：`obs[9:13]` = `hip_pos_rel`（4 维，rad，**scale=1.0 不缩放**），
  顺序 **LF→obs[9]、LB→obs[10]、RF→obs[11]、RB→obs[12]**；
- **定义**：`hip_pos_rel[i] = q_i − q_i,squat`（关节角相对 squat 的偏差；不是绝对角，也不是 φ）；
- **换算链**：`电机读数 →（减零位偏移）→ 关节角 q →（减 squat 关节角）→ 输入值`；
  等价写法：**`输入值 = 电机读数 − 电机读数(squat)`**（零位偏移是常数，相减抵消）；
- **符号**：伸腿时前髋输入为 **正**、后髋输入为 **负**（收腿相反）；squat 姿态 4 个值都 ≈ 0；
- 右腿与左腿同号（镜像对称不翻符号），对称站姿下 RF=LF、RB=LB，但网络仍用 4 个独立值；
- 伸腿示例（`q_front=+0.45 rad, q_back=−0.45 rad`）：
  输入 = 前髋 `+23.780° = +0.4150 rad`、后髋 `−23.780° = −0.4150 rad`。

### 7.7 髋关节角速度的方向（obs[13:19]）

![髋角速度方向](figures/hip_vel_sign.png)

（图由 `tools/plot_hip_definition_figures.py` 生成，`docs/figures/hip_vel_sign.png`）

- **定义**：`ω = dq/dt`（仿真里 `dof_vel` 直接取 `joint_vel`，与 `joint_pos` 同号），单位 rad/s；
- **正方向**：绕世界 **+y 轴右手定则** = **q 增大方向**（本仓库侧视图 +y 指向纸内 → 正转在图中为顺时针）；
  sim URDF 左腿 `axis=(0,1,0)`、右腿 180° 镜像后等价世界 +y ⇒ **左右腿同号**；
- **物理含义（对腿长/高度）**：前髋 `ω>0` → 大腿向下摆 → **伸腿、h↑**；
  后髋 `ω>0` → 大腿向上摆 → **收腿、h↓**（仿真中心差分：`dh/dq_front ≈ +0.057`、
  `dh/dq_back ≈ −0.057 m/rad`）；
- **真机换算**：`ω = d(电机读数)/dt`（零位偏移是常数，求导后消失）；后髋读数含 +360° 回绕，
  用读数差分前先 unwrap（或直接用 q 差分）；若驱动器方向与仓库约定相反，ω 与 q **同时取负**；
- **自检判据**：让机器人从 squat 缓慢站高（伸腿）——正确符号下**前髋读数增大（ω>0）、后髋读数减小（ω<0）**；
  反之说明电机方向/关节顺序标反了；
- **观测位置**：`obs[13:16]` = LF/LB/RF/RB 髋角速度；`obs[17:18]` = 左/右轮角速度（正 = 前进）；
  两者都乘 `scale=0.05`（原始单位 rad/s）。

## 8. 稳定性：TDR 与 NaN 防护

### 8.1 Windows TDR（显卡超时）

训练偶发崩溃、事件日志出现 `nvlddmkm` + `LiveKernelEvent/LKD_0x141_Tdr` 时是 TDR。
**管理员** PowerShell（重启生效）：

```powershell
$k = 'HKLM:\SYSTEM\CurrentControlSet\Control\GraphicsDrivers'
New-ItemProperty -Path $k -Name TdrDelay    -Value 60 -PropertyType DWord -Force
New-ItemProperty -Path $k -Name TdrDdiDelay -Value 60 -PropertyType DWord -Force
# 可选：关闭硬件加速 GPU 计划
New-ItemProperty -Path $k -Name HwSchMode   -Value 1  -PropertyType DWord -Force
Restart-Computer
```

还原：删除 `TdrDelay/TdrDdiDelay` 并把 `HwSchMode` 设回 2。建议同时用 `--num_envs 256`。

### 8.2 NaN 防护

1. **环境终止**：`TerminationsCfg.state_invalid` —— 根/关节状态 NaN/Inf 或速度超限（线 30 m/s / 角 60 rad/s / 关节 200 rad/s）立即终止该 env；
2. **obs/reward 过滤**：`chassis_rl_lab/utils/wrappers.py::SanitizeWrapper`（train.py/play.py 自动挂载，NaN→0 并限幅）；
3. **动作层**：动作项对策略动作、实测髋角、闭链 knee 目标做 `nan_to_num`。

## 9. 常见坑

1. **没 cd 到项目根** → 找不到 `scripts\train.py`，日志也会写错位置。
2. `--task` 必须是注册 id（见第 1 节），不是 run 名。
3. **`--load_run` 是正则**：每次启动训练都会新建 run 目录，同一正则可能匹配多个 run（取排序最后）。续训请写精确的 run 名，或直接 `--load_checkpoint <完整路径>`。
4. **`--max_iterations` 是追加轮数**（rsl_rl 语义），不是总轮数；续训从 checkpoint 的 iter 接着算。
5. 回放默认**带观测噪声**；平衡辅助只剩阶段1（`Chassis-Stand-Up-v0`）还开着，其余任务默认无辅助（阶段1 模型判断真实水平要额外加 `--no-assist`）。
6. 旧 checkpoint（2 维动作 / 旧 25 维布局）不能用于新任务；现有 5 个任务维度一致，可互相 resume。
7. **数据快照路径**：新训练在 `data/<run>/snapshot_<时间戳>/` 下，不再直接放 `data/<run>/`。
8. 导出的 ONNX **不要在 Isaac Sim 进程内**做 `onnx.checker`（Windows 会崩），用独立进程校验。
9. GPU TDR 崩溃后用该 run 最新 checkpoint `--resume` 继续（进度/课程会自动对齐）。

## 10. MuJoCo sim2sim（脱离 Isaac 验证策略）

训练的物理引擎是 PhysX。真机部署前想在**另一个物理引擎**上确认策略没有"过拟合 PhysX"，
用这条链路（不需要 Isaac Sim，只要有 `mujoco` + `torch`）。

```powershell
# 1) 由 sim URDF 生成 MuJoCo 模型（改动资产后重跑）
D:\miniconda\envs\RM\python.exe tools\build_mjcf.py

# 2) 回放/评估（默认取最新 run 的最新 checkpoint）
D:\miniconda\envs\RM\python.exe scripts\mujoco_sim2sim.py --steps 2000

# 开窗口实时看
D:\miniconda\envs\RM\python.exe scripts\mujoco_sim2sim.py --viewer --realtime

# 多回合 + 压力测试（力矩误差 ±10%、动作延迟 2 步、低摩擦）
D:\miniconda\envs\RM\python.exe scripts\mujoco_sim2sim.py --episodes 8 ^
  --torque-scale 0.9 1.1 --action-delay 2 --friction 0.5
```

**与训练对齐的四件事**（脚本里已固化，改训练配置时要同步）：

| 项 | 取值 |
|---|---|
| 观测 | 25 维：`gyro×0.25 → gravity → commands(3) → hip_pos_rel(4) → dof_vel×0.05 → last_action` |
| 动作 | 6 维全力矩：髋 `×2.5` 夹 ±20 Nm、轮 `×1.0` 夹 ±4.92 Nm；策略输出先 clip 到 ±8 |
| 控制 | 100 Hz（物理 2000 Hz × 20 子步） |
| knee | 不在动作里：每控制步由 `FiveBarSolver` 用实测 hip 解出膝目标，位置伺服 kp=1000 / kv=25 |

**已验证结果**（`model_11695`，8 个随机种子）：8/8 跑满 20 s，稳定段倾角 0.88°、
高度 0.1752 m（squat 参考 0.1756 m），20 s 位移 < 0.14 m；Isaac 侧同 checkpoint 为 1988/2000 步。
压力测试（力矩 ±10% + 延迟 2 步 + 摩擦 0.5）下 4/6 满时长，失败是起立阶段姿态倒下。

**四个必须知道的坑**（都是实测踩出来的）：

0. **接触维度必须用 `condim="6"`，否则机器人会一直滑走**：MuJoCo 默认 `condim=3` 的接触只有
   滑动摩擦，**没有滚动/自旋阻力**，轮子在平地上等于零阻力。起立过程只要给机器人一点残余速度
   （实测 -0.15 m/s），它就会以这个速度匀速滑 20 s（漂移 2.79 m）。冻结策略输出后测速也不衰减
   → 不是策略在推，是没有任何东西能让它停下；而策略是"平衡"策略、轮速只以 ×0.05 进观测，
   稳态轮力矩 ≈0.03 Nm，不会主动刹车。Isaac/PhysX 侧有等效滚动阻力与更多数值阻尼，所以不会漂。
   `build_mjcf.py` 默认 `--condim 6`（自旋/滚动摩擦），漂移降到 0.08 m、倾角从 3.4° 回到 0.9°。
1. **knee 伺服显式积分会发散**：MuJoCo 的 `position` 执行器是显式力，kp=1000 作用在
   ~0.01 kg·m² 的小腿上，物理步长 5 ms 时关节速度会指数爆炸（实测 1400 rad/s）。
   脚本默认 2000 Hz + `implicitfast`；可用 `--physics-hz / --integrator` 调整。
2. **不要用 `mj_objectVelocity(..., flg_local=1)` 取机体系角速度**：实测纯 y 轴转动时它返回
   `(1,0,0)`（而 `xmat` 是单位阵），与全局结果自相矛盾；这会让策略的角速度反馈全错，
   表现为机身等幅振荡。脚本改用 `cvel[0:3]` 左乘 `R^T`，与 `d(pitch)/dt` 的相关性 0.997。
3. **腿部碰撞不要用包围盒**：小腿是斜置薄板，包围盒的角会伸到轮子下方 4 cm，等于给机器人
   装了"训练轮"、把轮子架空。脚本对腿用网格凸包（`--leg-collision mesh`，默认）。

**资产说明**：`base_link.STL` 有 92 万面，超过 MuJoCo 的 STL 解码器上限（20 万面）。
`build_mjcf.py` 会把它转成 `base_link_converted.obj`（35 MB，**仅视觉**，加载约 1.4 s）；
碰撞仍用 box 近似。加 `--no-convert-big-meshes` 可跳过转换（视觉退化为方块，加载更快）。

