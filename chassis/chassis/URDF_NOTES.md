# chassis.urdf —— Isaac Lab 可用版说明

本目录里有两份 URDF：

| 文件 | 说明 |
| --- | --- |
| `urdf/chassis_export_raw.urdf` | SolidWorks 原始导出，**只读备份**，不要直接改 |
| `urdf/chassis.urdf` | 已补全，Isaac Lab / Isaac Sim 用这一份 |
| `urdf/chassis/chassis.usd` | 由 `chassis.urdf` 转出的 USD（10 关节 + 2 个闭环约束） |

生成/校验脚本都在 `RL-LQR/tools/`：

```
python tools/finalize_chassis_urdf.py     # 从原始导出重新生成 chassis.urdf
python tools/apply_sw_mass.py [--write]   # 用 SolidWorks 的质量属性对账
python tools/verify_chassis_urdf.py       # 纯 numpy 结构/限位/闭环/质心校验
python tools/equilibrium_pitch.py chassis/urdf/chassis.urdf   # 不同腿长下的平衡 pitch
python tools/physx_check_chassis.py --headless                # 载入 USD 做物理冒烟测试
python tools/composite_inertia.py         # URDF 整机惯量（和 SW 张量对比用）
```

---

## 1. 改了什么（相对 SolidWorks 原始导出）

### 1.1 关节限位 / effort / velocity

沿用旧版已验证的 `chassis-rl`（同一套五连杆、同样的电机和减速箱）：

| 关节 | lower | upper | effort | velocity |
| --- | ---: | ---: | ---: | ---: |
| `jlf_hip` 左前髋 | -1.488940 | +0.000100 | 40 | 16.755 |
| `jlr_hip` 左后髋 | -0.000100 | +1.489639 | 40 | 16.755 |
| `jlf_knee` 左前膝 | -0.000100 | +1.999047 | 40 | 16.755 |
| `jlr_knee` 左后膝 | -1.999500 | +0.000100 | 40 | 16.755 |
| `jrf_hip` 右前髋 | -0.000100 | +1.488940 | 40 | 16.755 |
| `jrr_hip` 右后髋 | -1.489639 | +0.000100 | 40 | 16.755 |
| `jrf_knee` 右前膝 | -1.999047 | +0.000100 | 40 | 16.755 |
| `jrr_knee` 右后膝 | -0.000100 | +1.999500 | 40 | 16.755 |
| `jl_wheel` / `jr_wheel` | 连续关节 | — | 4.92 | 61.4705 |

`q = 0` 是 CAD 装配位，也就是腿收起的机械端位，位于每个区间内部 1e-4 rad。

### 1.2 髋关节和车轮的 axis 取反

这次导出把髋和轮的关节轴法向选反了：髋是 `(0,1,0)`，旧版是 `(0,-1,0)`。

判断依据（不是猜的）：把两条腿的平面模型拟合到 URDF 的精确正运动学，旧版的符号是
左 `s_hip=+1 / s_knee=+1`、右 `s_hip=-1 / s_knee=-1`；新导出如果保持原样，符号正好全部
反过来。轴取反后 `q_new = -q_export`，零位位姿、连杆坐标系、惯量都不变，但正方向的物理
转向和旧版 / 实车固件一致，所以上面的限位数值可以**原样照搬**。

膝关节在两种约定下本来就一致，没有改。

### 1.3 闭环五连杆

每条腿用一条 Isaac Sim 的 `<loop_joint type="spherical">` 把轮轴中心和后小腿（`lr_knee` /
`rr_knee`）的轴孔连起来：

```xml
<loop_joint name="left_calf_axle" type="spherical">
  <link1 link="l_wheel" xyz="0 0 0" />
  <link2 link="lr_knee" xyz="0.2177312442 0.0289234604 -0.1596658176" />
</loop_joint>
```

锚点由本文件 `q = 0` 的正运动学算出：`q = 0` 时轮心与轴孔残差 4e-11 m。导入器
（本机 `isaacsim.asset.importer.urdf` 2.4.31）会把它转成 articulation 之外的
`PhysicsSphericalJoint`，PhysX 真正约束闭环，不会多出第 11、12 个自由度。

### 1.4 质量对账（导出器漏掉了你覆盖的质量）

SolidWorks 装配体里电池、4 个髋电机、2 个膝减速箱用了**覆盖质量**；URDF 导出器按零件
材料算质量，覆盖值没进导出：

| | SolidWorks | 原始导出 URDF |
| --- | ---: | ---: |
| 整车质量 | **12.858 kg** | 8.704 kg |
| 质心（base_link 系） | **(0, −0.651, 0) mm** | (−9.235, +1.525, −3.732) mm |
| 体积 | 5419.1 cm³ | 5356.6 cm³（网格） |

体积只差 1.2%（网格离散化），说明**几何没缺，缺的是质量**。`export.log`（同一次导出）
里 11 个 link 合计 9.671 kg，和最终 URDF 的 8.704 也对不上（base_link 6.44 vs 5.48、
轮 0.276/0.261 vs 0.186/0.186、`lr_hip` 0 vs 0.250），可见导出器最后写文件时又重算了
一遍质量表，覆盖值全程没被使用。

处理办法：把缺的 **4.154 kg** 按 SW 的整车质量、质心、惯量张量反算成一个等效刚体，并入
`base_link`（`tools/apply_sw_mass.py --write`）。合并后：

* 整车质量 **12.858 kg**、质心 **(0, −0.651, 0) mm** —— 与 SW 完全一致；
* 整机惯量张量与 SW 逐项一致（`ixx/iyy/izz = 0.2945/0.1795/0.3901 kg·m²`）；
* `base_link` 质量 9.6375 kg = 原壳体 5.4835 + 4.154 kg 等效质量，其自身惯量仍满足
  正定与三角不等式（特征值 0.1138/0.1690/0.2290）。

对整机刚体运动来说这个等效和真实分布**完全等价**；唯一差别是 0.9 kg 膝减速箱实际装在
会随腿摆动的小腿上，这里并到了机体（腿摆角只有几度，影响可忽略）。

### 1.5 校验结果

* 限位 / effort / velocity：10 个关节全部与上表一致；
* 所有活动轴在基座系里都是 ±Y，腿保持平面；
* 髋工作空间 12342/14641 组髋角能在膝限位内闭合，腿长 134.2 … 372.2 mm，闭合残差
  2.4e-13 m（左）/ 3.2e-7 m（右）；
* USD 转换成功；PhysX 把关节压在 squat 保持 2 s：关节跟踪 4.8 mrad，闭环间隙
  0.11…0.15 mm，不发散；松开平衡控制后停在 pitch +17.2°（车头朝下）的三角支撑姿态，
  和旧车 `fallen_geometry` 记录一致。

---

## 2. 质心 / 平衡 pitch（-6.5° 那个问题）

### 2.1 结论

**是“接近但不是” -6.5°：squat 时平衡 pitch = −5.90°。**

修正后的整车质心在 base_link 系是 (0, −0.65, 0) mm，也就是：

* 轮轴**前方 10.39 mm**（轮轴在 x = −10.392 mm）；
* 轮轴**上方 100.6 mm**（squat 姿态）。

balance pitch = −atan(10.39 / 100.6) = **−5.90°**。

要正好 -6.5°，质心还得再往前 **1.07 mm**（到轴前 11.46 mm），或者再低 **9.4 mm**。

### 2.2 不同腿长下的平衡 pitch

| 腿长 L | 质心相对轮轴 dx | 高度 dz | 平衡 pitch |
| ---: | ---: | ---: | ---: |
| 135.3 mm（squat，腿全收） | +10.39 mm | 100.6 mm | **−5.90°** |
| 149.7 mm | +10.39 mm | 111.4 mm | −5.32° |
| 169.8 mm | +10.38 mm | 127.2 mm | −4.67° |
| 190.0 mm | +10.38 mm | 143.2 mm | −4.15° |
| 214.6 mm | +10.38 mm | 163.0 mm | −3.64° |
| 249.6 mm（标称） | +10.39 mm | 191.5 mm | −3.11° |

（pitch 是绕 +y 的角度，和固件 `EKF.pitch` 同号；正 = 车头下压。水平偏置几乎不随腿长
变化，高度随腿长变化，所以平衡角会随站姿变——不要写死一个 `x_ref[8]`。）

### 2.3 SolidWorks 坐标系 ↔ base_link

SW 装配体的默认坐标系不是 base_link 系（SW 是 Y 朝上）。用你给的 5 个零件反推出来的
变换（`x_base = X_sw − 10.436`、`y_base = 0.317 − Z_sw`、`z_base = Y_sw − 50.543`，单位 mm）
用四个独立零件验证过，误差 < 0.1 mm：

| 零件 | 换算到 base_link 系 | 对应的 URDF 特征 |
| --- | --- | --- |
| 左前髋电机 | (64.60, 117.23, 34.40) | 髋轴 (64.61, 161.48, 34.46)，电机在髋架内侧 44 mm |
| 左后髋电机 | (−85.45, 117.23, 34.44) | 髋轴 (−85.39, 166.48, 34.46) |
| 左前减速箱 | (−10.47, 206.94, −99.39) | 轮轴 (−10.39, 226.40, −99.66) |
| 电池 | (125.31, 0.34, 34.56) | 居中（y ≈ 0）✓ |

由此得到 SW 整车质心 (10.435, 50.540, 0.968) → base_link 系 **(0, −0.651, 0) mm**。

---

## 3. 在 Isaac Lab 里怎么用

```python
USD_PATH = "D:/IsaacLab-main/RL-LQR/chassis/urdf/chassis/chassis.usd"

CHASSIS_CFG = ArticulationCfg(
    prim_path="{ENV_REGEX_NS}/Robot",
    spawn=sim_utils.UsdFileCfg(
        usd_path=USD_PATH,
        activate_contact_sensors=True,
        rigid_props=sim_utils.RigidBodyPropertiesCfg(
            disable_gravity=False,
            max_depenetration_velocity=1.0,
        ),
        articulation_props=sim_utils.ArticulationRootPropertiesCfg(
            enabled_self_collisions=False,   # 五连杆折叠时连杆会互相穿插，和旧版一样关掉
            solver_position_iteration_count=8,
            solver_velocity_iteration_count=1,
        ),
    ),
    init_state=ArticulationCfg.InitialStateCfg(
        pos=(0.0, 0.0, 0.1689),          # squat 时轮子刚好着地
        rot=(1.0, 0.0, 0.0, 0.0),
        joint_pos={...},                  # 见下面的 squat 角度
        joint_vel={".*": 0.0},
    ),
    actuators={...},                      # 髋/膝 effort 40, 轮 4.92，和旧版一致
)
```

关节和刚体名字（USD 里原样保留）：

```
joints: jlf_hip jlr_hip jrf_hip jrr_hip jlf_knee jlr_knee jrf_knee jrr_knee jl_wheel jr_wheel
bodies: base_link lf_hip lr_hip rf_hip rr_hip lf_knee lr_knee rf_knee rr_knee l_wheel r_wheel
```

几点要注意：

* **只有 10 个 DOF**。两条 `loop_joint` 是 articulation 之外的
  `PhysicsSphericalJoint`，不是关节，不占自由度；它们只负责把五连杆拉住。
* **膝盖是被动跟随**。PhysX 看到的仍然是一棵树，膝盖的目标角度必须每个控制步由髋角
  解闭环算出来再写进去（旧项目 `mdp/actions.py` 就是这么做的），否则闭环约束会硬拽。
* 车轮是 `continuous`，URDF 里只有 effort/velocity，没有角度限位。
* 默认姿态就是 squat（腿收起、轮子着地、`base_link` 高 0.1689 m）。
  squat 关节角（左腿，右腿全部取反）：`front_hip=-0.0117, back_hip=+0.0118,
  front_knee=+0.0099, back_knee=-0.0100`。
* **`base_link` 的 9.64 kg 里含 4.15 kg 等效质量**（见 1.4）。如果以后重新导出 URDF，
  记得再跑一次 `tools/apply_sw_mass.py --write`，否则质量又会掉回 8.70 kg。

---

## 4. 在 Isaac Sim 里看一眼

```bat
cd D:\IsaacLab-main\RL-LQR
C:\Users\32560\.conda\envs\isaaclab\python.exe tools\view_chassis.py
```

默认基座固定在 squat 高度，控制台每 0.25 s 打印一行。正常应该是：

```
[view] t=  1.00s  base_z=0.1689 m  pitch= +0.00 deg  loop gap=0.002/0.003 mm  |q-q*|=0.001 rad
```

`--free` 会放开基座：两轮平衡车静态不稳定，1–2 s 内会往前倒，最后停在 pitch +17°（车头
朝下、前角 + 两轮三角支撑）。**这是正确物理，不是资产坏了**。`--free --drop` 还会在 3 s 后
把关节驱动也松开。

界面里值得核对的四处：

1. Stage 树：`/World/Robot` 下 11 个 link；`/World/Robot/joints` 10 个关节；
   `/World/Robot/loop_joints` 2 个 `PhysicsSphericalJoint`。
2. 选中 `loop_joints/left_calf_axle`：`physics:excludeFromArticulation = True`、
   `physics:jointEnabled = True`，body0/body1 是 `l_wheel` / `lr_knee`。
3. `/World/Robot` 上有 Articulation Root（属性面板）；Physics Inspector 里 DOF = 10。
4. 限位在 USD 里是**度**（导入器从 rad 转换）：例如左前髋 −85.31°…+0.006°、
   左前膝 −0.006°…+114.54°；`base_link` 质量 9.6375 kg。

