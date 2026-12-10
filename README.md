# infantry-rl (`leolee` 分支)

本分支整理了轮腿式平衡步兵机器人 RL 站立/平衡控制项目的个人研发成果（精简代码与模型版，对齐 `main2` 风格，不覆盖 `main` / `main2` 分支）。

## 目录结构

- `chassis_rl_lab/`：Isaac Lab RL 训练代码、MDP 定义（观测/动作/奖励/事件）、平面运动学求解器、Sim2Sim (MuJoCo) 验证与 ONNX/JSON 导出脚本
- `chassis-rl/`：底盘 URDF 与 STL 网格模型
- `rl_firmware/`：STM32H723 实机部署固件（无髋偏移最新版，含 X-CUBE-AI 策略推理与底层控制任务，已剔除 `build/` 编译产物）
- `training_results/`：2026-12-01 至 2026-12-10 各阶段训练与微调产物（检查点 `.pt`、导出策略 `.onnx`/`.json`、训练配置 `.yaml`、关键帧图表 `.png` 与阶段总结 `SUMMARY.md`）
- `docs/`：项目进展报告、奖励函数两分支对比评审、周工作总结与组会汇报
