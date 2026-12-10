#ifndef __INS_TASK_H__
#define __INS_TASK_H__

#include "main.h"
#include "cmsis_os2.h"

/* FreeRTOS 任务入口：INS_TASK（优先级 osPriorityRealtime7，栈 512 words） */
void ins_task(void *argument);

/* EKF 首次完整解算就绪标志（只由 ins_task 单向置 1，置位后永不清零）：
 *   0 = EKF 还没跑完一次"预测 + 加速度校正"，此时 EKF.pitch / pitch_rad / gyro /
 *       accel 仍是 ekf_init() 留下的零初值，拿它做闭环没有任何意义；
 *   1 = EKF 已给出第一帧可信姿态，chassis_task 可以进入控制循环。
 * 置位条件是 ekf_update() 之后 EKF.status == EKF_OK：只有预测（EKF_PREDICT_ONLY）
 * 或被门限拒绝（EKF_REJECTED）的那一帧不算，等下一次成功即可 —— 上电静止时
 * 通常第二帧就满足（第一帧常因 dt 过大返回 EKF_ERROR_DT）。
 * 8 位读写在 Cortex-M 上是原子的，调用方直接轮询即可，volatile 只是防止编译器
 * 把它缓存进寄存器。上电顺序：本标志由 INS_TASK 置位，chassis_task 只在看到 1
 * 之后才进入 100 Hz 控制循环。 */
extern volatile uint8_t ins_ready_flag;

/* 上电静止陀螺零偏标定结果（rad/s，三轴）：
 * ins_task 内部在恒温到位后测一次，运行时逐帧从 BMI088.gyro[] 扣除。
 * 标定失败时保持全 0（等价于不补偿），ins_gyro_bias_calib_ok = 0。 */
extern float ins_gyro_bias_runtime[3];
extern uint8_t ins_gyro_bias_calib_ok;

#endif /* __INS_TASK_H__ */
