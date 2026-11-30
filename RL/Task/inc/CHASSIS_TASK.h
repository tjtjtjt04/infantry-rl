#ifndef __CHASSIS_TASK_H__
#define __CHASSIS_TASK_H__

#include "main.h"
#include "cmsis_os2.h"



/* FreeRTOS 任务入口：CHASSIS_TASK（优先级 osPriorityHigh7，栈 512 words）
 * 1 ms 周期循环（osDelay 限节拍），实际周期由 DWT 实测（见 chassis_dt_s）。
 * 网络推理与电机指令发送属于同一个 100 Hz 节拍：按 DWT 实测时间门控
 * （不是每个 1 ms 循环都发送，也不是数循环次数），实测周期见 rl_dt_s。 */
void chassis_task(void *argument);

typedef struct
{
    float wheel_omega_left;
    float wheel_omega_right; 
    float chassis_imu_gyro[3];  /* x, y, z */
    float chassis_imu_accel[3]; /* x, y, z（m/s²，与陀螺仪同一滤波系数） */
} chassis_t;

extern chassis_t chassis;

/* DWT 实测的相邻两次循环间隔（s）。
 * 这是 1 ms 主循环的真实周期，供控制/里程计做积分、微分时使用，调试器也可直接观察；
 * 它不等于上面 100 Hz 的电机指令发送周期（后者是它的 RL_INFER_PERIOD_MS 倍）。 */
extern float chassis_dt_s;

/* DWT 实测的相邻两次网络推理间隔（s），正常应 ≈ 0.010 s（100 Hz）。
 * 明显偏大说明本任务被抢占或单拍计算超时，实际控制频率已低于训练频率，
 * 上电后应先在调试器里确认它稳定在 10 ms 附近。 */
extern float rl_dt_s;

#endif /* __CHASSIS_TASK_H__ */
