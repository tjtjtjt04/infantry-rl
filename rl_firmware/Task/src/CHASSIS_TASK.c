#include "CHASSIS_TASK.h"
#include "fivebar.h"
#include "ekf.h"   
#include "common_function.h"  /* RPM_TO_RAD_PER_SEC */
#include "REMOTE_TASK.h"      /* remote_ch6_switch_on()：遥控 ch6 控制轮电机输出 */
#include "INS_TASK.h"         /* ins_ready_flag：EKF 首次解算完成前禁止闭环 */
#include "alg_filter.h"
#include "chassis.h"
#include "chassis_data.h"
#include <string.h>           /* memcpy：保存网络输出 */

#define CHASSIS_IMU_FILT_K 0.3141f  /* 12.9 部署 17387（fc≈20 Hz 默认 IMU IIR，α=1.0 直通，off=0.0f） */

IIR_Filter_t chassis_gyro_filt[3];   // 底盘陀螺仪滤波器（x/y/z 三轴）
IIR_Filter_t chassis_accel_filt[3];  // 底盘加速度计滤波器（x/y/z 三轴，系数同上）
chassis_t chassis;

/* ==================== 策略网络（X-CUBE-AI 生成：obs[25] -> actions[6]） ====================
 * 观测顺序与 scale 见 docs/rl_io_spec.md：
 *   [0:3]   机体系角速度 ×0.25        [3:6]   机体系重力单位向量（由姿态角解析式算出）
 *   [6:9]   [0, 0, 高度指令×5]        [9:13]  髋角 − squat（LF,LB,RF,RB）
 *   [13:19] 髋4 + 轮2 角速度 ×0.05    [19:25] 上一次网络输出（clip ±8）
 * 归一化 (x−mean)/(std+1e−2) 已包含在生成代码的图里，这里只按 scale 缩放原始量。
 * 推理和电机指令发送放在同一个 100 Hz 节拍里（见 chassis_task 的 DWT 时间门控）：
 * 本拍动作 -> 映射 -> 立刻发出，发送周期严格等于网络计算周期。 */
#define RL_INFER_PERIOD_MS  10U                          /* 100 Hz：与训练的控制频率一致 */
#define RL_INFER_FREQ_HZ    (1000U / RL_INFER_PERIOD_MS)  /* 10 ms -> 100 Hz */
#define RL_GYRO_SCALE       0.25f
#define RL_DOF_SCALE        0.05f
#define RL_HEIGHT_SCALE     5.0f
#define RL_HEIGHT_CMD_M     0.1677f  /* 对齐 15489 无裁判系统新版最低高度 0.167660 m */
#define RL_ACTION_CLIP      8.0f     /* 训练时 clip_actions=8，last_action 存的是裁剪后的值 */
#define RL_PITCH_ZERO_OFFSET_RAD (0.0f) /* 12.10 部署 18386（原地静止高斯核+偏航锁死，静态零点 -6.16°），彻底零软件偏置 */
#define RL_OUT_LPF_ALPHA    1.00f    /* 12.9 已回退至 1.0f（关闭输出低通；12.8 测试 C 证实 α=0.5 滞后会引发 0.58 Hz 大摆） */

/* 髋关节零位已在电机侧对齐，无额外软件偏移量；右腿两台电机（槽位 2/3）因镜像安装仍取负。 */

/* ---------- 输出映射（docs/rl_io_spec.md §2）：τ = gain · clip(a, ±8)，再夹力矩上限 ---------- */
#define RL_HIP_GAIN          2.5f      /* 髋：τ = 2.5·a（N·m/动作单位）—— 漏乘它控制权限只剩 40% */
#define RL_HIP_TORQUE_MAX    12.0f     /* 2026-12-10 放宽至 12 Nm：给 18386 前髋（稳态 ~9.2 Nm）留 2.8 Nm 瞬态起立裕度，消除削顶 */
#define RL_WHEEL_GAIN        1.0f      /* 轮：τ = 1.0·a（N·m） */

/* 轮：转子角速度 -> 轮轴角速度的减速比。
 * 本车减速箱改过，17/268 是实测/标定过的正确减速比，
 * 不要按 3508 出厂减速比（19.2:1）把它"修正"成 /19.2。 */
#define RL_WHEEL_GEAR_RATIO  (17.0f / 268.0f)

/* 3508 轮电机标定：Kt = 0.246 N·m/A，电流指令 16384 对应 20 A
 *   τ [N·m] -> I [A] = τ / Kt -> cmd = I × 16384/20 ≈ τ × 3330 */
#define RL_WHEEL_KT_NM_PER_A 0.246f                                        /* 力矩常数 N·m/A */
#define RL_WHEEL_CURR_MAX_A  20.0f                                         /* 电流满量程 A */
#define RL_WHEEL_CMD_MAX     16384.0f                                      /* 电流指令满量程 */
#define RL_WHEEL_CMD_PER_A   (RL_WHEEL_CMD_MAX / RL_WHEEL_CURR_MAX_A)      /* ≈819.2 每 A */
#define RL_WHEEL_TORQUE_MAX  (RL_WHEEL_KT_NM_PER_A * RL_WHEEL_CURR_MAX_A)  /* = 4.92 N·m */

static ai_handle rl_net = AI_HANDLE_NULL;         /* 网络句柄（创建失败保持 NULL） */
static float rl_action[AI_CHASSIS_OUT_1_SIZE];    /* 上一次网络输出，原样保存 */

/* 网络输入矩阵：25 维观测（顺序 obs[0..24]，见 docs/rl_io_spec.md）。
 * 全局数组，直接把网络的输入缓冲区指到这里（不拷贝、不镜像），
 * 调试器里展开 obs 即可看到全部输入。 */
float obs[AI_CHASSIS_IN_1_SIZE];

/* 网络输出的映射结果：既供调试器观察，也是下面电机指令的实际来源 */
float rl_hip_torque[4];      /* 髋关节力矩（N·m，顺序 LF/LB/RF/RB；已含 2.5 增益与右腿取负） */
int16_t rl_wheel_cmd[2];     /* 轮电机电流指令（0 = 左轮，1 = 右轮） */

/* 网络激活缓冲（1 KB，静态分配）。本工程没有 CubeMX 生成的 app_x-cube-ai.c，
 * 生成的 data 表里这一块地址是 NULL，且工程没有堆（未链接 malloc），
 * 所以必须由调用方提供，否则 ai_chassis_init 配置激活失败。 */
AI_ALIGNED(32) static ai_u8 rl_activations[AI_CHASSIS_DATA_ACTIVATIONS_SIZE];

#define CHASSIS_WHEEL_OUTPUT_ENABLE (1U)


/* DWT 实测的相邻两次循环间隔（s），调试器可观察、后续控制可用 */
float chassis_dt_s = 0.0f;

/* DWT 实测的相邻两次网络推理之间的间隔（s），正常应 ≈ 0.010 s（100 Hz）。
 * 明显偏大说明本任务被抢占或单拍计算超时，实际控制频率已低于训练频率。 */
float rl_dt_s = 0.0f;

static void chassis_can_init(void)
{
    FDCAN_FilterTypeDef filter;
    uint32_t i;

    /* 1) FDCAN1：全接收（mask=0 表示所有标准帧都收），命中帧进 FIFO0。
     *    本工程 CubeMX 里 FDCAN1/2/3 的 Rx FIFO1 深度都是 0，所以统一选 APP_CAN_FIFO0；
     *    要用 FIFO1 必须先在 .ioc 里把对应实例的 "Rx FIFO1 Elmt Nbr" 改成 >= 1。 */
    can_filter_std(&filter, 0x000U, 0x000U, 0U, APP_CAN_FIFO0);
    app_can1_filter_init(&filter);   /* 内部：配置滤波器 + HAL_FDCAN_Start + 开 FIFO0/FIFO1 中断 */

    /* 2) FDCAN2：全接收（左腿 DM 电机 dm1/dm2 反馈帧；fdcan.c 中 hfdcan2 配了 RxFifo1ElmtsNbr=16） */
    can_filter_std(&filter, 0x000U, 0x000U, 14U, APP_CAN_FIFO1);
    app_can2_filter_init(&filter);   /* 左腿 FDCAN2 滤波 + 启动 + 开中断 */

    /* 3) FDCAN3：全接收（右腿 DM 电机 dm3/dm4 反馈帧） */
    can_filter_std(&filter, 0x000U, 0x000U, 0U, APP_CAN_FIFO0);
    app_can3_filter_init(&filter);   /* 右腿 FDCAN3 滤波 + 启动 + 开中断 */

    /* 3) FDCAN3 上按 app_can.c 的默认配置表注册全部 DM 关节电机
     *    （CAN ID / MST_ID / 映射量程见 app_dm_motor_cfg[]） */
    app_dm_motor_init_all();

    /* 4) 底盘驱动轮电流帧（0x200）挂 FDCAN1（DJI 反馈也在这条总线上） */
    can_dev_chassis.hcan = &hfdcan1;
    can_dev_chassis.std_id = CAN_CHASSIS_ALL_ID;

    /* 5) 等待总线稳定，避免 DM 电机上电后立即发的帧被丢弃 */
    HAL_Delay(500U);
    for (i = 0U; i < APP_DM_MOTOR_CNT; i++)
    {
        app_dm_enable(&app_dm_motor[i], APP_DM_MODE_MIT);
    }
}

/**
 * @brief CHASSIS_TASK 任务函数
 * @param argument 未使用
 */
void chassis_task(void *argument)
{
    uint32_t i;
    uint32_t last_cycle;
    // const motor_measure_t *wheel_left;   /* 0x201 左轮反馈 */
    // const motor_measure_t *wheel_right;  /* 0x202 右轮反馈 */

    (void)argument;

    osDelay(500U);
    chassis_can_init();

    fivebar_init(&fivebar_dynamic_right);
    fivebar_init(&fivebar_dynamic_left);

    IIR_Init(&chassis_gyro_filt[0], CHASSIS_IMU_FILT_K);   /* 角速度 x */
    IIR_Init(&chassis_gyro_filt[1], CHASSIS_IMU_FILT_K);   /* 角速度 y */
    IIR_Init(&chassis_gyro_filt[2], CHASSIS_IMU_FILT_K);   /* 角速度 z */
    IIR_Init(&chassis_accel_filt[0], CHASSIS_IMU_FILT_K);  /* 加速度 x（同一系数） */
    IIR_Init(&chassis_accel_filt[1], CHASSIS_IMU_FILT_K);  /* 加速度 y */
    IIR_Init(&chassis_accel_filt[2], CHASSIS_IMU_FILT_K);  /* 加速度 z */

    /* 策略网络：创建 + 初始化。激活缓冲用上面的静态数组（权重仍用生成代码的
     * flash 表，传 NULL 即保持默认）。失败就把句柄置空，循环里的推理直接跳过，
     * 底盘其它功能不受影响。 */
    {
        ai_handle rl_activations_ptr[AI_CHASSIS_DATA_ACTIVATIONS_COUNT] = {
            AI_HANDLE_PTR(rl_activations)};

        if (ai_chassis_create_and_init(&rl_net, rl_activations_ptr, NULL).type != AI_ERROR_NONE)
        {
            rl_net = AI_HANDLE_NULL;
        }
        else
        {
            /* 输入缓冲的数据指针在每次 ai_chassis_inputs_get() 时都会按网络内部
             * 张量重建，所以这里只做首次设置，真正的重设放在推理前（每拍一次）。 */
            ai_chassis_inputs_get(rl_net, NULL)->data = AI_HANDLE_PTR(obs);
        }
    }

    // wheel_left  = get_chassis_motor_measure_point(APP_CAN1, 0U);   /* 0x201 */
    // wheel_right = get_chassis_motor_measure_point(APP_CAN1, 1U);   /* 0x202 */

    /* INS 还没完成 EKF 首次完整解算（ins_ready_flag == 0）时，不进入控制循环：
     * 此时 EKF.pitch / pitch_rad / gyro 还是 ekf_init() 后的零值，做闭环没有意义
     * （INS_TASK 正在恒温预热，最长可能要几秒）。这里只 osDelay 让出 CPU，不计算、
     * 也不发送任何控制量；标志一旦置 1 就进入 while(1)，之后不会再退出。 */
    while (ins_ready_flag == 0U)
    {
        osDelay(1U);
    }

    /*
     * DWT 精确计时：
     *   - DWT_Init() 已由 INS_TASK 完成（INS 优先级更高，先运行）；
     *   - 这里直接读 DWT->CYCCNT，不走 bsp_dwt 的 DWT_GetTimeline_us() /
     *     DWT_GetDeltaT()：那两个接口共用一个 static 回绕计数，和 INS/EKF
     *     任务交叉调用会有竞争；直接读计数器只用本任务自己的 last_cycle。
     *   - 无符号相减可自然处理 32 位 CYCCNT 回绕。
     */
    last_cycle = DWT->CYCCNT;

    /* 100 Hz 门控用 DWT 实测时间，不用"数循环次数"：osDelay(1) 只保证 >=1 tick，
     * 一旦某拍计算超时或被高优先级任务抢占，累加循环次数得到的周期就会偏长
     * （例如循环变成 1.3 ms 时，10 次数成 13 ms，实际只有 77 Hz）。
     * 这里按周期数判断，锚点每次 += 一个周期，保持严格平均 100 Hz；
     * 若落后超过一整拍（长时间阻塞、断点、冷启动），直接把锚点对齐到当前时刻，
     * 不连发补帧，避免把 CAN 和电机指令打成突发。 */
    const uint32_t rl_period_cycles = (uint32_t)(SystemCoreClock / RL_INFER_FREQ_HZ);
    uint32_t rl_last_cycle = last_cycle;   /* 理想节拍锚点（DWT 周期数） */
    uint32_t rl_prev_fire  = last_cycle;   /* 上一次真正推理的时刻，用于实测周期 */

    while (1)
    {
        uint32_t now_cycle = DWT->CYCCNT;

        /* 两次循环之间的真实时间（s）：CPU 主频计数差 / CPU 主频 */
        chassis_dt_s = (float)(now_cycle - last_cycle) / (float)SystemCoreClock;
        last_cycle = now_cycle;


        /* 用各自电机的 DM 反馈，分别更新左右腿的五连杆正运动学
         * （两份结果互不覆盖：右腿见 fivebar_dynamic_right，左腿见 fivebar_dynamic_left）
         * 函数内部同时算出摆杆角 theta（rad）与摆杆角速度 dtheta（rad/s）
         * 俯仰角这里传 EKF.pitch_rad（rad，由 EKF 同拍换算好），
         * 不再传 deg 的 EKF.pitch，fivebar 内部也就不需要再做角度换算 */

        IIR_Calculate(&chassis_gyro_filt[0], &EKF.gyro[0], &chassis.chassis_imu_gyro[0]);
        IIR_Calculate(&chassis_gyro_filt[1], &EKF.gyro[1], &chassis.chassis_imu_gyro[1]);
        IIR_Calculate(&chassis_gyro_filt[2], &EKF.gyro[2], &chassis.chassis_imu_gyro[2]);

        IIR_Calculate(&chassis_accel_filt[0], &EKF.accel[0], &chassis.chassis_imu_accel[0]);
        IIR_Calculate(&chassis_accel_filt[1], &EKF.accel[1], &chassis.chassis_imu_accel[1]);
        IIR_Calculate(&chassis_accel_filt[2], &EKF.accel[2], &chassis.chassis_imu_accel[2]);

        fivebar_forward_kinematics(&fivebar_dynamic_right, EKF.pitch_rad, EKF.gyro[1], chassis_dt_s, right);
        fivebar_forward_kinematics(&fivebar_dynamic_left, EKF.pitch_rad, EKF.gyro[1], chassis_dt_s, left);

        /* 轮关节角速度（rad/s）：文档要的是"减速箱输出侧相对定子"的转速，
         * 即转子角速度 × 减速比。不能再叠加机体俯仰率或小腿角速度：
         * 那是世界系下的绝对轮速，训练里没这一项；而且 fivebar 的 dtheta
         * 本身已经是 −omega0 + pitch 速率，再 + gyro[1] 等于把俯仰率算两次。 */
        chassis.wheel_omega_left  = (-1.0f) * RPM_TO_RAD_PER_SEC(app_can_motor[0][0].speed_rpm) * RL_WHEEL_GEAR_RATIO;
        chassis.wheel_omega_right = ( 1.0f) * RPM_TO_RAD_PER_SEC(app_can_motor[0][1].speed_rpm) * RL_WHEEL_GEAR_RATIO;

        /* ---------- 策略网络推理 + 电机指令发送（100 Hz）：obs[25] -> actions[6] ----------
         * 本拍内按顺序完成：填观测 -> 跑网络 -> 动作映射 -> 发出电机指令。
         * 网络周期之外的 1 ms 循环只做状态量准备（滤波、五连杆、轮速），不发送。 */
        if ((uint32_t)(now_cycle - rl_last_cycle) >= rl_period_cycles)
        {
            rl_last_cycle += rl_period_cycles;
            if ((uint32_t)(now_cycle - rl_last_cycle) >= rl_period_cycles)
            {
                rl_last_cycle = now_cycle;   /* 落后超过一整拍：丢弃欠账，不补发 */
            }
            rl_dt_s = (float)(uint32_t)(now_cycle - rl_prev_fire) / (float)SystemCoreClock;
            rl_prev_fire = now_cycle;

            if (rl_net != AI_HANDLE_NULL)
            {
                ai_buffer *net_in = ai_chassis_inputs_get(rl_net, NULL);
                ai_buffer *net_out = ai_chassis_outputs_get(rl_net, NULL);
                /* 机体系重力单位向量 ≈ −加速度/|加速度|（用 IIR 滤波后的加速度，
                 * +0.001 兜住 0 模长，避免除零 NaN） */
                // const float inv_norm =
                //     1.0f / (sqrtf(chassis.chassis_imu_accel[0] * chassis.chassis_imu_accel[0] +
                //                   chassis.chassis_imu_accel[1] * chassis.chassis_imu_accel[1] +
                //                   chassis.chassis_imu_accel[2] * chassis.chassis_imu_accel[2]) +
                //             0.001f);

                /* [0:3] 机体系角速度（rad/s）×0.25 */
                obs[0] = chassis.chassis_imu_gyro[0] * RL_GYRO_SCALE;
                obs[1] = chassis.chassis_imu_gyro[1] * RL_GYRO_SCALE;
                obs[2] = chassis.chassis_imu_gyro[2] * RL_GYRO_SCALE;

                /* [3:6] 机体系重力单位向量（扣除实测静平衡俯仰偏置，保持单位向量归一化） */
                const float rl_pitch_rad = EKF.pitch_rad - RL_PITCH_ZERO_OFFSET_RAD;
                obs[3] =  sinf(rl_pitch_rad);
                obs[4] = -sinf(EKF.roll_rad) * cosf(rl_pitch_rad);
                obs[5] = -cosf(EKF.roll_rad) * cosf(rl_pitch_rad);

                /* [6:9] 命令：本任务不做速度跟踪，只给高度指令 */
                obs[6] = 0.0f;
                obs[7] = 0.0f;
                obs[8] = RL_HEIGHT_CMD_M * RL_HEIGHT_SCALE;

                /* [9:13] 髋角（LF, LB, RF, RB）：实测 4 台 DM 电机与训练同号（前伸为正、后伸为负），无需取负。 */
                obs[9]  = app_dm_motor[0].measure.pos;
                obs[10] = app_dm_motor[1].measure.pos;
                obs[11] = app_dm_motor[2].measure.pos;
                obs[12] = app_dm_motor[3].measure.pos;

                /* [13:19] 角速度（rad/s）×0.05：髋 x4 + 轮 x2（实测 4 髋同号；左轮安装相反，取负后正 = 前进） */
                obs[13] = app_dm_motor[0].measure.vel * RL_DOF_SCALE;
                obs[14] = app_dm_motor[1].measure.vel * RL_DOF_SCALE;
                obs[15] = app_dm_motor[2].measure.vel * RL_DOF_SCALE;
                obs[16] = app_dm_motor[3].measure.vel * RL_DOF_SCALE;
                
                obs[17] = chassis.wheel_omega_left * RL_DOF_SCALE;
                obs[18] = chassis.wheel_omega_right * RL_DOF_SCALE;

                /* [19:25] 上一次动作（训练里存的是裁剪后的值；原始输出保存在 rl_action） */
                obs[19] = CLAMP(rl_action[0], -RL_ACTION_CLIP, RL_ACTION_CLIP);
                obs[20] = CLAMP(rl_action[1], -RL_ACTION_CLIP, RL_ACTION_CLIP);
                obs[21] = CLAMP(rl_action[2], -RL_ACTION_CLIP, RL_ACTION_CLIP);
                obs[22] = CLAMP(rl_action[3], -RL_ACTION_CLIP, RL_ACTION_CLIP);
                obs[23] = CLAMP(rl_action[4], -RL_ACTION_CLIP, RL_ACTION_CLIP);
                obs[24] = CLAMP(rl_action[5], -RL_ACTION_CLIP, RL_ACTION_CLIP);

                /* 必须每拍重设：ai_chassis_inputs_get() 会按网络内部张量重建描述符，
                 * 把 data 覆盖回激活缓冲。重设后网络读的就是全局数组 obs。 */
                net_in->data = AI_HANDLE_PTR(obs);

                /* 推理失败时清掉上一次动作：髋力矩已经真的下发，继续沿用上一拍的
                 * 力矩等于带着过期指令跑。清零后本拍就是零力矩。 */
                if (ai_chassis_run(rl_net, net_in, net_out) > 0)
                {
                    memcpy(rl_action, net_out->data, sizeof(rl_action)); /* 输出原样保存 */
                }
                else
                {
                    memset(rl_action, 0, sizeof(rl_action));
                }
            }

            /* ---------- 输出映射（docs/rl_io_spec.md §2.1 的三步链）----------
             * 髋：① clip(a,±8) ② ×2.5 ③ 夹 ±20 N·m
             * 轮：① clip(a,±8) ② ×1.0  ③ 夹 ±4.92 N·m -> 电流 cmd = τ/Kt × 16384/20
             *     （轮的不等效：8 > 4.92，这一步 clamp 必须保留）
             * 右腿两台电机在观测里就是取负的（obs[11]/obs[12] = −(pos − ref)，
             * 即 θ_joint = −θ_motor + const），所以力矩也要取负，否则右腿反着蹬。
             * 结果写进 rl_hip_torque / rl_wheel_cmd（调试观察点），并直接用于下面的发送。
             * 网络没跑起来时 rl_action 保持 0，本拍照样发零指令，不会残留上一拍输出。 */
            static float rl_hip_tau_filt[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            static float rl_wheel_tau_filt[2] = {0.0f, 0.0f};

            float raw_hip_tau[4];
            raw_hip_tau[0] = CLAMP(RL_HIP_GAIN * CLAMP(rl_action[0], -RL_ACTION_CLIP, RL_ACTION_CLIP), -RL_HIP_TORQUE_MAX, RL_HIP_TORQUE_MAX);
            raw_hip_tau[1] = CLAMP(RL_HIP_GAIN * CLAMP(rl_action[1], -RL_ACTION_CLIP, RL_ACTION_CLIP), -RL_HIP_TORQUE_MAX, RL_HIP_TORQUE_MAX);
            raw_hip_tau[2] = CLAMP(RL_HIP_GAIN * CLAMP(rl_action[2], -RL_ACTION_CLIP, RL_ACTION_CLIP), -RL_HIP_TORQUE_MAX, RL_HIP_TORQUE_MAX);
            raw_hip_tau[3] = CLAMP(RL_HIP_GAIN * CLAMP(rl_action[3], -RL_ACTION_CLIP, RL_ACTION_CLIP), -RL_HIP_TORQUE_MAX, RL_HIP_TORQUE_MAX);

            float raw_wheel_tau[2];
            raw_wheel_tau[0] = CLAMP(RL_WHEEL_GAIN * rl_action[4], -RL_WHEEL_TORQUE_MAX, RL_WHEEL_TORQUE_MAX);
            raw_wheel_tau[1] = CLAMP(RL_WHEEL_GAIN * rl_action[5], -RL_WHEEL_TORQUE_MAX, RL_WHEEL_TORQUE_MAX);

            if (remote_ch6_switch_on() != 0U)
            {
                for (i = 0U; i < 4U; i++)
                {
                    rl_hip_tau_filt[i] = RL_OUT_LPF_ALPHA * raw_hip_tau[i] + (1.0f - RL_OUT_LPF_ALPHA) * rl_hip_tau_filt[i];
                    rl_hip_torque[i] = rl_hip_tau_filt[i];
                }
                for (i = 0U; i < 2U; i++)
                {
                    rl_wheel_tau_filt[i] = RL_OUT_LPF_ALPHA * raw_wheel_tau[i] + (1.0f - RL_OUT_LPF_ALPHA) * rl_wheel_tau_filt[i];
                }
            }
            else
            {
                for (i = 0U; i < 4U; i++)
                {
                    rl_hip_tau_filt[i] = 0.0f;
                    rl_hip_torque[i] = raw_hip_tau[i];
                }
                for (i = 0U; i < 2U; i++)
                {
                    rl_wheel_tau_filt[i] = 0.0f;
                }
            }

            rl_wheel_cmd[0] = (int16_t)(-1.0f * (rl_wheel_tau_filt[0] / RL_WHEEL_KT_NM_PER_A * RL_WHEEL_CMD_PER_A));
            rl_wheel_cmd[1] = (int16_t)( 1.0f * (rl_wheel_tau_filt[1] / RL_WHEEL_KT_NM_PER_A * RL_WHEEL_CMD_PER_A));

            /* ---------- 电机指令发送：与网络同拍，10 ms 一帧 ---------- */
            if (remote_ch6_switch_on() != 0U)
            {
                app_can_cmd_chassis(&can_dev_chassis,
                                    rl_wheel_cmd[0],    /* m1 = 0x201 左轮 */
                                    rl_wheel_cmd[1],    /* m2 = 0x202 右轮 */
                                    0,
                                    0);

                /* 髋力矩必须走 DM MIT 的第 6 个参数 t_ff 才生效（docs §3 第 3 条）。
                 * kp/kd 保持 0：训练里没有平衡辅助 PD，实机也不能叠。 */
                for (i = 0U; i < APP_DM_MOTOR_CNT; i++)
                {
                    app_dm_cmd_mit(&app_dm_motor[i], 0.0f, 0.0f, 0.0f, 0.0f, rl_hip_torque[i]);
                }
            }
            else
            {
                /* 关：轮零电流 + 髋零力矩，全部放开，不保持上一拍指令。
                 * ch6 是唯一的输出使能，关掉时不允许有残留力矩。 */
                app_can_cmd_chassis(&can_dev_chassis, 0, 0, 0, 0);
                for (i = 0U; i < APP_DM_MOTOR_CNT; i++)
                {
                    app_dm_cmd_mit(&app_dm_motor[i], 0.0f, 0.0f, 0.0f, 0.0f, 0.0f);
                }
            }

        }
        osDelay(1U);
    }
}
