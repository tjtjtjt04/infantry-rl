#ifndef APP_CAN_H
#define APP_CAN_H

#include "fdcan.h"
#include "main.h"

/* ==================== 文件说明（dm 版：STM32H7 FDCAN） ====================
 * 本文件与 dji/app_can.h 是同一套设备接口的两个平台版本：
 *   dji 版：STM32F4 经典 bxCAN（can.h / HAL_CAN_xxx）
 *   dm  版：STM32H7 FDCAN（fdcan.h / HAL_FDCAN_xxx）
 *
 * 对外接口约定：函数名、参数个数/顺序、返回值与 dji 版保持一致；类型名按平台
 * 用对应 HAL 类型——dm 版用 FDCAN_HandleTypeDef / FDCAN_FilterTypeDef。所以从
 * dji 版换到 dm 版时：函数调用代码不用改，滤波器/句柄等变量声明改成 FDCAN 类型即可
 * （例如 CAN_FilterTypeDef filter; -> FDCAN_FilterTypeDef filter;）。
 *
 * 另外 dm 版额外支持达妙（DM）电机的 MIT 模式控制帧与反馈帧解析（第 2 节），
 * DJI 相关接口不受影响（dm 头是 dji 头的超集）。
 *
 * 使用 FDCAN 前要知道的几点（详见 app_can.c 文件头）：
 *   1. 滤波器按实例独立：FDCAN1、FDCAN2、FDCAN3 各自有一份标准 ID 滤波器列表，
 *      数量由 CubeMX 里 "Std Filters Nbr" 决定。bank 参数因此是
 *      "该实例内的滤波器序号"；为兼容 dji 工程的调用代码，CAN2 按 dji 版
 *      惯例写 14~27 时会被自动折算成 FDCAN2 的 0~13（FDCAN3 直接用 0 起的
 *      实例内序号，不做折算）。
 *   2. DJI 电机/云台/拨盘的反馈帧和控制帧都是经典 CAN（Classic CAN）
 *      8 字节标准帧；本模块发送时显式指定 FDCAN_CLASSIC_CAN + FDCAN_BRS_OFF，
 *      与总线是否配置成 CAN FD 无关。
 *   3. 本模块初始化时会配置全局滤波器，丢弃不匹配的标准帧/扩展帧，
 *      与 dji 版"只有滤波器命中的帧才进接收回调"的行为一致。
 *   4. 工程集成注意（重复的 HAL_FDCAN_RxFifo0Callback / RxFifo1Callback 符号、
 *      初始化顺序）见 app_can.c 文件头"移植注意"。
 *   5. 【本项目扩展】在库版（改写库/Basic Code/CAN/dm）基础上补回了 FDCAN3：
 *      DM 关节电机挂在 FDCAN3 上，用 app_can3_filter_init() 配置并启动，
 *      接收由 app_can.c 的同一个 RxFifo 回调统一分发。从库同步 app_can.c 时
 *      注意保留这三处 FDCAN3 改动（详见 app_can.c 文件头"本项目扩展"）。
 *      另：本工程 CubeMX 里 FDCAN1/FDCAN2/FDCAN3 的 "Rx FIFO1 Elmt Nbr" 都是 0，
 *      所以工程内滤波器一律选 APP_CAN_FIFO0；要试 FIFO1 需先在 .ioc 里把对应实例的
 *      "Rx FIFO1 Elmt Nbr" 改成 >= 1 并重新生成代码。
 * ====================================================================== */

/* ==================== 运行时设备配置表 ====================
 * 每个设备一条配置记录（挂载的 FDCAN 总线句柄 + 发送 ID），
 * 运行时可改 .hcan 换总线 -> 换板子/改接线无需改代码。
 *
 * 用法（按功能顺序）：
 *   // 1) 初始化滤波器（必须先调用；配置结构体在外面创建，can_filter_std() 填充，
 *   //    第 5 个参数显式选择接收 FIFO：APP_CAN_FIFO0 / APP_CAN_FIFO1，
 *   //    完整流程见 app_can.c 文件头的"FDCAN 滤波配置使用说明"）
 *   FDCAN_FilterTypeDef filter_can1, filter_can2;
 *   can_filter_std(&filter_can1, 0x000, 0x000, 0,  APP_CAN_FIFO0);  // FDCAN1 全接收, 序号 0, 进 FIFO0
 *   can_filter_std(&filter_can2, 0x200, 0x7F8, 14, APP_CAN_FIFO1);  // FDCAN2 收 0x200~0x207, 序号 14 折算为 0, 进 FIFO1
 *   app_can1_filter_init(&filter_can1);              // 内部同时打开 FIFO0 / FIFO1 新帧中断
 *   app_can2_filter_init(&filter_can2);
 *
 *   // 【本项目扩展】FDCAN3（DM 关节电机）：同样先 can_filter_std() 填充，再 init
 *   FDCAN_FilterTypeDef filter_can3;
 *   can_filter_std(&filter_can3, 0x000, 0x000, 0, APP_CAN_FIFO0);  // FDCAN3 全接收，实例内序号 0
 *   app_can3_filter_init(&filter_can3);
 *
 *   // 2) 读取电机反馈（bus 由用户指定；该设备不在该总线时返回 NULL）
 *   const motor_measure_t *m = get_chassis_motor_measure_point(APP_CAN2, 0);
 *
 *   // 3) 按设备配置发送（总线可运行时切换）
 *   app_can_cmd_chassis(&can_dev_chassis, m1, m2, m3, m4);
 *   app_can_cmd_yaw(&can_dev_yaw, val);
 *   app_can_cmd_pitch(&can_dev_pitch, val);
 *   app_can_cmd_shoot(&can_dev_shoot, m1, m2, shoot);
 *
 *   // 4) DM（达妙）电机：初始化槽位 -> 使能 -> 发控制帧 -> 读反馈（详见第 2 节）
 *   app_dm_motor_init(&app_dm_motor[0], &hfdcan1, 1, 0);      // CAN ID=1, Master ID=0
 *   app_dm_enable(&app_dm_motor[0], APP_DM_MODE_MIT);         // 使能并进入 MIT 模式
 *   app_dm_cmd_mit(&app_dm_motor[0], 0.0f, 0.0f, 30.0f, 1.0f, 0.0f);
 *   // 位置速度模式：app_dm_enable(&app_dm_motor[0], APP_DM_MODE_POS_VEL);
 *   //               app_dm_cmd_pos_vel(&app_dm_motor[0], 1.0f, 0.0f);
 *   const dm_motor_measure_t *dm = app_dm_get_measure(&app_dm_motor[0]);
 * ============================================================== */

/* ==================== 1. 类型定义 ==================== */

/* 电机反馈数据结构（存放解包后的 ecd / speed_rpm / given_current 等字段） */
typedef struct
{
    uint16_t ecd;
    int16_t speed_rpm;
    int16_t given_current;
    uint8_t temperate;
    int16_t last_ecd;
    uint8_t error;
} motor_measure_t __attribute__((aligned(4)));
extern motor_measure_t app_can_motor[3][8];

/* CAN 发送/接收标准帧 ID */
typedef enum
{
    CAN_CHASSIS_ALL_ID = 0x200,
    CAN_3508_M1_ID = 0x201,
    CAN_3508_M2_ID = 0x202,
    CAN_3508_M3_ID = 0x203,
    CAN_3508_M4_ID = 0x204,

    CAN_YAW_MOTOR_ID = 0x205,
    CAN_PIT_MOTOR_ID = 0x206,
    CAN_TRIGGER_MOTOR_ID = 0x203,
    CAN_GIMBAL_ALL_ID = 0x1FE,

} can_msg_id_e;

/* 设备槽位下标 = 标准帧 ID - 0x201（0x201~0x208 -> 0~7），两条 CAN 线相同，无需查表 */
enum
{
    APP_IDX_M1   = CAN_3508_M1_ID       - CAN_3508_M1_ID, /* 0x201 -> 0 */
    APP_IDX_M2   = CAN_3508_M2_ID       - CAN_3508_M1_ID, /* 0x202 -> 1 */
    APP_IDX_M3   = CAN_3508_M3_ID       - CAN_3508_M1_ID, /* 0x203 -> 2 */
    APP_IDX_M4   = CAN_3508_M4_ID       - CAN_3508_M1_ID, /* 0x204 -> 3 */
    APP_IDX_YAW  = CAN_YAW_MOTOR_ID     - CAN_3508_M1_ID, /* 0x205 -> 4 */
    APP_IDX_PIT  = CAN_PIT_MOTOR_ID     - CAN_3508_M1_ID, /* 0x206 -> 5 */
    APP_IDX_TRIG = CAN_TRIGGER_MOTOR_ID - CAN_3508_M1_ID, /* 0x203 -> 2 */
};

/* CAN 总线枚举（dm 版对应 FDCAN1 / FDCAN2） */
typedef enum
{
    APP_CAN1 = 0U,
    APP_CAN2 = 1U,
    APP_CAN3 = 2U,
} app_can_bus_e;

/* 接收 FIFO 选择（滤波器命中的帧送进哪个接收 FIFO）：
 *   APP_CAN_FIFO0 -> FDCAN Rx FIFO 0
 *   APP_CAN_FIFO1 -> FDCAN Rx FIFO 1
 * 与 dji 版（bxCAN）使用同一套枚举，两版的调用代码写法完全一致，
 * 函数内部再映射成各自 HAL 的 FIFO 常量。
 * 注意（H7 FDCAN 特有）：FIFO1 的深度由 CubeMX 里 "Rx FIFO1 Elmt Nbr" 决定，
 *   如果选了 APP_CAN_FIFO1，工程里必须把它配成 >= 1，否则命中 FIFO1 的帧会被丢弃；
 *   另外两个接收回调（HAL_FDCAN_RxFifo0Callback / RxFifo1Callback）本模块都已实现。 */
typedef enum
{
    APP_CAN_FIFO0 = 0,   /* 接收 FIFO0 */
    APP_CAN_FIFO1 = 1,   /* 接收 FIFO1 */
} app_can_fifo_e;

/* 设备配置记录（挂载的 CAN 总线句柄 + 发送 ID）。
 * 字段名保持 hcan（与 dji 版一致）；类型是 FDCAN 句柄，赋值时直接用
 * &hfdcan1 / &hfdcan2 即可。 */
typedef struct
{
    FDCAN_HandleTypeDef *hcan;  /* 设备挂载的 FDCAN 总线句柄 */
    uint32_t           std_id;  /* 发送标准帧 ID */
} can_tx_device_t;

/* ==================== 2. DM 电机（达妙）协议 —— MIT / 位置速度模式 ====================
 * 对应达妙调试助手 / 官方 SDK（DM_CAN.py）的控制报文与反馈帧
 * （经典 CAN、标准帧、8 字节、默认 1 Mbps）：
 *
 *   控制帧（MIT 模式）    帧 ID = CAN ID，8 字节
 *       D[0..1] = p_des[15:0]（高字节在前）
 *       D[2]    = v_des[11:4]
 *       D[3]    = v_des[3:0]<<4 | Kp[11:8]
 *       D[4]    = Kp[7:0]
 *       D[5]    = Kd[11:4]
 *       D[6]    = Kd[3:0]<<4 | t_ff[11:8]
 *       D[7]    = t_ff[7:0]
 *   控制帧（位置速度模式）帧 ID = 0x100 + CAN ID，8 字节
 *       D[0..3] = p_des（float，低位在前）  D[4..7] = v_des（float，低位在前）
 *   反馈帧                帧 ID = 该电机的 Master ID（MST_ID，调试助手设置，默认 0），8 字节
 *       D[0]    = 控制器 ID（低 4 位）| 状态码（高 4 位，见下面状态码表）
 *       D[1..2] = POS[15:0]     D[3] = VEL[11:4]
 *       D[4]    = VEL[3:0]<<4 | T[11:8]     D[5] = T[7:0]
 *       D[6]    = T_MOS（℃）    D[7] = T_Rotor（℃）
 *
 * ★ 编码方式（最容易搞错的地方）★
 *   p_des / v_des / t_ff 是"无符号偏移定点"，按电机量程线性映射，不是补码：
 *       u = (x - x_min) / (x_max - x_min) * (2^bits - 1)
 *   位置 16 位、速度/扭矩 12 位。物理量 0 对应量程【中点】，不是码值 0：
 *       位置 0 rad   -> 0x7FFF（32767）
 *       速度 0 rad/s -> 0x7FF （2047）
 *       力矩 0 N·m   -> 0x7FF （2047）
 *   因此 8 字节全 0 的控制帧 = p_min / v_min / t_min（满负力矩），
 *   绝不是"零力矩"！要发零力矩必须传 p=0 / v=0 / kp=0 / kd=0 / t=0，
 *   8009P 下实际报文是 7F FF 7F F0 00 00 07 FF（见 app_dm_cmd_mit 注释）。
 *   Kp / Kd 是 0~500 / 0~5 的无符号定点，0 就是 0。
 *
 *   本模块的量程不在代码里写死：统一由下面的 APP_DM_MOTOR_* 宏定义（只写上限，
 *   下限自动取负），app_dm_motor_cfg[] 与 app_dm_motor_init() 都从这组宏取值。
 *   量程必须与电机寄存器 PMAX/VMAX/TMAX（reg 21/22/23）一致，否则物理量对不上。
 *
 *   反馈帧里的 POS / VEL / T 同样是"无符号偏移定点"，按同一组量程逆映射：
 *       x = x_min + u / (2^bits - 1) * (x_max - x_min)
 *
 * 状态码（反馈帧 D[0] 高 4 位，0x0/0x1 是正常态，不是故障）：
 *   0x0 失能（正常）      0x1 已使能、无故障（正常，别当成过压！）
 *   0x8 过压  0x9 欠压  0xA 过流  0xB MOS 过温  0xC 线圈过温
 *   0xD 通讯丢失  0xE 过载
 *   故障后电机退出使能并锁存，需先发清故障帧（FF...FB）再重新使能。
 *
 * 反馈分发规则（接收回调里自动处理）：
 *   - mst_id != 0：帧 ID == mst_id 的反馈帧交给该电机（多台电机共用同一个非 0
 *     mst_id 时只有数组里第一个匹配到的电机会收到，请给它们设置不同 mst_id）；
 *   - mst_id == 0（默认）：帧 ID == 0 时按 D[0] 低 4 位 == CAN ID 低 4 位匹配，
 *     此时多台电机共用默认 Master ID，必须保证 CAN ID 低 4 位互不相同。
 *   另外：Master ID 不要设在 0x201~0x208。经典帧会先按 DJI 电机解包；如果是
 *   FD 格式的 8 字节帧则会绕过 DJI 判断被当成 DM 反馈（不建议这样用）。
 * ============================================================ */

/* 反馈帧 D[0] 高 4 位的状态码直接按原始数值读取（不做字符串转换，
 * 包里是多少就是多少），含义与判定见上面的 APP_DM_STATUS_* 宏。 */

/* 控制帧 ID 的模式偏移 */
#define APP_DM_MODE_MIT      ((uint16_t)0x000U)  /* MIT 模式：帧 ID = CAN ID */
#define APP_DM_MODE_POS_VEL  ((uint16_t)0x100U)  /* 位置速度模式：帧 ID = 0x100 + CAN ID */

/* 反馈帧 D[0] 高 4 位的状态码（达妙官方 ERR 表）：
 * 0x0 / 0x1 是正常状态，不要当故障；真正需要停机的故障从 0x8 开始。
 * 故障触发后电机退出使能并锁存，需 app_dm_clear_error() 清故障后再重新使能。 */
#define APP_DM_STATUS_DISABLED       ((uint8_t)0x0U)  /* 失能（正常态） */
#define APP_DM_STATUS_ENABLED        ((uint8_t)0x1U)  /* 已使能、无故障（正常态） */
#define APP_DM_STATUS_FAULT_MIN      ((uint8_t)0x8U)  /* >= 该值才是故障 */
#define APP_DM_STATUS_OVERVOLTAGE    ((uint8_t)0x8U)  /* 过压（母线电压过高） */
#define APP_DM_STATUS_UNDERVOLTAGE   ((uint8_t)0x9U)  /* 欠压 */
#define APP_DM_STATUS_OVERCURRENT    ((uint8_t)0xAU)  /* 过流 */
#define APP_DM_STATUS_MOS_OVERTEMP   ((uint8_t)0xBU)  /* MOS 过温 */
#define APP_DM_STATUS_ROTOR_OVERTEMP ((uint8_t)0xCU)  /* 线圈过温 */
#define APP_DM_STATUS_LOST_COMM      ((uint8_t)0xDU)  /* 通讯丢失 */
#define APP_DM_STATUS_OVERLOAD       ((uint8_t)0xEU)  /* 过载 */

/* ==================== DM 电机 MIT 映射量程（本工程唯一修改点） ====================
 * 只写"绝对值"：本工程位置/速度/力矩的上下限都对称，下限由上限取负**自动派生**，
 * 所以每个量只有一处数字要改，MIN 与 MAX 不可能再对不上。
 *
 * 这三个上限必须与电机寄存器 21/22/23（PMAX / VMAX / TMAX，在上位机里设置）
 * 完全一致。原因是两边各用自己的量程做编解码：
 *   电机：u = (p - PMIN)/(PMAX - PMIN) × (2^16 - 1)      用它自己的 PMAX 编码
 *   主机：p = PMIN + (u+0.5)/(2^16 - 1) × (PMAX - PMIN)   用这里的宏解码
 * 两边不一致时，读数与位置指令会按比例整体缩放（例如 12.5 与 π 差 3.98 倍）。
 *
 * 改量程只改下面三行 MAX：
 *   - *_MIN_RAD / *_MIN_RPS / *_MIN_NM 自动跟着变；
 *   - app_dm_motor_cfg[]（设备表）和 app_dm_motor_init() 也直接引用这些宏，
 *     不会像以前那样"宏改了、配置表还是旧值"。
 * ========================================================================= */
#define APP_DM_MOTOR_P_MAX_RAD  (3.141593f)   /* 位置满量程 (rad)   = 寄存器 PMAX */
#define APP_DM_MOTOR_V_MAX_RPS  (45.0f)        /* 速度满量程 (rad/s) = 寄存器 VMAX */
#define APP_DM_MOTOR_T_MAX_NM   (54.0f)        /* 力矩满量程 (N·m)   = 寄存器 TMAX */

/* 对称下限：由上限取负派生，不要单独改（改了就不再对称） */
#define APP_DM_MOTOR_P_MIN_RAD  (-APP_DM_MOTOR_P_MAX_RAD)
#define APP_DM_MOTOR_V_MIN_RPS  (-APP_DM_MOTOR_V_MAX_RPS)
#define APP_DM_MOTOR_T_MIN_NM   (-APP_DM_MOTOR_T_MAX_NM)

/* Kp / Kd 的 MIT 定点量程（协议里本身就是 0 ~ max，没有负半区） */
#define APP_DM_MOTOR_KP_MIN  (0.0f)
#define APP_DM_MOTOR_KP_MAX  (500.0f)
#define APP_DM_MOTOR_KD_MIN  (0.0f)
#define APP_DM_MOTOR_KD_MAX  (5.0f)

/* 本模块管理的 DM 电机槽位数（按需改大；每个槽位约 80 字节 RAM，8 槽约 640B）。
 * 注意：该宏必须在所有编译单元里保持一致（建议在工程公共头文件里统一 define），
 * 否则 app_dm_motor[] 的 extern 尺寸会和定义不一致。 */
#ifndef APP_DM_MOTOR_NUM
#define APP_DM_MOTOR_NUM 8
#endif

/* ---------- DM 电机默认配置表（设备层，定义在 app_can.c） ----------
 * 电机的 CAN ID（ESC_ID）、反馈 ID（MST_ID）、映射量程都属于"设备参数"，
 * 统一在 app_can 里维护：换电机型号 / 改 ID / 改电机数量，只改
 * app_can.c 里的 app_dm_motor_cfg[] 和下面的 APP_DM_MOTOR_CNT，
 * 业务任务（chassis_task 等）不需要关心这些。
 * APP_DM_MOTOR_CNT 是实际使用的电机数，必须 <= 槽位数组 APP_DM_MOTOR_NUM。 */
#define APP_DM_MOTOR_CNT   4U

/* DM 电机默认配置（一行一台）：
 * 索引 i 对应槽位 app_dm_motor[i]，也是 fivebar 取关节角的顺序，不要随意调换。 */
typedef struct
{
    can_tx_device_t *dev; /* 该电机挂在哪条总线上（与 DJI 的 can_dev_* 是同一套设备
                           * 记录类型）。四台各有独立记录 can_dev_dm1~dm4，
                           * 某台换总线只改它自己那条，不影响其余三台。 */
    uint16_t can_id;   /* 控制帧 ID（电机 ESC_ID），如 0x01 */
    uint16_t mst_id;   /* 反馈帧 ID（电机 MST_ID），如 0x11；0 = 按 D[0] 低 4 位匹配 */
    float    p_max;    /* 位置映射满量程 rad  （= 电机寄存器 PMAX，下限取 -p_max） */
    float    v_max;    /* 速度映射满量程 rad/s（= 电机寄存器 VMAX） */
    float    t_max;    /* 转矩映射满量程 N·m （= 电机寄存器 TMAX） */
    float    pos_offset_rad; /* 位置反馈初始偏移量 rad：解码后叠加，用于标定关节零点 */
} dm_motor_cfg_t;

#if (APP_DM_MOTOR_CNT > APP_DM_MOTOR_NUM)
#error "APP_DM_MOTOR_CNT must not be greater than APP_DM_MOTOR_NUM"
#endif

/* DM 电机默认配置表（定义在 app_can.c；chassis_task 通过 app_dm_motor_init_all() 使用） */
extern const dm_motor_cfg_t app_dm_motor_cfg[APP_DM_MOTOR_CNT];

/* DM 电机反馈数据（反馈帧解包结果） */
typedef struct
{
    float    pos;       /* 位置（rad），已按 p_min/p_max 逆映射 */
    float    vel;       /* 速度（rad/s），已按 v_min/v_max 逆映射 */
    float    tor;       /* 转矩（N·m），已按 t_min/t_max 逆映射 */
    float    t_mos;     /* 驱动板 MOS 平均温度（℃） */
    float    t_rotor;   /* 电机线圈平均温度（℃） */
    uint16_t pos_int;   /* 位置原始码值（16 位无符号偏移定点） */
    uint16_t vel_int;   /* 速度原始码值（12 位无符号偏移定点） */
    uint16_t tor_int;   /* 转矩原始码值（12 位无符号偏移定点） */
    uint8_t  id;        /* 控制器 ID（反馈帧 D[0] 低 4 位） */
    uint8_t  error;     /* 状态码：反馈帧 D[0] 高 4 位原始值。
                           0x0 失能 / 0x1 已使能（这两个是正常态，不是故障！）/
                           0x8 过压 / 0x9 欠压 / 0xA 过流 / 0xB MOS 过温 /
                           0xC 线圈过温 / 0xD 通讯丢失 / 0xE 过载 */
    volatile uint32_t rx_cnt;  /* 收到的反馈帧计数（中断里 ++，主循环用差值判在线/超时） */
    volatile uint8_t updated;  /* 收到过反馈后置 1（中断里写，主循环可轮询；只由 init 清零） */
} dm_motor_measure_t;

/* 一台 DM 电机的配置 + 反馈 */
typedef struct
{
    FDCAN_HandleTypeDef *hfdcan;  /* 挂载的 FDCAN 总线句柄 */
    uint16_t can_id;              /* 电机 CAN ID（0 = 该槽位未使用） */
    uint16_t mst_id;              /* 反馈帧 ID（Master ID，调试助手设置，默认 0） */
    float    p_min;               /* 位置映射下限（编码 / 解码都用；对称时 = -p_max） */
    float    p_max;               /* 位置映射上限（应与电机寄存器 PMAX 一致） */
    float    v_min;               /* 速度映射下限（同上） */
    float    v_max;               /* 速度映射上限（应与电机寄存器 VMAX 一致） */
    float    t_min;               /* 转矩映射下限（同上） */
    float    t_max;               /* 转矩映射上限（应与电机寄存器 TMAX 一致） */
    float    kp_min;              /* MIT 模式 Kp 范围（无符号 0~500） */
    float    kp_max;
    float    kd_min;              /* MIT 模式 Kd 范围（无符号 0~5） */
    float    kd_max;
    float    pos_offset_rad;      /* 位置反馈初始偏移 rad：app_dm_decode() 解出 pos 后叠加 */
    dm_motor_measure_t measure;   /* 反馈数据（只读） */
} dm_motor_t;

/* DM 电机槽位表：用 app_dm_motor_init() 填 hfdcan / can_id / mst_id / 范围 */
extern dm_motor_t app_dm_motor[APP_DM_MOTOR_NUM];

/* DM 控制帧发送失败计数：HAL_FDCAN_AddMessageToTxFifoQ 在 Tx FIFO 满 / 总线未启动时
 * 返回错误并静默丢帧；该计数持续增长说明总线负载过高或总线未启动/未恢复。 */
extern volatile uint32_t app_dm_tx_error_cnt;

/**
  * @brief          初始化一台 DM 电机（填默认映射范围、绑定总线与 ID）
  * @param[in,out]  motor:  电机配置指针
  * @param[in]      hfdcan: 挂载的 FDCAN 句柄（&hfdcan1 / &hfdcan2）
  * @param[in]      can_id: 电机 CAN ID（调试助手里设的 ID；0 = 不使用该槽位；
  *                         必须 ≤ 0x7FF，超范围按未使用处理）
  * @param[in]      mst_id: 反馈帧 ID（Master ID，调试助手设置，默认 0）
  * @retval         none
  */
extern void app_dm_motor_init(dm_motor_t *motor, FDCAN_HandleTypeDef *hfdcan,
                              uint16_t can_id, uint16_t mst_id);

/**
  * @brief          按默认配置表初始化全部 DM 电机（设备层初始化）
  *                 = 逐台 app_dm_motor_init() + 设置 ±p_max / ±v_max / ±t_max 映射量程
  *                 （总线 / ID / MST_ID / 量程见 app_can.c 的 app_dm_motor_cfg[]）
  * @note           总线不再由参数传入：每行配置自带 dev（同 DJI 的 can_dev_*），
  *                 本函数从表里取。只做"注册 + 量程"，是否使能由调用方决定。
  */
extern void app_dm_motor_init_all(void);

/**
  * @brief          使能 DM 电机（数据 0xFF...FF,0xFC，帧 ID = CAN ID + mode）
  * @param[in]      motor: 电机配置指针
  * @param[in]      mode:  目标模式 APP_DM_MODE_MIT / APP_DM_MODE_POS_VEL
  * @retval         none
  */
extern void app_dm_enable(dm_motor_t *motor, uint16_t mode);

/**
  * @brief          失能 DM 电机（数据 0xFF...FF,0xFD，帧 ID = CAN ID + mode）
  * @param[in]      motor: 电机配置指针
  * @param[in]      mode:  目标模式 APP_DM_MODE_MIT / APP_DM_MODE_POS_VEL
  * @retval         none
  */
extern void app_dm_disable(dm_motor_t *motor, uint16_t mode);

/**
  * @brief          清除 DM 电机故障（数据 0xFF...FF,0xFB，帧 ID = CAN ID + mode）
  *                 过压/欠压/过流/过温等故障触发后电机会退出使能并锁存故障，
  *                 必须先清故障再重新使能才能恢复。调用前务必确认故障条件已消除
  *                 且机构已可靠支撑，否则会立刻再次故障。
  * @param[in]      motor: 电机配置指针
  * @param[in]      mode:  目标模式 APP_DM_MODE_MIT / APP_DM_MODE_POS_VEL
  * @retval         none
  */
extern void app_dm_clear_error(dm_motor_t *motor, uint16_t mode);

/**
  * @brief          保存当前位置为 DM 电机零点（数据 0xFF...FF,0xFE，帧 ID = 电机 CAN ID）
  *                 电机把收到该帧时所在的位置写成新的机械零点并存入内部 flash，
  *                 断电后保持；之后上报的 pos 以该位置为 0。用于关节零位标定。
  * @param[in]      motor: 电机配置指针
  * @retval         none
  * @note           1) 不需要选控制模式：特殊命令由载荷末字节 0xFE 标识，帧 ID 直接用
  *                    电机基 ID（模式偏移只用于普通控制帧）；
  *                 2) 只在电机静止、机构停在期望零点姿态时调用（运动中调用会把随机
  *                    位置写成零点）；3) 会写 flash，不要放进周期任务；
  *                 4) 保存后 APP_DM_POS_OFFSET_IDx 软件偏移要重新标定；
  *                 5) 发完至少留 100 ms 再发后续指令。
  */
extern void app_dm_save_zero(dm_motor_t *motor);

/**
  * @brief          MIT 模式控制（帧 ID = CAN ID）
  * @param[in]      motor: 电机配置指针
  * @param[in]      p_des: 位置给定（rad，按 motor->p_min ~ motor->p_max 线性映射）
  * @param[in]      v_des: 速度给定（rad/s，按 motor->v_min ~ motor->v_max 映射）
  * @param[in]      kp:    位置比例系数（范围 motor->kp_min ~ motor->kp_max）
  * @param[in]      kd:    位置微分系数（范围 motor->kd_min ~ motor->kd_max）
  * @param[in]      t_ff:  转矩前馈（N·m，按 motor->t_min ~ motor->t_max 映射）
  * @retval         none
  * @note           物理量 0 对应量程中点码值（p=0->0x7FFF、v=0->0x7FF、t=0->0x7FF），
  *                 所以传全 0.0f 是本义上的零力矩指令；"8 字节全 0"报文不是零力矩。
  */
extern void app_dm_cmd_mit(dm_motor_t *motor, float p_des, float v_des, float kp, float kd, float t_ff);

/**
  * @brief          位置速度模式控制（帧 ID = 0x100 + CAN ID）
  * @param[in]      motor: 电机配置指针
  * @param[in]      p_des: 位置给定（rad，float 低位在前）
  * @param[in]      v_des: 速度给定（rad/s，float 低位在前）
  * @retval         none
  */
extern void app_dm_cmd_pos_vel(dm_motor_t *motor, float p_des, float v_des);

/**
  * @brief          读取 DM 电机反馈数据（只读指针）
  * @param[in]      motor: 电机配置指针
  * @retval         反馈数据指针；motor 为 NULL 时返回 NULL
  */
extern const dm_motor_measure_t *app_dm_get_measure(const dm_motor_t *motor);

/* ==================== 3. 变量声明 ==================== */

/* 设备配置表实例（默认值见 app_can.c，运行时可重新赋值 .hcan） */
extern can_tx_device_t can_dev_chassis;   /* 底盘 3508 四合一 */
extern can_tx_device_t can_dev_friction;  /* 摩擦轮 */
extern can_tx_device_t can_dev_yaw;       /* yaw 6020 */
extern can_tx_device_t can_dev_pitch;     /* pitch 6020 */
extern can_tx_device_t can_dev_shoot;     /* 拨盘 2006 */

/* DM 关节电机：一台一条独立设备记录（同 DJI 每条总线一条的写法）。
 * 默认四台都挂在 FDCAN3；某台要换总线，只改对应那条的 &hfdcanN。
 * 注意 std_id 对 DM 无意义：每台电机的发送 ID 由 dm_motor_cfg_t.can_id 给出。 */
extern can_tx_device_t can_dev_dm1;       /* 槽位 0，ESC_ID 0x01 */
extern can_tx_device_t can_dev_dm2;       /* 槽位 1，ESC_ID 0x02 */
extern can_tx_device_t can_dev_dm3;       /* 槽位 2，ESC_ID 0x03 */
extern can_tx_device_t can_dev_dm4;       /* 槽位 3，ESC_ID 0x04 */

/* ==================== 4. 函数声明 ==================== */
/**
  * @brief          生成标准帧滤波器配置（填充外部创建的结构体，不创建）
  * @param[out]     filter: 外部创建的滤波器配置结构体指针
  * @param[in]      id:    期望接收的标准帧 ID（如 0x201）
  * @param[in]      mask:  掩码，位为 1 表示"必须匹配该位"，位为 0 表示"该位不关心"
  * @param[in]      bank:  FDCAN 实例内的滤波器序号（0 ~ StdFiltersNbr-1）；
  *                        CAN2 按 dji 版惯例写 14~27 时由 app_can2_filter_init 折算
  * @param[in]      fifo:  命中帧送进哪个接收 FIFO（APP_CAN_FIFO0 / APP_CAN_FIFO1）；
  *                        选 FIFO1 时 CubeMX 里 "Rx FIFO1 Elmt Nbr" 必须 >= 1
  * @retval         none
  */
extern void can_filter_std(FDCAN_FilterTypeDef *filter, uint32_t id, uint32_t mask,
                           uint32_t bank, app_can_fifo_e fifo);

/**
  * @brief          (方案C) 配置并启动 FDCAN1
  *                 FIFO0 / FIFO1 新帧中断都会打开，滤波器选哪个 FIFO 都能收数
  * @param[in]      filter: 外部创建并填充好的滤波器配置指针
  * @retval         none
  */
extern void app_can1_filter_init(FDCAN_FilterTypeDef *filter);

/**
  * @brief          (方案C) 配置并启动 FDCAN2
  *                 FIFO0 / FIFO1 新帧中断都会打开，滤波器选哪个 FIFO 都能收数
  * @param[in]      filter: 外部创建并填充好的滤波器配置指针
  * @retval         none
  */
extern void app_can2_filter_init(FDCAN_FilterTypeDef *filter);

/**
  * @brief          【本项目扩展】配置并启动 FDCAN3（DM 关节电机所在总线）
  *                 FIFO0 / FIFO1 新帧中断都会打开，滤波器选哪个 FIFO 都能收数
  * @param[in]      filter: 外部创建并填充好的滤波器配置指针
  * @note           FDCAN3 没有 dji 版 Bank 编号的历史包袱：bank 直接就是该实例内的
  *                 滤波器序号（0 ~ StdFiltersNbr-1），不做偏移折算。本工程 CubeMX
  *                 里 FDCAN3 的 "Std Filters Nbr" = 1，只有序号 0 可用。
  * @retval         none
  */
extern void app_can3_filter_init(FDCAN_FilterTypeDef *filter);

/**
  * @brief          (方案C) 按设备配置发送底盘四电机电流
  * @param[in]      dev: 设备配置指针, 电流范围 [-16384,16384]
  * @retval         none
  */
extern void app_can_cmd_chassis(can_tx_device_t *dev, int16_t m1, int16_t m2, int16_t m3, int16_t m4);

/**
  * @brief          (方案C) 按设备配置发送 yaw 电流
  * @param[in]      dev: 设备配置指针, 电流范围 [-30000,30000]
  * @retval         none
  */
extern void app_can_cmd_yaw(can_tx_device_t *dev, int16_t yaw);

/**
  * @brief          (方案C) 按设备配置发送 pitch 电流
  * @param[in]      dev: 设备配置指针, 电流范围 [-30000,30000]
  * @retval         none
  */
extern void app_can_cmd_pitch(can_tx_device_t *dev, int16_t pitch);

/**
  * @brief          (方案C) 按设备配置发送摩擦轮 + 拨盘
  * @param[in]      dev:   设备配置指针
  * @param[in]      m1:    摩擦轮电机 1（3508），电流范围 [-16384,16384]
  * @param[in]      m2:    摩擦轮电机 2（3508），电流范围 [-16384,16384]
  * @param[in]      shoot: 拨盘电机；若为 M3508 电流范围 [-16384,16384]，若为 2006 则 [-10000,10000]
  * @retval         none
  */
extern void app_can_cmd_friction(can_tx_device_t *dev, int16_t m1, int16_t m2);
extern void app_can_cmd_trigger(can_tx_device_t *dev, int16_t trigger);


/* ---------- 解包函数（设备取数：返回指定总线上对应设备的电机数据，槽位 = ID - 0x201） ---------- */

/**
  * @brief          return the yaw 6020 motor data point on the given bus
  * @param[in]      bus: APP_CAN1 / APP_CAN2
  * @retval         motor data point（未收到帧时为全 0 数据）
  */
extern const motor_measure_t *get_yaw_gimbal_motor_measure_point(app_can_bus_e bus);

/**
  * @brief          return the pitch 6020 motor data point on the given bus
  * @param[in]      bus: APP_CAN1 / APP_CAN2
  * @retval         motor data point（未收到帧时为全 0 数据）
  */
extern const motor_measure_t *get_pitch_gimbal_motor_measure_point(app_can_bus_e bus);

/**
  * @brief          return the trigger 2006 motor data point on the given bus
  * @param[in]      bus: APP_CAN1 / APP_CAN2
  * @retval         motor data point（未收到帧时为全 0 数据）
  */
extern const motor_measure_t *get_trigger_motor_measure_point(app_can_bus_e bus);

/**
  * @brief          return the chassis 3508 motor data point on the given bus
  * @param[in]      bus: APP_CAN1 / APP_CAN2
  * @param[in]      i: motor number,range [0,3]
  * @retval         motor data point（未收到帧时为全 0 数据）
  */
extern const motor_measure_t *get_chassis_motor_measure_point(app_can_bus_e bus, uint8_t i);

/**
  * @brief          return the friction 3508 motor data point on the given bus
  * @param[in]      bus: APP_CAN1 / APP_CAN2
  * @param[in]      i: motor number,range [0,3]
  * @retval         motor data point（未收到帧时为全 0 数据）
  */
extern const motor_measure_t *get_friction_motor_measure_point(app_can_bus_e bus, uint8_t i);

#endif
