/**
 * @file          app_can.c
 * @brief         (dm 版 / STM32H7 FDCAN) 运行时设备配置表：设备级 CAN 发送接口
 *
 * 与 dji/app_can.c 是同一套接口的两个平台版本：对外函数、全局变量、数据结构
 * 完全一致，工程里直接替换 dji 版的两个文件即可，调用代码（main.c 等）不用改。
 * 本文件内部把经典 bxCAN 的 HAL 接口全部换成 FDCAN 的 HAL 接口：
 *
 *   功能          dji 版（bxCAN）                                        dm 版（FDCAN）
 *   -----------   ---------------------------------------------------    ----------------------------------------------------------
 *   配置滤波器    HAL_CAN_ConfigFilter()                                 HAL_FDCAN_ConfigFilter()
 *   全局滤波      —（bxCAN 无此概念）                                    HAL_FDCAN_ConfigGlobalFilter()
 *   启动总线      HAL_CAN_Start()                                        HAL_FDCAN_Start()
 *   开接收中断    HAL_CAN_ActivateNotification(hcan,                      HAL_FDCAN_ActivateNotification(hfdcan,
 *                   CAN_IT_RX_FIFO0_MSG_PENDING |                            FDCAN_IT_RX_FIFO0_NEW_MESSAGE |
 *                   CAN_IT_RX_FIFO1_MSG_PENDING)                             FDCAN_IT_RX_FIFO1_NEW_MESSAGE, 0)
 *   接收回调      HAL_CAN_RxFifo0MsgPendingCallback(hcan)                HAL_FDCAN_RxFifo0Callback(hfdcan, RxFifo0ITs)
 *   （FIFO1）     HAL_CAN_RxFifo1MsgPendingCallback(hcan)                HAL_FDCAN_RxFifo1Callback(hfdcan, RxFifo1ITs)
 *   取接收帧      HAL_CAN_GetRxMessage(hcan,                             HAL_FDCAN_GetRxMessage(hfdcan,
 *                   CAN_RX_FIFO0 / CAN_RX_FIFO1,                            FDCAN_RX_FIFO0 / FDCAN_RX_FIFO1,
 *                   &rx_header, rx_data)                                    &rx_header, rx_data)
 *   发送帧        HAL_CAN_AddTxMessage(hcan, &tx_msg,                    HAL_FDCAN_AddMessageToTxFifoQ(hfdcan,
 *                   data, &send_mail_box)                                   &tx_header, data)
 *   接收帧头      CAN_RxHeaderTypeDef（StdId / DLC）                     FDCAN_RxHeaderTypeDef（Identifier / IdType / DataLength）
 *   发送帧头      CAN_TxHeaderTypeDef（StdId / IDE / RTR / DLC）         FDCAN_TxHeaderTypeDef（Identifier / IdType / TxFrameType /
 *                                                                         DataLength / ErrorStateIndicator / BitRateSwitch /
 *                                                                         FDFormat / TxEventFifoControl / MessageMarker）
 *   句柄类型      CAN_HandleTypeDef                                      FDCAN_HandleTypeDef
 *   滤波器类型    CAN_FilterTypeDef                                      FDCAN_FilterTypeDef
 *
 * 自包含模块：仅依赖 STM32 HAL 的 fdcan.h/main.h（含电机 ID 枚举与 motor_measure_t）。
 * 每个设备一条配置记录（挂载的 FDCAN 句柄 + 发送 ID），运行时可改 .hcan 换总线，
 * 换板子/改接线无需改代码，只需在 main 初始化里重新赋值即可。
 *
 * DM（达妙）电机：在 dm 版里额外支持达妙 DM 电机的 MIT / 位置速度模式控制帧
 * 以及反馈帧解析（协议见 app_can.h 第 2 节），对应函数 app_dm_*；DJI 相关接口不受影响。
 *
 * 移植注意（工程集成）：
 *   1. 本文件实现了 HAL 的弱回调 HAL_FDCAN_RxFifo0Callback() 和
 *      HAL_FDCAN_RxFifo1Callback()。达妙例程 User/bsp_fdcan.c 里也有同名符号，
 *      两者只能保留一个（或合并成一个），否则链接会报重复定义。
 *   2. 调用顺序：先 MX_FDCAN1_Init() / MX_FDCAN2_Init() / MX_FDCAN3_Init()
 *      （内部完成 HAL_FDCAN_Init），再调用 app_canN_filter_init()；这些函数内部会
 *      HAL_FDCAN_Start() 启动总线，不要再调用达妙 bsp_can_init() 重复启动。
 *
 * ---------------------------------------------------------------------------
 * 本项目扩展（DM_BMI088 工程）：与「改写库/Basic Code/CAN/dm」的 dm 版相比，
 * 本文件只多了 FDCAN3（DM 关节电机所在总线）的支持，共三处改动：
 *   1. 声明 extern hfdcan3，并补了 app_can3_filter_init()（实例内序号不折算）；
 *   2. can_rx_handler() 增加 FDCAN3 分支（bus 下标 2，见 app_can_motor 定义）；
 *   3. 电机反馈缓存 app_can_motor 从 [2][8] 扩到 [3][8]。
 * 从库里同步本文件时，搜索 "本项目扩展" / "FDCAN3" 保留这三处即可；
 * 其余接口（can_filter_std 的 fifo 参数、FIFO0/FIFO1 双回调、app_dm_* 接口）
 * 与库保持一致。
 * ---------------------------------------------------------------------------
 */

#include "app_can.h"

/* ==================== FDCAN 滤波配置使用说明 ====================
 * dji 版用 bxCAN 的 28 个滤波器组（CAN1 用 Bank 0~13，CAN2 用 Bank 14~27）；
 * FDCAN 没有"两条总线共用的 Bank"：FDCAN1、FDCAN2、FDCAN3 每个实例各自维护
 * 一份标准 ID 滤波器列表，列表条数由 CubeMX 里的 "Std Filters Nbr" 决定，
 * C 代码里就是 hfdcanN.Init.StdFiltersNbr。
 *
 * 因此 can_filter_std(filter, id, mask, bank, fifo) 的 bank 在 dm 版里表示
 * "该实例自己的滤波器序号"，取值范围 0 ~ StdFiltersNbr-1。
 * 为了让 dji 工程的调用代码（CAN2 写 14~27）原样跑起来：
 *   app_can1_filter_init()：bank 原样使用（0~13）
 *   app_can2_filter_init()：bank >= 14 时先减 14（14~27 -> 0~13）
 * 折算后仍 >= StdFiltersNbr 的序号直接放弃配置（FDCAN 的滤波器写在消息 RAM 里，
 * 越界会踩坏后面的接收/发送缓冲区，比"收不到帧"危害大得多）。
 *
 * 每个滤波器都要显式选择"命中后送进哪个接收 FIFO"（APP_CAN_FIFO0 / APP_CAN_FIFO1），
 * 本库不再写死 FIFO0：
 *   - app_canN_filter_init() 会同时打开 FIFO0 和 FIFO1 的新帧中断；
 *   - HAL_FDCAN_RxFifo0Callback() 与 HAL_FDCAN_RxFifo1Callback() 都已实现，
 *     并共用一个解析函数，所以滤波器挂到哪个 FIFO 都能正常取到电机反馈。
 *
 * 滤波器配置结构体（FDCAN_FilterTypeDef）由调用方
 * （如 main）在外面创建，再通过指针传给 can_filter_std() 在函数内填充字段，
 * 最后传入初始化函数。
 *
 * 完整流程（FDCAN1 全接收进 FIFO0，序号 0；FDCAN2 收 0x200~0x207 进 FIFO1）：
 *   FDCAN_FilterTypeDef filter_can1, filter_can2;             // 1) 在外面创建结构体
 *   can_filter_std(&filter_can1, 0x000, 0x000, 0,  APP_CAN_FIFO0);  // 2) 函数内填充配置字段
 *   can_filter_std(&filter_can2, 0x200, 0x7F8, 14, APP_CAN_FIFO1);
 *   app_can1_filter_init(&filter_can1);                       // 3) 传入配置并启动总线
 *   app_can2_filter_init(&filter_can2);
 *
 * can_filter_std(filter, id, mask, bank, fifo) 参数说明：
 *   filter : 外部创建的结构体指针（函数内填充，不创建）
 *   id     : 期望接收的标准帧 ID（如 0x201），与掩码配合决定收哪些帧
 *   mask   : 掩码，位为 1 表示"必须匹配该位"，位为 0 表示"该位不关心"
 *   bank   : FDCAN 实例内的滤波器序号（折算规则见上面）
 *   fifo   : 命中帧送进哪个接收 FIFO：APP_CAN_FIFO0 / APP_CAN_FIFO1
 *            两条 FIFO 互不影响，可以按中断优先级或处理逻辑把不同设备分到不同 FIFO
 *
 * 匹配规则（FDCAN_FILTER_MASK）：
 *   (接收帧ID & mask) == (id & mask)
 *   即掩码中为 1 的位必须与 id 一致，为 0 的位任意。
 *
 * 常用写法（只需改 id / mask / fifo 三个参数）：
 *   // 只收 0x201 一帧，进 FIFO0（mask = 0x7FF 全部精确匹配）
 *   can_filter_std(&f, 0x201, 0x7FF, 0, APP_CAN_FIFO0)
 *
 *   // 收 0x200 ~ 0x207 共 8 帧，进 FIFO1（mask = 0x7F8 忽略低 3 位）
 *   can_filter_std(&f, 0x200, 0x7F8, 0, APP_CAN_FIFO1)
 *
 *   // 全接收，进 FIFO0（mask = 0x000 所有位都不关心）
 *   can_filter_std(&f, 0x000, 0x000, 0, APP_CAN_FIFO0)
 *
 * 同一实例要配多个滤波器（例如一部分 ID 进 FIFO0、另一部分进 FIFO1）：
 *   用不同的 bank 各配一个滤波器，然后对每个滤波器各调用一次对应的 init 函数。
 *   HAL_FDCAN_ConfigFilter() 允许在 READY 或 BUSY 状态调用，所以第二个及之后的
 *   滤波器在总线启动后仍然能配进去；init 内部会自动跳过重复的 Start 和重复的
 *   全局滤波配置（HAL 规定 HAL_FDCAN_ConfigGlobalFilter / HAL_FDCAN_Start 只能在
 *   READY 状态调用）。
 *
 * CubeMX / 工程侧必须满足（否则收不到电机反馈）：
 *   1. FDCANx -> "Std Filters Nbr" >= 1（DM-MC02 例程为 4），否则没有滤波器
 *      列表可写，HAL_FDCAN_ConfigFilter() 会写到消息 RAM 的非滤波器区；
 *   2. "Rx FIFO0 Elmt Nbr" >= 1（DM-MC02 例程为 8），否则取帧函数直接报错；
 *      用 APP_CAN_FIFO1 时 "Rx FIFO1 Elmt Nbr" 也必须 >= 1，否则命中 FIFO1 的
 *      帧会被硬件丢弃（不报错，只是收不到）；
 *   3. "Tx FIFO Queue Elmt Nbr" >= 1（DM-MC02 例程为 8），否则发不出帧；
 *   4. 打开 FDCANx 的中断线 0（FDCANx_IT0_IRQn），接收中断才能进回调；
 *   5. 若 CubeMX 把 FDCAN 配置成 FD 模式（FDCAN_FRAME_FD_BRS），本模块仍然按
 *      经典 CAN 帧收发（DJI 电机只认经典帧），不需要改 CubeMX 配置。
 * ============================================================== */

extern FDCAN_HandleTypeDef hfdcan1;
extern FDCAN_HandleTypeDef hfdcan2;
extern FDCAN_HandleTypeDef hfdcan3;   /* 本项目扩展：DM 关节电机挂在 FDCAN3 */

/* ==================== 1. 变量 ==================== */

/* 电机反馈数据缓存：app_can_motor[总线][槽位]
 * 总线下标 0/1 = FDCAN1/FDCAN2（对应公开接口的 APP_CAN1/APP_CAN2），
 * 下标 2      = FDCAN3（本项目扩展，只用来隔离存放 FDCAN3 上的标准帧；
 *               DM 电机反馈不按总线缓存，直接写 app_dm_motor[i].measure） */
motor_measure_t app_can_motor[3][8];

/* 设备配置表实例（默认值按当前接线设置，运行时可重新赋值 .hcan 换总线；
 * .hcan 类型是 FDCAN_HandleTypeDef *，直接填 &hfdcanN） */
can_tx_device_t can_dev_chassis  = { &hfdcan1, CAN_CHASSIS_ALL_ID };
can_tx_device_t can_dev_friction = { &hfdcan1, CAN_CHASSIS_ALL_ID };
can_tx_device_t can_dev_yaw      = { &hfdcan2, CAN_GIMBAL_ALL_ID };
can_tx_device_t can_dev_pitch    = { &hfdcan1, CAN_GIMBAL_ALL_ID };
can_tx_device_t can_dev_shoot    = { &hfdcan1, CAN_CHASSIS_ALL_ID };
/* DM 关节电机：**每台一条独立设备记录**（同 DJI 的 can_dev_chassis / can_dev_yaw 风格）。
 *
 * 为什么一台一条而不是共用一条：DM 关节是四台独立电机，将来很可能分散到不同
 * FDCAN 总线上（例如左右腿各挂一条总线做故障隔离）。各自独立成条之后，某台
 * 换总线只改它自己那一行，不会牵连另外三台；同时也不影响"四台同一条总线"这种
 * 常见接法 —— 默认四行都填 &hfdcan3 即可。
 *
 * std_id 对 DM 无意义：每台电机的发送 ID 由配置表的 can_id 逐台给出，
 * 这里只提供"用哪条总线"，所以统一填 0。 */
can_tx_device_t can_dev_dm1 = { &hfdcan2, 0U };   /* 槽位 0，ESC_ID 0x01 */
can_tx_device_t can_dev_dm2 = { &hfdcan2, 0U };   /* 槽位 1，ESC_ID 0x02 */
can_tx_device_t can_dev_dm3 = { &hfdcan3, 0U };   /* 槽位 2，ESC_ID 0x03 */
can_tx_device_t can_dev_dm4 = { &hfdcan3, 0U };   /* 槽位 3，ESC_ID 0x04 */

/* DM 电机槽位表（can_id = 0 表示该槽位未使用；用 app_dm_motor_init() 初始化） */
dm_motor_t app_dm_motor[APP_DM_MOTOR_NUM];

/* ---------- DM 电机默认配置表（设备层） ----------
 * 本工程：FDCAN3 上 4 台 DM8009P-2EC 关节电机
 *   CAN ID(ESC_ID) 0x01~0x04，反馈 ID(MST_ID) 0x11~0x14。
 *   映射量程**不再在这里写数字**：统一引用 app_can.h 的 APP_DM_MOTOR_*_MAX_* 宏
 *   （那组宏必须与电机寄存器 21/22/23 的 PMAX/VMAX/TMAX 一致）。
 *   这样"改量程"只需要改头文件一处，本表与 app_dm_motor_init() 自动同步，
 *   不会出现以前"宏改了、这里还是 12.5"的量程错配。
 * 槽位顺序 = app_dm_motor[] 下标 = fivebar 取关节角的顺序，不要随意调换。
 * 换电机型号 / 改 ID / 改数量：只改这张表和 app_can.h 的 APP_DM_MOTOR_CNT。 */
/* 关节零点标定偏移量（rad）：app_dm_decode() 解出的 pos 叠加它之后，
 * 才是标定过的关节角，fivebar 直接使用。按电机槽位（= CAN ID - 1）逐个给。
 *
 * 待写入的标定值（已由角度换算成 rad，暂未启用，先全部保持 0）：
 *   电机 ID1:  -10.51 deg = -0.183434104 rad
 *   电机 ID2: +190.57 deg = +3.326073956 rad
 *   电机 ID3: -190.57 deg = -3.326073956 rad
 *   电机 ID4: +190.51 deg = +3.325026758 rad
 * 注意 ID2/3/4 超过 ±180°，等价到 ±π 内分别是 -2.957111 / +2.957111 / -2.958159；
 * 另外 ID1(-10.51°) 与 ID3(-190.57°) 相差约 180°，说明左右腿的电机零位约定不同，
 * 所以四台必须分别标定，不能两两共用。
 * 用 app_dm_save_zero() 重新写过电机零点后，这四个值需要重新标定。 */
/* RL 部署分支保持无髋偏移（0.0f）；VMC/LQR 分支原值为 ±0.184 rad */
#define APP_DM_POS_OFFSET_ID1   (0.0f)
#define APP_DM_POS_OFFSET_ID2   (0.0f)
#define APP_DM_POS_OFFSET_ID3   (0.0f)
#define APP_DM_POS_OFFSET_ID4   (0.0f)

const dm_motor_cfg_t app_dm_motor_cfg[APP_DM_MOTOR_CNT] =
{
    { &can_dev_dm1, 0x01U, 0x11U, APP_DM_MOTOR_P_MAX_RAD, APP_DM_MOTOR_V_MAX_RPS, APP_DM_MOTOR_T_MAX_NM, APP_DM_POS_OFFSET_ID1 },   /* 槽位 0 = ID1 */
    { &can_dev_dm2, 0x02U, 0x12U, APP_DM_MOTOR_P_MAX_RAD, APP_DM_MOTOR_V_MAX_RPS, APP_DM_MOTOR_T_MAX_NM, APP_DM_POS_OFFSET_ID2 },   /* 槽位 1 = ID2 */
    { &can_dev_dm3, 0x03U, 0x13U, APP_DM_MOTOR_P_MAX_RAD, APP_DM_MOTOR_V_MAX_RPS, APP_DM_MOTOR_T_MAX_NM, APP_DM_POS_OFFSET_ID3 },   /* 槽位 2 = ID3 */
    { &can_dev_dm4, 0x04U, 0x14U, APP_DM_MOTOR_P_MAX_RAD, APP_DM_MOTOR_V_MAX_RPS, APP_DM_MOTOR_T_MAX_NM, APP_DM_POS_OFFSET_ID4 },   /* 槽位 3 = ID4 */
};

/* ==================== 2. DM 电机（达妙）协议 ====================
 * 协议格式见 app_can.h 第 2 节（经典 CAN、标准帧 8 字节）。
 * CAN ID 超出 11 位标准帧范围（>0x7FF）时直接不下发。
 * 反馈帧由接收回调按 Master ID / D[0] 低 4 位分发到 app_dm_motor[] 对应槽位。
 * ============================================================ */

/* ---------- 内部工具 ---------- */
/**
  * @brief          float -> 无符号定点（达妙官方 MIT 线性映射，超出范围时先限幅）
  *                 u = (x - x_min) / (x_max - x_min) * (2^bits - 1)
  *                 用于 Position(16) / Velocity(12) / Torque(12) / Kp(12) / Kd(12)。
  *                 注意：p/v/t 的物理量 0 对应量程中点，不是码值 0
  *                 （例如 t_ff = 0 N·m 编码为 0x7FF；全 0 帧 = -T_MAX 满负力矩）。
  * @param[in]      x:     待转换的浮点值
  * @param[in]      x_min: 范围最小值
  * @param[in]      x_max: 范围最大值
  * @param[in]      bits:  目标位数（16 / 12）
  * @retval         无符号定点值（0 ~ 2^bits-1）
  */
static uint16_t app_dm_float_to_uint(float x, float x_min, float x_max, uint8_t bits)
{
  float span;
  uint32_t max_int;

  /* 本协议只用 16/12 位；其它位数不支持（bits >= 32 左移是未定义行为） */
  if ((bits == 0U) || (bits > 16U))
    return 0U;

  /* NaN 先归 0：NaN 与任何数比较都为假，若直接限幅会落到 x_min，
   * 对 p/t 就是满负命令（与本次"全 0 帧变满负力矩"同类的危险默认值）。
   * 然后再限幅；注意 x_min/x_max 必须成对有效。 */
  if (x != x)
    x = 0.0f;
  if (x < x_min)
    x = x_min;
  else if (x > x_max)
    x = x_max;

  span = x_max - x_min;
  if (span <= 0.0f)
    return 0U;

  max_int = ((uint32_t)1U << bits) - 1U;
  return (uint16_t)((x - x_min) * (float)max_int / span);
}

/**
  * @brief          无符号定点 -> float（达妙官方 MIT 映射的逆运算）
  *                 x = x_min + u / (2^bits - 1) * (x_max - x_min)
  *                 用于反馈帧的 Position(16) / Velocity(12) / Torque(12) 解码：
  *                 码值 0 对应 x_min（不是 0），码值中点对应物理量 0。
  * @param[in]      code:  原始定点码值（0 ~ 2^bits-1）
  * @param[in]      x_min: 量程下限（如 -P_MAX / -V_MAX / -T_MAX）
  * @param[in]      x_max: 量程上限（如 +P_MAX / +V_MAX / +T_MAX）
  * @param[in]      bits:  原始位数（16 / 12）
  * @retval         浮点值
  */
static float app_dm_uint_to_float(uint16_t code, float x_min, float x_max, uint8_t bits)
{
  float max_int;

  if ((bits == 0U) || (bits > 16U))
    return 0.0f;

  if (!(x_max > x_min))     /* 量程非法（含 NaN）时无法映射 */
    return 0.0f;

  max_int = (float)(((uint32_t)1U << bits) - 1U);

  /* 取码值所代表量化区间的中心（+0.5 个码值）。
   * 电机侧编码是截断：真值 0 落到中点下方那一个码（pos 0x7FFF、vel/t 0x7FF）。
   * 若直接按码值线性映射，结果会固定低半个 LSB —— 实测四台 DM8009P 静止时
   * vel_int 恒为 2047（2 秒内 min=max=mean=2047，无任何抖动），解出
   * −0.010990 rad/s = −0.5 LSB。加半个码值后 2047 恰好解成 0.0，
   * 位置（32767 → 0.0）与转矩（2047 → 0.0）同理。
   * 注：量程两端会各外移半个 LSB，那是该码值区间中心的正确位置，不是误差。 */
  return x_min + ((float)code + 0.5f) * (x_max - x_min) / max_int;
}

/**
  * @brief          把 float 按协议（低位在前）写进 4 字节
  * @param[out]     dst:   目标缓冲（4 字节）
  * @param[in]      value: 待写入的浮点数
  * @retval         none
  */
static void app_dm_put_float_le(uint8_t *dst, float value)
{
  union
  {
    float   f;
    uint8_t b[4];
  } u;

  u.f = value;
  dst[0] = u.b[0];
  dst[1] = u.b[1];
  dst[2] = u.b[2];
  dst[3] = u.b[3];
}

/* DM 发送失败计数：HAL_FDCAN_AddMessageToTxFifoQ 在 Tx FIFO 满 / 总线未启动时
 * 会返回 HAL_ERROR 并静默丢帧（原代码不检查返回值）；这里累计次数供调试观察，
 * 例如 1 kHz 控制 4 台电机时若该值持续增长，说明总线负载过高或总线未启动。 */
volatile uint32_t app_dm_tx_error_cnt = 0U;

/**
  * @brief          发送一帧 DM 数据（内部函数）
  * @param[in]      motor: 电机配置（用 motor->hfdcan 发送）
  * @param[in]      id:    发送用的标准帧 ID
  * @param[in]      data:  8 字节数据
  * @retval         none
  */
static void app_dm_send(dm_motor_t *motor, uint16_t id, const uint8_t *data)
{
  FDCAN_TxHeaderTypeDef tx_header;

  /* 标准帧 ID 只有 11 位；CAN ID 超出范围时不下发 */
  if (id > 0x7FFU)
    return;

  tx_header.Identifier = id;
  tx_header.IdType = FDCAN_STANDARD_ID;
  tx_header.TxFrameType = FDCAN_DATA_FRAME;
  tx_header.DataLength = FDCAN_DLC_BYTES_8;
  tx_header.ErrorStateIndicator = FDCAN_ESI_ACTIVE;
  tx_header.BitRateSwitch = FDCAN_BRS_OFF;
  tx_header.FDFormat = FDCAN_CLASSIC_CAN;
  tx_header.TxEventFifoControl = FDCAN_NO_TX_EVENTS;
  tx_header.MessageMarker = 0;

  if (HAL_FDCAN_AddMessageToTxFifoQ(motor->hfdcan, &tx_header, data) != HAL_OK)
    app_dm_tx_error_cnt++;
}

/**
  * @brief          解包 DM 反馈帧（内部函数，接收回调用）
  * @param[in,out]  motor: 电机配置（反馈写进 motor->measure）
  * @param[in]      data:  反馈帧 8 字节数据
  * @retval         none
  */
static void app_dm_decode(dm_motor_t *motor, const uint8_t *data)
{
  dm_motor_measure_t *m = &motor->measure;
  uint8_t id_err = data[0];
  uint16_t pos_bits;
  uint16_t vel_bits;
  uint16_t tor_bits;

  /* D[0] 低 4 位 = 控制器 ID，高 4 位 = 状态码（不是"故障码"）：
   *   0x0 = 失能（正常态，非故障）
   *   0x1 = 已使能、无故障（正常态，不是过压！）
   *   0x8 = 过压 / 0x9 = 欠压 / 0xA = 过流 / 0xB = MOS 过温 /
   *   0xC = 线圈过温 / 0xD = 通讯丢失 / 0xE = 过载
   * 这里保留原始值，判定交给上层（见 app_can.h 的 APP_DM_STATUS_* 宏）。 */
  m->id = (uint8_t)(id_err & 0x0FU);
  m->error = (uint8_t)(id_err >> 4);

  pos_bits = (uint16_t)(((uint16_t)data[1] << 8) | data[2]);
  vel_bits = (uint16_t)(((uint16_t)data[3] << 4) | (data[4] >> 4));
  tor_bits = (uint16_t)((((uint16_t)data[4] & 0x0FU) << 8) | data[5]);

  m->pos_int = pos_bits;
  m->vel_int = vel_bits;
  m->tor_int = tor_bits;

  /* 达妙官方 MIT 映射：反馈帧 POS/VEL/T 与发送侧同为"无符号偏移定点"，
   * x = x_min + u/(2^bits-1)*(x_max-x_min)。不要再做补码符号扩展。
   * 电机的"零"落在两个码值中间（pos 在 0x7FFF/0x8000 之间、vel/t 在 0x7FF/0x800
   * 之间），而编码是截断——所以静止时实际上报的是下半格的 0x7FFF / 0x7FF。
   * app_dm_uint_to_float() 取码值区间中心（+0.5 码值），使这些码值精确解成 0，
   * 不再残留 −0.5 LSB 的固定偏置。 */
  /* m->pos 是"标定后"的关节角：协议解出的原始位置再叠加本槽位的初始偏移量。
   * m->pos_int 保持原始码值不变，需要看未标定位置时用它。
   * 注意：偏移只作用在反馈侧。现在 MIT 指令的 p_des 固定为 0 且 kp=0，不受影响；
   *       以后若启用位置控制，p_des 必须用同一个坐标系（编码前也叠加该偏移）。 */
  m->pos = app_dm_uint_to_float(pos_bits, motor->p_min, motor->p_max, 16U)
         + motor->pos_offset_rad;
  m->vel = app_dm_uint_to_float(vel_bits, motor->v_min, motor->v_max, 12U);
  m->tor = app_dm_uint_to_float(tor_bits, motor->t_min, motor->t_max, 12U);

  m->t_mos = (float)data[6];
  m->t_rotor = (float)data[7];
  m->rx_cnt++;
  m->updated = 1U;
}

/* ---------- 对外接口 ---------- */
/**
  * @brief          初始化一台 DM 电机（填默认映射范围、绑定总线与 ID）
  * @param[in,out]  motor:  电机配置指针
  * @param[in]      hfdcan: 挂载的 FDCAN 句柄
  * @param[in]      can_id: 电机 CAN ID（0 = 不使用该槽位）
  * @param[in]      mst_id: 反馈帧 ID（Master ID，默认 0）
  * @retval         none
  */
void app_dm_motor_init(dm_motor_t *motor, FDCAN_HandleTypeDef *hfdcan,
                       uint16_t can_id, uint16_t mst_id)
{
  dm_motor_measure_t *m;

  if (motor == NULL)
    return;

  motor->hfdcan = hfdcan;
  /* 标准帧 ID 只有 11 位：非法 CAN ID 直接当作未使用槽位
   * （避免 uint16 回绕成一个"合法"但错误的 ID） */
  motor->can_id = (can_id <= 0x7FFU) ? can_id : 0U;
  motor->mst_id = mst_id;

  /* 量程全部来自 app_can.h 的 APP_DM_MOTOR_* 宏（与配置表同源，不会再各说各话） */
  motor->p_min = APP_DM_MOTOR_P_MIN_RAD;
  motor->p_max = APP_DM_MOTOR_P_MAX_RAD;
  motor->v_min = APP_DM_MOTOR_V_MIN_RPS;
  motor->v_max = APP_DM_MOTOR_V_MAX_RPS;
  motor->t_min = APP_DM_MOTOR_T_MIN_NM;
  motor->t_max = APP_DM_MOTOR_T_MAX_NM;
  motor->kp_min = APP_DM_MOTOR_KP_MIN;
  motor->kp_max = APP_DM_MOTOR_KP_MAX;
  motor->kd_min = APP_DM_MOTOR_KD_MIN;
  motor->kd_max = APP_DM_MOTOR_KD_MAX;
  /* 位置初始偏移默认 0；按配置表初始化时由 app_dm_motor_init_all() 载入 */
  motor->pos_offset_rad = 0.0f;

  m = &motor->measure;
  m->pos = 0.0f;
  m->vel = 0.0f;
  m->tor = 0.0f;
  m->t_mos = 0.0f;
  m->t_rotor = 0.0f;
  m->pos_int = 0U;
  m->vel_int = 0U;
  m->tor_int = 0U;
  m->id = 0U;
  m->error = 0U;
  m->rx_cnt = 0U;
  m->updated = 0U;
}

/**
  * @brief          按默认配置表初始化全部 DM 电机（设备层初始化）
  *                 = 逐台 app_dm_motor_init() + 设置 ±p_max / ±v_max / ±t_max 映射量程
  * @retval         none
  * @note           总线来自配置表每行的 dev（同 DJI 的 can_dev_*），不再由参数传入。
  *                 只做"注册 + 量程"；是否使能、什么时候使能由调用方决定。
  *                 dev 或 dev->hcan 为空时该槽位按未绑定处理（发送侧会检查 hfdcan）。
  */
void app_dm_motor_init_all(void)
{
  uint32_t i;

  for (i = 0U; i < APP_DM_MOTOR_CNT; i++)
  {
    const can_tx_device_t *dev = app_dm_motor_cfg[i].dev;
    FDCAN_HandleTypeDef *hfdcan = (dev != NULL) ? dev->hcan : NULL;

    app_dm_motor_init(&app_dm_motor[i], hfdcan,
                      app_dm_motor_cfg[i].can_id, app_dm_motor_cfg[i].mst_id);

    /* 编码/解码都用 p_min~p_max、v_min~v_max、t_min~t_max 这条区间。
     * 本工程量程上下限对称，下限取 -上限。 */
    app_dm_motor[i].p_max = app_dm_motor_cfg[i].p_max;
    app_dm_motor[i].p_min = -app_dm_motor_cfg[i].p_max;
    app_dm_motor[i].v_max = app_dm_motor_cfg[i].v_max;
    app_dm_motor[i].v_min = -app_dm_motor_cfg[i].v_max;
    app_dm_motor[i].t_max = app_dm_motor_cfg[i].t_max;
    app_dm_motor[i].t_min = -app_dm_motor_cfg[i].t_max;

    /* 位置初始偏移量（关节零点标定），解码时叠加到 m->pos 上 */
    app_dm_motor[i].pos_offset_rad = app_dm_motor_cfg[i].pos_offset_rad;
  }
}

/**
  * @brief          使能 DM 电机（数据 0xFF...FF,0xFC，帧 ID = CAN ID + mode）
  * @param[in]      motor: 电机配置指针
  * @param[in]      mode:  目标模式 APP_DM_MODE_MIT / APP_DM_MODE_POS_VEL
  * @retval         none
  */
void app_dm_enable(dm_motor_t *motor, uint16_t mode)
{
  uint8_t data[8];
  uint8_t i;

  if ((motor == NULL) || (motor->hfdcan == NULL) || (motor->can_id == 0U))
    return;

  for (i = 0U; i < 7U; i++)
    data[i] = 0xFFU;
  data[7] = 0xFCU;

  app_dm_send(motor, (uint16_t)(motor->can_id + mode), data);
}

/**
  * @brief          失能 DM 电机（数据 0xFF...FF,0xFD，帧 ID = CAN ID + mode）
  * @param[in]      motor: 电机配置指针
  * @param[in]      mode:  目标模式 APP_DM_MODE_MIT / APP_DM_MODE_POS_VEL
  * @retval         none
  */
void app_dm_disable(dm_motor_t *motor, uint16_t mode)
{
  uint8_t data[8];
  uint8_t i;

  if ((motor == NULL) || (motor->hfdcan == NULL) || (motor->can_id == 0U))
    return;

  for (i = 0U; i < 7U; i++)
    data[i] = 0xFFU;
  data[7] = 0xFDU;

  app_dm_send(motor, (uint16_t)(motor->can_id + mode), data);
}

/**
  * @brief          清除 DM 电机故障（数据 0xFF...FF,0xFB，帧 ID = CAN ID + mode）
  *                 过压/欠压/过流/过温等故障触发后电机会退出使能并锁存故障，
  *                 需要先清故障再重新使能才能恢复。注意：必须在故障条件已消除、
  *                 且机构已可靠支撑/托住之后再调用，否则会立刻再次故障。
  * @param[in]      motor: 电机配置指针
  * @param[in]      mode:  目标模式 APP_DM_MODE_MIT / APP_DM_MODE_POS_VEL
  * @retval         none
  */
void app_dm_clear_error(dm_motor_t *motor, uint16_t mode)
{
  uint8_t data[8];
  uint8_t i;

  if ((motor == NULL) || (motor->hfdcan == NULL) || (motor->can_id == 0U))
    return;

  for (i = 0U; i < 7U; i++)
    data[i] = 0xFFU;
  data[7] = 0xFBU;

  app_dm_send(motor, (uint16_t)(motor->can_id + mode), data);
}

/**
  * @brief          保存 DM 电机当前机械位置为新的零点（数据 0xFF...FF,0xFE，帧 ID = 电机 CAN ID）
  *
  *                 电机把"收到该帧时所在的位置"写成新的机械零点并保存，断电后保持；
  *                 之后上报的 pos 就以这个位置为 0。用于关节零位标定。
  *
  * @param[in]      motor: 电机配置指针
  * @retval         none
  *
  * @note           1) 不需要选择控制模式：使能/失能/清故障/保存零点这类特殊命令由
  *                    载荷末字节（0xFC/0xFD/0xFB/0xFE）标识，帧 ID 直接用电机基 ID；
  *                    模式偏移（+0x100 等）只用于普通控制帧，见 app_dm_cmd_pos_vel()。
  *                 2) 只在电机静止、机构停在期望的零点姿态时调用；运动中调用会把
  *                    随机位置写成零点，之后整个关节角映射就都是错的。
  *                 3) 该命令会写电机内部 flash，有擦写寿命：不要放进周期任务里，
  *                    标定时手动调用一次即可。
  *                 4) 保存成功后，APP_DM_POS_OFFSET_IDx 这几个软件偏移量需要重新
  *                    标定（旧值会把关节角再偏一次）。
  *                 5) 命令发出后至少留 100 ms 再发后续指令，避免电机来不及处理。
  */
void app_dm_save_zero(dm_motor_t *motor)
{
  uint8_t data[8];
  uint8_t i;

  if ((motor == NULL) || (motor->hfdcan == NULL) || (motor->can_id == 0U))
    return;

  for (i = 0U; i < 7U; i++)
    data[i] = 0xFFU;
  data[7] = 0xFEU;

  app_dm_send(motor, motor->can_id, data);
}

/**
  * @brief          MIT 模式控制（帧 ID = CAN ID）
  * @param[in]      motor: 电机配置指针
  * @param[in]      p_des: 位置给定（rad，按 motor->p_min ~ motor->p_max 线性映射）
  * @param[in]      v_des: 速度给定（rad/s，按 motor->v_min ~ motor->v_max 映射）
  * @param[in]      kp:    位置比例系数（0 ~ 500）
  * @param[in]      kd:    位置微分系数（0 ~ 5）
  * @param[in]      t_ff:  转矩前馈（N·m，按 motor->t_min ~ motor->t_max 映射）
  * @retval         none
  * @note           物理量 0 对应量程中点码值：p_des=0 -> 0x7FFF、v_des=0 -> 0x7FF、
  *                 t_ff=0 -> 0x7FF。因此"全 0 参数"调用本函数是合法的零力矩指令
  *                 （发出的是 7F FF 7F F0 00 00 07 FF，不是 8 字节全 0）。
  */
void app_dm_cmd_mit(dm_motor_t *motor, float p_des, float v_des, float kp, float kd, float t_ff)
{
  uint8_t  data[8];
  uint16_t kp_int;
  uint16_t kd_int;
  uint16_t p_bits;
  uint16_t v_bits;
  uint16_t t_bits;

  if ((motor == NULL) || (motor->hfdcan == NULL) || (motor->can_id == 0U))
    return;

  /* 达妙官方 MIT 映射（无符号偏移定点）：
   *   u = (x - x_min) / (x_max - x_min) * (2^bits - 1)
   * 物理量 0 对应量程中点，不是码值 0：
   *   p=0 -> 0x7FFF、v=0 -> 0x7FF、t=0 -> 0x7FF（量程见 APP_DM_MOTOR_* 宏，
   *   必须与电机寄存器 PMAX/VMAX/TMAX 一致，否则指令会被按比例放大/缩小）
   * 反过来说，8 字节全 0 的帧是 p_min / v_min / t_min（满负力矩），不是零力矩！
   * Kp/Kd 是 0~500 / 0~5 的无符号定点，0 就是 0。 */
  p_bits = app_dm_float_to_uint(p_des, motor->p_min, motor->p_max, 16U);
  v_bits = app_dm_float_to_uint(v_des, motor->v_min, motor->v_max, 12U);
  t_bits = app_dm_float_to_uint(t_ff, motor->t_min, motor->t_max, 12U);
  kp_int = app_dm_float_to_uint(kp, motor->kp_min, motor->kp_max, 12U);
  kd_int = app_dm_float_to_uint(kd, motor->kd_min, motor->kd_max, 12U);

  data[0] = (uint8_t)(p_bits >> 8);
  data[1] = (uint8_t)(p_bits & 0xFFU);
  data[2] = (uint8_t)(v_bits >> 4);
  data[3] = (uint8_t)(((v_bits & 0x0FU) << 4) | (kp_int >> 8));
  data[4] = (uint8_t)(kp_int & 0xFFU);
  data[5] = (uint8_t)(kd_int >> 4);
  data[6] = (uint8_t)(((kd_int & 0x0FU) << 4) | (t_bits >> 8));
  data[7] = (uint8_t)(t_bits & 0xFFU);

  app_dm_send(motor, motor->can_id, data);
}

/**
  * @brief          位置速度模式控制（帧 ID = 0x100 + CAN ID）
  * @param[in]      motor: 电机配置指针
  * @param[in]      p_des: 位置给定（rad）
  * @param[in]      v_des: 速度给定（rad/s）
  * @retval         none
  */
void app_dm_cmd_pos_vel(dm_motor_t *motor, float p_des, float v_des)
{
  uint8_t data[8];

  if ((motor == NULL) || (motor->hfdcan == NULL) || (motor->can_id == 0U))
    return;

  app_dm_put_float_le(&data[0], p_des);
  app_dm_put_float_le(&data[4], v_des);

  app_dm_send(motor, (uint16_t)(motor->can_id + APP_DM_MODE_POS_VEL), data);
}

/**
  * @brief          读取 DM 电机反馈数据（只读指针）
  * @param[in]      motor: 电机配置指针
  * @retval         反馈数据指针；motor 为 NULL 时返回 NULL
  */
const dm_motor_measure_t *app_dm_get_measure(const dm_motor_t *motor)
{
  return (motor == NULL) ? NULL : &motor->measure;
}

/* ==================== 3. 中断回调 ====================
 * 同时接管 HAL 的两个接收回调（收到帧自动触发）：
 *   HAL_FDCAN_RxFifo0Callback —— 滤波器挂 FIFO0 时进这里
 *   HAL_FDCAN_RxFifo1Callback —— 滤波器挂 FIFO1 时进这里
 * 两者都转给 can_rx_handler() 统一解包，因此选哪个 FIFO 都能收数。
 * ==================================================== */
/**
  * @brief          解包电机反馈帧（把 8 字节原始数据解析到 motor_measure_t）
  * @param[in]      ptr:  电机数据缓存指针
  * @param[in]      data: CAN 接收到的 8 字节原始数据
  * @retval         none
  */
void get_motor_measure(motor_measure_t *ptr, const uint8_t *data)
{
  ptr->last_ecd = ptr->ecd;
  ptr->ecd = (uint16_t)(data[0] << 8 | data[1]);
  ptr->speed_rpm = (uint16_t)(data[2] << 8 | data[3]);
  ptr->given_current = (uint16_t)(data[4] << 8 | data[5]);
  ptr->temperate = data[6];
  ptr->error = data[7];
}

/**
  * @brief          FDCAN 接收处理（内部函数，FIFO0 / FIFO1 回调共用）
  * @param[in]      hfdcan: 触发中断的 FDCAN 句柄（FDCAN1 / FDCAN2）
  * @param[in]      fifo:   收到帧的接收 FIFO（FDCAN_RX_FIFO0 / FDCAN_RX_FIFO1）
  * @retval         none
  */
static void can_rx_handler(FDCAN_HandleTypeDef *hfdcan, uint32_t fifo)
{
  FDCAN_RxHeaderTypeDef rx_header;
  /* HAL 按 DLC 拷贝数据，FD 帧最多 64 字节，缓冲区必须按最大值开，
   * 否则总线上一旦出现 FD 帧就会写穿栈（本模块只解包 8 字节帧） */
  uint8_t rx_data[64];
  uint8_t bus;
  uint8_t index;
  uint8_t i;
  uint8_t match;
  dm_motor_t *dm;

  /* 判断触发中断的是 FDCAN1 / FDCAN2 / FDCAN3，用于选择对应的反馈缓存区 */
  if (hfdcan->Instance == FDCAN1)
    bus = APP_CAN1;
  else if (hfdcan->Instance == FDCAN2)
    bus = APP_CAN2;
  else if (hfdcan->Instance == FDCAN3)
    bus = APP_CAN3;   /* 本项目扩展：DM 关节电机在 FDCAN3 */
  else
    return;  /* 本模块只接管 FDCAN1 / FDCAN2 / FDCAN3 */

  /* 把该 FIFO 里已经排队的帧一次读空：
   * H7 FDCAN 的 RF0N / RF1N 是"又写入一帧"的事件标志（不像 F4 bxCAN 的 FMP0 是电平），
   * 每次中断只读 1 帧的话，中断被延迟期间攒下的帧可能一直排不空。 */
  while (HAL_FDCAN_GetRxFifoFillLevel(hfdcan, fifo) > 0U)
  {
    if (HAL_FDCAN_GetRxMessage(hfdcan, fifo, &rx_header, rx_data) != HAL_OK)
      break;

    /* 只处理标准帧、数据帧、8 字节负载（DJI 用经典帧；DM 电机经典/FD 帧都可以） */
    if (rx_header.IdType != FDCAN_STANDARD_ID)
      continue;
    if (rx_header.RxFrameType != FDCAN_DATA_FRAME)
      continue;
    if (rx_header.DataLength != FDCAN_DLC_BYTES_8)
      continue;

    /* 1) DJI 电机反馈：经典帧 + ID 0x201~0x208（槽位 = ID - 0x201）。
     *    先做范围判断再相减，避免小 ID 减出下溢后被截断成 0~7 误写电机槽。 */
    if ((rx_header.FDFormat == FDCAN_CLASSIC_CAN) &&
        (rx_header.Identifier >= CAN_3508_M1_ID) &&
        (rx_header.Identifier <= (CAN_3508_M1_ID + 7U)))
    {
      index = (uint8_t)(rx_header.Identifier - CAN_3508_M1_ID);
      get_motor_measure(&app_can_motor[bus][index], rx_data);
      continue;
    }

    /* 2) DM（达妙）电机反馈：帧 ID = Master ID（MST_ID）；mst_id == 0 时
     *    按 D[0] 低 4 位 == CAN ID 低 4 位匹配（默认 Master ID = 0 的用法）。 */
    for (i = 0U; i < APP_DM_MOTOR_NUM; i++)
    {
      dm = &app_dm_motor[i];
      if ((dm->can_id == 0U) || (dm->hfdcan != hfdcan))
        continue;

      match = 0U;

      /* 判据一：帧 ID 等于配置表里的 MST_ID（电机已把 Master ID 配成 0x11~0x14） */
      if ((dm->mst_id != 0U) && (dm->mst_id == rx_header.Identifier))
      {
        match = 1U;
      }
      /* 判据二：电机 Master ID 仍是出厂默认 0 —— 反馈帧 ID 为 0，
       * 此时用 D[0] 低 4 位（控制器 ID）匹配槽位。
       *
       * 注意这里**不再要求 mst_id == 0**。现场很常见的情况是：配置表写了
       * MST_ID = 0x11~0x14，但那台电机的 Master ID 从来没配过、反馈仍发 ID 0。
       * 若只在 mst_id == 0 时才走这条备用规则，这类电机就永远匹配不上，
       * 表现为"这一路一帧反馈都收不到"，而别的电机（Master ID 已配）正常。
       *
       * 前提：同一总线上各电机的 can_id 低 4 位互不相同（本工程 0x01~0x04 满足）。 */
      else if ((rx_header.Identifier == 0U) &&
               ((rx_data[0] & 0x0FU) == (dm->can_id & 0x0FU)))
      {
        match = 1U;
      }

      if (match != 0U)
      {
        app_dm_decode(dm, rx_data);
        break;
      }
    }
  }
}

/**
  * @brief          HAL FDCAN 接收 FIFO0 中断回调（滤波器挂 FIFO0 时触发）
  * @param[in]      hfdcan:     触发中断的 FDCAN 句柄（FDCAN1 / FDCAN2）
  * @param[in]      RxFifo0ITs: FIFO0 中断源标志
  * @retval         none
  */
void HAL_FDCAN_RxFifo0Callback(FDCAN_HandleTypeDef *hfdcan, uint32_t RxFifo0ITs)
{
  /* 只处理"Rx FIFO0 收到新帧"这一中断源 */
  if ((RxFifo0ITs & FDCAN_IT_RX_FIFO0_NEW_MESSAGE) == 0U)
    return;

  can_rx_handler(hfdcan, FDCAN_RX_FIFO0);
}

/**
  * @brief          HAL FDCAN 接收 FIFO1 中断回调（滤波器挂 FIFO1 时触发）
  * @param[in]      hfdcan:     触发中断的 FDCAN 句柄（FDCAN1 / FDCAN2）
  * @param[in]      RxFifo1ITs: FIFO1 中断源标志
  * @retval         none
  */
void HAL_FDCAN_RxFifo1Callback(FDCAN_HandleTypeDef *hfdcan, uint32_t RxFifo1ITs)
{
  /* 只处理"Rx FIFO1 收到新帧"这一中断源 */
  if ((RxFifo1ITs & FDCAN_IT_RX_FIFO1_NEW_MESSAGE) == 0U)
    return;

  can_rx_handler(hfdcan, FDCAN_RX_FIFO1);
}

/* ==================== 4. 初始化：滤波器配置 ====================
 * 内部自动完成：配置滤波器 -> （首次）配置全局滤波 -> 启动总线 ->
 *               同时开启 FIFO0 / FIFO1 新帧中断。
 * 滤波器配置结构体由调用方创建，can_filter_std() 填充，见文件头说明。
 * ============================================================ */
/**
  * @brief          生成标准帧滤波器配置（填充外部创建的结构体，不创建）
  * @param[out]     filter: 外部创建的滤波器配置结构体指针
  * @param[in]      id:    期望接收的标准帧 ID（如 0x201）
  * @param[in]      mask:  掩码，位为 1 表示"必须匹配该位"，位为 0 表示"该位不关心"
  * @param[in]      bank:  dji 版风格的滤波器编号（CAN1 用 0~13，CAN2 用 14~27）；
  *                        写进 FDCAN 的其实是实例内序号，CAN1 原样使用，
  *                        CAN2 的大于等于 14 的编号由 app_can2_filter_init 折算
  * @param[in]      fifo:  命中帧送进哪个接收 FIFO（APP_CAN_FIFO0 / APP_CAN_FIFO1）
  * @retval         none
  */
void can_filter_std(FDCAN_FilterTypeDef *filter, uint32_t id, uint32_t mask,
                    uint32_t bank, app_can_fifo_e fifo)
{
  filter->IdType = FDCAN_STANDARD_ID;              /* 11 位标准帧 */
  filter->FilterIndex = bank;                      /* 实例内滤波器序号 */
  filter->FilterType = FDCAN_FILTER_MASK;          /* 掩码模式：FilterID1 = ID, FilterID2 = 掩码 */
  /* FIFO 分配由调用方显式指定，不再写死 FIFO0 */
  filter->FilterConfig = (fifo == APP_CAN_FIFO1) ? FDCAN_FILTER_TO_RXFIFO1
                                                 : FDCAN_FILTER_TO_RXFIFO0;
  filter->FilterID1 = id & 0x7FFU;
  filter->FilterID2 = mask & 0x7FFU;
  filter->RxBufferIndex = 0;                       /* 仅 Rx Buffer 模式使用，这里清零 */
  filter->IsCalibrationMsg = 0;                    /* 仅 Rx Buffer 模式使用，这里清零 */
}

/**
  * @brief          配置一个 FDCAN 实例的滤波器并启动它（内部函数）
  * @param[in]      hfdcan:           目标 FDCAN 句柄
  * @param[in]      filter:           已填充的滤波器配置指针
  * @param[in]      dji_bank_offset:  dji 版 Bank 编号到实例内序号的偏移
  *                                   （CAN1 为 0，CAN2 为 14，FDCAN3 为 0）
  * @retval         none
  */
static void can_filter_init_one(FDCAN_HandleTypeDef *hfdcan, FDCAN_FilterTypeDef *filter,
                                uint32_t dji_bank_offset)
{
  uint32_t index = filter->FilterIndex;

  /* dji 版 Bank 编号 -> FDCAN 实例内序号（CAN2 的 14~27 折算成 0~13） */
  if (index >= dji_bank_offset)
    index -= dji_bank_offset;

  /* 序号越界时直接放弃配置：FDCAN 的滤波器列表紧挨着接收/发送缓冲区，
   * 越界写会踩坏消息 RAM，比"收不到帧"危险得多 */
  if (index >= hfdcan->Init.StdFiltersNbr)
    return;

  filter->FilterIndex = index;

  /* HAL_FDCAN_ConfigFilter() 允许在 READY 或 BUSY 状态调用，所以同一实例的
   * 第二个及之后的滤波器（bank 不同）在总线启动后仍能配进来 */
  HAL_FDCAN_ConfigFilter(hfdcan, filter);

  /* 全局滤波和 Start 只能在 READY 状态调用（HAL 限制）：首次调用 init 时做一次，
   * 之后再调用本函数时总线已经启动，跳过即可。
   * 不匹配的帧直接丢弃，与 dji 版 bxCAN 的默认行为一致。
   * 注意 FDCAN 复位后默认是把不匹配的标准帧也收进 FIFO0（GFC.ANFS = 00），
   * 不配置全局滤波的话，总线上所有标准帧都会混进接收回调。 */
  if (hfdcan->State == HAL_FDCAN_STATE_READY)
  {
    HAL_FDCAN_ConfigGlobalFilter(hfdcan, FDCAN_REJECT, FDCAN_REJECT,
                                 FDCAN_REJECT_REMOTE, FDCAN_REJECT_REMOTE);

    HAL_FDCAN_Start(hfdcan);
  }

  /* FIFO0 / FIFO1 新帧中断都打开：滤波器挂哪个 FIFO 都能进对应回调 */
  HAL_FDCAN_ActivateNotification(hfdcan,
      FDCAN_IT_RX_FIFO0_NEW_MESSAGE | FDCAN_IT_RX_FIFO1_NEW_MESSAGE, 0);
}

/**
  * @brief          (方案C) 配置并启动 FDCAN1
  * @param[in]      filter: 外部创建并填充好的滤波器配置指针
  * @retval         none
  */
void app_can1_filter_init(FDCAN_FilterTypeDef *filter)
{
  can_filter_init_one(&hfdcan1, filter, 0);
}

/**
  * @brief          (方案C) 配置并启动 FDCAN2
  * @param[in]      filter: 外部创建并填充好的滤波器配置指针
  * @retval         none
  */
void app_can2_filter_init(FDCAN_FilterTypeDef *filter)
{
  can_filter_init_one(&hfdcan2, filter, 14);
}

/**
  * @brief          【本项目扩展】配置并启动 FDCAN3（DM 关节电机所在总线）
  *                 FIFO0 / FIFO1 新帧中断都会打开，滤波器选哪个 FIFO 都能收数
  * @param[in]      filter: 外部创建并填充好的滤波器配置指针
  * @note           FDCAN3 不做 dji 版 Bank 偏移折算：bank 直接就是实例内序号。
  * @retval         none
  */
void app_can3_filter_init(FDCAN_FilterTypeDef *filter)
{
  can_filter_init_one(&hfdcan3, filter, 0);
}

/* ==================== 5. 功能函数 ==================== */

/* ---------- 解包函数（设备取数：返回指定总线上对应设备的电机数据，槽位 = ID - 0x201） ---------- */

/**
  * @brief          获取指定总线上 yaw 6020 电机的反馈数据
  * @param[in]      bus: APP_CAN1 / APP_CAN2
  * @retval         电机反馈数据指针（未收到帧时为全 0 数据）
  */
const motor_measure_t *get_yaw_gimbal_motor_measure_point(app_can_bus_e bus)
{
  return &app_can_motor[bus][APP_IDX_YAW];
}

/**
  * @brief          获取指定总线上 pitch 6020 电机的反馈数据
  * @param[in]      bus: APP_CAN1 / APP_CAN2
  * @retval         电机反馈数据指针（未收到帧时为全 0 数据）
  */
const motor_measure_t *get_pitch_gimbal_motor_measure_point(app_can_bus_e bus)
{
  return &app_can_motor[bus][APP_IDX_PIT];
}

/**
  * @brief          获取指定总线上拨盘 2006 电机的反馈数据
  * @param[in]      bus: APP_CAN1 / APP_CAN2
  * @retval         电机反馈数据指针（未收到帧时为全 0 数据）
  */
const motor_measure_t *get_trigger_motor_measure_point(app_can_bus_e bus)
{
  return &app_can_motor[bus][APP_IDX_TRIG];
}

/**
  * @brief          获取指定总线上底盘 3508 电机（0x201+i）的反馈数据
  * @param[in]      bus: APP_CAN1 / APP_CAN2
  * @param[in]      i:   电机号，范围 [0,3]
  * @retval         电机反馈数据指针（未收到帧时为全 0 数据）
  */
const motor_measure_t *get_chassis_motor_measure_point(app_can_bus_e bus, uint8_t i)
{
  return &app_can_motor[bus][APP_IDX_M1 + (i & 0x03)];
}

/**
  * @brief          获取指定总线上摩擦轮 3508 电机（0x201+i）的反馈数据
  * @param[in]      bus: APP_CAN1 / APP_CAN2
  * @param[in]      i:   电机号，范围 [0,3]
  * @retval         电机反馈数据指针（未收到帧时为全 0 数据）
  */
const motor_measure_t *get_friction_motor_measure_point(app_can_bus_e bus, uint8_t i)
{
  return &app_can_motor[bus][APP_IDX_M1 + (i & 0x03)];
}

/* ---------- 发送函数（按设备配置发送 8 字节经典 CAN 帧，供 app_can_cmd_* 调用） ---------- */

/**
  * @brief          按设备配置发送 8 字节数据（经典 CAN 帧）
  * @param[in]      dev:  设备配置指针
  * @param[in]      data: 待发送的 8 字节数据
  * @retval         none
  */
static void can_dev_send(can_tx_device_t *dev, uint8_t *data)
{
  FDCAN_TxHeaderTypeDef tx_header;

  tx_header.Identifier = dev->std_id;
  tx_header.IdType = FDCAN_STANDARD_ID;
  tx_header.TxFrameType = FDCAN_DATA_FRAME;
  tx_header.DataLength = FDCAN_DLC_BYTES_8;
  tx_header.ErrorStateIndicator = FDCAN_ESI_ACTIVE;
  tx_header.BitRateSwitch = FDCAN_BRS_OFF;    /* 经典帧，不做速率切换 */
  tx_header.FDFormat = FDCAN_CLASSIC_CAN;     /* DJI 电机/云台/拨盘只认经典帧 */
  tx_header.TxEventFifoControl = FDCAN_NO_TX_EVENTS;
  tx_header.MessageMarker = 0;

  /* 发送结果不检查、不记录（与 dji 原始版本一致；总线没启动/FIFO 满时该帧丢弃） */
  HAL_FDCAN_AddMessageToTxFifoQ(dev->hcan, &tx_header, data);
}

/**
  * @brief          (方案C) 按设备配置发送底盘四电机电流
  * @param[in]      dev: 设备配置指针, 电流范围 [-16384,16384]
  * @retval         none
  */
void app_can_cmd_chassis(can_tx_device_t *dev, int16_t m1, int16_t m2, int16_t m3, int16_t m4)
{
  uint8_t data[8];
  data[0] = m1 >> 8;
  data[1] = m1;
  data[2] = m2 >> 8;
  data[3] = m2;
  data[4] = m3 >> 8;
  data[5] = m3;
  data[6] = m4 >> 8;
  data[7] = m4;
  can_dev_send(dev, data);
}

/**
  * @brief          (方案C) 按设备配置发送 yaw 电流
  * @param[in]      dev: 设备配置指针, 电流范围 [-16384,16384]
  * @retval         none
  */
void app_can_cmd_yaw(can_tx_device_t *dev, int16_t yaw)
{
  uint8_t data[8] = {0};
  data[0] = yaw >> 8;
  data[1] = yaw;
  can_dev_send(dev, data);
}

/**
  * @brief          (方案C) 按设备配置发送 pitch 电流
  * @param[in]      dev: 设备配置指针, 电流范围 [-16384,16384]
  * @retval         none
  */
void app_can_cmd_pitch(can_tx_device_t *dev, int16_t pitch)
{
  uint8_t data[8] = {0};
  data[2] = pitch >> 8;
  data[3] = pitch;
  can_dev_send(dev, data);
}

/**
  * @brief          (方案C) 按设备配置发送摩擦轮 + 拨盘
  * @param[in]      dev:   设备配置指针
  * @param[in]      m1:    摩擦轮电机 1（3508），电流范围 [-16384,16384]
  * @param[in]      m2:    摩擦轮电机 2（3508），电流范围 [-16384,16384]
  * @param[in]      shoot: 拨盘电机；若为 M3508 电流范围 [-16384,16384]，若为 2006 则 [-10000,10000]
  * @retval         none
  */
void app_can_cmd_friction(can_tx_device_t *dev, int16_t m1, int16_t m2)
{
  uint8_t data[8] = {0};
  data[0] = m1 >> 8;
  data[1] = m1;
  data[2] = m2 >> 8;
  data[3] = m2;
  can_dev_send(dev, data);
}

void app_can_cmd_trigger(can_tx_device_t *dev, int16_t trigger)
{
  uint8_t data[8] = {0};
  data[4] = trigger >> 8;
  data[5] = trigger;
  can_dev_send(dev, data);
}
