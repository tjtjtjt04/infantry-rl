#ifndef LQR_H
#define LQR_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* ==========================================================================
 * 轮腿 LQR —— 运动控制器（Locomotion Controller）
 * ==========================================================================
 * 模型与推导见工作区两份文档：
 *   WBR_modeling.html  §4「状态空间模型」—— ẋ = A·x + B·u，A/B 的稀疏结构
 *   WBR_control.html   §3.1「运动控制器」—— 状态反馈 u = K·(x_d − x)、
 *                       K = R⁻¹BᵀP、Riccati 方程、K 的六项多项式拟合
 *
 * 数学形式（文档式 (3.1)(3.3)(3.5)）：
 *
 *     u = K(l_l, l_r) · (x_ref − x)
 *
 *     K(l_l,l_r) = K1 + K2·l_l + K3·l_l² + K4·l_r + K5·l_r² + K6·l_l·l_r
 *
 * K 是 4×10 矩阵，由 169 个腿长网格点（0.14~0.38 m）上的 LQR 解做最小二乘拟合
 * 得到，系数表由 tools/gen_lqr_gain.py 生成并直接写进 lqr.c。
 * 拟合精度：网格上最大绝对误差约 0.32 N·m/单位状态误差（相对 < 1%），
 * 与 K 元素幅值（约 35）相比可以忽略。
 *
 * --------------------------------------------------------------------------
 * 状态向量 x（10 维，顺序不可变；下标用下面的 lqr_state_index_t）
 * --------------------------------------------------------------------------
 *   idx  符号      含义                              单位
 *   0    s         机器人沿前进方向位移                m
 *   1    ds        上述位移的速度                      m/s
 *   2    phi       偏航角 yaw                          rad
 *   3    dphi      偏航角速度                          rad/s
 *   4    th_ll     左腿摆杆相对竖直方向的倾角          rad
 *   5    dth_ll    左腿摆杆角速度                      rad/s
 *   6    th_lr     右腿摆杆相对竖直方向的倾角          rad
 *   7    dth_lr    右腿摆杆角速度                      rad/s
 *   8    th_b      机体俯仰角 pitch                     rad
 *   9    dth_b     机体俯仰角速度                      rad/s
 *
 * 各量的现成来源（本模块不依赖它们，仅作接线参考）：
 *   s, ds     <- ODOM.s_signed_m / ODOM.v_body_mps        （见 imu_odom.h）
 *   phi,dphi  <- ODOM.psi_rad   / ODOM.omega_body_rps     （见 imu_odom.h）
 *   th_*,dth_ <- fivebar_dynamic_left/right.theta/.dtheta （见 fivebar.h）
 *   th_b,dth_b<- EKF.pitch_rad  / EKF.gyro[1]             （见 ekf.h）
 *   l_l, l_r  <- fivebar_dynamic_left/right.L0            （见 fivebar.h，单位 m）
 *
 * --------------------------------------------------------------------------
 * 控制向量 u（4 维，即本模块的 4 个输出）
 * --------------------------------------------------------------------------
 *   u1 = T_lw_l   左驱动轮转矩          N·m（轮-地，绕轮轴）
 *   u2 = T_lw_r   右驱动轮转矩          N·m
 *   u3 = T_bl_l   左腿轴转矩            N·m（机体-腿）
 *   u4 = T_bl_r   右腿轴转矩            N·m
 *
 * 这四个量是模型里的**广义力矩**，不含安装方向、减速比、电流环换算，也不做
 * 限幅——本模块只负责"该出多大力矩"，"这个力怎么下发给执行器、要不要饱和"
 * 全部留给上层：
 *   - 驱动轮转矩要变成 M3508 电流指令，由上层用 app_can_cmd_chassis() 下发，
 *     换算系数（kt、量程、限幅）属于执行器标定，不在本模块里；
 *   - 腿轴力矩 T_bl 与腿部控制器算出的支撑力 F 一起喂给 VMC
 *     （见 vmc.h，T_bl 即其中的 pitch_torque_Nm），映射成两个关节电机力矩。
 *
 * --------------------------------------------------------------------------
 * 关于腿长（不做区间限制）
 * --------------------------------------------------------------------------
 * K(l_l, l_r) 是低阶多项式，本身在整个实数域上有定义，因此本模块**不设**有效
 * 腿长区间：不夹端点、不外推保护，直接把实测腿长代进多项式。只做一条物理性
 * 检查——腿长必须有限且 > 0，否则说明 fivebar 这一拍没解算成功，该次计算失败。
 * 若日后发现远离拟合网格（0.14~0.38 m）时增益明显不合理，改
 * tools/gen_lqr_gain.py 里的网格范围重新生成系数表即可。
 *
 * --------------------------------------------------------------------------
 * 用法（每个控制周期）
 * --------------------------------------------------------------------------
 *     lqr_t lqr;                     // 调用方自己持有，可多套
 *     lqr_init(&lqr);                // 上电一次
 *
 *     lqr.x[LQR_IDX_S]         = ODOM.s_signed_m;
 *     lqr.x[LQR_IDX_DS]        = ODOM.v_body_mps;
 *     lqr.x[LQR_IDX_PHI]       = ODOM.psi_rad;
 *     lqr.x[LQR_IDX_DPHI]      = ODOM.omega_body_rps;
 *     lqr.x[LQR_IDX_TH_LL]     = fivebar_dynamic_left.theta;
 *     lqr.x[LQR_IDX_DTH_LL]    = fivebar_dynamic_left.dtheta;
 *     lqr.x[LQR_IDX_TH_LR]     = fivebar_dynamic_right.theta;
 *     lqr.x[LQR_IDX_DTH_LR]    = fivebar_dynamic_right.dtheta;
 *     lqr.x[LQR_IDX_TH_B]      = EKF.pitch_rad;
 *     lqr.x[LQR_IDX_DTH_B]     = EKF.gyro[1];
 *
 *     lqr.x_ref[...]           = 目标状态;   // 不用的维度保持 0
 *     lqr.leg_l_m              = fivebar_dynamic_left.L0;
 *     lqr.leg_r_m              = fivebar_dynamic_right.L0;
 *
 *     lqr_calc(&lqr);
 *     // 结果：lqr.T_lw_l / T_lw_r / T_bl_l / T_bl_r
 *     //       lqr.valid == 1 表示本次结果可信
 *
 * x_ref 的 s 分量注意：s 是"行进距离"，若要定速巡航，应把速度给到 ds 分量，
 * 并让 s 分量随实际位置一起推进（或干脆把 s 的参考取成当前 s，只跟踪速度）。
 * ========================================================================== */

/* 状态向量维数 = K 矩阵列数 */
#define LQR_STATE_COUNT (10u)

/* 控制向量维数 = K 矩阵行数 = 本模块输出个数 */
#define LQR_INPUT_COUNT (4u)

/* K 的多项式基项数：1, l_l, l_l², l_r, l_r², l_l·l_r（文档式 (3.5)） */
#define LQR_FIT_TERM_COUNT (6u)

/* 状态向量下标：给上层填 x[] / x_ref[] 用，避免硬编码数字 */
typedef enum
{
    LQR_IDX_S = 0,   /**< s     前进方向位移 (m) */
    LQR_IDX_DS,      /**< ds    (m/s) */
    LQR_IDX_PHI,     /**< phi   偏航角 (rad) */
    LQR_IDX_DPHI,    /**< dphi  (rad/s) */
    LQR_IDX_TH_LL,   /**< th_ll 左腿摆杆角 (rad) */
    LQR_IDX_DTH_LL,  /**< dth_ll (rad/s) */
    LQR_IDX_TH_LR,   /**< th_lr 右腿摆杆角 (rad) */
    LQR_IDX_DTH_LR,  /**< dth_lr (rad/s) */
    LQR_IDX_TH_B,    /**< th_b  机体俯仰角 (rad) */
    LQR_IDX_DTH_B    /**< dth_b (rad/s) */
} lqr_state_index_t;

/**
 * LQR 实例：输入段由上层每拍填写，输出段由 lqr_calc() 写入。
 * 输入输出放在同一个结构体里，调试时一次就能看全"给了什么、算出了什么"。
 */
typedef struct
{
    /* ---------- 输入（上层填） ---------- */
    float x[LQR_STATE_COUNT];      /**< 当前状态，序见 lqr_state_index_t */
    float x_ref[LQR_STATE_COUNT];  /**< 目标状态，同序同单位；不用的维度填 0 */
    float leg_l_m;                 /**< 左腿实测腿长 (m)，取 fivebar.L0 */
    float leg_r_m;                 /**< 右腿实测腿长 (m) */

    /* ---------- 输出（lqr_calc 写） ---------- */
    float T_lw_l;                  /**< 左驱动轮转矩 (N·m)，u1 */
    float T_lw_r;                  /**< 右驱动轮转矩 (N·m)，u2 */
    float T_bl_l;                  /**< 左腿轴转矩 (N·m)，u3，即 VMC 的 Tp */
    float T_bl_r;                  /**< 右腿轴转矩 (N·m)，u4 */
    uint8_t valid;                 /**< 1 = 本次结果有效；0 = 输入非法，输出已清零 */
} lqr_t;

/**
 * @brief 初始化：输入/输出全部清零。
 *
 * 上电后调用一次即可（重复调用等价于重新清零）。腿长清零后是 0，在第一次
 * lqr_calc() 真正填进实测腿长之前，计算会因"腿长必须 > 0"而返回 valid = 0、
 * 输出为 0——这是刻意的，避免用错误的腿长算出可观的力矩。
 *
 * @param lqr 待初始化的实例，不可为空；为空时本函数直接返回。
 */
void lqr_init(lqr_t *lqr);

/**
 * @brief 计算一次控制量 u = K(leg_l_m, leg_r_m)·(x_ref − x)。
 *
 * 结果写回 lqr->T_lw_l / T_lw_r / T_bl_l / T_bl_r，并置 lqr->valid。
 *
 * 失败语义（任一条成立即失败）：
 *   - lqr 为空指针；
 *   - x[] 或 x_ref[] 含 NaN / ±Inf；
 *   - leg_l_m 或 leg_r_m 非有限值，或 <= 0（fivebar 未解算成功）；
 *   - 拟合出的 K 或最终 u 出现非有限值（例如腿长极大导致多项式溢出）。
 * 失败时 4 个输出全部清零、valid = 0，绝不残留上一拍的结果。
 *
 * @param lqr 待计算的实例，由上层持有。
 */
void lqr_calc(lqr_t *lqr);

#ifdef __cplusplus
}
#endif

#endif /* LQR_H */
