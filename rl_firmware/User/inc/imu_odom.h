/**
 * @file    imu_odom.h
 * @brief   轮式里程计 EKF（6 状态）：IMU + 左右轮对地角速度 -> 世界位姿 / 车体速度 / 有符号里程
 *
 * ============================================================================
 * 公式来源：工程根目录《EKF里程计推导.md》（本文档中统一简称"文档 §x.y"）
 * ============================================================================
 *   §1.2  轮速合成      v_i = R_eff*ω_i,  v_w = (v_L+v_R)/2,  ω_w = (v_R-v_L)/B
 *   §1.3  前向加速度    a_x = [R_B<-I (a_imu - g_B)]_x
 *                       g_B = g*[-sinθ, cosθ*sinφ, cosθ*cosφ]（roll=φ, pitch=θ）
 *   §2    状态量        x = [x, y, ψ, v, ω, s] ∈ R^6
 *   §3.2  离散预测      中点法（ψ_m = ψ + ω·Δt/2）
 *   §3.3  雅可比 F
 *   §4.1  陀螺观测      z_g = ω_z,        H_g = e_ω,  R_g = σ_g²
 *   §4.2  轮速观测      z_v = v_w,        H_v = e_v,  R_v = (σ_L²+σ_R²)/4
 *   §4.3  轮速噪声      σ_i² = R_eff²σ_enc² + (k_rel·v_i)²
 *   §4.5  航向观测      z_ψ = ψ_EKF,      H_ψ = e_ψ,  R_ψ = σ_yaw²
 *   §5    过程噪声      Q = diag(σ_p², σ_p², σ_ψ², (σ_a·Δt)², σ_ω², σ_p²)
 *   §6    EKF 递推      预测 + 三路标量更新（协方差用 Joseph 形式）
 *   §7    输出          p, wrap(ψ), v_body, v_field, σ_p / σ_ψ / σ_v
 *
 * ============================================================================
 * 参数说明：文档只给了公式，没有给数值 —— "未列出参数先用注释占位"
 * ============================================================================
 * 本文件把参数全部做成 ODOM_* 宏，定义处逐条标 TODO。上实车前必须实测标定：
 *
 *   符号      含义                   宏                          当前来源
 *   --------  ---------------------  --------------------------  --------------
 *   R_eff     等效轮半径              ODOM_WHEEL_EFF_RADIUS_M     历史实测 70 mm
 *   B         轮距（横向，非轴距）    ODOM_TRACK_WIDTH_M          历史实测 442.89 mm
 *   σ_p       位置/里程过程噪声       ODOM_SIGMA_P                占位（TODO）
 *   σ_ψ       航向过程噪声            ODOM_SIGMA_PSI              占位（TODO）
 *   σ_ω       角速度过程噪声          ODOM_SIGMA_OMEGA            占位（TODO）
 *   σ_a       加计信道误差            ODOM_SIGMA_ACCEL            占位（TODO，0.5 m/s²）
 *   σ_g       陀螺噪声（R_g）         ODOM_SIGMA_GYRO             实测噪声 x 振动余量
 *   σ_enc     轮侧角速度噪声          ODOM_SIGMA_ENC              占位（TODO）
 *   k_rel     等效轮径相对误差        ODOM_K_REL                  占位（TODO）
 *   P0        初始协方差              ODOM_INIT_VAR_*             占位（TODO）
 *
 * 注意：文档 §4.4 说明 B 是左右轮心的横向间距；轮腿底盘若轮心 y 随腿角变化，
 *       必须用 imu_odom_set_track_width() 按当前腿角实时更新，否则原地转向的
 *       航向会出现随腿长变化的尺度误差。
 *
 * ============================================================================
 * 接口用法（1 kHz 控制周期内调用，dt 用实测值）
 * ============================================================================
 *   static imu_odom_t odom;   // 或直接用全局 ODOM
 *
 *   imu_odom_init(&odom);     // 或 imu_odom_init(&ODOM);
 *
 *   // 每拍：accel/gyro 取机体系（BMI088 驱动层已对齐），ω_L/ω_R 是轮轴对地角速度
 *   imu_odom_update(&odom,
 *                   EKF.accel, EKF.gyro,              // 机体系 m/s²、rad/s
 *                   EKF.roll_rad, EKF.pitch_rad,      // 重力补偿需要 roll/pitch
 *                   EKF.yaw_rad,                      // 航向观测（文档 §4.5）
 *                   chassis.wheel_omega_left,         // rad/s（轮轴）
 *                   chassis.wheel_omega_right,        // rad/s（轮轴）
 *                   chassis_dt_s);                    // 实测步长 s
 *
 *   // 姿态 EKF 就绪后（或 reset 之后）显式对齐一次航向；
 *   // 不做这一步也可以，update() 首帧会自动对齐。
 *
 *   // 输出
 *   odom.pos_x_m, odom.pos_y_m, odom.psi_rad,
 *   odom.v_body_mps, odom.omega_body_rps,
 *   odom.v_field_x_mps, odom.v_field_y_mps, odom.s_signed_m
 *
 * 说明：
 *   - 世界系取 z 轴朝天，ψ 以世界系 x 轴为 0、逆时针为正（与姿态 EKF 的 yaw 同向）；
 *   - 状态里的 ψ 保持连续、不折返（文档 §2），只有输出 odom.psi_rad 做 wrap；
 *   - ψ 不再自由积分：由 §4.5 的航向观测钉在姿态 EKF 的 yaw 上（两者相差 2π 整数倍
 *     时新息先 wrap），上电 / 复位后首帧直接硬对齐，不做收敛过渡；
 *   - 本模块做 §6.2 规定的三路标量观测（陀螺 + 轮速 + 航向），不启用文档 §4.3 末尾
 *     提到的 ω_w 观测，也不做打滑判定（根目录文档未包含这两项）。
 *
 * 依赖：common_function.h（SQUARE/CLAMP）、bmi088_noise.h（实测噪声）
 *       全部为纯 C 浮点运算，不依赖 CMSIS-DSP / HAL，可在 PC 上编译自测。
 */

#ifndef IMU_ODOM_H
#define IMU_ODOM_H

#include <stdint.h>
#include <math.h>
#include <string.h>

#include "common_function.h" /* SQUARE / CLAMP / M_PI */
#include "bmi088_noise.h"    /* BMI088_*_NOISE：推导 σ_a / σ_g 用 */

#ifdef __cplusplus
extern "C" {
#endif

/* ======================================================================
 * 1. 状态定义（文档 §2）
 * ====================================================================== */

/** 状态维数：x, y, ψ, v, ω, s */
#define ODOM_STATE_DIM (6U)

/* 状态下标（列序即文档 §3.3 中 F 的列序） */
#define ODOM_IX    (0U) /**< x  场地系位置 (m) */
#define ODOM_IY    (1U) /**< y  场地系位置 (m) */
#define ODOM_IPSI  (2U) /**< ψ  偏航角 (rad)，连续不折返 */
#define ODOM_IV    (3U) /**< v  机体系 x 向速度 (m/s) */
#define ODOM_IW    (4U) /**< ω  偏航角速度 (rad/s) */
#define ODOM_IS    (5U) /**< s  有符号里程 (m) */

/* ======================================================================
 * 2. 参数（文档未给数值的，一律 TODO 占位）
 * ====================================================================== */

/** 重力加速度 (m/s²)，文档 §1.1 g_vec = [0,0,-g]，§1.3 g_B 用 +g */
#define ODOM_G (9.80665f)

/* ---------------------------------------------------------------------
 * 2.1 车体几何（文档 §1.2 / §4.4）
 * ------------------------------------------------------------------- */

/** 等效轮半径 R_eff (m)：文档 §1.1 符号表列出，未给数值。
 *  TODO 占位：暂用本工程历史实测值 70 mm
 *  （来源 Docs/kalman-odometry/backup/imu_odom_ekf_version.h.bak：
 *   "轮半径：70 mm（实测，注意不是直径）"）。上实车请复测。 */
#define ODOM_WHEEL_EFF_RADIUS_M (0.070f)

/** 轮距 B (m)：文档 §4.4 明确是左右轮心的横向间距，不是轴距。
 *  TODO 占位：暂用历史实测值 0.44289 m = 2 x 221.445 mm（来源同上）。
 *  轮腿底盘若轮心 y 随腿角变化，用 imu_odom_set_track_width() 实时更新。 */
#define ODOM_TRACK_WIDTH_M (0.44289f)

/* ---------------------------------------------------------------------
 * 2.2 过程噪声标准差（文档 §5，只给符号未给数值）
 * ------------------------------------------------------------------- */

/** σ_p：x / y / s 的位置未建模抖动 (m)。TODO 占位。 */
#define ODOM_SIGMA_P (1.0e-3f)

/** σ_ψ：航向未建模抖动 (rad)。TODO 占位。 */
#define ODOM_SIGMA_PSI (1.0e-3f)

/** σ_ω：角速度未建模抖动 (rad/s)。TODO 占位。 */
#define ODOM_SIGMA_OMEGA (1.0e-2f)

/** 实车振动余量倍数：静态标定的噪声不含电机振动与腿运动。
 *  TODO 占位（bmi088_noise.h 里提到同一个量，实车按振动强度调 1~5）。 */
#define ODOM_IMU_VIBRATION_MARGIN (2.0f)

/** σ_a：加计信道误差 (m/s²)，文档 §5 明确是"力臂项、重力泄漏、冲击"，
 *  也就是"这条加速度通道整体有多不可信"，**不是**加计的静态噪声底
 *  （BMI088 实测 x 轴静态噪声只有 0.031 m/s²，作为下限参考）。
 *  TODO 占位：取 0.5 覆盖典型冲击/重力泄漏量级。
 *  注意 Q 里 v 的项是 (σ_a·Δt)²，它决定速度跟随轮速的快慢：
 *  σ_a 越小、K_v 越小、从静止起步积分掉的里程越多（实测 σ_a=0.06 时约 88 mm/次起步）。
 *  起步精度要求高的场合请把本值加大到 1~2 再实测。 */
#define ODOM_SIGMA_ACCEL (0.5f)

/** σ_g：陀螺噪声标准差 (rad/s)，文档 §4.1 R_g = σ_g²。
 *  这里恰好就是陀螺的实测噪声（观测噪声），由实测 z 轴噪声 x 振动余量推导。 */
#define ODOM_SIGMA_GYRO \
    (ODOM_IMU_VIBRATION_MARGIN * BMI088_GYRO_NOISE_Z)

/* 兼容 bmi088_noise.h 里 "imu_odom.h 用它们直接推导 Q" 的说明：
 * 下面两个是方差形式（Q 的对角项口径）。 */
#define ODOM_Q_ACCEL    (ODOM_SIGMA_ACCEL * ODOM_SIGMA_ACCEL)
#define ODOM_Q_YAW_RATE (ODOM_SIGMA_GYRO * ODOM_SIGMA_GYRO)

/* ---------------------------------------------------------------------
 * 2.3 轮速观测噪声（文档 §4.3）
 * ------------------------------------------------------------------- */

/** σ_enc：轮侧角速度噪声 (rad/s)。TODO 占位（编码器量化 + 电机测速误差）。 */
#define ODOM_SIGMA_ENC (1.0e-2f)

/** k_rel：等效轮径相对误差（无量纲）。TODO 占位（轮径磨损 / 减速比误差）。 */
#define ODOM_K_REL (1.0e-2f)

/* ---------------------------------------------------------------------
 * 2.4 航向观测噪声（文档 §4.5，只给符号未给数值）
 * ------------------------------------------------------------------- */

/** σ_yaw：姿态 EKF 航向观测的标准差 (rad)，R_yaw = σ_yaw²。
 *  ψ 与姿态 EKF 的 yaw 积的是同一个陀螺，差异只来自 z 轴零偏残差与积分数值误差，
 *  取 0.1° 量级让 ψ 紧贴 yaw；调大表示更信任里程计自己的积分（会重新出现分叉）。
 *  TODO 占位。 */
#define ODOM_SIGMA_YAW (2.0e-3f)

/* ---------------------------------------------------------------------
 * 2.5 初始协方差（文档 §6 "配一组初值即可递推"，未给数值）
 * ------------------------------------------------------------------- */

/** x / y / s 初始方差 (m²)。TODO 占位。 */
#define ODOM_INIT_VAR_POS (1.0e-6f)
/** ψ 初始方差 (rad²)。TODO 占位。 */
#define ODOM_INIT_VAR_PSI (3.0e-4f)
/** v 初始方差 ((m/s)²)。TODO 占位。 */
#define ODOM_INIT_VAR_V (1.0e-4f)
/** ω 初始方差 ((rad/s)²)。TODO 占位。 */
#define ODOM_INIT_VAR_W (1.0e-4f)

/* ---------------------------------------------------------------------
 * 2.6 工程保护（文档未规定）
 * ------------------------------------------------------------------- */

/** 允许的最小步长 (s)：小于它视为无效调用，本拍不更新。 */
#define ODOM_DT_MIN_S (1.0e-4f)
/** 允许的最大步长 (s)：大于它视为无效调用（任务被长时间阻塞）。 */
#define ODOM_DT_MAX_S (5.0e-2f)
/** 数值下限，避免除零。 */
#define ODOM_EPS (1.0e-12f)

/* ======================================================================
 * 3. 类型
 * ====================================================================== */

/** 最近一次更新的状态 */
typedef enum {
    ODOM_OK = 0,          /**< 预测 + 两路更新均完成 */
    ODOM_ERROR = -1,      /**< 空指针或未初始化 */
    ODOM_ERROR_DT = -2    /**< 步长越界，本拍未更新 */
} odom_status_t;

/** 里程计句柄：滤波状态 + 输出缓存 + 最近一拍输入副本（便于调试器观察） */
typedef struct {
    /* ---------- 滤波状态 ---------- */
    float x[ODOM_STATE_DIM]; /**< [x, y, ψ, v, ω, s]（文档 §2），ψ 连续不折返 */
    float P[ODOM_STATE_DIM * ODOM_STATE_DIM]; /**< 状态协方差 P（行优先） */

    /* ---------- 输出（文档 §7，每次 update 后刷新） ---------- */
    float pos_x_m;        /**< 场地系位置 x (m) */
    float pos_y_m;        /**< 场地系位置 y (m) */
    float psi_rad;        /**< wrap(ψ) ∈ [-π, π) (rad) */
    float v_body_mps;     /**< 机体系 x 向速度 v (m/s) */
    float omega_body_rps; /**< 偏航角速度 ω (rad/s) */
    float v_field_x_mps;  /**< 场地系速度 x 分量 = v·cosψ (m/s) */
    float v_field_y_mps;  /**< 场地系速度 y 分量 = v·sinψ (m/s) */
    float s_signed_m;     /**< 有符号里程 s (m) */
    float sigma_pos_m;    /**< 位置标准差 sqrt(P00+P11) (m) */
    float sigma_psi_rad;  /**< 航向标准差 sqrt(P22) (rad) */
    float sigma_v_mps;    /**< 速度标准差 sqrt(P33) (m/s) */

    /* ---------- 最近一拍输入副本（调试用） ---------- */
    float accel_body[3];   /**< 加速度副本（m/s²，机体系） */
    float gyro_body[3];    /**< 角速度副本（rad/s，机体系） */
    float g_body[3];       /**< 当前姿态下静止时加计应读数 g_B（m/s²） */
    float a_x_mps2;        /**< 重力补偿后的前向加速度 (m/s²) */
    float wheel_omega[2];  /**< [0]=左、[1]=右，轮对地角速度 (rad/s) */
    float v_wheel_mps;     /**< 轮速合成的车体速度 v_w (m/s) */
    float omega_wheel_rps; /**< 轮速合成的角速度 ω_w (rad/s)，仅调试，未作为观测 */
    float track_width_m;   /**< 当前使用的轮距 B (m) */
    float dt_s;            /**< 最近一次步长 (s) */

    odom_status_t status; /**< 最近一次更新的状态 */
    uint32_t update_count;/**< 有效更新计数 */
    uint8_t ready;        /**< 初始化完成标志 */

    /* ---------- 航向对齐与观测（文档 §4.5） ---------- */
    uint8_t yaw_aligned;  /**< ψ 是否已与姿态 EKF 的 yaw 对齐（上电 / reset 后为 0） */
    float yaw_obs_rad;    /**< 最近一次航向观测 z_ψ (rad) */
    float yaw_innov_rad;  /**< 最近一次航向新息 wrap(z_ψ - ψ) (rad) */

    /* ---------- 预分配工作区 ----------
     * 矩阵临时量放在句柄里而不是栈上：imu_odom_update() 在 chassis_task 中调用，
     * 该任务栈只有 512 words，栈上再放 4 个 6x6 临时矩阵会吃掉 600+ 字节。
     * 与 ekf.h 的"预分配工作区"做法一致。约 900 B RAM，放 .bss 的 ODOM 里。 */
    float w_F[ODOM_STATE_DIM * ODOM_STATE_DIM];     /**< §3.3 的 F */
    float w_Q[ODOM_STATE_DIM * ODOM_STATE_DIM];     /**< §5 的 Q */
    float w_A[ODOM_STATE_DIM * ODOM_STATE_DIM];     /**< Joseph 形式里的 (I-KH) */
    float w_tmp_a[ODOM_STATE_DIM * ODOM_STATE_DIM]; /**< 矩阵乘临时量 */
    float w_tmp_b[ODOM_STATE_DIM * ODOM_STATE_DIM]; /**< 矩阵乘临时量 */
    float w_K[ODOM_STATE_DIM];                      /**< 标量观测的增益列 */
} imu_odom_t;

/* ======================================================================
 * 4. 接口
 * ====================================================================== */

/**
 * @brief 初始化里程计：状态清零、协方差置初始值、轮距取默认宏。
 * @param odom 待初始化句柄（为空时直接返回）。
 */
void imu_odom_init(imu_odom_t *odom);

/**
 * @brief 复位位姿与速度（场地系原点重新对齐），保留参数与轮距。
 *
 * ψ 一并回零，并把 yaw_aligned 清 0：下一拍 update() 会把 ψ 重新对齐到姿态 EKF
 * 的 yaw（即场地系的航向基准由姿态 EKF 决定），不做收敛过渡。
 * @param odom 已初始化的句柄。
 */
void imu_odom_reset(imu_odom_t *odom);

/**
 * @brief 把里程计航向 ψ 直接对齐到给定的绝对航向（文档 §4.5）。
 *
 * 用于姿态 EKF 就绪后的上电对齐。ψ 与其他状态的互相关被清除、方差回到初值，
 * 之后由每拍的航向观测持续钉住。
 * @param odom    已初始化的句柄。
 * @param yaw_rad 姿态 EKF 的航向 (rad)，可折返，内部按 wrap 处理。
 */
void imu_odom_set_yaw(imu_odom_t *odom, float yaw_rad);

/**
 * @brief 设置轮距 B (m)，覆盖 ODOM_TRACK_WIDTH_M。
 *        文档 §4.4：轮腿底盘轮心横向间距随腿角变化时必须实时调用本函数。
 * @param odom          已初始化的句柄。
 * @param track_width_m 当前左右轮心横向间距 (m)，<=0 时忽略。
 */
void imu_odom_set_track_width(imu_odom_t *odom, float track_width_m);

/**
 * @brief 单步 EKF：预测 + 陀螺观测 + 轮速观测 + 航向观测，并刷新所有输出。
 *
 * 严格按文档 §6 的次序：先 §3.2/§3.3 预测（ψ 用中点法），再依次施加
 * (z_g, H_g, R_g)、(z_v, H_v, R_v) 与 (z_ψ, H_ψ, R_ψ) 三路标量更新，
 * 协方差用 Joseph 形式。航向观测的新息先 wrap，保证连续 ψ 不被折返值拉跳。
 *
 * @param odom               已初始化的句柄。
 * @param accel_body         机体系加速度 (m/s²)，取 [3] 的 x 分量做前向加速度。
 * @param gyro_body          机体系角速度 (rad/s)，取 [3] 的 z 分量做偏航角速度观测。
 * @param roll_rad           机体横滚角 (rad)，重力补偿用（来自姿态 EKF）。
 * @param pitch_rad          机体俯仰角 (rad)，重力补偿用（来自姿态 EKF）。
 * @param yaw_rad            航向角 (rad)，作为 ψ 的观测（来自姿态 EKF，文档 §4.5）。
 * @param wheel_omega_left   左轮对地角速度 (rad/s)。
 * @param wheel_omega_right  右轮对地角速度 (rad/s)。
 * @param dt_s               步长 (s)，须在 [ODOM_DT_MIN_S, ODOM_DT_MAX_S] 内。
 */
void imu_odom_update(imu_odom_t *odom,
                     const float accel_body[3],
                     const float gyro_body[3],
                     float roll_rad,
                     float pitch_rad,
                     float yaw_rad,
                     float wheel_omega_left,
                     float wheel_omega_right,
                     float dt_s);

/** 全局里程计实例（与 EKF 同级），可直接在调试器里看 pos_x_m / psi_rad / s_signed_m */
extern imu_odom_t ODOM;

#ifdef __cplusplus
}
#endif

#endif /* IMU_ODOM_H */
