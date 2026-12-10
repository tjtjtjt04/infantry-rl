/**
 * @file    imu_odom.c
 * @brief   轮式里程计 EKF（6 状态）实现：IMU + 左右轮对地角速度 -> 世界位姿 / 车体速度 / 有符号里程
 *
 * 公式逐条对应工程根目录《EKF里程计推导.md》，注释里用"文档 §x.y"标注出处。
 *
 * 文件分为五段：
 *   1. 基础数学工具（全 static）：wrap、矩阵乘、对称化；
 *   2. 模型构造（全 static）：重力补偿、F 雅可比、Q；
 *   3. 滤波核心（全 static）：预测、标量观测更新（Joseph 形式）；
 *   4. 对外接口：init / reset / set_yaw / set_track_width / update；
 *   5. 输出刷新（static）。
 *
 * 实现约定：
 *   - 纯 C 浮点，不依赖 CMSIS-DSP / HAL，可以直接在 PC 上 gcc 编译做数值自检；
 *   - 矩阵一律行优先一维数组，元素下标用 ODOM_IDX(i, j)；
 *   - 状态里的 ψ 保持连续（文档 §2），只在输出字段里 wrap 到 [-π, π)；
 *   - ψ 由姿态 EKF 的 yaw 经 §4.5 的标量观测钉住，新息先 wrap 再喂给标量更新。
 */

#include "imu_odom.h"

/* 矩阵元素下标：行优先，n = ODOM_STATE_DIM */
#define ODOM_IDX(i, j) ((uint32_t)(i) * ODOM_STATE_DIM + (uint32_t)(j))

imu_odom_t ODOM;

/* ======================================================================
 * 1. 基础数学工具（内部）
 * ====================================================================== */

/** 把角度 wrap 到 [-π, π)（文档 §7 的 wrap） */
static float odom_wrap_pi(float angle)
{
    const float two_pi = 2.0f * (float)M_PI;

    if (!isfinite(angle)) {
        return 0.0f;
    }
    while (angle >= (float)M_PI) {
        angle -= two_pi;
    }
    while (angle < -(float)M_PI) {
        angle += two_pi;
    }
    return angle;
}

/** C = A * B（n x n） */
static void odom_mat_mul(const float *A, const float *B, float *C)
{
    uint32_t i;
    uint32_t j;
    uint32_t k;

    for (i = 0U; i < ODOM_STATE_DIM; ++i) {
        for (j = 0U; j < ODOM_STATE_DIM; ++j) {
            float sum = 0.0f;
            for (k = 0U; k < ODOM_STATE_DIM; ++k) {
                sum += A[ODOM_IDX(i, k)] * B[ODOM_IDX(k, j)];
            }
            C[ODOM_IDX(i, j)] = sum;
        }
    }
}

/** C = A * Bᵀ（n x n） */
static void odom_mat_mul_bt(const float *A, const float *B, float *C)
{
    uint32_t i;
    uint32_t j;
    uint32_t k;

    for (i = 0U; i < ODOM_STATE_DIM; ++i) {
        for (j = 0U; j < ODOM_STATE_DIM; ++j) {
            float sum = 0.0f;
            for (k = 0U; k < ODOM_STATE_DIM; ++k) {
                sum += A[ODOM_IDX(i, k)] * B[ODOM_IDX(j, k)];
            }
            C[ODOM_IDX(i, j)] = sum;
        }
    }
}

/** 强制对称并把过小的对角元抬到 ODOM_EPS（数值稳定性） */
static void odom_symmetrize(float *P)
{
    uint32_t i;
    uint32_t j;

    for (i = 0U; i < ODOM_STATE_DIM; ++i) {
        for (j = i + 1U; j < ODOM_STATE_DIM; ++j) {
            const float v = 0.5f * (P[ODOM_IDX(i, j)] + P[ODOM_IDX(j, i)]);
            P[ODOM_IDX(i, j)] = v;
            P[ODOM_IDX(j, i)] = v;
        }
    }

    for (i = 0U; i < ODOM_STATE_DIM; ++i) {
        if (P[ODOM_IDX(i, i)] < ODOM_EPS) {
            P[ODOM_IDX(i, i)] = ODOM_EPS;
        }
    }
}

/* ======================================================================
 * 2. 模型构造（内部）
 * ====================================================================== */

/**
 * 文档 §1.3：当前姿态下、静止时加速度计应该读到的值
 *   g_B = R_{B<-W} * [0, 0, g]ᵀ = g * [-sinθ, cosθ·sinφ, cosθ·cosφ]
 * 纯俯仰时退化为 [-g·sinθ, 0, g·cosθ]，与文档 §1.3 的符号验证表一致。
 *
 * @param roll_rad  横滚角 φ
 * @param pitch_rad 俯仰角 θ
 * @param g_b       输出 3 维向量 (m/s²)
 */
static void odom_gravity_body(float roll_rad, float pitch_rad, float g_b[3])
{
    const float sr = sinf(roll_rad);
    const float cr = cosf(roll_rad);
    const float sp = sinf(pitch_rad);
    const float cp = cosf(pitch_rad);

    g_b[0] = -ODOM_G * sp;
    g_b[1] =  ODOM_G * cp * sr;
    g_b[2] =  ODOM_G * cp * cr;
}

/**
 * 文档 §3.3：状态转移矩阵 F = ∂f/∂x
 *
 *   [ 1  0  -v·sinψ_m·Δt   cosψ_m·Δt  0   0 ]
 *   [ 0  1   v·cosψ_m·Δt   sinψ_m·Δt  0   0 ]
 *   [ 0  0        1            0     Δt  0 ]
 *   [ 0  0        0            1      0  0 ]
 *   [ 0  0        0            0      1  0 ]
 *   [ 0  0        0           Δt      0  1 ]
 *
 * 注意：文档这里省略了 x/y 对 ω 的耦合项（∂x⁻/∂ω = -v·sinψ_m·Δt/2），
 * 属于该推导的一阶近似；本实现与文档保持一致，不额外加入。
 */
static void odom_build_F(float psi_m, float v, float dt, float *F)
{
    const float c = cosf(psi_m);
    const float s = sinf(psi_m);

    memset(F, 0, sizeof(float) * ODOM_STATE_DIM * ODOM_STATE_DIM);

    F[ODOM_IDX(ODOM_IX, ODOM_IX)]     = 1.0f;
    F[ODOM_IDX(ODOM_IX, ODOM_IPSI)]   = -v * s * dt;
    F[ODOM_IDX(ODOM_IX, ODOM_IV)]     = c * dt;

    F[ODOM_IDX(ODOM_IY, ODOM_IY)]     = 1.0f;
    F[ODOM_IDX(ODOM_IY, ODOM_IPSI)]   = v * c * dt;
    F[ODOM_IDX(ODOM_IY, ODOM_IV)]     = s * dt;

    F[ODOM_IDX(ODOM_IPSI, ODOM_IPSI)] = 1.0f;
    F[ODOM_IDX(ODOM_IPSI, ODOM_IW)]   = dt;

    F[ODOM_IDX(ODOM_IV, ODOM_IV)]     = 1.0f;

    F[ODOM_IDX(ODOM_IW, ODOM_IW)]     = 1.0f;

    F[ODOM_IDX(ODOM_IS, ODOM_IS)]     = 1.0f;
    F[ODOM_IDX(ODOM_IS, ODOM_IV)]     = dt;
}

/**
 * 文档 §5：Q = diag(σ_p², σ_p², σ_ψ², (σ_a·Δt)², σ_ω², σ_p²)
 */
static void odom_build_Q(float dt, float *Q)
{
    const float var_p = SQUARE(ODOM_SIGMA_P);
    const float sigma_a_dt = ODOM_SIGMA_ACCEL * dt;

    memset(Q, 0, sizeof(float) * ODOM_STATE_DIM * ODOM_STATE_DIM);

    Q[ODOM_IDX(ODOM_IX, ODOM_IX)]     = var_p;
    Q[ODOM_IDX(ODOM_IY, ODOM_IY)]     = var_p;
    Q[ODOM_IDX(ODOM_IS, ODOM_IS)]     = var_p;
    Q[ODOM_IDX(ODOM_IPSI, ODOM_IPSI)] = SQUARE(ODOM_SIGMA_PSI);
    Q[ODOM_IDX(ODOM_IV, ODOM_IV)]     = SQUARE(sigma_a_dt);
    Q[ODOM_IDX(ODOM_IW, ODOM_IW)]     = SQUARE(ODOM_SIGMA_OMEGA);
}

/* ======================================================================
 * 3. 滤波核心（内部）
 * ====================================================================== */

/**
 * 文档 §3.2 + §6.1：中点法离散预测 + 协方差传播
 *
 *   ψ_m = ψ + ½·ω·Δt
 *   x⁻  = x + v·cosψ_m·Δt          y⁻ = y + v·sinψ_m·Δt
 *   ψ⁻  = ψ + ω·Δt                 v⁻ = v + a_x·Δt
 *   ω⁻  = ω                        s⁻ = s + v·Δt
 *   P⁻  = F·P·Fᵀ + Q
 */
static void odom_predict(imu_odom_t *odom, float a_x, float dt)
{
    uint32_t i;

    const float psi_old = odom->x[ODOM_IPSI];
    const float v_old   = odom->x[ODOM_IV];
    const float w_old   = odom->x[ODOM_IW];
    const float psi_m   = psi_old + 0.5f * w_old * dt;

    /* F 用预测前的 ψ_m / v 构造（文档 §3.3 是在 x̂⁻ 处线性化） */
    odom_build_F(psi_m, v_old, dt, odom->w_F);

    /* ---- 名义状态传播 ---- */
    odom->x[ODOM_IX]   = odom->x[ODOM_IX] + v_old * cosf(psi_m) * dt;
    odom->x[ODOM_IY]   = odom->x[ODOM_IY] + v_old * sinf(psi_m) * dt;
    odom->x[ODOM_IPSI] = psi_old + w_old * dt;      /* ψ 连续，不折返 */
    odom->x[ODOM_IV]   = v_old + a_x * dt;
    odom->x[ODOM_IW]   = w_old;                     /* ω⁻ = ω */
    odom->x[ODOM_IS]   = odom->x[ODOM_IS] + v_old * dt;

    /* ---- P⁻ = F·P·Fᵀ + Q ---- */
    odom_mat_mul(odom->w_F, odom->P, odom->w_tmp_a);
    odom_mat_mul_bt(odom->w_tmp_a, odom->w_F, odom->w_tmp_b);
    odom_build_Q(dt, odom->w_Q);
    for (i = 0U; i < (ODOM_STATE_DIM * ODOM_STATE_DIM); ++i) {
        odom->P[i] = odom->w_tmp_b[i] + odom->w_Q[i];
    }
    odom_symmetrize(odom->P);
}

/**
 * 文档 §6.2：单路标量量测更新（H = e_idxᵀ，即 H 只在 idx 列为 1）
 *
 *   S = H·P⁻·Hᵀ + R = P[idx][idx] + r
 *   K = P⁻·Hᵀ·S⁻¹   （P⁻·Hᵀ 就是 P 的第 idx 列）
 *   ν = z - H·x⁻    = z - x[idx]
 *   x⁺ = x⁻ + K·ν
 *   P⁺ = (I-KH)·P⁻·(I-KH)ᵀ + K·R·Kᵀ     （Joseph 形式，保证正定）
 *
 * @param idx 观测对应的状态下标（ODOM_IW 或 ODOM_IV）
 * @param z   观测值
 * @param r   观测噪声方差（标量）
 */
static void odom_scalar_update(imu_odom_t *odom, uint32_t idx, float z, float r)
{
    float nu;
    float S;
    uint32_t i;
    uint32_t j;

    S = odom->P[ODOM_IDX(idx, idx)] + r;
    if (S < ODOM_EPS) {
        return; /* 新息方差异常，丢弃本路观测 */
    }

    /* K = P·Hᵀ / S，P·Hᵀ 即 P 的第 idx 列 */
    for (i = 0U; i < ODOM_STATE_DIM; ++i) {
        odom->w_K[i] = odom->P[ODOM_IDX(i, idx)] / S;
    }

    /* ν = z - x[idx]；x⁺ = x⁻ + K·ν */
    nu = z - odom->x[idx];
    for (i = 0U; i < ODOM_STATE_DIM; ++i) {
        odom->x[i] += odom->w_K[i] * nu;
    }

    /* A = I - K·H，H 是单位行向量，所以只需把 K 从第 idx 列减掉 */
    memset(odom->w_A, 0, sizeof(odom->w_A));
    for (i = 0U; i < ODOM_STATE_DIM; ++i) {
        odom->w_A[ODOM_IDX(i, i)] = 1.0f;
    }
    for (i = 0U; i < ODOM_STATE_DIM; ++i) {
        odom->w_A[ODOM_IDX(i, idx)] -= odom->w_K[i];
    }

    /* P⁺ = A·P·Aᵀ + K·R·Kᵀ（注意此处 P 仍是更新前的 P⁻） */
    odom_mat_mul(odom->w_A, odom->P, odom->w_tmp_a);
    odom_mat_mul_bt(odom->w_tmp_a, odom->w_A, odom->w_tmp_b);
    for (i = 0U; i < ODOM_STATE_DIM; ++i) {
        for (j = 0U; j < ODOM_STATE_DIM; ++j) {
            odom->P[ODOM_IDX(i, j)] = odom->w_tmp_b[ODOM_IDX(i, j)]
                                    + odom->w_K[i] * r * odom->w_K[j];
        }
    }
    odom_symmetrize(odom->P);
}

/* ======================================================================
 * 4. 对外接口
 * ====================================================================== */

void imu_odom_init(imu_odom_t *odom)
{
    if (odom == NULL) {
        return;
    }

    memset(odom, 0, sizeof(*odom));

    /* 航向对齐标志：上电后第一拍 update() 直接对齐到姿态 EKF 的 yaw（文档 §4.5） */
    odom->yaw_aligned = 0U;
    odom->yaw_obs_rad = 0.0f;
    odom->yaw_innov_rad = 0.0f;

    /* 状态初值：位姿/速度/里程全 0（文档 §6 "配一组初值"；yaw 由姿态 EKF 另管，
     * 首帧在 update() 里对齐，见文档 §4.5） */
    odom->x[ODOM_IX]   = 0.0f;
    odom->x[ODOM_IY]   = 0.0f;
    odom->x[ODOM_IPSI] = 0.0f;
    odom->x[ODOM_IV]   = 0.0f;
    odom->x[ODOM_IW]   = 0.0f;
    odom->x[ODOM_IS]   = 0.0f;

    /* 初始协方差（文档未给数值，宏里是 TODO 占位） */
    odom->P[ODOM_IDX(ODOM_IX, ODOM_IX)]     = ODOM_INIT_VAR_POS;
    odom->P[ODOM_IDX(ODOM_IY, ODOM_IY)]     = ODOM_INIT_VAR_POS;
    odom->P[ODOM_IDX(ODOM_IPSI, ODOM_IPSI)] = ODOM_INIT_VAR_PSI;
    odom->P[ODOM_IDX(ODOM_IV, ODOM_IV)]     = ODOM_INIT_VAR_V;
    odom->P[ODOM_IDX(ODOM_IW, ODOM_IW)]     = ODOM_INIT_VAR_W;
    odom->P[ODOM_IDX(ODOM_IS, ODOM_IS)]     = ODOM_INIT_VAR_POS;

    odom->track_width_m = ODOM_TRACK_WIDTH_M;
    odom->status = ODOM_OK;
    odom->update_count = 0U;
    odom->ready = 1U;

    /* 输出清零（避免读到未初始化字段） */
    odom->pos_x_m = 0.0f;
    odom->pos_y_m = 0.0f;
    odom->psi_rad = 0.0f;
    odom->v_body_mps = 0.0f;
    odom->omega_body_rps = 0.0f;
    odom->v_field_x_mps = 0.0f;
    odom->v_field_y_mps = 0.0f;
    odom->s_signed_m = 0.0f;
    odom->sigma_pos_m = 0.0f;
    odom->sigma_psi_rad = 0.0f;
    odom->sigma_v_mps = 0.0f;
}

void imu_odom_reset(imu_odom_t *odom)
{
    if ((odom == NULL) || (odom->ready == 0U)) {
        return;
    }

    /* 位姿与速度回零，协方差回初始值；轮距等参数保留。
     * ψ 也回零，但把 yaw_aligned 清 0：下一拍 update() 会把 ψ 重新对齐到姿态 EKF
     * 的 yaw（文档 §4.5），即场地系的航向基准由姿态 EKF 决定。 */
    odom->x[ODOM_IX]   = 0.0f;
    odom->x[ODOM_IY]   = 0.0f;
    odom->x[ODOM_IPSI] = 0.0f;
    odom->x[ODOM_IV]   = 0.0f;
    odom->x[ODOM_IW]   = 0.0f;
    odom->x[ODOM_IS]   = 0.0f;

    memset(odom->P, 0, sizeof(odom->P));
    odom->P[ODOM_IDX(ODOM_IX, ODOM_IX)]     = ODOM_INIT_VAR_POS;
    odom->P[ODOM_IDX(ODOM_IY, ODOM_IY)]     = ODOM_INIT_VAR_POS;
    odom->P[ODOM_IDX(ODOM_IPSI, ODOM_IPSI)] = ODOM_INIT_VAR_PSI;
    odom->P[ODOM_IDX(ODOM_IV, ODOM_IV)]     = ODOM_INIT_VAR_V;
    odom->P[ODOM_IDX(ODOM_IW, ODOM_IW)]     = ODOM_INIT_VAR_W;
    odom->P[ODOM_IDX(ODOM_IS, ODOM_IS)]     = ODOM_INIT_VAR_POS;

    odom->yaw_aligned = 0U;
    odom->yaw_obs_rad = 0.0f;
    odom->yaw_innov_rad = 0.0f;
    odom->update_count = 0U;
    odom->status = ODOM_OK;
}

void imu_odom_set_yaw(imu_odom_t *odom, float yaw_rad)
{
    uint32_t i;

    if ((odom == NULL) || (odom->ready == 0U)) {
        return;
    }

    /* ψ 直接取姿态 EKF 的 yaw（文档 §4.5）：上电 / reset 后的硬对齐，
     * 不做收敛过渡。可折返的 yaw 在这里原样写入状态，状态的"连续"由后续
     * 航向观测的 wrap 新息维持。 */
    odom->x[ODOM_IPSI] = yaw_rad;

    /* 航向按全新量测处理：清掉 ψ 与其它状态的互相关，方差回到初值，
     * 避免旧协方差把这次硬对齐的影响扩散到位姿 / 速度上。 */
    for (i = 0U; i < ODOM_STATE_DIM; ++i) {
        odom->P[ODOM_IDX(ODOM_IPSI, i)] = 0.0f;
        odom->P[ODOM_IDX(i, ODOM_IPSI)] = 0.0f;
    }
    odom->P[ODOM_IDX(ODOM_IPSI, ODOM_IPSI)] = ODOM_INIT_VAR_PSI;

    odom->psi_rad = odom_wrap_pi(yaw_rad);
    odom->sigma_psi_rad = sqrtf(ODOM_INIT_VAR_PSI);
    odom->yaw_obs_rad = yaw_rad;
    odom->yaw_innov_rad = 0.0f;
    odom->yaw_aligned = 1U;
}

void imu_odom_set_track_width(imu_odom_t *odom, float track_width_m)
{
    if (odom == NULL) {
        return;
    }
    if (!(track_width_m > 0.0f)) {
        return; /* 非法值忽略，保留原轮距 */
    }
    odom->track_width_m = track_width_m;
}

void imu_odom_update(imu_odom_t *odom,
                     const float accel_body[3],
                     const float gyro_body[3],
                     float roll_rad,
                     float pitch_rad,
                     float yaw_rad,
                     float wheel_omega_left,
                     float wheel_omega_right,
                     float dt_s)
{
    float g_b[3];
    float a_x;
    float nu_psi;
    float v_l;
    float v_r;
    float v_w;
    float omega_w;
    float sigma_l2;
    float sigma_r2;
    float r_v;

    if ((odom == NULL) || (accel_body == NULL) || (gyro_body == NULL)
        || (odom->ready == 0U)) {
        if (odom != NULL) {
            odom->status = ODOM_ERROR;
        }
        return;
    }

    /* ---- 步长合法性（工程保护，文档未规定） ---- */
    if (!(dt_s >= ODOM_DT_MIN_S) || (dt_s > ODOM_DT_MAX_S)) {
        odom->status = ODOM_ERROR_DT;
        return;
    }

    /* 缓存输入，便于调试器观察（失败分支也不至于看到旧值误解） */
    odom->accel_body[0] = accel_body[0];
    odom->accel_body[1] = accel_body[1];
    odom->accel_body[2] = accel_body[2];
    odom->gyro_body[0]  = gyro_body[0];
    odom->gyro_body[1]  = gyro_body[1];
    odom->gyro_body[2]  = gyro_body[2];
    odom->wheel_omega[0] = wheel_omega_left;
    odom->wheel_omega[1] = wheel_omega_right;
    odom->dt_s = dt_s;

    /* ---- 文档 §4.5：航向对齐 ----
     * 首帧（上电 / imu_odom_reset 之后）直接把 ψ 置为姿态 EKF 的 yaw，
     * 避免从 0 慢慢收敛；此后由本拍末尾的航向观测持续钉住。 */
    if (odom->yaw_aligned == 0U) {
        imu_odom_set_yaw(odom, yaw_rad);
    }

    /* ---- 文档 §1.3：重力补偿后的前向加速度 a_x ----
     * a_x = [R_{B<-I}(a_imu - g_B)]_x；IMU 已与车体对齐，故 R_{B<-I} = I。
     * 不做补偿时，俯仰 5° 静止就会让速度每秒漂 0.855 m/s（文档 §1.3）。 */
    odom_gravity_body(roll_rad, pitch_rad, g_b);
    odom->g_body[0] = g_b[0];
    odom->g_body[1] = g_b[1];
    odom->g_body[2] = g_b[2];
    a_x = accel_body[0] - g_b[0];
    odom->a_x_mps2 = a_x;

    /* ---- 文档 §1.2：轮速合成 ----
     * v_i = R_eff·ω_i,  v_w = (v_L + v_R)/2,  ω_w = (v_R - v_L)/B
     * 其中 ω_L / ω_R 是本模块直接接收的轮轴对地角速度 (rad/s)。 */
    v_l = ODOM_WHEEL_EFF_RADIUS_M * wheel_omega_left;
    v_r = ODOM_WHEEL_EFF_RADIUS_M * wheel_omega_right;
    v_w = 0.5f * (v_l + v_r);
    if (odom->track_width_m > ODOM_EPS) {
        omega_w = (v_r - v_l) / odom->track_width_m;
    } else {
        omega_w = 0.0f;
    }
    odom->v_wheel_mps = v_w;
    odom->omega_wheel_rps = omega_w; /* 仅调试：文档 §4.3 末尾说明若要用它做观测，
                                      * 必须用完整的 R_z，不可取对角；本实现不用。 */

    /* ---- 文档 §6.1：预测 ---- */
    odom_predict(odom, a_x, dt_s);

    /* ---- 文档 §4.1 + §6.2：陀螺观测 z_g = ω_z，R_g = σ_g² ---- */
    odom_scalar_update(odom, ODOM_IW, gyro_body[2], SQUARE(ODOM_SIGMA_GYRO));

    /* ---- 文档 §4.2 + §4.3 + §6.2：轮速观测 ----
     * z_v = v_w, R_v = (σ_L² + σ_R²)/4
     * σ_i² = R_eff²·σ_enc² + (k_rel·v_i)²   —— 随 |v| 变化，逐拍重算 */
    sigma_l2 = SQUARE(ODOM_WHEEL_EFF_RADIUS_M * ODOM_SIGMA_ENC)
             + SQUARE(ODOM_K_REL * v_l);
    sigma_r2 = SQUARE(ODOM_WHEEL_EFF_RADIUS_M * ODOM_SIGMA_ENC)
             + SQUARE(ODOM_K_REL * v_r);
    r_v = 0.25f * (sigma_l2 + sigma_r2);
    odom_scalar_update(odom, ODOM_IV, v_w, r_v);

    /* ---- 文档 §4.5 + §6.2：航向观测 z_ψ = yaw_rad ----
     * 姿态 EKF 的 yaw 折返在 ±π，里程计的 ψ 连续，所以新息先行 wrap；
     * 再把"连续化的量测" ψ + ν 交给标量更新，内部算出的 ν 与这里一致。 */
    nu_psi = odom_wrap_pi(yaw_rad - odom->x[ODOM_IPSI]);
    odom->yaw_innov_rad = nu_psi;
    odom->yaw_obs_rad = yaw_rad;
    odom_scalar_update(odom, ODOM_IPSI, odom->x[ODOM_IPSI] + nu_psi,
                       SQUARE(ODOM_SIGMA_YAW));

    odom->update_count++;
    odom->status = ODOM_OK;

    /* ---- 文档 §7：刷新输出 ---- */
    {
        const float psi = odom->x[ODOM_IPSI];
        const float v = odom->x[ODOM_IV];

        odom->pos_x_m = odom->x[ODOM_IX];
        odom->pos_y_m = odom->x[ODOM_IY];
        odom->psi_rad = odom_wrap_pi(psi);
        odom->v_body_mps = v;
        odom->omega_body_rps = odom->x[ODOM_IW];
        odom->v_field_x_mps = v * cosf(psi);
        odom->v_field_y_mps = v * sinf(psi);
        odom->s_signed_m = odom->x[ODOM_IS];
        odom->sigma_pos_m = sqrtf(odom->P[ODOM_IDX(ODOM_IX, ODOM_IX)]
                                + odom->P[ODOM_IDX(ODOM_IY, ODOM_IY)]);
        odom->sigma_psi_rad = sqrtf(odom->P[ODOM_IDX(ODOM_IPSI, ODOM_IPSI)]);
        odom->sigma_v_mps = sqrtf(odom->P[ODOM_IDX(ODOM_IV, ODOM_IV)]);
    }
}
