#ifndef FIVEBAR
#define FIVEBAR

#include "app_can.h"
#include "math.h"

typedef struct {
    /* 摆杆长度 */
    float L0;
    float L0_dot;
    float L0_last;
    /* 连杆角度 */
    float phi0;
    float phi1;
    float phi2;
    float phi3;
    float phi4;
    /* 连杆角速度 */
    float omega0;
    float omega1;
    float omega2;
    float omega3;
    float omega4;
    /* 摆杆角（rad）：由 phi0 与 body_pitch 算出，见 fivebar_forward_kinematics() */
    float theta;
    /* 摆杆角速度（rad/s）：由 theta 的解析导数得到，同函数内更新。
     * 新实现 = ±( omega0 - d(body_pitch)/dt )，不再对 phi0 做数值差分；
     * 旧的 theta 差分管径在 fivebar.c 里以 #if 0 保留，可随时回退。
     * theta / dtheta 统一为 rad、rad/s，与 lqr.h 的状态契约一致。 */
    float dtheta;
    /* dtheta 差分用：上一拍 theta（rad）与累积的 dt（s）；
     * 提前 return 的拍不更新 theta，dt 会继续累积到下一次有效解算。
     * theta_last_valid = 0 表示还没有有效初值（首拍 dtheta 置 0）。
     * 注：当前 dtheta 已改为解析式（见 dtheta 字段注释），theta_last 保留维护，
     *     只是为了让 fivebar.c 里被 #if 0 停用的旧差分实现能直接回退。 */
    float theta_last;
    float dt_acc;
    uint8_t theta_last_valid;

    /* dtheta 解析式用：上一拍 body_pitch（rad，与入参同单位，直接差分即可）。
     *   dtheta = ±( omega0 - (body_pitch - pitch_last) / dt_acc )
     * phi0 走 omega0 的解析导数（不再差分），只有 body_pitch 这一项继续差分
     * （它是 float、不量化，噪声远小于 pos 反馈的 0.0219° 台阶），差分结果即 rad/s。
     * pitch_last_valid = 0 表示还没有有效初值（首拍 dtheta 置 0）。 */
    float pitch_last;
    uint8_t pitch_last_valid;
    /*连杆坐标*/
    float xB;
    float xC;
    float xD;
    float yB;
    float yC;
    float yD;
    /* 正运动学参数 */
    float A0;
    float B0;
    float C0;
    float D0;
    /*逆运动学参数*/
    float A1;
    float B1;
    float C1;
} FiveBar_dynamic_t;

typedef enum
{
    right = 0U,
    left = 1U
}side_t;

/* 左右腿各一份解算结果：两腿独立维护，互不覆盖 */
extern FiveBar_dynamic_t fivebar_dynamic_right;   /* 右腿（DM 电机 [3] / [2]） */
extern FiveBar_dynamic_t fivebar_dynamic_left;    /* 左腿（DM 电机 [1] / [0]） */

void fivebar_init(FiveBar_dynamic_t *fivebar);

/**
 * @brief 五连杆正运动学：由 DM 关节角更新 B/D/C 点、L0、phi0、速度量，
 *        算出摆杆角 theta（rad）与摆杆角速度 dtheta（rad/s）。
 *
 * 左右腿镜像安装，符号相反（由 side 决定）：
 *   left : theta = +( (phi0 - pi/2) - body_pitch )
 *   right: theta = -( (phi0 - pi/2) - body_pitch )
 *   phi0       是虚拟腿相对机体的角度（rad），函数内算出；
 *   body_pitch 由姿态 EKF 提供（EKF.pitch_rad，rad；本函数内部不再做角度换算）；
 *   dtheta     由 theta 的解析导数得到：dtheta = ±( omega0
 *              - d(body_pitch)/dt )，其中 omega0 是第 6 步解析算出的
 *              dphi0/dt（rad/s）；首拍置 0；奇异 / 提前 return / dt 不足的拍
 *              保持上一拍值，dt 累积到下一次有效解算。
 *              旧的"对 theta 直接差分"实现在 fivebar.c 中以 #if 0 保留。
 *
 * 单位统一：theta = rad，dtheta = rad/s，omega0 = rad/s，L0 = m，L0_dot = m/s，
 * 与 lqr.h 的状态契约（rad / rad/s / m / m/s）一致，可直接填 LQR 状态向量。
 *
 * @param fivebar          待更新的解算结构体（theta、dtheta 为输出）。
 * @param body_pitch       机体俯仰角（rad，传 EKF.pitch_rad）。
 * @param dt_s             距上一拍的采样间隔（s），由上层用 DWT 实测传入。
 * @param side             右腿 / 左腿，决定读取哪两台 DM 电机的反馈。
 */
void fivebar_forward_kinematics(FiveBar_dynamic_t *fivebar, float body_pitch, float pitch_omega,
                                float dt_s, side_t side);

void fivebar_inverse_kinematics(FiveBar_dynamic_t *fivebar, dm_motor_t *dm_motor_data);

/* 摆杆角 theta 的计算已并入 fivebar_forward_kinematics()：调用时把 EKF.pitch_rad
 * 作为 body_pitch 传入（rad），结果从 fivebar->theta 读取（rad）。 */

#endif