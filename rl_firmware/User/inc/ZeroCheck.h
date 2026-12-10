/**
 * @file    ZeroCheck.h
 * @brief   过零检测：角度 / 编码器计数跨 ±半圈折返时，把参考值搬到同一圈内
 */

#ifndef ZERO_CHECK_H
#define ZERO_CHECK_H

#ifdef __cplusplus
extern "C" {
#endif

/**
 * @brief 编码器计数过零检测（一圈 8192）。
 *        与 *target 相差超过半圈时，把 *now 加减一圈搬到 *target 附近，就地修正 *now。
 */
void zerocheckecd(float *target, float *now);

/**
 * @brief 角度过零检测（单位：度）。
 *        与 *now_angle 相差超过 180° 时，把 *target_angle 加减 360° 搬到同一圈，就地修正目标角。
 */
void zerocheckangle(float *target_angle, float *now_angle);

#ifdef __cplusplus
}
#endif

#endif /* ZERO_CHECK_H */
