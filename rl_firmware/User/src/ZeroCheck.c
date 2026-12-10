/**
 * @file    ZeroCheck.c
 * @brief   过零检测实现：处理角度 / 编码器计数在 ±半圈处折返造成的跳变
 *
 * 原文件里参数名被同名的局部变量重复定义（float target = *target;），编译不过；
 * 且 zerocheckecd 改的是局部副本、没有写回指针。这里按原意修正：
 *   - zerocheckecd：把 *now 加减一圈，写回 *now；
 *   - zerocheckangle：把 *target_angle 加减 360°，写回 *target_angle。
 */

#include "ZeroCheck.h"

/**
 * @brief 编码器计数过零检测（一圈 8192）。
 *
 * *target 与 *now 相差超过半圈时，把 *now 加减一圈搬到 *target 附近，
 * 消除跨零点时 ±8192 的跳变。结果写回 *now。
 *
 * @param target 目标计数（参考）
 * @param now    当前计数，就地修正
 */
void zerocheckecd(float *target, float *now)
{
    const float diff = *target - *now;

    if (diff > 4096.0f) /* 半圈编码器计数：8192 / 2 */
    {
        *now += 8192.0f;
    }
    else if (diff <= -4096.0f)
    {
        *now -= 8192.0f;
    }
}

/**
 * @brief 角度过零检测（单位：度）。
 *
 * *target_angle 与 *now_angle 相差超过 180° 时，把 *target_angle 加减 360°，
 * 使参考角落到当前角所在的那一圈内。结果写回 *target_angle。
 *
 * 注意：本函数调整的是"目标角"。若要把折返的测量角展开成连续角，可把本拍
 * 折返值当 target、上一拍连续值当 now 调用：函数会把本拍值搬到离上一拍最近
 * 的分支，再取回作为新的连续值（ekf_update() 里就是这么用的）。
 *
 * @param target_angle 目标角（度），就地修正
 * @param now_angle    当前角（度，参考）
 */
void zerocheckangle(float *target_angle, float *now_angle)
{
    const float diff = *target_angle - *now_angle;

    if (diff > 180.0f)
    {
        *target_angle -= 360.0f;
    }
    else if (diff <= -180.0f)
    {
        *target_angle += 360.0f;
    }
}
