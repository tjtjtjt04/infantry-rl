"""
A/B 对拍脚本 —— 校验 gen_lqr_gain.py 里"隐函数微分求 A/B"的实现是否正确。

做法
----
把 code-1795604032539.py 里的 13 个线性化动力学方程**原样**搬过来（符号形式），
但把物理参数和腿长直接代成数值，只保留 θ = [th_ll, th_lr, th_b] 与
u = [T_lwl, T_lwr, T_bll, T_blr] 为符号：

    1) sympy.linsolve 解 13 元方程组，得到 5 个加速度的解析表达式；
    2) 对 θ、u 求偏导，即为该腿长点的 A、B（其它偏导恒为 0）；
    3) 与 gen_lqr_gain.get_ab() 的数值结果逐元素比较。

两条路径的数学对象相同（同一组方程），只是求导手段不同，因此应当在浮点
精度内一致。
"""

import sys
from pathlib import Path

import numpy as np
import sympy as sp

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gen_lqr_gain as gen  # noqa: E402


def symbolic_ab(leg_l, leg_r):
    """按原脚本的符号推导求 (A, B)，参数取 leg_l / leg_r 处的数值。"""
    mb, mw, ml = gen.MB_VAL, gen.MW_VAL, gen.ML_VAL
    rw, rl, lc, g = gen.RW_VAL, gen.RL_VAL, gen.LC_VAL, gen.G_VAL
    iw, ib, iz = gen.IW_VAL, gen.IB_VAL, gen.IZ_VAL

    lw_l, lb_l, il_l = (float(np.polyval(p, leg_l)) for p in (gen.P_LW, gen.P_LB, gen.P_IL))
    lw_r, lb_r, il_r = (float(np.polyval(p, leg_r)) for p in (gen.P_LW, gen.P_LB, gen.P_IL))

    # 符号：3 个倾角 + 4 个输入 + 13 个未知量
    th_ll, th_lr, th_b = sp.symbols("th_ll th_lr th_b")
    t_lwl, t_lwr, t_bll, t_blr = sp.symbols("T_lwl T_lwr T_bll T_blr")

    dd_s, dd_phi = sp.symbols("dd_s dd_phi")
    dd_th_wl, dd_th_wr, dd_th_ll, dd_th_lr, dd_th_b = sp.symbols(
        "dd_th_wl dd_th_wr dd_th_ll dd_th_lr dd_th_b")
    fl, fr, fwsl, fwsr, fbsl, fbsr = sp.symbols("fl fr Fwsl Fwsr Fbsl Fbsr")

    # 竖直方向平衡（小角度下 dd_hb = dd_hl = 0）
    fbhl = sp.Rational(1, 2) * mb * g
    fbhr = sp.Rational(1, 2) * mb * g
    fwhl = fbhl + ml * g
    fwhr = fbhr + ml * g

    # 线性化运动学加速度关系
    dd_sb = (rw / 2) * (dd_th_wl + dd_th_wr) + (leg_l / 2) * dd_th_ll + (leg_r / 2) * dd_th_lr
    dd_sll = rw * dd_th_wl + lw_l * dd_th_ll
    dd_slr = rw * dd_th_wr + lw_r * dd_th_lr

    # ---- 以下 13 个方程与 code-1795604032539.py 的 eqs 逐行一致 ----
    eqs = [
        mw * rw * dd_th_wl - (fl - fwsl),
        mw * rw * dd_th_wr - (fr - fwsr),
        iw * dd_th_wl - (t_lwl - fl * rw),
        iw * dd_th_wr - (t_lwr - fr * rw),
        ml * dd_sll - (fwsl - fbsl),
        ml * dd_slr - (fwsr - fbsr),
        il_l * dd_th_ll - ((fwhl * lw_l + fbhl * lb_l) * th_ll
                           - (fwsl * lw_l + fbsl * lb_l) - t_lwl + t_bll),
        il_r * dd_th_lr - ((fwhr * lw_r + fbhr * lb_r) * th_lr
                           - (fwsr * lw_r + fbsr * lb_r) - t_lwr + t_blr),
        mb * dd_sb - (fbsl + fbsr),
        ib * dd_th_b - (-(t_bll + t_blr) - (fbsl + fbsr) * lc + (fbhl + fbhr) * lc * th_b),
        iz * dd_phi - (-fl + fr) * rl,
        dd_s - (rw / 2) * (dd_th_wl + dd_th_wr),
        dd_phi - ((rw / (2 * rl)) * (-dd_th_wl + dd_th_wr)
                  - (leg_l / (2 * rl)) * dd_th_ll + (leg_r / (2 * rl)) * dd_th_lr),
    ]

    unknowns = [dd_s, dd_phi, dd_th_ll, dd_th_lr, dd_th_b,
                dd_th_wl, dd_th_wr, fl, fr, fwsl, fwsr, fbsl, fbsr]
    sol = sp.linsolve(eqs, unknowns)
    sol_dict = dict(zip(unknowns, list(sol)[0]))

    acc_list = [dd_s, dd_phi, dd_th_ll, dd_th_lr, dd_th_b]
    states_q = [th_ll, th_lr, th_b]
    inputs_u = [t_lwl, t_lwr, t_bll, t_blr]
    state_cols = [4, 6, 8]

    a = sp.zeros(10, 10)
    b = sp.zeros(10, 4)
    for i in range(5):
        a[2 * i, 2 * i + 1] = 1

    for i, acc in enumerate(acc_list):
        expr = sol_dict[acc]
        for col, q_var in zip(state_cols, states_q):
            a[2 * i + 1, col] = sp.diff(expr, q_var)
        for col, u_var in enumerate(inputs_u):
            b[2 * i + 1, col] = sp.diff(expr, u_var)

    return (np.array(a.tolist(), dtype=float), np.array(b.tolist(), dtype=float))


def main():
    points = [(0.25, 0.25), (0.14, 0.38), (0.20, 0.26)]
    worst = 0.0
    for leg_l, leg_r in points:
        a_sym, b_sym = symbolic_ab(leg_l, leg_r)
        a_num, b_num = gen.get_ab(leg_l, leg_r)
        err_a = np.max(np.abs(a_sym - a_num))
        err_b = np.max(np.abs(b_sym - b_num))
        scale = max(np.max(np.abs(a_sym)), np.max(np.abs(b_sym)))
        worst = max(worst, err_a, err_b)
        print(f"l=({leg_l:.2f},{leg_r:.2f})  max|ΔA|={err_a:.3e}  max|ΔB|={err_b:.3e}  "
              f"量级={scale:.3f} 相对={max(err_a, err_b) / scale:.2e}")

    if worst < 1e-9:
        print("\nPASS：数值隐函数微分与符号求导逐元素一致")
        return 0
    print(f"\nFAIL：最大偏差 {worst:.3e}")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
