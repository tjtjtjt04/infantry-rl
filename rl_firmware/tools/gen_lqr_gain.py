"""
LQR 增益表生成脚本 —— 由 WBR_modeling.html / WBR_control.html 的模型推导出
lqr.c 里那张 K(ll, lr) 六项多项式系数表。

与 code-1795604032539.py 的关系
-------------------------------
两者算的是同一个东西：同一组物理参数、同一组腿部拟合数据、同一组线性化动力学
方程、同一个 Q/R、同一张 13x13 腿长网格、同一个 6 项多项式基。区别只在求导方式：

  原脚本：sympy.linsolve 解 13 元方程组 -> 对结果 sp.diff 求雅可比 -> lambdify
  本脚本：注意到 θ 与 u 只出现在方程组的常数项里（系数矩阵 M 与 θ、u 无关），
          于是对每个腿长点只做一次 M 的 LU 分解，A/B 的各列由隐函数微分直接解出
              ∂z/∂θ_k = M⁻¹ · (∂c/∂θ_k),   ∂z/∂u_j = M⁻¹ · (∂c/∂u_j)

两者数学上完全等价（M 与 θ、u 无关时，上述就是精确导数，不是近似），但本脚本
每个腿长点只需 8 次前代/回代，不必做任何符号运算。

状态/输入约定（与文档 4 节、控制文档式 (3.1)(3.5) 一致）
--------------------------------------------------------
  x = [s, ds, phi, dphi, th_ll, dth_ll, th_lr, dth_lr, th_b, dth_b]^T
        m  m/s  rad rad/s   rad   rad/s     rad   rad/s    rad   rad/s
  u = [T_lw,l, T_lw,r, T_bl,l, T_bl,r]^T   (N·m)
  K(l_l, l_r) = K1 + K2·l_l + K3·l_l² + K4·l_r + K5·l_r² + K6·l_l·l_r
  u = K · (x_ref − x)

用法
----
  python tools/gen_lqr_gain.py                 # 打印报告 + 系数表
  python tools/gen_lqr_gain.py --inject        # 把系数表写回 User/src/lqr.c 的
                                               # AUTO-GENERATED 区块（推荐）
"""

import argparse
import re
import sys
from pathlib import Path

import numpy as np
from scipy.linalg import solve_continuous_are

# ==========================================================================
# 1. 机器人物理参数（与 code-1795604032539.py 完全一致）
# ==========================================================================
G_VAL = 9.81
MB_VAL = 15.680
RL_VAL = 0.4445 / 2.0      # 轮距/2
RW_VAL = 0.068             # 驱动轮半径
MW_VAL = 0.283             # 驱动轮质量
IW_VAL = 462.599e-6        # 驱动轮转动惯量
ML_VAL = 1.768             # 单侧摆杆质量
LC_VAL = 8.61e-3           # 机体质心到转轴距离
IB_VAL = 342066.040e-6     # 机体俯仰转动惯量 Iyy
IZ_VAL = 269087.763e-6     # 机体偏航转动惯量 Izz

# ==========================================================================
# 2. 腿部离散数据与二次拟合 lw(l), lb(l), Il(l)
# ==========================================================================
# [L0(mm), lw(mm), lb(mm), Il(kg·mm²)]
RAW_DATA = np.array([
    [385.81, 135.223, 250.587, 38734.117],
    [375.00, 131.553, 243.447, 39073.634],
    [365.00, 128.305, 236.695, 39314.187],
    [355.00, 125.155, 229.845, 39508.139],
    [345.00, 122.082, 222.918, 39667.880],
    [335.00, 119.074, 215.926, 39800.943],
    [325.00, 116.123, 208.877, 39912.258],
    [315.00, 113.226, 201.774, 40005.200],
    [305.00, 110.380, 194.620, 40082.138],
    [295.00, 107.587, 187.413, 40144.742],
    [285.00, 104.845, 180.155, 40194.157],
    [275.00, 102.158, 172.842, 40231.112],
    [265.00,  99.530, 165.470, 40255.976],
    [255.00,  96.964, 158.036, 40268.779],
    [245.00,  94.466, 150.534, 40269.212],
    [235.00,  92.045, 142.955, 40256.591],
    [225.00,  89.711, 135.289, 40229.792],
    [215.00,  87.474, 127.526, 40187.147],
    [205.00,  85.352, 119.648, 40126.279],
    [195.00,  83.364, 111.636, 40043.845],
    [185.00,  81.536, 103.464, 39935.130],
    [175.00,  79.904,  95.096, 39793.409],
    [165.00,  78.516,  86.484, 39608.847],
    [155.00,  77.438,  77.562, 39366.578],
    [145.00,  76.771,  68.229, 39043.010],
    [135.00,  76.675,  58.325, 38598.049],
    [134.12,  76.702,  57.418, 38550.994],
])

P_LW = np.polyfit(RAW_DATA[:, 0] * 1e-3, RAW_DATA[:, 1] * 1e-3, 2)
P_LB = np.polyfit(RAW_DATA[:, 0] * 1e-3, RAW_DATA[:, 2] * 1e-3, 2)
P_IL = np.polyfit(RAW_DATA[:, 0] * 1e-3, RAW_DATA[:, 3] * 1e-6, 2)

# ==========================================================================
# 3. 线性化动力学：13x13 系数矩阵 M 与常数项 c
# ==========================================================================
# 未知量顺序（= lqr.c 求解器里的 z 向量）
#   0 dd_s  1 dd_phi  2 dd_th_ll  3 dd_th_lr  4 dd_th_b
#   5 dd_th_wl  6 dd_th_wr  7 fl  8 fr  9 Fws,l  10 Fws,r  11 Fbs,l  12 Fbs,r
DD_S, DD_PHI, DD_TH_LL, DD_TH_LR, DD_TH_B, DD_TH_WL, DD_TH_WR, FL, FR, FWS_L, FWS_R, FBS_L, FBS_R = range(13)
Z_COUNT = 13

# 输出行（状态加速度）在 z 里的下标
ACC_INDEX = (DD_S, DD_PHI, DD_TH_LL, DD_TH_LR, DD_TH_B)

# θ 与 u 在 c 里的方向数
THETA_COUNT = 3   # [th_ll, th_lr, th_b]
INPUT_COUNT = 4   # [T_lw,l, T_lw,r, T_bl,l, T_bl,r]


def build_system(leg_l, leg_r):
    """按腿长 (l_l, l_r) 组装 M (13x13) 与 c 的四个线性分量。

    返回 (M, c_theta[3], c_u[4])，其中
        M·z = c_theta[0]·th_ll + c_theta[1]·th_lr + c_theta[2]·th_b
              + c_u[0]·T_lw,l + c_u[1]·T_lw,r + c_u[2]·T_bl,l + c_u[3]·T_bl,r
    """
    lw_l, lb_l, il_l = np.polyval(P_LW, leg_l), np.polyval(P_LB, leg_l), np.polyval(P_IL, leg_l)
    lw_r, lb_r, il_r = np.polyval(P_LW, leg_r), np.polyval(P_LB, leg_r), np.polyval(P_IL, leg_r)

    mb, mw, ml = MB_VAL, MW_VAL, ML_VAL
    rw, rl, lc = RW_VAL, RL_VAL, LC_VAL
    iw, ib, iz, g = IW_VAL, IB_VAL, IZ_VAL, G_VAL

    # 竖直方向平衡（小角度下 dd_hb = dd_hl = 0，且左右支持力相等，式 3.10）
    fbh = 0.5 * mb * g
    fwh = fbh + ml * g

    mat = np.zeros((Z_COUNT, Z_COUNT))
    c_theta = [np.zeros(Z_COUNT) for _ in range(THETA_COUNT)]
    c_u = [np.zeros(Z_COUNT) for _ in range(INPUT_COUNT)]

    # ---- 驱动轮平动与转动（3.1、3.2）：左右各两行 ----
    mat[0, DD_TH_WL] = mw * rw
    mat[0, FL] = -1.0
    mat[0, FWS_L] = 1.0

    mat[1, DD_TH_WR] = mw * rw
    mat[1, FR] = -1.0
    mat[1, FWS_R] = 1.0

    mat[2, DD_TH_WL] = iw
    mat[2, FL] = rw
    c_u[0][2] = 1.0                     # +T_lw,l

    mat[3, DD_TH_WR] = iw
    mat[3, FR] = rw
    c_u[1][3] = 1.0                     # +T_lw,r

    # ---- 左右腿平动（3.3）：dd_sl = Rw·dd_th_w + lw·dd_th_l ----
    mat[4, DD_TH_WL] = ml * rw
    mat[4, DD_TH_LL] = ml * lw_l
    mat[4, FWS_L] = -1.0
    mat[4, FBS_L] = 1.0

    mat[5, DD_TH_WR] = ml * rw
    mat[5, DD_TH_LR] = ml * lw_r
    mat[5, FWS_R] = -1.0
    mat[5, FBS_R] = 1.0

    # ---- 左右腿转动（3.5，线性化后） ----
    mat[6, DD_TH_LL] = il_l
    mat[6, FWS_L] = lw_l
    mat[6, FBS_L] = lb_l
    c_theta[0][6] = fwh * lw_l + fbh * lb_l
    c_u[0][6] = -1.0                    # −T_lw,l
    c_u[2][6] = 1.0                     # +T_bl,l

    mat[7, DD_TH_LR] = il_r
    mat[7, FWS_R] = lw_r
    mat[7, FBS_R] = lb_r
    c_theta[1][7] = fwh * lw_r + fbh * lb_r
    c_u[1][7] = -1.0                    # −T_lw,r
    c_u[3][7] = 1.0                     # +T_bl,r

    # ---- 机体平动（3.6）：dd_sb = (Rw/2)(dd_th_wl + dd_th_wr) + (l_l/2)dd_th_ll + (l_r/2)dd_th_lr ----
    mat[8, DD_TH_WL] = 0.5 * mb * rw
    mat[8, DD_TH_WR] = 0.5 * mb * rw
    mat[8, DD_TH_LL] = 0.5 * mb * leg_l
    mat[8, DD_TH_LR] = 0.5 * mb * leg_r
    mat[8, FBS_L] = -1.0
    mat[8, FBS_R] = -1.0

    # ---- 机体俯仰（3.8，线性化后） ----
    mat[9, DD_TH_B] = ib
    mat[9, FBS_L] = lc
    mat[9, FBS_R] = lc
    c_theta[2][9] = 2.0 * fbh * lc      # (Fbh,l + Fbh,r)·lc·th_b
    c_u[2][9] = -1.0                    # −T_bl,l
    c_u[3][9] = -1.0                    # −T_bl,r

    # ---- 偏航动力学（3.9）：Iz·dd_phi = (−fl + fr)·Rl ----
    mat[10, DD_PHI] = iz
    mat[10, FL] = rl
    mat[10, FR] = -rl

    # ---- 运动学约束（2.10、2.12） ----
    mat[11, DD_S] = 1.0
    mat[11, DD_TH_WL] = -0.5 * rw
    mat[11, DD_TH_WR] = -0.5 * rw

    mat[12, DD_PHI] = 1.0
    mat[12, DD_TH_WL] = 0.5 * rw / rl
    mat[12, DD_TH_WR] = -0.5 * rw / rl
    mat[12, DD_TH_LL] = 0.5 * leg_l / rl
    mat[12, DD_TH_LR] = -0.5 * leg_r / rl

    return mat, c_theta, c_u


def get_ab(leg_l, leg_r):
    """由 M·z = c 解出 A、B：A = ∂ż/∂x（在 θ=0 处线性化），B = ∂ż/∂u。"""
    mat, c_theta, c_u = build_system(leg_l, leg_r)

    # 同一组系数矩阵，8 个右端项一次解完（M 与 θ、u 无关 -> 求导即解一个方程组）
    rhs = np.column_stack(c_theta + c_u)          # (13, 7)
    dz = np.linalg.solve(mat, rhs)                # (13, 7), 列序 [θl, θr, θb, u1..u4]

    a = np.zeros((10, 10))
    b = np.zeros((10, 4))

    # 位置导数 = 速度
    for i in range(5):
        a[2 * i, 2 * i + 1] = 1.0

    # 加速度行对 θ_ll / θ_lr / θ_b 的偏导（状态列 4 / 6 / 8）
    for row, acc in enumerate(ACC_INDEX):
        a[2 * row + 1, 4] = dz[acc, 0]
        a[2 * row + 1, 6] = dz[acc, 1]
        a[2 * row + 1, 8] = dz[acc, 2]

    # 加速度行对 u 的偏导
    for row, acc in enumerate(ACC_INDEX):
        for j in range(INPUT_COUNT):
            b[2 * row + 1, j] = dz[acc, THETA_COUNT + j]

    return a, b

# ==========================================================================
# 4. LQR 权重与工作空间网格
# ==========================================================================
# 状态: [s, ds, phi, dphi, th_ll, dth_ll, th_lr, dth_lr, th_b, dth_b]
Q = np.diag([100.0, 1.0, 200.0, 1.0, 1.0, 1.0, 1.0, 1.0, 200.0, 1.0])
# 输入: [T_lw,l, T_lw,r, T_bl,l, T_bl,r]
R = np.diag([1.5, 1.5, 0.2, 0.2])

L_MIN = 0.14      # 网格下限 (m)，也是 lqr.c 里 K 的有效腿长下限
L_MAX = 0.38      # 网格上限 (m)
L_GRID_COUNT = 13


def basis(l_l, l_r):
    """六项多项式基，顺序对应式 (3.5) 的 K_K,1 ~ K_K,6。"""
    return np.array([1.0, l_l, l_l ** 2, l_r, l_r ** 2, l_l * l_r])


def solve_grid():
    grid = np.linspace(L_MIN, L_MAX, L_GRID_COUNT)
    phi_rows = []
    k_rows = []
    k_ref = []
    for l_l in grid:
        for l_r in grid:
            a, b = get_ab(l_l, l_r)
            p = solve_continuous_are(a, b, Q, R)
            k = np.linalg.inv(R) @ b.T @ p
            phi_rows.append(basis(l_l, l_r))
            k_rows.append(k.reshape(-1))
            k_ref.append(k)
    return grid, np.array(phi_rows), np.array(k_rows), np.array(k_ref)


def fit_coeffs(phi, k_all):
    coeffs_flat, *_ = np.linalg.lstsq(phi, k_all, rcond=None)
    return coeffs_flat


def main():
    parser = argparse.ArgumentParser(description="生成 lqr.c 的 K(ll,lr) 系数表")
    parser.add_argument("--inject", action="store_true",
                        help="把系数表写回 User/src/lqr.c 的 AUTO-GENERATED 区块")
    parser.add_argument("--target", default=None,
                        help="lqr.c 路径（默认按脚本位置推断 User/src/lqr.c）")
    args = parser.parse_args()

    print("=== 腿部参数二次拟合（SI 单位） ===")
    print(f"lw(l) = {P_LW[0]:.6f}*l^2 + {P_LW[1]:.6f}*l + {P_LW[2]:.6f}")
    print(f"lb(l) = {P_LB[0]:.6f}*l^2 + {P_LB[1]:.6f}*l + {P_LB[2]:.6f}")
    print(f"Il(l) = {P_IL[0]:.6f}*l^2 + {P_IL[1]:.6f}*l + {P_IL[2]:.6f}")

    grid, phi, k_all, k_ref = solve_grid()
    coeffs_flat = fit_coeffs(phi, k_all)
    k_pred = phi @ coeffs_flat
    max_err = np.max(np.abs(k_pred - k_all))
    rel = max_err / np.max(np.abs(k_all))
    print(f"\n=== LQR 增益 ===")
    print(f"网格 {L_GRID_COUNT}x{L_GRID_COUNT} = {len(phi)} 点, 腿长 [{L_MIN}, {L_MAX}] m")
    print(f"拟合最大绝对误差: {max_err:.6f}  (相对 {rel * 100:.3f}%)")
    print(f"K 元素最大幅值: {np.max(np.abs(k_all)):.3f}")

    # 中位腿长的参考 K，便于和 Python 原脚本对拍
    a_mid, b_mid = get_ab(0.25, 0.25)
    p_mid = solve_continuous_are(a_mid, b_mid, Q, R)
    k_mid = np.linalg.inv(R) @ b_mid.T @ p_mid
    np.set_printoptions(precision=4, suppress=True, linewidth=200)
    print("\n腿长 (0.25, 0.25) 的 K (4x10):")
    print(k_mid)
    print("\n同一腿长下多项式重构的 K (4x10):")
    print((basis(0.25, 0.25)[None, :] @ coeffs_flat).reshape(4, 10))

    # 闭环稳定性抽查
    print("\n=== 闭环极点抽查 (Re(eig(A-BK))) ===")
    for l_l, l_r in [(0.14, 0.14), (0.20, 0.26), (0.26, 0.20), (0.32, 0.32), (0.38, 0.38)]:
        a, b = get_ab(l_l, l_r)
        k = (basis(l_l, l_r)[None, :] @ coeffs_flat).reshape(4, 10)
        eig = np.linalg.eigvals(a - b @ k)
        print(f"  l=({l_l:.2f},{l_r:.2f})  max Re = {np.max(eig.real):+.4f}")

    coeffs = coeffs_flat.reshape(6, 4, 10)
    snippet = emit_c(coeffs)

    target = Path(args.target) if args.target else \
        Path(__file__).resolve().parent.parent / "User" / "src" / "lqr.c"
    if args.inject:
        if not target.exists():
            print(f"错误：找不到 {target}", file=sys.stderr)
            return 1
        text = target.read_text(encoding="utf-8")
        pattern = re.compile(
            r"(/\* BEGIN AUTO-GENERATED GAIN TABLE.*?\*/\n)(.*?)(/\* END AUTO-GENERATED GAIN TABLE \*/)",
            re.DOTALL)
        if not pattern.search(text):
            print(f"错误：{target} 里没有 AUTO-GENERATED 标记区块", file=sys.stderr)
            return 1
        text = pattern.sub(lambda m: m.group(1) + snippet + "\n" + m.group(3), text)
        target.write_text(text, encoding="utf-8", newline="\n")
        print(f"\n已写入 {target}")
    else:
        print("\n=== C 系数表 ===")
        print(snippet)
    return 0


def emit_c(coeffs):
    """生成 6x4x10 的 C 初始化表（[多项式项][输出][状态]）。"""
    names_u = ("T_lw,l (u1)", "T_lw,r (u2)", "T_bl,l (u3)", "T_bl,r (u4)")
    names_term = ("1", "l_l", "l_l^2", "l_r", "l_r^2", "l_l*l_r")
    lines = []

    for term in range(coeffs.shape[0]):
        lines.append(f"    {{   /* [{term}] {names_term[term]} */")
        for row in range(coeffs.shape[1]):
            values = ", ".join(f"{v: .8g}f" for v in coeffs[term, row])
            head = "        {" if row == 0 else "         {"
            tail = "},   " if row != coeffs.shape[1] - 1 else "}    "
            lines.append(f"{head} {values} {tail}/* {names_u[row]} */")
        lines.append("    }," if term != coeffs.shape[0] - 1 else "    }")
    return "\n".join(lines)


if __name__ == "__main__":
    raise SystemExit(main())
