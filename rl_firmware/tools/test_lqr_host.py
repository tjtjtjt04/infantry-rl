"""
lqr.c 宿主机对拍测试。

做三件事：
  1) 用宿主机 gcc 把 User/src/lqr.c 和 build/lqr_host_test.c 编译成 PC 程序并运行，
     拿到 lqr_calc() 的实际输出；
  2) 从 User/src/lqr.c 里把 AUTO-GENERATED 的系数表解析出来，在 numpy 里按
     u = K(l_l,l_r)·(x_ref − x) 独立复算一遍；
  3) 逐 case 比较两者。

之所以"解析 lqr.c 里的表"而不是从生成脚本里再算一次：这样校验的是 C 代码对
系数表的**下标顺序、基函数顺序、误差符号、输出顺序**的理解，而不只是数学。
"""

import re
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
LQR_C = ROOT / "User" / "src" / "lqr.c"
TEST_C = ROOT / "build" / "lqr_host_test.c"
EXE = ROOT / "build" / "lqr_host_test.exe"

STATE_COUNT = 10
INPUT_COUNT = 4
TERM_COUNT = 6


def parse_table():
    """从 lqr.c 解析 [项][输出][状态] 的系数表。"""
    text = LQR_C.read_text(encoding="utf-8")
    begin = text.index("BEGIN AUTO-GENERATED GAIN TABLE")
    end = text.index("END AUTO-GENERATED GAIN TABLE")
    block = text[begin:end]

    # 去掉 C 注释后再抓所有数字，避免注释里的文字干扰
    block = re.sub(r"/\*.*?\*/", "", block, flags=re.DOTALL)
    values = re.findall(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?[fF]?", block)
    nums = [float(v.rstrip("fF")) for v in values]
    expected = TERM_COUNT * INPUT_COUNT * STATE_COUNT
    if len(nums) != expected:
        raise ValueError(f"系数个数 {len(nums)} != {expected}")
    return np.array(nums, dtype=np.float32).reshape(TERM_COUNT, INPUT_COUNT, STATE_COUNT)


def gain_at(table, l_l, l_r):
    """按 C 里同样的基函数顺序累加 K。"""
    phi = np.array([1.0, l_l, l_l * l_l, l_r, l_r * l_r, l_l * l_r], dtype=np.float32)
    k = np.zeros((INPUT_COUNT, STATE_COUNT), dtype=np.float32)
    for term in range(TERM_COUNT):
        k += table[term] * phi[term]
    return k


def build_and_run():
    cmd = ["gcc", str(LQR_C), str(TEST_C), f"-I{ROOT / 'User' / 'inc'}",
           "-O0", "-Wall", "-Wextra", "-o", str(EXE)]
    subprocess.run(cmd, check=True)
    out = subprocess.run([str(EXE)], check=True, capture_output=True, text=True).stdout
    cases = []
    for line in out.splitlines():
        m = re.match(
            r"CASE (\S+) ll (\S+) lr (\S+) valid (\d+) u (\S+) (\S+) (\S+) (\S+)", line)
        if not m:
            continue
        cases.append({
            "name": m.group(1),
            "ll": float(m.group(2)),
            "lr": float(m.group(3)),
            "valid": int(m.group(4)),
            "u": np.array([float(m.group(i)) for i in range(5, 9)], dtype=np.float32),
        })
    return cases


def main():
    table = parse_table()
    cases = build_and_run()
    print(f"解析到系数表 {table.shape}，共 {len(cases)} 个 case\n")

    # 与 C 测试里一致的输入（顺序、数值都必须一致）
    x_mix = np.array([0.12, -0.35, 0.07, 0.21, 0.05, -0.9, -0.04, 1.3, 0.03, -0.6])
    x_ref_speed = np.array([0.0, 0.8, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    x_zero = np.zeros(10)
    x_pitch = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.10, 0.0])

    inputs = {
        "nominal": (x_mix, x_ref_speed),
        "asym": (x_mix, x_zero),
        "extrap_low": (x_mix, x_zero),
        "zero_state": (x_zero, x_zero),
        "pitch_only": (x_pitch, x_zero),
        "bad_leg_zero": (x_mix, x_zero),
        "bad_leg_neg": (x_mix, x_zero),
        "nan_state": (x_mix, x_zero),
        "huge_leg": (x_mix, x_zero),
    }

    worst = 0.0
    failures = 0
    for case in cases:
        name = case["name"]
        x, x_ref = inputs[name]
        expect_valid = name in ("nominal", "asym", "extrap_low",
                                "zero_state", "pitch_only")

        if case["valid"] != int(expect_valid):
            print(f"FAIL {name}: valid={case['valid']} 期望 {int(expect_valid)}")
            failures += 1
            continue

        if expect_valid:
            k = gain_at(table, np.float32(case["ll"]), np.float32(case["lr"]))
            e = (x_ref - x).astype(np.float32)
            u_ref = (k @ e).astype(np.float32)
        else:
            u_ref = np.zeros(INPUT_COUNT, dtype=np.float32)

        err = np.max(np.abs(u_ref - case["u"]))
        scale = max(1.0, float(np.max(np.abs(u_ref))))
        worst = max(worst, err / scale)
        status = "ok  " if err / scale < 1e-5 else "FAIL"
        if status == "FAIL":
            failures += 1
        print(f"{status} {name:12s} ll={case['ll']:.3f} lr={case['lr']:.3f} "
              f"C={np.array2string(case['u'], precision=5)} "
              f"py={np.array2string(u_ref, precision=5)}  max|Δ|={err:.2e}")

    print(f"\n最大相对偏差 {worst:.2e}")
    if failures:
        print(f"FAIL：{failures} 个 case 不一致")
        return 1
    print("PASS：C 实现与独立复算一致")
    return 0


if __name__ == "__main__":
    sys.exit(main())
