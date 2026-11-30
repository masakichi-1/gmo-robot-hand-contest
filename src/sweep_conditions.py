"""実験条件スイープ: 条件を1つずつ変えて把持ベンチマークを回し、表にする.

使い方: python sweep_conditions.py [--episodes 3000]
条件: アプローチ誤差 / 運搬加速度 / 先端摩擦 / 力目標 / センサ遅延 /
      保持方法 / 豆サイズ / ワースト複合
"""
from __future__ import annotations

import argparse

from benchmark_grasp import run

CONDITIONS = [
    ("標準 (jig, 誤差±4, μ0.35)", "jig", {}),
    ("誤差大 ±6mm", "jig", {"err_mm": 6.0}),
    ("誤差小 ±2mm", "jig", {"err_mm": 2.0}),
    ("加速度 高 (3.0-5.0)", "jig", {"accel": (3.0, 5.0)}),
    ("加速度 低 (1.0-2.0)", "jig", {"accel": (1.0, 2.0)}),
    ("摩擦 低 μ0.2 (油で滑る豆)", "jig", {"mu_tip": 0.2}),
    ("摩擦 高 μ0.5", "jig", {"mu_tip": 0.5}),
    ("力目標 低 300", "jig", {"force_target": 300}),
    ("力目標 高 370", "jig", {"force_target": 370}),
    ("センサ遅延なし", "jig", {"sensor_delay": False}),
    ("手持ち (治具なし)", "hand", {}),
    ("豆 小粒 5.0-7.5mm", "jig", {"diam": (5.0, 7.5)}),
    ("豆 大粒 8.0-12.0mm", "jig", {"diam": (8.0, 12.0)}),
    ("ワースト複合 (誤差6+高速+低摩擦+手持ち)", "hand",
     {"err_mm": 6.0, "accel": (3.0, 5.0), "mu_tip": 0.2}),
]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=3000)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--seed", type=int, default=1234)
    args = ap.parse_args()

    print(f"{'条件':<38} {'成功%':>8} {'潰し%':>7} {'落下%':>7} {'道具落%':>7} {'サイクル':>7}")
    for name, mount, ov in CONDITIONS:
        r = run(args.episodes, args.workers, args.seed, False, True,
                tool="tweezers", mount=mount, ov=ov)
        n = r["n"]
        c = r["counts"]
        ok = c.get("success", 0) / n * 100
        cr = c.get("crushed", 0) / n * 100
        dr = c.get("dropped", 0) / n * 100
        td = r["tool_drops"] / n * 100
        print(f"{name:<38} {ok:>8.3f} {cr:>7.3f} {dr:>7.3f} {td:>7.3f} "
              f"{r['cycle_mean']:>6.2f}s")
        others = {k: v for k, v in c.items()
                  if k not in ("success", "crushed", "dropped")}
        if others:
            print(f"{'':<38} その他: {dict(others)}")


if __name__ == "__main__":
    main()
