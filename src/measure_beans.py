"""実豆の実測値を sim の仮定 (UQ範囲) と照合する集計スクリプト。

使い方:
  python measure_beans.py beans.csv [friction.csv]

beans.csv の列: length_mm,width_mm,thickness_mm,mass_g  (1行=1粒、30粒目安)
friction.csv の列: slip_angle_deg  (1行=1回、傾斜台で滑り始めた角度。μ=tanθ)

判定は「sim の UQ 範囲に入っているか」。外れた項目があれば、どの定数を
どう広げるべきかを表示する (定数の変更自体はここではしない)。
"""

from __future__ import annotations

import csv
import math
import sys

# sim 側の想定 (bean_physics.py / benchmark の UQ 範囲と対応)
DIAM_RANGE = (6.0, 11.5)          # 豆の公称直径 mm (ホールドアウト評価の分布)
LENGTH_FACTOR = (1.0, 1.15)       # 長径 = 直径 × U(1.0, 1.15)
WIDTH_RATIO = (0.76, 0.88)        # 幅 = 長径 × U(0.76, 0.88)
THICK_RATIO = (0.72, 0.88)        # 厚み = 幅 × U(0.72, 0.88)
EFFECTIVE_DENSITY = 1.15 * 0.9    # 密度 × 充填率 = 1.035 g/cm3
MASS_UQ = (0.85, 1.18)            # UQ の質量ばらつき
MU_RANGE = (0.25, 0.45)           # UQ の先端摩擦範囲


def _check(name: str, values: list[float], lo: float, hi: float, unit: str) -> bool:
    vmin, vmax = min(values), max(values)
    mean = sum(values) / len(values)
    ok = lo <= vmin and vmax <= hi
    print(f"{name:<14} 実測 min {vmin:.3f} / 平均 {mean:.3f} / max {vmax:.3f} {unit}  "
          f"想定 [{lo:.3f}, {hi:.3f}]  {'PASS' if ok else 'FAIL -> 想定範囲の見直しが必要'}")
    return ok


def main() -> int:
    if len(sys.argv) < 2:
        print(__doc__)
        return 2
    rows = list(csv.DictReader(open(sys.argv[1])))
    if not rows:
        print("beans.csv が空です")
        return 2
    L = [float(r["length_mm"]) for r in rows]
    W = [float(r["width_mm"]) for r in rows]
    T = [float(r["thickness_mm"]) for r in rows]
    M = [float(r["mass_g"]) for r in rows]
    print(f"豆 {len(rows)} 粒を集計 (30粒で約±の目安。%級の主張には粒数が足りない点に注意)")

    ok = True
    # 長径は「直径×(1.0..1.15)」なので、想定は直径範囲を長径側に広げたもの
    ok &= _check("長径", L, DIAM_RANGE[0] * LENGTH_FACTOR[0],
                 DIAM_RANGE[1] * LENGTH_FACTOR[1], "mm")
    ok &= _check("幅/長径", [w / l for w, l in zip(W, L)], *WIDTH_RATIO, "")
    ok &= _check("厚み/幅", [t / w for t, w in zip(T, W)], *THICK_RATIO, "")
    ok &= _check("質量", M, 0.05, 0.60, "g")
    # 実効密度 (質量 / 楕円体積) が sim の 1.035 × UQ範囲 に入るか
    dens = []
    for l, w, t, m in zip(L, W, T, M):
        vol = (4 / 3) * math.pi * (l / 2) * (w / 2) * (t / 2) / 1000.0
        dens.append(m / vol)
    ok &= _check("実効密度", dens, EFFECTIVE_DENSITY * MASS_UQ[0],
                 EFFECTIVE_DENSITY * MASS_UQ[1], "g/cm3")

    if len(sys.argv) >= 3:
        frows = list(csv.DictReader(open(sys.argv[2])))
        mus = [math.tan(math.radians(float(r["slip_angle_deg"]))) for r in frows]
        print(f"摩擦 {len(mus)} 回を集計")
        ok &= _check("摩擦係数μ", mus, *MU_RANGE, "")

    print("総合:", "全項目 PASS (sim の想定内で実測が収まった)" if ok
          else "範囲外あり -> 外れた項目の定数/ UQ範囲を広げてホールドアウト再評価")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
