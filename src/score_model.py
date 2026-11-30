"""スコア試算: 5分で何粒移せるか.

モデル: 失敗も1サイクル分の時間を消費するとみなす。
  期待粒数 = 制限時間(300秒) × 成功率 ÷ サイクル秒
使い方: python score_model.py
"""
from __future__ import annotations

CYCLES = [2.5, 3.0, 4.0, 5.0, 6.0, 8.0]
RATES = [0.62, 0.90, 0.95, 0.99, 1.00]


def beans(cycle_sec: float, rate: float, total_sec: float = 300.0) -> float:
    return total_sec * rate / cycle_sec


def main() -> None:
    print("期待粒数 = 300秒 × 成功率 ÷ サイクル秒 (失敗も時間を消費)")
    header = "cycle\\rate | " + " | ".join(f"{r:.0%}" for r in RATES)
    print(header)
    print("-" * len(header))
    for c in CYCLES:
        row = " | ".join(f"{beans(c, r):5.0f}" for r in RATES)
        print(f"{c:4.1f}秒    | {row}")
    print()
    print(f"目標ライン 3秒/粒・99% -> {beans(3.0, 0.99):.0f} 粒")
    print("現状sim  (成功率100%到達後) サイクル短縮が残課題:")
    for c in (3.0, 4.0, 5.0):
        print(f"  {c:.0f}秒/粒・100% -> {beans(c, 1.0):.0f} 粒")


if __name__ == "__main__":
    main()
