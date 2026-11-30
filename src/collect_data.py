"""【廃止】 第1ラウンドの指ピンチ前提の学習用データ収集.

現行方針 (道具必須・力制御) とは前提が違う。共有 DEFAULT を直接
書き換える副作用もあるので使わないこと。記録として残してあるだけ。

学習用データ収集 (シミュレーションで試行を量産する版).

pinchの閉じ上限や締め量を振りながら試行し、成否を jsonl に残す。
実機では同じ形式で「試行パラメータ + 触覚ピーク + 成否」を記録する想定。
使い方: python collect_data.py --episodes 200 --out ../data/episodes.jsonl
"""
from __future__ import annotations

import argparse
import asyncio
import json
import random

from arm_controller import SimulatedArm
from config import DEFAULT
from hand_controller import Revo2Hand
from perception import SimulatedPerception
from pick_and_place import PickAndPlace


async def main_async(episodes: int, out_path: str, seed: int) -> None:
    rng = random.Random(seed)
    cfg = DEFAULT
    # 豆プールは検出の二乗計算があるので大きくしすぎない (実環境は数十粒)
    perception = SimulatedPerception(cfg.arm, n_beans=150, seed=seed)
    records = []
    for ep in range(episodes):
        # パラメータを振る: これが学習対象
        cfg.hand.pinch_close_max = rng.choice([750, 800, 850, 900])
        cfg.hand.squeeze_delta = rng.choice([20, 40, 60, 90])
        hand = Revo2Hand(cfg.hand, sim=True, seed=seed + ep)
        arm = SimulatedArm()
        bean = perception.detect()[0]
        outcome = await PickAndPlace(cfg, hand, arm, sim=True).try_pick_and_place(bean)
        touch = await hand.read_touch()
        records.append(
            {
                "episode": ep,
                "bean_diameter_mm": round(bean.diameter_mm, 2),
                "pinch_close_max": cfg.hand.pinch_close_max,
                "squeeze_delta": cfg.hand.squeeze_delta,
                "touch_thumb_peak": touch.normal_force.get("thumb", 0),
                "touch_index_peak": touch.normal_force.get("index", 0),
                "result": outcome.result.value,
            }
        )
        if outcome.result.value in ("success", "crushed"):
            perception.remove(bean)
    with open(out_path, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    ok = sum(1 for r in records if r["result"] == "success")
    print(f"{episodes} 試行 -> 成功 {ok} ({ok / episodes:.1%}) を {out_path} に保存")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=200)
    ap.add_argument("--out", default="../data/episodes.jsonl")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    asyncio.run(main_async(args.episodes, args.out, args.seed))


if __name__ == "__main__":
    main()
