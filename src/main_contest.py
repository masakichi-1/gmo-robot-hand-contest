"""本番エントリ: 制限時間いっぱい豆を移し続ける自律ループ.

使い方:
  シミュレーション:  python main_contest.py --sim --duration 10
  実機:              python main_contest.py            (要: docs/calibration-procedure.md の設定)
"""
from __future__ import annotations

import argparse
import asyncio
import time
from collections import Counter

from arm_controller import SimulatedArm
from config import DEFAULT
from perception import SimulatedPerception
from pick_and_place import PickAndPlace, PickResult
from tool_controller import ToolHand


async def run(sim: bool, duration: float, n_beans: int, seed: int | None,
              tool: str = "tweezers", mount: str = "jig") -> Counter:
    cfg = DEFAULT
    cfg.duration_sec = duration
    # ルール上、豆は道具でつまむ。本番想定はピンセット+治具固定 (ベンチマークで決定)
    hand = ToolHand(cfg.hand, tool=tool, mount=mount, sim=sim, seed=seed, fast=sim)
    arm = SimulatedArm(fast=sim)
    if sim:
        perception = SimulatedPerception(cfg.arm, n_beans=n_beans, seed=seed)
    else:
        # 実機: G1-D のアーム + カメラ認識。足りない設定があれば動かす前に止める
        from perception import CameraPerception
        from real_setup import check_real_config, make_arm, measure_plates

        check_real_config(cfg)
        perception = CameraPerception(cfg.camera, cfg.arm)
        measure_plates(cfg, perception)
        arm = make_arm(cfg, cfg.g1d.side)

    stats: Counter = Counter()
    # sim では壁時計でなく推定時間で制限時間を数える。1試行ごとに
    # サイクル実時間 (並行した動作の重なりは差引済) を積算する。
    # ハンドとアームの est を単純に足すと重なり分を二重に数えてしまう
    wall_deadline = time.monotonic() + duration
    sim_clock = [0.0]

    def time_left() -> bool:
        if sim:
            return sim_clock[0] < duration
        return time.monotonic() < wall_deadline

    queue: list = []   # 検出結果のキュー。運搬中に次の豆が決まっている状態を保つ
    try:
        # 接続失敗でもアームを手放せるよう try の中で繋ぐ
        await hand.connect()
        while time_left():
            if not queue:
                queue = perception.detect()
            if not queue:
                stats["no_beans_left"] += 1
                break
            bean = queue.pop(0)
            if not sim:
                # 実機では取った豆の周りが動いている可能性があるので、
                # 先読みキューは使わず毎回撮り直す (撮影は数十ms)
                queue = []
            # 1粒あたりの試行は max_retries_per_bean+1 回まで。
            # 失敗したら再検出して (同じ豆とは限らない) 狙い直す
            for _attempt in range(cfg.max_retries_per_bean + 1):
                if not time_left():
                    break
                worker = PickAndPlace(cfg, hand, arm, sim=sim)
                outcome = await worker.try_pick_and_place(bean)
                sim_clock[0] += worker.last_cycle_est_sec
                stats[outcome.result.value] += 1
                if outcome.result == PickResult.SUCCESS:
                    if sim:
                        perception.remove(bean)
                    break  # キューの次の豆へ (再検出しない)
                if outcome.result == PickResult.CRUSHED:
                    if sim:
                        perception.remove(bean)
                    break  # 潰した豆は再挑戦しない
                queue = perception.detect()
                if not queue:
                    break
                bean = queue.pop(0)
    finally:
        # 例外/Ctrl-C でも、ハンドを開き、アームの arm_sdk を手放し、カメラを閉じる
        try:
            await hand.close()
        finally:
            if not sim:
                arm.close()
                perception.close()
    return stats


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sim", action="store_true", help="実機なしでシミュレーション")
    ap.add_argument("--duration", type=float, default=DEFAULT.duration_sec)
    ap.add_argument("--beans", type=int, default=30)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--tool", choices=["tweezers", "chopsticks"], default="tweezers")
    ap.add_argument("--mount", choices=["hand", "jig"], default="jig")
    args = ap.parse_args()

    stats = asyncio.run(run(args.sim, args.duration, args.beans, args.seed,
                            args.tool, args.mount))
    total_ok = stats.get(PickResult.SUCCESS.value, 0)
    print("=== 結果 ===")
    for k, v in sorted(stats.items()):
        print(f"{k}: {v}")
    print(f"移せた豆: {total_ok} 粒 / {args.duration:.0f} 秒")


if __name__ == "__main__":
    main()
