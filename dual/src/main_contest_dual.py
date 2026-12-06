"""両腕版の本番エントリ: 2本のアームで pick/place をパイプライン実行する.

構造:
  - アームごとに ToolHand + アーム + PickAndPlace を持つ
  - 元の皿ゾーン (pick) と先の皿ゾーン (place) は同時に1本だけ
    (asyncio.Lock)。ゾーン間の運搬は並行する
  - 豆キューは共有し、検出は片方のアームが運搬中に済ませておく

sim の制限時間は壁時計ではなく、フェーズ実測から組み立てた
パイプラインの makespan (dual_arm.simulate_pipeline) で数える。
実機では壁時計 (制限時間) でそのまま動く。

使い方:
  シミュレーション:  python main_contest_dual.py --sim --duration 300 --beans 600
  実機:              python main_contest_dual.py  (G1-D の両腕 + ハンド2台が前提)

前提: ハンド2台 (Revo2 Touch ×2)。ルール上の可否は主催者確認が要る。
実機の G1DArm は左右で2インスタンス作るが、DDS の初期化と rt/arm_sdk の
送信は g1d_arm._ArmSdkBus が1本にまとめる (2026-12-06 修正。以前は2つの
パブリッシャが互いの腕を kp=0 で上書きし合う構成だった)。

インターロック (--interlock):
  zones     元皿/先皿ゾーンだけをロックし、移動は重ねる (sim の既定)。
            両腕の経路が干渉しないことを実機で確かめてから使う
  exclusive 作業空間に入れる腕は常に1本 (approach〜release を1つのロックで)。
            実機の既定。もう片腕はホームで待つ。速度は単腕並みだが安全
担当分け (--split): 各腕は元皿の自分側半分の豆を優先して取る (腕が
皿の上で交差しにくい)。自分側が空なら反対側も取る。
"""
from __future__ import annotations

import argparse
import asyncio
import random
import time
from collections import Counter

from arm_controller import SimulatedArm
from config import DEFAULT, hand_config_for
from dual_arm import simulate_pipeline
from perception import SimulatedPerception
from pick_and_place import PickAndPlace, PickOutcome, PickResult
from tool_controller import ToolHand


async def run_dual(sim: bool, duration: float, n_beans: int, seed: int | None,
                   tool: str = "tweezers", mount: str = "jig",
                   interlock: str | None = None, split: bool = True) -> tuple[Counter, dict]:
    cfg = DEFAULT
    interlock = interlock or ("zones" if sim else "exclusive")
    assert interlock in ("zones", "exclusive"), interlock
    sides = ("right", "left")
    hands, arms = [], []
    if sim:
        for i, side in enumerate(sides):
            hands.append(ToolHand(hand_config_for(side, cfg.hand), tool=tool, mount=mount,
                                  sim=True, seed=(seed or 42) + i * 131, fast=True))
            arms.append(SimulatedArm(fast=True))
        perception = SimulatedPerception(cfg.arm, n_beans=n_beans, seed=seed)
    else:
        from perception import CameraPerception
        from real_setup import check_real_config, make_arm, measure_plates

        check_real_config(cfg)
        perception = CameraPerception(cfg.camera, cfg.arm)
        measure_plates(cfg, perception)
        for side in sides:
            # ハンドは腕ごとに別の HandConfig (ポート・スレーブID) を使う。
            # 以前は1つを共有していて、両方が右手のポートに繋ぎに行っていた
            hands.append(ToolHand(hand_config_for(side, cfg.hand), tool=tool, mount=mount,
                                  sim=False, seed=seed))
            try:
                arms.append(make_arm(cfg, side))
            except Exception:
                for a in arms:
                    a.close()
                perception.close()
                raise

    stats: Counter = Counter()
    samples: list[tuple[float, float, bool]] = []
    queue: list = []
    queue_lock = asyncio.Lock()
    src_lock = asyncio.Lock()   # 元の皿ゾーン
    tgt_lock = asyncio.Lock()   # 先の皿ゾーン
    wall_deadline = time.monotonic() + duration
    state = {"done": False}

    work_lock = asyncio.Lock()  # exclusive モード: 作業空間全体
    exclusive = interlock == "exclusive"
    plate_cy = cfg.arm.source_plate_xyz[1]

    def time_left() -> bool:
        if state["done"]:
            return False
        if sim:
            if not samples:
                return True
            return simulate_pipeline(samples, exclusive=exclusive)["makespan_sec"] < duration
        return time.monotonic() < wall_deadline

    def own_side(idx: int, bean) -> bool:
        # 右腕 (idx 0) は y が小さい側 (ロボットから見て右)、左腕は大きい側
        return (bean.y_mm <= plate_cy) if idx == 0 else (bean.y_mm > plate_cy)

    async def next_bean(idx: int):
        async with queue_lock:
            if not queue or not sim:
                # 実機は毎回撮り直す (取った豆の周りが動いている可能性)
                queue[:] = perception.detect()
            if not queue:
                return None
            k = 0
            if split:
                k = next((i for i, b in enumerate(queue) if own_side(idx, b)), 0)
            return queue.pop(k)

    async def one_cycle(idx: int, hand, arm, ep: int) -> None:
        """exclusive モードの1粒分: 4区間を直列に実行し、終わったらホームへ退く。"""
        bean = await next_bean(idx)
        if bean is None:
            stats["no_beans_left"] += 1
            state["done"] = True
            return
        if sim:
            hand._rng = random.Random((seed or 42) * 100000 + idx * 10000 + ep)
        worker = PickAndPlace(cfg, hand, arm, sim=sim)
        outcome = await worker.try_pick_and_place(bean)
        stats[outcome.result.value] += 1
        samples.append((worker.last_approach_est_sec, worker.last_grasp_est_sec,
                        worker.last_transport_est_sec, worker.last_release_est_sec,
                        outcome.result == PickResult.SUCCESS))
        if sim and outcome.result in (PickResult.SUCCESS, PickResult.CRUSHED):
            perception.remove(bean)
        if not sim and outcome.result == PickResult.SUCCESS:
            await arm.home()   # もう片腕に作業空間を空ける

    async def arm_worker(idx: int) -> None:
        hand, arm = hands[idx], arms[idx]
        ep = 0
        while time_left():
            if exclusive:
                # 作業空間に入るのは1本だけ。待っている腕はホームにいる
                ep += 1
                async with work_lock:
                    await one_cycle(idx, hand, arm, ep)
                continue
            bean = await next_bean(idx)
            if bean is None:
                stats["no_beans_left"] += 1
                state["done"] = True
                break
            ep += 1
            if sim:
                hand._rng = random.Random((seed or 42) * 100000 + idx * 10000 + ep)
            worker = PickAndPlace(cfg, hand, arm, sim=sim)
            # approach と transport はロックなし (ゾーン外の移動)。
            # grasp と release だけゾーンロックする
            ast = await worker.approach(bean)
            async with src_lock:
                gst = await worker.grasp(ast)
            if isinstance(gst, PickOutcome):
                stats[gst.result.value] += 1
                samples.append((worker.last_approach_est_sec, worker.last_grasp_est_sec,
                                0.0, 0.0, False))
                if sim and gst.result == PickResult.CRUSHED:
                    perception.remove(bean)
                continue
            pst = await worker.transport(gst)
            if isinstance(pst, PickOutcome):
                stats[pst.result.value] += 1
                samples.append((worker.last_approach_est_sec, worker.last_grasp_est_sec,
                                worker.last_transport_est_sec, 0.0, False))
                continue
            async with tgt_lock:
                outcome = await worker.release(pst)
            stats[outcome.result.value] += 1
            samples.append((worker.last_approach_est_sec, worker.last_grasp_est_sec,
                            worker.last_transport_est_sec, worker.last_release_est_sec,
                            outcome.result == PickResult.SUCCESS))
            if sim and outcome.result in (PickResult.SUCCESS, PickResult.CRUSHED):
                perception.remove(bean)

    try:
        for h in hands:
            await h.connect()
        await asyncio.gather(*(arm_worker(i) for i in range(2)))
    finally:
        try:
            for h in hands:
                await h.close()
        finally:
            if not sim:
                for a in arms:
                    a.close()
                perception.close()
    return stats, simulate_pipeline(samples, exclusive=exclusive)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sim", action="store_true")
    ap.add_argument("--duration", type=float, default=DEFAULT.duration_sec)
    ap.add_argument("--beans", type=int, default=600)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--tool", choices=["tweezers", "chopsticks"], default="tweezers")
    ap.add_argument("--mount", choices=["hand", "jig"], default="jig")
    ap.add_argument("--interlock", choices=["zones", "exclusive"], default=None,
                    help="既定: sim は zones、実機は exclusive")
    ap.add_argument("--no-split", action="store_true",
                    help="元皿の担当分け (腕ごとに自分側の半分を優先) をしない")
    args = ap.parse_args()

    stats, pipe = asyncio.run(run_dual(args.sim, args.duration, args.beans,
                                       args.seed, args.tool, args.mount,
                                       interlock=args.interlock, split=not args.no_split))
    total_ok = stats.get(PickResult.SUCCESS.value, 0)
    print("=== 結果 (両腕) ===")
    for k, v in sorted(stats.items()):
        print(f"{k}: {v}")
    print(f"移せた豆: {total_ok} 粒 / {args.duration:.0f} 秒 (パイプライン makespan "
          f"{pipe['makespan_sec']:.1f} 秒, {pipe['sec_per_bean']:.2f} 秒/粒)")


if __name__ == "__main__":
    main()
