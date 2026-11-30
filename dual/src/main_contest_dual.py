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
実機の G1DArm は左右で2インスタンス作るが、DDS の初期化
(ChannelFactoryInitialize) はプロセスで1回だけにすること (要統合確認)。
"""
from __future__ import annotations

import argparse
import asyncio
import random
import time
from collections import Counter

from arm_controller import SimulatedArm
from config import DEFAULT
from dual_arm import simulate_pipeline
from perception import SimulatedPerception
from pick_and_place import PickAndPlace, PickOutcome, PickResult
from tool_controller import ToolHand


async def run_dual(sim: bool, duration: float, n_beans: int, seed: int | None,
                   tool: str = "tweezers", mount: str = "jig") -> tuple[Counter, dict]:
    cfg = DEFAULT
    hands, arms = [], []
    if sim:
        for side in range(2):
            hands.append(ToolHand(cfg.hand, tool=tool, mount=mount, sim=True,
                                  seed=(seed or 42) + side * 131, fast=True))
            arms.append(SimulatedArm(fast=True))
        perception = SimulatedPerception(cfg.arm, n_beans=n_beans, seed=seed)
    else:
        from g1d_arm import G1DArm
        from perception import CameraPerception

        for side_name in ("right", "left"):
            hands.append(ToolHand(cfg.hand, tool=tool, mount=mount, sim=False,
                                  seed=seed))
            a = G1DArm(side=side_name,
                       network_interface=cfg.g1d.network_interface,
                       urdf_path=cfg.g1d.urdf_path)
            a.connect()
            arms.append(a)
        perception = CameraPerception(cfg.camera, cfg.arm)
        # 皿間距離が本番で変わっても追随できるよう、開始前に皿位置を実測する
        ok, frame = perception._cap.read()
        plates = perception.detect_plates(frame) if ok else None
        if plates is not None:
            cfg.arm.source_plate_xyz, cfg.arm.target_plate_xyz = plates
            print(f"皿位置を実測: 皿間 {abs(plates[1][1] - plates[0][1]):.0f} mm")
        else:
            print("皿位置の実測に失敗。config の仮置き値で続行")

    for h in hands:
        await h.connect()

    stats: Counter = Counter()
    samples: list[tuple[float, float, bool]] = []
    queue: list = []
    queue_lock = asyncio.Lock()
    src_lock = asyncio.Lock()   # 元の皿ゾーン
    tgt_lock = asyncio.Lock()   # 先の皿ゾーン
    wall_deadline = time.monotonic() + duration
    state = {"done": False}

    def time_left() -> bool:
        if state["done"]:
            return False
        if sim:
            if not samples:
                return True
            return simulate_pipeline(samples)["makespan_sec"] < duration
        return time.monotonic() < wall_deadline

    async def next_bean():
        async with queue_lock:
            if not queue:
                queue.extend(perception.detect())
            if not queue:
                return None
            return queue.pop(0)

    async def arm_worker(idx: int) -> None:
        hand, arm = hands[idx], arms[idx]
        ep = 0
        while time_left():
            bean = await next_bean()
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
        await asyncio.gather(*(arm_worker(i) for i in range(2)))
    finally:
        for h in hands:
            await h.close()
    return stats, simulate_pipeline(samples)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sim", action="store_true")
    ap.add_argument("--duration", type=float, default=DEFAULT.duration_sec)
    ap.add_argument("--beans", type=int, default=600)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--tool", choices=["tweezers", "chopsticks"], default="tweezers")
    ap.add_argument("--mount", choices=["hand", "jig"], default="jig")
    args = ap.parse_args()

    stats, pipe = asyncio.run(run_dual(args.sim, args.duration, args.beans,
                                       args.seed, args.tool, args.mount))
    total_ok = stats.get(PickResult.SUCCESS.value, 0)
    print("=== 結果 (両腕) ===")
    for k, v in sorted(stats.items()):
        print(f"{k}: {v}")
    print(f"移せた豆: {total_ok} 粒 / {args.duration:.0f} 秒 (パイプライン makespan "
          f"{pipe['makespan_sec']:.1f} 秒, {pipe['sec_per_bean']:.2f} 秒/粒)")


if __name__ == "__main__":
    main()
