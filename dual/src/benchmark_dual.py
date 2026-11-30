"""両腕パイプラインのベンチマーク.

実コードの pick/place を2組のハンド+アームで実行してフェーズごとの
所要時間と成否を集め、dual_arm.simulate_pipeline で両腕の
スループットに変換する。単腕 (同じサンプルの合計) と比較する。

使い方: python benchmark_dual.py --episodes 2000 --seed 1
"""
from __future__ import annotations

import argparse
import asyncio
import random
import sys

from benchmark_grasp import _make_cfg
from dual_arm import simulate_pipeline
from perception import Bean, SimulatedPerception
from pick_and_place import PickAndPlace, PickOutcome, PickResult
from tool_controller import ToolHand
from arm_controller import SimulatedArm


async def collect_samples(episodes: int, seed: int, ov: dict) -> list:
    cfg = _make_cfg(False, True, ov)
    diam = ov.get("diam", (5.5, 11.0))
    arms = []
    for side in range(2):
        hand = ToolHand(cfg.hand, tool="tweezers", mount="jig", sim=True,
                        seed=seed + side * 131, fast=True, noisy=True)
        if ov.get("uq"):
            hand.uq = True
        arms.append((hand, SimulatedArm(fast=True), random.Random(seed + side * 977)))
    perc = SimulatedPerception(cfg.arm, n_beans=40, seed=seed, diameter_range=diam)
    rng = random.Random(seed + 999)
    samples = []
    pool = 0
    for ep in range(episodes):
        if perc.remaining() == 0:
            pool += 1
            perc = SimulatedPerception(cfg.arm, n_beans=40, seed=seed + pool * 1000,
                                       diameter_range=diam)
        hand, arm, hrng = arms[ep % 2]
        hand._rng = random.Random(seed * 100000 + ep)
        if ov.get("uq"):
            hand.apply_uq()
        bean = perc.detect()[0]
        sigma = 0.3 if rng.random() < 0.85 else 1.5
        est = Bean(bean.x_mm + rng.gauss(0, sigma), bean.y_mm + rng.gauss(0, sigma),
                   diameter_mm=bean.diameter_mm * (1 + rng.gauss(0, 0.08)),
                   roundness=ov.get("roundness", 0.8),
                   isolation_mm=bean.isolation_mm)
        worker = PickAndPlace(cfg, hand, arm, sim=True)
        ast = await worker.approach(est, true_bean=bean)
        gst = await worker.grasp(ast)
        if isinstance(gst, PickOutcome):
            samples.append((worker.last_approach_est_sec, worker.last_grasp_est_sec,
                            0.0, 0.0, False))
            if gst.result == PickResult.CRUSHED:
                perc.remove(bean)
            continue
        pst = await worker.transport(gst)
        if isinstance(pst, PickOutcome):
            samples.append((worker.last_approach_est_sec, worker.last_grasp_est_sec,
                            worker.last_transport_est_sec, 0.0, False))
            continue
        outcome = await worker.release(pst)
        samples.append((worker.last_approach_est_sec, worker.last_grasp_est_sec,
                        worker.last_transport_est_sec, worker.last_release_est_sec,
                        outcome.result == PickResult.SUCCESS))
        if outcome.result in (PickResult.SUCCESS, PickResult.CRUSHED):
            perc.remove(bean)
    return samples


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--uq", action="store_true")
    args = ap.parse_args()
    ov: dict = {"uq": True, "diam": (6.0, 11.5)} if args.uq else {}
    samples = asyncio.run(collect_samples(args.episodes, args.seed, ov))
    r = simulate_pipeline(samples)
    print(f"試行 {r['n']}  成功 {r['success']}  律速フェーズ: {r['bottleneck']}")
    print(f"単腕換算: {r['single_arm_sec_per_bean']:.2f} 秒/粒")
    print(f"両腕:     {r['sec_per_bean']:.2f} 秒/粒  → 300秒で約 {r['beans_per_300s']:.0f} 粒")


if __name__ == "__main__":
    sys.exit(main())
