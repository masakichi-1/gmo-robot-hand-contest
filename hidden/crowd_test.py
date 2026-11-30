"""密集配置での把持テスト: ランダムに豆を選び、隣を弾くモデル込みで測る。

通常ベンチマークは「最も孤立した豆」から狙うので密集の影響が見えない。
ここでは密集した皿 (60粒) から無作為に選んで、現実の後半戦に近い
条件で成功率を比べる。
"""
import asyncio
import random
import sys
from collections import Counter

sys.path.insert(0, "../src")

from arm_controller import SimulatedArm
from benchmark_grasp import _make_cfg
from perception import Bean, SimulatedPerception
from pick_and_place import PickAndPlace, PickResult
from tool_controller import ToolHand


async def run_crowd(episodes: int, seed: int, adaptive: bool, uq: bool = True) -> Counter:
    cfg = _make_cfg(False, True, {"uq": uq, "diam": (6.0, 11.5)} if uq else {})
    counts: Counter = Counter()
    hand = ToolHand(cfg.hand, tool="tweezers", mount="jig", sim=True,
                    seed=seed, fast=True, noisy=True)
    hand.use_adaptive_ready = adaptive
    arm = SimulatedArm(fast=True)
    rng = random.Random(seed)
    perc = SimulatedPerception(cfg.arm, n_beans=60, seed=seed, diameter_range=(6.0, 11.5))
    for ep in range(episodes):
        if perc.remaining() < 5:
            perc = SimulatedPerception(cfg.arm, n_beans=60, seed=seed + ep,
                                       diameter_range=(6.0, 11.5))
        hand._rng = random.Random(seed * 100000 + ep)
        if uq:
            hand.apply_uq()
        bean = rng.choice(perc.detect())
        sigma = 0.3 if rng.random() < 0.85 else 1.5
        est = Bean(bean.x_mm + rng.gauss(0, sigma), bean.y_mm + rng.gauss(0, sigma),
                   diameter_mm=bean.diameter_mm * (1 + rng.gauss(0, 0.08)),
                   isolation_mm=bean.isolation_mm, roundness=bean.roundness)
        worker = PickAndPlace(cfg, hand, arm, sim=True)
        out = await worker.try_pick_and_place(est, true_bean=bean)
        counts[out.result.value] += 1
        counts["cycle"] += worker.last_cycle_est_sec
        if out.result in (PickResult.SUCCESS, PickResult.CRUSHED):
            perc.remove(bean)
    counts["n"] = episodes
    return counts


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 6000
    for adaptive in (False, True):
        c = asyncio.run(run_crowd(n, 555, adaptive))
        ok = c.get("success", 0)
        print(f"適応レディ {'ON ' if adaptive else 'OFF'}: 成功 {ok / c['n']:.3%} "
              f"サイクル {c['cycle'] / c['n']:.2f}s 内訳 "
              f"{ {k: v for k, v in c.items() if k not in ('n', 'cycle')} }")
