"""把持ベンチマーク: 大量試行を並列で回し、成功率/潰し率/落下率/サイクルを測る.

使い方:
  通常:      python benchmark_grasp.py --episodes 15000 --workers 3
  ノイズ有:  python benchmark_grasp.py --episodes 15000 --workers 3 --noisy
  旧方式:    python benchmark_grasp.py --episodes 3000 --workers 3 --legacy
判定基準 (厳格版): 成功>=99.5%, 潰し<=0.2%, 落下<=0.2%,
  滑りリカバリ>=99.5%, サイクル推定<=2.8秒 かつ 旧方式比-50%
ノイズ条件: 力ノイズ±15%、接触位置ジッタ、豆5.5〜11mm、
  アプローチ誤差±4mm (視覚サーボで圧縮)、運搬中の滑り確率30%
"""
from __future__ import annotations

import argparse
import asyncio
import math
import random
import time
from collections import Counter
from multiprocessing import Pool

from arm_controller import SimulatedArm
from config import ContestConfig
from hand_controller import Revo2Hand
from perception import SimulatedPerception
from pick_and_place import PickAndPlace
from tool_controller import ToolHand


def _make_cfg(legacy: bool, noisy: bool, ov: dict | None = None) -> ContestConfig:
    cfg = ContestConfig()
    ov = ov or {}
    if "force_target" in ov:
        cfg.hand.grasp_force_target = ov["force_target"]
    if "accel" in ov:
        cfg.hand.accel_lo, cfg.hand.accel_hi = ov["accel"]
    if "sensor_delay" in ov:
        cfg.hand.sensor_delay = ov["sensor_delay"]
    if "hover" in ov:
        cfg.arm.hover_height_mm = ov["hover"]
    if ov.get("safe"):
        cfg.safe_mode = True
    if "transit_accel" in ov:
        # 移動区間の加速度を上げる (TOPP-lite)。ハンド側の滑りモデルも合わせる
        cfg.arm.transit_accel_m_s2 = ov["transit_accel"]
        cfg.hand.accel_hi = ov["transit_accel"]
    if "plate_dy" in ov:
        # 皿間距離の感度を見る用: 皿中心を ±plate_dy に置く
        sx, _, sz = cfg.arm.source_plate_xyz
        tx, _, tz = cfg.arm.target_plate_xyz
        cfg.arm.source_plate_xyz = (sx, -ov["plate_dy"], sz)
        cfg.arm.target_plate_xyz = (tx, ov["plate_dy"], tz)
    if legacy:
        # 旧方式: 刻み50固定・力制御なし・固定締め・毎回ホーム・パッドなし
        cfg.hand.pinch_close_step = 50
        cfg.hand.fast_close_step = 50
        cfg.hand.proximity_threshold = 10**9
        cfg.hand.pinch_step_duration_ms = 120
        cfg.hand.force_control = False
        cfg.hand.squeeze_delta = 60
        cfg.hand.finger_pads = False
        cfg.hand.move_duration_ms = 400
    # 滑り確率は固定値でなく物理モデル (摩擦・質量・加速度) から決まる
    return cfg


async def _run_worker_async(episodes: int, seed: int, legacy: bool, noisy: bool,
                            tool: str | None = None, mount: str = "hand",
                            ov: dict | None = None) -> dict:
    ov = ov or {}
    cfg = _make_cfg(legacy, noisy, ov)
    uq = bool(ov.get("uq"))
    rng = random.Random(seed + 999)
    counts: Counter = Counter()
    cycles: list[float] = []
    hand_secs: list[float] = []
    slip_total = slip_ok = 0
    tool_drops = 0
    pool_id = 0
    diameter_range = ov.get("diam", (5.5, 11.0) if noisy else (6.0, 10.0))
    perception = SimulatedPerception(cfg.arm, n_beans=40, seed=seed, diameter_range=diameter_range)
    # 本番同様、ハンドとアームは使い回す (ポーズと位置が次サイクルに持ち越される)
    if tool:
        hand = ToolHand(cfg.hand, tool=tool, mount=mount,
                        mu_override=ov.get("mu_tip"), sim=True,
                        seed=seed, fast=True, noisy=noisy)
    else:
        hand = Revo2Hand(cfg.hand, sim=True, seed=seed, fast=True, noisy=noisy)
    hand.uq = uq
    if "mu_range" in ov:
        hand.mu_uq_range = ov["mu_range"]
    if "shape" in ov:
        hand.bean_shape = ov["shape"]
    arm = SimulatedArm(fast=True)
    if "accel" in ov:
        # アームの加速度設定が先端振動にも効く
        arm.A_MAX_MM_S2 = ov["accel"][1] * 1000.0
    if "vmax" in ov:
        arm.V_MAX_MM_S = ov["vmax"]
    for ep in range(episodes):
        if perception.remaining() == 0:
            pool_id += 1
            perception = SimulatedPerception(
                cfg.arm, n_beans=40, seed=seed + pool_id * 1000, diameter_range=diameter_range
            )
        hand._rng = __import__("random").Random(seed * 100000 + ep)
        bean = perception.detect()[0]
        worker = PickAndPlace(cfg, hand, arm, sim=True)
        hand0 = hand.est_time_sec
        if getattr(hand, "uq", False):
            hand.apply_uq()
        if legacy:
            # 旧方式は視覚サーボ/滑り監視/ホーム省略なしの素の流れを別途再現せず、
            # 現行フローに旧パラメータを入れたものとして測る (ホームは失敗時のみ等は現行仕様)
            outcome = await worker.try_pick_and_place(bean)
        elif noisy:
            # 知覚の推定値と真値を分ける: 位置は混合分布 (大半は小さい誤差、
            # 一部は分離ミスで大きい誤差)、直径は相対誤差つきで渡す
            from perception import Bean

            scale = ov.get("err_mm", 4.0) / 4.0
            sigma = (0.3 if rng.random() < 0.85 else 1.5) * scale
            est = Bean(
                bean.x_mm + rng.gauss(0, sigma),
                bean.y_mm + rng.gauss(0, sigma),
                diameter_mm=bean.diameter_mm * (1 + rng.gauss(0, 0.08)),
                roundness=ov.get("roundness", 0.8),
                isolation_mm=bean.isolation_mm,
            )
            outcome = await worker.try_pick_and_place(est, true_bean=bean)
        else:
            outcome = await worker.try_pick_and_place(bean)
        counts[outcome.result.value] += 1
        cycles.append(worker.last_cycle_est_sec)
        hand_secs.append(hand.est_time_sec - hand0)
        if getattr(hand, "tool_dropped", False):
            tool_drops += 1
        if hand.slip_happened:
            slip_total += 1
            slip_ok += 1 if outcome.result.value == "success" else 0
        if outcome.result.value in ("success", "crushed"):
            perception.remove(bean)
    return {
        "counts": counts,
        "cycle_mean": sum(cycles) / len(cycles) if cycles else 0.0,
        "hand_mean": sum(hand_secs) / len(hand_secs) if hand_secs else 0.0,
        "slip_total": slip_total,
        "slip_ok": slip_ok,
        "tool_drops": tool_drops,
    }


def _worker(args) -> dict:
    episodes, seed, legacy, noisy, tool, mount, ov = args
    return asyncio.run(_run_worker_async(episodes, seed, legacy, noisy, tool, mount, ov))


def wilson(p: float, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (0.0, 0.0)
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def run(episodes: int, workers: int, seed: int, legacy: bool, noisy: bool,
        tool: str | None = None, mount: str = "hand", ov: dict | None = None) -> dict:
    per = [episodes // workers] * workers
    per[0] += episodes - sum(per)
    jobs = [(n, seed + i * 777, legacy, noisy, tool, mount, ov) for i, n in enumerate(per)]
    with Pool(workers) as pool:
        results = pool.map(_worker, jobs)
    total: Counter = Counter()
    slip_total = slip_ok = 0
    tool_drops = 0
    cycle_mean = 0.0
    hand_mean = 0.0
    for r in results:
        total.update(r["counts"])
        slip_total += r["slip_total"]
        slip_ok += r["slip_ok"]
        tool_drops += r.get("tool_drops", 0)
        cycle_mean += r["cycle_mean"] * sum(r["counts"].values())
        hand_mean += r.get("hand_mean", 0.0) * sum(r["counts"].values())
    n = sum(total.values())
    return {
        "counts": total, "n": n,
        "cycle_mean": cycle_mean / n if n else 0.0,
        "hand_mean": hand_mean / n if n else 0.0,
        "slip_total": slip_total, "slip_ok": slip_ok,
        "tool_drops": tool_drops,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=15000)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--noisy", action="store_true")
    ap.add_argument("--legacy", action="store_true")
    ap.add_argument("--compare-legacy", action="store_true",
                    help="新方式と並行で旧方式も測ってサイクル比を出す")
    ap.add_argument("--tool", choices=["tweezers", "chopsticks"], default=None,
                    help="道具経由の把持で測る")
    ap.add_argument("--mount", choices=["hand", "jig"], default="hand",
                    help="道具の保持方法 (hand=手持ち, jig=治具固定)")
    ap.add_argument("--target-success", type=float, default=0.995)
    ap.add_argument("--target-cycle", type=float, default=2.8)
    ap.add_argument("--uq", action="store_true",
                    help="仮定パラメータ自体を試行ごとに分布から引く (不確実性定量化)")
    ap.add_argument("--diam-lo", type=float, default=None)
    ap.add_argument("--diam-hi", type=float, default=None)
    ap.add_argument("--safe", action="store_true", help="安全モード (成功率の下限を優先)")
    args = ap.parse_args()

    ov = {}
    if args.uq:
        ov["uq"] = True
    if args.safe:
        ov["safe"] = True
    if args.diam_lo is not None and args.diam_hi is not None:
        ov["diam"] = (args.diam_lo, args.diam_hi)
    t0 = time.time()
    r = run(args.episodes, args.workers, args.seed, args.legacy, args.noisy,
            args.tool, args.mount, ov or None)
    elapsed = time.time() - t0
    total, n = r["counts"], r["n"]
    ok = total.get("success", 0)
    crushed = total.get("crushed", 0)
    dropped = total.get("dropped", 0)
    lo, hi = wilson(ok / n, n)
    mode = ("旧方式" if args.legacy else "新方式") + ("+ノイズ" if args.noisy else "")
    if args.tool:
        mode += f"+{args.tool}"
    print(f"[{mode}] 試行 {n} 件 ({elapsed:.1f}秒)")
    # 判定は点推定でなく CI 下限で見る (99.99%級の主張にはこれが要る)
    ci_pass = lo >= args.target_success
    print(f"成功   {ok} ({ok / n:.4%})  95%CI [{lo:.4%}, {hi:.4%}]  "
          f"基準>={args.target_success:.2%}  "
          f"点推定{'PASS' if ok / n >= args.target_success else 'FAIL'} / "
          f"CI下限{'PASS' if ci_pass else 'FAIL'}")
    others = {k: v for k, v in total.items() if k not in ("success", "crushed", "dropped")}
    if others:
        print(f"内訳(その他) {dict(others)}")
    print(f"潰し   {crushed} ({crushed / n:.2%})  基準<=0.2%  "
          f"{'PASS' if crushed / n <= 0.002 else 'FAIL'}")
    print(f"落下   {dropped} ({dropped / n:.2%})  基準<=0.2%  "
          f"{'PASS' if dropped / n <= 0.002 else 'FAIL'}")
    if args.tool:
        td = r["tool_drops"]
        print(f"道具落下 {td} ({td / n:.2%})  基準<=0.1%  "
              f"{'PASS' if td / n <= 0.001 else 'FAIL'}")
    if r["slip_total"]:
        rec = r["slip_ok"] / r["slip_total"]
        print(f"滑り発生 {r['slip_total']} 件 -> リカバリ {rec:.2%}  基準>=99.5%  "
              f"{'PASS' if rec >= 0.995 else 'FAIL'}")
    print(f"サイクル推定 平均 {r['cycle_mean']:.2f} 秒/粒  基準<={args.target_cycle}秒  "
          f"{'PASS' if r['cycle_mean'] <= args.target_cycle else 'FAIL'}")
    print(f"  うちハンド動作のみ 平均 {r['hand_mean']:.2f} 秒 (アーム移動を除く)")

    if args.compare_legacy and not args.legacy:
        rl = run(min(args.episodes, 3000), args.workers, args.seed, True, args.noisy)
        ratio = 1 - r["cycle_mean"] / rl["cycle_mean"] if rl["cycle_mean"] else 0.0
        print(f"[旧方式] サイクル推定 平均 {rl['cycle_mean']:.2f} 秒/粒 "
              f"(成功 {rl['counts'].get('success', 0) / rl['n']:.2%})")
        print(f"サイクル短縮率 {ratio:.1%}  基準<=-50%  {'PASS' if ratio >= 0.5 else 'FAIL'}")


if __name__ == "__main__":
    main()
