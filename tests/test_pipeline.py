"""pick_and_place / ハンド / 設定 / 本番ループ (sim) の回帰テスト。"""
import asyncio
import filecmp
import os

import pytest

import main_contest
from arm_controller import SimulatedArm
from config import ContestConfig, HandConfig, hand_config_for
from perception import Bean
from pick_and_place import PickAndPlace, PickResult
from real_setup import check_real_config
from tool_controller import ToolHand

ROOT = os.path.join(os.path.dirname(__file__), "..")


def test_hand_config_per_side_is_a_copy():
    base = HandConfig()
    left = hand_config_for("left", base)
    right = hand_config_for("right", base)
    assert (left.port, left.slave_id) == (base.left_port, base.left_slave_id)
    assert (right.port, right.slave_id) == (base.port, base.slave_id)
    left.slave_id = 0x01
    assert right.slave_id != 0x01 and base.slave_id != 0x01


def test_real_mode_requires_rim_height():
    cfg = ContestConfig()
    with pytest.raises(RuntimeError, match="plate_rim_height_mm"):
        check_real_config(cfg)
    cfg.arm.plate_rim_height_mm = 0.0
    check_real_config(cfg)


class _SpyArm(SimulatedArm):
    """経由点も含めて通った点を記録する (trajectory は終点だけ)。"""

    def __init__(self):
        super().__init__(fast=True)
        self.points = []

    async def move_to(self, xyz_mm, speed=1.0, via=None, accel_m_s2=None):
        start = self.xyz
        for p in ([via] if via is not None else []) + [xyz_mm]:
            self.points.append((start, tuple(p)))
            start = tuple(p)
        await super().move_to(xyz_mm, speed=speed, via=via, accel_m_s2=accel_m_s2)


def _pick(cfg, seed=3):
    hand = ToolHand(cfg.hand, tool="tweezers", mount="jig", sim=True, seed=seed, fast=True)
    arm = _SpyArm()
    arm.xyz = tuple(cfg.arm.target_plate_xyz)   # 前の豆を置いた直後の位置
    bean = Bean(cfg.arm.source_plate_xyz[0], cfg.arm.source_plate_xyz[1], 8.0)
    out = asyncio.run(PickAndPlace(cfg, hand, arm, sim=True).try_pick_and_place(bean))
    return out, arm


def test_rim_clearance_routes_over_plate_rims():
    cfg = ContestConfig()
    cfg.arm.plate_rim_height_mm = 15.0
    out, arm = _pick(cfg)
    assert out.result == PickResult.SUCCESS
    clear = cfg.arm.source_plate_xyz[2] + 15.0 + cfg.arm.rim_clearance_margin_mm
    # 皿をまたぐ区間 (始点と終点が別の皿) は、両端とも縁より上
    crossings = [(a, b) for a, b in arm.points if (a[1] < 0) != (b[1] < 0)]
    assert len(crossings) == 2          # 行き (皿B→皿A) と帰り (皿A→皿B)
    for a, b in crossings:
        assert a[2] >= clear - 1e-6 and b[2] >= clear - 1e-6, (a, b)


def test_flat_plate_keeps_original_path():
    cfg = ContestConfig()            # 縁 None = 平皿 (従来の経路)
    out, arm = _pick(cfg)
    assert out.result == PickResult.SUCCESS
    # 皿B→豆の上→降下 (一筆書き) と、皿Aから皿Bへの斜め1移動のまま
    assert len(arm.trajectory) == 2
    assert len(arm.points) == 3


class _FakeStatus:
    def __init__(self, states, currents=(0,) * 6):
        self.states = states
        self.currents = currents


def test_stall_on_tool_holding_fingers_is_not_crush():
    cfg = HandConfig()
    hand = ToolHand(cfg, sim=False)

    async def touch():
        from hand_controller import TouchReading

        return TouchReading({k: 0 for k in ("thumb", "thumb_aux", "index", "middle",
                                             "ring", "pinky")}, {})

    async def status(states):
        return {"positions": [], "speeds": [], "currents": [0] * 6, "states": states}

    hand.read_touch = touch
    ok = ["OK"] * 6
    middle_stall = ["OK", "OK", "OK", "STALL", "STALL", "STALL"]
    thumb_stall = ["STALL"] + ["OK"] * 5

    async def run(states, stall_counts=True):
        cfg.stall_counts_as_crush = stall_counts
        hand.read_motor_status = lambda: status(states)
        return await hand.is_crushed()

    assert asyncio.run(run(ok)) is False
    assert asyncio.run(run(middle_stall)) is False     # 道具を握る指の STALL は無視
    assert asyncio.run(run(thumb_stall)) is True
    assert asyncio.run(run(thumb_stall, stall_counts=False)) is False


def test_tool_baseline_interpolation_and_subtraction():
    hand = ToolHand(HandConfig(), sim=False)
    hand._baseline = [(400, 10.0, 20.0), (600, 50.0, 60.0)]
    assert hand.baseline_at(300) == (10.0, 20.0)
    assert hand.baseline_at(500) == pytest.approx((30.0, 40.0))
    assert hand.baseline_at(900) == (50.0, 60.0)


def test_single_arm_sim_runs():
    stats = asyncio.run(main_contest.run(True, 10, 30, 42))
    assert stats["success"] >= 8


def test_dual_core_files_are_in_sync():
    # dual/src は独立パッケージだが、中核ファイルは src と同一に保つ
    src = os.path.join(ROOT, "src")
    dual = os.path.join(ROOT, "dual", "src")
    shared = [f for f in os.listdir(dual) if f.endswith(".py")
              and os.path.exists(os.path.join(src, f))]
    assert shared
    diff = [f for f in shared
            if not filecmp.cmp(os.path.join(src, f), os.path.join(dual, f), shallow=False)]
    assert diff == [], f"src と dual/src で内容が違う: {diff}"
