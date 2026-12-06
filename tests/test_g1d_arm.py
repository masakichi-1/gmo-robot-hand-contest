"""G1DArm: 実機なしで確かめられる部分 (初期化・IK・送信バス・安全チェック)。"""
import asyncio
import inspect
import random
import sys
import time
import types

import pytest

import g1d_arm
from config import G1DConfig
from g1d_arm import G1DArm, IKError, LEFT_ARM_JOINTS, NOT_USED_JOINT, RIGHT_ARM_JOINTS


def test_init_sets_all_attributes():
    # 以前は __init__ の後半が return の後ろにあり、_pin などが無かった
    arm = G1DArm()
    for name in ("_bus", "_pin", "_R_des", "xyz", "est_time_sec"):
        assert hasattr(arm, name), name


def test_move_to_accepts_pick_and_place_kwargs():
    # pick_and_place は via と accel_m_s2 を常に渡す
    params = inspect.signature(G1DArm.move_to).parameters
    assert "via" in params and "accel_m_s2" in params


def test_check_ready_refuses_without_calibration():
    arm = G1DArm(cfg=G1DConfig())
    with pytest.raises(RuntimeError, match="tcp_offset_mm"):
        arm.check_ready()
    ok = G1DArm(cfg=G1DConfig(tcp_offset_mm=(150.0, 0, 0), plate_frame_is_base=True))
    ok.check_ready()


def test_plate_transform_roundtrip():
    arm = G1DArm()
    arm.calibrate_from_plates((400, -250, 690), (400, -10, 690),
                              (250, -120, 80), (250, 120, 80))
    src = arm.to_base((250, -120, 80))
    tgt = arm.to_base((250, 120, 80))
    assert src == pytest.approx((400, -250, 690), abs=1e-6)
    assert tgt == pytest.approx((400, -10, 690), abs=1e-6)


def test_min_jerk_profile():
    assert g1d_arm.min_jerk(0) == 0 and g1d_arm.min_jerk(1) == 1
    assert g1d_arm.min_jerk(0.5) == pytest.approx(0.5)
    T = g1d_arm.min_jerk_duration(1.0, v_max=1.0, a_max=100.0)
    assert T == pytest.approx(1.875)          # 速度律速


pin = pytest.importorskip("pinocchio")


def test_ik_recovers_reachable_tcp_poses():
    arm = G1DArm(cfg=G1DConfig(tcp_offset_mm=(150.0, 0.0, 0.0)))
    model, _, _, idx_qs, _, lo, hi, _ = arm._ensure_model()
    rng = random.Random(0)
    for _ in range(40):
        q = [rng.uniform(l * 0.7, h * 0.7) for l, h in zip(lo, hi)]
        p, R = arm.forward_kinematics(q)
        arm.lock_orientation(R)
        seed = [v + rng.uniform(-0.15, 0.15) for v in q]
        q2 = arm._solve_ik(p, seed)
        p2, _ = arm.forward_kinematics(q2)
        assert max(abs(a - b) for a, b in zip(p, p2)) < 0.6
        assert all(l - 1e-9 <= v <= h + 1e-9 for v, l, h in zip(q2, lo, hi))


def test_ik_refuses_unreachable_target():
    arm = G1DArm(cfg=G1DConfig(tcp_offset_mm=(150.0, 0.0, 0.0)))
    with pytest.raises(IKError):
        arm._solve_ik((2000.0, 0.0, 0.0), [0, 0, 0, 1.0, 0, 0, 0])


# ---------- 送信バス (unitree_sdk2py の偽物で確かめる) ----------
class _Motor:
    def __init__(self):
        self.q = 0.0
        self.dq = self.tau = self.kp = self.kd = 0.0
        self.mode = 0


class _Cmd:
    def __init__(self):
        self.motor_cmd = [_Motor() for _ in range(35)]
        self.mode_pr = self.mode_machine = 0
        self.crc = 0


class _State:
    def __init__(self, q):
        self.motor_state = [types.SimpleNamespace(q=v) for v in q]
        self.mode_machine = 5


@pytest.fixture
def fake_sdk(monkeypatch):
    sent = []
    inits = []

    class Pub:
        def __init__(self, topic, typ):
            self.topic = topic

        def Init(self):
            pass

        def Write(self, msg):
            sent.append((self.topic, msg))

    class Sub:
        def __init__(self, topic, typ):
            pass

        def Init(self, cb, depth):
            cb(_State([0.01 * i for i in range(35)]))

    channel = types.ModuleType("unitree_sdk2py.core.channel")
    channel.ChannelFactoryInitialize = lambda *a: inits.append(a)
    channel.ChannelPublisher = Pub
    channel.ChannelSubscriber = Sub
    default = types.ModuleType("unitree_sdk2py.idl.default")
    default.unitree_hg_msg_dds__LowCmd_ = _Cmd
    dds = types.ModuleType("unitree_sdk2py.idl.unitree_hg.msg.dds_")
    dds.LowCmd_, dds.LowState_ = object, object
    crc = types.ModuleType("unitree_sdk2py.utils.crc")
    crc.CRC = lambda: types.SimpleNamespace(Crc=lambda msg: 1)
    for name, mod in {
        "unitree_sdk2py": types.ModuleType("unitree_sdk2py"),
        "unitree_sdk2py.core": types.ModuleType("unitree_sdk2py.core"),
        "unitree_sdk2py.core.channel": channel,
        "unitree_sdk2py.idl": types.ModuleType("unitree_sdk2py.idl"),
        "unitree_sdk2py.idl.default": default,
        "unitree_sdk2py.idl.unitree_hg": types.ModuleType("unitree_sdk2py.idl.unitree_hg"),
        "unitree_sdk2py.idl.unitree_hg.msg": types.ModuleType("unitree_sdk2py.idl.unitree_hg.msg"),
        "unitree_sdk2py.idl.unitree_hg.msg.dds_": dds,
        "unitree_sdk2py.utils": types.ModuleType("unitree_sdk2py.utils"),
        "unitree_sdk2py.utils.crc": crc,
    }.items():
        monkeypatch.setitem(sys.modules, name, mod)
    monkeypatch.setattr(g1d_arm, "WEIGHT_RAMP_SEC", 0.05)
    g1d_arm._ArmSdkBus._instance = None
    yield sent, inits
    g1d_arm._ArmSdkBus._instance = None


def test_two_arms_share_one_bus_and_hold_all_arm_joints(fake_sdk):
    sent, inits = fake_sdk
    cfg = G1DConfig(tcp_offset_mm=(150.0, 0, 0), plate_frame_is_base=True,
                    plate_calibration_path=None)
    right = G1DArm(side="right", cfg=cfg)
    left = G1DArm(side="left", cfg=cfg)
    right.connect()
    left.connect()
    assert len(inits) == 1                       # DDS 初期化は1回だけ
    assert right._bus is left._bus
    time.sleep(0.15)
    msg = sent[-1][1]
    assert sent[-1][0] == "rt/arm_sdk"
    assert msg.motor_cmd[NOT_USED_JOINT].q == pytest.approx(1.0)   # 重みは1まで上がる
    for j in LEFT_ARM_JOINTS + RIGHT_ARM_JOINTS + [12, 13, 14]:
        mc = msg.motor_cmd[j]
        assert mc.kp > 0, j                       # 送らない腕が kp=0 にならない
        assert mc.q == pytest.approx(0.01 * j)    # 起動時の角度で保持 (跳ねない)
    # 片腕を動かしても、もう片腕の保持は崩れない
    asyncio.run(right.set_joint_targets([0.3] * 7, duration_sec=0.05))
    time.sleep(0.02)
    msg = sent[-1][1]
    assert [msg.motor_cmd[j].q for j in RIGHT_ARM_JOINTS] == pytest.approx([0.3] * 7)
    assert msg.motor_cmd[LEFT_ARM_JOINTS[0]].q == pytest.approx(0.15)
    right.close()
    left.close()
    assert sent[-1][1].motor_cmd[NOT_USED_JOINT].q == pytest.approx(0.0)  # 重みを下ろして終了


def test_first_weight_is_ramped_not_stepped(fake_sdk):
    sent, _ = fake_sdk
    cfg = G1DConfig(tcp_offset_mm=(150.0, 0, 0), plate_frame_is_base=True,
                    plate_calibration_path=None)
    arm = G1DArm(cfg=cfg)
    arm.connect()
    time.sleep(0.1)
    arm.close()
    weights = [m.motor_cmd[NOT_USED_JOINT].q for _, m in sent]
    assert weights[0] < 0.5
    assert max(weights) == pytest.approx(1.0)


def test_move_to_refuses_below_floor(fake_sdk):
    cfg = G1DConfig(tcp_offset_mm=(150.0, 0, 0), plate_frame_is_base=True,
                    plate_calibration_path=None, z_floor_mm=500.0)
    arm = G1DArm(cfg=cfg)
    arm.connect()
    try:
        with pytest.raises(RuntimeError, match="床"):
            asyncio.run(arm.move_to((400.0, -150.0, 100.0)))
    finally:
        arm.close()
