"""Unitree G1-D アーム制御 (Unitree SDK2 / DDS).

G1-D 前提 (公開仕様で確認):
  両腕 7自由度ずつ、腰2自由度、昇降カラム、頭部双眼カメラ+手首HDカメラ、
  計算機は Jetson Orin NX。このコードは Orin 上で動かす想定。

制御の要点:
  G1系のアームは「関節角」でしか指示できない (xyz直接指定はない)。
  そのため move_to(xyz) は IK で関節角に変換してから送る。
  送信は SDK2 の DDS トピック rt/arm_sdk (hg_LowCmd)、状態は rt/lowstate。
  arm_sdk を使うには NotUsedJoint (index 29) の q=1.0 が有効化信号。

  ※ 関節インデックスは G1 (29DOF) の公開レイアウトに基づく。
    G1-D 実機の lowstate を1回読んで、動かす関節が一致するか必ず確認すること。
    (2026-11-30: 外部実機コード unitree-g1d-grasp の JOINT_TO_INDEX と
     左15〜21/右22〜28 が完全一致し、傍証あり)

IK用モデルは G1-D 専用URDF (models/urdf/g1_d.urdf、unitree-g1d-grasp 由来)
を同梱し、urdf_path 未指定時は自動で使う。腕関節名は同URDFと全一致を
確認済み。二足G1のURDFで代用していた従来前提は置き換えた。
"""
from __future__ import annotations

import asyncio

from arm_controller import ArmInterface

# G1 29DOF レイアウト (要実機確認)
LEFT_ARM_JOINTS = [15, 16, 17, 18, 19, 20, 21]    # shoulder p/r/y, elbow, wrist r/p/y
RIGHT_ARM_JOINTS = [22, 23, 24, 25, 26, 27, 28]
NOT_USED_JOINT = 29
ARM_KP, ARM_KD = 80.0, 3.0    # avp_teleoperate の公開値 (腕: 低出力モータ)
CONTROL_DT = 0.004            # 250Hz


class G1DArm(ArmInterface):
    """片腕 (デフォルト右腕) を使う実装。両腕版は joint map を広げるだけ。"""

    def __init__(
        self,
        side: str = "right",
        network_interface: str = "eth0",
        urdf_path: str | None = None,
        wrist_frame: str | None = None,
    ):
        self.side = side
        self.joints = RIGHT_ARM_JOINTS if side == "right" else LEFT_ARM_JOINTS
        self.network_interface = network_interface
        self.urdf_path = urdf_path or self._bundled_urdf_path()
        self.wrist_frame = wrist_frame or (
            "right_wrist_yaw_joint" if side == "right" else "left_wrist_yaw_joint"
        )
        # 皿座標 (アプリ全体の作業座標) → ロボット基底座標の変換。
        # IK は基底座標前提なので、move_to の入口で必ず通す。
        # 未設定なら恒等 (皿座標 = 基底座標とみなす従来動作)
        self._plate_R = None   # 3x3 回転 (list of list)
        self._plate_t = None   # 基底座標での皿座標原点 [mm]

    # ---------- 座標変換 (皿座標 → 基底座標) ----------
    def set_plate_transform(self, origin_base_mm, rotation=None) -> None:
        """皿座標の原点の基底座標 [mm] と回転 (3x3、省略時は恒等) を設定。"""
        self._plate_t = [float(v) for v in origin_base_mm]
        self._plate_R = rotation

    def calibrate_from_plates(self, source_base_mm, target_base_mm,
                              source_plate_mm, target_plate_mm) -> None:
        """皿2枚の対応点から、水平面内のヨー回転+平行移動を求めて設定する。

        実機では「基底座標で測った皿中心」(教示や外部計測) と
        「皿座標での皿中心」(config / カメラ実測) を渡す。
        机が水平でロボットが傾いていない前提 (ヨーのみ) 。
        """
        import math

        def yaw(a, b):
            return math.atan2(b[1] - a[1], b[0] - a[0])

        d_yaw = yaw(source_base_mm, target_base_mm) - yaw(source_plate_mm, target_plate_mm)
        c, s = math.cos(d_yaw), math.sin(d_yaw)
        R = [[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]]
        # t = base_src - R @ plate_src (z は高さ差をそのまま使う)
        t = [
            source_base_mm[i] - sum(R[i][j] * source_plate_mm[j] for j in range(3))
            for i in range(3)
        ]
        self._plate_R, self._plate_t = R, t

    def to_base(self, xyz_mm) -> tuple[float, float, float]:
        """皿座標 [mm] をロボット基底座標 [mm] に変換する。"""
        if self._plate_t is None:
            return tuple(float(v) for v in xyz_mm)
        R = self._plate_R or [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
        return tuple(
            sum(R[i][j] * float(xyz_mm[j]) for j in range(3)) + self._plate_t[i]
            for i in range(3)
        )
        self._pub = None
        self._sub = None
        self._low_state = None
        self._mode_machine = 0
        self._target_q: list[float] | None = None
        self._running = False
        self._pin = None  # pinocchio model (IK用)

    @staticmethod
    def _bundled_urdf_path() -> str | None:
        """同梱の G1-D 専用URDF (models/urdf/g1_d.urdf) を探す。"""
        import os

        here = os.path.dirname(os.path.abspath(__file__))
        candidates = [
            os.path.join(here, "..", "models", "urdf", "g1_d.urdf"),
            os.path.join(here, "models", "urdf", "g1_d.urdf"),
            os.path.join(os.getcwd(), "models", "urdf", "g1_d.urdf"),
        ]
        for path in candidates:
            if os.path.isfile(path):
                return os.path.normpath(path)
        return None

    # ---------- 接続 ----------
    def connect(self) -> None:
        from unitree_sdk2py.core.channel import (
            ChannelFactoryInitialize,
            ChannelPublisher,
            ChannelSubscriber,
        )
        from unitree_sdk2py.idl.default import unitree_hg_msg_dds__LowCmd_
        from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowCmd_, LowState_

        self._LowCmd, self._LowState = LowCmd_, LowState_
        self._default_cmd = unitree_hg_msg_dds__LowCmd_
        ChannelFactoryInitialize(0, self.network_interface)
        self._pub = ChannelPublisher("rt/arm_sdk", LowCmd_)
        self._pub.Init()
        self._sub = ChannelSubscriber("rt/lowstate", LowState_)
        self._sub.Init(self._on_state, 10)
        self._running = True

    def _on_state(self, msg) -> None:
        self._low_state = msg
        self._mode_machine = msg.mode_machine

    def current_joint_positions(self) -> list[float] | None:
        if self._low_state is None:
            return None
        return [self._low_state.motor_state[j].q for j in self.joints]

    # ---------- 低レベル送信 ----------
    def _send_once(self) -> None:
        from unitree_sdk2py.utils.crc import CRC

        msg = self._default_cmd()
        msg.mode_pr = 0
        msg.mode_machine = self._mode_machine
        msg.motor_cmd[NOT_USED_JOINT].q = 1.0  # arm_sdk 有効化
        if self._target_q is not None:
            for j, q in zip(self.joints, self._target_q):
                mc = msg.motor_cmd[j]
                mc.mode = 1
                mc.q = float(q)
                mc.dq = 0.0
                mc.tau = 0.0
                mc.kp = ARM_KP
                mc.kd = ARM_KD
        msg.crc = CRC().Crc(msg)
        self._pub.Write(msg)

    async def set_joint_targets(self, q_target, duration_sec: float = 1.0) -> None:
        """現在角から目標角へ線形補間しながら 250Hz で送り続ける。"""
        start = self.current_joint_positions()
        if start is None:
            raise RuntimeError("lowstate 未受信。connect と実機の状態を確認。")
        steps = max(1, int(duration_sec / CONTROL_DT))
        for s in range(1, steps + 1):
            t = s / steps
            self._target_q = [a + (b - a) * t for a, b in zip(start, q_target)]
            self._send_once()
            await asyncio.sleep(CONTROL_DT)

    # ---------- IK ----------
    def _solve_ik(self, xyz_mm, seed_q: list[float]) -> list[float]:
        """pinocchio でヤコビアン反復IK。URDF (G1-D/G1 のモデル) が必要。

        位置のみ合わせる (姿勢は種ポーズ依存)。豆つまみは手首を真下に
        向けた種ポーズから始める前提で、位置IKで十分な想定。
        """
        if self.urdf_path is None:
            raise RuntimeError(
                "IKには URDF が必要。同梱の G1-D URDF (models/urdf/g1_d.urdf) が "
                "見つからない。G1DConfig.urdf_path に明示するか、"
                "教示ポーズ方式 (teach_poses) を使うこと。"
            )
        import numpy as np
        import pinocchio as pin

        if self._pin is None:
            model = pin.buildModelFromUrdf(self.urdf_path)
            self._pin = (model, model.createData(), model.getJointId(self.wrist_frame))
        model, data, jid = self._pin
        # 関節設定ベクトルに現在のアーム角を入れる
        q = pin.neutral(model)
        joint_ids = [model.getJointId(n) for n in self._joint_names()]
        idx_qs = [model.joints[j].idx_q for j in joint_ids]
        for idx, val in zip(idx_qs, seed_q):
            q[idx] = val
        target = np.array(xyz_mm, dtype=float) / 1000.0  # m
        # 手首関節のフレーム位置を目標へ寄せる
        for _ in range(100):
            pin.forwardKinematics(model, data, q)
            # 末端ジョイント原点の位置
            pos = data.oMi[jid].translation
            err = target - pos
            if np.linalg.norm(err) < 1e-4:
                break
            J = pin.computeJointJacobian(model, data, q, jid)[:3, :]
            J_arm = J[:, idx_qs]
            dq_arm = np.linalg.pinv(J_arm) @ err
            for idx, dq in zip(idx_qs, dq_arm):
                q[idx] += float(dq)
        return [float(q[idx]) for idx in idx_qs]

    def _joint_names(self) -> list[str]:
        base = "right" if self.side == "right" else "left"
        return [
            f"{base}_shoulder_pitch_joint",
            f"{base}_shoulder_roll_joint",
            f"{base}_shoulder_yaw_joint",
            f"{base}_elbow_joint",
            f"{base}_wrist_roll_joint",
            f"{base}_wrist_pitch_joint",
            f"{base}_wrist_yaw_joint",
        ]

    # ---------- ArmInterface ----------
    async def move_to(self, xyz_mm, speed: float = 1.0, via=None) -> None:
        # via (ブレンド経由点) は実機では未対応: 終点への直接移動にする。
        # 実機でブレンドするなら関節軌道のストリーミングが要る
        if self._pub is None:
            raise RuntimeError("先に connect() を呼ぶこと")
        seed = self.current_joint_positions()
        q = self._solve_ik(self.to_base(xyz_mm), seed)
        await self.set_joint_targets(q, duration_sec=max(0.3, 1.0 / max(speed, 0.1)))

    async def home(self) -> None:
        # 退避ポーズは実機で教示して関節角を記録し、ここに入れる (CALIBRATION)
        home_q = [0.0, 0.0, 0.0, 0.6, 0.0, 0.0, 0.0]
        await self.set_joint_targets(home_q, duration_sec=1.0)

    def close(self) -> None:
        self._running = False
        # 保持をやめる: 現在角を目標にしてトルクを抜く場合は別途 damping へ
        self._target_q = None
