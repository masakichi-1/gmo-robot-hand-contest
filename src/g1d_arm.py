"""Unitree G1-D アーム制御 (Unitree SDK2 / DDS).

G1-D 前提 (公開仕様で確認):
  両腕 7自由度ずつ、腰2自由度、昇降カラム、頭部双眼カメラ+手首HDカメラ、
  計算機は Jetson Orin NX。このコードは Orin 上で動かす想定。

制御の要点:
  G1系のアームは「関節角」でしか指示できない (xyz直接指定はない)。
  そのため move_to(xyz) は IK で関節角に変換してから送る。
  送信は SDK2 の DDS トピック rt/arm_sdk (hg_LowCmd)、状態は rt/lowstate。
  arm_sdk を使うには NotUsedJoint (index 29) の q が重み (0〜1, 1で有効)。

  ※ 関節インデックスは G1 (29DOF) の公開レイアウトに基づく。
    G1-D 実機の lowstate を1回読んで、動かす関節が一致するか必ず確認すること
    (lab_tools.py lowstate)。
    (2026-11-30: 外部実機コード unitree-g1d-grasp の JOINT_TO_INDEX と
     左15〜21/右22〜28 が完全一致し、傍証あり)

IK用モデルは G1-D 専用URDF (models/urdf/g1_d.urdf、unitree-g1d-grasp 由来)
を同梱し、urdf_path 未指定時は自動で使う。

2026-12-06 の改修 (レビューで見つかった実機バグの修正):
  - __init__ の後半が to_base() の return の後ろにあり実行されず、
    _solve_ik が必ず AttributeError で落ちていた → 修正
  - move_to が accel_m_s2 を受けず、pick_and_place からの最初の移動で
    TypeError になっていた → 受ける
  - IK が手首ジョイント原点を目標に合わせていた (道具先端ではない) →
    道具先端 (TCP) を合わせ、姿勢も保つ 6自由度 IK に変更。
    減衰最小二乗+関節リミット+収束チェック (収束しなければ動かさない)
  - 送信は移動中だけで、ピンチ中などは何も送っていなかった →
    250Hz の常時送信スレッドで目標を保持し続ける。開始/終了は重みを
    ランプさせる (公式 arm7 例と同じ考え方)
  - 両腕で G1DArm を2つ作ると、DDS 初期化が2回走り、さらに2つの
    パブリッシャが互いの腕を kp=0 で上書きし合っていた →
    プロセスで1つの共有バス (_ArmSdkBus) が両腕の指令を1通にまとめる
  - via (経由点) を無視して直行していた (皿の縁を横切る) → 経由する
"""
from __future__ import annotations

import asyncio
import math
import threading
import time

from arm_controller import ArmInterface

# G1 29DOF レイアウト (要実機確認)
LEFT_ARM_JOINTS = [15, 16, 17, 18, 19, 20, 21]    # shoulder p/r/y, elbow, wrist r/p/y
RIGHT_ARM_JOINTS = [22, 23, 24, 25, 26, 27, 28]
NOT_USED_JOINT = 29
ARM_KP, ARM_KD = 80.0, 3.0    # avp_teleoperate の公開値 (腕: 低出力モータ)
CONTROL_DT = 0.004            # 250Hz
WEIGHT_RAMP_SEC = 1.0         # arm_sdk 重みの立ち上げ/立ち下げ時間


class IKError(RuntimeError):
    """IK が収束しなかった (その目標には動かない)。"""


def min_jerk(s: float) -> float:
    """0..1 の進行度を最小躍度の補間係数に変換する (始点/終点で速度・加速度0)。"""
    s = max(0.0, min(1.0, s))
    return s * s * s * (10 - 15 * s + 6 * s * s)


def min_jerk_duration(dq_max: float, v_max: float, a_max: float,
                      min_sec: float = 0.15) -> float:
    """最小躍度軌道で、ピーク速度 (1.875Δ/T) とピーク加速度 (5.774Δ/T^2) が
    上限に収まる最短時間。"""
    if dq_max <= 0:
        return min_sec
    t_v = 1.875 * dq_max / max(v_max, 1e-6)
    t_a = math.sqrt(5.774 * dq_max / max(a_max, 1e-6))
    return max(min_sec, t_v, t_a)


class _Traj:
    """関節空間の最小躍度軌道 (送信スレッドが時刻で評価する)。"""

    def __init__(self, q0, q1, t0: float, duration: float):
        self.q0 = list(q0)
        self.q1 = list(q1)
        self.t0 = t0
        self.T = max(duration, 1e-3)

    def at(self, t: float) -> list[float]:
        k = min_jerk((t - self.t0) / self.T)
        return [a + (b - a) * k for a, b in zip(self.q0, self.q1)]

    def done(self, t: float) -> bool:
        return t >= self.t0 + self.T


class _ArmSdkBus:
    """rt/arm_sdk の送信をプロセスで1本にまとめる共有バス。

    - ChannelFactoryInitialize はプロセスで1回だけ
    - 1通の LowCmd に、登録済みの腕 (軌道) + 未登録の腕・腰 (起動時の角度で保持)
      を全部入れる。送らない関節は重み1のとき kp=0 になって脱力しうるため
    - 250Hz で送り続ける。重みは起動時 0→1、終了時 1→0 にランプする
    """

    _instance: "_ArmSdkBus | None" = None
    _lock = threading.Lock()

    @classmethod
    def get(cls, network_interface: str) -> "_ArmSdkBus":
        with cls._lock:
            if cls._instance is None:
                cls._instance = cls(network_interface)
            elif cls._instance.network_interface != network_interface:
                raise RuntimeError(
                    "DDS は1つのNICでしか初期化できない: "
                    f"{cls._instance.network_interface} と {network_interface}")
            return cls._instance

    def __init__(self, network_interface: str):
        self.network_interface = network_interface
        self._state_lock = threading.Lock()
        self._low_state = None
        self._mode_machine = 0
        self._trajs: dict[tuple, _Traj] = {}      # joints tuple -> 軌道
        self._hold_q: dict[int, float] = {}        # 保持するだけの関節
        self._hold_joints: set[int] = set()
        self._users = 0
        self._thread: threading.Thread | None = None
        self._running = False
        self._weight = 0.0
        self._weight_target = 0.0
        self._started = False

    # ---------- DDS ----------
    def _init_dds(self) -> None:
        from unitree_sdk2py.core.channel import (
            ChannelFactoryInitialize,
            ChannelPublisher,
            ChannelSubscriber,
        )
        from unitree_sdk2py.idl.default import unitree_hg_msg_dds__LowCmd_
        from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowCmd_, LowState_
        from unitree_sdk2py.utils.crc import CRC

        self._default_cmd = unitree_hg_msg_dds__LowCmd_
        self._crc = CRC()
        ChannelFactoryInitialize(0, self.network_interface)
        self._pub = ChannelPublisher("rt/arm_sdk", LowCmd_)
        self._pub.Init()
        self._sub = ChannelSubscriber("rt/lowstate", LowState_)
        self._sub.Init(self._on_state, 10)

    def _on_state(self, msg) -> None:
        with self._state_lock:
            self._low_state = msg
            self._mode_machine = msg.mode_machine

    def joint_q(self, joints) -> list[float] | None:
        with self._state_lock:
            if self._low_state is None:
                return None
            return [float(self._low_state.motor_state[j].q) for j in joints]

    def wait_state(self, timeout: float = 3.0) -> None:
        t_end = time.monotonic() + timeout
        while time.monotonic() < t_end:
            if self._low_state is not None:
                return
            time.sleep(0.01)
        raise RuntimeError(
            "rt/lowstate を受信できない。NIC名・ロボットの電源/モードを確認")

    # ---------- 利用者 ----------
    def attach(self, all_joints: list[int], extra_hold: tuple = ()) -> None:
        """腕を登録する。初回は DDS 初期化と送信スレッドの起動を行う。"""
        with self._lock:
            if not self._started:
                self._init_dds()
                self._started = True
            self._users += 1
        self.wait_state()
        # 両腕+腰を現在角で保持の対象にする (登録済みの腕は軌道が優先)
        hold = set(LEFT_ARM_JOINTS) | set(RIGHT_ARM_JOINTS) | set(extra_hold)
        with self._state_lock:
            for j in hold:
                if j not in self._hold_q:
                    self._hold_q[j] = float(self._low_state.motor_state[j].q)
            self._hold_joints |= hold
        if self._thread is None:
            self._running = True
            self._weight_target = 1.0
            self._thread = threading.Thread(target=self._loop, name="arm_sdk_bus",
                                            daemon=True)
            self._thread.start()

    def detach(self) -> None:
        """腕の利用をやめる。最後の1本なら重みを0に下ろしてから送信を止める。"""
        with self._lock:
            self._users = max(0, self._users - 1)
            last = self._users == 0
        if not last or self._thread is None:
            return
        self._weight_target = 0.0
        t_end = time.monotonic() + WEIGHT_RAMP_SEC + 0.5
        while self._weight > 0.0 and time.monotonic() < t_end:
            time.sleep(0.01)
        self._running = False
        self._thread.join(timeout=1.0)
        self._thread = None
        with _ArmSdkBus._lock:
            _ArmSdkBus._instance = None

    def set_traj(self, joints: tuple, traj: _Traj) -> None:
        with self._state_lock:
            self._trajs[joints] = traj

    def current_target(self, joints: tuple) -> list[float] | None:
        with self._state_lock:
            tr = self._trajs.get(joints)
        if tr is not None:
            return tr.at(time.monotonic())
        with self._state_lock:
            if all(j in self._hold_q for j in joints):
                return [self._hold_q[j] for j in joints]
        return None

    # ---------- 送信スレッド ----------
    def _loop(self) -> None:
        next_t = time.monotonic()
        dw = CONTROL_DT / WEIGHT_RAMP_SEC
        while self._running:
            now = time.monotonic()
            if self._weight < self._weight_target:
                self._weight = min(self._weight_target, self._weight + dw)
            elif self._weight > self._weight_target:
                self._weight = max(self._weight_target, self._weight - dw)
            try:
                self._send(now)
            except Exception as e:  # noqa: BLE001  送信失敗でスレッドを殺さない
                print(f"[arm_sdk_bus] 送信失敗: {e}")
            next_t += CONTROL_DT
            sleep = next_t - time.monotonic()
            if sleep > 0:
                time.sleep(sleep)
            else:
                next_t = time.monotonic()   # 遅れたら追いつこうとしない

    def _send(self, now: float) -> None:
        msg = self._default_cmd()
        with self._state_lock:
            msg.mode_pr = 0
            msg.mode_machine = self._mode_machine
            q_cmd = dict(self._hold_q)
            for joints, tr in self._trajs.items():
                for j, q in zip(joints, tr.at(now)):
                    q_cmd[j] = q
        msg.motor_cmd[NOT_USED_JOINT].q = float(self._weight)
        for j, q in q_cmd.items():
            mc = msg.motor_cmd[j]
            mc.mode = 1
            mc.q = float(q)
            mc.dq = 0.0
            mc.tau = 0.0
            mc.kp = ARM_KP
            mc.kd = ARM_KD
        msg.crc = self._crc.Crc(msg)
        self._pub.Write(msg)


class G1DArm(ArmInterface):
    """片腕の実装。両腕は左右で2インスタンス作れば共有バスが1本にまとめる。"""

    def __init__(
        self,
        side: str = "right",
        network_interface: str = "eth0",
        urdf_path: str | None = None,
        wrist_frame: str | None = None,
        cfg=None,
    ):
        from config import G1DConfig

        self.cfg = cfg or G1DConfig()
        self.side = side
        self.joints = RIGHT_ARM_JOINTS if side == "right" else LEFT_ARM_JOINTS
        self.network_interface = network_interface
        self.urdf_path = urdf_path or self.cfg.urdf_path or self._bundled_urdf_path()
        self.wrist_frame = wrist_frame or self.cfg.wrist_frame or (
            "right_wrist_yaw_joint" if side == "right" else "left_wrist_yaw_joint"
        )
        # 皿座標 (アプリ全体の作業座標) → ロボット基底座標の変換。
        # IK は基底座標前提なので、move_to の入口で必ず通す
        self._plate_R = None   # 3x3 回転 (list of list)
        self._plate_t = None   # 基底座標での皿座標原点 [mm]
        self._bus: _ArmSdkBus | None = None
        self._pin = None       # (model, data, tcp_frame_id, idx_qs, lo, hi)
        self._R_des = None     # 保持する先端姿勢 (初回 IK 時の姿勢を記録)
        self.xyz: tuple | None = None   # 直近に指令した先端位置 (皿座標)
        self.est_time_sec = 0.0

    # ---------- 座標変換 (皿座標 → 基底座標) ----------
    def set_plate_transform(self, origin_base_mm, rotation=None) -> None:
        """皿座標の原点の基底座標 [mm] と回転 (3x3、省略時は恒等) を設定。"""
        self._plate_t = [float(v) for v in origin_base_mm]
        self._plate_R = rotation

    def calibrate_from_plates(self, source_base_mm, target_base_mm,
                              source_plate_mm, target_plate_mm) -> None:
        """皿2枚の対応点から、水平面内のヨー回転+平行移動を求めて設定する。

        実機では「基底座標で測った皿中心」(lab_tools.py teach-plates) と
        「皿座標での皿中心」(config / カメラ実測) を渡す。
        机が水平でロボットが傾いていない前提 (ヨーのみ) 。
        """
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

    def load_plate_calibration(self, path: str) -> None:
        """lab_tools.py teach-plates が保存した JSON を読み込む。"""
        import json

        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        self._plate_R = data["R"]
        self._plate_t = data["t_mm"]

    @property
    def has_plate_transform(self) -> bool:
        return self._plate_t is not None

    def to_base(self, xyz_mm) -> tuple[float, float, float]:
        """皿座標 [mm] をロボット基底座標 [mm] に変換する。"""
        if self._plate_t is None:
            return tuple(float(v) for v in xyz_mm)
        R = self._plate_R or [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
        return tuple(
            sum(R[i][j] * float(xyz_mm[j]) for j in range(3)) + self._plate_t[i]
            for i in range(3)
        )

    @staticmethod
    def _bundled_urdf_path() -> str | None:
        """同梱の G1-D 専用URDF (models/urdf/g1_d.urdf) を探す。"""
        import os

        here = os.path.dirname(os.path.abspath(__file__))
        candidates = [
            os.path.join(here, "..", "models", "urdf", "g1_d.urdf"),
            os.path.join(here, "..", "..", "models", "urdf", "g1_d.urdf"),
            os.path.join(here, "models", "urdf", "g1_d.urdf"),
            os.path.join(os.getcwd(), "models", "urdf", "g1_d.urdf"),
        ]
        for path in candidates:
            if os.path.isfile(path):
                return os.path.normpath(path)
        return None

    # ---------- 接続 ----------
    def check_ready(self) -> None:
        """実機を動かしてよい設定か確かめる (足りなければ動かす前に止める)。"""
        missing = []
        if self.cfg.tcp_offset_mm is None:
            missing.append("G1DConfig.tcp_offset_mm (手首→道具先端のオフセット)")
        if not self.has_plate_transform and not self.cfg.plate_frame_is_base:
            missing.append("皿座標→基底座標の変換 (lab_tools.py teach-plates)")
        if missing:
            raise RuntimeError("実機の設定が足りない: " + " / ".join(missing)
                               + "  → docs/calibration-procedure.md を参照")

    def connect(self) -> None:
        import os

        from config import repo_path

        path = repo_path(self.cfg.plate_calibration_path)
        if path and os.path.isfile(path) and not self.has_plate_transform:
            self.load_plate_calibration(path)
        self.check_ready()
        self._bus = _ArmSdkBus.get(self.network_interface)
        self._bus.attach(self.joints, extra_hold=tuple(self.cfg.hold_extra_joints))

    def current_joint_positions(self) -> list[float] | None:
        if self._bus is None:
            return None
        return self._bus.joint_q(self.joints)

    # ---------- 関節軌道 ----------
    async def set_joint_targets(self, q_target, duration_sec: float | None = None,
                                speed: float = 1.0, accel_scale: float = 1.0) -> float:
        """現在の指令角から目標角へ最小躍度で動かす。所要秒を返す。

        duration_sec 未指定時は関節速度/加速度の上限から最短時間を出す。
        """
        if self._bus is None:
            raise RuntimeError("先に connect() を呼ぶこと")
        start = self._bus.current_target(tuple(self.joints)) or self.current_joint_positions()
        if start is None:
            raise RuntimeError("lowstate 未受信。connect と実機の状態を確認。")
        s = max(0.05, speed) * self.cfg.speed_scale
        dq = max(abs(b - a) for a, b in zip(start, q_target))
        T = min_jerk_duration(dq, self.cfg.max_joint_vel_rad_s * s,
                              self.cfg.max_joint_acc_rad_s2 * s * s * accel_scale)
        if duration_sec is not None:
            T = max(T, duration_sec)
        self._bus.set_traj(tuple(self.joints),
                           _Traj(start, list(q_target), time.monotonic(), T))
        await asyncio.sleep(T)
        self.est_time_sec += T
        return T

    # ---------- IK ----------
    def _ensure_model(self):
        if self._pin is not None:
            return self._pin
        if self.urdf_path is None:
            raise RuntimeError(
                "IKには URDF が必要。同梱の G1-D URDF (models/urdf/g1_d.urdf) が "
                "見つからない。G1DConfig.urdf_path に明示すること。"
            )
        import numpy as np
        import pinocchio as pin

        model = pin.buildModelFromUrdf(self.urdf_path)
        jid = model.getJointId(self.wrist_frame)
        if jid >= model.njoints:
            raise RuntimeError(f"URDF に {self.wrist_frame} がない")
        off = np.array(self.cfg.tcp_offset_mm or (0.0, 0.0, 0.0), dtype=float) / 1000.0
        parent_frame = model.getFrameId(self.wrist_frame)
        fid = model.addFrame(pin.Frame("tcp", jid, parent_frame,
                                       pin.SE3(np.eye(3), off), pin.FrameType.OP_FRAME))
        data = model.createData()
        joint_ids = [model.getJointId(n) for n in self._joint_names()]
        idx_qs = [model.joints[j].idx_q for j in joint_ids]
        idx_vs = [model.joints[j].idx_v for j in joint_ids]
        lo = np.array([model.lowerPositionLimit[i] for i in idx_qs])
        hi = np.array([model.upperPositionLimit[i] for i in idx_qs])
        q0 = pin.neutral(model)
        for name, val in self.cfg.ik_fixed_joints.items():
            j = model.getJointId(name)
            if j >= model.njoints:
                raise RuntimeError(f"ik_fixed_joints の {name} が URDF にない")
            q0[model.joints[j].idx_q] = float(val)
        self._pin = (model, data, fid, idx_qs, idx_vs, lo, hi, q0)
        return self._pin

    def forward_kinematics(self, arm_q) -> tuple[list[float], list[list[float]]]:
        """腕7関節の角度から、先端 (TCP) の基底座標 [mm] と姿勢 (3x3) を返す。"""
        import pinocchio as pin

        model, data, fid, idx_qs, _, _, _, q0 = self._ensure_model()
        q = q0.copy()
        for idx, val in zip(idx_qs, arm_q):
            q[idx] = val
        pin.framesForwardKinematics(model, data, q)
        M = data.oMf[fid]
        return [float(v) * 1000.0 for v in M.translation], M.rotation.tolist()

    def lock_orientation(self, rotation=None) -> None:
        """IK で保つ先端姿勢を設定する。None なら現在の関節角の姿勢を使う。"""
        import numpy as np

        if rotation is None:
            q = self.current_joint_positions()
            if q is None:
                raise RuntimeError("lowstate 未受信のため姿勢を記録できない")
            _, rotation = self.forward_kinematics(q)
        self._R_des = np.array(rotation, dtype=float)

    def _solve_ik(self, xyz_base_mm, seed_q: list[float],
                  pos_tol_mm: float = 0.5, rot_tol_deg: float = 1.0,
                  max_iter: int = 300) -> list[float]:
        """減衰最小二乗 IK。道具先端 (TCP) の位置と姿勢を合わせる。

        姿勢は lock_orientation で記録したもの (未記録なら種ポーズの姿勢)。
        関節リミットでクリップし、収束しなければ IKError (=動かさない)。
        """
        import numpy as np
        import pinocchio as pin

        model, data, fid, idx_qs, idx_vs, lo, hi, q0 = self._ensure_model()
        q = q0.copy()
        for idx, val in zip(idx_qs, seed_q):
            q[idx] = val
        if self._R_des is None and self.cfg.ik_orientation:
            pin.framesForwardKinematics(model, data, q)
            self._R_des = data.oMf[fid].rotation.copy()
        target = np.array(xyz_base_mm, dtype=float) / 1000.0
        use_rot = self.cfg.ik_orientation
        w_rot = 0.3          # 姿勢誤差[rad] の重み (位置[m]とのスケール合わせ)
        lam = 1e-3           # 減衰 (特異姿勢での暴れ防止)
        def err(qv):
            pin.framesForwardKinematics(model, data, qv)
            M = data.oMf[fid]
            ep = target - M.translation
            er = pin.log3(self._R_des @ M.rotation.T) if use_rot else np.zeros(3)
            return ep, er, float(np.linalg.norm(ep) ** 2 + (w_rot ** 2) * np.linalg.norm(er) ** 2)

        e_p, e_r, cost = err(q)
        for _ in range(max_iter):
            if (np.linalg.norm(e_p) * 1000 < pos_tol_mm
                    and math.degrees(np.linalg.norm(e_r)) < rot_tol_deg):
                return [float(q[i]) for i in idx_qs]
            J6 = pin.computeFrameJacobian(model, data, q, fid,
                                          pin.ReferenceFrame.LOCAL_WORLD_ALIGNED)
            J6 = J6[:, idx_vs]
            if use_rot:
                J = np.vstack([J6[:3], w_rot * J6[3:]])
                e = np.concatenate([e_p, w_rot * e_r])
            else:
                J, e = J6[:3], e_p
            dq = J.T @ np.linalg.solve(J @ J.T + lam * np.eye(J.shape[0]), e)
            # 1反復の変化を制限 (遠い目標で発散しない)
            n = np.linalg.norm(dq)
            if n > 0.2:
                dq *= 0.2 / n
            # バックトラッキング: 誤差が減らない歩幅は半分にする
            # (姿勢固定で z 方向の剛性が低い姿勢では、全歩幅だと振動する)
            step = 1.0
            for _ls in range(8):
                q_new = q.copy()
                for k, idx in enumerate(idx_qs):
                    q_new[idx] = float(np.clip(q[idx] + step * dq[k], lo[k], hi[k]))
                ep_n, er_n, cost_n = err(q_new)
                if cost_n < cost:
                    break
                step *= 0.5
            else:
                break   # どの歩幅でも改善しない = 局所解/リミット
            q, e_p, e_r, cost = q_new, ep_n, er_n, cost_n
        raise IKError(
            f"IK 未収束: 位置誤差 {np.linalg.norm(e_p) * 1000:.1f}mm / 姿勢誤差 "
            f"{math.degrees(np.linalg.norm(e_r)):.1f}deg (目標 {xyz_base_mm})。"
            "届かない位置か、関節リミットに当たっている")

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
    def _z_floor(self) -> float | None:
        if self.cfg.z_floor_mm is not None:
            return self.cfg.z_floor_mm
        return getattr(self, "auto_z_floor_mm", None)   # main が皿の z から設定

    async def move_to(self, xyz_mm, speed: float = 1.0, via=None,
                      accel_m_s2: float | None = None) -> None:
        """先端を皿座標 xyz_mm へ。via は先に通る経由点 (実機は止まって通る)。

        accel_m_s2 は区間別の加速度指定 (sim の 8 m/s^2 を基準に関節加速度を
        比例させる)。
        """
        if self._bus is None:
            raise RuntimeError("先に connect() を呼ぶこと")
        accel_scale = (accel_m_s2 / 8.0) if accel_m_s2 else 1.0
        for point in ([via] if via is not None else []) + [xyz_mm]:
            floor = self._z_floor()
            if floor is not None and float(point[2]) < floor:
                raise RuntimeError(
                    f"先端の目標 z={point[2]:.1f}mm が床 {floor:.1f}mm より下。指令を拒否")
            seed = self._bus.current_target(tuple(self.joints)) or \
                self.current_joint_positions()
            q = self._solve_ik(self.to_base(point), seed)
            await self.set_joint_targets(q, speed=speed, accel_scale=accel_scale)
            self.xyz = tuple(float(v) for v in point)

    async def home(self) -> None:
        # 退避ポーズは実機で教示して関節角を記録し、config に入れる (CALIBRATION)
        home_q = self.cfg.home_q_right if self.side == "right" else self.cfg.home_q_left
        await self.set_joint_targets(list(home_q), duration_sec=1.0)
        self.xyz = None

    def close(self) -> None:
        """重みを下ろして arm_sdk を手放す (両腕なら最後の1本で)。"""
        if self._bus is not None:
            self._bus.detach()
            self._bus = None
