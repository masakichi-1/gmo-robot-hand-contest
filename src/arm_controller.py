"""アーム側インターフェース.

Revo2 Touch はハンド単体なので、手首の移動 (皿の上へ寄る/持ち上げる/別皿へ) は
アーム側の仕事。ここは受け口だけ定義し、実機アーム (Unitree G1-D 等) の
SDKが分かったら SimulatedArm と同じメソッドを実装して差し替える。
"""
from __future__ import annotations

import asyncio
from abc import ABC, abstractmethod


class ArmInterface(ABC):
    @abstractmethod
    async def move_to(self, xyz_mm, speed: float = 1.0, via=None,
                      accel_m_s2: float | None = None) -> None:
        """道具先端 (TCP) を皿座標 xyz_mm (mm) へ移動。via は先に通る経由点。

        accel_m_s2 は区間別の加速度指定 (皿間の移動だけ速くする)。
        実装は必ず受け取ること (pick_and_place が常に渡す)。
        """

    @abstractmethod
    async def home(self) -> None:
        """退避位置へ。"""


class SimulatedArm(ArmInterface):
    # 実時間見積もり: 台形速度プロファイル (加速->巡航->減速) で移動時間出す。
    # 移動後は先端振動が残る (振幅は距離で増え、指数減衰する想定を振幅値で保持)
    # 加速度は現実的な計画値 8 m/s^2 (G1 の腕ピークトルク 25Nm に対し、
    # 加速+重力トルクに余裕を持たせた値)。14 m/s^2 まで上げると 0.84秒に
    # なるが、トルク的に持続不可能と判断して採用しなかった (感度表は
    # BENCHMARK_RESULTS 第15ラウンド参照)。V は上限値で、短距離では
    # 三角プロファイルのため実際は ~1.4 m/s までしか出ない
    V_MAX_MM_S = 1800.0
    A_MAX_MM_S2 = 8000.0

    def __init__(self, fast: bool = False):
        self.xyz = (0.0, 0.0, 200.0)
        self.trajectory: list[tuple] = []
        self.fast = fast
        self.est_time_sec = 0.0
        self.tip_vibration_mm = 0.0
        self.peak_accel_m_s2 = 0.0

    async def move_to(self, xyz_mm, speed: float = 1.0, via=None,
                      accel_m_s2: float | None = None) -> None:
        import math

        target = tuple(float(v) for v in xyz_mm)
        if via is not None:
            # 経由点で止まらないブレンド移動: 全行程を1つの台形プロファイル
            # として時間を出す (コーナー通過の分だけ 6% 増し)。
            # 停止後の振動は最終区間が支配的だが、前区間の揺れも一部残る
            via_t = tuple(float(v) for v in via)
            d1 = math.dist(self.xyz, via_t)
            d2 = math.dist(via_t, target)
            return await self._move_timed(target, d1 + d2, speed, blend=True,
                                          vib_dist=d2 + 0.25 * d1,
                                          accel_m_s2=accel_m_s2)
        dist = math.dist(self.xyz, target)
        return await self._move_timed(target, dist, speed, blend=False, vib_dist=dist,
                                      accel_m_s2=accel_m_s2)

    async def _move_timed(self, target, dist: float, speed: float, blend: bool,
                          vib_dist: float, accel_m_s2: float | None = None) -> None:
        import math

        v = self.V_MAX_MM_S * max(speed, 0.1)
        # 速度を落とす指示では加速度も連動して下がる (台形プランナの
        # スケーリング)。以前は加速度固定で、短距離では速度指定が
        # ほぼ効かなかった
        a = self.A_MAX_MM_S2 * (max(speed, 0.1) ** 2 if speed < 1.0 else 1.0)
        if accel_m_s2 is not None and speed >= 1.0:
            # 区間別の加速度指定 (TOPP の考え方: 全区間一律の上限でなく、
            # 移動区間だけ関節余裕を使う)。振動は加速度に比例して増える
            a = accel_m_s2 * 1000.0
        if dist < v * v / a:
            t = 2 * math.sqrt(dist / a)          # 三角プロファイル (巡航なし)
            self.peak_accel_m_s2 = a / 1000.0
        else:
            t = dist / v + v / a                  # 台形プロファイル
            self.peak_accel_m_s2 = a / 1000.0
        if blend:
            t *= 1.06   # コーナー通過時の減速ぶん
        self.est_time_sec += t
        # 停止後の残留振動: 長い移動ほど大きく、加速度が高いほど大きい
        vib = (0.3 + vib_dist * 0.004) * (a / 3500.0)
        self.tip_vibration_mm = min(3.0, vib)
        self.xyz = target
        self.trajectory.append(self.xyz)
        if not self.fast:
            await asyncio.sleep(0.02)

    async def home(self) -> None:
        await self.move_to((0.0, 0.0, 200.0))


# 実機用スタブ (G1-D は g1d_arm.G1DArm が実装済み。別アーム用のひな形)
class RealArm(ArmInterface):
    def __init__(self, *args, **kwargs):
        raise NotImplementedError(
            "アーム実機のSDKに合わせて move_to/home を実装して差し替えること"
        )

    async def move_to(self, xyz_mm, speed: float = 1.0, via=None,
                      accel_m_s2: float | None = None) -> None: ...
    async def home(self) -> None: ...
