"""BrainCo Revo2 Touch 制御ラッパー (bc-stark-sdk 2.0.9 の実APIに準拠).

実APIメモ (SDKの .pyi スタブで確認済み):
  devices = await sdk.auto_detect(port=..., protocol=...)
  ctx     = await sdk.init_from_detected(devices[0])
  await ctx.set_finger_positions(slave_id, positions)   # 長さ6, 0〜1000
  await ctx.set_finger_positions_and_durations(slave_id, positions, durations_ms)
  await ctx.get_finger_positions(slave_id)
  await ctx.get_touch_sensor_status(slave_id)
  await sdk.close_device_handler(ctx)
指位置の並び (6要素): [Thumb, ThumbAux, Index, Middle, Ring, Pinky]
触覚の並び (5要素, ThumbAuxなし): [Thumb, Index, Middle, Ring, Pinky]
  公式SDK・ROS定義とも5指分 (2026-11-30 GitHub精査で確認)。
  位置の6要素と zip すると index に Middle のデータが入るので分離する。
触覚: TouchFingerItem.normal_force1..3 / self_proximity1..2 / mutual_proximity
  近接は公式例が使う self_proximity1 を優先する。

sim=True のときは実機なしで同じインターフェースを返す。
シミュレーション側は「豆の大きさに応じた接触」を再現し、
閉じすぎると潰れる (force過大) ようにしてあるので、把持ロジックの検証ができる。
"""
from __future__ import annotations

import asyncio
import random
from dataclasses import dataclass

from bean_physics import (
    CLOSE_UNITS_PER_MM,
    CONTACT_BASE_UNITS,
    FORCE_EXPONENT,
    FORCE_K,
    BeanBody,
)
from config import HandConfig

FINGERS = ("thumb", "thumb_aux", "index", "middle", "ring", "pinky")
# 触覚は5指分のみ (ThumbAuxには触覚センサがない)
TOUCH_FINGERS = ("thumb", "index", "middle", "ring", "pinky")
THUMB, THUMB_AUX, INDEX = 0, 1, 2


@dataclass
class TouchReading:
    normal_force: dict[str, int]      # 指名 -> 法線力合計
    proximity: dict[str, int]         # 指名 -> 近接

    def contact(self, finger: str, threshold: int) -> bool:
        return self.normal_force.get(finger, 0) >= threshold


class Revo2Hand:
    def __init__(self, cfg: HandConfig, sim: bool = False, seed: int | None = None,
                 fast: bool = False, noisy: bool = False):
        self.cfg = cfg
        self.sim = sim
        self.fast = fast          # sim高速モード: 待ち時間をゼロにする (大量試行用)
        self.noisy = noisy        # sim用: 力ノイズ拡大+接触位置ジッタ
        self.est_time_sec = 0.0   # 実時間換算の所要時間見積もり (サイクル計測用)
        self._ctx = None
        self._sdk = None
        self._positions: list[int] = list(cfg.open_pose)
        self._rng = random.Random(seed)
        # シミュレーション用: 現在アプローチ中の豆の「接触が始まる閉じ量」
        self.sim_contact_close: int | None = None
        self._sim_contact_base: int | None = None
        self.sim_holding = False
        self.sim_over_close = 0   # 接触後に締めた量。少なすぎると滑り、多すぎると潰れる
        self._force_target: int | None = None
        self._slip_pending = False
        self._transport_started = False
        self.slip_happened = False
        # 物理モデル用 (より実機に近い sim)
        self.bean_mass_g = 0.0        # 豆の質量 (直径から密度で算出)
        self._misalign_mm = 0.0       # 先端と豆中心のずれ (サーボで圧縮される)
        self.transport_accel = 0.0    # 運搬時のピーク加速度 m/s^2
        self.popped_out = False
        self.bean_body: BeanBody | None = None
        self._sensor_drift = 0.0      # 個体差ドリフト (試行ごとに引く)
        self._prev_touch: TouchReading | None = None  # センサ遅延 (1ステップ分)
        self._pending_shift = 25      # 滑り/転がり時の接触ずれ量
        # 不確実性定量化 (UQ): 仮定パラメータ自体を分布から引くモード
        self.uq = False
        self._uq: dict = {}
        self._motor_factor = 1.0

    def apply_uq(self) -> None:
        """試行ごとに仮定パラメータを plausible な範囲で振り直す。"""
        r = self._rng
        self._uq = {
            "mass": r.uniform(0.85, 1.18),
            "k": r.uniform(0.8, 1.25),
            "drop": r.uniform(0.3, 3.0),
        }
        self._motor_factor = r.uniform(0.85, 1.15)

    # ---------- 接続 ----------
    async def connect(self) -> None:
        if self.sim:
            return
        import bc_stark_sdk as sdk  # pip install bc-stark-sdk

        self._sdk = sdk
        # protocol を "auto" 以外にしていれば、その方式だけを探す
        # (以前は設定に関係なく全方式を走査していた)
        proto = None
        if self.cfg.protocol and self.cfg.protocol.lower() != "auto":
            enum = getattr(sdk, "StarkProtocolType", None)
            proto = getattr(enum, self.cfg.protocol, None) if enum is not None else None
        try:
            devices = await sdk.auto_detect(port=self.cfg.port, protocol=proto)
        except TypeError:
            devices = await sdk.auto_detect(port=self.cfg.port)
        if not devices:
            raise RuntimeError("Revo2 Touch が見つからない。配線/電源/ポートを確認。")
        self._ctx = await sdk.init_from_detected(devices[0])
        found = await self.probe_slave_id()
        if found != self.cfg.slave_id:
            self.cfg.slave_id = found  # 設定と違う個体が応答した場合は合わせる
        await self._init_official()

    async def probe_slave_id(self) -> int:
        """応答するスレーブIDを走査する (RoboClaw の probe 方式)。

        左 0x7E / 右 0x7F の固定決め打ちだと、個体や配線の差し替えで
        無応答になる。設定値→0x7E→0x7F の順に motor_status を読み、
        応答したIDを返す。どれも応答しなければ設定値のまま返す。
        """
        candidates = list(dict.fromkeys([self.cfg.slave_id, 0x7E, 0x7F]))
        for sid in candidates:
            try:
                status = await self._call(self._ctx, "get_motor_status", sid)
                if status is not None and getattr(status, "positions", None):
                    return sid
            except Exception:  # noqa: BLE001
                continue
            try:
                pos = await self._call(self._ctx, "get_finger_positions", sid)
                if pos:
                    return sid
            except Exception:  # noqa: BLE001
                continue
        return self.cfg.slave_id

    async def _call(self, obj, name, *args):
        """SDKの同期/非同期どちらのバインディングでも呼べるようにする。"""
        fn = getattr(obj, name, None)
        if fn is None:
            return None
        out = fn(*args)
        if asyncio.iscoroutine(out):
            out = await out
        return out

    async def _init_official(self) -> None:
        """公式手順の初期化 (2026-11-30 GitHub精査で追加)。

        1. 指の単位モードを Normalized (0〜1000) に明示設定する。
           Physical のままだと位置指定の前提が崩れる。
        2. 触覚バリアントを判別する (容量式/圧力式でAPIが全く違う)。
        3. 触覚センサを有効化する (5指分ビット 0x1F) 並びに有効確認。
        SDKの版差で存在しないAPIは警告に留め、接続自体は継続する。
        """
        self.init_warnings: list[str] = []
        sid = self.cfg.slave_id
        ctx, sdk = self._ctx, self._sdk
        # 1. 単位モード
        try:
            mode = getattr(getattr(sdk, "FingerUnitMode", None), "Normalized", None)
            if mode is not None:
                await self._call(ctx, "set_finger_unit_mode", sid, mode)
            else:
                self.init_warnings.append("FingerUnitMode.Normalized がSDKにない")
        except Exception as e:  # noqa: BLE001
            self.init_warnings.append(f"set_finger_unit_mode 失敗: {e}")
        # 2. 触覚バリアント判別
        self.touch_variant = self.cfg.touch_variant
        if self.touch_variant == "auto":
            self.touch_variant = "unknown"
            try:
                info = await self._call(ctx, "get_device_info", sid)
                if info is not None:
                    if callable(getattr(info, "uses_revo2_touch_api", None)) and info.uses_revo2_touch_api():
                        self.touch_variant = "capacitive"
                    elif callable(getattr(info, "uses_pressure_touch_api", None)) and info.uses_pressure_touch_api():
                        self.touch_variant = "pressure"
            except Exception as e:  # noqa: BLE001
                self.init_warnings.append(f"触覚バリアント判別 失敗: {e}")
        # 3. 触覚有効化 (容量式は 0x1F。圧力式は setup ビットが異なるため
        #    判別できた場合のみ公式マスクを使う)
        try:
            mask = 0x3F if self.touch_variant == "pressure" else 0x1F
            await self._call(ctx, "touch_sensor_setup", sid, mask)
            await asyncio.sleep(0.5)
            enabled = await self._call(ctx, "get_touch_sensor_enabled", sid)
            if enabled is not None and not enabled:
                self.init_warnings.append("触覚センサが有効になっていない")
        except Exception as e:  # noqa: BLE001
            self.init_warnings.append(f"touch_sensor_setup 失敗: {e}")

    async def close(self) -> None:
        if self.sim or self._ctx is None:
            return
        await self.open_hand()
        await self._sdk.close_device_handler(self._ctx)
        self._ctx = None

    # ---------- 基本動作 ----------
    async def set_pose(self, pose, duration_ms: int | None = None) -> None:
        pose = [max(0, min(1000, int(p))) for p in pose]
        assert len(pose) == 6, "positions は長さ6"
        duration = duration_ms or self.cfg.move_duration_ms
        # モータ速度の上限: 大きな動きは指定時間より速くはならない
        if self._positions:
            delta = max(abs(p - q) for p, q in zip(pose, self._positions))
            duration = max(duration, int(delta / (2.2 * self._motor_factor)))
        self.est_time_sec += duration / 1000.0
        if self.sim:
            self._positions = pose
            if not self.fast:
                await asyncio.sleep(duration / 1000.0 * 0.05)  # simは20倍速
            return
        durations = [duration] * 6
        await self._ctx.set_finger_positions_and_durations(
            self.cfg.slave_id, pose, durations
        )
        await asyncio.sleep(duration / 1000.0)
        self._positions = pose

    async def open_hand(self, duration_ms: int | None = None) -> None:
        self.sim_holding = False
        await self.set_pose(self.cfg.open_pose, duration_ms=duration_ms)

    async def pinch_ready(self) -> None:
        pose = getattr(self, "_ready_pose", None) or self.cfg.pinch_ready_pose
        # 実際に使った先端開き (mm) を記録 (隣の豆を弾く判定に使う)
        self._ready_opening_mm = (CONTACT_BASE_UNITS - pose[2]) / CLOSE_UNITS_PER_MM
        await self.set_pose(pose)

    def set_ready_for_bean(self, diameter_mm: float, crowded: bool = False) -> None:
        """豆に合わせた予備成形: 先端開きを「豆幅 + 余裕」まで狭める。

        固定ポーズの開き (~11.9mm) は最大級の豆に合わせたもので、
        小さい豆・密集地では降下中に隣の豆を弾きやすい。対象の豆に
        合わせて狭めると、隣に当たる確率が下がる。
        """
        margin = 1.5 if crowded else 2.5
        close = int(CONTACT_BASE_UNITS - (diameter_mm + margin) * CLOSE_UNITS_PER_MM)
        pose = list(self.cfg.pinch_ready_pose)
        pose[0] = pose[2] = max(0, close)
        self._ready_pose = tuple(pose)

    def sim_neighbor_flick_roll(self, slow_descent: bool = False) -> bool:
        """降下時に先端が隣の豆を弾き、対象がずれる現象 (sim のみ)。

        先端開きの掃引範囲に隣の豆の縁が入ると起きる。対象が
        0.8〜2.4mm ずれる形でモデル化する。ゆっくり降下すれば
        衝撃が弱く、弾く確率は半分になる前提。
        """
        iso = getattr(self, "_isolation_mm", 999.0)
        opening = getattr(self, "_ready_opening_mm", 11.9)
        d = getattr(self, "_bean_diameter_mm", None) or 8.0
        threshold = (opening + d) / 2 + 1.0
        if iso >= threshold or self.bean_body is None:
            return False
        p = 0.6 * (1 - iso / threshold) * (0.5 if slow_descent else 1.0)
        if self._rng.random() >= p:
            return False
        shift = self._rng.uniform(0.8, 2.4)
        self._misalign_mm += shift
        self.bean_body.offset_along_mm += shift * 0.5
        return True

    async def read_motor_status(self) -> dict | None:
        """モータ状態 (位置/速度/電流/状態) を読む。simでは None。

        公式例は get_finger_positions でなく get_motor_status に統一
        されている (SDK 2.0.9)。電流は -1000〜1000 (mA相当)、
        状態には STALL が含まれる。
        """
        if self.sim or self._ctx is None:
            return None
        raw = await self._call(self._ctx, "get_motor_status", self.cfg.slave_id)
        if raw is None:
            return None
        return {
            "positions": list(getattr(raw, "positions", []) or []),
            "speeds": list(getattr(raw, "speeds", []) or []),
            "currents": list(getattr(raw, "currents", []) or []),
            "states": list(getattr(raw, "states", []) or []),
        }

    async def get_positions(self) -> list[int]:
        if self.sim:
            return list(self._positions)
        status = await self.read_motor_status()
        if status and status["positions"]:
            return [int(p) for p in status["positions"]]
        return list(await self._ctx.get_finger_positions(self.cfg.slave_id))

    # ---------- 触覚 ----------
    async def read_touch(self) -> TouchReading:
        if self.sim:
            # センサ遅延: 制御ループには1ステップ前の読みが届く
            cur = self._sim_touch()
            if not self.cfg.sensor_delay:
                self._prev_touch = cur
                return cur
            out = self._prev_touch if self._prev_touch is not None else cur
            self._prev_touch = cur
            return out
        raw = await self._ctx.get_touch_sensor_status(self.cfg.slave_id)
        # 実機の返り値は5指分の TouchFingerItem (ThumbAuxなし)。
        # 位置の6要素と並びが違うので TOUCH_FINGERS で受ける。
        # 属性が無い場合は0扱い。thumb_aux は触覚なしとして0で埋める。
        force = {name: 0 for name in FINGERS}
        prox = {name: 0 for name in FINGERS}
        items = raw if isinstance(raw, (list, tuple)) else getattr(raw, "fingers", [])
        for name, item in zip(TOUCH_FINGERS, items):
            force[name] = sum(
                getattr(item, f"normal_force{i}", 0) or 0 for i in (1, 2, 3)
            )
            # 近接は公式例が使う self_proximity1 優先 (無ければ mutual)
            if hasattr(item, "self_proximity1"):
                prox[name] = getattr(item, "self_proximity1", 0) or 0
            else:
                prox[name] = getattr(item, "mutual_proximity", 0) or 0
        return TouchReading(force, prox)

    def _sim_touch(self) -> TouchReading:
        # 運搬開始後に予約された滑り/転がりをここで発生させる
        if self._slip_pending and self._transport_started and self.sim_holding:
            self._slip_pending = False
            self.slip_happened = True
            self.sim_contact_close += self._pending_shift
            self.sim_over_close = max(
                0, max(self._positions[THUMB], self._positions[INDEX]) - self.sim_contact_close
            )
        force = {name: 0 for name in FINGERS}
        prox = {name: 0 for name in FINGERS}
        if self.sim_contact_close is not None:
            pinch_close = max(self._positions[THUMB], self._positions[INDEX])
            over = pinch_close - self.sim_contact_close
            if over > 0:
                # 押し込み量 (mm) -> 非線形の接触力 (N) -> センサ生値
                penetration = over / CLOSE_UNITS_PER_MM
                if self.bean_body is not None:
                    f_n = self.bean_body.normal_force_n(penetration)
                else:
                    f_n = over * 4 * self.FORCE_UNIT_N
                raw = f_n / self.FORCE_UNIT_N
                # 横ずれで親指/人差し指への荷重配分が偏る
                side = 0.0
                if self.bean_body is not None:
                    side = max(-0.25, min(0.25, self.bean_body.offset_side_mm * 0.04))
                for idx, split in ((THUMB, 1 + side), (INDEX, 1 - side)):
                    # センサ: 個体ドリフト + ガウスノイズ + 量子化
                    v = raw * split * (1 + self._sensor_drift)
                    v *= 1 + self._rng.gauss(0, 0.03 if self.noisy else 0.015)
                    force[FINGERS[idx]] = int(max(0, v + self._rng.gauss(0, 1.5)))
                    prox[FINGERS[idx]] = 800
                self.sim_holding = True
            else:
                # 接触前でも近づくと近接が上がる (2段閉じの切替に使う)
                gap = -over
                if gap < 80:
                    p = int(800 * (1 - gap / 80))
                    for idx in (THUMB, INDEX):
                        prox[FINGERS[idx]] = p
        return TouchReading(force, prox)

    # ---------- 豆つまみ専用 ----------
    # 物理定数 (sim の現実寄せ)。豆の質量は bean_physics.BeanBody が決める
    FORCE_UNIT_N = 0.01           # 触覚の生値1単位 = 0.01N とみなす (仮定。
                                  # 公式に換算根拠なし: 容量式の生値は無単位
                                  # カウント。実機キャリブレーション必須)
    GRAVITY = 9.81

    def friction_mu(self) -> float:
        """接触面の摩擦係数。指ピンチ+パッド想定。道具側は ToolHand で上書き。"""
        return 0.8 if self.cfg.finger_pads else 0.5

    def tip_force_n(self) -> float:
        """現在の締め量から先端 (指先) 力を N で推定する (非線形接触)。"""
        penetration = max(0, self.sim_over_close) / CLOSE_UNITS_PER_MM
        if self.bean_body is not None:
            return self.bean_body.normal_force_n(penetration)
        return self.sim_over_close * 4 * self.FORCE_UNIT_N

    def sim_set_bean(self, diameter_mm: float, error_mm: float = 0.0,
                     isolation_mm: float = 999.0) -> None:
        self._isolation_mm = isolation_mm
        """シミュレーション専用: 豆の大きさから接触開始の閉じ量を決める。

        error_mm はアプローチ位置誤差。接触位置がずれる形で効く。
        重力たわみ (±1mm) も誤差に乗る。豆は3軸楕円体として生成し、
        姿勢 (ヨー) でつまみ方向の有効幅が変わる。
        """
        sag_mm = self._rng.uniform(-1, 1) if self.noisy else 0.0  # 重力たわみ
        eff_error = error_mm + sag_mm
        self._last_eff_error_mm = eff_error
        self.bean_body = BeanBody.sample(
            diameter_mm, eff_error, self._rng,
            k_scale=self._uq.get("k", 1.0), mass_scale=self._uq.get("mass", 1.0),
            shape=getattr(self, "bean_shape", None),
        )
        self.bean_mass_g = self.bean_body.mass_g
        # 有効幅が接触開始の閉じ量を決める (幅8mm→閉じ605 の換算を維持)
        base = int(CONTACT_BASE_UNITS - self.bean_body.grasp_width_mm * CLOSE_UNITS_PER_MM)
        jitter = int(self._rng.uniform(-18, 18)) if self.noisy else 0
        self._sim_contact_base = base + jitter
        self.sim_contact_close = self._sim_contact_base + int(eff_error * 3)
        self.sim_holding = False
        self.sim_over_close = 0
        self._transport_started = False
        self.slip_happened = False
        self.popped_out = False
        self.release_slow = False
        self.accel_cap: float | None = None
        self._slip_pending = False  # 滑りは運搬開始時に物理条件から決める
        self._misalign_mm = abs(eff_error)
        self._sensor_drift = self._rng.uniform(-0.03, 0.03)
        self._prev_touch = None

    def sim_shift_target(self, dx_mm: float, dy_mm: float) -> None:
        """触覚サーチ用: 狙いを (dx, dy) ずらして再ピンチする際の誤差更新。

        豆のオフセット (軸方向/横方向) から誤差ベクトルを復元し、
        ずらした分を引いて再投影する。盲目的なずらしを忠実に模す。
        """
        if self.bean_body is None or self._sim_contact_base is None:
            return
        import math as _m

        bb = self.bean_body
        th = _m.radians(bb.yaw_deg)
        ex = bb.offset_along_mm * _m.cos(th) - bb.offset_side_mm * _m.sin(th)
        ey = bb.offset_along_mm * _m.sin(th) + bb.offset_side_mm * _m.cos(th)
        ex -= dx_mm
        ey -= dy_mm
        bb.offset_along_mm = ex * _m.cos(th) + ey * _m.sin(th)
        bb.offset_side_mm = -ex * _m.sin(th) + ey * _m.cos(th)
        eff = _m.hypot(ex, ey)
        self.sim_contact_close = self._sim_contact_base + int(eff * 3)
        self._misalign_mm = eff

    def sim_apply_servo(self) -> None:
        """視覚サーボで位置誤差を潰した後の状態を sim に反映する。

        補正には限界がある: 誤差の10%は残り、±5mmを超えた分は半分しか直らない
        (カメラ視野と補正移動量の制約を模す)。
        """
        if self._sim_contact_base is not None and self.sim_contact_close is not None:
            err = self.sim_contact_close - self._sim_contact_base
            self.sim_contact_close = self._sim_contact_base + int(err * 0.1)
        raw = self._misalign_mm
        a = abs(raw)
        resid = a * 0.1 + max(0.0, a - 5.0) * 0.5
        self._misalign_mm = resid
        if self.bean_body is not None:
            k = resid / a if a > 1e-9 else 0.1
            self.bean_body.offset_along_mm *= k
            self.bean_body.offset_side_mm *= k

    def notify_transport_start(self) -> None:
        self._transport_started = True
        # 運搬のピーク加速度を引く (アームの加減速プロファイル想定)。
        # 小さい豆では加速度に上限をかける (accel_cap) ので、その範囲で引く
        hi = self.cfg.accel_hi
        if getattr(self, "accel_cap", None):
            hi = min(hi, self.accel_cap)
        self.transport_accel = self._rng.uniform(self.cfg.accel_lo, hi)
        # 滑り判定: 摩擦で支えられる力 vs 豆にかかる力 (重力+慣性)。
        # 余裕が大きいほど滑りにくい。振動由来の最低確率も残す
        load_n = (self.bean_mass_g / 1000.0) * (self.GRAVITY + self.transport_accel)
        capacity_n = self.friction_mu() * 2 * self.tip_force_n()
        margin = capacity_n / load_n if load_n > 0 else 99.0
        if margin > 3:
            p_slip = 0.02
        elif margin > 1.5:
            p_slip = 0.15
        else:
            p_slip = 0.5
        # 転がり抜け (重心ずれのトルク) も同じ「ずれる」現象として予約する
        p_roll = 0.0
        if self.bean_body is not None:
            p_roll = self.bean_body.roll_probability(self.tip_force_n(), self.friction_mu())
        if self._rng.random() < p_roll:
            self._slip_pending = True
            self._pending_shift = 18
        elif self._rng.random() < p_slip:
            self._slip_pending = True
            self._pending_shift = 25

    def sim_popout_roll(self) -> bool:
        """つまみ損ないの跳ね出し (丸い豆が先端から弾ける現象)。

        長軸方向のずれと力から物理モデルで確率を出す。起きたら保持は失われる。
        """
        if self.bean_body is None:
            return False
        p = self.bean_body.popout_probability(self.tip_force_n(), self.friction_mu())
        if self._rng.random() < p:
            self.popped_out = True
            self.sim_holding = False
            self.sim_over_close = 0
            return True
        return False

    def sim_bounce_out_roll(self, drop_height_mm: float) -> bool:
        """リリース時に豆が皿の外へ跳ね出る確率 (落下高さの2乗で増える)。

        皿には縁がある前提で、係数は控えめに置く。落下高さには豆中心の分も含める。
        """
        p = 0.00001 * (drop_height_mm / 2.0) ** 2
        if getattr(self, "release_slow", False):
            p *= 0.4  # ゆっくり開くと転がり落ちて跳ねが減る
        return self._rng.random() < p

    def _jump_over_units(self, delta_mm: float) -> int:
        """先行閉じの行き過ぎ量 (units)。推定直径に対する割合で頭打ちにする。

        小さい/薄い豆では、力目標から逆算した押し込み量が豆の半幅を
        超えて、指が豆を通り抜けてしまう (接触ゼロになる) ため。
        """
        cap_mm = max(0.8, (getattr(self, "_bean_diameter_mm", None) or 8.0) * 0.35)
        frac = 0.85 if getattr(self, "safe_mode", False) else 0.92
        return int(min(delta_mm * frac, cap_mm) * CLOSE_UNITS_PER_MM)

    def set_force_target_for_bean(self, diameter_mm: float) -> None:
        """豆の大きさで力目標を微調整する (実機で要再調整)。

        小さい豆は厚みが薄く、転がり抜けへの余裕 (摩擦トルク ∝ 厚み) が
        小さいので、締め量の余裕を増やすために目標を上げる。
        以前は一律 325-345 に丸めていて、小豆で落下が残った。
        """
        self._bean_diameter_mm = diameter_mm
        if diameter_mm < 8.0:
            t = 345 + int((8.0 - diameter_mm) * 2)
            self._force_target = max(345, min(355, t))
        else:
            t = self.cfg.grasp_force_target + int((diameter_mm - 8.0) * 5)
            self._force_target = max(325, min(345, t))

    def _force_band(self) -> tuple[int, int]:
        target = self._force_target or self.cfg.grasp_force_target
        return target - self.cfg.grasp_force_band, target + self.cfg.grasp_force_band

    def predict_contact_close(self, diameter_mm: float) -> int:
        """知覚の直径見積もりから接触開始の閉じ量を予測する (フィードフォワード用)。"""
        return int(CONTACT_BASE_UNITS - diameter_mm * CLOSE_UNITS_PER_MM)

    def _transmission(self) -> float:
        """指力->先端力の伝達率。指ピンチは1.0、道具は ToolHand が上書き。"""
        return 1.0

    async def release_bean(self, duration_ms: int = 60) -> None:
        """リリース専用の部分開き: 豆が落ちる分だけ開く。

        豆が落ちるのは開きが押し込み量を超えた時点。それより先の開きは
        次の pinch_ready が移動中に済ませればいいので、ここでは
        「押し込み量 + 小さいクリアランス」までだけ開く (適応量)。
        残りの開きは次の pinch_ready が移動中に済ませる。
        ゆっくり開くと豆が転がり落ちて跳ねにくい (sim_bounce_out_roll が参照)。
        """
        self.release_slow = True
        pose = list(await self.get_positions())
        open_units = 190
        predicted = getattr(self, "_predicted_close", None)
        if predicted is not None:
            over = max(pose[THUMB], pose[INDEX]) - predicted
            clearance = 35 if getattr(self, "safe_mode", False) else 18
            open_units = max(120, min(210, over + clearance))
        for idx in (THUMB, INDEX):
            pose[idx] = max(0, pose[idx] - open_units)
        self.sim_holding = False
        await self.set_pose(pose, duration_ms=duration_ms)

    async def pre_close(self, predicted_close: int) -> None:
        """降下中に先行して閉じる分: 予測接触+目標締めの85%までジャンプする。

        アームの降下と並行して行う前提 (呼び出し側で重なりを差し引く)。
        直径推定が外れて予測が深すぎる場合に備え、ジャンプは2段に分け、
        途中で触覚を見て力が既に高い場合は2段目を止める (潰し安全)。
        """
        cfg = self.cfg
        target_raw = self._force_target or cfg.grasp_force_target
        f_target_n = target_raw * self.FORCE_UNIT_N / self._transmission()
        delta_mm = (f_target_n / FORCE_K) ** (1 / FORCE_EXPONENT) if f_target_n > 0 else 0.0
        jump_to = min(int(predicted_close + self._jump_over_units(delta_mm)), cfg.pinch_close_max)
        pose = list(await self.get_positions())
        close = max(pose[THUMB], pose[INDEX])
        if jump_to <= close:
            return
        mid = close + int((jump_to - close) * 0.6)
        for dest in (mid, jump_to):
            pose[THUMB] = dest
            pose[INDEX] = dest
            await self.set_pose(pose, duration_ms=cfg.pinch_step_duration_ms)
            if dest != jump_to:
                touch = await self.read_touch_latest()
                f = (touch.normal_force["thumb"] + touch.normal_force["index"]) / 2
                _, hi = self._force_band()
                if f > hi * 0.8:
                    break  # 予測より早く接触している。これ以上跳ばない

    async def pinch_until_contact(self, prepared: bool = False,
                                  predicted_close: int | None = None) -> TouchReading:
        """力制御ピンチ (2段閉じ).

        1) 近接が立つまでは粗い刻みで速く閉じる。予測接触位置があれば
           その手前まで1回の移動でジャンプする (フィードフォワード)
        2) 近接が立ったら細かい刻みに切り替え、両指の接触を検出する
        3) 指先力が目標帯に入るまで閉じ/開きを微調整する (regulate_force)
        prepared=True のときは pinch_ready 済みとして開始する (アーム移動と並行実施の分)。
        """
        cfg = self.cfg
        if not prepared:
            await self.pinch_ready()
        pose = list(await self.get_positions())
        touch = await self.read_touch()
        close = max(pose[THUMB], pose[INDEX])
        # フィードフォワード: 予測接触 + 目標力に必要な締め量の85% まで一気に閉じる。
        # 残り15%と予測誤差分は力制御ループが詰める (潰し側に余裕を持たせる)
        if predicted_close is not None:
            self._predicted_close = predicted_close  # リリースの開き量の算出に使う
            target_raw = self._force_target or cfg.grasp_force_target
            f_target_n = target_raw * self.FORCE_UNIT_N / self._transmission()
            delta_mm = (f_target_n / FORCE_K) ** (1 / FORCE_EXPONENT) if f_target_n > 0 else 0.0
            jump_to = min(int(predicted_close + self._jump_over_units(delta_mm)), cfg.pinch_close_max)
            if jump_to > close:
                close = jump_to
                pose[THUMB] = close
                pose[INDEX] = close
                await self.set_pose(pose, duration_ms=cfg.pinch_step_duration_ms)
                touch = await self.read_touch()
        # フェーズ1: 粗閉じ (近接 or 接触まで)
        while close < cfg.pinch_close_max:
            if (
                touch.proximity.get("thumb", 0) >= cfg.proximity_threshold
                or touch.proximity.get("index", 0) >= cfg.proximity_threshold
                or touch.contact("thumb", cfg.touch_contact_threshold)
            ):
                break
            close += cfg.fast_close_step
            pose[THUMB] = close
            pose[INDEX] = close
            await self.set_pose(pose, duration_ms=cfg.pinch_step_duration_ms)
            touch = await self.read_touch()
        # フェーズ2: 細かい刻みで接触まで
        contacted = touch.contact("thumb", cfg.touch_contact_threshold) and touch.contact(
            "index", cfg.touch_contact_threshold
        )
        while close < cfg.pinch_close_max and not contacted:
            close += cfg.pinch_close_step
            pose[THUMB] = close
            pose[INDEX] = close
            await self.set_pose(pose, duration_ms=cfg.pinch_step_duration_ms)
            touch = await self.read_touch()
            contacted = touch.contact(
                "thumb", cfg.touch_contact_threshold
            ) and touch.contact("index", cfg.touch_contact_threshold)
        if not contacted:
            return touch
        if not cfg.force_control:
            # 旧方式 (比較用): 固定量だけ締める
            pose[THUMB] = min(cfg.pinch_close_max, close + cfg.squeeze_delta)
            pose[INDEX] = min(cfg.pinch_close_max, close + cfg.squeeze_delta)
            await self.set_pose(pose, duration_ms=cfg.pinch_step_duration_ms)
            touch = await self.read_touch()
            if self.sim and self.sim_contact_close is not None:
                self.sim_over_close = pose[THUMB] - self.sim_contact_close
            return touch
        return await self.regulate_force()

    async def regulate_force(self) -> TouchReading:
        """現在の把持の指先力を目標帯へ寄せる。運搬中の締め直しにも使う。

        所要時間は last_regulate_sec に残す (運搬と並行実施できる分を
        呼び出し側で重ね合わせるため)。
        """
        t0 = self.est_time_sec
        cfg = self.cfg
        pose = list(await self.get_positions())
        close = max(pose[THUMB], pose[INDEX])
        lo, hi = self._force_band()
        touch = await self.read_touch()
        target = (lo + hi) / 2
        for _ in range(40):
            f = (touch.normal_force["thumb"] + touch.normal_force["index"]) / 2
            if lo <= f <= hi:
                break
            # センサ遅延があるのでゲインは控えめに (1ステップ最大14)。
            # 大きくすると遅延と噛んで行き過ぎて潰しが出る (実測で確認済み)。
            # 力の読みは閉じ量1あたり約3.3増える換算で刻みを決める。
            # 適応ゲイン (Δ力/Δ閉じ推定) も試したが、遅延とノイズで推定が
            # 暴れて潰しが増えた (10万試行で 3→11件) ので固定値が正解
            step_cap = 10 if getattr(self, "safe_mode", False) else 14
            step = max(5, min(step_cap, int(abs(target - f) / 3.3)))
            delta = step if f < lo else -step
            close = max(0, min(cfg.pinch_close_max, close + delta))
            pose[THUMB] = close
            pose[INDEX] = close
            await self.set_pose(pose, duration_ms=cfg.pinch_step_duration_ms)
            touch = await self.read_touch()
        if self.sim and self.sim_contact_close is not None:
            self.sim_over_close = close - self.sim_contact_close
        self.last_regulate_sec = self.est_time_sec - t0
        return touch

    async def read_touch_latest(self) -> TouchReading:
        """遅延なしの最新読み (継続監視している前提の箇所で使う)。"""
        if self.sim:
            cur = self._sim_touch()
            self._prev_touch = cur
            return cur
        return await self.read_touch()

    async def check_and_regrip(self) -> TouchReading:
        """運搬中の監視: 力が目標帯の下限を割っていたら締め直す。"""
        touch = await self.read_touch_latest()
        lo, _ = self._force_band()
        f = (touch.normal_force["thumb"] + touch.normal_force["index"]) / 2
        if 0 < f < lo:
            touch = await self.regulate_force()
        return touch

    async def is_holding(self) -> bool:
        if self.sim:
            if not self.sim_holding:
                return False
            # 締め量が足りないと持ち上げ時に滑る (sim の落下モデル)。
            # 指先パッドがあると摩擦で必要量が下がる
            need = 55 if self.cfg.finger_pads else 70
            if self.sim_over_close < need:
                return self._rng.random() > 0.5
            return True
        touch = await self.read_touch()
        return touch.contact(
            "thumb", self.cfg.touch_contact_threshold
        ) and touch.contact("index", self.cfg.touch_contact_threshold)

    async def is_crushed(self, touch_threshold: int | None = None) -> bool:
        """締めすぎ判定。触覚に加え、実機ではモータ電流と STALL でも見る。

        電流は公式 MotorStatus の currents (親指・人差し指)、状態は
        states の STALL。見るのはピンチに使う親指・人差し指だけ:
        以前は全指の STALL を見ていたが、道具を握っている中指〜小指は
        常時 STALL になりうるため、毎回「潰し」と誤判定する恐れがあった。
        STALL はピンチ指でも「豆に当たって止まった」だけで立つ可能性が
        あるので、stall_counts_as_crush で外せる (ラボで要確認)。
        simでは motor_status が無いので触覚のみ (従来通り)。
        """
        thr = self.cfg.touch_crush_threshold if touch_threshold is None else touch_threshold
        touch = await self.read_touch()
        if any(v >= thr for v in touch.normal_force.values()):
            return True
        status = await self.read_motor_status()
        if not status:
            return False
        currents = status["currents"]
        for idx in (THUMB, INDEX):
            if idx < len(currents) and abs(currents[idx]) >= self.cfg.motor_crush_current:
                return True
        if not self.cfg.stall_counts_as_crush:
            return False
        states = status["states"]
        return any(self._is_stall(states[i]) for i in (THUMB, INDEX) if i < len(states))

    @staticmethod
    def _is_stall(state) -> bool:
        name = getattr(state, "name", None) or str(state)
        return "STALL" in str(name).upper()
