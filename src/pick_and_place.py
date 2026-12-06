"""豆1粒の pick & place 状態遷移 (4区間に分割)。

区間:
  approach  皿A上空へ移動 (指の予備成形と並行)          … ロック不要
  grasp     視覚サーボ降下 → 触覚ピンチ → 保持確認      … 元皿ゾーン
  transport 斜め1移動で皿Bへ (力調整は並行、締め直し)   … ロック不要
  release   皿Bで「置く」リリース                        … 先皿ゾーン

単腕では try_pick_and_place が4区間を直列実行する。両腕パイプライン
(dual_arm) では grasp と release だけをゾーンロックし、approach と
transport はもう片腕の作業と重ねる。
成功時はホームに戻らない (次の豆へ直行)。失敗時のみ退避する。
失敗 (空振り/落下/潰し) は理由付きで返し、呼び出し側がリトライ判断する。
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

from arm_controller import ArmInterface
from config import ContestConfig
from hand_controller import Revo2Hand
from perception import Bean


class PickResult(str, Enum):
    SUCCESS = "success"
    NO_CONTACT = "no_contact"     # 閉じ切っても触れなかった (位置ずれ)
    DROPPED = "dropped"           # 持ち上げ/運搬後に保持できていない
    CRUSHED = "crushed"           # 締めすぎ
    BOUNCED = "bounced"           # リリース時に皿の外へ跳ね出た


@dataclass
class PickOutcome:
    result: PickResult
    bean: Bean


@dataclass
class _Base:
    bean: Bean
    hand0: float
    arm0: float
    overlap: float
    cum_sec: float          # ここまでの累積サイクル時間 (重なり差引済)


@dataclass
class ApproachState(_Base):
    approach_error_mm: float
    predicted: int = 0        # 先行閉じの予測接触位置 (approach で実施済み)
    blended: bool = False     # True なら降下まで一筆書きで移動済み


@dataclass
class PickState(_Base):
    """grasp 成功後の中間状態。"""
    gentle: bool
    round_bean: bool
    clean_grasp: bool = True   # 触覚サーチなしで一発で掴めたか


@dataclass
class PlaceState(_Base):
    """transport 成功後 (リリース直前) の中間状態。"""
    release_h: int


class PickAndPlace:
    def __init__(self, cfg: ContestConfig, hand: Revo2Hand, arm: ArmInterface, sim: bool = False):
        self.cfg = cfg
        self.hand = hand
        self.arm = arm
        self.sim = sim
        hand.safe_mode = cfg.safe_mode   # ハンド側の連動設定 (ジャンプ率等)
        self.last_cycle_est_sec = 0.0   # 直近サイクルの実時間見積もり (並行分は差引済)
        self.last_approach_est_sec = 0.0
        self.last_grasp_est_sec = 0.0
        self.last_transport_est_sec = 0.0
        self.last_release_est_sec = 0.0
        # 互換用 (pick = approach+grasp, place = transport+release)
        self.last_pick_est_sec = 0.0
        self.last_place_est_sec = 0.0
        self._stage = 0                 # 0:未開始 1:approach済 2:grasp済 3:transport済

    # ---------- 時間計測 ----------
    def _cum(self, st: _Base) -> float:
        return (self.hand.est_time_sec - st.hand0) + (
            getattr(self.arm, "est_time_sec", 0.0) - st.arm0) - st.overlap

    def _finish_cycle(self, st: _Base) -> None:
        self.last_cycle_est_sec = self._cum(st)
        total = self.last_cycle_est_sec
        if self._stage >= 3:
            self.last_release_est_sec = total - self._cum_at_transport_end
            self.last_place_est_sec = total - self._cum_at_grasp_end
        elif self._stage == 2 and getattr(self, "_fail_during", "") == "transport":
            # 運搬中の失敗: transport 区間に帰属させる (release ゾーンは未使用)
            self.last_transport_est_sec = total - self._cum_at_grasp_end
            self.last_release_est_sec = 0.0
            self.last_place_est_sec = self.last_transport_est_sec
        elif self._stage >= 2:
            self.last_place_est_sec = 0.0
            self.last_pick_est_sec = total
        else:
            self.last_pick_est_sec = total
            self.last_place_est_sec = 0.0

    async def _move_above(self, x: float, y: float, z: float,
                          speed: float | None = None, via=None,
                          transit: bool = False) -> None:
        await self.arm.move_to(
            (x, y, z), speed=self.cfg.arm.move_speed if speed is None else speed,
            via=via,
            accel_m_s2=self.cfg.arm.transit_accel_m_s2 if transit else None)

    def _clear_z(self) -> float | None:
        """皿の縁を越えるのに要る先端高さ (皿座標)。縁が未設定/0 なら None。

        sim では plate_rim_height_mm=None を平皿 (縁0) とみなす。実機は
        main が未設定での起動を拒否する。
        """
        arm = self.cfg.arm
        rim = arm.plate_rim_height_mm
        if not rim:
            return None
        base = max(arm.source_plate_xyz[2], arm.target_plate_xyz[2])
        return base + rim + arm.rim_clearance_margin_mm

    async def _lift_and_cross(self, x: float, y: float, speed: float | None = None) -> None:
        """縁越えの移動: 今いる位置の真上へ上がってから、(x, y) の真上へ渡る。

        以前は皿Aの把持高さ (+8mm) から皿Bの +1mm へ斜め一直線に動いており、
        縁の高さが数mmを超える皿では道具が縁に当たる経路だった。
        """
        cz = self._clear_z()
        if cz is None:
            return
        cur = getattr(self.arm, "xyz", None)
        via = None
        if cur is not None and float(cur[2]) < cz:
            via = (float(cur[0]), float(cur[1]), cz)
        await self._move_above(x, y, cz, speed=speed, via=via, transit=True)

    # ---------- 直列実行 (単腕) ----------
    async def try_pick_and_place(self, bean: Bean, approach_error_mm: float = 0.0,
                                 true_bean: Bean | None = None) -> PickOutcome:
        # 密集地では低速降下が要るのでブレンドしない
        st = await self.approach(bean, approach_error_mm, true_bean,
                                 blend=bean.isolation_mm >= 14.0)
        st2 = await self.grasp(st)
        if isinstance(st2, PickOutcome):
            return st2
        st3 = await self.transport(st2)
        if isinstance(st3, PickOutcome):
            return st3
        return await self.release(st3)

    async def pick(self, bean: Bean, approach_error_mm: float = 0.0,
                   true_bean: Bean | None = None):
        """互換用: approach + grasp。"""
        st = await self.approach(bean, approach_error_mm, true_bean)
        return await self.grasp(st)

    async def place(self, state: PickState) -> PickOutcome:
        """互換用: transport + release。"""
        st = await self.transport(state)
        if isinstance(st, PickOutcome):
            return st
        return await self.release(st)

    # ---------- approach ----------
    async def approach(self, bean: Bean, approach_error_mm: float = 0.0,
                       true_bean: Bean | None = None,
                       blend: bool = False) -> ApproachState:
        """豆の上空へ。予備成形と先行閉じは移動と並行する前提で重なりを差し引く。

        bean は「知覚の推定値」。sim の真値は true_bean (未指定なら bean と同一)。
        blend=True のときはホバーで止まらず、そのまま降下高まで一筆書きで
        移動する (単腕専用。両腕ではゾーン侵入のタイミングがずれるため使わない)。
        """
        self._stage = 0
        arm = self.cfg.arm
        src_z = arm.source_plate_xyz[2]
        hand0 = self.hand.est_time_sec
        arm0 = getattr(self.arm, "est_time_sec", 0.0)

        if self.sim:
            truth = true_bean or bean
            if true_bean is not None:
                import math

                approach_error_mm = math.hypot(
                    bean.x_mm - truth.x_mm, bean.y_mm - truth.y_mm)
            self.hand.sim_set_bean(truth.diameter_mm, error_mm=approach_error_mm,
                                   isolation_mm=truth.isolation_mm)
        self.hand.set_force_target_for_bean(bean.diameter_mm)
        # 密集地では予備成形の開きを対象の豆に合わせて狭める (隣を弾かない)
        if getattr(self.hand, "use_adaptive_ready", True) and bean.isolation_mm < 16.0:
            self.hand.set_ready_for_bean(bean.diameter_mm, crowded=True)
        else:
            self.hand._ready_pose = None

        # 縁のある皿では、まず縁より上を通って豆の真上まで渡る
        await self._lift_and_cross(bean.x_mm, bean.y_mm)
        if blend:
            await self._move_above(bean.x_mm, bean.y_mm, src_z + arm.approach_height_mm,
                                   via=(bean.x_mm, bean.y_mm, src_z + arm.hover_height_mm),
                                   transit=True)
        else:
            await self._move_above(bean.x_mm, bean.y_mm, src_z + arm.hover_height_mm,
                                   transit=True)
        await self.hand.pinch_ready()
        # 先行閉じも移動中に済ませる (予測は豆径だけで決まるので降下を待たない)
        predicted = self.hand.predict_contact_close(bean.diameter_mm)
        await self.hand.pre_close(predicted)
        overlap = min(
            self.hand.est_time_sec - hand0,
            getattr(self.arm, "est_time_sec", 0.0) - arm0,
        )
        st = ApproachState(bean=bean, hand0=hand0, arm0=arm0, overlap=overlap,
                           cum_sec=0.0, approach_error_mm=approach_error_mm,
                           predicted=predicted, blended=blend)
        st.cum_sec = self._cum(st)
        self.last_approach_est_sec = st.cum_sec
        self._stage = 1
        return st

    # ---------- grasp (元皿ゾーン) ----------
    async def grasp(self, st: ApproachState) -> PickState | PickOutcome:
        cfg, arm = self.cfg, self.cfg.arm
        bean = st.bean
        src_z = arm.source_plate_xyz[2]
        overlap = st.overlap

        # 視覚サーボ: 降下しながら補正する (止まって寄せ直す移動はしない)。
        # 先行閉じは approach の移動中に実施済み (st.predicted)
        if st.approach_error_mm != 0.0 and self.sim:
            self.hand.sim_apply_servo()
        predicted = st.predicted
        slow = bean.isolation_mm < 14.0
        if not st.blended:
            # 密集地では最終降下をゆっくりにする (隣の豆を弾きにくく)
            await self._move_above(bean.x_mm, bean.y_mm, src_z + arm.approach_height_mm,
                                   speed=self.cfg.arm.move_speed * (0.6 if slow else 1.0))
        # アーム停止直後の残留振動が先端位置の乱れとして残る
        if self.sim:
            vib = getattr(self.arm, "tip_vibration_mm", 0.0)
            self.hand._misalign_mm += vib * 0.3
            if self.hand.bean_body is not None:
                self.hand.bean_body.offset_along_mm += vib * 0.3

        # 降下の最終段で、先端が隣の豆を弾いて対象がずれることがある。
        # 視覚サーボは降下中も効いているので、ずれた分はその場で
        # 補正し直す (補正しきれない残差だけが残る)
        if self.sim and self.hand.sim_neighbor_flick_roll(slow_descent=slow):
            self.hand.sim_apply_servo()
        # 触覚ピンチ (2段閉じ+力制御)。予備成形と先行閉じは実施済み。
        # 小さい豆は許容誤差が小さいので、接触がなければ狙いをずらして
        # 最大2回まで触覚サーチする (大きい豆ではやらない: 時間の無駄)
        shifts = [(0.0, 0.0)]
        if bean.diameter_mm < 7.0:
            shifts += [(1.6, 0.0), (-1.6, 0.0)]
        touch = None
        for i, (sx, sy) in enumerate(shifts):
            if i > 0:
                px, py = shifts[i - 1]
                if self.sim:
                    self.hand.sim_shift_target(sx - px, sy - py)
                await self._move_above(bean.x_mm + sx, bean.y_mm + sy,
                                       src_z + arm.approach_height_mm)
                await self.hand.pinch_ready()
                predicted = self.hand.predict_contact_close(bean.diameter_mm)
                await self.hand.pre_close(predicted)
            touch = await self.hand.pinch_until_contact(
                prepared=True, predicted_close=predicted)
            if (
                touch.contact("thumb", cfg.hand.touch_contact_threshold)
                and touch.contact("index", cfg.hand.touch_contact_threshold)
            ):
                break
        else:
            # 空振りは豆も道具も無事なので、ホーム退避せずその場で
            # 次の試行に移る (実機での失敗復帰コストを下げる)
            return await self._fail(PickResult.NO_CONTACT, st, home=False)
        if await self.hand.is_crushed():
            return await self._fail(PickResult.CRUSHED, st)
        # 丸い豆が先端から弾ける「跳ね出し」 (ずれ大+力大のとき)
        if self.sim and self.hand.sim_popout_roll():
            return await self._fail(PickResult.DROPPED, st)

        # 保持をその場で確認する
        if not await self.hand.is_holding():
            return await self._fail(PickResult.DROPPED, st)
        # 小さい豆・丸い豆は運搬を穏やかに (加速度cap + 速度を落とす)。
        # 安全モードでは全ての豆を穏やかに運ぶ
        round_bean = bean.roundness > 0.9
        gentle = bean.diameter_mm < 7.0 or round_bean or self.cfg.safe_mode
        if gentle:
            self.hand.accel_cap = 5.0 if round_bean else 6.0
        out = PickState(bean=bean, hand0=st.hand0, arm0=st.arm0, overlap=overlap,
                        cum_sec=0.0, gentle=gentle, round_bean=round_bean,
                        clean_grasp=(i == 0))
        out.cum_sec = self._cum(out)
        self.last_grasp_est_sec = out.cum_sec - self.last_approach_est_sec
        self.last_pick_est_sec = out.cum_sec
        self._cum_at_grasp_end = out.cum_sec
        self._stage = 2
        return out

    # ---------- transport ----------
    async def transport(self, st: PickState) -> PlaceState | PickOutcome:
        cfg, arm = self.cfg, self.cfg.arm
        bean = st.bean
        tgt = arm.target_plate_xyz
        overlap = st.overlap
        # 持ち上げと運搬を1回の斜め移動にする (上昇してから横、をやめる)。
        # リリースは豆がほぼ皿に触れる高さ (+1mm) で「置く」
        self.hand.notify_transport_start()
        release_h = 1
        a_tr0 = getattr(self.arm, "est_time_sec", 0.0)
        tr_speed = cfg.arm.move_speed * ((0.7 if st.round_bean else 0.75) if st.gentle else 1.0)
        # 縁のある皿では、上がって渡ってから下ろす (縁が無ければ何もしない)
        await self._lift_and_cross(tgt[0], tgt[1], speed=tr_speed)
        await self._move_above(
            tgt[0], tgt[1], tgt[2] + release_h,
            speed=tr_speed,
            transit=True)
        # 力調整は運搬と並行して完了する (実機でも制御ループは移動中に回る)
        transport_d = getattr(self.arm, "est_time_sec", 0.0) - a_tr0
        overlap += min(getattr(self.hand, "last_regulate_sec", 0.0), transport_d)
        # 早期リフト: 一発で掴めた場合は、ピンチの最終調整と重ねて
        # 持ち上げを開始できる (かすめ取りの考え方)
        if st.clean_grasp:
            overlap += 0.03
        # 締め直しは「滑った/力が帯域外」のときだけ (毎回やると遅い)。
        # 保持判定より先にやる: ずれた豆は締め直せば戻る
        touch_now = await self.hand.read_touch_latest()
        f_now = (touch_now.normal_force["thumb"] + touch_now.normal_force["index"]) / 2
        lo_b, hi_b = self.hand._force_band()
        # ヒステリシス: センサノイズで帯を僅かに外れた程度では締め直さない
        if self.hand.slip_happened or f_now < lo_b - 20 or f_now > hi_b + 20:
            await self.hand.check_and_regrip()
        out = PlaceState(bean=bean, hand0=st.hand0, arm0=st.arm0, overlap=overlap,
                         cum_sec=0.0, release_h=release_h)
        if not await self.hand.is_holding():
            self._fail_during = "transport"
            return await self._fail(PickResult.DROPPED, out)
        out.cum_sec = self._cum(out)
        self.last_transport_est_sec = out.cum_sec - self._cum_at_grasp_end
        self._cum_at_transport_end = out.cum_sec
        self._stage = 3
        return out

    # ---------- release (先皿ゾーン) ----------
    async def release(self, st: PlaceState) -> PickOutcome:
        bean = st.bean
        await self.hand.release_bean()
        if self.sim and self.hand.sim_bounce_out_roll(st.release_h + bean.diameter_mm / 4):
            self._finish_cycle(st)
            return PickOutcome(PickResult.BOUNCED, bean)
        self._finish_cycle(st)
        return PickOutcome(PickResult.SUCCESS, bean)

    # ---------- 失敗 ----------
    async def _fail(self, result: PickResult, st: _Base,
                    home: bool = True) -> PickOutcome:
        await self.hand.open_hand()
        if home:
            # 皿の中から関節空間で直接ホームへ戻ると縁をかすめうるので、
            # 縁がある場合は先に真上へ抜ける
            cz = self._clear_z()
            cur = getattr(self.arm, "xyz", None)
            if cz is not None and cur is not None and float(cur[2]) < cz:
                await self._move_above(float(cur[0]), float(cur[1]), cz)
            await self.arm.home()
        self._finish_cycle(st)
        self._fail_during = ""
        return PickOutcome(result, st.bean)
