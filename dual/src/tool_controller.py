"""道具 (ピンセット/箸) 経由の把持.

ルール上、豆は道具でつまむ必要がある。ハンドは道具を保持し、
指の閉じ動作で道具の先端を開閉する想定。

道具ごとの違い (simモデル):
- ピンセット: 指で腕を押すと先端が閉じる。力伝達率 0.6 (てこ損失)。
  先端が細い分、指パッド直接より接触は早い (接触閉じ量 -100)。
- 箸: 1本固定+1本駆動。力伝達率 0.45、先端の平行ずれで接触位置が
  ±30 ぶれる、保持に必要な先端力が高め、途中で持ち直し調整 (+0.3秒) が要る。

先端力は指側の触覚から換算する前提で、制御 (2段閉じ/力調整/滑り監視) は
Revo2Hand のものをそのまま使う。is_holding は先端力ベースで判定する。
"""
from __future__ import annotations

from bean_physics import CLOSE_UNITS_PER_MM, CONTACT_BASE_UNITS
from hand_controller import Revo2Hand, TouchReading

TOOL_PARAMS = {
    "tweezers": dict(
        transmission=0.6,      # 指の力 -> 先端力 の伝達率
        contact_offset=-100,   # 先端が細い分だけ接触が早い
        jitter=0,              # 接触位置のぶれ (道具由来)
        drop_prob=0.0005,      # 1試行あたりの道具落下確率 (手持ち)
        shift_prob=0.005,      # 重力で道具が手の中でずれる確率 (手持ち)
        hold_force_min=220,    # 保持に必要な先端力
        # 道具モードの潰し閾値はこちらが正 (config の同名値は指モード用)
        crush_threshold=450,
        adjust_sec=0.0,        # 持ち直し調整の追加時間
        mu_tip=0.35,           # 金属先端 vs 豆 の摩擦係数
        mass_g=15.0,           # 道具自体の質量 (重力トルクの源)
    ),
    "chopsticks": dict(
        transmission=0.45,
        contact_offset=-160,   # 先端寄りを持たないと閉じ量が足りない (simで判明)
        jitter=30,             # 先端の平行ずれ
        drop_prob=0.002,
        shift_prob=0.01,
        hold_force_min=260,    # 丸くて滑る分、強めに持つ必要がある
        crush_threshold=380,   # 先端に力が集中する分、潰し上限は低め
        adjust_sec=0.3,
        mu_tip=0.4,            # 竹/木 vs 豆
        mass_g=8.0,
    ),
    "spring_tweezers": dict(
        # バネ式ピンセット (常閉): 指は開く方向だけを担い、閉じはバネ。
        # ピンチ+力調整のモータ工程が消える代わりに、力はバネの
        # たわみで決まり豆ごとに調整できない
        transmission=0.6,
        contact_offset=-100,
        jitter=0,
        drop_prob=0.0005,
        shift_prob=0.005,
        hold_force_min=220,
        crush_threshold=450,
        adjust_sec=0.0,
        mu_tip=0.35,
        mass_g=18.0,
        spring=True,
        spring_close_sec=0.03,   # バネで閉じ切るまでの時間
    ),
}

# 治具でハンドに固定した場合: 落下/ずれは桁違いに減る (重力トルクを治具が受ける)。
# ボルト+抜け止めクリップの二重保持を仕様として、落下はさらに1桁下げる
JIG_DROP_PROB = 0.00001
JIG_SHIFT_PROB = 0.0002


class ToolHand(Revo2Hand):
    """道具を持った Revo2Hand。PickAndPlace からは通常のハンドと同じに見える。"""

    def __init__(self, cfg, tool: str = "tweezers", mount: str = "hand",
                 mu_override: float | None = None, **kwargs):
        super().__init__(cfg, **kwargs)
        assert tool in TOOL_PARAMS, tool
        assert mount in ("hand", "jig"), mount
        self.tool = tool
        self.mount = mount
        self.p = dict(TOOL_PARAMS[tool])
        if mu_override is not None:
            self.p["mu_tip"] = mu_override
        if mount == "jig":
            self.p["drop_prob"] = JIG_DROP_PROB
            self.p["shift_prob"] = JIG_SHIFT_PROB
        self.tool_dropped = False
        self.tool_shifted = False

    def friction_mu(self) -> float:
        return self.p["mu_tip"]

    # ---------- 実機: 道具のバネ反力 (ベースライン) の差し引き ----------
    # 指は道具の腕を常に押しているので、触覚は豆に触れる前からバネ反力を
    # 拾う。そのままでは「接触」閾値 (30) が空振りでも立ち、力制御の目標帯も
    # バネ反力だけで満たされうる。豆なしで閉じ量ごとの反力を測っておき
    # (calibrate_baseline / lab_tools.py tool-baseline)、実機の読みから引く。
    _baseline: list | None = None   # [(閉じ量, 親指の力, 人差し指の力), ...]

    async def connect(self) -> None:
        await super().connect()
        from config import repo_path

        path = repo_path(getattr(self.cfg, "tool_baseline_path", None))
        if not self.sim and path:
            import os

            if os.path.isfile(path):
                self.load_baseline(path)
            else:
                print(f"[ToolHand] ベースライン {path} が無い。lab_tools.py tool-baseline で作ること")

    async def calibrate_baseline(self, step: int = 20, samples: int = 5) -> list:
        """豆を挟まずに道具を閉じていき、閉じ量ごとの反力を記録する (実機専用)。"""
        from hand_controller import INDEX, THUMB

        await self.pinch_ready()
        pose = list(await self.get_positions())
        start = max(pose[THUMB], pose[INDEX])
        table = []
        self._baseline = None   # 生の値を読む
        for close in range(start, self.cfg.pinch_close_max + 1, step):
            pose[THUMB] = pose[INDEX] = close
            await self.set_pose(pose, duration_ms=80)
            th = ix = 0.0
            for _ in range(samples):
                t = await Revo2Hand.read_touch(self)
                th += t.normal_force["thumb"]
                ix += t.normal_force["index"]
            table.append((close, th / samples, ix / samples))
        await self.pinch_ready()
        self._baseline = table
        return table

    def save_baseline(self, path: str) -> None:
        import json
        import os

        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump({"tool": self.tool, "mount": self.mount, "table": self._baseline},
                      f, ensure_ascii=False, indent=1)

    def load_baseline(self, path: str) -> None:
        import json

        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        if data.get("tool") != self.tool:
            raise RuntimeError(f"ベースラインは {data.get('tool')} 用。今の道具は {self.tool}")
        self._baseline = [tuple(r) for r in data["table"]]

    def baseline_at(self, close: float) -> tuple[float, float]:
        """閉じ量 close での (親指, 人差し指) のバネ反力 (線形補間、範囲外は端の値)。"""
        tb = self._baseline
        if not tb:
            return 0.0, 0.0
        if close <= tb[0][0]:
            return tb[0][1], tb[0][2]
        for (c0, a0, b0), (c1, a1, b1) in zip(tb, tb[1:]):
            if close <= c1:
                k = (close - c0) / max(c1 - c0, 1e-9)
                return a0 + (a1 - a0) * k, b0 + (b1 - b0) * k
        return tb[-1][1], tb[-1][2]

    async def read_touch(self) -> TouchReading:
        t = await super().read_touch()
        if self.sim or not self._baseline:
            return t
        from hand_controller import INDEX, THUMB

        # 豆に当たると指は指令位置まで閉じ切らないので、実位置で引く
        status = await self.read_motor_status()
        pos = status["positions"] if status and status["positions"] else self._positions
        bt, bi = self.baseline_at(pos[THUMB]), self.baseline_at(pos[INDEX])
        force = dict(t.normal_force)
        force["thumb"] = int(max(0, force["thumb"] - bt[0]))
        force["index"] = int(max(0, force["index"] - bi[1]))
        return TouchReading(force, t.proximity)

    def tip_force_n(self) -> float:
        return super().tip_force_n() * self.p["transmission"]

    def _sim_touch(self) -> TouchReading:
        # ピンセットのばね: 開くときはヒステリシスで力が小さく出る +
        # 先端のたわみで実効伝達率が少し落ちる
        t = super()._sim_touch()
        over = max(0, self.sim_over_close)
        flex = 1 - over * 0.0004
        tr = self.p["transmission"] * flex
        force = {k: int(v * tr) for k, v in t.normal_force.items()}
        return TouchReading(force, t.proximity)

    def apply_uq(self) -> None:
        super().apply_uq()
        # 先端摩擦も仮定値なので範囲で振る
        lo, hi = getattr(self, "mu_uq_range", (0.25, 0.45))
        self.p["mu_tip"] = self._rng.uniform(lo, hi)

    # ---------- sim の物理を道具経由に差し替え ----------
    def sim_set_bean(self, diameter_mm: float, error_mm: float = 0.0,
                     isolation_mm: float = 999.0) -> None:
        # 接触位置のオフセットは「見かけの豆径を変える」ことで基礎式に流す
        eff_diameter = diameter_mm - self.p["contact_offset"] / CLOSE_UNITS_PER_MM
        super().sim_set_bean(eff_diameter, error_mm=error_mm, isolation_mm=isolation_mm)
        # 質量とオフセットは本当の豆径・同じヨー・同じ実効誤差 (たわみ込み)
        # で作り直す。以前は別ヨー・たわみ抜きで再抽選していて不整合だった。
        # 接触幾何 (grasp_width) は見かけ径側が正なので保持する
        from bean_physics import BeanBody

        yaw = self.bean_body.yaw_deg
        grasp_w = self.bean_body.grasp_width_mm
        self.bean_body = BeanBody.sample(
            diameter_mm, self._last_eff_error_mm, self._rng,
            k_scale=self._uq.get("k", 1.0), mass_scale=self._uq.get("mass", 1.0),
            shape=getattr(self, "bean_shape", None), yaw_deg=yaw,
        )
        self.bean_body.grasp_width_mm = grasp_w
        self.bean_mass_g = self.bean_body.mass_g
        if self.p["jitter"]:
            self.sim_contact_close += int(self._rng.uniform(-self.p["jitter"], self.p["jitter"]))
            self._sim_contact_base = self.sim_contact_close - int(error_mm * 3)
        drop_p = self.p["drop_prob"] * self._uq.get("drop", 1.0)
        if self.mount == "jig":
            drop_p *= 0.3  # 落下防止テザー併用: 落ちても保持し直せる前提
        self.tool_dropped = self._rng.random() < drop_p
        if self.tool_dropped:
            self.sim_contact_close = None  # 道具がないので何も触れない
            return
        # 道具自体の重さ: 手持ちだと重力トルクで道具がずれることがある
        self.tool_shifted = self._rng.random() < self.p["shift_prob"]
        if self.tool_shifted and self.sim_contact_close is not None:
            self.sim_contact_close += 15

    def _hold_force_min(self) -> float:
        """保持に必要な先端力。物理的には豆の重さに比例する
        (摩擦で支えるべき荷重が質量で決まる) ので、基準質量0.25gで
        スケールする。小豆 (~0.1g) に大豆用の固定値を課すと、
        十分掴めていても「保持不足」判定になっていた。"""
        base = self.p["hold_force_min"]
        if self.bean_body is not None:
            factor = max(0.35, min(1.0, self.bean_body.mass_g / 0.25))
            return base * factor
        return base

    async def is_holding(self) -> bool:
        if not self.sim:
            return await super().is_holding()
        if self.tool_dropped or not self.sim_holding:
            return False
        tip_raw = self.tip_force_n() / self.FORCE_UNIT_N
        if tip_raw < self._hold_force_min():
            return self._rng.random() > 0.5
        return True

    async def is_crushed(self, touch_threshold: int | None = None) -> bool:
        if not self.sim:
            # 実機でも道具の潰し閾値を使う (以前は config の指用の値だった)
            return await super().is_crushed(
                self.p["crush_threshold"] if touch_threshold is None else touch_threshold)
        touch = await self.read_touch()
        return any(v >= self.p["crush_threshold"] for v in touch.normal_force.values())

    def predict_contact_close(self, diameter_mm: float) -> int:
        # 道具の分だけ接触が早い (contact_offset を反映)
        return int(CONTACT_BASE_UNITS - diameter_mm * CLOSE_UNITS_PER_MM) + self.p["contact_offset"]

    def _transmission(self) -> float:
        return self.p["transmission"]

    def set_force_target_for_bean(self, diameter_mm: float) -> None:
        super().set_force_target_for_bean(diameter_mm)
        if self.tool == "chopsticks":
            # 先端に力が集中する分、目標自体を低めに置く (潰し上限 380 対策)
            self._force_target = max(275, min(300, self._force_target or 290))

    async def pinch_until_contact(self, prepared: bool = False,
                                  predicted_close: int | None = None) -> TouchReading:
        if self.p.get("spring"):
            return await self._spring_pinch(predicted_close)
        if self.p["adjust_sec"]:
            # 箸の持ち直し調整 (先端の平行を出すための小さい動かし直し)
            pose = list(await self.get_positions())
            await self.set_pose(pose, duration_ms=int(self.p["adjust_sec"] * 1000))
        return await super().pinch_until_contact(
            prepared=prepared, predicted_close=predicted_close)

    async def _spring_pinch(self, predicted_close: int | None) -> TouchReading:
        """バネ式ピンセットの閉じ: 指が力を抜くとバネで先端が閉じる。

        モータの刻み閉じ+力調整ループは存在しない (30msで閉じ切る)。
        力はバネのたわみで決まる: 大きい豆ほど先端が開いた位置で
        止まる=バネが効いて力は大きい、という実物の特性を入れる。
        力の調整はできないので、締め直し (check_and_regrip) も無効。
        """
        from hand_controller import INDEX, THUMB

        self._predicted_close = predicted_close
        await self.read_touch()   # sim の接触位置を初期化してから判定する
        pose = list(await self.get_positions())
        if self.sim and self.sim_contact_close is not None:
            d = self._bean_diameter_mm or 8.5
            over = int(130 + (8.5 - d) * 13)   # バネたわみ相当の締め量
            close = self.sim_contact_close + over
            pose[THUMB] = pose[INDEX] = close
            await self.set_pose(pose, duration_ms=int(self.p["spring_close_sec"] * 1000))
            self.sim_over_close = over
        else:
            await self.set_pose(pose, duration_ms=int(self.p["spring_close_sec"] * 1000))
        return await self.read_touch()

    async def check_and_regrip(self) -> TouchReading:
        if self.p.get("spring"):
            # バネ式は力を調整できない (締め直しは存在しない)
            return await self.read_touch()
        return await super().check_and_regrip()
