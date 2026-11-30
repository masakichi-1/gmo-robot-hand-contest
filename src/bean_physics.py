"""豆の物理モデル (実物寄り).

炒り大豆を3軸楕円体として扱う。寸法は実測レンジ (長径7〜11mm、
幅は長径の0.76〜0.88倍、厚みは幅の0.72〜0.88倍)、密度は乾燥大豆の
約1.15g/cm3 (充填率0.9)。皿の上では長軸を水平にして寝ており、
ヨー角はランダム。つまむ方向に対しての有効幅が接触位置を決める。

接触力学:
- 先端力は押し込み量の 1.25 乗 (ヘルツ接触っぽい非線形)
- 跳ね出し: つまみ位置が長軸方向にずれると、曲面が力を軸方向に
  逃がす (スイカの種効果)。ずれ比と力から確率を出す
- 転がり抜け: 把持線から重心が横にずれると重力トルクで回ろうとする
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass

DENSITY_G_CM3 = 1.15  # 暫定値。実豆の実測で置き換える予定 (質量はここで決まる)
FILL_FACTOR = 0.9
FORCE_K = 1.86  # N / mm^1.25
FORCE_EXPONENT = 1.25
# 跳ね出し判定の正規化に使う基準力: 押し込み1.6mm時の力
REFERENCE_FORCE_N = FORCE_K * 1.6 ** FORCE_EXPONENT
# 指ポジション単位 <-> 豆サイズの換算 (接触予測の線形モデル)
CLOSE_UNITS_PER_MM = 52.5
CONTACT_BASE_UNITS = 1025


@dataclass
class BeanBody:
    length_mm: float
    width_mm: float
    thickness_mm: float
    mass_g: float
    yaw_deg: float          # 長軸の向き (皿の平面内)
    grasp_width_mm: float   # つまみ方向に見た有効幅
    offset_along_mm: float  # つまみ点の長軸方向ずれ (アプローチ誤差の射影)
    offset_side_mm: float   # つまみ点の横ずれ
    k_scale: float = 1.0    # 硬さの個体差 (UQ用)

    @classmethod
    def sample(cls, diameter_mm: float, error_mm: float, rng: random.Random,
               k_scale: float = 1.0, mass_scale: float = 1.0,
               shape: dict | None = None, yaw_deg: float | None = None) -> "BeanBody":
        # shape: 豆の種類ごとの形 {l: 長径係数, w: 幅/長径, t: 厚み/幅}
        sh = shape or {}
        L = diameter_mm * rng.uniform(*sh.get("l", (1.0, 1.15)))
        W = L * rng.uniform(*sh.get("w", (0.76, 0.88)))
        T = W * rng.uniform(*sh.get("t", (0.72, 0.88)))
        yaw = rng.uniform(0, 180) if yaw_deg is None else yaw_deg
        th = math.radians(yaw)
        # 楕円体のつまみ方向 (y) への半幅
        half_y = math.sqrt(((L / 2) * math.sin(th)) ** 2 + ((W / 2) * math.cos(th)) ** 2)
        grasp_width = 2 * half_y
        vol_cm3 = (4 / 3) * math.pi * (L / 2) * (W / 2) * (T / 2) / 1000.0
        mass = DENSITY_G_CM3 * FILL_FACTOR * vol_cm3 * mass_scale
        # アプローチ誤差を豆の軸方向/横方向に射影
        err_ang = rng.uniform(0, 2 * math.pi)
        ex, ey = error_mm * math.cos(err_ang), error_mm * math.sin(err_ang)
        along = ex * math.cos(th) + ey * math.sin(th)
        side = -ex * math.sin(th) + ey * math.cos(th)
        return cls(L, W, T, mass, yaw, grasp_width, along, side, k_scale)

    def normal_force_n(self, penetration_mm: float) -> float:
        """押し込み量 -> 先端1点あたりの法線力 N (非線形)。"""
        if penetration_mm <= 0:
            return 0.0
        return FORCE_K * self.k_scale * penetration_mm ** FORCE_EXPONENT

    def popout_probability(self, force_n: float, mu: float = 0.35) -> float:
        """跳ね出し確率: 長軸ずれが大きく力が強いほど弾ける。

        摩擦が小さいほど、曲面が力を逃がすのに必要なずれは小さくなる
        (摩擦円錐が狭くなるため)。μ で閾値をスケールする。
        """
        ratio = abs(self.offset_along_mm) / (self.length_mm / 2)
        score = ratio * (force_n / REFERENCE_FORCE_N) * (0.35 / max(mu, 0.05))
        if score > 0.75:
            return 0.6
        if score > 0.55:
            return 0.25
        if score > 0.4:
            return 0.08
        return 0.0

    def roll_probability(self, force_n: float, mu: float) -> float:
        """運搬中の転がり抜け確率: 重心の横ずれによるトルク vs 摩擦トルク。"""
        # トルク比 = (m*g*offset) / (mu*F*接触半径)。接触半径は厚みの半分程度
        torque = (self.mass_g / 1000.0) * 9.81 * abs(self.offset_side_mm) / 1000.0
        capacity = mu * force_n * (self.thickness_mm / 2) / 1000.0
        if capacity <= 0:
            return 0.5
        ratio = torque / capacity
        if ratio > 0.8:
            return 0.4
        if ratio > 0.5:
            return 0.12
        return 0.01
