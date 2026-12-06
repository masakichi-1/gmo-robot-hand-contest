"""実機起動の共通処理 (単腕/両腕の main から使う).

実機を動かす前に、足りないキャリブレーションがあれば動かす前に止める。
sim では使わない。
"""
from __future__ import annotations

from config import ContestConfig


def check_real_config(cfg: ContestConfig) -> None:
    """実機で動かしてよい設定か確認する。足りなければ RuntimeError。"""
    missing = []
    if cfg.arm.plate_rim_height_mm is None:
        missing.append("ArmConfig.plate_rim_height_mm (皿の縁の高さ。平皿なら 0 を明示)")
    if missing:
        raise RuntimeError("実機の設定が足りない: " + " / ".join(missing)
                           + "  → docs/calibration-procedure.md を参照")


def measure_plates(cfg: ContestConfig, perception) -> None:
    """皿間距離が本番で変わっても追随できるよう、開始前に皿位置を実測する。

    検出できなければ config の仮置き値で続行する。
    """
    frame = perception.read_fresh()
    plates = perception.detect_plates(frame) if frame is not None else None
    if plates is not None:
        cfg.arm.source_plate_xyz, cfg.arm.target_plate_xyz = plates
        d = abs(plates[1][1] - plates[0][1])
        print(f"皿位置を実測: 皿間 {d:.0f} mm")
    else:
        print("皿位置の実測に失敗。config の仮置き値で続行")


def make_arm(cfg: ContestConfig, side: str):
    """G1DArm を作って接続する。道具先端の床 (皿の z の 3mm 下) も設定する。"""
    from g1d_arm import G1DArm

    arm = G1DArm(side=side, network_interface=cfg.g1d.network_interface,
                 urdf_path=cfg.g1d.urdf_path, wrist_frame=cfg.g1d.wrist_frame,
                 cfg=cfg.g1d)
    arm.auto_z_floor_mm = min(cfg.arm.source_plate_xyz[2], cfg.arm.target_plate_xyz[2]) - 3.0
    arm.connect()
    return arm
