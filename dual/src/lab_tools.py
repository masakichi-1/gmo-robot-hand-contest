"""ラボ用の確認・キャリブレーション道具 (docs/calibration-procedure.md の手順で使う).

サブコマンド (送信の有無に注意。[読むだけ] はロボットを動かさない):
  lowstate       [読むだけ] rt/lowstate の全関節角を表示 (関節インデックスの照合)
  fk             [読むだけ] 今の腕の角度から道具先端 (TCP) の基底座標を表示
  reach-check    [オフライン] 皿の上の格子点すべてに IK が届くか確認
  jog            [アームが動く] 先端を基底座標で少しずつ動かす (対話)
  teach-plates   [アームが動く] jog で先端を皿中心に当てて記録し、皿→基底の変換を保存
  hand-probe     [ハンドが動かない] ハンドに繋いで機種・触覚種別・状態を表示
  tool-baseline  [ハンドが動く] 豆なしで道具を閉じ、バネ反力テーブルを保存
  camera         [読むだけ] 1枚撮って豆/皿を検出し、結果を描いた画像を保存

使い方の例:
  python lab_tools.py lowstate --nic eth0
  python lab_tools.py fk --side right
  python lab_tools.py reach-check --side right
  python lab_tools.py teach-plates --side right
  python lab_tools.py tool-baseline --side right --tool tweezers --mount jig
  python lab_tools.py camera --out ../lab_frame.png --roi 600,330,80,60
"""
from __future__ import annotations

import argparse
import asyncio
import json
import math
import time

from config import DEFAULT, hand_config_for, repo_path

# G1 29DOF の公開レイアウト上の名前 (実機と一致するかを lowstate で確かめる)
G1_29DOF_NAMES = [
    "L_hip_pitch", "L_hip_roll", "L_hip_yaw", "L_knee", "L_ankle_pitch", "L_ankle_roll",
    "R_hip_pitch", "R_hip_roll", "R_hip_yaw", "R_knee", "R_ankle_pitch", "R_ankle_roll",
    "waist_yaw", "waist_roll", "waist_pitch",
    "L_shoulder_pitch", "L_shoulder_roll", "L_shoulder_yaw", "L_elbow",
    "L_wrist_roll", "L_wrist_pitch", "L_wrist_yaw",
    "R_shoulder_pitch", "R_shoulder_roll", "R_shoulder_yaw", "R_elbow",
    "R_wrist_roll", "R_wrist_pitch", "R_wrist_yaw",
    "(not_used/arm_sdk weight)",
]


# ---------- 読むだけ ----------
def _subscribe_lowstate(nic: str, timeout: float = 3.0):
    """rt/lowstate を購読して最新メッセージを返す関数を作る (送信はしない)。"""
    from unitree_sdk2py.core.channel import ChannelFactoryInitialize, ChannelSubscriber
    from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowState_

    box = {}
    ChannelFactoryInitialize(0, nic)
    sub = ChannelSubscriber("rt/lowstate", LowState_)
    sub.Init(lambda m: box.__setitem__("msg", m), 10)
    t_end = time.monotonic() + timeout
    while "msg" not in box and time.monotonic() < t_end:
        time.sleep(0.01)
    if "msg" not in box:
        raise SystemExit("rt/lowstate を受信できない。NIC名・電源・モードを確認")
    return lambda: box["msg"], sub


def cmd_lowstate(args) -> None:
    latest, _sub = _subscribe_lowstate(args.nic)
    msg = latest()
    print(f"mode_machine={msg.mode_machine}  motor_state 数={len(msg.motor_state)}")
    print("腕を1関節ずつ手で (または教示で) 動かし、変わる index が想定と一致するか見る")
    for i, ms in enumerate(msg.motor_state):
        name = G1_29DOF_NAMES[i] if i < len(G1_29DOF_NAMES) else "?"
        print(f"  [{i:2d}] {name:<26} q={ms.q:+.4f}")


def _arm(side: str, assume_base: bool = False):
    from g1d_arm import G1DArm

    g = DEFAULT.g1d
    if assume_base:
        g.plate_frame_is_base = True
    arm = G1DArm(side=side, network_interface=g.network_interface,
                 urdf_path=g.urdf_path, wrist_frame=g.wrist_frame, cfg=g)
    return arm


def cmd_fk(args) -> None:
    from g1d_arm import LEFT_ARM_JOINTS, RIGHT_ARM_JOINTS

    if DEFAULT.g1d.tcp_offset_mm is None:
        print("注意: tcp_offset_mm 未設定 → 手首ジョイント原点の位置を表示する")
    latest, _sub = _subscribe_lowstate(args.nic)
    arm = _arm(args.side)
    joints = RIGHT_ARM_JOINTS if args.side == "right" else LEFT_ARM_JOINTS
    for _ in range(args.repeat):
        q = [latest().motor_state[j].q for j in joints]
        p, R = arm.forward_kinematics(q)
        tool_axis = [R[0][0], R[1][0], R[2][0]]
        print(f"q={[round(v, 3) for v in q]}")
        print(f"  TCP 基底座標 [mm] = ({p[0]:.1f}, {p[1]:.1f}, {p[2]:.1f})  "
              f"手首x軸の向き = ({tool_axis[0]:+.2f}, {tool_axis[1]:+.2f}, {tool_axis[2]:+.2f})")
        time.sleep(0.5)


def cmd_reach_check(args) -> None:
    """皿2枚の上の格子点 (半径 r の円内、複数の高さ) に IK が届くか、オフラインで調べる。"""
    from g1d_arm import IKError

    arm = _arm(args.side, assume_base=args.assume_base)
    path = repo_path(DEFAULT.g1d.plate_calibration_path)
    import os

    if not args.assume_base:
        if not (path and os.path.isfile(path)):
            raise SystemExit(f"{path} が無い。teach-plates を先に (または --assume-base)")
        arm.load_plate_calibration(path)
    if DEFAULT.g1d.tcp_offset_mm is None:
        raise SystemExit("tcp_offset_mm 未設定")
    a = DEFAULT.arm
    rim = a.plate_rim_height_mm or 0.0
    seed = list(DEFAULT.g1d.home_q_right if args.side == "right" else DEFAULT.g1d.home_q_left)
    heights = [1.0, a.approach_height_mm, a.hover_height_mm, rim + a.rim_clearance_margin_mm]
    # 先端姿勢は「皿中心の真上」で解いた姿勢に固定する (本番と同じ考え方)
    center = a.source_plate_xyz
    seed = arm._solve_ik(arm.to_base((center[0], center[1], center[2] + a.hover_height_mm)), seed)
    fails = total = 0
    for plate in (a.source_plate_xyz, a.target_plate_xyz):
        for dx in range(-args.radius, args.radius + 1, args.step):
            for dy in range(-args.radius, args.radius + 1, args.step):
                if math.hypot(dx, dy) > args.radius:
                    continue
                for h in heights:
                    pt = (plate[0] + dx, plate[1] + dy, plate[2] + h)
                    total += 1
                    try:
                        arm._solve_ik(arm.to_base(pt), seed)
                    except IKError as e:
                        fails += 1
                        if fails <= 20:
                            print(f"  届かない: 皿座標 {pt} … {e}")
    print(f"格子点 {total} 点中 届かない {fails} 点"
          + ("  → 全点OK" if fails == 0 else "  → 皿の位置/ロボットの位置/姿勢を見直す"))


# ---------- アームが動く ----------
HELP_JOG = ("コマンド: x+ x- y+ y- z+ z- (基底座標で step mm 動かす) / s <mm> (刻み変更) / "
            "p (現在位置) / q (終了)")


async def _jog_loop(arm, step: float, on_cmd=None) -> None:
    """先端を基底座標で少しずつ動かす対話ループ。on_cmd は追加コマンドの処理。"""
    q = arm.current_joint_positions()
    pos, R = arm.forward_kinematics(q)
    arm.lock_orientation(R)   # 今の道具の向きを保つ
    start = list(pos)
    print(HELP_JOG)
    while True:
        line = (await asyncio.to_thread(input, "jog> ")).strip()
        if not line:
            continue
        if line == "q":
            return
        if line == "p":
            print(f"  TCP 基底座標 = ({pos[0]:.1f}, {pos[1]:.1f}, {pos[2]:.1f})")
            continue
        if line.startswith("s "):
            step = float(line.split()[1])
            print(f"  刻み = {step} mm")
            continue
        if on_cmd is not None and await on_cmd(line, list(pos)):
            continue
        if len(line) == 2 and line[0] in "xyz" and line[1] in "+-":
            k = "xyz".index(line[0])
            new = list(pos)
            new[k] += step if line[1] == "+" else -step
            if math.dist(new, start) > 300:
                print("  開始点から 300mm を超える移動は拒否 (jog の安全範囲)")
                continue
            await arm.move_to(new, speed=0.5)   # plate_frame_is_base なので基底座標
            pos = new
            continue
        print("  不明なコマンド。" + HELP_JOG)


def _connect_jog_arm(side: str):
    DEFAULT.g1d.plate_calibration_path = None   # jog は基底座標で動かす (変換を読まない)
    arm = _arm(side, assume_base=True)
    if DEFAULT.g1d.tcp_offset_mm is None:
        raise SystemExit("tcp_offset_mm 未設定 (手首→道具先端を実測して config に入れる)")
    arm.connect()
    return arm


def cmd_jog(args) -> None:
    arm = _connect_jog_arm(args.side)
    try:
        asyncio.run(_jog_loop(arm, args.step))
    finally:
        arm.close()


def cmd_teach_plates(args) -> None:
    """jog で先端を元皿・先皿の中心 (皿の底面に触れる高さ) に当てて記録する。"""
    rec: dict[str, list] = {}

    async def on_cmd(line: str, pos: list) -> bool:
        if line in ("src", "tgt"):
            rec[line] = pos
            print(f"  {line} を記録: {[round(v, 1) for v in pos]}")
            return True
        if line == "w":
            if "src" not in rec or "tgt" not in rec:
                print("  src と tgt の両方を記録してから w")
                return True
            save_plate_calibration(rec["src"], rec["tgt"])
            return True
        return False

    print("先端を元皿の中心の底面に当てて `src`、先皿で `tgt`、最後に `w` で保存")
    arm = _connect_jog_arm(args.side)
    try:
        asyncio.run(_jog_loop(arm, args.step, on_cmd))
    finally:
        arm.close()


def save_plate_calibration(src_base: list, tgt_base: list, path: str | None = None) -> dict:
    """基底座標で測った皿中心2点と config の皿座標から、皿→基底の変換を保存する。"""
    from g1d_arm import G1DArm

    a = DEFAULT.arm
    tmp = G1DArm.__new__(G1DArm)   # 変換計算だけ使う (接続しない)
    G1DArm.calibrate_from_plates(tmp, src_base, tgt_base,
                                 a.source_plate_xyz, a.target_plate_xyz)
    d_base = math.dist(src_base[:2], tgt_base[:2])
    d_plate = math.dist(a.source_plate_xyz[:2], a.target_plate_xyz[:2])
    data = {
        "R": tmp._plate_R, "t_mm": tmp._plate_t,
        "source_base_mm": src_base, "target_base_mm": tgt_base,
        "source_plate_mm": list(a.source_plate_xyz),
        "target_plate_mm": list(a.target_plate_xyz),
        "plate_distance_base_mm": d_base, "plate_distance_config_mm": d_plate,
    }
    path = path or repo_path(DEFAULT.g1d.plate_calibration_path)
    import os

    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=1)
    print(f"保存: {path}")
    print(f"  皿間距離 実測 {d_base:.1f} mm / config {d_plate:.1f} mm"
          + ("" if abs(d_base - d_plate) < 10 else
             "  ← 10mm 以上違う。config の皿座標かカメラの変換を見直す"))
    return data


# ---------- ハンド ----------
def cmd_hand_probe(args) -> None:
    from hand_controller import Revo2Hand

    async def run():
        hand = Revo2Hand(hand_config_for(args.side, DEFAULT.hand), sim=False)
        await hand.connect()
        try:
            print(f"slave_id=0x{hand.cfg.slave_id:02X}  touch_variant={hand.touch_variant}")
            for w in getattr(hand, "init_warnings", []):
                print(f"  警告: {w}")
            info = await hand._call(hand._ctx, "get_device_info", hand.cfg.slave_id)
            print(f"device_info: {info}")
            print(f"motor_status: {await hand.read_motor_status()}")
            print("触覚 (2秒、指で各指先を順に押して並びを確認):")
            for _ in range(10):
                t = await hand.read_touch()
                print(f"  force={t.normal_force}  prox={t.proximity}")
                await asyncio.sleep(0.2)
        finally:
            await hand.close()

    asyncio.run(run())


def cmd_tool_baseline(args) -> None:
    from tool_controller import ToolHand

    async def run():
        cfg = hand_config_for(args.side, DEFAULT.hand)
        cfg.tool_baseline_path = None   # 測る前に古いテーブルを読まない
        hand = ToolHand(cfg, tool=args.tool, mount=args.mount, sim=False)
        await hand.connect()
        try:
            input("道具に豆を挟んでいないことを確認して Enter > ")
            table = await hand.calibrate_baseline(step=args.step)
            for c, th, ix in table:
                print(f"  閉じ {c:4d}: 親指 {th:7.1f}  人差し指 {ix:7.1f}")
            path = repo_path(DEFAULT.hand.tool_baseline_path)
            hand.save_baseline(path)
            print(f"保存: {path}")
            peak = max(max(th, ix) for _, th, ix in table)
            if peak >= DEFAULT.hand.touch_contact_threshold:
                print(f"  バネ反力の最大 {peak:.0f} は接触閾値 "
                      f"{DEFAULT.hand.touch_contact_threshold} 以上 → 差し引きが必須 (保存済み)")
        finally:
            await hand.close()

    asyncio.run(run())


# ---------- カメラ ----------
def cmd_camera(args) -> None:
    import cv2
    import numpy as np

    from perception import CameraPerception

    det = CameraPerception(DEFAULT.camera, DEFAULT.arm, open_camera=args.image is None)
    try:
        frame = det.read_fresh() if args.image is None else cv2.imread(args.image)
    finally:
        det.close()
    if frame is None:
        raise SystemExit("フレームを取れない (カメラ index / 接続を確認)")
    beans = det.detect_from_frame(frame)
    plates = det.detect_plates(frame)
    vis = frame.copy()
    for b in beans:
        if b.u_px is not None:
            r = int(b.diameter_mm / 2 / DEFAULT.camera.mm_per_pixel)
            cv2.circle(vis, (int(b.u_px), int(b.v_px)), r, (0, 255, 0), 2)
    print(f"豆 {len(beans)} 粒を検出")
    for b in beans[:10]:
        print(f"  ({b.x_mm:.1f}, {b.y_mm:.1f}) mm  径 {b.diameter_mm:.1f}  "
              f"孤立 {b.isolation_mm:.1f}  丸さ {b.roundness:.2f}")
    print(f"皿: {plates}")
    if args.roi:
        x, y, w, h = (int(v) for v in args.roi.split(","))
        hsv = cv2.cvtColor(frame[y:y + h, x:x + w], cv2.COLOR_BGR2HSV).reshape(-1, 3)
        lo, med, hi = (np.percentile(hsv, p, axis=0).astype(int) for p in (2, 50, 98))
        print(f"ROI の HSV  2%={tuple(lo)}  中央={tuple(med)}  98%={tuple(hi)}"
              "  → bean_hsv_low/high の目安 (豆だけを囲んで測る)")
        cv2.rectangle(vis, (x, y), (x + w, y + h), (255, 0, 0), 2)
    cv2.imwrite(args.out, vis)
    print(f"保存: {args.out}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    nic = DEFAULT.g1d.network_interface

    p = sub.add_parser("lowstate")
    p.add_argument("--nic", default=nic)
    p.set_defaults(fn=cmd_lowstate)

    p = sub.add_parser("fk")
    p.add_argument("--nic", default=nic)
    p.add_argument("--side", choices=["right", "left"], default=DEFAULT.g1d.side)
    p.add_argument("--repeat", type=int, default=1)
    p.set_defaults(fn=cmd_fk)

    p = sub.add_parser("reach-check")
    p.add_argument("--side", choices=["right", "left"], default=DEFAULT.g1d.side)
    p.add_argument("--radius", type=int, default=55)
    p.add_argument("--step", type=int, default=15)
    p.add_argument("--assume-base", action="store_true",
                   help="皿座標=基底座標とみなす (変換が無い段階の当たり付け用)")
    p.set_defaults(fn=cmd_reach_check)

    for name, fn in (("jog", cmd_jog), ("teach-plates", cmd_teach_plates)):
        p = sub.add_parser(name)
        p.add_argument("--side", choices=["right", "left"], default=DEFAULT.g1d.side)
        p.add_argument("--step", type=float, default=5.0)
        p.set_defaults(fn=fn)

    p = sub.add_parser("hand-probe")
    p.add_argument("--side", choices=["right", "left"], default="right")
    p.set_defaults(fn=cmd_hand_probe)

    p = sub.add_parser("tool-baseline")
    p.add_argument("--side", choices=["right", "left"], default="right")
    p.add_argument("--tool", choices=["tweezers", "chopsticks"], default="tweezers")
    p.add_argument("--mount", choices=["hand", "jig"], default="jig")
    p.add_argument("--step", type=int, default=20)
    p.set_defaults(fn=cmd_tool_baseline)

    p = sub.add_parser("camera")
    p.add_argument("--out", default="lab_frame.png")
    p.add_argument("--image", default=None, help="カメラの代わりに画像ファイルを使う")
    p.add_argument("--roi", default=None, help="HSV を測る矩形 x,y,w,h (px)")
    p.set_defaults(fn=cmd_camera)

    args = ap.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
