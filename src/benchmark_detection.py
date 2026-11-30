"""豆検出ベンチマーク: 合成画像で検出漏れ/誤検出/位置誤差を測る.

皿 (白) の上に炒り豆 (茶の楕円) を描いた画像を大量生成し、
CameraPerception.detect_from_frame の出力を正解と比較する。
使い方: python benchmark_detection.py --images 200 --beans 20
判定基準 (固定): 漏れ<=0.5%, 誤検出<=0.5%, 位置誤差(平均)<=0.5mm
"""
from __future__ import annotations

import argparse
import math
import random

import cv2
import numpy as np

from config import ContestConfig
from perception import CameraPerception


def make_image(rng: random.Random, cam, n_beans: int, min_gap_px: float = 46,
               color=((8, 22), (100, 210), (60, 150))):
    """color: 豆の色 (H, S, V) の範囲。豆の種類を変えるテスト用。"""
    """1枚生成して (画像, 正解中心リスト[mm]) を返す。実写寄りの描画:

    皿の照明グラデーション、豆ごとの色ばらつき、柔らかい影、
    油分のスペキュラ反射、輪郭の縁取り、センサノイズ+軽いボケ。
    """
    W, H = cam.width, cam.height
    ox, oy = cam.origin_px
    # 背景 + 照明ムラのある皿 (中心が明るく周辺が落ちる)
    yy, xx = np.mgrid[0:H, 0:W]
    dist_c = np.hypot(xx - ox, yy - oy)
    plate = np.clip(245 - dist_c * 0.06, 205, 245)
    img = np.full((H, W, 3), (40, 40, 40), np.uint8)
    inside = dist_c <= 400
    img[inside] = np.stack([plate[inside]] * 3, axis=1).astype(np.uint8)
    gt_px = []
    tries = 0
    while len(gt_px) < n_beans and tries < 500:
        tries += 1
        r = rng.uniform(0, 340)
        th = rng.uniform(0, 2 * math.pi)
        cx, cy = ox + r * math.cos(th), oy + r * math.sin(th)
        if any(math.hypot(cx - x, cy - y) < min_gap_px for x, y in gt_px):
            continue  # min_gap_px を小さくすると豆同士が重なる条件になる
        gt_px.append((cx, cy))
        d_mm = rng.uniform(6.0, 10.0)
        rad = d_mm / 2 / cam.mm_per_pixel
        ang = rng.uniform(0, 180)
        # 影 (光源方向にずらした柔らかい暗楕円)
        shadow = np.zeros((H, W), np.uint8)
        cv2.ellipse(shadow, (int(cx + 5), int(cy + 7)), (int(rad), int(rad * 0.68)),
                    ang, 0, 360, 60, -1)
        shadow = cv2.GaussianBlur(shadow, (9, 9), 0)
        img = np.clip(img.astype(np.int16) - shadow[..., None], 0, 255).astype(np.uint8)
        # 豆本体: 色は粒ごとにばらつく
        hsv = np.uint8([[[rng.randint(*color[0]), rng.randint(*color[1]),
                          rng.randint(*color[2])]]])
        bgr = tuple(int(v) for v in cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)[0, 0])
        cv2.ellipse(
            img, (int(cx), int(cy)), (int(rad), int(rad * 0.68)),
            ang, 0, 360, bgr, -1,
        )
        # 縁取り (隣の豆との境界を暗く) と中心の溝っぽい暗線
        darker = tuple(int(v * 0.72) for v in bgr)
        cv2.ellipse(
            img, (int(cx), int(cy)), (int(rad), int(rad * 0.68)),
            ang, 0, 360, darker, 2,
        )
        # 油分のスペキュラ反射 (小さい明るい楕円)
        hx, hy = int(cx - rad * 0.3), int(cy - rad * 0.25)
        cv2.ellipse(
            img, (hx, hy), (max(2, int(rad * 0.28)), max(1, int(rad * 0.14))),
            ang, 0, 360, (235, 240, 245), -1,
        )
    # センサノイズ + 軽いボケ
    noise = np.random.default_rng(rng.randint(0, 1 << 30)).normal(0, 5, img.shape)
    img = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    img = cv2.GaussianBlur(img, (3, 3), 0)
    gt_mm = [
        (cam_mm_x, cam_mm_y)
        for (cam_mm_x, cam_mm_y) in (
            (
                250.0 + (x - ox) * cam.mm_per_pixel,
                -120.0 + (y - oy) * cam.mm_per_pixel,
            )
            for x, y in gt_px
        )
    ]
    return img, gt_mm


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", type=int, default=200)
    ap.add_argument("--beans", type=int, default=20)
    ap.add_argument("--seed", type=int, default=99)
    ap.add_argument("--min-gap", type=float, default=46,
                    help="豆同士の最小中心間隔px。小さいほど重なる")
    args = ap.parse_args()

    cfg = ContestConfig()
    det = CameraPerception(cfg.camera, cfg.arm, open_camera=False)
    rng = random.Random(args.seed)
    total_gt = total_det = matched = 0
    errors = []
    for _ in range(args.images):
        img, gt = make_image(rng, cfg.camera, args.beans, min_gap_px=args.min_gap)
        found = det.detect_from_frame(img)
        used = set()
        for gx, gy in gt:
            best, best_d = None, 1e9
            for i, b in enumerate(found):
                if i in used:
                    continue
                d = math.hypot(b.x_mm - gx, b.y_mm - gy)
                if d < best_d:
                    best, best_d = i, d
            if best is not None and best_d <= 3.0:
                used.add(best)
                matched += 1
                errors.append(best_d)
        total_gt += len(gt)
        total_det += len(found)
    missed = total_gt - matched
    false_pos = total_det - matched
    mean_err = float(np.mean(errors)) if errors else float("nan")
    print(f"画像 {args.images} 枚 / 正解 {total_gt} 粒 / 検出 {total_det} 粒")
    print(f"検出漏れ {missed} ({missed / total_gt:.2%})  基準<=0.2%  "
          f"{'PASS' if missed / total_gt <= 0.002 else 'FAIL'}")
    print(f"誤検出   {false_pos} ({false_pos / total_gt:.2%})  基準<=0.2%  "
          f"{'PASS' if false_pos / total_gt <= 0.002 else 'FAIL'}")
    print(f"位置誤差 平均 {mean_err:.3f} mm / 最大 {max(errors):.3f} mm  基準<=0.3mm  "
          f"{'PASS' if mean_err <= 0.3 else 'FAIL'}")


if __name__ == "__main__":
    main()
