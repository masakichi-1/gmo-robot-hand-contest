"""検出: スケール不変性・丸さ・重なり条件 (合成画像, 少数枚)。"""
import math
import random

import pytest

cv2 = pytest.importorskip("cv2")

from benchmark_detection import make_image  # noqa: E402
from config import ContestConfig  # noqa: E402
from perception import CameraPerception  # noqa: E402


def _score(mpp: float, gap_px_at_015: float, n_img: int, seed: int = 5):
    cfg = ContestConfig()
    cfg.camera.mm_per_pixel = mpp
    det = CameraPerception(cfg.camera, cfg.arm, open_camera=False)
    rng = random.Random(seed)
    tot = matched = n_det = 0
    for _ in range(n_img):
        img, gt = make_image(rng, cfg.camera, 20, min_gap_px=gap_px_at_015 * 0.15 / mpp)
        found = det.detect_from_frame(img)
        used = set()
        for gx, gy in gt:
            best, bd = None, 1e9
            for i, b in enumerate(found):
                if i not in used:
                    d = math.hypot(b.x_mm - gx, b.y_mm - gy)
                    if d < bd:
                        best, bd = i, d
            if best is not None and bd <= 3.0:
                used.add(best)
                matched += 1
        tot += len(gt)
        n_det += len(found)
    return tot - matched, n_det - matched


@pytest.mark.parametrize("mpp", [0.12, 0.15, 0.2])
def test_detection_is_scale_invariant(mpp):
    # 以前は 0.15mm/px 決め打ちのピクセル閾値で、0.2 では1割以上漏れた
    miss, fp = _score(mpp, 46, 6)
    assert miss <= 1 and fp <= 1


def test_overlap_condition_quality():
    miss, fp = _score(0.15, 28, 10, seed=11)
    assert miss <= 4 and fp <= 4      # 200粒中 (変更前は漏れ 0.9% 程度)


def test_single_beans_get_roundness():
    cfg = ContestConfig()
    det = CameraPerception(cfg.camera, cfg.arm, open_camera=False)
    img, _ = make_image(random.Random(2), cfg.camera, 10, min_gap_px=80)
    found = det.detect_from_frame(img)
    assert found
    # 合成豆の短径/長径は 0.68。以前は単体豆の丸さが常に 0.8 だった
    assert all(0.55 < b.roundness < 0.8 for b in found)
    assert all(b.u_px is not None for b in found)
