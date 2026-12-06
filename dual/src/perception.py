"""豆の検出.

実機: カメラ画像から茶色の豆を輪郭抽出し、皿の中心に近い順ではなく
「他の豆と離れていて掴みやすい豆」を優先して返す。
シミュレーション: 皿の中にランダムに豆を置いた仮想環境。
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass

from config import ArmConfig, CameraConfig


@dataclass
class Bean:
    x_mm: float
    y_mm: float
    diameter_mm: float = 8.0
    isolation_mm: float = 999.0   # 最も近い別の豆までの距離。大きいほど掴みやすい
    roundness: float = 0.8        # 楕円の短径/長径。1に近いほど丸い (転がりやすい)
    u_px: float | None = None     # 画像上の中心 (検出の内部処理用。sim では None)
    v_px: float | None = None


def _score_beans(beans: list[Bean]) -> list[Bean]:
    for b in beans:
        others = [
            math.hypot(b.x_mm - o.x_mm, b.y_mm - o.y_mm) for o in beans if o is not b
        ]
        b.isolation_mm = min(others) if others else 999.0
    # 孤立している豆から先に狙う (隣の豆を巻き込まない)
    return sorted(beans, key=lambda b: -b.isolation_mm)


class SimulatedPerception:
    """皿Aの中の豆を保持する仮想環境。pick成功時に remove される。"""

    def __init__(self, arm_cfg: ArmConfig, n_beans: int = 30, seed: int | None = None,
                 diameter_range: tuple = (6.0, 10.0)):
        rng = random.Random(seed)
        cx, cy, _ = arm_cfg.source_plate_xyz
        self.beans: list[Bean] = []
        for _ in range(n_beans):
            r = rng.uniform(0, 55)
            th = rng.uniform(0, 2 * math.pi)
            self.beans.append(
                Bean(
                    cx + r * math.cos(th),
                    cy + r * math.sin(th),
                    diameter_mm=rng.uniform(*diameter_range),
                )
            )

    def detect(self) -> list[Bean]:
        return _score_beans(list(self.beans))

    def remove(self, bean: Bean) -> None:
        self.beans = [b for b in self.beans if b is not bean]

    def remaining(self) -> int:
        return len(self.beans)


class CameraPerception:
    """実機カメラ版。OpenCV が必要 (pip install opencv-python)。"""

    def __init__(self, cam_cfg: CameraConfig, arm_cfg: ArmConfig, open_camera: bool = True):
        self.cam = cam_cfg
        self.arm_cfg = arm_cfg
        try:
            import cv2
        except ImportError as e:
            raise RuntimeError("実機認識には opencv-python が必要") from e
        self._cv2 = cv2
        self._cap = None
        if open_camera:
            self._cap = cv2.VideoCapture(cam_cfg.index)
            self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, cam_cfg.width)
            self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, cam_cfg.height)
            # バッファに溜まった古いフレームを読まないよう最小にする
            # (効かないドライバもあるので read_fresh でも読み捨てる)
            self._cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        # ピクセル単位の閾値は mm_per_pixel=0.15 で詰めた値。カメラの
        # 距離/解像度が変わっても同じ物理サイズを意味するよう倍率を掛ける
        # (以前は 0.15 決め打ちで、キャリブレーションで mm/px が変わると
        # 融合判定・分離・残差回収が全部ずれた)
        self._s = 0.15 / cam_cfg.mm_per_pixel
        self._H = None
        if cam_cfg.homography_points_px and cam_cfg.homography_points_mm:
            import numpy as np

            self._H, _ = cv2.findHomography(
                np.float32(cam_cfg.homography_points_px),
                np.float32(cam_cfg.homography_points_mm),
            )

    def _px_to_mm(self, u: float, v: float) -> tuple[float, float]:
        if self._H is not None:
            import numpy as np

            pt = self._H @ np.array([u, v, 1.0])
            return float(pt[0] / pt[2]), float(pt[1] / pt[2])
        ox, oy = self.cam.origin_px
        cx, cy, _ = self.arm_cfg.source_plate_xyz
        return cx + (u - ox) * self.cam.mm_per_pixel, cy + (v - oy) * self.cam.mm_per_pixel

    def read_fresh(self):
        """最新のフレームを返す (失敗時 None)。

        VideoCapture はフレームをバッファに溜めるため、そのまま read() すると
        数フレーム前 (=豆を取る前) の画像が返ることがある。先に読み捨てる。
        """
        if self._cap is None:
            return None
        for _ in range(max(0, self.cam.flush_frames)):
            self._cap.grab()
        ok, frame = self._cap.read()
        return frame if ok else None

    def detect(self) -> list[Bean]:
        frame = self.read_fresh()
        if frame is None:
            return []
        return self.detect_from_frame(frame)

    def detect_plates(self, frame) -> tuple[tuple, tuple] | None:
        """皿2枚の中心を検出して (元皿xyz, 先皿xyz) を返す。失敗時は None。

        皿間距離が本番で変わっても、開始前にこれで実測して config を
        上書きすれば追随できる。z は config の値をそのまま使う。
        ホモグラフィ未設定の場合、元皿は origin 基準の相対配置になる
        (皿間の相対位置は正しく測れる)。
        """
        cv2 = self._cv2

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        centers_px: list[tuple[float, float]] = []
        # 第1候補: 明るい皿を輪郭で取る (重心が安定して正確)
        _, th = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        cnts, _ = cv2.findContours(th, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        h, w = gray.shape
        big = [c for c in cnts if cv2.contourArea(c) > 0.01 * h * w]
        big.sort(key=cv2.contourArea, reverse=True)
        for c in big[:2]:
            m = cv2.moments(c)
            if m["m00"] > 0:
                centers_px.append((m["m10"] / m["m00"], m["m01"] / m["m00"]))
        if len(centers_px) < 2:
            # 第2候補: 円検出
            blurred = cv2.medianBlur(gray, 9)
            circles = cv2.HoughCircles(
                blurred, cv2.HOUGH_GRADIENT, dp=1.2, minDist=80,
                param1=100, param2=30, minRadius=40, maxRadius=600)
            if circles is None or len(circles[0]) < 2:
                return None
            cs = sorted(circles[0], key=lambda c: -c[2])[:2]
            centers_px = [(float(c[0]), float(c[1])) for c in cs]
        pts = [self._px_to_mm(u, v) for u, v in centers_px]
        pts.sort(key=lambda p: p[1])   # y が小さい方を元皿とする (現行の配置規約)
        (_, _, sz), (_, _, tz) = self.arm_cfg.source_plate_xyz, self.arm_cfg.target_plate_xyz
        sx = self.arm_cfg.source_plate_xyz[0]
        return (sx, pts[0][1], sz), (sx, pts[1][1], tz)

    def detect_from_frame(self, frame) -> list[Bean]:
        cv2 = self._cv2
        import numpy as np

        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(
            hsv,
            tuple(self.cam.bean_hsv_low),
            tuple(self.cam.bean_hsv_high),
        )
        # ノイズ除去: 小さい穴を埋め、ゴミを消す
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        beans = []
        s, s2 = self._s, self._s ** 2
        for c in contours:
            area = cv2.contourArea(c)
            if area < self.cam.bean_min_area_px * s2:
                continue
            # 単体か融合かは面積だけでは決めない。小さい豆2粒がくっつくと
            # 面積は単体上限より小さいまま重心が粒間に落ちる (実測で確認)。
            # 楕円フィットの長径が単体の最大 (直径10mm→約67px) を超えたら
            # 融合として扱う
            merged = area > 2000 * s2
            if not merged and area > 1100 * s2 and len(c) >= 5:
                (_, axes, _) = cv2.fitEllipse(c)
                ellipse_area = math.pi * axes[0] / 2 * axes[1] / 2
                if ellipse_area > 0 and area / ellipse_area < 0.87:
                    merged = True
                if max(axes) > 72 * s:
                    merged = True
            if not merged:
                # 単体豆: 重心で十分正確。直径は楕円フィットの長径から取る
                # (面積換算だと楕円の豆を小さく見積もってしまう)
                m = cv2.moments(c)
                if m["m00"] == 0:
                    continue
                u, v = m["m10"] / m["m00"], m["m01"] / m["m00"]
                x_mm, y_mm = self._px_to_mm(u, v)
                diameter = 2 * math.sqrt(area / math.pi) * self.cam.mm_per_pixel
                roundness = 0.8
                if len(c) >= 5:
                    (_, axes, _) = cv2.fitEllipse(c)
                    diameter = max(axes) * self.cam.mm_per_pixel
                    # 丸さ (短径/長径)。以前は単体豆で計算しておらず常に 0.8 で、
                    # 実機では「丸い豆は穏やかに運ぶ」分岐が一度も働かなかった
                    if max(axes) > 0:
                        roundness = min(1.0, max(0.3, min(axes) / max(axes)))
                beans.append(Bean(x_mm, y_mm, diameter_mm=diameter, roundness=roundness,
                                  u_px=u, v_px=v))
            else:
                # 大きい輪郭は豆同士がくっついて融合した可能性。
                # 距離変換のピークで個々の豆に分離する
                beans.extend(self._split_merged(mask, c))
        # 豆として小さすぎる検出 (破片・残りカス) を捨てる
        beans = [b for b in beans if b.diameter_mm >= self.cam.bean_min_diameter_mm]
        # 全体での二重検出間引き: 豆の中心同士は 5mm 以上離れる前提で、
        # それより近い検出は同一粒 (輪郭が途中で割れた場合など) として寄せる
        scored = _score_beans(beans)
        deduped: list[Bean] = []
        for b in scored:
            if all(math.hypot(b.x_mm - d.x_mm, b.y_mm - d.y_mm) > 4.2 for d in deduped):
                deduped.append(b)
        return deduped

    def _split_merged(self, mask, contour) -> list[Bean]:
        cv2 = self._cv2
        import numpy as np

        s, s2 = self._s, self._s ** 2
        mpp = self.cam.mm_per_pixel
        x, y, w, h = cv2.boundingRect(contour)
        roi = np.zeros((h, w), np.uint8)
        shifted = contour.copy()
        shifted[:, 0, 0] -= x
        shifted[:, 0, 1] -= y
        cv2.drawContours(roi, [shifted], -1, 255, -1)
        dist = cv2.distanceTransform(roi, cv2.DIST_L2, 5)
        work = dist.copy()
        # 内部表現は ROI 内のピクセル座標: [u, v, 直径mm, 丸さ, 代用フラグ]。
        # mm への変換は最後に1回だけ行う (ホモグラフィでも後処理が効くように)
        items: list[list] = []
        # 2段階: まず確実なピーク (短半径9px以上)、次に重なりで痩せたピーク。
        # 豆の中心同士は物理的に28px以上離れるので、それより近いピークは
        # 同一粒の残りカスとして捨てる (全段階共通)
        for stage, min_peak in enumerate((9.0 * s, 9.5 * s)):
            while True:
                _, peak, _, peak_loc = cv2.minMaxLoc(work)
                if peak < min_peak:
                    break
                if peak > 25 * s:
                    # 山積みの中心は距離変換が単体豆の短半径 (最大約23px) を
                    # 超えるが、そこは豆の中心ではない。豆として登録せず、
                    # 小さく潰して周囲の本当の中心を浮かび上がらせる
                    cv2.circle(work, peak_loc, max(1, int(8 * s)), 0, -1)
                    continue
                if items and any(
                    math.hypot(peak_loc[0] - it[0], peak_loc[1] - it[1]) < 25 * s
                    for it in items
                ):
                    cv2.circle(work, peak_loc, max(1, int(6 * s)), 0, -1)
                    continue
                # ピーク距離 ≒ 楕円の短半径。長径換算で直径を近似。
                # 隠れて痩せた豆は小さく出るので、その場合は標準サイズで代用
                diameter = 2 * peak / 0.68 * mpp
                is_fallback = diameter < self.cam.bean_min_diameter_mm
                if is_fallback:
                    diameter = 8.0
                items.append([float(peak_loc[0]), float(peak_loc[1]), diameter, 0.8,
                              is_fallback])
                # その豆の領域全体を消してから次のピークを探す。
                # 消し残しがあると1粒を2回数える。ただし消す半径は単体豆の
                # サイズで頭打ちにする (山積みで隣の中心まで消さない)
                cv2.circle(work, peak_loc, int(min(peak, 24 * s) * 1.3), 0, -1)
        # 中心の精緻化: 輪郭内の画素を最も近いピークへ割り当て、その重心を中心にする。
        # ピーク点そのままより、軽い重なり条件では真の中心に寄る
        if items:
            ys, xs = np.nonzero(roi)
            if len(xs):
                pts = np.stack([xs, ys], axis=1).astype(np.float32)
                peaks = np.array([[it[0], it[1]] for it in items], dtype=np.float32)
                d2 = ((pts[:, None, :] - peaks[None, :, :]) ** 2).sum(axis=2)
                assign = d2.argmin(axis=1)
                refined: list[list] = []
                for k, it in enumerate(items):
                    sel = pts[assign == k]
                    # 割り当て面積が小さすぎる検出は、隣の豆の残りカス
                    # (ローブ) なので捨てる。25%以下しか見えていない豆は
                    # どのみち掴めないので、落としても実害はない
                    if len(sel) >= 380 * s2:
                        cu = float(sel[:, 0].mean())
                        cv_ = float(sel[:, 1].mean())
                        # 丸さ: 割り当て画素の共分散の固有値比 (短軸/長軸)
                        pts_c = sel - sel.mean(axis=0)
                        cov = (pts_c.T @ pts_c) / len(sel)
                        ev = np.linalg.eigvalsh(cov)
                        roundness = float(np.sqrt(max(ev[0], 1e-6) / max(ev[1], 1e-6)))
                        roundness = min(1.0, max(0.3, roundness))
                        refined.append([cu, cv_, it[2], roundness, it[4]])
                items = refined
        # 弱い検出 (隠れ豆候補=直径代用 / 異常に小さい直径) が確実な検出の
        # すぐ近くにある場合は、粒間の鞍部や残りカスとみなして落とす
        def _weak(it) -> float | None:
            if it[4]:
                return 6.2
            if it[2] < 6.0:
                return 4.5
            return None

        def _dist_mm(a, b) -> float:
            return math.hypot(a[0] - b[0], a[1] - b[1]) * mpp

        items = [
            it
            for it in items
            if _weak(it) is None
            or all(_dist_mm(it, o) > _weak(it) for o in items if o is not it and _weak(o) is None)
        ]
        # 後処理 (合成による解析)。巨大な山では実在の豆も「他人に覆われて」
        # 見えるため、幻の除去基準を厳しくして適用する
        items = self._polish_cluster(
            roi, items, strict_prune=cv2.contourArea(contour) >= 6000 * s2)
        beans: list[Bean] = []
        for u, v, diameter, roundness, _ in items:
            x_mm, y_mm = self._px_to_mm(u + x, v + y)
            b = Bean(x_mm, y_mm, diameter_mm=diameter, roundness=roundness,
                     u_px=u + x, v_px=v + y)
            # 近すぎる中心は同一粒の二重検出として間引く
            if all(math.hypot(b.x_mm - d.x_mm, b.y_mm - d.y_mm) > 2.5 for d in beans):
                beans.append(b)
        return beans

    def _polish_cluster(self, roi, items: list[list],
                        strict_prune: bool = False) -> list[list]:
        """クラスタ検出の後処理 (合成による解析)。items は ROI 内ピクセル座標。

        1. 他の豆にほぼ覆われている検出 = 粒間の幻 → 除去
        2. どの豆にも説明されないマスク残差 → 漏れとして追加
        3. 中心を局所探索でマスクへの一致が最大になる位置へ磨く
        以前は mm 座標から単純スケールでピクセルへ戻していたため、
        ホモグラフィ設定時は丸ごと無効化されていた。
        """
        if not items:
            return items
        import numpy as np

        cv2 = self._cv2
        s, s2 = self._s, self._s ** 2
        mpp = self.cam.mm_per_pixel
        h, w = roi.shape
        mask = roi > 0
        yy, xx = np.mgrid[0:h, 0:w]

        def radius(diameter_mm: float) -> float:
            return (diameter_mm / 2) / mpp * 0.9

        def coverage() -> np.ndarray:
            cov = np.zeros((h, w), np.int32)
            for it in items:
                r = radius(it[2])
                cov += ((xx - it[0]) ** 2 + (yy - it[1]) ** 2 <= r * r)
            return cov

        items = [list(it) for it in items]
        # 1. 幻の除去: 自分だけが説明する面積が小さく、大半が他人と重なる豆
        changed = True
        while changed and len(items) > 1:
            changed = False
            cov = coverage()
            for i, it in enumerate(items):
                r = radius(it[2])
                disk = (xx - it[0]) ** 2 + (yy - it[1]) ** 2 <= r * r
                area = int(disk.sum())
                if area == 0:
                    continue
                unique = int((disk & (cov == 1)).sum())
                uniq_thr, ovl_thr = (0.10, 0.85) if strict_prune else (0.25, 0.7)
                if unique < uniq_thr * area and int((disk & (cov >= 2)).sum()) > ovl_thr * area:
                    items.pop(i)
                    changed = True
                    break
        # 2. 残差から漏れを回収 (最大3粒)
        for _ in range(3):
            cov = coverage()
            residual = mask & (cov == 0)
            n, labels, stats, _ = cv2.connectedComponentsWithStats(
                residual.astype(np.uint8), 8)
            added = False
            for k in range(1, n):
                if stats[k, cv2.CC_STAT_AREA] < 450 * s2:
                    continue
                comp_mask = (labels == k).astype(np.uint8)
                dist = cv2.distanceTransform(comp_mask, cv2.DIST_L2, 5)
                _, peak, _, loc = cv2.minMaxLoc(dist)
                if peak < 9 * s:
                    continue
                diameter = 2 * peak / 0.68 * mpp
                if diameter < self.cam.bean_min_diameter_mm:
                    diameter = 8.0
                items.append([float(loc[0]), float(loc[1]), diameter, 0.8, False])
                added = True
                break
            if not added:
                break
        # 3. 中心の局所探索: マスク内一致 − 2×マスク外はみ出し が最大の位置へ。
        # はみ出しを重く見るのは、重なった豆で見える部分に引っ張られて
        # 中心がずれていくのを防ぐため。改善が小さい場合は動かさない
        step = max(1, int(round(s)))
        for it in items:
            r = radius(it[2])

            def _score(u: float, v: float) -> int:
                disk = (xx - u) ** 2 + (yy - v) ** 2 <= r * r
                return int((disk & mask).sum()) - 2 * int((disk & ~mask).sum())

            base = _score(it[0], it[1])
            best = (base, it[0], it[1])
            for du in (-2, -1, 0, 1, 2):
                for dv in (-2, -1, 0, 1, 2):
                    sc = _score(it[0] + du * step, it[1] + dv * step)
                    if sc > best[0]:
                        best = (sc, it[0] + du * step, it[1] + dv * step)
            if best[0] > base * 1.03:
                it[0], it[1] = best[1], best[2]
        return items

    def close(self) -> None:
        if self._cap is not None:
            self._cap.release()
