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
        # --- 重なり条件の検出パラメータ (2026-12-06, 合成画像 seed 7 で調整、
        #     seed 99 で検証。実写では手順書 7 のとおり実画像で見直す) ---
        # 全体の二重検出間引き: dedupe_hard_mm 以内は常に同一粒、
        # dedupe_hard_mm〜dedupe_mm は間に境界エッジがあれば別の粒として残す。
        # 既定は両方 4.2 (= エッジを見ない従来の間引き)。3.6 にすると
        # 漏れが減り誤検出が増える (seed 99: 漏れ 15→12 / 誤検出 15→18)
        self.dedupe_mm = 4.2
        self.dedupe_hard_mm = 4.2
        self.merge_area_px = 2000
        # 内部エッジ (上に乗った豆の輪郭・影・色の段差) でマスクを切る。
        # rel_thr: 周囲より何割暗いかの暗線しきい値 / grad_thr: Lab の色勾配。
        # 実物の豆は表面の模様・割れで偽のエッジが出うるので要確認
        self.use_edge_split = cam_cfg.overlap_refine
        self.edge_params = dict(kernel=7, thr=14, min_len=12, grad_thr=16, rel_thr=0.13)
        # クラスタを楕円の和集合で説明し直す当てはめ (位置精度と融合の分離)
        self.fit_ellipses = cam_cfg.overlap_refine
        self.fit_params = dict(t_add=0.30, t_split=0.22, t_rm=0.18, t_merge=0.10)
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
        # 豆の内部の「暗い線」= 上に乗った豆の輪郭 (重なりの境界・影)。
        # マスク (シルエット) だけでは、半分以上重なった2粒の和集合は
        # ほぼ1つの楕円で区別できない。明暗の境界でマスクを切ってから
        # 距離変換すると、2粒が別々の領域に分かれる
        # 内部エッジは融合した塊の周りだけで計算する (_split_merged)。
        # 全体の間引きでエッジを使う設定 (dedupe_hard_mm < dedupe_mm) のときだけ全画面
        self._frame, self._mask = frame, mask
        self._edges = None
        if self.use_edge_split and self.dedupe_hard_mm < self.dedupe_mm:
            self._edges = self._internal_edges(frame, mask)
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
            merged = area > self.merge_area_px * s2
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
        # ただし 3.0〜4.2mm の組は、間に重なりの境界 (内部エッジ) があれば
        # 別の粒として残す (半分以上重なった2粒はこの距離になる)
        deduped: list[Bean] = []
        for b in scored:
            if all(not self._same_bean(b, d) for d in deduped):
                deduped.append(b)
        return deduped

    def _same_bean(self, a: Bean, b: Bean) -> bool:
        d = math.hypot(a.x_mm - b.x_mm, a.y_mm - b.y_mm)
        if d > self.dedupe_mm:
            return False
        if d <= self.dedupe_hard_mm or self._edges is None or a.u_px is None or b.u_px is None:
            return True
        return not self._edge_between((a.u_px, a.v_px), (b.u_px, b.v_px))

    def _edge_between(self, p, q) -> bool:
        return self.edge_crossings(self._edges, p, q) % 2 == 1

    @staticmethod
    def edge_crossings(edges, p, q) -> int:
        """画像座標 p-q を結ぶ線分が内部エッジを横切る回数 (エッジの連なりの数)。

        隣り合う2粒の間の境界は1本 (奇数回)。一方、上の豆に真ん中を
        隠された下の豆は三日月形に見え、その両端を結ぶ線は上の豆の
        輪郭に「入って出る」ので2回 (偶数回)。奇数回のときだけ
        「境界を挟んだ別の粒」とみなす。
        """
        import numpy as np

        n = int(max(abs(p[0] - q[0]), abs(p[1] - q[1]))) + 1
        count = 0
        prev = False
        for t in np.linspace(0.0, 1.0, n):
            u = int(round(p[0] + (q[0] - p[0]) * t))
            v = int(round(p[1] + (q[1] - p[1]) * t))
            on = bool(0 <= v < edges.shape[0] and 0 <= u < edges.shape[1] and edges[v, u])
            if on and not prev:
                count += 1
            prev = on
        return count

    def _internal_edges(self, frame, mask):
        """豆マスクの内側にある暗い線 (重なりの境界) を2値で返す。

        ブラックハット (クロージング − 元画像) で細い暗線を取り、
        マスクの縁 (豆と皿の境界) は除外する。短い断片 (豆のへそ・
        ノイズ) は min_len で捨てる。
        """
        cv2 = self._cv2
        import numpy as np

        prm = self.edge_params
        s = self._s
        k = max(3, int(round(prm["kernel"] * s)) | 1)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        bh = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT,
                              cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
        inner = cv2.erode(mask, np.ones((5, 5), np.uint8))
        if prm.get("rel_thr"):
            # 比率で判定: 輪郭の暗さや影は掛け算で効くので、暗い豆でも
            # 明るい豆でも「周囲より何割暗いか」は同じになる
            closed = cv2.morphologyEx(gray, cv2.MORPH_CLOSE,
                                      cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
            edge = bh.astype(np.float32) > prm["rel_thr"] * np.maximum(closed, 1).astype(np.float32)
        else:
            edge = bh > prm["thr"]
        # 豆のつや (白い反射) の周りは、暗線フィルタ (明るい点の隣が相対的に
        # 暗く見える) にも色勾配にも反応するが境界ではないので除く。
        # 1粒の中に偽のエッジが残ると、その粒が2つに割れる
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        shine = ((hsv[..., 1] < 40) & (hsv[..., 2] > 190)).astype(np.uint8)
        shine = cv2.dilate(shine, np.ones((k + 2, k + 2), np.uint8)) > 0
        if prm.get("grad_thr"):
            # 色の段差: 隣り合う豆の色・明るさの違い (暗線が出ない境界用)
            lab = cv2.cvtColor(cv2.GaussianBlur(frame, (3, 3), 0), cv2.COLOR_BGR2LAB)
            g = np.zeros(gray.shape, np.float32)
            for ch in range(3):
                gx = cv2.Scharr(lab[..., ch], cv2.CV_32F, 1, 0)
                gy = cv2.Scharr(lab[..., ch], cv2.CV_32F, 0, 1)
                g = np.maximum(g, np.sqrt(gx * gx + gy * gy) / 16.0)
            edge |= g > prm["grad_thr"]
        edges = (edge & ~shine & (inner > 0)).astype(np.uint8)
        n, lab, st, _ = cv2.connectedComponentsWithStats(edges, 8)
        keep = np.zeros(n, bool)
        for i in range(1, n):
            ext = max(st[i, cv2.CC_STAT_WIDTH], st[i, cv2.CC_STAT_HEIGHT])
            keep[i] = ext >= prm["min_len"] * s
        return keep[lab]

    def _peaks_in(self, work, cut=None) -> list[list]:
        """距離変換 work の中から豆の中心候補を拾う (1つの連結領域ぶん)。

        cut (内部エッジ, bool) があれば、エッジを挟んだピーク同士は近くても
        別の豆とみなし、ピーク周りの消し込みもエッジを越えない範囲に留める
        (途切れたエッジでも局所的には境界として効く)。
        """
        import numpy as np

        cv2 = self._cv2
        s = self._s

        def crosses_edge(p, q) -> bool:
            if cut is None:
                return False
            return self.edge_crossings(cut, p, q) % 2 == 1

        def erase(loc, radius: int) -> None:
            if cut is None:
                cv2.circle(work, loc, radius, 0, -1)
                return
            disk = np.zeros(work.shape, np.uint8)
            cv2.circle(disk, loc, radius, 1, -1)
            disk[cut] = 0
            n_l, lab = cv2.connectedComponents(disk, connectivity=4)
            k = lab[loc[1], loc[0]]
            if k == 0:
                cv2.circle(work, loc, radius, 0, -1)
                return
            work[lab == k] = 0
        mpp = self.cam.mm_per_pixel
        items: list[list] = []
        # 2段階: まず確実なピーク (短半径9px以上)、次に重なりで痩せたピーク。
        # 豆の中心同士は物理的に28px以上離れるので、それより近いピークは
        # 同一粒の残りカスとして捨てる (全段階共通)
        for _stage, min_peak in enumerate((9.0 * s, 9.5 * s)):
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
                    and not crosses_edge(peak_loc, it)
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
                erase(peak_loc, int(min(peak, 24 * s) * 1.3))
        return items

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
        seg = roi
        cut = None
        if self._edges is not None:
            cut = self._edges[y:y + h, x:x + w]
        elif self.use_edge_split:
            # 塊の周り (縁の判定用に数px広げる) だけでエッジを計算する
            pad = 8
            fy0, fx0 = max(0, y - pad), max(0, x - pad)
            fy1 = min(self._mask.shape[0], y + h + pad)
            fx1 = min(self._mask.shape[1], x + w + pad)
            e = self._internal_edges(self._frame[fy0:fy1, fx0:fx1],
                                     self._mask[fy0:fy1, fx0:fx1])
            cut = e[y - fy0:y - fy0 + h, x - fx0:x - fx0 + w]
        if cut is not None:
            seg = roi.copy()
            seg[cut] = 0
        dist = cv2.distanceTransform(seg, cv2.DIST_L2, 5)
        # 内部エッジで分かれた領域ごとに独立してピークを探す。領域をまたいで
        # 「近すぎるピークは同一粒」の抑制や消し込みをすると、エッジの向こうの
        # 豆 (中心間 28px 程度) まで消してしまう。エッジが無ければ領域は1つで、
        # 従来と同じ動作になる
        cut_roi = None
        if seg is roi:
            regions = [np.ones_like(roi, bool)]
        else:
            cut_roi = cut & (roi > 0)
            n_lab, lab = cv2.connectedComponents(seg, connectivity=4)
            regions = [lab == k for k in range(1, n_lab)
                       if int((lab == k).sum()) >= 300 * s2]
            if not regions:
                regions = [roi > 0]
        # 内部表現は ROI 内のピクセル座標: [u, v, 直径mm, 丸さ, 代用フラグ]。
        # mm への変換は最後に1回だけ行う (ホモグラフィでも後処理が効くように)
        items: list[list] = []
        for region in regions:
            items += self._peaks_in(np.where(region, dist, 0).astype(np.float32), cut_roi)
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
        if self.fit_ellipses:
            items = self._fit_ellipses(roi > 0, items, cut_roi)
        beans: list[Bean] = []
        for u, v, diameter, roundness, _ in items:
            x_mm, y_mm = self._px_to_mm(u + x, v + y)
            b = Bean(x_mm, y_mm, diameter_mm=diameter, roundness=roundness,
                     u_px=u + x, v_px=v + y)
            # 近すぎる中心は同一粒の二重検出として間引く
            if all(math.hypot(b.x_mm - d.x_mm, b.y_mm - d.y_mm) > 2.5 for d in beans):
                beans.append(b)
        return beans

    # ---------- 楕円当てはめ (analysis-by-synthesis) ----------
    def _raster(self, h: int, w: int, e) -> "np.ndarray":
        """楕円 e = [u, v, 長半径, 短半径, 向きrad] を塗った bool 画像。

        cv2.ellipse をサブピクセル指定 (shift=4, 1/16px) で使う
        (numpy の格子計算より桁違いに速い。当てはめで数万回呼ぶ)。
        """
        import numpy as np

        u, v, a, b, th = e
        img = np.zeros((h, w), np.uint8)
        sh = 16
        self._cv2.ellipse(img, (int(round(u * sh)), int(round(v * sh))),
                          (max(1, int(round(a * sh))), max(1, int(round(b * sh)))),
                          math.degrees(th), 0, 360, 1, -1, self._cv2.LINE_8, 4)
        return img.view(bool)

    def _fit_ellipses(self, mask, items: list[list], cut=None) -> list[list]:
        """クラスタのマスクを「楕円の和集合」で説明し直す。

        各豆を楕円 (中心, 長半径, 短半径, 向き) とし、和集合とマスクの
        不一致画素数を最小化する (座標降下)。そのうえで
          - 削除: 消しても不一致がほとんど増えない楕円 = 幻
          - 分割: 1つの楕円を長軸方向の2つに割ると大きく減る = 2粒の融合
          - 追加: どの楕円にも覆われない残差が大きい = 漏れ
        をモデル選択で判断する。距離変換のピークだけでは、半分以上
        重なった2粒が1つのピークにまとまったり、ピークが粒間へずれたり
        していた (重なり条件の漏れ/位置ずれの主因)。
        """
        import numpy as np

        if not items:
            return items
        s = self._s
        mpp = self.cam.mm_per_pixel
        h, w = mask.shape
        a_lo, a_hi = 2.6 / mpp, 6.0 / mpp          # 長径 5.2〜12mm
        prm = self.fit_params

        # 初期値: 割り当て画素の主軸から向きを取る
        ys, xs = np.nonzero(mask)
        pts = np.stack([xs, ys], axis=1).astype(np.float32)
        cen = np.array([[it[0], it[1]] for it in items], np.float32)
        assign = ((pts[:, None, :] - cen[None]) ** 2).sum(2).argmin(1)
        ells = []
        for k, it in enumerate(items):
            a = min(a_hi, max(a_lo, it[2] / 2 / mpp))
            sel = pts[assign == k]
            th = 0.0
            if len(sel) >= 10:
                c = np.cov((sel - sel.mean(0)).T)
                ev, evec = np.linalg.eigh(c)
                th = math.atan2(evec[1, 1], evec[0, 1])
            ells.append([float(it[0]), float(it[1]), a, a * 0.72, th])

        def clamp(e):
            e[2] = min(a_hi, max(a_lo, e[2]))
            e[3] = min(e[2] * 0.95, max(e[2] * 0.6, e[3]))
            return e

        def total_cost(rasters) -> int:
            if not rasters:
                return int(mask.sum())
            cov = np.zeros((h, w), np.int16)
            for E in rasters:
                cov += E
            return int((mask != (cov > 0)).sum())

        def optimize(ells, idxs, sweeps=6):
            rasters = [self._raster(h, w, e) for e in ells]
            cov = np.zeros((h, w), np.int16)
            for E in rasters:
                cov += E
            cost = int((mask != (cov > 0)).sum())
            moves = []
            for d in (4, 2, 1):
                d *= s
                moves += [(0, d), (0, -d), (1, d), (1, -d)]
            for d in (2, 1):
                d *= s
                moves += [(2, d), (2, -d), (3, d), (3, -d)]
            moves += [(4, 0.3), (4, -0.3), (4, 0.12), (4, -0.12)]
            for _ in range(sweeps):
                improved = False
                for i in idxs:
                    for j, d in moves:
                        cand = list(ells[i])
                        cand[j] += d
                        clamp(cand)
                        En = self._raster(h, w, cand)
                        cov_i = cov - rasters[i]
                        c = int((mask != ((cov_i > 0) | En)).sum())
                        if c < cost:
                            cov = cov_i + En
                            rasters[i] = En
                            ells[i] = cand
                            cost = c
                            improved = True
                if not improved:
                    break
            return ells, rasters, cost

        ells, rasters, cost = optimize(ells, range(len(ells)))
        for _round in range(4):
            changed = False
            # 削除: 消しても不一致がほとんど増えない楕円
            for i in range(len(ells)):
                rest = rasters[:i] + rasters[i + 1:]
                c = total_cost(rest)
                area = int(rasters[i].sum())
                if c - cost < prm["t_rm"] * max(area, 1):
                    ells.pop(i)
                    ells, rasters, cost = optimize(ells, range(len(ells)))
                    changed = True
                    break
            if changed:
                continue
            # 統合: 近い2つを1つにしても不一致がほとんど増えないなら1つ。
            # 上の豆に真ん中を隠された下の豆 (三日月形) の両端に1つずつ
            # 置かれた楕円を1粒に戻す。間に境界エッジ (奇数回の横切り) が
            # ある組は別の粒の証拠なので統合しない
            if prm.get("t_merge"):
                best = None
                for i in range(len(ells)):
                    for j in range(i + 1, len(ells)):
                        ei, ej = ells[i], ells[j]
                        d = math.hypot(ei[0] - ej[0], ei[1] - ej[1])
                        if d > 2 * a_hi:
                            continue
                        if cut is not None and self.edge_crossings(
                                cut, (ei[0], ei[1]), (ej[0], ej[1])) % 2 == 1:
                            continue
                        # 三日月なら2つの中点は上に乗った別の豆に隠れている。
                        # 中点を覆う第3の楕円が無い組 (並んだ2粒) は統合しない
                        mu = int(round((ei[0] + ej[0]) / 2))
                        mv = int(round((ei[1] + ej[1]) / 2))
                        if not (0 <= mv < h and 0 <= mu < w) or not any(
                                rasters[k][mv, mu] for k in range(len(ells)) if k not in (i, j)):
                            continue
                        th = math.atan2(ej[1] - ei[1], ej[0] - ei[0])
                        a_m = max(ei[2], ej[2], d / 2 + min(ei[3], ej[3]))
                        em = clamp([(ei[0] + ej[0]) / 2, (ei[1] + ej[1]) / 2,
                                    a_m, max(ei[3], ej[3]), th])
                        rest = [list(e) for k, e in enumerate(ells) if k not in (i, j)]
                        cand, cr, cc = optimize(rest + [em], [len(rest)], sweeps=6)
                        area = min(int(rasters[i].sum()), int(rasters[j].sum()))
                        loss = cc - cost
                        if loss < prm["t_merge"] * area and (best is None or loss < best[0]):
                            best = (loss, cand, cr, cc)
                if best is not None:
                    _, ells, rasters, cost = best
                    changed = True
                    continue
            # 分割: 1つを長軸方向に2つへ
            best = None
            for i, e in enumerate(ells):
                u, v, a, b, th = e
                off = a * 0.45
                e1 = clamp([u + off * math.cos(th), v + off * math.sin(th), a * 0.85, b, th])
                e2 = clamp([u - off * math.cos(th), v - off * math.sin(th), a * 0.85, b, th])
                cand = ells[:i] + ells[i + 1:] + [e1, e2]
                n = len(cand)
                cand, cr, cc = optimize([list(x) for x in cand], [n - 2, n - 1], sweeps=4)
                cand, cr, cc = optimize(cand, range(n), sweeps=3)
                area = int(rasters[i].sum())
                gain = cost - cc
                # 2つの中心の間に境界エッジがあれば通常のしきい値、無ければ
                # (マスクの形だけが根拠なので) より大きな改善を求める。
                # 豆のつやが縁にかかってシルエットが欠けた1粒を割らないため
                thr = prm["t_split"]
                if cut is None or self.edge_crossings(
                        cut, (cand[-2][0], cand[-2][1]), (cand[-1][0], cand[-1][1])) % 2 == 0:
                    thr = prm.get("t_split_noedge", thr)
                if gain > thr * area and (best is None or gain > best[0]):
                    best = (gain, cand, cr, cc)
            if best is not None:
                _, ells, rasters, cost = best
                changed = True
                continue
            # 追加: 覆われていない残差の最大成分に新しい楕円
            cov = np.zeros((h, w), np.int16)
            for E in rasters:
                cov += E
            residual = (mask & (cov == 0)).astype(np.uint8)
            if residual.sum() > 0:
                dist = self._cv2.distanceTransform(residual, self._cv2.DIST_L2, 5)
                _, peak, _, loc = self._cv2.minMaxLoc(dist)
                if peak >= 6 * s:
                    a0 = 4.0 / mpp
                    cand = [list(x) for x in ells] + [[float(loc[0]), float(loc[1]),
                                                       a0, a0 * 0.72, 0.0]]
                    n = len(cand)
                    best_c = None
                    for th0 in (0.0, math.pi / 4, math.pi / 2, 3 * math.pi / 4):
                        c0 = [list(x) for x in cand]
                        c0[-1][4] = th0
                        c0, cr, cc = optimize(c0, [n - 1], sweeps=6)
                        if best_c is None or cc < best_c[2]:
                            best_c = (c0, cr, cc)
                    c0, cr, cc = optimize(best_c[0], range(n), sweeps=3)
                    area = int(cr[-1].sum())
                    if cost - cc > prm["t_add"] * area:
                        ells, rasters, cost = c0, cr, cc
                        changed = True
            if not changed:
                break
        return [[e[0], e[1], 2 * e[2] * mpp, e[3] / e[2], False] for e in ells]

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
