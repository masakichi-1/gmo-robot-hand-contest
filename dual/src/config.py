"""GMOロボットハンドコンテスト用 設定一元管理.

値を変えるときはこのファイルだけ触ればいい。
実機キャリブレーションで詰める値は CALIBRATION の印を付けた。
"""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class HandConfig:
    # BrainCo Revo2 Touch / bc-stark-sdk
    slave_id: int = 0x7F          # 右手 (左手は 0x7E)
    # 接続は Modbus RTU (RS-485) が既定。公式統合 (Unitree の
    # brainco_hand_service / BrainCo の G1組付け・ROS2ノード) は全て
    # Modbus 実装で、CAN FD は未実装スタブだった (2026-11-30 GitHub精査)
    protocol: str = "Modbus"      # Modbus / CanFd / Can / auto
    port: str | None = "/dev/ttyUSB1"  # 右手。左手は "/dev/ttyUSB0" (CALIBRATION)
    baudrate: int = 460800        # Modbus RTU の公式デフォルト
    touch_variant: str = "auto"   # auto / capacitive / pressure / array (実機で判別)
    # 指位置は SDK 統一レンジ 0(開)〜1000(閉), 並びは
    # [Thumb, ThumbAux, Index, Middle, Ring, Pinky]
    open_pose: tuple = (0, 0, 0, 0, 0, 0)
    # ピンチ準備: 親指を人差し指側へ回し (ThumbAux大), 他指は邪魔にならないよう軽く曲げる
    # 予備成形は接触予測に寄せておく (先行閉じの移動量を減らす)。
    # 先端の開きは約11.9mm相当 — 豆の最大幅とほぼ同じなので実機では要確認
    pinch_ready_pose: tuple = (400, 800, 400, 550, 550, 550)
    # つまみ閉じの上限。これ以上閉じると豆を潰す/弾く
    pinch_close_max: int = 850
    pinch_close_step: int = 14    # 触覚を見ながら少しずつ閉じる刻み (細かいほど潰さない)
    pinch_step_duration_ms: int = 10    # 触覚ピンチ・力調整の刻み時間
    fast_close_step: int = 50     # 近接が立つまでの粗い刻み (2段閉じ)
    proximity_threshold: int = 200  # これを超えたら細かい刻みに切替
    squeeze_delta: int = 60       # 力制御が使えない場合の予備
    force_control: bool = True
    # 力制御ピンチ: 接触後、指先力がこの帯に入るまで閉じ/開きを微調整する
    grasp_force_target: int = 335
    grasp_force_band: int = 16  # 広げて調整ステップ数を減らす (潰し/保持の下限とは余裕あり)
    move_duration_ms: int = 150   # 1ポーズあたりの移動時間
    finger_pads: bool = True      # 指先パッド装着想定 (摩擦↑で必要把持力が下がる)
    slip_probability: float = 0.0  # sim用: 運搬中に滑りが発生する確率
    accel_lo: float = 3.0         # sim用: 運搬ピーク加速度の下限 m/s^2 (アーム設定と一致させる)
    accel_hi: float = 8.0         # sim用: 運搬ピーク加速度の上限 m/s^2 (アーム A_MAX と一致)
    sensor_delay: bool = True     # sim用: 触覚の1ステップ遅延を入れるか
    # 触覚 (TouchFingerItem.normal_force 合計の目安, CALIBRATION)
    touch_contact_threshold: int = 30
    # 指で直接つまむ場合の潰し閾値。道具モードでは tool_controller の
    # crush_threshold が優先される (道具ごとに値が違うのが正)
    touch_crush_threshold: int = 450
    # モータ電流の潰し判定 (MotorStatus.currents, -1000〜1000, CALIBRATION)。
    # 保護電流の公式例が500〜600なので、それより上に置く
    motor_crush_current: int = 850


@dataclass
class ArmConfig:
    # ハンドを載せるアーム側 (Unitree G1-D 等)。未接続時はシミュレーション。
    source_plate_xyz: tuple = (250.0, -120.0, 80.0)   # mm, CALIBRATION
    target_plate_xyz: tuple = (250.0, 120.0, 80.0)    # mm, CALIBRATION
    hover_height_mm: float = 12.0   # 本番豆 (炒り大豆, 高さ~7mm) の上を通過できる範囲で低く
    approach_height_mm: float = 8.0
    move_speed: float = 1.0
    # 移動区間 (皿間トランジット) だけの加速度 [m/s^2]。全区間一律の
    # 上限ではなく区間ごとに使う TOPP 的な考え方。デフォルトは一律 8。
    # 上げる場合はピークトルク (25Nm) と 5分間の RMS 熱負荷が前提
    transit_accel_m_s2: float = 8.0


@dataclass
class CameraConfig:
    index: int = 0
    width: int = 1280
    height: int = 720
    # ピクセル→実座標(mm) 変換。皿の既知4点でホモグラフィを張る (CALIBRATION)
    # None のときは mm_per_pixel の単純スケールで代用する
    homography_points_px: tuple | None = None
    homography_points_mm: tuple | None = None
    mm_per_pixel: float = 0.15
    origin_px: tuple = (640.0, 360.0)
    # 炒り豆の色範囲 (HSV, 茶色)。照明で変わるので CALIBRATION
    # 色は茶色専用にしない: 皿が無彩色なら S の下限を下げても誤検出は
    # 増えず、黒豆・小豆・緑色の豆まで拾える (合成画像で検証済み)。
    # 実機の背景・皿の色によっては要再調整 (CALIBRATION)
    bean_hsv_low: tuple = (0, 30, 18)
    bean_hsv_high: tuple = (48, 255, 185)
    bean_min_area_px: int = 600     # 0.15mm/px で豆8mmは約2000px^2
    bean_max_area_px: int = 4500
    bean_min_diameter_mm: float = 5.2   # これより小さい検出は破片として捨てる


@dataclass
class G1DConfig:
    side: str = "right"                 # Revo2 を付ける腕
    network_interface: str = "eth0"     # ロボットと繋ぐNIC (CALIBRATION)
    urdf_path: str | None = None        # IK用 URDF (CALIBRATION)
    wrist_frame: str | None = None


@dataclass
class ContestConfig:
    duration_sec: float = 300.0   # 本番は5分
    max_retries_per_bean: int = 2
    # 安全モード: 速度を少し犠牲にして成功率の信頼区間下限を稼ぐ設定。
    # ジャンプ率・力調整ステップ・運搬の穏やかさ・リリース余裕が連動する
    safe_mode: bool = False
    hand: HandConfig = field(default_factory=HandConfig)
    arm: ArmConfig = field(default_factory=ArmConfig)
    g1d: G1DConfig = field(default_factory=G1DConfig)
    camera: CameraConfig = field(default_factory=CameraConfig)


DEFAULT = ContestConfig()
