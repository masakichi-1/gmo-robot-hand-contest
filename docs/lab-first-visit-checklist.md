# ラボ初回チェックリスト (2026-11-30 GitHub精査で追加, 2026-12-06 更新)

手順の詳細は `calibration-procedure.md`。括弧内は使う道具 (`src/lab_tools.py`)。

## 持ち物・事前準備
- [ ] リポジトリと依存 (`pip install -r requirements.txt`、Orin 上で `unitree_sdk2py` / `pinocchio` が import できるか)
- [ ] ノギス・定規 (TCP オフセット、皿の縁の高さ、豆の寸法)
- [ ] 本番と同じ皿・同じ豆 (30粒以上)・ピンセット・治具
- [ ] 皿に貼る位置合わせの印 (ホモグラフィ用の4点)

## ハンド (Revo2 Touch)
- [ ] USB-485変換ボードの有無と ttyUSB の列挙順 (左=ttyUSB0 / 右=ttyUSB1 前提の確認) (hand-probe)
- [ ] Hand Type 読み取り (Modbus レジスタ901) と `get_device_info` (HWタイプが Revo2 Touch = 11 か) (hand-probe)
- [ ] 触覚バリアント判別 (容量式 / 圧力式Modulus / ArrayPressure) と有効化の要否 (hand-probe)
- [ ] Python SDK の触覚返り値が5要素で並び [Thumb, Index, Middle, Ring, Pinky] か実地確認 (hand-probe で指を順に押す)
- [ ] 全指の `get_finger_settings` / `get_finger_max_position` (親指の実効レンジ裏付け)
- [ ] モータ電流・STALL状態の読み取り (潰し判定への電流併用)
- [ ] **豆を挟んだだけで親指/人差し指が STALL になるか** (なるなら `stall_counts_as_crush = False`)
- [ ] 搭載ファームウェア版数と DIP スイッチ位置 (.U = 485/CAN FD系か)
- [ ] **道具のバネ反力テーブル** (tool-baseline、豆なし) — 無いと空振りでも「接触」が立つ
- [ ] 豆が潰れる力と、保持に必要な力 (crush_threshold / grasp_force_target)

## アーム (G1-D)
- [ ] rt/lowstate で関節インデックス照合 (左腕15〜21 / 右腕22〜28、腰12〜14) (lowstate)
- [ ] rt/arm_sdk が使えるか。使えない場合は MotionSwitcher ReleaseMode + rt/lowcmd 500Hz が代替経路
- [ ] arm_sdk の重みランプ (起動1秒で0→1、終了1秒で1→0) で腕が跳ねないか
- [ ] arm_sdk 有効中、送っていない関節 (脚など) の挙動に変化がないか
- [ ] G1-D専用URDF (unitree-g1d-grasp の g1_d_description) と実機の一致確認 (fk の z と実測)
- [ ] 昇降カラム・腰の実際の値 → `ik_fixed_joints`
- [ ] ネットワークIF (eth0 前提) と Orin のアドレス (192.168.123.164 はチュートリアルで確認)
- [ ] 退避ポーズの教示 (`home_q_right/left`)

## キャリブレーション (実機起動に必須の3点に ★)
- [ ] ★ TCP オフセット `tcp_offset_mm` (3姿勢で同じ点 ±3mm) (fk)
- [ ] ★ 皿座標→基底座標 (teach-plates → `models/plate_calibration.json`)
- [ ] ★ 皿の縁の高さ `plate_rim_height_mm` (平皿でも 0 を明示)
- [ ] 届く範囲 (reach-check 全点 OK)
- [ ] 皿位置のカメラ実測、mm/px、ピクセル→mm変換 (ホモグラフィ) (camera)
- [ ] 豆のHSV範囲 (camera --roi)・触覚閾値の実測
- [ ] 本番豆の仕様 (銘柄・サイズ) 確認と実測 (measure_beans.py)
- [ ] カメラの位置: 把持失敗の直後 (ホームに戻らず再検出する) に手・道具が豆を隠さないか

## 通し運転
- [ ] speed_scale 0.3 で30秒 (縁越え・降下・リリースの高さを目視)
- [ ] speed_scale を段階的に上げる
- [ ] 両腕版: exclusive で確認 → 経路が干渉しなければ zones
- [ ] 主催者に確認: ハンド2台 (両腕) の可否、皿・豆の仕様、皿の配置が当日変わるか
