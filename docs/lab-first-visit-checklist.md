# ラボ初回チェックリスト (2026-11-30 GitHub精査で追加)

## ハンド (Revo2 Touch)
- [ ] USB-485変換ボードの有無と ttyUSB の列挙順 (左=ttyUSB0 / 右=ttyUSB1 前提の確認)
- [ ] Hand Type 読み取り (Modbus レジスタ901) と `get_device_info` (HWタイプが Revo2 Touch = 11 か)
- [ ] 触覚バリアント判別 (容量式 / 圧力式Modulus / ArrayPressure) と有効化の要否
- [ ] Python SDK の触覚返り値が5要素で並び [Thumb, Index, Middle, Ring, Pinky] か実地確認
- [ ] 全指の `get_finger_settings` / `get_finger_max_position` (親指の実効レンジ裏付け)
- [ ] モータ電流・STALL状態の読み取り (潰し判定への電流併用)
- [ ] 搭載ファームウェア版数と DIP スイッチ位置 (.U = 485/CAN FD系か)

## アーム (G1-D)
- [ ] rt/lowstate で関節インデックス照合 (左腕15〜21 / 右腕22〜28、外部実機コードと一致済みだが実機未確認)
- [ ] rt/arm_sdk が使えるか。使えない場合は MotionSwitcher ReleaseMode + rt/lowcmd 500Hz が代替経路
- [ ] G1-D専用URDF (unitree-g1d-grasp の g1_d_description) と実機の一致確認
- [ ] ネットワークIF (eth0 前提) と Orin のアドレス (192.168.123.164 はチュートリアルで確認)

## キャリブレーション
- [ ] 皿位置のカメラ実測、ピクセル→mm変換 (ホモグラフィ)
- [ ] 豆のHSV範囲・触覚閾値の実測、本番豆の仕様 (銘柄・サイズ) 確認と実測 (measure_beans.py)
