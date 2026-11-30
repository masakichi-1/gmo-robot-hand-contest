# GMOロボットハンドコンテスト — スターターコード

炒り豆を1粒ずつ皿A→皿Bへ移す自律制御 (1.0倍) 用。遠隔操作は含まない。
ハンド: BrainCo Revo2 Touch (bc-stark-sdk, Python)
プラットフォーム: Unitree G1-D (両腕7自由度、Unitree SDK2/DDS)

## 構成 (src/)
- `config.py` — 設定一元管理。CALIBRATION印が実機で詰める値
- `hand_controller.py` — Revo2 Touch制御。触覚を見ながらピンチし、接触/保持/潰しを判定
- `arm_controller.py` — アーム側の受け口
- `g1d_arm.py` — G1-Dアーム制御。SDK2/DDS (rt/arm_sdk) で関節角送信、xyzはpinocchioのIKで変換
- `perception.py` — 豆検出 (実機カメラ版 / シミュレーション版)。孤立した豆から狙う
- `pick_and_place.py` — 豆1粒の状態遷移と失敗理由 (no_contact / dropped / crushed)
- `main_contest.py` — 制限時間ループ (本番300秒)
- `collect_data.py` / `train.py` — 試行データ収集と pinch パラメータ学習

## 実行
```bash
pip install -r requirements.txt
cd src
python main_contest.py --sim --duration 10   # 実機なし確認
python collect_data.py --episodes 200
python train.py
python main_contest.py                        # 実機 (アーム実装後)
```

## 実機までにやること
1. `config.py` の CALIBRATION値 (皿座標、カメラ変換、豆のHSV、触覚閾値) を実測で合わせる
2. G1-D実機で lowstate を読み、`g1d_arm.py` の関節インデックス (右腕22-28想定) が一致するか確認する
3. IK用のURDFを `G1DConfig.urdf_path` に設定する。ネットワークIFも実機に合わせる
4. 接続方式 (CAN FD / Modbus) を `HandConfig.protocol/port` に設定する
