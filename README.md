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
- `tool_controller.py` — 道具 (ピンセット/箸) 経由の把持。実機ではバネ反力を差し引く
- `real_setup.py` — 実機起動の共通処理 (足りないキャリブレーションがあれば止める)
- `lab_tools.py` — ラボ用の確認・キャリブレーション道具 (lowstate / fk / jog / teach-plates / reach-check / hand-probe / tool-baseline / camera)
- `benchmark_*.py` — sim ベンチマーク (結果は BENCHMARK_RESULTS.md)
- `collect_data.py` / `train.py` — 【廃止】指ピンチ前提の旧データ収集・学習 (記録として残置)

## 実行
```bash
pip install -r requirements.txt
cd src
python main_contest.py --sim --duration 10   # 実機なし確認
python benchmark_grasp.py --tool tweezers --mount jig --noisy   # 把持ベンチ
python benchmark_detection.py --min-gap 28     # 検出ベンチ (重なり条件)
python -m pytest ../tests -q                   # テスト
python main_contest.py                         # 実機 (docs/calibration-procedure.md を済ませてから)
```

## 実機までにやること
手順は `docs/calibration-procedure.md`、当日の確認項目は `docs/lab-first-visit-checklist.md`。
実機モードは、次の設定が揃うまで起動を拒否する (道具を机や皿の縁にぶつけないため):
- `G1DConfig.tcp_offset_mm` — 手首→道具先端のオフセット
- 皿座標→ロボット基底座標の変換 (`lab_tools.py teach-plates` が `models/plate_calibration.json` を作る)
- `ArmConfig.plate_rim_height_mm` — 皿の縁の高さ (平皿なら 0)
