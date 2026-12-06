# 実機キャリブレーション手順 (2026-12-06 作成)

ラボ初回で実機を「安全に・正しい位置へ」動かせる状態にするための手順。
上から順に進める。各段の **合格条件** を満たさないうちは次へ進まない。
道具は `src/lab_tools.py` (`python lab_tools.py -h` で一覧)。
当日の確認項目のチェック表は `lab-first-visit-checklist.md`。

実機モード (`main_contest.py` / `main_contest_dual.py` の `--sim` なし) は、
次の3つが揃うまで **起動を拒否する** (道具を机・皿の縁にぶつけないため):

| 設定 | 作る手順 |
|---|---|
| `G1DConfig.tcp_offset_mm` | 手順 3 |
| `models/plate_calibration.json` (皿座標→基底座標) | 手順 5 |
| `ArmConfig.plate_rim_height_mm` | 手順 6 |

設定値は `src/config.py` の `CALIBRATION` 印の箇所に書く。
両腕版を使う場合は `dual/src/config.py` にも同じ値を入れ、`lab_tools.py` も
`dual/src/` から実行する (保存先は `dual/models/`)。

---

## 0. 安全の前提

- 初回は `G1DConfig.speed_scale = 0.3` (既定) のまま。関節速度上限は
  `max_joint_vel_rad_s = 1.0`。慣れるまで上げない
- 非常停止の位置と操作者を決めてから動かす
- `[アームが動く]` 道具 (jog / teach-plates / 本番) の前に、腕の周り
  (特に机・皿・もう片腕) に人と物がないこと

## 1. 関節インデックスの照合 `[読むだけ]`

```bash
python lab_tools.py lowstate --nic eth0
```
- 腕を1関節ずつ動かして (教示/ダンピングモードで手で)、変わる index を見る
- **合格条件**: 右腕 22〜28、左腕 15〜21 が肩p/r/y・肘・手首r/p/y の順に一致。
  index 12〜14 が腰 (違えば `G1DConfig.hold_extra_joints` を直す)
- `NIC` が違うと受信できない。Orin の IF 名を `ip a` で確認して
  `G1DConfig.network_interface` に入れる

## 2. URDF と昇降カラムの確認 `[読むだけ]`

同梱の `models/urdf/g1_d.urdf` には昇降カラム (`LZ_mt_Joint`, `LZ_it_Joint`)・
腰 (`Yaw_Joint`, `torso_Joint`) がある。実機のカラム高さと URDF の値が違うと、
IK の目標が全部その差だけずれる。
- 実機のカラム高さ/腰角を確認し、`G1DConfig.ik_fixed_joints` に入れる
  (例: `{"LZ_mt_Joint": 0.12}`)
- 手順 3 の後、`python lab_tools.py fk` の z と、先端の床からの実測高さ
  (+ロボット基底の高さ) が数 mm で合うことを確認

## 3. 道具先端オフセット (TCP) `tcp_offset_mm`

`right_wrist_yaw_joint` 原点から、ピンセット先端 (閉じた状態の先端中央) まで
の位置を **手首ジョイント座標系** で測る。URDF では手首 yaw ジョイントの x 軸が
手の伸びる方向 (指の付け根は x≈+78mm)。

1. 治具にピンセットを固定した状態で、手首 yaw 軸の中心から先端までを
   ノギス/定規で測る (x: 手の伸びる方向、y/z: 横ずれ)
2. `config.py` の `G1DConfig.tcp_offset_mm = (x, y, z)` に入れる
3. 検証: 腕を2〜3通りの姿勢にして `python lab_tools.py fk --repeat 1` を見ながら、
   先端を机上の同じ1点 (印) に当てる。表示される TCP 座標が
   姿勢によらず ±3mm 以内なら合格 (ずれる方向から offset を直す)

**合格条件**: 3姿勢で同じ点に当てた TCP 座標のばらつきが ±3mm 以内。

## 4. 届く範囲の当たり付け `[オフライン]`

皿をロボットのどこに置くかを決める前に、IK で届くかを机上で確かめる。
```bash
python lab_tools.py reach-check --side right --assume-base   # 変換前の当たり付け
```
`--assume-base` は皿座標=基底座標とみなすので、`config.py` の皿座標を
仮にロボット基底座標 (fk で見た、皿を置きたい位置) で書いて試す。
腕が伸び切る位置は届かない・精度が落ちるので、全点 OK になる位置に皿を置く。

## 5. 皿座標 → 基底座標の変換 `[アームが動く]`

カメラが返す座標 (皿座標) と IK が使う座標 (ロボット基底座標) を結ぶ。

1. 先にカメラのホモグラフィ (手順 7) を済ませ、`ArmConfig.source_plate_xyz` /
   `target_plate_xyz` を皿座標での皿中心 (z は皿の底面) にしておく
2. 実行:
   ```bash
   python lab_tools.py teach-plates --side right --step 5
   ```
   - `x+ / x- / y+ / y- / z+ / z-` で先端を動かす (基底座標、`s 1` で 1mm 刻み)
   - 元皿の中心の底面に先端が軽く触れたら `src`、先皿で `tgt`、`w` で保存
3. 保存時に「皿間距離 実測 / config」が表示される。10mm 以上違えば
   config の皿座標かホモグラフィが間違っている
4. 保存先 `models/plate_calibration.json` は実機起動時に自動で読まれる
5. 検証: `python lab_tools.py reach-check --side right` (変換込み) が全点 OK

**合格条件**: 皿間距離の差が 5mm 以内、reach-check 全点 OK。

## 6. 皿の縁の高さ `plate_rim_height_mm`

皿の底面から縁の上端までを測って `ArmConfig.plate_rim_height_mm` に入れる
(平皿でも 0 を明示)。皿間の移動は「縁 + `rim_clearance_margin_mm` (5mm)」
より上を通るようになる。sim では 1 粒あたり約 +0.2 秒 (縁 10〜20mm) かかる。

## 7. カメラ: ホモグラフィ・豆の色 `[読むだけ]`

1. 撮影して検出結果を確認:
   ```bash
   python lab_tools.py camera --out ../lab_frame.png
   ```
2. **mm/px**: 豆の写る大きさから `CameraConfig.mm_per_pixel` を合わせる
   (ピクセル閾値は全て 0.15mm/px 基準で自動換算されるので、この値だけ正しければよい)
3. **ホモグラフィ**: 皿の上の既知4点 (例: 皿に貼った印) の画像座標と皿座標を
   `homography_points_px` / `homography_points_mm` に入れる
4. **豆の色**: 豆1粒だけを囲む矩形で HSV を測り、`bean_hsv_low/high` を決める
   ```bash
   python lab_tools.py camera --roi x,y,w,h
   ```
   背景 (皿・机) を誤検出しないか、豆を全部拾うかを `lab_frame.png` で見る
5. 照明を本番に近づけて撮る (照明で HSV が変わる)
6. **重なり処理**: 豆を半分以上重ねて置いた画像も撮る。重なり処理
   (`CameraConfig.overlap_refine`, 既定 True) は上の豆の輪郭・影と色の段差で
   2粒を切り分けるが、実物の豆の模様・割れ目が偽の輪郭になると1粒を2粒に割る。
   重ならない置き方で誤検出が出るなら False にする (従来の処理に戻る。速度も
   1枚 40〜80ms → 10〜15ms)

**合格条件**: 皿に 20 粒置いた画像で漏れ・誤検出 0、`lab_frame.png` の円が豆に重なる。

## 8. ハンド: 接続・触覚 `[ハンドは動かない]`

```bash
python lab_tools.py hand-probe --side right
```
- `slave_id` (右 0x7F / 左 0x7E) と `touch_variant` (capacitive / pressure) を確認
- 警告 (`init_warnings`) が出たら SDK の版と照合
- 表示中に親指→人差し指→中指…の順に指先を押し、force の並びが
  [thumb, index, middle, ring, pinky] で変わることを確認
- 左右のポート (`port` / `left_port`) が逆なら入れ替える

## 9. 道具のバネ反力 (ベースライン) `[ハンドが動く]`

指は道具の腕を常に押しているので、触覚は豆に触れる前からバネ反力を拾う。
これを差し引かないと「接触」判定が空振りでも立つ。
```bash
python lab_tools.py tool-baseline --side right --tool tweezers --mount jig
```
- **豆を挟まずに** 実行。閉じ量ごとの反力が `models/tool_baseline.json` に入る
- 実機の ToolHand は起動時に自動で読み、触覚の読みから差し引く
- 道具を付け替えたら測り直す

**合格条件**: 保存後、空の道具で `hand-probe` 相当の読みが閉じ量によらず
接触閾値 (`touch_contact_threshold` = 30) 未満。

## 10. 触覚の閾値・潰し判定

1. 豆を1粒挟んで、力目標 (`grasp_force_target` 335 前後) で保持できるか、
   持ち上げて落ちないかを見る (力の単位は生値で、sim の換算 0.01N/単位は仮定)
2. 豆が潰れる力を数粒で測り、`crush_threshold` (道具側 450) を決める
3. STALL の挙動: 豆を挟んだだけで親指/人差し指が STALL になるなら
   `HandConfig.stall_counts_as_crush = False` にする (潰しの誤判定で豆を捨てる)

## 11. 低速の通し運転

1. `python main_contest.py --duration 30` (speed_scale 0.3 のまま)
2. 皿の縁を越える高さ、降下位置、リリース位置を目視で確認
3. 問題なければ `speed_scale` を 0.5 → 0.7 → 1.0 と上げる
4. 両腕版は `--interlock exclusive` (既定) で始め、両腕の経路が干渉
   しないことを確かめてから `--interlock zones` を試す

## 付録: 退避ポーズ

`G1DConfig.home_q_right / home_q_left` (関節角 rad) は、皿・机から離れ、
もう片腕とも当たらない姿勢を教示して入れる。`fk` で今の角度が表示される。
