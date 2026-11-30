# 同梱URDF

- `g1_d.urdf` — Unitree G1-D 専用モデル。出典: 1720d8eaff/unitree-g1d-grasp
  (`laptop/ros_packages/g1_d_description/g1_d.urdf`)。
  腕関節名は g1d_arm.py の `_joint_names()` と全て一致することを確認済み
  (right/left_shoulder_pitch/roll/yaw, elbow, wrist_roll/pitch/yaw)。
  IK (pinocchio, 運動学のみ) の既定モデルとして g1d_arm が自動で使う。
  内蔵ハンドは簡易ハンドで Revo2 ではない点に注意。
- `revo2_right_hand.urdf` / `revo2_left_hand.urdf` — BrainCo Revo2 公式モデル。
  出典: BrainCoTech/revo2_description (v1.1.1)。
  先端開き幾何の検証用 (現行は経験定数 CLOSE_UNITS_PER_MM=52.5 に依存)。
  メッシュは `package://revo2_description/...` 参照で同梱していないため、
  描画・衝突用には元リポジトリの meshes が別途必要 (運動学解析は可)。
