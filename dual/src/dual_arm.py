"""両腕パイプライン: 2本のアームでサイクルの区間を重ねる.

区間 (pick_and_place の4分割):
  approach  皿A上空への移動        … ロック不要 (ゾーン外の移動)
  grasp     降下+ピンチ+保持確認   … 元皿ゾーン (同時に1本)
  transport 皿Bへの運搬            … ロック不要
  release   リリース               … 先皿ゾーン (同時に1本)

片腕が transport している間に、もう片腕が approach+grasp できる。
律速は max(grasp, release, 各腕のサイクル合計/2)。grasp は約0.2秒、
release は約0.1秒なので、実質の律速は各腕の合計 (約0.94秒) / 2。

前提・未検証事項:
  - ハンドが2台要る (Revo2 Touch ×2)。ルール上の可否は主催者確認が要る
    (LP のルール欄に「ハンド1つだけ」とは書かれていない)
  - approach 中のアームが grasp 中のアームの上空 (ホバー高) を通る
    ことは干渉しない前提。実機では皿の担当半分を分ける等の対策が要る
  - ゾーン間の経路同士の干渉はモデル化していない (ロックのみ)
  - G1-D の両腕は同じ arm_sdk トピックで同時に送れる (関節マップは両腕分ある)

simulate_pipeline は離散イベントシミュレーションで、各区間の所要時間と
成否は実コード (PickAndPlace の4区間) の実測サンプルをそのまま使う。
benchmark_dual.py が呼び出す。
"""
from __future__ import annotations


def simulate_pipeline(samples: list[tuple], exclusive: bool = False) -> dict:
    """フェーズサンプル列から両腕パイプラインの makespan を計算する。

    samples: [(approach秒, grasp秒, transport秒, release秒, 成功か)]。
    失敗した区間以降は 0。旧形式 (pick秒, place秒, 成功か) も受け付ける
    (approach=0, grasp=pick, transport+release=place として扱う)。
    exclusive=True は作業空間に1本しか入れない運用 (全区間が直列)。
    """
    arm_free = [0.0, 0.0]
    src_free = 0.0    # grasp ゾーンが空く時刻
    tgt_free = 0.0    # release ゾーンが空く時刻
    makespan = 0.0
    ok = 0
    grasp_busy = 0.0
    release_busy = 0.0
    for s in samples:
        if len(s) == 3:
            ap, gr, tr, rel, success = 0.0, s[0], s[1], 0.0, s[2]
        else:
            ap, gr, tr, rel, success = s
        a = 0 if arm_free[0] <= arm_free[1] else 1
        if exclusive:
            # 前の腕が作業を終えるまで入れない (approach もロック内)
            start = max(arm_free)
            end = start + ap + gr + tr + rel
            arm_free[a] = end
            grasp_busy += gr
            release_busy += rel
            makespan = max(makespan, end)
            ok += 1 if success else 0
            continue
        t = arm_free[a] + ap                    # approach (ロックなし)
        g_start = max(t, src_free)              # grasp (元皿ゾーン)
        g_end = g_start + gr
        src_free = g_end
        grasp_busy += gr
        if tr > 0 or rel > 0:
            r_start = max(g_end + tr, tgt_free)  # transport → release (先皿ゾーン)
            r_end = r_start + rel
            tgt_free = r_end
            release_busy += rel
            arm_free[a] = r_end
        else:
            arm_free[a] = g_end
        makespan = max(makespan, arm_free[a])
        ok += 1 if success else 0
    n = len(samples)
    single = sum(sum(s[:-1]) if len(s) == 5 else s[0] + s[1] for s in samples)
    return {
        "n": n,
        "success": ok,
        "makespan_sec": makespan,
        "sec_per_bean": makespan / n if n else 0.0,
        "beans_per_300s": 300.0 * ok / makespan if makespan else 0.0,
        "single_arm_sec_per_bean": single / n if n else 0.0,
        "bottleneck": "grasp" if grasp_busy >= release_busy else "release",
    }
