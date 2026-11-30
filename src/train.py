"""【廃止】 collect_data.py (指ピンチ前提) の集計用。現行方針では使わない。

収集データから最適な pinch パラメータを学習する (最小構成).

(pinch_close_max, squeeze_delta) の組み合わせごとに成功率を集計し、
最良の組み合わせを models/learned_params.json に出す。
データが増えたらここを勾配ブースティング等に差し替える。
使い方: python train.py --data ../data/episodes.jsonl
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="../data/episodes.jsonl")
    ap.add_argument("--out", default="../models/learned_params.json")
    ap.add_argument("--min-trials", type=int, default=5)
    args = ap.parse_args()

    trials: dict[tuple, int] = defaultdict(int)
    wins: dict[tuple, int] = defaultdict(int)
    with open(args.data, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            key = (r["pinch_close_max"], r["squeeze_delta"])
            trials[key] += 1
            wins[key] += 1 if r["result"] == "success" else 0

    ranked = sorted(
        (
            (wins[k] / trials[k], trials[k], k)
            for k in trials
            if trials[k] >= args.min_trials
        ),
        reverse=True,
    )
    if not ranked:
        raise SystemExit("試行数が足りない組み合わせしかない。collect_data を増やして。")
    rate, n, (close_max, squeeze) = ranked[0]
    result = {
        "pinch_close_max": close_max,
        "squeeze_delta": squeeze,
        "success_rate": round(rate, 3),
        "trials": n,
        "ranking": [
            {"pinch_close_max": k[0], "squeeze_delta": k[1], "rate": round(r, 3), "n": t}
            for r, t, k in ranked
        ],
    }
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    print(f"最良: pinch_close_max={close_max} squeeze_delta={squeeze} "
          f"成功率 {rate:.1%} ({n}試行) -> {args.out}")


if __name__ == "__main__":
    main()
