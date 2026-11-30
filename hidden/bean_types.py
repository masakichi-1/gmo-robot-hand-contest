import sys
sys.path.insert(0, "/home/hatch/workspace/gmo-robot-hand-contest/src")
from benchmark_grasp import run

TYPES = {
    "炒り大豆 (現行)": None,
    "黒豆 大粒・つるつる": {"diam": (9.0, 13.0), "mu_tip": 0.30},
    "小豆 小粒・細長": {"diam": (4.5, 6.5), "mu_tip": 0.35,
        "shape": {"l": (1.15, 1.35), "w": (0.62, 0.75), "t": (0.70, 0.85)}},
    "ひよこ豆 大粒・ごつごつ": {"diam": (8.0, 12.5), "mu_tip": 0.45,
        "shape": {"l": (1.0, 1.1), "w": (0.85, 0.95), "t": (0.85, 0.95)}},
    "乾燥グリーンピース 球・低摩擦": {"diam": (6.0, 8.5), "mu_tip": 0.20, "roundness": 0.95,
        "shape": {"l": (1.0, 1.08), "w": (0.92, 1.0), "t": (0.92, 1.0)}},
    "コーヒー豆 平たい": {"diam": (7.0, 10.5), "mu_tip": 0.35,
        "shape": {"l": (1.1, 1.25), "w": (0.75, 0.85), "t": (0.45, 0.58)}},
}
for name, ov in TYPES.items():
    r = run(6000, 3, 2024, False, True, "tweezers", "jig", ov or {})
    n = r["n"]; c = r["counts"]
    print(f"{name:22s} 成功 {c.get('success',0)/n:7.3%}  サイクル {r['cycle_mean']:.2f}s  内訳 {dict(c)}")
