"""
Compare two k-fold runs on the same windows (out-of-fold predictions).

  python scripts/compare_runs.py E1_kfold_baseline E2_relabel_still

Splits windows into: moving windows of action clips, windows of 'ready'
clips, and still windows (< 0.15 m) inside action clips, and prints each
run's accuracy on each subset against that run's own labels.
"""
import sys
from pathlib import Path

import pandas as pd

RES = Path(__file__).resolve().parent.parent / "results"
STILL = 0.15

a_name, b_name = sys.argv[1], sys.argv[2]
a = pd.read_csv(RES / a_name / "oof_predictions.csv")
b = pd.read_csv(RES / b_name / "oof_predictions.csv")
m = a.merge(b, on=["seed", "clip", "folder", "window"], suffixes=("_a", "_b"))
m["still"] = m["motion_m_a"] < STILL
action = m["folder"] != "ready"


def acc(d, s):
    return (d[f"pred_{s}"] == d[f"true_{s}"]).mean()


print(f"{'subset':<40}{'n':>6}{a_name:>22}{b_name:>22}")
for name, sel in [("moving windows of action clips", ~m["still"] & action),
                  ("windows of 'ready' clips", ~action),
                  ("still windows inside action clips", m["still"] & action),
                  ("all", m["seed"] >= 0)]:
    d = m[sel]
    print(f"{name:<40}{len(d):>6}{acc(d, 'a'):>22.3f}{acc(d, 'b'):>22.3f}")

print("\nper class (moving windows of action clips / all windows of ready clips)")
for cls in sorted(m["folder"].unique()):
    d = m[m["folder"] == cls] if cls == "ready" else m[(m["folder"] == cls) & ~m["still"]]
    print(f"  {cls:<12}{len(d):>6}{acc(d, 'a'):>10.3f}{acc(d, 'b'):>10.3f}")

d = m[m["still"] & action]
print("\npredictions on still windows inside action clips")
print(f"  {a_name}: {d['pred_a'].value_counts().to_dict()}")
print(f"  {b_name}: {d['pred_b'].value_counts().to_dict()}")
