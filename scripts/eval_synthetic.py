"""Compare trackers on synthetic drone scenes with known identities (MOTA, IDF1, ID switches).

The "+ CMC" rows get the true camera motion: the best case for camera motion compensation.

    python scripts/eval_synthetic.py            # writes outputs/tracking_synthetic.csv
"""
import argparse
import csv
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from thermaltrack.tracking import ByteTrack, Sort  # noqa: E402
from thermaltrack.tracking.metrics import evaluate  # noqa: E402
from thermaltrack.tracking.synthetic import make_scene, run_tracker  # noqa: E402

# (factory, use camera motion?)
TRACKERS = {
    "SORT": (lambda: Sort(), False),
    "SORT + CMC": (lambda: Sort(), True),
    "ByteTrack (ours)": (lambda: ByteTrack(), False),
    "ByteTrack, no low-score stage": (lambda: ByteTrack(low_thresh=0.5), False),
    "ByteTrack + CMC": (lambda: ByteTrack(), True),
}
CONDITIONS = {
    "default": {},
    "static camera": {"cam_speed": 0.0, "jerk_prob": 0.0},
    "no camera jumps": {"jerk_prob": 0.0},
    "fast camera (6 px/frame)": {"cam_speed": 6.0},
    "more misses (25%)": {"miss_rate": 0.25},
    "long low-score stretches": {"low_rate": 0.4},
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--reference", action="store_true", help="also run Ultralytics' ByteTrack")
    ap.add_argument("--out", default="outputs/tracking_synthetic.csv")
    args = ap.parse_args()

    trackers = dict(TRACKERS)
    if args.reference:
        from thermaltrack.tracking.reference import UltralyticsByteTrack
        trackers["Ultralytics ByteTrack (defaults)"] = (lambda: UltralyticsByteTrack(), False)

    rows = []
    for cond, kw in CONDITIONS.items():
        scores = {name: [] for name in trackers}
        for seed in range(args.seeds):
            gt, dets, warps = make_scene(seed=seed, **kw)
            for name, (make, cmc) in trackers.items():
                r = evaluate(gt, run_tracker(make(), dets, 300, warps if cmc else None)[:, :6])
                scores[name].append([r["MOTA"], r["IDF1"], r["IDSW"], r["FP"], r["FN"]])
        print(f"\n{cond}  ({args.seeds} scenes)")
        print(f"  {'tracker':34s}{'MOTA':>7}{'IDF1':>7}{'IDSW':>7}{'FP':>7}{'FN':>7}")
        for name, s in scores.items():
            m = np.mean(s, 0)
            print(f"  {name:34s}{m[0]:7.3f}{m[1]:7.3f}{m[2]:7.1f}{m[3]:7.0f}{m[4]:7.0f}")
            rows.append([cond, name, *np.round(m, 4)])

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["condition", "tracker", "MOTA", "IDF1", "IDSW", "FP", "FN"])
        w.writerows(rows)
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
