"""Convert HIT-UAV to YOLO format and check the result against the official YOLO labels.

    python scripts/prepare_data.py --hituav ~/datasets/HIT-UAV --out data/hituav
"""
import argparse
import glob
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from thermaltrack.hituav import SPLITS, convert  # noqa: E402


def read_labels(path):
    if not os.path.exists(path) or os.path.getsize(path) == 0:
        return np.zeros((0, 5))
    return np.loadtxt(path, ndmin=2)


def compare_with_official(out_root, hituav_root, tol=2e-3):
    """Match our labels to the dataset's own yolo_labels (DontCare rows removed from theirs)."""
    mismatched, checked = [], 0
    for split in SPLITS:
        for ours in sorted(glob.glob(os.path.join(out_root, "labels", split, "*.txt"))):
            theirs = os.path.join(hituav_root, "yolo_labels", split, os.path.basename(ours))
            if not os.path.exists(theirs):
                continue
            a = read_labels(ours)
            b = read_labels(theirs)
            b = b[b[:, 0] != 4] if len(b) else b
            checked += 1
            if a.shape != b.shape:
                mismatched.append(os.path.basename(ours))
                continue
            a, b = a[np.lexsort(a.T[::-1])], b[np.lexsort(b.T[::-1])]
            if not np.allclose(a, b, atol=tol):
                mismatched.append(os.path.basename(ours))
    return checked, mismatched


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hituav", default=os.path.expanduser("~/datasets/HIT-UAV"))
    ap.add_argument("--out", default="data/hituav")
    args = ap.parse_args()
    stats = convert(args.hituav, args.out)
    for split, s in stats.items():
        print(f"{split:5s}: {s['images']:5d} images  {s['boxes']:6d} boxes")
    checked, bad = compare_with_official(args.out, args.hituav)
    print(f"compared {checked} label files with official yolo_labels: {len(bad)} differ")
    if bad:
        print("first differences:", bad[:10])
    print(f"dataset config: {os.path.join(args.out, 'data.yaml')}")


if __name__ == "__main__":
    main()
