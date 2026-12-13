"""Dataset statistics and figures for the README.

    python scripts/eda.py --data data/hituav --out docs/figures
"""
import argparse
import glob
import os
import sys
from collections import Counter

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from thermaltrack.hituav import CLASSES, SPLITS, parse_filename  # noqa: E402

W, H = 640, 512
BLUE, ORANGE, GREY = "#2F6DB5", "#E08A2E", "#8A8F98"


def load(data):
    rows = []  # split, class, w_px, h_px, altitude, light
    per_image = []
    for split in SPLITS:
        for p in glob.glob(os.path.join(data, "labels", split, "*.txt")):
            info = parse_filename(p)
            arr = np.loadtxt(p, ndmin=2) if os.path.getsize(p) else np.zeros((0, 5))
            per_image.append((split, len(arr), info.altitude_m, info.light))
            for c, _, _, w, h in arr:
                rows.append((split, int(c), w * W, h * H, info.altitude_m, info.light))
    return rows, per_image


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/hituav")
    ap.add_argument("--out", default="docs/figures")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    rows, per_image = load(args.data)
    cls = np.array([r[1] for r in rows])
    side = np.sqrt(np.array([r[2] * r[3] for r in rows]))
    alt = np.array([r[4] for r in rows])

    print("images per split:", dict(Counter(s for s, *_ in per_image)))
    print("boxes per class:", {CLASSES[k]: v for k, v in sorted(Counter(cls.tolist()).items())})
    print("first-field (light flag) counts:", dict(Counter(l for *_, l in per_image)))
    print(f"boxes/image: mean {np.mean([n for _, n, *_ in per_image]):.1f}, max {max(n for _, n, *_ in per_image)}")
    for lim in (16, 32):
        print(f"boxes with sqrt(area) < {lim}px: {np.mean(side < lim) * 100:.1f}%")
    print("median box side (px) by class:", {CLASSES[c]: round(float(np.median(side[cls == c])), 1) for c in range(len(CLASSES)) if (cls == c).any()})

    # 1) class balance
    fig, ax = plt.subplots(figsize=(6, 3.2))
    counts = [int((cls == c).sum()) for c in range(len(CLASSES))]
    ax.barh(CLASSES[::-1], counts[::-1], color=BLUE)
    for i, v in enumerate(counts[::-1]):
        ax.text(v, i, f" {v:,}", va="center", fontsize=9)
    ax.set_xlabel("boxes (all splits)")
    ax.set_title("Class balance: OtherVehicle is very rare")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(f"{args.out}/class_balance.png", dpi=150)

    # 2) object size
    fig, ax = plt.subplots(figsize=(6, 3.2))
    ax.hist(side, bins=np.arange(0, 100, 2), color=BLUE)
    ax.axvline(32, color=ORANGE, ls="--")
    ax.text(33, ax.get_ylim()[1] * 0.9, "COCO 'small' < 32 px", color=ORANGE, fontsize=9)
    ax.set_xlabel("box size, sqrt(w x h) in pixels (640x512 image)")
    ax.set_ylabel("boxes")
    ax.set_title("Most objects are tiny")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(f"{args.out}/box_size.png", dpi=150)

    # 3) size vs altitude
    fig, ax = plt.subplots(figsize=(6, 3.2))
    alts = sorted(set(alt.tolist()))
    for c, color in ((0, BLUE), (1, ORANGE)):
        med = [np.median(side[(alt == a) & (cls == c)]) for a in alts]
        ax.plot(alts, med, marker="o", color=color, label=CLASSES[c])
    ax.set_xlabel("flight altitude (m)")
    ax.set_ylabel("median box size (px)")
    ax.set_title("Objects shrink as the drone climbs")
    ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(f"{args.out}/size_vs_altitude.png", dpi=150)
    print(f"figures written to {args.out}/")


if __name__ == "__main__":
    main()
