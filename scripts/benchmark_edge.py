"""Accuracy and CPU latency of ONNX models, measured with our own pipeline.

Accuracy: mAP on the test split (conf 0.001, NMS IoU 0.7, multi-label, as in Ultralytics' val).
Latency: median per image over --n images after warm-up, split into pre-processing,
inference and post-processing (conf 0.25), at each thread count.

    python scripts/benchmark_edge.py models/yolo11n_512x640.onnx models/yolo11n_512x640_int8.onnx
"""
import argparse
import csv
import glob
import os
import sys
import time

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from thermaltrack.edge import OnnxDetector  # noqa: E402
from thermaltrack.edge.metrics import mean_average_precision, match_image  # noqa: E402
from thermaltrack.hituav import CLASSES  # noqa: E402


def load_labels(path, w, h):
    if not os.path.exists(path) or os.path.getsize(path) == 0:
        return np.zeros((0, 4)), np.zeros(0, int)
    r = np.loadtxt(path, ndmin=2)
    cx, cy, bw, bh = r[:, 1] * w, r[:, 2] * h, r[:, 3] * w, r[:, 4] * h
    return np.stack([cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2], 1), r[:, 0].astype(int)


def accuracy(det, images, label_dir):
    tps, confs, pcls, gcls = [], [], [], []
    for p in images:
        img = cv2.imread(p)
        h, w = img.shape[:2]
        gb, gc = load_labels(os.path.join(label_dir, os.path.splitext(os.path.basename(p))[0] + ".txt"), w, h)
        pred = det(img, conf=0.001, iou=0.7, multi_label=True)
        tps.append(match_image(pred, gb, gc))
        confs.append(pred[:, 4])
        pcls.append(pred[:, 5].astype(int))
        gcls.append(gc)
    ap = mean_average_precision(np.concatenate(tps), np.concatenate(confs), np.concatenate(pcls),
                                np.concatenate(gcls), len(CLASSES))
    return ap


def latency(det, images, n):
    imgs = [cv2.imread(p) for p in images[: n + 10]]
    t_pre, t_inf, t_post = [], [], []
    for k, img in enumerate(imgs):
        t0 = time.perf_counter()
        x, r, pad = det.preprocess(img)
        t1 = time.perf_counter()
        out = det.infer(x)
        t2 = time.perf_counter()
        det.postprocess(out, r, pad, img.shape[:2])
        t3 = time.perf_counter()
        if k >= 10:  # warm-up
            t_pre.append(t1 - t0)
            t_inf.append(t2 - t1)
            t_post.append(t3 - t2)
    return [1000 * float(np.median(t)) for t in (t_pre, t_inf, t_post)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("models", nargs="+")
    ap.add_argument("--data", default="data/hituav")
    ap.add_argument("--split", default="test")
    ap.add_argument("--threads", type=int, nargs="+", default=[1, 4])
    ap.add_argument("--n", type=int, default=100, help="images timed per setting")
    ap.add_argument("--no-accuracy", action="store_true")
    ap.add_argument("--out", default="outputs/edge_benchmark.csv")
    args = ap.parse_args()

    images = sorted(glob.glob(os.path.join(args.data, "images", args.split, "*.jpg")))
    label_dir = os.path.join(args.data, "labels", args.split)
    new = not os.path.exists(args.out) or os.path.getsize(args.out) == 0
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["model", "size_MB", "mAP50", "mAP50-95", *[f"AP50-95 {c}" for c in CLASSES],
                        "threads", "pre_ms", "infer_ms", "post_ms", "total_ms", "fps"])
        for path in args.models:
            size = os.path.getsize(path) / 2**20
            acc = [np.nan] * (2 + len(CLASSES))
            if not args.no_accuracy:
                a = accuracy(OnnxDetector(path), images, label_dir)
                acc = [np.nanmean(a[:, 0]), np.nanmean(a), *a.mean(1)]
                print(f"{os.path.basename(path)}: mAP50 {acc[0]:.4f}  mAP50-95 {acc[1]:.4f}  "
                      + "  ".join(f"{c} {v:.3f}" for c, v in zip(CLASSES, acc[2:])), flush=True)
            for t in args.threads:
                pre, inf, post = latency(OnnxDetector(path, threads=t), images, args.n)
                total = pre + inf + post
                print(f"  {t} thread(s): pre {pre:.1f} + infer {inf:.1f} + post {post:.1f} = {total:.1f} ms"
                      f"  ({1000 / total:.1f} FPS)", flush=True)
                w.writerow([os.path.basename(path), round(size, 2), *np.round(acc, 4), t,
                            round(pre, 2), round(inf, 2), round(post, 2), round(total, 2), round(1000 / total, 2)])
                f.flush()


if __name__ == "__main__":
    main()
