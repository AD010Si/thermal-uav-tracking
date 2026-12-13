"""Recall and precision by object size on one split, for error analysis.

A prediction counts as a hit when it has the same class as an unmatched ground-truth
box and IoU >= --iou (greedy matching, highest confidence first). Box size is
sqrt(w*h) in pixels of the original 640x512 frame.

    python scripts/size_recall.py --weights runs/yolo11s/weights/best.pt --data data/hituav
"""
import argparse
import glob
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from thermaltrack.hituav import CLASSES  # noqa: E402

BUCKETS = [(0, 8, "<8 px"), (8, 16, "8-16 px"), (16, 32, "16-32 px"), (32, 1e9, ">=32 px")]


def iou_matrix(a, b):
    """Pairwise IoU between xyxy boxes a (N,4) and b (M,4)."""
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area = lambda r: (r[:, 2] - r[:, 0]) * (r[:, 3] - r[:, 1])  # noqa: E731
    return inter / (area(a)[:, None] + area(b)[None, :] - inter + 1e-9)


def load_gt(label_path, w, h):
    if not os.path.exists(label_path) or os.path.getsize(label_path) == 0:  # no objects in frame
        return np.zeros((0,), int), np.zeros((0, 4))
    rows = np.loadtxt(label_path, ndmin=2)
    if rows.size == 0:
        return np.zeros((0,), int), np.zeros((0, 4))
    cls = rows[:, 0].astype(int)
    cx, cy, bw, bh = rows[:, 1] * w, rows[:, 2] * h, rows[:, 3] * w, rows[:, 4] * h
    return cls, np.stack([cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2], 1)


def match(gt_cls, gt_box, p_cls, p_box, p_conf, iou_thr):
    """Return (gt_hit bool array, pred_hit bool array)."""
    gt_hit = np.zeros(len(gt_cls), bool)
    pred_hit = np.zeros(len(p_cls), bool)
    ious = iou_matrix(p_box, gt_box)
    for i in np.argsort(-p_conf):
        cand = np.where((gt_cls == p_cls[i]) & ~gt_hit & (ious[i] >= iou_thr))[0]
        if len(cand):
            j = cand[np.argmax(ious[i, cand])]
            gt_hit[j] = pred_hit[i] = True
    return gt_hit, pred_hit


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--data", default="data/hituav", help="converted dataset root")
    ap.add_argument("--split", default="test")
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--iou", type=float, default=0.5)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()

    from ultralytics import YOLO

    model = YOLO(args.weights)
    images = sorted(glob.glob(os.path.join(args.data, "images", args.split, "*.jpg")))
    rows, times = [], []
    n_fp = 0
    fp_cls = np.zeros(len(CLASSES), int)
    for k, path in enumerate(images):
        t0 = time.perf_counter()
        r = model.predict(path, imgsz=args.imgsz, conf=args.conf, device=args.device, verbose=False)[0]
        if k >= 5:  # skip warm-up
            times.append(time.perf_counter() - t0)
        h, w = r.orig_shape
        stem = os.path.splitext(os.path.basename(path))[0]
        gt_cls, gt_box = load_gt(os.path.join(args.data, "labels", args.split, stem + ".txt"), w, h)
        p_box = r.boxes.xyxy.cpu().numpy()
        p_cls = r.boxes.cls.cpu().numpy().astype(int)
        p_conf = r.boxes.conf.cpu().numpy()
        gt_hit, pred_hit = match(gt_cls, gt_box, p_cls, p_box, p_conf, args.iou)
        size = np.sqrt((gt_box[:, 2] - gt_box[:, 0]) * (gt_box[:, 3] - gt_box[:, 1]))
        rows += list(zip(gt_cls, size, gt_hit))
        n_fp += int((~pred_hit).sum())
        np.add.at(fp_cls, p_cls[~pred_hit], 1)

    cls = np.array([r[0] for r in rows])
    size = np.array([r[1] for r in rows])
    hit = np.array([r[2] for r in rows])
    name = os.path.basename(os.path.dirname(os.path.dirname(args.weights)))
    print(f"model={name} split={args.split} conf={args.conf} IoU>={args.iou} images={len(images)}")
    print(f"{'size':<10}{'class':<14}{'GT':>6}{'recall':>8}")
    for lo, hi, label in BUCKETS:
        m = (size >= lo) & (size < hi)
        print(f"{label:<10}{'all':<14}{m.sum():>6}{hit[m].mean() if m.any() else float('nan'):>8.3f}")
        for c, cname in enumerate(CLASSES):
            mc = m & (cls == c)
            if mc.sum() >= 20:
                print(f"{'':<10}{cname:<14}{mc.sum():>6}{hit[mc].mean():>8.3f}")
    tp = int(hit.sum())
    print(f"overall recall {tp / len(hit):.3f}  precision {tp / (tp + n_fp):.3f}  false positives {n_fp} "
          f"({', '.join(f'{c}: {n}' for c, n in zip(CLASSES, fp_cls))})")
    print(f"{args.device} latency incl. pre/post-processing: median {1000 * np.median(times):.1f} ms/image")


if __name__ == "__main__":
    main()
