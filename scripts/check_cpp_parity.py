"""Check that the C++ detector (cpp/) returns the same boxes as the Python one.

Runs both on the same images with the same model and thresholds, then pairs boxes
per image (same class, IoU > 0.99) and reports what does not pair up.

    python scripts/check_cpp_parity.py --model models/yolo11n_512x640.onnx
"""
import argparse
import csv
import glob
import os
import subprocess
import sys
import tempfile
from collections import defaultdict

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from thermaltrack.edge import OnnxDetector  # noqa: E402
from thermaltrack.edge.metrics import box_iou  # noqa: E402


def compare(model, images, binary, conf=0.25, limit=None):
    images = sorted(glob.glob(os.path.join(images, "*.jpg")))[:limit]
    with tempfile.TemporaryDirectory() as tmp:
        img_dir = os.path.join(tmp, "imgs")
        os.makedirs(img_dir)
        for p in images:
            os.symlink(os.path.abspath(p), os.path.join(img_dir, os.path.basename(p)))
        out = os.path.join(tmp, "cpp.csv")
        subprocess.run([binary, model, img_dir, "--conf", str(conf), "--csv", out], check=True,
                       stdout=subprocess.DEVNULL)
        cpp = defaultdict(list)
        with open(out) as f:
            for r in csv.DictReader(f):
                cpp[r["source"]].append([float(r[k]) for k in ("x1", "y1", "x2", "y2", "score", "cls")])

    det = OnnxDetector(model)
    stats = dict(images=len(images), py=0, cpp=0, paired=0, max_box_diff=0.0, max_score_diff=0.0)
    for p in images:
        py = det(cv2.imread(p), conf=conf)
        cc = np.array(cpp.get(os.path.basename(p), []), np.float32).reshape(-1, 6)
        stats["py"] += len(py)
        stats["cpp"] += len(cc)
        if len(py) == 0 or len(cc) == 0:
            continue
        iou = box_iou(py[:, :4], cc[:, :4]) * (py[:, 5:6] == cc[None, :, 5])
        used = set()
        for i in range(len(py)):
            j = int(np.argmax(iou[i]))
            if iou[i, j] > 0.99 and j not in used:
                used.add(j)
                stats["paired"] += 1
                stats["max_box_diff"] = max(stats["max_box_diff"], float(np.abs(py[i, :4] - cc[j, :4]).max()))
                stats["max_score_diff"] = max(stats["max_score_diff"], float(abs(py[i, 4] - cc[j, 4])))
    return stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="models/yolo11n_512x640.onnx")
    ap.add_argument("--images", default="data/hituav/images/test")
    ap.add_argument("--binary", default="cpp/build/thermal_detect")
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--limit", type=int)
    args = ap.parse_args()
    s = compare(args.model, args.images, args.binary, args.conf, args.limit)
    print(f"{os.path.basename(args.model)}: {s['images']} images, Python {s['py']} boxes, C++ {s['cpp']} boxes, "
          f"{s['paired']} paired; max box difference {s['max_box_diff']:.4f} px, "
          f"max score difference {s['max_score_diff']:.2e}")
    ok = s["py"] == s["cpp"] == s["paired"]
    print("PARITY OK" if ok else "MISMATCH")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
