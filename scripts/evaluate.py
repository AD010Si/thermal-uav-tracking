"""Error analysis on the HIT-UAV test split: mAP per class, per altitude band and day/night flag.

    python scripts/evaluate.py --weights runs/yolo11s/weights/best.pt --data data/hituav
Writes outputs/eval_<model>.csv and prints a markdown table.
"""
import argparse
import csv
import glob
import os
import sys
import tempfile

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from thermaltrack.hituav import CLASSES, parse_filename  # noqa: E402

BANDS = {"60-80 m": (60, 80), "90-110 m": (90, 110), "120-130 m": (120, 130)}


def subset_yaml(data_root, image_paths, tmpdir, tag):
    """Ultralytics accepts a .txt list of image paths as a split."""
    lst = os.path.join(tmpdir, f"{tag}.txt")
    with open(lst, "w") as f:
        f.write("\n".join(os.path.abspath(p) for p in image_paths) + "\n")
    yaml = os.path.join(tmpdir, f"{tag}.yaml")
    with open(yaml, "w") as f:
        f.write(f"path: {os.path.abspath(data_root)}\ntrain: {lst}\nval: {lst}\n")
        f.write("names:\n" + "".join(f"  {i}: {c}\n" for i, c in enumerate(CLASSES)))
    return yaml


def main():
    from ultralytics import YOLO

    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--data", default="data/hituav")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--device", default=None)
    args = ap.parse_args()

    model = YOLO(args.weights)
    test_imgs = sorted(glob.glob(os.path.join(args.data, "images", "test", "*.jpg")))
    groups = {"all": test_imgs}
    for band, (lo, hi) in BANDS.items():
        groups[band] = [p for p in test_imgs if lo <= parse_filename(p).altitude_m <= hi]
    for flag in (0, 1):
        groups[f"light flag {flag}"] = [p for p in test_imgs if parse_filename(p).light == flag]

    rows = []
    with tempfile.TemporaryDirectory() as tmp:
        for tag, imgs in groups.items():
            if not imgs:
                continue
            m = model.val(data=subset_yaml(args.data, imgs, tmp, tag.replace(" ", "_")), split="val",
                          imgsz=args.imgsz, device=args.device, plots=False, verbose=False)
            row = {"subset": tag, "images": len(imgs), "mAP50": m.box.map50, "mAP50-95": m.box.map}
            if tag == "all":
                for i, c in enumerate(m.box.ap_class_index):
                    rows.append({"subset": f"class: {CLASSES[int(c)]}", "images": len(imgs),
                                 "mAP50": m.box.ap50[i], "mAP50-95": m.box.ap[i]})
            rows.insert(0 if tag == "all" else len(rows), row)

    os.makedirs("outputs", exist_ok=True)
    out = f"outputs/eval_{os.path.basename(os.path.dirname(os.path.dirname(args.weights)))}.csv"
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    print("| Subset | Images | mAP@50 | mAP@50-95 |\n|---|---:|---:|---:|")
    for r in rows:
        print(f"| {r['subset']} | {r['images']} | {r['mAP50']:.3f} | {r['mAP50-95']:.3f} |")
    print(f"saved {out}")


if __name__ == "__main__":
    main()
