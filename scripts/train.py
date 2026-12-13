"""Fine-tune a YOLO detector on HIT-UAV.

    python scripts/train.py --data data/hituav/data.yaml --model yolo11s.pt --epochs 100
    python scripts/train.py --smoke     # 1 epoch on 16 images, CPU, just checks the pipeline
"""
import argparse
import os
import random
import shutil
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))


def make_smoke_subset(data_root, out_root, n=16, seed=0):
    """Tiny copy of the dataset (n train / n val images) for a fast CPU pipeline check."""
    rng = random.Random(seed)
    for split in ("train", "val"):
        imgs = sorted(os.listdir(os.path.join(data_root, "images", split)))
        for name in rng.sample(imgs, n):
            for kind, ext in (("images", os.path.splitext(name)[1]), ("labels", ".txt")):
                src = os.path.join(data_root, kind, split, os.path.splitext(name)[0] + ext)
                dst_dir = os.path.join(out_root, kind, split)
                os.makedirs(dst_dir, exist_ok=True)
                shutil.copy2(src, dst_dir)
    with open(os.path.join(data_root, "data.yaml")) as f:
        names = f.read().split("names:", 1)[1]
    yaml = os.path.join(out_root, "data.yaml")
    with open(yaml, "w") as f:
        f.write(f"path: {os.path.abspath(out_root)}\ntrain: images/train\nval: images/val\nnames:{names}")
    return yaml


def main():
    from ultralytics import YOLO

    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/hituav/data.yaml")
    ap.add_argument("--model", default="yolo11s.pt", help="pretrained COCO weights to fine-tune")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--device", default=None, help="0 for first GPU, cpu for CPU")
    ap.add_argument("--name", default=None)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    if args.smoke:
        args.data = make_smoke_subset(os.path.dirname(args.data), "data/smoke")
        args.model, args.epochs, args.imgsz, args.batch, args.device = "yolo11n.pt", 1, 320, 8, "cpu"

    model = YOLO(args.model)
    model.train(
        data=args.data, epochs=args.epochs, imgsz=args.imgsz, batch=args.batch, device=args.device,
        seed=0, deterministic=True, patience=25, project=os.path.abspath("runs"), name=args.name or os.path.splitext(args.model)[0],
        exist_ok=True, plots=True, workers=2 if args.smoke else 8,
        # thermal images are effectively single-channel: colour jitter only adds noise
        hsv_h=0.0, hsv_s=0.0,
    )
    if not args.smoke:
        metrics = model.val(data=args.data, split="test", imgsz=args.imgsz, plots=True,
                            project=os.path.abspath("runs"), name=(args.name or os.path.splitext(os.path.basename(args.model))[0]) + "_test", exist_ok=True)
        print(f"TEST  mAP50 {metrics.box.map50:.3f}  mAP50-95 {metrics.box.map:.3f}")


if __name__ == "__main__":
    main()
