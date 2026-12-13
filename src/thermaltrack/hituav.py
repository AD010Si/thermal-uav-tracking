"""HIT-UAV (COCO-style JSON) -> YOLO txt labels.

HIT-UAV quirks handled here:
- the annotation list key is ``annotation`` (not COCO's ``annotations``);
- images use ``filename`` (not ``file_name``);
- category 4 is ``DontCare`` (ignore regions), which we drop.

YOLO label line: ``class x_center y_center width height``, all normalised to [0, 1].
"""
from __future__ import annotations

import json
import os
import shutil
from collections import defaultdict
from dataclasses import dataclass

CLASSES = ["Person", "Car", "Bicycle", "OtherVehicle"]  # HIT-UAV ids 0-3; id 4 = DontCare is dropped
DONTCARE_ID = 4
SPLITS = ("train", "val", "test")


@dataclass(frozen=True)
class FlightInfo:
    """Metadata encoded in a HIT-UAV filename, e.g. ``1_80_90_0_01343.jpg``."""

    light: int        # first field; day/night flag (see README for meaning)
    altitude_m: int
    angle_deg: int
    sequence: int
    frame: int


def parse_filename(name: str) -> FlightInfo:
    stem = os.path.splitext(os.path.basename(name))[0]
    a, b, c, d, e = stem.split("_")
    return FlightInfo(int(a), int(b), int(c), int(d), int(e))


def coco_box_to_yolo(bbox, img_w: int, img_h: int):
    """COCO [x_min, y_min, w, h] in pixels -> YOLO (xc, yc, w, h) normalised, clipped to the image."""
    x, y, w, h = map(float, bbox)
    x0, y0 = max(0.0, x), max(0.0, y)
    x1, y1 = min(float(img_w), x + w), min(float(img_h), y + h)
    w, h = x1 - x0, y1 - y0
    if w <= 0 or h <= 0:
        return None
    return ((x0 + w / 2) / img_w, (y0 + h / 2) / img_h, w / img_w, h / img_h)


def load_split(json_path: str):
    """Return {filename: (width, height, [(class_id, (xc, yc, w, h)), ...])} for one split."""
    with open(json_path) as f:
        d = json.load(f)
    anns = d.get("annotation", d.get("annotations", []))
    images = {im["id"]: im for im in d["images"]}
    out = {im.get("filename", im.get("file_name")): (im["width"], im["height"], []) for im in images.values()}
    for a in anns:
        if a["category_id"] == DONTCARE_ID:
            continue
        im = images[a["image_id"]]
        name = im.get("filename", im.get("file_name"))
        box = coco_box_to_yolo(a["bbox"], im["width"], im["height"])
        if box is not None:
            out[name][2].append((int(a["category_id"]), box))
    return out


def format_label(objects) -> str:
    return "".join(f"{c} {xc:.6f} {yc:.6f} {w:.6f} {h:.6f}\n" for c, (xc, yc, w, h) in objects)


def convert(hituav_root: str, out_root: str, copy_images: bool = True) -> dict:
    """Write an Ultralytics-style dataset: out_root/{images,labels}/{train,val,test} + data.yaml.

    Returns per-split counts {split: {"images": n, "boxes": n}}.
    """
    stats = defaultdict(dict)
    for split in SPLITS:
        items = load_split(os.path.join(hituav_root, "normal_json", "annotations", f"{split}.json"))
        img_dir, lab_dir = (os.path.join(out_root, k, split) for k in ("images", "labels"))
        os.makedirs(img_dir, exist_ok=True)
        os.makedirs(lab_dir, exist_ok=True)
        n_boxes = 0
        for name, (_, _, objects) in items.items():
            src = os.path.join(hituav_root, "normal_json", split, name)
            dst = os.path.join(img_dir, name)
            if copy_images and not os.path.exists(dst):
                shutil.copy2(src, dst)
            with open(os.path.join(lab_dir, os.path.splitext(name)[0] + ".txt"), "w") as f:
                f.write(format_label(objects))
            n_boxes += len(objects)
        stats[split] = {"images": len(items), "boxes": n_boxes}
    with open(os.path.join(out_root, "data.yaml"), "w") as f:
        f.write(f"path: {os.path.abspath(out_root)}\ntrain: images/train\nval: images/val\ntest: images/test\n")
        f.write("names:\n" + "".join(f"  {i}: {c}\n" for i, c in enumerate(CLASSES)))
    return dict(stats)
