import json

import pytest

from thermaltrack.hituav import coco_box_to_yolo, convert, format_label, load_split, parse_filename


def test_parse_filename():
    f = parse_filename("1_80_90_0_01343.jpg")
    assert (f.light, f.altitude_m, f.angle_deg, f.sequence, f.frame) == (1, 80, 90, 0, 1343)


def test_coco_box_to_yolo_matches_official_example():
    # val image 1_80_90_0_01343.jpg: COCO bbox [351, 160, 33, 23] -> official YOLO row
    xc, yc, w, h = coco_box_to_yolo([351, 160, 33, 23], 640, 512)
    assert (xc, yc, w, h) == pytest.approx((0.57421875, 0.3349609375, 0.0515625, 0.044921875))


def test_box_is_clipped_to_image():
    xc, yc, w, h = coco_box_to_yolo([-10, 500, 30, 30], 640, 512)
    assert w == pytest.approx(20 / 640) and h == pytest.approx(12 / 512)
    assert 0 <= xc - w / 2 and yc + h / 2 <= 1 + 1e-9


def test_degenerate_box_dropped():
    assert coco_box_to_yolo([700, 10, 5, 5], 640, 512) is None


def _fake_split(tmp_path, split):
    d = {
        "images": [{"id": 1, "filename": "0_60_30_0_00001.jpg", "width": 640, "height": 512}],
        "categories": [],
        "annotation": [
            {"id": 1, "image_id": 1, "category_id": 0, "bbox": [0, 0, 64, 51.2]},
            {"id": 2, "image_id": 1, "category_id": 4, "bbox": [10, 10, 5, 5]},  # DontCare
        ],
    }
    ann = tmp_path / "hit" / "normal_json" / "annotations"
    ann.mkdir(parents=True, exist_ok=True)
    (ann / f"{split}.json").write_text(json.dumps(d))
    img = tmp_path / "hit" / "normal_json" / split
    img.mkdir(parents=True, exist_ok=True)
    (img / "0_60_30_0_00001.jpg").write_bytes(b"fake")


def test_dontcare_dropped(tmp_path):
    _fake_split(tmp_path, "train")
    items = load_split(str(tmp_path / "hit" / "normal_json" / "annotations" / "train.json"))
    (_, _, objs), = items.values()
    assert [c for c, _ in objs] == [0]
    assert format_label(objs) == "0 0.050000 0.050000 0.100000 0.100000\n"


def test_convert_writes_yolo_layout(tmp_path):
    for s in ("train", "val", "test"):
        _fake_split(tmp_path, s)
    stats = convert(str(tmp_path / "hit"), str(tmp_path / "out"))
    assert stats["train"] == {"images": 1, "boxes": 1}
    assert (tmp_path / "out" / "labels" / "val" / "0_60_30_0_00001.txt").exists()
    assert "names:" in (tmp_path / "out" / "data.yaml").read_text()
