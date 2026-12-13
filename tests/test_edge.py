import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")

from thermaltrack.edge import OnnxDetector, letterbox, nms  # noqa: E402
from thermaltrack.edge.metrics import average_precision, mean_average_precision, match_image  # noqa: E402


def test_letterbox_pads_without_resizing_when_width_fits():
    img = np.zeros((512, 640, 3), np.uint8)
    out, r, pad = letterbox(img, (640, 640))
    assert out.shape == (640, 640, 3) and r == 1 and pad == (0, 64)
    assert out[0, 0, 0] == 114 and out[64, 0, 0] == 0


def test_letterbox_scales_down():
    out, r, pad = letterbox(np.zeros((1024, 1280, 3), np.uint8), (512, 640))
    assert out.shape == (512, 640, 3) and r == 0.5 and pad == (0, 0)


def test_nms_suppresses_overlaps_only():
    boxes = np.array([[0, 0, 10, 10], [1, 1, 11, 11], [50, 50, 60, 60]], float)
    keep = nms(boxes, np.array([0.8, 0.9, 0.7]), 0.5)
    assert list(keep) == [1, 2]


def test_postprocess_maps_back_through_padding():
    out = np.zeros((1, 6, 3), np.float32)       # 4 box values + 2 classes, 3 anchors
    out[0, :, 0] = [100, 164, 20, 10, 0.1, 0.9]  # in 640x640 letterboxed input
    out[0, :, 1] = [300, 300, 10, 10, 0.05, 0.1]  # below threshold
    det = OnnxDetector.postprocess(out, 1.0, (0, 64), (512, 640), conf=0.25)
    assert det.shape == (1, 6)
    assert det[0, :4] == pytest.approx([90, 95, 110, 105])
    assert det[0, 4] == pytest.approx(0.9) and det[0, 5] == 1


def test_multi_label_keeps_every_class_above_threshold():
    out = np.zeros((1, 6, 1), np.float32)
    out[0, :, 0] = [50, 50, 10, 10, 0.6, 0.5]
    assert len(OnnxDetector.postprocess(out, 1.0, (0, 0), (100, 100), conf=0.3)) == 1
    assert len(OnnxDetector.postprocess(out, 1.0, (0, 0), (100, 100), conf=0.3, multi_label=True)) == 2


def test_match_image_gives_object_to_most_confident_prediction():
    gt = np.array([[0, 0, 10, 10]], float)
    pred = np.array([[0, 0, 10, 12, 0.9, 0],    # IoU 0.83, confident
                     [0, 0, 10, 10, 0.5, 0]])   # IoU 1.0, less confident
    tp = match_image(pred, gt, np.array([0]))
    assert tp[0, 0] and not tp[1, 0]


def test_average_precision():
    # a perfect detector scores 0.995, not 1: the curve is closed with precision 0 at recall 1 and the
    # last trapezoid of the 101-point grid averages the two. Ultralytics' AP has the same ceiling.
    assert average_precision(np.array([0.5, 1.0]), np.array([1.0, 1.0])) == pytest.approx(0.995)
    # a false positive ranked above the only true positive halves precision
    tp = np.array([[False] * 10, [True] * 10])
    ap = mean_average_precision(tp, np.array([0.9, 0.8]), np.array([0, 0]), np.array([0]), 1)
    assert ap[0, 0] == pytest.approx(0.5, abs=0.01)
