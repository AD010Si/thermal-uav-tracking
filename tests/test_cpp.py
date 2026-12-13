"""C++ port vs Python detector: identical boxes. Skipped unless cpp/build and a model exist."""
import os
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(__file__))
BINARY = os.path.join(ROOT, "cpp", "build", "thermal_detect")
MODEL = os.path.join(ROOT, "models", "yolo11n_512x640.onnx")
IMAGES = os.path.join(ROOT, "data", "hituav", "images", "test")


@pytest.mark.skipif(not (os.path.exists(BINARY) and os.path.exists(MODEL) and os.path.isdir(IMAGES)),
                    reason="needs cpp/build/thermal_detect, models/yolo11n_512x640.onnx and the test images")
def test_cpp_matches_python():
    pytest.importorskip("onnxruntime")
    sys.path.insert(0, os.path.join(ROOT, "scripts"))
    from check_cpp_parity import compare

    s = compare(MODEL, IMAGES, BINARY, conf=0.25, limit=40)
    assert s["py"] == s["cpp"] == s["paired"] > 0
    assert s["max_box_diff"] < 0.01 and s["max_score_diff"] < 1e-5
