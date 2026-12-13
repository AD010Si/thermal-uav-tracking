"""INT8 post-training static quantisation of a YOLO ONNX model with ONNX Runtime.

Static quantisation runs the FP32 model on calibration images, records the range of
every activation tensor, and stores weights and activations as 8-bit integers with a
scale and zero point (QDQ format: QuantizeLinear/DequantizeLinear pairs that ORT
fuses into integer kernels).

Settings follow ORT's advice for x86 CPUs without VNNI: uint8 activations, int8
weights, reduce_range (7-bit weights, avoids overflow in the 16-bit accumulators).

    python scripts/quantize.py models/yolo11n_512x640.onnx --method minmax
    python scripts/quantize.py models/yolo11n_512x640.onnx --method percentile --per-channel --keep-head-fp32
"""
import argparse
import glob
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from thermaltrack.edge import OnnxDetector  # noqa: E402


class ImageReader:
    """Feeds preprocessed calibration images to the quantiser, one at a time."""

    def __init__(self, det, paths):
        self.det = det
        self.paths = iter(paths)

    def get_next(self):
        p = next(self.paths, None)
        if p is None:
            return None
        x, _, _ = self.det.preprocess(cv2.imread(p))
        return {self.det.input_name: x}


def head_nodes(model_path):
    """Nodes of the detection head that turn features into box coordinates.

    The last 1x1 conv of each box/class branch (cv2.*.2, cv3.*.2) and everything after
    them (distribution-focal-loss softmax, anchor offsets, stride scaling, concat) work
    in exact pixel units; 8-bit rounding there moves every box.
    """
    import onnx

    names = [n.name for n in onnx.load(model_path).graph.node]
    head = [n for n in names if n.startswith("/model.23/")]
    keep = [n for n in head if "/cv2." not in n and "/cv3." not in n]
    keep += [n for n in head if n.endswith(("2/Conv",)) and ("/cv2." in n or "/cv3." in n) and n.count("/") == 4]
    return keep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--images", default="data/hituav/images/train")
    ap.add_argument("--n", type=int, default=200, help="calibration images")
    ap.add_argument("--method", choices=["minmax", "entropy", "percentile"], default="minmax")
    ap.add_argument("--per-channel", action="store_true")
    ap.add_argument("--keep-head-fp32", action="store_true")
    ap.add_argument("--out")
    args = ap.parse_args()

    from onnxruntime.quantization import CalibrationMethod, QuantFormat, QuantType, quantize_static
    from onnxruntime.quantization.shape_inference import quant_pre_process

    stem = os.path.splitext(args.model)[0]
    tag = f"int8_{args.method}" + ("_pc" if args.per_channel else "") + ("_fp32head" if args.keep_head_fp32 else "")
    out = args.out or f"{stem}_{tag}.onnx"

    prep = stem + "_prep.onnx"  # shape inference + graph clean-up, recommended before quantising
    quant_pre_process(args.model, prep, skip_symbolic_shape=True)

    rng = np.random.default_rng(0)
    paths = sorted(glob.glob(os.path.join(args.images, "*.jpg")))
    paths = list(rng.choice(paths, size=min(args.n, len(paths)), replace=False))
    exclude = head_nodes(prep) if args.keep_head_fp32 else []

    quantize_static(
        prep, out, ImageReader(OnnxDetector(prep), paths),
        quant_format=QuantFormat.QDQ,
        activation_type=QuantType.QUInt8, weight_type=QuantType.QInt8, reduce_range=True,
        per_channel=args.per_channel,
        calibrate_method={"minmax": CalibrationMethod.MinMax, "entropy": CalibrationMethod.Entropy,
                          "percentile": CalibrationMethod.Percentile}[args.method],
        nodes_to_exclude=exclude,
        extra_options={"CalibMaxIntermediateOutputs": 20} if args.method != "minmax" else None,
    )
    os.remove(prep)
    print(f"wrote {out} ({os.path.getsize(out) / 2**20:.1f} MB), {len(paths)} calibration images, "
          f"{len(exclude)} head nodes kept in FP32")


if __name__ == "__main__":
    main()
