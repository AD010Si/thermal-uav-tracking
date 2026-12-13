"""YOLO11 inference with ONNX Runtime only: no PyTorch, no Ultralytics at run time.

The exported graph takes a (1, 3, H, W) RGB float image in [0, 1] and returns
(1, 4 + C, N): for each of N anchor points (one per cell of the 8, 16 and 32 px
grids), a box (cx, cy, w, h) in input pixels and C class scores (already sigmoided).
Everything after that (confidence filter, NMS, mapping back to the original image)
happens here, in NumPy, so it can be ported line by line to C++.
"""
import os

import cv2
import numpy as np


def letterbox(img, shape, pad_value=114):
    """Resize keeping aspect ratio, then pad to shape (H, W). Returns (image, scale, (pad_x, pad_y))."""
    h, w = img.shape[:2]
    H, W = shape
    r = min(H / h, W / w)
    nh, nw = round(h * r), round(w * r)
    if (nh, nw) != (h, w):
        img = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    top, left = (H - nh) // 2, (W - nw) // 2
    if (nh, nw) != (H, W):
        img = cv2.copyMakeBorder(img, top, H - nh - top, left, W - nw - left, cv2.BORDER_CONSTANT,
                                 value=(pad_value,) * 3)
    return img, r, (left, top)


def nms(boxes, scores, iou_thresh):
    """Greedy non-maximum suppression. boxes (N, 4) xyxy. Returns kept indices, best first."""
    order = np.argsort(-scores, kind="stable")  # ties: lowest anchor index first, as in the C++ port
    areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    keep = []
    while order.size:
        i = order[0]
        keep.append(i)
        rest = order[1:]
        xx1 = np.maximum(boxes[i, 0], boxes[rest, 0])
        yy1 = np.maximum(boxes[i, 1], boxes[rest, 1])
        xx2 = np.minimum(boxes[i, 2], boxes[rest, 2])
        yy2 = np.minimum(boxes[i, 3], boxes[rest, 3])
        inter = np.clip(xx2 - xx1, 0, None) * np.clip(yy2 - yy1, 0, None)
        iou = inter / (areas[i] + areas[rest] - inter + 1e-9)
        order = rest[iou <= iou_thresh]
    return np.array(keep, dtype=int)


class OnnxDetector:
    def __init__(self, path, threads=None, providers=None):
        import onnxruntime as ort

        opts = ort.SessionOptions()
        if threads:
            opts.intra_op_num_threads = threads
            opts.inter_op_num_threads = 1
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.session = ort.InferenceSession(path, opts, providers=providers or ["CPUExecutionProvider"])
        inp = self.session.get_inputs()[0]
        self.input_name = inp.name
        self.input_shape = tuple(inp.shape[2:])  # (H, W)
        self.name = os.path.basename(path)

    def preprocess(self, img_bgr):
        img, r, pad = letterbox(img_bgr, self.input_shape)
        x = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).transpose(2, 0, 1)[None].astype(np.float32) / 255.0
        return np.ascontiguousarray(x), r, pad

    def infer(self, x):
        return self.session.run(None, {self.input_name: x})[0]

    @staticmethod
    def postprocess(out, r, pad, orig_shape, conf=0.25, iou=0.7, max_det=300, max_nms=30000, multi_label=False):
        """Raw output (1, 4 + C, N) -> (K, 6) [x1, y1, x2, y2, score, cls] in original pixels.

        multi_label: let one anchor produce a box for every class above conf (used for mAP,
        as Ultralytics' val does), instead of only its best class (used for deployment).
        """
        p = out[0].T                               # (N, 4 + C)
        scores_all = p[:, 4:]
        if multi_label:
            i, cls = np.nonzero(scores_all > conf)
            p, score = p[i], scores_all[i, cls]
        else:
            cls = scores_all.argmax(1)
            score = scores_all[np.arange(len(p)), cls]
            m = score > conf
            p, cls, score = p[m], cls[m], score[m]
        if len(score) == 0:
            return np.zeros((0, 6), np.float32)
        if len(score) > max_nms:
            top = np.argsort(-score)[:max_nms]
            p, cls, score = p[top], cls[top], score[top]
        cx, cy, w, h = p[:, 0], p[:, 1], p[:, 2], p[:, 3]
        boxes = np.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], 1)
        # class-aware NMS in one call: shift each class into its own region of the plane
        keep = nms(boxes + cls[:, None] * 4096.0, score, iou)[:max_det]
        boxes, score, cls = boxes[keep], score[keep], cls[keep]
        boxes = (boxes - [pad[0], pad[1], pad[0], pad[1]]) / r
        boxes = np.clip(boxes, 0, [orig_shape[1], orig_shape[0], orig_shape[1], orig_shape[0]])
        return np.c_[boxes, score, cls].astype(np.float32)

    def __call__(self, img_bgr, conf=0.25, iou=0.7, max_det=300, multi_label=False):
        x, r, pad = self.preprocess(img_bgr)
        return self.postprocess(self.infer(x), r, pad, img_bgr.shape[:2], conf, iou, max_det,
                                multi_label=multi_label)
