"""Detection mAP written from scratch (COCO-style, 101-point interpolation).

For each IoU threshold 0.50, 0.55, ..., 0.95 every prediction is marked true positive
or not (one ground-truth box can satisfy at most one prediction, most confident first).
Per class, predictions are sorted by confidence; the running precision and recall
give the precision-recall curve, whose monotone envelope is integrated over recall.
mAP@50 is the mean over classes at IoU 0.5; mAP@50-95 averages all ten thresholds.
"""
import numpy as np

IOU_THRESHOLDS = np.linspace(0.5, 0.95, 10)


def box_iou(a, b):
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area = lambda r: (r[:, 2] - r[:, 0]) * (r[:, 3] - r[:, 1])  # noqa: E731
    return inter / (area(a)[:, None] + area(b)[None, :] - inter + 1e-9)


def match_image(pred, gt_boxes, gt_cls):
    """pred (P, 6) [x1, y1, x2, y2, score, cls]. Returns (P, 10) bool true-positive matrix.

    COCO rule: predictions are visited in order of confidence, and each takes the
    unmatched ground-truth box of its class with the highest IoU (if >= threshold).
    Matching by IoU alone instead can hand an object to a weaker duplicate and turn a
    confident correct box into a false positive, which costs several mAP points.
    """
    tp = np.zeros((len(pred), len(IOU_THRESHOLDS)), bool)
    if len(pred) == 0 or len(gt_boxes) == 0:
        return tp
    iou = box_iou(pred[:, :4], gt_boxes) * (pred[:, 5:6] == gt_cls[None, :])
    order = np.argsort(-pred[:, 4], kind="stable")
    for k, t in enumerate(IOU_THRESHOLDS):
        taken = np.zeros(len(gt_boxes), bool)
        for i in order:
            cand = np.where(~taken & (iou[i] >= t), iou[i], -1.0)
            j = int(np.argmax(cand))
            if cand[j] >= t:
                taken[j] = True
                tp[i, k] = True
    return tp


def average_precision(recall, precision):
    mrec = np.r_[0.0, recall, 1.0]
    mpre = np.r_[1.0, precision, 0.0]
    mpre = np.flip(np.maximum.accumulate(np.flip(mpre)))  # precision envelope
    x = np.linspace(0, 1, 101)
    y = np.interp(x, mrec, mpre)
    return float(np.sum((y[1:] + y[:-1]) / 2 * np.diff(x)))  # trapezoid rule


def mean_average_precision(tp, conf, pred_cls, gt_cls, n_classes):
    """Returns (ap (n_classes, 10), classes present). NaN rows for classes without ground truth."""
    ap = np.full((n_classes, len(IOU_THRESHOLDS)), np.nan)
    order = np.argsort(-conf)
    tp, conf, pred_cls = tp[order], conf[order], pred_cls[order]
    for c in range(n_classes):
        n_gt = int((gt_cls == c).sum())
        if n_gt == 0:
            continue
        m = pred_cls == c
        if not m.any():
            ap[c] = 0.0
            continue
        tpc = np.cumsum(tp[m], 0)
        fpc = np.cumsum(~tp[m], 0)
        recall = tpc / n_gt
        precision = tpc / (tpc + fpc)
        for k in range(len(IOU_THRESHOLDS)):
            ap[c, k] = average_precision(recall[:, k], precision[:, k])
    return ap
