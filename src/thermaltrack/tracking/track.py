"""Pieces shared by the trackers: IoU, matching, and one tracked object."""
from collections import Counter

import numpy as np

from .hungarian import linear_assignment
from .kalman import KalmanBoxFilter, cxcywh_to_xyxy, xyxy_to_cxcywh

TENTATIVE, TRACKED, LOST, REMOVED = "tentative", "tracked", "lost", "removed"


def iou_matrix(a, b):
    """Pairwise IoU between xyxy boxes a (N, 4) and b (M, 4)."""
    a = np.asarray(a, float).reshape(-1, 4)
    b = np.asarray(b, float).reshape(-1, 4)
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / (area_a[:, None] + area_b[None, :] - inter + 1e-9)


def match(cost, max_cost):
    """Hungarian matching, keeping only pairs with cost <= max_cost.

    Returns (pairs, unmatched_rows, unmatched_cols).
    """
    n, m = cost.shape
    if n == 0 or m == 0:
        return [], list(range(n)), list(range(m))
    rows, cols = linear_assignment(np.minimum(cost, max_cost + 1.0))
    pairs = [(r, c) for r, c in zip(rows, cols) if cost[r, c] <= max_cost]
    mr = {r for r, _ in pairs}
    mc = {c for _, c in pairs}
    return pairs, [r for r in range(n) if r not in mr], [c for c in range(m) if c not in mc]


class Track:
    """One object: a Kalman filter plus bookkeeping."""

    def __init__(self, track_id, det, frame, kf: KalmanBoxFilter):
        self.id = track_id
        self.kf = kf
        self.mean, self.cov = kf.initiate(xyxy_to_cxcywh(det[:4]))
        self.score = float(det[4])
        self.classes = Counter({int(det[5]): float(det[4])})
        self.state = TENTATIVE
        self.hits = 1             # total matched detections
        self.hit_streak = 1       # consecutive matched frames
        self.time_since_update = 0
        self.start_frame = self.last_frame = frame

    @property
    def xyxy(self):
        return cxcywh_to_xyxy(self.mean[:4])

    @property
    def cls(self):
        """Score-weighted class vote: stops one confused frame from flipping the label."""
        return self.classes.most_common(1)[0][0]

    def predict(self):
        if self.mean[2] + self.mean[6] <= 1:  # never let the box collapse
            self.mean[6] = 0
        if self.mean[3] + self.mean[7] <= 1:
            self.mean[7] = 0
        self.mean, self.cov = self.kf.predict(self.mean, self.cov)
        self.time_since_update += 1
        if self.time_since_update > 1:
            self.hit_streak = 0

    def update(self, det, frame):
        self.mean, self.cov = self.kf.update(self.mean, self.cov, xyxy_to_cxcywh(det[:4]))
        self.score = float(det[4])
        self.classes[int(det[5])] += float(det[4])
        self.hits += 1
        self.hit_streak += 1
        self.time_since_update = 0
        self.last_frame = frame


def as_detections(dets):
    """Accept an (N, 6) array [x1, y1, x2, y2, score, cls]; (N, 5) gets class 0."""
    dets = np.asarray(dets, float)
    if dets.size == 0:
        return np.zeros((0, 6))
    dets = dets.reshape(len(dets), -1)
    if dets.shape[1] == 5:
        dets = np.c_[dets, np.zeros(len(dets))]
    return dets


def output(tracks):
    """(K, 7) array [id, x1, y1, x2, y2, score, cls] for the given tracks."""
    if not tracks:
        return np.zeros((0, 7))
    return np.array([[t.id, *t.xyxy, t.score, t.cls] for t in tracks])
