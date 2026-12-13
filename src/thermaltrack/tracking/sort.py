"""SORT: Simple Online and Realtime Tracking (Bewley et al., 2016).

Every frame: predict each track with its Kalman filter, match confident detections
to the predictions by IoU with the Hungarian algorithm, update matched tracks, start
tracks from unmatched detections and drop tracks unseen for max_age frames.
A track is reported once it has min_hits consecutive matches.
"""
import numpy as np

from .cmc import warp_track
from .kalman import KalmanBoxFilter
from .track import TRACKED, Track, as_detections, iou_matrix, match, output


class Sort:
    def __init__(self, det_thresh=0.5, iou_thresh=0.3, max_age=3, min_hits=3, kf=None):
        self.det_thresh = det_thresh
        self.iou_thresh = iou_thresh
        self.max_age = max_age
        self.min_hits = min_hits
        self.kf = kf or KalmanBoxFilter()
        self.tracks = []
        self.frame = 0
        self._next_id = 1

    def update(self, dets, warp=None):
        """dets: (N, 6) [x1, y1, x2, y2, score, cls]. Returns (K, 7) [id, x1, y1, x2, y2, score, cls].

        warp: optional 2x3 camera motion from the previous frame (see cmc.py).
        """
        self.frame += 1
        dets = as_detections(dets)
        dets = dets[dets[:, 4] >= self.det_thresh]

        for t in self.tracks:
            t.predict()
            if warp is not None:
                warp_track(t, warp)
        pred = np.array([t.xyxy for t in self.tracks]).reshape(-1, 4)
        pairs, _, new = match(1 - iou_matrix(pred, dets[:, :4]), 1 - self.iou_thresh)
        for ti, di in pairs:
            self.tracks[ti].update(dets[di], self.frame)
        for di in new:
            self.tracks.append(Track(self._next_id, dets[di], self.frame, self.kf))
            self._next_id += 1

        self.tracks = [t for t in self.tracks if t.time_since_update <= self.max_age]
        shown = []
        for t in self.tracks:
            if t.hit_streak >= self.min_hits or self.frame <= self.min_hits:
                t.state = TRACKED
            if t.time_since_update == 0 and t.state == TRACKED:
                shown.append(t)
        return output(shown)
