"""ByteTrack (Zhang et al., ECCV 2022), re-implemented from the paper.

The idea: low-confidence detections are not all noise. An object that is partly
occluded, blurred or cooling down in a thermal image often still gets a box, just a
low-scoring one. ByteTrack therefore associates twice:

1. high-score detections  <->  all tracks (tracked + recently lost), IoU
2. low-score detections   <->  tracks still unmatched after step 1, stricter IoU

Low-score boxes only extend existing tracks; they never start new ones, so clutter
does not turn into tracks. Lost tracks are kept for `track_buffer` frames so an
object that is missed briefly gets its old ID back.
"""
import numpy as np

from .cmc import warp_track
from .kalman import KalmanBoxFilter
from .track import LOST, REMOVED, TENTATIVE, TRACKED, Track, as_detections, iou_matrix, match, output


class ByteTrack:
    def __init__(self, track_thresh=0.5, low_thresh=0.1, new_track_thresh=0.6, match_thresh=0.8,
                 second_match_thresh=0.5, unconfirmed_match_thresh=0.7, track_buffer=8,
                 fuse_score=True, kf=None):
        self.track_thresh = track_thresh
        self.low_thresh = low_thresh
        self.new_track_thresh = new_track_thresh
        self.match_thresh = match_thresh                      # max (1 - IoU) in step 1
        self.second_match_thresh = second_match_thresh        # max (1 - IoU) in step 2
        self.unconfirmed_match_thresh = unconfirmed_match_thresh
        self.track_buffer = track_buffer                      # frames a lost track is kept
        self.fuse_score = fuse_score
        self.kf = kf or KalmanBoxFilter()
        self.tracks = []
        self.frame = 0
        self._next_id = 1

    def _cost(self, tracks, dets, fuse):
        pred = np.array([t.xyxy for t in tracks]).reshape(-1, 4)
        iou = iou_matrix(pred, dets[:, :4])
        if fuse and len(dets):
            iou = iou * dets[None, :, 4]  # prefer confident boxes when IoUs tie
        return 1 - iou

    def update(self, dets, warp=None):
        """dets: (N, 6) [x1, y1, x2, y2, score, cls]. Returns (K, 7) [id, x1, y1, x2, y2, score, cls].

        warp: optional 2x3 camera motion from the previous frame (see cmc.py).
        """
        self.frame += 1
        dets = as_detections(dets)
        high = dets[dets[:, 4] >= self.track_thresh]
        low = dets[(dets[:, 4] >= self.low_thresh) & (dets[:, 4] < self.track_thresh)]

        confirmed = [t for t in self.tracks if t.state in (TRACKED, LOST)]
        unconfirmed = [t for t in self.tracks if t.state == TENTATIVE]
        for t in self.tracks:
            t.predict()
            if warp is not None:
                warp_track(t, warp)

        # step 1: high-score boxes vs tracked + lost tracks
        pairs, rest_t, rest_d = match(self._cost(confirmed, high, self.fuse_score), self.match_thresh)
        for ti, di in pairs:
            confirmed[ti].update(high[di], self.frame)
            confirmed[ti].state = TRACKED
        high = high[rest_d]

        # step 2: low-score boxes vs tracks that were being tracked until now (not long-lost ones)
        pool = [confirmed[i] for i in rest_t if confirmed[i].state == TRACKED]
        pairs, rest2, _ = match(self._cost(pool, low, False), self.second_match_thresh)
        for ti, di in pairs:
            pool[ti].update(low[di], self.frame)
        for ti in rest2:
            pool[ti].state = LOST

        # new tracks from the previous frame need a second high-score match to be confirmed
        pairs, rest_u, rest_d = match(self._cost(unconfirmed, high, self.fuse_score),
                                      self.unconfirmed_match_thresh)
        for ti, di in pairs:
            unconfirmed[ti].update(high[di], self.frame)
            unconfirmed[ti].state = TRACKED
        for ti in rest_u:
            unconfirmed[ti].state = REMOVED
        high = high[rest_d]

        for d in high[high[:, 4] >= self.new_track_thresh]:
            t = Track(self._next_id, d, self.frame, self.kf)
            if self.frame == 1:
                t.state = TRACKED
            self.tracks.append(t)
            self._next_id += 1

        for t in self.tracks:
            if t.state == LOST and self.frame - t.last_frame > self.track_buffer:
                t.state = REMOVED
        self.tracks = [t for t in self.tracks if t.state != REMOVED]
        return output([t for t in self.tracks if t.state == TRACKED and t.last_frame == self.frame])
