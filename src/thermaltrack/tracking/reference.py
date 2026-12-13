"""Ultralytics' ByteTrack behind the same update() interface, as a reference implementation."""
from types import SimpleNamespace

import numpy as np

from .track import as_detections


class _Boxes:
    """The minimal Results-like object BYTETracker reads: conf, cls, xywh, boolean indexing."""

    def __init__(self, dets):
        self.d = dets

    @property
    def conf(self):
        return self.d[:, 4]

    @property
    def cls(self):
        return self.d[:, 5]

    @property
    def xywh(self):
        b = self.d[:, :4]
        return np.c_[(b[:, 0] + b[:, 2]) / 2, (b[:, 1] + b[:, 3]) / 2, b[:, 2] - b[:, 0], b[:, 3] - b[:, 1]]

    def __len__(self):
        return len(self.d)

    def __getitem__(self, idx):
        return _Boxes(self.d[idx])


class UltralyticsByteTrack:
    def __init__(self, track_high_thresh=0.25, track_low_thresh=0.1, new_track_thresh=0.25,
                 track_buffer=30, match_thresh=0.8, fuse_score=True):
        from ultralytics.trackers.byte_tracker import BYTETracker

        self.t = BYTETracker(SimpleNamespace(
            track_high_thresh=track_high_thresh, track_low_thresh=track_low_thresh,
            new_track_thresh=new_track_thresh, track_buffer=track_buffer,
            match_thresh=match_thresh, fuse_score=fuse_score))

    def update(self, dets):
        out = self.t.update(_Boxes(as_detections(dets)))
        if len(out) == 0:
            return np.zeros((0, 7))
        out = np.asarray(out)
        return np.c_[out[:, 4], out[:, :4], out[:, 5], out[:, 6]]
