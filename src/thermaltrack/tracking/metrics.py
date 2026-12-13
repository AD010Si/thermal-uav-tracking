"""CLEAR-MOT (MOTA, ID switches) and IDF1, implemented from the definitions.

gt and hyp are (N, 6) arrays of rows [frame, id, x1, y1, x2, y2].

- MOTA = 1 - (FN + FP + IDSW) / num_gt              (Bernardin & Stiefelhagen, 2008)
  Per frame, a ground-truth object keeps its previous partner if they still overlap
  (IoU >= threshold); the rest are matched with the Hungarian algorithm. An ID switch
  is counted when an object is matched to a different track than the last time.
- IDF1 = 2 IDTP / (num_gt + num_hyp)                (Ristani et al., 2016)
  One global one-to-one mapping between ground-truth IDs and track IDs, chosen to
  maximise the number of frames in which mapped pairs overlap. Measures how long the
  tracker keeps the *same* ID on the *same* object, which MOTA barely does.
"""
from collections import defaultdict

import numpy as np

from .hungarian import linear_assignment
from .track import iou_matrix, match


def _by_frame(rows):
    out = defaultdict(lambda: (np.zeros(0, int), np.zeros((0, 4))))
    rows = np.asarray(rows, float).reshape(-1, 6)
    for f in np.unique(rows[:, 0]):
        r = rows[rows[:, 0] == f]
        out[int(f)] = (r[:, 1].astype(int), r[:, 2:6])
    return out


def evaluate(gt, hyp, iou_thresh=0.5):
    gt_f, hyp_f = _by_frame(gt), _by_frame(hyp)
    frames = sorted(set(gt_f) | set(hyp_f))
    gt_ids = np.unique(np.asarray(gt).reshape(-1, 6)[:, 1]).astype(int)
    hyp_ids = np.unique(np.asarray(hyp).reshape(-1, 6)[:, 1]).astype(int)
    gi = {g: i for i, g in enumerate(gt_ids)}
    hi = {h: i for i, h in enumerate(hyp_ids)}
    pair_frames = np.zeros((len(gt_ids), len(hyp_ids)))

    tp = fp = fn = idsw = 0
    last = {}          # gt id -> track id it was last matched to
    prev = {}          # matches of the previous frame
    for f in frames:
        g_ids, g_box = gt_f[f]
        h_ids, h_box = hyp_f[f]
        iou = iou_matrix(g_box, h_box)
        ok = iou >= iou_thresh
        for a, b in zip(*np.nonzero(ok)):
            pair_frames[gi[g_ids[a]], hi[h_ids[b]]] += 1

        matched, used_g, used_h = {}, set(), set()
        for a, g in enumerate(g_ids):  # keep last frame's correspondences when still valid
            h = prev.get(g)
            if h is not None and h in h_ids:
                b = int(np.nonzero(h_ids == h)[0][0])
                if ok[a, b] and b not in used_h:
                    matched[g] = h
                    used_g.add(a)
                    used_h.add(b)
        free_g = [a for a in range(len(g_ids)) if a not in used_g]
        free_h = [b for b in range(len(h_ids)) if b not in used_h]
        sub = 1 - iou[np.ix_(free_g, free_h)]
        pairs, _, _ = match(sub, 1 - iou_thresh)
        for a, b in pairs:
            g, h = g_ids[free_g[a]], h_ids[free_h[b]]
            if g in last and last[g] != h:
                idsw += 1
            matched[g] = h
        tp += len(matched)
        fn += len(g_ids) - len(matched)
        fp += len(h_ids) - len(matched)
        last.update(matched)
        prev = matched

    num_gt, num_hyp = tp + fn, tp + fp
    if pair_frames.size:
        r, c = linear_assignment(-pair_frames)
        idtp = pair_frames[r, c].sum()
    else:
        idtp = 0.0
    return {
        "MOTA": 1 - (fn + fp + idsw) / max(num_gt, 1),
        "IDF1": 2 * idtp / max(num_gt + num_hyp, 1),
        "IDSW": idsw, "FP": fp, "FN": fn,
        "recall": tp / max(num_gt, 1), "precision": tp / max(num_hyp, 1),
        "GT_tracks": len(gt_ids), "tracks": len(hyp_ids),
    }
