"""Synthetic drone-view scenes with known identities, to measure trackers exactly.

HIT-UAV's flight videos have no tracking labels, so MOTA/IDF1 cannot be computed on
them. This generator mimics what makes them hard:

- small objects (people ~10-20 px, vehicles ~25-60 px) moving slowly, at 7.5 fps;
- a moving camera: the whole scene drifts, the drift speed changes smoothly, and
  occasional sudden jumps (wind gusts, gimbal corrections) move it by ~15 px;
- an imperfect detector: box jitter, missed frames, low-confidence stretches
  (partial occlusion, thermal crossover) and false alarms, some of them persistent
  hot spots that move with the ground like real clutter.

The detector model is invented, so absolute scores are not comparable with real
benchmarks; it is for comparing trackers and settings with each other.
"""
import numpy as np

W, H = 640, 512


def make_scene(n_frames=300, n_objects=30, miss_rate=0.10, low_rate=0.15, fp_per_frame=3.0,
               n_hotspots=4, jitter=0.06, cam_speed=3.0, jerk_prob=0.05, jerk_px=15.0, seed=0):
    """Return (gt, dets, warps): gt rows [frame, id, x1, y1, x2, y2] (frames from 1),
    dets rows [frame, x1, y1, x2, y2, score, cls], and warps[f], the true 2x3 camera
    motion from frame f-1 to f (what a perfect CMC would estimate)."""
    rng = np.random.default_rng(seed)

    # camera offset: smooth random walk in velocity
    cam = np.zeros((n_frames + 1, 2))
    vel = rng.normal(0, cam_speed / 2, 2)
    for f in range(1, n_frames + 1):
        vel = np.clip(vel + rng.normal(0, 0.25, 2), -cam_speed, cam_speed)
        jump = rng.normal(0, jerk_px, 2) if rng.random() < jerk_prob else 0.0  # gust / gimbal jerk
        cam[f] = cam[f - 1] + vel + jump

    objs = []
    for k in range(n_objects):
        person = rng.random() < 0.6
        size = rng.uniform(9, 20, 2) if person else rng.uniform(22, 55, 2) * [1.0, 0.55]
        speed = rng.uniform(0.3, 1.5) if person else rng.uniform(1.0, 5.0)
        heading = rng.uniform(0, 2 * np.pi)
        birth = int(rng.integers(1, int(n_frames * 0.6)))
        life = int(rng.integers(60, n_frames))
        start = rng.uniform([40, 40], [W - 40, H - 40]) + cam[birth]  # ground coordinates
        objs.append(dict(id=k + 1, cls=0 if person else 1, size=size, birth=birth, death=birth + life,
                         pos=start, v=speed * np.array([np.cos(heading), np.sin(heading)])))
    spots = [dict(pos=rng.uniform([0, 0], [W, H]) + cam[1], size=rng.uniform(8, 16, 2),
                  p_on=rng.uniform(0.3, 0.8)) for _ in range(n_hotspots)]

    gt, dets = [], []
    low_left = {o["id"]: 0 for o in objs}
    for f in range(1, n_frames + 1):
        for o in objs:
            if not o["birth"] <= f < o["death"]:
                continue
            o["v"] = o["v"] + rng.normal(0, 0.05, 2)   # gentle turns
            o["pos"] = o["pos"] + o["v"]
            c = o["pos"] - cam[f]                    # image coordinates
            w, h = o["size"]
            box = np.array([c[0] - w / 2, c[1] - h / 2, c[0] + w / 2, c[1] + h / 2])
            if box[2] < 0 or box[3] < 0 or box[0] > W or box[1] > H:
                continue
            box = np.clip(box, 0, [W, H, W, H])
            if box[2] - box[0] < 3 or box[3] - box[1] < 3:
                continue
            gt.append([f, o["id"], *box])

            if low_left[o["id"]] == 0 and rng.random() < low_rate / 8:
                low_left[o["id"]] = int(rng.integers(3, 12))  # a low-confidence stretch
            if rng.random() < miss_rate:
                continue
            if low_left[o["id"]] > 0:
                low_left[o["id"]] -= 1
                score = rng.uniform(0.12, 0.45)
            else:
                score = np.clip(rng.normal(0.78, 0.1), 0.5, 0.97)
            bw, bh = box[2] - box[0], box[3] - box[1]
            noisy = box + rng.normal(0, jitter, 4) * [bw, bh, bw, bh]
            dets.append([f, *noisy, score, o["cls"]])

        for _ in range(rng.poisson(fp_per_frame)):  # scattered clutter, mostly low score
            c = rng.uniform([0, 0], [W, H])
            w, h = rng.uniform(6, 18, 2)
            dets.append([f, c[0] - w / 2, c[1] - h / 2, c[0] + w / 2, c[1] + h / 2,
                         min(rng.beta(2, 5) * 1.2, 0.9), 0])
        for s in spots:  # persistent hot spots fixed to the ground
            if rng.random() < s["p_on"]:
                c = s["pos"] - cam[f]
                w, h = s["size"]
                if 0 < c[0] < W and 0 < c[1] < H:
                    dets.append([f, c[0] - w / 2, c[1] - h / 2, c[0] + w / 2, c[1] + h / 2,
                                 rng.uniform(0.35, 0.7), 0])
    warps = np.tile(np.eye(2, 3), (n_frames + 1, 1, 1))
    warps[1:, :, 2] = -(cam[1:] - cam[:-1])  # image content moves opposite to the camera
    return np.array(gt).reshape(-1, 6), np.array(dets).reshape(-1, 7), warps


def run_tracker(tracker, dets, n_frames, warps=None):
    """Feed cached detections frame by frame; return rows [frame, id, x1, y1, x2, y2, score, cls].

    warps: optional per-frame 2x3 camera motion, indexed by frame number."""
    out = []
    for f in range(1, n_frames + 1):
        frame_dets = dets[dets[:, 0] == f][:, 1:7]
        res = tracker.update(frame_dets) if warps is None else tracker.update(frame_dets, warps[f])
        out += [[f, *r] for r in res]
    return np.array(out).reshape(-1, 8)
