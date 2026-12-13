"""Track objects in the HIT-UAV flight videos from cached detections (scripts/detect_video.py).

The videos have no tracking labels, so this reports proxies instead of MOTA:
- tracks: IDs created (fewer is better for the same scene, if coverage holds)
- short: tracks living under 1 s (8 frames): flicker, clutter or broken tracks
- mid-births: tracks born away from the image border after the first second. With
  a moving camera, real objects enter from the border, so a track starting in the
  middle of the frame is usually an object that lost its ID (or late-detected clutter).
- boxes/frame: how many objects are reported per frame

    python scripts/track_video.py                               # all trackers, all videos
    python scripts/track_video.py --render 60m-40_3 --tracker bytetrack --gif docs/figures/m3_demo.gif
"""
import argparse
import glob
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from thermaltrack.hituav import CLASSES  # noqa: E402
from thermaltrack.tracking import ByteTrack, Sort  # noqa: E402
from thermaltrack.tracking.synthetic import run_tracker  # noqa: E402

W, H, FPS = 640, 512, 7.5
# name: (factory, use camera motion compensation?)
TRACKERS = {
    "sort": (lambda: Sort(), False),
    "sort+cmc": (lambda: Sort(), True),
    "bytetrack": (lambda: ByteTrack(), False),
    "bytetrack+cmc": (lambda: ByteTrack(), True),
}


def camera_motion(video, cache):
    """Per-frame 2x3 camera motion (index = frame number, from 1), cached as .npy."""
    if os.path.exists(cache):
        return np.load(cache)
    import cv2

    from thermaltrack.tracking.cmc import CameraMotion

    est, cap, warps = CameraMotion(), cv2.VideoCapture(video), [np.eye(2, 3)]
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        warps.append(est(frame))
    os.makedirs(os.path.dirname(cache), exist_ok=True)
    np.save(cache, np.array(warps))
    return np.array(warps)


def stats(tracks, n_frames, margin=30, settle=8):
    ids, counts = np.unique(tracks[:, 1], return_counts=True)
    mid = 0
    for i in ids:
        t = tracks[tracks[:, 1] == i]
        first = t[np.argmin(t[:, 0])]
        x1, y1, x2, y2 = first[2:6]
        if first[0] > settle and x1 > margin and y1 > margin and x2 < W - margin and y2 < H - margin:
            mid += 1
    return {"tracks": len(ids), "short": int((counts < settle).sum()), "mid_births": mid,
            "median_len_s": float(np.median(counts) / FPS) if len(counts) else 0.0,
            "boxes_per_frame": len(tracks) / n_frames}


def render(video, tracks, out_mp4, gif=None, gif_frames=(0, 60)):
    import cv2

    cap = cv2.VideoCapture(video)
    writer = cv2.VideoWriter(out_mp4, cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))
    rng = np.random.default_rng(0)
    colours = {}
    trail = {}
    gif_imgs = []
    f = 0
    while True:
        ok, img = cap.read()
        if not ok:
            break
        f += 1
        for row in tracks[tracks[:, 0] == f]:
            tid, box, cls = int(row[1]), row[2:6].astype(int), int(row[7])
            c = colours.setdefault(tid, tuple(int(v) for v in rng.integers(60, 255, 3)))
            ctr = ((box[0] + box[2]) // 2, (box[1] + box[3]) // 2)
            trail.setdefault(tid, []).append(ctr)
            pts = np.array(trail[tid][-15:], np.int32)
            cv2.polylines(img, [pts], False, c, 2, cv2.LINE_AA)
            cv2.rectangle(img, tuple(box[:2]), tuple(box[2:]), c, 2)
            cv2.putText(img, f"{tid} {CLASSES[cls][0]}", (box[0], max(box[1] - 3, 9)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, c, 1, cv2.LINE_AA)
        cv2.putText(img, f"frame {f}", (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
        writer.write(img)
        if gif and gif_frames[0] < f <= gif_frames[1]:
            gif_imgs.append(cv2.cvtColor(cv2.resize(img, (400, 320), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB))
    writer.release()
    if gif and gif_imgs:
        from PIL import Image

        frames = [Image.fromarray(i).quantize(colors=64, method=Image.Quantize.MEDIANCUT) for i in gif_imgs]
        frames[0].save(gif, save_all=True, append_images=frames[1:], duration=int(1000 / FPS), loop=0,
                       optimize=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dets", default="outputs/detections")
    ap.add_argument("--videos", default=os.path.expanduser("~/datasets/HIT-UAV/video_sample"))
    ap.add_argument("--out", default="outputs/tracks")
    ap.add_argument("--reference", action="store_true", help="also run Ultralytics' ByteTrack")
    ap.add_argument("--render", help="video name to render, e.g. 60m-40_3")
    ap.add_argument("--tracker", default="bytetrack")
    ap.add_argument("--gif", help="also write a GIF of the first frames here")
    ap.add_argument("--gif-frames", type=int, nargs=2, default=(0, 60))
    args = ap.parse_args()

    trackers = dict(TRACKERS)
    if args.reference:
        from thermaltrack.tracking.reference import UltralyticsByteTrack
        trackers["ultralytics"] = (lambda: UltralyticsByteTrack(), False)

    if args.render:
        dets = np.load(os.path.join(args.dets, args.render + ".npy")).astype(float)
        n = int(dets[:, 0].max()) + 1
        dets[:, 0] += 1  # trackers count frames from 1
        make, cmc = trackers[args.tracker]
        video = os.path.join(args.videos, args.render + ".mov")
        warps = camera_motion(video, f"outputs/cmc/{args.render}.npy") if cmc else None
        tracks = run_tracker(make(), dets, n, warps)
        os.makedirs("outputs/videos", exist_ok=True)
        mp4 = f"outputs/videos/{args.render}_{args.tracker}.mp4"
        render(video, tracks, mp4, args.gif, args.gif_frames)
        print(f"wrote {mp4}" + (f" and {args.gif}" if args.gif else ""))
        return

    totals = {}
    print(f"{'video':<12}{'tracker':<15}{'frames':>7}{'dets>=.5':>9}{'tracks':>8}{'short':>7}"
          f"{'mid-births':>11}{'median s':>9}{'boxes/fr':>9}")
    for path in sorted(glob.glob(os.path.join(args.dets, "*.npy"))):
        name = os.path.splitext(os.path.basename(path))[0]
        dets = np.load(path).astype(float)
        dets[:, 0] += 1
        cap_frames = int(dets[:, 0].max())
        high = (dets[:, 5] >= 0.5).sum() / cap_frames
        warps = camera_motion(os.path.join(args.videos, name + ".mov"), f"outputs/cmc/{name}.npy")
        for tname, (make, cmc) in trackers.items():
            tracks = run_tracker(make(), dets, cap_frames, warps if cmc else None)
            os.makedirs(os.path.join(args.out, tname), exist_ok=True)
            # MOTChallenge format: frame, id, left, top, width, height, score, class, -1, -1
            mot = np.c_[tracks[:, :2], tracks[:, 2:4], tracks[:, 4:6] - tracks[:, 2:4], tracks[:, 6:8]]
            np.savetxt(os.path.join(args.out, tname, name + ".txt"), mot, fmt="%d,%d,%.1f,%.1f,%.1f,%.1f,%.3f,%d")
            s = stats(tracks, cap_frames)
            for k, v in s.items():
                totals.setdefault(tname, {}).setdefault(k, []).append(v)
            print(f"{name:<12}{tname:<15}{cap_frames:>7}{high:>9.1f}{s['tracks']:>8}{s['short']:>7}"
                  f"{s['mid_births']:>11}{s['median_len_s']:>9.1f}{s['boxes_per_frame']:>9.1f}")
    print("\ntotal over all videos")
    for tname, t in totals.items():
        print(f"  {tname:<15} tracks {sum(t['tracks'])}, short {sum(t['short'])}, mid-births {sum(t['mid_births'])}")


if __name__ == "__main__":
    main()
