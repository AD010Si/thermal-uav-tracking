"""The full edge pipeline on a video: ONNX detector -> camera motion -> ByteTrack.

No PyTorch or Ultralytics at run time: ONNX Runtime, OpenCV and NumPy only.
Reports the median time of each stage per frame and the end-to-end FPS.

    python scripts/run_pipeline.py --model models/yolo11n_512x640_int8_minmax_pc_fp32head.onnx \
        --video ~/datasets/HIT-UAV/video_sample/60m-40_3.mov --threads 4
"""
import argparse
import os
import sys
import time

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from thermaltrack.edge import OnnxDetector  # noqa: E402
from thermaltrack.tracking import ByteTrack  # noqa: E402
from thermaltrack.tracking.cmc import CameraMotion  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--video", default=os.path.expanduser("~/datasets/HIT-UAV/video_sample/60m-40_3.mov"))
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--cmc-downscale", type=int, default=2)
    ap.add_argument("--out", help="optional annotated .mp4")
    args = ap.parse_args()

    det = OnnxDetector(args.model, threads=args.threads)
    cmc = CameraMotion(downscale=args.cmc_downscale)
    tracker = ByteTrack()
    cap = cv2.VideoCapture(args.video)
    writer = None
    times = {"detect": [], "camera motion": [], "track": [], "total": []}
    ids = set()
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        t0 = time.perf_counter()
        dets = det(frame, conf=0.1)          # low threshold: ByteTrack uses the low-score boxes
        t1 = time.perf_counter()
        warp = cmc(frame)
        t2 = time.perf_counter()
        tracks = tracker.update(dets, warp)
        t3 = time.perf_counter()
        for k, v in zip(times, (t1 - t0, t2 - t1, t3 - t2, t3 - t0)):
            times[k].append(1000 * v)
        ids.update(tracks[:, 0].astype(int).tolist())
        if args.out:
            if writer is None:
                writer = cv2.VideoWriter(args.out, cv2.VideoWriter_fourcc(*"mp4v"), 7.5, frame.shape[1::-1])
            for t in tracks:
                b = t[1:5].astype(int)
                cv2.rectangle(frame, tuple(b[:2]), tuple(b[2:]), (0, 255, 0), 1)
                cv2.putText(frame, str(int(t[0])), (b[0], b[1] - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 0), 1)
            writer.write(frame)
    if writer:
        writer.release()
    n = len(times["total"])
    print(f"{os.path.basename(args.model)}, {args.threads} thread(s), {n} frames, {len(ids)} track IDs")
    for k, v in times.items():
        v = v[5:]  # skip warm-up
        print(f"  {k:<14} median {np.median(v):6.1f} ms   p95 {np.percentile(v, 95):6.1f} ms")
    print(f"  end-to-end     {1000 / np.median(times['total'][5:]):.1f} FPS (video is 7.5 FPS)")


if __name__ == "__main__":
    main()
