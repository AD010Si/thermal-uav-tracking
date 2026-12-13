"""Run the detector on every frame of the HIT-UAV flight videos and cache the boxes.

Detection is the slow part on a CPU, so it runs once at a low confidence threshold
(ByteTrack needs the low-score boxes too) and the trackers read the cache.

Output: outputs/detections/<video>.npy, an (N, 7) float array with rows
    frame, x1, y1, x2, y2, score, class

    python scripts/detect_video.py --weights runs/yolo11n/weights/best.pt \
        --videos ~/datasets/HIT-UAV/video_sample
"""
import argparse
import glob
import os
import time

import cv2
import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default="runs/yolo11n/weights/best.pt")
    ap.add_argument("--videos", default=os.path.expanduser("~/datasets/HIT-UAV/video_sample"))
    ap.add_argument("--out", default="outputs/detections")
    ap.add_argument("--conf", type=float, default=0.05)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()

    from ultralytics import YOLO

    model = YOLO(args.weights)
    os.makedirs(args.out, exist_ok=True)
    for path in sorted(glob.glob(os.path.join(args.videos, "*.mov"))):
        name = os.path.splitext(os.path.basename(path))[0]
        dst = os.path.join(args.out, name + ".npy")
        if os.path.exists(dst):
            print(f"{name}: cached, skipping")
            continue
        cap = cv2.VideoCapture(path)
        rows, frame_idx, t0 = [], 0, time.time()
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            r = model.predict(frame, imgsz=args.imgsz, conf=args.conf, device=args.device, verbose=False)[0]
            b = r.boxes
            if len(b):
                rows.append(np.column_stack([
                    np.full(len(b), frame_idx), b.xyxy.cpu().numpy(),
                    b.conf.cpu().numpy(), b.cls.cpu().numpy()]))
            frame_idx += 1
        cap.release()
        dets = np.concatenate(rows) if rows else np.zeros((0, 7))
        np.save(dst, dets.astype(np.float32))
        print(f"{name}: {frame_idx} frames, {len(dets)} boxes, {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
