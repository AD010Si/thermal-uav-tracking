# Thermal UAV Detection & Tracking on the Edge

![tests](https://github.com/AD010Si/thermal-uav-tracking/actions/workflows/ci.yml/badge.svg)
![python](https://img.shields.io/badge/python-3.10%2B-blue)
![c++](https://img.shields.io/badge/C%2B%2B-17-blue)

Finds and follows **people and vehicles in drone thermal (infrared) video**, and runs in real time on a 2016 laptop CPU. A YOLO11 detector is fine-tuned on the HIT-UAV dataset. The tracker (Kalman filter, Hungarian matching, ByteTrack and camera motion compensation), the inference pipeline, INT8 quantisation and a C++ port are built and measured step by step.

<p align="center"><img src="docs/figures/m3_bytetrack_cmc.gif" width="70%"><br>
<sub>YOLO11n + ByteTrack with camera motion compensation on a HIT-UAV flight at 60 m. Number = track ID.</sub></p>

## Results at a glance

| | Result |
|---|---|
| **Detection** (test split, 579 images) | YOLO11n **0.857 mAP@50**, 0.560 mAP@50-95; YOLO11s 0.872 / 0.582 |
| **Small objects** | 91–92% of people only 8–16 px across are still found (confidence ≥ 0.25) |
| **Tracking** (synthetic scenes with known IDs) | IDF1 **0.46 → 0.81** and ID switches **99 → 10** from camera motion compensation |
| **Tracking** (5 real flights, no labels) | 41% fewer track IDs, 71% fewer mid-frame re-births than plain ByteTrack |
| **Edge** (Intel i3-6006U CPU) | INT8 model: 3.1 MB, 126 ms/frame on 1 thread; full pipeline **8.1 FPS on 4 threads** (camera: 7.5 FPS) |
| **C++** | Same boxes as Python on all 579 test images (≤ 0.0006 px); 4–7% faster, ~10 MB less memory |

## Pipeline

```mermaid
flowchart LR
    A[Thermal frame<br/>640×512] --> B[Letterbox<br/>544×672]
    B --> C[YOLO11n<br/>ONNX Runtime, INT8]
    C --> D[Decode + NMS]
    A --> E[Camera motion<br/>optical flow + RANSAC]
    D --> F[ByteTrack<br/>Kalman + Hungarian]
    E --> F
    F --> G[Tracks with IDs]
```

## What is built from scratch

Ultralytics is used to **train** the detector and to export it to ONNX. Everything that runs afterwards is written here and checked against a reference:

| Component | Checked against |
|---|---|
| Hungarian algorithm, Kalman filter, SORT, ByteTrack | brute force and SciPy; Ultralytics' ByteTrack (same scores within 1–2 points) |
| Camera motion compensation (Lucas–Kanade flow + RANSAC) | known image shifts; synthetic scenes with known camera motion |
| MOTA, IDF1 | `motmetrics`: identical on every case |
| Letterbox, output decoding, NMS, COCO-style mAP | Ultralytics' validator (within 0.8 mAP points) |
| INT8 post-training quantisation setup (ONNX Runtime) | FP32 model on the test split |
| C++17 detector | the Python pipeline, box for box |

## Key findings

1. **Camera shake, not the detector, breaks identities.** The drone's image jumps up to 56 px between frames while a person is 15 px wide. Moving every track by the estimated camera motion before matching (25 ms per frame) cut ID switches by 10× on synthetic scenes.
2. **Naive INT8 quantisation gives mAP 0.** Box coordinates (0–645 px) and class scores (0–1) share one output tensor and so one INT8 scale; every score rounds to zero. Keeping the 7 output convolutions and the box decoder in FP32 recovers accuracy to within 0.6 points.
3. **A 16 px border is worth +2.2 mAP@50-95** for 12% more pixels, more than INT8 costs. This also explained why Ultralytics' validator first scored higher than our ONNX pipeline.
4. **Lighting matters more than altitude.** Accuracy drops 14 mAP@50 points between the dataset's two lighting conditions but only 4.5 points from 60 m to 130 m.
5. **Most false alarms are warm background blobs called "Person"** (376 of 681). Tracking filters many of them out, because clutter does not move like a person for long.

<p align="center"><img src="docs/figures/m4_accuracy_vs_latency.png" width="75%"></p>

## Limitations

- **No tracking ground truth on real video.** HIT-UAV's flight videos are unlabelled, so real-video tracking is judged by proxies (track count, short tracks, mid-frame births), and exact MOTA/IDF1 come from synthetic scenes whose detector-noise model is invented. Hand-labelling a clip (e.g. in CVAT) would close this gap.
- **One dataset.** All numbers come from HIT-UAV (schools, parking lots, roads, playgrounds); other thermal cameras and scenes are untested. The dataset says it covers day and night, but not which value of its light flag is which; flag 0 = day is inferred from the images.
- **The demo videos may come from the same flights as training images**, since HIT-UAV's images were extracted from flight footage. Detection on the videos may therefore look better than on unseen footage; the test-split numbers are the reliable ones.
- **One CPU.** Latency is measured on a single 2016 laptop CPU without VNNI; INT8 gains more on CPUs with 8-bit dot-product instructions and on ARM. GPU/TensorRT numbers are pending ([notebook ready](notebooks/kaggle_tensorrt.ipynb)).
- **INT8 calibration** uses MinMax only; percentile and entropy calibration are not evaluated yet (the run was interrupted).
- **The tracker runs in Python**; only the detector is ported to C++.

## Repository layout

```
src/thermaltrack/
  hituav.py          dataset conversion (COCO JSON -> YOLO), flight metadata from file names
  tracking/          Hungarian, Kalman, SORT, ByteTrack, camera motion, MOT metrics, synthetic scenes
  edge/              ONNX Runtime detector (letterbox, decode, NMS) and COCO-style mAP
cpp/                 C++17 detector + thermal_detect CLI (CMake fetches ONNX Runtime)
scripts/             data prep, EDA, training, evaluation, tracking, quantisation, benchmarks
notebooks/           Kaggle GPU training (M2) and TensorRT benchmark (M4)
docs/                figures and raw result files
tests/               31 tests (the C++ parity test runs when cpp/build exists)
```

Project milestones and what each one taught: [ROADMAP.md](ROADMAP.md).

---

# Details by milestone

## Dataset: HIT-UAV

2,898 thermal images (640×512) shot from a drone at **60–130 m** altitude and 30–90° camera angle, with official train/val/test splits ([Suo et al., *Scientific Data* 2023](https://doi.org/10.1038/s41597-023-02066-6), CC BY 4.0).

| Split | Images | Boxes |
|---|---:|---:|
| train | 2,029 | 17,518 |
| val | 290 | 2,453 |
| test | 579 | 4,780 |

`scripts/prepare_data.py` converts the COCO-style JSON to YOLO labels, dropping the `DontCare` regions. Every one of the 2,898 label files matches the dataset's own YOLO labels.

### What the data says

<p align="center">
  <img src="docs/figures/box_size.png" width="48%">
  <img src="docs/figures/class_balance.png" width="48%">
</p>
<p align="center"><img src="docs/figures/size_vs_altitude.png" width="60%"></p>

- **Tiny objects.** 70% of boxes are smaller than 32×32 px (COCO's "small"), and 32% are under 16×16 px. A person is a median **15 px** blob. This is why training keeps the full 640 px resolution.
- **Altitude matters.** Cars shrink from about 77 px at 60 m to 29 px at 130 m, so accuracy is reported per altitude band.
- **Severe class imbalance.** OtherVehicle has 148 boxes against 12,312 for Person (about 1:83), so expect weak recall on it.

## M2 results: YOLO11 detector

YOLO11n and YOLO11s, fine-tuned from COCO weights at 640 px for up to 100 epochs on a Kaggle T4 (early stopping, patience 25). All numbers are on the **held-out test split** (579 images, 4,780 boxes), which was never used for training or model selection.

| | YOLO11n | YOLO11s |
|---|---:|---:|
| Parameters / weights file | 2.6 M / 5.5 MB | 9.4 M / 19 MB |
| Training time (T4) | 26 min (best epoch 73) | 47 min (best epoch 90) |
| **mAP@50** | 0.857 | **0.872** |
| **mAP@50-95** | 0.560 | **0.582** |
| Person (mAP@50 / 50-95) | 0.909 / 0.486 | 0.924 / 0.514 |
| Car | 0.966 / 0.721 | 0.976 / 0.741 |
| Bicycle | 0.911 / 0.575 | 0.918 / 0.583 |
| OtherVehicle (34 test boxes) | 0.642 / 0.457 | 0.672 / 0.490 |
| Altitude 60–80 m / 90–110 m / 120–130 m (mAP@50) | 0.866 / 0.869 / 0.837 | 0.895 / 0.881 / 0.850 |
| Light flag 0 / 1 (mAP@50) | 0.783 / 0.923 | 0.801 / 0.942 |

Recall by object size (test split, confidence ≥ 0.25, IoU ≥ 0.5, `scripts/size_recall.py`):

| Box size (√area) | Boxes | YOLO11n recall | YOLO11s recall |
|---|---:|---:|---:|
| < 8 px | 17 | 0.53 | 0.59 |
| 8–16 px | 1,665 | 0.90 | 0.92 |
| 16–32 px | 1,696 | 0.90 | 0.91 |
| ≥ 32 px | 1,402 | 0.97 | 0.97 |
| **Overall** (precision) | 4,780 | 0.92 (0.84) | 0.93 (0.87) |

<p align="center">
  <img src="docs/figures/m2_yolo11s_test_confusion.png" width="48%">
  <img src="docs/figures/m2_yolo11n_training_curves.png" width="48%">
</p>

### Error analysis

- **The larger model buys little.** YOLO11s gains 1.5 mAP@50 and 2.2 mAP@50-95 for 3.6× the parameters. For an onboard computer, YOLO11n is the better starting point for the edge work in M4.
- **Finding small objects works; localising them precisely does not.** People of 8–16 px are still found 92% of the time, yet Person has the lowest mAP@50-95 of the common classes (0.51). On a 15 px box, a 2 px offset in x and y already drops IoU to 0.60, so the strict IoU thresholds of mAP@50-95 punish it.
- **False alarms are the main failure.** At confidence 0.25, YOLO11s makes 681 false positives on the test split, 376 of them "Person": warm background spots shaped like a person. A tracker that requires an object to persist over several frames should remove many of these, which is the motivation for M3.
- **OtherVehicle is under-learned, not under-powered.** It has only 148 training boxes; 29% of test OtherVehicles are labelled Car (confusion matrix). More data or class-balanced sampling would help more than a larger model, and with only 34 test boxes its score is noisy.
- **Lighting matters more than altitude.** mAP@50 drops 4.5 points from 60–80 m to 120–130 m, but 14 points between the two light flags. The dataset does not document the flag. Images with flag 0 show sun-heated pavement and cool tree shadows, and flag 1 shows warm people on uniformly cold ground, so flag 0 is most likely **daytime**, where solar heating creates hot background clutter (unconfirmed).

<p align="center"><img src="docs/figures/m2_light_flag_0_vs_1.jpg" width="70%"><br><sub>Light flag 0 (left) vs 1 (right), test split.</sub></p>

- **No overfitting.** Validation box and class losses still decrease or hold flat at the last epoch while mAP plateaus, so longer training would not change the picture.

Raw numbers: [`docs/results/`](docs/results/).

## M3 results: tracking from scratch

<p align="center"><img src="docs/figures/m3_bytetrack_cmc.gif" width="70%"><br>
<sub>YOLO11n + our ByteTrack with camera motion compensation, HIT-UAV flight <code>60m-40_3</code>. Number = track ID, letter = class.</sub></p>

Everything under [`src/thermaltrack/tracking/`](src/thermaltrack/tracking/) is written from scratch in NumPy:

| Piece | File | What it does |
|---|---|---|
| Hungarian algorithm | `hungarian.py` | Optimal one-to-one matching of tracks to detections (Kuhn–Munkres with dual potentials, O(n²m)); tested against brute force and SciPy |
| Kalman filter | `kalman.py` | Constant-velocity model on box centre and size, with noise proportional to box height |
| SORT | `sort.py` | Predict → IoU match → update; tracks shown after 3 consecutive hits |
| ByteTrack | `bytetrack.py` | Two-stage matching: confident boxes first, then **low-score boxes** to extend existing tracks only; lost tracks kept ~1 s for re-identification |
| Camera motion compensation | `cmc.py` | Optical flow on corner features + RANSAC similarity transform; moves every track by the camera's motion before matching (as in BoT-SORT) |
| CLEAR-MOT + IDF1 | `metrics.py` | MOTA, ID switches, IDF1; matches the `motmetrics` library exactly on every test case |

### Why camera motion compensation matters here

The drone camera does not move smoothly. Measured by phase correlation between consecutive frames, the image shifts by a median 7 px per frame in `60m-40_3`, more than 18 px in 10% of frames, and up to 56 px in `130m-60_3`. A person is ~15 px wide, so after one jerk the Kalman prediction no longer overlaps the person at all, the match fails and the person gets a new ID. Estimating the camera motion costs 25 ms per frame on a laptop CPU (10 ms at half resolution).

### Synthetic scenes with known identities

HIT-UAV's videos have no tracking labels, so trackers are first measured on synthetic drone scenes ([`synthetic.py`](src/thermaltrack/tracking/synthetic.py)): small objects, a drifting camera with occasional 15 px jumps, and a noisy detector with misses, low-confidence stretches and persistent hot-spot clutter. Mean over 10 scenes ([all conditions](docs/results/tracking_synthetic.csv)):

| Tracker | MOTA ↑ | IDF1 ↑ | ID switches ↓ |
|---|---:|---:|---:|
| SORT | 0.601 | 0.398 | 106.7 |
| ByteTrack, ours | 0.713 | 0.458 | 98.5 |
| ByteTrack without the low-score stage | 0.662 | 0.432 | 106.3 |
| Ultralytics ByteTrack (default settings) | 0.662 | 0.460 | 103.1 |
| SORT + CMC | 0.689 | 0.607 | 36.8 |
| **ByteTrack + CMC, ours** | **0.764** | **0.811** | **10.3** |

- Camera jumps, not the detector, are what break identities: without jumps, plain ByteTrack already reaches IDF1 0.79. CMC brings it back to 0.81 with jumps and cuts ID switches by 10×. (The CMC rows here use the true camera motion, so this is the best case.)
- The low-score stage is worth +5 MOTA points; with long low-confidence stretches it is worth +11.
- Run with identical settings, our ByteTrack and Ultralytics' implementation agree closely (IDF1 within 1 point, our MOTA about 2 points higher), a check that the re-implementation is correct.

### HIT-UAV flight videos

On the five real flights (1,983 frames, YOLO11n detections, CMC estimated from the video), there is no ground truth, so we count symptoms of broken tracks instead: tracks that live under one second, and tracks that are *born in the middle of the frame* after the first second, which is where objects reappear after losing their ID (new objects enter from the edges). [Per-video numbers](docs/results/tracking_videos.txt).

| Tracker | Tracks | Shorter than 1 s | Born mid-frame |
|---|---:|---:|---:|
| Ultralytics ByteTrack (defaults) | 660 | 246 | 399 |
| SORT | 502 | 112 | 307 |
| ByteTrack, ours | 461 | 99 | 284 |
| SORT + CMC | 337 | 60 | 132 |
| **ByteTrack + CMC, ours** | **273** | **22** | **82** |

With CMC the same objects are covered by 41% fewer IDs, mid-frame births drop by 71%, and the median track lasts 7.9 s instead of 2.7 s on the jerkiest flight, while the number of boxes reported per frame goes *up* (13.3 → 16.7). These are proxies: a hand-labelled clip would turn them into real MOTA/IDF1 numbers.

## M4 results: running on a laptop CPU

The deployed pipeline uses **no PyTorch and no Ultralytics**: ONNX Runtime, OpenCV and NumPy only. Pre-processing (letterbox), decoding the raw `(1, 8, N)` output, class-aware NMS and the mAP used to score it are all written in [`src/thermaltrack/edge/`](src/thermaltrack/edge/). On the same ONNX file, our mAP is within 0.8 points of Ultralytics' validator, and the exported graph matches PyTorch to 0.0014 px.

Test split, 579 images; Intel Core i3-6006U (2 cores / 4 threads, AVX2, no VNNI), ONNX Runtime 1.32 ([raw numbers](docs/results/edge_benchmark.csv)):

| YOLO11n variant | Size | mAP@50 | mAP@50-95 | 1 thread | 4 threads |
|---|---:|---:|---:|---:|---:|
| FP32, 512×640 input | 10.1 MB | 0.853 | 0.546 | 137 ms | 83 ms |
| INT8, whole model | 2.9 MB | **0.000** | **0.000** | 99 ms | 60 ms |
| INT8, head kept FP32 | 3.1 MB | 0.848 | 0.540 | 107 ms | 75 ms |
| FP32, 544×672 (16 px border) | 10.2 MB | 0.864 | 0.568 | 148 ms | 93 ms |
| **INT8 head FP32, 544×672** | **3.1 MB** | 0.856 | 0.558 | 126 ms | 93 ms |
| FP32, 640×640 (square, 64 px bars) | 10.2 MB | 0.867 | 0.565 | 167 ms | 104 ms |
| *YOLO11s FP32, 512×640* | 36.1 MB | 0.873 | 0.580 | 390 ms | 213 ms |

Latency = pre-processing + inference + post-processing, median of 100 images after warm-up. INT8 is post-training static quantisation (QDQ, uint8 activations / int8 per-channel weights, `reduce_range` for non-VNNI CPUs, MinMax calibration on 200 training images).

### What we learned

- **Quantising the whole network gives mAP 0.** Every class score in the output is exactly 0. YOLO's last layer concatenates box coordinates (0–645 px) and class scores (0–1) into one tensor, and INT8 gives a tensor one scale: 256 levels over 0–645 is a step of 2.5, so every score rounds to zero. Keeping the 7 output convolutions and the box decoder (30 of 320 nodes) in FP32 restores accuracy to within 0.6 points.
- **INT8 helps less than expected on this CPU:** 1.28× faster on one thread, 1.1× or less on four. Without VNNI (the 8-bit dot-product instruction), integer convolutions gain little over AVX2 FP32, and the FP32 head plus the quantise/dequantise boundaries eat part of the gain. A VNNI x86 or an ARM board with int8 dot products would show more; that is a hardware question, not a model one.
- **A 16 px border is worth more than it costs.** Padding the 640×512 frame to 544×672 adds +2.2 mAP@50-95 (most for OtherVehicle, +5.8) for 12% more pixels, probably because objects touching the frame edge get context to the convolutions; this per-edge effect is not yet measured separately. Ultralytics' validator pads half a stride by default, which is why its `.pt` score was higher than our first ONNX number. The square 640×640 export gets similar accuracy at 25% more cost.
- **Best trade-off: YOLO11n INT8 at 544×672.** It is more accurate *and* faster (1 thread) than the plain FP32 export, at a third of the file size. YOLO11s gains 2 more points but is 3× slower.
- **Getting the mAP right took two fixes.** Matching predictions to objects by IoU instead of by confidence (the COCO rule) under-counted mAP by ~4 points, and reporting one class per box instead of every class above the threshold by ~1 more. Both are now tested.

### End-to-end: detector + camera motion + ByteTrack

[`scripts/run_pipeline.py`](scripts/run_pipeline.py) on the jerkiest flight (`60m-40_3`, 217 frames), [per-stage times](docs/results/pipeline_fps.txt):

| Detector | Threads | Detect | Camera motion | Track | **End-to-end** |
|---|---:|---:|---:|---:|---:|
| FP32 512×640 | 1 | 145 ms | 8 ms | 7 ms | 6.2 FPS |
| INT8 544×672 | 1 | 132 ms | 8 ms | 6 ms | 6.8 FPS |
| FP32 512×640 | 4 | 99 ms | 13 ms | 8 ms | 8.2 FPS |
| INT8 544×672 | 4 | 102 ms | 14 ms | 7 ms | **8.1 FPS** |

With 4 threads the full pipeline keeps up with the camera's 7.5 FPS on a 2016 laptop CPU. Detection is ~85% of the time, so that is where any further work (a GPU, TensorRT, a smaller input) pays off.

**GPU:** [`notebooks/kaggle_tensorrt.ipynb`](notebooks/kaggle_tensorrt.ipynb) measures PyTorch FP32/FP16 and TensorRT FP16/INT8 engines on a Kaggle T4 (results to be added).

## M5: C++ detector

[`cpp/`](cpp/) is a C++17 port of the ONNX Runtime detector: letterbox, NCHW tensor, inference, output decoding and class-aware NMS, with a command-line tool for an image, a folder or a video (CSV output, annotated video, per-stage timing). CMake downloads the official ONNX Runtime release, so the only system dependency is OpenCV.

```bash
cmake -S cpp -B cpp/build && cmake --build cpp/build -j4
cpp/build/thermal_detect models/yolo11n_544x672_int8_minmax_pc_fp32head.onnx video.mov --threads 4 --csv dets.csv --save out.mp4
python scripts/check_cpp_parity.py --model models/yolo11n_544x672_int8_minmax_pc_fp32head.onnx
```

**Parity.** On all 579 test images, C++ and Python return the same boxes for every model: 5,446–5,531 boxes each, all paired, largest coordinate difference 0.0006 px, largest score difference 5×10⁻⁷ ([log](docs/results/cpp_parity.txt)). Getting there exposed one real difference: two neighbouring anchors predicted the same person with *exactly* equal scores, and NumPy's default (unstable) sort broke the tie differently from C++'s `std::stable_sort`. Both NMS implementations now keep the lower anchor index on ties.

**Speed and memory.** ([numbers](docs/results/cpp_vs_python.txt))

| | Python | C++ |
|---|---:|---:|
| Pre-processing (512×640, 4 threads) | 2.7 ms | 1.7 ms |
| Post-processing | 1.0 ms | 0.13 ms |
| Inference | 79–88 ms | 87 ms (same ONNX Runtime) |
| Whole flight video, FP32 / INT8 model | 22.1 s / 23.5 s | 20.8 s / 22.6 s |
| Peak memory, FP32 / INT8 model | 189 MB / 151 MB | 179 MB / 139 MB |

C++ makes the code around the network 1.6× (pre-processing) to 8× (post-processing) faster, but that code was already only ~4% of the frame time, so end to end it gains 4–7% and ~10 MB of memory. Switching the model to INT8 saves 4× more memory than switching the language. What C++ really buys is deployment: one binary and two shared libraries, no Python interpreter, NumPy or pip on the device. Porting the tracker (Kalman, Hungarian, ByteTrack, CMC) is the natural next step.

## Usage

```bash
pip install -r requirements.txt
git clone --depth 1 https://github.com/suojiashun/HIT-UAV-Infrared-Thermal-Dataset ~/datasets/HIT-UAV

python scripts/prepare_data.py --hituav ~/datasets/HIT-UAV --out data/hituav   # convert + verify
python scripts/eda.py                                                          # figures above
python scripts/train.py --smoke                                                # 1-epoch CPU check
python scripts/train.py --model yolo11s.pt --epochs 100 --device 0             # real training (GPU)
python scripts/evaluate.py --weights runs/yolo11s/weights/best.pt              # per class / altitude
python scripts/size_recall.py --weights runs/yolo11s/weights/best.pt           # recall by box size

python scripts/detect_video.py --weights runs/yolo11n/weights/best.pt          # cache detections on the flight videos
python scripts/eval_synthetic.py --reference                                   # MOTA/IDF1 on synthetic scenes
python scripts/track_video.py --reference                                      # all trackers on the flight videos
python scripts/track_video.py --render 60m-40_3 --tracker bytetrack+cmc        # annotated video

yolo export model=runs/yolo11n/weights/best.pt format=onnx imgsz=544,672 opset=17   # -> best.onnx, move to models/
python scripts/quantize.py models/yolo11n_544x672.onnx --per-channel --keep-head-fp32   # INT8
python scripts/benchmark_edge.py models/yolo11n_544x672*.onnx                   # mAP + CPU latency
python scripts/run_pipeline.py --model models/yolo11n_544x672_int8_minmax_pc_fp32head.onnx --threads 4
pytest -q
```

GPU training runs on Kaggle: [`notebooks/kaggle_train.ipynb`](notebooks/kaggle_train.ipynb).

## License

AGPL-3.0, because the project builds on Ultralytics YOLO (AGPL-3.0). The HIT-UAV dataset is CC BY 4.0 and is not redistributed here.
