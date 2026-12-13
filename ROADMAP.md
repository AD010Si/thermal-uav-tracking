# P1 roadmap: thermal UAV detection + tracking on the edge

Goal: detect and track **people and vehicles in drone thermal (IR) video** in real time, then make the model small and fast enough for edge hardware. This is the work in Tonbo Imaging's *Vision and Imaging Intern* posting, and in the perception stacks of drone startups.

Each milestone ends with something you can show on GitHub.

| # | Milestone | You build | New skills | Where it runs |
|---|---|---|---|---|
| M1 | **Data pipeline** ✅ | HIT-UAV JSON → YOLO converter, checked against the official labels; EDA of class balance and box sizes | Detection label formats (COCO/VOC/YOLO), dataset auditing, tiny-object statistics | Laptop |
| M2 | **Detector** | Fine-tune YOLO11n/s on thermal images; mAP per class, altitude band and day/night | Object detection, transfer learning, mAP@50 vs mAP@50-95, error analysis | Kaggle GPU (free) |
| M3 | **Tracker from scratch** | Kalman filter + Hungarian matching (SORT), then ByteTrack's two-stage association, then camera motion compensation (optical flow + RANSAC); synthetic scenes with known IDs for MOTA/IDF1; run on the HIT-UAV flight videos and compare with Ultralytics' built-in ByteTrack | Multi-object tracking, Kalman filters, assignment problems, MOT metrics, optical flow, ID switches | Laptop |
| M4 | **Edge optimisation** | ONNX export; ONNX Runtime pipeline with own NMS and mAP; INT8 static quantisation (calibration, FP32 head); input-size study; end-to-end FPS with tracking; TensorRT FP16/INT8 notebook for a Kaggle GPU | ONNX, quantisation + calibration, latency benchmarking, evaluation pitfalls | Laptop + Kaggle GPU |
| M5 | **C++ inference** | C++17 ONNX Runtime detector (letterbox, decode, NMS), CLI for images/video, CMake fetching ORT, parity check against Python, speed/memory comparison, CI build | C++, CMake, deployment-style code, numerical parity testing | Laptop |
| M6 | **Showcase** | README front page: results at a glance, pipeline diagram, what is built from scratch, key findings, accuracy-vs-latency chart, limitations | Technical writing, honest reporting | Laptop |

## Data

- **HIT-UAV** (CC BY 4.0): 2,898 thermal images from a drone at 60–130 m; Person, Car, Bicycle, OtherVehicle (+ DontCare, dropped); official train/val/test splits; 5 sample flight videos in `video_sample/`. Suo et al., *Scientific Data* 10, 227 (2023).
- Optional for scored tracking (M3): **BIRDSAI**, aerial thermal videos with MOT-format ground truth (CDLA-Permissive).

## Open questions

- The first filename field (0/1) is a day/night flag, but the dataset README doesn't say which value means which. Check visually before naming it in results.
