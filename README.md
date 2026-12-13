# Thermal UAV Detection & Tracking on the Edge

![tests](https://github.com/AD010Si/thermal-uav-tracking/actions/workflows/ci.yml/badge.svg)
![python](https://img.shields.io/badge/python-3.10%2B-blue)

Detect and track **people and vehicles in drone thermal (infrared) video**, then make the model fast enough for edge hardware with ONNX, INT8 quantisation and TensorRT. Work in progress; see [ROADMAP.md](ROADMAP.md).

| Milestone | Status |
|---|---|
| M1 Data pipeline + EDA | ✅ done |
| M2 YOLO detector (Kaggle GPU) | ✅ done |
| M3 Kalman + Hungarian tracker from scratch (SORT → ByteTrack) | ⏳ next |
| M4 ONNX, INT8 quantisation, TensorRT FP16 | planned |
| M5 C++ ONNX Runtime inference | stretch |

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
pytest -q
```

GPU training runs on Kaggle: [`notebooks/kaggle_train.ipynb`](notebooks/kaggle_train.ipynb).

## License

AGPL-3.0, because the project builds on Ultralytics YOLO (AGPL-3.0). The HIT-UAV dataset is CC BY 4.0 and is not redistributed here.
