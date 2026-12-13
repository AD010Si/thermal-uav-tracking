# Thermal UAV Detection & Tracking on the Edge

![tests](https://github.com/AD010Si/thermal-uav-tracking/actions/workflows/ci.yml/badge.svg)
![python](https://img.shields.io/badge/python-3.10%2B-blue)

Detect and track **people and vehicles in drone thermal (infrared) video**, then make the model fast enough for edge hardware with ONNX, INT8 quantisation and TensorRT. Work in progress; see [ROADMAP.md](ROADMAP.md).

| Milestone | Status |
|---|---|
| M1 Data pipeline + EDA | ✅ done |
| M2 YOLO detector (Kaggle GPU) | ⏳ next |
| M3 Kalman + Hungarian tracker from scratch (SORT → ByteTrack) | planned |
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

## Usage

```bash
pip install -r requirements.txt
git clone --depth 1 https://github.com/suojiashun/HIT-UAV-Infrared-Thermal-Dataset ~/datasets/HIT-UAV

python scripts/prepare_data.py --hituav ~/datasets/HIT-UAV --out data/hituav   # convert + verify
python scripts/eda.py                                                          # figures above
python scripts/train.py --smoke                                                # 1-epoch CPU check
python scripts/train.py --model yolo11s.pt --epochs 100 --device 0             # real training (GPU)
python scripts/evaluate.py --weights runs/yolo11s/weights/best.pt              # per class / altitude
pytest -q
```

GPU training runs on Kaggle: [`notebooks/kaggle_train.ipynb`](notebooks/kaggle_train.ipynb).

## License

AGPL-3.0, because the project builds on Ultralytics YOLO (AGPL-3.0). The HIT-UAV dataset is CC BY 4.0 and is not redistributed here.
