"""Edge deployment: ONNX Runtime inference, NMS and mAP written from scratch, INT8 quantisation."""
from .detector import OnnxDetector, letterbox, nms

__all__ = ["OnnxDetector", "letterbox", "nms"]
