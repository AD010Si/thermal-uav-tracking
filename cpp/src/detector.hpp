// YOLO11 detector on ONNX Runtime: a line-by-line port of src/thermaltrack/edge/detector.py.
#pragma once

#include <onnxruntime_cxx_api.h>
#include <opencv2/core.hpp>

#include <string>
#include <vector>

struct Detection {
  float x1, y1, x2, y2;  // original image pixels
  float score;
  int cls;
};

struct Timing {
  double pre_ms = 0, infer_ms = 0, post_ms = 0;
};

class Detector {
 public:
  Detector(const std::string& model_path, int threads);
  std::vector<Detection> detect(const cv::Mat& bgr, float conf = 0.25f, float iou = 0.7f, int max_det = 300,
                                Timing* timing = nullptr);
  int input_h() const { return in_h_; }
  int input_w() const { return in_w_; }

 private:
  Ort::Env env_;
  Ort::Session session_{nullptr};
  std::string input_name_, output_name_;
  int in_h_ = 0, in_w_ = 0;
  std::vector<float> blob_;
};

// Greedy NMS over boxes (x1, y1, x2, y2); returns kept indices, best score first.
std::vector<int> nms(const std::vector<cv::Rect2f>& boxes, const std::vector<float>& scores, float iou_thresh);
