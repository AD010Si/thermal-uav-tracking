#include "detector.hpp"

#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <numeric>

namespace {
using Clock = std::chrono::steady_clock;
double ms_since(Clock::time_point t) { return std::chrono::duration<double, std::milli>(Clock::now() - t).count(); }
}  // namespace

Detector::Detector(const std::string& model_path, int threads) : env_(ORT_LOGGING_LEVEL_WARNING, "thermal") {
  Ort::SessionOptions opts;
  if (threads > 0) {
    opts.SetIntraOpNumThreads(threads);
    opts.SetInterOpNumThreads(1);
  }
  opts.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
  session_ = Ort::Session(env_, model_path.c_str(), opts);

  Ort::AllocatorWithDefaultOptions alloc;
  input_name_ = session_.GetInputNameAllocated(0, alloc).get();
  output_name_ = session_.GetOutputNameAllocated(0, alloc).get();
  auto shape = session_.GetInputTypeInfo(0).GetTensorTypeAndShapeInfo().GetShape();  // 1, 3, H, W
  in_h_ = static_cast<int>(shape[2]);
  in_w_ = static_cast<int>(shape[3]);
  blob_.resize(3 * static_cast<size_t>(in_h_) * in_w_);
}

std::vector<int> nms(const std::vector<cv::Rect2f>& boxes, const std::vector<float>& scores, float iou_thresh) {
  std::vector<int> order(boxes.size());
  std::iota(order.begin(), order.end(), 0);
  std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return scores[a] > scores[b]; });
  std::vector<int> keep;
  std::vector<char> removed(boxes.size(), 0);
  for (size_t i = 0; i < order.size(); ++i) {
    int a = order[i];
    if (removed[a]) continue;
    keep.push_back(a);
    for (size_t j = i + 1; j < order.size(); ++j) {
      int b = order[j];
      if (removed[b]) continue;
      float inter = (boxes[a] & boxes[b]).area();
      float iou = inter / (boxes[a].area() + boxes[b].area() - inter + 1e-9f);
      if (iou > iou_thresh) removed[b] = 1;
    }
  }
  return keep;
}

std::vector<Detection> Detector::detect(const cv::Mat& bgr, float conf, float iou, int max_det, Timing* timing) {
  auto t0 = Clock::now();

  // letterbox: keep aspect ratio, pad with grey (114) to the model's input size
  float r = std::min(static_cast<float>(in_h_) / bgr.rows, static_cast<float>(in_w_) / bgr.cols);
  int nh = static_cast<int>(std::round(bgr.rows * r)), nw = static_cast<int>(std::round(bgr.cols * r));
  cv::Mat img = bgr;
  if (nh != bgr.rows || nw != bgr.cols) cv::resize(bgr, img, cv::Size(nw, nh), 0, 0, cv::INTER_LINEAR);
  int top = (in_h_ - nh) / 2, left = (in_w_ - nw) / 2;
  if (nh != in_h_ || nw != in_w_)
    cv::copyMakeBorder(img, img, top, in_h_ - nh - top, left, in_w_ - nw - left, cv::BORDER_CONSTANT,
                       cv::Scalar(114, 114, 114));

  // HWC uint8 BGR -> CHW float RGB in [0, 1]
  const size_t plane = static_cast<size_t>(in_h_) * in_w_;
  for (int y = 0; y < in_h_; ++y) {
    const uchar* row = img.ptr<uchar>(y);
    for (int x = 0; x < in_w_; ++x) {
      size_t i = static_cast<size_t>(y) * in_w_ + x;
      blob_[i] = row[3 * x + 2] / 255.0f;              // R
      blob_[plane + i] = row[3 * x + 1] / 255.0f;      // G
      blob_[2 * plane + i] = row[3 * x] / 255.0f;      // B
    }
  }
  auto t1 = Clock::now();

  std::array<int64_t, 4> in_shape{1, 3, in_h_, in_w_};
  auto mem = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
  Ort::Value input = Ort::Value::CreateTensor<float>(mem, blob_.data(), blob_.size(), in_shape.data(), 4);
  const char* in_names[] = {input_name_.c_str()};
  const char* out_names[] = {output_name_.c_str()};
  auto outputs = session_.Run(Ort::RunOptions{nullptr}, in_names, &input, 1, out_names, 1);
  auto t2 = Clock::now();

  // output (1, 4 + C, N): row k holds value k for every anchor
  auto out_shape = outputs[0].GetTensorTypeAndShapeInfo().GetShape();
  const int rows = static_cast<int>(out_shape[1]), n = static_cast<int>(out_shape[2]), nc = rows - 4;
  const float* p = outputs[0].GetTensorData<float>();

  std::vector<cv::Rect2f> boxes, shifted;
  std::vector<float> scores;
  std::vector<int> classes;
  for (int a = 0; a < n; ++a) {
    int best = 0;
    float s = p[4 * n + a];
    for (int c = 1; c < nc; ++c) {
      float v = p[(4 + c) * n + a];
      if (v > s) { s = v; best = c; }
    }
    if (s <= conf) continue;
    float cx = p[a], cy = p[n + a], w = p[2 * n + a], h = p[3 * n + a];
    cv::Rect2f b(cx - w / 2, cy - h / 2, w, h);
    boxes.push_back(b);
    shifted.push_back(b + cv::Point2f(best * 4096.0f, best * 4096.0f));  // class-aware NMS in one pass
    scores.push_back(s);
    classes.push_back(best);
  }
  std::vector<int> keep = nms(shifted, scores, iou);
  if (static_cast<int>(keep.size()) > max_det) keep.resize(max_det);

  std::vector<Detection> dets;
  dets.reserve(keep.size());
  auto clampf = [](float v, float hi) { return std::min(std::max(v, 0.0f), hi); };
  for (int k : keep) {
    const auto& b = boxes[k];
    dets.push_back({clampf((b.x - left) / r, bgr.cols), clampf((b.y - top) / r, bgr.rows),
                    clampf((b.x + b.width - left) / r, bgr.cols), clampf((b.y + b.height - top) / r, bgr.rows),
                    scores[k], classes[k]});
  }
  if (timing) {
    timing->pre_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    timing->infer_ms = std::chrono::duration<double, std::milli>(t2 - t1).count();
    timing->post_ms = ms_since(t2);
  }
  return dets;
}
