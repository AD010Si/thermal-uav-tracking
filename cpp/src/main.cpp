// thermal_detect: run the YOLO11 ONNX detector on an image, a folder of images or a video.
//
//   thermal_detect model.onnx input [--threads N] [--conf 0.25] [--iou 0.7] [--csv dets.csv]
//                                   [--save annotated.mp4] [--limit N]
//
// Prints the median pre-processing / inference / post-processing time per frame.
#include "detector.hpp"

#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/videoio.hpp>

#include <algorithm>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

namespace fs = std::filesystem;

static const char* kClasses[] = {"Person", "Car", "Bicycle", "OtherVehicle"};

static double median(std::vector<double> v) {
  if (v.empty()) return 0;
  std::nth_element(v.begin(), v.begin() + v.size() / 2, v.end());
  return v[v.size() / 2];
}

static bool is_video(const fs::path& p) {
  std::string e = p.extension().string();
  std::transform(e.begin(), e.end(), e.begin(), ::tolower);
  return e == ".mov" || e == ".mp4" || e == ".avi" || e == ".mkv";
}

int main(int argc, char** argv) {
  if (argc < 3) {
    std::cerr << "usage: " << argv[0]
              << " model.onnx input [--threads N] [--conf F] [--iou F] [--csv out.csv] [--save out] [--limit N]\n";
    return 1;
  }
  std::string model = argv[1], input = argv[2], csv_path, save_path;
  int threads = 0, limit = -1;
  float conf = 0.25f, iou = 0.7f;
  for (int i = 3; i + 1 < argc; i += 2) {
    std::string k = argv[i], v = argv[i + 1];
    if (k == "--threads") threads = std::stoi(v);
    else if (k == "--conf") conf = std::stof(v);
    else if (k == "--iou") iou = std::stof(v);
    else if (k == "--csv") csv_path = v;
    else if (k == "--save") save_path = v;
    else if (k == "--limit") limit = std::stoi(v);
    else { std::cerr << "unknown option " << k << "\n"; return 1; }
  }

  Detector det(model, threads);
  std::cout << "model " << fs::path(model).filename().string() << ", input " << det.input_h() << "x"
            << det.input_w() << ", threads " << (threads > 0 ? std::to_string(threads) : "default") << "\n";

  std::ofstream csv;
  if (!csv_path.empty()) {
    csv.open(csv_path);
    csv << "source,frame,x1,y1,x2,y2,score,cls\n";
  }
  cv::VideoWriter writer;
  std::vector<double> pre, inf, post;
  size_t n_dets = 0;
  int frame_no = 0;

  auto process = [&](const cv::Mat& img, const std::string& source, int frame) {
    Timing t;
    auto dets = det.detect(img, conf, iou, 300, &t);
    if (frame_no++ >= 5) {  // skip warm-up
      pre.push_back(t.pre_ms);
      inf.push_back(t.infer_ms);
      post.push_back(t.post_ms);
    }
    n_dets += dets.size();
    if (csv.is_open())
      for (const auto& d : dets)
        csv << source << ',' << frame << ',' << d.x1 << ',' << d.y1 << ',' << d.x2 << ',' << d.y2 << ',' << d.score
            << ',' << d.cls << '\n';
    if (!save_path.empty()) {
      cv::Mat vis = img.clone();
      for (const auto& d : dets) {
        cv::rectangle(vis, cv::Point(int(d.x1), int(d.y1)), cv::Point(int(d.x2), int(d.y2)), cv::Scalar(0, 255, 0), 1);
        cv::putText(vis, std::string(kClasses[d.cls]).substr(0, 1) + " " + std::to_string(int(d.score * 100)),
                    cv::Point(int(d.x1), int(d.y1) - 2), cv::FONT_HERSHEY_SIMPLEX, 0.35, cv::Scalar(0, 255, 0), 1);
      }
      if (fs::path(save_path).extension() == ".jpg" || fs::path(save_path).extension() == ".png") {
        cv::imwrite(save_path, vis);
      } else {
        if (!writer.isOpened())
          writer.open(save_path, cv::VideoWriter::fourcc('m', 'p', '4', 'v'), 7.5, vis.size());
        writer.write(vis);
      }
    }
  };

  fs::path in(input);
  if (fs::is_directory(in)) {
    std::vector<fs::path> files;
    for (const auto& e : fs::directory_iterator(in))
      if (e.path().extension() == ".jpg" || e.path().extension() == ".png") files.push_back(e.path());
    std::sort(files.begin(), files.end());
    if (limit > 0 && static_cast<int>(files.size()) > limit) files.resize(limit);
    for (const auto& f : files) process(cv::imread(f.string()), f.filename().string(), 0);
  } else if (is_video(in)) {
    cv::VideoCapture cap(input);
    cv::Mat frame;
    for (int f = 0; cap.read(frame) && (limit < 0 || f < limit); ++f) process(frame, in.filename().string(), f);
  } else {
    process(cv::imread(input), in.filename().string(), 0);
  }

  double total = median(pre) + median(inf) + median(post);
  std::cout << frame_no << " frames, " << n_dets << " detections\n";
  if (!inf.empty())
    std::cout << "median ms: pre " << median(pre) << " + infer " << median(inf) << " + post " << median(post) << " = "
              << total << " (" << 1000.0 / total << " FPS)\n";
  return 0;
}
