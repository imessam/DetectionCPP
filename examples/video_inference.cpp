#include "detection_cpp/detection_config.hpp"
#include "detection_cpp/detector_factory.hpp"
#include "detection_cpp/utils.hpp"
#include <filesystem>
#include <iostream>
#include <opencv2/opencv.hpp>
#include <string>

auto main(int argc, char **argv) -> int {
  std::string config_path;
  std::string video_path;
  std::string output_path = "output/output.mp4";
  size_t max_frames = 0;

  for (int idx = 1; idx < argc; ++idx) {
    const std::string arg = argv[idx];
    if (arg == "--config" && idx + 1 < argc) {
      config_path = argv[++idx];
    } else if (arg == "--video" && idx + 1 < argc) {
      video_path = argv[++idx];
    } else if (arg == "--output" && idx + 1 < argc) {
      output_path = argv[++idx];
    } else if (arg == "--max_frames" && idx + 1 < argc) {
      const auto parsed = detection_cpp::DetectionConfig::parseIntValue(
          "max_frames", argv[++idx]);
      if (!parsed || *parsed < 0) {
        std::cerr << "Error: invalid --max_frames value\n";
        return 1;
      }
      max_frames = static_cast<size_t>(*parsed);
    } else {
      std::cerr
          << "Usage: " << argv[0]
          << " --video PATH [--config YAML] [--output MP4] [--max_frames N]\n";
      return 1;
    }
  }

  if (video_path.empty()) {
    std::cerr << "Error: --video is required\n";
    return 1;
  }

  auto detector_res =
      config_path.empty()
          ? detection_cpp::DetectorFactory::createFromEnv()
          : detection_cpp::DetectorFactory::createFromYaml(config_path);
  if (!detector_res) {
    std::cerr << "Error: "
              << detection_cpp::DetectionUtils::errorToString(
                     detector_res.error())
              << '\n';
    return 1;
  }
  auto &detector = *detector_res;

  cv::VideoCapture cap(video_path);
  if (!cap.isOpened()) {
    std::cerr << "Error: Could not open video: " << video_path << '\n';
    return 1;
  }

  const int width = static_cast<int>(cap.get(cv::CAP_PROP_FRAME_WIDTH));
  const int height = static_cast<int>(cap.get(cv::CAP_PROP_FRAME_HEIGHT));
  double fps = cap.get(cv::CAP_PROP_FPS);
  if (fps <= 0.0) {
    fps = 30.0;
  }

  const std::filesystem::path out_p(output_path);
  if (out_p.has_parent_path() && !out_p.parent_path().empty()) {
    std::filesystem::create_directories(out_p.parent_path());
  }

  const int fourcc = cv::VideoWriter::fourcc('m', 'p', '4', 'v');
  cv::VideoWriter writer(output_path, fourcc, fps, cv::Size(width, height));
  if (!writer.isOpened()) {
    std::cerr << "Error: Could not open output video: " << output_path << '\n';
    return 1;
  }

  cv::Mat frame;
  size_t count = 0;
  while (cap.read(frame)) {
    const auto pred_res = detector->predict(frame);
    if (!pred_res) {
      std::cerr << "Error: "
                << detection_cpp::DetectionUtils::errorToString(
                       pred_res.error())
                << '\n';
      return 1;
    }
    const double cur_fps =
        pred_res->timings.total > 0.0F ? (1000.0 / pred_res->timings.total)
                                       : 0.0;
    const auto annotated = detection_cpp::DetectionUtils::drawDetections(
        frame, pred_res->detections, detector->classNames(), cur_fps);
    if (!annotated) {
      std::cerr << "Error: "
                << detection_cpp::DetectionUtils::errorToString(
                       annotated.error())
                << '\n';
      return 1;
    }
    writer.write(*annotated);
    ++count;
    if (max_frames > 0 && count >= max_frames) {
      break;
    }
  }

  std::cout << "Processed " << count << " frames -> " << output_path << '\n';
  return 0;
}
