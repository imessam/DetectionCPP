#include "detection_cpp/detector_factory.hpp"
#include "detection_cpp/utils.hpp"
#include <filesystem>
#include <iostream>
#include <opencv2/opencv.hpp>
#include <string>

int main(int argc, char **argv) {
  std::string config_path;
  std::string video_path;
  std::string output_path = "output/output.mp4";
  size_t max_frames = 0;

  try {
    for (int i = 1; i < argc; ++i) {
      const std::string arg = argv[i];
      if (arg == "--config" && i + 1 < argc) {
        config_path = argv[++i];
      } else if (arg == "--video" && i + 1 < argc) {
        video_path = argv[++i];
      } else if (arg == "--output" && i + 1 < argc) {
        output_path = argv[++i];
      } else if (arg == "--max_frames" && i + 1 < argc) {
        max_frames = static_cast<size_t>(std::stoull(argv[++i]));
      } else {
        std::cerr << "Usage: " << argv[0]
                  << " --video PATH [--config YAML] [--output MP4] [--max_frames N]\n";
        return 1;
      }
    }

    if (video_path.empty()) {
      std::cerr << "Error: --video is required\n";
      return 1;
    }

    auto detector =
        config_path.empty()
            ? detection_cpp::DetectorFactory::createFromEnv()
            : detection_cpp::DetectorFactory::createFromYaml(config_path);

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

    int fourcc = cv::VideoWriter::fourcc('m', 'p', '4', 'v');
    cv::VideoWriter writer(output_path, fourcc, fps, cv::Size(width, height));
    if (!writer.isOpened()) {
      std::cerr << "Error: Could not open output video: " << output_path << '\n';
      return 1;
    }

    cv::Mat frame;
    size_t count = 0;
    while (cap.read(frame)) {
      std::vector<detectiondata::Detection> dets;
      detection_cpp::Timings timings;
      detector->predict(frame, dets, timings);
      const double cur_fps = timings.total > 0.0F ? (1000.0 / timings.total) : 0.0;
      cv::Mat annotated;
      detection_cpp::drawDetections(frame, dets, annotated,
                                    detector->classNames(), cur_fps);
      writer.write(annotated);
      ++count;
      if (max_frames > 0 && count >= max_frames) {
        break;
      }
    }

    std::cout << "Processed " << count << " frames -> " << output_path << '\n';
    return 0;
  } catch (const std::exception &e) {
    std::cerr << "Error: " << e.what() << '\n';
    return 1;
  }
}
