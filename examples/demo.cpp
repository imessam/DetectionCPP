#include "config_loader.h"
#include "detection_cpp/detection_config.hpp"
#include "detection_cpp/detector_factory.hpp"
#include "detection_cpp/utils.hpp"
#include <algorithm>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <opencv2/opencv.hpp>
#include <string>
#include <vector>

namespace {

void setEnvVar(const char *name, const std::string &value) {
#ifdef _WIN32
  _putenv_s(name, value.c_str());
#else
  setenv(name, value.c_str(), 1);
#endif
}

void runSingleDemo(const std::string &backend, const std::string &config_dir,
                   const std::string &image_path, const std::string &device,
                   const std::string &output_path) {
  if (!backend.empty()) {
    setEnvVar("DET_BACKEND", backend);
  }

  detection_cpp::DetectionConfig cfg;
  if (!config_dir.empty()) {
    cfg.config_dir = config_dir;
  }
  ConfigLoader::load(cfg);
  if (!device.empty()) {
    cfg.params[detection_cpp::DetectionConfig::KEY_DEVICE] = device;
  }

  auto detector = detection_cpp::DetectorFactory::create(cfg);

  cv::Mat image = cv::imread(image_path);
  if (image.empty()) {
    throw std::runtime_error("Could not load image: " + image_path);
  }

  std::vector<detectiondata::Detection> detections;
  detection_cpp::Timings timings;
  detector->predict(image, detections, timings);

  const float proc_ms =
      timings.preprocess + timings.ort_run + timings.postprocess;
  const auto &names = detector->classNames();
  const std::string active_backend = detector->backendName();

  std::cout << std::fixed << std::setprecision(2);
  std::cout << "=== DetectionCPP Demo (" << active_backend << ") ===\n"
            << "Backend:     " << active_backend << '\n'
            << "Model:       " << cfg.modelPath() << '\n'
            << "Provider:    " << detector->activeProvider() << '\n'
            << "Image:       " << image_path << " (" << image.cols << "x"
            << image.rows << ")\n"
            << "Timings:     pre=" << timings.preprocess
            << " ms, ort=" << timings.ort_run
            << " ms, post=" << timings.postprocess << " ms, total=" << proc_ms
            << " ms (" << (proc_ms > 0.0F ? 1000.0F / proc_ms : 0.0F)
            << " FPS)\n"
            << "Detections:  " << detections.size() << '\n';

  const size_t show = std::min<size_t>(detections.size(), 10);
  for (size_t i = 0; i < show; ++i) {
    const auto &d = detections[i];
    const std::string label =
        (d.class_id >= 0 && static_cast<size_t>(d.class_id) < names.size())
            ? names[static_cast<size_t>(d.class_id)]
            : ("class_" + std::to_string(d.class_id));
    std::cout << "  [" << i << "] " << label << " (" << d.class_id
              << ") conf=" << d.conf << " box=[" << d.box.x_left << ", "
              << d.box.y_top << ", " << d.box.width << ", " << d.box.height
              << "]" << (d.mask.empty() ? "" : " (mask)") << '\n';
  }

  const std::string out_file =
      output_path.empty() ? ("output/demo_" + active_backend + ".jpg")
                          : output_path;
  detection_cpp::saveDetections(image, detections, out_file, names);
  std::cout << "Saved annotated output to: " << out_file << "\n\n";
}

void printUsage(const char *argv0) {
  std::cout << "Usage: " << argv0 << " [OPTIONS]\n"
            << "  --both               Run both DET_BACKEND=yolo and DET_BACKEND=rfdetr\n"
            << "  --image <path>       Input image (default: assets/drone_street.jpg)\n"
            << "  --device <cpu|gpu>   Override device from YAML config\n"
            << "  --config-dir <dir>   Override YAML configs directory\n"
            << "  --output <path>      Output path (single-backend mode only)\n"
            << "  --help               Show this help\n";
}

} // namespace

int main(int argc, char **argv) {
  bool run_both = false;
  std::string image_path = "assets/drone_street.jpg";
  std::string device;
  std::string config_dir;
  std::string output_path;

  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    if (arg == "--both") {
      run_both = true;
    } else if (arg == "--image" && i + 1 < argc) {
      image_path = argv[++i];
    } else if (arg == "--device" && i + 1 < argc) {
      device = argv[++i];
    } else if (arg == "--config-dir" && i + 1 < argc) {
      config_dir = argv[++i];
    } else if (arg == "--output" && i + 1 < argc) {
      output_path = argv[++i];
    } else if (arg == "--help" || arg == "-h") {
      printUsage(argv[0]);
      return 0;
    } else {
      std::cerr << "Unknown or incomplete argument: " << arg << '\n';
      printUsage(argv[0]);
      return 1;
    }
  }

  try {
    if (run_both) {
      runSingleDemo("yolo", config_dir, image_path, device,
                    "output/demo_yolo.jpg");
      runSingleDemo("rfdetr", config_dir, image_path, device,
                    "output/demo_rfdetr.jpg");
    } else {
      runSingleDemo("", config_dir, image_path, device, output_path);
    }
    return 0;
  } catch (const std::exception &e) {
    std::cerr << "Error: " << e.what() << '\n';
    return 1;
  }
}
