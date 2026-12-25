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

class DetectionDemoApp {
public:
  static void setEnvVar(const char *name, const std::string &value) {
#ifdef _WIN32
    _putenv_s(name, value.c_str());
#else
    setenv(name, value.c_str(), 1);
#endif
  }

  [[nodiscard]] static auto runSingleDemo(const std::string &backend,
                                          const std::string &config_dir,
                                          const std::string &image_path,
                                          const std::string &device,
                                          const std::string &output_path)
      -> bool {
    if (!backend.empty()) {
      setEnvVar("DET_BACKEND", backend);
    }

    detection_cpp::DetectionConfig schema;
    if (!config_dir.empty()) {
      schema.config_dir = config_dir;
    }
    auto loaded = ConfigLoader::load<detection_cpp::DetectionConfig>(-1, schema);
    if (!loaded) {
      std::cerr << "Error: " << ConfigLoader::errorToString(loaded.error())
                << '\n';
      return false;
    }
    if (!device.empty()) {
      loaded->params[detection_cpp::DetectionConfig::KEY_DEVICE] = device;
    }

    auto detector_res = detection_cpp::DetectorFactory::create(*loaded);
    if (!detector_res) {
      std::cerr << "Error: "
                << detection_cpp::DetectionUtils::errorToString(
                       detector_res.error())
                << '\n';
      return false;
    }
    auto &detector = *detector_res;

    const cv::Mat image = cv::imread(image_path);
    if (image.empty()) {
      std::cerr << "Error: Could not load image: " << image_path << '\n';
      return false;
    }

    const auto pred_res = detector->predict(image);
    if (!pred_res) {
      std::cerr << "Error: "
                << detection_cpp::DetectionUtils::errorToString(
                       pred_res.error())
                << '\n';
      return false;
    }
    const auto &detections = pred_res->detections;
    const auto &timings = pred_res->timings;

    const float proc_ms =
        timings.preprocess + timings.ort_run + timings.postprocess;
    const auto &names = detector->classNames();
    const std::string active_backend = detector->backendName();

    std::cout << std::fixed << std::setprecision(2);
    std::cout << "=== DetectionCPP Demo (" << active_backend << ") ===\n"
              << "Backend:     " << active_backend << '\n'
              << "Model:       " << loaded->modelPath() << '\n'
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
    for (size_t idx = 0; idx < show; ++idx) {
      const auto &det = detections[idx];
      const std::string label =
          (det.class_id >= 0 && static_cast<size_t>(det.class_id) < names.size())
              ? names[static_cast<size_t>(det.class_id)]
              : ("class_" + std::to_string(det.class_id));
      std::cout << "  [" << idx << "] " << label << " (" << det.class_id
                << ") conf=" << det.conf << " box=[" << det.box.x_left << ", "
                << det.box.y_top << ", " << det.box.width << ", "
                << det.box.height << "]" << (det.mask.empty() ? "" : " (mask)")
                << '\n';
    }

    const std::string out_file =
        output_path.empty() ? ("output/demo_" + active_backend + ".jpg")
                            : output_path;
    if (const auto save_res = detection_cpp::DetectionUtils::saveDetections(
            image, detections, out_file, names);
        !save_res) {
      std::cerr << "Error: "
                << detection_cpp::DetectionUtils::errorToString(
                       save_res.error())
                << '\n';
      return false;
    }
    std::cout << "Saved annotated output to: " << out_file << "\n\n";
    return true;
  }

  static void printUsage(const char *argv0) {
    std::cout
        << "Usage: " << argv0 << " [OPTIONS]\n"
        << "  --both               Run both DET_BACKEND=yolo and DET_BACKEND=rfdetr\n"
        << "  --image <path>       Input image (default: assets/drone_street.jpg)\n"
        << "  --device <cpu|gpu>   Override device from YAML config\n"
        << "  --config-dir <dir>   Override YAML configs directory\n"
        << "  --output <path>      Output path (single-backend mode only)\n"
        << "  --help               Show this help\n";
  }
};

auto main(int argc, char **argv) -> int {
  bool run_both = false;
  std::string image_path = "assets/drone_street.jpg";
  std::string device;
  std::string config_dir;
  std::string output_path;

  for (int idx = 1; idx < argc; ++idx) {
    const std::string arg = argv[idx];
    if (arg == "--both") {
      run_both = true;
    } else if (arg == "--image" && idx + 1 < argc) {
      image_path = argv[++idx];
    } else if (arg == "--device" && idx + 1 < argc) {
      device = argv[++idx];
    } else if (arg == "--config-dir" && idx + 1 < argc) {
      config_dir = argv[++idx];
    } else if (arg == "--output" && idx + 1 < argc) {
      output_path = argv[++idx];
    } else if (arg == "--help" || arg == "-h") {
      DetectionDemoApp::printUsage(argv[0]);
      return 0;
    } else {
      std::cerr << "Unknown or incomplete argument: " << arg << '\n';
      DetectionDemoApp::printUsage(argv[0]);
      return 1;
    }
  }

  if (run_both) {
    const bool ok_yolo = DetectionDemoApp::runSingleDemo(
        "yolo", config_dir, image_path, device, "output/demo_yolo.jpg");
    const bool ok_rf = DetectionDemoApp::runSingleDemo(
        "rfdetr", config_dir, image_path, device, "output/demo_rfdetr.jpg");
    return (ok_yolo && ok_rf) ? 0 : 1;
  }
  return DetectionDemoApp::runSingleDemo("", config_dir, image_path, device,
                                         output_path)
             ? 0
             : 1;
}
