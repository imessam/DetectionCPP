#include "config_loader.h"
#include "detection_cpp/detector_factory.hpp"
#include "detection_cpp/utils.hpp"
#include <algorithm>
#include <cctype>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <opencv2/opencv.hpp>
#include <string>
#include <utility>
#include <yaml-cpp/yaml.h>

class ImageInferenceApp {
public:
  static void printUsage(const char *program_name) {
    std::cout
        << "Usage: " << program_name << " [OPTIONS]\n"
        << "Run image inference via DetectionCPP DetectorFactory.\n\n"
        << "Required arguments:\n"
        << "  --image PATH        Path to input image\n\n"
        << "Configuration (pick one):\n"
        << "  --config PATH       Path to YAML config file\n"
        << "  --backend NAME      Backend ('yolo' or 'rfdetr'); uses DET_BACKEND "
           "env + configs/ if omitted\n\n"
        << "Optional overrides:\n"
        << "  --model PATH        Override model_path\n"
        << "  --labels PATH       Override labels_path\n"
        << "  --device STRING     Override device ('gpu' or 'cpu')\n"
        << "  --provider STRING   Override provider ('auto'|'tensorrt'|'cuda'|'cpu')\n"
        << "  --threshold FLOAT   Override conf_threshold\n"
        << "  --iou FLOAT         Override iou_threshold\n"
        << "  --max_boxes INT     Override max_number_boxes (alias: --max_detections, default: 50)\n"
        << "  --output PATH       Output image path (default: output/output.jpg)\n"
        << "  --help              Show this help message\n";
  }

  [[nodiscard]] static auto toLower(std::string str) -> std::string {
    std::ranges::transform(str, str.begin(), [](unsigned char chr) -> char {
      return static_cast<char>(std::tolower(chr));
    });
    return str;
  }
};

auto main(int argc, char **argv) -> int {
  std::string config_path;
  std::string backend;
  std::string model_path;
  std::string labels_path;
  std::string device;
  std::string provider;
  std::string image_path;
  std::string output_path = "output/output.jpg";
  bool has_labels = false;
  bool has_threshold = false;
  bool has_iou = false;
  bool has_max_boxes = false;
  float threshold = 0.0F;
  float iou = 0.0F;
  int max_boxes = 0;

  for (int idx = 1; idx < argc; ++idx) {
    const std::string arg = argv[idx];
    if (arg == "--help" || arg == "-h") {
      ImageInferenceApp::printUsage(argv[0]);
      return 0;
    }
    if (arg == "--config" && idx + 1 < argc) {
      config_path = argv[++idx];
    } else if (arg == "--backend" && idx + 1 < argc) {
      backend = ImageInferenceApp::toLower(argv[++idx]);
    } else if (arg == "--model" && idx + 1 < argc) {
      model_path = argv[++idx];
    } else if (arg == "--labels" && idx + 1 < argc) {
      labels_path = argv[++idx];
      has_labels = true;
    } else if (arg == "--device" && idx + 1 < argc) {
      device = argv[++idx];
    } else if (arg == "--provider" && idx + 1 < argc) {
      provider = argv[++idx];
    } else if (arg == "--threshold" && idx + 1 < argc) {
      const auto parsed = detection_cpp::DetectionConfig::parseFloatValue(
          "threshold", argv[++idx]);
      if (!parsed) {
        return 1;
      }
      threshold = *parsed;
      has_threshold = true;
    } else if (arg == "--iou" && idx + 1 < argc) {
      const auto parsed =
          detection_cpp::DetectionConfig::parseFloatValue("iou", argv[++idx]);
      if (!parsed) {
        return 1;
      }
      iou = *parsed;
      has_iou = true;
    } else if ((arg == "--max_boxes" || arg == "--max_detections") &&
               idx + 1 < argc) {
      const auto parsed = detection_cpp::DetectionConfig::parseIntValue(
          "max_boxes", argv[++idx]);
      if (!parsed) {
        return 1;
      }
      max_boxes = *parsed;
      has_max_boxes = true;
    } else if (arg == "--image" && idx + 1 < argc) {
      image_path = argv[++idx];
    } else if (arg == "--output" && idx + 1 < argc) {
      output_path = argv[++idx];
    } else {
      std::cerr << "Unknown argument: " << arg << '\n';
      ImageInferenceApp::printUsage(argv[0]);
      return 1;
    }
  }

  if (image_path.empty()) {
    std::cerr << "Error: --image is required\n";
    ImageInferenceApp::printUsage(argv[0]);
    return 1;
  }

  detection_cpp::DetectionConfig cfg;
  if (!config_path.empty()) {
    if (!std::filesystem::exists(config_path)) {
      std::cerr << "Error: YAML config file not found: " << config_path << '\n';
      return 1;
    }
    std::string yaml_backend;
    try {
      const YAML::Node root = YAML::LoadFile(config_path);
      if (root["backend"] && root["backend"].IsScalar()) {
        yaml_backend =
            ImageInferenceApp::toLower(root["backend"].as<std::string>());
      } else {
        const auto extracted =
            ConfigLoader::extractBackendFromFileName(config_path);
        if (!extracted) {
          std::cerr << "Error: "
                    << ConfigLoader::errorToString(extracted.error()) << '\n';
          return 1;
        }
        yaml_backend = ImageInferenceApp::toLower(*extracted);
      }
    } catch (const YAML::Exception &exc) {
      std::cerr << "Error: Failed to parse YAML: " << exc.what() << '\n';
      return 1;
    }
    cfg.registerDynamicBackend(yaml_backend);
    auto loaded =
        ConfigLoader::loadFromYamlFile<detection_cpp::DetectionConfig>(
            config_path, cfg);
    if (!loaded) {
      std::cerr << "Error: " << ConfigLoader::errorToString(loaded.error())
                << '\n';
      return 1;
    }
    cfg = std::move(*loaded);
    cfg.registerDynamicBackend(yaml_backend);
  } else if (!backend.empty()) {
    cfg.registerDynamicBackend(backend);
    auto loaded = ConfigLoader::load<detection_cpp::DetectionConfig>(
        cfg.str_to_enum.at(backend), cfg);
    if (!loaded) {
      std::cerr << "Error: " << ConfigLoader::errorToString(loaded.error())
                << '\n';
      return 1;
    }
    cfg = std::move(*loaded);
  } else {
    auto loaded = ConfigLoader::load<detection_cpp::DetectionConfig>();
    if (!loaded) {
      std::cerr << "Error: " << ConfigLoader::errorToString(loaded.error())
                << '\n';
      return 1;
    }
    cfg = std::move(*loaded);
  }

  if (!model_path.empty()) {
    cfg.params[detection_cpp::DetectionConfig::KEY_MODEL_PATH] = model_path;
  }
  if (has_labels) {
    cfg.params[detection_cpp::DetectionConfig::KEY_LABELS_PATH] = labels_path;
  }
  if (!device.empty()) {
    cfg.params[detection_cpp::DetectionConfig::KEY_DEVICE] = device;
  }
  if (!provider.empty()) {
    cfg.params[detection_cpp::DetectionConfig::KEY_PROVIDER] = provider;
  }
  if (has_threshold) {
    cfg.params[detection_cpp::DetectionConfig::KEY_CONF_THRESHOLD] =
        std::to_string(threshold);
  }
  if (has_iou) {
    cfg.params[detection_cpp::DetectionConfig::KEY_IOU_THRESHOLD] =
        std::to_string(iou);
  }
  if (has_max_boxes) {
    cfg.params[detection_cpp::DetectionConfig::KEY_MAX_BOXES] =
        std::to_string(max_boxes);
    cfg.extra_params.erase(detection_cpp::DetectionConfig::KEY_MAX_DETECTIONS);
  }

  auto detector_res = detection_cpp::DetectorFactory::create(cfg);
  if (!detector_res) {
    std::cerr << "Error: "
              << detection_cpp::DetectionUtils::errorToString(
                     detector_res.error())
              << '\n';
    return 1;
  }
  auto &detector = *detector_res;

  const cv::Mat image = cv::imread(image_path);
  if (image.empty()) {
    std::cerr << "Error: Could not load image: " << image_path << '\n';
    return 1;
  }

  const auto pred_res = detector->predict(image, detector->defaultParams());
  if (!pred_res) {
    std::cerr << "Error: "
              << detection_cpp::DetectionUtils::errorToString(pred_res.error())
              << '\n';
    return 1;
  }
  const auto &detections = pred_res->detections;
  const auto &timings = pred_res->timings;

  const float proc = timings.preprocess + timings.ort_run + timings.postprocess;
  std::cout << std::fixed << std::setprecision(2);
  std::cout << "\n--- DetectionCPP Results (" << detector->backendName()
            << " / " << detector->activeProvider() << ") ---\n";
  std::cout << "Preprocessing:  " << timings.preprocess << " ms\n";
  std::cout << "ORT Run:        " << timings.ort_run << " ms\n";
  std::cout << "Postprocessing: " << timings.postprocess << " ms\n";
  std::cout << "Processing:     " << proc << " ms ("
            << (proc > 0.0F ? 1000.0F / proc : 0.0F) << " FPS)\n";
  std::cout << "Detections:     " << detections.size() << "\n";

  const auto &names = detector->classNames();
  const size_t show_count = std::min<size_t>(detections.size(), 10);
  for (size_t idx = 0; idx < show_count; ++idx) {
    const auto &det = detections[idx];
    const std::string label =
        (det.class_id >= 0 && static_cast<size_t>(det.class_id) < names.size())
            ? names[static_cast<size_t>(det.class_id)]
            : ("class_" + std::to_string(det.class_id));
    std::cout << "  [" << idx << "] " << label << " (id=" << det.class_id
              << ", conf=" << det.conf << ") box=[" << det.box.x_left << ", "
              << det.box.y_top << ", " << det.box.width << ", "
              << det.box.height << "]\n";
  }

  if (const auto save_res = detection_cpp::DetectionUtils::saveDetections(
          image, detections, output_path, names);
      !save_res) {
    std::cerr << "Error: "
              << detection_cpp::DetectionUtils::errorToString(save_res.error())
              << '\n';
    return 1;
  }
  std::cout << "Saved annotated image to: " << output_path << '\n';
  return 0;
}
