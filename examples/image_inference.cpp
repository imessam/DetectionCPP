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
#include <yaml-cpp/yaml.h>

namespace {

void printUsage(const char *program_name) {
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

auto toLower(std::string s) -> std::string {
  std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) {
    return static_cast<char>(std::tolower(c));
  });
  return s;
}

void ensureBackendInConfig(detection_cpp::DetectionConfig &cfg,
                           const std::string &backend_name) {
  if (!cfg.str_to_enum.contains(backend_name)) {
    int next_id = 0;
    for (const auto &[_, id] : cfg.str_to_enum) {
      next_id = std::max(next_id, id + 1);
    }
    cfg.str_to_enum[backend_name] = next_id;
    cfg.enum_to_str[next_id] = backend_name;
  }
  cfg.setBackend(backend_name);
}

} // namespace

int main(int argc, char **argv) {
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

  try {
    for (int i = 1; i < argc; ++i) {
      const std::string arg = argv[i];
      if (arg == "--help" || arg == "-h") {
        printUsage(argv[0]);
        return 0;
      } else if (arg == "--config" && i + 1 < argc) {
        config_path = argv[++i];
      } else if (arg == "--backend" && i + 1 < argc) {
        backend = toLower(argv[++i]);
      } else if (arg == "--model" && i + 1 < argc) {
        model_path = argv[++i];
      } else if (arg == "--labels" && i + 1 < argc) {
        labels_path = argv[++i];
        has_labels = true;
      } else if (arg == "--device" && i + 1 < argc) {
        device = argv[++i];
      } else if (arg == "--provider" && i + 1 < argc) {
        provider = argv[++i];
      } else if (arg == "--threshold" && i + 1 < argc) {
        threshold = std::stof(argv[++i]);
        has_threshold = true;
      } else if (arg == "--iou" && i + 1 < argc) {
        iou = std::stof(argv[++i]);
        has_iou = true;
      } else if ((arg == "--max_boxes" || arg == "--max_detections") &&
                 i + 1 < argc) {
        max_boxes = std::stoi(argv[++i]);
        has_max_boxes = true;
      } else if (arg == "--image" && i + 1 < argc) {
        image_path = argv[++i];
      } else if (arg == "--output" && i + 1 < argc) {
        output_path = argv[++i];
      } else {
        std::cerr << "Unknown argument: " << arg << '\n';
        printUsage(argv[0]);
        return 1;
      }
    }

    if (image_path.empty()) {
      std::cerr << "Error: --image is required\n";
      printUsage(argv[0]);
      return 1;
    }

    detection_cpp::DetectionConfig cfg;
    if (!config_path.empty()) {
      if (!std::filesystem::exists(config_path)) {
        throw std::runtime_error("YAML config file not found: " + config_path);
      }
      YAML::Node root = YAML::LoadFile(config_path);
      std::string yaml_backend;
      if (root["backend"] && root["backend"].IsScalar()) {
        yaml_backend = toLower(root["backend"].as<std::string>());
      } else {
        yaml_backend =
            toLower(ConfigLoader::extractBackendFromFileName(config_path));
      }
      ensureBackendInConfig(cfg, yaml_backend);
      ConfigLoader::loadFromYamlFile(cfg, config_path);
      cfg.setBackend(yaml_backend);
    } else if (!backend.empty()) {
      ensureBackendInConfig(cfg, backend);
      ConfigLoader::load(cfg, cfg.str_to_enum.at(backend));
    } else {
      ConfigLoader::load(cfg);
    }

    // Apply CLI overrides on top of YAML/env config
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
      cfg.extra_params.erase(
          detection_cpp::DetectionConfig::KEY_MAX_DETECTIONS);
    }

    auto detector = detection_cpp::DetectorFactory::create(cfg);

    cv::Mat image = cv::imread(image_path);
    if (image.empty()) {
      std::cerr << "Error: Could not load image: " << image_path << '\n';
      return 1;
    }

    auto params = detector->defaultParams();
    std::vector<detectiondata::Detection> detections;
    detection_cpp::Timings timings;
    detector->predict(image, detections, timings, params);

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
    for (size_t i = 0; i < show_count; ++i) {
      const auto &d = detections[i];
      const std::string label =
          (d.class_id >= 0 && static_cast<size_t>(d.class_id) < names.size())
              ? names[static_cast<size_t>(d.class_id)]
              : ("class_" + std::to_string(d.class_id));
      std::cout << "  [" << i << "] " << label << " (id=" << d.class_id
                << ", conf=" << d.conf << ") box=[" << d.box.x_left << ", "
                << d.box.y_top << ", " << d.box.width << ", " << d.box.height
                << "]\n";
    }

    detection_cpp::saveDetections(image, detections, output_path, names);
    std::cout << "Saved annotated image to: " << output_path << '\n';
    return 0;
  } catch (const std::exception &e) {
    std::cerr << "Error: " << e.what() << '\n';
    return 1;
  }
}
