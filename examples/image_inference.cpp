#include "detection_cpp/detector_factory.hpp"
#include "detection_cpp/utils.hpp"
#include <iomanip>
#include <iostream>
#include <opencv2/opencv.hpp>
#include <string>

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
         "env + config dir if omitted\n\n"
      << "Optional overrides:\n"
      << "  --model PATH        Override model_path\n"
      << "  --labels PATH       Override labels_path\n"
      << "  --device STRING     Override device ('gpu' or 'cpu')\n"
      << "  --provider STRING   Override provider ('auto'|'tensorrt'|'cuda'|'cpu')\n"
      << "  --threshold FLOAT   Override conf_threshold\n"
      << "  --iou FLOAT         Override iou_threshold\n"
      << "  --max_boxes INT     Override max_number_boxes\n"
      << "  --output PATH       Output image path (default: output/output.jpg)\n"
      << "  --help              Show this help message\n";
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
        backend = argv[++i];
      } else if (arg == "--model" && i + 1 < argc) {
        model_path = argv[++i];
      } else if (arg == "--labels" && i + 1 < argc) {
        labels_path = argv[++i];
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
      } else if (arg == "--max_boxes" && i + 1 < argc) {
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

    std::unique_ptr<detection_cpp::IDetector> detector;
    if (!config_path.empty()) {
      detector = detection_cpp::DetectorFactory::createFromYaml(config_path);
    } else if (!backend.empty() || !model_path.empty()) {
      detection_cpp::DetectionConfig cfg;
      if (!backend.empty()) {
        cfg.setBackend(backend);
      }
      if (!model_path.empty()) {
        cfg.params[detection_cpp::DetectionConfig::KEY_MODEL_PATH] = model_path;
      }
      if (!labels_path.empty()) {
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
      }
      detector = detection_cpp::DetectorFactory::create(cfg);
    } else {
      detector = detection_cpp::DetectorFactory::createFromEnv();
    }

    cv::Mat image = cv::imread(image_path);
    if (image.empty()) {
      std::cerr << "Error: Could not load image: " << image_path << '\n';
      return 1;
    }

    auto params = detector->defaultParams();
    if (has_threshold) {
      params.conf_threshold = threshold;
    }
    if (has_iou) {
      params.iou_threshold = iou;
    }
    if (has_max_boxes) {
      params.max_number_boxes = max_boxes;
    }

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

    detection_cpp::saveDetections(image, detections, output_path,
                                  detector->classNames());
    std::cout << "Saved annotated image to: " << output_path << '\n';
    return 0;
  } catch (const std::exception &e) {
    std::cerr << "Error: " << e.what() << '\n';
    return 1;
  }
}
