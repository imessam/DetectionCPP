#include "config_loader.h"
#include "detection_cpp/detection_config.hpp"
#include "detection_cpp/detector_factory.hpp"
#include "detection_cpp/utils.hpp"
#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <opencv2/opencv.hpp>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace fs = std::filesystem;

class DetectionBenchmarkHelper {
public:
  struct Stats {
    float mean{0.0F};
    float median{0.0F};
    float std{0.0F};
    float min{0.0F};
    float max{0.0F};
  };

  [[nodiscard]] static auto jsonEscape(const std::string &str) -> std::string {
    std::string out;
    out.reserve(str.size());
    for (char chr : str) {
      if (chr == '\\') {
        out += "\\\\";
      } else if (chr == '"') {
        out += "\\\"";
      } else if (chr == '\n') {
        out += "\\n";
      } else if (chr == '\r') {
        out += "\\r";
      } else if (chr == '\t') {
        out += "\\t";
      } else {
        out += chr;
      }
    }
    return out;
  }

  [[nodiscard]] static auto toLower(std::string str) -> std::string {
    std::ranges::transform(str, str.begin(), [](unsigned char chr) -> char {
      return static_cast<char>(std::tolower(chr));
    });
    return str;
  }

  [[nodiscard]] static auto calculateStats(std::vector<float> times) -> Stats {
    if (times.empty()) {
      return {};
    }
    double sum = 0.0;
    for (float time_val : times) {
      sum += static_cast<double>(time_val);
    }
    const double mean = sum / static_cast<double>(times.size());
    double var_sum = 0.0;
    for (float time_val : times) {
      const double diff = static_cast<double>(time_val) - mean;
      var_sum += diff * diff;
    }
    const float std_val =
        static_cast<float>(std::sqrt(std::max(0.0, var_sum / times.size())));
    auto [min_it, max_it] = std::minmax_element(times.begin(), times.end());
    std::sort(times.begin(), times.end());
    const size_t count = times.size();
    const float median = (count % 2 == 0)
                             ? (times[count / 2 - 1] + times[count / 2]) / 2.0F
                             : times[count / 2];
    return {static_cast<float>(mean), median, std_val, *min_it, *max_it};
  }

  static void printUsage(const char *argv0) {
    std::cout << "Usage: " << argv0 << " [OPTIONS]\n"
              << "  --config <yaml>      Load base settings from YAML file\n"
              << "  --backend <name>     Backend: yolo or rfdetr\n"
              << "  --model <path>       Path to ONNX model\n"
              << "  --labels <path>      Optional class labels file\n"
              << "  --input <path>       Input image or directory of images\n"
              << "  --device <cpu|gpu>   Execution device (default: cpu)\n"
              << "  --provider <name>    Provider filter (auto|tensorrt|cuda|cpu)\n"
              << "  --iterations <int>   Benchmark iterations (default: 10)\n"
              << "  --warmup <int>       Warmup iterations (default: 10)\n"
              << "  --sleep <float>      Sleep seconds between iterations (default: 0.0)\n"
              << "  --output <path>      Output JSON path\n"
              << "  --verbose            Print per-iteration timings\n"
              << "  --help               Show this help\n";
  }
};

auto main(int argc, char **argv) -> int {
  std::string config_path;
  std::string backend;
  std::string model_path;
  std::string labels_path;
  std::string input_path = "benchmarks/assets/images";
  std::string device = "cpu";
  std::string provider;
  std::string output_path;
  int num_iterations = 10;
  int warmup_iterations = 10;
  float sleep_per_image = 0.0F;
  bool verbose = false;

  for (int idx = 1; idx < argc; ++idx) {
    const std::string arg = argv[idx];
    if (arg == "--config" && idx + 1 < argc) {
      config_path = argv[++idx];
    } else if (arg == "--backend" && idx + 1 < argc) {
      backend = argv[++idx];
    } else if (arg == "--model" && idx + 1 < argc) {
      model_path = argv[++idx];
    } else if (arg == "--labels" && idx + 1 < argc) {
      labels_path = argv[++idx];
    } else if (arg == "--input" && idx + 1 < argc) {
      input_path = argv[++idx];
    } else if (arg == "--device" && idx + 1 < argc) {
      device = argv[++idx];
    } else if (arg == "--provider" && idx + 1 < argc) {
      provider = argv[++idx];
    } else if (arg == "--iterations" && idx + 1 < argc) {
      const auto parsed = detection_cpp::DetectionConfig::parseIntValue(
          "iterations", argv[++idx]);
      if (!parsed) {
        return 1;
      }
      num_iterations = *parsed;
    } else if (arg == "--warmup" && idx + 1 < argc) {
      const auto parsed = detection_cpp::DetectionConfig::parseIntValue(
          "warmup", argv[++idx]);
      if (!parsed) {
        return 1;
      }
      warmup_iterations = *parsed;
    } else if (arg == "--sleep" && idx + 1 < argc) {
      const auto parsed = detection_cpp::DetectionConfig::parseFloatValue(
          "sleep", argv[++idx]);
      if (!parsed) {
        return 1;
      }
      sleep_per_image = *parsed;
    } else if (arg == "--output" && idx + 1 < argc) {
      output_path = argv[++idx];
    } else if (arg == "--verbose") {
      verbose = true;
    } else if (arg == "--help" || arg == "-h") {
      DetectionBenchmarkHelper::printUsage(argv[0]);
      return 0;
    } else {
      std::cerr << "Unknown or incomplete argument: " << arg << '\n';
      DetectionBenchmarkHelper::printUsage(argv[0]);
      return 1;
    }
  }

  detection_cpp::DetectionConfig cfg;
  if (!config_path.empty()) {
    auto loaded =
        ConfigLoader::loadFromYamlFile<detection_cpp::DetectionConfig>(
            config_path);
    if (!loaded) {
      std::cerr << "Error: " << ConfigLoader::errorToString(loaded.error())
                << '\n';
      return 1;
    }
    cfg = std::move(*loaded);
  }
  if (!backend.empty()) {
    if (const auto res = cfg.setBackend(DetectionBenchmarkHelper::toLower(backend));
        !res) {
      std::cerr << "Error: Unknown backend: " << backend << '\n';
      return 1;
    }
  }
  if (!model_path.empty()) {
    cfg.params[detection_cpp::DetectionConfig::KEY_MODEL_PATH] = model_path;
  }
  if (!labels_path.empty()) {
    cfg.params[detection_cpp::DetectionConfig::KEY_LABELS_PATH] = labels_path;
  }
  if (!device.empty()) {
    cfg.params[detection_cpp::DetectionConfig::KEY_DEVICE] =
        DetectionBenchmarkHelper::toLower(device);
  }
  if (!provider.empty()) {
    cfg.params[detection_cpp::DetectionConfig::KEY_PROVIDER] =
        DetectionBenchmarkHelper::toLower(provider);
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
  const std::string active_backend = detector->backendName();
  const std::string active_device = cfg.device();

  std::vector<cv::Mat> images;
  if (fs::is_directory(input_path)) {
    std::vector<fs::path> paths;
    for (const auto &entry : fs::directory_iterator(input_path)) {
      const std::string ext =
          DetectionBenchmarkHelper::toLower(entry.path().extension().string());
      if (ext == ".jpg" || ext == ".jpeg" || ext == ".png" || ext == ".bmp") {
        paths.push_back(entry.path());
      }
    }
    std::sort(paths.begin(), paths.end());
    for (const auto &path : paths) {
      cv::Mat img = cv::imread(path.string());
      if (!img.empty()) {
        images.push_back(std::move(img));
      }
    }
    std::cout << "Loaded " << images.size() << " images from directory.\n";
  } else {
    cv::Mat img = cv::imread(input_path);
    if (!img.empty()) {
      images.push_back(std::move(img));
    }
  }

  if (images.empty()) {
    std::cerr << "Error: No valid images found at " << input_path << '\n';
    return 1;
  }

  std::cout << "Running " << warmup_iterations << " warmup iterations...\n";
  for (int idx = 0; idx < warmup_iterations; ++idx) {
    const auto res =
        detector->predict(images[static_cast<size_t>(idx) % images.size()]);
    if (!res) {
      std::cerr << "Error: "
                << detection_cpp::DetectionUtils::errorToString(res.error())
                << '\n';
      return 1;
    }
  }

  std::cout << "Running " << num_iterations << " benchmark iterations...\n";
  std::vector<float> pre_times;
  std::vector<float> ort_times;
  std::vector<float> post_times;
  std::vector<float> total_times;
  pre_times.reserve(static_cast<size_t>(num_iterations));
  ort_times.reserve(static_cast<size_t>(num_iterations));
  post_times.reserve(static_cast<size_t>(num_iterations));
  total_times.reserve(static_cast<size_t>(num_iterations));

  for (int idx = 0; idx < num_iterations; ++idx) {
    if (sleep_per_image > 0.0F) {
      std::this_thread::sleep_for(std::chrono::milliseconds(
          static_cast<int>(sleep_per_image * 1000.0F)));
    }
    const auto res =
        detector->predict(images[static_cast<size_t>(idx) % images.size()]);
    if (!res) {
      std::cerr << "Error: "
                << detection_cpp::DetectionUtils::errorToString(res.error())
                << '\n';
      return 1;
    }
    const auto &timings = res->timings;
    const float total =
        timings.preprocess + timings.ort_run + timings.postprocess;
    pre_times.push_back(timings.preprocess);
    ort_times.push_back(timings.ort_run);
    post_times.push_back(timings.postprocess);
    total_times.push_back(total);
    if (verbose) {
      std::printf(
          "Iteration %3d: Pre: %6.2fms, ORT: %6.2fms, Post: %6.2fms, Total: "
          "%6.2fms\n",
          idx + 1, timings.preprocess, timings.ort_run, timings.postprocess,
          total);
    }
  }

  const auto pre_s = DetectionBenchmarkHelper::calculateStats(pre_times);
  const auto ort_s = DetectionBenchmarkHelper::calculateStats(ort_times);
  const auto post_s = DetectionBenchmarkHelper::calculateStats(post_times);
  const auto tot_s = DetectionBenchmarkHelper::calculateStats(total_times);
  const double fps = tot_s.median > 0.0F ? (1000.0 / tot_s.median) : 0.0;

  if (output_path.empty()) {
    output_path = "benchmark_" + active_backend + "_" + active_device + ".json";
  }
  const fs::path out_p(output_path);
  if (out_p.has_parent_path()) {
    fs::create_directories(out_p.parent_path());
  }

  std::ofstream ofs(output_path);
  if (!ofs) {
    std::cerr << "Error: Failed to open output file: " << output_path << '\n';
    return 1;
  }

  ofs << "{\n"
      << "  \"implementation\": \"C++\",\n"
      << "  \"backend\": \""
      << DetectionBenchmarkHelper::jsonEscape(active_backend) << "\",\n"
      << "  \"model\": \""
      << DetectionBenchmarkHelper::jsonEscape(
             fs::path(cfg.modelPath()).stem().string())
      << "\",\n"
      << "  \"device\": \""
      << DetectionBenchmarkHelper::jsonEscape(active_device) << "\",\n"
      << "  \"provider\": \""
      << DetectionBenchmarkHelper::jsonEscape(detector->activeProvider())
      << "\",\n"
      << "  \"num_iterations\": " << num_iterations << ",\n"
      << "  \"data_source\": \""
      << DetectionBenchmarkHelper::jsonEscape(input_path) << "\",\n"
      << "  \"metrics\": {\n"
      << "    \"preprocessing\": {\"mean\": " << pre_s.mean
      << ", \"median\": " << pre_s.median << ", \"std\": " << pre_s.std
      << ", \"min\": " << pre_s.min << ", \"max\": " << pre_s.max << "},\n"
      << "    \"ort_run\": {\"mean\": " << ort_s.mean
      << ", \"median\": " << ort_s.median << ", \"std\": " << ort_s.std
      << ", \"min\": " << ort_s.min << ", \"max\": " << ort_s.max << "},\n"
      << "    \"postprocessing\": {\"mean\": " << post_s.mean
      << ", \"median\": " << post_s.median << ", \"std\": " << post_s.std
      << ", \"min\": " << post_s.min << ", \"max\": " << post_s.max << "},\n"
      << "    \"total_processing\": {\"mean\": " << tot_s.mean
      << ", \"median\": " << tot_s.median << ", \"std\": " << tot_s.std
      << ", \"min\": " << tot_s.min << ", \"max\": " << tot_s.max
      << ", \"fps\": " << fps << "}\n"
      << "  },\n"
      << "  \"iterations\": [\n";
  for (size_t idx = 0; idx < total_times.size(); ++idx) {
    ofs << "    {\"preprocess\": " << pre_times[idx]
        << ", \"ort_run\": " << ort_times[idx]
        << ", \"postprocess\": " << post_times[idx]
        << ", \"total\": " << total_times[idx] << "}"
        << (idx + 1 < total_times.size() ? "," : "") << "\n";
  }
  ofs << "  ]\n}\n";

  std::cout << "Results saved to " << output_path << '\n';
  return 0;
}
