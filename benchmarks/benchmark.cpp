#include "config_loader.h"
#include "detection_cpp/detection_config.hpp"
#include "detection_cpp/detector_factory.hpp"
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
#include <vector>

namespace fs = std::filesystem;

namespace {

auto jsonEscape(const std::string &s) -> std::string {
  std::string out;
  out.reserve(s.size());
  for (char c : s) {
    if (c == '\\') {
      out += "\\\\";
    } else if (c == '"') {
      out += "\\\"";
    } else if (c == '\n') {
      out += "\\n";
    } else if (c == '\r') {
      out += "\\r";
    } else if (c == '\t') {
      out += "\\t";
    } else {
      out += c;
    }
  }
  return out;
}

auto toLower(std::string s) -> std::string {
  std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) {
    return static_cast<char>(std::tolower(c));
  });
  return s;
}

struct Stats {
  float mean{0.0F};
  float median{0.0F};
  float std{0.0F};
  float min{0.0F};
  float max{0.0F};
};

auto calculateStats(std::vector<float> times) -> Stats {
  if (times.empty()) {
    return {};
  }
  double sum = 0.0;
  for (float t : times) {
    sum += static_cast<double>(t);
  }
  const double mean = sum / static_cast<double>(times.size());
  double var_sum = 0.0;
  for (float t : times) {
    const double diff = static_cast<double>(t) - mean;
    var_sum += diff * diff;
  }
  const float std_val =
      static_cast<float>(std::sqrt(std::max(0.0, var_sum / times.size())));
  auto [min_it, max_it] = std::minmax_element(times.begin(), times.end());
  std::sort(times.begin(), times.end());
  const size_t n = times.size();
  const float median =
      (n % 2 == 0) ? (times[n / 2 - 1] + times[n / 2]) / 2.0F : times[n / 2];
  return {static_cast<float>(mean), median, std_val, *min_it, *max_it};
}

void printUsage(const char *argv0) {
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

} // namespace

int main(int argc, char **argv) {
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

  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    if (arg == "--config" && i + 1 < argc) {
      config_path = argv[++i];
    } else if (arg == "--backend" && i + 1 < argc) {
      backend = argv[++i];
    } else if (arg == "--model" && i + 1 < argc) {
      model_path = argv[++i];
    } else if (arg == "--labels" && i + 1 < argc) {
      labels_path = argv[++i];
    } else if (arg == "--input" && i + 1 < argc) {
      input_path = argv[++i];
    } else if (arg == "--device" && i + 1 < argc) {
      device = argv[++i];
    } else if (arg == "--provider" && i + 1 < argc) {
      provider = argv[++i];
    } else if (arg == "--iterations" && i + 1 < argc) {
      num_iterations = std::stoi(argv[++i]);
    } else if (arg == "--warmup" && i + 1 < argc) {
      warmup_iterations = std::stoi(argv[++i]);
    } else if (arg == "--sleep" && i + 1 < argc) {
      sleep_per_image = std::stof(argv[++i]);
    } else if (arg == "--output" && i + 1 < argc) {
      output_path = argv[++i];
    } else if (arg == "--verbose") {
      verbose = true;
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
    detection_cpp::DetectionConfig cfg;
    if (!config_path.empty()) {
      ConfigLoader::loadFromYamlFile(cfg, config_path);
    }
    if (!backend.empty()) {
      cfg.setBackend(toLower(backend));
    }
    if (!model_path.empty()) {
      cfg.params[detection_cpp::DetectionConfig::KEY_MODEL_PATH] = model_path;
    }
    if (!labels_path.empty()) {
      cfg.params[detection_cpp::DetectionConfig::KEY_LABELS_PATH] = labels_path;
    }
    if (!device.empty()) {
      cfg.params[detection_cpp::DetectionConfig::KEY_DEVICE] = toLower(device);
    }
    if (!provider.empty()) {
      cfg.params[detection_cpp::DetectionConfig::KEY_PROVIDER] =
          toLower(provider);
    }

    auto detector = detection_cpp::DetectorFactory::create(cfg);
    const std::string active_backend = detector->backendName();
    const std::string active_device = cfg.device();

    std::vector<cv::Mat> images;
    if (fs::is_directory(input_path)) {
      std::vector<fs::path> paths;
      for (const auto &entry : fs::directory_iterator(input_path)) {
        std::string ext = toLower(entry.path().extension().string());
        if (ext == ".jpg" || ext == ".jpeg" || ext == ".png" || ext == ".bmp") {
          paths.push_back(entry.path());
        }
      }
      std::sort(paths.begin(), paths.end());
      for (const auto &p : paths) {
        cv::Mat img = cv::imread(p.string());
        if (!img.empty()) {
          images.push_back(img);
        }
      }
      std::cout << "Loaded " << images.size() << " images from directory.\n";
    } else {
      cv::Mat img = cv::imread(input_path);
      if (!img.empty()) {
        images.push_back(img);
      }
    }

    if (images.empty()) {
      std::cerr << "Error: No valid images found at " << input_path << '\n';
      return 1;
    }

    std::cout << "Running " << warmup_iterations << " warmup iterations...\n";
    for (int i = 0; i < warmup_iterations; ++i) {
      std::vector<detectiondata::Detection> dets;
      detection_cpp::Timings timings;
      detector->predict(images[static_cast<size_t>(i) % images.size()], dets,
                        timings);
    }

    std::cout << "Running " << num_iterations << " benchmark iterations...\n";
    std::vector<float> pre_times, ort_times, post_times, total_times;
    pre_times.reserve(static_cast<size_t>(num_iterations));
    ort_times.reserve(static_cast<size_t>(num_iterations));
    post_times.reserve(static_cast<size_t>(num_iterations));
    total_times.reserve(static_cast<size_t>(num_iterations));

    for (int i = 0; i < num_iterations; ++i) {
      if (sleep_per_image > 0.0F) {
        std::this_thread::sleep_for(std::chrono::milliseconds(
            static_cast<int>(sleep_per_image * 1000.0F)));
      }
      std::vector<detectiondata::Detection> dets;
      detection_cpp::Timings timings;
      detector->predict(images[static_cast<size_t>(i) % images.size()], dets,
                        timings);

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
            i + 1, timings.preprocess, timings.ort_run, timings.postprocess,
            total);
      }
    }

    const auto pre_s = calculateStats(pre_times);
    const auto ort_s = calculateStats(ort_times);
    const auto post_s = calculateStats(post_times);
    const auto tot_s = calculateStats(total_times);
    const double fps = tot_s.median > 0.0F ? (1000.0 / tot_s.median) : 0.0;

    if (output_path.empty()) {
      output_path =
          "benchmark_" + active_backend + "_" + active_device + ".json";
    }
    const fs::path out_p(output_path);
    if (out_p.has_parent_path()) {
      fs::create_directories(out_p.parent_path());
    }

    std::ofstream ofs(output_path);
    if (!ofs) {
      std::cerr << "Error: Failed to open output file: " << output_path
                << '\n';
      return 1;
    }

    ofs << "{\n"
        << "  \"implementation\": \"C++\",\n"
        << "  \"backend\": \"" << jsonEscape(active_backend) << "\",\n"
        << "  \"model\": \""
        << jsonEscape(fs::path(cfg.modelPath()).stem().string()) << "\",\n"
        << "  \"device\": \"" << jsonEscape(active_device) << "\",\n"
        << "  \"provider\": \"" << jsonEscape(detector->activeProvider())
        << "\",\n"
        << "  \"num_iterations\": " << num_iterations << ",\n"
        << "  \"data_source\": \"" << jsonEscape(input_path) << "\",\n"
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
    for (size_t i = 0; i < total_times.size(); ++i) {
      ofs << "    {\"preprocess\": " << pre_times[i]
          << ", \"ort_run\": " << ort_times[i]
          << ", \"postprocess\": " << post_times[i]
          << ", \"total\": " << total_times[i] << "}"
          << (i + 1 < total_times.size() ? "," : "") << "\n";
    }
    ofs << "  ]\n}\n";

    std::cout << "Results saved to " << output_path << '\n';
    return 0;
  } catch (const std::exception &e) {
    std::cerr << "Error: " << e.what() << '\n';
    return 1;
  }
}
