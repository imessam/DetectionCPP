#pragma once

#include "base_config.h"
#include "types.hpp"
#include <algorithm>
#include <cctype>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <string_view>

#define DETCPP_STR(x) #x
#define DETCPP_XSTR(x) DETCPP_STR(x)

namespace detection_cpp {

/**
 * @struct DetectionConfig
 * @brief Structured YAML/environment configuration for unified detectors.
 */
struct DetectionConfig : public BaseConfig {
  static constexpr const char *KEY_MODEL_PATH = "model_path";
  static constexpr const char *KEY_LABELS_PATH = "labels_path";
  static constexpr const char *KEY_DEVICE = "device";
  static constexpr const char *KEY_PROVIDER = "provider";
  static constexpr const char *KEY_CONF_THRESHOLD = "conf_threshold";
  static constexpr const char *KEY_IOU_THRESHOLD = "iou_threshold";
  static constexpr const char *KEY_MAX_BOXES = "max_number_boxes";
  static constexpr const char *KEY_MAX_DETECTIONS = "max_detections";
  static constexpr const char *KEY_TRT_CACHE_PATH = "trt_cache_path";

  static constexpr const char *DEFAULT_DEVICE = "gpu";
  static constexpr const char *DEFAULT_PROVIDER = "auto";
  static constexpr float DEFAULT_CONF_THRESHOLD = 0.25F;
  static constexpr float DEFAULT_IOU_THRESHOLD = 0.45F;
  static constexpr int DEFAULT_MAX_BOXES = 50;

  enum class BACKEND : std::uint8_t { YOLO, RFDETR };

  DetectionConfig() {
    this->str_to_enum = {
        {"yolo", static_cast<int>(BACKEND::YOLO)},
        {"rfdetr", static_cast<int>(BACKEND::RFDETR)}};
    this->enum_to_str = {
        {static_cast<int>(BACKEND::YOLO), "yolo"},
        {static_cast<int>(BACKEND::RFDETR), "rfdetr"}};

    this->backend_env_key = "DET_BACKEND";
    this->default_backend = static_cast<int>(BACKEND::YOLO);
    this->current_backend = static_cast<int>(BACKEND::YOLO);

#ifdef SOURCE_ROOT_DETECTION
    std::string root_dir = DETCPP_XSTR(SOURCE_ROOT_DETECTION);
    this->config_dir = root_dir + "/configs";
#else
    this->config_dir = "configs";
#endif

    this->required_keys = {KEY_MODEL_PATH};

    this->params = {
        {KEY_MODEL_PATH, ""},
        {KEY_LABELS_PATH, ""},
        {KEY_DEVICE, DEFAULT_DEVICE},
        {KEY_PROVIDER, DEFAULT_PROVIDER},
        {KEY_CONF_THRESHOLD, std::to_string(DEFAULT_CONF_THRESHOLD)},
        {KEY_IOU_THRESHOLD, std::to_string(DEFAULT_IOU_THRESHOLD)},
        {KEY_MAX_BOXES, std::to_string(DEFAULT_MAX_BOXES)},
        {KEY_TRT_CACHE_PATH, ""},
    };
  }

  [[nodiscard]] auto param(const std::string &key,
                           const std::string &fallback = "") const
      -> std::string {
    auto it = params.find(key);
    return (it != params.end()) ? it->second : fallback;
  }

  [[nodiscard]] auto extraParam(const std::string &key,
                                const std::string &fallback = "") const
      -> std::string {
    auto it = extra_params.find(key);
    return (it != extra_params.end()) ? it->second : fallback;
  }

  [[nodiscard]] auto modelPath() const -> std::string {
    return param(KEY_MODEL_PATH);
  }
  [[nodiscard]] auto labelsPath() const -> std::string {
    return param(KEY_LABELS_PATH);
  }
  [[nodiscard]] auto device() const -> std::string {
    std::string d = param(KEY_DEVICE, DEFAULT_DEVICE);
    std::transform(d.begin(), d.end(), d.begin(), [](unsigned char c) {
      return static_cast<char>(std::tolower(c));
    });
    return d;
  }
  [[nodiscard]] auto provider() const -> Provider {
    return providerFromString(param(KEY_PROVIDER, DEFAULT_PROVIDER));
  }
  [[nodiscard]] auto confThreshold() const -> float {
    return std::stof(param(KEY_CONF_THRESHOLD,
                           std::to_string(DEFAULT_CONF_THRESHOLD)));
  }
  [[nodiscard]] auto iouThreshold() const -> float {
    return std::stof(param(KEY_IOU_THRESHOLD,
                           std::to_string(DEFAULT_IOU_THRESHOLD)));
  }
  [[nodiscard]] auto maxNumberBoxes() const -> int {
    const std::string default_str = std::to_string(DEFAULT_MAX_BOXES);
    const std::string boxes_str = param(KEY_MAX_BOXES, default_str);
    if (extra_params.contains(KEY_MAX_DETECTIONS)) {
      const std::string dets_str = extraParam(KEY_MAX_DETECTIONS);
      if (!dets_str.empty() && boxes_str == default_str) {
        return std::stoi(dets_str);
      }
    }
    return std::stoi(boxes_str);
  }
  [[nodiscard]] auto maxDetections() const -> int {
    return maxNumberBoxes();
  }
  [[nodiscard]] auto trtCachePath() const -> std::string {
    return param(KEY_TRT_CACHE_PATH);
  }

  [[nodiscard]] auto inferenceParams() const -> InferenceParams {
    return {confThreshold(), iouThreshold(), maxNumberBoxes()};
  }

  /**
   * @brief Validate all required fields and numeric ranges.
   * @throws std::invalid_argument on invalid or missing configuration values.
   */
  void validate() const {
    if (modelPath().empty()) {
      throw std::invalid_argument(
          "DetectionConfig: required field 'model_path' is empty");
    }

    const std::string dev = device();
    if (dev != "gpu" && dev != "cpu") {
      throw std::invalid_argument("DetectionConfig: unsupported device '" + dev +
                                  "'. Expected 'gpu' or 'cpu'.");
    }

    // Throws std::invalid_argument if provider string is unrecognized
    (void)provider();

    float conf = 0.0F;
    float iou = 0.0F;
    int max_boxes = 0;
    try {
      conf = confThreshold();
    } catch (const std::exception &) {
      throw std::invalid_argument(
          "DetectionConfig: invalid numeric 'conf_threshold'");
    }
    try {
      iou = iouThreshold();
    } catch (const std::exception &) {
      throw std::invalid_argument(
          "DetectionConfig: invalid numeric 'iou_threshold'");
    }
    try {
      max_boxes = std::stoi(param(KEY_MAX_BOXES, std::to_string(DEFAULT_MAX_BOXES)));
    } catch (const std::exception &) {
      throw std::invalid_argument(
          "DetectionConfig: invalid integer 'max_number_boxes'");
    }

    if (conf < 0.0F || conf > 1.0F) {
      throw std::invalid_argument(
          "DetectionConfig: 'conf_threshold' must be in [0.0, 1.0]");
    }
    if (iou < 0.0F || iou > 1.0F) {
      throw std::invalid_argument(
          "DetectionConfig: 'iou_threshold' must be in [0.0, 1.0]");
    }
    if (max_boxes <= 0) {
      throw std::invalid_argument(
          "DetectionConfig: 'max_number_boxes' must be > 0");
    }

    if (extra_params.contains(KEY_MAX_DETECTIONS)) {
      const std::string dets_str = extraParam(KEY_MAX_DETECTIONS);
      if (!dets_str.empty()) {
        int max_dets = 0;
        try {
          max_dets = std::stoi(dets_str);
        } catch (const std::exception &) {
          throw std::invalid_argument(
              "DetectionConfig: invalid integer 'max_detections'");
        }
        if (max_dets <= 0) {
          throw std::invalid_argument(
              "DetectionConfig: 'max_detections' must be > 0");
        }
      }
    }
  }
};

} // namespace detection_cpp
