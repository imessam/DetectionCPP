#pragma once

#include "base_config.h"
#include "detection_cpp/types.hpp"
#include <algorithm>
#include <cctype>
#include <cstdint>
#include <exception>
#include <expected>
#include <logger.h>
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
    const std::string root_dir = DETCPP_XSTR(SOURCE_ROOT_DETECTION);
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

  void registerDynamicBackend(std::string_view backend_name) {
    const std::string name(backend_name);
    if (!str_to_enum.contains(name)) {
      int next_id = 0;
      for (const auto &entry : str_to_enum) {
        next_id = std::max(next_id, entry.second + 1);
      }
      str_to_enum[name] = next_id;
      enum_to_str[next_id] = name;
    }
    (void)setBackend(name);
  }

  [[nodiscard]] auto param(const std::string &key,
                           const std::string &fallback = "") const
      -> std::string {
    auto iter = params.find(key);
    return (iter != params.end()) ? iter->second : fallback;
  }

  [[nodiscard]] auto extraParam(const std::string &key,
                                const std::string &fallback = "") const
      -> std::string {
    auto iter = extra_params.find(key);
    return (iter != extra_params.end()) ? iter->second : fallback;
  }

  [[nodiscard]] auto modelPath() const -> std::string {
    return param(KEY_MODEL_PATH);
  }
  [[nodiscard]] auto labelsPath() const -> std::string {
    return param(KEY_LABELS_PATH);
  }
  [[nodiscard]] auto device() const -> std::string {
    std::string dev = param(KEY_DEVICE, DEFAULT_DEVICE);
    std::ranges::transform(dev, dev.begin(), [](unsigned char chr) -> char {
      return static_cast<char>(std::tolower(chr));
    });
    return dev;
  }
  [[nodiscard]] auto provider() const
      -> std::expected<Provider, DetectionError> {
    const auto parsed =
        OnnxUtils::providerFromString(param(KEY_PROVIDER, DEFAULT_PROVIDER));
    if (!parsed) {
      logger::err(LOG_TAG) << OnnxUtils::errorToString(parsed.error());
      return std::unexpected(DetectionError::InvalidConfig);
    }
    return *parsed;
  }
  [[nodiscard]] auto confThreshold() const
      -> std::expected<float, DetectionError> {
    return parseFloatValue(
        KEY_CONF_THRESHOLD,
        param(KEY_CONF_THRESHOLD, std::to_string(DEFAULT_CONF_THRESHOLD)));
  }
  [[nodiscard]] auto iouThreshold() const
      -> std::expected<float, DetectionError> {
    return parseFloatValue(
        KEY_IOU_THRESHOLD,
        param(KEY_IOU_THRESHOLD, std::to_string(DEFAULT_IOU_THRESHOLD)));
  }
  [[nodiscard]] auto maxNumberBoxes() const
      -> std::expected<int, DetectionError> {
    const std::string default_str = std::to_string(DEFAULT_MAX_BOXES);
    const std::string boxes_str = param(KEY_MAX_BOXES, default_str);
    if (extra_params.contains(KEY_MAX_DETECTIONS)) {
      const std::string dets_str = extraParam(KEY_MAX_DETECTIONS);
      if (!dets_str.empty() && boxes_str == default_str) {
        return parseIntValue(KEY_MAX_DETECTIONS, dets_str);
      }
    }
    return parseIntValue(KEY_MAX_BOXES, boxes_str);
  }
  [[nodiscard]] auto maxDetections() const
      -> std::expected<int, DetectionError> {
    return maxNumberBoxes();
  }
  [[nodiscard]] auto trtCachePath() const -> std::string {
    return param(KEY_TRT_CACHE_PATH);
  }

  [[nodiscard]] auto inferenceParams() const
      -> std::expected<InferenceParams, DetectionError> {
    const auto conf = confThreshold();
    const auto iou = iouThreshold();
    const auto max_boxes = maxNumberBoxes();
    if (!conf || !iou || !max_boxes) {
      return std::unexpected(DetectionError::InvalidConfig);
    }
    return InferenceParams{*conf, *iou, *max_boxes};
  }

  /**
   * @brief Validate all required fields and numeric ranges without throwing.
   */
  [[nodiscard]] auto validate() const -> std::expected<void, DetectionError> {
    if (modelPath().empty()) {
      logger::err(LOG_TAG) << "Required field 'model_path' is empty";
      return std::unexpected(DetectionError::InvalidConfig);
    }

    const std::string dev = device();
    if (dev != "gpu" && dev != "cpu") {
      logger::err(LOG_TAG) << "Unsupported device '" << dev
                           << "'. Expected 'gpu' or 'cpu'.";
      return std::unexpected(DetectionError::InvalidConfig);
    }

    if (!provider()) {
      return std::unexpected(DetectionError::InvalidConfig);
    }

    const auto conf = confThreshold();
    const auto iou = iouThreshold();
    const auto max_boxes =
        parseIntValue(KEY_MAX_BOXES,
                      param(KEY_MAX_BOXES, std::to_string(DEFAULT_MAX_BOXES)));
    if (!conf || !iou || !max_boxes) {
      return std::unexpected(DetectionError::InvalidConfig);
    }

    if (*conf < 0.0F || *conf > 1.0F) {
      logger::err(LOG_TAG) << "'conf_threshold' must be in [0.0, 1.0]";
      return std::unexpected(DetectionError::InvalidConfig);
    }
    if (*iou < 0.0F || *iou > 1.0F) {
      logger::err(LOG_TAG) << "'iou_threshold' must be in [0.0, 1.0]";
      return std::unexpected(DetectionError::InvalidConfig);
    }
    if (*max_boxes <= 0) {
      logger::err(LOG_TAG) << "'max_number_boxes' must be > 0";
      return std::unexpected(DetectionError::InvalidConfig);
    }

    if (extra_params.contains(KEY_MAX_DETECTIONS)) {
      const std::string dets_str = extraParam(KEY_MAX_DETECTIONS);
      if (!dets_str.empty()) {
        const auto max_dets = parseIntValue(KEY_MAX_DETECTIONS, dets_str);
        if (!max_dets) {
          return std::unexpected(DetectionError::InvalidConfig);
        }
        if (*max_dets <= 0) {
          logger::err(LOG_TAG) << "'max_detections' must be > 0";
          return std::unexpected(DetectionError::InvalidConfig);
        }
      }
    }
    return {};
  }

  [[nodiscard]] static auto parseIntValue(std::string_view key,
                                          std::string_view raw)
      -> std::expected<int, DetectionError> {
    try {
      size_t consumed = 0U;
      const std::string str(raw);
      const int value = std::stoi(str, &consumed);
      if (consumed != str.size()) {
        logger::err(LOG_TAG) << "Invalid integer '" << key << "': " << raw;
        return std::unexpected(DetectionError::InvalidConfig);
      }
      return value;
    } catch (const std::exception &) {
      logger::err(LOG_TAG) << "Invalid integer '" << key << "': " << raw;
      return std::unexpected(DetectionError::InvalidConfig);
    }
  }

  [[nodiscard]] static auto parseFloatValue(std::string_view key,
                                            std::string_view raw)
      -> std::expected<float, DetectionError> {
    try {
      size_t consumed = 0U;
      const std::string str(raw);
      const float value = std::stof(str, &consumed);
      if (consumed != str.size()) {
        logger::err(LOG_TAG) << "Invalid numeric '" << key << "': " << raw;
        return std::unexpected(DetectionError::InvalidConfig);
      }
      return value;
    } catch (const std::exception &) {
      logger::err(LOG_TAG) << "Invalid numeric '" << key << "': " << raw;
      return std::unexpected(DetectionError::InvalidConfig);
    }
  }

private:
  static constexpr const char *LOG_TAG = "DetectionConfig";
};

} // namespace detection_cpp
