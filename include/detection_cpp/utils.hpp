#pragma once

#include "detection.h"
#include "detection_cpp/types.hpp"
#include <cstdint>
#include <expected>
#include <opencv2/opencv.hpp>
#include <string>
#include <string_view>
#include <vector>

namespace detection_cpp {

/**
 * @brief Utility class for DetectionError messages, class names, and rendering.
 */
class DetectionUtils {
public:
  [[nodiscard]] static constexpr auto
  errorToString(DetectionError error) noexcept -> std::string_view {
    switch (error) {
    case DetectionError::ConfigError:
      return "Configuration loading failed";
    case DetectionError::InvalidConfig:
      return "Invalid detector configuration";
    case DetectionError::UnknownBackend:
      return "Unknown detector backend";
    case DetectionError::InvalidBackend:
      return "Invalid backend registration";
    case DetectionError::InvalidOutputFormat:
      return "Unsupported detector output format";
    case DetectionError::ModelInitFailed:
      return "Failed to initialize detector model";
    case DetectionError::WarmupFailed:
      return "Detector warmup failed";
    case DetectionError::EmptyImage:
      return "Input image is empty";
    case DetectionError::InferenceFailed:
      return "Detector inference failed";
    case DetectionError::FileNotFound:
      return "File not found";
    case DetectionError::SaveFailed:
      return "Failed to save annotated image";
    }
    return "Unknown detector error";
  }

  [[nodiscard]] static auto loadClassNames(std::string_view path)
      -> std::expected<std::vector<std::string>, DetectionError>;

  [[nodiscard]] static auto
  drawDetections(const cv::Mat &image,
                 const std::vector<detectiondata::Detection> &detections,
                 const std::vector<std::string> &class_names = {},
                 double fps = -1.0) -> std::expected<cv::Mat, DetectionError>;

  [[nodiscard]] static auto
  saveDetections(const cv::Mat &image,
                 const std::vector<detectiondata::Detection> &detections,
                 std::string_view save_path,
                 const std::vector<std::string> &class_names = {})
      -> std::expected<void, DetectionError>;

private:
  [[nodiscard]] static auto classColor(int class_id) -> cv::Scalar;

  static constexpr uint32_t KNUTH_HASH_PRIME = 2654435761U;
  static constexpr uint32_t BYTE_MASK = 0xFFU;
  static constexpr uint32_t GREEN_SHIFT = 8U;
  static constexpr uint32_t RED_SHIFT = 16U;
  static constexpr double MASK_BLEND_ALPHA = 0.5;
  static constexpr int BOX_THICKNESS = 2;
  static constexpr double LABEL_FONT_SCALE = 0.55;
  static constexpr int LABEL_PAD_PX = 6;
  static constexpr int LABEL_TEXT_OFFSET_X = 3;
  static constexpr int LABEL_TEXT_OFFSET_Y = 2;
  static constexpr int MAX_CHANNEL_VALUE = 255;
  static constexpr int FPS_ORG_X = 20;
  static constexpr int FPS_ORG_Y = 40;
  static constexpr double FPS_FONT_SCALE = 1.2;
  static constexpr int FPS_THICKNESS = 2;
  static constexpr const char *LOG_TAG = "DetectionUtils";
};

} // namespace detection_cpp
