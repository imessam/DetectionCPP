#pragma once

#include "base_config.h"
#include <cstdint>
#include <map>
#include <string>
#include <vector>

#define STRING(x) #x
#define XSTRING(x) STRING(x) // NOLINT(cppcoreguidelines-macro-usage)
/**
 * @struct DetectionConfig
 * @brief Structured configuration for object detection models.
 *
 * Inherits from BaseConfig to provide a standardized configuration pattern.
 */
struct DetectionConfig : public BaseConfig {

  static constexpr const char *KEY_MODEL_PATH = "model_path";
  static constexpr const char *KEY_LABELS_PATH = "labels_path";
  static constexpr const char *KEY_CONF_THRESHOLD = "conf_threshold";
  static constexpr const char *KEY_IOU_THRESHOLD = "iou_threshold";
  static constexpr const char *KEY_MAX_BOXES = "max_number_boxes";

  /**
   * @brief Default values for object detection parameters.
   */
  static constexpr float DEFAULT_CONF_THRESHOLD = 0.2F;
  static constexpr float DEFAULT_IOU_THRESHOLD = 0.2F;
  static constexpr int DEFAULT_MAX_BOXES = 100;

  /**
   * @enum BACKEND
   * @brief Supported detection backends.
   */
  enum class BACKEND : std::uint8_t { YOLO, RFDETR };

  DetectionConfig() {
    this->str_to_enum = {
        {"yolo", static_cast<std::uint8_t>(BACKEND::YOLO)},
        {"rfdetr", static_cast<std::uint8_t>(BACKEND::RFDETR)}};
    this->enum_to_str = {
        {static_cast<std::uint8_t>(BACKEND::YOLO), "yolo"},
        {static_cast<std::uint8_t>(BACKEND::RFDETR), "rfdetr"}};

    this->backend_env_key = "DET_BACKEND";
    this->default_backend = static_cast<std::uint8_t>(BACKEND::YOLO);
    this->current_backend = static_cast<std::uint8_t>(BACKEND::YOLO);

    std::string root_dir = XSTRING(SOURCE_ROOT_DETECTION);
    this->config_dir = root_dir + "/configs";

    this->required_keys = {DetectionConfig::KEY_MODEL_PATH};

    this->params = {{DetectionConfig::KEY_LABELS_PATH, ""},
                    {DetectionConfig::KEY_CONF_THRESHOLD,
                     std::to_string(DetectionConfig::DEFAULT_CONF_THRESHOLD)},
                    {DetectionConfig::KEY_IOU_THRESHOLD,
                     std::to_string(DetectionConfig::DEFAULT_IOU_THRESHOLD)},
                    {DetectionConfig::KEY_MAX_BOXES,
                     std::to_string(DetectionConfig::DEFAULT_MAX_BOXES)}};
  }
};
