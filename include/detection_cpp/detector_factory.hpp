#pragma once

#include "detection_cpp/detection_config.hpp"
#include "detection_cpp/object_detection_base.hpp"
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace detection_cpp {

/**
 * @brief Registration-based factory for creating ObjectDetectionBase instances.
 *
 * Built-in backends "yolo" and "rfdetr" are registered automatically on first
 * access (no static-init-order hazards). Custom backends can be added via
 * registerBackend().
 */
class DetectorFactory {
public:
  using CreatorFn = std::function<std::unique_ptr<ObjectDetectionBase>(
      const DetectionConfig &)>;

  static void registerBackend(const std::string &name, CreatorFn creator);

  [[nodiscard]] static auto registeredBackends() -> std::vector<std::string>;

  [[nodiscard]] static auto create(const DetectionConfig &config)
      -> std::unique_ptr<ObjectDetectionBase>;

  [[nodiscard]] static auto createFromYaml(const std::string &yaml_path)
      -> std::unique_ptr<ObjectDetectionBase>;

  [[nodiscard]] static auto createFromEnv(const std::string &config_dir = "")
      -> std::unique_ptr<ObjectDetectionBase>;
};

} // namespace detection_cpp
