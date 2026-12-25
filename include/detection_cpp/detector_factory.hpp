#pragma once

#include "detection_cpp/detection_config.hpp"
#include "detection_cpp/object_detection_base.hpp"
#include <expected>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>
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
  using CreatorFn = std::function<std::expected<
      std::unique_ptr<ObjectDetectionBase>, DetectionError>(
      const DetectionConfig &)>;

  [[nodiscard]] static auto registerBackend(std::string_view name,
                                            CreatorFn creator)
      -> std::expected<void, DetectionError>;

  [[nodiscard]] static auto registeredBackends() -> std::vector<std::string>;

  [[nodiscard]] static auto create(const DetectionConfig &config)
      -> std::expected<std::unique_ptr<ObjectDetectionBase>, DetectionError>;

  [[nodiscard]] static auto createFromYaml(std::string_view yaml_path)
      -> std::expected<std::unique_ptr<ObjectDetectionBase>, DetectionError>;

  [[nodiscard]] static auto createFromEnv(std::string_view config_dir = "")
      -> std::expected<std::unique_ptr<ObjectDetectionBase>, DetectionError>;

private:
  struct RegistryState {
    std::mutex mtx;
    std::map<std::string, CreatorFn> creators;
    bool builtins_registered{false};

    void ensureBuiltinsRegisteredLocked();
  };

  [[nodiscard]] static auto registry() -> RegistryState &;
  [[nodiscard]] static auto toLowerAscii(std::string_view input) -> std::string;

  static constexpr const char *LOG_TAG = "DetectorFactory";
  static constexpr const char *BACKEND_YOLO = "yolo";
  static constexpr const char *BACKEND_RFDETR = "rfdetr";
  static constexpr int NO_EXPLICIT_BACKEND = -1;
};

} // namespace detection_cpp
