#include "detection_cpp/object_detection_base.hpp"
#include "detection_cpp/utils.hpp"
#include <filesystem>
#include <logger.h>
#include <utility>

namespace detection_cpp {

ObjectDetectionBase::ObjectDetectionBase(std::string backend_name)
    : backend_name_(std::move(backend_name)) {}

ObjectDetectionBase::ObjectDetectionBase(std::string backend_name,
                                         InferenceParams default_params,
                                         std::vector<std::string> class_names)
    : backend_name_(std::move(backend_name)),
      default_params_(default_params),
      class_names_(std::move(class_names)) {}

auto ObjectDetectionBase::initializeBase(const DetectionConfig &config)
    -> std::expected<void, DetectionError> {
  if (const auto valid = config.validate(); !valid) {
    return std::unexpected(valid.error());
  }
  const auto params = config.inferenceParams();
  if (!params) {
    return std::unexpected(params.error());
  }
  default_params_ = *params;

  const std::string labels_path = resolveProjectPath(config.labelsPath());
  if (!labels_path.empty()) {
    auto loaded = DetectionUtils::loadClassNames(labels_path);
    if (loaded) {
      class_names_ = std::move(*loaded);
      logger::info(backend_name_) << "Loaded " << class_names_.size()
                                  << " class names from " << labels_path;
    } else {
      logger::warn(backend_name_)
          << "Continuing without class names from " << labels_path;
    }
  }
  return {};
}

auto ObjectDetectionBase::predict(const cv::Mat &image) const
    -> std::expected<PredictionResult, DetectionError> {
  return predict(image, default_params_);
}

auto ObjectDetectionBase::backendName() const -> std::string {
  return backend_name_;
}

auto ObjectDetectionBase::classNames() const
    -> const std::vector<std::string> & {
  return class_names_;
}

auto ObjectDetectionBase::defaultParams() const -> InferenceParams {
  return default_params_;
}

auto ObjectDetectionBase::resolveProjectPath(const std::string &path)
    -> std::string {
  if (path.empty()) {
    return path;
  }
  const std::filesystem::path file_path(path);
  if (file_path.is_absolute() || std::filesystem::exists(file_path)) {
    return path;
  }
#ifdef SOURCE_ROOT_DETECTION
  const std::filesystem::path candidate =
      std::filesystem::path(DETCPP_XSTR(SOURCE_ROOT_DETECTION)) / file_path;
  if (std::filesystem::exists(candidate)) {
    return candidate.string();
  }
#endif
  return path;
}

} // namespace detection_cpp
