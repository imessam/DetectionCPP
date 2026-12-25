#pragma once

#include "detection_cpp/object_detection_base.hpp"
#include <expected>
#include <memory>

namespace yolo {
class YOLOModel;
} // namespace yolo

namespace detection_cpp {

/**
 * @brief ObjectDetectionBase adapter delegating directly to yolo::YOLOModel.
 */
class ObjectDetectionYolo final : public ObjectDetectionBase {
private:
  struct PrivateTag {};

public:
  explicit ObjectDetectionYolo(PrivateTag /*tag*/);
  ~ObjectDetectionYolo() override;

  ObjectDetectionYolo(const ObjectDetectionYolo &) = delete;
  auto operator=(const ObjectDetectionYolo &) -> ObjectDetectionYolo & = delete;
  ObjectDetectionYolo(ObjectDetectionYolo &&) noexcept;
  auto operator=(ObjectDetectionYolo &&) noexcept -> ObjectDetectionYolo &;

  [[nodiscard]] static auto create(const DetectionConfig &config)
      -> std::expected<std::unique_ptr<ObjectDetectionYolo>, DetectionError>;

  [[nodiscard]] auto warmup() -> std::expected<void, DetectionError> override;

  [[nodiscard]] auto predict(const cv::Mat &image,
                             const InferenceParams &params) const
      -> std::expected<PredictionResult, DetectionError> override;

  [[nodiscard]] auto activeProvider() const -> std::string override;

private:
  static constexpr const char *BACKEND_NAME = "yolo";
  static constexpr const char *LOG_TAG = "ObjectDetectionYolo";
  static constexpr const char *KEY_OUTPUT_FORMAT = "output_format";
  static constexpr const char *DEFAULT_OUTPUT_FORMAT = "auto";

  std::unique_ptr<yolo::YOLOModel> model_;
};

} // namespace detection_cpp
