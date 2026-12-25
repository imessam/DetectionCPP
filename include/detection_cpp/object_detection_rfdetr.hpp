#pragma once

#include "detection_cpp/object_detection_base.hpp"
#include <expected>
#include <memory>

namespace rfdetr {
class RFDETRModel;
} // namespace rfdetr

namespace detection_cpp {

/**
 * @brief ObjectDetectionBase adapter delegating directly to rfdetr::RFDETRModel.
 */
class ObjectDetectionRfdetr final : public ObjectDetectionBase {
private:
  struct PrivateTag {};

public:
  explicit ObjectDetectionRfdetr(PrivateTag /*tag*/);
  ~ObjectDetectionRfdetr() override;

  ObjectDetectionRfdetr(const ObjectDetectionRfdetr &) = delete;
  auto operator=(const ObjectDetectionRfdetr &)
      -> ObjectDetectionRfdetr & = delete;
  ObjectDetectionRfdetr(ObjectDetectionRfdetr &&) noexcept;
  auto operator=(ObjectDetectionRfdetr &&) noexcept -> ObjectDetectionRfdetr &;

  [[nodiscard]] static auto create(const DetectionConfig &config)
      -> std::expected<std::unique_ptr<ObjectDetectionRfdetr>, DetectionError>;

  [[nodiscard]] auto warmup() -> std::expected<void, DetectionError> override;

  [[nodiscard]] auto predict(const cv::Mat &image,
                             const InferenceParams &params) const
      -> std::expected<PredictionResult, DetectionError> override;

  [[nodiscard]] auto activeProvider() const -> std::string override;

private:
  static constexpr const char *BACKEND_NAME = "rfdetr";
  static constexpr const char *LOG_TAG = "ObjectDetectionRfdetr";

  std::unique_ptr<rfdetr::RFDETRModel> model_;
};

} // namespace detection_cpp
