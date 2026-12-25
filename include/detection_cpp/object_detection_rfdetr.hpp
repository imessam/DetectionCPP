#pragma once

#include "detection_cpp/object_detection_base.hpp"
#include <memory>

namespace rfdetr {
class RFDETRModel;
} // namespace rfdetr

namespace detection_cpp {

/**
 * @brief ObjectDetectionBase adapter delegating directly to rfdetr::RFDETRModel.
 */
class ObjectDetectionRfdetr final : public ObjectDetectionBase {
public:
  explicit ObjectDetectionRfdetr(const DetectionConfig &config);
  ~ObjectDetectionRfdetr() override;

  ObjectDetectionRfdetr(const ObjectDetectionRfdetr &) = delete;
  auto operator=(const ObjectDetectionRfdetr &)
      -> ObjectDetectionRfdetr & = delete;
  ObjectDetectionRfdetr(ObjectDetectionRfdetr &&) noexcept;
  auto operator=(ObjectDetectionRfdetr &&) noexcept -> ObjectDetectionRfdetr &;

  void warmup() override;

  void predict(const cv::Mat &image,
               std::vector<detectiondata::Detection> &detections,
               Timings &timings,
               const InferenceParams &params) const override;

  [[nodiscard]] auto activeProvider() const -> std::string override;

private:
  static constexpr const char *BACKEND_NAME = "rfdetr";

  std::unique_ptr<rfdetr::RFDETRModel> model_;
};

} // namespace detection_cpp
