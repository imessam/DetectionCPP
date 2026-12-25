#pragma once

#include "detection_cpp/object_detection_base.hpp"
#include <memory>

namespace yolo {
class YOLOModel;
} // namespace yolo

namespace detection_cpp {

/**
 * @brief ObjectDetectionBase adapter delegating directly to yolo::YOLOModel.
 */
class ObjectDetectionYolo final : public ObjectDetectionBase {
public:
  explicit ObjectDetectionYolo(const DetectionConfig &config);
  ~ObjectDetectionYolo() override;

  ObjectDetectionYolo(const ObjectDetectionYolo &) = delete;
  auto operator=(const ObjectDetectionYolo &) -> ObjectDetectionYolo & = delete;
  ObjectDetectionYolo(ObjectDetectionYolo &&) noexcept;
  auto operator=(ObjectDetectionYolo &&) noexcept -> ObjectDetectionYolo &;

  void warmup() override;

  void predict(const cv::Mat &image,
               std::vector<detectiondata::Detection> &detections,
               Timings &timings,
               const InferenceParams &params) const override;

  [[nodiscard]] auto activeProvider() const -> std::string override;

private:
  static constexpr const char *BACKEND_NAME = "yolo";
  static constexpr const char *KEY_OUTPUT_FORMAT = "output_format";
  static constexpr const char *DEFAULT_OUTPUT_FORMAT = "auto";

  std::unique_ptr<yolo::YOLOModel> model_;
};

} // namespace detection_cpp
