#pragma once

#include "detection.h"
#include "detection_cpp/detection_config.hpp"
#include "detection_cpp/types.hpp"
#include <expected>
#include <opencv2/opencv.hpp>
#include <string>
#include <vector>

namespace detection_cpp {

/**
 * @brief Common base class for all object detection backends.
 *
 * Holds shared configuration metadata (backend name, default filtering
 * parameters, loaded class labels) and exposes a uniform C++23 std::expected
 * inference contract. Concrete backends (ObjectDetectionYolo,
 * ObjectDetectionRfdetr) wrap the YOLO-ONNX and RF-DETR-ONNX submodule models
 * without re-implementing them.
 */
class ObjectDetectionBase {
public:
  virtual ~ObjectDetectionBase() = default;

  [[nodiscard]] virtual auto warmup()
      -> std::expected<void, DetectionError> = 0;

  [[nodiscard]] auto predict(const cv::Mat &image) const
      -> std::expected<PredictionResult, DetectionError>;

  [[nodiscard]] virtual auto predict(const cv::Mat &image,
                                     const InferenceParams &params) const
      -> std::expected<PredictionResult, DetectionError> = 0;

  [[nodiscard]] virtual auto activeProvider() const -> std::string = 0;

  [[nodiscard]] auto backendName() const -> std::string;
  [[nodiscard]] auto classNames() const -> const std::vector<std::string> &;
  [[nodiscard]] auto defaultParams() const -> InferenceParams;

protected:
  explicit ObjectDetectionBase(std::string backend_name);

  explicit ObjectDetectionBase(std::string backend_name,
                               InferenceParams default_params,
                               std::vector<std::string> class_names = {});

  [[nodiscard]] auto initializeBase(const DetectionConfig &config)
      -> std::expected<void, DetectionError>;

  [[nodiscard]] static auto resolveProjectPath(const std::string &path)
      -> std::string;

private:
  std::string backend_name_;
  InferenceParams default_params_;
  std::vector<std::string> class_names_;
};

} // namespace detection_cpp
