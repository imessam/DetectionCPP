#pragma once

#include "detection.h"
#include "detection_cpp/detection_config.hpp"
#include "detection_cpp/types.hpp"
#include <opencv2/opencv.hpp>
#include <string>
#include <vector>

namespace detection_cpp {

/**
 * @brief Common base class for all object detection backends.
 *
 * Holds shared configuration metadata (backend name, default filtering
 * parameters, loaded class labels) and exposes a uniform inference contract.
 * Concrete backends (ObjectDetectionYolo, ObjectDetectionRfdetr) wrap the
 * YOLO-ONNX and RF-DETR-ONNX submodule models without re-implementing them.
 */
class ObjectDetectionBase {
public:
  explicit ObjectDetectionBase(const DetectionConfig &config,
                               std::string backend_name);

  explicit ObjectDetectionBase(std::string backend_name,
                               InferenceParams default_params = {},
                               std::vector<std::string> class_names = {});

  virtual ~ObjectDetectionBase() = default;

  virtual void warmup() = 0;

  void predict(const cv::Mat &image,
               std::vector<detectiondata::Detection> &detections,
               Timings &timings) const;

  virtual void predict(const cv::Mat &image,
                       std::vector<detectiondata::Detection> &detections,
                       Timings &timings,
                       const InferenceParams &params) const = 0;

  [[nodiscard]] virtual auto activeProvider() const -> std::string = 0;

  [[nodiscard]] auto backendName() const -> std::string;
  [[nodiscard]] auto classNames() const -> const std::vector<std::string> &;
  [[nodiscard]] auto defaultParams() const -> InferenceParams;

protected:
  [[nodiscard]] static auto resolveProjectPath(const std::string &path)
      -> std::string;

private:
  std::string backend_name_;
  InferenceParams default_params_;
  std::vector<std::string> class_names_;
};

} // namespace detection_cpp
