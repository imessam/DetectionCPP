#pragma once

#include "detection_cpp/base_onnx_detector.hpp"
#include <array>

namespace detection_cpp {

class DetectorRfdetr final : public BaseOnnxDetector {
public:
  explicit DetectorRfdetr(const DetectionConfig &config);

private:
  void preprocess(const cv::Mat &image, cv::Mat &input_tensor,
                  PreprocessContext &ctx) const override;

  void postprocess(const std::vector<cv::Mat> &outputs,
                   const PreprocessContext &ctx, const InferenceParams &params,
                   std::vector<detectiondata::Detection> &detections)
      const override;

  static constexpr std::array<float, 3> MEANS = {0.485F, 0.456F, 0.406F};
  static constexpr std::array<float, 3> STDS = {0.229F, 0.224F, 0.225F};
};

} // namespace detection_cpp
