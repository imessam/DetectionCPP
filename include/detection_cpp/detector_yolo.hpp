#pragma once

#include "detection_cpp/base_onnx_detector.hpp"
#include <cstdint>
#include <string_view>

namespace detection_cpp {

enum class YoloOutputFormat : std::uint8_t { AUTO, NMS, END2END };

[[nodiscard]] auto yoloOutputFormatFromString(std::string_view fmt)
    -> YoloOutputFormat;

class DetectorYolo final : public BaseOnnxDetector {
public:
  explicit DetectorYolo(const DetectionConfig &config);

private:
  void preprocess(const cv::Mat &image, cv::Mat &input_tensor,
                  PreprocessContext &ctx) const override;

  void postprocess(const std::vector<cv::Mat> &outputs,
                   const PreprocessContext &ctx, const InferenceParams &params,
                   std::vector<detectiondata::Detection> &detections)
      const override;

  YoloOutputFormat output_format_{YoloOutputFormat::AUTO};
};

} // namespace detection_cpp
