#pragma once

#include "detection_cpp/base_onnx_detector.hpp"
#include <array>

namespace detection_cpp {

class DetectorRfdetr final : public BaseOnnxDetector {
public:
  explicit DetectorRfdetr(const DetectionConfig &config);

private:
  struct ResolvedOutputs {
    cv::Mat boxes;
    cv::Mat logits;
    cv::Mat masks;
  };

  void preprocess(const cv::Mat &image, cv::Mat &input_tensor,
                  PreprocessContext &ctx) const override;

  void postprocess(const std::vector<cv::Mat> &outputs,
                   const PreprocessContext &ctx, const InferenceParams &params,
                   std::vector<detectiondata::Detection> &detections)
      const override;

  [[nodiscard]] auto resolveOutputs(const std::vector<cv::Mat> &outputs) const
      -> ResolvedOutputs;

  [[nodiscard]] static auto extractMask(const cv::Mat &masks, int det_idx,
                                        const PreprocessContext &ctx)
      -> detectiondata::Mask;

  static constexpr std::array<float, 3> MEANS = {0.485F, 0.456F, 0.406F};
  static constexpr std::array<float, 3> STDS = {0.229F, 0.224F, 0.225F};
  static constexpr double PIXEL_MAX_DOUBLE = 255.0;
  static constexpr float PIXEL_MAX_FLOAT = 255.0F;
  static constexpr float SIGMOID_CLAMP = 88.0F;
  static constexpr float HALF = 0.5F;
  static constexpr double MASK_THRESHOLD_MAX = 255.0;
  static constexpr size_t RGB_CHANNELS = 3U;
  static constexpr size_t BOX_COORDS = 4U;
  static constexpr size_t TENSOR_DIMS_4D = 4U;
  static constexpr size_t MASK_DIMS_2D = 2U;
};

} // namespace detection_cpp
