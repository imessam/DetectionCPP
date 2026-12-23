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

  static void
  postprocessEnd2End(const cv::Mat &raw, const PreprocessContext &ctx,
                     const InferenceParams &params,
                     std::vector<detectiondata::Detection> &detections);

  static void postprocessNms(const cv::Mat &raw, const PreprocessContext &ctx,
                             const InferenceParams &params,
                             std::vector<detectiondata::Detection> &detections);

  YoloOutputFormat output_format_{YoloOutputFormat::AUTO};

  static constexpr int DEFAULT_YOLO_SIZE = 640;
  static constexpr float NMS_CLASS_OFFSET = 7680.0F;
  static constexpr float PIXEL_SCALE = 1.0F / 255.0F;
  static constexpr float HALF = 0.5F;
  static constexpr size_t RGB_CHANNELS = 3U;
  static constexpr int BOX_COORD_COUNT = 4;
  static constexpr int MIN_NMS_ATTRS = 5;
  static constexpr int END2END_COLS = 6;
  static constexpr size_t END2END_SCORE_IDX = 4U;
  static constexpr size_t END2END_CLASS_IDX = 5U;
  static constexpr size_t TENSOR_DIMS_4D = 4U;
};

} // namespace detection_cpp
