#pragma once

#include "detection_cpp/detection_config.hpp"
#include "detection_cpp/idetector.hpp"
#include "detection_cpp/onnx_runtime.hpp"
#include <memory>
#include <string>
#include <vector>

namespace detection_cpp {

/**
 * @brief Template Method base class encapsulating shared ONNX Runtime lifecycle.
 *
 * Subclasses (e.g. YoloDetector, RfdetrDetector) only implement preprocess()
 * and postprocess().
 */
class BaseOnnxDetector : public IDetector {
public:
  explicit BaseOnnxDetector(const DetectionConfig &config,
                            std::string backend_name);

  void warmup() override;

  void predict(const cv::Mat &image,
               std::vector<detectiondata::Detection> &detections,
               Timings &timings) const final;

  void predict(const cv::Mat &image,
               std::vector<detectiondata::Detection> &detections,
               Timings &timings,
               const InferenceParams &params) const final;

  [[nodiscard]] auto backendName() const -> std::string final;
  [[nodiscard]] auto activeProvider() const -> std::string final;
  [[nodiscard]] auto classNames() const
      -> const std::vector<std::string> & final;
  [[nodiscard]] auto defaultParams() const -> InferenceParams final;

protected:
  virtual void preprocess(const cv::Mat &image, cv::Mat &input_tensor,
                          PreprocessContext &ctx) const = 0;

  virtual void postprocess(const std::vector<cv::Mat> &outputs,
                           const PreprocessContext &ctx,
                           const InferenceParams &params,
                           std::vector<detectiondata::Detection> &detections)
      const = 0;

  [[nodiscard]] auto inputChannels() const noexcept -> int {
    return input_channels_;
  }
  [[nodiscard]] auto inputHeight() const noexcept -> int {
    return input_height_;
  }
  [[nodiscard]] auto inputWidth() const noexcept -> int { return input_width_; }
  [[nodiscard]] auto outputNames() const -> const std::vector<std::string> & {
    return session_->getOutputNames();
  }

private:
  std::string backend_name_;
  std::unique_ptr<OnnxRuntimeSession> session_;
  std::vector<std::string> class_names_;
  InferenceParams default_params_;
  int input_channels_{3};
  int input_height_{0};
  int input_width_{0};
};

} // namespace detection_cpp
