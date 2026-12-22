#pragma once

#include "detection.h"
#include "detection_cpp/types.hpp"
#include <opencv2/opencv.hpp>
#include <string>
#include <vector>

namespace detection_cpp {

/**
 * @brief Abstract interface implemented by all object detectors.
 */
class IDetector {
public:
  virtual ~IDetector() = default;

  virtual void warmup() = 0;

  virtual void predict(const cv::Mat &image,
                       std::vector<detectiondata::Detection> &detections,
                       Timings &timings) const = 0;

  virtual void predict(const cv::Mat &image,
                       std::vector<detectiondata::Detection> &detections,
                       Timings &timings,
                       const InferenceParams &params) const = 0;

  [[nodiscard]] virtual auto backendName() const -> std::string = 0;
  [[nodiscard]] virtual auto activeProvider() const -> std::string = 0;
  [[nodiscard]] virtual auto classNames() const
      -> const std::vector<std::string> & = 0;
  [[nodiscard]] virtual auto defaultParams() const -> InferenceParams = 0;
};

} // namespace detection_cpp
