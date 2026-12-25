#pragma once

#include "detection.h"
#include "onnx_runtime/onnx_types.hpp"
#include <cstdint>
#include <vector>

namespace detection_cpp {

using onnx_rt::OnnxError;
using onnx_rt::OnnxUtils;
using onnx_rt::Provider;

/**
 * @brief Error codes returned by DetectionCPP operations.
 */
enum class DetectionError : std::uint8_t {
  ConfigError,
  InvalidConfig,
  UnknownBackend,
  InvalidBackend,
  InvalidOutputFormat,
  ModelInitFailed,
  WarmupFailed,
  EmptyImage,
  InferenceFailed,
  FileNotFound,
  SaveFailed
};

/**
 * @brief Per-stage latency measurements in milliseconds.
 */
struct Timings {
  float preprocess{0.0F};
  float ort_run{0.0F};
  float postprocess{0.0F};
  float total{0.0F};
};

/**
 * @brief Per-call or default inference filtering parameters.
 */
struct InferenceParams {
  float conf_threshold{0.25F};
  float iou_threshold{0.45F};
  int max_number_boxes{50};
};

/**
 * @brief Value returned by ObjectDetectionBase::predict().
 */
struct PredictionResult {
  std::vector<detectiondata::Detection> detections;
  Timings timings;
};

} // namespace detection_cpp
