#pragma once

#include "onnx_runtime/onnx_types.hpp"
#include <cstdint>
#include <string>
#include <string_view>

namespace detection_cpp {

using onnx_rt::Provider;
using onnx_rt::providerFromString;
using onnx_rt::providerToString;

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

} // namespace detection_cpp
