#pragma once

#include <cstdint>
#include <string>
#include <string_view>

namespace detection_cpp {

/**
 * @brief Preferred ONNX Runtime execution provider filter.
 */
enum class Provider : std::uint8_t { AUTO, TensorRT, CUDA, CPU };

[[nodiscard]] auto providerFromString(std::string_view provider) -> Provider;
[[nodiscard]] auto providerToString(Provider provider) -> std::string_view;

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
  int max_number_boxes{300};
};

/**
 * @brief Per-call geometry context passed from preprocess() to postprocess().
 *
 * Kept strictly local to each predict() call so concurrent calls remain
 * completely thread-safe.
 */
struct PreprocessContext {
  int origin_width{0};
  int origin_height{0};
  float ratio{1.0F};
  float pad_x{0.0F};
  float pad_y{0.0F};
  int input_width{0};
  int input_height{0};
};

} // namespace detection_cpp
