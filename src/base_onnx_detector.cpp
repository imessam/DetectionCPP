#include "detection_cpp/base_onnx_detector.hpp"
#include "detection_cpp/logger.hpp"
#include "detection_cpp/utils.hpp"
#include <chrono>
#include <filesystem>
#include <stdexcept>

namespace detection_cpp {

namespace {

auto resolveProjectPath(const std::string &path) -> std::string {
  if (path.empty()) {
    return path;
  }
  const std::filesystem::path file_path(path);
  if (file_path.is_absolute() || std::filesystem::exists(file_path)) {
    return path;
  }
#ifdef SOURCE_ROOT_DETECTION
  const std::filesystem::path candidate =
      std::filesystem::path(DETCPP_XSTR(SOURCE_ROOT_DETECTION)) / file_path;
  if (std::filesystem::exists(candidate)) {
    return candidate.string();
  }
#endif
  return path;
}

} // namespace

BaseOnnxDetector::BaseOnnxDetector(const DetectionConfig &config,
                                   std::string backend_name)
    : backend_name_(std::move(backend_name)) {
  config.validate();

  const std::string model_path = resolveProjectPath(config.modelPath());
  const std::string labels_path = resolveProjectPath(config.labelsPath());
  const std::string trt_cache_path = config.trtCachePath();

  logger::info(backend_name_) << "Initializing detector backend...";
  session_ = std::make_unique<OnnxRuntimeSession>(
      model_path, config.device(), config.provider(), trt_cache_path);

  const auto input_shape = session_->getInputShape();
  if (input_shape.size() != 4) {
    throw std::runtime_error(backend_name_ +
                             ": model input must have 4D NCHW shape, got " +
                             shape_to_string(input_shape));
  }

  input_channels_ = (input_shape[1] > 0) ? static_cast<int>(input_shape[1]) : 3;
  input_height_ = (input_shape[2] > 0) ? static_cast<int>(input_shape[2]) : 0;
  input_width_ = (input_shape[3] > 0) ? static_cast<int>(input_shape[3]) : 0;

  default_params_ = config.inferenceParams();

  if (!labels_path.empty()) {
    class_names_ = loadClassNames(labels_path);
    logger::info(backend_name_) << "Loaded " << class_names_.size()
                                << " class names from " << labels_path;
  }

  session_->warmup();
}

void BaseOnnxDetector::warmup() { session_->warmup(); }

void BaseOnnxDetector::predict(
    const cv::Mat &image, std::vector<detectiondata::Detection> &detections,
    Timings &timings) const {
  predict(image, detections, timings, default_params_);
}

void BaseOnnxDetector::predict(
    const cv::Mat &image, std::vector<detectiondata::Detection> &detections,
    Timings &timings, const InferenceParams &params) const {
  auto start_total = std::chrono::high_resolution_clock::now();

  if (image.empty()) {
    throw std::invalid_argument("Input image is empty");
  }

  PreprocessContext ctx;
  ctx.origin_width = image.cols;
  ctx.origin_height = image.rows;
  ctx.input_width = input_width_;
  ctx.input_height = input_height_;

  auto start_pre = std::chrono::high_resolution_clock::now();
  cv::Mat input_tensor;
  preprocess(image, input_tensor, ctx);
  auto end_pre = std::chrono::high_resolution_clock::now();
  timings.preprocess =
      std::chrono::duration<float, std::milli>(end_pre - start_pre).count();

  auto start_run = std::chrono::high_resolution_clock::now();
  std::vector<cv::Mat> outputs;
  session_->run(input_tensor, outputs);
  auto end_run = std::chrono::high_resolution_clock::now();
  timings.ort_run =
      std::chrono::duration<float, std::milli>(end_run - start_run).count();

  auto start_post = std::chrono::high_resolution_clock::now();
  postprocess(outputs, ctx, params, detections);
  auto end_post = std::chrono::high_resolution_clock::now();
  timings.postprocess =
      std::chrono::duration<float, std::milli>(end_post - start_post).count();

  auto end_total = std::chrono::high_resolution_clock::now();
  timings.total =
      std::chrono::duration<float, std::milli>(end_total - start_total).count();
}

auto BaseOnnxDetector::backendName() const -> std::string {
  return backend_name_;
}

auto BaseOnnxDetector::activeProvider() const -> std::string {
  return session_->getActiveProvider();
}

auto BaseOnnxDetector::classNames() const -> const std::vector<std::string> & {
  return class_names_;
}

auto BaseOnnxDetector::defaultParams() const -> InferenceParams {
  return default_params_;
}

} // namespace detection_cpp
