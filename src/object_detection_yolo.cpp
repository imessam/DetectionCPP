#include "detection_cpp/object_detection_yolo.hpp"
#include "yolo_model.hpp"
#include <logger.h>
#include <memory>
#include <utility>

namespace detection_cpp {

ObjectDetectionYolo::ObjectDetectionYolo(PrivateTag /*tag*/)
    : ObjectDetectionBase(BACKEND_NAME) {}

ObjectDetectionYolo::~ObjectDetectionYolo() = default;
ObjectDetectionYolo::ObjectDetectionYolo(ObjectDetectionYolo &&) noexcept =
    default;
auto ObjectDetectionYolo::operator=(ObjectDetectionYolo &&) noexcept
    -> ObjectDetectionYolo & = default;

auto ObjectDetectionYolo::create(const DetectionConfig &config)
    -> std::expected<std::unique_ptr<ObjectDetectionYolo>, DetectionError> {
  auto instance = std::make_unique<ObjectDetectionYolo>(PrivateTag{});
  if (const auto init_res = instance->initializeBase(config); !init_res) {
    return std::unexpected(init_res.error());
  }
  const auto provider = config.provider();
  if (!provider) {
    return std::unexpected(provider.error());
  }
  const auto output_format = yolo::YoloUtils::outputFormatFromString(
      config.extraParam(KEY_OUTPUT_FORMAT, DEFAULT_OUTPUT_FORMAT));
  if (!output_format) {
    logger::err(LOG_TAG)
        << "Invalid YOLO output_format: "
        << yolo::YoloUtils::errorToString(output_format.error());
    return std::unexpected(DetectionError::InvalidOutputFormat);
  }

  auto created = yolo::YOLOModel::create(
      resolveProjectPath(config.modelPath()), config.device(), *provider,
      config.trtCachePath(), "", *output_format);
  if (!created) {
    logger::err(LOG_TAG) << "Failed to initialize YOLO model: "
                         << yolo::YoloUtils::errorToString(created.error());
    return std::unexpected(DetectionError::ModelInitFailed);
  }
  instance->model_ = std::move(*created);
  return instance;
}

auto ObjectDetectionYolo::warmup() -> std::expected<void, DetectionError> {
  if (!model_) {
    return std::unexpected(DetectionError::ModelInitFailed);
  }
  if (const auto warm = model_->warmup(); !warm) {
    logger::err(LOG_TAG) << "YOLO warmup failed: "
                         << yolo::YoloUtils::errorToString(warm.error());
    return std::unexpected(DetectionError::WarmupFailed);
  }
  return {};
}

auto ObjectDetectionYolo::predict(const cv::Mat &image,
                                  const InferenceParams &params) const
    -> std::expected<PredictionResult, DetectionError> {
  if (!model_) {
    return std::unexpected(DetectionError::ModelInitFailed);
  }
  auto res = model_->predict(image, params.conf_threshold, params.iou_threshold,
                             params.max_number_boxes);
  if (!res) {
    logger::err(LOG_TAG) << "YOLO inference failed: "
                         << yolo::YoloUtils::errorToString(res.error());
    if (res.error() == yolo::YoloError::EmptyImage) {
      return std::unexpected(DetectionError::EmptyImage);
    }
    return std::unexpected(DetectionError::InferenceFailed);
  }
  PredictionResult out;
  out.detections = std::move(res->detections);
  out.timings.preprocess = res->timings.preprocess;
  out.timings.ort_run = res->timings.ort_run;
  out.timings.postprocess = res->timings.postprocess;
  out.timings.total = res->timings.total;
  return out;
}

auto ObjectDetectionYolo::activeProvider() const -> std::string {
  return model_->getActiveProvider();
}

} // namespace detection_cpp
