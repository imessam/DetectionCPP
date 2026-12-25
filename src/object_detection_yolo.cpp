#include "detection_cpp/object_detection_yolo.hpp"
#include "yolo_model.hpp"
#include <memory>

namespace detection_cpp {

ObjectDetectionYolo::ObjectDetectionYolo(const DetectionConfig &config)
    : ObjectDetectionBase(config, BACKEND_NAME) {
  const auto output_format = yolo::outputFormatFromString(
      config.extraParam(KEY_OUTPUT_FORMAT, DEFAULT_OUTPUT_FORMAT));
  model_ = std::make_unique<yolo::YOLOModel>(
      resolveProjectPath(config.modelPath()), config.device(),
      config.provider(), config.trtCachePath(), "", output_format);
}

ObjectDetectionYolo::~ObjectDetectionYolo() = default;
ObjectDetectionYolo::ObjectDetectionYolo(ObjectDetectionYolo &&) noexcept =
    default;
auto ObjectDetectionYolo::operator=(ObjectDetectionYolo &&) noexcept
    -> ObjectDetectionYolo & = default;

void ObjectDetectionYolo::warmup() { model_->warmup(); }

void ObjectDetectionYolo::predict(
    const cv::Mat &image, std::vector<detectiondata::Detection> &detections,
    Timings &timings, const InferenceParams &params) const {
  yolo::Timings yolo_timings;
  model_->predict(image, detections, yolo_timings, params.conf_threshold,
                  params.iou_threshold, params.max_number_boxes);
  timings.preprocess = yolo_timings.preprocess;
  timings.ort_run = yolo_timings.ort_run;
  timings.postprocess = yolo_timings.postprocess;
  timings.total = yolo_timings.total;
}

auto ObjectDetectionYolo::activeProvider() const -> std::string {
  return model_->getActiveProvider();
}

} // namespace detection_cpp
