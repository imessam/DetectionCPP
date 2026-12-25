#include "detection_cpp/object_detection_rfdetr.hpp"
#include "rfdetr_model.hpp"
#include <memory>

namespace detection_cpp {

ObjectDetectionRfdetr::ObjectDetectionRfdetr(const DetectionConfig &config)
    : ObjectDetectionBase(config, BACKEND_NAME) {
  model_ = std::make_unique<rfdetr::RFDETRModel>(
      resolveProjectPath(config.modelPath()), config.device(),
      config.provider(), config.trtCachePath());
}

ObjectDetectionRfdetr::~ObjectDetectionRfdetr() = default;
ObjectDetectionRfdetr::ObjectDetectionRfdetr(
    ObjectDetectionRfdetr &&) noexcept = default;
auto ObjectDetectionRfdetr::operator=(ObjectDetectionRfdetr &&) noexcept
    -> ObjectDetectionRfdetr & = default;

void ObjectDetectionRfdetr::warmup() { model_->warmup(); }

void ObjectDetectionRfdetr::predict(
    const cv::Mat &image, std::vector<detectiondata::Detection> &detections,
    Timings &timings, const InferenceParams &params) const {
  rfdetr::Timings rf_timings;
  model_->predict(image, detections, rf_timings, params.conf_threshold,
                  params.max_number_boxes);
  timings.preprocess = rf_timings.preprocess;
  timings.ort_run = rf_timings.ort_run;
  timings.postprocess = rf_timings.postprocess;
  timings.total = rf_timings.total;
}

auto ObjectDetectionRfdetr::activeProvider() const -> std::string {
  return model_->getActiveProvider();
}

} // namespace detection_cpp
