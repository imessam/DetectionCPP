#include "detection_cpp/utils.hpp"
#include "detection_cv.hpp"
#include <algorithm>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <logger.h>
#include <sstream>
#include <string>
#include <utility>

namespace detection_cpp {

auto DetectionUtils::classColor(int class_id) -> cv::Scalar {
  const auto hash = static_cast<uint32_t>(class_id) * KNUTH_HASH_PRIME;
  return {static_cast<double>(hash & BYTE_MASK),
          static_cast<double>((hash >> GREEN_SHIFT) & BYTE_MASK),
          static_cast<double>((hash >> RED_SHIFT) & BYTE_MASK)};
}

auto DetectionUtils::loadClassNames(std::string_view path)
    -> std::expected<std::vector<std::string>, DetectionError> {
  std::vector<std::string> names;
  if (path.empty()) {
    return names;
  }
  const std::string path_str(path);
  std::ifstream infile(path_str);
  if (!infile) {
    logger::warn(LOG_TAG) << "Failed to open class names file: " << path;
    return std::unexpected(DetectionError::FileNotFound);
  }
  std::string line;
  while (std::getline(infile, line)) {
    if (!line.empty() && line.back() == '\r') {
      line.pop_back();
    }
    if (!line.empty()) {
      names.emplace_back(std::move(line));
    }
  }
  return names;
}

auto DetectionUtils::drawDetections(
    const cv::Mat &image,
    const std::vector<detectiondata::Detection> &detections,
    const std::vector<std::string> &class_names, double fps)
    -> std::expected<cv::Mat, DetectionError> {
  if (image.empty()) {
    logger::err(LOG_TAG) << "drawDetections: input image is empty";
    return std::unexpected(DetectionError::EmptyImage);
  }

  cv::Mat output = image.clone();
  cv::Mat overlay;
  bool has_masks = false;
  for (const auto &det : detections) {
    if (!det.mask.empty()) {
      const auto mask_view = detectiondata::DetectionCv::maskToCvMatView(det.mask);
      if (mask_view && mask_view->size() == output.size()) {
        if (!has_masks) {
          overlay = output.clone();
          has_masks = true;
        }
        overlay.setTo(classColor(det.class_id), *mask_view);
      }
    }
  }
  if (has_masks) {
    cv::addWeighted(overlay, MASK_BLEND_ALPHA, output, 1.0 - MASK_BLEND_ALPHA,
                    0.0, output);
  }

  for (const auto &det : detections) {
    const auto &box = det.box;
    const cv::Scalar color = classColor(det.class_id);
    cv::rectangle(output, cv::Rect(box.x_left, box.y_top, box.width, box.height),
                  color, BOX_THICKNESS);

    std::string label;
    if (det.class_id >= 0 &&
        static_cast<size_t>(det.class_id) < class_names.size()) {
      label = class_names[static_cast<size_t>(det.class_id)];
    } else {
      label = "class_" + std::to_string(det.class_id);
    }
    std::ostringstream stream;
    stream << label << " " << std::fixed << std::setprecision(2) << det.conf;
    const std::string text = stream.str();

    int baseline = 0;
    const cv::Size text_size = cv::getTextSize(
        text, cv::FONT_HERSHEY_SIMPLEX, LABEL_FONT_SCALE, 1, &baseline);
    const int label_top =
        std::max(0, box.y_top - text_size.height - LABEL_PAD_PX);
    cv::rectangle(output, cv::Point(box.x_left, label_top),
                  cv::Point(box.x_left + text_size.width + LABEL_PAD_PX,
                            label_top + text_size.height + LABEL_PAD_PX),
                  color, -1);
    cv::putText(output, text,
                cv::Point(box.x_left + LABEL_TEXT_OFFSET_X,
                          label_top + text_size.height + LABEL_TEXT_OFFSET_Y),
                cv::FONT_HERSHEY_SIMPLEX, LABEL_FONT_SCALE,
                cv::Scalar(MAX_CHANNEL_VALUE, MAX_CHANNEL_VALUE,
                           MAX_CHANNEL_VALUE),
                1, cv::LINE_AA);
  }

  if (fps >= 0.0) {
    std::ostringstream stream;
    stream << "FPS: " << std::fixed << std::setprecision(1) << fps;
    cv::putText(output, stream.str(), cv::Point(FPS_ORG_X, FPS_ORG_Y),
                cv::FONT_HERSHEY_SIMPLEX, FPS_FONT_SCALE,
                cv::Scalar(0, MAX_CHANNEL_VALUE, 0), FPS_THICKNESS);
  }
  return output;
}

auto DetectionUtils::saveDetections(
    const cv::Mat &image,
    const std::vector<detectiondata::Detection> &detections,
    std::string_view save_path, const std::vector<std::string> &class_names)
    -> std::expected<void, DetectionError> {
  const auto rendered = drawDetections(image, detections, class_names, -1.0);
  if (!rendered) {
    return std::unexpected(rendered.error());
  }
  const std::string path_str(save_path);
  const std::filesystem::path out_path(path_str);
  if (out_path.has_parent_path() && !out_path.parent_path().empty()) {
    std::filesystem::create_directories(out_path.parent_path());
  }
  if (!cv::imwrite(path_str, *rendered)) {
    logger::err(LOG_TAG) << "Failed to save annotated image to: " << save_path;
    return std::unexpected(DetectionError::SaveFailed);
  }
  return {};
}

} // namespace detection_cpp
