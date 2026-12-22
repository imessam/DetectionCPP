#include "detection_cpp/utils.hpp"
#include "detection_cpp/logger.hpp"
#include "detection_cv.hpp"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <stdexcept>

namespace detection_cpp {

auto tensor_type_to_string(ONNXTensorElementDataType type) -> const char * {
  switch (type) {
  case ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT:
    return "float";
  case ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8:
    return "uint8";
  case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT8:
    return "int8";
  case ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT16:
    return "uint16";
  case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT16:
    return "int16";
  case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32:
    return "int32";
  case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64:
    return "int64";
  case ONNX_TENSOR_ELEMENT_DATA_TYPE_STRING:
    return "string";
  case ONNX_TENSOR_ELEMENT_DATA_TYPE_BOOL:
    return "bool";
  case ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16:
    return "float16";
  case ONNX_TENSOR_ELEMENT_DATA_TYPE_DOUBLE:
    return "double";
  case ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT32:
    return "uint32";
  case ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT64:
    return "uint64";
  case ONNX_TENSOR_ELEMENT_DATA_TYPE_BFLOAT16:
    return "bfloat16";
  default:
    return "unknown";
  }
}

auto shape_to_string(const std::vector<int64_t> &shape) -> std::string {
  std::ostringstream ss;
  ss << "[";
  for (size_t i = 0; i < shape.size(); ++i) {
    if (i > 0) {
      ss << ", ";
    }
    ss << shape[i];
  }
  ss << "]";
  return ss.str();
}

void letterBox(const cv::Mat &image, cv::Mat &out_image,
               const cv::Size &target_size, PreprocessContext &ctx,
               const cv::Scalar &pad_color) {
  const auto orig_w = static_cast<float>(image.cols);
  const auto orig_h = static_cast<float>(image.rows);
  const auto target_w = static_cast<float>(target_size.width);
  const auto target_h = static_cast<float>(target_size.height);

  const float ratio = std::min(target_h / orig_h, target_w / orig_w);
  const int new_unpad_w = static_cast<int>(std::round(orig_w * ratio));
  const int new_unpad_h = static_cast<int>(std::round(orig_h * ratio));

  const float dw = (target_w - static_cast<float>(new_unpad_w)) * 0.5F;
  const float dh = (target_h - static_cast<float>(new_unpad_h)) * 0.5F;

  cv::Mat resized;
  if (image.cols != new_unpad_w || image.rows != new_unpad_h) {
    cv::resize(image, resized, cv::Size(new_unpad_w, new_unpad_h), 0, 0,
               cv::INTER_LINEAR);
  } else {
    resized = image;
  }

  constexpr float kMargin = 0.1F;
  const int top = static_cast<int>(std::round(dh - kMargin));
  int bottom = static_cast<int>(std::round(dh + kMargin));
  const int left = static_cast<int>(std::round(dw - kMargin));
  int right = static_cast<int>(std::round(dw + kMargin));

  bottom += target_size.height - (new_unpad_h + top + bottom);
  right += target_size.width - (new_unpad_w + left + right);

  cv::copyMakeBorder(resized, out_image, top, bottom, left, right,
                     cv::BORDER_CONSTANT, pad_color);

  ctx.origin_width = image.cols;
  ctx.origin_height = image.rows;
  ctx.ratio = ratio;
  ctx.pad_x = (target_w - (orig_w * ratio)) * 0.5F;
  ctx.pad_y = (target_h - (orig_h * ratio)) * 0.5F;
  ctx.input_width = target_size.width;
  ctx.input_height = target_size.height;
}

auto scaleBoxFromLetterbox(float x1, float y1, float x2, float y2,
                           const PreprocessContext &ctx) -> cv::Rect2f {
  const float inv_ratio = ctx.ratio > 0.0F ? (1.0F / ctx.ratio) : 1.0F;
  const auto max_w = static_cast<float>(ctx.origin_width);
  const auto max_h = static_cast<float>(ctx.origin_height);

  const float sx1 = std::clamp((x1 - ctx.pad_x) * inv_ratio, 0.0F, max_w);
  const float sy1 = std::clamp((y1 - ctx.pad_y) * inv_ratio, 0.0F, max_h);
  const float sx2 = std::clamp((x2 - ctx.pad_x) * inv_ratio, 0.0F, max_w);
  const float sy2 = std::clamp((y2 - ctx.pad_y) * inv_ratio, 0.0F, max_h);

  return {sx1, sy1, std::max(0.0F, sx2 - sx1), std::max(0.0F, sy2 - sy1)};
}

void nmsBoxes(const std::vector<cv::Rect2f> &boxes,
              const std::vector<float> &scores, float score_threshold,
              float iou_threshold, std::vector<int> &indices) {
  indices.clear();
  const size_t num_boxes = boxes.size();
  if (num_boxes == 0 || scores.size() != num_boxes) {
    return;
  }

  std::vector<int> sorted;
  sorted.reserve(num_boxes);
  for (size_t i = 0; i < num_boxes; ++i) {
    if (scores[i] > score_threshold) {
      sorted.push_back(static_cast<int>(i));
    }
  }
  if (sorted.empty()) {
    return;
  }

  std::sort(sorted.begin(), sorted.end(),
            [&scores](int a, int b) { return scores[a] > scores[b]; });

  std::vector<float> areas(num_boxes, 0.0F);
  for (size_t i = 0; i < num_boxes; ++i) {
    areas[i] = std::max(0.0F, boxes[i].width) * std::max(0.0F, boxes[i].height);
  }

  std::vector<uint8_t> suppressed(num_boxes, 0);
  for (size_t i = 0; i < sorted.size(); ++i) {
    const int curr = sorted[i];
    if (suppressed[curr] != 0) {
      continue;
    }
    indices.push_back(curr);

    const auto &b1 = boxes[curr];
    const float x1_max = b1.x;
    const float y1_max = b1.y;
    const float x2_max = b1.x + b1.width;
    const float y2_max = b1.y + b1.height;
    const float area1 = areas[curr];

    for (size_t j = i + 1; j < sorted.size(); ++j) {
      const int cand = sorted[j];
      if (suppressed[cand] != 0) {
        continue;
      }
      const auto &b2 = boxes[cand];
      const float iw =
          std::min(x2_max, b2.x + b2.width) - std::max(x1_max, b2.x);
      const float ih =
          std::min(y2_max, b2.y + b2.height) - std::max(y1_max, b2.y);
      if (iw <= 0.0F || ih <= 0.0F) {
        continue;
      }
      const float inter = iw * ih;
      const float union_area = area1 + areas[cand] - inter;
      const float iou = union_area > 0.0F ? (inter / union_area) : 0.0F;
      if (iou > iou_threshold) {
        suppressed[cand] = 1;
      }
    }
  }
}

void boxCxcywhToXyxyn(const cv::Mat &boxes, cv::Mat &output) {
  CV_Assert(boxes.type() == CV_32F && boxes.cols == 4);
  output.create(boxes.size(), boxes.type());
  for (int i = 0; i < boxes.rows; ++i) {
    const float *src = boxes.ptr<float>(i);
    float *dst = output.ptr<float>(i);
    const float hw = src[2] * 0.5F;
    const float hh = src[3] * 0.5F;
    dst[0] = src[0] - hw;
    dst[1] = src[1] - hh;
    dst[2] = src[0] + hw;
    dst[3] = src[1] + hh;
  }
}

void boxCxcywhToXywh(const cv::Mat &boxes, cv::Mat &output) {
  CV_Assert(boxes.type() == CV_32F && boxes.cols == 4);
  output.create(boxes.size(), boxes.type());
  for (int i = 0; i < boxes.rows; ++i) {
    const float *src = boxes.ptr<float>(i);
    float *dst = output.ptr<float>(i);
    dst[0] = src[0] - (src[2] * 0.5F);
    dst[1] = src[1] - (src[3] * 0.5F);
    dst[2] = src[2];
    dst[3] = src[3];
  }
}

auto loadClassNames(const std::string &path) -> std::vector<std::string> {
  std::vector<std::string> names;
  if (path.empty()) {
    return names;
  }
  std::ifstream infile(path);
  if (!infile) {
    logger::warn("detection_cpp::utils")
        << "Failed to open class names file: " << path;
    return names;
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

void drawDetections(const cv::Mat &image,
                    const std::vector<detectiondata::Detection> &detections,
                    cv::Mat &output,
                    const std::vector<std::string> &class_names, double fps) {
  output = image.clone();

  auto class_color = [](int id) -> cv::Scalar {
    const auto h = static_cast<uint32_t>(id) * 2654435761U;
    return cv::Scalar((h & 0xFFU), ((h >> 8U) & 0xFFU), ((h >> 16U) & 0xFFU));
  };

  cv::Mat overlay;
  bool has_masks = false;
  for (const auto &det : detections) {
    if (!det.mask.empty()) {
      cv::Mat mask_view = detectiondata::maskToCvMatView(det.mask);
      if (mask_view.size() == output.size()) {
        if (!has_masks) {
          overlay = output.clone();
          has_masks = true;
        }
        overlay.setTo(class_color(det.class_id), mask_view);
      }
    }
  }
  if (has_masks) {
    cv::addWeighted(overlay, 0.5, output, 0.5, 0.0, output);
  }

  for (const auto &det : detections) {
    const auto &box = det.box;
    const cv::Scalar color = class_color(det.class_id);
    cv::rectangle(output,
                  cv::Rect(box.x_left, box.y_top, box.width, box.height), color,
                  2);

    std::string label;
    if (det.class_id >= 0 &&
        static_cast<size_t>(det.class_id) < class_names.size()) {
      label = class_names[static_cast<size_t>(det.class_id)];
    } else {
      label = "class_" + std::to_string(det.class_id);
    }
    std::ostringstream oss;
    oss << label << " " << std::fixed << std::setprecision(2) << det.conf;
    const std::string text = oss.str();

    int baseline = 0;
    const cv::Size text_size =
        cv::getTextSize(text, cv::FONT_HERSHEY_SIMPLEX, 0.55, 1, &baseline);
    const int label_top = std::max(0, box.y_top - text_size.height - 6);
    cv::rectangle(output, cv::Point(box.x_left, label_top),
                  cv::Point(box.x_left + text_size.width + 6,
                            label_top + text_size.height + 6),
                  color, -1);
    cv::putText(output, text,
                cv::Point(box.x_left + 3, label_top + text_size.height + 2),
                cv::FONT_HERSHEY_SIMPLEX, 0.55, cv::Scalar(255, 255, 255), 1,
                cv::LINE_AA);
  }

  if (fps >= 0.0) {
    std::ostringstream oss;
    oss << "FPS: " << std::fixed << std::setprecision(1) << fps;
    cv::putText(output, oss.str(), cv::Point(20, 40), cv::FONT_HERSHEY_SIMPLEX,
                1.2, cv::Scalar(0, 255, 0), 2);
  }
}

void saveDetections(const cv::Mat &image,
                    const std::vector<detectiondata::Detection> &detections,
                    const std::string &save_path,
                    const std::vector<std::string> &class_names) {
  cv::Mat result;
  drawDetections(image, detections, result, class_names, -1.0);
  const std::filesystem::path p(save_path);
  if (p.has_parent_path() && !p.parent_path().empty()) {
    std::filesystem::create_directories(p.parent_path());
  }
  if (!cv::imwrite(save_path, result)) {
    throw std::runtime_error("Failed to save annotated image to: " + save_path);
  }
}

} // namespace detection_cpp
