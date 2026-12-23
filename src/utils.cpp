#include "detection_cpp/utils.hpp"
#include "detection_cpp/logger.hpp"
#include "detection_cv.hpp"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <span>
#include <sstream>
#include <stdexcept>

namespace detection_cpp {

namespace {

class UtilsDetail {
public:
  static auto classColor(int class_id) -> cv::Scalar {
    const auto hash = static_cast<uint32_t>(class_id) * KNUTH_HASH_PRIME;
    return {static_cast<double>(hash & BYTE_MASK),
            static_cast<double>((hash >> GREEN_SHIFT) & BYTE_MASK),
            static_cast<double>((hash >> RED_SHIFT) & BYTE_MASK)};
  }

  static void letterBox(const cv::Mat &image, cv::Mat &out_image,
                        const cv::Size &target_size, PreprocessContext &ctx,
                        const cv::Scalar &pad_color) {
    const auto orig_w = static_cast<float>(image.cols);
    const auto orig_h = static_cast<float>(image.rows);
    const auto target_w = static_cast<float>(target_size.width);
    const auto target_h = static_cast<float>(target_size.height);

    const float ratio = std::min(target_h / orig_h, target_w / orig_w);
    const int new_unpad_w = static_cast<int>(std::round(orig_w * ratio));
    const int new_unpad_h = static_cast<int>(std::round(orig_h * ratio));

    const float pad_w = (target_w - static_cast<float>(new_unpad_w)) * HALF;
    const float pad_h = (target_h - static_cast<float>(new_unpad_h)) * HALF;

    cv::Mat resized;
    if (image.cols != new_unpad_w || image.rows != new_unpad_h) {
      cv::resize(image, resized, cv::Size(new_unpad_w, new_unpad_h), 0, 0,
                 cv::INTER_LINEAR);
    } else {
      resized = image;
    }

    const int top = static_cast<int>(std::round(pad_h - LETTERBOX_ROUND_MARGIN));
    int bottom = static_cast<int>(std::round(pad_h + LETTERBOX_ROUND_MARGIN));
    const int left = static_cast<int>(std::round(pad_w - LETTERBOX_ROUND_MARGIN));
    int right = static_cast<int>(std::round(pad_w + LETTERBOX_ROUND_MARGIN));

    bottom += target_size.height - (new_unpad_h + top + bottom);
    right += target_size.width - (new_unpad_w + left + right);

    cv::copyMakeBorder(resized, out_image, top, bottom, left, right,
                       cv::BORDER_CONSTANT, pad_color);

    ctx.origin_width = image.cols;
    ctx.origin_height = image.rows;
    ctx.ratio = ratio;
    ctx.pad_x = (target_w - (orig_w * ratio)) * HALF;
    ctx.pad_y = (target_h - (orig_h * ratio)) * HALF;
    ctx.input_width = target_size.width;
    ctx.input_height = target_size.height;
  }

  static void convertCxcywhToXyxyn(const cv::Mat &boxes, cv::Mat &output) {
    CV_Assert(boxes.type() == CV_32F && boxes.cols == static_cast<int>(BOX_COORDS));
    output.create(boxes.size(), boxes.type());
    for (int row = 0; row < boxes.rows; ++row) {
      const std::span<const float> src(boxes.ptr<float>(row), BOX_COORDS);
      const std::span<float> dst(output.ptr<float>(row), BOX_COORDS);
      const float half_w = src[2] * HALF;
      const float half_h = src[3] * HALF;
      dst[0] = src[0] - half_w;
      dst[1] = src[1] - half_h;
      dst[2] = src[0] + half_w;
      dst[3] = src[1] + half_h;
    }
  }

  static void convertCxcywhToXywh(const cv::Mat &boxes, cv::Mat &output) {
    CV_Assert(boxes.type() == CV_32F && boxes.cols == static_cast<int>(BOX_COORDS));
    output.create(boxes.size(), boxes.type());
    for (int row = 0; row < boxes.rows; ++row) {
      const std::span<const float> src(boxes.ptr<float>(row), BOX_COORDS);
      const std::span<float> dst(output.ptr<float>(row), BOX_COORDS);
      dst[0] = src[0] - (src[2] * HALF);
      dst[1] = src[1] - (src[3] * HALF);
      dst[2] = src[2];
      dst[3] = src[3];
    }
  }

  static void drawDetections(
      const cv::Mat &image,
      const std::vector<detectiondata::Detection> &detections, cv::Mat &output,
      const std::vector<std::string> &class_names, double fps) {
    output = image.clone();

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
          overlay.setTo(classColor(det.class_id), mask_view);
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
      cv::rectangle(output,
                    cv::Rect(box.x_left, box.y_top, box.width, box.height),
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
  }

private:
  static constexpr float HALF = 0.5F;
  static constexpr float LETTERBOX_ROUND_MARGIN = 0.1F;
  static constexpr size_t BOX_COORDS = 4U;
  static constexpr uint32_t KNUTH_HASH_PRIME = 2654435761U;
  static constexpr uint32_t BYTE_MASK = 0xFFU;
  static constexpr uint32_t GREEN_SHIFT = 8U;
  static constexpr uint32_t RED_SHIFT = 16U;
  static constexpr double MASK_BLEND_ALPHA = 0.5;
  static constexpr int BOX_THICKNESS = 2;
  static constexpr double LABEL_FONT_SCALE = 0.55;
  static constexpr int LABEL_PAD_PX = 6;
  static constexpr int LABEL_TEXT_OFFSET_X = 3;
  static constexpr int LABEL_TEXT_OFFSET_Y = 2;
  static constexpr int MAX_CHANNEL_VALUE = 255;
  static constexpr int FPS_ORG_X = 20;
  static constexpr int FPS_ORG_Y = 40;
  static constexpr double FPS_FONT_SCALE = 1.2;
  static constexpr int FPS_THICKNESS = 2;
};

} // namespace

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
  std::ostringstream stream;
  stream << "[";
  for (size_t idx = 0; idx < shape.size(); ++idx) {
    if (idx > 0) {
      stream << ", ";
    }
    stream << shape[idx];
  }
  stream << "]";
  return stream.str();
}

void letterBox(const cv::Mat &image, cv::Mat &out_image,
               const cv::Size &target_size, PreprocessContext &ctx,
               const cv::Scalar &pad_color) {
  UtilsDetail::letterBox(image, out_image, target_size, ctx, pad_color);
}

auto scaleBoxFromLetterbox(float box_x1, float box_y1, float box_x2,
                           float box_y2, const PreprocessContext &ctx)
    -> cv::Rect2f {
  const float inv_ratio = ctx.ratio > 0.0F ? (1.0F / ctx.ratio) : 1.0F;
  const auto max_w = static_cast<float>(ctx.origin_width);
  const auto max_h = static_cast<float>(ctx.origin_height);

  const float sx1 = std::clamp((box_x1 - ctx.pad_x) * inv_ratio, 0.0F, max_w);
  const float sy1 = std::clamp((box_y1 - ctx.pad_y) * inv_ratio, 0.0F, max_h);
  const float sx2 = std::clamp((box_x2 - ctx.pad_x) * inv_ratio, 0.0F, max_w);
  const float sy2 = std::clamp((box_y2 - ctx.pad_y) * inv_ratio, 0.0F, max_h);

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
  for (size_t idx = 0; idx < num_boxes; ++idx) {
    if (scores[idx] > score_threshold) {
      sorted.push_back(static_cast<int>(idx));
    }
  }
  if (sorted.empty()) {
    return;
  }

  std::sort(sorted.begin(), sorted.end(),
            [&scores](int lhs, int rhs) { return scores[lhs] > scores[rhs]; });

  std::vector<float> areas(num_boxes, 0.0F);
  for (size_t idx = 0; idx < num_boxes; ++idx) {
    areas[idx] =
        std::max(0.0F, boxes[idx].width) * std::max(0.0F, boxes[idx].height);
  }

  std::vector<uint8_t> suppressed(num_boxes, 0);
  for (size_t outer = 0; outer < sorted.size(); ++outer) {
    const int curr = sorted[outer];
    if (suppressed[curr] != 0) {
      continue;
    }
    indices.push_back(curr);

    const auto &box_a = boxes[curr];
    const float x1_max = box_a.x;
    const float y1_max = box_a.y;
    const float x2_max = box_a.x + box_a.width;
    const float y2_max = box_a.y + box_a.height;
    const float area1 = areas[curr];

    for (size_t inner = outer + 1; inner < sorted.size(); ++inner) {
      const int cand = sorted[inner];
      if (suppressed[cand] != 0) {
        continue;
      }
      const auto &box_b = boxes[cand];
      const float inter_w =
          std::min(x2_max, box_b.x + box_b.width) - std::max(x1_max, box_b.x);
      const float inter_h =
          std::min(y2_max, box_b.y + box_b.height) - std::max(y1_max, box_b.y);
      if (inter_w <= 0.0F || inter_h <= 0.0F) {
        continue;
      }
      const float inter = inter_w * inter_h;
      const float union_area = area1 + areas[cand] - inter;
      const float iou = union_area > 0.0F ? (inter / union_area) : 0.0F;
      if (iou > iou_threshold) {
        suppressed[cand] = 1;
      }
    }
  }
}

void boxCxcywhToXyxyn(const cv::Mat &boxes, cv::Mat &output) {
  UtilsDetail::convertCxcywhToXyxyn(boxes, output);
}

void boxCxcywhToXywh(const cv::Mat &boxes, cv::Mat &output) {
  UtilsDetail::convertCxcywhToXywh(boxes, output);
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
  UtilsDetail::drawDetections(image, detections, output, class_names, fps);
}

void saveDetections(const cv::Mat &image,
                    const std::vector<detectiondata::Detection> &detections,
                    const std::string &save_path,
                    const std::vector<std::string> &class_names) {
  cv::Mat result;
  drawDetections(image, detections, result, class_names, -1.0);
  const std::filesystem::path out_path(save_path);
  if (out_path.has_parent_path() && !out_path.parent_path().empty()) {
    std::filesystem::create_directories(out_path.parent_path());
  }
  if (!cv::imwrite(save_path, result)) {
    throw std::runtime_error("Failed to save annotated image to: " + save_path);
  }
}

} // namespace detection_cpp
