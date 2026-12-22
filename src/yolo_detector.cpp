#include "detection_cpp/yolo_detector.hpp"
#include "detection_cpp/utils.hpp"
#include <algorithm>
#include <cctype>
#include <cfloat>
#include <cmath>
#include <stdexcept>

namespace detection_cpp {

namespace {

constexpr int kDefaultYoloSize = 640;
constexpr float kNmsClassOffset = 7680.0F;

auto toLowerAscii(std::string_view sv) -> std::string {
  std::string out(sv);
  std::transform(out.begin(), out.end(), out.begin(), [](unsigned char c) {
    return static_cast<char>(std::tolower(c));
  });
  return out;
}

auto makeDetection(const cv::Rect2f &box_f, float score, int class_id,
                   int orig_w, int orig_h) -> detectiondata::Detection {
  detectiondata::Detection det;
  det.conf = score;
  det.class_id = class_id;
  const float inv_w = orig_w > 0 ? (1.0F / static_cast<float>(orig_w)) : 0.0F;
  const float inv_h = orig_h > 0 ? (1.0F / static_cast<float>(orig_h)) : 0.0F;
  det.normalized_box = detectiondata::NormalizedBoundingBox(
      box_f.x * inv_w, box_f.y * inv_h, box_f.width * inv_w,
      box_f.height * inv_h);
  det.box = detectiondata::BoundingBox(
      static_cast<int>(std::round(box_f.x)),
      static_cast<int>(std::round(box_f.y)),
      static_cast<int>(std::round(box_f.width)),
      static_cast<int>(std::round(box_f.height)));
  return det;
}

} // namespace

auto yoloOutputFormatFromString(std::string_view fmt) -> YoloOutputFormat {
  const std::string lower = toLowerAscii(fmt);
  if (lower == "auto" || lower.empty()) {
    return YoloOutputFormat::AUTO;
  }
  if (lower == "nms") {
    return YoloOutputFormat::NMS;
  }
  if (lower == "end2end" || lower == "nms_free" || lower == "nms-free") {
    return YoloOutputFormat::END2END;
  }
  throw std::invalid_argument("Unsupported YOLO output_format '" +
                              std::string(fmt) +
                              "'. Expected 'auto', 'nms', or 'end2end'.");
}

YoloDetector::YoloDetector(const DetectionConfig &config)
    : BaseOnnxDetector(config, "yolo"),
      output_format_(yoloOutputFormatFromString(
          config.extraParam("output_format", "auto"))) {}

void YoloDetector::preprocess(const cv::Mat &image, cv::Mat &input_tensor,
                              PreprocessContext &ctx) const {
  const int target_h = inputHeight() > 0 ? inputHeight() : kDefaultYoloSize;
  const int target_w = inputWidth() > 0 ? inputWidth() : kDefaultYoloSize;
  const int channels = inputChannels();

  cv::Mat rgb;
  if (image.channels() == 3) {
    cv::cvtColor(image, rgb, cv::COLOR_BGR2RGB);
  } else if (image.channels() == 4) {
    cv::cvtColor(image, rgb, cv::COLOR_BGRA2RGB);
  } else if (image.channels() == 1) {
    cv::cvtColor(image, rgb, cv::COLOR_GRAY2RGB);
  } else {
    throw std::invalid_argument("Unsupported input image channel count");
  }

  cv::Mat letterboxed;
  letterBox(rgb, letterboxed, cv::Size(target_w, target_h), ctx);

  const int plane_size = target_h * target_w;
  int dims[] = {1, channels, target_h, target_w};
  input_tensor.create(4, dims, CV_32F);
  float *out_ptr = input_tensor.ptr<float>();

  constexpr float kScale = 1.0F / 255.0F;
  if (channels == 1) {
    cv::Mat gray;
    cv::cvtColor(letterboxed, gray, cv::COLOR_RGB2GRAY);
    cv::Mat plane(target_h, target_w, CV_32F, out_ptr);
    gray.convertTo(plane, CV_32F, kScale);
    return;
  }

  float *r_dst = out_ptr;
  float *g_dst = out_ptr + plane_size;
  float *b_dst = out_ptr + 2 * plane_size;

  for (int y = 0; y < target_h; ++y) {
    const auto *row = letterboxed.ptr<uint8_t>(y);
    const int row_offset = y * target_w;
    for (int x = 0; x < target_w; ++x) {
      const int dst_idx = row_offset + x;
      const int src_idx = 3 * x;
      r_dst[dst_idx] = static_cast<float>(row[src_idx + 0]) * kScale;
      g_dst[dst_idx] = static_cast<float>(row[src_idx + 1]) * kScale;
      b_dst[dst_idx] = static_cast<float>(row[src_idx + 2]) * kScale;
    }
  }
}

void YoloDetector::postprocess(
    const std::vector<cv::Mat> &outputs, const PreprocessContext &ctx,
    const InferenceParams &params,
    std::vector<detectiondata::Detection> &detections) const {
  detections.clear();
  if (params.max_number_boxes <= 0 || outputs.empty()) {
    return;
  }

  cv::Mat raw = outputs[0];
  if (raw.dims == 3) {
    raw = raw.reshape(1, {raw.size[1], raw.size[2]});
  } else if (raw.dims != 2) {
    throw std::runtime_error("Expected 2D or 3D YOLO output tensor");
  }
  if (raw.rows <= 0 || raw.cols <= 0) {
    return;
  }

  YoloOutputFormat fmt = output_format_;
  if (fmt == YoloOutputFormat::AUTO) {
    fmt = (raw.cols == 6 && raw.rows != 6) ? YoloOutputFormat::END2END
                                           : YoloOutputFormat::NMS;
  }

  if (fmt == YoloOutputFormat::END2END) {
    if (raw.cols < 6) {
      throw std::runtime_error("END2END YOLO output expects >= 6 columns");
    }
    struct RawE2E {
      float x1, y1, x2, y2, score;
      int class_id;
    };
    std::vector<RawE2E> kept;
    for (int i = 0; i < raw.rows; ++i) {
      const float *row = raw.ptr<float>(i);
      if (row[4] > params.conf_threshold) {
        kept.push_back({row[0], row[1], row[2], row[3], row[4],
                        static_cast<int>(std::round(row[5]))});
      }
    }
    std::sort(kept.begin(), kept.end(),
              [](const RawE2E &a, const RawE2E &b) {
                return a.score > b.score;
              });
    const size_t limit = std::min(kept.size(),
                                  static_cast<size_t>(params.max_number_boxes));
    detections.reserve(limit);
    for (size_t i = 0; i < limit; ++i) {
      const auto &k = kept[i];
      const cv::Rect2f box_f = scaleBoxFromLetterbox(k.x1, k.y1, k.x2, k.y2, ctx);
      if (box_f.width > 0.0F && box_f.height > 0.0F) {
        detections.push_back(makeDetection(box_f, k.score, k.class_id,
                                           ctx.origin_width, ctx.origin_height));
      }
    }
    return;
  }

  const bool channels_first = (raw.rows < raw.cols && raw.rows >= 5);
  const int num_preds = channels_first ? raw.cols : raw.rows;
  const int num_attrs = channels_first ? raw.rows : raw.cols;
  const int num_classes = num_attrs - 4;
  if (num_classes <= 0 || num_preds <= 0) {
    return;
  }

  thread_local std::vector<cv::Rect2f> scaled_boxes;
  thread_local std::vector<cv::Rect2f> nms_boxes;
  thread_local std::vector<float> scores;
  thread_local std::vector<int> class_ids;
  thread_local std::vector<int> indices;
  scaled_boxes.clear();
  nms_boxes.clear();
  scores.clear();
  class_ids.clear();
  indices.clear();

  const float *base = raw.ptr<float>();
  for (int i = 0; i < num_preds; ++i) {
    float cx = 0.0F;
    float cy = 0.0F;
    float w = 0.0F;
    float h = 0.0F;
    float best_score = -FLT_MAX;
    int best_cls = -1;

    if (channels_first) {
      cx = base[0 * num_preds + i];
      cy = base[1 * num_preds + i];
      w = base[2 * num_preds + i];
      h = base[3 * num_preds + i];
      for (int c = 0; c < num_classes; ++c) {
        const float s = base[(4 + c) * num_preds + i];
        if (s > best_score) {
          best_score = s;
          best_cls = c;
        }
      }
    } else {
      const float *row = raw.ptr<float>(i);
      cx = row[0];
      cy = row[1];
      w = row[2];
      h = row[3];
      for (int c = 0; c < num_classes; ++c) {
        const float s = row[4 + c];
        if (s > best_score) {
          best_score = s;
          best_cls = c;
        }
      }
    }

    if (best_score <= params.conf_threshold || best_cls < 0) {
      continue;
    }

    const cv::Rect2f box_f = scaleBoxFromLetterbox(
        cx - (w * 0.5F), cy - (h * 0.5F), cx + (w * 0.5F), cy + (h * 0.5F),
        ctx);
    if (box_f.width <= 0.0F || box_f.height <= 0.0F) {
      continue;
    }

    const float offset = static_cast<float>(best_cls) * kNmsClassOffset;
    scaled_boxes.push_back(box_f);
    nms_boxes.emplace_back(box_f.x + offset, box_f.y + offset, box_f.width,
                           box_f.height);
    scores.push_back(best_score);
    class_ids.push_back(best_cls);
  }

  if (scaled_boxes.empty()) {
    return;
  }

  nmsBoxes(nms_boxes, scores, params.conf_threshold, params.iou_threshold,
           indices);
  const size_t limit = std::min(indices.size(),
                                static_cast<size_t>(params.max_number_boxes));
  detections.reserve(limit);
  for (size_t i = 0; i < limit; ++i) {
    const int idx = indices[i];
    detections.push_back(makeDetection(scaled_boxes[idx], scores[idx],
                                       class_ids[idx], ctx.origin_width,
                                       ctx.origin_height));
  }
}

} // namespace detection_cpp
