#include "detection_cpp/detector_yolo.hpp"
#include "detection_cpp/utils.hpp"
#include <algorithm>
#include <array>
#include <cctype>
#include <cfloat>
#include <cmath>
#include <span>
#include <stdexcept>

namespace detection_cpp {

namespace {

auto toLowerAscii(std::string_view text) -> std::string {
  std::string out(text);
  std::transform(out.begin(), out.end(), out.begin(), [](unsigned char chr) {
    return static_cast<char>(std::tolower(chr));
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

struct BestPred {
  float center_x{0.0F};
  float center_y{0.0F};
  float box_w{0.0F};
  float box_h{0.0F};
  float best_score{-FLT_MAX};
  int best_cls{-1};
};

auto extractBestChannelsFirst(std::span<const float> base, int pred_idx,
                              int num_preds, int num_classes, int coord_count)
    -> BestPred {
  const auto stride = static_cast<size_t>(num_preds);
  const auto offset = static_cast<size_t>(pred_idx);
  BestPred pred;
  pred.center_x = base[offset];
  pred.center_y = base[stride + offset];
  pred.box_w = base[(2U * stride) + offset];
  pred.box_h = base[(3U * stride) + offset];
  for (int cls = 0; cls < num_classes; ++cls) {
    const auto row_idx =
        static_cast<size_t>(coord_count) + static_cast<size_t>(cls);
    const float score = base[(row_idx * stride) + offset];
    if (score > pred.best_score) {
      pred.best_score = score;
      pred.best_cls = cls;
    }
  }
  return pred;
}

auto extractBestChannelsLast(std::span<const float> row, int num_classes,
                             int coord_count) -> BestPred {
  BestPred pred;
  pred.center_x = row[0];
  pred.center_y = row[1];
  pred.box_w = row[2];
  pred.box_h = row[3];
  for (int cls = 0; cls < num_classes; ++cls) {
    const float score =
        row[static_cast<size_t>(coord_count) + static_cast<size_t>(cls)];
    if (score > pred.best_score) {
      pred.best_score = score;
      pred.best_cls = cls;
    }
  }
  return pred;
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

DetectorYolo::DetectorYolo(const DetectionConfig &config)
    : BaseOnnxDetector(config, "yolo"),
      output_format_(yoloOutputFormatFromString(
          config.extraParam("output_format", "auto"))) {}

void DetectorYolo::preprocess(const cv::Mat &image, cv::Mat &input_tensor,
                              PreprocessContext &ctx) const {
  const int target_h = inputHeight() > 0 ? inputHeight() : DEFAULT_YOLO_SIZE;
  const int target_w = inputWidth() > 0 ? inputWidth() : DEFAULT_YOLO_SIZE;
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

  const auto plane_size =
      static_cast<size_t>(target_h) * static_cast<size_t>(target_w);
  std::array<int, TENSOR_DIMS_4D> dims = {1, channels, target_h, target_w};
  input_tensor.create(static_cast<int>(dims.size()), dims.data(), CV_32F);
  auto *out_ptr = input_tensor.ptr<float>();

  if (channels == 1) {
    cv::Mat gray;
    cv::cvtColor(letterboxed, gray, cv::COLOR_RGB2GRAY);
    cv::Mat plane(target_h, target_w, CV_32F, out_ptr);
    gray.convertTo(plane, CV_32F, PIXEL_SCALE);
    return;
  }

  const std::span<float> tensor_span(out_ptr, RGB_CHANNELS * plane_size);
  const auto r_dst = tensor_span.subspan(0U, plane_size);
  const auto g_dst = tensor_span.subspan(plane_size, plane_size);
  const auto b_dst = tensor_span.subspan(2U * plane_size, plane_size);
  const auto width_sz = static_cast<size_t>(target_w);

  for (int row = 0; row < target_h; ++row) {
    const std::span<const uint8_t> src_row(letterboxed.ptr<uint8_t>(row),
                                           width_sz * RGB_CHANNELS);
    const size_t row_offset = static_cast<size_t>(row) * width_sz;
    for (int col = 0; col < target_w; ++col) {
      const size_t dst_idx = row_offset + static_cast<size_t>(col);
      const size_t src_idx = RGB_CHANNELS * static_cast<size_t>(col);
      r_dst[dst_idx] = static_cast<float>(src_row[src_idx]) * PIXEL_SCALE;
      g_dst[dst_idx] = static_cast<float>(src_row[src_idx + 1U]) * PIXEL_SCALE;
      b_dst[dst_idx] = static_cast<float>(src_row[src_idx + 2U]) * PIXEL_SCALE;
    }
  }
}

void DetectorYolo::postprocessEnd2End(
    const cv::Mat &raw, const PreprocessContext &ctx,
    const InferenceParams &params,
    std::vector<detectiondata::Detection> &detections) {
  if (raw.cols < END2END_COLS) {
    throw std::runtime_error("END2END YOLO output expects >= 6 columns");
  }
  struct RawE2E {
    float box_x1;
    float box_y1;
    float box_x2;
    float box_y2;
    float score;
    int class_id;
  };
  const auto row_cols = static_cast<size_t>(raw.cols);
  std::vector<RawE2E> kept;
  kept.reserve(static_cast<size_t>(raw.rows));
  for (int row_idx = 0; row_idx < raw.rows; ++row_idx) {
    const std::span<const float> row(raw.ptr<float>(row_idx), row_cols);
    if (row[END2END_SCORE_IDX] > params.conf_threshold) {
      kept.push_back({row[0], row[1], row[2], row[3], row[END2END_SCORE_IDX],
                      static_cast<int>(std::round(row[END2END_CLASS_IDX]))});
    }
  }
  std::sort(kept.begin(), kept.end(), [](const RawE2E &lhs, const RawE2E &rhs) {
    return lhs.score > rhs.score;
  });
  const size_t limit =
      std::min(kept.size(), static_cast<size_t>(params.max_number_boxes));
  detections.reserve(limit);
  for (size_t idx = 0; idx < limit; ++idx) {
    const auto &cand = kept[idx];
    const cv::Rect2f box_f = scaleBoxFromLetterbox(
        cand.box_x1, cand.box_y1, cand.box_x2, cand.box_y2, ctx);
    if (box_f.width > 0.0F && box_f.height > 0.0F) {
      detections.push_back(makeDetection(box_f, cand.score, cand.class_id,
                                         ctx.origin_width, ctx.origin_height));
    }
  }
}

void DetectorYolo::postprocessNms(
    const cv::Mat &raw, const PreprocessContext &ctx,
    const InferenceParams &params,
    std::vector<detectiondata::Detection> &detections) {
  const bool channels_first = (raw.rows < raw.cols && raw.rows >= MIN_NMS_ATTRS);
  const int num_preds = channels_first ? raw.cols : raw.rows;
  const int num_attrs = channels_first ? raw.rows : raw.cols;
  const int num_classes = num_attrs - BOX_COORD_COUNT;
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

  const size_t total_elems =
      static_cast<size_t>(raw.rows) * static_cast<size_t>(raw.cols);
  const std::span<const float> base(raw.ptr<float>(), total_elems);
  const auto row_cols = static_cast<size_t>(raw.cols);

  for (int pred_idx = 0; pred_idx < num_preds; ++pred_idx) {
    const BestPred pred =
        channels_first
            ? extractBestChannelsFirst(base, pred_idx, num_preds, num_classes,
                                       BOX_COORD_COUNT)
            : extractBestChannelsLast(
                  std::span<const float>(raw.ptr<float>(pred_idx), row_cols),
                  num_classes, BOX_COORD_COUNT);

    if (pred.best_score <= params.conf_threshold || pred.best_cls < 0) {
      continue;
    }

    const cv::Rect2f box_f = scaleBoxFromLetterbox(
        pred.center_x - (pred.box_w * HALF),
        pred.center_y - (pred.box_h * HALF),
        pred.center_x + (pred.box_w * HALF),
        pred.center_y + (pred.box_h * HALF), ctx);
    if (box_f.width <= 0.0F || box_f.height <= 0.0F) {
      continue;
    }

    const float offset = static_cast<float>(pred.best_cls) * NMS_CLASS_OFFSET;
    scaled_boxes.push_back(box_f);
    nms_boxes.emplace_back(box_f.x + offset, box_f.y + offset, box_f.width,
                           box_f.height);
    scores.push_back(pred.best_score);
    class_ids.push_back(pred.best_cls);
  }

  if (scaled_boxes.empty()) {
    return;
  }

  nmsBoxes(nms_boxes, scores, params.conf_threshold, params.iou_threshold,
           indices);
  const size_t limit =
      std::min(indices.size(), static_cast<size_t>(params.max_number_boxes));
  detections.reserve(limit);
  for (size_t idx = 0; idx < limit; ++idx) {
    const int kept_idx = indices[idx];
    detections.push_back(makeDetection(scaled_boxes[kept_idx], scores[kept_idx],
                                       class_ids[kept_idx], ctx.origin_width,
                                       ctx.origin_height));
  }
}

void DetectorYolo::postprocess(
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
    fmt = (raw.cols == END2END_COLS && raw.rows != END2END_COLS)
              ? YoloOutputFormat::END2END
              : YoloOutputFormat::NMS;
  }

  if (fmt == YoloOutputFormat::END2END) {
    postprocessEnd2End(raw, ctx, params, detections);
  } else {
    postprocessNms(raw, ctx, params, detections);
  }
}

} // namespace detection_cpp
