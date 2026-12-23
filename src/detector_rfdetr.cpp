#include "detection_cpp/detector_rfdetr.hpp"
#include "detection_cv.hpp"
#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <span>
#include <stdexcept>

namespace detection_cpp {

namespace {

auto toLowerCopy(std::string str) -> std::string {
  std::transform(str.begin(), str.end(), str.begin(), [](unsigned char chr) {
    return static_cast<char>(std::tolower(chr));
  });
  return str;
}

} // namespace

DetectorRfdetr::DetectorRfdetr(const DetectionConfig &config)
    : BaseOnnxDetector(config, "rfdetr") {
  if (inputHeight() <= 0 || inputWidth() <= 0) {
    throw std::runtime_error(
        "rfdetr: model input spatial dimensions must be static positive integers");
  }
}

void DetectorRfdetr::preprocess(const cv::Mat &image, cv::Mat &input_tensor,
                                PreprocessContext &ctx) const {
  const int channels = inputChannels();
  const int height = inputHeight();
  const int width = inputWidth();
  const auto plane_size =
      static_cast<size_t>(height) * static_cast<size_t>(width);

  ctx.origin_width = image.cols;
  ctx.origin_height = image.rows;
  ctx.input_width = width;
  ctx.input_height = height;

  std::array<int, TENSOR_DIMS_4D> dims = {1, channels, height, width};
  input_tensor.create(static_cast<int>(dims.size()), dims.data(), CV_32F);
  auto *out_ptr = input_tensor.ptr<float>();

  if (channels == 1) {
    cv::Mat gray;
    if (image.channels() == 1) {
      gray = image;
    } else if (image.channels() == 4) {
      cv::cvtColor(image, gray, cv::COLOR_BGRA2GRAY);
    } else {
      cv::cvtColor(image, gray, cv::COLOR_BGR2GRAY);
    }
    cv::Mat resized;
    cv::resize(gray, resized, cv::Size(width, height));
    cv::Mat plane(height, width, CV_32F, out_ptr);
    resized.convertTo(plane, CV_32F, 1.0 / (PIXEL_MAX_DOUBLE * STDS[0]),
                      -static_cast<double>(MEANS[0]) / STDS[0]);
    return;
  }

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

  cv::Mat resized;
  cv::resize(rgb, resized, cv::Size(width, height));

  const std::span<float> tensor_span(out_ptr, RGB_CHANNELS * plane_size);
  const auto r_dst = tensor_span.subspan(0U, plane_size);
  const auto g_dst = tensor_span.subspan(plane_size, plane_size);
  const auto b_dst = tensor_span.subspan(2U * plane_size, plane_size);

  const float r_scale = 1.0F / (PIXEL_MAX_FLOAT * STDS[0]);
  const float g_scale = 1.0F / (PIXEL_MAX_FLOAT * STDS[1]);
  const float b_scale = 1.0F / (PIXEL_MAX_FLOAT * STDS[2]);
  const float r_bias = -MEANS[0] / STDS[0];
  const float g_bias = -MEANS[1] / STDS[1];
  const float b_bias = -MEANS[2] / STDS[2];
  const auto width_sz = static_cast<size_t>(width);

  for (int row = 0; row < height; ++row) {
    const std::span<const uint8_t> src_row(resized.ptr<uint8_t>(row),
                                           width_sz * RGB_CHANNELS);
    const size_t row_offset = static_cast<size_t>(row) * width_sz;
    for (int col = 0; col < width; ++col) {
      const size_t dst_idx = row_offset + static_cast<size_t>(col);
      const size_t src_idx = RGB_CHANNELS * static_cast<size_t>(col);
      r_dst[dst_idx] = static_cast<float>(src_row[src_idx]) * r_scale + r_bias;
      g_dst[dst_idx] =
          static_cast<float>(src_row[src_idx + 1U]) * g_scale + g_bias;
      b_dst[dst_idx] =
          static_cast<float>(src_row[src_idx + 2U]) * b_scale + b_bias;
    }
  }
}

auto DetectorRfdetr::resolveOutputs(const std::vector<cv::Mat> &outputs) const
    -> ResolvedOutputs {
  const auto &names = outputNames();
  int boxes_idx = -1;
  int logits_idx = -1;
  int masks_idx = -1;

  for (size_t idx = 0; idx < names.size() && idx < outputs.size(); ++idx) {
    const std::string lname = toLowerCopy(names[idx]);
    if (boxes_idx < 0 &&
        (lname == "dets" || lname == "pred_boxes" || lname == "boxes")) {
      boxes_idx = static_cast<int>(idx);
    } else if (logits_idx < 0 &&
               (lname == "labels" || lname == "pred_logits" ||
                lname == "logits")) {
      logits_idx = static_cast<int>(idx);
    } else if (masks_idx < 0 &&
               (lname == "masks" || lname == "pred_masks")) {
      masks_idx = static_cast<int>(idx);
    }
  }

  if (boxes_idx < 0) {
    boxes_idx = 0;
  }
  if (logits_idx < 0) {
    logits_idx = (boxes_idx != 1) ? 1 : 0;
  }

  ResolvedOutputs resolved;
  resolved.boxes = outputs[boxes_idx];
  resolved.logits = outputs[logits_idx];
  if (masks_idx >= 0 && outputs[masks_idx].dims == 4) {
    resolved.masks = outputs[masks_idx];
  } else if (masks_idx < 0 && outputs.size() >= 3 && outputs[2].dims == 4) {
    resolved.masks = outputs[2];
  }
  return resolved;
}

auto DetectorRfdetr::extractMask(const cv::Mat &masks, int det_idx,
                                 const PreprocessContext &ctx)
    -> detectiondata::Mask {
  if (masks.empty() || masks.dims != 4) {
    return {};
  }
  const int mask_h = masks.size[2];
  const int mask_w = masks.size[3];
  if (det_idx >= masks.size[1] || mask_h <= 0 || mask_w <= 0) {
    return {};
  }
  std::array<int, MASK_DIMS_2D> mask_dims = {mask_h, mask_w};
  cv::Mat non_const_masks = masks;
  cv::Mat mask_raw(static_cast<int>(mask_dims.size()), mask_dims.data(), CV_32F,
                   non_const_masks.ptr<float>(0, det_idx));
  cv::Mat resized;
  cv::resize(mask_raw, resized, cv::Size(ctx.origin_width, ctx.origin_height));
  cv::Mat binary;
  cv::threshold(resized, binary, 0.0, MASK_THRESHOLD_MAX, cv::THRESH_BINARY);
  cv::Mat mask_u8;
  binary.convertTo(mask_u8, CV_8U);
  return detectiondata::maskFromCvMat(mask_u8);
}

void DetectorRfdetr::postprocess(
    const std::vector<cv::Mat> &outputs, const PreprocessContext &ctx,
    const InferenceParams &params,
    std::vector<detectiondata::Detection> &detections) const {
  detections.clear();
  if (params.max_number_boxes <= 0) {
    return;
  }
  if (outputs.size() < 2) {
    throw std::runtime_error(
        "rfdetr: expected at least 2 outputs (boxes and logits)");
  }

  ResolvedOutputs resolved = resolveOutputs(outputs);
  if (resolved.boxes.dims < 3 || resolved.logits.dims < 3) {
    throw std::runtime_error(
        "rfdetr: expected 3D boxes and logits tensors [B, Q, D]");
  }

  cv::Mat boxes =
      resolved.boxes.reshape(1, {resolved.boxes.size[1], resolved.boxes.size[2]});
  cv::Mat logits = resolved.logits.reshape(
      1, {resolved.logits.size[1], resolved.logits.size[2]});

  const int num_dets = std::min(boxes.rows, logits.rows);
  const int num_classes = logits.cols;
  if (num_dets <= 0 || num_classes <= 0 ||
      boxes.cols < static_cast<int>(BOX_COORDS)) {
    return;
  }

  thread_local std::vector<float> scores;
  thread_local std::vector<int> labels;
  thread_local std::vector<int> indices;
  scores.resize(num_dets);
  labels.resize(num_dets);
  indices.resize(num_dets);

  const auto class_count = static_cast<size_t>(num_classes);
  for (int det_idx = 0; det_idx < num_dets; ++det_idx) {
    const std::span<const float> row(logits.ptr<float>(det_idx), class_count);
    float max_logit = row[0];
    int max_idx = 0;
    for (int cls = 1; cls < num_classes; ++cls) {
      if (row[static_cast<size_t>(cls)] > max_logit) {
        max_logit = row[static_cast<size_t>(cls)];
        max_idx = cls;
      }
    }
    const float clamped =
        std::clamp(max_logit, -SIGMOID_CLAMP, SIGMOID_CLAMP);
    scores[det_idx] = 1.0F / (1.0F + std::exp(-clamped));
    labels[det_idx] = max_idx;
    indices[det_idx] = det_idx;
  }

  const int num_to_keep = std::min(params.max_number_boxes, num_dets);
  std::partial_sort(indices.begin(), indices.begin() + num_to_keep,
                    indices.begin() + num_dets,
                    [&](int lhs, int rhs) { return scores[lhs] > scores[rhs]; });
  indices.resize(num_to_keep);

  const auto orig_w_f = static_cast<float>(ctx.origin_width);
  const auto orig_h_f = static_cast<float>(ctx.origin_height);

  for (int idx : indices) {
    if (scores[idx] <= params.conf_threshold) {
      break;
    }

    detectiondata::Detection det;
    det.conf = scores[idx];
    det.class_id = labels[idx];

    const std::span<const float> box_row(boxes.ptr<float>(idx), BOX_COORDS);
    const float center_x = box_row[0];
    const float center_y = box_row[1];
    const float box_w = box_row[2];
    const float box_h = box_row[3];
    const float x_left = center_x - (box_w * HALF);
    const float y_top = center_y - (box_h * HALF);

    det.normalized_box =
        detectiondata::NormalizedBoundingBox(x_left, y_top, box_w, box_h);
    det.box = detectiondata::BoundingBox(
        static_cast<int>(std::round(x_left * orig_w_f)),
        static_cast<int>(std::round(y_top * orig_h_f)),
        static_cast<int>(std::round(box_w * orig_w_f)),
        static_cast<int>(std::round(box_h * orig_h_f)));
    det.mask = extractMask(resolved.masks, idx, ctx);

    detections.push_back(std::move(det));
  }
}

} // namespace detection_cpp
