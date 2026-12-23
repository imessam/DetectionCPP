#include "detection_cpp/detector_rfdetr.hpp"
#include "detection_cv.hpp"
#include <algorithm>
#include <cctype>
#include <cmath>
#include <stdexcept>

namespace detection_cpp {

namespace {

auto toLowerCopy(std::string s) -> std::string {
  std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) {
    return static_cast<char>(std::tolower(c));
  });
  return s;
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
  const int plane_size = height * width;

  ctx.origin_width = image.cols;
  ctx.origin_height = image.rows;
  ctx.input_width = width;
  ctx.input_height = height;

  int dims[] = {1, channels, height, width};
  input_tensor.create(4, dims, CV_32F);
  float *out_ptr = input_tensor.ptr<float>();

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
    resized.convertTo(plane, CV_32F, 1.0 / (255.0 * STDS[0]),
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

  float *r_dst = out_ptr;
  float *g_dst = out_ptr + plane_size;
  float *b_dst = out_ptr + 2 * plane_size;

  const float r_scale = 1.0F / (255.0F * STDS[0]);
  const float g_scale = 1.0F / (255.0F * STDS[1]);
  const float b_scale = 1.0F / (255.0F * STDS[2]);
  const float r_bias = -MEANS[0] / STDS[0];
  const float g_bias = -MEANS[1] / STDS[1];
  const float b_bias = -MEANS[2] / STDS[2];

  for (int y = 0; y < height; ++y) {
    const auto *row = resized.ptr<uint8_t>(y);
    const int row_offset = y * width;
    for (int x = 0; x < width; ++x) {
      const int dst_idx = row_offset + x;
      const int src_idx = 3 * x;
      r_dst[dst_idx] = static_cast<float>(row[src_idx + 0]) * r_scale + r_bias;
      g_dst[dst_idx] = static_cast<float>(row[src_idx + 1]) * g_scale + g_bias;
      b_dst[dst_idx] = static_cast<float>(row[src_idx + 2]) * b_scale + b_bias;
    }
  }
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

  const auto &names = outputNames();
  int boxes_idx = -1;
  int logits_idx = -1;
  int masks_idx = -1;

  for (size_t i = 0; i < names.size() && i < outputs.size(); ++i) {
    const std::string lname = toLowerCopy(names[i]);
    if (boxes_idx < 0 &&
        (lname == "dets" || lname == "pred_boxes" || lname == "boxes")) {
      boxes_idx = static_cast<int>(i);
    } else if (logits_idx < 0 &&
               (lname == "labels" || lname == "pred_logits" ||
                lname == "logits")) {
      logits_idx = static_cast<int>(i);
    } else if (masks_idx < 0 &&
               (lname == "masks" || lname == "pred_masks")) {
      masks_idx = static_cast<int>(i);
    }
  }

  if (boxes_idx < 0) {
    boxes_idx = 0;
  }
  if (logits_idx < 0) {
    logits_idx = (boxes_idx != 1) ? 1 : 0;
  }

  cv::Mat boxes = outputs[boxes_idx];
  cv::Mat logits = outputs[logits_idx];
  cv::Mat masks;
  if (masks_idx >= 0 && outputs[masks_idx].dims == 4) {
    masks = outputs[masks_idx];
  } else if (masks_idx < 0 && outputs.size() >= 3 && outputs[2].dims == 4) {
    masks = outputs[2];
  }

  if (boxes.dims < 3 || logits.dims < 3) {
    throw std::runtime_error(
        "rfdetr: expected 3D boxes and logits tensors [B, Q, D]");
  }

  boxes = boxes.reshape(1, {boxes.size[1], boxes.size[2]});
  logits = logits.reshape(1, {logits.size[1], logits.size[2]});

  const int num_dets = std::min(boxes.rows, logits.rows);
  const int num_classes = logits.cols;
  if (num_dets <= 0 || num_classes <= 0 || boxes.cols < 4) {
    return;
  }

  thread_local std::vector<float> scores;
  thread_local std::vector<int> labels;
  thread_local std::vector<int> indices;
  scores.resize(num_dets);
  labels.resize(num_dets);
  indices.resize(num_dets);

  for (int i = 0; i < num_dets; ++i) {
    const float *row = logits.ptr<float>(i);
    float max_logit = row[0];
    int max_idx = 0;
    for (int j = 1; j < num_classes; ++j) {
      if (row[j] > max_logit) {
        max_logit = row[j];
        max_idx = j;
      }
    }
    const float clamped = std::clamp(max_logit, -88.0F, 88.0F);
    scores[i] = 1.0F / (1.0F + std::exp(-clamped));
    labels[i] = max_idx;
    indices[i] = i;
  }

  const int num_to_keep = std::min(params.max_number_boxes, num_dets);
  std::partial_sort(indices.begin(), indices.begin() + num_to_keep,
                    indices.begin() + num_dets,
                    [&](int a, int b) { return scores[a] > scores[b]; });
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

    const float *box_row = boxes.ptr<float>(idx);
    const float cx = box_row[0];
    const float cy = box_row[1];
    const float w = box_row[2];
    const float h = box_row[3];
    const float x_left = cx - (w * 0.5F);
    const float y_top = cy - (h * 0.5F);

    det.normalized_box =
        detectiondata::NormalizedBoundingBox(x_left, y_top, w, h);
    det.box = detectiondata::BoundingBox(
        static_cast<int>(std::round(x_left * orig_w_f)),
        static_cast<int>(std::round(y_top * orig_h_f)),
        static_cast<int>(std::round(w * orig_w_f)),
        static_cast<int>(std::round(h * orig_h_f)));

    if (!masks.empty() && masks.dims == 4) {
      const int mask_h = masks.size[2];
      const int mask_w = masks.size[3];
      if (idx < masks.size[1] && mask_h > 0 && mask_w > 0) {
        int mask_dims[] = {mask_h, mask_w};
        cv::Mat mask_raw(2, mask_dims, CV_32F,
                         const_cast<float *>(masks.ptr<float>(0, idx)));
        cv::Mat resized;
        cv::resize(mask_raw, resized,
                   cv::Size(ctx.origin_width, ctx.origin_height));
        cv::Mat binary;
        cv::threshold(resized, binary, 0.0, 255.0, cv::THRESH_BINARY);
        cv::Mat mask_u8;
        binary.convertTo(mask_u8, CV_8U);
        det.mask = detectiondata::maskFromCvMat(mask_u8);
      }
    }

    detections.push_back(std::move(det));
  }
}

} // namespace detection_cpp
