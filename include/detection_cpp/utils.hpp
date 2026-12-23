#pragma once

#include "detection.h"
#include "detection_cpp/types.hpp"
#include <onnxruntime_c_api.h>
#include <opencv2/opencv.hpp>
#include <string>
#include <vector>

namespace detection_cpp {

[[nodiscard]] auto tensor_type_to_string(ONNXTensorElementDataType type)
    -> const char *;

[[nodiscard]] auto shape_to_string(const std::vector<int64_t> &shape)
    -> std::string;

void letterBox(const cv::Mat &image, cv::Mat &out_image,
               const cv::Size &target_size, PreprocessContext &ctx,
               const cv::Scalar &pad_color = cv::Scalar(114, 114, 114));

[[nodiscard]] auto scaleBoxFromLetterbox(float box_x1, float box_y1,
                                         float box_x2, float box_y2,
                                         const PreprocessContext &ctx)
    -> cv::Rect2f;

void nmsBoxes(const std::vector<cv::Rect2f> &boxes,
              const std::vector<float> &scores, float score_threshold,
              float iou_threshold, std::vector<int> &indices);

void boxCxcywhToXyxyn(const cv::Mat &boxes, cv::Mat &output);
void boxCxcywhToXywh(const cv::Mat &boxes, cv::Mat &output);

[[nodiscard]] auto loadClassNames(const std::string &path)
    -> std::vector<std::string>;

void drawDetections(const cv::Mat &image,
                    const std::vector<detectiondata::Detection> &detections,
                    cv::Mat &output,
                    const std::vector<std::string> &class_names = {},
                    double fps = -1.0);

void saveDetections(const cv::Mat &image,
                    const std::vector<detectiondata::Detection> &detections,
                    const std::string &save_path,
                    const std::vector<std::string> &class_names = {});

} // namespace detection_cpp
