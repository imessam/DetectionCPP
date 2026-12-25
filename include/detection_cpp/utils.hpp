#pragma once

#include "cv_core/onnx_types.hpp"
#include "detection.h"
#include <opencv2/opencv.hpp>
#include <string>
#include <vector>

namespace detection_cpp {

using cv_core::shape_to_string;
using cv_core::tensor_type_to_string;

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
