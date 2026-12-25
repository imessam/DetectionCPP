include_guard(GLOBAL)
cmake_minimum_required(VERSION 3.15...3.31)

include(${CMAKE_CURRENT_LIST_DIR}/Config/cpp/src/CMakeLists.txt)
include(${CMAKE_CURRENT_LIST_DIR}/YOLO-ONNX/cpp/src/CMakeLists.txt)
include(${CMAKE_CURRENT_LIST_DIR}/RF-DETR-ONNX/cpp/src/CMakeLists.txt)

set(libs_targets_detection_cpp
  detection_data::detection_data
  config_utils::config_utils
  Logger::logger
  onnx_runtime::onnx_runtime
)

set(libs_private_targets_detection_cpp
  yolo_onnx
  rfdetr_onnx
)
