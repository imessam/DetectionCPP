cmake_minimum_required(VERSION 3.15...3.31)

set(libs_include_detection_cpp
    ${CMAKE_CURRENT_LIST_DIR}/DetectionData/cpp/include
    ${CMAKE_CURRENT_LIST_DIR}/Config/cpp/include
)

add_subdirectory(${CMAKE_CURRENT_LIST_DIR}/Config/cpp ${CMAKE_BINARY_DIR}/libs_config)
