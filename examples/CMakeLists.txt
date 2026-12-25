cmake_minimum_required(VERSION 3.15...3.31)

add_executable(detection_image_inference image_inference.cpp)
target_link_libraries(detection_image_inference PRIVATE detection_cpp)

add_executable(detection_video_inference video_inference.cpp)
target_link_libraries(detection_video_inference PRIVATE detection_cpp)

add_executable(detection_demo demo.cpp)
target_link_libraries(detection_demo PRIVATE detection_cpp)
