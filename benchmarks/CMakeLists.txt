cmake_minimum_required(VERSION 3.15...3.31)

add_executable(detection_benchmark benchmark.cpp)
target_link_libraries(detection_benchmark PRIVATE detection_cpp)
