cmake_minimum_required(VERSION 3.15...3.31)

project(DetectionCPP VERSION 1.0
                     DESCRIPTION "Unified C++23 Object Detection Library (YOLO + RF-DETR)"
                     LANGUAGES CXX)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  message(STATUS "Setting build type to 'Release' as none was specified.")
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Choose the type of build." FORCE)
endif()

set(DETCPP_IS_STANDALONE TRUE)

option(ENABLE_TESTS "Enable C++ tests" OFF)

include(CTest)
include(CMakePackageConfigHelpers)

add_subdirectory(${CMAKE_CURRENT_LIST_DIR}/src)
add_subdirectory(${CMAKE_CURRENT_LIST_DIR}/examples)
add_subdirectory(${CMAKE_CURRENT_LIST_DIR}/benchmarks)

if(ENABLE_TESTS)
  add_subdirectory(${CMAKE_CURRENT_LIST_DIR}/tests)
endif()

set(DETECTION_CPP_CMAKE_DIR lib/cmake/detection_cpp)

install(EXPORT detection_cppTargets
  NAMESPACE detection_cpp::
  DESTINATION ${DETECTION_CPP_CMAKE_DIR}
)

configure_package_config_file(
  ${CMAKE_CURRENT_LIST_DIR}/cmake/detection_cppConfig.cmake.in
  ${CMAKE_CURRENT_BINARY_DIR}/detection_cppConfig.cmake
  INSTALL_DESTINATION ${DETECTION_CPP_CMAKE_DIR}
)

write_basic_package_version_file(
  ${CMAKE_CURRENT_BINARY_DIR}/detection_cppConfigVersion.cmake
  VERSION ${PROJECT_VERSION}
  COMPATIBILITY SameMajorVersion
)

install(FILES
  ${CMAKE_CURRENT_BINARY_DIR}/detection_cppConfig.cmake
  ${CMAKE_CURRENT_BINARY_DIR}/detection_cppConfigVersion.cmake
  DESTINATION ${DETECTION_CPP_CMAKE_DIR}
)
