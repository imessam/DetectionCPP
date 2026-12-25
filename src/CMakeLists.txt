cmake_minimum_required(VERSION 3.15...3.31)

get_filename_component(DETCPP_PROJECT_ROOT "${CMAKE_CURRENT_LIST_DIR}/.." ABSOLUTE)
include(${DETCPP_PROJECT_ROOT}/cmake/common.cmake)
include(${DETCPP_PROJECT_ROOT}/libs/CMakeLists.txt)

set(DETCPP_SOURCES
  ${CMAKE_CURRENT_LIST_DIR}/utils.cpp
  ${CMAKE_CURRENT_LIST_DIR}/object_detection_base.cpp
  ${CMAKE_CURRENT_LIST_DIR}/object_detection_yolo.cpp
  ${CMAKE_CURRENT_LIST_DIR}/object_detection_rfdetr.cpp
  ${CMAKE_CURRENT_LIST_DIR}/detector_factory.cpp
)

if(NOT TARGET detection_cpp)
  add_library(detection_cpp STATIC ${DETCPP_SOURCES})

  target_compile_features(detection_cpp PUBLIC cxx_std_23)

  target_compile_definitions(detection_cpp PUBLIC
    "SOURCE_ROOT_DETECTION=${DETCPP_PROJECT_ROOT}"
  )

  target_include_directories(detection_cpp PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_LIST_DIR}/../include>
    $<INSTALL_INTERFACE:include>
  )

  target_link_libraries(detection_cpp
    PUBLIC ${libs_targets_detection_cpp}
    PRIVATE ${libs_private_targets_detection_cpp}
  )

  if(DETCPP_IS_STANDALONE)
    set(_detcpp_install_targets
      detection_cpp
      yolo_onnx
      rfdetr_onnx
      detection_data
      config_utils
      onnx_runtime_wrapper
    )
    if(TARGET external_logger)
      list(APPEND _detcpp_install_targets external_logger)
    endif()
    install(TARGETS ${_detcpp_install_targets}
      EXPORT detection_cppTargets
      ARCHIVE DESTINATION lib
      LIBRARY DESTINATION lib
      RUNTIME DESTINATION bin
      INCLUDES DESTINATION include
    )
    install(DIRECTORY ${CMAKE_CURRENT_LIST_DIR}/../include/
      DESTINATION include
    )
  endif()
endif()
