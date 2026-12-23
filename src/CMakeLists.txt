cmake_minimum_required(VERSION 3.15...3.31)

set(DETCPP_SOURCES
  ${CMAKE_CURRENT_LIST_DIR}/utils.cpp
  ${CMAKE_CURRENT_LIST_DIR}/onnx_runtime.cpp
  ${CMAKE_CURRENT_LIST_DIR}/base_onnx_detector.cpp
  ${CMAKE_CURRENT_LIST_DIR}/detector_yolo.cpp
  ${CMAKE_CURRENT_LIST_DIR}/detector_rfdetr.cpp
  ${CMAKE_CURRENT_LIST_DIR}/detector_factory.cpp
)

if(NOT TARGET detection_cpp)
  add_library(detection_cpp STATIC ${DETCPP_SOURCES})

  target_compile_features(detection_cpp PUBLIC cxx_std_20)

  target_compile_definitions(detection_cpp PUBLIC
    "SOURCE_ROOT_DETECTION=${CMAKE_SOURCE_DIR}"
  )

  target_include_directories(detection_cpp PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_LIST_DIR}/../include>
    $<BUILD_INTERFACE:${ONNXRUNTIME_INCLUDE_DIR}>
    $<INSTALL_INTERFACE:include>
  )
  foreach(_inc_dir IN LISTS libs_include_detection_cpp)
    target_include_directories(detection_cpp PUBLIC
      $<BUILD_INTERFACE:${_inc_dir}>
    )
  endforeach()

  set(DEPS
    config_utils
    yaml-cpp
    ${OpenCV_LIBS}
    ${ONNXRUNTIME_LIBRARY}
    Threads::Threads
  )

  if(HAS_EXTERNAL_LOGGER_FOUND AND TARGET Logger::logger)
    target_compile_definitions(detection_cpp PUBLIC HAS_EXTERNAL_LOGGER=1)
    list(APPEND DEPS Logger::logger)
  endif()

  target_link_libraries(detection_cpp PUBLIC ${DEPS})

  if(DETCPP_CLANG_TIDY_CMD)
    set_target_properties(detection_cpp PROPERTIES
      CXX_CLANG_TIDY "${DETCPP_CLANG_TIDY_CMD}"
    )
  endif()

  install(TARGETS detection_cpp config_utils
    EXPORT detection_cppTargets
    ARCHIVE DESTINATION lib
    LIBRARY DESTINATION lib
    RUNTIME DESTINATION bin
    INCLUDES DESTINATION include
  )

  install(DIRECTORY ${CMAKE_CURRENT_LIST_DIR}/../include/
    DESTINATION include
  )

  install(DIRECTORY ${CMAKE_SOURCE_DIR}/libs/DetectionData/cpp/include/
    DESTINATION include
  )

  install(DIRECTORY ${CMAKE_SOURCE_DIR}/libs/Config/cpp/include/
    DESTINATION include
  )
endif()
