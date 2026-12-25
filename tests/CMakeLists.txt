cmake_minimum_required(VERSION 3.15...3.31)

find_package(GTest QUIET)
if(GTest_FOUND)
  message(STATUS "DetectionCPP: using system GTest ${GTest_VERSION}")
else()
  include(FetchContent)
  FetchContent_Declare(
    googletest
    URL https://github.com/google/googletest/archive/03597a01ee50ed33e9dfd640b249b4be3799d395.zip
  )
  set(gtest_force_shared_crt ON CACHE BOOL "" FORCE)
  FetchContent_MakeAvailable(googletest)
endif()

include(GoogleTest)

foreach(_test_name test_config test_factory test_detectors test_utils)
  add_executable(${_test_name} ${_test_name}.cpp)
  target_compile_features(${_test_name} PUBLIC cxx_std_23)
  target_link_libraries(${_test_name} PRIVATE detection_cpp GTest::gtest GTest::gtest_main)
  gtest_discover_tests(${_test_name})
endforeach()
