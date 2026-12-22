cmake_minimum_required(VERSION 3.15...3.31)

include(GoogleTest)

foreach(_test_name test_config test_factory test_detectors test_utils)
  add_executable(${_test_name} ${_test_name}.cpp)
  target_link_libraries(${_test_name} PRIVATE detection_cpp GTest::gtest GTest::gtest_main)
  gtest_discover_tests(${_test_name})
endforeach()
