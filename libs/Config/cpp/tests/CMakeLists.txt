cmake_minimum_required(VERSION 3.15...3.31)

project(ConfigUtilsTest VERSION 1.0
                        DESCRIPTION "Config Utils Test"
                        LANGUAGES CXX)

add_executable(config_utils_test test_config_loader.cpp)

target_link_libraries(config_utils_test PRIVATE GTest::gtest_main config_utils)

target_compile_features(config_utils_test PUBLIC cxx_std_20)

if(ENABLE_CLANG_TIDY)
    find_program(CLANG_TIDY_EXE NAMES "clang-tidy")
    if(CLANG_TIDY_EXE)
        set(CLANG_TIDY_ARGS
            "${CLANG_TIDY_EXE}"
            "--checks=-*,modernize*,cppcoreguidelines*,bugprone*,clang-analyzer*,concurrency*,google*,readability*,performance*"
            "--header-filter=^(?!.*(onnxruntime|opencv)).*$"
            "--extra-arg=-std=c++20"
        )
        set_target_properties(config_utils_test PROPERTIES
            CXX_CLANG_TIDY "${CLANG_TIDY_ARGS}"
        )
    endif()
endif()

include(GoogleTest)
gtest_discover_tests(config_utils_test
    WORKING_DIRECTORY ${CMAKE_CURRENT_LIST_DIR}/../..
)
