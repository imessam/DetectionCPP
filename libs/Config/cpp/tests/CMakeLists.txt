cmake_minimum_required(VERSION 3.15...4.1)

project(ConfigUtilsTest VERSION 1.0
                  DESCRIPTION "Config Utils Test "
                  LANGUAGES CXX)

add_executable(config_utils_test test_config_loader.cpp)

target_link_libraries(config_utils_test PRIVATE GTest::gtest_main config_utils)

target_compile_features(config_utils_test PUBLIC cxx_std_23)

    # if(CMAKE_VERSION VERSION_GREATER_EQUAL "3.24")
    #     # Enable Warnings as Errors (Modern CMake 3.24+)
    #     set_target_properties(config_utils_test PROPERTIES 
    #         INTERFACE_COMPILE_WARNING_AS_ERROR ON
    #     )
    # else()
    #     # Enable warnings as errors
    #     target_compile_options(config_utils_test PRIVATE -Wall -Wextra -Werror)
    # endif()

    # Optional: Link Static Analysis (Clang-Tidy)
    find_program(CLANG_TIDY_EXE NAMES "clang-tidy")
    if(CLANG_TIDY_EXE)
        set(CLANG_TIDY_ARGS
            "${CLANG_TIDY_EXE}"
            "--checks=-*,modernize*,cppcoreguidelines*,bugprone*,clang-analyzer*,concurrency*,google*,readability*,performance*"
            "--header-filter=^(?!.*(onnxruntime|opencv)).*$"
        )
        set_target_properties(config_utils_test PROPERTIES
            CXX_CLANG_TIDY "${CLANG_TIDY_ARGS}"
        )
    endif()

include(GoogleTest)
gtest_discover_tests(config_utils_test)
