cmake_minimum_required(VERSION 3.15...4.1)

project(ConfigUtilsLib VERSION 1.0
                  DESCRIPTION "Config Utils Library"
                  LANGUAGES CXX)

if(NOT TARGET config_utils)
    add_library(config_utils STATIC
        ${CMAKE_CURRENT_LIST_DIR}/config_loader.cpp
    )

    target_include_directories(config_utils PUBLIC ${CMAKE_CURRENT_LIST_DIR}/../include)

    target_link_libraries(config_utils PRIVATE yaml-cpp)

    target_compile_features(config_utils PUBLIC cxx_std_23)

    # if(CMAKE_VERSION VERSION_GREATER_EQUAL "3.24")
    #     # Enable Warnings as Errors (Modern CMake 3.24+)
    #     set_target_properties(config_utils PROPERTIES 
    #         INTERFACE_COMPILE_WARNING_AS_ERROR ON
    #     )
    # else()
    #     # Enable warnings as errors
    #     target_compile_options(config_utils PRIVATE -Wall -Wextra -Werror)
    # endif()

    # Optional: Link Static Analysis (Clang-Tidy)
    find_program(CLANG_TIDY_EXE NAMES "clang-tidy")
    if(CLANG_TIDY_EXE)
        set(CLANG_TIDY_ARGS
            "${CLANG_TIDY_EXE}"
            "--checks=-*,modernize*,cppcoreguidelines*,bugprone*,clang-analyzer*,concurrency*,google*,readability*,performance*"
            "--header-filter=^(?!.*(onnxruntime|opencv)).*$"
            "--extra-arg=-std=c++23"
        )
        set_target_properties(config_utils PROPERTIES
            CXX_CLANG_TIDY "${CLANG_TIDY_ARGS}"
        )
    endif()

endif()
