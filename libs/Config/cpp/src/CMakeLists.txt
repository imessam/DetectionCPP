cmake_minimum_required(VERSION 3.15...3.31)

project(ConfigUtilsLib VERSION 1.0
                       DESCRIPTION "Config Utils Library"
                       LANGUAGES CXX)

if(NOT TARGET config_utils)
    add_library(config_utils STATIC
        ${CMAKE_CURRENT_LIST_DIR}/config_loader.cpp
    )

    target_include_directories(config_utils PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_LIST_DIR}/../include>
        $<INSTALL_INTERFACE:include>
    )

    target_link_libraries(config_utils PRIVATE yaml-cpp)

    target_compile_features(config_utils PUBLIC cxx_std_20)

    if(ENABLE_CLANG_TIDY)
        find_program(CLANG_TIDY_EXE NAMES "clang-tidy")
        if(CLANG_TIDY_EXE)
            set(CLANG_TIDY_ARGS
                "${CLANG_TIDY_EXE}"
                "--checks=-*,modernize*,cppcoreguidelines*,bugprone*,clang-analyzer*,concurrency*,google*,readability*,performance*,-bugprone-easily-swappable-parameters"
                "--header-filter=^(?!.*(onnxruntime|opencv)).*$"
                "--extra-arg=-std=c++20"
            )
            set_target_properties(config_utils PROPERTIES
                CXX_CLANG_TIDY "${CLANG_TIDY_ARGS}"
            )
        endif()
    endif()
endif()
