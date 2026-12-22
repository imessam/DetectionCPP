cmake_minimum_required(VERSION 3.15...3.31)

project(ConfigUtils VERSION 1.0
                    DESCRIPTION "Config Utils"
                    LANGUAGES CXX)

find_package(yaml-cpp REQUIRED)

add_subdirectory(src)

if(ENABLE_TESTS)
    find_package(GTest REQUIRED)
    add_subdirectory(tests)
endif()
