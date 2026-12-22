cmake_minimum_required(VERSION 3.15...4.1)

project(ConfigUtils VERSION 1.0
                  DESCRIPTION "Config Utils"
                  LANGUAGES CXX)

find_package(GTest REQUIRED)
find_package(yaml-cpp REQUIRED)

add_subdirectory(src)
add_subdirectory(tests)
