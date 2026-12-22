# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Mirror AI, Corp.

# A small program that uses RealtimeHJB from another project (used by CI):
# an installed package by default, the source tree as a subproject with
# -DHJB_SOURCE_DIR=<path>.
cmake_minimum_required(VERSION 3.18)
project(RealtimeHJBConsumer LANGUAGES CXX)

set(HJB_SOURCE_DIR "" CACHE PATH "RealtimeHJB source tree to add as a subproject")
if(HJB_SOURCE_DIR)
    set(build_type "${CMAKE_BUILD_TYPE}")
    add_subdirectory(${HJB_SOURCE_DIR} realtime-hjb)
    if(NOT "${CMAKE_BUILD_TYPE}" STREQUAL "${build_type}")
        message(FATAL_ERROR "RealtimeHJB changed the parent's build type from \"${build_type}\" to \"${CMAKE_BUILD_TYPE}\"")
    endif()
else()
    find_package(RealtimeHJB 0.1 REQUIRED)
endif()

add_executable(consumer main.cpp)
target_link_libraries(consumer PRIVATE RealtimeHJB::hjb)
