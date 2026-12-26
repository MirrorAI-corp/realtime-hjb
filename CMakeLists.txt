# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Mirror AI, Corp.

cmake_minimum_required(VERSION 3.18)
project(RealtimeHJB VERSION 0.1.2 LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

set(HJB_TOP_LEVEL OFF)
if(CMAKE_SOURCE_DIR STREQUAL PROJECT_SOURCE_DIR)
    set(HJB_TOP_LEVEL ON)
endif()

# As a subproject, leave the build type to the parent: a default set here would
# also apply to the parent's code and compile out its asserts.
if(HJB_TOP_LEVEL AND NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

option(HJB_BUILD_EXAMPLES "Build the example programs" ${HJB_TOP_LEVEL})
option(HJB_BUILD_TESTS "Build the regression tests (ctest)" ${HJB_TOP_LEVEL})
option(HJB_BUILD_BENCHMARKS "Build the timing program for docs/performance.md" OFF)
option(HJB_INSTALL "Add RealtimeHJB to the install step" ${HJB_TOP_LEVEL})
option(HJB_PE4D_GLOBAL_LF
       "4D pursuit-evasion: global Lax-Friedrichs instead of the Godunov flux" OFF)

# GPU architecture. Default sm_89 (RTX 40-series / RTX Ada). Override with e.g.
# -DCMAKE_CUDA_ARCHITECTURES=86-real (RTX 30), 90-real (H100), 110-real
# (Jetson AGX Thor), or native (CMake 3.24 or later). A `-real` target embeds
# machine code only, which avoids PTX JIT failures when the toolkit is newer
# than the driver.
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES AND NOT DEFINED ENV{CUDAARCHS})
    set(CMAKE_CUDA_ARCHITECTURES 89-real)
endif()
enable_language(CUDA)
set(CMAKE_CUDA_STANDARD 17)
find_package(CUDAToolkit 12.8 REQUIRED)   # the first with cudaLibraryLoadData
find_package(Threads REQUIRED)

configure_file(cmake/version.hpp.in ${PROJECT_BINARY_DIR}/include/hjb/version.hpp @ONLY)

# Headers under src/ that generated kernels include. They become strings in the
# library, because a kernel is compiled where the source tree may not exist.
set(HJB_RTC_HEADERS detail/stage.hpp detail/operations.hpp)
set(HJB_RTC_HEADER_STRINGS "")
foreach(header ${HJB_RTC_HEADERS})
    file(READ ${PROJECT_SOURCE_DIR}/src/${header} text)
    string(APPEND HJB_RTC_HEADER_STRINGS "    {\"${header}\", R\"hjb(${text})hjb\"},\n")
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS ${PROJECT_SOURCE_DIR}/src/${header})
endforeach()
configure_file(cmake/device_headers.hpp.in ${PROJECT_BINARY_DIR}/src/detail/device_headers.hpp @ONLY)

add_library(hjb STATIC
    src/core/grid.cpp
    src/core/array_nd.cpp
    src/core/query.cpp
    src/io/npy_writer.cpp
    src/level_set/shapes.cpp
    src/detail/obstacle_term.cpp
    src/detail/rtc.cpp
    src/detail/validate.cpp
    src/model/expr.cpp
    src/model/tape.cpp
    src/model/algebra.cpp
    src/model/game.cpp
    src/model/model.cpp
    src/model/problem.cpp
    src/model/question.cpp
    src/model/nodes.cpp
    src/model/kernel_source.cpp
    src/model/host_backend.cpp
    src/model/gpu_backend.cpp
    src/model/solver.cpp
    src/model/reduction.cpp
    src/model/symmetry.cpp
    src/model/lift.cpp
    src/model/decomposition.cpp
    src/model/combined_answer.cpp
    src/model/solution.cpp
    src/model/closest_input.cpp
    src/model/filter.cpp
    src/model/audit.cpp
    src/solver_gpu.cu
    src/solver_gpu_3d.cu
    src/solver_gpu_4d.cu
    src/solver_gpu_drifter.cu
)
add_library(RealtimeHJB::hjb ALIAS hjb)
target_include_directories(hjb
    PUBLIC
        $<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/include>
        $<BUILD_INTERFACE:${PROJECT_BINARY_DIR}/include>
        $<INSTALL_INTERFACE:include>
    PRIVATE
        ${PROJECT_SOURCE_DIR}/src
        ${PROJECT_BINARY_DIR}/src)
# The solver headers declare the solvers only when HJB_USE_CUDA is defined, so
# it is part of the public interface.
target_compile_definitions(hjb PUBLIC HJB_USE_CUDA)
# Every configuration but Debug is optimised, also when a parent project sets no
# build type. --use_fast_math changes results, so Debug keeps it. For debugging
# inside kernels, configure with -DCMAKE_CUDA_FLAGS=-G as well.
target_compile_options(hjb PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:-Wall -Wextra>
    $<$<COMPILE_LANGUAGE:CUDA>:--use_fast_math>
    $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<NOT:$<CONFIG:Debug>>>:-O3 -DNDEBUG>
    $<$<AND:$<COMPILE_LANGUAGE:CUDA>,$<NOT:$<CONFIG:Debug>>>:-O3>)
if(HJB_PE4D_GLOBAL_LF)
    target_compile_definitions(hjb PRIVATE HJB_PE4D_GLOBAL_LF)
endif()
# NVRTC is opened at run time and not linked, see detail/rtc.hpp.
target_link_libraries(hjb PUBLIC CUDA::cudart PRIVATE Threads::Threads ${CMAKE_DL_LIBS})
set_target_properties(hjb PROPERTIES
    OUTPUT_NAME realtime_hjb
    POSITION_INDEPENDENT_CODE ON
    CUDA_SEPARABLE_COMPILATION OFF)

if(HJB_BUILD_TESTS)
    enable_testing()   # before the examples, which add tests of their arguments
    add_subdirectory(tests)
endif()
if(HJB_BUILD_EXAMPLES)
    add_subdirectory(examples)
endif()
if(HJB_BUILD_BENCHMARKS)
    add_subdirectory(benchmarks)
endif()

# ---- install / package --------------------------------------------------------
if(HJB_INSTALL)
    include(GNUInstallDirs)
    include(CMakePackageConfigHelpers)
    install(TARGETS hjb EXPORT RealtimeHJBTargets
            ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
            LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR})
    install(DIRECTORY include/hjb DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
    install(FILES LICENSE NOTICE DESTINATION ${CMAKE_INSTALL_DATADIR}/doc/RealtimeHJB)
    install(FILES ${PROJECT_BINARY_DIR}/include/hjb/version.hpp
            DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/hjb)
    install(EXPORT RealtimeHJBTargets NAMESPACE RealtimeHJB::
            DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/RealtimeHJB)
    configure_package_config_file(cmake/RealtimeHJBConfig.cmake.in
            ${PROJECT_BINARY_DIR}/RealtimeHJBConfig.cmake
            INSTALL_DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/RealtimeHJB)
    write_basic_package_version_file(${PROJECT_BINARY_DIR}/RealtimeHJBConfigVersion.cmake
            COMPATIBILITY SameMinorVersion)
    install(FILES ${PROJECT_BINARY_DIR}/RealtimeHJBConfig.cmake
                  ${PROJECT_BINARY_DIR}/RealtimeHJBConfigVersion.cmake
            DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/RealtimeHJB)
endif()
