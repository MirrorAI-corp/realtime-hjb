# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Mirror AI, Corp.

# Host-side code only: needs no GPU, so CI runs it (ctest -L host).
add_executable(hjb_host_tests main.cpp test_host.cpp)
target_link_libraries(hjb_host_tests PRIVATE RealtimeHJB::hjb)
add_test(NAME host COMMAND hjb_host_tests)
set_tests_properties(host PROPERTIES LABELS host)

# The solvers, against closed-form solutions where they exist. Needs a GPU.
add_executable(hjb_tests main.cpp
    test_solver_2d.cpp test_solver_drifter.cpp test_solver_3d.cpp test_solver_4d.cpp
    test_schemes.cpp test_runtime.cpp cuda_calls.cpp)
target_link_libraries(hjb_tests PRIVATE RealtimeHJB::hjb)
find_package(Threads REQUIRED)
target_link_libraries(hjb_tests PRIVATE Threads::Threads)
# Sends the CUDA calls of the program through cuda_calls.cpp, which counts them
# and can make them fail.
foreach(function cudaMalloc cudaFree cudaMemcpyAsync cudaMemcpy cudaStreamCreateWithFlags
        cudaStreamDestroy cudaStreamSynchronize cudaGetLastError __cudaPushCallConfiguration)
    target_link_options(hjb_tests PRIVATE "LINKER:--wrap=${function}")
endforeach()
if(HJB_PE4D_GLOBAL_LF)   # more dissipation, so wider accuracy limits in the 4D tests
    target_compile_definitions(hjb_tests PRIVATE HJB_PE4D_GLOBAL_LF)
endif()
add_test(NAME solvers COMMAND hjb_tests)
set_tests_properties(solvers PROPERTIES LABELS gpu)

# The solvers with no GPU to run on. Hiding the GPUs makes this a host test.
add_executable(hjb_no_gpu_tests main.cpp test_unusable_gpu.cpp)
target_link_libraries(hjb_no_gpu_tests PRIVATE RealtimeHJB::hjb)
add_test(NAME no_gpu COMMAND hjb_no_gpu_tests)
set_tests_properties(no_gpu PROPERTIES LABELS host ENVIRONMENT CUDA_VISIBLE_DEVICES=-1)

# The solvers built for another GPU than the one in this computer. Opt-in,
# because it compiles the library a second time. Name an architecture that your
# GPU cannot run, for example 90-real (H100) on any other GPU:
#   cmake -S . -B build -DHJB_TEST_OTHER_ARCH=90-real
#   cmake --build build && ctest --test-dir build -R wrong_arch
set(HJB_TEST_OTHER_ARCH "" CACHE STRING
    "GPU architecture this computer cannot run, for a test that needs a second build of the library")
if(HJB_TEST_OTHER_ARCH)
    get_target_property(sources hjb SOURCES)
    list(TRANSFORM sources PREPEND ${PROJECT_SOURCE_DIR}/)
    add_library(hjb_other_arch STATIC ${sources})
    set_target_properties(hjb_other_arch PROPERTIES CUDA_ARCHITECTURES "${HJB_TEST_OTHER_ARCH}")
    target_include_directories(hjb_other_arch PUBLIC $<TARGET_PROPERTY:hjb,INCLUDE_DIRECTORIES>)
    target_compile_definitions(hjb_other_arch PUBLIC $<TARGET_PROPERTY:hjb,COMPILE_DEFINITIONS>)
    target_compile_options(hjb_other_arch PRIVATE $<TARGET_PROPERTY:hjb,COMPILE_OPTIONS>)
    target_link_libraries(hjb_other_arch PUBLIC CUDA::cudart)

    add_executable(hjb_wrong_arch_tests main.cpp test_unusable_gpu.cpp)
    target_compile_definitions(hjb_wrong_arch_tests PRIVATE HJB_WRONG_ARCH)
    target_link_libraries(hjb_wrong_arch_tests PRIVATE hjb_other_arch)
    add_test(NAME wrong_arch COMMAND hjb_wrong_arch_tests)
    set_tests_properties(wrong_arch PROPERTIES LABELS gpu)
endif()
