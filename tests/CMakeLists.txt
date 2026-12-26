# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Mirror AI, Corp.

# Host-side code only: needs no GPU, so CI runs it (ctest -L host).
find_package(Threads REQUIRED)
set(internal_headers ${PROJECT_SOURCE_DIR}/src ${PROJECT_BINARY_DIR}/src)
add_executable(hjb_host_tests main.cpp test_host.cpp test_host_loop.cpp test_formula.cpp test_model.cpp
    test_rtc_host.cpp test_solution.cpp test_filter.cpp test_audit.cpp test_reduction.cpp test_decomposition.cpp)
target_link_libraries(hjb_host_tests PRIVATE RealtimeHJB::hjb Threads::Threads ${CMAKE_DL_LIBS})
target_include_directories(hjb_host_tests PRIVATE ${internal_headers})
target_compile_options(hjb_host_tests PRIVATE -Wall -Wextra)
add_test(NAME host COMMAND hjb_host_tests)
set_tests_properties(host PROPERTIES LABELS host ENVIRONMENT "HJB_TEST_SOURCES=${PROJECT_SOURCE_DIR}/src/")

# The solvers, against closed-form solutions where they exist. Needs a GPU.
add_executable(hjb_tests main.cpp
    test_solver_2d.cpp test_solver_drifter.cpp test_solver_3d.cpp test_solver_4d.cpp
    test_schemes.cpp test_runtime.cpp test_general_kernel.cu test_rtc.cpp cuda_calls.cpp)
target_compile_options(hjb_tests PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--use_fast_math>)
target_link_libraries(hjb_tests PRIVATE RealtimeHJB::hjb Threads::Threads ${CMAKE_DL_LIBS})
target_include_directories(hjb_tests PRIVATE ${internal_headers})
# Sends the CUDA calls of a program through cuda_calls.cpp, which counts them
# and can make them fail.
set(wrapped_calls "")
foreach(function cudaMalloc cudaFree cudaMemcpyAsync cudaMemcpy cudaStreamCreateWithFlags
        cudaStreamDestroy cudaStreamSynchronize cudaGetLastError
        cudaLibraryLoadData cudaLibraryUnload cudaLaunchKernel __cudaLaunchKernel)
    list(APPEND wrapped_calls "LINKER:--wrap=${function}")
endforeach()
target_link_options(hjb_tests PRIVATE ${wrapped_calls})
if(HJB_PE4D_GLOBAL_LF)   # more dissipation, so wider accuracy limits in the 4D tests
    target_compile_definitions(hjb_tests PRIVATE HJB_PE4D_GLOBAL_LF)
endif()
add_test(NAME solvers COMMAND hjb_tests)
set_tests_properties(solvers PROPERTIES LABELS gpu)

# The Solver, without the answers that are made from a solve. On the host, and on the GPU.
add_executable(hjb_solver_tests main.cpp test_nodes.cpp test_solver.cpp recorded_solve.cpp)
add_executable(hjb_solver_gpu_tests main.cpp test_solver.cpp test_solver_gpu.cpp recorded_solve.cpp cuda_calls.cpp)
foreach(program hjb_solver_tests hjb_solver_gpu_tests)
    target_link_libraries(${program} PRIVATE RealtimeHJB::hjb Threads::Threads)
    target_include_directories(${program} PRIVATE ${internal_headers})
endforeach()
target_compile_definitions(hjb_solver_gpu_tests PRIVATE HJB_GENERAL_TESTS_ON_GPU)
target_link_options(hjb_solver_gpu_tests PRIVATE ${wrapped_calls})
add_test(NAME solver COMMAND hjb_solver_tests)
set_tests_properties(solver PROPERTIES LABELS host)
add_test(NAME solver_gpu COMMAND hjb_solver_gpu_tests)
set_tests_properties(solver_gpu PROPERTIES LABELS gpu)

# What happens after a kernel of the application has crashed the device.
add_executable(hjb_device_fault_tests main.cpp test_device_fault.cpp)
target_link_libraries(hjb_device_fault_tests PRIVATE RealtimeHJB::hjb)
target_include_directories(hjb_device_fault_tests PRIVATE ${internal_headers})
add_test(NAME device_fault COMMAND hjb_device_fault_tests)
set_tests_properties(device_fault PROPERTIES LABELS gpu)

# General systems, reductions, decompositions, filters and audits, solved on the host in
# double precision. Needs no GPU and hides those there are, so CI runs it.
set(general_tests
    general/test_closed_forms.cpp general/test_long_horizon.cpp general/test_policy.cpp
    general/test_reductions.cpp general/test_reduced_answers.cpp general/test_decomposition.cpp
    general/test_decomposed_answers.cpp general/test_plan_solver.cpp general/test_walls.cpp
    general/test_ridges.cpp general/test_closed_loops.cpp)
add_executable(hjb_general_tests main.cpp general/test_formulas.cpp general/test_no_gpu.cpp ${general_tests})
target_include_directories(hjb_general_tests PRIVATE ${internal_headers})
target_link_libraries(hjb_general_tests PRIVATE RealtimeHJB::hjb Threads::Threads)
target_compile_options(hjb_general_tests PRIVATE -Wall -Wextra)
add_test(NAME general COMMAND hjb_general_tests)
set_tests_properties(general PROPERTIES LABELS host)

# The same cases with generated kernels in FP32, and a comparison with the solvers above.
add_executable(hjb_general_gpu_tests main.cpp general/test_gpu.cpp ${general_tests})
target_include_directories(hjb_general_gpu_tests PRIVATE ${internal_headers})
target_link_libraries(hjb_general_gpu_tests PRIVATE RealtimeHJB::hjb Threads::Threads)
target_compile_options(hjb_general_gpu_tests PRIVATE -Wall -Wextra)
target_compile_definitions(hjb_general_gpu_tests PRIVATE HJB_GENERAL_TESTS_ON_GPU)
add_test(NAME general_gpu COMMAND hjb_general_gpu_tests)
set_tests_properties(general_gpu PROPERTIES LABELS gpu)

# The solvers with no GPU to run on. Hiding the GPUs makes this a host test.
add_executable(hjb_no_gpu_tests main.cpp test_unusable_gpu.cpp test_no_compiler.cpp)
target_link_libraries(hjb_no_gpu_tests PRIVATE RealtimeHJB::hjb)
target_include_directories(hjb_no_gpu_tests PRIVATE ${internal_headers})
target_link_options(hjb_no_gpu_tests PRIVATE "LINKER:--wrap=dlopen")
add_test(NAME no_gpu COMMAND hjb_no_gpu_tests)
set_tests_properties(no_gpu PROPERTIES LABELS host ENVIRONMENT CUDA_VISIBLE_DEVICES=-1)

# The code in the documentation, see docs_code.py.
find_package(Python3 3.9 COMPONENTS Interpreter)
if(Python3_FOUND)
    set(pages ${PROJECT_SOURCE_DIR}/README.md)
    foreach(page getting-started systems reductions concepts solvers using-in-your-project)
        list(APPEND pages ${PROJECT_SOURCE_DIR}/docs/${page}.md)
    endforeach()
    set(docs_code ${CMAKE_CURRENT_BINARY_DIR}/docs_code.cpp)
    add_custom_command(OUTPUT ${docs_code} DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/docs_code.py ${pages}
        COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/docs_code.py ${docs_code} ${pages})
    add_executable(hjb_docs_tests ${docs_code})
    target_link_libraries(hjb_docs_tests PRIVATE RealtimeHJB::hjb)
    target_compile_options(hjb_docs_tests PRIVATE -Wall -Wextra -Wno-unused-variable -Wno-unused-but-set-variable)
    add_test(NAME docs COMMAND hjb_docs_tests)
    set_tests_properties(docs PROPERTIES LABELS gpu)
else()
    message(STATUS "Python 3.9 or later not found: the code in the documentation is not tested")
endif()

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
    target_link_libraries(hjb_other_arch PUBLIC CUDA::cudart Threads::Threads ${CMAKE_DL_LIBS})

    add_executable(hjb_wrong_arch_tests main.cpp test_unusable_gpu.cpp)
    target_compile_definitions(hjb_wrong_arch_tests PRIVATE HJB_WRONG_ARCH)
    target_link_libraries(hjb_wrong_arch_tests PRIVATE hjb_other_arch)
    add_test(NAME wrong_arch COMMAND hjb_wrong_arch_tests)
    set_tests_properties(wrong_arch PROPERTIES LABELS gpu)
endif()
