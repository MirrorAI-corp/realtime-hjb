# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Mirror AI, Corp.

# Host-side code only: needs no GPU, so CI runs it (ctest -L host).
add_executable(hjb_host_tests main.cpp test_host.cpp)
target_link_libraries(hjb_host_tests PRIVATE RealtimeHJB::hjb)
add_test(NAME host COMMAND hjb_host_tests)
set_tests_properties(host PROPERTIES LABELS host)

# The solvers, against closed-form solutions where they exist. Needs a GPU.
add_executable(hjb_tests main.cpp
    test_solver_2d.cpp test_solver_drifter.cpp test_solver_3d.cpp test_solver_4d.cpp test_runtime.cpp)
target_link_libraries(hjb_tests PRIVATE RealtimeHJB::hjb)
find_package(Threads REQUIRED)
target_link_libraries(hjb_tests PRIVATE Threads::Threads)
if(HJB_PE4D_GLOBAL_LF)   # more dissipation, so wider accuracy limits in the 4D tests
    target_compile_definitions(hjb_tests PRIVATE HJB_PE4D_GLOBAL_LF)
endif()
add_test(NAME solvers COMMAND hjb_tests)
set_tests_properties(solvers PROPERTIES LABELS gpu)
