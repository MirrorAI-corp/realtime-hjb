# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Mirror AI, Corp.

foreach(ex air3d_brt time_to_reach_2d pursuit_evasion_4d)
    add_executable(${ex} ${ex}.cpp)
    target_link_libraries(${ex} PRIVATE RealtimeHJB::hjb)
endforeach()

# Systems written as formulas. Each program checks itself against known answers and fails if it
# misses one, so it is a test as well.
set(formula_examples floor_plan following two_aircraft ship_encounter close_approach
    hover generator moving_target)
foreach(ex ${formula_examples})
    add_executable(${ex} ${ex}.cpp)
    target_link_libraries(${ex} PRIVATE RealtimeHJB::hjb)
    target_compile_options(${ex} PRIVATE -Wall -Wextra)
endforeach()

# Larger example: closed-loop wildfire response with a fleet of drones
# (fleet_sim) and capture-basin Voronoi partitioning (wildfire_voronoi).
add_subdirectory(wildfire)

if(HJB_BUILD_TESTS)
    foreach(ex ${formula_examples})
        add_test(NAME ${ex} COMMAND ${ex})
        set_tests_properties(${ex} PROPERTIES LABELS gpu)
    endforeach()
    # On the CPU in double precision. The two that are missing here take minutes there:
    # floor_plan and ship_encounter.
    foreach(ex following two_aircraft close_approach hover generator moving_target)
        add_test(NAME ${ex}_host COMMAND ${ex} --host)
        set_tests_properties(${ex}_host PROPERTIES LABELS host)
    endforeach()

    # Argument handling. These runs end before the first solve, so they need no GPU.
    function(add_argument_test name status output program)
        add_test(NAME ${name} COMMAND ${CMAKE_COMMAND} "-DPROGRAM=$<TARGET_FILE:${program}>;${ARGN}"
                 -DSTATUS=${status} -DOUTPUT=${output} -P ${PROJECT_SOURCE_DIR}/cmake/check_program.cmake)
        set_tests_properties(${name} PROPERTIES LABELS host)
    endfunction()
    foreach(ex air3d_brt time_to_reach_2d)
        add_argument_test(${ex}_help 0 "Usage: ${ex}" ${ex} --help)
        add_argument_test(${ex}_not_a_number 1 "N must be" ${ex} fp64)
        add_argument_test(${ex}_too_small 1 "N must be" ${ex} 1)
        add_argument_test(${ex}_trailing_text 1 "N must be" ${ex} 51x)
    endforeach()
    add_argument_test(air3d_brt_misspelled_precision 1 "unexpected argument 'FP64'" air3d_brt 51 FP64)
    add_argument_test(air3d_brt_too_many_points 1 "2.31 - 1 grid points" air3d_brt 2000)
    add_argument_test(time_to_reach_2d_extra_argument 1 "unexpected argument" time_to_reach_2d 51 fp32)
    foreach(ex ${formula_examples})
        add_argument_test(${ex}_help 0 "Usage: ${ex}" ${ex} --help)
        add_argument_test(${ex}_misspelled_option 1 "Usage: ${ex}" ${ex} --hots)
    endforeach()
endif()
