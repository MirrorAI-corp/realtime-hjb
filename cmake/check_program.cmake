# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Mirror AI, Corp.

# Runs a program and checks both its exit status and its output; ctest alone
# checks one or the other.
#   cmake "-DPROGRAM=path;arg1;arg2" -DSTATUS=1 -DOUTPUT=regex -P check_program.cmake

execute_process(COMMAND ${PROGRAM} RESULT_VARIABLE status OUTPUT_VARIABLE output ERROR_VARIABLE output)
message("${output}")
if(NOT status STREQUAL STATUS)
    message(FATAL_ERROR "exit status ${status}, expected ${STATUS}")
endif()
if(NOT output MATCHES "${OUTPUT}")
    message(FATAL_ERROR "the output does not match \"${OUTPUT}\"")
endif()
