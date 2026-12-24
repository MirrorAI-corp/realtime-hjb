# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Mirror AI, Corp.

add_executable(hjb_benchmark benchmark.cpp)
target_link_libraries(hjb_benchmark PRIVATE RealtimeHJB::hjb)
