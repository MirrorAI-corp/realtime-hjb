// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Mirror AI, Corp.

// 4D pursuit-evasion game.

#include "harness.hpp"

using namespace test;

HJB_TEST(pe4d_fp32_and_fp64_agree) {
    const int N = 25;
    hjb::Grid g = hjb::Grid::create(4, {-1, -1, -1, -1}, {1, 1, 1, 1}, {N, N, N, N}, {E, E, E, E});
    hjb::ArrayND v0(g);
    forEachPoint(g, [&](int i, const double* x) { v0[i] = std::hypot(x[0] - x[2], x[1] - x[3]) - 0.2; });
    hjb::SolveOptions o = options(0.8);
    const int c64 = cellsInside(hjb::gpu::solveGPU_PursuitEvasion4D(g, v0, o, 1.0, 0.7).final_data);
    o.precision = hjb::Precision::FP32;
    const int c32 = cellsInside(hjb::gpu::solveGPU_PursuitEvasion4D(g, v0, o, 1.0, 0.7).final_data);
    CHECK(c64 > cellsInside(v0) && near(c32, c64, 0.002), "cells FP64 %d, FP32 %d", c64, c32);
}
