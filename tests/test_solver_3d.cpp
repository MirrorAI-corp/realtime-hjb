// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Mirror AI, Corp.

// Air3D collision-avoidance game.

#include "harness.hpp"

using namespace test;

// 11197 cells at N = 51 (hj_reachability: 11201).
HJB_TEST(air3d_tube_matches_reference) {
    hjb::Grid g = hjb::Grid::create(3, {-20, -20, 0}, {20, 20, 2 * M_PI}, {51, 51, 51}, {E, E, P});
    hjb::ArrayND v0 = hjb::shapeCylinder(g, {false, false, true}, {0, 0, 0}, 5.0);
    for (auto p : {hjb::Precision::FP64, hjb::Precision::FP32}) {
        hjb::SolveOptions o = options(2.0, hjb::AccuracyLevel::VeryHigh, p);
        o.computeTTR = false;
        const int n = cellsInside(hjb::gpu::solveGPU_Air3D(g, v0, o, 5.0, 5.0, 1.0).final_data);
        CHECK(near(n, 11197, 0.002), "%s: %d cells (expect 11197)", p == hjb::Precision::FP32 ? "FP32" : "FP64", n);
    }
}
