// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Mirror AI, Corp.

// Drifter solver and agent labels against closed-form solutions.

#include "harness.hpp"

using namespace test;

// Constant wind w, speed a, disturbance b: the disk target is reached from x
// at the smallest t with |x + w t| <= r + (a - b) t.
HJB_TEST(drifter_ttr_in_constant_wind) {
    hjb::Grid g = square(200);
    hjb::ArrayND v0 = hjb::shapeSphere(g, {0, 0}, 0.1), wx(g), wy(g);
    wx.fill(0.4);
    hjb::SolveOptions o = options(1.5, hjb::AccuracyLevel::VeryHigh, hjb::Precision::FP32);
    hjb::SolveResult r = hjb::gpu::solveGPU_Drifter(g, v0, o, wx, wy, 1.0, 0.25);
    auto ttr = [&](double x) { return r.ttr[g.flatIndex2D((int)std::lround((x + 1) / g.dx[0]), 100)]; };
    CHECK(near(ttr(-0.6), 0.5 / 1.15, 0.03), "upwind start: TTR %.4f, exact %.4f", ttr(-0.6), 0.5 / 1.15);
    CHECK(near(ttr(0.6), 0.5 / 0.35, 0.03), "downwind start: TTR %.4f, exact %.4f", ttr(0.6), 0.5 / 0.35);
}
