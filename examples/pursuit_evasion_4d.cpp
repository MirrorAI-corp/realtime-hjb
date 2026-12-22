// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Mirror AI, Corp.

// Four-dimensional pursuit-evasion in the plane.
//
// The state is (x_ego, y_ego, x_obs, y_obs): the positions of a pursuer (speed
// up to v_ego = 1) and an evader (speed up to v_obs = 0.7) in [-1, 1]^2.
// Capture happens when they are closer than r = 0.2. The tube at horizon T is
// every joint state from which the pursuer can capture the evader within T,
// whatever the evader does.
//
// The evader does best by running straight away, which gives the exact capture
// time (distance - r) / (v_ego - v_obs) to compare with. A run can be up to
// v_obs * T long. Where it would leave the grid, the solver has to guess what
// lies beyond and the result means little, so the domain must extend at least
// v_obs * T past the region you care about. The program reports only on states
// for which it does.
//
// Usage: pursuit_evasion_4d [N] [fp64]    (default N = 31, FP32)

#include <hjb/hjb.hpp>

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>

int main(int argc, char** argv) try {
    const int N = argc > 1 ? std::atoi(argv[1]) : 31;
    const bool fp64 = argc > 2 && std::strcmp(argv[2], "fp64") == 0;
    const double v_ego = 1.0, v_obs = 0.7, r = 0.2, horizon = 0.8;

    using hjb::BoundaryType;
    const BoundaryType E = BoundaryType::Extrapolate;
    const hjb::Grid grid = hjb::Grid::create(4, {-1, -1, -1, -1}, {1, 1, 1, 1}, {N, N, N, N}, {E, E, E, E});
    auto distance = [&](const int* idx) {
        return std::hypot(grid.coord(0, idx[0]) - grid.coord(2, idx[2]), grid.coord(1, idx[1]) - grid.coord(3, idx[3]));
    };

    // Capture set: distance between the two agents below r. Initial values can
    // be any function that is negative exactly on the target set, best a signed
    // distance like this one.
    hjb::ArrayND v0(grid);
    int idx[hjb::kMaxDim];
    for (int i = 0; i < grid.total_points; ++i) {
        grid.unflatIndex(i, idx);
        v0[i] = distance(idx) - r;
    }

    hjb::SolveOptions opts;
    opts.precision = fp64 ? hjb::Precision::FP64 : hjb::Precision::FP32;
    opts.tMax = horizon;

    hjb::gpu::solveGPU_PursuitEvasion4D(grid, v0, opts, v_ego, v_obs);  // warm-up (CUDA context)
    const auto t0 = std::chrono::steady_clock::now();
    const hjb::SolveResult result = hjb::gpu::solveGPU_PursuitEvasion4D(grid, v0, opts, v_ego, v_obs);
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    std::printf("4D pursuit-evasion, %d^4 states, %s, horizon %.1f: solved in %.1f ms\n",
                N, fp64 ? "FP64" : "FP32", horizon, ms);

    // The tube, for evaders that start at least v_obs * horizon from every edge.
    const double reach = 1.0 - v_obs * horizon;
    int states = 0, captured = 0, exact = 0;
    for (int i = 0; i < grid.total_points; ++i) {
        grid.unflatIndex(i, idx);
        if (std::fabs(grid.coord(2, idx[2])) > reach || std::fabs(grid.coord(3, idx[3])) > reach) continue;
        ++states;
        captured += result.final_data[i] <= 0.0;
        exact += (distance(idx) - r) / (v_ego - v_obs) <= horizon;
    }
    std::printf("Evader at |x|, |y| <= %.2f: capture is certain from %d of %d states (exact: %d)\n",
                reach, captured, states, exact);

    // One state: pursuer near (-0.2, 0), evader near (0.2, 0).
    const int left = int(std::lround(0.8 / grid.dx[0])), right = int(std::lround(1.2 / grid.dx[0])), mid = N / 2;
    const int state[4] = {left, mid, right, mid};
    std::printf("Pursuer %.2f behind the evader: captured after %.3f (exact: %.3f)\n",
                distance(state), result.ttr[grid.flatIndex(state)], (distance(state) - r) / (v_ego - v_obs));
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
}
