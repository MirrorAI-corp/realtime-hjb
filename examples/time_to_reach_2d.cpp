// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Mirror AI, Corp.

// Minimum time-to-reach for a vehicle in a wind field.
//
// A vehicle moves at up to a_max = 1 in any direction, carried by a wind
// w(x) = (0.4, 0) and pushed by a bounded disturbance of size b_max = 0.25.
// The solver propagates the level set of the target (a disk of radius 0.1 at
// the origin) and records, for every cell, the first time the front reaches
// it: the guaranteed time-to-reach (TTR) map.
//
// Usage: time_to_reach_2d [N]       (default N = 200)
// Output: ttr.npy (shape N x N, +inf where the target is not reachable within T).

#include <hjb/hjb.hpp>

#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>

static void solve(int N) {
    using hjb::BoundaryType;
    hjb::Grid grid = hjb::Grid::create(
        2, {-1.0, -1.0}, {1.0, 1.0}, {N, N},
        {BoundaryType::Extrapolate, BoundaryType::Extrapolate});

    hjb::ArrayND target = hjb::shapeSphere(grid, {0.0, 0.0}, 0.1);

    // The wind is a per-cell field; here it is constant.
    hjb::ArrayND wind_x(grid), wind_y(grid);
    wind_x.fill(0.4);
    wind_y.fill(0.0);

    hjb::SolveOptions opts;
    opts.accuracy = hjb::AccuracyLevel::VeryHigh;  // WENO5 + TVD-RK3
    opts.precision = hjb::Precision::FP32;
    opts.tMax = 1.5;
    opts.computeTTR = true;

    // The first call also creates the CUDA context; time a second call.
    const double a_max = 1.0, b_max = 0.25;
    hjb::gpu::solveGPU_Drifter(grid, target, opts, wind_x, wind_y, a_max, b_max);
    auto t0 = std::chrono::steady_clock::now();
    hjb::SolveResult r = hjb::gpu::solveGPU_Drifter(grid, target, opts, wind_x, wind_y, a_max, b_max);
    double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();

    int reached = 0;
    for (int i = 0; i < grid.total_points; ++i) reached += std::isfinite(r.ttr[i]);
    std::printf("Time-to-reach, N=%d, FP32: %d of %d cells reach the target within T = %.1f, solved in %.2f ms\n",
                N, reached, grid.total_points, opts.tMax, ms);

    // Two points at the same distance from the target, one upwind and one
    // downwind. Exact: 0.5 / (1 - 0.25 + 0.4) = 0.435 and 0.5 / (1 - 0.25 - 0.4) = 1.429.
    std::printf("TTR from (-0.6, 0): %.3f   from (+0.6, 0): %.3f\n",
                hjb::valueAt(grid, r.ttr, {-0.6, 0.0}), hjb::valueAt(grid, r.ttr, {0.6, 0.0}));

    // The fastest way to the target is to push against the gradient of the TTR.
    // It exists only inside the reached region, so check the TTR first.
    const std::array<double, hjb::kMaxDim> start{0.3, 0.4};
    const double ttr = hjb::valueAt(grid, r.ttr, start);
    if (std::isfinite(ttr)) {
        const std::array<double, hjb::kMaxDim> p = hjb::gradientAt(grid, r.ttr, start);
        const double length = std::hypot(p[0], p[1]);
        std::printf("TTR from (0.3, 0.4): %.3f, steering towards (%.2f, %.2f)\n",
                    ttr, -p[0] / length, -p[1] / length);
    }

    hjb::writeNpy("ttr.npy", r.ttr.data(), {N, N});
    std::printf("wrote ttr.npy\n");
}

static const char* const kUsage =
    "Usage: time_to_reach_2d [N]\n"
    "  N  grid points per dimension, at least 2 (default 200)\n"
    "Writes the time-to-reach map to ttr.npy in the current directory.\n";

int main(int argc, char** argv) {
    try {
        int N = 200;
        for (int i = 1; i < argc; ++i) {
            const std::string arg = argv[i];
            char* end = nullptr;
            if (arg == "--help" || arg == "-h") {
                std::fputs(kUsage, stdout);
                return 0;
            }
            if (i > 1) throw std::invalid_argument("unexpected argument '" + arg + "'; see time_to_reach_2d --help");
            const long n = std::strtol(argv[i], &end, 10);
            if (arg.empty() || *end || n < 2 || n > 100000)
                throw std::invalid_argument("N must be a whole number from 2 to 100000, got '" + arg + "'");
            N = static_cast<int>(n);
        }
        solve(N);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "time_to_reach_2d: %s\n", e.what());
        return 1;
    }
    return 0;
}
