// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Mirror AI, Corp.

// Backward reachable tube for the Air3D collision-avoidance game
// (Mitchell, Bayen and Tomlin, IEEE TAC 2005).
//
// Two aircraft fly at 5 m/s with turn rates of at most 1 rad/s. The state is
// the pursuer's position and heading relative to the evader. The evader steers
// to avoid collision (distance below 5 m) and the pursuer steers to cause it.
// The BRT at horizon T is every relative state from which the pursuer can force
// a collision within T seconds, whatever the evader does.
//
// Usage: air3d_brt [N] [fp32|fp64]      (default N = 51, FP32)
// Output: air3d_V.npy, the value function at t = T (shape N x N x N).

#include <hjb/hjb.hpp>

#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>

static void solve(int N, bool fp64) {
    // Relative state (x, y, psi): x and y in metres, psi the relative heading.
    // psi wraps around, so its boundary is periodic.
    using hjb::BoundaryType;
    hjb::Grid grid = hjb::Grid::create(
        3, {-20.0, -20.0, 0.0}, {20.0, 20.0, 2.0 * M_PI}, {N, N, N},
        {BoundaryType::Extrapolate, BoundaryType::Extrapolate, BoundaryType::Periodic});

    // Collision set: within 5 m in (x, y), for every heading. V0 < 0 inside.
    hjb::ArrayND v0 = hjb::shapeCylinder(grid, {false, false, true}, {0.0, 0.0, 0.0}, 5.0);

    hjb::SolveOptions opts;
    opts.accuracy = hjb::AccuracyLevel::VeryHigh;  // WENO5 + TVD-RK3
    opts.precision = fp64 ? hjb::Precision::FP64 : hjb::Precision::FP32;
    opts.tMax = 2.0;                                // horizon T, seconds
    opts.computeTTR = false;

    const double v_a = 5.0, v_b = 5.0, omega_max = 1.0;

    // The first call also creates the CUDA context; time a second call.
    hjb::gpu::solveGPU_Air3D(grid, v0, opts, v_a, v_b, omega_max);
    auto t0 = std::chrono::steady_clock::now();
    hjb::SolveResult r = hjb::gpu::solveGPU_Air3D(grid, v0, opts, v_a, v_b, omega_max);
    double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();

    int inside = 0;
    for (int i = 0; i < grid.total_points; ++i) inside += r.final_data[i] <= 0.0;

    std::printf("Air3D BRT, N=%d, %s: %d of %d cells in the tube, solved in %.2f ms\n",
                N, fp64 ? "FP64" : "FP32", inside, grid.total_points, ms);

    // What a safety filter does with the result: look up V at the measured
    // relative state. V0 is the distance minus 5 m, so V is the closest approach
    // that the evader can still guarantee, minus 5 m. The turn rate w of the
    // evader enters dV/dt as w * (y p_x - x p_y - p_psi) with p the gradient of
    // V, so the best evasion is a full turn in the direction of that factor.
    const std::array<double, hjb::kMaxDim> state{12.0, 6.0, M_PI};   // ahead to the left, oncoming
    const double V = hjb::valueAt(grid, r.final_data, state);
    const std::array<double, hjb::kMaxDim> p = hjb::gradientAt(grid, r.final_data, state);
    const double effect = state[1] * p[0] - state[0] * p[1] - p[2];
    std::printf("oncoming pursuer at (12 m, 6 m): the evader can keep %.2f m away (V = %.2f) by turning %s\n",
                V + 5.0, V, effect > 0.0 ? "left" : "right");

    hjb::writeNpy("air3d_V.npy", r.final_data.data(), {N, N, N});
    std::printf("wrote air3d_V.npy\n");
}

static const char* const kUsage =
    "Usage: air3d_brt [N] [fp32|fp64]\n"
    "  N          grid points per dimension, at least 2 (default 51)\n"
    "  fp32|fp64  precision of the solve (default fp32)\n"
    "Writes the value function to air3d_V.npy in the current directory.\n";

int main(int argc, char** argv) {
    try {
        int N = 51;
        bool fp64 = false;
        for (int i = 1; i < argc; ++i) {
            const std::string arg = argv[i];
            char* end = nullptr;
            if (arg == "--help" || arg == "-h") {
                std::fputs(kUsage, stdout);
                return 0;
            }
            if (i == 1) {
                const long n = std::strtol(argv[i], &end, 10);
                if (arg.empty() || *end || n < 2 || n > 100000)
                    throw std::invalid_argument("N must be a whole number from 2 to 100000, got '" + arg + "'");
                N = static_cast<int>(n);
            } else if (i == 2 && (arg == "fp32" || arg == "fp64")) {
                fp64 = arg == "fp64";
            } else {
                throw std::invalid_argument("unexpected argument '" + arg + "'; see air3d_brt --help");
            }
        }
        solve(N, fp64);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "air3d_brt: %s\n", e.what());
        return 1;
    }
    return 0;
}
