// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Mirror AI, Corp.

// Uses RealtimeHJB from another CMake project. Building it is the test; running
// it needs a GPU.

#include <hjb/hjb.hpp>

#include <cstdio>
#include <exception>

int main() {
    try {
        using hjb::BoundaryType;
        hjb::Grid grid = hjb::Grid::create(2, {-1.0, -1.0}, {1.0, 1.0}, {51, 51},
                                           {BoundaryType::Extrapolate, BoundaryType::Extrapolate});
        hjb::ArrayND v0 = hjb::shapeSphere(grid, {0.0, 0.0}, 0.2);
        hjb::SolveOptions opts;
        opts.tMax = 0.5;
        hjb::SolveResult r = hjb::gpu::solveGPU_HolonomicL2(grid, v0, opts, 1.0);
        std::printf("RealtimeHJB %s: final time %.3f, V(0.5, 0.3) = %.3f\n", HJB_VERSION_STRING, r.final_time,
                    hjb::valueAt(grid, r.final_data, {0.5, 0.3}));
    } catch (const std::exception& e) {
        std::fprintf(stderr, "consumer: %s\n", e.what());
        return 1;
    }
    return 0;
}
