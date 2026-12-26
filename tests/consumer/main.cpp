// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Mirror AI, Corp.

// Uses RealtimeHJB from another CMake project: a system written as formulas on the CPU
// and, unless it is called with --host, one of the five functions on the GPU.

#include <hjb/hjb.hpp>

#include <cstdio>
#include <exception>
#include <string>

int main(int argc, char** argv) {
    try {
        hjb::Model m;   // a point with the speed 1 gets within 0.1 of 0 from up to 0.6 away in 0.5 s
        const hjb::Expr x = m.state("x");
        m.rate(x, m.control("u", hjb::Interval{-1, 1}));
        hjb::SolverOptions host;
        host.backend = hjb::Backend::Host;
        host.precision = hjb::Precision::FP64;
        const auto answer = hjb::Solver(reach(m, abs(x) - 0.1), hjb::gridFor(m, {{-1, 1, 101}}), host).solve(0.5);
        if (answer->verdict({0.5}) != hjb::Verdict::Guaranteed || answer->verdict({0.7}) != hjb::Verdict::NotGuaranteed || !audit(*answer).passed()) {
            std::fprintf(stderr, "consumer: wrong answer\n%s", answer->report().c_str());
            return 1;
        }
        std::printf("RealtimeHJB %s: the point arrives after %.3f s\n", HJB_VERSION_STRING, answer->arrival({0.5}));
        if (argc > 1 && std::string(argv[1]) == "--host") return 0;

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
