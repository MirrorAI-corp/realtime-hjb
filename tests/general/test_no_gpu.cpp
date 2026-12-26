// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Mirror AI, Corp.

// A solver that was asked for the GPU and finds none must say so, and never solve on the host
// instead; the host back end must work without one.

#include "systems.hpp"

#include <stdlib.h>   // setenv

using namespace test;

HJB_TEST(general_solver_does_not_fall_back_to_the_host) {
    setenv("CUDA_VISIBLE_DEVICES", "-1", 1);   // works because nothing in this program has used the GPU
    const DoubleIntegrator s(1);
    const hjb::Problem p = avoid(s.m, s.x);
    const hjb::Grid g = hjb::gridFor(s.m, {{-1, 1, 21}, {-1, 1, 21}});
    std::string message = "returned a result";
    try {
        hjb::Solver(p, g).solve(0.1);   // the GPU is the default
    } catch (const std::exception& e) { message = std::string("refused: ") + e.what(); }
    CHECK(message.rfind("refused: ", 0) == 0 && message.size() > 30, "%s", message.c_str());
    hjb::SolverOptions host;
    host.backend = hjb::Backend::Host;
    CHECK(hjb::Solver(p, g, host).solve(0.1)->values().size() == 441, "the host back end needs no GPU");
}
