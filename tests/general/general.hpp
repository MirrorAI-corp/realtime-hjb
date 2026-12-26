// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Mirror AI, Corp.

// Shared by the tests of general systems. Each file is compiled into two programs:
// hjb_general_tests solves on the host in double precision, needs no GPU and runs in
// CI; hjb_general_gpu_tests runs the same cases with generated kernels in FP32.

#pragma once

#include "../harness.hpp"

#include <hjb/audit.hpp>
#include <hjb/filter.hpp>
#include <hjb/model.hpp>
#include <hjb/problem.hpp>
#include <hjb/reduction.hpp>
#include <hjb/solver.hpp>
#include <hjb/value_function.hpp>

#include <algorithm>
#include <memory>
#include <random>
#include <string>
#include <utility>
#include <vector>

namespace test {

using Vector = std::vector<double>;
using hjb::Ball;
using hjb::Expr;
using hjb::Interval;
using hjb::Model;
using hjb::Verdict;

inline hjb::SolverOptions solverOptions() {
    hjb::SolverOptions o;
#ifdef HJB_GENERAL_TESTS_ON_GPU
    o.backend = hjb::Backend::Gpu;
    o.precision = hjb::Precision::FP32;
#else
    o.backend = hjb::Backend::Host;
    o.precision = hjb::Precision::FP64;
#endif
    return o;
}

/// The solution at `horizon` on a grid with the edges of gridFor(). A cell without a number
/// ends the test: it would count as "outside" wherever V <= 0 is asked.
inline std::shared_ptr<const hjb::Solution> withoutNaN(std::shared_ptr<const hjb::Solution> s) {
    for (const double v : s->values().hostVec()) if (!std::isfinite(v)) throw std::runtime_error("V is not finite");
    for (const double t : s->arrivals().hostVec()) if (std::isnan(t)) throw std::runtime_error("an arrival time is NaN");
    return s;
}
inline std::shared_ptr<const hjb::Solution> solve(const hjb::Problem& problem, const std::vector<hjb::GridAxis>& axes,
                                                  double horizon, hjb::SolverOptions options = solverOptions()) {
    return withoutNaN(hjb::Solver(problem, hjb::gridFor(problem.model(), axes), options).solve(horizon));
}
inline std::shared_ptr<const hjb::Solution> solveUntilSettled(const hjb::Problem& problem,
                                                              const std::vector<hjb::GridAxis>& axes, double max_horizon) {
    return withoutNaN(hjb::Solver(problem, hjb::gridFor(problem.model(), axes), solverOptions()).solveUntilSettled(max_horizon));
}

/// worst = max(worst, error), where NaN counts as an infinite error. std::fmax would ignore it.
inline void keepLargest(double& worst, double error) {
    if (!(error <= worst)) worst = std::isnan(error) ? INFINITY : error;
}

/// The error of V at the grid points where use(x) holds, against exact(x).
struct Errors {
    double mean = 0, max = 0;
    int points = 0, wrong_side = 0;   // wrong_side: V <= 0 and exact <= 0 disagree
};
template <typename Exact, typename Use>
Errors errors(const hjb::Solution& s, Exact&& exact, Use&& use) {
    Errors e;
    forEachPoint(s.grid(), [&](int i, const double* x) {
        if (!use(x)) return;
        const double v = exact(x), error = std::fabs(s.values()[i] - v);
        e.mean += error;
        keepLargest(e.max, error);
        e.wrong_side += (s.values()[i] <= 0) != (v <= 0);
        ++e.points;
    });
    e.mean /= std::max(1, e.points);
    return e;
}

/// Cells that are inside one set and outside the other. NaN is in neither.
inline int cellsThatDiffer(const hjb::ArrayND& a, const hjb::ArrayND& b) {
    if (a.size() != b.size()) return std::max(a.size(), b.size());
    int n = 0;
    for (int i = 0; i < a.size(); ++i) n += std::isnan(a[i]) || std::isnan(b[i]) || (a[i] <= 0) != (b[i] <= 0);
    return n;
}

/// The library refuses the arguments: std::invalid_argument.
template <typename Fn>
bool refused(Fn&& fn) { return throws<std::invalid_argument>(fn); }

inline const char* name(hjb::Relation r) {
    switch (r) {
        case hjb::Relation::Exact: return "Exact";
        case hjb::Relation::Lower: return "Lower";
        default: return "Upper";
    }
}

} // namespace test
