// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Mirror AI, Corp.

// Answers whose values come from closed forms and not from a solver, for tests of what uses them.

#pragma once

#include "harness.hpp"

#include "../src/detail/solution_data.hpp"

#include <hjb/solver.hpp>

#include <algorithm>
#include <limits>
#include <random>

namespace test {

using hjb::ArrivalKind;
using hjb::Ball;
using hjb::BestInputs;
using hjb::Bounds;
using hjb::Expr;
using hjb::Goal;
using hjb::Interval;
using hjb::Model;
using hjb::Problem;
using hjb::Verdict;
using hjb::detail::SolutionData;

using Vector = std::vector<double>;
using Answer = std::shared_ptr<const hjb::detail::PolicySolution>;

constexpr double kInf = std::numeric_limits<double>::infinity();
constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();
constexpr double kPi = 3.14159265358979323846;

template <typename Fn>
hjb::ArrayND sample(const hjb::Grid& g, Fn&& fn) {
    hjb::ArrayND f(g);
    forEachPoint(g, [&](int i, const double* x) { f[i] = fn(x); });
    return f;
}

inline SolutionData blank(const Problem& p, const hjb::Grid& g) {
    return {p, g, {}, {}, {}, {}, {}, {}, 0.0, false, false, kInf, hjb::Precision::FP32, hjb::Backend::Gpu, 0, 0.0, {}, nullptr};
}

/// Data of a settled solve in double precision with V = fn(x).
template <typename Fn>
SolutionData settled(const Problem& p, const hjb::Grid& g, Fn&& fn) {
    SolutionData d = blank(p, g);
    d.values = sample(g, fn);
    d.horizon = 10;
    d.settled = true;
    d.precision = hjb::Precision::FP64;
    for (const auto& q : p.model().data().parameters) d.parameters.push_back(q.value);
    if (p.goal() == Goal::Reach && !p.endOnly()) d.arrivals = sample(g, [&](const double* x) { return fn(x) <= 0 ? 0.0 : kInf; });
    return d;
}


/// The message of the exception of type E that fn throws, or a note that it did not.
template <typename E, typename Fn>
std::string message(Fn&& fn) {
    try { fn(); } catch (const E& e) { return e.what(); } catch (const std::exception& e) { return std::string("wrong type: ") + e.what(); }
    return "no exception";
}

/// Braking before a wall: x' = v, v' = u, |u| <= 2, unsafe x <= 0. For ever,
/// V = x - v^2 / 4 for v < 0, else x.
struct Braking {
    Model m;
    Expr x = m.state("x"), v = m.state("v");
    Problem p = [this] {
        m.rate(x, v);
        m.rate(v, m.control("u", Interval{-2, 2}));
        return avoid(m, x);
    }();
    hjb::Grid g = hjb::Grid::create(2, {-1, -3}, {9, 2}, {101, 101}, {C, C});
    static double value(const double* z) { return z[0] - (z[1] < 0 ? z[1] * z[1] / 4 : 0); }
};

/// A vehicle with speed 1 that turns with radius 1 before a wall at x = 0: x' = cos h,
/// y' = sin h, h' = u, |u| <= 1. Heading for the wall, it turns the shorter way until it
/// drives along it, which takes 1 - |sin h| of the distance.
struct Turning {
    Model m;
    Expr x = m.state("x"), y = m.state("y"), h = m.angle("h");
    Problem p = [this] {
        m.rate(x, cos(h));
        m.rate(y, sin(h));
        m.rate(h, m.control("turn", Interval{-1, 1}));
        return avoid(m, x);
    }();
    hjb::Grid g = hjb::Grid::create(3, {-1, -1, 0}, {4, 1, 2 * kPi}, {51, 5, 72}, {C, C, P});
    static double value(const double* z) { return z[0] - (std::cos(z[2]) < 0 ? 1 - std::fabs(std::sin(z[2])) : 0); }
};

} // namespace test
