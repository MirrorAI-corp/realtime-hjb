// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Mirror AI, Corp.

// Shared by the tests of reductions and decompositions.

#pragma once

#include "harness.hpp"

#include "../src/detail/reduction.hpp"

#include <algorithm>
#include <random>

namespace test {

using hjb::Expr;
using hjb::Interval;
using hjb::Model;
using hjb::Plan;
using hjb::Problem;
using hjb::detail::Game;
using hjb::detail::Point;

using Vector = std::vector<double>;
using List = std::vector<Expr>;

inline Point pointAt(const Vector& x, double t = 0) {
    Point p;
    p.x = x.data();
    p.t = t;
    return p;
}
inline Vector valuesOf(const List& formulas, const Vector& x) {
    Vector out;
    for (const Expr& e : formulas) out.push_back(hjb::detail::evaluate(e, pointAt(x)));
    return out;
}

inline const hjb::Leaf& leafOf(const Plan& p) { return p.leaves().at(0); }
inline int states(const Plan& p) { return leafOf(p).problem().model().dim(); }

/// The largest difference between H of the original problem and of its leaf, and between their
/// sets, at random states. The slope over the original states comes from difference quotients of the
/// coordinates, so that this shares nothing with the library but Game::hamiltonian().
struct Differences { double h = 0, set = 0; };
inline Differences compare(const Problem& original, const hjb::Leaf& leaf, double size = 6, int samples = 2000) {
    const Problem& small = leaf.problem();
    const Game full(original.model(), original.goal()), reduced(small.model(), small.goal());
    const std::size_t n = std::size_t(full.dim()), m = std::size_t(reduced.dim());
    Random r(7);
    Differences d;
    for (int k = 0; k < samples; ++k) {
        const Vector x = r.vector(int(n), -size, size), q = r.vector(int(m), -1, 1), z = valuesOf(leaf.coordinates(), x);
        const double t = r(0, 5);
        Vector p(n);
        for (std::size_t j = 0; j < n; ++j) {
            const double e = 1e-4;
            Vector there[4] = {x, x, x, x};
            const double steps[4] = {-2 * e, -e, e, 2 * e}, weights[4] = {1, -8, 8, -1};
            for (int s = 0; s < 4; ++s) {
                there[s][j] += steps[s];
                const Vector moved = valuesOf(leaf.coordinates(), there[s]);
                for (std::size_t i = 0; i < m; ++i) p[j] += q[i] * weights[s] * (moved[i] - z[i]) / (12 * e);
            }
        }
        const double a = full.hamiltonian(pointAt(x, t), p.data()), b = reduced.hamiltonian(pointAt(z, t), q.data());
        d.h = std::max(d.h, std::fabs(a - b) / (1 + std::fabs(a)));
        for (const auto& pair : {std::make_pair(original.set(), small.set()),
                                 std::make_pair(original.obstacle().value_or(0.0), small.obstacle().value_or(0.0))})
            d.set = std::max(d.set, original.endOnly() != small.endOnly() ? INFINITY : std::fabs(hjb::detail::evaluate(pair.first, pointAt(x, t)) - hjb::detail::evaluate(pair.second, pointAt(z, t))));
    }
    return d;
}

/// The answer to a problem from the one to its leaf, with the values of the model.
inline std::shared_ptr<const hjb::detail::LeafAnswer> lifted(const Problem& p, const hjb::Leaf& leaf, std::shared_ptr<const hjb::Solution> answer) {
    return hjb::detail::lift(std::make_shared<const hjb::detail::Lift>(p, leaf), std::move(answer), {p.model(), {}});
}

/// Vehicles with a heading: x' = speed cos h + wind, y' = speed sin h + wind, h' = turn.
struct Vehicle {
    Expr x, y, h, turn;
    Vehicle(Model& m, const std::string& n, bool control, double rate = 1)
        : x(m.state("x" + n)), y(m.state("y" + n)), h(m.angle("h" + n)),
          turn(control ? m.control("turn" + n, Interval{-rate, rate}) : m.disturbance("turn" + n, Interval{-rate, rate})) {}
    void drive(Model& m, const Expr& speed, const Expr& wind_x = 0.0, const Expr& wind_y = 0.0) const {
        m.rate(x, speed * cos(h) + wind_x);
        m.rate(y, speed * sin(h) + wind_y);
        m.rate(h, turn);
    }
};
struct Pair {
    Model m;
    Vehicle a{m, "1", true}, b{m, "2", false};
    Expr distance() const { return hypot(a.x - b.x, a.y - b.y); }
};

} // namespace test
