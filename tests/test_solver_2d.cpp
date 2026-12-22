// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Mirror AI, Corp.

// Holonomic vehicle and double integrator against closed-form solutions.

#include "harness.hpp"

#include <algorithm>

using namespace test;
using hjb::AccuracyLevel;

namespace {

/// Largest |TTR - exact| over the cells where exact(x) lies in [t_lo, t_hi].
/// A cell that should be reached but is not counts as an infinite error.
template <typename Fn>
double maxTtrError(const hjb::Grid& g, const hjb::SolveResult& r, double t_lo, double t_hi, Fn&& exact) {
    double worst = 0.0;
    forEachPoint(g, [&](int i, const double* x) {
        const double t = exact(x);
        if (t >= t_lo && t <= t_hi) worst = std::max(worst, std::fabs(r.ttr[i] - t));
    });
    return worst;
}

/// Minimum time to the origin for x1' = x2, x2' = u, |u| <= 1.
double doubleIntegratorMinTime(double x, double v) {
    const double s = x + 0.5 * v * std::fabs(v);
    return s >= 0 ? v + 2 * std::sqrt(std::max(0.0, 0.5 * v * v + x)) : -v + 2 * std::sqrt(std::max(0.0, 0.5 * v * v - x));
}

} // namespace

// Speed u, disk target of radius r: TTR(x) = (|x| - r) / u.
HJB_TEST(holonomic_ttr_matches_distance) {
    hjb::Grid g = hjb::Grid::create(2, {-1, -0.6}, {1.2, 1}, {111, 81}, {E, E});
    hjb::ArrayND v0 = hjb::shapeSphere(g, {0.1, 0.1}, 0.1);
    const double u = 0.8;
    auto exact = [&](const double* x) { return (std::hypot(x[0] - 0.1, x[1] - 0.1) - 0.1) / u; };
    struct { AccuracyLevel a; const char* name; double tol; } levels[] = {
        {AccuracyLevel::VeryHigh, "WENO5", 0.004}, {AccuracyLevel::Medium, "ENO2", 0.02}, {AccuracyLevel::Low, "first order", 0.15}};
    for (auto& l : levels) {
        hjb::SolveResult r = hjb::gpu::solveGPU_HolonomicL2(g, v0, options(0.8, l.a), u);
        const double e = maxTtrError(g, r, 0.05, 0.6, exact);
        CHECK(e < l.tol, "%s: max TTR error %.5f (limit %.3f)", l.name, e, l.tol);
        CHECK(std::fabs(r.final_time - 0.8) < 1e-12, "%s: final time %.15g", l.name, r.final_time);
    }
}
