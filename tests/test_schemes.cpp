// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Mirror AI, Corp.

// Properties of the schemes that hold for several solvers, and closed forms for
// parts of the Hamiltonians that the accuracy tests of the solvers do not reach.

#include "problems.hpp"

#include <algorithm>
#include <array>
#include <limits>

using namespace test;
using hjb::AccuracyLevel;
using hjb::ArrayND;
using hjb::Grid;
using hjb::Precision;
using hjb::SolveOptions;
using hjb::SolveResult;

namespace {

/// Largest |a - b|; infinite if the sizes differ or a value is NaN.
double maxDifference(const std::vector<double>& a, const std::vector<double>& b) {
    if (a.size() != b.size()) return hjb::kInfinity;
    double worst = 0.0;
    for (std::size_t i = 0; i < a.size(); ++i)
        if (a[i] != b[i] && !(std::fabs(a[i] - b[i]) <= worst))
            worst = std::isnan(a[i] - b[i]) ? hjb::kInfinity : std::fabs(a[i] - b[i]);
    return worst;
}

/// The multi-index with the axes of each agent swapped: (1, 0) or (1, 0, 3, 2).
template <typename T>
std::array<T, hjb::kMaxDim> swapAxes(const std::array<T, hjb::kMaxDim>& a, int dim) {
    std::array<T, hjb::kMaxDim> b = a;
    for (int d = 0; d < dim; d += 2) std::swap(b[d], b[d + 1]);
    return b;
}

/// Data given on `from`, rearranged for the grid with swapped axes.
template <typename T>
std::vector<T> swapAxes(const std::vector<T>& data, const Grid& from, const Grid& to) {
    std::vector<T> out(data.size());
    for (std::size_t i = 0; i < data.size(); ++i) {
        std::array<int, hjb::kMaxDim> idx{};
        from.unflatIndex(int(i), idx.data());
        out[to.flatIndex(swapAxes(idx, from.dim).data())] = data[i];
    }
    return out;
}

/// The same problem with x and y exchanged.
Problem swapAxes(const Problem& p) {
    const Grid& g = p.grid;
    Problem q = p;
    q.grid = Grid::create(g.dim, swapAxes(g.min, g.dim), swapAxes(g.max, g.dim), swapAxes(g.N, g.dim), swapAxes(g.bdry, g.dim));
    const auto turn = [&](ArrayND& a) { a.hostVec() = swapAxes(a.hostVec(), g, q.grid); };
    turn(q.v0);
    q.options.obstacles = hjb::ObstacleDistance(swapAxes(obstacleValues(p.options), g, q.grid));
    q.options.target_sdf = swapAxes(p.options.target_sdf, g, q.grid);
    q.options.initial_labels = swapAxes(p.options.initial_labels, g, q.grid);
    if (g.dim == 4) {   // wall_mask, and ego_speed_map on the first two axes
        turn(q.fields[0]);
        for (int i = 0; i < g.N[0]; ++i)
            for (int j = 0; j < g.N[1]; ++j) q.fields[1][j * g.N[0] + i] = p.fields[1][i * g.N[1] + j];
    } else if (!q.fields.empty()) {   // flow_x and flow_y
        std::swap(q.fields[0], q.fields[1]);
        turn(q.fields[0]);
        turn(q.fields[1]);
    }
    return q;
}

} // namespace

// x and y play the same role for all vehicles that move freely in the plane, so
// exchanging them must exchange the result. The two axes have a different
// number of points, spacing and boundary type here.
HJB_TEST(schemes_treat_x_and_y_alike) {
    for (Problem p : problems()) {
        if (p.grid.dim == 3 || p.name == "double integrator") continue;
        const Grid& g = p.grid;
        p.grid = Grid::create(g.dim, g.min, g.max, g.N, {P, E, E, C});
        const Problem q = swapAxes(p);
        const SolveResult a = p.solve(), b = q.solve();
        const double dv = maxDifference(swapAxes(a.final_data.hostVec(), p.grid, q.grid), b.final_data.hostVec());
        const double dt = maxDifference(swapAxes(a.ttr.hostVec(), p.grid, q.grid), b.ttr.hostVec());
        const std::vector<std::uint16_t> labels = swapAxes(a.labels, p.grid, q.grid);
        int other_label = 0;
        for (std::size_t i = 0; i < labels.size(); ++i) other_label += labels[i] != b.labels[i];
        const double limit = p.singlePrecision() ? 1e-5 : 1e-12;
        CHECK(dv < limit && dt < limit && other_label == 0, "%s: max difference %.1e in V, %.1e in TTR, %d labels",
              p.name.c_str(), dv, dt, other_label);
    }
}

// The equation is homogeneous in V. Above |grad V| of about 1, where the epsilon
// of the WENO weights has no influence, the scheme is too, until its squares
// overflow. The jumps at the obstacle make |grad V| about 30 times the scale.
HJB_TEST(schemes_at_large_gradients) {
    const auto scaled = [](Problem p, double scale) {
        std::vector<double> obstacle = obstacleValues(p.options);
        for (std::vector<double>* data : {&p.v0.hostVec(), &obstacle, &p.options.target_sdf})
            for (double& v : *data) v *= scale;
        p.options.obstacles = hjb::ObstacleDistance(obstacle);
        SolveResult r = p.solve();
        for (double& v : r.final_data.hostVec()) v /= scale;
        return r;
    };
    for (const Problem& p : problems()) {
        const bool fp32 = p.singlePrecision();
        const SolveResult a = scaled(p, 1e6);
        for (double scale : {fp32 ? 1e10 : 1e25, fp32 ? 1e15 : 1e31}) {
            const SolveResult b = scaled(p, scale);
            const double size = p.grid.dim == 3 ? 20 : 1;   // of V, in the units of the problem
            const double dv = maxDifference(a.final_data.hostVec(), b.final_data.hostVec()) / size;
            CHECK(dv < (fp32 ? 1e-5 : 1e-11), "%s: V0 x %g gives the same V / scale as V0 x 1e6, max difference %.1e",
                  p.name.c_str(), scale, dv);
        }
    }
}

// Only the sign of an obstacle decides what is reached, so a mask gives the same
// result at any height from the largest |V0| outside the obstacle upwards. Inside
// the obstacle V is the height itself.
HJB_TEST(schemes_ignore_the_height_of_obstacles) {
    for (const Problem& p : problems()) {
        const std::vector<double> sdf = obstacleValues(p.options);
        if (sdf.empty()) continue;   // not supported
        double largest = 0.0;
        for (std::size_t i = 0; i < sdf.size(); ++i)
            if (sdf[i] <= 0) largest = std::max(largest, std::fabs(p.v0[int(i)]));
        const auto solve = [&](double height) {
            Problem q = p;
            std::vector<double> mask = sdf;
            for (double& x : mask) x = x > 0 ? height : -height;
            q.options.obstacles = hjb::ObstacleDistance(mask);
            return q.solve();
        };
        const SolveResult low = solve(largest);
        for (double height : {1e3 * largest, 1e9 * largest}) {
            const SolveResult high = solve(height);
            int different = 0, inside = 0, wrong_inside = 0;
            for (std::size_t i = 0; i < sdf.size(); ++i) {
                const int k = int(i);
                different += high.ttr[k] != low.ttr[k] || (!low.labels.empty() && high.labels[i] != low.labels[i]) ||
                             (sdf[i] <= 0 && high.final_data[k] != low.final_data[k]);
                inside += sdf[i] > 0;
                wrong_inside += sdf[i] > 0 && !near(high.final_data[k], height, 1e-6);
            }
            CHECK(different == 0 && wrong_inside == 0 && inside > 0, "%s, height %.3g: %d cells differ from height %.3g, "
                  "%d of %d obstacle cells have another V", p.name.c_str(), height, different, largest, wrong_inside, inside);
        }
    }
}

// A front that lands on a grid point exactly at the end of a step reaches it.
// All numbers are binary fractions: V = x - t without round-off, and the front
// passes one grid point every second step.
HJB_TEST(schemes_reach_a_point_where_v_is_zero) {
    const Grid g = Grid::create(2, {-0.5, -0.5}, {0.5, 0.5}, {9, 9}, {E, E});
    ArrayND v0(g);
    forEachPoint(g, [&](int i, const double* x) { v0[i] = x[0]; });
    SolveOptions o = options(0.25, AccuracyLevel::Low);
    o.factorCFL = 1.0;
    const SolveResult r = hjb::gpu::solveGPU_HolonomicL2(g, v0, o, 1.0);
    int zeros = 0, wrong = 0;
    forEachPoint(g, [&](int i, const double* x) {
        zeros += r.final_data[i] == 0;
        wrong += r.ttr[i] != (x[0] <= 0.25 ? std::max(x[0], 0.0) : hjb::kInfinity);
    });
    CHECK(zeros == 9 && wrong == 0, "V is exactly 0 at %d points, %d wrong TTR entries", zeros, wrong);
}

// Both turn rates act on the heading, so the heading can move at 2 omega_max.
// With both vehicles at rest and V0 = -K y + g(psi), K large, the evader turns
// one way all the time and the pursuer shifts g:
//     V(t) = K (x sin(w t) - y cos(w t)) + min of g over [psi - 2 w t, psi].
// The grid is coarse in x and y and fine in psi, so that the heading sets the
// time step.
HJB_TEST(schemes_air3d_heading_at_twice_the_turn_rate) {
    const double w = 0.8, T = 1.0, K = 1.0, window = 2 * w * T;
    const Grid g = Grid::create(3, {1.0, -0.5, 0}, {2.0, 0.5, 2 * M_PI}, {5, 5, 256}, {E, E, P});
    const auto shift = [&](double psi) {   // g = 0.3 cos, which has its minimum at pi
        const double from = std::remainder(psi - window - M_PI, 2 * M_PI), to = from + window;
        return -0.3 * (from <= 0 && to >= 0 ? 1.0 : std::max(std::cos(from), std::cos(to)));
    };
    ArrayND v0(g);
    forEachPoint(g, [&](int i, const double* x) { v0[i] = -K * x[1] + 0.3 * std::cos(x[2]); });
    for (Precision precision : {Precision::FP32, Precision::FP64}) {
        SolveOptions o = options(T, AccuracyLevel::VeryHigh, precision);
        o.restrictUpdate = false;
        const SolveResult r = hjb::gpu::solveGPU_Air3D(g, v0, o, 0.0, 0.0, w);
        double worst = 0.0;
        forEachPoint(g, [&](int i, const double* x) {
            const double exact = K * (x[0] * std::sin(w * T) - x[1] * std::cos(w * T)) + shift(x[2]);
            worst = std::max(worst, std::fabs(r.final_data[i] - exact));
        });
        CHECK(worst < 1.5e-3, "%s: max error in V %.2e", precision == Precision::FP32 ? "FP32" : "FP64", worst);
    }
}

// An evader faster than the pursuer gets away: the distance grows at the
// difference of the speeds, V(t) = d - r + (v_obs - v_ego) t.
HJB_TEST(schemes_pe4d_fast_evader) {
    const Grid g = Grid::create(4, {-1, -1, -1, -1}, {1, 1, 1, 1}, {15, 15, 15, 15}, {E, E, E, E});
    const double T = 0.4, v_ego = 0.1, v_obs = 1.0;
    ArrayND v0(g);
    forEachPoint(g, [&](int i, const double* x) { v0[i] = std::hypot(x[0] - x[2], x[1] - x[3]) - 0.3; });
    SolveOptions o = options(T, AccuracyLevel::VeryHigh, Precision::FP32);
    o.restrictUpdate = false;
    const SolveResult r = hjb::gpu::solveGPU_PursuitEvasion4D(g, v0, o, v_ego, v_obs);
    double worst = 0.0;
    forEachPoint(g, [&](int i, const double* x) {
        if (std::max({std::fabs(x[0]), std::fabs(x[1]), std::fabs(x[2]), std::fabs(x[3])}) > 0.55) return;
        worst = std::max(worst, std::fabs(r.final_data[i] - (v0[i] + (v_obs - v_ego) * T)));
    });
    CHECK(worst < 0.06, "max error in V %.3f", worst);
}

// Wind from the other side must give the mirrored result.
HJB_TEST(schemes_drifter_mirrored_wind) {
    for (Problem p : problems()) {
        if (p.name.find("drifter") == std::string::npos) continue;
        const Grid g = square(41);
        p.grid = g;
        p.options.obstacles = {};
        p.options.target_sdf.clear();
        p.options.initial_labels.clear();
        p.options.tMax = 1.0;
        p.v0 = hjb::shapeSphere(g, {0, 0}, 0.3);
        SolveResult r[2];
        for (int side : {0, 1}) {
            p.fields = {ArrayND(g), ArrayND(g)};
            p.fields[0].fill(side ? 3.0 : -3.0);
            p.fields[1].fill(side ? 2.0 : -2.0);
            r[side] = p.solve();
        }
        std::reverse(r[1].final_data.hostVec().begin(), r[1].final_data.hostVec().end());   // x -> -x, y -> -y
        const double dv = maxDifference(r[0].final_data.hostVec(), r[1].final_data.hostVec());
        CHECK(dv < (p.singlePrecision() ? 1e-5 : 1e-12), "%s: max difference in V %.1e", p.name.c_str(), dv);
    }
}

HJB_TEST(schemes_drifter_low_is_first_order) {
    for (const Problem& p : problems()) {
        if (p.name.find("drifter, WENO5") == std::string::npos) continue;
        SolveOptions low = p.options;
        low.accuracy = AccuracyLevel::Low;
        const SolveResult a = hjb::gpu::solveGPU_DrifterLow(p.grid, p.v0, p.options, p.fields[0], p.fields[1], 1.0, 0.25);
        const SolveResult b = hjb::gpu::solveGPU_Drifter(p.grid, p.v0, low, p.fields[0], p.fields[1], 1.0, 0.25);
        CHECK(same(a, b) && !same(a, p.solve()), "%s: solveGPU_DrifterLow with accuracy VeryHigh runs the first-order scheme",
              p.name.c_str());
    }
}

// An axis with more than 65535 blocks of 8 cells. The wind carries a wave along
// it without a change of shape: V(x, t) = V0(x + w t).
HJB_TEST(schemes_drifter_very_long_axis) {
    const int n = 540000;
    const double w = 1.0, T = 3.0;
    const Grid g = Grid::create(2, {0, 0}, {n - 1.0, 3.0}, {n, 4}, {E, E});
    const auto wave = [](double x) { return std::sin(2 * M_PI * x / 64.0); };
    ArrayND v0(g), wx(g), wy(g);
    wx.fill(w);
    for (int i = 0; i < g.total_points; ++i) v0[i] = wave(i / 4);
    SolveOptions o = options(T, AccuracyLevel::VeryHigh, Precision::FP32);
    o.restrictUpdate = false;
    o.computeTTR = false;
    const SolveResult r = hjb::gpu::solveGPU_Drifter(g, v0, o, wx, wy, 0.0, 0.0);
    double worst = 0.0;
    for (int i = 4 * 8; i < g.total_points - 4 * 9; ++i)
        worst = std::max(worst, std::fabs(r.final_data[i] - wave(i / 4 + w * T)));
    CHECK(worst < 1e-5, "%d points along x: max error in V %.1e", n, worst);
}
