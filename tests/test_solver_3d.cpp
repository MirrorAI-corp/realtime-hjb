// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Mirror AI, Corp.

// Air3D collision-avoidance game, against closed-form solutions of its parts
// and against hj_reachability 0.7.0 for the complete game.

#include "harness.hpp"

#include <algorithm>
#include <array>

using namespace test;
using hjb::ArrayND;
using hjb::Grid;
using hjb::Precision;
using hjb::SolveOptions;
using hjb::SolveResult;
using hjb::gpu::solveGPU_Air3D;

namespace {

const Precision kBoth[] = {Precision::FP64, Precision::FP32};

const char* name(Precision p) { return p == Precision::FP32 ? "FP32" : "FP64"; }

SolveOptions air3dOptions(double tMax, Precision p) { return options(tMax, hjb::AccuracyLevel::VeryHigh, p); }

/// The benchmark domain: x and y in [-20, 20], heading in [0, 2 pi).
Grid benchmarkGrid(int n) {
    return Grid::create(3, {-20, -20, 0}, {20, 20, 2 * M_PI}, {n, n, n}, {E, E, P});
}

/// Signed distance to a disc in (x, y), for every heading.
ArrayND disc(const Grid& g, double x, double y, double r) {
    return hjb::shapeCylinder(g, {false, false, true}, {x, y, 0}, r);
}


double maxDifference(const ArrayND& a, const ArrayND& b) {
    double worst = a.size() == b.size() ? 0.0 : INFINITY;
    for (int i = 0; i < a.size() && i < b.size(); ++i) worst = std::max(worst, std::fabs(a[i] - b[i]));
    return worst;
}

/// Cells where "reached by the end" according to TTR and to V disagree.
int ttrConflicts(const SolveResult& r) {
    int n = 0;
    for (int i = 0; i < r.ttr.size(); ++i) n += std::isfinite(r.ttr[i]) != (r.final_data[i] <= 0.0);
    return n;
}

} // namespace

// 11197 cells at N = 51 (hj_reachability: 11201).
HJB_TEST(air3d_tube_matches_reference) {
    Grid g = benchmarkGrid(51);
    ArrayND v0 = disc(g, 0, 0, 5.0);
    for (Precision p : kBoth) {
        SolveOptions o = air3dOptions(2.0, p);
        o.computeTTR = false;
        SolveResult r = solveGPU_Air3D(g, v0, o, 5.0, 5.0, 1.0);
        const int n = cellsInside(r.final_data);
        CHECK(std::abs(n - 11197) <= 2, "%s: %d cells (expect 11197)", name(p), n);
        CHECK(r.ttr.size() == 0, "%s: no TTR unless asked for", name(p));
        int beyond_float = 0;
        for (int i = 0; i < r.final_data.size(); ++i) beyond_float += r.final_data[i] != double(float(r.final_data[i]));
        CHECK((beyond_float > 0) == (p == Precision::FP64), "%s: %d values need double precision", name(p), beyond_float);
    }
}

// Unequal speeds, cubic grid and an off-centre grid with three different sizes.
// The expected counts are hj_reachability's with WENO5, SSP-RK3, CFL 0.75 and
// linear extrapolation in x and y; its own two Lax-Friedrichs variants and
// both of its extrapolation rules give the same numbers.
HJB_TEST(air3d_unequal_speeds_match_reference) {
    const Grid grids[] = {benchmarkGrid(31),
                          Grid::create(3, {-14, -18, -M_PI}, {22, 16, M_PI}, {37, 30, 26}, {E, E, P})};
    const struct { double v_a, v_b; int cells[2]; } cases[] = {{5, 3, {2044, 2522}}, {3, 5, {3450, 4369}}};
    for (int k = 0; k < 2; ++k) {
        ArrayND v0 = disc(grids[k], 0, 0, 5.0);
        for (const auto& c : cases) {
            for (Precision p : kBoth) {
                const int n = cellsInside(solveGPU_Air3D(grids[k], v0, air3dOptions(2.0, p), c.v_a, c.v_b, 1.0).final_data);
                CHECK(std::abs(n - c.cells[k]) <= 8, "%dx%dx%d, evader %g, pursuer %g, %s: %d cells (expect %d)",
                      grids[k].N[0], grids[k].N[1], grids[k].N[2], c.v_a, c.v_b, name(p), n, c.cells[k]);
            }
        }
    }
}

// Without turning, a state moves in a straight line at the constant velocity
// f = (-v_a + v_b cos psi, v_b sin psi), so it is reached when the ray x + f t
// enters the disc: t = (-x.f - sqrt((x.f)^2 - |f|^2 (|x|^2 - R^2))) / |f|^2.
HJB_TEST(air3d_straight_flight_ttr_matches_closed_form) {
    Grid g = Grid::create(3, {-12, -9, 0}, {14, 11, 2 * M_PI}, {79, 61, 13}, {E, E, P});
    const double R = 3.0, v_a = 4.0, v_b = 2.5, T = 2.0;
    ArrayND v0 = disc(g, 0, 0, R);
    for (Precision p : kBoth) {
        SolveResult r = solveGPU_Air3D(g, v0, air3dOptions(T, p), v_a, v_b, 0.0);
        double worst = 0.0;
        int compared = 0, false_hits = 0;
        forEachPoint(g, [&](int i, const double* x) {
            const double f0 = -v_a + v_b * std::cos(x[2]), f1 = v_b * std::sin(x[2]);
            const double ff = f0 * f0 + f1 * f1, xf = x[0] * f0 + x[1] * f1, c = x[0] * x[0] + x[1] * x[1] - R * R;
            const double miss = std::fabs(x[0] * f1 - x[1] * f0) / std::sqrt(ff);   // closest approach of the line
            if (c <= 0) return;
            // TTR has a square-root singularity where the line grazes the disc.
            if (xf < 0 && miss < 0.8 * R) {
                const double t = (-xf - std::sqrt(xf * xf - ff * c)) / ff;
                if (t < T - 0.05) { worst = std::max(worst, std::fabs(r.ttr[i] - t)); ++compared; }
            } else if (xf >= 0 || miss > 1.2 * R) {
                false_hits += r.ttr[i] <= T;
            }
        });
        CHECK(worst < 0.006, "%s: max TTR error %.5f over %d cells", name(p), worst, compared);
        CHECK(false_hits == 0, "%s: %d cells reached that never enter the disc", name(p), false_hits);
    }
}

// Without speed, only the turning terms remain. In terms of the bearing
// theta = atan2(y, x) and phi = psi - theta the dynamics separate, r' = 0,
// theta' = -omega_e, phi' = omega_p, so for V0 = r cos(theta) + r cos(phi)
// (= x + x cos psi + y sin psi) each player controls one term:
//     V(T) = r cos(max(|theta| - w T, 0)) + r cos(min(|phi| + w T, pi)).
// This is the value at exactly T, hence restrictUpdate = false.
HJB_TEST(air3d_turning_game_matches_closed_form) {
    Grid g = Grid::create(3, {-2, -2.2, -M_PI}, {2, 2.2, M_PI}, {45, 53, 60}, {E, E, P});
    const double w = 0.8, T = 0.6;
    ArrayND v0(g);
    forEachPoint(g, [&](int i, const double* x) { v0[i] = x[0] + x[0] * std::cos(x[2]) + x[1] * std::sin(x[2]); });
    for (Precision p : kBoth) {
        SolveOptions o = air3dOptions(T, p);
        o.restrictUpdate = false;
        SolveResult r = solveGPU_Air3D(g, v0, o, 0.0, 0.0, w);
        double worst = 0.0, sum = 0.0, largest_rise = 0.0;
        int compared = 0;
        forEachPoint(g, [&](int i, const double* x) {
            const double rad = std::hypot(x[0], x[1]);
            if (rad > 1.8) return;   // the domain is square, the motion circular
            const double theta = std::atan2(x[1], x[0]), phi = std::fabs(std::remainder(x[2] - theta, 2 * M_PI));
            const double exact = rad * std::cos(std::max(std::fabs(theta) - w * T, 0.0)) +
                                 rad * std::cos(std::min(phi + w * T, M_PI));
            const double error = std::fabs(r.final_data[i] - exact);
            worst = std::max(worst, error);
            sum += error;
            ++compared;
            largest_rise = std::max(largest_rise, r.final_data[i] - v0[i]);
        });
        // The largest errors sit at the kinks of the closed form.
        CHECK(worst < 0.05 && sum / compared < 0.002, "%s: error in V max %.4f, mean %.5f", name(p), worst, sum / compared);
        CHECK(largest_rise > 0.5, "%s: V may rise without restrictUpdate, by up to %.3f", name(p), largest_rise);
    }
}

// Straight flight with one periodic position axis: V(x, T) = V0(x + f T) for
// V0 periodic along that axis and linear, which Extrapolate continues exactly,
// along the other.
HJB_TEST(air3d_periodic_position_axis) {
    const double v_a = 1.0, v_b = 0.7, T = 0.8;
    for (int axis : {0, 1}) {
        Grid g = Grid::create(3, {-2, -2, 0}, {2, 2, 2 * M_PI}, {48, 40, 9}, {axis == 0 ? P : E, axis == 1 ? P : E, P});
        auto v0 = [&](double x, double y) { return std::sin(0.5 * M_PI * (axis == 0 ? x : y)) + (axis == 0 ? y : x); };
        ArrayND init(g);
        forEachPoint(g, [&](int i, const double* x) { init[i] = v0(x[0], x[1]); });
        SolveOptions o = air3dOptions(T, Precision::FP64);
        o.restrictUpdate = false;
        SolveResult r = solveGPU_Air3D(g, init, o, v_a, v_b, 0.0);
        double worst = 0.0;
        forEachPoint(g, [&](int i, const double* x) {
            const double f0 = -v_a + v_b * std::cos(x[2]), f1 = v_b * std::sin(x[2]);
            worst = std::max(worst, std::fabs(r.final_data[i] - v0(x[0] + f0 * T, x[1] + f1 * T)));
        });
        CHECK(worst < 1e-4, "axis %d periodic: max error in V %.1e", axis, worst);
    }
}

// {ttr <= t} must be the tube of a solve that stops at t.
HJB_TEST(air3d_ttr_agrees_with_tubes_at_earlier_horizons) {
    Grid g = benchmarkGrid(41);
    ArrayND v0 = disc(g, 0, 0, 5.0);
    for (Precision p : kBoth) {
        SolveResult full = solveGPU_Air3D(g, v0, air3dOptions(2.0, p), 5.0, 5.0, 1.0);
        CHECK(ttrConflicts(full) == 0, "%s: TTR is finite exactly inside the tube", name(p));
        for (double t : {0.25, 0.7, 1.3}) {
            SolveResult part = solveGPU_Air3D(g, v0, air3dOptions(t, p), 5.0, 5.0, 1.0);
            int differ = 0;
            for (int i = 0; i < g.total_points; ++i) differ += (full.ttr[i] <= t) != (part.final_data[i] <= 0.0);
            CHECK(differ <= 4, "%s: t = %g: %d of %d tube cells differ", name(p), t, differ, cellsInside(part.final_data));
        }
    }
}

// An obstacle that covers part of the collision set: its states are outside
// the tube from the start, so they have no time-to-reach.
HJB_TEST(air3d_obstacle_overlapping_the_target) {
    Grid g = benchmarkGrid(41);
    ArrayND v0 = disc(g, 0, 0, 5.0), wall = disc(g, 5, 0, 3.0);
    const int free_tube = cellsInside(solveGPU_Air3D(g, v0, air3dOptions(1.0, Precision::FP32), 5, 5, 1).final_data);
    for (Precision p : kBoth) {
        SolveOptions o = air3dOptions(1.0, p);
        o.obstacles = hjb::ObstacleDistance(negated(wall.hostVec()));
        SolveResult r = solveGPU_Air3D(g, v0, o, 5.0, 5.0, 1.0);
        int overlap = 0, reached_inside = 0;
        for (int i = 0; i < g.total_points; ++i) {
            if (wall[i] >= 0) continue;
            overlap += v0[i] <= 0;
            reached_inside += r.final_data[i] <= 0 || std::isfinite(r.ttr[i]);
        }
        CHECK(reached_inside == 0, "%s: %d obstacle cells reached (%d overlap the target)", name(p), reached_inside, overlap);
        CHECK(ttrConflicts(r) == 0, "%s: %d cells where TTR and V disagree", name(p), ttrConflicts(r));
        const int n = cellsInside(r.final_data);
        CHECK(n > 0 && n < free_tube, "%s: %d cells, %d without the obstacle", name(p), n, free_tube);
    }
}

// A second unsafe region (a no-go zone) belongs in V0. target_sdf does the
// same, because the tube never shrinks.
HJB_TEST(air3d_no_go_region_in_initial_data) {
    Grid g = benchmarkGrid(41);
    ArrayND v0 = disc(g, 0, 0, 5.0), zone = disc(g, 9, 6, 3.0), both = v0;
    for (int i = 0; i < g.total_points; ++i) both[i] = std::min(v0[i], zone[i]);
    for (Precision p : kBoth) {
        SolveOptions o = air3dOptions(1.0, p);
        SolveResult plain = solveGPU_Air3D(g, v0, o, 5.0, 5.0, 1.0);
        SolveResult with_zone = solveGPU_Air3D(g, both, o, 5.0, 5.0, 1.0);
        o.target_sdf = zone.hostVec();
        SolveResult as_target = solveGPU_Air3D(g, v0, o, 5.0, 5.0, 1.0);
        int lost = 0;
        for (int i = 0; i < g.total_points; ++i)
            lost += (plain.final_data[i] <= 0 || zone[i] <= 0) && with_zone.final_data[i] > 0;
        CHECK(lost == 0, "%s: %d unsafe states lost by adding a no-go region", name(p), lost);
        CHECK(cellsInside(with_zone.final_data) > cellsInside(plain.final_data), "%s: tube %d cells, %d without the region",
              name(p), cellsInside(with_zone.final_data), cellsInside(plain.final_data));
        CHECK(maxDifference(with_zone.final_data, as_target.final_data) == 0.0, "%s: target_sdf gives the same V", name(p));

        // Without restrictUpdate the target still bounds V after every step.
        o.restrictUpdate = false;
        SolveResult at_T = solveGPU_Air3D(g, v0, o, 5.0, 5.0, 1.0);
        double above = 0.0;
        for (int i = 0; i < g.total_points; ++i) above = std::max(above, at_T.final_data[i] - zone[i]);
        CHECK(above < 1e-5, "%s: V exceeds target_sdf by at most %.1e", name(p), above);
    }
}

// The equation is homogeneous in V, so a steep V0 has the same tube. Its WENO5
// weights must not overflow in single precision.
HJB_TEST(air3d_steep_initial_data_in_fp32) {
    Grid g = benchmarkGrid(51);
    ArrayND v0 = disc(g, 0, 0, 5.0);
    for (double scale : {1e5, 1e10}) {
        ArrayND scaled = v0;
        for (int i = 0; i < g.total_points; ++i) scaled[i] *= scale;
        SolveResult r = solveGPU_Air3D(g, scaled, air3dOptions(2.0, Precision::FP32), 5.0, 5.0, 1.0);
        const int n = cellsInside(r.final_data);
        CHECK(std::abs(n - 11197) <= 4, "FP32, V0 times %g: %d cells (expect 11197)", scale, n);
    }
}

// Walls five cells thick with doorways two cells wide, as a distance, as a mask and
// as a mask passed off as a distance. In relative coordinates and without turning, positions change at up to v_a + v_b = 10.
HJB_TEST(air3d_narrow_doorways_are_no_targets) {
    const Grid g = Grid::create(3, {-12, -12, 0}, {12, 12, 2 * M_PI}, {121, 121, 8}, {C, C, P});
    const double h = g.dx[0], w = 2.5 * h, all = hjb::kInfinity;
    const ArrayND v0 = disc(g, -7, -7, 1.2);
    std::vector<double> wall(g.total_points, -hjb::kInfinity);
    const double ends[] = {-20, -6 - h / 2, -6 + 1.5 * h, 6 - h / 2, 6 + 1.5 * h, 20};
    for (int k = 0; k < 6; k += 2) {
        const ArrayND upright = hjb::shapeRectangle(g, {-w, ends[k], -all}, {w, ends[k + 1], all});
        const ArrayND level = hjb::shapeRectangle(g, {ends[k], -w, -all}, {ends[k + 1], w, all});
        for (int i = 0; i < g.total_points; ++i) wall[i] = std::max({wall[i], -upright[i], -level[i]});
    }
    std::vector<double> high = wall;
    for (double& x : high) x = x > 0 ? 1e6 : -1e6;
    const char* const forms[] = {"distance", "mask", "mask as a distance"};
    for (Precision p : kBoth) for (int form = 0; form < 3; ++form) {
        SolveOptions o = air3dOptions(0.3, p);
        if (form == 1) o.obstacles = maskOf(wall);
        else o.obstacles = hjb::ObstacleDistance(form == 0 ? wall : high);
        const SolveResult r = solveGPU_Air3D(g, v0, o, 5.0, 5.0, 0.0);
        int wrong = 0;
        for (int i = 0; i < g.total_points; ++i) wrong += r.final_data[i] <= 0 && v0[i] > 10 * 0.3 + 2 * h;
        CHECK(wrong == 0 && cellsInside(r.final_data) > cellsInside(v0), "%s, %s: %d cells reached, %d of them out of reach",
              name(p), forms[form], cellsInside(r.final_data), wrong);
    }
}

// V0 may be cut off at any positive value.
HJB_TEST(air3d_v0_with_a_ceiling) {
    const Grid g = benchmarkGrid(51);
    ArrayND v0 = disc(g, 0, 0, 5.0);
    for (int i = 0; i < v0.size(); ++i) v0[i] = std::min(v0[i], 5.0);
    for (Precision p : kBoth) {
        const int n = cellsInside(solveGPU_Air3D(g, v0, air3dOptions(2.0, p), 5.0, 5.0, 1.0).final_data);
        CHECK(std::abs(n - 11197) <= 4, "%s: %d cells (11197 without the ceiling)", name(p), n);
    }
}

HJB_TEST(air3d_final_time_is_the_horizon) {
    Grid g = benchmarkGrid(11);
    ArrayND v0 = disc(g, 0, 0, 5.0);
    for (Precision p : kBoth) {
        // 0.7, 1.9 and 2.3 round down in single precision.
        for (double T : {0.0, 1e-9, 0.7, 1.9, 2.3}) {
            const double t = solveGPU_Air3D(g, v0, air3dOptions(T, p), 5.0, 5.0, 1.0).final_time;
            CHECK(t == T, "%s: final time %.17g for tMax %.17g", name(p), t, T);
        }
        // Ten steps of 0.1 add up to 0.99999999999999989.
        Grid h = Grid::create(3, {-1, -1, 0}, {1, 1, 2 * M_PI}, {11, 11, 8}, {E, E, P});
        SolveOptions o = air3dOptions(1.0, p);
        o.factorCFL = 0.5;
        const double t = solveGPU_Air3D(h, disc(h, 0, 0, 0.3), o, 1.0, 0.0, 0.0).final_time;
        CHECK(t == 1.0, "%s: final time %.17g after ten steps of 0.1", name(p), t);
    }
}

// Time must not drift over many steps, in single precision either. A front at
// x = -0.98 moves at v_a = 0.0196 and reaches x after (x + 0.98) / v_a.
HJB_TEST(air3d_long_horizon_keeps_time) {
    Grid g = Grid::create(3, {-1, -1, 0}, {1, 1, 2 * M_PI}, {101, 4, 4}, {E, E, P});
    ArrayND v0(g);
    for (int i = 0; i < g.total_points; ++i) v0[i] = g.xs[0][i] + 0.98;
    const double v_a = 0.0196;
    SolveOptions o = air3dOptions(100.0, Precision::FP32);
    o.factorCFL = 0.01;   // 9800 steps
    SolveResult r = solveGPU_Air3D(g, v0, o, v_a, 0.0, 0.0);
    double worst = 0.0;
    for (int i = 0; i < g.total_points; ++i) {
        const double t = v0[i] / v_a;
        if (t > 0 && t < 99) worst = std::max(worst, std::fabs(r.ttr[i] - t));
    }
    CHECK(worst < 3e-4, "FP32, T = 100, 9800 steps: max TTR error %.1e", worst);
}

// The heading may start anywhere, but must cover exactly one turn.
HJB_TEST(air3d_heading_axis) {
    auto solve = [](double lo, double hi, hjb::BoundaryType b, Precision p = Precision::FP32) {
        Grid g = Grid::create(3, {-20, -20, lo}, {20, 20, hi}, {31, 31, 32}, {E, E, b});
        return solveGPU_Air3D(g, disc(g, 0, 0, 5.0), air3dOptions(1.0, p), 5.0, 5.0, 1.0);
    };
    CHECK(rejects([&] { solve(0, 2 * M_PI, E); }, "Periodic"), "Extrapolate heading rejected");
    CHECK(rejects([&] { solve(0, 2 * M_PI, C); }, "Periodic"), "ExtrapolateClamped heading rejected");
    CHECK(rejects([&] { solve(0, 360, P); }, "2 pi"), "heading in degrees rejected");
    CHECK(rejects([&] { solve(0, M_PI, P); }, "2 pi"), "half a turn rejected");
    CHECK(rejects([&] { solve(0, 2 * M_PI * 1.01, P); }, "2 pi"), "span 1 %% too long rejected");

    const SolveResult full = solve(0, 2 * M_PI, P, Precision::FP64);
    const int n = cellsInside(full.final_data), rounded = cellsInside(solve(0, 6.2832, P, Precision::FP64).final_data);
    CHECK(rounded == n, "span typed as 6.2832: %d cells, %d with 2 pi", rounded, n);
    const SolveResult shifted = solve(-M_PI, M_PI, P, Precision::FP64);
    double worst = 0.0;
    for (int i = 0; i < full.final_data.size(); ++i) {
        const int k = i % 32, j = i - k + (k + 16) % 32;   // the same heading, half a turn further
        worst = std::max(worst, std::fabs(full.final_data[i] - shifted.final_data[j]));
    }
    CHECK(worst < 1e-10, "[-pi, pi) gives the same V as [0, 2 pi): max difference %.1e", worst);
}

HJB_TEST(air3d_rejects_unusable_arguments) {
    Grid g = benchmarkGrid(11);
    ArrayND v0 = disc(g, 0, 0, 5.0);
    const SolveOptions o = air3dOptions(1.0, Precision::FP32);
    CHECK(rejects([&] { Grid h = square(11); solveGPU_Air3D(h, ArrayND(h), o, 5, 5, 1); }, "3D grid"), "2D grid");
    CHECK(rejects([&] { solveGPU_Air3D(g, v0, o, NAN, 5, 1); }, "v_a"), "v_a = NaN");
    CHECK(rejects([&] { solveGPU_Air3D(g, v0, o, 5, -5, 1); }, "v_b"), "v_b < 0");
    CHECK(rejects([&] { solveGPU_Air3D(g, v0, o, 5, 5, INFINITY); }, "omega_max"), "omega_max infinite");
    CHECK(rejects([&] { solveGPU_Air3D(g, v0, o, 5, 5, -1); }, "omega_max"), "omega_max < 0");
    CHECK(rejects([&] { solveGPU_Air3D(g, v0, o, 5, 1e39, 1); }, "v_b"), "v_b too large for FP32");
    CHECK(rejects([&] { SolveOptions q = o; q.obstacles = hjb::ObstacleMask(std::vector<bool>(7)); solveGPU_Air3D(g, v0, q, 5, 5, 1); },
                  "obstacles has 7 entries"), "obstacles of the wrong length");
}

// Axes that need more than 65535 blocks of 4 cells, which a launch in compact
// blocks cannot cover. Straight flight moves a wave along the long axis:
// V(x, T) = V0(x + f T), with f = (cos psi, sin psi).
HJB_TEST(air3d_very_long_axes) {
    const int n = 262144;
    const double T = 3.0;
    for (int axis : {0, 1}) {
        Grid g = Grid::create(3, {0, 0, 0}, {axis == 0 ? n - 1.0 : 1.0, axis == 1 ? n - 1.0 : 1.0, 2 * M_PI},
                              {axis == 0 ? n : 4, axis == 1 ? n : 4, 8}, {E, E, P});
        auto wave = [](double s) { return std::sin(2 * M_PI * s / 64.0); };
        ArrayND v0(g);
        for (int i = 0; i < g.total_points; ++i) v0[i] = wave(g.xs[axis][i]);
        SolveOptions o = air3dOptions(T, Precision::FP32);
        o.restrictUpdate = false;
        o.computeTTR = false;
        SolveResult r = solveGPU_Air3D(g, v0, o, 0.0, 1.0, 0.0);
        double worst = 0.0;
        for (int i = 0; i < g.total_points; ++i) {
            const double x = g.xs[axis][i], psi = g.xs[2][i];
            const double exact = wave(x + T * (axis == 0 ? std::cos(psi) : std::sin(psi)));
            if (x > 8 && x < n - 9) worst = std::max(worst, std::fabs(r.final_data[i] - exact));
        }
        CHECK(worst < 5e-6, "%d points along axis %d: max error in V %.1e", n, axis, worst);
    }
}
