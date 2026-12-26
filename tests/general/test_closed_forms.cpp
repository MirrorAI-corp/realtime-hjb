// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Mirror AI, Corp.

// Systems written as formulas, against solutions that are known without a grid.
// Tolerances are two to three times the error of an independent solver with the same scheme,
// but not less than the 1e-3 or so that FP32 may need.

#include "systems.hpp"

#include <chrono>
#include <future>

using namespace test;

namespace {

constexpr double kInf = std::numeric_limits<double>::infinity();
const auto everywhere = [](const double*) { return true; };

} // namespace

// The tube of the collision game at 51^3 and a horizon of 2 s. solveGPU_Air3D gives
// 11197 cells and hj_reachability 11201. This solver keeps V below V0 rather than below
// its last value, and an independent program with that rule gives 11175 (and 11197 with
// the old one). Wrong signs of a player, a wrong dissipation or time step change it.
HJB_TEST(general_air3d_has_the_known_tube) {
    const Air3D s(5, 5, 1);
    const hjb::Grid g = hjb::Grid::create(3, {-20, -20, 0}, {20, 20, 2 * M_PI}, {51, 51, 51}, {E, E, P});
    const auto r = hjb::Solver(avoid(s.m, hypot(s.x, s.y) - 5), g, solverOptions()).solve(2.0);
    const int n = cellsInside(r->values());
    CHECK(std::abs(n - 11175) <= 4, "%d cells (expect 11175)", n);
    CHECK(std::abs(n - 11197) <= 30, "%d cells (solveGPU_Air3D: 11197)", n);
}

// Three different sizes and an origin that is not in the middle, so that no two axes can
// be exchanged. hj_reachability, which keeps V below its last value, gives 2522 and 4369
// cells; two programs with the rule of this solver give 2510 and 4363. The limit at ridges of V, see
// stage.hpp, makes the second one 26 cells more careful, less than a fifth of a grid step everywhere. A quarter more
// dissipation than needed takes 9 cells away from it.
HJB_TEST(general_air3d_on_a_grid_with_unequal_axes) {
    const hjb::Grid g = hjb::Grid::create(3, {-14, -18, -M_PI}, {22, 16, M_PI}, {37, 30, 26}, {E, E, P});
    const struct { double v_a, v_b; int cells, reference; } cases[] = {{5, 3, 2510, 2522}, {3, 5, 4389, 4369}};
    for (const auto& c : cases) {
        const Air3D s(c.v_a, c.v_b, 1);
        const int n = cellsInside(hjb::Solver(avoid(s.m, hypot(s.x, s.y) - 5), g, solverOptions()).solve(2.0)->values());
        CHECK(std::abs(n - c.cells) <= 4, "evader %g, pursuer %g: %d cells (expect %d; hj_reachability: %d)", c.v_a, c.v_b, n, c.cells, c.reference);
    }
}

// Braking before a wall: x' = v, v' = u + d, |u| <= 1.5, |d| <= 0.5, unsafe x <= 0. The
// disturbance acts like a weaker brake, a = 1.5 - 0.5, so with m = min(v, 0) and
// s = min(T, -m / a): V = x + m s + a s^2 / 2. A sign error of a player moves the front.
HJB_TEST(braking_against_a_matched_disturbance) {
    Model m;
    const Expr x = m.state("x"), v = m.state("v");
    const Expr u = m.control("brake", Interval{-1.5, 1.5}), d = m.disturbance("push", Interval{-0.5, 0.5});
    m.rate(x, v);
    m.rate(v, u + d);
    hjb::SolverOptions o = solverOptions();
    o.keep = {0.0, 0.5, 1.0};
    const auto r = solve(avoid(m, x), {{-1, 2, 101}, {-2, 1, 101}}, 1.0, o);
    const auto exact = [](const double* z) {
        const double w = std::fmin(z[1], 0.0), s = std::fmin(1.0, -w);
        return z[0] + w * s + s * s / 2;
    };
    const Errors e = errors(*r, exact, [](const double* z) { return z[0] > -0.6 && z[0] < 1.6 && z[1] > -1.6 && z[1] < 0.6; });
    CHECK(e.mean < 2e-4 && e.max < 1.5e-3, "error of V: mean %.1e, largest %.1e", e.mean, e.max);
    CHECK(e.wrong_side <= 2, "%d of %d points on the wrong side", e.wrong_side, e.points);

    // At v = -0.8: dV/dv = s = 0.8 > 0, so brake fully; the disturbance pushes on.
    const Vector state = {0.5, -0.8}, p = r->gradient(state);
    const hjb::BestInputs best = r->inputs(state, 1.0);
    CHECK(std::fabs(p[0] - 1) < 0.02 && std::fabs(p[1] - 0.8) < 0.03, "gradient (%.3f, %.3f), exact (1, 0.8)", p[0], p[1]);
    CHECK(std::fabs(best.control.at("brake")[0] - 1.5) < 1e-6 && std::fabs(best.disturbance.at("push")[0] + 0.5) < 1e-6,
          "brake %+.2f, push %+.2f", best.control.at("brake")[0], best.disturbance.at("push")[0]);
    CHECK(controlClear(best) && disturbanceClear(best), "both players have a preference");

    // Moving away from the wall V = x: no input matters, and round-off must not choose one.
    const hjb::BestInputs any = r->inputs({1.0, 0.5}, 1.0);
    CHECK(!controlClear(any) && !disturbanceClear(any) && any.control.at("brake")[0] == 0 && any.disturbance.at("push")[0] == 0,
          "no preference where V does not depend on the speed (brake %+.2f)", any.control.at("brake")[0]);
}

// States from which a double integrator can stay in |x| <= 1, |v| <= 1 for ever:
// |x + v |v| / 2| <= 1. The largest value over time is asked for, not the smallest.
HJB_TEST(stay_kernel_of_the_double_integrator) {
    const DoubleIntegrator s(1);
    const auto r = solveUntilSettled(stay(s.m, max(abs(s.x), abs(s.v)) - 1), {{-1.5, 1.5, 81}, {-1.5, 1.5, 81}}, 30.0);
    CHECK(r->settled() && std::isinf(r->horizon()), "settled, so the answer holds for ever");
    const double h = 3.0 / 80;
    int wrong = 0, inside = 0;
    forEachPoint(r->grid(), [&](int, const double* z) {
        const double edge = std::fmax(std::fmax(std::fabs(z[0]), std::fabs(z[1])) - 1, std::fabs(z[0] + z[1] * std::fabs(z[1]) / 2) - 1);
        const Verdict v = r->verdict({z[0], z[1]}, 0.0);
        inside += v == Verdict::Guaranteed;
        wrong += (v == Verdict::Guaranteed && edge > h) || (v != Verdict::Guaranteed && edge < -h);
    });
    CHECK(wrong == 0, "%d points more than one cell on the wrong side of the kernel (%d inside)", wrong, inside);
}

// A vehicle that brakes with 6 m/s^2 behind one that brakes with 8 m/s^2 needs the gap
// v^2 / 12 - w^2 / 16 = 18.75, 33.94 and 36.75 m, because both stop at speed 0. Without
// the limit the leader "brakes" into reverse and the gaps come out as 24 to 86 m.
//
// The states count the speeds downwards from 35.9, so that standing still is the LAST point
// of the axis. On this axis min + 23 * dx is below 35.9 in FP64 (by 7e-15) and in FP32 (by
// 2e-6), with and without a fused multiply-add, so a limit that is found by comparing
// coordinates never switches on. It has to go by the index.
HJB_TEST(following_distance_needs_the_speed_limits) {
    const double stop = 35.9, top = 4.1;
    Model m;
    const Expr gap = m.state("gap"), a = m.state("a"), b = m.state("b");   // a = stop - own speed, b = stop - leader's speed
    const Expr u = m.control("own", Interval{-2, 6}), d = m.disturbance("leader", Interval{-2, 8});
    m.rate(gap, a - b);
    m.rate(a, u);
    m.rate(b, d);
    m.saturate(a, top, stop);
    m.saturate(b, top, stop);
    const hjb::Problem problem = avoid(m, gap);
    const hjb::Grid g = hjb::gridFor(m, {{-6, 90, 61}, {top, stop, 24}, {top, stop, 24}});
    CHECK(float(g.min[1]) + 23.0f * float(g.dx[1]) < float(stop) && g.coord(1, 23) < stop, "the last point is below the limit (%.1e)",
          g.coord(1, 23) - stop);
    const auto r = hjb::Solver(problem, g, solverOptions()).solve(8.0);
    const struct { double own, leader, exact; } cases[] = {{30, 30, 18.75}, {24, 15, 33.9375}, {21, 0, 36.75}};
    for (const auto& c : cases) {
        double lo = 0, hi = 89;   // V grows with the gap
        for (int k = 0; k < 40; ++k) {
            const double mid = (lo + hi) / 2;
            (r->value({mid, stop - c.own, stop - c.leader}).lower > 0 ? hi : lo) = mid;
        }
        CHECK(std::fabs(lo - c.exact) < 0.3, "%g m/s behind %g m/s: gap %.2f m, exact %.2f m", c.own, c.leader, lo, c.exact);
    }
}

// Brakes that take hold with a delay, a' = (u - a) / 0.3 with u >= -6, in front of a wall that comes closer by 1 m/s for 8 s.
// From a = 0 the vehicle stops after v^2 / 12 + 0.3 v - 0.27, and then the wall comes nearer. If the vehicle could go on into
// reverse, it would need less. Another state drives the speed, so saturate() refuses it and names the select() that is used
// here. As above, b = 35.9 - v.
HJB_TEST(a_state_that_another_one_drives_stops_at_its_limit) {
    const double stop = 35.9;
    Model m;
    const Expr gap = m.state("gap"), b = m.state("b"), a = m.state("a"), rate = -a;
    m.rate(gap, b - stop - 1);
    m.rate(b, select(b <= 0.0036, max(rate, 0), select(b >= stop - 0.0036, min(rate, 0), rate)));
    m.rate(a, (m.control("u", Interval{-6, 2}) - a) / 0.3);
    m.saturate(a, -6, 2);
    const auto r = solve(avoid(m, gap), {{-10, 130, 71}, {0, stop, 35}, {-6, 2, 17}}, 8.0);
    for (const double v : {8.0, 21.0, 30.0}) {
        double lo = 0, hi = 129;   // V grows with the gap
        for (int k = 0; k < 40; ++k) {
            const double mid = (lo + hi) / 2;
            (r->value({mid, stop - v, 0.0}).lower > 0 ? hi : lo) = mid;
        }
        const double exact = v * v / 12 + 0.3 * v - 0.27 + 8;
        CHECK(std::fabs(lo - exact) < 0.2, "%g m/s: %.2f m, exact %.2f m", v, lo, exact);
    }
}

// x' = b + u, |u| <= 1, in one to six dimensions with another b on every axis. The state
// must be in the ball exactly at the end: V = max(|x + b T| - T, 0) - r. Exchanged axes,
// strides or coefficients put the set in another place.
HJB_TEST(ball_in_a_drift_in_one_to_six_dimensions) {
    const double b[6] = {0.5, -0.4, 0.3, -0.2, 0.1, -0.05}, T = 0.4, r0 = 0.45;
    const int points[6] = {101, 61, 31, 17, 11, 9};
    const double mean[6] = {0.005, 0.005, 0.01, 0.04, 0.1, 0.12}, largest[6] = {0.01, 0.05, 0.2, 0.4, 0.5, 0.5};   // in cells
    for (int n = 1; n <= 6; ++n) {
        Model m;
        std::vector<Expr> x, u;
        for (int i = 0; i < n; ++i) x.push_back(m.state("x" + std::to_string(i)));
        if (n == 1) u = {m.control("u", Interval{-1, 1})};
        else u = m.control("u", Ball{n, 1.0});
        Expr square = 0.0;
        for (int i = 0; i < n; ++i) {
            m.rate(x[i], b[i] + u[i]);
            square += x[i] * x[i];
        }
        const auto distance = [&](const double* z) {
            double s = 0;
            for (int i = 0; i < n; ++i) s += (z[i] + b[i] * T) * (z[i] + b[i] * T);
            return std::sqrt(s);
        };
        hjb::Problem p = reach(m, sqrt(square) - r0);
        const auto s = solve(p.atTheEndOnly(), std::vector<hjb::GridAxis>(n, {-1.5, 1.5, points[n - 1]}), T);
        // Away from the ball that has just been reached, where V has a kink.
        const Errors e = errors(*s, [&](const double* z) { return std::fmax(distance(z) - T, 0.0) - r0; },
                                [&](const double* z) { return std::fabs(distance(z) - T - r0) < 0.3; });
        const double cell = 3.0 / (points[n - 1] - 1);
        CHECK(e.points > 0 && e.mean < mean[n - 1] * cell && e.max < largest[n - 1] * cell, "%dD, %d cells: error of V mean %.3f, largest %.3f cells",
              n, s->values().size(), e.mean / cell, e.max / cell);
        CHECK(s->arrivalKind() == hjb::ArrivalKind::None, "%dD: no arrival time for a set at the end", n);
    }
}

// x' = u + d e1 with |u|_2 <= 1 and |d| <= 1. The disturbance cancels the control on the
// first axis only, H = -|p| + |p1|, and V = hypot(|x| + T, y) - r - T (insert it; at x = 0
// it has a convex kink, where H is largest at the ends). Taking the two as "cancelled"
// makes the dissipation of that axis 0, which moves V by 16 cells without blowing up.
HJB_TEST(a_disturbance_on_one_axis_of_a_round_control) {
    Model m;
    const Expr x = m.state("x"), y = m.state("y");
    const auto u = m.control("u", Ball{2, 1.0});
    const Expr d = m.disturbance("d", Interval{-1, 1});
    m.rate(x, u[0] + d);
    m.rate(y, u[1]);
    const double T = 0.8, r0 = 0.5;
    const auto s = solve(reach(m, hypot(x, y) - r0), {{-2, 2, 101}, {-2, 2, 101}}, T);
    const Errors e = errors(*s, [&](const double* z) { return std::hypot(std::fabs(z[0]) + T, z[1]) - r0 - T; }, everywhere);
    CHECK(e.mean < 1e-3 && e.max < 0.06 && e.wrong_side <= 3, "error of V: mean %.4f, largest %.4f, %d cells on the wrong side",
          e.mean, e.max, e.wrong_side);
}

// Uniform wind w and a gust: x' = w + 1 u + 0.4 d. The gust cancels part of the control, so
// the net speed is c = 0.6 and the target |x| <= r is reached at the smallest t with
// |x + w t| = r + c t.
HJB_TEST(arrival_time_in_wind_with_a_gust) {
    Model m;
    const Expr x = m.state("x"), y = m.state("y");
    const auto u = m.control("u", Ball{2, 1.0});
    const auto d = m.disturbance("gust", Ball{2, 0.4});
    const double wx = 0.8, wy = -0.3, c = 0.6, r0 = 0.2, T = 0.8;
    m.rate(x, wx + u[0] + d[0]);
    m.rate(y, wy + u[1] + d[1]);
    const auto s = solve(reach(m, hypot(x, y) - r0), {{-1.5, 1, 101}, {-1, 1, 81}}, T);
    CHECK(s->arrivalKind() == hjb::ArrivalKind::TravelTime, "the data do not change, so the arrival is a travel time");
    double worst = 0;
    int compared = 0, missed = 0, early = 0;
    forEachPoint(s->grid(), [&](int i, const double* z) {
        // (w^2 - c^2) t^2 + 2 (x.w - r c) t + x^2 - r^2 = a2 t^2 + 2 a1 t + a0 = 0
        const double a2 = wx * wx + wy * wy - c * c, a1 = z[0] * wx + z[1] * wy - r0 * c, a0 = z[0] * z[0] + z[1] * z[1] - r0 * r0;
        if (a0 <= 0 || std::fabs(z[1]) > 0.8 || z[0] < -1.3) return;
        const double D = a1 * a1 - a2 * a0;
        const double t = D < 0 || a1 > 0 ? kInf : (-a1 - std::sqrt(D)) / a2;
        early += t > T + 0.05 && std::isfinite(s->arrivals()[i]);
        if (t > T - 0.05 || D < 0.05) return;   // the time has a square-root edge at D = 0
        ++compared;
        if (!std::isfinite(s->arrivals()[i])) ++missed;
        else keepLargest(worst, std::fabs(s->arrivals()[i] - t));
    });
    CHECK(compared > 500 && missed == 0 && early == 0, "%d states compared, %d missed, %d too early", compared, missed, early);
    CHECK(worst < 1e-3, "largest error of the arrival time %.4f", worst);
}

// Two equal opponents with inputs of one shape cancel: nothing moves, and V keeps even its
// kinks. Counted one by one they would add dissipation that rounds them off.
HJB_TEST(equal_opponents_cancel) {
    Model m;
    const Expr x = m.state("x"), y = m.state("y");
    const auto u = m.control("u", Ball{2, 1.0}), d = m.disturbance("d", Ball{2, 0.5});
    m.rate(x, u[0] + 2 * d[1]);   // twice as strong for its size, and turned by a right angle
    m.rate(y, u[1] - 2 * d[0]);
    const auto s = solve(reach(m, max(abs(x), abs(y)) - 0.5), {{-1, 1, 41}, {-1, 1, 41}}, 1.0);
    const Errors e = errors(*s, [](const double* z) { return std::fmax(std::fabs(z[0]), std::fabs(z[1])) - 0.5; }, everywhere);
    CHECK(e.max < 1e-6, "V moves by at most %.1e", e.max);
}

// The worst error over time is a number, not a set. x' = u + d, |u| <= 1 and |d| <= b: for
// b = 1.5 the error |x| grows at the rate 0.5 whatever the control does; for b = 0.5 it never
// exceeds its start. The clamp that keeps long solves from eroding must not cut it.
HJB_TEST(the_worst_error_is_a_number) {
    for (const double b : {1.5, 0.5}) {
        Model m;
        const Expr x = m.state("x");
        m.rate(x, m.control("u", Interval{-1, 1}) + m.disturbance("d", Interval{-b, b}));
        const hjb::Problem p = worst(m, abs(x));
        const std::vector<hjb::GridAxis> axes = {{-4, 4, 161}};
        const auto s = b > 1 ? solve(p, axes, 2.0) : solveUntilSettled(p, axes, 20.0);
        const double growth = b > 1 ? 1.0 : 0.0;
        double worst = 0;
        for (const double start : {0.3, 1.0, -2.0, 2.9}) keepLargest(worst, std::fabs(s->value({start}).upper - std::fabs(start) - growth));
        CHECK(worst < 1e-3, "disturbance %.1f: largest error of the bound %.4f", b, worst);
        CHECK(s->settled() == (b < 1), "disturbance %.1f: %s", b, s->settled() ? "settled" : "not settled");
    }
}

// The time to a target without a time limit, over the whole grid: (|x| - r) / speed. The
// clamp of V must not reach the arrival time.
HJB_TEST(arrival_without_a_time_limit) {
    const Holonomic s(0.5);
    const auto r = solveUntilSettled(reach(s.m, hypot(s.x, s.y) - 0.3), {{-2, 2, 81}, {-2, 2, 81}}, 40.0);
    CHECK(r->settled() && r->arrivalKind() == hjb::ArrivalKind::TravelTime, "settled");
    double worst = 0;
    forEachPoint(r->grid(), [&](int i, const double* z) {
        keepLargest(worst, std::fabs(r->arrivals()[i] - std::fmax(std::hypot(z[0], z[1]) - 0.3, 0.0) / 0.5));
    });
    CHECK(worst < 4e-3, "largest error of the arrival time %.4f (a cell takes 0.1)", worst);
}

// The first-order scheme can be asked for, and its error halves with the cell size.
HJB_TEST(first_order_is_first_order) {
    const Holonomic s(1);
    double mean[2][2];
    for (int k = 0; k < 2; ++k)
        for (int fine = 0; fine < 2; ++fine) {
            hjb::SolverOptions o = solverOptions();
            o.accuracy = k ? hjb::AccuracyLevel::VeryHigh : hjb::AccuracyLevel::Low;
            const int n = fine ? 81 : 41;
            const auto r = solve(reach(s.m, hypot(s.x, s.y) - 0.4), {{-1.5, 1.5, n}, {-1.5, 1.5, n}}, 0.5, o);
            mean[k][fine] = errors(*r, [](const double* z) { return std::hypot(z[0], z[1]) - 0.9; },
                                   [](const double* z) { return std::hypot(z[0], z[1]) > 0.7; }).mean;
        }
    CHECK(mean[0][0] / mean[0][1] > 1.6 && mean[0][0] / mean[0][1] < 2.6, "first order: %.4f, %.4f", mean[0][0], mean[0][1]);
    CHECK(mean[1][1] < 0.05 * mean[0][1], "WENO5: %.6f, %.6f", mean[1][0], mean[1][1]);
}

// A disc of 0.71 cells centred on a grid point, in a wind of 1 with an own speed of 0.2.
// It sweeps over 292 cells in 0.6 s. WENO5 loses the ends of so thin a trail: an independent
// program finds 183 cells (252 where V may never rise again, as in solveGPU_Drifter). A
// limiter that keeps a positive V above its neighbours lets the disc vanish (1 cell).
HJB_TEST(a_disc_smaller_than_a_cell_survives_in_wind) {
    Model m;
    const Expr x = m.state("x"), y = m.state("y");
    const auto u = m.control("u", Ball{2, 0.2});
    const double w = std::sqrt(0.5), r0 = 0.71 * 0.02, T = 0.6;
    m.rate(x, w + u[0]);
    m.rate(y, w + u[1]);
    const auto s = solve(reach(m, hypot(x - 0.4, y - 0.4) - r0), {{-1, 1, 101}, {-1, 1, 101}}, T);
    int exact = 0, found = 0, far = 0;
    forEachPoint(s->grid(), [&](int i, const double* z) {
        double nearest = kInf;
        for (int k = 0; k <= 600; ++k) {
            const double t = T * k / 600;
            nearest = std::fmin(nearest, std::hypot(z[0] - 0.4 + w * t, z[1] - 0.4 + w * t) - r0 - 0.2 * t);
        }
        exact += nearest <= 0;
        found += s->values()[i] <= 0;
        far += s->values()[i] <= 0 && nearest > 0.02;
    });
    CHECK(exact == 292 && found > 150 && found <= 292, "%d cells, exact %d", found, exact);
    CHECK(far == 0, "%d cells more than a cell away from the swept area", far);
}

// x' = 3 t^2 moves every state by exactly 1 within 1 s, so V = |x + 1| - 0.5 at the end. The
// weights 1/6, 1/6 and 2/3 of the three stages integrate t^2 exactly if each stage uses its own
// time. One wrong time shifts V by a quarter of a cell and more.
HJB_TEST(each_stage_uses_its_own_time) {
    Model m;
    const Expr x = m.state("x");
    m.rate(x, 3 * m.time() * m.time());
    const auto s = solve(reach(m, abs(x) - 0.5).atTheEndOnly(), {{-4, 2, 61}}, 1.0);
    const Errors e = errors(*s, [](const double* z) { return std::fabs(z[0] + 1) - 0.5; },
                            [](const double* z) { return z[0] > -3.5 && z[0] < 1 && std::fabs(z[0] + 1) > 0.4; });
    CHECK(e.points > 20 && e.max < 1e-3, "largest error of V %.1e (cell 0.1)", e.max);
}

// x' = 6 t + u, |u| <= 1: the wind is 0 at the start and 6 at the end. V = min over t of
// max(|x + 3 t^2| - t, 0) - 0.5. A time step that fits only one end of the horizon makes the
// solve unstable, without a message.
HJB_TEST(the_time_step_fits_the_whole_horizon) {
    Model m;
    const Expr x = m.state("x");
    m.rate(x, 6 * m.time() + m.control("u", Interval{-1, 1}));
    const auto s = solve(reach(m, abs(x) - 0.5), {{-8, 2, 101}}, 1.0);
    const Errors e = errors(*s, [](const double* z) {
        double v = kInf;
        for (int k = 0; k <= 1000; ++k) v = std::fmin(v, std::fmax(std::fabs(z[0] + 3e-6 * k * k) - 1e-3 * k, 0.0) - 0.5);
        return v;
    }, [](const double* z) { return z[0] > -6 && z[0] < 1.5; });
    CHECK(e.max < 0.15 && e.wrong_side <= 2, "error of V: largest %.3f (cell 0.1), %d points on the wrong side", e.max, e.wrong_side);
}

// x' = 1 for 2 s. From -1 the state passes |x| <= 0.5 and ends at 1.
HJB_TEST(the_end_only_or_the_way_there) {
    Model m;
    const Expr x = m.state("x");
    m.rate(x, 1.0);
    const Expr strip = abs(x) - 0.5;
    const std::vector<hjb::GridAxis> axes = {{-4, 2, 121}};
    const auto a = solve(avoid(m, strip).atTheEndOnly(), axes, 2.0), b = solve(avoid(m, strip), axes, 2.0);
    CHECK(a->verdict({-1.0}) == Verdict::Guaranteed && b->verdict({-1.0}) == Verdict::NotGuaranteed, "avoid from -1: at the end %s, on the way %s",
          name(a->verdict({-1.0})), name(b->verdict({-1.0})));
    const auto c = solve(stay(m, strip).atTheEndOnly(), axes, 2.0), d = solve(stay(m, strip), axes, 2.0);
    CHECK(c->verdict({-2.0}) == Verdict::Guaranteed && d->verdict({-2.0}) == Verdict::NotGuaranteed, "stay from -2: at the end %s, on the way %s",
          name(c->verdict({-2.0})), name(d->verdict({-2.0})));
    // An obstacle counts on the way, also if the target does not. The exact V is the depth in
    // it, 0.3. The solver may make obstacles steeper and cut them, or the front gets through
    // thin walls, so only the sign is sure and the bounds must hold.
    const auto e = solve(reach(m, abs(x - 1) - 0.3).keepOut(abs(x) - 0.3).atTheEndOnly(), axes, 2.0);
    const hjb::Bounds depth = e->value({-1.0});
    CHECK(e->verdict({-1.0}) == Verdict::NotGuaranteed && depth.lower > 0 && depth.lower <= 0.305 && depth.upper >= 0.295,
          "through an obstacle into the target: %s, V in [%.3f, %.3f], exact 0.3", name(e->verdict({-1.0})), depth.lower, depth.upper);
    // The part of a target that lies in an obstacle is no target, also for those who start there.
    const auto f = solve(reach(m, strip).keepOut(abs(x - 0.4) - 0.3), axes, 2.0);
    CHECK(f->verdict({0.3}) == Verdict::NotGuaranteed && f->arrival({0.3}) == kInf && std::fabs(f->arrival({-1.0}) - 0.5) < 0.01,
          "in both: arrival after %g s; from -1: %.3f s, exact 0.5", f->arrival({0.3}), f->arrival({-1.0}));
}

// The same obstacle, |x + 2| <= 0.3, in units from a thousandth to a thousand times those of the
// target |x - 1| <= 0.3. At speed 1 the target is 1.7 s away from -1. V is -0.3 in the middle of
// the target and the depth in the obstacle, in its units, in the middle of that.
HJB_TEST(the_units_of_an_obstacle_do_not_matter) {
    Model m;
    const Expr x = m.state("x");
    m.rate(x, m.control("u", Interval{-1, 1}));
    for (double unit : {1e-3, 1.0, 1e3}) {
        const auto s = solve(reach(m, abs(x - 1) - 0.3).keepOut(unit * (abs(x + 2) - 0.3)), {{-4, 4, 161}}, 3.0);
        const hjb::Bounds in = s->value({1.0}), wall = s->value({-2.0});
        CHECK(s->verdict({-1.0}) == Verdict::Guaranteed && std::fabs(s->arrival({-1.0}) - 1.7) < 0.01 && s->verdict({-3.0}) == Verdict::NotGuaranteed,
              "times %g: from -1 %s after %.3f s, from behind the obstacle %s", unit, name(s->verdict({-1.0})), s->arrival({-1.0}), name(s->verdict({-3.0})));
        CHECK(in.lower <= -0.299 && in.upper >= -0.301 && in.upper < 0 && wall.lower <= 0.301 * unit && wall.upper >= 0.299 * unit && wall.lower > 0,
              "V in the target in [%g, %g], in the obstacle in [%g, %g]", in.lower, in.upper, wall.lower, wall.upper);
    }
}

// A target and an obstacle that both move: Fisac et al., "Reach-avoid problems with
// time-varying dynamics, targets and constraints" (arXiv 1410.6445), example 1. Speed 0.5,
// horizon 0.5 s; target |x|, |y - 0.75 + 1.5 t| <= 0.2; obstacle |x|, |y + t| <= 0.1. The set
// of good starts has an exact outline of straight lines and arcs (a search over paths with
// corners confirms it):
//   above y = 0.2: |x| - 0.2 below the line of slope sqrt(1.5^2 - 0.5^2) / 0.5 through the
//     corner (0.2, 0.95), or within 0.25 of the corner of the last target position;
//   below: within 0.25 of the last target position |x|, |y| <= 0.2, but under the obstacle
//     (|x| < 0.1) only what gets around its corner (0.1, -1/3) at t = 7/30 and then up,
//     and not the triangle under it that it hits first, y > -0.1 - sqrt(3) (0.1 - |x|).
HJB_TEST(moving_target_and_moving_obstacle) {
    Model m;
    const Expr x = m.state("x"), y = m.state("y"), t = m.time();
    const auto u = m.control("u", Ball{2, 0.5});
    m.rate(x, u[0]);
    m.rate(y, u[1]);
    const auto square = [](const Expr& a, const Expr& b, double half) { return max(abs(a), abs(b)) - half; };
    hjb::Problem p = reach(m, square(x, y - 0.75 + 1.5 * t, 0.2));
    p.keepOut(square(x, y + t, 0.1));
    const auto s = solve(p, {{-1, 1, 101}, {-1, 1, 101}}, 0.5);
    const auto good = [](double px, double py) {
        const double a = std::fabs(px), out = std::fmax(a - 0.2, 0.0);
        if (a <= 0.1 && std::fabs(py) <= 0.1) return false;                                 // in the obstacle
        if (py > 0.95 || a > 0.45 + 1e-9) return false;
        if (py > 0.2) return a <= 0.2 || py <= 0.95 - std::sqrt(8.0) * out || std::hypot(out, py - 0.2) <= 0.25;
        if (py > -0.1) return a <= 0.45;
        if (a < 0.1 && py > -0.1 - std::sqrt(3.0) * (0.1 - a)) return false;                // under the obstacle
        if (a < 0.1) return py >= -1.0 / 3 - std::sqrt(7.0 / 60 * 7.0 / 60 - (0.1 - a) * (0.1 - a));
        return std::hypot(out, std::fmax(-0.2 - py, 0.0)) <= 0.25;
    };
    int inside = 0, wrong = 0, far = 0;
    forEachPoint(s->grid(), [&](int i, const double* z) {
        const bool v = s->values()[i] <= 0;
        inside += good(z[0], z[1]);
        if (v == good(z[0], z[1])) return;
        ++wrong;
        bool near_edge = false;   // some point within 1.5 cells has the other answer
        for (int k = 0; k < 16; ++k) near_edge |= good(z[0] + 0.03 * std::cos(k * M_PI / 8), z[1] + 0.03 * std::sin(k * M_PI / 8)) == v;
        far += !near_edge;
    });
    CHECK(far == 0, "%d of %d cells wrong by more than 1.5 cells", far, inside);
    CHECK(wrong <= 0.03 * inside, "%d of %d cells wrong", wrong, inside);
    CHECK(s->arrivalKind() == hjb::ArrivalKind::LatestDeparture, "moving data: the crossing time is no travel time");
}

// x' = w(t) + u, |u| <= 1, w = 3 during the first second and 0 during the next; target
// |x| <= 0.5. The reachable starts are [-5.5, 0.5]: with the wind first, a start to the right
// of the target is blown away. A reversed clock or V <- min(V, V_old) gives 1.5 on the right.
HJB_TEST(switching_wind_has_a_direction_in_time) {
    Model m;
    const Expr x = m.state("x"), u = m.control("u", Interval{-1, 1});
    m.rate(x, select(m.time() < 1, 3.0, 0.0) + u);
    const auto s = solve(reach(m, abs(x) - 0.5), {{-8, 4, 601}}, 2.0);
    double lo = kInf, hi = -kInf;
    int crossed_but_out = 0;
    forEachPoint(s->grid(), [&](int i, const double* z) {
        if (s->values()[i] <= 0) { lo = std::fmin(lo, z[0]); keepLargest(hi, z[0]); }
        crossed_but_out += std::isfinite(s->arrivals()[i]) && s->values()[i] > 0;
    });
    CHECK(std::fabs(lo + 5.5) < 0.1 && std::fabs(hi - 0.5) < 0.1, "reachable starts [%.2f, %.2f], exact [-5.5, 0.5]", lo, hi);
    // At x = 1 the target is reached by someone who leaves later, not by leaving now.
    CHECK(crossed_but_out > 30, "%d starts with a crossing time and V > 0", crossed_but_out);
    CHECK(s->verdict({1.0}) == Verdict::NotGuaranteed, "x = 1: %s", name(s->verdict({1.0})));
    CHECK(throws<std::logic_error>([&] { s->inputs({-3.0}); }), "no best input without the remaining time");
}

// A current of +2 that turns to -2 after 1 s, |u| <= 1, target x <= 0, start at x = 1. Leaving
// at t = 0: drift to x = 2 in the first second, then 3 m/s back: 1 + 2/3 s. With the current as
// a function of time the solver finds the last moment to leave instead, 1/3 s before the end.
// With the clock as a state the arrival is the travel time for every time of departure.
HJB_TEST(travel_time_and_latest_departure_in_a_turning_current) {
    const double end = 5.0;
    Model m;
    const Expr x = m.state("x"), u = m.control("u", Interval{-1, 1});
    m.rate(x, select(m.time() < 1, 2.0, -2.0) + u);
    const auto late = solve(reach(m, x), {{-1, 6, 141}}, end);
    CHECK(late->arrivalKind() == hjb::ArrivalKind::LatestDeparture, "moving current: latest departure");
    CHECK(std::fabs(late->arrival({1.0}) - 1.0 / 3) < 1e-3, "%.4f s before the end (exact 0.3333)", late->arrival({1.0}));

    Model c;
    const Expr z = c.state("x"), clock = c.state("clock"), v = c.control("u", Interval{-1, 1});
    c.rate(z, select(clock < 1, 2.0, -2.0) + v);
    c.rate(clock, 1.0);
    const auto travel = solve(reach(c, z), {{-1, 6, 141}, {0, end, 101}}, end);
    CHECK(travel->arrivalKind() == hjb::ArrivalKind::TravelTime, "the clock is a state: travel time");
    CHECK(std::fabs(travel->arrival({1.0, 0.0}) - 5.0 / 3) < 2e-3, "leaving at 0: %.4f s (exact 1.6667)", travel->arrival({1.0, 0.0}));
    CHECK(std::fabs(travel->arrival({1.0, 2.0}) - 1.0 / 3) < 2e-3, "leaving at 2: %.4f s (exact 0.3333)", travel->arrival({1.0, 2.0}));
}

// A table gives the same answer as the formula that filled it, on the grid points of the table.
HJB_TEST(a_table_gives_the_same_as_its_formula) {
    const int n = 41;
    std::vector<double> speed(n);
    for (int i = 0; i < n; ++i) speed[i] = 1 + 0.5 * std::sin(-2 + 0.1 * i);
    const hjb::Field table("speed", {{-2, 2, n}}, speed);
    hjb::ArrayND v[2];
    for (int k = 0; k < 2; ++k) {
        Model m;
        const Expr x = m.state("x"), y = m.state("y");
        const auto u = m.control("u", Ball{2, k ? table({x}) : 1 + 0.5 * sin(x)});
        m.rate(x, u[0]);
        m.rate(y, u[1]);
        v[k] = solve(reach(m, hypot(x, y) - 0.4), {{-2, 2, n}, {-2, 2, n}}, 0.5)->values();
    }
    double worst = 0;
    for (int i = 0; i < v[0].size(); ++i) keepLargest(worst, std::fabs(v[0][i] - v[1][i]));
    CHECK(worst < 1e-5, "largest difference %.1e", worst);
}

// Values that can change between solves give what a new solver with them gives. One thread
// can read an answer while another one solves again.
HJB_TEST(new_values_without_a_new_solver) {
    Model m;
    const Expr x = m.state("x"), y = m.state("y");
    const Expr speed = m.parameter("speed", 1.0), radius = m.parameter("radius", 0.3);
    const std::vector<hjb::Field::Axis> axes = {{-1, 1, 21}, {-1, 1, 21}};
    std::vector<double> still(441, 0.0), wind(441);
    for (int i = 0; i < 441; ++i) wind[i] = 0.4 * std::cos(0.1 * (i % 21));
    const hjb::Field flow("flow", axes, still);
    const auto u = m.control("u", Ball{2, speed});
    m.rate(x, u[0] + flow({x, y}));
    m.rate(y, u[1]);
    const hjb::Problem p = reach(m, hypot(x, y) - radius);
    const hjb::Grid g = hjb::gridFor(m, {{-1, 1, 41}, {-1, 1, 41}});
    hjb::Solver solver(p, g, solverOptions());
    const auto before = solver.solve(0.3);
    const std::vector<double> kept = before->values().hostVec();
    const double value = before->value({0.5, 0.1}).lower, input = before->inputs({0.5, 0.1}).control.at("u")[0];
    std::future<std::shared_ptr<const hjb::Solution>> next = std::async(std::launch::async, [&] {
        solver.set(speed, 1.7);      // a faster control also needs a smaller time step
        solver.set(radius, 0.2);
        solver.set(flow, wind);
        return solver.solve(0.3);
    });
    int changed = 0, reads = 0;
    for (; reads < 100 || next.wait_for(std::chrono::seconds(0)) != std::future_status::ready; ++reads)
        changed += before->value({0.5, 0.1}).lower != value || before->inputs({0.5, 0.1}).control.at("u")[0] != input;
    const auto after = next.get();
    CHECK(changed == 0, "%d of %d reads during a solve gave something else", changed, reads);

    Model f;
    const Expr a = f.state("x"), b = f.state("y");
    const hjb::Field flow2("flow", axes, wind);
    const auto w = f.control("u", Ball{2, 1.7});
    f.rate(a, w[0] + flow2({a, b}));
    f.rate(b, w[1]);
    const auto fresh = hjb::Solver(reach(f, hypot(a, b) - 0.2), g, solverOptions()).solve(0.3);
    double worst = 0;
    for (int i = 0; i < fresh->values().size(); ++i) keepLargest(worst, std::fabs(fresh->values()[i] - after->values()[i]));
    CHECK(worst < 1e-5, "largest difference from a new solver %.1e", worst);
    CHECK(cellsThatDiffer(before->values(), after->values()) > 20, "the new values matter");
    CHECK(before->values().hostVec() == kept, "a later solve does not change an earlier answer");
}

// x' = u with limits from a table and a parameter: the way to 0 is at full speed.
HJB_TEST(best_inputs_belong_to_the_values_of_their_solve) {
    Model m;
    const Expr x = m.state("x"), right = m.parameter("right", 1.0);
    const hjb::Field left("left", {{-1, 1, 2}}, {-1, -1});
    m.rate(x, m.control("u", Interval{left({x}), right}));
    hjb::Solver solver(reach(m, abs(x) - 0.2), hjb::gridFor(m, {{-1, 1, 81}}), solverOptions());
    const auto slow = solver.solve(0.6);
    solver.set(left, {-3, -3});
    solver.set(right, 2.0);
    const auto fast = solver.solve(0.6);
    const struct { const char* when; const hjb::Solution& s; double from_right, from_left; } answers[] = {{"before", *slow, -1, 1}, {"after", *fast, -3, 2}};
    for (const auto& a : answers) {
        const double u = a.s.inputs({0.6}).control.at("u")[0], w = a.s.inputs({-0.6}).control.at("u")[0];
        CHECK(std::fabs(u - a.from_right) < 1e-6 && std::fabs(w - a.from_left) < 1e-6, "%s: %+.2f and %+.2f (exact %+g, %+g)", a.when, u, w,
              a.from_right, a.from_left);
    }
}

// The errors of V follow the axis along which the formula is steepest. A box whose other sides are much flatter, and a set that is flat inside,
// lost up to 1.6 grid steps at their edges, and a target of two steps made 8629 of 17501 guaranteed states up.
HJB_TEST(sets_with_uneven_slopes) {
    Model m;
    const Expr x = m.state("x"), y = m.state("y");
    const auto push = m.disturbance("push", Ball{2, 0.6});
    const Expr u = m.control("u", Interval{-1, 1});
    m.rate(x, 0.5 + push[0]);
    m.rate(y, 0.3 + push[1]);
    Model line;   // moves along one direction in a wind
    const Expr p = line.state("p"), q = line.state("q"), w = line.control("w", Interval{-1, 1});
    line.rate(p, 0.4 + 0.6 * w);
    line.rate(q, 0.2 - 0.8 * w);
    const std::vector<hjb::GridAxis> axes = {{-3, 3, 61}, {-3, 3, 61}};
    for (const double k : {1.0, 0.1, 0.01, 0.0}) {   // 0: flat inside, and even outside
        const Expr box = k > 0 ? max(abs(x) - 0.4, k * (abs(y) - 0.4)) : max(hypot(x, y) - 0.4, 0.0);
        const auto r = solve(avoid(m, box), axes, 2);
        int lost = 0, safe = 0;
        for (double a = -2.9; a < 2.9; a += 0.03) for (double b = -2.9; b < 2.9; b += 0.03) {
            if (r->verdict({a, b}) != Verdict::Guaranteed) continue;
            ++safe;
            double miss = kInf;   // a push may choose any way
            for (double t = 0; t <= 2; t += 0.01) {
                const double along = std::fabs(a + 0.5 * t), across = std::fabs(b + 0.3 * t);
                miss = std::min(miss, (k > 0 ? std::hypot(std::max(along - 0.4, 0.0), std::max(across - 0.4, 0.0)) : std::hypot(along, across) - 0.4) - 0.6 * t);
            }
            lost += miss < 0;
        }
        const bool noted = contains(r->report(), k > 0 ? "changes much less per grid step along 'y' than along another axis" : "hardly changes inside it");
        CHECK(lost == 0 && safe > 15000 && noted == (k != 1), "unsafe, k = %g: %d of %d guaranteed states are lost, %s", k, lost, safe, noted ? "with a note" : "no note");
        if (k == 0) continue;
        if (k == 0.1) {   // the same limits as an allowed set
            const std::string about = solve(stay(m, box), axes, 0.1)->report();
            CHECK(contains(about, "per grid step along 'y' than along another axis"), "the axis of a corner is not the one to blame");
        }
        const auto to = solve(reach(line, max(abs(p) - 0.105, k * (abs(q) - 0.105))), axes, 2.5);
        int wrong = 0;
        for (double a = -2.9; a < 2.9; a += 0.03) for (double b = -2.9; b < 2.9; b += 0.03) {
            if (to->verdict({a, b}) != Verdict::Guaranteed) continue;
            // With s = the integral of w, |s| <= t: at t, the state is at a + 0.4 t + 0.6 s, b + 0.2 t - 0.8 s.
            bool possible = false;
            for (double t = 0; t <= 2.5 && !possible; t += 0.005) {
                const double lo = std::max({-t, (-0.105 - a - 0.4 * t) / 0.6, (b + 0.2 * t - 0.105) / 0.8}), hi = std::min({t, (0.105 - a - 0.4 * t) / 0.6, (b + 0.2 * t + 0.105) / 0.8});
                possible = lo <= hi;
            }
            wrong += !possible;
        }
        CHECK(wrong == 0, "target, k = %g: %d guaranteed states cannot arrive", k, wrong);
    }
}

// A sector as a camera sees it. The range of atan2 is that of all directions where it jumps, on the side that the sector does not touch. That is no
// part of the set that lies between the grid points.
HJB_TEST(sectors_by_an_angle) {
    Model m;
    const Expr x = m.state("x"), y = m.state("y");
    const auto u = m.control("u", Ball{2, 1.0});
    m.rate(x, u[0]);
    m.rate(y, u[1]);
    const Expr sector = max(1 - hypot(x, y), abs(atan2(y, x)) - 0.93);
    for (const int n : {60, 61, 121, 241}) {
        const auto r = solve(reach(m, hypot(x, y) - 0.3).keepOut(sector), {{-1.3, 1.3, n}, {-1.3, 1.3, n}}, 0.2);
        CHECK(!contains(r->report(), "lies between"), "%d points: an obstacle without a false note", n);
    }
    const auto r = solve(avoid(m, max(0.5 - hypot(x, y), abs(atan2(y, x)) - 0.93)), {{-1.3, 1.3, 61}, {-1.3, 1.3, 61}}, 0.2);
    int undecided = 0;
    forEachPoint(r->grid(), [&](int, const double* z) { undecided += r->verdict({z[0], z[1]}) == Verdict::Undecided; });
    CHECK(!contains(r->report(), "lies between") && undecided < 150, "an unsafe set: %d states are too close to call, 250 with a false note", undecided);
}

// Following a point against wind: the exact error is at most 0.36. The errors of the scheme add up slowly, so nothing is left of a limit
// of 0.40, which is 0.8 grid steps more. That is not the same as "the disturbance can prevent it".
HJB_TEST(it_says_when_a_small_set_may_have_been_lost) {
    Model m;
    const Expr e = m.state("e"), v = m.state("v");
    m.rate(e, v + m.disturbance("wind", Interval{-0.6, 0.6}));
    m.rate(v, m.control("a", Interval{-1.2, 1.2}) + m.disturbance("d", Interval{-0.2, 0.2}));
    const std::vector<hjb::GridAxis> axes = {{-2, 2, 81}, {-2, 2, 81}};
    const auto r = solveUntilSettled(stay(m, abs(e) - 0.40), axes, 100);
    const auto none = solveUntilSettled(stay(m, abs(e) - 0.15), axes, 100);
    CHECK(r->verdict({0, 0}) == Verdict::Undecided && r->verdict({1, 0}) == Verdict::NotGuaranteed && contains(r->report(), "No state is guaranteed, but the best V is only"), "%s", r->report().c_str());
    CHECK(none->verdict({0, 0}) == Verdict::NotGuaranteed && !contains(none->report(), "but the best V"), "four grid steps are no error");
}
