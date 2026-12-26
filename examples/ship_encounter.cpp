// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Mirror AI, Corp.

// Two ships meet, and one of them has to give way by a turn to starboard, as the traffic rules say.
//
//     x1' = 9.5 cos h1 + current x      x2' = 9.5 cos h2 + current x     (metres, seconds)
//     y1' = 9.5 sin h1 + current y      y2' = 9.5 sin h2 + current y
//     h1' = turn1                       h2' = turn2                      (counter-clockwise)
//
// Own ship is number 1 and may turn at up to 0.03 rad/s, to starboard only (turn1 <= 0) or to both
// sides. The other one should keep its course, but may turn by up to 0.003 rad/s, for the worst.
// Both drift with the same unknown current of up to 2 m/s. The question: from where does own ship
// keep 500 m between them during the next 7 minutes?
//
// It is asked twice, once for each limit of turn1:
//   - where turns to starboard are enough, it can keep to the rules;
//   - where only the free ship succeeds, it is too late for that, and only a turn to port helps;
//   - everywhere else no manoeuvre in this model makes sure of the 500 m.
//
// The rules are the COLREGs of 1972, very much simplified: rule 14 (head-on) has both ships turn to
// starboard; rule 15 (crossing) has the one with the other on its starboard side give way, and not
// cross ahead if it can; rule 17 has the other one keep course and speed. Speed 9.5 m/s, turn rate
// 0.03 rad/s and 420 s are those of Krasowski and Althoff for a ship of 175 m, arXiv 2402.08502,
// table II. The 500 m, the 0.003 rad/s and the current are assumptions.
//
// Checks: the free ship has no preferred side, so the mirror image of an encounter has the same
// answer; it can copy every turn of a ship on the same course, so that distance never changes; and
// with equal limits for both ships the game is the one that solveGPU_Air3D() solves.
//
// Not in the model: the time that a rudder needs to turn a ship, the loss of speed in a turn,
// stopping, shallow water, more than two ships, and most of the rules. The first of these matters
// much: with turn1' = (rudder - turn1) / 30 s, which makes four states, own ship has to act about
// 500 m earlier head-on. This is an exercise and no certified collision avoidance.
//
// Usage: ship_encounter [--host]      --host: on the CPU, without a GPU (some minutes)

#include <hjb/hjb.hpp>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>

using hjb::Expr;
using State = std::vector<double>;   // x1, y1, h1, x2, y2, h2
static const double kDegree = M_PI / 180;

/// Own ship in the origin on course 0, the other one at a distance and a bearing, positive to port.
static State encounter(double distance, double bearing, double course) {
    return {0, 0, 0, distance * std::cos(bearing * kDegree), distance * std::sin(bearing * kDegree), course * kDegree};
}

int main(int argc, char** argv) try {
    const std::string option = argc > 1 ? argv[1] : "";
    if (argc > 2 || (argc == 2 && option != "--host")) {
        std::puts("Usage: ship_encounter [--host]\n  --host  solve on the CPU, which takes half a minute or more");
        return option == "--help" ? 0 : 1;
    }
    const bool host = option == "--host";

    hjb::Model m;
    const Expr x1 = m.state("x1"), y1 = m.state("y1"), h1 = m.angle("h1");
    const Expr x2 = m.state("x2"), y2 = m.state("y2"), h2 = m.angle("h2");
    const Expr to_port = m.parameter("to port", 0.0), other = m.parameter("other", 0.003);
    const Expr turn1 = m.control("turn1", hjb::Interval{-0.03, to_port});
    const Expr turn2 = m.disturbance("turn2", hjb::Interval{-other, other});
    const std::vector<Expr> current = m.disturbance("current", hjb::Ball{2, 2});
    m.rate(x1, 9.5 * cos(h1) + current[0]);
    m.rate(y1, 9.5 * sin(h1) + current[1]);
    m.rate(h1, turn1);
    m.rate(x2, 9.5 * cos(h2) + current[0]);
    m.rate(y2, 9.5 * sin(h2) + current[1]);
    m.rate(h2, turn2);

    const hjb::Plan plan = reduce(avoid(m, hypot(x1 - x2, y1 - y2) - 500));
    std::printf("%s\n", plan.describe().c_str());

    // Seven minutes are not for ever, so the best turn depends on the time that is left. V is kept
    // every 10 s for that. V changes by up to 1000 m for one radian of heading, so 120 headings give
    // cells of about the same height as the 75 m in x and y.
    const double horizon = 420;
    hjb::SolverOptions options;
    options.backend = host ? hjb::Backend::Host : hjb::Backend::Gpu;
    for (double t = 0; t <= horizon; t += 10) options.keep.push_back(t);
    const hjb::Grid grid = gridFor(plan.leaves()[0].problem().model(), {{-3000, 3000, 81}, {-3000, 3000, 81}, {0, 2 * M_PI, 120}});
    hjb::PlanSolver solver(plan, {grid}, options);
    const auto by_rule = solver.solve(horizon);
    solver.set(to_port, 0.03);   // new values need no new kernel
    const auto freely = solver.solve(horizon);

    // The smallest distance from which all is well, on a line of constant bearing.
    const auto latest = [](const hjb::ValueFunction& answer, double bearing, double course) {
        double d = 2900;
        while (d > 0 && answer.verdict(encounter(d, bearing, course)) == hjb::Verdict::Guaranteed) d -= 10;
        return d;
    };
    const struct { const char* what; double bearing, course; } cases[] = {
        {"head-on, right ahead", 0, 180},         {"head-on, 20 degrees to starboard", -20, 180},
        {"head-on, 20 degrees to port", 20, 180}, {"crossing, from starboard", -45, 90},
        {"crossing, from port", 45, -90},         {"on the same course, abeam", -90, 0}};
    std::printf("Own ship has to act before the other one is this close:\n%-36s to starboard   to either side\n", "");
    for (const auto& c : cases)
        std::printf("%-36s %10.0f m   %12.0f m\n", c.what, latest(*by_rule, c.bearing, c.course), latest(*freely, c.bearing, c.course));
    std::printf("The rules cost distance where a turn to starboard leads across the bow of the other ship.\n");

    // Own ship wants to keep its course, and the other one does its worst.
    const auto sail = [&](const hjb::ValueFunction& answer, const hjb::SafetyFilter& filter, double distance) {
        State x = encounter(distance, -20, 180);
        double closest = distance;
        for (double t = 0; t < horizon && distance < 2900; t += 1) {   // beyond, they have parted, and the grid ends
            hjb::InputValues inputs = answer.inputs(x, horizon - t).disturbance;
            inputs["turn1"] = filter(x, {{"turn1", {0.0}}}, horizon - t).control.at("turn1");
            inputs["current"] = {2 * std::cos(t / 100), 2 * std::sin(t / 100)};
            const State rate = m.rates(x, inputs);
            for (std::size_t i = 0; i < x.size(); ++i) x[i] += rate[i];
            distance = std::hypot(x[0] - x[3], x[1] - x[4]);
            closest = std::min(closest, distance);
        }
        return closest;
    };
    const hjb::SafetyFilter rule_filter({by_rule}, 0.1, 75), free_filter({freely}, 0.1, 75);
    const double early = sail(*by_rule, rule_filter, 2500), late = sail(*by_rule, rule_filter, 1200), port = sail(*freely, free_filter, 1200);
    std::printf("Head-on, 20 degrees to starboard. A filter with the rules, from 2500 m: they pass at %.0f m.\n"
                "From 1200 m: at %.0f m with the rules, at %.0f m if own ship may turn to port.\n", early, late, port);

    // Sail from random states, against the best and against random turns of the other ship. Where a
    // full turn and the present course are equally good, V has a valley, and the slope on the grid is
    // that of its steeper side. There a ship can lose a bit more than one cell of V, so two are allowed.
    hjb::AuditOptions trips;
    trips.states = 500;
    trips.time_step = 1;
    trips.tolerance = 2 * grid.dx[0];
    trips.lo = {0, 0, 0, -2000, -2000, 0};
    trips.hi = {0.1, 0.1, 2 * M_PI, 2000, 2000, 2 * M_PI};
    const hjb::AuditResult audit = hjb::audit(*by_rule, trips);
    std::printf("%s\n", audit.text().c_str());

    double mirror = 0, same_course = 0;
    for (double d = 600; d < 2000; d += 100)
        for (double bearing = 5; bearing < 180; bearing += 10) {
            for (double course = 0; course < 360; course += 12)
                mirror = std::max(mirror, std::fabs(freely->value(encounter(d, bearing, course)).lower - freely->value(encounter(d, -bearing, -course)).lower));
            same_course = std::max(same_course, std::fabs(freely->value(encounter(d, bearing, 0)).lower - (d - 500)));
        }
    std::printf("V of the free ship differs by at most %.1f m from its mirror image, and by %.0f m from the exact value\n"
                "on the same course (one cell is %.0f m).\n", mirror, same_course, grid.dx[0]);
    bool good = audit.passed() && early > 500 && late < 500 && port > 500 && mirror < 0.1 * grid.dx[0] && same_course < 0.6 * grid.dx[0];

    if (!host) {
        solver.set(other, 0.03);
        const auto equal = solver.solve(horizon);
        hjb::SolveOptions o;
        o.precision = hjb::Precision::FP32;
        o.tMax = horizon;
        const auto reference = hjb::gpu::solveGPU_Air3D(grid, shapeCylinder(grid, {false, false, true}, {0, 0, 0}, 500), o, 9.5, 9.5, 0.03).final_data;
        double mean = 0;
        int points = 0;
        for (int i = 0; i < grid.total_points; ++i) {
            int n[hjb::kMaxDim];
            grid.unflatIndex(i, n);
            const double x = grid.coord(0, n[0]), y = grid.coord(1, n[1]);
            if (std::hypot(x, y) > 2500 || reference[i] > 500) continue;
            mean += std::fabs(equal->value({0, 0, 0, x, y, grid.coord(2, n[2])}).lower - reference[i]);
            ++points;
        }
        mean /= points;
        std::printf("With equal limits, V differs from solveGPU_Air3D() by %.1f m on average.\n", mean);
        good = good && mean < 0.2 * grid.dx[0];
    }
    std::printf("%s\n", good ? "All checks passed." : "A CHECK FAILED.");
    return good ? 0 : 1;
} catch (const std::exception& e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
}
