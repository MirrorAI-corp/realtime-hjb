// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Mirror AI, Corp.

// Two aircraft in a wind that nobody has measured.
//
//     x1' = 5 cos h1 + wind x      x2' = 5 cos h2 + wind x      |turn1|, |turn2| <= 1
//     y1' = 5 sin h1 + wind y      y2' = 5 sin h2 + wind y      |wind| <= 3, the same at both aircraft
//     h1' = turn1                  h2' = turn2
//
// The first aircraft steers to stay more than 5 away from the second one. The second one may do
// anything, also the worst. From which of the six states can the first one always manage?
//
// Six states are too many for a fine grid. reduce() finds that three are enough, the position and
// the heading of one aircraft as seen from the other, and that the wind does not matter.
//
// Speed 5, turn rate 1 and distance 5 are the numbers of Mitchell, Bayen and Tomlin, "A
// time-dependent Hamilton-Jacobi formulation of reachable sets", IEEE TAC 50(7), 2005. They have no
// units. With 491 m as the unit of length and 19.1 s as the unit of time they mean 129 m/s (250
// knots), 3 degrees per second and 2.5 km. The limit of the wind is an assumption; any other gives
// the same answer.
//
// Checks: solveGPU_Air3D(), which solves the three-state game with equations written by hand, and
// one part of the answer that is known exactly: if both fly the same course, the first one can copy
// every turn of the second one, so the distance never changes.
//
// Not in the model: height, bank angle and the time that it takes to roll, changes of speed, other
// traffic, errors of measurement, and delays. This is an exercise and no certified collision
// avoidance.
//
// Usage: two_aircraft [--host]      --host: on the CPU, without a GPU (some seconds)

#include <hjb/hjb.hpp>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>

using hjb::Expr;
using State = std::vector<double>;   // x1, y1, h1, x2, y2, h2

int main(int argc, char** argv) try {
    const std::string option = argc > 1 ? argv[1] : "";
    if (argc > 2 || (argc == 2 && option != "--host")) {
        std::puts("Usage: two_aircraft [--host]\n  --host  solve on the CPU");
        return option == "--help" ? 0 : 1;
    }
    const bool host = option == "--host";

    hjb::Model m;
    const Expr x1 = m.state("x1"), y1 = m.state("y1"), h1 = m.angle("h1");
    const Expr x2 = m.state("x2"), y2 = m.state("y2"), h2 = m.angle("h2");
    const Expr turn1 = m.control("turn1", hjb::Interval{-1, 1});
    const Expr turn2 = m.disturbance("turn2", hjb::Interval{-1, 1});
    const std::vector<Expr> wind = m.disturbance("wind", hjb::Ball{2, 3});
    m.rate(x1, 5 * cos(h1) + wind[0]);
    m.rate(y1, 5 * sin(h1) + wind[1]);
    m.rate(h1, turn1);
    m.rate(x2, 5 * cos(h2) + wind[0]);
    m.rate(y2, 5 * sin(h2) + wind[1]);
    m.rate(h2, turn2);

    const hjb::Plan plan = reduce(avoid(m, hypot(x1 - x2, y1 - y2) - 5));
    std::printf("%s\n", plan.describe().c_str());

    // One grid for the three states that are left, and one solver for two questions.
    const std::vector<hjb::GridAxis> axes = {{-20, 20, 51}, {-20, 20, 51}, {0, 2 * M_PI, 51}};
    const hjb::Grid grid = gridFor(plan.leaves()[0].problem().model(), axes);
    hjb::SolverOptions options;
    options.backend = host ? hjb::Backend::Host : hjb::Backend::Gpu;
    hjb::PlanSolver solver(plan, {grid}, options);
    const auto soon = solver.solve(2.0);                  // safe for the next 2 time units
    const auto ever = solver.solveUntilSettled(40.0);     // safe for ever

    // The answers, asked in the six original states.
    const auto encounter = [](double ahead, double left, double course) { return State{0, 0, 0, ahead, left, course}; };
    const auto latest = [&](double left, double course) {   // the smallest distance ahead from which all is well
        double ahead = 20;
        while (ahead > 0 && ever->verdict(encounter(ahead, left, course)) == hjb::Verdict::Guaranteed) ahead -= 0.05;
        return ahead;
    };
    std::printf("The second aircraft comes straight towards the first one: turn before it is %.1f away.\n", latest(0, M_PI));
    std::printf("It comes the opposite way, 5 to the left:                turn before it is %.1f ahead.\n", latest(5, M_PI));
    std::printf("It crosses from the left, 5 to the left now:             turn before it is %.1f ahead.\n", latest(5, -M_PI / 2));

    // A pilot who wants to fly straight on meets the worst opponent, in all six states. The filter
    // changes the turn only when it has to.
    const hjb::SafetyFilter filter({ever}, 2.0, 0.6);
    State x = encounter(12, 15, -M_PI / 2);
    const double dt = 0.01;
    double closest = 1e9, first_change = -1, first_distance = 0;
    for (int k = 0; k < 1000; ++k) {
        const hjb::FilterResult safe = filter(x, {{"turn1", {0.0}}});
        hjb::InputValues inputs = ever->inputs(x).disturbance;
        inputs["wind"] = {3 * std::cos(0.7 * k * dt), 3 * std::sin(0.7 * k * dt)};
        inputs["turn1"] = safe.control.at("turn1");
        const State rate = m.rates(x, inputs);
        const double distance = std::hypot(x[0] - x[3], x[1] - x[4]);
        closest = std::min(closest, distance);
        if (safe.changed && first_change < 0) {
            first_change = k * dt;
            first_distance = distance;
        }
        for (std::size_t i = 0; i < x.size(); ++i) x[i] += dt * rate[i];
    }
    std::printf("Crossing from the left, 19.2 apart: the filter begins to turn after %.2f, %.1f apart, and they pass at %.2f.\n",
                first_change, first_distance, closest);

    // Fly from 2000 random states against the best and against random opponents.
    hjb::AuditOptions flights;
    flights.lo = {-1, -1, 0, -13, -13, 0};
    flights.hi = {1, 1, 2 * M_PI, 13, 13, 2 * M_PI};
    const hjb::AuditResult audit = hjb::audit(*ever, flights);
    std::printf("%s\n", audit.text().c_str());

    // Same course: V has to be the distance minus 5. As a function of the course, V has its peak
    // there. The grid rounds that off, so V may be too small, but not too large.
    double too_small = 0, too_large = 0;
    for (double a = 0; a < 6; a += 0.1)
        for (double r = 5.5; r < 9; r += 0.5) {
            const double error = soon->value({3, 4, a, 3 + r * std::cos(7 * a), 4 + r * std::sin(7 * a), a}).lower - (r - 5);
            too_small = std::max(too_small, -error);
            too_large = std::max(too_large, error);
        }
    std::printf("Same course: V is too small by at most %.2f and too large by at most %.2f (one cell is %.1f).\n", too_small, too_large, grid.dx[0]);
    bool good = audit.passed() && closest > 5 && too_small < 0.75 * grid.dx[0] && too_large < 0.05 * grid.dx[0];

    if (!host) {
        // solveGPU_Air3D() has the second aircraft seen from the first one.
        hjb::SolveOptions o;
        o.precision = hjb::Precision::FP32;
        o.tMax = 2.0;
        const auto reference = hjb::gpu::solveGPU_Air3D(grid, shapeCylinder(grid, {false, false, true}, {0, 0, 0}, 5), o, 5, 5, 1).final_data;
        // Farther away, the two answers differ: here the first aircraft gains nothing by leaving the grid.
        const double close = 2;
        double mean = 0;
        int in_both = 0, in_one = 0, compared = 0;
        for (int i = 0; i < grid.total_points; ++i) {
            int n[hjb::kMaxDim];
            grid.unflatIndex(i, n);
            const double v = soon->value(encounter(grid.coord(0, n[0]), grid.coord(1, n[1]), grid.coord(2, n[2]))).lower;
            if (std::fabs(reference[i]) < close) mean += std::fabs(v - reference[i]), ++compared;
            in_both += v <= 0 && reference[i] <= 0;
            in_one += (v <= 0) != (reference[i] <= 0);
        }
        mean /= compared;
        std::printf("solveGPU_Air3D(): %d grid points are unsafe in both answers, %d in one only; where V is less than %g, it differs by %.4f on average.\n",
                    in_both, in_one, close, mean);
        good = good && in_both > 11000 && in_one < 40 && mean < 0.01;
    }
    std::printf("%s\n", good ? "All checks passed." : "A CHECK FAILED.");
    return good ? 0 : 1;
} catch (const std::exception& e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
}
