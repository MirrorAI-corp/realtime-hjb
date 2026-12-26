// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Mirror AI, Corp.

// How far can a hovering quadrotor get away from its plan? The planner moves a point by at most
// 0.5 m/s along each axis. The quadrotor has to tilt before it accelerates, and there is wind.
// If the planner keeps the point further away from obstacles than the error computed here,
// the quadrotor does not touch them, whatever the plan and the wind do.
//
//     x' = vx + wind               |wind| <= 0.1 m/s
//     vx' = g tan(tilt)            g = 9.81 m/s^2
//     tilt' = rate - 8 tilt
//     rate' = -10 tilt + 10 command         |command| <= pi / 9, which is 20 degrees
//     y in the same way
//     z' = vz + wind,  vz' = 0.91 thrust - g,  0 <= thrust <= 1.5 g
//     plan' = plan speed           |plan speed| <= 0.5 m/s, for x, y and z
//
// Source of the model and its numbers: Chen, Herbert, Hu, Pu, Fisac, Bansal, Han and Tomlin,
// "FaSTrack", arXiv 2102.07039, section VII.B. These are 10 states of the quadrotor and 3 of
// the plan, too many for one grid. But the question depends only on the differences, and the
// axes share no input, so decompose() leaves 4 + 4 + 2 states. The parts for x and y are the
// same question, which is solved once.
//
// Known answers. Along z the weaker direction is up, with an acceleration of
// a = 0.91 * 1.5 g - g. With W = 0.5 + 0.1 m/s, the smallest error that can be guaranteed is
// W^2 / a = 0.1005 m. Along x, figure 10 of the paper shows 0.55 m, for 3.5 s and with
// 61 x 61 x 41 x 41 points, which took the authors 12 hours on a laptop.
//
// The model leaves out: the lift that a tilted quadrotor loses, drag, the limits that tilt and
// lift share in the motors, turning about the vertical axis, and errors of the measured state.
//
// Usage: hover [--host]        --host solves on the CPU, with fewer points

#include <hjb/hjb.hpp>

#include <chrono>
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

using hjb::Expr;
using hjb::Interval;

static bool run(bool host) {
    const double g = 9.81;
    hjb::Model m;
    Expr error[3];
    for (int i = 0; i < 3; ++i) {
        const std::string axis(1, "xyz"[i]);
        const Expr position = m.state(axis), speed = m.state("v" + axis);
        if (i < 2) {
            const Expr tilt = m.state("tilt " + axis), rate = m.state("rate " + axis);
            m.rate(speed, g * tan(tilt));
            m.rate(tilt, rate - 8 * tilt);
            m.rate(rate, -10 * tilt + 10 * m.control("command " + axis, Interval{-M_PI / 9, M_PI / 9}));
        } else {
            m.rate(speed, 0.91 * m.control("thrust", Interval{0, 1.5 * g}) - g);
        }
        const Expr plan = m.state("plan " + axis);
        m.rate(position, speed + m.disturbance("wind " + axis, Interval{-0.1, 0.1}));
        m.rate(plan, m.disturbance("plan speed " + axis, Interval{-0.5, 0.5}));
        error[i] = abs(position - plan);
    }
    const hjb::Plan parts = hjb::decompose(hjb::worst(m, max(max(error[0], error[1]), error[2])));
    std::printf("%s\n", parts.describe().c_str());

    // One grid for each part: error, speed, tilt and its rate, and along z error and speed. From
    // rest, the tilt stays below the largest command, 0.35, and the rate below 8 * 0.35 = 2.8.
    // These two axes need enough points as well: with 11 on each of them, V is too small, and
    // the simulation below gets up to 0.08 m above it.
    const int n = host ? 21 : 41, k = host ? 15 : 21;
    const double horizon = 5.0, cell = 2.0 / (n - 1);
    const std::vector<hjb::Leaf>& part = parts.leaves();   // along x, y and z
    const std::vector<hjb::GridAxis> sideways = {{-1, 1, n}, {-2, 2, n}, {-0.5, 0.5, k}, {-3.2, 3.2, k}};
    const auto upwards = [&](int points) {
        return hjb::gridFor(part[2].problem().model(), {{-0.3, 0.3, points}, {-1.5, 1.5, points}});
    };
    hjb::SolverOptions options;
    if (host) {
        options.backend = hjb::Backend::Host;
        options.precision = hjb::Precision::FP64;
    }
    hjb::SolverOptions keeping = options;   // V every 0.1 s: the best inputs depend on the time that is left
    for (int i = 0; i <= 50; ++i) keeping.keep.push_back(0.1 * i);
    const std::vector<hjb::Grid> grids = {hjb::gridFor(part[0].problem().model(), sideways),
                                          hjb::gridFor(part[1].problem().model(), sideways), upwards(121)};
    hjb::PlanSolver solver(parts, grids, keeping);
    const auto start = std::chrono::steady_clock::now();
    const auto answer = solver.solve(horizon);
    const std::chrono::duration<double> time = std::chrono::steady_clock::now() - start;
    std::printf("%s\nSolved in %.2f s.\n", answer->report().c_str(), time.count());

    // At rest and one centimetre off the plan. Exactly on it, both directions are equally bad and
    // the disturbance has no preference. The states are in the order in which they were made.
    std::vector<double> state(13, 0.0);
    state[0] = state[5] = state[10] = 0.01;
    const double V = answer->value(state).upper, bound = V + cell / 2;
    std::printf("From rest the error stays below %.2f m for %g s. That includes %.3f m for half a grid step.\n",
                bound, horizon, cell / 2);

    // Closed loop. The wind and the plan do what is worst, but along y the plan flies to and fro.
    double largest[3] = {0, 0, 0};
    const double dt = 0.01;
    for (int i = 0; i * dt < horizon; ++i) {
        const hjb::BestInputs best = answer->inputs(state, horizon - i * dt);
        hjb::InputValues inputs = best.control;
        inputs.insert(best.disturbance.begin(), best.disturbance.end());
        inputs["plan speed y"] = {i / 100 % 2 ? -0.5 : 0.5};
        const std::vector<double> rates = m.rates(state, inputs);
        for (std::size_t j = 0; j < state.size(); ++j) state[j] += dt * rates[j];
        const double now[3] = {state[0] - state[4], state[5] - state[9], state[10] - state[12]};
        for (int j = 0; j < 3; ++j) largest[j] = std::fmax(largest[j], std::fabs(now[j]));
    }
    std::printf("Simulated: at most %.2f m along x, %.2f m along y, %.2f m along z.\n",
                largest[0], largest[1], largest[2]);

    hjb::AuditOptions starts;   // near the plan, which begins at 0
    starts.lo = {-0.3, -0.6, -0.1, -0.8, 0, -0.3, -0.6, -0.1, -0.8, 0, -0.1, -0.5, 0};
    for (const double lo : starts.lo) starts.hi.push_back(-lo);
    starts.states = host ? 200 : 1000;
    starts.time_step = 0.005;   // of the control loop
    const hjb::AuditResult audit = hjb::audit(*answer, starts);
    std::printf("Audit: %s\n", audit.text().c_str());

    // V is smallest at a kink, which a grid rounds off, so the bound comes down only slowly with
    // more points: the error halves when their distance does. It stays above the exact number.
    // For the same reason it grows with the horizon: along x 0.56, 0.60 and 0.63 m for 5, 10 and
    // 20 s, but 0.53, 0.55 and 0.57 m with 81 instead of 41 points for the error. To keep a limit
    // for ever, ask for that: with stay(m, error - 0.8), solveUntilSettled() and a SafetyFilter,
    // the 41 points are enough to keep 0.8 m, but not 0.7 m.
    const double exact = 0.6 * 0.6 / (0.91 * 1.5 * g - g);
    double z[3];
    for (int i = 0; i < 3; ++i) {
        const int points = (host ? 30 : 60) * (1 << i) + 1;
        z[i] = hjb::Solver(part[2].problem(), upwards(points), options).solve(horizon)->value({0.0, 0.0}).upper;
        std::printf("Along z with %3d x %3d points: %.4f m, exact %.4f m\n", points, points, z[i], exact);
    }

    const double ratio = (z[1] - exact) / (z[0] - exact), next = (z[2] - exact) / (z[1] - exact);
    const bool halves = ratio > 0.45 && ratio < 0.6 && next > 0.45 && next < 0.6;
    const bool as_known = std::fabs(V - 0.55) < cell && halves;
    const bool kept = largest[0] <= bound && largest[1] <= bound && largest[2] <= bound && audit.passed();
    std::puts(!as_known ? "FAILED: not the known answer." : !kept ? "FAILED: the promise was broken." : "All checks passed.");
    return as_known && kept;
}

int main(int argc, char** argv) {
    const std::string option = argc > 1 ? argv[1] : "";
    if (argc > 2 || (argc == 2 && option != "--host")) {
        std::puts("Usage: hover [--host]\n  --host  solve on the CPU, with fewer points");
        return option == "--help" ? 0 : 1;
    }
    try {
        return run(option == "--host") ? 0 : 1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "hover: %s\n", e.what());
        return 1;
    }
}
