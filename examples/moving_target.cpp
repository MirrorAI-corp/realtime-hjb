// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Mirror AI, Corp.

// Meeting a target that moves, past an obstacle that moves too. A vehicle can go in any direction:
//
//     (x, y)' = velocity                         |velocity| <= 0.5
//     target:   |x|, |y - 0.75 + 1.5 t| <= 0.2   a square that comes down at speed 1.5
//     obstacle: |x|, |y + t| <= 0.1              a smaller one, ahead of it, at speed 1
//
// From where can the vehicle get into the target within 0.5 s and not be hit by the obstacle before?
// Both are faster than the vehicle.
//
// Source of the problem, and of the exact outline of these places: Fisac, Chen, Tomlin and Sastry,
// "Reach-Avoid Problems with Time-Varying Dynamics, Targets and Constraints", arXiv 1410.6445,
// example 1 and equations 29 to 38. The outline of their solver is off by a tenth of the grid
// spacing on average and by half of it at most. Here V on the exact outline, where it should be 0,
// is 0.2 and at most 0.7 of the spacing: corners are rounded off a little.
//
// Two things are different when something changes over time. arrival() is no travel time but the
// latest departure: how long before the end the vehicle has to leave. And the best input depends
// on the time that is left, so V has to be kept at several times.
//
// The model leaves out: the size of the vehicle (make the obstacle larger by it), the time it needs
// to change its velocity, and that the paths of target and obstacle may not be known in advance.
//
// Usage: moving_target [--host]        --host solves on the CPU

#include <hjb/hjb.hpp>

#include <chrono>
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

using hjb::Expr;

constexpr double kHorizon = 0.5, kSpeed = 0.5;

/// The left half of the exact outline in seven pieces. The right half is its mirror image.
static std::vector<std::vector<double>> exactOutline() {
    const double way = kSpeed * kHorizon;
    const double slope = std::sqrt(8.0);                    // sqrt(1.5^2 - 0.5^2) / 0.5
    const double x_end = -0.2 - 0.75 / (slope + 1 / slope), y_end = 0.95 + slope * (x_end + 0.2);
    const double angle = std::atan2(y_end - 0.2, x_end + 0.2);
    const double y_corner = -1.0 / 3, rest = 7.0 / 60;      // around the obstacle after 7/30 s, then up
    std::vector<std::vector<double>> out;
    for (int i = 0; i <= 500; ++i) {
        const double s = i / 500.0, a = angle + s * (M_PI - angle), b = M_PI * (1 + s / 2), under = -0.1 * s;
        // Who meets the target on its way, and who reaches the upper corner of its last position,
        // its side, its lower corner and its lower edge.
        out.push_back({x_end * (1 - s) - 0.2 * s, y_end * (1 - s) + 0.95 * s});
        out.push_back({-0.2 + way * std::cos(a), 0.2 + way * std::sin(a)});
        out.push_back({-0.2 - way, 0.4 * s - 0.2});
        out.push_back({-0.2 + way * std::cos(b), -0.2 + way * std::sin(b)});
        out.push_back({-0.2 + 0.1 * s, -0.2 - way});
        // Who just gets around the obstacle in time, and who is just hit by it.
        out.push_back({under, y_corner - std::sqrt(rest * rest - std::pow(under + 0.1, 2))});
        out.push_back({under, -0.1 - std::sqrt(3.0) * (under + 0.1)});
    }
    return out;
}

/// Follows the best inputs from time t on. Returns the time when the vehicle is in the target,
/// and -1 if the obstacle hits it or the time is up.
static double drive(const hjb::ValueFunction& answer, std::vector<double> at, double t) {
    for (const double dt = 0.001; t < kHorizon; t += dt) {
        if (std::fmax(std::fabs(at[0]), std::fabs(at[1] + t)) <= 0.1) return -1;
        if (std::fmax(std::fabs(at[0]), std::fabs(at[1] - 0.75 + 1.5 * t)) <= 0.2) return t;
        const std::vector<double> velocity = answer.inputs(at, kHorizon - t).control.at("velocity");
        for (int i = 0; i < 2; ++i) at[i] += dt * velocity[i];
    }
    return -1;
}

static bool run(bool host) {
    hjb::Model m;
    const Expr x = m.state("x"), y = m.state("y"), t = m.time();
    const std::vector<Expr> velocity = m.control("velocity", hjb::Ball{2, kSpeed});
    m.rate(x, velocity[0]);
    m.rate(y, velocity[1]);
    const Expr target = max(abs(x), abs(y - 0.75 + 1.5 * t)) - 0.2;
    const Expr obstacle = max(abs(x), abs(y + t)) - 0.1;
    const hjb::Problem question = hjb::reach(m, target).keepOut(obstacle);
    std::printf("%s\n", question.describe().c_str());

    const int n = 101;
    const double cell = 2.0 / (n - 1);
    hjb::SolverOptions options;
    if (host) {
        options.backend = hjb::Backend::Host;
        options.precision = hjb::Precision::FP64;
    }
    for (int i = 0; i <= 25; ++i) options.keep.push_back(0.02 * i);
    hjb::Solver solver(question, hjb::gridFor(m, {{-1, 1, n}, {-1, 1, n}}), options);
    solver.solve(kHorizon);   // the first solve is slower; time the second one
    const auto start = std::chrono::steady_clock::now();
    const auto answer = solver.solve(kHorizon);
    const std::chrono::duration<double, std::milli> time = std::chrono::steady_clock::now() - start;
    std::printf("%s\nSolved in %.2f ms.\n", answer->report().c_str(), time.count());

    bool ok = true;
    // Beside the way of the target; under the obstacle, but in time to get out; and too late for that.
    const std::vector<std::vector<double>> starts = {{0.3, 0.5}, {0.05, -0.4}, {0.0, -0.2}};
    for (const std::vector<double>& from : starts) {
        const double arrives = drive(*answer, from, 0);
        if (answer->verdict(from) == hjb::Verdict::Guaranteed) {
            // The latest departure, with the time for half a grid step as a margin.
            const double latest = kHorizon - answer->arrival(from) - cell / 2 / kSpeed;
            const double later = drive(*answer, from, std::fmax(latest, 0.0));
            std::printf("From (%.2f, %.2f): yes. If it leaves now, it is in the target at %.3f s, "
                        "and if it waits until %.3f s, at %.3f s.\n", from[0], from[1], arrives, latest, later);
            ok = ok && arrives >= 0 && later >= 0;
        } else {
            std::printf("From (%.2f, %.2f): not guaranteed, and in the simulation it %s.\n", from[0], from[1],
                        arrives < 0 ? "fails" : "ARRIVES");
            ok = ok && arrives < 0;
        }
    }
    const hjb::AuditResult audit = hjb::audit(*answer);
    std::printf("Audit: %s\n", audit.text().c_str());

    // On the exact outline V should be 0. Its slope is about 1, so this is about a distance.
    double sum = 0, largest = 0;
    const std::vector<std::vector<double>> outline = exactOutline();
    for (const std::vector<double>& p : outline) {
        const hjb::Bounds V = answer->value(p);
        const double off = std::fmax(std::fabs(V.lower), std::fabs(V.upper)) / cell;
        sum += off;
        largest = std::fmax(largest, off);
    }
    const double mean = sum / double(outline.size());
    std::printf("On the exact outline, |V| is %.2f grid steps on average and %.2f at most.\n", mean, largest);
    ok = ok && audit.passed() && mean < 0.25 && largest < 0.75;
    std::puts(ok ? "All checks passed." : "FAILED: not the known answer.");
    return ok;
}

int main(int argc, char** argv) {
    const std::string option = argc > 1 ? argv[1] : "";
    if (argc > 2 || (argc == 2 && option != "--host")) {
        std::puts("Usage: moving_target [--host]\n  --host  solve on the CPU");
        return option == "--help" ? 0 : 1;
    }
    try {
        return run(option == "--host") ? 0 : 1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "moving_target: %s\n", e.what());
        return 1;
    }
}
