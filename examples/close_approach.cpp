// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Mirror AI, Corp.

// Two spacecraft close to each other: twelve states, solved with three.
//
//     r1' = v1,  v1' = thrust1 + gravity,  |thrust1| <= 0.03      (metres, seconds, in space)
//     r2' = v2,  v2' = thrust2 + gravity,  |thrust2| <= 0.01
//
// The first one wants to stay more than R = 20 m away, whatever the second one does. The states
// are two positions and two velocities with three components each.
//
// reduce() finds alone that only the relative position and velocity matter: six states. It also
// says that the rest can be turned freely in space, but not which coordinates to use for that. We
// choose the distance and the speeds along and across the line between the two, and reduce()
// proves that nothing else matters.
//
// The answer is known exactly. The second one can take away a thrust of 0.01, and A = 0.02 is
// left. After the time t nobody can be further away than |r + v t| + A t^2 / 2, and constant
// thrust along the smallest r + v t gets there. So V = min over t of |r + v t| + A t^2 / 2 - R.
//
// The four numbers are assumptions, about right for a servicing spacecraft of 500 kg with 15 N.
//
// Not in the model: gravity is not quite the same at both. 100 m apart and 400 km above the ground
// it differs by up to 2 mu / r^3 * 100 m = 2.6e-4 m/s^2, 1.3 % of A. Also left out are thrusters
// that point along fixed axes or only switch on and off, attitude, fuel, errors of measurement,
// and delays. A top speed breaks the reduction, as the end of this program shows, so three states
// do not answer the question for two drones. This is an exercise and no certified collision
// avoidance.
//
// Usage: close_approach [--host]      --host: on the CPU, without a GPU (some seconds)

#include <hjb/hjb.hpp>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

using hjb::Expr;
using State = std::vector<double>;   // r1, v1, r2, v2
static const double kRadius = 20, kThrust = 0.02;

/// Two bodies. With `top_speed`, the first one cannot accelerate any more at 5 m/s.
static hjb::Problem encounter(bool top_speed) {
    hjb::Model m;
    std::vector<Expr> x;
    for (const char* name : {"x1", "y1", "z1", "vx1", "vy1", "vz1", "x2", "y2", "z2", "vx2", "vy2", "vz2"}) x.push_back(m.state(name));
    const Expr limit = top_speed ? select(hypot(x[3], x[4], x[5]) < 5, 0.03, 0.0) : Expr(0.03);
    const std::vector<Expr> thrust1 = m.control("thrust1", hjb::Ball{3, limit});
    const std::vector<Expr> thrust2 = m.disturbance("thrust2", hjb::Ball{3, 0.01});
    const std::vector<Expr> gravity = m.disturbance("gravity", hjb::Ball{3, 9});   // the same at both, so it does not matter
    for (int i = 0; i < 3; ++i) {
        m.rate(x[i], x[3 + i]);
        m.rate(x[3 + i], thrust1[i] + gravity[i]);
        m.rate(x[6 + i], x[9 + i]);
        m.rate(x[9 + i], thrust2[i] + gravity[i]);
    }
    return avoid(m, hypot(x[0] - x[6], x[1] - x[7], x[2] - x[8]) - kRadius);
}

/// The same question in the distance and the speeds along and across the line between the two.
static hjb::Plan inThreeStates(const hjb::Problem& problem) {
    const std::vector<Expr> x = problem.model().states();
    std::vector<Expr> r, v;
    for (int i = 0; i < 3; ++i) {
        r.push_back(x[i] - x[6 + i]);
        v.push_back(x[3 + i] - x[9 + i]);
    }
    const Expr distance = hypot(r[0], r[1], r[2]), along = (r[0] * v[0] + r[1] * v[1] + r[2] * v[2]) / distance;
    // The length of r x v over that of r. sqrt(v^2 - along^2) is the same, but loses half of the digits near 0.
    const Expr across = hypot(r[1] * v[2] - r[2] * v[1], r[2] * v[0] - r[0] * v[2], r[0] * v[1] - r[1] * v[0]) / distance;
    // One state that has these coordinates: the second body at rest in the origin, the first one on the x axis.
    const auto inverse = [](const std::vector<Expr>& z) {
        std::vector<Expr> state(12, Expr(0.0));
        state[0] = z[0];
        state[3] = z[1];
        state[4] = z[2];
        return state;
    };
    return reduce(problem, {{"distance", distance}, {"along", along}, {"across", across}}, inverse);
}

static double separation(const State& x) { return std::hypot(x[0] - x[6], x[1] - x[7], x[2] - x[8]); }

static double exactValue(const State& x) {
    double best = separation(x);
    for (double t = 0; t < 300; t += 0.1) {
        double square = 0;
        for (int i = 0; i < 3; ++i) square += std::pow(x[i] - x[6 + i] + (x[3 + i] - x[9 + i]) * t, 2);
        best = std::min(best, std::sqrt(square) + kThrust * t * t / 2);
    }
    return best - kRadius;
}

int main(int argc, char** argv) try {
    const std::string option = argc > 1 ? argv[1] : "";
    if (argc > 2 || (argc == 2 && option != "--host")) {
        std::puts("Usage: close_approach [--host]\n  --host  solve on the CPU");
        return option == "--help" ? 0 : 1;
    }
    const bool host = option == "--host";

    const hjb::Problem problem = encounter(false);
    std::printf("%s\n\n", reduce(problem).describe().c_str());
    const hjb::Plan plan = inThreeStates(problem);
    std::printf("%s\n\n", plan.describe().c_str());

    // The distance begins inside the unsafe set and the speed across half a cell from 0, as the plan asks for.
    const hjb::Grid grid = gridFor(plan.leaves()[0].problem().model(), {{16, 136, 41}, {-2, 1.5, 36}, {0.025, 1.525, 31}});
    hjb::SolverOptions options;
    options.backend = host ? hjb::Backend::Host : hjb::Backend::Gpu;
    const auto answer = plan.solveUntilSettled({grid}, 1000, options);

    // Straight towards each other there are two ways out. At low speed it is best to brake, which
    // takes speed^2 / 2A. At high speed it is best to dodge to the side, 20 m within distance / speed.
    std::printf("Straight towards each other at    the first one has to act before    exact\n");
    bool good = true;
    for (const double speed : {0.5, 1.0, 1.5}) {
        double distance = 130;
        while (answer->verdict({distance, 0, 0, -speed, 0, 0, 0, 0, 0, 0, 0, 0}) == hjb::Verdict::Guaranteed) distance -= 0.1;
        const bool brakes = speed * speed / (2 * kThrust) < kRadius;
        const double exact = brakes ? kRadius + speed * speed / (2 * kThrust) : speed * std::sqrt(2 * kRadius / kThrust);
        std::printf("%19.1f m/s %33.1f m %10.1f m, by %s\n", speed, distance, exact, brakes ? "braking" : "dodging");
        good = good && distance > exact - 0.1 && distance < exact + 2 * grid.dx[0];
    }

    // The value at random states of all twelve, against the formula.
    std::mt19937_64 random(1);
    const auto pick = [&](double lo, double hi) { return std::uniform_real_distribution<double>(lo, hi)(random); };
    double mean = 0, worst = 0;
    int compared = 0, wrong = 0;
    while (compared < 1000) {
        State x(12);
        for (int i = 0; i < 3; ++i) {
            x[i] = pick(-1000, 1000);
            x[3 + i] = pick(-7000, 7000);
            x[6 + i] = x[i] + pick(-60, 60);
            x[9 + i] = x[3 + i] + pick(-0.8, 0.8);
        }
        const double exact = exactValue(x);
        if (separation(x) > 100 || exact < -3 || exact > 12) continue;   // further from the limit V is cut off
        const double error = std::fabs(answer->value(x).lower - exact);
        ++compared;
        mean += error / 1000;
        worst = std::max(worst, error);
        wrong += exact < 0 && answer->verdict(x) == hjb::Verdict::Guaranteed;
    }
    std::printf("V at 1000 states: %.2f m from the exact value on average, at most %.2f m (one cell is %.0f m).\n"
                "%d unsafe states are called safe.\n", mean, worst, grid.dx[0], wrong);

    // The first one wants to coast straight at the second one, which thrusts for a collision.
    const hjb::SafetyFilter filter({answer}, 0.2, 1.5);
    State x = {90, 0, 0, -1.2, 0, 0, 0, 0, 0, 0, 0, 0};
    double closest = separation(x), first_thrust = 0;
    for (int seconds = 0; seconds < 300 && separation(x) < 130; ++seconds) {
        const hjb::FilterResult safe = filter(x, {{"thrust1", {0, 0, 0}}});
        if (safe.changed && first_thrust == 0) first_thrust = separation(x);
        hjb::InputValues inputs = answer->inputs(x).disturbance;
        inputs["thrust1"] = safe.control.at("thrust1");
        const State rate = problem.model().rates(x, inputs);
        for (std::size_t i = 0; i < x.size(); ++i) x[i] += rate[i];
        closest = std::min(closest, separation(x));
    }
    std::printf("Coasting at 1.2 m/s: the filter first thrusts %.1f m apart, and they pass at %.1f m.\n", first_thrust, closest);

    // Fly all twelve states from 2000 random starts, on courses towards each other.
    hjb::AuditOptions flights;
    flights.time_step = 0.5;
    flights.lo = {-1, -1, -1, 0, -0.2, -0.2, 30, -30, -30, -1.5, -0.4, -0.4};
    flights.hi = {1, 1, 1, 0.4, 0.2, 0.2, 90, 30, 30, 0, 0.4, 0.4};
    const hjb::AuditResult audit = hjb::audit(*answer, flights);
    std::printf("%s\n\n", audit.text().c_str());

    // With a top speed, the thrust depends on the velocity of the first body alone, which is not
    // among the three coordinates. It has to be refused: the first one could do less than A says.
    bool refused = false;
    try {
        inThreeStates(encounter(true));
    } catch (const std::invalid_argument& e) {
        refused = true;
        std::printf("With a top speed of 5 m/s: %s\n", e.what());
    }

    good = good && refused && audit.passed() && wrong == 0 && mean < 0.3 && worst < grid.dx[0] && closest > kRadius;
    std::printf("%s\n", good ? "All checks passed." : "A CHECK FAILED.");
    return good ? 0 : 1;
} catch (const std::exception& e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
}
