// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Mirror AI, Corp.

// What becomes of a state if the inputs of an answer, or of a filter, are applied for long. Every start here is `Guaranteed`.

#include "systems.hpp"

#include <functional>

using namespace test;

namespace {

/// Moves a state with constant inputs, by a Runge-Kutta method of second order.
void move(const Model& m, Vector& x, const hjb::InputValues& inputs, double dt) {
    const Vector first = m.rates(x, inputs);
    Vector middle = x;
    for (std::size_t i = 0; i < x.size(); ++i) middle[i] += 0.5 * dt * first[i];
    const Vector second = m.rates(middle, inputs);
    for (std::size_t i = 0; i < x.size(); ++i) x[i] += dt * second[i];
}
hjb::InputValues together(hjb::InputValues control, const hjb::InputValues& disturbance) {
    control.insert(disturbance.begin(), disturbance.end());
    return control;
}

/// So many random starts in a box that are guaranteed.
std::vector<Vector> starts(const hjb::ValueFunction& answer, const Vector& lo, const Vector& hi, int count) {
    Random random(5);
    std::vector<Vector> out;
    for (int k = 0; k < 100000 && int(out.size()) < count; ++k) {
        Vector x;
        for (std::size_t i = 0; i < lo.size(); ++i) x.push_back(random(lo[i], hi[i]));
        if (answer.verdict(x) == Verdict::Guaranteed) out.push_back(x);
    }
    return out;
}

} // namespace

// Beside an obstacle V keeps the state away from it, but says nothing about an input that only moves it along the obstacle. That one
// has to follow the arrival time. With one of them from the round-off of V, a gantry stood still at a corner for good, in FP64 from 276 of 1923
// starts, and a vessel above the sea bed from 1925 of 1936.
HJB_TEST(two_separate_inputs_beside_an_obstacle) {
    Model gantry;
    const Expr x = gantry.state("x"), y = gantry.state("y");
    gantry.rate(x, gantry.control("ux", Interval{-1, 1}));
    gantry.rate(y, gantry.control("uy", Interval{-1, 1}));
    Model vessel;   // against a current that is weaker close to the bed
    const Expr way = vessel.state("way"), depth = vessel.state("depth");
    vessel.rate(way, vessel.control("speed", Interval{-0.8, 0.8}) - 2.5 * exp(-depth / 25) + vessel.disturbance("eddy", Interval{-0.1, 0.1}));
    vessel.rate(depth, vessel.control("dive", Interval{-0.05, 0.05}));
    vessel.saturate(depth, 0, 60);
    const struct {
        const char* name;
        const Model& m;
        hjb::Problem p;
        std::vector<hjb::GridAxis> axes;
        double T, dt;
        Vector lo, hi;
        std::function<double(const Vector&)> target, wall;
    } cases[] = {
        {"gantry", gantry, reach(gantry, hypot(x - 8, y - 2) - 0.5).keepOut(max(abs(x - 4.25) - 0.25, y - 4)), {{0, 10, 101}, {0, 6, 61}}, 30, 0.02, {0.5, 0.5}, {9.5, 5.5},
         [](const Vector& z) { return std::hypot(z[0] - 8, z[1] - 2) - 0.5; }, [](const Vector& z) { return std::fmax(std::fabs(z[0] - 4.25) - 0.25, z[1] - 4); }},
        {"vessel", vessel, reach(vessel, -way).keepOut(40 - depth), {{-1500, 200, 171}, {0, 60, 61}}, 3000, 2, {-500, 10}, {-20, 39},
         [](const Vector& z) { return -z[0]; }, [](const Vector& z) { return 40 - z[1]; }}};
    for (const auto& c : cases) {
        const auto answer = solve(c.p, c.axes, c.T);
        const std::vector<Vector> from = starts(*answer, c.lo, c.hi, 200);
        for (const bool keeps : {false, true}) {   // the last value of an input that is not clear, as the control loop of the documentation does
            int arrived = 0;
            double deepest = 0;
            for (Vector z : from) {
                hjb::InputValues inputs;
                for (double t = 0; t < 1.2 * c.T && c.target(z) > 0 && answer->verdict(z) != Verdict::OutsideGrid; t += c.dt) {
                    const hjb::BestInputs best = answer->inputs(z);
                    for (const auto& input : best.control)
                        if (!keeps || best.clear.at(input.first) || !inputs.count(input.first)) inputs[input.first] = input.second;
                    move(c.m, z, together(inputs, best.disturbance), c.dt);
                    keepLargest(deepest, -c.wall(z));
                }
                arrived += c.target(z) <= 0;
            }
            const double cell = answer->grid().dx[1];
            CHECK(from.size() == 200 && arrived == 200 && deepest < 0.6 * cell, "%s%s: %d of %zu arrive, up to %.2f grid steps in the obstacle", c.name, keeps ? " that keeps unclear inputs" : "", arrived,
                  from.size(), deepest / cell);
        }
    }
}

// To be at a place with a speed: the arrival time jumps beside the last way that still gets there. The slopes of both sides mix, and
// the inputs hold many states at one place. They say so, and with inputs that last for two grid steps nearly all of them arrive.
HJB_TEST(the_inputs_say_where_the_arrival_time_does_not_fall) {
    const DoubleIntegrator s(1);
    const double T = 8, dt = 0.005;
    for (const double speed : {0.3, 0.6, 1.0}) {
        const auto answer = solve(reach(s.m, hypot(s.x, s.v - speed) - 0.4), {{-3, 3, 61}, {-3, 3, 61}}, T);
        const auto target = [&](const Vector& z) { return std::hypot(z[0], z[1] - speed) - 0.4; };
        int stuck = 0, silent = 0, lost = 0, count = 0;
        for (const Vector& start : starts(*answer, {-1.5, -1.5}, {1.5, 1.5}, 200)) {
            ++count;
            Vector z = start;
            bool said = false;
            for (double t = 0; t < 2 * T && target(z) > 0; t += dt) {
                const hjb::BestInputs best = answer->inputs(z);
                said = said || !controlClear(best);
                move(s.m, z, best.control, dt);
            }
            stuck += target(z) > 0;
            silent += target(z) > 0 && !said;
            z = start;
            Vector since;
            hjb::InputValues held;
            for (double t = 0; t < 2 * T && target(z) > 0; t += dt) {
                if (since.empty() || std::fmax(std::fabs(z[0] - since[0]), std::fabs(z[1] - since[1])) >= 0.2) {
                    since = z;
                    held = answer->inputs(z).control;
                }
                move(s.m, z, held, dt);
            }
            lost += target(z) > 0;
        }
        CHECK(silent == 0 && lost <= 0.01 * count, "speed %g: %d of %d never arrive, %d of them without a hint; %d with inputs that last for two grid steps", speed, stuck, count, silent, lost);
    }
}

namespace {

/// How many starts leave the allowed set in `duration` with a filter, and how many of them without a word of the filter.
struct Lost { int count = 0, silent = 0, starts = 0; };
Lost fly(const Model& m, const std::shared_ptr<const hjb::Solution>& answer, const hjb::SafetyFilter& filter, const std::vector<hjb::InputValues>& wishes,
         const std::function<bool(const Vector&)>& allowed, const Vector& lo, const Vector& hi, double duration, int count, double dt = 0.002) {
    Lost out;
    for (const Vector& start : starts(*answer, lo, hi, count))
        for (const hjb::InputValues& wish : wishes) {
            Vector z = start;
            bool said = false;
            for (double t = 0; t < duration && allowed(z); t += dt) {
                const hjb::FilterResult r = filter(z, wish);
                said = said || !r.feasible;
                move(m, z, together(r.control, answer->inputs(z).disturbance), dt);
            }
            ++out.starts;
            out.count += !allowed(z);
            out.silent += !allowed(z) && !said;
        }
    return out;
}

} // namespace

// An inverted pendulum with a weak motor. V is not more exact than half a cell, and what gets beyond its limit is lost.
HJB_TEST(the_margin_of_the_grid_keeps_an_unstable_system) {
    Model m;
    const Expr x = m.state("x"), v = m.state("v");
    m.rate(x, v);
    m.rate(v, x + m.control("u", Interval{-0.5, 0.5}));
    const auto answer = solveUntilSettled(stay(m, abs(x) - 1), {{-1.5, 1.5, 141}, {-2, 2, 141}}, 100);
    for (const double rate : {1.0, 5.0, 10.0}) {
        const auto lost = [&](const hjb::SafetyFilter& filter) {
            return fly(m, answer, filter, {{{"u", {0}}}, {{"u", {0.5}}}}, [](const Vector& z) { return std::fabs(z[0]) <= 1; }, {-1, -1.5}, {1, 1.5}, 15, 50);
        };
        const Lost n = lost(hjb::SafetyFilter({answer}, rate));
        CHECK(n.starts == 100 && n.count == 0, "rate %g: %d of %d starts leave", rate, n.count, n.starts);
        if (rate == 5) CHECK(lost(hjb::SafetyFilter({answer}, rate, 0.0)).count > 0, "with a margin of 0, some do");
    }
}

// Two limits meet at a state that can only just be held: x' = x - y, y' = u, at x = y with u = 0. The central difference mixes the slopes of both
// sides, and inputs that follow it let the state slide out slowly.
HJB_TEST(where_two_limits_meet) {
    Model m;
    const Expr x = m.state("x"), y = m.state("y");
    m.rate(x, x - y);
    m.rate(y, m.control("u", Interval{-0.5, 0.5}));
    const auto allowed = [](const Vector& z) { return z[0] >= 0 && z[0] <= 2 && z[1] >= 0; };
    hjb::SolverOptions o = solverOptions();
    o.cut = 0.25;
    const auto answer = withoutNaN(hjb::Solver(stay(m, max(max(-x, x - 2), -y)), hjb::gridFor(m, {{-0.5, 2.5, 101}, {-0.5, 3, 117}}), o).solveUntilSettled(60));
    const Lost n = fly(m, answer, hjb::SafetyFilter({answer}, 2.0, 0.08), {{{"u", {0}}}, {{"u", {0.5}}}, {{"u", {-0.5}}}}, allowed, {0, 0}, {2, 2.9}, 40, 30);
    CHECK(n.starts == 90 && n.count == 0, "%d of %d starts leave", n.count, n.starts);
    int lost = 0, count = 0;
    for (Vector z : starts(*answer, {0, 0}, {2, 2.9}, 100)) {
        ++count;
        for (double t = 0; t < 30 && allowed(z); t += 0.01) move(m, z, answer->inputs(z).control, 0.01);
        lost += !allowed(z);
    }
    CHECK(count == 100 && lost == 0, "with inputs(), %d of %d", lost, count);

    // A speed that is allowed on one side of 0 only by a little: x' = v, v' = u in a disc around the speed 0.2. The state can stay only where v = 0,
    // the bottom of a valley of V with one flat side. An input that looked a whole grid step ahead left it to the steep side.
    const DoubleIntegrator s(1);
    const auto disc = solveUntilSettled(stay(s.m, hypot(s.x, s.v - 0.2) - 1.2), {{-2.5, 2.5, 81}, {-2.5, 2.5, 81}}, 100);
    for (const double rate : {1.0, 5.0}) {
        const Lost d = fly(s.m, disc, hjb::SafetyFilter({disc}, rate), {{{"u", {1}}}, {{"u", {-1}}}}, [](const Vector& z) { return std::hypot(z[0], z[1] - 0.2) <= 1.2; }, {-1.2, -1}, {1.2, 1.4}, 30, 30);
        CHECK(d.starts == 60 && d.count == 0, "in a disc, rate %g: %d of %d", rate, d.count, d.starts);
    }
}

// Here the way between two limits is too narrow for the slope at one state: a robot that balances on two wheels can only slow down by first leaning
// back. The filter loses it, see "Staying safe" in docs/systems.md. It must say so before that.
HJB_TEST(the_filter_says_when_it_cannot_keep_a_state) {
    Model m;
    const double body = 4, length = 0.3, g = 9.81;
    const Expr v = m.state("v"), tilt = m.state("tilt"), w = m.state("w"), force = m.control("force", Interval{-25, 25}), push = m.disturbance("push", Interval{-0.5, 0.5});
    const Expr inertia = 1 + body * sin(tilt) * sin(tilt);
    m.rate(v, (force + body * sin(tilt) * (length * w * w - g * cos(tilt))) / inertia);
    m.rate(tilt, w);
    m.rate(w, (-force * cos(tilt) - body * length * w * w * sin(tilt) * cos(tilt) + (1 + body) * g * sin(tilt)) / (length * inertia) + push);
    const auto answer = solveUntilSettled(stay(m, max(abs(tilt) / 0.4, abs(v) / 1.5) - 1), {{-2, 2, 41}, {-0.5, 0.5, 41}, {-5, 5, 41}}, 15);
    const Lost n = fly(m, answer, hjb::SafetyFilter({answer}, 2.0), {{{"force", {0}}}}, [](const Vector& z) { return std::fabs(z[1]) <= 0.4 && std::fabs(z[0]) <= 1.5; }, {-1.5, -0.4, -5}, {1.5, 0.4, 5}, 4, 60);
    CHECK(n.starts == 60 && n.silent == 0, "%d of %d starts leave, %d of them without a word", n.count, n.starts, n.silent);
}
