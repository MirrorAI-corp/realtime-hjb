// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Mirror AI, Corp.

// What the control cannot stop must happen, also where a ridge of V or the edge of the grid hides it from a scheme of high order. All
// bounds here are exact and hold for every control: no state beyond them may be guaranteed.

#include "general.hpp"

using namespace test;
using hjb::AccuracyLevel;

namespace {

/// Moves back and forth along one direction with |u| <= 1. A wind blows across, which it cannot stop.
struct Rail {
    Model m;
    Expr x = m.state("x"), y = m.state("y");
    double c, s, wind;
    Rail(double degrees, double wind_) : c(std::cos(degrees * M_PI / 180)), s(std::sin(degrees * M_PI / 180)), wind(wind_) {
        const Expr u = m.control("u", Interval{-1, 1});
        m.rate(x, c * u - s * wind);
        m.rate(y, s * u + c * wind);
    }
    double across(double px, double py) const { return c * py - s * px; }
};

struct Count { int guaranteed = 0, wrong = 0; };
/// The guaranteed states of a box, and those of them that are lost for certain.
template <typename Lost>
Count count(const hjb::ValueFunction& answer, Vector lo, Vector hi, Lost&& lost) {
    Random random(3);
    Count n;
    for (int k = 0; k < 6000; ++k) {
        Vector z;
        for (std::size_t i = 0; i < lo.size(); ++i) z.push_back(random(lo[i], hi[i]));
        if (answer.verdict(z) != Verdict::Guaranteed) continue;
        ++n.guaranteed;
        n.wrong += lost(z);
    }
    return n;
}

} // namespace

// A vehicle must keep at least the speed 0.3 or 0.05 and at most 1 - x, which falls to 0 at a wall. So it gets there, whatever it does.
// Without a rule for ridges, V stood still along the line where the two limits meet, and 2237 of 2505 guaranteed states were lost.
HJB_TEST(a_least_speed_towards_a_wall) {
    for (const double least : {0.3, 0.05}) {
        Model m;
        const Expr x = m.state("x"), v = m.state("v");
        m.rate(x, v);
        m.rate(v, m.control("u", Interval{-1, 1}));
        hjb::Solver solver(stay(m, max(x + v - 1, least - v)), hjb::gridFor(m, {{-3, 2, 61}, {-1, 3, 61}}), solverOptions());
        for (const double T : {4.0, 10.0}) {
            const auto r = withoutNaN(solver.solve(T));
            const Count n = count(*r, {-3, 0}, {2, 3}, [&](const Vector& z) { return z[0] + least * T > 1 - least; });
            int possible = 0;   // the vehicle keeps the least speed from here on
            Random random(3);
            for (int k = 0; k < 6000; ++k) {
                const double px = random(-3, 2), pv = random(0, 3);
                possible += pv >= least && px + pv <= 1 && px + (pv * pv - least * least) / 2 + least * (T - (pv - least)) <= 1 - least;
            }
            // What can stay for 10 s at the speed 0.3 has the width of three grid steps.
            CHECK(n.wrong == 0 && (least * T > 2 || n.guaranteed > 0.7 * possible), "least speed %g, %g s: %d of %d guaranteed states are lost, at least %d can stay", least, T, n.wrong, n.guaranteed, possible);
        }
        const auto r = solver.solveUntilSettled(400);
        const Count n = count(*r, {-3, 0}, {2, 3}, [](const Vector&) { return true; });
        CHECK(n.guaranteed == 0 || !r->settled(), "least speed %g: %d states stay for ever, exact 0", least, n.guaranteed);
    }
}

// The wind carries everything out of a box in the end. Without the rule, 1529 of 2302 guaranteed states were lost, by up to 23 grid steps.
HJB_TEST(a_slow_wind_across_a_box) {
    for (const double degrees : {30.0, 45.0, 110.0}) {
        for (const double wind : {0.1, 0.03}) {
            const Rail rail(degrees, wind);
            const double half = std::fabs(rail.c) + std::fabs(rail.s), T = 1.2 * half / wind;   // of the box, across the rail
            const Expr box = max(abs(rail.x), abs(rail.y)) - 1;
            for (const bool allowed : {true, false}) {
                const auto r = solve(allowed ? stay(rail.m, box) : avoid(rail.m, -box), {{-2, 2, 61}, {-2, 2, 61}}, T);
                const Count n = count(*r, {-1, -1}, {1, 1}, [&](const Vector& z) { return rail.across(z[0], z[1]) + wind * T > half; });
                CHECK(n.wrong == 0 && n.guaranteed > 600, "%g degrees, wind %g, %s: %d of %d guaranteed states are lost", degrees, wind, allowed ? "stay" : "avoid", n.wrong, n.guaranteed);
            }
        }
    }
}

// An inverted pendulum on a cart, v' = u, tilt' = w, w' = tilt - u. For s = v + tilt + w, s' = s - v whatever u is, so a state with
// |s| > 1 is lost. Where a settled solve cuts V off, the scheme made 3838 of 41549 of them safe.
HJB_TEST(what_no_input_can_save_when_v_is_cut_off) {
    Model m;
    const Expr v = m.state("v"), tilt = m.state("tilt"), w = m.state("w"), u = m.control("u", Interval{-10, 10});
    m.rate(v, u);
    m.rate(tilt, w);
    m.rate(w, tilt - u);
    const auto r = solveUntilSettled(stay(m, max(abs(v), abs(tilt)) - 1), {{-1.5, 1.5, 41}, {-1.5, 1.5, 41}, {-3, 3, 41}}, 15);
    const Count n = count(*r, {-1, -1, -2.4}, {1, 1, 2.4}, [](const Vector& z) { return std::fabs(z[0] + z[1] + z[2]) > 1.02; });
    CHECK(n.wrong == 0 && n.guaranteed > 1500, "%d of %d guaranteed states are lost", n.wrong, n.guaranteed);
}

// Only the lines that cross the target reach it. After two or three ways across the grid, what lies beyond its edge acted as a target, and
// every state was guaranteed.
HJB_TEST(nothing_is_reached_over_the_edge_of_the_grid) {
    for (const double degrees : {15.0, 30.0, 45.0}) {
        for (const double wind : {0.0, 0.1}) {
            const Rail rail(degrees, wind);
            for (const bool at_the_end : {false, true}) {
                for (const AccuracyLevel level : {AccuracyLevel::VeryHigh, AccuracyLevel::Low}) {
                    hjb::Problem p = reach(rail.m, hypot(rail.x, rail.y) - 0.6);
                    if (at_the_end) p.atTheEndOnly();
                    hjb::SolverOptions o = solverOptions();
                    o.accuracy = level;
                    const double T = at_the_end ? 6 : 40;   // the way across is 4. At the end, errors come in over the edge from 8 s on, by 1.3 grid steps
                    const auto r = solve(p, {{-2, 2, 61}, {-2, 2, 61}}, T, o);
                    const Count n = count(*r, {-2, -2}, {2, 2}, [&](const Vector& z) {
                        const double from = rail.across(z[0], z[1]), to = from + wind * T;
                        return at_the_end ? std::fabs(to) > 0.6 : from > 0.6 || to < -0.6;
                    });
                    CHECK(n.wrong == 0 && n.guaranteed > (level == AccuracyLevel::Low ? 500 : 1200), "%g degrees, wind %g, %s, %s: %d of %d guaranteed states are lost", degrees, wind,
                          at_the_end ? "at the end" : "on the way", level == AccuracyLevel::Low ? "first order" : "fifth order", n.wrong, n.guaranteed);
                }
            }
        }
    }
}

// Below the surface of the sea, a current grows with the depth z, and with 1 m/s in all directions together one cannot get farther than
// that. The solver knows no formula above the surface, z < 0. If it took V to go on getting better there, states up to 527 m too
// far away reached the target at the surface, and up to 213 m too close to a danger got away.
HJB_TEST(no_gain_beyond_the_surface) {
    for (const bool vector : {true, false}) {
        for (const bool reaches : {true, false}) {
            Model m;
            const Expr x = m.state("x"), z = m.state("z");
            const std::vector<Expr> u = vector ? m.control("u", Ball{2, 1.0}) : std::vector<Expr>{m.control("ahead", Interval{-1, 1}), m.control("dive", Interval{-1, 1})};
            m.rate(x, reaches ? u[0] - 0.01 * max(z, 0.0) : u[0] + 1.2 + 0.01 * max(z, 0.0));
            m.rate(z, 0.2 * u[1]);
            const double T = reaches ? 3600 : 1800, limit = reaches ? -100 - T : -0.2 * T;
            const auto r = reaches ? solve(reach(m, max(abs(x) / 100, z / 10) - 1), {{-5000, 500, 221}, {0, 100, 51}}, T)
                                   : solve(avoid(m, -x), {{-2500, 200, 109}, {0, 100, 51}}, T);
            const Count n = count(*r, {reaches ? -5000.0 : -2500.0, 0}, {0, 100}, [&](const Vector& q) { return reaches ? q[0] < limit : q[0] > limit; });
            CHECK(n.wrong == 0 && n.guaranteed > 2000, "%s, %s: %d of %d guaranteed states are lost", vector ? "one input with a length" : "two inputs", reaches ? "reach" : "avoid", n.wrong, n.guaranteed);
        }
    }
}
