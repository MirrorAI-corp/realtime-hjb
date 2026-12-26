// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Mirror AI, Corp.

// What an answer is used for: verdicts, inputs in closed loop, the safety filter, the audit.

#include "systems.hpp"

using namespace test;

namespace {

/// One step of the double integrator with a constant input, exactly.
void fly(double& x, double& v, double u, double dt) {
    x += v * dt + u * dt * dt / 2;
    v += u * dt;
}

/// Before a wall at x = 0: x' = v, v' = u + push, |u| <= 1.5, |push| <= 0.5. A push towards
/// the wall leaves 1 for braking, so for ever V = -x - v^2 / 2 for v > 0 (the distance left
/// after full braking), else -x.
struct Wall {
    Model m;
    std::vector<hjb::GridAxis> axes = {{-24, 1, 126}, {-3, 7, 101}};
    hjb::Problem problem = [this] {
        const Expr x = m.state("x"), v = m.state("v");
        m.rate(x, v);
        m.rate(v, m.control("u", Interval{-1.5, 1.5}) + m.disturbance("push", Interval{-0.5, 0.5}));
        return avoid(m, -x);
    }();
};

} // namespace

// Verdicts take the side of the control, whatever the sign of V means.
HJB_TEST(verdicts_take_the_side_of_the_control) {
    Model m;
    const Expr x = m.state("x");
    m.rate(x, 0.0);
    const std::vector<hjb::GridAxis> axes = {{-2, 2, 41}};
    const struct { hjb::Problem p; Verdict inside, outside; } cases[] = {
        {reach(m, abs(x) - 1), Verdict::Guaranteed, Verdict::NotGuaranteed},
        {avoid(m, abs(x) - 1), Verdict::NotGuaranteed, Verdict::Guaranteed},
        {stay(m, abs(x) - 1), Verdict::Guaranteed, Verdict::NotGuaranteed}};
    for (const auto& c : cases) {
        const auto s = solve(c.p, axes, 1.0);
        CHECK(s->verdict({0.3}) == c.inside && s->verdict({1.7}) == c.outside, "inside %s, outside %s", name(s->verdict({0.3})),
              name(s->verdict({1.7})));
        // Half a cell times the slope is 0.05; V = |x| - 1.
        CHECK(s->verdict({1.03}) == Verdict::Undecided && s->verdict({1.07}) == c.outside && s->verdict({0.93}) == c.inside,
              "undecided within half a cell of the edge");
        CHECK(s->verdict({1.2}, 0.3) == Verdict::Undecided && s->verdict({1.03}, 0.0) == c.outside, "the margin can be given");
        CHECK(s->verdict({2.5}) == Verdict::OutsideGrid && s->verdict({-2.5}, 0.0) == Verdict::OutsideGrid, "outside the grid");
        CHECK(std::fabs(s->value({0.3}).lower + 0.7) < 1e-6 && std::fabs(s->value({0.3}).upper + 0.7) < 1e-6,
              "V in the units of the formula: %.3f", s->value({0.3}).lower);
        bool no_number = false;   // outside the grid nothing is known
        try {
            const hjb::Bounds b = s->value({2.5});
            no_number = b.lower == -INFINITY && b.upper == INFINITY;
        } catch (const std::exception&) { no_number = true; }
        CHECK(no_number, "no value outside the grid");
    }
}

// A state that is known only up to a box. The small unsafe disc lies between the corners of
// the box, so looking at the corners misses it.
HJB_TEST(verdict_over_a_box_looks_inside) {
    Model m;
    const Expr x = m.state("x"), y = m.state("y");
    m.rate(x, 0.0);
    m.rate(y, 0.0);
    const auto s = solve(avoid(m, hypot(x, y) - 0.3), {{-2, 2, 41}, {-2, 2, 41}}, 1.0);
    CHECK(s->verdict({-1, -1}) == Verdict::Guaranteed && s->verdict({1, 1}) == Verdict::Guaranteed, "the corners are safe");
    CHECK(s->verdictOverBox({-1, -1}, {1, 1}) != Verdict::Guaranteed, "the box is not: %s", name(s->verdictOverBox({-1, -1}, {1, 1})));
    CHECK(s->verdictOverBox({0.6, 0.6}, {1, 1}) == Verdict::Guaranteed, "a box beside the disc is");
    CHECK(s->verdictOverBox({0.6, 0.6}, {3, 1}) != Verdict::Guaranteed, "nothing is promised for a box that leaves the grid");

    // Where the control wants V small, the least certain verdict is that of the largest V.
    Model line;
    const Expr z = line.state("z");
    line.rate(z, 0.0);
    for (const hjb::Problem& p : {reach(line, abs(z) - 1), stay(line, abs(z) - 1)}) {
        const auto r = solve(p, {{-2, 2, 41}}, 1.0);
        CHECK(r->verdictOverBox({-0.5}, {1.5}) == Verdict::NotGuaranteed && r->verdictOverBox({-0.5}, {0.5}) == Verdict::Guaranteed,
              "%s: half outside %s, inside %s", p.goal() == hjb::Goal::Reach ? "reach" : "stay", name(r->verdictOverBox({-0.5}, {1.5})),
              name(r->verdictOverBox({-0.5}, {0.5})));
    }
}

// The input of a reach problem has to follow the arrival time. V is flat wherever there is
// time to spare, and with its gradient only 3 % of these starts arrive.
HJB_TEST(the_reach_policy_arrives) {
    const DoubleIntegrator s(1);
    const double T = 6, dt = 0.01;
    const auto r = solve(reach(s.m, hypot(s.x, s.v) - 0.3), {{-4, 4, 121}, {-3, 3, 121}}, T);
    Random random(1);
    int starts = 0, arrived = 0, in_time = 0;
    while (starts < 500) {
        const double x0 = random(-3.2, 3.2), v0 = random(-2.2, 2.2);
        if (std::fabs(x0 + v0 * std::fabs(v0) / 2) > 3.7) continue;   // passes the edge of the grid even at full braking
        if (std::hypot(x0, v0) < 0.35 || r->value({x0, v0}).upper > -0.02 || r->arrival({x0, v0}) > T - 0.5) continue;
        ++starts;
        double x = x0, v = v0, t = 0;
        while (std::hypot(x, v) > 0.33 && t < T) {
            fly(x, v, r->inputs({x, v}).control.at("u")[0], dt);
            t += dt;
        }
        arrived += std::hypot(x, v) <= 0.33;
        in_time += t < r->arrival({x0, v0}) + 0.25;
    }
    CHECK(arrived == starts, "%d of %d starts arrive within the horizon", arrived, starts);
    CHECK(in_time >= 0.98 * starts, "%d of them at about the promised time", in_time);
    const hjb::BestInputs none = solve(reach(s.m, hypot(s.x, s.v) - 0.3), {{-4, 4, 41}, {-3, 3, 41}}, 0.5)->inputs({3.0, 2.5});
    CHECK(!controlClear(none) && none.control.at("u")[0] == 0, "no preference where the target is out of reach (%.2f)", none.control.at("u")[0]);
}

// Around a wall |x| <= 0.15, |y| <= 0.8 to a disc. The arrival time is infinite in the wall, so
// beside it the slope has to come from the free side. Taken across the wall it is infinite, and
// a vehicle that then has "no preference" stops there for ever: 63 of these 300 starts did.
HJB_TEST(the_reach_policy_goes_around_a_wall) {
    const Holonomic s(1);
    const auto r = solve(reach(s.m, hypot(s.x - 1.2, s.y) - 0.2).keepOut(max(abs(s.x) - 0.15, abs(s.y) - 0.8)), {{-2, 2, 81}, {-2, 2, 81}}, 6.0);
    const auto wall = [](double x, double y) { return std::fmax(std::fabs(x) - 0.15, std::fabs(y) - 0.8); };
    // Straight to the corner (-0.15, 0.8), along the wall, and straight to the disc.
    const double around = std::hypot(1.05, 0.8) + 0.3 + std::hypot(1.05, 0.8) - 0.2;
    CHECK(std::fabs(r->arrival({-1.2, 0.0}) - around) < 0.1, "from the other side: %.3f s, exact %.3f", r->arrival({-1.2, 0.0}), around);
    Random random(3);
    int starts = 0, arrived = 0;
    double deepest = 0;
    while (starts < 300) {
        double x = random(-1.8, 1.8), y = random(-1.8, 1.8);
        if (wall(x, y) < 0.02 || std::hypot(x - 1.2, y) < 0.25) continue;
        ++starts;
        for (int k = 0; k < 600 && std::hypot(x - 1.2, y) > 0.22; ++k) {
            const Vector u = r->inputs({x, y}).control.at("u");
            x += 0.01 * u[0];
            y += 0.01 * u[1];
            keepLargest(deepest, -wall(x, y));
        }
        arrived += std::hypot(x - 1.2, y) <= 0.22;
    }
    CHECK(arrived >= 0.99 * starts, "%d of %d starts arrive", arrived, starts);
    CHECK(deepest < 0.05, "at most %.3f inside the wall (cell 0.05)", deepest);
}

// With data that change over time the crossing time says when to leave at the latest, so the
// input comes from V at the remaining time. Wind 3 for one second, then none; the starts
// [-5.5, 0.5] reach |x| <= 0.5 within 2 s.
HJB_TEST(the_policy_in_a_changing_wind_arrives) {
    Model m;
    const Expr x = m.state("x"), u = m.control("u", Interval{-1, 1});
    m.rate(x, select(m.time() < 1, 3.0, 0.0) + u);
    hjb::SolverOptions o = solverOptions();
    for (int i = 0; i <= 40; ++i) o.keep.push_back(0.05 * i);
    const auto r = solve(reach(m, abs(x) - 0.5), {{-8, 4, 241}}, 2.0, o);
    int arrived = 0, starts = 0;
    for (double start = -5.35; start < 0.4; start += 0.25, ++starts) {
        double z = start, nearest = std::fabs(z);
        for (int k = 0; k < 400; ++k) {
            const double t = 0.005 * k;
            z += 0.005 * ((t < 1 ? 3.0 : 0.0) + r->inputs({z}, 2.0 - t).control.at("u")[0]);
            nearest = std::fmin(nearest, std::fabs(z));
        }
        arrived += nearest <= 0.55;
    }
    CHECK(arrived == starts, "%d of %d starts arrive", arrived, starts);
}

// An answer for 1 s, asked again and again, is no protection: V(x, 1 s) is large until the
// wall is less than 1 s away, and then braking takes longer. From 20 m away such a filter
// hits the wall at 2 to 4 m/s. So it must be refused, and also an answer that did not settle.
HJB_TEST(filter_refuses_an_answer_for_a_fixed_time) {
    const Wall w;
    const std::shared_ptr<const hjb::ValueFunction> one = solve(w.problem, w.axes, 1.0), early = solveUntilSettled(w.problem, w.axes, 1.0);
    CHECK(!one->settled() && one->horizon() == 1.0, "solve(1 s) is an answer for 1 s");
    CHECK(refused([&] { hjb::SafetyFilter f({one}, 1.0); }), "filter from solve(1 s)");
    CHECK(!early->settled(), "1 s is not enough to settle");
    CHECK(refused([&] { hjb::SafetyFilter f({early}, 1.0); }), "filter from solveUntilSettled(1 s)");
    CHECK(refused([&] { hjb::SafetyFilter f({solveUntilSettled(w.problem, w.axes, 60.0), one}, 1.0); }), "also as one of several");
    CHECK(throws<std::logic_error>([&] { one->inputs({-20.0, 0.0}); }), "no best input without the remaining time");

    // With V kept at several times it works, but every call has to say how much time is left.
    hjb::SolverOptions o = solverOptions();
    o.keep = {0, 0.25, 0.5, 0.75, 1.0};
    const std::shared_ptr<const hjb::ValueFunction> kept = solve(w.problem, w.axes, 1.0, o);
    const hjb::SafetyFilter f({kept}, 1.0);
    CHECK(throws<std::exception>([&] { f({-20.0, 0.0}, {{"u", {1.0}}}); }), "a call without the remaining time");
    const hjb::FilterResult r = f({-20.0, 0.0}, {{"u", {1.0}}}, 0.5);
    CHECK(!r.changed && r.control.at("u")[0] == 1.0, "20 m from the wall nothing is wrong with full throttle");
    CHECK(throws<std::exception>([&] { kept->inputs({-20.0, 0.0}, 2.0); }) && throws<std::exception>([&] { f({-20.0, 0.0}, {}, 2.0); }),
          "more time than was solved for");
    CHECK(throws<std::exception>([&] { one->inputs({-20.0, 0.0}, 0.5); }), "a remaining time where nothing was kept");
}

// The double integrator before a wall with r seconds left: V = -x - v r + r^2 / 2 as long as
// r < v, and along a motion dV/dt = -r (u + 1). At rate 1 this allows u <= V / r - 1. At (-3, 3):
// no limit with 0.5 s left, -0.217 with 0.9 s and -0.5 with 1 s. V at the full horizon, or a V
// whose change with the remaining time is left out, gives something else.
HJB_TEST(filter_uses_the_remaining_time) {
    const DoubleIntegrator s(1);
    const auto keeping = [&](double every) {
        hjb::SolverOptions o = solverOptions();
        for (int i = 0; every * i < 1 + 1e-9; ++i) o.keep.push_back(every * i);
        return hjb::SafetyFilter({solve(avoid(s.m, -s.x), {{-6, 1, 141}, {-1, 5, 121}}, 1.0, o)}, 1.0);
    };
    const auto allowed = [](const hjb::SafetyFilter& f, double remaining) {
        const hjb::FilterResult r = f({-3.0, 3.0}, {{"u", {1.0}}}, remaining);
        return r.feasible ? r.control.at("u")[0] : NAN;
    };
    const hjb::SafetyFilter often = keeping(0.05), seldom = keeping(0.25);
    const double half = allowed(often, 0.5), most = allowed(often, 0.9), full = allowed(often, 1.0);
    CHECK(std::fabs(half - 1) < 1e-6 && std::fabs(most + 0.217) < 0.05 && std::fabs(full + 0.5) < 0.05,
          "0.5, 0.9 and 1 s left: u <= %+.2f, %+.2f, %+.2f (exact +1.00, -0.22, -0.50)", half, most, full);
    // V kept every 0.25 s. Between two of the times the filter may brake more than needed, not less.
    const double coarse = allowed(seldom, 0.5), between = allowed(seldom, 0.9);
    CHECK(std::fabs(coarse - 1) < 1e-6 && between < -0.217 + 0.05 && between >= -1, "V kept every 0.25 s: %+.2f, %+.2f", coarse, between);
}

// Full throttle and a push towards the wall, with the settled answer: the filter stops the
// vehicle where V is the margin, 0.3 from the wall. With a high rate it brakes late and hard,
// with a low one early and gently. A filter that does not count on the push ends in the wall.
HJB_TEST(filter_stops_before_the_wall) {
    const Wall w;
    const std::shared_ptr<const hjb::Solution> v = solveUntilSettled(w.problem, w.axes, 60.0);
    CHECK(v->settled(), "settled");
    for (const double rate : {1.0, 5.0}) {
        const hjb::SafetyFilter filter({v}, rate, 0.3);
        double x = -20, speed = 0, top = 0, furthest = -20;
        for (int k = 0; k < 2000; ++k) {
            const hjb::FilterResult r = filter({x, speed}, {{"u", {1.5}}});
            fly(x, speed, r.control.at("u")[0] + 0.5, 0.01);
            keepLargest(top, speed);
            keepLargest(furthest, x);
        }
        CHECK(std::fabs(furthest + 0.3) < 0.03 && top > 3, "rate %g: stops %.3f m before the wall, top speed %.2f m/s", rate, -furthest, top);
    }
    // -x - v^2 / 2 = 20 - 0.5: no reason to interfere.
    const hjb::FilterResult far = hjb::SafetyFilter({v}, 1.0)({-20.0, 1.0}, {{"u", {0.3}}});
    CHECK(!far.changed && far.control.at("u")[0] == 0.3 && far.message.empty(), "the nominal input passes unchanged");
    // 3.3 m/s needs 5.45 m, and there are 5: lost, but braking still helps most. For 5 m/s V is at the
    // limit of a settled solve, where it has no slope: that must be reported too.
    const hjb::SafetyFilter f({v}, 1.0);
    const hjb::FilterResult late = f({-5.0, 3.3}, {{"u", {1.0}}}), too_late = f({-5.0, 5.0}, {{"u", {1.0}}});
    CHECK(!late.feasible && std::fabs(late.control.at("u")[0] + 1.5) < 1e-6 && !late.message.empty(), "too late: reported, input %+.2f",
          late.control.at("u")[0]);
    CHECK(!too_late.feasible && !too_late.message.empty(), "much too late: %s", too_late.feasible ? "called feasible" : "reported");
}

// Two halves of a wall at x = 0 with no gap, passed above y = 0 or below: x' = 1, y' = u,
// |u| <= 1. Each half alone can be passed: V = (y - x) / 2 above the first and (-y - x) / 2
// below the second one, for |y| < -x. The filter needs u >= 1 - d and u <= d - 1 at the
// distance d = -x and rate 1, so the two contradict each other for d < 1.
HJB_TEST(filter_reports_constraints_that_contradict_each_other) {
    Model m;
    const Expr x = m.state("x"), y = m.state("y"), u = m.control("u", Interval{-1, 1});
    m.rate(x, 1.0);
    m.rate(y, u);
    const std::vector<hjb::GridAxis> axes = {{-6, 2, 81}, {-6, 6, 121}};
    const std::shared_ptr<const hjb::Solution> above = solveUntilSettled(avoid(m, max(-x, y)), axes, 60);
    const std::shared_ptr<const hjb::Solution> below = solveUntilSettled(avoid(m, max(-x, -y)), axes, 60);
    CHECK(above->settled() && below->settled(), "both settled");
    const Vector near_wall = {-0.5, 0.0}, far = {-2.0, 0.0};
    CHECK(std::fabs(above->value(near_wall).lower - 0.25) < 0.03 && std::fabs(below->value(near_wall).lower - 0.25) < 0.03,
          "V = %.3f, %.3f (exact 0.25)", above->value(near_wall).lower, below->value(near_wall).lower);
    const hjb::InputValues straight = {{"u", {0.0}}};
    const hjb::FilterResult a = hjb::SafetyFilter({above}, 1.0)(near_wall, straight), b = hjb::SafetyFilter({below}, 1.0)(near_wall, straight);
    CHECK(a.feasible && b.feasible && std::fabs(a.control.at("u")[0] - 0.5) < 0.12 && std::fabs(b.control.at("u")[0] + 0.5) < 0.12,
          "each alone: %+.2f and %+.2f (exact +0.50 and -0.50)", a.control.at("u")[0], b.control.at("u")[0]);
    CHECK(a.changed && b.changed, "both change the input");
    const hjb::SafetyFilter both({above, below}, 1.0);
    const hjb::FilterResult c = both(near_wall, straight), d = both(far, straight);
    CHECK(!c.feasible && !c.message.empty(), "together at 0.5 m: %s", c.feasible ? "feasible" : "infeasible, reported");
    CHECK(d.feasible && !d.changed, "together at 2 m: straight on is fine for both");
}

// A round input: the closest allowed one keeps the part along the obstacle. x' = u, |u| <= 1,
// unsafe |x| <= 1, V = |x| - 1, so the part of u away from the obstacle must be at least
// -rate V.
HJB_TEST(filter_moves_a_round_input_as_little_as_possible) {
    const Holonomic s(1);
    const std::shared_ptr<const hjb::Solution> v = solveUntilSettled(avoid(s.m, hypot(s.x, s.y) - 1), {{-4, 4, 81}, {-4, 4, 81}}, 30);
    CHECK(v->settled(), "settled");
    const hjb::SafetyFilter filter({v}, 1.0, 0.0);
    // At (1.4, 0): wanted (-0.8, 0.6), allowed at least -0.4 in x, so (-0.4, 0.6).
    const Vector u = filter({1.4, 0.0}, {{"u", {-0.8, 0.6}}}).control.at("u");
    CHECK(std::fabs(u[0] + 0.4) < 0.02 && std::fabs(u[1] - 0.6) < 0.02, "(%.3f, %.3f), exact (-0.4, 0.6)", u[0], u[1]);
}

// Staying in a set: full throttle inside |x| <= 1, |v| <= 1.5. Here a small V is good.
HJB_TEST(filter_keeps_a_state_in_its_set) {
    const DoubleIntegrator s(1);
    const std::shared_ptr<const hjb::Solution> v =
        solveUntilSettled(stay(s.m, max(abs(s.x) - 1, abs(s.v) - 1.5)), {{-1.5, 1.5, 81}, {-2, 2, 81}}, 30);
    CHECK(v->settled(), "settled");
    for (const double wish : {1.0, -1.0}) {
        const hjb::SafetyFilter filter({v}, 2.0, 0.05);
        double x = 0, speed = 0, furthest = 0;
        for (int k = 0; k < 2000; ++k) {
            fly(x, speed, filter({x, speed}, {{"u", {wish}}}).control.at("u")[0], 0.01);
            keepLargest(furthest, std::fabs(x));
        }
        CHECK(furthest < 1 && furthest > 0.7, "always %+.0f wanted: gets to %.3f of 1", wish, furthest);
    }
}

namespace {

/// The solution of another problem, offered as the answer to `truth`, with the part `share` of
/// the control that it recommends.
class Mislabelled : public hjb::ValueFunction {
public:
    Mislabelled(hjb::Problem truth, std::shared_ptr<const hjb::Solution> s, double share = 1)
        : truth_(std::move(truth)), s_(std::move(s)), share_(share) {}
    const hjb::Problem& problem() const override { return truth_; }
    double horizon() const override { return s_->horizon(); }
    bool settled() const override { return s_->settled(); }
    hjb::Bounds value(const Vector& x) const override { return s_->value(x); }
    Verdict verdict(const Vector& x, double margin) const override { return s_->verdict(x, margin); }
    Verdict verdictOverBox(const Vector& lo, const Vector& hi, double margin) const override { return s_->verdictOverBox(lo, hi, margin); }
    Vector gradient(const Vector& x) const override { return s_->gradient(x); }
    hjb::BestInputs inputs(const Vector& x, double remaining) const override {
        hjb::BestInputs in = s_->inputs(x, remaining);
        for (auto& input : in.control) for (double& u : input.second) u *= share_;
        return in;
    }
    hjb::ArrivalKind arrivalKind() const override { return s_->arrivalKind(); }
    double arrival(const Vector& x) const override { return s_->arrival(x); }
    std::string report() const override { return s_->report(); }

private:
    hjb::Problem truth_;
    std::shared_ptr<const hjb::Solution> s_;
    double share_;
};

} // namespace

// Right answers to every kind of question pass, and the answer for a stronger control than
// there is does not: it promises an arrival that does not happen, or a stay that ends.
HJB_TEST(audit_of_reach_and_stay) {
    const DoubleIntegrator real(1), strong(2);
    const std::vector<hjb::GridAxis> axes = {{-3, 3, 81}, {-2.5, 2.5, 81}};
    const auto target = [](const DoubleIntegrator& s) { return reach(s.m, hypot(s.x, s.v) - 0.4); };
    const auto room = [](const DoubleIntegrator& s) { return stay(s.m, max(abs(s.x) - 1.5, abs(s.v) - 2)); };
    hjb::AuditOptions o;
    o.states = 400;
    o.lo = {-1.4, -1.8};
    o.hi = {1.4, 1.8};
    const hjb::AuditResult a = audit(*solve(target(real), axes, 5), o), b = audit(*solveUntilSettled(room(real), axes, 30), o);
    CHECK(a.passed() && a.guaranteed > 200, "reach: %s", a.text().c_str());
    CHECK(b.passed() && b.guaranteed > 200 && b.not_guaranteed > 10, "stay: %s", b.text().c_str());
    const hjb::AuditResult c = audit(Mislabelled(target(real), solve(target(strong), axes, 2.5), 0.5), o);
    const Mislabelled too_strong(room(real), solveUntilSettled(room(strong), axes, 30), 0.5);
    const hjb::AuditResult d = audit(too_strong, o), again = audit(too_strong, o);
    CHECK(!c.passed() && c.broken > 0.1 * c.guaranteed, "reach with half the promised control: %s", c.text().c_str());
    CHECK(!d.passed() && d.worst_break > 0.1, "stay with half the promised control: %s", d.text().c_str());
    CHECK(again.broken == d.broken && again.worst_break == d.worst_break && again.examples == d.examples, "the same seed gives the same result");
}

// The audit has to fly the problem as it is stated. For every part of a statement: the right
// answer passes, and the answer to the problem without that part is caught.
HJB_TEST(audit_flies_the_whole_statement) {
    struct Case { const char* what; hjb::Problem truth, without; std::vector<hjb::GridAxis> axes, axes_without; double time; Vector lo, hi; };
    std::vector<Case> cases;
    {
        // From the right the way to x <= 0 leads through |x - 1| <= 0.2.
        Model m;
        const Expr x = m.state("x");
        m.rate(x, m.control("u", Interval{-1, 1}));
        const std::vector<hjb::GridAxis> axes = {{-1, 3, 81}};
        cases.push_back({"an obstacle", reach(m, x).keepOut(abs(x - 1) - 0.2), reach(m, x), axes, axes, 3, {0.1}, {2.5}});
    }
    {
        // Every start in [-2.5, 0.5] passes |x| <= 0.5 in 2 s, but only those in [-2.5, -1.5] end there.
        Model m;
        const Expr x = m.state("x");
        m.rate(x, 1.0);
        const std::vector<hjb::GridAxis> axes = {{-4, 2, 121}};
        cases.push_back({"only the end counts", reach(m, abs(x) - 0.5).atTheEndOnly(), reach(m, abs(x) - 0.5), axes, axes, 2, {-3.0}, {1.0}});
    }
    {
        // Still air for a second, then a wind of 3: good starts are [-5.5, 1.5]. With the wind
        // from the start they would be [-8.5, 0.5].
        const auto wind = [](double first, double second) {
            Model m;
            const Expr x = m.state("x");
            m.rate(x, select(m.time() < 1, first, second) + m.control("u", Interval{-1, 1}));
            return reach(m, abs(x) - 0.5);
        };
        const std::vector<hjb::GridAxis> axes = {{-10, 4, 281}};
        cases.push_back({"the change of the wind", wind(0, 3), wind(3, 3), axes, axes, 2, {-8.0}, {2.5}});
    }
    {
        // A chaser at speed 1.5 behind a vehicle whose speed ends at 1: it gains up to 1 in 2 s.
        const auto chase = [](bool limited) {
            Model m;
            const Expr gap = m.state("gap"), v = m.state("v");
            m.rate(gap, v - 1.5);
            m.rate(v, m.control("u", Interval{-1, 1}));
            if (limited) m.saturate(v, 0, 1);
            return avoid(m, gap);
        };
        cases.push_back({"a top speed", chase(true), chase(false), {{-3, 4, 71}, {0, 1, 21}}, {{-3, 4, 71}, {-2, 3, 101}}, 2, {0.2, 0.0}, {3.0, 1.0}});
    }
    {
        // The answer believes in still air and recommends d = 0: only random disturbances refute it.
        const auto drift = [](double limit) {
            Model m;
            const Expr x = m.state("x");
            m.rate(x, m.disturbance("d", Interval{-limit, limit}));
            return avoid(m, x);
        };
        const std::vector<hjb::GridAxis> axes = {{-3, 4, 141}};
        cases.push_back({"a disturbance", drift(1), drift(0), axes, axes, 1, {0.1}, {3.0}});
    }
    for (const Case& c : cases) {
        hjb::SolverOptions keep = solverOptions();
        for (int i = 0; i <= 40; ++i) keep.keep.push_back(c.time * i / 40);
        hjb::AuditOptions o;
        o.states = 300;
        o.tolerance = 0.1;
        o.lo = c.lo;
        o.hi = c.hi;
        const hjb::AuditResult right = audit(*solve(c.truth, c.axes, c.time, keep), o);
        CHECK(right.passed() && right.guaranteed > 30 && right.not_guaranteed > 30 && right.too_pessimistic <= 0.05 * right.not_guaranteed,
              "%s: %s", c.what, right.text().c_str());
        const hjb::AuditResult wrong = audit(Mislabelled(c.truth, solve(c.without, c.axes_without, c.time, keep)), o);
        CHECK(!wrong.passed() && wrong.broken > 5, "    left out: %s", wrong.text().c_str());
    }
}

namespace {

/// An answer to `truth` that comes from a solution of another, wrong problem in the
/// coordinates (distance, closing speed, speed across) of two bodies in space.
class Planted : public hjb::ValueFunction {
public:
    Planted(hjb::Problem truth, std::shared_ptr<const hjb::Solution> wrong) : truth_(std::move(truth)), wrong_(std::move(wrong)) {}
    const hjb::Problem& problem() const override { return truth_; }
    double horizon() const override { return wrong_->horizon(); }
    bool settled() const override { return wrong_->settled(); }
    hjb::Bounds value(const Vector& x) const override { return wrong_->value(reduced(x)); }
    Verdict verdict(const Vector& x, double margin) const override { return wrong_->verdict(reduced(x), margin); }
    Verdict verdictOverBox(const Vector&, const Vector&, double) const override { return Verdict::Undecided; }
    Vector gradient(const Vector& x) const override {
        double e[3], f[3];
        const Vector q = wrong_->gradient(reduced(x, e, f));
        return lift(x, q, e, f);
    }
    hjb::BestInputs inputs(const Vector& x, double remaining) const override {
        // The acceleration of a player only changes the speeds: it goes along dV/dv.
        double e[3], f[3];
        const hjb::BestInputs in = wrong_->inputs(reduced(x, e, f), remaining);
        Vector n = in.control.empty() ? in.disturbance.at("w") : in.control.at("w");
        const double size = std::hypot(n[0], n[1]), sign = in.control.empty() ? -1 : 1;
        if (size > 0) n = {sign * n[0] / size, sign * n[1] / size};
        else n = {1, 0};
        hjb::BestInputs out;
        out.control["u"] = out.disturbance["d"] = Vector(3);
        for (int i = 0; i < 3; ++i) {
            out.control["u"][i] = 1.5 * (n[0] * e[i] + n[1] * f[i]);
            out.disturbance["d"][i] = 0.5 * (n[0] * e[i] + n[1] * f[i]);
        }
        return out;
    }
    hjb::ArrivalKind arrivalKind() const override { return hjb::ArrivalKind::None; }
    double arrival(const Vector&) const override { return INFINITY; }
    std::string report() const override { return "planted"; }

private:
    static Vector reduced(const Vector& x, double e[3] = nullptr, double f[3] = nullptr) {
        double r = 0, a = 0, b = 0, buffer[6];
        if (!e) { e = buffer; f = buffer + 3; }
        for (int i = 0; i < 3; ++i) r += (x[i] - x[6 + i]) * (x[i] - x[6 + i]);
        r = std::sqrt(r);
        for (int i = 0; i < 3; ++i) e[i] = (x[i] - x[6 + i]) / r;
        for (int i = 0; i < 3; ++i) a += e[i] * (x[3 + i] - x[9 + i]);
        for (int i = 0; i < 3; ++i) { f[i] = x[3 + i] - x[9 + i] - a * e[i]; b += f[i] * f[i]; }
        b = std::sqrt(b);
        for (int i = 0; i < 3; ++i) f[i] /= std::fmax(b, 1e-12);
        return {r, a, b};
    }
    static Vector lift(const Vector& x, const Vector& q, const double e[3], const double f[3]) {
        const Vector z = reduced(x);
        Vector p(12);
        for (int i = 0; i < 3; ++i) {
            p[3 + i] = q[1] * e[i] + q[2] * f[i];
            p[i] = q[0] * e[i] + (q[1] * z[2] - q[2] * z[1]) / z[0] * f[i];
            p[6 + i] = -p[i];
            p[9 + i] = -p[3 + i];
        }
        return p;
    }
    hjb::Problem truth_;
    std::shared_ptr<const hjb::Solution> wrong_;
};

} // namespace

// The audit flies the 12-state model of two bodies in space (|a| <= 1.5 for the control and
// 0.5 for the other one, unsafe closer than 1) against an answer from three states. The
// right answer passes. Four planted mistakes in the reduced equations are caught, three of
// them only by states that do much better than promised.
HJB_TEST(audit_passes_the_right_answer_and_finds_planted_mistakes) {
    TwoBodies full;
    full.round();
    full.drive({0.0, 0.0, 0.0}, 0, 0);
    const hjb::Problem truth = avoid(full.m, full.distance() - 1);

    const double T = 2;
    hjb::SolverOptions o = solverOptions();
    for (int i = 0; i <= 10; ++i) o.keep.push_back(T * i / 10);
    // r' = a, a' = b^2 / r + u1, b' = -a b / r + u2, |u| <= 1.5 - 0.5. The axis of b runs through
    // 0, because V is even in b, and the axis of r begins inside the unsafe set.
    const auto planted = [&](double turn, double coupling, double authority) {
        Model m;
        const Expr r = m.state("r"), a = m.state("a"), b = m.state("b");
        const auto w = authority > 0 ? m.control("w", Ball{2, authority}) : m.disturbance("w", Ball{2, -authority});
        m.rate(r, a);
        m.rate(a, turn * b * b / r + w[0]);
        m.rate(b, -coupling * a * b / r + w[1]);
        return solve(avoid(m, r - 1), {{0.8, 8, 31}, {-4, 3, 29}, {-3, 3, 25}}, T, o);
    };
    hjb::AuditOptions options;
    options.states = 500;
    options.time_step = 0.02;
    options.tolerance = 0.2;   // a cell is 0.24 in r
    // On a course towards each other, mostly with a miss distance around the limit.
    options.lo = {-0.2, -0.2, -0.2, 0.0, -0.3, -0.3, 1.4, -1.0, -1.0, -2.5, -1.5, -0.5};
    options.hi = {0.2, 0.2, 0.2, 1.0, 0.3, 0.3, 4.0, 1.0, 1.0, -0.5, 1.5, 0.5};

    const hjb::AuditResult right = audit(Planted(truth, planted(1, 1, 1.0)), options);
    // Where the best thrust switches, an input from the last kept time can miss by a little more
    // than the tolerance: 1 of 20000 starts in 100 other sequences of random states.
    CHECK(right.broken <= 0.01 * right.guaranteed && right.states > 450 && right.guaranteed > 300, "right answer: %s", right.text().c_str());
    CHECK(right.too_pessimistic <= 1 && right.not_guaranteed > 8, "%d of %d did better than promised",
          right.too_pessimistic, right.not_guaranteed);

    // With "turning pushes inwards", r'' <= 1 in the wrong model and r'' >= 1 at full thrust in
    // the right one. A state that is safe in the wrong one is therefore safe, and no promise breaks.
    const struct { const char* what; double turn, coupling, authority; bool breaks; } mistakes[] = {
        {"turning pushes inwards", -1, 1, 1.0, false},
        {"coupling forgotten", 1, 0, 1.0, false},
        {"other body forgotten", 1, 1, 1.5, true},
        {"players exchanged", 1, 1, -1.0, false}};
    for (const auto& c : mistakes) {
        const hjb::AuditResult r = audit(Planted(truth, planted(c.turn, c.coupling, c.authority)), options);
        if (c.breaks)
            CHECK(!r.passed() && r.broken > 0.1 * r.guaranteed && r.worst_break > 0.3 && !r.examples.empty() && r.examples[0].size() == 12, "%s: %s", c.what, r.text().c_str());
        else
            CHECK(!r.passed() && r.too_pessimistic > 0.05 * r.not_guaranteed, "%s: %s", c.what, r.text().c_str());
    }
}

// A position that has to stay close to 0 against pushes of 0.6. At rest in the middle, both directions are equally good for the
// disturbance. It has to choose one, or a simulation against it says that nothing happens: V = 0.33 is what it can do.
HJB_TEST(the_disturbance_chooses_a_side_too) {
    Model m;
    const Expr x = m.state("x"), v = m.state("v");
    m.rate(x, v + m.disturbance("d", Interval{-0.6, 0.6}));
    m.rate(v, m.control("u", Interval{-1, 1}));
    hjb::SolverOptions options = solverOptions();
    for (int k = 0; k <= 20; ++k) options.keep.push_back(0.1 * k);
    const auto answer = solve(worst(m, abs(x)), {{-1.5, 1.5, 61}, {-1.5, 1.5, 61}}, 2, options);
    const double promised = answer->value({0, 0}).upper;
    const hjb::BestInputs first = answer->inputs({0, 0}, 2);
    CHECK(std::fabs(first.disturbance.at("d")[0]) > 0.59, "it pushes with %g", first.disturbance.at("d")[0]);
    Vector state = {0, 0};
    double largest = 0;
    for (int k = 0; k < 200; ++k) {
        const hjb::BestInputs best = answer->inputs(state, 2 - 0.01 * k);
        hjb::InputValues both = best.control;
        both.insert(best.disturbance.begin(), best.disturbance.end());
        const Vector rate = m.rates(state, both);
        for (int i = 0; i < 2; ++i) state[i] += 0.01 * rate[i];
        largest = std::max(largest, std::fabs(state[0]));
    }
    CHECK(largest > 0.85 * promised && largest < 1.1 * promised, "the error gets as large as %.3f, V says %.3f", largest, promised);
}
