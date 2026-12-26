// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Mirror AI, Corp.

// Sets that are solved part by part, from the solves to the answer: what is known from both sides, obstacles, filters and
// what happens when the advice is followed.

#include "systems.hpp"

#include <array>

using namespace test;
using hjb::Plan;
using hjb::Problem;
using hjb::Relation;

namespace {

constexpr double kInf = std::numeric_limits<double>::infinity();

/// Speed 1, turn rate at most 1, in a wind along one axis or none.
struct Vehicle {
    Model m;
    Expr x = m.state("x"), y = m.state("y"), h = m.angle("h");
    explicit Vehicle(double wind = 0) {
        const Expr gust = wind > 0 ? m.disturbance("gust", Interval{-wind, wind}) : Expr(0.0);
        m.rate(x, cos(h) + gust);
        m.rate(y, sin(h) + gust);
        m.rate(h, m.control("turn", Interval{-1, 1}));
    }
    Expr box(double half) const { return max(abs(x) - half, abs(y) - half); }
};

/// Position and speed along several axes, with an acceleration of their own of at most 1 and a disturbance.
struct Axes {
    Model m;
    std::vector<Expr> p, v;
    explicit Axes(int n, double disturbance = 0.3) {
        for (int i = 0; i < n; ++i) {
            const std::string k = std::to_string(i + 1);
            p.push_back(m.state("p" + k));
            v.push_back(m.state("v" + k));
            m.rate(p.back(), v.back());
            m.rate(v.back(), m.control("u" + k, Interval{-1, 1}) + m.disturbance("d" + k, Interval{-disturbance, disturbance}));
        }
    }
};

std::vector<hjb::Grid> gridsFor(const Plan& p, const std::vector<hjb::GridAxis>& axes) {
    std::vector<hjb::Grid> out;
    for (const hjb::Leaf& l : p.leaves()) out.push_back(hjb::gridFor(l.problem().model(), axes));
    return out;
}


/// The message of the exception that fn throws, or "" if it does not.
template <typename Fn>
std::string refusal(Fn&& fn) {
    try { fn(); } catch (const std::exception& e) { return e.what(); }
    return "";
}

} // namespace

// With V kept at several times, the values for single moments bound V from above, and most states that the lower bound leaves open
// are known to be lost. All of it against a solve of the whole.
HJB_TEST(both_bounds_of_a_box_to_avoid) {
    const Vehicle s;
    const Problem p = avoid(s.m, s.box(0.5));
    const Plan plan = decompose(p);
    const std::vector<hjb::Grid> grids = gridsFor(plan, {{-2, 2, 81}, {0, 2 * M_PI, 72}});
    hjb::SolverOptions options = solverOptions();
    const auto lower_only = plan.solve(grids, 1.0, options);
    for (int k = 0; k <= 10; ++k) options.keep.push_back(0.1 * k);
    const auto both = plan.solve(grids, 1.0, options);
    const auto whole = solve(p, {{-2, 2, 61}, {-2, 2, 61}, {0, 2 * M_PI, 48}}, 1.0);
    Random random(31);
    double below = 0, crossed = 0, moved = 0;
    int wrong = 0, open = 0, open_before = 0, lost = 0;
    for (int k = 0; k < 4000; ++k) {
        const Vector x = {random(-1.6, 1.6), random(-1.6, 1.6), random(0, 2 * M_PI)};
        const hjb::Bounds b = both->value(x);
        const double v = whole->value(x).lower;
        keepLargest(below, v - b.upper);
        keepLargest(crossed, b.lower - b.upper);
        const Verdict verdict = both->verdict(x), truth = whole->verdict(x);
        wrong += (verdict == Verdict::NotGuaranteed && truth == Verdict::Guaranteed) || (verdict == Verdict::Guaranteed && truth == Verdict::NotGuaranteed);
        lost += truth == Verdict::NotGuaranteed;
        open += truth == Verdict::NotGuaranteed && verdict == Verdict::Undecided;
        open_before += truth == Verdict::NotGuaranteed && lower_only->verdict(x) == Verdict::Undecided;
        keepLargest(moved, std::fabs(lower_only->value(x).lower - b.lower));
    }
    CHECK(below < 0.05 && crossed <= 0, "V is above the upper bound by at most %.3f (cell 0.067)", below);
    CHECK(wrong == 0, "%d opposite verdicts", wrong);
    CHECK(moved < 0.01, "the lower bound differs by %.4f with other steps in time", moved);
    CHECK(open < 0.05 * lost && open_before > 0.2 * lost, "of %d lost states, %d stay open, and %d without the upper bound", lost, open, open_before);
    CHECK(contains(both->report(), "The upper bound comes from the least of the values for single moments, up to 1 s") && !contains(lower_only->report(), "single moments") &&
              contains(lower_only->report(), "SolverOptions::keep") && !contains(both->report(), "SolverOptions::keep"), "the report");

    // Settled, the bound for a limited time still holds.
    const auto settled = plan.solveUntilSettled(grids, 30, options);
    CHECK(settled->settled() && settled->verdict({-1.2, 0, 0}) == Verdict::NotGuaranteed && settled->verdict({-1.9, 1.9, M_PI / 2}) == Verdict::Guaranteed, "without a time limit");
    // One time is enough, because V is the set itself with no time to go.
    options.keep = {0.5};
    const auto one = plan.solve(grids, 1.0, options);
    CHECK(one->verdict({-0.7, 0, 0}) == Verdict::NotGuaranteed && one->value({-0.7, 0, 0}).upper < -0.1, "one kept time: V <= %.3f", one->value({-0.7, 0, 0}).upper);
    options.keep = {0.0, 0.5, 1.0};

    // A gust that acts on both parts, or a box that moves, leaves the lower bound only.
    const Vehicle windy(0.2);
    const Plan gust = decompose(avoid(windy.m, windy.box(0.5)));
    const auto coarse = gridsFor(gust, {{-2, 2, 41}, {0, 2 * M_PI, 36}});
    CHECK(gust.relation() == Relation::Lower && !contains(gust.solve(coarse, 1.0, options)->report(), "single moments"), "a common gust");
    CHECK(!contains(decompose(avoid(s.m, s.box(0.5) - 0.1 * s.m.time())).solve(coarse, 1.0, options)->report(), "single moments"), "a box that grows");

    // Two states that drift into a box and are there after 1.2 s at the earliest. What is kept for later than the horizon does not count.
    Model m;
    const Expr x = m.state("x"), y = m.state("y");
    m.rate(x, -1.0 + 0.2 * m.control("ux", Interval{-1, 1}));
    m.rate(y, -1.0 + 0.2 * m.control("uy", Interval{-1, 1}));
    const Plan drift = decompose(avoid(m, max(abs(x) - 1, abs(y) - 1)));
    const auto wide = gridsFor(drift, {{-4, 4, 81}});
    for (const Vector& keep : {Vector{0, 0.5, 1}, Vector{0, 0.5, 1, 1.5, 2}}) {
        options.keep = keep;
        const auto v = drift.solve(wide, 1.0, options);
        CHECK(v->verdict({2.5, 2.5}) == Verdict::Guaranteed && std::fabs(v->value({2.5, 2.5}).lower - 0.7) < 0.03, "kept until %g s: V >= %.2f (exact 0.7)", keep.back(), v->value({2.5, 2.5}).lower);
    }
    // An exact combination has nothing to gain from a second solve.
    const Plan exact = decompose(avoid(m, min(abs(x) - 1, abs(y) - 1)));
    CHECK(exact.relation() == Relation::Exact && !contains(exact.solve(wide, 1.0, options)->report(), "single moments"), "a union");
}

// To be in a box at the end without touching the walls of a room: every axis sees its own walls. x' = u, two states, so that
// the whole can be solved as well.
HJB_TEST(walls_of_their_own) {
    Model m;
    const Expr x = m.state("x"), y = m.state("y");
    m.rate(x, 0.5 + m.control("ux", Interval{-1, 1}) + m.disturbance("dx", Interval{-0.2, 0.2}));
    m.rate(y, m.control("uy", Interval{-1, 1}) + m.disturbance("dy", Interval{-0.6, 0.6}));
    Problem p = reach(m, max(abs(x) - 0.3, abs(y - 0.5) - 0.3));
    p.keepOut(min(1.2 - x, 1.4 - y)).keepOut(min(x + 1.6, y + 1.5)).atTheEndOnly();
    const Plan plan = decompose(p);
    CHECK(plan.relation() == Relation::Exact && plan.leaves().size() == 2 && plan.leaves()[0].problem().model().dim() == 1, "one state each");
    const auto parts = plan.solve(gridsFor(plan, {{-2, 2, 161}}), 1.0, solverOptions());
    const auto whole = solve(p, {{-2, 2, 81}, {-2, 2, 81}}, 1.0);
    Random random(32);
    int wrong = 0, reached = 0, lost = 0;
    for (int k = 0; k < 4000; ++k) {
        const Vector s = {random(-1.9, 1.9), random(-1.9, 1.9)};
        const Verdict a = parts->verdict(s), b = whole->verdict(s);
        reached += a == Verdict::Guaranteed;
        lost += a == Verdict::NotGuaranteed;
        wrong += (a == Verdict::Guaranteed && b == Verdict::NotGuaranteed) || (a == Verdict::NotGuaranteed && b == Verdict::Guaranteed);
    }
    CHECK(wrong == 0 && reached > 300 && lost > 1000, "%d states reach it, %d do not, %d opposite verdicts", reached, lost, wrong);
}

// Stay in a room with two axes, for ever. Exact, because every axis has a control of its own, and both are one question.
HJB_TEST(a_room_of_two_axes) {
    const Axes s(2);
    const Plan plan = decompose(stay(s.m, max(max(-1 - s.p[0], s.p[0] - 1), max(-1 - s.p[1], s.p[1] - 1))));
    CHECK(plan.relation() == Relation::Exact && plan.leaves().size() == 2, "two parts");
    const std::vector<hjb::Grid> grids = gridsFor(plan, {{-1.6, 1.6, 65}, {-2, 2, 65}});
    const auto v = plan.solveUntilSettled(grids, 60, solverOptions());
    CHECK(v->settled() && contains(v->report(), "one solve answered both, with 'p2' for 'p1', 'v2' for 'v1'"), "settled, with one solve");
    const auto on_two_grids = plan.solve({grids[0], hjb::gridFor(plan.leaves()[1].problem().model(), {{-1.6, 1.6, 33}, {-2, 2, 33}})}, 0.1, solverOptions());
    CHECK(!contains(on_two_grids->report(), "one solve"), "but two on different grids");
    std::vector<hjb::Grid> other_edge = grids;
    other_edge[1].bdry[0] = hjb::BoundaryType::Extrapolate;
    CHECK(!contains(plan.solve(other_edge, 0.1, solverOptions())->report(), "one solve"), "or with another rule at the edge");
    // To stop at the wall with 0.7 against the disturbance, the speed is at most sqrt(1.4 distance).
    int wrong = 0, inside = 0;
    Random random(33);
    const auto room = [](double p, double speed) { return std::min(speed > 0 ? 1 - p - speed * speed / 1.4 : 1 - p, speed < 0 ? 1 + p - speed * speed / 1.4 : 1 + p); };
    for (int k = 0; k < 4000; ++k) {
        const Vector x = {random(-1.5, 1.5), random(-1.8, 1.8), random(-1.5, 1.5), random(-1.8, 1.8)};
        const double exact = std::min(room(x[0], x[1]), room(x[2], x[3]));
        const Verdict verdict = v->verdict(x);
        inside += verdict == Verdict::Guaranteed;
        wrong += (verdict == Verdict::Guaranteed && exact < 0) || (verdict == Verdict::NotGuaranteed && exact > 0);
    }
    CHECK(wrong == 0 && inside > 200, "%d states can stay, %d verdicts are wrong", inside, wrong);

    // Both axes run for the walls at full throttle, and the disturbance pushes too. They come to them at the same time, and the
    // filter has to brake both at once. An input that does it always exists.
    for (const double margin : {0.0, 0.05})
        for (const double dt : {0.01, 0.02}) {
            const hjb::SafetyFilter filter({v}, 2.0, margin);
            double farthest = 0;
            int changed = 0, infeasible = 0, runs = 0;
            while (runs < 40) {
                const double p = random(-0.8, 0.8), speed = random(-0.6, 0.6);
                Vector x = {p, speed, runs % 2 ? p : random(-0.8, 0.8), runs % 2 ? speed : random(-0.6, 0.6)};
                if (v->verdict(x) != Verdict::Guaranteed || v->value(x).upper > -margin) continue;
                ++runs;
                const Vector push = {random(-1, 1) > 0 ? 1.0 : -1.0, random(-1, 1) > 0 ? 1.0 : -1.0};
                for (int step = 0; step < int(6 / dt); ++step) {
                    const hjb::FilterResult r = filter(x, {{"u1", {push[0]}}, {"u2", {push[1]}}});
                    changed += r.changed;
                    infeasible += !r.feasible;
                    for (std::size_t i = 0; i < 2; ++i) {
                        const double rate = r.control.at("u" + std::to_string(i + 1))[0] + 0.3 * push[i];
                        x[2 * i] += dt * x[2 * i + 1] + 0.5 * dt * dt * rate;
                        x[2 * i + 1] += dt * rate;
                        farthest = std::max(farthest, std::fabs(x[2 * i]));
                    }
                }
            }
            CHECK(farthest < 1 - margin + 0.003 && farthest > 0.9 - margin && infeasible == 0 && changed > 1000, "margin %g, %g s: they come to %.4f of 1, %d steps changed, %d without a safe input",
                  margin, dt, farthest, changed, infeasible);
        }
}

// The advice of a combination, followed in the model itself.
HJB_TEST(audits_of_combined_answers) {
    hjb::AuditOptions options;
    options.states = 600;
    const auto check = [&](const char* what, const hjb::ValueFunction& v, const Vector& lo, const Vector& hi, int guaranteed) {
        options.lo = lo;
        options.hi = hi;
        const hjb::AuditResult r = audit(v, options);
        CHECK(r.passed() && r.guaranteed > guaranteed && r.too_pessimistic <= 0.05 * r.not_guaranteed, "%s: %s", what, r.text().c_str());
    };
    const Axes s(2);
    const Vector lo = {-1.5, -1.5, -1.5, -1.5}, hi = {1.5, 1.5, 1.5, 1.5};
    const auto grids = [&](const Plan& p) { return gridsFor(p, {{-4, 4, 81}, {-3, 3, 61}}); };
    const Expr edge0 = abs(s.p[0]) - 0.4, edge1 = abs(s.p[1]) - 0.4;
    {
        const Plan plan = decompose(reach(s.m, min(edge0, edge1)));
        check("reach one of two strips", *plan.solve(grids(plan), 1.0, solverOptions()), lo, hi, 100);
    }
    {
        const Plan plan = decompose(avoid(s.m, min(edge0, edge1)));
        hjb::SolverOptions kept = solverOptions();
        for (int k = 0; k <= 20; ++k) kept.keep.push_back(0.05 * k);
        check("avoid both", *plan.solve(grids(plan), 1.0, kept), lo, hi, 30);
    }
    {
        const Plan plan = decompose(avoid(s.m, max(edge0, edge1)));
        hjb::SolverOptions kept = solverOptions();
        for (int k = 0; k <= 20; ++k) kept.keep.push_back(0.05 * k);
        check("avoid where they cross", *plan.solve(grids(plan), 1.0, kept), lo, hi, 100);
    }
    {
        const Plan plan = decompose(reach(s.m, max(edge0, edge1)).atTheEndOnly());
        hjb::SolverOptions kept = solverOptions();
        for (int k = 0; k <= 20; ++k) kept.keep.push_back(0.05 * k);
        check("be where they cross at the end", *plan.solve(grids(plan), 1.0, kept), lo, hi, 30);
    }
    {
        // A state from which one axis leaves its grid can still reach the strip of the other.
        const Plan plan = decompose(reach(s.m, min(edge0, edge1)));
        const auto v = plan.solve({hjb::gridFor(plan.leaves()[0].problem().model(), {{-4, 4, 81}, {-3, 3, 61}}), hjb::gridFor(plan.leaves()[1].problem().model(), {{-1, 1, 41}, {-1, 1, 41}})}, 1.0, solverOptions());
        check("one of them on a smaller grid", *v, lo, hi, 100);
        const Vector x = {0.6, -0.5, 1.4, 1.4};
        CHECK(v->verdict(x) == Verdict::Guaranteed && v->arrival(x) < 0.5 && v->inputs(x).control.at("u1")[0] == -1, "reached after %.2f s", v->arrival(x));
    }
    {
        // One wind blows on both axes, along one and against the other. Each part expects the worst, so arrival() is only the latest time.
        Model m;
        const Expr x = m.state("x"), y = m.state("y"), wind = m.disturbance("wind", Interval{-0.5, 0.5});
        m.rate(x, m.control("ux", Interval{-1, 1}) + wind);
        m.rate(y, m.control("uy", Interval{-1, 1}) - wind);
        const Problem p = reach(m, min(x, y));
        const Plan plan = decompose(p);
        const auto v = plan.solve(gridsFor(plan, {{-2, 4, 121}}), 4.0, solverOptions());
        const auto whole = solve(p, {{-2, 4, 61}, {-2, 4, 61}}, 4.0);
        CHECK(std::fabs(v->arrival({1, 1}) - 2) < 0.03 && std::fabs(whole->arrival({1, 1}) - 1) < 0.05 && contains(v->report(), "arrival times are the latest ones"), "after %.2f s at the latest, and %.2f s in fact",
              v->arrival({1, 1}), whole->arrival({1, 1}));
        check("a wind for both", *v, {-1, -1}, {3, 3}, 500);
    }
}

// A filter keeps a vehicle out of a box, by a lower bound that changes from one part to the other on the way: it can pass in
// front of the box and then behind it.
HJB_TEST(a_filter_around_a_box) {
    const Vehicle s;
    const Plan plan = decompose(avoid(s.m, s.box(0.5)));
    const auto v = plan.solveUntilSettled(gridsFor(plan, {{-9, 9, 181}, {0, 2 * M_PI, 48}}), 60, solverOptions());
    const hjb::SafetyFilter filter({v}, 3.0, 0.05);
    Random random(34);
    double nearest = kInf;
    int runs = 0, changed = 0, both = 0;
    while (runs < 60) {
        Vector x = {random(-2.5, 2.5), random(-2.5, 2.5), random(0, 2 * M_PI)};
        if (v->verdict(x) != Verdict::Guaranteed || v->value(x).lower < 0.05) continue;
        ++runs;
        bool by_x = false, by_y = false;
        for (int step = 0; step < 300; ++step) {   // towards the centre of the box all the time
            const double wanted = std::remainder(std::atan2(-x[1], -x[0]) - x[2], 2 * M_PI) > 0 ? 1 : -1;
            const hjb::FilterResult r = filter(x, {{"turn", {wanted}}});
            const Vector p = v->gradient(x);
            (p[0] != 0 ? by_x : by_y) = true;
            changed += r.changed;
            const double turn = r.control.at("turn")[0], middle = x[2] + 0.01 * turn;
            x = {x[0] + 0.02 * std::cos(middle), x[1] + 0.02 * std::sin(middle), x[2] + 0.02 * turn};
            nearest = std::min(nearest, std::max(std::fabs(x[0]), std::fabs(x[1])) - 0.5);
        }
        both += by_x && by_y;
    }
    CHECK(v->settled() && nearest > -0.02 && nearest < 0.2, "in %d runs, the vehicle stays %.3f away", runs, nearest);
    CHECK(changed > 1000 && both > 10, "the filter acts in %d of 18000 steps, and both parts decide in %d runs", changed, both);

    // The same below a ceiling and above a floor. The height always counts, and of the box the better part.
    Vehicle high;
    const Expr z = high.m.state("z"), climb = high.m.state("climb");
    high.m.rate(z, climb);
    high.m.rate(climb, high.m.control("lift", Interval{-1, 1}));
    const Plan three = decompose(avoid(high.m, min(high.box(0.5), 1 - abs(z))));
    CHECK(three.leaves().size() == 3 && three.relation() == Relation::Lower, "three parts");
    std::vector<hjb::Grid> grids = gridsFor(plan, {{-9, 9, 181}, {0, 2 * M_PI, 48}});
    grids.push_back(hjb::gridFor(three.leaves()[2].problem().model(), {{-1.6, 1.6, 65}, {-2, 2, 65}}));
    const auto w = three.solveUntilSettled(grids, 60, solverOptions());
    const hjb::SafetyFilter all({w}, 3.0, 0.05);
    double nearest_wall = kInf;
    nearest = kInf;
    int stuck = 0;
    for (runs = 0; runs < 30;) {
        Vector x = {random(-2.5, 2.5), random(-2.5, 2.5), random(0, 2 * M_PI), random(-0.8, 0.8), random(-0.5, 0.5)};
        if (w->verdict(x) != Verdict::Guaranteed || w->value(x).lower < 0.05) continue;
        ++runs;
        const double lift = random(-1, 1) > 0 ? 1 : -1;
        for (int step = 0; step < 300; ++step) {
            const double wanted = std::remainder(std::atan2(-x[1], -x[0]) - x[2], 2 * M_PI) > 0 ? 1 : -1;
            const hjb::FilterResult r = all(x, {{"turn", {wanted}}, {"lift", {lift}}});
            stuck += !r.feasible;
            const double turn = r.control.at("turn")[0], middle = x[2] + 0.01 * turn, push = r.control.at("lift")[0];
            x = {x[0] + 0.02 * std::cos(middle), x[1] + 0.02 * std::sin(middle), x[2] + 0.02 * turn, x[3] + 0.02 * x[4] + 0.0002 * push, x[4] + 0.02 * push};
            nearest = std::min(nearest, std::max(std::fabs(x[0]), std::fabs(x[1])) - 0.5);
            nearest_wall = std::min(nearest_wall, 1 - std::fabs(x[3]));
        }
    }
    CHECK(nearest > -0.02 && nearest_wall > 0.045 && nearest_wall < 0.1 && stuck < 90, "%.3f away from the box and %.3f from the floor or the ceiling; no safe input in %d of 9000 steps", nearest,
          nearest_wall, stuck);
}
