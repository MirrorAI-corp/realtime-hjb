// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Mirror AI, Corp.

// Solving a plan again and again with new values of parameters and tables, against closed forms and against
// plans that were made with these values.

#include "systems.hpp"

using namespace test;
using hjb::decompose;
using hjb::Field;
using hjb::Plan;
using hjb::PlanSolver;
using hjb::Problem;
using hjb::reduce;

namespace {

/// The message of the std::invalid_argument that fn throws.
template <typename Fn>
std::string refusal(Fn&& fn) {
    try { fn(); } catch (const std::invalid_argument& e) { return e.what(); }
    return "accepted";
}

std::vector<hjb::Grid> gridsFor(const Plan& p, const std::vector<hjb::GridAxis>& axes) {
    std::vector<hjb::Grid> out;
    for (const hjb::Leaf& l : p.leaves()) out.push_back(hjb::gridFor(l.problem().model(), axes));
    return out;
}

const std::vector<Field::Axis> kTimes = {{0, 2, 3}};

hjb::SolverOptions keeping(int parts) {
    hjb::SolverOptions o = solverOptions();
    for (int k = 0; k <= parts; ++k) o.keep.push_back(double(k) / parts);
    return o;
}

/// Two points in a wind that changes over time. The first one runs away from the other, which is faster:
/// V = |p - q| - radius - (chase - speed) T with the horizon T.
struct Chase {
    Model m;
    Expr px = m.state("px"), py = m.state("py"), qx = m.state("qx"), qy = m.state("qy");
    Expr speed = m.parameter("speed", 1.0), chase = m.parameter("chase", 1.5), radius = m.parameter("radius", 0.5);
    Field wind{"wind", kTimes, {0, 0, 0}};
    Problem p = [this] {
        const auto u = m.control("u", Ball{2, speed}), d = m.disturbance("d", Ball{2, chase});
        const Expr w = wind({m.time()});
        m.rate(px, u[0] + w);
        m.rate(py, u[1]);
        m.rate(qx, d[0] + w);
        m.rate(qy, d[1]);
        return avoid(m, hypot(px - qx, py - qy) - radius);
    }();
};

} // namespace

// Two points in four states, which leave one or two. The new values must reach the solve, and everything that is asked in the
// original states: the inputs, what the sets say off the grid, the audit and the filter.
HJB_TEST(a_plan_can_be_solved_with_new_values) {
    const Chase s;
    const Plan plan = reduce(s.p);
    const Model& small = plan.leaves()[0].problem().model();
    CHECK(small.dim() <= 2, "%d states", small.dim());
    if (small.dim() > 2) return;
    const hjb::SolverOptions options = keeping(40);
    PlanSolver solver(plan, gridsFor(plan, {{-5, 5, 101}, {-5, 5, 101}}), options);
    const Vector x = {1.0, 2.3, 1.0, -0.5}, inside = {9.0, 9.0, 9.1, 9.0};   // 2.8 and 0.1 apart
    const auto V = [&](const hjb::ValueFunction& v) { return v.value(x).lower; };
    const auto first = solver.solve(1.0);
    const double before = V(*first);
    CHECK(std::fabs(before - 1.8) < 0.02 && first->verdict(x) == Verdict::Guaranteed, "V = %.3f, exact 1.8", before);

    solver.set(s.chase, 3.0);
    solver.set(s.speed, 0.5);
    solver.set(s.wind, {0.3, -0.2, 5.0});
    const auto faster = solver.solve(1.0);
    CHECK(std::fabs(V(*faster) + 0.2) < 0.03 && faster->verdict(x) == Verdict::NotGuaranteed, "V = %.3f with a faster one, exact -0.2", V(*faster));
    const hjb::BestInputs was = first->inputs(x, 0.5), now = faster->inputs(x, 0.5);
    CHECK(near(was.control.at("u")[1], 1, 1e-6) && near(was.disturbance.at("d")[1], 1.5, 1e-6) && near(now.control.at("u")[1], 0.5, 1e-6) && near(now.disturbance.at("d")[1], 3, 1e-6),
          "the inputs have the new limits: %.2f and %.2f, before %.2f and %.2f", now.control.at("u")[1], now.disturbance.at("d")[1], was.control.at("u")[1], was.disturbance.at("d")[1]);

    solver.set(s.radius, 0.2);
    const auto smaller = solver.solve(1.0);
    CHECK(std::fabs(V(*smaller) - 0.1) < 0.03, "V = %.3f with a smaller radius, exact 0.1", V(*smaller));
    CHECK(V(*first) == before && first->verdict(inside) == Verdict::NotGuaranteed && faster->verdict(inside) == Verdict::NotGuaranteed, "earlier answers stay the same");
    CHECK(smaller->report().find("radius = 0.2") != std::string::npos && first->report().find("radius = 0.5") != std::string::npos, "and say what they were solved with");

    hjb::AuditOptions o;
    o.lo = Vector(4, -1.8);
    o.hi = Vector(4, 1.8);
    o.states = 400;
    for (const auto& v : {first, faster, smaller}) {
        const hjb::AuditResult r = audit(*v, o);
        CHECK(r.passed() && r.guaranteed > 5 && r.not_guaranteed > 20, "%s", r.text().c_str());
    }
    CHECK(contains(refusal([&] { hjb::SafetyFilter({first, faster}, 1.0); }), "were solved with speed = 1 and 0.5"), "one filter needs answers for the same values: %s",
          refusal([&] { hjb::SafetyFilter({first, faster}, 1.0); }).c_str());
    const hjb::SafetyFilter filter({smaller}, 5.0, 0.05);
    const auto pushed = filter({0.0, 1.43, 0.0, 0.0}, {{"u", {0.0, 0.0}}}, 0.5);   // V is close to 0
    const double push = std::hypot(pushed.control.at("u")[0], pushed.control.at("u")[1]);
    CHECK(push > 0.3 && push < 0.5 + 1e-9, "a filter knows the new limits: it pushes with %.3f of 0.5 against a disturbance of 3", push);

    // Back to the first values: the same as at first, to the last bit.
    solver.set(s.chase, 1.5);
    solver.set(s.speed, 1.0);
    solver.set(s.radius, 0.5);
    CHECK(V(*solver.solve(1.0)) == before && V(*plan.solve(gridsFor(plan, {{-5, 5, 101}, {-5, 5, 101}}), 1.0, options)) == before, "and the first values again");
}

// Two parts that need two solves each, one more pair of parts that share a solve, and tables that only one part uses.
HJB_TEST(a_split_plan_can_be_solved_with_new_values) {
    struct Two {
        Model m;
        Expr x = m.state("x"), y = m.state("y"), half = m.parameter("half", 1.0), push = m.parameter("push", 0.2);
        Field flow{"flow", {{-4, 4, 5}}, {-1, -1, -1, -1, -1}}, edge{"edge", kTimes, {0, 0, 0}};
        Problem p;
        explicit Two(const Vector& f = {-1, -1, -1, -1, -1}, double h = 1, double a = 0.2)
            : half(m.parameter("half ", h)), push(m.parameter("push ", a)), flow("flow", {{-4, 4, 5}}, f), p([this] {
                  m.rate(x, flow({x}) + m.control("ux", Interval{-push, push}));
                  m.rate(y, -1.0 + m.control("uy", Interval{-push, push}));
                  return avoid(m, max(abs(x) - half, abs(y) - half));
              }()) {}
    };
    const Two s;
    const Plan plan = decompose(s.p);
    CHECK(plan.leaves().size() == 2, "%zu parts", plan.leaves().size());
    if (plan.leaves().size() != 2) return;
    const hjb::SolverOptions options = keeping(20);
    PlanSolver solver(plan, gridsFor(plan, {{-4, 4, 81}}), options);
    const Vector table = {-1, -2, -1.5, -1, -0.5};
    Random random(3);
    const auto compare = [&](const hjb::ValueFunction& a, const hjb::ValueFunction& b, const char* what) {
        double worst = 0;
        int different = 0, decided = 0;
        for (int k = 0; k < 2000; ++k) {
            const Vector x = {random(-3.5, 3.5), random(-3.5, 3.5)};
            keepLargest(worst, std::fabs(a.value(x).lower - b.value(x).lower));
            keepLargest(worst, std::fabs(std::min(a.value(x).upper, 9.0) - std::min(b.value(x).upper, 9.0)));
            different += a.verdict(x) != b.verdict(x) || a.inputs(x, 0.5).control != b.inputs(x, 0.5).control;
            decided += a.verdict(x) != Verdict::Undecided;
        }
        CHECK(worst == 0 && different == 0 && decided > 1500, "%s: V differs by up to %.2e from a new plan, %d verdicts or inputs; %d of 2000 states decided", what, worst, different, decided);
    };
    const auto first = solver.solve(1.0);
    solver.set(s.flow, table);
    solver.set(s.half, 0.7);
    solver.set(s.push, 0.4);
    const Two other(table, 0.7, 0.4), same;
    const auto changed = solver.solve(1.0);
    compare(*changed, *decompose(other.p).solve(gridsFor(plan, {{-4, 4, 81}}), 1.0, options), "new values");
    compare(*first, *decompose(same.p).solve(gridsFor(plan, {{-4, 4, 81}}), 1.0, options), "the answer from before");
    CHECK(changed->verdict({0.65, 0.65}) == Verdict::NotGuaranteed && first->verdict({0.85, 0.85}) == Verdict::NotGuaranteed, "the sets in the original states have the new values, too");
    hjb::AuditOptions o;
    o.states = 500;
    o.lo = {-3, -3};
    o.hi = {3, 3};
    for (const auto& v : {changed, first}) {
        const hjb::AuditResult r = audit(*v, o);
        CHECK(r.passed() && r.not_guaranteed > 20, "%s", r.text().c_str());
    }

    // A solve until settled in between, and one that is refused, leave the solver as it was.
    CHECK(solver.solveUntilSettled(20)->settled(), "until settled");
    solver.set(s.push, -1);
    CHECK(contains(refusal([&] { solver.solve(1.0); }), "limit"), "%s", refusal([&] { solver.solve(1.0); }).c_str());
    solver.set(s.push, 0.4);
    PlanSolver moved = std::move(solver);
    compare(*moved.solve(1.0), *changed, "again");
}

// The coordinate itself can contain a parameter, and then the end of its axis moves with it.
HJB_TEST(new_values_in_the_coordinates_of_a_plan) {
    Model m;
    const Expr x = m.state("x"), y = m.state("y"), R = m.parameter("R", 1.0), r = hypot(x, y);
    const auto d = m.disturbance("d", Ball{2, 1.0});
    m.rate(x, d[0]);
    m.rate(y, d[1]);
    const Plan plan = reduce(avoid(m, r - R), {{"gap", r - R}}, [&](const std::vector<Expr>& z) { return std::vector<Expr>{z[0] + R, 0.0}; });
    PlanSolver solver(plan, gridsFor(plan, {{-0.96, 4, 125}}), solverOptions());   // steps of 0.04
    const Vector state = {1.5, 2.0};   // V = 2.5 - R - T
    const auto V = [&] { return solver.solve(0.5)->value(state).lower; };
    const double one = V();
    solver.set(R, 1.7);
    const auto wide = solver.solve(0.5);
    CHECK(std::fabs(one - 1) < 0.01 && std::fabs(wide->value(state).lower - 0.3) < 0.01, "V = %.3f and %.3f, exact 1 and 0.3", one, wide->value(state).lower);
    CHECK(wide->verdict({0.1, 0.1}) == Verdict::NotGuaranteed && contains(wide->report(), "left out of the grid"), "states between the centre and the end of the axis");
    solver.set(R, 0.5);
    const std::string message = refusal([&] { solver.solve(0.5); });
    CHECK(contains(message, "'gap' is never below -0.5") && contains(message, "begins at -0.96"), "%s", message.c_str());
    solver.set(R, 1.0);
    CHECK(V() == one, "and back");
}

HJB_TEST(values_that_a_plan_does_not_take) {
    const Chase s;
    const Plan plan = reduce(s.p);
    const std::vector<hjb::Grid> grids = gridsFor(plan, {{-5, 5, 41}, {-5, 5, 41}});
    PlanSolver solver(plan, grids, solverOptions());
    Model other;
    const Expr foreign = other.parameter("speed", 1.0);
    CHECK(contains(refusal([&] { solver.set(foreign, 1.0); }), "PlanSolver::set: 'speed' is not a parameter of the model"), "a parameter of another model");
    CHECK(contains(refusal([&] { solver.set(s.speed, NAN); }), "'speed' is not finite"), "a value that is no number");
    CHECK(contains(refusal([&] { solver.set(s.wind, {1, 2}); }), "'wind' has 3 values, got 2"), "a table with another size");
    CHECK(contains(refusal([&] { solver.set(s.wind, {1, 2, INFINITY}); }), "finite values"), "an infinite entry");
    CHECK(contains(refusal([&] { solver.set(Field("wind", kTimes, {0, 0, 0}), {1, 2, 3}); }), "not used by the problem"), "another table with the same name");
    CHECK(contains(refusal([&] { PlanSolver(plan, {}, solverOptions()); }), "one grid for each"), "no grid");
}

// A grid from a box of original states. The coordinate x1 - x2 runs the other way than the distance to the one ahead.
HJB_TEST(a_grid_from_a_box_of_original_states) {
    Model m;
    const Expr x1 = m.state("x1"), v1 = m.state("v1"), h1 = m.angle("h1"), x2 = m.state("x2"), y2 = m.state("y2");
    m.rate(x1, v1);
    m.rate(v1, m.control("a", Interval{-1, 1}));
    m.saturate(v1, 0, 2);
    m.rate(h1, m.control("turn", Interval{-1, 1}));
    m.rate(x2, 1);
    m.rate(y2, cos(h1));
    const Plan plan = reduce(avoid(m, max(x1 - x2, y2)));
    const Model& small = plan.leaves()[0].problem().model();
    const auto grid = [&](Vector lo, Vector hi, std::vector<int> points) { return plan.gridFor(0, lo, hi, points); };
    const hjb::Grid g = grid({0, 0.5, 0, -5, -1}, {0, 1, 1, 20, 2}, {51, 21, 24, 31});
    CHECK(small.dim() == 4 && g.min[0] == -20 && g.max[0] == 5 && g.N[0] == 51, "x1 - x2 from %g to %g", g.min[0], g.max[0]);
    CHECK(g.min[1] == 0 && g.max[1] == 2 && g.bdry[2] == hjb::BoundaryType::Periodic && g.min[3] == -1 && g.max[3] == 2, "a state with limits and an angle keep their whole range");
    CHECK(contains(refusal([&] { grid({0, 0, 0, 5, -1}, {0, 1, 1, 5, 2}, {51, 21, 24, 31}); }), "'(x1 - x2)' is always -5"), "a box without room");
    CHECK(contains(refusal([&] { grid({0, 0}, {0, 1}, {51, 21, 24, 31}); }), "'x1', 'v1', 'h1', 'x2' and 'y2'") && contains(refusal([&] { grid({0, 0, 0, -5, -1}, {0, 1, 1, 5, 2}, {51}); }), "number of points") &&
          contains(refusal([&] { grid({0, 1, 0, -5, -1}, {0, 0, 1, 5, 2}, {51, 21, 24, 31}); }), "'v1' goes from 1 to 0") && contains(refusal([&] { plan.gridFor(1, {}, {}, {}); }), "no leaf 1"), "what does not fit");
}
