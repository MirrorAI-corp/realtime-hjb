// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Mirror AI, Corp.

// Answers in the states of the original problem that were solved in others: which inputs they
// advise, and what they say near the ends of the other coordinates.

#include "systems.hpp"

#include <hjb/error.hpp>

using namespace test;
using hjb::Plan;
using hjb::Problem;

namespace {

using List = std::vector<Expr>;

/// x' = cos h, y' = sin h, h' = turn, with the distance from the origin and the direction to it, seen
/// from the vehicle.
struct Polar {
    Model m;
    Expr x = m.state("x"), y = m.state("y"), h = m.angle("h"), r = hypot(x, y);
    explicit Polar(bool control = true) {
        m.rate(x, cos(h));
        m.rate(y, sin(h));
        m.rate(h, control ? m.control("turn", Interval{-1, 1}) : m.disturbance("turn", Interval{-1, 1}));
    }
    Plan plan(const Problem& p) const {
        return reduce(p, {{"r", r}, {"b", atan2(y, x) - h}}, [](const List& z) { return List{z[0] * cos(z[1]), z[0] * sin(z[1]), 0.0}; });
    }
};

const hjb::Model& modelOf(const Plan& p) { return p.leaves()[0].problem().model(); }

} // namespace

// A body slips sideways and can only push along its heading, which hardly helps. The slope across the
// heading is steep and the one along it is not, but the push acts along it alone. So it is clear, and the
// same, whatever the heading is.
HJB_TEST(reduced_inputs_do_not_depend_on_the_frame) {
    Model m;
    const Expr vx = m.state("vx"), vy = m.state("vy"), h = m.angle("h");
    const Expr push = m.control("push", Interval{-1, 1}), gust = m.disturbance("gust", Interval{-0.1, 0.1});
    const Expr along = vx * cos(h) + vy * sin(h), slip = vy * cos(h) - vx * sin(h), side = 0.004 * along + gust;
    m.rate(vx, push * cos(h) - side * sin(h));
    m.rate(vy, push * sin(h) + side * cos(h));
    m.rate(h, 0.0);
    const Plan plan = reduce(avoid(m, 2 - slip));
    CHECK(modelOf(plan).dim() == 2, "%d states", modelOf(plan).dim());
    if (modelOf(plan).dim() != 2) return;
    hjb::SolverOptions o = solverOptions();
    o.keep = {0.5};
    const auto v = plan.solve({hjb::gridFor(modelOf(plan), {{-3, 3, 61}, {-3, 3, 61}})}, 1.0, o);
    for (const double degrees : {0.0, 30.0, 45.0, 90.0, 200.0}) {
        const double a = degrees * M_PI / 180;
        const hjb::BestInputs best = v->inputs({std::cos(a) - std::sin(a), std::sin(a) + std::cos(a), a}, 0.5);
        CHECK(best.control.at("push")[0] == -1 && controlClear(best), "heading %3.0f: push %+.2f, %s", degrees, best.control.at("push")[0],
              controlClear(best) ? "clear" : "unclear");
    }
}

// A grid that begins inside the set leaves states out. They are in the set, and that is their answer.
HJB_TEST(states_that_the_grid_leaves_out) {
    const Polar s;
    const Plan to = s.plan(reach(s.m, s.r - 1)), from = s.plan(avoid(s.m, s.r - 1));
    const std::vector<hjb::GridAxis> axes = {{0.9, 6, 103}, {0, 2 * M_PI, 60}};
    const auto reached = to.solve({hjb::gridFor(modelOf(to), axes)}, 3, solverOptions());
    const auto avoided = from.solve({hjb::gridFor(modelOf(from), axes)}, 3, solverOptions());
    double before = hjb::kInfinity;
    bool falls = true;
    for (double d = 2.5; d > -0.75; d -= 0.05) {   // straight through the target
        const double t = reached->arrival({-d, 0, 0}), exact = std::max(d - 1, 0.0);
        falls = falls && t <= before + 1e-9 && std::fabs(t - exact) < 0.02 && reached->verdict({-d, 0, 0}, 0.0) == Verdict::Guaranteed;
        before = t;
    }
    CHECK(falls, "the arrival time falls to 0 and stays there");
    for (const double d : {0.95, 0.85, 0.3, 0.0})
        CHECK(reached->verdict({0, d, 1}, 0.0) == Verdict::Guaranteed && avoided->verdict({0, d, 1}, 0.0) == Verdict::NotGuaranteed && avoided->value({0, d, 1}).upper <= d - 1 + 0.02,
              "at %.2f: %s in a target, %s in an unsafe set", d, name(reached->verdict({0, d, 1}, 0.0)), name(avoided->verdict({0, d, 1}, 0.0)));
    CHECK(reached->verdict({7, 0, 0}) == Verdict::OutsideGrid && std::isinf(reached->arrival({7, 0, 0})), "far away nothing is known");
}

// Paths come into the grid from the part that is left out, where V is not known. Below the value of the
// set at that edge, V must not be given as a number, and above it must be right.
HJB_TEST(values_beside_a_part_that_is_left_out) {
    for (const bool control : {true, false}) {   // whoever turns wants to get there
        const Polar s(control);
        const Problem p = control ? reach(s.m, s.r - 0.5) : avoid(s.m, s.r - 0.5);
        const Plan plan = s.plan(p);
        const auto all = plan.solve({hjb::gridFor(modelOf(plan), {{0.025, 5, 200}, {0, 2 * M_PI, 90}})}, 2.5, solverOptions());
        const auto part = plan.solve({hjb::gridFor(modelOf(plan), {{0.4, 5, 185}, {0, 2 * M_PI, 90}})}, 2.5, solverOptions());
        const hjb::Bounds ahead = part->value({-2, 0, 0});
        CHECK(ahead.lower <= -0.5 && ahead.upper >= -0.5 && ahead.upper < 0, "%s, straight ahead: V in [%g, %g], exact -0.5", control ? "reach" : "avoid", ahead.lower, ahead.upper);
        int bounds = 0, outside = 0, compared = 0, verdicts = 0;
        double worst = 0;
        for (double r = 0.41; r < 4.5; r += 0.0371)
            for (double b = 0; b < 2 * M_PI; b += 0.0913) {
                const Vector x = {r * std::cos(b), r * std::sin(b), 0};
                const double v = all->value(x).lower;
                const hjb::Bounds got = part->value(x);
                if (got.lower < got.upper) {
                    ++bounds;
                    outside += v > got.upper + 0.03;
                } else {
                    ++compared;
                    keepLargest(worst, std::fabs(got.lower - v));
                }
                const Verdict a = all->verdict(x), c = part->verdict(x);
                verdicts += (a == Verdict::Guaranteed && c == Verdict::NotGuaranteed) || (a == Verdict::NotGuaranteed && c == Verdict::Guaranteed);
            }
        CHECK(bounds > 500 && outside == 0, "    a bound in %d states, wrong in %d", bounds, outside);
        CHECK(compared > 500 && worst < 0.05, "    numbers in %d states, which differ by up to %.3f from a grid that begins at 0 (cell 0.025)", compared, worst);
        CHECK(verdicts == 0, "    %d opposite verdicts", verdicts);
    }
}

// If the disturbance turns, V falls faster and faster there, until it is too large for single precision. That is no answer,
// and the message has to say what to do about it.
HJB_TEST(a_long_time_beside_a_part_that_is_left_out) {
    const Polar s, other(false);
    const Plan plan = s.plan(reach(s.m, s.r - 0.5)), against = other.plan(avoid(other.m, other.r - 0.5));
    const hjb::Grid part = hjb::gridFor(modelOf(plan), {{0.4, 5, 47}, {0, 2 * M_PI, 30}});
    const auto holds = [](const hjb::Bounds& b) { return b.lower <= -0.5 && b.upper >= -0.5 && b.upper < 0; };
    for (const Plan* p : {&plan, &against}) try {
        const auto v = p->solve({part}, 400, solverOptions());
        CHECK(holds(v->value({-2, 0, 0})), "after 400 s: V in [%g, %g], exact -0.5", v->value({-2, 0, 0}).lower, v->value({-2, 0, 0}).upper);
    } catch (const hjb::SolveError& e) {
        CHECK(p == &against && std::string(e.what()).find("The axis of 'r' leaves out states inside the set") != std::string::npos, "%s", e.what());
    }
    const auto settled = plan.solveUntilSettled({part}, 100, solverOptions());
    CHECK(settled->settled() && holds(settled->value({-2, 0, 0})), "settled: V in [%g, %g]", settled->value({-2, 0, 0}).lower, settled->value({-2, 0, 0}).upper);
    // Beside a gap of half a cell V is that of the first grid point, 0.05 above the exact one, or a little better.
    const auto narrow = plan.solve({hjb::gridFor(modelOf(plan), {{0.05, 5, 50}, {0, 2 * M_PI, 30}})}, 60, solverOptions());
    CHECK(std::fabs(narrow->value({-2, 0, 0}).lower + 0.475) < 0.026, "from half a cell above 0: V = %g after 60 s, exact -0.5", narrow->value({-2, 0, 0}).lower);
}

// The control and the disturbance on a line, |u| <= 0.4 and |d| <= 1. The distance can grow by 0.6 per
// second whatever the control does.
HJB_TEST(staying_and_the_worst_error_in_one_state) {
    Model m;
    const Expr x = m.state("x"), y = m.state("y");
    m.rate(x, m.control("u", Interval{-0.4, 0.4}));
    m.rate(y, m.disturbance("d", Interval{-1, 1}));
    const Expr error = hjb::abs(x - y);
    const Plan largest = reduce(worst(m, error)), kept = reduce(stay(m, error - 1));
    CHECK(modelOf(largest).dim() == 1 && modelOf(kept).dim() == 1, "one state");
    const auto w = largest.solve({hjb::gridFor(modelOf(largest), {{-4, 4, 161}})}, 1.0, solverOptions());
    const auto k = kept.solve({hjb::gridFor(modelOf(kept), {{-4, 4, 161}})}, 1.0, solverOptions());
    for (const double e : {0.0, 0.3, 1.0, -2.0})
        CHECK(std::fabs(w->value({5 + e, 5}).upper - std::fabs(e) - 0.6) < 0.02, "from %+.1f the error grows to %.3f", e, w->value({5 + e, 5}).upper);
    CHECK(k->verdict({5.35, 5}) == Verdict::Guaranteed && k->verdict({4.55, 5}) == Verdict::NotGuaranteed, "|x - y| <= 1 for a second from 0.35, not from 0.45");
}

// A filter needs more of an answer than its value: V at several times to go, and how it changes. Both
// answers are about the same two agents on a line.
HJB_TEST(a_filter_for_a_limited_time_from_a_reduced_answer) {
    Model m;
    const Expr x = m.state("x"), y = m.state("y"), v = m.state("v");
    m.rate(x, v);
    m.rate(v, m.control("u", Interval{-1, 1}));
    m.rate(y, m.disturbance("d", Interval{-0.3, 0.3}));
    const Problem p = avoid(m, y - x);
    const Plan plan = reduce(p);
    CHECK(modelOf(plan).dim() == 2, "%d states", modelOf(plan).dim());
    if (modelOf(plan).dim() != 2) return;
    hjb::SolverOptions o = solverOptions();
    o.keep = {0, 0.25, 0.5, 0.75};
    std::vector<hjb::GridAxis> axes;
    for (const std::string& n : modelOf(plan).stateNames()) axes.push_back(n == "v" ? hjb::GridAxis{-2, 2, 41} : hjb::GridAxis{-4, 4, 81});
    const hjb::SafetyFilter small({plan.solve({hjb::gridFor(modelOf(plan), axes)}, 1, o)}, 2), full({solve(p, {{-4, 4, 81}, {-1, 1, 21}, {-2, 2, 41}}, 1, o)}, 2);
    Random random(3);
    double difference = 0;
    int changed = 0;
    for (int k = 0; k < 500; ++k) {
        const Vector state = {random(-1, 0), random(0, 0.9), random(0, 1.5)};
        const hjb::InputValues wanted = {{"u", {random(-1, 1)}}};
        const double remaining = random(0, 1);
        const hjb::FilterResult a = small(state, wanted, remaining), b = full(state, wanted, remaining);
        changed += b.changed;
        if (a.feasible && b.feasible) keepLargest(difference, std::fabs(a.control.at("u")[0] - b.control.at("u")[0]));
    }
    CHECK(changed > 50 && difference < 0.2, "in 500 states the filter changes %d inputs, and the two differ by up to %.3f", changed, difference);
}

// On a course straight at a ball, the speed across has no slope: it can grow to every side alike. The control has to take one of
// them, or a body that coasts there stays on its course and hits the ball, although the answer is Guaranteed.
HJB_TEST(a_course_straight_at_an_obstacle) {
    Model m;
    std::vector<Expr> x;
    for (const char* name : {"x", "y", "z", "vx", "vy", "vz"}) x.push_back(m.state(name));
    const auto u = m.control("u", Ball{3, 1.0});
    for (std::size_t i = 0; i < 3; ++i) {
        m.rate(x[i], x[3 + i]);
        m.rate(x[3 + i], u[i]);
    }
    const auto moment = [&](int i, int j) { return x[i] * x[3 + j] - x[j] * x[3 + i]; };
    const Expr r = hypot(x[0], x[1], x[2]), along = (x[0] * x[3] + x[1] * x[4] + x[2] * x[5]) / r;
    const Plan plan = reduce(avoid(m, r - 1), {{"r", r}, {"along", along}, {"across", hypot(moment(1, 2), moment(2, 0), moment(0, 1)) / r}},
                             [](const std::vector<Expr>& z) { return std::vector<Expr>{z[0], 0.0, 0.0, z[1], z[2], 0.0}; });
    const std::vector<hjb::Grid> grids = {hjb::gridFor(modelOf(plan), {{0.8, 7, 32}, {-2.6, 2, 24}, {0.05, 2.05, 21}})};
    hjb::SolverOptions options = solverOptions();
    for (int i = 0; i <= 50; ++i) options.keep.push_back(0.1 * i);
    const auto settled = plan.solveUntilSettled(grids, 60, solverOptions()), timed = plan.solve(grids, 5, options);
    for (const bool ever : {true, false}) {
        const auto& v = ever ? settled : timed;
        const hjb::SafetyFilter filter({v}, 2.0, 0.1);
        double closest = INFINITY, aside = INFINITY;
        for (const Vector& to : {Vector{1, 0, 0}, Vector{0, 0, 1}, Vector{0.6, 0, -0.8}, Vector{0.36, 0.48, 0.8}}) {   // directions
            const auto at = [&](double distance) { return Vector{distance * to[0], distance * to[1], distance * to[2], -2 * to[0], -2 * to[1], -2 * to[2]}; };
            Vector s = at(5);
            CHECK(v->verdict(s) == Verdict::Guaranteed, "safe");
            for (int k = 0; k < 500 && v->verdict(s) != Verdict::OutsideGrid; ++k) {
                const Vector rate = m.rates(s, filter(s, {{"u", {0, 0, 0}}}, ever ? -1.0 : 5 - 0.01 * k).control);
                for (std::size_t i = 0; i < 6; ++i) s[i] += 0.01 * rate[i];
                closest = std::fmin(closest, std::hypot(s[0], s[1], s[2]));
            }
            // At a speed of 2 it takes a distance of 4 / 2 + 1 = 3 to stop, and 2 sqrt(2) to get around.
            const hjb::BestInputs best = v->inputs(at(2.9), ever ? -1.0 : 5.0);
            const Vector& thrust = best.control.at("u");
            aside = std::fmin(aside, std::sqrt(std::fmax(0, 1 - std::pow(thrust[0] * to[0] + thrust[1] * to[1] + thrust[2] * to[2], 2))));
            CHECK(std::fabs(std::hypot(thrust[0], thrust[1], thrust[2]) - 1) < 1e-9, "full thrust");
            if (to[0] == 1 || to[2] == 1) CHECK(!controlClear(best), "but no clear preference for a side");   // round-off decides for the others
        }
        CHECK(closest > 1.0, "%s: passes at %.2f, limit 1", ever ? "settled" : "with the time left", closest);
        CHECK(aside > 0.5, "thrust to one side: %.2f", aside);
    }
}

// exp(x) is never 0, and nothing passes there: its axis ends like that of x.
HJB_TEST(an_exponential_as_a_coordinate) {
    Model m;
    const Expr x = m.state("x"), y = m.state("y");
    m.rate(x, m.control("u", Interval{-1, 1}));
    m.rate(y, 0.3 * x);
    const Problem p = reach(m, y + 1);
    const Plan plan = reduce(p, {{"w", exp(x)}, {"y", y}}, [](const List& z) { return List{log(z[0]), z[1]}; });
    const auto a = plan.solve({hjb::gridFor(modelOf(plan), {{0.05, 3, 119}, {-2, 2, 81}})}, 1.5, solverOptions());
    const auto b = solve(p, {{-3, 1.1, 83}, {-2, 2, 81}}, 1.5);
    double difference = 0;
    for (double u = -1; u < 0.8; u += 0.1)
        for (double v = -1.2; v < 0; v += 0.05) keepLargest(difference, std::fabs(a->value({u, v}).lower - b->value({u, v}).lower));
    CHECK(difference < 0.02, "V differs by up to %.4f from the one in the original states", difference);
}

// The parameters of a smaller problem are those of the original one.
HJB_TEST(parameters_of_a_reduced_problem) {
    const auto braking = [](double limit, Expr* symbol) {
        Model m;
        const Expr x = m.state("x"), v = m.state("v"), wall = m.state("wall"), brake = m.parameter("brake", limit);
        m.rate(x, v);
        m.rate(v, m.control("u", Interval{-brake, 0}));
        m.rate(wall, 0.0);
        if (symbol) *symbol = brake;
        return avoid(m, wall - x);
    };
    Expr brake;
    const Plan plan = reduce(braking(6, &brake)), other = reduce(braking(4, nullptr));
    CHECK(modelOf(plan).dim() == 2, "%d states", modelOf(plan).dim());
    if (modelOf(plan).dim() != 2) return;
    const hjb::Grid grid = hjb::gridFor(modelOf(plan), {{-20, 20, 81}, {-20, 20, 81}});
    hjb::Solver solver(plan.leaves()[0].problem(), grid, solverOptions());
    solver.set(brake, 4);
    const auto changed = solver.solve(3), made = hjb::Solver(other.leaves()[0].problem(), grid, solverOptions()).solve(3);
    CHECK(cellsThatDiffer(changed->values(), made->values()) == 0, "brake = 4 set later is the same as from the start");
}

// Without a reduction the answer is the Solution itself, with its grid.
HJB_TEST(an_answer_without_a_reduction_has_a_grid) {
    const DoubleIntegrator s(1);
    const Plan plan = reduce(reach(s.m, max(hjb::abs(s.x), hjb::abs(s.v)) - 0.3));
    CHECK(plan.leaves()[0].steps().empty(), "nothing to reduce");
    const auto v = plan.solve({hjb::gridFor(s.m, {{-2, 2, 21}, {-2, 2, 21}})}, 0.5, solverOptions());
    const auto solution = std::dynamic_pointer_cast<const hjb::Solution>(v);
    CHECK(solution && solution->grid().N[0] == 21, "its grid can be asked for");
}
