// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Mirror AI, Corp.

// Fewer states: what must be found and proved, what must not be, and whether the answer in
// the original states is right.

#include "systems.hpp"

#include <functional>

using namespace test;
using hjb::Plan;
using hjb::Problem;

namespace {

constexpr double kInf = std::numeric_limits<double>::infinity();

/// Grid for a reduced model that the library named and ordered: line axes from -half to
/// half, angles over one turn. gridFor() takes a turn for every state, and less only for a
/// line.
hjb::Grid symmetricGrid(const Model& m, double half, int points, int angles = 36) {
    const std::vector<hjb::GridAxis> turns(m.dim(), {0, 2 * M_PI, 4});
    hjb::gridFor(m, turns);
    std::vector<hjb::GridAxis> axes(m.dim());
    for (int i = 0; i < m.dim(); ++i) {
        std::vector<hjb::GridAxis> probe = turns;
        probe[i] = {-1, 1, 4};
        const bool angle = refused([&] { hjb::gridFor(m, probe); });
        axes[i] = angle ? hjb::GridAxis{0, 2 * M_PI, angles} : hjb::GridAxis{-half, half, points};
    }
    return hjb::gridFor(m, axes);
}

int states(const Plan& plan) { return plan.leaves()[0].problem().model().dim(); }

/// Cars with a heading, a constant speed and a turn rate of at most 1: "x1", "y1", "h1".
struct Car {
    Expr x, y, h, turn;
    Car(Model& m, const std::string& n, bool control)
        : x(m.state("x" + n)), y(m.state("y" + n)), h(m.angle("h" + n)),
          turn(control ? m.control("turn" + n, Interval{-1, 1}) : m.disturbance("turn" + n, Interval{-1, 1})) {}
    void drive(Model& m, const Expr& speed, const Expr& wind_x = 0.0, const Expr& wind_y = 0.0) const {
        m.rate(x, speed * cos(h) + wind_x);
        m.rate(y, speed * sin(h) + wind_y);
        m.rate(h, turn);
    }
};

/// A row of the table below: what reduce() must arrive at, neither more nor fewer.
struct Row {
    const char* what;
    int from, to;
    std::function<Problem()> make;
};

/// Two cars that share a wind, with changes.
Problem twoCars(const std::function<void(Model&, const Car&, const Car&)>& rates,
                const std::function<Expr(const Car&, const Car&)>& unsafe = [](const Car& a, const Car& b) {
                    return hypot(a.x - b.x, a.y - b.y) - 5;
                }) {
    Model m;
    const Car a(m, "1", true), b(m, "2", false);
    rates(m, a, b);
    return avoid(m, unsafe(a, b));
}

/// Two vehicles on a line, "x1", "v1" behind "x2", "v2", that must not collide. The first one
/// brakes with 6 and the second one with 8.
struct Convoy {
    Model m;
    Expr x1 = m.state("x1"), v1 = m.state("v1"), x2 = m.state("x2"), v2 = m.state("v2");
    explicit Convoy(double top) {
        m.rate(x1, v1);
        m.rate(v1, m.control("own", Interval{-6, 2}));
        m.rate(x2, v2);
        m.rate(v2, m.disturbance("leader", Interval{-8, 2}));
        if (top > 0) for (const Expr& v : {v1, v2}) m.saturate(v, 0, top);
    }
    Problem problem() const { return avoid(m, x2 - x1); }
};

/// Four states x1, y1, x2, y2 with one round or square input each: the first boat wants to
/// meet the slower second one, or to get away from a faster one.
Problem twoBoats(const std::function<Expr(const Expr&, const Expr&)>& flow_x, const std::function<Expr(const Expr&, const Expr&)>& flow_y,
                 bool second_round = true, bool meet = true) {
    Model m;
    const Expr x1 = m.state("x1"), y1 = m.state("y1"), x2 = m.state("x2"), y2 = m.state("y2");
    const auto u = m.control("u", Ball{2, meet ? 1.0 : 0.6});
    std::vector<Expr> d;
    if (second_round) d = m.disturbance("d", Ball{2, meet ? 0.6 : 1.0});
    else d = {m.disturbance("dx", Interval{-0.6, 0.6}), m.disturbance("dy", Interval{-0.6, 0.6})};
    m.rate(x1, flow_x(x1, y1) + u[0]);
    m.rate(y1, flow_y(x1, y1) + u[1]);
    m.rate(x2, flow_x(x2, y2) + d[0]);
    m.rate(y2, flow_y(x2, y2) + d[1]);
    return (meet ? hjb::reach : hjb::avoid)(m, hypot(x1 - x2, y1 - y2) - 0.3);
}
Expr none(const Expr&, const Expr&) { return 0.0; }

const std::vector<Row>& table() {
    static const std::vector<Row> rows = {
        // ---- found and proved
        {"two cars in the same wind", 6, 3, [] { return twoCars([](Model& m, const Car& a, const Car& b) { a.drive(m, 5, 3, 1); b.drive(m, 4, 3, 1); }); }},
        {"two cars in the same wind that changes over time", 6, 3, [] {
             return twoCars([](Model& m, const Car& a, const Car& b) { a.drive(m, 5, sin(m.time()), 1); b.drive(m, 4, sin(m.time()), 1); });
         }},
        {"speeds that are parameters", 6, 3, [] {
             return twoCars([](Model& m, const Car& a, const Car& b) {
                 const Expr v = m.parameter("v", 5), w = m.parameter("w", 4);
                 a.drive(m, v, w);
                 b.drive(m, w, w);
             });
         }},
        {"the same gust on both", 6, 3, [] {
             return twoCars([](Model& m, const Car& a, const Car& b) {
                 const auto g = m.disturbance("gust", Ball{2, 1.0});
                 a.drive(m, 5, g[0], g[1]);
                 b.drive(m, 4, g[0], g[1]);
             });
         }},
        {"a round gust on one car", 6, 3, [] {
             return twoCars([](Model& m, const Car& a, const Car& b) {
                 const auto g = m.disturbance("gust", Ball{2, 1.0});
                 a.drive(m, 5, g[0], g[1]);
                 b.drive(m, 4);
             });
         }},
        {"a square fixed to the first car", 6, 3, [] {
             return twoCars([](Model& m, const Car& a, const Car& b) { a.drive(m, 5); b.drive(m, 4); }, [](const Car& a, const Car& b) {
                 const Expr dx = b.x - a.x, dy = b.y - a.y;
                 return max(abs(dx * cos(a.h) + dy * sin(a.h)), abs(dy * cos(a.h) - dx * sin(a.h))) - 4;
             });
         }},
        {"car and disc", 3, 2, [] {
             Model m;
             const Car a(m, "", true);
             a.drive(m, 1);
             return reach(m, hypot(a.x, a.y) - 0.5);
         }},
        {"car and a disc far from the origin", 3, 2, [] {
             Model m;
             const Car a(m, "", true);
             a.drive(m, 1);
             return reach(m, hypot(a.x - 30, a.y + 40) - 0.5);
         }},
        {"car and pedestrian", 5, 2, [] {
             Model m;
             const Car a(m, "1", true);
             const Expr x = m.state("x2"), y = m.state("y2");
             const auto w = m.disturbance("walk", Ball{2, 0.5});
             a.drive(m, 1);
             m.rate(x, w[0]);
             m.rate(y, w[1]);
             return reach(m, hypot(a.x - x, a.y - y) - 0.5);
         }},
        {"robot with speed and pedestrian", 6, 3, [] {
             Model m;
             const Car a(m, "1", true);
             const Expr v = m.state("v"), x = m.state("x2"), y = m.state("y2");
             const auto w = m.disturbance("walk", Ball{2, 0.5});
             a.drive(m, v);
             m.rate(v, m.control("push", Interval{-2, 1}));
             m.rate(x, w[0]);
             m.rate(y, w[1]);
             return avoid(m, hypot(a.x - x, a.y - y) - 0.5);
         }},
        {"two cars with speeds", 8, 5, [] {
             Model m;
             const Car a(m, "1", true), b(m, "2", false);
             const Expr v = m.state("v1"), w = m.state("v2");
             a.drive(m, v);
             b.drive(m, w);
             m.rate(v, m.control("push1", Interval{-6, 2}));
             m.rate(w, m.disturbance("push2", Interval{-6, 2}));
             return avoid(m, hypot(a.x - b.x, a.y - b.y) - 2);
         }},
        // Only the relative speed matters, unless a limit makes the speeds themselves matter.
        {"two vehicles on a line", 4, 2, [] { return Convoy(0).problem(); }},
        {"the same with a top speed", 4, 3, [] { return Convoy(30).problem(); }},
        {"two aircraft that turn and climb", 8, 4, [] {
             Model m;
             const Car a(m, "1", true), b(m, "2", false);
             const Expr z = m.state("z1"), w = m.state("z2");
             a.drive(m, 5);
             b.drive(m, 4);
             m.rate(z, m.control("climb1", Interval{-1, 1}));
             m.rate(w, m.disturbance("climb2", Interval{-1, 1}));
             return avoid(m, max(hypot(a.x - b.x, a.y - b.y) - 5, abs(z - w) - 1));
         }},
        {"planar multirotor between floor and ceiling", 6, 4, [] {
             Model m;
             const Expr x = m.state("x"), vx = m.state("vx"), z = m.state("z"), vz = m.state("vz"), tilt = m.angle("tilt"), w = m.state("w");
             const Expr f1 = m.control("f1", Interval{0, 9}), f2 = m.control("f2", Interval{0, 9});
             m.rate(x, vx);
             m.rate(vx, -(f1 + f2) * sin(tilt) - 0.1 * vx);
             m.rate(z, vz);
             m.rate(vz, (f1 + f2) * cos(tilt) - 9.81);
             m.rate(tilt, w);
             m.rate(w, 4 * (f1 - f2));
             return stay(m, abs(z - 2) - 1.5);
         }},
        {"braking behind another vehicle on ice", 4, 3, [] {
             Model m;
             const Expr p = m.state("p"), v = m.state("v"), lead = m.state("lead"), friction = m.state("friction");
             m.rate(p, v);
             m.rate(v, 9.81 * friction * m.control("brake", Interval{-1, 0.2}));
             m.rate(lead, 10);
             m.rate(friction, 0.0);
             return avoid(m, lead - p - 2);
         }},
        // H has no symmetry here: every boat drifts differently, but the flow is linear.
        {"two boats in the same linear flow", 4, 2, [] {
             return twoBoats([](const Expr& x, const Expr& y) { return 0.3 + 0.2 * x - 0.5 * y; },
                             [](const Expr& x, const Expr& y) { return -0.1 + 0.4 * x + 0.1 * y; });
         }},
        {"three coupled oscillators", 3, 2, [] {
             Model m;
             const Expr a = m.angle("a"), b = m.angle("b"), c = m.angle("c");
             const Expr u = m.control("u", Interval{-0.2, 0.2});
             m.rate(a, 1.0 + sin(b - a) + sin(c - a) + u);
             m.rate(b, 1.2 + sin(a - b) + sin(c - b));
             m.rate(c, 0.9 + sin(a - c) + sin(b - c));
             return avoid(m, min(cos(a - b), cos(b - c)));
         }},
        {"two round agents", 4, 2, [] { return twoBoats(none, none); }},
        {"a round and a square agent", 4, 2, [] { return twoBoats(none, none, false); }},
        {"two bodies with round thrust", 12, 6, [] {
             TwoBodies s;
             s.round();
             s.drive({0.0, 0.0, 0.0}, 0, 0);
             return avoid(s.m, s.distance() - 1);
         }},
        {"the same under gravity and equal drag", 12, 6, [] {
             TwoBodies s;
             s.round();
             s.drive({0.0, 0.0, -9.81}, 0.1, 0.1);
             return avoid(s.m, s.distance() - 1);
         }},
        // The input set is a disc, so a heading that only turns it does not matter.
        {"a heading that turns a round input", 3, 2, [] {
             Model m;
             const Expr x = m.state("x"), y = m.state("y"), h = m.angle("h");
             const auto u = m.control("u", Ball{2, 1.0});
             m.rate(x, cos(h) * u[0] - sin(h) * u[1]);
             m.rate(y, sin(h) * u[0] + cos(h) * u[1]);
             m.rate(h, m.control("turn", Interval{-1, 1}));
             return reach(m, max(abs(x) - 1, abs(y) - 0.5));
         }},
        // ---- what must be left alone
        {"a gust of a square shape", 6, 4, [] {
             return twoCars([](Model& m, const Car& a, const Car& b) {
                 a.drive(m, 5, m.disturbance("gust x", Interval{-1, 1}), m.disturbance("gust y", Interval{-1, 1}));
                 b.drive(m, 4);
             });
         }},
        {"a wind that grows with y", 6, 4, [] {
             return twoCars([](Model& m, const Car& a, const Car& b) { a.drive(m, 5, 0.2 * a.y); b.drive(m, 4, 0.2 * b.y); });
         }},
        {"a square fixed to the map", 6, 4, [] {
             return twoCars([](Model& m, const Car& a, const Car& b) { a.drive(m, 5); b.drive(m, 4); },
                            [](const Car& a, const Car& b) { return max(abs(a.x - b.x), abs(a.y - b.y)) - 5; });
         }},
        // The derivative of the step is zero almost everywhere: only the formula shows it.
        {"half speed where x1 > 0", 6, 5, [] {
             return twoCars([](Model& m, const Car& a, const Car& b) { a.drive(m, select(a.x > 0, 2.5, 5.0)); b.drive(m, 4); });
         }},
        {"a table of the wind", 6, 5, [] {
             return twoCars([](Model& m, const Car& a, const Car& b) {
                 const hjb::Field wind("wind", {{-20, 20, 5}}, {0, 1, 1, 1, 0});
                 a.drive(m, 5, wind({a.x}));
                 b.drive(m, 4, wind({b.x}));
             });
         }},
        {"a wall for one car", 6, 5, [] {
             return twoCars([](Model& m, const Car& a, const Car& b) { a.drive(m, 5); b.drive(m, 4); },
                            [](const Car& a, const Car& b) { return min(hypot(a.x - b.x, a.y - b.y) - 5, 20 - a.x); });
         }},
        {"two boats in a quadratic flow", 4, 3, [] {
             return twoBoats([](const Expr& x, const Expr&) { return 0.2 * x * x; }, none);
         }},
        {"a disc and an input of a square shape", 2, 2, [] {
             Model m;
             const Expr x = m.state("x"), y = m.state("y");
             m.rate(x, m.control("u", Interval{-1, 1}));
             m.rate(y, m.control("v", Interval{-1, 1}));
             return reach(m, hypot(x, y) - 0.5);
         }},
        {"a round input that halves where x > 0", 2, 2, [] {
             Model m;
             const Expr x = m.state("x"), y = m.state("y");
             const auto u = m.control("u", Ball{2, select(x > 0, 0.5, 1.0)});
             m.rate(x, u[0]);
             m.rate(y, u[1]);
             return reach(m, hypot(x, y) - 0.5);
         }},
        {"motion relative to an orbit", 4, 4, [] {
             Model m;
             const Expr x = m.state("x"), y = m.state("y"), vx = m.state("vx"), vy = m.state("vy");
             const auto u = m.control("u", Ball{2, 0.1});
             m.rate(x, vx);
             m.rate(y, vy);
             m.rate(vx, 3 * x + 2 * vy + u[0]);
             m.rate(vy, -2 * vx + u[1]);
             return reach(m, hypot(x, y) - 0.5);
         }},
        // Three rotations, but no coordinates in which they are free of singular states:
        // to be mentioned, not applied.
        {"relative motion in space", 6, 6, [] {
             Model m;
             std::vector<Expr> r, v;
             for (const char* n : {"x", "y", "z"}) r.push_back(m.state(n));
             for (const char* n : {"vx", "vy", "vz"}) v.push_back(m.state(n));
             const auto u = m.control("u", Ball{3, 1.0});
             for (int i = 0; i < 3; ++i) { m.rate(r[i], v[i]); m.rate(v[i], u[i]); }
             return avoid(m, hypot(r[0], r[1], r[2]) - 1);
         }},
        // A limit of the speed of one body depends on that speed, so its velocity stays: 9.
        {"two bodies, one with a top speed", 12, 9, [] {
             TwoBodies s;
             const Expr speed = hypot(s.v1[0], s.v1[1], s.v1[2]);
             s.u = s.m.control("u", Ball{3, select(speed < 5, 1.5, 0.0)});
             s.d = s.m.disturbance("d", Ball{3, 0.5});
             s.drive({0.0, 0.0, 0.0}, 0, 0);
             return avoid(s.m, s.distance() - 1);
         }},
        {"two bodies, drag on one", 12, 9, [] {
             TwoBodies s;
             s.round();
             s.drive({0.0, 0.0, 0.0}, 0.1, 0);
             return avoid(s.m, s.distance() - 1);
         }},
        // The target is on x alone, but the obstacle needs y.
        {"an obstacle keeps the state it depends on", 2, 2, [] {
             Model m;
             const Expr x = m.state("x"), y = m.state("y");
             m.rate(x, m.control("u", Interval{-1, 1}));
             m.rate(y, m.control("v", Interval{-1, 1}));
             return reach(m, x).keepOut(max(abs(x - 1), abs(y)) - 0.5);
         }},
        {"the same without the obstacle", 2, 1, [] {
             Model m;
             const Expr x = m.state("x"), y = m.state("y");
             m.rate(x, m.control("u", Interval{-1, 1}));
             m.rate(y, m.control("v", Interval{-1, 1}));
             return reach(m, x);
         }},
        // The limits of the first input depend on y.
        {"limits keep the state they depend on", 3, 2, [] {
             Model m;
             const Expr x = m.state("x"), y = m.state("y"), z = m.state("z");
             m.rate(x, m.control("u", Interval{-1 - y * y, 1}));
             m.rate(y, m.disturbance("d", Interval{-1, 1}));
             m.rate(z, x);
             return reach(m, x);
         }}};
    return rows;
}

} // namespace

// Every row states how many states matter. Too many: a reduction is missed. Too few: a wrong
// answer. The numbers were computed with exact linear algebra by a separate program.
HJB_TEST(reductions_are_found_proved_or_refused) {
    for (const Row& row : table()) {
        const Problem p = row.make();
        const Plan plan = reduce(p);
        const hjb::Leaf& leaf = plan.leaves().at(0);
        CHECK(p.model().dim() == row.from && states(plan) == row.to, "%s: %d states -> %d (expect %d)", row.what, p.model().dim(),
              states(plan), row.to);
        bool proved = plan.leaves().size() == 1 && plan.relation() == hjb::Relation::Exact && int(leaf.coordinates().size()) == row.to;
        for (const hjb::ReductionStep& s : leaf.steps())
            proved = proved && s.relation == hjb::Relation::Exact && !s.what.empty();
        CHECK(proved && (row.from == row.to) == leaf.steps().empty(), "    exact, proved, %d step(s)", int(leaf.steps().size()));
    }
}

// x' = 1, a' = a^2: a does not act on x, but it is infinite after 1 / a seconds, and then the
// system has no future to speak of. Leaving it out has to be said.
HJB_TEST(a_dropped_state_that_can_blow_up_is_mentioned) {
    Model m;
    const Expr x = m.state("x"), a = m.state("a");
    m.rate(x, 1.0);
    m.rate(a, a * a);
    const Plan plan = reduce(reach(m, abs(x) - 1));
    bool said = states(plan) == 2;
    for (const auto& s : plan.leaves()[0].steps()) said |= !s.assumptions.empty();
    CHECK(said, "%d states, %s", states(plan), said ? "kept or stated as an assumption" : "dropped without a word");
}

// The gaps of following_distance_needs_the_speed_limits, asked in the four states of two
// vehicles: v^2 / 12 - w^2 / 16. A reduction to the gap and the relative speed loses the limits
// and would give 64 m instead of 18.75 m, called exact and proved.
HJB_TEST(speed_limits_survive_a_reduction) {
    const double top = 31.8;
    const Convoy s(top);
    const Plan plan = reduce(s.problem());
    CHECK(states(plan) == 3, "%d states", states(plan));
    if (states(plan) != 3) return;
    std::vector<hjb::GridAxis> axes;   // the gap is the coordinate that contains x1, the others are the speeds
    for (const Expr& z : plan.leaves()[0].coordinates())
        axes.push_back(z.text().find("x1") == std::string::npos ? hjb::GridAxis{0, top, 24} : hjb::GridAxis{-60, 60, 77});
    const auto v = plan.solve({hjb::gridFor(plan.leaves()[0].problem().model(), axes)}, 8.0, solverOptions());
    const struct { double own, leader, exact; } cases[] = {{30, 30, 18.75}, {24, 15, 33.9375}, {21, 0, 36.75}};
    for (const auto& c : cases) {
        double lo = 0, hi = 59;   // V grows with the gap
        for (int k = 0; k < 40; ++k) {
            const double mid = (lo + hi) / 2;
            (v->value({500, c.own, 500 + mid, c.leader}).lower > 0 ? hi : lo) = mid;
        }
        CHECK(std::fabs(lo - c.exact) < 0.3, "%g m/s behind %g m/s: gap %.2f m, exact %.2f m", c.own, c.leader, lo, c.exact);
    }
    CHECK(refused([&] {
        reduce(s.problem(), {{"gap", s.x2 - s.x1}, {"opening", s.v2 - s.v1}}, [](const std::vector<Expr>& z) { return std::vector<Expr>{0.0, 0.0, z[0], z[1]}; });
    }), "gap and relative speed as the caller's coordinates");
}

// "Only at the end" and an obstacle belong to the question, with fewer states too.
HJB_TEST(a_reduced_problem_asks_the_same_question) {
    Model m;
    const Expr x = m.state("x"), y = m.state("y");
    m.rate(x, 1.0);
    m.rate(y, m.control("u", Interval{-1, 1}));
    const auto line = [](const Plan& p, double lo, double hi) { return hjb::gridFor(p.leaves()[0].problem().model(), {{lo, hi, 81}}); };
    const Plan end = reduce(reach(m, abs(x) - 0.2).atTheEndOnly());
    const auto a = end.solve({line(end, -2, 2)}, 1.0, solverOptions());
    CHECK(a->verdict({-1.0, 0.0}) == Verdict::Guaranteed && a->verdict({-0.5, 0.0}) == Verdict::NotGuaranteed,
          "at the end: V(-0.5) = %.2f (exact 0.3)", a->value({-0.5, 0.0}).lower);

    // A disc of 0.3 inside a ring from 0.8 to 1.2 that may not be entered, in the distance from the centre.
    const Holonomic s(1);
    const Expr r = hypot(s.x, s.y);
    const Plan ring = reduce(reach(s.m, r - 0.3).keepOut(abs(r - 1) - 0.2), {{"r", r}}, [](const std::vector<Expr>& z) { return std::vector<Expr>{z[0], 0.0}; });
    const auto b = ring.solve({line(ring, 0.1, 3)}, 3.0, solverOptions());
    CHECK(b->verdict({0.0, 0.6}) == Verdict::Guaranteed && b->verdict({0.0, 1.6}) == Verdict::NotGuaranteed, "inside the ring %s, outside %s",
          name(b->verdict({0.0, 0.6})), name(b->verdict({0.0, 1.6})));
}

// A box of original states is no box of the reduced ones, and its corners say nothing about
// the inside: the first agent anywhere around the second one, and a car beside a disc that may
// have any heading. At both ends of that range, pi and 3 pi, it drives away.
HJB_TEST(verdict_over_a_box_of_a_reduced_answer) {
    const Pursuit s(1.0, 0.4);
    const Plan agents = reduce(avoid(s.m, s.distance() - 0.5));
    const auto v = agents.solve({symmetricGrid(agents.leaves()[0].problem().model(), 4, 81)}, 0.5, solverOptions());
    CHECK(v->verdict({-1.5, -1.5, 0, 0}) == Verdict::Guaranteed, "safe at a corner");
    CHECK(v->verdictOverBox({-1.5, -1.5, 0, 0}, {1.5, 1.5, 0, 0}) != Verdict::Guaranteed, "around the other agent: %s",
          name(v->verdictOverBox({-1.5, -1.5, 0, 0}, {1.5, 1.5, 0, 0})));
    CHECK(v->verdictOverBox({9, 9, 7, 7}, {9.2, 9.2, 7.2, 7.2}) == Verdict::Guaranteed, "at a distance: %s",
          name(v->verdictOverBox({9, 9, 7, 7}, {9.2, 9.2, 7.2, 7.2})));

    Model m;
    const Car car(m, "", true);
    car.drive(m, 1);
    const Problem disc = avoid(m, hypot(car.x, car.y) - 0.5);
    const Plan plan = reduce(disc);
    const std::shared_ptr<const hjb::ValueFunction> answers[] = {
        plan.solve({symmetricGrid(plan.leaves()[0].problem().model(), 3, 61)}, 1.0, solverOptions()),
        solve(disc, {{-2, 2, 41}, {-2, 2, 41}, {0, 2 * M_PI, 36}}, 1.0)};
    for (const auto& a : answers)
        CHECK(a->verdict({-0.9, 0, M_PI}) == Verdict::Guaranteed && a->verdict({-0.9, 0, 0}) == Verdict::NotGuaranteed &&
                  a->verdictOverBox({-0.9, 0, M_PI}, {-0.9, 0, 3 * M_PI}) != Verdict::Guaranteed,
              "any heading: %s", name(a->verdictOverBox({-0.9, 0, M_PI}, {-0.9, 0, 3 * M_PI})));
}

// The answer that a filter needs most often: reduced, settled, and used in the original states.
// V = distance - 0.5, so 0.7 apart the control may approach at 0.2 - 0.4 per second.
HJB_TEST(filter_from_a_reduced_settled_answer) {
    const Pursuit s(1.0, 0.4);
    const Plan plan = reduce(avoid(s.m, s.distance() - 0.5));
    const std::vector<hjb::Grid> grids = {symmetricGrid(plan.leaves()[0].problem().model(), 2, 81)};
    const auto v = plan.solveUntilSettled(grids, 20, solverOptions()), early = plan.solveUntilSettled(grids, 0.05, solverOptions());
    CHECK(v->settled() && std::isinf(v->horizon()) && !early->settled(), "settled after 20 s and not after 0.05 s");
    CHECK(refused([&] { hjb::SafetyFilter f({early}, 1.0); }), "a filter from an answer that has not settled");
    const Vector u = hjb::SafetyFilter({v}, 1.0)({50, 60, 50.42, 60.56}, {{"u", {0.6, 0.8}}}).control.at("u");
    CHECK(std::fabs(0.6 * u[0] + 0.8 * u[1] + 0.2) < 0.03, "towards the other one at %+.3f, exact -0.200", 0.6 * u[0] + 0.8 * u[1]);
}

// Two cars in a wind, asked in their six states, against the relative coordinates written by
// hand, and against the same cars in still air: bounds and time step must be taken after the
// wind has cancelled, so the numbers are equal and not only close.
HJB_TEST(two_cars_in_a_wind_equal_the_relative_game) {
    const auto rates = [](Model& m, const Car& a, const Car& b) { a.drive(m, 5, 7, -3); b.drive(m, 4, 7, -3); };
    const Problem p = twoCars(rates);
    const Plan plan = reduce(p);
    const Air3D hand(5, 4, 1);
    const auto exact = solve(avoid(hand.m, hypot(hand.x, hand.y) - 5), {{-20, 20, 41}, {-20, 20, 41}, {0, 2 * M_PI, 36}}, 1.5);
    const auto v = plan.solve({symmetricGrid(plan.leaves()[0].problem().model(), 20, 41, 36)}, 1.5, solverOptions());
    Random random(4);
    double mean = 0, worst = 0;
    int unequal = 0;
    for (int k = 0; k < 400; ++k) {
        const double x1 = random(-500, 500), y1 = random(-500, 500), h1 = random(-6, 6), h2 = random(-6, 6);
        const double dx = random(-12, 12), dy = random(-12, 12);   // of the second car, in the frame of the first
        const Vector state = {x1, y1, h1, x1 + dx * std::cos(h1) - dy * std::sin(h1), y1 + dx * std::sin(h1) + dy * std::cos(h1), h2};
        const double a = exact->value({dx, dy, h2 - h1}).lower, b = v->value(state).lower;
        mean += std::fabs(a - b) / 400;
        keepLargest(worst, std::fabs(a - b));
        unequal += v->verdict(state, 0.3) == Verdict::Guaranteed && a < 0;
    }
    // The frame may be that of either car. Solved in one and in the other, V differs by 0.018 on
    // average and by 0.44 at a kink.
    CHECK(mean < 0.04 && worst < 0.7 && unequal == 0, "V differs from the hand-written game by %.3f on average, at most %.3f (cell 1)", mean, worst);
    const Plan calm = reduce(twoCars([](Model& m, const Car& a, const Car& b) { a.drive(m, 5); b.drive(m, 4); }));
    const auto still = calm.solve({symmetricGrid(calm.leaves()[0].problem().model(), 20, 41, 36)}, 1.5, solverOptions());
    double wind = 0;
    for (int k = 0; k < 200; ++k) {
        const Vector state = {random(-5, 5), random(-5, 5), random(0, 6), random(-5, 5), random(-5, 5), random(0, 6)};
        keepLargest(wind, std::fabs(still->value(state).lower - v->value(state).lower));
    }
    CHECK(wind < 1e-3, "the wind changes V by at most %.1e", wind);
    CHECK(v->problem().model().dim() == 6, "the answer belongs to the original problem");
    CHECK(refused([&] { audit(*v); }), "an audit has to be told where to start");
}

// Shortest time of a car with turning radius 1 and speed 1 to a disc: turn towards its
// centre, then go straight, as long as the straight part is not shorter than the radius of
// the disc. The turning centre is (0, 1) beside the car, d its distance from the disc, the
// straight part L = sqrt(d^2 - 1), and the turn is the angle to the tangent. A point 1 behind
// the car takes 3 pi / 2 + 1 = 5.712.
HJB_TEST(car_to_a_disc_in_two_states) {
    const double radius = 0.4, T = 6.0;
    Model m;
    const Car a(m, "", true);
    a.drive(m, 1);
    const Plan plan = reduce(reach(m, hypot(a.x, a.y) - radius));
    CHECK(states(plan) == 2, "%d states", states(plan));
    if (states(plan) != 2) return;
    const auto exact = [&](double ahead, double left) {
        const double side = std::fabs(left), d2 = ahead * ahead + (side - 1) * (side - 1);
        if (d2 < 1) return kInf;
        const double L = std::sqrt(d2 - 1);
        double turn = std::atan2(side - 1, ahead) - std::atan2(-1.0, 0.0) - std::atan2(L, 1.0);
        turn = std::fmod(turn + 4 * M_PI, 2 * M_PI);
        return L < radius ? kInf : turn + L - radius;
    };
    CHECK(std::fabs(exact(-1, 0) + radius - 5.7124) < 1e-4, "1 behind: %.4f", exact(-1, 0) + radius);
    const auto s = plan.solve({symmetricGrid(plan.leaves()[0].problem().model(), 5, 151)}, T, solverOptions());
    Random random(5);
    double mean = 0, worst = 0;
    int compared = 0, turns = 0, right_turn = 0;
    while (compared < 300) {
        const double r = random(0.6, 4), bearing = random(-M_PI, M_PI), h = random(-9, 9);
        const double ahead = r * std::cos(bearing), left = r * std::sin(bearing), t = exact(ahead, left);
        // Near the mirror line behind the car the time has a kink, near the circles a jump.
        if (!(t < T - 0.2) || std::fabs(std::hypot(ahead, std::fabs(left) - 1) - 1) < 0.35 || (ahead < 0 && std::fabs(left) < 0.3)) continue;
        const Vector state = {-ahead * std::cos(h) + left * std::sin(h), -ahead * std::sin(h) - left * std::cos(h), h};
        const double error = std::fabs(s->arrival(state) - t);
        ++compared;
        mean += error / 300;
        keepLargest(worst, error);
        if (std::fabs(left) > 0.3) { ++turns; right_turn += s->inputs(state).control.at("turn")[0] * left > 0; }
    }
    // The grid step is 0.067. The bound at the bottom of the valley ahead of the car is of first order, see ridgeExcess().
    CHECK(mean < 5e-3 && worst < 6e-3, "arrival time: mean error %.4f, largest %.3f", mean, worst);
    CHECK(right_turn >= 0.98 * turns, "turns towards the disc in %d of %d states", right_turn, turns);
    // On the mirror line itself both turns are equally good, a kink that the grid rounds off.
    const double behind = s->arrival({1.0, 0.0, 0.0});
    CHECK(std::fabs(behind - (5.7124 - radius)) < 5e-3, "1 behind the car: %.3f, exact %.3f", behind, 5.7124 - radius);
}

// A car (speed 1, turning radius 1) chases a pedestrian with half its speed; caught within
// 0.5. The best chase is a hard turn by an angle a, then straight on behind the pedestrian,
// who runs straight away along the final direction n = (cos a, sin a). Backwards from the
// capture after a + s seconds, the pedestrian started at
//     (sin a, 1 - cos a) + (s + 0.5 - 0.5 (a + s)) n     in the frame of the car.
// From a = 0.7 on the pedestrian escapes by running to the side instead.
HJB_TEST(chase_of_a_pedestrian_in_two_states) {
    Model m;
    const Car a(m, "1", true);
    const Expr x = m.state("x2"), y = m.state("y2");
    const auto w = m.disturbance("walk", Ball{2, 0.5});
    a.drive(m, 1);
    m.rate(x, w[0]);
    m.rate(y, w[1]);
    const Plan plan = reduce(reach(m, hypot(a.x - x, a.y - y) - 0.5));
    CHECK(states(plan) == 2, "%d states", states(plan));
    if (states(plan) != 2) return;
    const auto s = plan.solve({symmetricGrid(plan.leaves()[0].problem().model(), 4, 121)}, 3.0, solverOptions());
    Random random(6);
    double worst = 0, direction = 0;
    int turns = 0;
    for (int k = 0; k < 200; ++k) {
        const double angle = random(0.15, 0.6), straight = random(0.3, 1.5), side = k % 2 ? 1 : -1;
        const double run = straight + 0.5 - 0.5 * (angle + straight);
        const double ahead = std::sin(angle) + run * std::cos(angle), left = side * (1 - std::cos(angle) + run * std::sin(angle));
        const double h = random(-4, 4), x1 = random(-90, 90), y1 = random(-90, 90);
        const Vector state = {x1, y1, h, x1 + ahead * std::cos(h) - left * std::sin(h), y1 + ahead * std::sin(h) + left * std::cos(h)};
        keepLargest(worst, std::fabs(s->arrival(state) - angle - straight));
        const hjb::BestInputs in = s->inputs(state);
        turns += in.control.at("turn1")[0] * side > 0.99;
        const double heading = h + side * angle;   // the way the pedestrian runs, in the plane
        keepLargest(direction, std::hypot(in.disturbance.at("walk")[0] - 0.5 * std::cos(heading),
                                          in.disturbance.at("walk")[1] - 0.5 * std::sin(heading)));
    }
    CHECK(worst < 0.04, "largest error of the time to capture %.3f", worst);
    CHECK(turns == 200, "the car turns hard to the right side in %d of 200 states", turns);
    CHECK(direction < 0.2, "the pedestrian runs along the final direction (off by %.3f of 0.5)", direction);
}

// Two boats in the same linear flow, once with two states and once with four. The first one
// gets away from a faster one, so its best input follows the slope of V everywhere.
HJB_TEST(reduced_and_full_solution_agree) {
    const Problem p = twoBoats([](const Expr& x, const Expr& y) { return 0.3 + 0.2 * x - 0.5 * y; },
                               [](const Expr& x, const Expr& y) { return -0.1 + 0.4 * x + 0.1 * y; }, true, false);
    const Plan plan = reduce(p);
    CHECK(states(plan) == 2, "%d states", states(plan));
    if (states(plan) != 2) return;
    const double T = 0.6;
    hjb::SolverOptions o = solverOptions();
    o.keep = {0, T / 2, T};
    const auto small = plan.solve({symmetricGrid(plan.leaves()[0].problem().model(), 3, 61)}, T, o);
    // The boats have to stay on the grid for as long as they move: at its edge, no move leads outwards.
    const auto full = solve(p, std::vector<hjb::GridAxis>(4, {-2.4, 2.4, 31}), T, o);
    Random random(7);
    double value = 0, slope = 0, input = 0;
    int compared = 0, wrong = 0, clear = 0;
    while (compared < 300) {
        const Vector x = {random(-0.8, 0.8), random(-0.8, 0.8), random(-0.8, 0.8), random(-0.8, 0.8)};
        const double distance = std::hypot(x[0] - x[2], x[1] - x[3]);
        if (distance < 0.75) continue;   // V has a kink where the other boat has just arrived
        ++compared;
        const double a = small->value(x).lower, b = full->value(x).lower;
        keepLargest(value, std::fabs(a - b));
        wrong += (small->verdict(x) == Verdict::Guaranteed && full->verdict(x) == Verdict::NotGuaranteed) ||
                 (small->verdict(x) == Verdict::NotGuaranteed && full->verdict(x) == Verdict::Guaranteed);
        const Vector p1 = small->gradient(x), p2 = full->gradient(x);
        for (int i = 0; i < 4; ++i) keepLargest(slope, std::fabs(p1[i] - p2[i]));
        const hjb::BestInputs i1 = small->inputs(x, T), i2 = full->inputs(x, T);
        clear += controlClear(i1) && disturbanceClear(i1) && controlClear(i2) && disturbanceClear(i2);
        keepLargest(input, std::hypot(i1.control.at("u")[0] - i2.control.at("u")[0], i1.control.at("u")[1] - i2.control.at("u")[1]));
        keepLargest(input, std::hypot(i1.disturbance.at("d")[0] - i2.disturbance.at("d")[0], i1.disturbance.at("d")[1] - i2.disturbance.at("d")[1]));
    }
    CHECK(value < 0.03 && wrong == 0, "V differs by at most %.3f (cell 0.16)", value);
    CHECK(slope < 0.1 && input < 0.15 && clear == compared, "gradient by %.3f, inputs by %.3f, with a preference in %d of %d states", slope, input,
          clear, compared);
}

// Coordinates of the caller. The distance of two agents is one state: V = max(|z| - c T, 0) - r.
// The grid begins inside the target, because the distance has no slope at 0.
HJB_TEST(distance_as_the_only_state) {
    const Pursuit s(1.0, 0.4);
    const Problem p = reach(s.m, s.distance() - 0.5);
    const auto inverse = [](const std::vector<Expr>& z) { return std::vector<Expr>{z[0], 0.0, 0.0, 0.0}; };
    const Plan plan = reduce(p, {{"distance", s.distance()}}, inverse);
    CHECK(states(plan) == 1 && plan.relation() == hjb::Relation::Exact, "%d state", states(plan));
    const auto v = plan.solve({hjb::gridFor(plan.leaves()[0].problem().model(), {{0.2, 4, 191}})}, 1.0, solverOptions());
    const Vector state = {1, 2, 2.2, 3.6};   // 2 apart, along (0.6, 0.8)
    CHECK(std::fabs(v->value(state).lower - 0.9) < 0.005, "V = %.4f, exact 0.9", v->value(state).lower);
    CHECK(std::fabs(v->arrival({0, 0, 0.6, 0.8}) - 0.5 / 0.6) < 0.01, "arrival %.4f, exact %.4f", v->arrival({0, 0, 0.6, 0.8}), 0.5 / 0.6);
    const Vector g = v->gradient(state);
    CHECK(std::fabs(g[0] + 0.6) < 0.01 && std::fabs(g[1] + 0.8) < 0.01 && std::fabs(g[2] - 0.6) < 0.01 && std::fabs(g[3] - 0.8) < 0.01,
          "gradient (%.2f, %.2f, %.2f, %.2f)", g[0], g[1], g[2], g[3]);
    const hjb::BestInputs in = v->inputs({0, 0, 0.6, 0.8});
    CHECK(std::hypot(in.control.at("u")[0] - 0.6, in.control.at("u")[1] - 0.8) < 0.01 &&
              std::hypot(in.disturbance.at("d")[0] - 0.24, in.disturbance.at("d")[1] - 0.32) < 0.01, "both run along the line between them");

    // The same with a square input for one of them is not a function of the distance.
    const Problem square = twoBoats(none, none, false);
    const std::vector<Expr> x = square.model().states();
    CHECK(refused([&] { reduce(square, {{"distance", hypot(x[0] - x[2], x[1] - x[3])}}, inverse); }), "a square input is refused");
}

// V_t = -|DV| with l = |x| + 0.1: there is no target. In the distance r > 0 the slope at the
// edge is not zero, and a line continued beyond it would invent one. The grid begins half a
// cell from r = 0, where the direction of the motion is not defined.
HJB_TEST(no_target_appears_at_distance_zero) {
    const Holonomic s(1);
    const Plan plan = reduce(reach(s.m, hypot(s.x, s.y) + 0.1), {{"r", hypot(s.x, s.y)}},
                             [](const std::vector<Expr>& z) { return std::vector<Expr>{z[0], 0.0}; });
    const auto v = plan.solve({hjb::gridFor(plan.leaves()[0].problem().model(), {{0.01, 2.01, 101}})}, 0.6, solverOptions());
    int reached = 0;
    for (double x = 0.02; x < 1.9; x += 0.01) reached += v->verdict({x, 0.0}, 0.0) == Verdict::Guaranteed;
    CHECK(reached == 0, "%d states reach a target that does not exist", reached);
}

// Two bodies in space, twelve states: V = min over t <= T of |r + v t| + A t^2 / 2 - R with
// A = 1.5 - 0.5. Nobody can get further than that at the time t, and constant thrust along
// the smallest r + v t does. The grid begins half a cell from b = 0, where the direction of the
// speed across is not defined, and inside the unsafe set.
HJB_TEST(two_bodies_in_space_in_three_states) {
    TwoBodies s;
    s.round();
    s.drive({0.0, 0.0, -9.81}, 0, 0);   // gravity acts on both
    const Problem p = avoid(s.m, s.distance() - 1);
    const Plan plan = reduce(p, s.coordinates(), TwoBodies::inverse);
    CHECK(states(plan) == 3 && plan.relation() == hjb::Relation::Exact, "%d states", states(plan));
    const double T = 2;
    hjb::SolverOptions o = solverOptions();
    // Every 0.05 s: on a course almost towards each other, inputs that are 0.1 s old often miss by
    // more than the tolerance of the audit. With these, 1 start in 25000 does.
    for (int i = 0; i <= 40; ++i) o.keep.push_back(T * i / 40);
    const auto v = plan.solve({hjb::gridFor(plan.leaves()[0].problem().model(), {{0.8, 8, 37}, {-4, 3, 36}, {0.05, 3.05, 31}})}, T, o);
    Random random(8);
    double mean = 0, worst = 0;
    int compared = 0, unsafe_called_safe = 0;
    while (compared < 400) {
        Vector x(12);
        for (int i = 0; i < 3; ++i) {
            x[i] = random(-50, 50);
            x[3 + i] = random(-9, 9);
            x[6 + i] = x[i] + random(-2.5, 2.5);
            x[9 + i] = x[3 + i] + random(-1.2, 1.2);
        }
        double exact = kInf;
        for (int k = 0; k <= 400; ++k) {
            const double t = T * k / 400;
            double sum = 0;
            for (int i = 0; i < 3; ++i) sum += std::pow(x[i] - x[6 + i] + (x[3 + i] - x[9 + i]) * t, 2);
            exact = std::fmin(exact, std::sqrt(sum) + t * t / 2 - 1);
        }
        if (exact < -0.15 || exact > 1.5) continue;
        ++compared;
        const double error = std::fabs(v->value(x).lower - exact);
        mean += error / 400;
        keepLargest(worst, error);
        unsafe_called_safe += exact < 0 && v->verdict(x) == Verdict::Guaranteed;
    }
    CHECK(mean < 5e-3 && worst < 0.05, "error of V: mean %.4f, largest %.3f (cell 0.2)", mean, worst);
    CHECK(unsafe_called_safe == 0, "%d unsafe states called safe", unsafe_called_safe);

    hjb::AuditOptions options;
    options.states = 300;
    options.time_step = 0.02;
    options.tolerance = 0.2;
    options.lo = {-0.2, -0.2, -0.2, 0.0, -0.3, -0.3, 1.4, -1.0, -1.0, -2.0, -1.2, -0.5};
    options.hi = {0.2, 0.2, 0.2, 0.8, 0.3, 0.3, 4.0, 1.0, 1.0, -0.5, 1.2, 0.5};
    const hjb::AuditResult r = audit(*v, options);
    CHECK(r.broken <= 0.01 * r.guaranteed && r.guaranteed > 100 && r.too_pessimistic <= 0.02 * r.states, "flown in twelve states: %s", r.text().c_str());
}

// What takes the three coordinates away from two bodies, and from two cars theirs.
HJB_TEST(coordinates_that_do_not_suffice_are_refused) {
    const auto bodies = [](TwoBodies& s) { return reduce(avoid(s.m, s.distance() - 1), s.coordinates(), TwoBodies::inverse); };
    {
        // The top speed of a body depends on its own velocity. Without it the answer is too good.
        TwoBodies s;
        s.u = s.m.control("u", Ball{3, select(hypot(s.v1[0], s.v1[1], s.v1[2]) < 5, 1.5, 0.0)});
        s.d = s.m.disturbance("d", Ball{3, 0.5});
        s.drive({0.0, 0.0, 0.0}, 0, 0);
        CHECK(refused([&] { bodies(s); }), "a top speed for one body");
    }
    {
        TwoBodies s;
        for (const char* n : {"ux", "uy", "uz"}) s.u.push_back(s.m.control(n, Interval{-1.5, 1.5}));
        s.d = s.m.disturbance("d", Ball{3, 0.5});
        s.drive({0.0, 0.0, 0.0}, 0, 0);
        CHECK(refused([&] { bodies(s); }), "thrusters along the axes");
    }
    {
        TwoBodies s;
        s.round();
        s.drive({0.0, 0.0, 0.0}, 0.1, 0);
        CHECK(refused([&] { bodies(s); }), "drag on one body");
    }
    {
        TwoBodies s;
        s.round();
        s.drive({0.0, 0.0, 0.0}, 0, 0);
        const Problem p = avoid(s.m, max(abs(s.r1[0] - s.r2[0]), s.distance() - 2) - 1);
        CHECK(refused([&] { reduce(p, s.coordinates(), TwoBodies::inverse); }), "a target that is not round");
        // Coordinates that contradict their inverse would give the equations of something else.
        const auto swapped = [](const std::vector<Expr>& z) {
            std::vector<Expr> x = TwoBodies::inverse(z);
            std::swap(x[3], x[4]);
            return x;
        };
        CHECK(refused([&] { reduce(avoid(s.m, s.distance() - 1), s.coordinates(), swapped); }), "an inverse that is none");
        CHECK(refused([&] {
            reduce(avoid(s.m, s.distance() - 1), s.coordinates(), [](const std::vector<Expr>& z) { return std::vector<Expr>{z[0]}; });
        }), "an inverse with too few states");
    }

    // Relative position in the frame of the first car, with a term that spoils it.
    const auto relative = [](const Problem& p) {
        const std::vector<Expr> x = p.model().states();
        const Expr dx = x[3] - x[0], dy = x[4] - x[1];
        return reduce(p, {{"ahead", dx * cos(x[2]) + dy * sin(x[2])}, {"left", dy * cos(x[2]) - dx * sin(x[2])}, {"turned", x[5] - x[2]}},
                      [](const std::vector<Expr>& z) { return std::vector<Expr>{0.0, 0.0, 0.0, z[0], z[1], z[2]}; });
    };
    CHECK(states(relative(twoCars([](Model& m, const Car& a, const Car& b) { a.drive(m, 5, 3, 1); b.drive(m, 4, 3, 1); }))) == 3,
          "a common wind is no obstacle");
    CHECK(rejects([&] { relative(twoCars([](Model& m, const Car& a, const Car& b) { a.drive(m, select(a.x > 0, 2.5, 5.0)); b.drive(m, 4); })); }, "x1"),
          "a zone of half speed is refused, and the message names x1");
    CHECK(refused([&] { relative(twoCars([](Model& m, const Car& a, const Car& b) { a.drive(m, 5, 0.2 * a.y); b.drive(m, 4, 0.2 * b.y); })); }),
          "a wind that grows with y");
    CHECK(rejects([&] {
        relative(twoCars([](Model& m, const Car& a, const Car& b) {
            a.drive(m, 5, m.disturbance("gust", Interval{-1, 1}));
            b.drive(m, 4);
        }));
    }, "gust"), "a gust along x, and the message names it");
}

// As many coordinates as states: a finer grid where it matters. x' = x u with |u| <= 1 has
// z = log x, z' = u, so x <= 0.2 is reached after log(x / 0.2).
HJB_TEST(a_change_of_variables) {
    Model m;
    const Expr x = m.state("x"), u = m.control("u", Interval{-1, 1});
    m.rate(x, x * u);
    const Plan plan = reduce(reach(m, x - 0.2), {{"z", log(x)}}, [](const std::vector<Expr>& z) { return std::vector<Expr>{exp(z[0])}; });
    CHECK(states(plan) == 1 && plan.relation() == hjb::Relation::Exact, "one state for one");
    const auto v = plan.solve({hjb::gridFor(plan.leaves()[0].problem().model(), {{std::log(0.1), std::log(10.0), 101}})}, 3.0, solverOptions());
    for (const double start : {0.5, 2.0, 3.0})
        CHECK(std::fabs(v->arrival({start}) - std::log(start / 0.2)) < 0.01, "from %.1f: %.4f s, exact %.4f", start, v->arrival({start}),
              std::log(start / 0.2));
    CHECK(std::fabs(v->inputs({2.0}).control.at("u")[0] + 1) < 1e-6, "input %+.2f", v->inputs({2.0}).control.at("u")[0]);
}
