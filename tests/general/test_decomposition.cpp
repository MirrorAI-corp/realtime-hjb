// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Mirror AI, Corp.

// Sets that are unions or intersections, solved part by part. Which combination is exact, a
// bound on the safe side, or must be refused depends on the goal, on the kind of set and on
// the inputs that the parts share.

#include "systems.hpp"

#include <array>
#include <optional>

using namespace test;
using hjb::Plan;
using hjb::Problem;
using hjb::Relation;

namespace {

constexpr double kInf = std::numeric_limits<double>::infinity();

/// What a solve computes: V at the end, the smallest value on the way, or the largest.
enum class Kind { Set, Tube, Largest };

// ---- exact games -------------------------------------------------------------------
//
// Two small systems with integer payoffs and random transitions, x1 (5 values), x2 (5) and a
// state xc (3) that both read. u1, d1 drive only x1, u2, d2 only x2, uc and dc all three.
// Dynamic programming in integers has no error, so "equal" means equal and "below" below.

constexpr int kN = 5, kC = 3, kSteps = 4;

struct Game {
    int shared_u, shared_d;                // choices of uc and dc: 2, or 1 if they do not exist
    std::vector<int> f1, f2, fc, l1, l2;   // next x1, x2, xc; payoffs of the parts
};

Game randomGame(Random& r, bool share_u, bool share_d) {
    Game g{share_u ? 2 : 1, share_d ? 2 : 1, {}, {}, {}, {}, {}};
    const int choices = 4 * g.shared_u * g.shared_d;   // u1 (or u2), d1 (or d2), uc, dc
    for (int i = 0; i < kN * kC * choices; ++i) { g.f1.push_back(r.below(kN)); g.f2.push_back(r.below(kN)); }
    for (int i = 0; i < kC * g.shared_u * g.shared_d; ++i) g.fc.push_back(r.below(kC));
    for (int i = 0; i < kN * kC; ++i) { g.l1.push_back(r.below(100) - 50); g.l2.push_back(r.below(100) - 50); }
    return g;
}

int clamp(Kind kind, int l, int v) { return kind == Kind::Tube ? std::min(l, v) : kind == Kind::Largest ? std::max(l, v) : v; }

/// The value of a part: the control moves first and wants `sign` * V large.
std::vector<int> solvePart(const Game& g, const std::vector<int>& f, const std::vector<int>& l, Kind kind, int sign) {
    std::vector<int> v = l, w(l.size());
    for (int step = 0; step < kSteps; ++step, v = w)
        for (int x = 0; x < kN; ++x)
            for (int c = 0; c < kC; ++c) {
                int best = -1000;
                for (int u = 0; u < 2; ++u)
                    for (int uc = 0; uc < g.shared_u; ++uc) {
                        int worst = 1000;
                        for (int d = 0; d < 2; ++d)
                            for (int dc = 0; dc < g.shared_d; ++dc) {
                                const int common = g.fc[(c * g.shared_u + uc) * g.shared_d + dc];
                                const int next = f[((((x * kC + c) * 2 + u) * 2 + d) * g.shared_u + uc) * g.shared_d + dc];
                                worst = std::min(worst, sign * v[next * kC + common]);
                            }
                        best = std::max(best, worst);
                    }
                w[x * kC + c] = clamp(kind, l[x * kC + c], sign * best);
            }
    return v;
}

/// The value of the whole game for the larger (or smaller) of the two payoffs.
std::vector<int> solveWhole(const Game& g, bool largest, Kind kind, int sign) {
    const auto at = [](int x1, int x2, int c) { return (x1 * kN + x2) * kC + c; };
    std::vector<int> l(kN * kN * kC), v, w(l.size());
    for (int x1 = 0; x1 < kN; ++x1)
        for (int x2 = 0; x2 < kN; ++x2)
            for (int c = 0; c < kC; ++c) {
                const int a = g.l1[x1 * kC + c], b = g.l2[x2 * kC + c];
                l[at(x1, x2, c)] = largest ? std::max(a, b) : std::min(a, b);
            }
    v = l;
    for (int step = 0; step < kSteps; ++step, v = w)
        for (int x1 = 0; x1 < kN; ++x1)
            for (int x2 = 0; x2 < kN; ++x2)
                for (int c = 0; c < kC; ++c) {
                    int best = -1000;
                    for (int u = 0; u < 4 * g.shared_u; ++u) {
                        int worst = 1000;
                        for (int d = 0; d < 4 * g.shared_d; ++d) {
                            const int u1 = u & 1, u2 = u >> 1 & 1, uc = u >> 2, d1 = d & 1, d2 = d >> 1 & 1, dc = d >> 2;
                            const int n1 = g.f1[((((x1 * kC + c) * 2 + u1) * 2 + d1) * g.shared_u + uc) * g.shared_d + dc];
                            const int n2 = g.f2[((((x2 * kC + c) * 2 + u2) * 2 + d2) * g.shared_u + uc) * g.shared_d + dc];
                            worst = std::min(worst, sign * v[at(n1, n2, g.fc[(c * g.shared_u + uc) * g.shared_d + dc])]);
                        }
                        best = std::max(best, worst);
                    }
                    w[at(x1, x2, c)] = clamp(kind, l[at(x1, x2, c)], sign * best);
                }
    return v;
}

/// The same pattern of inputs as a system of differential equations.
Problem analogue(hjb::Goal goal, bool end_only, bool largest, bool share_u, bool share_d) {
    Model m;
    const Expr x1 = m.state("x1"), x2 = m.state("x2"), xc = m.state("xc");
    Expr f1 = xc + m.control("u1", Interval{-1, 1}) + m.disturbance("d1", Interval{-0.5, 0.5}) * (2 + x1 * x1);
    Expr f2 = xc + m.control("u2", Interval{-1, 1}) + m.disturbance("d2", Interval{-0.5, 0.5}) * (2 + x2 * x2);
    if (share_u) {
        const Expr uc = m.control("uc", Interval{-1, 1});
        f1 += uc * xc;
        f2 += uc;
    }
    if (share_d) {
        const Expr dc = m.disturbance("dc", Interval{-1, 1});
        f1 += dc;
        f2 -= dc * (1 + xc * xc);
    }
    m.rate(x1, f1);
    m.rate(x2, f2);
    m.rate(xc, -xc);
    const Expr a = x1 - 1, b = x2 + 2;
    Problem p(m, goal, largest ? max(a, b) : min(a, b));
    if (end_only) p.atTheEndOnly();
    return p;
}

int leafStates(const Plan& p, std::size_t i) { return p.leaves().at(i).problem().model().dim(); }

/// Sizes of the leaves, largest first, as text.
std::string sizes(const Plan& p) {
    std::vector<int> n;
    for (std::size_t i = 0; i < p.leaves().size(); ++i) n.push_back(leafStates(p, i));
    std::sort(n.rbegin(), n.rend());
    std::string s;
    for (int k : n) s += (s.empty() ? "" : "+") + std::to_string(k);
    return s;
}

/// Speed 1, turn rate at most 1.
struct Vehicle {
    Model m;
    Expr x = m.state("x"), y = m.state("y"), h = m.angle("h");
    Vehicle() {
        m.rate(x, cos(h));
        m.rate(y, sin(h));
        m.rate(h, m.control("turn", Interval{-1, 1}));
    }
    Expr box(double half) const { return max(abs(x) - half, abs(y) - half); }
};

} // namespace

// Every entry of the table "goal, set or tube, union or intersection, shared inputs" against
// exact games with the same pattern. The library must claim "exact" exactly where the games
// always agree, and the right side elsewhere, and refuse where the error would be unsafe:
// too high for avoid, too low for the others.
HJB_TEST(claims_about_parts_hold_in_exact_games) {
    struct Object { const char* name; hjb::Goal goal; bool end_only; Kind kind; int sign; };
    const Object objects[] = {{"avoid at the end", hjb::Goal::Avoid, true, Kind::Set, 1},   {"avoid", hjb::Goal::Avoid, false, Kind::Tube, 1},
                              {"reach at the end", hjb::Goal::Reach, true, Kind::Set, -1},  {"reach", hjb::Goal::Reach, false, Kind::Tube, -1},
                              {"stay", hjb::Goal::Stay, false, Kind::Largest, -1},          {"worst", hjb::Goal::Worst, false, Kind::Largest, -1}};
    Random random(11);
    int wrong = 0, exact = 0, bounds = 0, refusals = 0;
    for (const Object& o : objects)
        for (const bool largest : {true, false})
            for (int pattern = 0; pattern < 4; ++pattern) {
                const bool share_u = pattern & 1, share_d = pattern & 2;
                bool above = false, below = false;   // the combination is above or below the truth somewhere
                for (int n = 0; n < 40; ++n) {
                    const Game g = randomGame(random, share_u, share_d);
                    const std::vector<int> a = solvePart(g, g.f1, g.l1, o.kind, o.sign), b = solvePart(g, g.f2, g.l2, o.kind, o.sign);
                    const std::vector<int> v = solveWhole(g, largest, o.kind, o.sign);
                    for (int x1 = 0; x1 < kN; ++x1)
                        for (int x2 = 0; x2 < kN; ++x2)
                            for (int c = 0; c < kC; ++c) {
                                const int p = a[x1 * kC + c], q = b[x2 * kC + c], w = largest ? std::max(p, q) : std::min(p, q);
                                above |= w > v[(x1 * kN + x2) * kC + c];
                                below |= w < v[(x1 * kN + x2) * kC + c];
                            }
                }
                std::optional<Relation> truth;   // none if it can be on both sides
                if (!(above && below)) truth = above ? Relation::Upper : below ? Relation::Lower : Relation::Exact;
                const bool unsafe = !truth || truth == (o.goal == hjb::Goal::Avoid ? Relation::Upper : Relation::Lower);
                std::string claim = "refused";
                bool right = unsafe;
                try {
                    const Plan p = decompose(analogue(o.goal, o.end_only, largest, share_u, share_d));
                    claim = name(p.relation());
                    right = !unsafe && p.relation() == truth && sizes(p) == "2+2";
                    for (const hjb::Leaf& l : p.leaves()) right = right && l.problem().endOnly() == o.end_only && l.problem().goal() == o.goal;
                } catch (const std::invalid_argument&) {}
                wrong += !right;
                exact += truth == Relation::Exact;
                bounds += truth != Relation::Exact && !unsafe;
                refusals += unsafe;
                if (!right)
                    CHECK(right, "%s, %s, shared:%s%s: the library says %s, the games %s", o.name, largest ? "intersection" : "union",
                          share_u ? " control" : "", share_d ? " disturbance" : "", claim.c_str(), truth ? name(*truth) : "neither side");
            }
    CHECK(wrong == 0, "%d of 48 entries wrong", wrong);
    // From the proofs: exact are intersections without a shared minimiser (sets and largest values)
    // and unions without a shared maximiser (sets and tubes), two patterns each.
    CHECK(exact == 16 && bounds == 18 && refusals == 14, "%d exact, %d bounds on the safe side, %d refused", exact, bounds, refusals);
}

// Unions and intersections inside each other: the relation of the whole tree counts, not that
// of its root.
HJB_TEST(trees_of_unions_and_intersections) {
    // x0 is in its strip from 0.8 to 1.2 s and x1 in its own from 1.6 to 2 s. Both at once never
    // happens, but the parts call it reached.
    Model fixed;
    const Expr x0 = fixed.state("x0"), x1 = fixed.state("x1"), x2 = fixed.state("x2");
    fixed.rate(x0, 1.0);
    fixed.rate(x1, -1.0);
    fixed.rate(x2, 0.0);
    CHECK(refused([&] { decompose(reach(fixed, min(max(abs(x0) - 0.2, abs(x1) - 0.2), x2))); }), "reach a union with an intersection in it: refused");

    Model m;
    std::vector<Expr> x;
    for (const char* n : {"0", "1", "2"}) {
        x.push_back(m.state(std::string("x") + n));
        m.rate(x.back(), m.control(std::string("u") + n, Interval{-1, 1}) + m.disturbance(std::string("d") + n, Interval{-0.5, 0.5}));
    }
    const Expr a = min(max(x[0], x[1]), x[2]), b = max(min(x[0], x[1]), x[2]);
    CHECK(decompose(avoid(m, a)).relation() == Relation::Lower && decompose(avoid(m, b)).relation() == Relation::Lower, "avoid: lower bounds");
    CHECK(decompose(stay(m, a)).relation() == Relation::Upper && decompose(stay(m, b)).relation() == Relation::Upper, "stay: upper bounds");
    CHECK(decompose(avoid(m, a).atTheEndOnly()).relation() == Relation::Exact, "at the end, with inputs of their own: exact");
}

// A ball over two axes is one input for both, though each part sees its own component. As two
// private intervals the union of two unsafe sets would come out too small.
HJB_TEST(a_ball_over_two_axes_is_shared) {
    const auto problem = [](bool ball, bool disturbance, bool largest) {
        Model m;
        const Expr x = m.state("x"), y = m.state("y");
        std::vector<Expr> w;
        if (ball) w = disturbance ? m.disturbance("w", Ball{2, 1.0}) : m.control("w", Ball{2, 1.0});
        else if (disturbance) w = {m.disturbance("a", Interval{-1, 1}), m.disturbance("b", Interval{-1, 1})};
        else w = {m.control("a", Interval{-1, 1}), m.control("b", Interval{-1, 1})};
        m.rate(x, w[0]);
        m.rate(y, w[1]);
        Problem p = avoid(m, largest ? max(x, y) : min(x, y));
        return p.atTheEndOnly();
    };
    CHECK(decompose(problem(false, false, false)).relation() == Relation::Exact, "union, two intervals of the control: exact");
    CHECK(refused([&] { decompose(problem(true, false, false)); }), "union, a ball of the control: refused");
    CHECK(decompose(problem(false, true, true)).relation() == Relation::Exact, "intersection, two intervals of the disturbance: exact");
    CHECK(decompose(problem(true, true, true)).relation() == Relation::Lower, "intersection, a ball of the disturbance: a lower bound");
}

// Which states a part needs, and what follows for the whole.
HJB_TEST(parts_of_larger_systems) {
    const auto line = [](Model& m, const std::string& n, const Expr& push) {   // position and speed
        const Expr p = m.state(n), v = m.state(n + "'");
        m.rate(p, v);
        m.rate(v, push);
        return p;
    };
    {
        const Vehicle s;
        const Plan p = decompose(avoid(s.m, s.box(0.5)));
        CHECK(sizes(p) == "2+2" && p.relation() == Relation::Lower, "vehicle and box: %s, %s", sizes(p).c_str(), name(p.relation()));
    }
    {
        // Two vehicles with a round and a vertical separation: eight states, solved with three and one.
        Model m;
        std::vector<Expr> x, y, h, z;
        for (const char* n : {"1", "2"}) {
            const std::string k = n;
            x.push_back(m.state("x" + k));
            y.push_back(m.state("y" + k));
            h.push_back(m.angle("h" + k));
            z.push_back(m.state("z" + k));
        }
        for (int i = 0; i < 2; ++i) {
            m.rate(x[i], 5 * cos(h[i]));
            m.rate(y[i], 5 * sin(h[i]));
            m.rate(h[i], i ? m.disturbance("turn2", Interval{-1, 1}) : m.control("turn1", Interval{-1, 1}));
            m.rate(z[i], i ? m.disturbance("climb2", Interval{-1, 1}) : m.control("climb1", Interval{-1, 1}));
        }
        const Plan p = decompose(avoid(m, max(hypot(x[0] - x[1], y[0] - y[1]) - 5, abs(z[0] - z[1]) - 1)));
        CHECK(sizes(p) == "3+1" && p.relation() == Relation::Lower, "two vehicles, round and vertical distance: %s, %s", sizes(p).c_str(),
              name(p.relation()));
    }
    // Ten states: two tilting axes and a vertical one, each with a wind. "How far can it get from
    // the reference?" splits exactly, unless the wind is limited as one vector.
    for (const bool round : {false, true}) {
        Model m;
        std::vector<Expr> wind;
        if (round) wind = m.disturbance("wind", Ball{3, 0.5});
        else for (const char* n : {"wx", "wy", "wz"}) wind.push_back(m.disturbance(n, Interval{-0.5, 0.5}));
        std::vector<Expr> position;
        for (int i = 0; i < 2; ++i) {
            const std::string n = i ? "y" : "x";
            const Expr p = m.state(n), v = m.state(n + "'"), tilt = m.state("tilt " + n), rate = m.state("rate " + n);
            m.rate(p, v + wind[i]);
            m.rate(v, 9.81 * tan(tilt));
            m.rate(tilt, rate - 8 * tilt);
            m.rate(rate, -10 * tilt + 10 * m.control("command " + n, Interval{-0.2, 0.2}));
            position.push_back(p);
        }
        const Expr z = m.state("z"), vz = m.state("z'");
        m.rate(z, vz + wind[2]);
        m.rate(vz, m.control("lift", Interval{-3, 3}));
        const auto box = [&](double half) { return max(max(abs(position[0]) - half, abs(position[1]) - half), abs(z) - half); };
        const Problem p = worst(m, box(0));
        // The round wind is a maximiser of an intersection, which may be shared.
        const Plan plan = decompose(p);
        CHECK(sizes(plan) == "4+4+2" && plan.relation() == Relation::Exact, "ten states, %s wind: %s, %s", round ? "round" : "square",
              sizes(plan).c_str(), name(plan.relation()));
        if (round) CHECK(decompose(avoid(m, box(1)).atTheEndOnly()).relation() == Relation::Lower, "as an unsafe box at the end: a lower bound");
    }
    {
        // The obstacle needs y, so the part with a target on x alone needs it too.
        Model m;
        const Expr x = line(m, "x", m.control("ux", Interval{-1, 1})), y = line(m, "y", m.control("uy", Interval{-1, 1}));
        Problem p = reach(m, min(x, y));
        CHECK(sizes(decompose(p)) == "2+2", "without the obstacle: %s", sizes(decompose(p)).c_str());
        p.keepOut(max(abs(x - 1), abs(y)) - 0.5);
        CHECK(sizes(decompose(p)) == "4+4", "with an obstacle on both axes: %s", sizes(decompose(p)).c_str());
    }
    {
        // A set that is neither: one part.
        const Vehicle s;
        const Plan p = decompose(avoid(s.m, hypot(s.x, s.y) - 0.5));
        CHECK(p.leaves().size() == 1 && p.relation() == Relation::Exact, "a disc is one part");
    }
}

// Speed 1, turning radius 1, unsafe box of half width 0.5, 1 s. From (-0.528, -1.056) with the
// heading 67.5 degrees every manoeuvre enters the box (the best of 4.8 million keeps the
// distance at -0.027), but at no single moment is the vehicle inside whatever it does (the
// smallest value of the sets is +0.022). A published theorem builds the tube from those sets
// and calls this state safe.
HJB_TEST(the_trap_between_sets_and_tubes) {
    const Vehicle s;
    const Plan plan = decompose(avoid(s.m, s.box(0.5)));
    const std::vector<hjb::Grid> grids = [&] {
        std::vector<hjb::Grid> g;
        for (const hjb::Leaf& l : plan.leaves()) g.push_back(hjb::gridFor(l.problem().model(), {{-3, 3, 121}, {0, 2 * M_PI, 72}}));
        return g;
    }();
    const auto v = plan.solve(grids, 1.0, solverOptions());
    const Vector trap = {-0.528125, -1.05625, 3 * M_PI / 8};
    const hjb::Bounds b = v->value(trap);
    CHECK(v->verdict(trap) != Verdict::Guaranteed && v->verdict(trap, 0.0) != Verdict::Guaranteed, "trap state: %s", name(v->verdict(trap)));
    CHECK(b.lower <= -0.024 && b.upper >= -0.028, "V in [%.3f, %.3f], truth -0.027", b.lower, b.upper);
    CHECK(v->verdict({-2, 0, M_PI}) == Verdict::Guaranteed, "driving away from the box is safe");
    CHECK(v->verdict({0, 0, 0}) != Verdict::Guaranteed, "inside the box is not");
}

// The same vehicle wants to be in the box: at (-0.62, 0.38) with the heading 75 degrees it
// enters each of the two strips within 0.6 s, but never both at once (best 0.056). The
// parts share the control, so the combination would call the state reachable.
HJB_TEST(reaching_an_intersection_with_a_shared_control_is_refused) {
    const Vehicle s;
    CHECK(refused([&] { decompose(reach(s.m, s.box(0.5))); }), "within a time");
    Problem end = reach(s.m, s.box(0.5));
    CHECK(refused([&] { decompose(end.atTheEndOnly()); }), "at the end");

    // The two sides of a strip as two parts: x' = v + d, v' = u, |d| <= 0.6. Nobody can be sure
    // to be in |x| <= 0.1 after 2 s, but the parts alone would say so for |x| < 0.9 at rest.
    Model m;
    const Expr x = m.state("x"), v = m.state("v");
    m.rate(x, v + m.disturbance("d", Interval{-0.6, 0.6}));
    m.rate(v, m.control("u", Interval{-1, 1}));
    Problem strip = reach(m, max(x - 0.1, -x - 0.1));
    strip.atTheEndOnly();
    CHECK(refused([&] { decompose(strip); }), "two sides of a strip");
    const auto whole = solve(strip, {{-2, 2, 101}, {-2, 2, 81}}, 2.0);
    CHECK(std::fabs(whole->value({0.0, 0.0}).lower - 0.1) < 0.03 && cellsInside(whole->values()) == 0, "V(0, 0) = %.3f (exact 0.1), %d cells reach it",
          whole->value({0.0, 0.0}).lower, cellsInside(whole->values()));
}

// Where the claim is "exact", the numbers have to agree with a solution of the whole.
HJB_TEST(exact_parts_agree_with_the_whole) {
    // Reach x <= -0.6 or y <= -0.6 first; no disturbance, and the control may be shared.
    const Vehicle s;
    const Problem p = reach(s.m, min(s.x + 0.6, s.y + 0.6));
    const Plan plan = decompose(p);
    CHECK(plan.relation() == Relation::Exact && sizes(plan) == "2+2", "%s, %s", sizes(plan).c_str(), name(plan.relation()));
    std::vector<hjb::Grid> grids;
    for (const hjb::Leaf& l : plan.leaves()) grids.push_back(hjb::gridFor(l.problem().model(), {{-2, 2, 41}, {0, 2 * M_PI, 36}}));
    const auto parts = plan.solve(grids, 1.0, solverOptions());
    const auto whole = solve(p, {{-2, 2, 41}, {-2, 2, 41}, {0, 2 * M_PI, 36}}, 1.0);
    Random random(12);
    double worst = 0, input = 0;
    int compared = 0, opposite = 0;
    for (int k = 0; k < 500; ++k) {
        const Vector x = {random(-1, 1.2), random(-1, 1.2), random(0, 2 * M_PI)};
        const hjb::Bounds b = parts->value(x);
        keepLargest(worst, std::fabs(b.lower - whole->value(x).lower));
        keepLargest(input, std::fabs(b.upper - b.lower));
        const hjb::BestInputs i = parts->inputs(x), j = whole->inputs(x);
        if (std::fabs(x[0] - x[1]) < 0.3 || !controlClear(i) || !controlClear(j)) continue;
        ++compared;
        opposite += i.control.at("turn")[0] * j.control.at("turn")[0] < 0;
    }
    CHECK(worst < 0.06 && input == 0, "V differs by at most %.3f (cell 0.1)", worst);
    CHECK(compared > 50 && opposite <= 0.05 * compared, "the opposite input in %d of %d states", opposite, compared);
}

// A set that is a bound must not be sold as more: the lower bound of an avoid tube is below
// the solution of the whole, and what it leaves open is not "NotGuaranteed" for sure.
HJB_TEST(a_lower_bound_is_below_the_whole) {
    const Vehicle s;
    const Problem p = avoid(s.m, s.box(0.5));
    const Plan plan = decompose(p);
    std::vector<hjb::Grid> grids;
    for (const hjb::Leaf& l : plan.leaves()) grids.push_back(hjb::gridFor(l.problem().model(), {{-2, 2, 41}, {0, 2 * M_PI, 36}}));
    const auto parts = plan.solve(grids, 1.0, solverOptions());
    const auto whole = solve(p, {{-2, 2, 41}, {-2, 2, 41}, {0, 2 * M_PI, 36}}, 1.0);
    Random random(13);
    double above = -kInf, gap = 0;
    int overclaimed = 0, denied = 0;
    for (int k = 0; k < 1000; ++k) {
        const Vector x = {random(-1.5, 1.5), random(-1.5, 1.5), random(0, 2 * M_PI)};
        const hjb::Bounds b = parts->value(x);
        const double v = whole->value(x).lower;
        keepLargest(above, b.lower - v);
        keepLargest(gap, v - b.lower);
        overclaimed += b.upper < v - 0.05 || (parts->verdict(x) == Verdict::Guaranteed && v < 0);
        denied += parts->verdict(x) == Verdict::NotGuaranteed && whole->verdict(x) == Verdict::Guaranteed;
    }
    CHECK(above < 0.03, "above the whole by at most %.3f (cell 0.1)", above);
    CHECK(gap > 0.15, "and truly below it somewhere (by %.3f), so calling it exact would be wrong", gap);
    CHECK(overclaimed == 0, "%d states with a promise that the whole does not keep", overclaimed);
    CHECK(denied == 0, "%d safe states called \"NotGuaranteed\", although the bound only leaves them open", denied);
    CHECK(parts->verdictOverBox({-1.5, -1.5, 0}, {1.5, 1.5, 3}) != Verdict::Guaranteed, "states around the box: %s",
          name(parts->verdictOverBox({-1.5, -1.5, 0}, {1.5, 1.5, 3})));
}
