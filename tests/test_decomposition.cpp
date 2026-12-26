// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Mirror AI, Corp.

// Sets that are solved part by part: how the set is read, what the combination of the parts is to V,
// and how their answers become one. No GPU and no solver needed.

#include "reductions.hpp"

#include <array>
#include <chrono>
#include <functional>
#include <limits>

using namespace test;
using hjb::Ball;
using hjb::Goal;
using hjb::Relation;
using hjb::Verdict;

namespace {

/// The relation of a plan as a word, or "refused".
std::string claim(const Problem& p) {
    try {
        switch (decompose(p).relation()) {
            case Relation::Exact: return "exact";
            case Relation::Lower: return "below";
            case Relation::Upper: return "above";
            default: return "?";
        }
    } catch (const std::invalid_argument& e) {
        return contains(e.what(), "decompose():") ? "refused" : e.what();
    }
}

/// The states of the leaves, such as "2+2".
std::string sizes(const Plan& p) {
    std::string out;
    for (const hjb::Leaf& l : p.leaves()) out += (out.empty() ? "" : "+") + std::to_string(l.problem().model().dim());
    return out;
}

// ---- games that are solved without any error ------------------------------------------------
//
// Three systems x1, x2, x3 of three states each and a state xc of two that all of them read. The transitions
// are random and the payoffs whole numbers. Every system has inputs u and d of its own, and there can be a
// control us and a disturbance ds that act on several of them. The control moves first.

constexpr int kStates = 3, kSteps = 4;
enum class Payoff { AtTheEnd, SmallestOnTheWay, LargestOnTheWay };

struct SmallGames {
    static constexpr int kAll = 27 * 2;
    int us, ds;   // bit i: acts on system i
    std::array<std::array<int, kStates * 2 * 16>, 3> next{};
    std::array<int, 2> next_common{};
    std::array<std::array<int, kStates * 2>, 3> payoff{}, obstacle{};   // V is never below the second one
    std::vector<int> after;   // for the three systems together, the state after one step

    SmallGames(Random& r, int us_, int ds_) : us(us_), ds(ds_), after(std::size_t(kAll * 256)) {
        for (auto& f : next) for (int& v : f) v = r.below(kStates);
        for (int& v : next_common) v = r.below(2);
        for (auto& l : payoff) {
            const int shift = r.below(3) * 40 - 90;   // so that often one system alone matters
            for (int& v : l) v = r.below(100) + shift;
        }
        for (auto& g : obstacle) for (int& v : g) v = r.below(110) - 80;
        for (int s = 0; s < kAll; ++s)
            for (int u = 0; u < controls(); ++u)
                for (int d = 0; d < disturbances(); ++d) {
                    const auto own = [](int bits, int i) { return (bits >> i & 1) + 2 * (bits >> 3); };
                    int to = 0;
                    for (int i = 0; i < 3; ++i) to = to * 3 + step(i, systems(s)[std::size_t(i)], s % 2, own(u, i), own(d, i));
                    after[std::size_t((s * 16 + u) * 16 + d)] = to * 2 + next_common[std::size_t(s % 2)];
                }
    }
    int controls() const { return us ? 16 : 8; }
    int disturbances() const { return ds ? 16 : 8; }
    int step(int i, int x, int c, int u, int d) const {   // u and d: the bit of its own, then the shared one
        if (!(us >> i & 1)) u &= 1;
        if (!(ds >> i & 1)) d &= 1;
        return next[std::size_t(i)][std::size_t((x * 2 + c) * 16 + u * 4 + d)];
    }
    static int clamped(Payoff kind, int l, int g, int v) {
        return std::max(g, kind == Payoff::SmallestOnTheWay ? std::min(l, v) : kind == Payoff::LargestOnTheWay ? std::max(l, v) : v);
    }

    /// The value for one system alone, at x * 2 + c. The control wants sign * V large.
    std::vector<int> part(int i, Payoff kind, int sign, int steps = kSteps) const {
        const auto l = [&](int s) { return payoff[std::size_t(i)][std::size_t(s)]; };
        std::vector<int> v(kStates * 2), w(v.size());
        for (int s = 0; s < kStates * 2; ++s) v[std::size_t(s)] = l(s);
        for (int n = 0; n < steps; ++n, v = w)
            for (int s = 0; s < kStates * 2; ++s) {
                int best = -1000;
                for (int u = 0; u < 4; ++u) {
                    int worst = 1000;
                    for (int d = 0; d < 4; ++d) worst = std::min(worst, sign * v[std::size_t(step(i, s / 2, s % 2, u, d) * 2 + next_common[std::size_t(s % 2)])]);
                    best = std::max(best, worst);
                }
                w[std::size_t(s)] = clamped(kind, l(s), -1000, sign * best);
            }
        return v;
    }

    static std::array<int, 3> systems(int s) { return {s / 18, s / 6 % 3, s / 2 % 3}; }
    /// The value of combine(payoffs of the three systems) for all of them together, with the obstacle of system i if bit i is set.
    template <typename Combine>
    std::vector<int> whole(Payoff kind, int sign, Combine&& combine, int obstacles = 0) const {
        std::vector<int> l(kAll), g(kAll, -1000), v(kAll), w(kAll);
        for (int s = 0; s < kAll; ++s) {
            const auto x = systems(s);
            const int c = s % 2;
            const auto at = [&](std::size_t i) { return std::size_t(x[i] * 2 + c); };
            l[std::size_t(s)] = combine(payoff[0][at(0)], payoff[1][at(1)], payoff[2][at(2)]);
            for (std::size_t i = 0; i < 3; ++i) if (obstacles >> i & 1) g[std::size_t(s)] = std::max(g[std::size_t(s)], obstacle[i][at(i)]);
            v[std::size_t(s)] = std::max(l[std::size_t(s)], g[std::size_t(s)]);
        }
        for (int n = 0; n < kSteps; ++n, v = w)
            for (int s = 0; s < kAll; ++s) {
                int best = -1000;
                for (int u = 0; u < controls(); ++u) {
                    int worst = 1000;
                    for (int d = 0; d < disturbances(); ++d) worst = std::min(worst, sign * v[std::size_t(after[std::size_t((s * 16 + u) * 16 + d)])]);
                    best = std::max(best, worst);
                }
                w[std::size_t(s)] = clamped(kind, l[std::size_t(s)], g[std::size_t(s)], sign * best);
            }
        return v;
    }
};

/// The same pattern of inputs as differential equations.
struct Analogue {
    Model m;
    List x;
    Analogue(int us, int ds) {
        for (const char* n : {"x1", "x2", "x3"}) x.push_back(m.state(n));
        const Expr c = m.state("c");
        m.rate(c, -c);
        const Expr u = us ? m.control("us", Interval{-1, 1}) : Expr(0.0), d = ds ? m.disturbance("ds", Interval{-1, 1}) : Expr(0.0);
        for (std::size_t i = 0; i < 3; ++i) {
            const std::string n = std::to_string(i + 1);
            Expr rate = c + m.control("u" + n, Interval{-1, 1}) + m.disturbance("d" + n, Interval{-0.5, 0.5}) * (1 + x[i] * x[i]);
            if (us >> i & 1) rate += u * (i == 1 ? c : 1.0);
            if (ds >> i & 1) rate += d * (i == 1 ? -1.0 : c);
            m.rate(x[i], rate);
        }
    }
};

/// Collects on which side of the truth a combination of parts is.
struct Comparison {
    bool above = false, below = false;
    void add(int combined, int truth) {
        above = above || combined > truth;
        below = below || combined < truth;
    }
    /// What the library should say: a bound only if it is on the safe side.
    std::string expected(bool avoid) const {
        if (above && below) return "refused";
        return above ? avoid ? "refused" : "above" : below ? avoid ? "below" : "refused" : "exact";
    }
};

} // namespace

/// The value of a combination of leaves at a state, from that of leaf i.
double valueOf(const hjb::detail::Combination& c, const std::function<double(std::size_t)>& leaf) {
    if (c.parts.empty()) return leaf(c.leaf);
    double v = c.largest ? -INFINITY : INFINITY;
    for (const auto& part : c.parts) v = c.largest ? std::max(v, valueOf(part, leaf)) : std::min(v, valueOf(part, leaf));
    return v;
}

// Sets with three parts, for all ways in which a control and a disturbance can act on several of them. The leaves of
// the plan are solved as games and put together as the plan says, and the result is what it says to the game of the whole.
HJB_TEST(nested_sets_in_exact_games) {
    struct Object { const char* name; Goal goal; bool end_only; Payoff kind; int sign; };
    const Object objects[] = {{"avoid at the end", Goal::Avoid, true, Payoff::AtTheEnd, 1}, {"avoid", Goal::Avoid, false, Payoff::SmallestOnTheWay, 1},
                              {"reach at the end", Goal::Reach, true, Payoff::AtTheEnd, -1}, {"reach", Goal::Reach, false, Payoff::SmallestOnTheWay, -1},
                              {"stay", Goal::Stay, false, Payoff::LargestOnTheWay, -1}, {"worst", Goal::Worst, false, Payoff::LargestOnTheWay, -1}};
    std::map<std::string, int> counts;
    int wrong = 0, wrong_sizes = 0;
    for (const int us : {0, 3, 5, 7})
        for (const int ds : {0, 3, 5, 7}) {
            const Analogue a(us, ds);
            Random random(21);
            std::vector<SmallGames> games;
            for (const Object& o : objects)
                for (const bool largest : {true, false}) {
                    const auto combine = [&](const auto& p, const auto& q, const auto& r) {
                        using std::max; using std::min;
                        return largest ? max(min(p, q), r) : min(max(p, q), r);
                    };
                    Problem p(a.m, o.goal, combine(a.x[0], a.x[1], a.x[2]));
                    if (o.end_only) p.atTheEndOnly();
                    const std::string says = claim(p);
                    // Where the control has to win on 1 and 2, they are solved together if it needs one input for both. If it has
                    // to win on these and on 3, nothing would be left to split, and never if a target counts on the way.
                    const bool wins_on_both = largest == (o.goal == Goal::Avoid);
                    const bool together = wins_on_both && (us & 3) == 3, hopeless = (o.goal == Goal::Reach && !o.end_only) || (!wins_on_both && (us == 5 || us == 7));
                    const std::string leaves = says == "refused" ? says : sizes(decompose(p));
                    wrong_sizes += leaves != (hopeless ? "refused" : together ? "3+2" : "2+2+2");
                    const auto plan = says == "refused" ? nullptr : hjb::detail::split(p);

                    // A dozen games, and more if they do not show yet that it could not say more. In some patterns,
                    // the parts err on the unsafe side in one game out of a hundred only.
                    Comparison truth;
                    const auto found = [&] { return truth.expected(o.goal == Goal::Avoid); };
                    for (std::size_t n = 0; n < 12 || (n < 2000 && says != "exact" && found() != "refused" && found() != says); ++n) {
                        if (n == games.size()) games.emplace_back(random, us, ds);
                        const SmallGames& g = games[n];
                        const auto alone = [&](std::size_t i) {   // system i, for the states of all
                            const std::vector<int> v = g.part(int(i), o.kind, o.sign);
                            std::vector<int> out;
                            for (int s = 0; s < SmallGames::kAll; ++s) out.push_back(v[std::size_t(SmallGames::systems(s)[i] * 2 + s % 2)]);
                            return out;
                        };
                        std::vector<std::vector<int>> parts;
                        for (std::size_t i = 0; i < (plan ? plan->parts.size() : 3); ++i) {
                            const std::uint64_t uses = plan ? plan->parts[i].set().node()->dependence.states : 1u << i;
                            if (uses == 1 || uses == 2 || uses == 4) parts.push_back(alone(uses / 2));
                            else parts.push_back(g.whole(o.kind, o.sign, [&](int x, int y, int z) { return int(hjb::detail::evaluate(plan->parts[i].set(), pointAt({double(x), double(y), double(z), 0}, 0))); }));
                        }
                        const std::vector<int> v = g.whole(o.kind, o.sign, combine);
                        for (std::size_t s = 0; s < std::size_t(SmallGames::kAll); ++s)
                            truth.add(plan ? int(valueOf(plan->combination, [&](std::size_t i) { return parts[i][s]; })) : combine(parts[0][s], parts[1][s], parts[2][s]), v[s]);
                    }
                    ++counts[says];
                    if (says == found()) continue;
                    ++wrong;
                    CHECK(false, "%s, %s, us on %d, ds on %d: %s, the games say %s", o.name, largest ? "max(min(1, 2), 3)" : "min(max(1, 2), 3)", us, ds,
                          says.c_str(), found().c_str());
                }
        }
    CHECK(wrong == 0, "%d exact, %d below, %d above, %d refused, %d of them wrong", counts["exact"], counts["below"], counts["above"], counts["refused"], wrong);
    CHECK(wrong_sizes == 0, "%d with other leaves than expected", wrong_sizes);
}

// Obstacles for some of the systems. At the end only, V is the largest of the payoff at the end and of the depth in every
// obstacle on the way, so that each part may look at the obstacles of its own states alone. In a union, a part that
// does not see all obstacles would call a target reachable behind a wall.
HJB_TEST(obstacles_in_exact_games) {
    for (const bool end_only : {true, false})
        for (const bool largest : {true, false})
            for (const int us : {0, 3})
                for (const int walls : {7, 1}) {   // bit i: there is an obstacle for system i
                    const Payoff kind = end_only ? Payoff::AtTheEnd : Payoff::SmallestOnTheWay;
                    const Analogue a(us, 0);
                    const Expr set = largest ? max(max(a.x[0], a.x[1]), a.x[2]) : min(min(a.x[0], a.x[1]), a.x[2]);
                    Problem problem = reach(a.m, set);
                    for (std::size_t i = 0; i < 3; ++i) if (walls >> i & 1) problem.keepOut(-3 - a.x[i]);
                    if (end_only) problem.atTheEndOnly();
                    const std::string says = claim(problem);
                    const auto plan = says == "refused" ? nullptr : hjb::detail::split(problem);

                    Comparison own, truth;   // the three systems, each with its own obstacle, and what the plan does
                    Random random(23);
                    // At the end, the parts of a union are exact although they share the disturbance of x1, because that acts on the
                    // obstacle alone in one of them. The rule for shared inputs does not see it and errs on the safe side.
                    const bool careful = end_only && says == "above";
                    for (int n = 0; n < 200 || (n < 5000 && !careful && plan && says != truth.expected(false)); ++n) {
                        const SmallGames g(random, us, 0);
                        const auto solved = [&](const Expr& formula, int obstacles) {
                            return g.whole(kind, -1, [&](int x, int y, int z) { return int(hjb::detail::evaluate(formula, pointAt({double(x), double(y), double(z), 0}, 0))); }, obstacles);
                        };
                        const std::vector<int> v = solved(set, walls);
                        std::vector<std::vector<int>> apart, parts;
                        for (int i = 0; i < 3; ++i) apart.push_back(solved(a.x[std::size_t(i)], walls & 1 << i));
                        for (std::size_t i = 0; plan && i < plan->parts.size(); ++i) {
                            const auto& seen = plan->parts[i].obstacle();
                            parts.push_back(solved(plan->parts[i].set(), seen ? int(seen->node()->dependence.states) : 0));
                        }
                        for (std::size_t s = 0; s < v.size(); ++s) {
                            const std::array<int, 3> each = {apart[0][s], apart[1][s], apart[2][s]};
                            own.add(largest ? *std::max_element(each.begin(), each.end()) : *std::min_element(each.begin(), each.end()), v[s]);
                            if (plan) truth.add(int(valueOf(plan->combination, [&](std::size_t i) { return parts[i][s]; })), v[s]);
                        }
                    }
                    // Of a union, all parts see x1 and its disturbance if it has an obstacle. If each sees all states, one solve is enough.
                    const std::string leaves = !plan ? says == "refused" ? "refused" : sizes(decompose(problem)) : sizes(Plan(plan));
                    const std::string expected = largest ? !end_only ? "refused" : us ? "3+2" : "2+2+2" : walls == 7 ? "4" : "3+3";
                    CHECK(leaves == expected && (!plan || says == truth.expected(false) || (careful && truth.expected(false) == "exact")), "%s, %s%s, %s: %s, %s, the games say %s", end_only ? "at the end" : "on the way", largest ? "intersection" : "union",
                          us ? " with a shared control" : "", walls == 7 ? "three obstacles" : "one", says.c_str(), leaves.c_str(), truth.expected(false).c_str());
                    if (!end_only || !largest) CHECK(own.expected(false) == "refused", "each with its own obstacle: %s", own.expected(false).c_str());
                }
    // An obstacle goes to the part for which it adds the fewest states.
    const Analogue a(0, 0);
    const auto end = [&](const Expr& obstacle) { return sizes(decompose(reach(a.m, max(max(a.x[0], a.x[1]), abs(a.x[0]) - 5)).keepOut(obstacle).atTheEndOnly())); };
    const auto nested = [&](const Expr& set, const Expr& obstacle) { return sizes(decompose(reach(a.m, set).keepOut(obstacle).atTheEndOnly())); };
    const Expr either = min(a.x[0], a.x[1]);
    CHECK(nested(max(either, a.x[2]), 2 - a.x[2]) == "2+2+2" && nested(max(a.x[2], either), 2 - a.x[1]) == "2+3" && nested(max(either, a.x[2]), min(2 - a.x[1], 1 - a.x[2])) == "3+2",
          "both parts of a union see an obstacle of one of them");
    const auto both = hjb::detail::split(reach(a.m, min(min(a.x[0], a.x[1]), a.x[2])).keepOut(2 - a.x[0]));
    CHECK(both->parts.size() == 2 && both->parts[0].obstacle()->text() == "2 - x1" && both->parts[1].obstacle()->text() == "2 - x1", "and see it once: %s", both->parts[0].obstacle()->text().c_str());
    CHECK(end(2 - a.x[1]) == "2+2" && end(min(2 - a.x[1], 3 - a.x[0])) == "2+2" && end(2 - a.m.states()[3]) == "2+2", "obstacles in the states of a part");
    const Expr corner = max(2 - a.x[1], a.x[0]);
    CHECK(claim(reach(a.m, max(a.x[0], a.x[1])).keepOut(corner).atTheEndOnly()) == "refused" && nested(max(max(a.x[0], a.x[1]), a.x[2]), corner) == "3+2", "an obstacle over both axes ties the parts together");
}

// "Whatever the control does, the state is in the unsafe set at the time s" is worse than being there at some time. If the disturbance
// needs none of its inputs twice, the parts together know the first for every s.
HJB_TEST(moments_bound_the_whole_way) {
    for (const int ds : {0, 3}) {
        Comparison truth;
        Random random(25);
        for (int n = 0; n < 300; ++n) {
            const SmallGames g(random, 7, ds);
            const auto largest = [](int a, int b, int c) { return std::max({a, b, c}); };
            const std::vector<int> v = g.whole(Payoff::SmallestOnTheWay, 1, largest);
            std::vector<int> least(v.size(), 1000);
            for (int steps = 0; steps <= kSteps; ++steps) {
                const std::vector<int> parts[] = {g.part(0, Payoff::AtTheEnd, 1, steps), g.part(1, Payoff::AtTheEnd, 1, steps), g.part(2, Payoff::AtTheEnd, 1, steps)};
                for (std::size_t s = 0; s < v.size(); ++s) {
                    const auto of = [&](std::size_t i) { return parts[i][std::size_t(SmallGames::systems(int(s))[i]) * 2 + s % 2]; };
                    least[s] = std::min(least[s], largest(of(0), of(1), of(2)));
                }
            }
            for (std::size_t s = 0; s < v.size(); ++s) truth.add(least[s], v[s]);
        }
        const Analogue a(7, ds);
        const auto plan = hjb::detail::split(avoid(a.m, max(max(a.x[0] - 1, a.x[1] + 2), a.x[2])));
        CHECK(truth.above && truth.below == (ds != 0) && hjb::detail::momentsBound(*plan) == !truth.below, "%s: the games say %s",
              ds ? "a shared disturbance" : "a shared control", truth.below ? "that is no bound" : "it is one");
    }
    const Analogue a(0, 0);
    const Expr set = max(a.x[0], a.x[1]);
    const auto bounds = [&](const Problem& p) { return hjb::detail::momentsBound(*hjb::detail::split(p)); };
    CHECK(bounds(avoid(a.m, set)) && bounds(avoid(a.m, min(set, a.x[2]))), "with inputs of their own");
    const Analogue shared(0, 3);
    CHECK(!bounds(avoid(shared.m, min(max(shared.x[0], shared.x[1]), shared.x[2]))) && bounds(avoid(shared.m, min(max(shared.x[0], shared.x[2]), shared.x[1]))), "a shared disturbance inside");
    CHECK(!bounds(avoid(a.m, max(a.x[0], a.x[1] - a.m.time()))), "not if something changes over time");
    CHECK(!bounds(avoid(a.m, min(a.x[0], a.x[1]))), "nor for a union, which is exact without them");
    Model later = a.m;
    later.rate(a.x[0], later.control("late", Interval{0, 1 + later.time()}));
    CHECK(!bounds(avoid(later, set)), "nor if a limit does");
    CHECK(!bounds(avoid(a.m, set).atTheEndOnly()) && !bounds(stay(a.m, min(a.x[0], a.x[1]))) && !bounds(reach(shared.m, min(shared.x[0], shared.x[1]))), "nor for other questions");
}

// ---- what counts as an input of a part ---------------------------------------------------------------

HJB_TEST(inputs_that_parts_share) {
    {
        // On x alone, the ball u and the gust d of the same size cancel, and nothing seems to act on x. But u has to choose
        // between holding x against d and pushing y.
        Model m;
        const Expr x = m.state("x"), y = m.state("y");
        const List u = m.control("u", Ball{2, 1.0});
        m.rate(x, u[0] + m.disturbance("d", Interval{-1, 1}));
        m.rate(y, u[1]);
        CHECK(claim(avoid(m, min(x, y)).atTheEndOnly()) == "refused", "a control that a disturbance cancels in one part");
        CHECK(claim(reach(m, min(x, y))) == "exact", "but a union is reached by one part alone");
    }
    {
        // The same with a state w that then does not matter for x. The library sets w = 0 in that part, where u does not even appear.
        Model m;
        const Expr x = m.state("x"), y = m.state("y"), w = m.state("w"), u = m.control("u", Interval{-1, 1}), d = m.disturbance("d", Interval{-1, 1});
        m.rate(x, w * (u - d));
        m.rate(y, -u);
        m.rate(w, 0.0);
        CHECK(sizes(decompose(reach(m, min(x, y)))) == "1+1", "neither part needs w");
        CHECK(claim(avoid(m, min(x, y)).atTheEndOnly()) == "refused", "u acts on x wherever w is not 0");
    }
    {
        // An input counts where it acts, not where it is written: the wind moves both vehicles alike.
        Model m;
        const Vehicle a(m, "1", true), b(m, "2", false);
        const Expr z1 = m.state("z1"), z2 = m.state("z2");
        const List wind = m.disturbance("wind", Ball{3, 1.0});
        a.drive(m, 5, wind[0], wind[1]);
        b.drive(m, 4, wind[0], wind[1]);
        const auto climb = [&](const Expr& gust) {
            m.rate(z1, m.control("climb", Interval{-1, 1}) + wind[2]);
            m.rate(z2, gust);
            return avoid(m, max(hypot(a.x - b.x, a.y - b.y) - 5, abs(z1 - z2) - 1)).atTheEndOnly();
        };
        const Plan both = decompose(climb(wind[2]));
        CHECK(sizes(both) == "3+1" && both.relation() == Relation::Exact, "a common wind: %s", sizes(both).c_str());
    }
    {
        Model m;
        const Vehicle a(m, "1", true), b(m, "2", false);
        const Expr z1 = m.state("z1"), z2 = m.state("z2");
        const List wind = m.disturbance("wind", Ball{3, 1.0});
        a.drive(m, 5, wind[0], wind[1]);
        b.drive(m, 4);
        m.rate(z1, m.control("climb", Interval{-1, 1}) + wind[2]);
        m.rate(z2, 0.0);
        const Expr set = max(hypot(a.x - b.x, a.y - b.y) - 5, abs(z1 - z2) - 1);
        CHECK(claim(avoid(m, set).atTheEndOnly()) == "below", "a wind that moves one of them only");
        CHECK(claim(avoid(m, min(hypot(a.x - b.x, a.y - b.y) - 5, abs(z1 - z2) - 1))) == "exact", "which does not matter if the disturbance wins by one part");
    }
    {
        // Through a common state, and through limits that depend on one.
        Model m;
        const Expr x = m.state("x"), y = m.state("y"), v = m.state("v");
        m.rate(x, v);
        m.rate(y, -v);
        m.rate(v, m.control("u", Interval{-1, 1}));
        CHECK(claim(avoid(m, min(x, y))) == "refused" && claim(avoid(m, min(x, x + y))) == "exact", "a control behind a common state");
        Model n;
        const Expr p = n.state("p"), q = n.state("q"), fuel = n.state("fuel");
        n.rate(p, n.control("up", Interval{-1, abs(fuel)}));
        n.rate(q, n.control("uq", Interval{-1, 1}));
        n.rate(fuel, -n.control("pump", Interval{0, 1}));
        CHECK(sizes(decompose(avoid(n, min(p, q)))) == "2+1", "a limit that depends on another state: %s", sizes(decompose(avoid(n, min(p, q)))).c_str());
    }
}

// Ten states: two tilting axes and a vertical one, solved with 4 + 4 + 2. The Hamiltonian of every part is that of the whole for
// slopes along the states of the part, and the two tilting axes are one question.
HJB_TEST(parts_ask_the_same_question) {
    using hjb::detail::sameQuestion;
    using hjb::detail::split;
    const auto worst_of = [](const std::shared_ptr<const Plan::Data>& plan) {
        Differences most;
        for (std::size_t i = 0; i < plan->parts.size(); ++i) {
            const Differences d = compare(plan->parts[i], plan->leaves[i], 1.2);
            most.h = std::max(most.h, d.h);
            most.set = std::max(most.set, d.set);
        }
        return most;
    };
    const auto hover = [](double other, bool round) {
        Model m;
        const List gust = round ? m.disturbance("wind", Ball{3, 0.5})
                                : List{m.disturbance("wx", Interval{-0.5, 0.5}), m.disturbance("wy", Interval{-0.5, 0.5}), m.disturbance("wz", Interval{-0.5, 0.5})};
        Expr set = -1000;
        for (std::size_t i = 0; i < 2; ++i) {
            const std::string n = i ? "y" : "x";
            const Expr p = m.state(n), v = m.state("v" + n), tilt = m.state("tilt " + n), rate = m.state("rate " + n);
            m.rate(p, v + gust[i]);
            m.rate(v, 9.81 * tan(tilt));
            m.rate(tilt, rate - (i ? other : 8) * tilt);
            m.rate(rate, -10 * tilt + 10 * m.control("command " + n, Interval{-0.2, 0.2}));
            set = i ? max(set, abs(p)) : abs(p);
        }
        const Expr z = m.state("z"), vz = m.state("vz");
        m.rate(z, vz + gust[2]);
        m.rate(vz, m.control("lift", Interval{-3, 3}));
        return worst(m, max(set, abs(z)));
    };
    for (const bool round : {false, true}) {
        const auto plan = split(hover(8, round));
        const Differences d = worst_of(plan);
        CHECK(sizes(Plan(plan)) == "4+4+2" && plan->relation == Relation::Exact && d.h < 1e-9 && d.set < 1e-12, "%s, a %s wind: H differs by %.0e, the error by %.0e",
              sizes(Plan(plan)).c_str(), round ? "round" : "square", d.h, d.set);
        const auto question = [&](std::size_t i) -> const Problem& { return plan->leaves[i].problem(); };
        CHECK(sameQuestion(question(0), question(1)) && !sameQuestion(question(0), question(2)), "x and y are one question, z is another");
    }
    const auto slower = split(hover(8.001, false));
    CHECK(!sameQuestion(slower->leaves[0].problem(), slower->leaves[1].problem()), "not if a number differs");

    Pair s;   // turning and climbing
    const Expr z1 = s.m.state("z1"), z2 = s.m.state("z2");
    const List wind = s.m.disturbance("wind", Ball{3, 1 + 0.1 * s.m.time()});
    s.a.drive(s.m, 5, wind[0], wind[1]);
    s.b.drive(s.m, 4, wind[0], wind[1]);
    s.m.rate(z1, s.m.control("climb1", Interval{-1, 1}) + wind[2]);
    s.m.rate(z2, s.m.disturbance("climb2", Interval{-1, 1}) + wind[2]);
    const auto plan = split(avoid(s.m, max(s.distance() - 5, abs(z1 - z2) - 1)));
    const Differences d = worst_of(plan);
    CHECK(sizes(Plan(plan)) == "3+1" && d.h < 1e-6 && d.set < 1e-9, "3 + 1 of 8: H differs by %.0e, the set by %.0e", d.h, d.set);
    const auto box = split(avoid(s.m, max(abs(s.a.x - s.b.x) - 5, abs(s.a.y - s.b.y) - 5)));
    const Differences of_box = worst_of(box);
    CHECK(sizes(Plan(box)) == "3+3" && of_box.h < 1e-6 && of_box.set < 1e-9, "3 + 3 that share both headings: H differs by %.0e, the set by %.0e", of_box.h, of_box.set);

    // What makes two questions different.
    const auto line = [](double limit, bool control, double top, double angle, const Expr& (*set)(const Expr&)) {
        Model m;
        const Expr x = angle > 0 ? m.angle("x") : m.state("x"), v = m.state("v");
        m.rate(x, v);
        m.rate(v, control ? m.control("w", Interval{-limit, limit}) : m.disturbance("w", Interval{-limit, limit}));
        if (top > 0) m.saturate(v, -top, top);
        return reach(m, sin(set(x)));
    };
    const auto itself = [](const Expr& e) -> const Expr& { return e; };
    const Problem p = line(1, true, 2, 0, itself);
    CHECK(sameQuestion(p, line(1, true, 2, 0, itself)) && !sameQuestion(p, line(2, true, 2, 0, itself)) && !sameQuestion(p, line(1, false, 2, 0, itself)) &&
              !sameQuestion(p, line(1, true, 3, 0, itself)) && !sameQuestion(p, line(1, true, 0, 0, itself)) && !sameQuestion(p, line(1, true, 2, 1, itself)) &&
              !sameQuestion(line(1, true, 0, 0, itself), p) && !sameQuestion(p, Problem(p).keepOut(p.set() - 5)), "limits, players, speeds, angles, obstacles");
    const auto net = [](double u, double d) {   // two inputs along the same direction
        Model m;
        const Expr x = m.state("x");
        m.rate(x, m.control("u", Interval{-u, u}) + 2 * m.disturbance("d", Interval{-d, d}));
        return reach(m, x);
    };
    CHECK(sameQuestion(net(3, 1), net(1, 0)) && sameQuestion(net(3, 1), net(2, 0.5)) && !sameQuestion(net(3, 1), net(1, 1)) && !sameQuestion(net(1, 0.5), net(3, 1)) && !sameQuestion(net(3, 1), net(1, 0.5)),
          "what is left of two inputs, and whose it is");
    const auto grows = [](const char* name) {
        Model m;
        const Expr x = m.state(name);
        m.rate(x, m.control("u", Interval{-1 - m.time(), 1 + m.time()}));
        return reach(m, x);
    };
    CHECK(sameQuestion(grows("x"), grows("y")), "limits that change over time");
}

HJB_TEST(what_a_combination_says_about_itself) {
    const Analogue own(0, 0), shared(0, 3);
    const auto says = [](const Problem& p, const char* text) { return contains(decompose(p).describe(), text); };
    const Expr both = max(own.x[0], own.x[1]), one = min(own.x[0], own.x[1]), shared_both = max(shared.x[0], shared.x[1]), shared_one = min(shared.x[0], shared.x[1]);
    const char *const bound = "is a lower bound", *const way = "It counts on one part for the whole time", *const inputs = "It lets 'ds' do its worst to each part";
    CHECK(says(avoid(own.m, both), bound) && says(avoid(own.m, both), way) && !says(avoid(own.m, both), inputs), "a part for the whole time");
    const Problem end = Problem(avoid(shared.m, shared_both)).atTheEndOnly();
    CHECK(says(end, inputs) && !says(end, way), "a disturbance that acts on both");
    CHECK(says(reach(shared.m, shared_one), "is an upper bound") && says(reach(shared.m, shared_one), inputs) && !says(reach(shared.m, shared_one), way), "to reach one of them is enough");
    const char* const latest = "arrival times are the latest ones";
    CHECK(says(reach(shared.m, shared_one), latest) && !says(reach(own.m, one), latest) && !says(Problem(reach(shared.m, shared_one)).atTheEndOnly(), latest) && !says(avoid(shared.m, shared_both), latest),
          "and can come earlier than it says");
    Model gusts;   // two that act on both parts, and one that does not
    const Expr p = gusts.state("p"), q = gusts.state("q"), g1 = gusts.disturbance("g1", Interval{-1, 1}), g2 = gusts.disturbance("g2", Interval{-1, 1});
    gusts.rate(p, g1 + p * g2);
    gusts.rate(q, q * g1 + g2 + gusts.disturbance("g3", Interval{-1, 1}) * (1 + q));
    CHECK(says(reach(gusts, min(p, q)), "It lets 'g1' and 'g2' do their worst to each part, while they can only do one thing at a time"), "two of them");
    CHECK(says(reach(own.m, one), "V = min(V1, V2) is exact") && says(reach(own.m, one), "1: x1\n") && says(reach(own.m, one), "Part 2:\n4 -> 2 states"), "the parts");
}

// ---- how a set is read --------------------------------------------------------------------------------

HJB_TEST(sets_are_read_as_trees) {
    Model m;
    List x;
    for (const char* n : {"a", "b", "c"}) {
        x.push_back(m.state(n));
        m.rate(x.back(), m.control(std::string("u") + n, Interval{-1, 1}));
    }
    const Expr a = x[0], b = x[1], c = x[2], k = m.parameter("k", 0.5);
    struct Case { const char* what; Expr set; const char* sizes; const char* how; };
    const std::vector<Case> cases = {
        {"a union", min(a, b), "1+1", "V = min(V1, V2)"},
        {"three parts in a row", min(min(a, b), c), "1+1+1", "V = min(V1, V2, V3)"},
        {"nested", max(min(a, b), c), "1+1+1", "V = max(min(V1, V2), V3)"},
        {"a sign turns it round", -max(a, min(b, c)), "1+1+1", "V = min(V1, max(V2, V3))"},
        {"a difference", 2 - max(a, b), "1+1", "V = min(V1, V2)"},
        {"two signs", 1 - (2 - max(a, b)), "1+1", "V = max(V1, V2)"},
        {"summands and factors", 3 * (k + max(a, b) - m.time()) / 2 - 1, "1+1", "V = max(V1, V2)"},
        {"a negative factor", max(a, b) * -2, "1+1", "V = min(V1, V2)"},
        {"divided by one", max(a, b) / -2, "1+1", "V = min(V1, V2)"},
        {"a limit for all parts", max(min(a, b), -1), "1+1", "V = min(V1, V2)"},
        {"which depends on time", min(1 - m.time(), max(a, b)), "1+1", "V = max(V1, V2)"},
        {"a limit behind a sign", -max(min(a, b), -1), "1+1", "V = max(V1, V2)"},
        {"a limit alone", max(a, -1), "1", ""},
        {"what is inside of something else", hypot(max(a, 0), max(b, 0)) - 1, "2", ""},
        {"a summand with states", max(a, b) + c, "2", ""},
        {"a parameter that could be negative", max(a, b) * k, "2", ""},
        {"parts with the same states", max(max(-1 - a, a - 2), max(-3 - b, b - 1)), "1+1", "V = max(V1, V2)"},
        {"in any order", max(max(-1 - a, -3 - b), max(a - 2, b - 1)), "1+1", "V = max(V1, V2)"},
        {"and with fewer", max(max(hypot(a, b) - 1, a - 0.5), c), "2+1", "V = max(V1, V2)"},
        {"a part with the states of all others", max(max(min(a, b), c), hypot(a, b) - 1), "2+1", "V = max(V1, V2)"},
        {"after the others", max(max(max(a, b), c), hypot(a, b) - 1), "2+1", "V = max(V1, V2)"},
        {"parts of two unions", max(min(a, b), min(a - 1, b + 1)), "1+1+1+1", "V = max(min(V1, V2), min(V3, V4))"},
        {"a part inside of a part", min(max(a, 1 - a), b), "1+1", "V = min(V1, V2)"},
        {"nothing to split", max(-1 - a, a - 2), "1", ""},
    };
    Random r(5);
    for (const Case& t : cases) {
        const Plan plan = decompose(avoid(m, t.set).atTheEndOnly());
        // The parts together are the set.
        const auto data = hjb::detail::split(avoid(m, t.set).atTheEndOnly());
        double worst = 0;
        for (int n = 0; n < 200 && data; ++n) {
            const Vector at = r.vector(3, -4, 4);
            const Point p = pointAt(at, r(0, 5));
            const double together = valueOf(data->combination, [&](std::size_t i) { return hjb::detail::evaluate(data->parts[i].set(), p); });
            worst = std::max(worst, std::fabs(together - hjb::detail::evaluate(t.set, p)));
        }
        CHECK(sizes(plan) == t.sizes && contains(plan.describe(), t.how) && worst < 1e-12, "%s: %s, off by %.0e", t.what, sizes(plan).c_str(), worst);
    }
    // To solve both sides of a strip apart is wrong if the control has to keep both.
    CHECK(claim(stay(m, max(-1 - a, a - 2))) == "refused" && claim(stay(m, max(max(-1 - a, a - 2), b))) == "exact" && claim(stay(m, min(max(-1 - a, a - 2), b))) == "above",
          "a strip alone, and with another part");
    CHECK(claim(reach(m, max(-1 - a, a - 2))) == "refused" && claim(reach(m, min(max(-1 - a, a - 2), b))) == "exact", "the same if it has to be reached");
    Expr many = min(a, b);
    for (int n = 0; n < 12; ++n) many = max(min(many, a + n), min(many, b - n));   // 4096 parts, written with 48 operations
    CHECK(rejects([&] { decompose(avoid(m, many)); }, "more than 1000 parts"), "a formula that grows without end");
    Expr steps = a, flat = a;
    for (int n = 0; n < 45; ++n) steps = n % 2 ? max(steps, b - n) : min(steps, c + n);
    for (int n = 0; n < 45; ++n) flat = min(flat, b + n);
    CHECK(rejects([&] { decompose(avoid(m, steps)); }, "more than 40 levels") && sizes(decompose(avoid(m, flat))) == "1+1", "and one that is too deep, which a long union is not");
    CHECK(rejects([&] { decompose(reach(m, max(a, b))); }, "the parts 'a' and 'b' of the target cannot be solved one by one: each of them can be reached at another time") &&
              rejects([&] { decompose(reach(m, max(a, b))); }, "or atTheEndOnly()"), "what to do instead");
    const Expr turn = m.control("turn", Interval{-1, 1});
    m.rate(a, turn);
    m.rate(b, turn);
    CHECK(rejects([&] { decompose(avoid(m, min(a, b))); }, "the parts 'a' and 'b' of the unsafe set") && rejects([&] { decompose(avoid(m, min(a, b))); }, "the control 'turn'") &&
              rejects([&] { decompose(avoid(m, min(a, b))); }, "Use reduce()"), "the parts and the input that clash");
}

// Which parts are solved together does not depend on how the set is written, and nothing that can be split is refused.
HJB_TEST(parts_that_are_solved_together) {
    struct Case { const char* what; Problem problem; const char *sizes, *claim; };
    Model m;
    const Expr x = m.state("x"), y = m.state("y"), h = m.angle("h"), z = m.state("z"), w = m.state("w");
    m.rate(x, cos(h));
    m.rate(y, sin(h));
    m.rate(h, m.control("turn", Interval{-1, 1}));
    m.rate(z, w);
    m.rate(w, m.control("lift", Interval{-1, 1}));
    const Expr floor = 2 - abs(z), d1 = hypot(x - 1, y) - 1, d2 = hypot(x, y - 3) - 1, box = max(abs(x) - 1, abs(y) - 1);
    const auto smaller = [](const Expr& a, const Expr& b) { return 0.5 * (a + b - abs(a - b)); };   // min(a, b), but not for the library
    std::vector<Case> cases = {
        {"a square room with a floor and a ceiling", avoid(m, min(min(5 - abs(x), 5 - abs(y)), floor)), "3+2", "exact"},
        {"the same in one formula", avoid(m, min(smaller(5 - abs(x), 5 - abs(y)), floor)), "3+2", "exact"},
        {"written with its six sides", avoid(m, min(min(min(5 - x, 5 + y), min(2 + z, 5 + x)), min(2 - z, 5 - y))), "3+2", "exact"},
        {"two pillars and a floor", avoid(m, min(min(d1, floor), d2)), "3+2", "exact"},
        {"two pillars up to some height", avoid(m, max(min(d1, d2), abs(z) - 1)), "3+2", "below"},
        {"a box below a ceiling", stay(m, max(box, z - 1)), "3+2", "exact"},
        {"a hole in a box", avoid(m, min(max(abs(x) - 1, abs(y) - 1), min(1.5 - abs(x), floor))), "3+2", "exact"},
        {"nothing but pillars", avoid(m, min(d1, d2)), "", "refused"},
    };
    // A ring of controls: every two neighbours share one, so that all five parts belong together, whatever the order.
    Model ring;
    List s, u;
    for (int i = 0; i < 6; ++i) s.push_back(ring.state("s" + std::to_string(i)));
    for (int i = 0; i < 6; ++i) u.push_back(ring.control("u" + std::to_string(i), Interval{-1, 1}));
    for (std::size_t i = 0; i < 5; ++i) ring.rate(s[i], u[i] + s[i] * u[(i + 1) % 5]);
    ring.rate(s[5], u[5]);
    cases.push_back({"a chain", stay(ring, max(max(max(s[0], s[2]), max(s[4], s[5])), max(s[1], s[3]))), "5+1", "exact"});
    cases.push_back({"and nothing else", stay(ring, max(max(max(s[0], s[2]), s[4]), max(s[1], s[3]))), "", "refused"});

    // To reach one of several exits. With a wind that acts on all of them, and a pillar that every part has to see, only the whole is exact.
    for (const double gust : {0.0, 0.3}) {
        Model n;
        const Expr p = n.state("p"), q = n.state("q"), a = n.angle("a");
        const List wind = gust > 0 ? n.disturbance("wind", Ball{2, gust}) : List{0.0, 0.0};
        n.rate(p, cos(a) + wind[0]);
        n.rate(q, sin(a) + wind[1]);
        n.rate(a, n.control("turn", Interval{-1, 1}));
        const Problem exits = reach(n, min(min(3 - p, 3 - q), 3 + p));
        const Expr pillar = hypot(p, q) - 1;
        cases.push_back({"three exits", exits, "2+2", gust > 0 ? "above" : "exact"});
        cases.push_back({"behind a pillar", Problem(exits).keepOut(pillar), gust > 0 ? "3" : "3+3", "exact"});
        cases.push_back({"at the end", Problem(exits).keepOut(pillar).atTheEndOnly(), gust > 0 ? "3" : "3+3", "exact"});
    }
    {
        // Nobody steers: the same states are solved once, however the set is written.
        Model n;
        const Expr p = n.state("p"), q = n.state("q"), a = n.angle("a");
        n.rate(p, 1 + cos(a));   // so that no disc can be turned round its centre
        n.rate(q, sin(a));
        n.rate(a, n.disturbance("turn", Interval{-1, 1}));
        const Expr disc = hypot(p, q) - 1, other = hypot(p - 3, q) - 1;
        cases.push_back({"two discs without a control", avoid(n, min(disc, other)), "3", "exact"});
        cases.push_back({"and a part with fewer states", avoid(n, min(min(p - 7, disc), other)), "3", "exact"});
        cases.push_back({"a strip without a control", stay(n, max(p - 1, -1 - p)), "2", "exact"});
    }
    for (const Case& c : cases) {
        const std::string says = claim(c.problem), found = says == "refused" ? "" : sizes(decompose(c.problem));
        CHECK(says == c.claim && found == c.sizes, "%s: %s, %s", c.what, found.c_str(), says.c_str());
    }

    {
        // The obstacle adds a state to the first part, which the second one has. That is no reason to join them. The first and
        // the last one share a control.
        Model n;
        const Expr p = n.state("p"), q = n.state("q"), r = n.state("r"), push = n.control("push", Interval{-1, 1});
        n.rate(p, push);
        n.rate(q, n.disturbance("gust", Interval{-1, 1}));
        n.rate(r, -push);
        const Problem all = reach(n, max(max(p, q), r)).keepOut(-5 - p - q).atTheEndOnly();
        CHECK(claim(all) == "exact" && sizes(decompose(all)) == "3+1", "an obstacle for one of them: %s, %s", claim(all).c_str(), sizes(decompose(all)).c_str());
    }

    // The search looks at pairs of parts, but reduces only those that could need the same states.
    Expr discs = z;
    for (int i = 0; i < 150; ++i) discs = min(discs, hypot(x - i, y - 0.1 * i * i) - 1);
    const auto start = std::chrono::steady_clock::now();
    const Plan many = decompose(reach(m, discs));
    const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    CHECK(many.leaves().size() == 151 && seconds < 20, "150 discs and a height in %.1f s", seconds);
    const auto then = std::chrono::steady_clock::now();
    const std::string around = sizes(decompose(avoid(m, min(discs, floor))));
    const double more = std::chrono::duration<double>(std::chrono::steady_clock::now() - then).count();
    CHECK(around == "2+3" && more < 20, "around 150 pillars, below a ceiling, in %.1f s", more);
}

// ---- answers for parts that are known in advance ----------------------------------------------------------

namespace {

/// An answer for states between -10 and 10 and for 2 s, which depends on the last state z of its problem: V(z, time to go).
class KnownPart : public hjb::detail::PolicySolution {
public:
    using Function = std::function<double(double, double)>;
    KnownPart(Problem p, Function v) : V(std::move(v)), problem_(std::move(p)), game_(problem_.model(), problem_.goal()),
        grid_(hjb::Grid::create(problem_.model().dim(), {-10, -10}, {10, 10}, {201, 201}, {hjb::BoundaryType::ExtrapolateClamped, hjb::BoundaryType::ExtrapolateClamped})) {}

    const Problem& problem() const override { return problem_; }
    double horizon() const override { return done ? INFINITY : 2; }
    bool settled() const override { return done; }
    hjb::Bounds value(const Vector& z) const override {
        const double v = V(z.back(), 2);
        return !covers(z.back()) ? hjb::Bounds{} : hjb::Bounds{v <= -cut ? -INFINITY : v, v >= cut ? INFINITY : v};
    }
    Verdict verdict(const Vector& z, double margin) const override { return verdictOverBox(z, z, margin); }
    Verdict verdictOverBox(const Vector& lo, const Vector& hi, double margin) const override {   // V must be monotone
        if (lo.back() > 10 || hi.back() < -10) return Verdict::OutsideGrid;
        const bool avoid = problem_.goal() == Goal::Avoid;
        const double sign = avoid ? 1 : -1, worst = std::min(sign * V(lo.back(), 2), sign * V(hi.back(), 2)), least = margin < 0 ? 0.05 : margin;
        if (worst <= -least) return Verdict::NotGuaranteed;
        return !covers(lo.back()) || !covers(hi.back()) ? Verdict::OutsideGrid : worst > least ? Verdict::Guaranteed : Verdict::Undecided;
    }
    Vector gradient(const Vector& z) const override { return slope(z, 2); }
    hjb::detail::Policy policy(const Vector& z, double remaining) const override {
        if (remaining < 0 && !done && arrivalKind() != hjb::ArrivalKind::TravelTime) throw std::logic_error("how much time is left?");
        return {slope(z, remaining < 0 ? 2 : remaining), Vector(z.size()), remaining < 0 ? 0 : 2 - remaining, false};
    }
    hjb::BestInputs inputs(const Vector& z, double remaining) const override {
        const hjb::detail::Policy p = policy(z, remaining);
        return game_.bestInputs(pointAt(z, p.time), p.slope.data(), p.noise.data());
    }
    hjb::ArrivalKind arrivalKind() const override {
        return problem_.goal() != Goal::Reach || problem_.endOnly() ? hjb::ArrivalKind::None : moving ? hjb::ArrivalKind::LatestDeparture : hjb::ArrivalKind::TravelTime;
    }
    double arrival(const Vector& z) const override {
        if (arrivalKind() == hjb::ArrivalKind::None) throw std::logic_error("no arrival");
        return covers(z.back()) && z.back() <= 2 * speed ? std::max(z.back() / speed, 0.0) : INFINITY;
    }
    std::string report() const override { return "a known answer\n"; }
    Moment moment(const Vector& z, double remaining) const override {
        if (kept.size() < 2) throw std::logic_error("V was not kept");
        return {V(z.back(), remaining), slope(z, remaining), (V(z.back(), remaining + 1e-6) - V(z.back(), remaining - 1e-6)) / 2e-6};
    }
    Vector times() const override { return kept; }
    double errorBetweenTimes(double height) const override { return height * speed; }
    Extent extent() const override { return {speed, 10 - speed, speed / 10}; }
    double solvedFor() const override { return 2 * speed; }
    double cellOfValue(const Vector& z) const override { return 0.1 * std::fabs(slope(z, 2).back()); }
    OfSets cellOfSets(const Vector&, double) const override { return {0.1 * speed, 0.3 / speed}; }
    const hjb::Grid& grid() const override { return grid_; }
    const hjb::ArrayND& values() const override { return empty_; }
    const hjb::ArrayND& arrivals() const override { return empty_; }

    Function V;
    double speed = 1, cut = INFINITY;
    Vector kept = {0, 1, 2};
    bool done = false, moving = false;

private:
    static bool covers(double z) { return std::fabs(z) <= 10; }
    Vector slope(const Vector& z, double t) const {
        if (!covers(z.back())) throw std::out_of_range("outside the grid");
        Vector out(z.size());
        out.back() = (V(z.back() + 1e-6, t) - V(z.back() - 1e-6, t)) / 2e-6;
        return out;
    }
    Problem problem_;
    Game game_;
    hjb::Grid grid_;
    hjb::ArrayND empty_;
};

/// The parts of a problem, each with a known V in its one state.
struct KnownParts {
    std::shared_ptr<const Plan::Data> plan;
    std::vector<std::shared_ptr<KnownPart>> parts, moments;

    KnownParts(const Problem& p, const std::vector<KnownPart::Function>& v, const std::vector<KnownPart::Function>& at_the_end = {}) : plan(hjb::detail::split(p)) {
        for (std::size_t i = 0; i < plan->leaves.size(); ++i) {
            const Problem& leaf = plan->leaves[i].problem();
            parts.push_back(std::make_shared<KnownPart>(leaf, v.at(i)));
            if (!at_the_end.empty()) moments.push_back(std::make_shared<KnownPart>(Problem(leaf).atTheEndOnly(), at_the_end.at(i)));
        }
    }
    std::shared_ptr<const hjb::ValueFunction> answer() const {
        std::vector<std::shared_ptr<const hjb::detail::LeafAnswer>> answers, ends;
        std::vector<std::size_t> solves;   // one for each
        for (std::size_t i = 0; i < parts.size(); ++i) {
            solves.push_back(i);
            answers.push_back(lifted(plan->parts[i], plan->leaves[i], parts[i]));
            if (!moments.empty()) ends.push_back(lifted(Problem(plan->parts[i]).atTheEndOnly(), plan->leaves[i], moments[i]));
        }
        return hjb::detail::combine(plan, answers, ends, solves, "some notes\n", {plan->original.model(), {}});
    }
};

/// n states with one control and one disturbance each, and a control and a disturbance that act on all of them if they have a size.
struct Lines {
    Model m;
    List x;
    explicit Lines(int n, double shared_u = 0, double shared_d = 0) {
        for (int i = 0; i < n; ++i) x.push_back(m.state("x" + std::to_string(i + 1)));
        const Expr us = shared_u > 0 ? m.control("us", Interval{-shared_u, shared_u}) : Expr(0.0),
                   ds = shared_d > 0 ? m.disturbance("ds", Interval{-shared_d, shared_d}) : Expr(0.0);
        for (int i = 0; i < n; ++i)
            m.rate(x[std::size_t(i)], m.control("u" + std::to_string(i + 1), Interval{-1, 1}) + m.disturbance("d" + std::to_string(i + 1), Interval{-1, 1}) + us + ds);
    }
};

} // namespace

// Every combination of what can be known about two or three parts, against what follows for the whole: the verdict must be
// "guaranteed" or "not guaranteed" where all values that are possible agree, and only there.
HJB_TEST(verdicts_of_combined_answers) {
    struct Object { const char* name; Goal goal; bool end_only; };
    const Object objects[] = {{"avoid", Goal::Avoid, false}, {"avoid at the end", Goal::Avoid, true}, {"stay", Goal::Stay, false}, {"stay at the end", Goal::Stay, true},
                              {"reach", Goal::Reach, false}, {"reach at the end", Goal::Reach, true}};
    const Vector states = {-3, -0.7, 0.01, 0.7, 3, 20};   // V of a part is its state, more or less, and 20 is outside the grid
    int plans = 0, checked = 0, decided = 0, wrong = 0, wrong_box = 0, wrong_values = 0;
    for (const Object& o : objects)
        for (const double shared_d : {0.0, 1.0})
            for (const int shape : {0, 1, 2, 3}) {
                const Lines s(3, 0, shared_d);
                const auto combine = [&](const auto& a, const auto& b, const auto& c) {
                    using std::max; using std::min;
                    return shape == 0 ? max(max(a, b), c) : shape == 1 ? min(min(a, b), c) : shape == 2 ? max(min(a, b), c) : min(max(a, b), c);
                };
                Problem p(s.m, o.goal, combine(s.x[0], s.x[1], s.x[2]));
                if (o.end_only) p.atTheEndOnly();
                if (claim(p) == "refused") continue;
                ++plans;
                // On the way V is at most the payoff at the start, and for Stay at least. The parts know V up to 0.02.
                const double way = o.end_only ? 0 : o.goal == Goal::Stay ? 1 : -1;
                const auto v = [&](double z, double) { return z + 0.5 * way; };
                const KnownParts known(p, {v, v, v});
                const auto answer = known.answer();
                const Relation relation = known.plan->relation;
                const bool avoid = o.goal == Goal::Avoid;
                for (const double a : states) for (const double b : states) for (const double c : states) {
                    // The values of V that are possible, and the payoff at the start: a part outside its grid can have any V, and one whose V
                    // is close to 0 both signs. Where a combination is only a bound, V can be as far on the other side as the start allows.
                    struct Possible { Vector v; double start; };
                    const std::function<Possible(const hjb::detail::Combination&)> of = [&](const hjb::detail::Combination& node) -> Possible {
                        if (node.parts.empty()) {
                            const double z = Vector{a, b, c}[node.leaf];
                            return {z > 10 ? Vector{way > 0 ? z : -9, 9} : std::fabs(v(z, 0)) < 0.05 ? Vector{-0.04, 0.04} : Vector{v(z, 0)}, z};
                        }
                        Possible all = of(node.parts[0]);
                        const auto extreme = [&](double p, double q) { return node.largest ? std::max(p, q) : std::min(p, q); };
                        for (std::size_t k = 1; k < node.parts.size(); ++k) {
                            const Possible more = of(node.parts[k]);
                            Vector both;
                            for (const double p : all.v) for (const double q : more.v) both.push_back(extreme(p, q));
                            all = {both, extreme(all.start, more.start)};
                        }
                        if (node.exact) return all;
                        const bool limited = !o.end_only && o.goal != Goal::Reach;
                        for (const double p : Vector(all.v))
                            all.v.push_back(node.largest ? limited ? std::max(p, all.start) : 9 : limited ? std::min(p, all.start) : -9);
                        return all;
                    };
                    bool good = false, bad = false;
                    for (const double e : of(known.plan->combination).v) (avoid ? e > 0 : e <= 0) ? good = true : bad = true;
                    const Verdict verdict = answer->verdict({a, b, c}, -1);
                    const bool outside = std::max({a, b, c}) > 10;
                    const bool right = verdict == Verdict::Guaranteed ? !bad : verdict == Verdict::NotGuaranteed ? !good :
                                       good && bad && (verdict == Verdict::OutsideGrid ? outside : verdict == Verdict::Undecided);
                    wrong += !right;
                    decided += verdict == Verdict::Guaranteed || verdict == Verdict::NotGuaranteed;
                    if (!right && wrong < 4) CHECK(false, "%s, shape %d, relation %d, at %g %g %g: verdict %d, good %d, bad %d", o.name, shape, int(relation), a, b, c, int(verdict), good, bad);
                    const bool same = answer->verdictOverBox({a, b, c}, {a, b, c}, -1) == verdict;
                    if (!same && ++wrong_box < 4) CHECK(false, "%s, shape %d, relation %d, at %g %g %g: verdict %d, box %d", o.name, shape, int(relation), a, b, c, int(verdict), int(answer->verdictOverBox({a, b, c}, {a, b, c}, -1)));
                    ++checked;
                    if (outside) continue;
                    const hjb::Bounds range = answer->value({a, b, c});
                    const double combined = combine(v(a, 0), v(b, 0), v(c, 0));
                    wrong_values += !(range.lower <= combined && range.upper >= combined) || (relation == Relation::Exact && range.lower != range.upper) ||
                                    (relation != Relation::Upper && range.lower != combined) || (relation != Relation::Lower && range.upper != combined);
                }
            }
    CHECK(plans == 6 * 2 * 4 - 6 && wrong == 0, "%d plans, %d states, %d decided, %d wrong verdicts", plans, checked, decided, wrong);
    CHECK(wrong_box == 0 && wrong_values == 0, "%d other verdicts for a box without a size, %d wrong values", wrong_box, wrong_values);
}

// Over a box, the least certain verdict counts. Where one part is enough, each can fail at another state of the box, which is no
// failure of the whole.
HJB_TEST(boxes_of_combined_answers) {
    const Lines s(3);
    const auto same = [](double z, double) { return z; };
    const auto falling = [](double z, double) { return -z; };
    Random r(8);
    int certain = 0, undecided = 0, wrong = 0;
    for (const bool avoid : {true, false})
        for (const int shape : {0, 1, 2, 3}) {
            const Expr a = s.x[0], b = -s.x[1], c = s.x[2];
            const Expr set = shape == 0 ? max(max(a, b), c) : shape == 1 ? min(min(a, b), c) : shape == 2 ? max(min(a, b), c) : min(max(a, b), c);
            const auto answer = KnownParts(avoid ? hjb::avoid(s.m, set) : stay(s.m, set), {same, falling, same}).answer();
            for (int n = 0; n < 300; ++n) {
                const Vector lo = r.vector(3, -3, 3);
                Vector hi = lo;
                for (double& h : hi) h += r(0, 2);
                const Verdict box = answer->verdictOverBox(lo, hi, 0.0);
                bool all_good = true, one_bad = false;
                for (int k = 0; k < 27; ++k) {
                    Vector x = lo;
                    for (int i = 0, rest = k; i < 3; ++i, rest /= 3) x[std::size_t(i)] += 0.5 * (rest % 3) * (hi[std::size_t(i)] - lo[std::size_t(i)]);
                    const Verdict v = answer->verdict(x, 0.0);
                    all_good = all_good && v == Verdict::Guaranteed;
                    one_bad = one_bad || v == Verdict::NotGuaranteed;
                }
                wrong += box == Verdict::Guaranteed ? !all_good : box == Verdict::NotGuaranteed ? !one_bad : box == Verdict::OutsideGrid;
                (box == Verdict::Undecided ? undecided : certain) += 1;
            }
        }
    CHECK(wrong == 0 && certain > 1500, "%d boxes decided, %d not, %d wrong", certain, undecided, wrong);
    // Two parts that fail at different states of the box, and one of them is always good.
    Model m;
    const Expr x = m.state("x"), y = m.state("y");
    m.rate(x, m.control("ux", Interval{-1, 1}));
    m.rate(y, m.control("uy", Interval{-1, 1}));
    const KnownParts apart(Problem(avoid(m, max(x, -(x + y)))).atTheEndOnly(), {same, falling});
    const Vector from = {-1, -0.5}, to = {1, -0.5};
    CHECK(apart.plan->relation == Relation::Exact && apart.parts.size() == 2 && apart.answer()->verdictOverBox(from, to, 0) != Verdict::NotGuaranteed &&
              apart.answer()->verdict(from, 0) == Verdict::Guaranteed && apart.answer()->verdict(to, 0) == Verdict::Guaranteed && apart.answer()->verdict({0.25, -0.5}, 0) == Verdict::Guaranteed,
          "parts that never fail together: %d", int(apart.answer()->verdictOverBox(from, to, 0)));
    // Between two sets of states where one part is enough each.
    const auto answer = KnownParts(avoid(s.m, max(s.x[0], s.x[1])), {same, same}).answer();
    CHECK(answer->verdict({-1, 1, 0}, 0) == Verdict::Guaranteed && answer->verdict({1, -1, 0}, 0) == Verdict::Guaranteed &&
              answer->verdictOverBox({-1, -1, 0}, {1.5, 1.5, 0}, 0) == Verdict::Undecided && answer->verdictOverBox({-1.5, -1.5, 0}, {1, 1, 0}, 0) == Verdict::NotGuaranteed,
          "and if the state in the middle fails, that is known");
    CHECK(answer->verdictOverBox({1, -30, 0}, {2, 30, 0}, 0) == Verdict::Guaranteed && answer->verdictOverBox({-3, 20, 0}, {-2, 30, 0}, 0) == Verdict::OutsideGrid, "outside one of the grids");
}

HJB_TEST(inputs_of_combined_answers) {
    // Every input follows the part that decides, among those on which it acts.
    const auto up = [](double z, double) { return z; };
    const auto signs = [](const hjb::BestInputs& i) {
        std::string out;
        for (const auto* player : {&i.control, &i.disturbance})
            for (const auto& input : *player) out += " " + input.first + (input.second[0] > 0 ? "+" : input.second[0] < 0 ? "-" : "0");
        return out + (controlClear(i) ? "" : " control?") + (disturbanceClear(i) ? "" : " disturbance?");
    };
    const auto down = [](double z, double) { return -z; };
    {
        // The unsafe set is an intersection. The control keeps out of one part, and the disturbance has to beat both.
        const Lines s(2, 1, 1);
        const auto answer = KnownParts(avoid(s.m, max(s.x[0], -s.x[1])), {up, down}).answer();
        const auto at = [&](double a, double b) { return signs(answer->inputs({a, b}, 2)); };
        CHECK(at(2, 1) == " u1+ u2- us+ d1- d2+ ds-" && at(1, -2) == " u1+ u2- us- d1- d2+ ds+", "avoid:%s and%s", at(2, 1).c_str(), at(1, -2).c_str());
        CHECK(answer->gradient({2, 1}) == Vector({1, 0}) || near(answer->gradient({2, 1})[0], 1, 1e-6), "the slope of the part that decides");
        CHECK(near(answer->gradient({1, -2})[1], -1, 1e-6) && answer->gradient({1, -2})[0] == 0, "and of the other one");
        CHECK(at(20, -2) == " u10 u2- us- d10 d2+ ds+ control? disturbance?", "one part outside of its grid, for whose inputs nothing is known:%s", at(20, -2).c_str());
        CHECK(throws<std::out_of_range>([&] { at(20, 20); }) && throws<std::out_of_range>([&] { answer->gradient({20, 20}); }), "both outside");
    }
    {
        // A union: the control has to keep out of all parts, with inputs of their own.
        const Lines s(2, 0, 1);
        const auto answer = KnownParts(avoid(s.m, min(s.x[0], -s.x[1])), {up, down}).answer();
        const auto at = [&](double a, double b) { return signs(answer->inputs({a, b}, 2)); };
        CHECK(at(2, -1) == " u1+ u2- d1- d2+ ds+" && at(1, -2) == " u1+ u2- d1- d2+ ds-", "avoid a union:%s and%s", at(2, -1).c_str(), at(1, -2).c_str());
        CHECK(throws<std::out_of_range>([&] { at(20, -1); }), "no answer if one part is outside of its grid");
    }
    {
        // What to reach first is a question of time, not of V.
        const Lines s(2, 1, 0);
        KnownParts known(reach(s.m, min(s.x[0], s.x[1])), {up, up});
        known.parts[1]->speed = 4;
        const auto answer = known.answer();
        const auto at = [&](double a, double b) { return signs(answer->inputs({a, b}, -1)); };
        CHECK(near(answer->arrival({1, 3}), 0.75, 1e-12) && near(answer->arrival({1, 5}), 1, 1e-12) && std::isinf(answer->arrival({3, 9})) && answer->arrival({20, 3}) == 0.75 &&
                  answer->arrival({1, 20}) == 1 && std::isinf(answer->arrival({20, 20})), "arrival times");
        CHECK(!dynamic_cast<const hjb::detail::Details&>(*answer).canArriveEarlier(), "which are exact");
        const Lines gusty(2, 0, 1);
        const auto bound = KnownParts(reach(gusty.m, min(gusty.x[0], gusty.x[1])), {up, up}).answer();
        CHECK(dynamic_cast<const hjb::detail::Details&>(*bound).canArriveEarlier(), "and not with a disturbance for both");
        CHECK(answer->arrivalKind() == hjb::ArrivalKind::TravelTime && known.plan->relation == Relation::Exact, "of a union");
        known.parts[0]->V = down;   // so that the inputs show which part they follow
        CHECK(at(1, 3) == " u1+ u2- us- d1- d2+" && at(1, 5) == " u1+ u2- us+ d1- d2+", "follow the time:%s and%s", at(1, 3).c_str(), at(1, 5).c_str());
        // The grids of two parts need not cover the same states. The inputs of the part of which nothing is known do not matter.
        known.parts[1]->V = [](double z, double) { return z - 8; };
        CHECK(answer->verdict({20, 3}, 0) == Verdict::Guaranteed && at(20, 3) == " u10 u2- us- d10 d2+ control? disturbance?" && at(1, 20) == " u1+ u20 us+ d1- d20 control? disturbance?",
              "outside the grid of one part:%s and%s", at(20, 3).c_str(), at(1, 20).c_str());
        CHECK(at(3, 20) == " u1+ u20 us+ d1- d20 control? disturbance?" && throws<std::out_of_range>([&] { at(20, 20); }), "also where the other one cannot be reached:%s", at(3, 20).c_str());
        known.parts[0]->V = up;
        known.parts[1]->V = down;
        CHECK(at(9, 9.5) == " u1- u2+ us+ d1+ d2-", "or V if there is none:%s", at(9, 9.5).c_str());
    }
    {
        // With another time to go, another part can decide.
        const Lines s(2, 1, 0);
        KnownParts known(avoid(s.m, max(s.x[0], s.x[1])), {[](double z, double t) { return z - t; }, [](double z, double) { return 1 - 0.1 * z; }});
        const auto answer = known.answer();
        const auto& details = dynamic_cast<const hjb::detail::Details&>(*answer);
        const auto us = [&](double remaining) { return answer->inputs({2, 0}, remaining).control.at("us")[0]; };
        CHECK(us(0.5) == 1 && us(1.5) == -1 && us(-1e-12) == 1, "2 - t against 1");
        CHECK(throws<std::logic_error>([&] { us(-1); }) && throws<std::logic_error>([&] { us(3); }) && throws<std::logic_error>([&] { us(NAN); }), "the time that is left has to be known");
        known.parts[0]->kept = known.parts[1]->kept = {2};
        CHECK(us(2) == -1, "V for the whole time is known without any that was kept");
        known.parts[0]->kept = known.parts[1]->kept = {0, 1, 2};
        // What a filter asks for: the part that decides, with this time to go.
        const auto moment = [&](double remaining) {
            const auto of = details.madeOf({2, 0}, remaining);
            const auto& part = dynamic_cast<const hjb::detail::Details&>(*of.at(0));
            return of.size() == 1 && !of[0]->settled() ? part.moment({2, 0}, remaining) : hjb::detail::Details::Moment{of[0]->value({2, 0}).lower, {}, 0};
        };
        const auto early = moment(0.5), late = moment(1.5);
        CHECK(near(early.value, 1.5, 1e-9) && near(early.growth, -1, 1e-6) && near(early.slope[0], 1, 1e-6) && late.value == 1 && late.growth == 0 && near(late.slope[1], -0.1, 1e-6), "V at one moment");
        CHECK(details.times() == Vector({0, 1, 2}) && details.solvedFor() == 2 && answer->horizon() == 2 && !answer->settled(), "the times");
        CHECK(near(details.cellOfValue({5, 0}), 0.1, 1e-6) && near(details.cellOfValue({2, 0}), 0.01, 1e-6) && details.cellOfValue({20, 20}) == 0, "V over a cell, of the part that decides");
        known.parts[1]->speed = 3;
        CHECK(near(details.cellOfSets({5, 0}, 0).set, 0.3, 1e-9) && near(details.cellOfSets({5, 0}, 0).obstacle, 0.3, 1e-9) && details.solvedFor() == 6, "the largest of all parts");
        const auto extent = details.extent();
        CHECK(extent.cell == 1 && extent.height == 7 && near(extent.least_margin, 0.3, 1e-12) && details.errorBetweenTimes(2) == 6, "and what holds for all parts");
        known.parts[0]->speed = 5;
        CHECK(near(details.cellOfSets({5, 0}, 0).set, 0.5, 1e-9) && details.solvedFor() == 10, "whichever that is");
        known.parts[0]->speed = 1;
        // One part has settled: it holds for any time.
        known.parts[1]->done = true;
        CHECK(details.errorBetweenTimes(2) == 2, "and has no error in time");
        CHECK(answer->horizon() == 2 && !answer->settled() && us(1.5) == -1 && moment(1.5).slope.empty(), "one part has settled");
        known.parts[1]->V = [](double z, double t) { return 1.2 - 0.1 * z - 0.1 * t; };
        CHECK(near(moment(1.5).value, 1, 1e-12) && moment(1.5).slope.empty(), "at its last value");
        CHECK(us(0.96) == 1, "which counts at every time, and not the larger ones before: 1.04 against 1, not 1.104");
        known.parts[1]->done = false;
        known.parts[0]->done = true;
        known.parts[0]->kept = {0, 1};
        CHECK(answer->horizon() == 2 && !answer->settled() && details.times().size() == 3, "or the other one");
        known.parts[1]->done = true;
        CHECK(answer->settled() && std::isinf(answer->horizon()) && us(-1) == -1, "both have");
        // V is cut off far from the edge of the set.
        known.parts[1]->cut = 0.9;
        CHECK(answer->value({2, 0}).upper == 2 && answer->value({2, 0}).lower == 1 && us(-1) == -1, "beyond a cut, the lower bound still decides");
    }
    {
        // The part x1 of a union matters only as long as it is the smaller one.
        Model m;
        List x;
        const Expr ds = m.disturbance("ds", Interval{-1, 1});
        for (const char* n : {"x0", "x1", "x2"}) x.push_back(m.state(n));
        m.rate(x[0], 0.0);
        m.rate(x[1], ds);
        m.rate(x[2], ds);
        const auto answer = KnownParts(avoid(m, max(min(x[0], x[1]), -x[2])), {up, up, down}).answer();
        const auto push = [&](const Vector& at) { return answer->inputs(at, 2).disturbance.at("ds")[0]; };
        CHECK(push({0.5, 3, -1}) == 1 && push({3, 2, -1}) == -1 && push({0.5, 3, -0.2}) == -1, "a disturbance on two of three parts");
        // An input that nothing depends on has no preference that could be missing.
        const Expr idle = m.state("idle");
        m.rate(idle, m.control("spare", Interval{-1, 1}));
        const hjb::BestInputs best = KnownParts(avoid(m, max(x[1], -x[2])), {up, down}).answer()->inputs({0, 2, -1, 0}, 2);
        CHECK(best.control.at("spare")[0] == 0 && controlClear(best) && best.disturbance.at("ds")[0] == -1 && disturbanceClear(best), "a control without an effect");
    }
    {
        // A target that moves, and one that does not.
        const Lines s(2, 1, 0);
        KnownParts known(reach(s.m, min(s.x[0], s.x[1])), {up, [](double z, double t) { return z - t; }});
        known.parts[1]->moving = true;
        const auto answer = known.answer();
        CHECK(answer->arrivalKind() == hjb::ArrivalKind::LatestDeparture && throws<std::logic_error>([&] { answer->inputs({1, 1.5}, -1); }), "together they have a latest departure");
        CHECK(near(answer->arrival({1, 1.5}), 1, 1e-12) && answer->inputs({1, 1.5}, 1).control.at("us")[0] == -1, "the first of both");
        CHECK(answer->verdict({-20, 20}, 0) == Verdict::Guaranteed && answer->inputs({-20, 20}, 1).control.at("u1")[0] == 0 && throws<std::out_of_range>([&] { answer->inputs({20, 20}, 1); }),
              "a state that is in one of them needs no grid");
        const auto end = KnownParts(reach(s.m, min(s.x[0], s.x[1])).atTheEndOnly(), {up, up}).answer();
        CHECK(end->arrivalKind() == hjb::ArrivalKind::None && throws<std::logic_error>([&] { end->arrival({1, 1}); }), "and none at the end only");
    }
}

// Where the control has to win on all parts, a filter has to look after all of them, and else after the best one.
HJB_TEST(filters_of_combined_answers) {
    const Lines s(3);   // x' = u + d with |d| <= 1, so that V >= 0.1 needs u >= 1 - 2 (V - 0.1) at the rate 2
    const auto same = [](double z, double) { return z; };
    const auto filtered = [&](const Expr& set, const Vector& x, std::string* message = nullptr) {
        KnownParts known(avoid(s.m, set), std::vector<KnownPart::Function>(hjb::detail::split(avoid(s.m, set))->leaves.size(), same));
        for (const auto& p : known.parts) p->done = true;
        const hjb::FilterResult r = hjb::SafetyFilter({known.answer()}, 2, 0.1)(x, {{"u1", {-1}}, {"u2", {-1}}, {"u3", {-1}}});
        if (message) *message = r.message;
        return Vector{r.control.at("u1")[0], r.control.at("u2")[0], r.control.at("u3")[0], double(r.feasible)};
    };
    const auto is = [](const Vector& a, const Vector& b) {
        double most = 0;
        for (std::size_t i = 0; i < b.size(); ++i) most = std::max(most, std::fabs(a.at(i) - b[i]));
        return most < 1e-4;
    };
    const Expr a = s.x[0], b = s.x[1], c = s.x[2];
    const Vector corner = {0.2, 0.3, 0.4};
    CHECK(is(filtered(min(min(a, b), c), corner), {0.8, 0.6, 0.4, 1}), "three walls at once");
    CHECK(is(filtered(max(max(a, b), c), corner), {-1, -1, 0.4, 1}), "of three ways out, the best one is enough");
    CHECK(is(filtered(min(max(a, b), c), corner), {-1, 0.6, 0.4, 1}) && is(filtered(min(max(a, b), c), {0.4, 0.3, 0.2}), {0.4, -1, 0.8, 1}), "the best part of one, and the other one");
    CHECK(is(filtered(max(min(a, b), c), {0.4, 0.3, 0.2}), {0.4, 0.6, -1, 1}) && is(filtered(max(min(a, b), c), corner), {-1, -1, 0.4, 1}), "either both or the third");
    CHECK(is(filtered(max(min(a, b), c), {20, 0.3, 0.2}), {-1, -1, 0.8, 1}) && is(filtered(max(a, b), {20, 0.3, 0}), {-1, 0.6, -1, 1}), "a part outside its grid counts for nothing, if another one is enough");
    std::string message;
    CHECK(is(filtered(min(min(a, b), c), {0.05, 0.3, 0.4}, &message), {1, 0.6, 0.4, 0}) && contains(message, "for the part 'x1': V = 0.05"), "%s", message.c_str());
    CHECK(filtered(min(a, b), {0.3, 20, 0}, &message)[3] == 0 && contains(message, "outside the grid of the part 'x2'"), "%s", message.c_str());
    CHECK(filtered(max(a, b), {20, 20, 0}, &message)[3] == 0 && contains(message, "The state is outside the grid, where"), "%s", message.c_str());
    {
        // The other way round, and besides another answer. V <= -0.1 needs u <= -1 + 2 (-0.1 - V).
        const auto answer = [&](const Expr& set) {
            KnownParts known(stay(s.m, set), {same, same});
            for (const auto& p : known.parts) p->done = true;
            return known.answer();
        };
        const hjb::FilterResult r = hjb::SafetyFilter({answer(min(a, b)), answer(max(b, c))}, 2, 0.1)({-0.4, -0.2, -0.05}, {{"u1", {1}}, {"u2", {1}}, {"u3", {1}}});
        CHECK(is({r.control.at("u1")[0], r.control.at("u2")[0], r.control.at("u3")[0]}, {-0.4, -0.8, -1}) && contains(r.message, "for the part 'x3' of answer 2"), "stay in one of two sets, and in both of two: %s", r.message.c_str());
    }
    // With a limited time, too.
    KnownParts known(avoid(s.m, min(a, b)), {[](double z, double t) { return z - 0.05 * t; }, same});
    for (const auto& p : known.parts) p->speed = 0.05;   // so that the kept times are close enough
    const hjb::SafetyFilter filter({known.answer()}, 2, 0.2);
    const auto r = filter({0.4, 0.4, 0}, {{"u1", {-1}}, {"u2", {-1}}, {"u3", {-1}}}, 1);
    CHECK(r.feasible && near(r.control.at("u1")[0], 1 - 2 * 0.15 - 0.05, 1e-4) && near(r.control.at("u2")[0], 1 - 2 * 0.2, 1e-4), "u = %.4f and %.4f with 1 s to go", r.control.at("u1")[0], r.control.at("u2")[0]);
}

HJB_TEST(bounds_of_combined_answers) {
    const Lines s(2, 0, 0);
    const Expr set = max(s.x[0], s.x[1]);
    const auto on_the_way = [](double z, double t) { return z - t; };
    const auto at_the_end = [](double z, double t) { return z - 2 * t * (2 - t); };
    KnownParts known(avoid(s.m, set), {on_the_way, on_the_way}, {at_the_end, at_the_end});
    const auto answer = known.answer();
    // The least value at the times 0, 1 and 2 that were kept is that after 1 s.
    const auto is = [&](const Vector& x, double lower, double upper, Verdict verdict, double margin = 0.0) {
        const hjb::Bounds b = answer->value(x);
        CHECK(near(b.lower, lower, 1e-12) && near(b.upper, upper, 1e-12) && answer->verdict(x, margin) == verdict, "V in [%g, %g], verdict %d", b.lower, b.upper, int(answer->verdict(x, margin)));
    };
    is({1, 3}, 1, 1, Verdict::Guaranteed);
    is({1, 2.5}, 0.5, 0.5, Verdict::Guaranteed);
    is({1, 1.9}, -0.1, -0.1, Verdict::NotGuaranteed);
    is({1, 1.9}, -0.1, -0.1, Verdict::Undecided, 0.2);
    is({1, 1.96}, -0.04, -0.04, Verdict::Undecided, -1);   // half a cell is 0.05
    is({1, 1.9}, -0.1, -0.1, Verdict::NotGuaranteed, -1);
    is({-1, -2}, -3, -3, Verdict::NotGuaranteed);
    CHECK(contains(answer->report(), "lower bound") && contains(answer->report(), "some notes") && contains(answer->report(), "Part 2"), "the report");
    known.moments.clear();
    const auto alone = known.answer();
    CHECK(alone->value({1, 1.9}).upper == 1.9 && alone->verdict({1, 1.9}, 0) == Verdict::Undecided, "without moments, only the start is known");
    CHECK(alone->value({-1, -2}).upper == -1 && alone->verdict({-1, -0.5}, 0) == Verdict::NotGuaranteed && alone->verdict({-1, -0.5}, 1) == Verdict::Undecided, "and a state in the unsafe set has failed");
    CHECK(std::isinf(alone->value({1, 20}).upper) == false && alone->value({1, 20}).lower == -1 && alone->value({20, 20}).upper == 20, "outside the grids");

    // Bounds from above: for the largest payoff on the way, and for a disturbance that acts on both parts.
    const auto worse = [](double z, double t) { return z + t; };
    const auto stays = KnownParts(stay(s.m, min(s.x[0], s.x[1])), {worse, worse}).answer();
    CHECK(stays->value({-3, 1}).lower == -3 && stays->value({-3, 1}).upper == -1 && stays->verdict({-1, 1}, 0) == Verdict::Undecided && stays->verdict({0.1, 1}, 0) == Verdict::NotGuaranteed,
          "stay in one of two sets");
    const Lines d(2, 0, 1);
    const KnownParts either(reach(d.m, min(d.x[0], d.x[1])), {worse, worse});
    CHECK(either.plan->relation == Relation::Upper && std::isinf(either.answer()->value({1, 2}).lower), "reach one of two sets");
    // An obstacle on x1, which the parts x2 and x3 see with its disturbance.
    const Lines walled(3);
    const auto seen = [&](const Expr& obstacle, bool end_only) {
        Problem p = reach(walled.m, min(walled.x[1], walled.x[2])).keepOut(obstacle);
        return KnownParts(end_only ? p.atTheEndOnly() : p, {worse, worse}).answer();
    };
    const auto blocked = seen(3 - walled.x[0], false);
    CHECK(blocked->value({5, 1, 9}).lower == 2 && blocked->value({5, 1, 9}).upper == 2 && blocked->verdict({5, 1, 9}, 0) == Verdict::NotGuaranteed && blocked->verdict({5, 1, 9}, 2.5) == Verdict::Undecided,
          "V is at least the depth in an obstacle: [%g, %g]", blocked->value({5, 1, 9}).lower, blocked->value({5, 1, 9}).upper);
    CHECK(blocked->value({1, -3, 9}).upper == -2 && blocked->value({1, -30, 9}).upper == -2 && blocked->value({5, -30, 9}).upper == 2,
          "and outside of a grid at most the payoff at the start, or that depth");
    const auto blocked_end = seen(3 - walled.x[0], true);
    CHECK(blocked_end->value({5, 1, 9}).lower == 2 && blocked_end->verdict({5, -9, 9}, 0) == Verdict::NotGuaranteed && std::isinf(blocked_end->value({20, 20, 20}).upper), "at the end only as well");
    const auto undefined = seen(log(walled.x[0]) + 9, false);
    CHECK(undefined->value({-1, -1, 9}).upper == 1 && std::isinf(undefined->value({-20, 20, 20}).upper), "nothing is known where the obstacle is not defined");
    // How high V can be at one moment, where its slope is another one than in the end.
    const auto turning = KnownParts(avoid(s.m, set), {on_the_way, on_the_way}, {[](double z, double t) { return (3 - t) * z; }, [](double z, double t) { return (t - 1) * z; }});
    const auto highest = [&](std::size_t i, double t, double margin) {
        return lifted(Problem(turning.plan->parts[i]).atTheEndOnly(), turning.plan->leaves[i], turning.moments[i])->highest({1, 1}, t, margin);
    };
    CHECK(near(highest(0, 1, -1), 2.1, 1e-6) && near(highest(1, 1, -1), 0.05, 1e-6) && highest(0, 1, 0.5) == 2.5, "half a cell above V: %g, %g", highest(0, 1, -1), highest(1, 1, -1));
    CHECK(answer->value({1, 20}).lower == -1 && answer->value({1, 20}).upper == 20, "nor is anything known of one moment outside of a grid");
    const auto partly = KnownParts(avoid(s.m, max(log(s.x[0]), s.x[1])), {on_the_way, on_the_way}).answer();
    CHECK(partly->value({-1, 3}).lower == 1 && std::isinf(partly->value({-1, 3}).upper) && partly->verdict({-1, -1}, 0) == Verdict::Undecided, "a set that is not defined at a state");
    // Bounds that pass each other by an error of the grid.
    const auto better = [](double z, double t) { return z + 0.01 * t; };
    const auto close = KnownParts(avoid(s.m, set), {better, better}).answer();
    CHECK(close->value({1, 0}).lower == 1 && close->verdict({-0.01, -1}, 0) == Verdict::NotGuaranteed, "V is not above the payoff at the start");
    const auto lower = [](double z, double t) { return z - 0.01 * t; };
    CHECK(KnownParts(stay(s.m, min(s.x[0], s.x[1])), {lower, lower}).answer()->value({1, 0}).upper == 0, "nor below the first one, if the largest counts");
}
