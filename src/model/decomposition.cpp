// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Mirror AI, Corp.

/// Splits a set into parts that are solved one by one. With the payoffs l1 and l2 of two parts, V1 and
/// V2 their values, and V the value for the larger payoff, V >= max(V1, V2) always holds, because a larger
/// payoff has a larger value. They are equal if
///
///   - no input of the player who wants V small acts on both parts. Such an input can be best for each
///     part, but not for both at once; and
///   - only the end of the horizon counts, or the largest payoff on the way. The smallest payoffs on the
///     way can come at different times.
///
/// Then a step in time turns the larger of two values into the larger of their steps, and so does the limit
/// of small steps. For the smaller payoff everything is the other way round. An input acts on a part if
/// it changes the coordinates of its leaf; what cancels in them does not count.
///
/// So one side is always safe: where one good part is enough for the control, a combination that is not
/// exact promises too little. Where it has to win on all parts, it would promise too much, and parts that
/// share a control are solved together.

#include "detail/reduction.hpp"

#include <algorithm>
#include <functional>
#include <iterator>
#include <map>
#include <optional>
#include <stdexcept>

namespace hjb {
namespace detail {

namespace {

[[noreturn]] void fail(const std::string& message) { throw std::invalid_argument("decompose(): " + message); }

/// A part of the set, or several of them as long as it is not clear which ones are solved together.
struct Part {
    Expr formula;                    // in the original states
    std::vector<Part> parts;         // none if it is solved as it is
    bool largest = false;            // of the parts, as in Combination
    std::vector<Expr> obstacles;     // that it has to see

    std::vector<bool> acts;          // for each input of the model whether it has an effect here
    std::vector<std::vector<double>> slopes;   // of the coordinates of all leaves, at one state

    std::optional<Leaf> leaf;        // the next ones belong to it, and are 0 for a part that has parts
    std::vector<std::string> remarks;
    int states = 0, alone = 0;       // that it has, and would have without the obstacles
};

/// Reads min() and max() out of formulas.
class Reader {
public:
    /// Also behind what is the same at every state: signs, factors, summands and limits. `around` is what
    /// becomes of the formula, and `falls` says that it falls where e grows.
    Part read(const Expr& e, const std::function<Expr(const Expr&)>& around = [](const Expr& x) { return x; }, bool falls = false) {
        const Node& n = *e.node();
        const auto fixed = [&](std::size_t i) { return !n.args[i].node()->dependence.states; };
        const auto into = [&](std::size_t i, const std::function<Expr(const Expr&)>& f, bool turns = false) {
            return read(n.args[i], [&](const Expr& x) { return around(f(x)); }, falls != turns);
        };
        const auto factor = [&](std::size_t i) { return n.args[i].isConstant() ? n.args[i].constant() : 0.0; };
        switch (n.op) {
            case Op::Min:
            case Op::Max: {
                const auto either = [&](const Expr& a, const Expr& b) { return n.op == Op::Max ? max(a, b) : min(a, b); };
                for (const std::size_t i : {0, 1})
                    if (fixed(i)) return into(1 - i, [&](const Expr& x) { return either(x, n.args[i]); });
                Part out;
                out.formula = around(e);
                out.largest = (n.op == Op::Max) != falls;
                for (const std::size_t i : {0, 1}) {
                    Part part = read(n.args[i], around, falls);
                    if (part.parts.empty() || part.largest != out.largest) out.parts.push_back(std::move(part));
                    else std::move(part.parts.begin(), part.parts.end(), std::back_inserter(out.parts));
                }
                return out;
            }
            case Op::Negate: return into(0, [](const Expr& x) { return -x; }, true);
            case Op::Add:
                for (const std::size_t i : {0, 1})
                    if (fixed(i)) return into(1 - i, [&](const Expr& x) { return x + n.args[i]; });
                break;
            case Op::Subtract:
                if (fixed(1)) return into(0, [&](const Expr& x) { return x - n.args[1]; });
                if (fixed(0)) return into(1, [&](const Expr& x) { return n.args[0] - x; }, true);
                break;
            case Op::Multiply:
                for (const std::size_t i : {0, 1})
                    if (factor(i) != 0) return into(1 - i, [&](const Expr& x) { return n.args[i] * x; }, factor(i) < 0);
                break;
            case Op::Divide:
                if (factor(1) != 0) return into(0, [&](const Expr& x) { return x / n.args[1]; }, factor(1) < 0);
                break;
            default: break;
        }
        if (++parts_ > 1000) fail("the set has more than 1000 parts. Use reduce(), which solves it as a whole");
        Part leaf;
        leaf.formula = around(e);
        return leaf;
    }

private:
    int parts_ = 0;
};

class Decomposition {
public:
    explicit Decomposition(const Problem& problem) : problem_(problem), game_(problem.model(), problem.goal()) {
        Random random;
        for (int i = 0; i < problem.model().dim(); ++i) somewhere_.push_back(random(0.5, 1.5));
    }

    /// Null if there is nothing to split.
    std::shared_ptr<const Plan::Data> plan() {
        Part set = Reader().read(problem_.set());
        if (set.parts.empty()) return nullptr;
        // Each level can need a reduction of all that is inside of it, which takes minutes for a hundred.
        if (levels(set) > 40) fail("the set has more than 40 levels of min() and max() inside each other. Use reduce(), which solves it as a whole");
        if (problem_.obstacle()) {
            const Part o = Reader().read(*problem_.obstacle());
            if (o.parts.empty() || o.largest) set.obstacles.push_back(*problem_.obstacle());
            else for (const Part& part : o.parts) set.obstacles.push_back(part.formula);
        }
        gather(set, true);
        if (set.parts.empty()) return nullptr;
        Plan::Data data{problem_, {}, Relation::Exact, {}, {}, {}, {}};
        data.combination = combinationOf(set, data);
        return std::make_shared<const Plan::Data>(std::move(data));
    }

private:
    static int levels(const Part& c) {
        int most = 0;
        for (const Part& part : c.parts) most = std::max(most, 1 + levels(part));
        return most;
    }

    /// The question about a part of the set.
    Problem about(const Expr& set, const std::vector<Expr>& obstacles) const {
        return named("decompose(): the part '" + brief(set) + "'", [&] {
            Problem p(problem_.model(), problem_.goal(), set);
            for (const Expr& o : obstacles) p.keepOut(o);
            if (problem_.endOnly()) p.atTheEndOnly();
            return p;
        });
    }
    int statesOf(const Expr& set, const std::vector<Expr>& obstacles) const {
        std::vector<std::string> remarks;
        return reduceFully(about(set, obstacles), remarks).problem().model().dim();
    }

    /// For the control. Else it has to win on all parts.
    bool oneIsEnough(const Part& c) const { return c.largest == (problem_.goal() == Goal::Avoid); }
    /// The parts of an intersection can be reached at different times.
    bool countsOnTheWay(const Part& c) const { return c.largest && problem_.goal() == Goal::Reach && !problem_.endOnly(); }

    /// Finds out what it takes to solve a part as it is.
    void examine(Part& p) const {
        p.leaf = reduceFully(about(p.formula, p.obstacles), p.remarks);
        p.states = p.leaf->problem().model().dim();
        p.alone = p.obstacles.empty() ? p.states : statesOf(p.formula, {});
        p.acts.clear();
        p.slopes.clear();
        const std::vector<std::vector<Expr>> D = slopesOf(problem_.model(), *p.leaf);
        for (const Game::Block& b : Game(game_, D).blocks)
            p.acts.push_back(std::any_of(b.gain.begin(), b.gain.end(), [](const Expr& g) { return !g.isConstant() || g.constant() != 0; }));
        Point at;
        at.x = somewhere_.data();
        for (const std::vector<Expr>& row : D) {
            p.slopes.emplace_back(row.size());
            Tape(row).evaluate(at, p.slopes.back().data());
        }
    }

    /// The inputs of a player that act on several parts.
    std::vector<std::size_t> shared(const std::vector<const Part*>& parts, Player owner) const {
        std::vector<std::size_t> out;
        for (std::size_t k = 0; k < game_.blocks.size(); ++k)
            if (game_.blocks[k].owner == owner && std::count_if(parts.begin(), parts.end(), [&](const Part* p) { return p->acts[k]; }) > 1) out.push_back(k);
        return out;
    }
    std::string nameOf(std::size_t input) const { return problem_.model().data().inputs[input].name; }
    static std::vector<const Part*> partsOf(const Part& c) {
        std::vector<const Part*> out;
        for (const Part& part : c.parts) out.push_back(&part);
        return out;
    }

    /// Two parts of c as one, with what follows from them as long as it is not examined.
    static Part united(const Part& c, const Part& a, const Part& b) {
        Part both;
        both.formula = c.largest ? max(a.formula, b.formula) : min(a.formula, b.formula);
        both.obstacles = a.obstacles;
        if (c.largest) both.obstacles.insert(both.obstacles.end(), b.obstacles.begin(), b.obstacles.end());   // else both see the same ones
        for (std::size_t k = 0; k < a.acts.size(); ++k) both.acts.push_back(a.acts[k] || b.acts[k]);
        both.slopes = bothSlopes(a, b);
        both.states = std::max(a.states, b.states);
        both.alone = std::max(a.alone, b.alone);
        return both;
    }
    static std::vector<std::vector<double>> bothSlopes(const Part& a, const Part& b) {
        std::vector<std::vector<double>> out = a.slopes;
        out.insert(out.end(), b.slopes.begin(), b.slopes.end());
        return out;
    }

    /// Two parts of c have to be solved together if a control acts on both and has to win on both.
    bool haveToBeOne(const Part& c, const Part& a, const Part& b) const {
        return !oneIsEnough(c) && !countsOnTheWay(c) && !shared({&a, &b}, Player::Control).empty();
    }
    /// False if they need more states together than one of them does: the states of each follow from those of the two together.
    static bool couldBeOne(const Part& a, const Part& b) { return rank(bothSlopes(a, b)) <= std::size_t(std::max(a.states, b.states)); }

    /// Two parts of c as one if they have to be, or if they need no more states than one of them does, such as x > 1 and x < 3:
    /// to split those would cost a solve and can make the answer less exact. If only an obstacle makes both need the same
    /// states, that is no reason, unless a disturbance acts on both, so that only the two together are exact.
    std::optional<Part> together(const Part& c, const Part& a, const Part& b) const {
        const bool have_to = haveToBeOne(c, a, b);
        if (!have_to && !couldBeOne(a, b)) return {};
        Part both = united(c, a, b);
        examine(both);
        if (have_to || both.alone <= std::max(a.alone, b.alone)) return both;
        if (oneIsEnough(c) && !shared({&a, &b}, Player::Disturbance).empty() && both.states <= std::max(a.states, b.states)) return both;
        return {};
    }

    /// The parts of c, where those that seem to belong together are already one. The pairs that gather() tries would lead there
    /// as well, but with a reduction for every step from two parts to a hundred.
    std::vector<Part> joinedAtOnce(const Part& c) const {
        struct Group {
            Part all;
            std::vector<const Part*> members;
            bool have_to;
        };
        std::vector<Group> groups;
        for (const Part& part : c.parts) {
            Group g{part, {&part}, true};
            std::size_t place = groups.size();
            for (std::size_t k = groups.size(); k-- > 0;) {
                const bool have_to = haveToBeOne(c, groups[k].all, g.all);
                if (!have_to && !couldBeOne(groups[k].all, g.all)) continue;
                g.all = united(c, groups[k].all, g.all);
                g.members.insert(g.members.begin(), groups[k].members.begin(), groups[k].members.end());
                g.have_to = g.have_to && groups[k].have_to && have_to;
                groups.erase(groups.begin() + std::ptrdiff_t(k));
                place = k;
            }
            groups.insert(groups.begin() + std::ptrdiff_t(place), std::move(g));
        }
        std::vector<Part> out;
        for (Group& g : groups) {
            const int alone = g.all.alone;   // the most that one of them needs
            if (g.members.size() > 1) examine(g.all);
            if (g.members.size() == 1 || g.have_to || g.all.alone <= alone) out.push_back(std::move(g.all));
            else for (const Part* p : g.members) out.push_back(*p);
        }
        return out;
    }

    /// Finds out which parts are solved together. A part that is left alone takes the place of c.
    void gather(Part& c, bool root) const {
        if (c.parts.empty()) return examine(c);
        giveObstacles(c);
        for (Part& part : c.parts) gather(part, false);
        std::vector<Part> apart;
        for (Part& part : joinedAtOnce(c)) {
            std::size_t place = apart.size();
            for (std::size_t k = 0; k < apart.size();) {
                std::optional<Part> both = together(c, apart[k], part);
                if (!both) {
                    ++k;
                    continue;
                }
                part = std::move(*both);
                place = std::min(place, k);
                apart.erase(apart.begin() + std::ptrdiff_t(k));
                k = 0;   // it may fit to others now
            }
            apart.insert(apart.begin() + std::ptrdiff_t(place), std::move(part));
        }
        const bool one_left = apart.size() == 1;
        if (!oneIsEnough(c) && (countsOnTheWay(c) ? root || !one_left : root && one_left)) refuseIfWrong(c);
        if (one_left) {
            c = std::move(apart[0]);
            return;
        }
        c.parts = std::move(apart);
        c.acts.assign(game_.blocks.size(), false);
        for (const Part& part : c.parts) {
            for (std::size_t k = 0; k < c.acts.size(); ++k) c.acts[k] = c.acts[k] || part.acts[k];
            c.slopes.insert(c.slopes.end(), part.slopes.begin(), part.slopes.end());
        }
    }

    /// Every part of a union has to see all obstacles.
    void giveObstacles(Part& c) const {
        if (!c.largest) for (Part& part : c.parts) part.obstacles = c.obstacles;
        if (!c.largest || c.obstacles.empty()) return;
        // V is the largest of the payoff at the end and of the depth in every obstacle on the way, so that it is enough if
        // one part sees an obstacle: the one that lacks the fewest of its states. (If not only the end counts, this is refused.)
        std::vector<int> states;
        for (const Part& part : c.parts) states.push_back(statesOf(part.formula, {}));
        for (const Expr& o : c.obstacles) {
            std::vector<int> lacks;
            for (std::size_t i = 0; i < c.parts.size(); ++i) lacks.push_back(statesOf(c.parts[i].formula, {o}) - states[i]);
            c.parts[std::size_t(std::min_element(lacks.begin(), lacks.end()) - lacks.begin())].obstacles.push_back(o);
        }
    }

    /// If nothing is left to split, but the parts as they are written cannot be solved one by one, the caller has to know that.
    void refuseIfWrong(const Part& c) const {
        const std::vector<const Part*> parts = partsOf(c);
        const std::vector<std::size_t> clash = shared(parts, Player::Control);
        if (clash.empty() && !countsOnTheWay(c)) return;
        std::vector<std::string> two;
        for (const Part* p : parts) if ((clash.empty() || p->acts[clash[0]]) && two.size() < 2) two.push_back(brief(p->formula));
        const std::string what = "the parts " + quoted(two) + " of " + nameOfSet(problem_.goal()) + " cannot be solved one by one: ";
        if (!clash.empty())
            fail(what + "the control '" + nameOf(clash[0]) + "' acts on both, and what is best for one of them can be wrong for the other. Together, the answers "
                 "would promise more than the control can do. Use reduce(), which solves the whole");
        fail(what + "each of them can be reached at another time. Together, the answers would promise states that are never in both at once. Use reduce(), "
             "which solves the whole, or atTheEndOnly(), where the parts can be combined: a state that is in the target at the end has reached it");
    }

    /// Numbers the leaves and finds out what the combinations are to V. Where the control has to win on all parts, no control is
    /// left that acts on two of them.
    Combination combinationOf(const Part& p, Plan::Data& data) const {
        Combination out;
        out.formula = p.formula;
        out.largest = p.largest;
        if (p.leaf) {
            out.leaf = data.leaves.size();
            data.parts.push_back(about(p.formula, p.obstacles));
            data.leaves.push_back(*p.leaf);
            for (const std::string& r : p.remarks) data.remarks.push_back("part " + std::to_string(out.leaf + 1) + ": " + r);
            data.acts.push_back(p.acts);
            return out;
        }
        for (const Part& part : p.parts) out.parts.push_back(combinationOf(part, data));
        if (!oneIsEnough(p)) return out;
        for (const std::size_t k : shared(partsOf(p), Player::Disturbance)) out.shared.push_back(nameOf(k));
        // Which part is good enough can change on the way, except for a target, where one of them ends it.
        out.exact = out.shared.empty() && (problem_.endOnly() || problem_.goal() == Goal::Reach);
        if (!out.exact) data.relation = p.largest ? Relation::Lower : Relation::Upper;
        return out;
    }

    const Problem& problem_;
    Game game_;
    std::vector<double> somewhere_;   // a state
};

/// max(V1, min(V2, V3))
std::string text(const Combination& c) {
    if (c.parts.empty()) return "V" + std::to_string(c.leaf + 1);
    std::string out;
    for (const Combination& part : c.parts) out += (out.empty() ? c.largest ? "max(" : "min(" : ", ") + text(part);
    return out + ")";
}

} // namespace

std::shared_ptr<const Plan::Data> split(const Problem& problem) { return Decomposition(problem).plan(); }

std::string describeCombination(const Plan::Data& plan) {
    std::string out = std::string("Of ") + nameOfSet(plan.original.goal()) + ", "  + std::to_string(plan.parts.size()) + " parts are solved one by one:\n";
    for (std::size_t i = 0; i < plan.parts.size(); ++i) out += "    " + std::to_string(i + 1) + ": " + plan.parts[i].set().text() + "\n";
    out += "V = " + text(plan.combination);
    if (plan.relation == Relation::Exact) return out + " is exact.\n";
    const bool lower = plan.relation == Relation::Lower;
    std::vector<std::string> shared;
    bool on_the_way = false;
    const std::function<void(const Combination&)> visit = [&](const Combination& c) {
        for (const std::string& s : c.shared)
            if (std::find(shared.begin(), shared.end(), s) == shared.end()) shared.push_back(s);
        on_the_way = on_the_way || (!c.exact && !plan.original.endOnly() && plan.original.goal() != Goal::Reach);
        for (const Combination& part : c.parts) visit(part);
    };
    visit(plan.combination);
    out += std::string(" is ") + (lower ? "a lower" : "an upper") + " bound: what it promises holds, but the control may be able to do better.\n";
    if (on_the_way) out += "It counts on one part for the whole time, while the control could change from one to another.\n";
    if (!shared.empty())
        out += "It lets " + quoted(shared) + (shared.size() > 1 ? " do their worst to each part, while they" : " do its worst to each part, while it") + " can only do one thing at a time.\n";
    if (plan.original.goal() == Goal::Reach && !plan.original.endOnly()) out += "So arrival times are the latest ones to count on.\n";
    return out;
}

bool sameQuestion(const Problem& a, const Problem& b) {
    const ModelData &m = a.model().data(), &n = b.model().data();
    if (m.states.size() != n.states.size()) return false;
    std::map<const Node*, Expr> to;
    std::vector<std::vector<Expr>> identity(m.states.size(), std::vector<Expr>(m.states.size()));
    for (std::size_t i = 0; i < m.states.size(); ++i) {
        const auto &p = m.states[i].limits, &q = n.states[i].limits;
        if (m.states[i].angle != n.states[i].angle || p.has_value() != q.has_value() || (p && (p->lo != q->lo || p->hi != q->hi))) return false;
        to.emplace(n.states[i].symbol.node().get(), m.states[i].symbol);
        identity[i][i] = 1.0;
    }
    // V depends on the sets and the Hamiltonian alone. The inputs that belong to it are found with the original model.
    const Game g(a.model(), a.goal()), h(b.model(), b.goal());
    if (g.terms.size() != h.terms.size()) return false;
    try {
        Algebra algebra;
        const auto equal = [&](const std::vector<Algebra::Polynomial>& p, const std::vector<Algebra::Polynomial>& q) {
            return std::equal(p.begin(), p.end(), q.begin(), q.end(), [&](const auto& s, const auto& t) { return algebra.vanishes(Algebra::add(s, t, -1.0)); });
        };
        const Parts p = partsOf(algebra, a, g, identity), q = partsOf(algebra, b, h, identity, to);
        if (!equal(p.drift, q.drift) || !equal(p.others, q.others)) return false;
        for (std::size_t k = 0; k < g.terms.size(); ++k) {
            const Algebra::Polynomial v = algebra.polynomial(g.terms[k].weight), w = algebra.polynomial(substitute(h.terms[k].weight, to));
            // A square hides who wins.
            if (!equal(p.squares[k], q.squares[k]) || !(equal({v}, {w}) || algebra.neverNegative(algebra.multiply(v, w)))) return false;
        }
        return true;
    } catch (const std::invalid_argument&) {   // too much for the algebra
        return false;
    }
}

bool momentsBound(const Plan::Data& plan) {
    if (plan.relation == Relation::Exact || plan.original.goal() != Goal::Avoid || plan.original.endOnly()) return false;
    const std::function<bool(const Combination&)> exact_at_the_end = [&](const Combination& c) {
        return c.shared.empty() && std::all_of(c.parts.begin(), c.parts.end(), exact_at_the_end);
    };
    // V with less time to go is that for an earlier moment only if nothing depends on time.
    const auto moves = [](const Leaf& leaf) {
        const Problem& p = leaf.problem();
        std::vector<Expr> list = p.model().rates();
        for (const InputData& i : p.model().data().inputs) list.insert(list.end(), {i.centre, i.radius});
        list.push_back(p.set());
        return std::any_of(list.begin(), list.end(), [](const Expr& e) { return e.node()->dependence.time; });
    };
    return exact_at_the_end(plan.combination) && std::none_of(plan.leaves.begin(), plan.leaves.end(), moves);
}

} // namespace detail

Plan decompose(const Problem& problem) {
    const std::shared_ptr<const Plan::Data> parts = detail::split(problem);
    return parts ? Plan(parts) : reduce(problem);
}

} // namespace hjb
