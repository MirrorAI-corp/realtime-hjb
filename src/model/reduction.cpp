// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Mirror AI, Corp.

#include "detail/question.hpp"
#include "detail/reduction.hpp"
#include "hjb/error.hpp"

#include <algorithm>
#include <cmath>
#include <optional>
#include <set>
#include <stdexcept>

namespace hjb {

namespace detail {

namespace {

using Polynomial = Algebra::Polynomial;
using Replacements = std::map<const Node*, Expr>;

constexpr double kTwoPi = 6.28318530717958647693;

[[noreturn]] void fail(const std::string& message) { throw std::invalid_argument("reduce(): " + message); }

/// The names of the states in d.
std::vector<std::string> statesIn(const Problem& problem, const Dependence& d) {
    std::vector<std::string> out;
    const std::vector<std::string>& names = problem.model().stateNames();
    for (std::size_t i = 0; i < names.size(); ++i)
        if (d.states >> i & 1) out.push_back(names[i]);
    return out;
}

/// The inputs that act in a term.
std::string inputsOf(const Problem& problem, const Game::Term& term) {
    std::vector<std::string> names;
    for (const int k : term.blocks) names.push_back(problem.model().data().inputs[std::size_t(k)].name);
    return quoted(names);
}

/// Whether r goes into the square of a term, where a product of r and G that does not change is
/// seen although both do. Not if its sign may change, which a square hides, and not if multiplying
/// it out would take too many terms.
bool goesIntoSquare(Algebra& algebra, const Game& game, const Game::Term& term) {
    const Polynomial weight = algebra.polynomial(term.weight);
    std::size_t largest = 1;
    for (const Expr& g : term.gain) largest = std::max(largest, algebra.polynomial(g).size());
    double factor;
    if (weight.size() * largest > 40) return false;
    // The weight is a sum of radii, which are never negative, with signs.
    const int sign = game.blocks[std::size_t(term.blocks[0])].sign;
    return std::all_of(term.blocks.begin(), term.blocks.end(), [&](int k) {
        return game.blocks[std::size_t(k)].sign == sign;
    }) || std::any_of(term.blocks.begin(), term.blocks.end(), [&](int k) {
        return Algebra::proportional(weight, algebra.polynomial(game.blocks[std::size_t(k)].radius), factor);
    });
}

// ---- the coordinates themselves --------------------------------------------------

/// Refuses a coordinate with a kink or a jump, other than abs(). The derivatives of one would
/// not describe how it changes there.
void checkSmooth(const Expr& e, const std::string& what) {
    forEachNode(e, [&](const Node& n) {
        if (!n.dependence.states) return;
        if (n.op == Op::Min || n.op == Op::Max || n.op == Op::Select || n.op == Op::Lookup || n.op == Op::Slope)
            throw std::invalid_argument(what + " must be a smooth formula, but uses " +
                                        (n.field ? "the table '" + n.field->name + "'" :
                                         n.op == Op::Select ? "select()" : n.op == Op::Min ? "min()" : "max()"));
    });
}

/// True if atan2 appears in p or in the arguments of its atoms.
bool usesDirection(const Algebra& algebra, const Polynomial& p) {
    for (const auto& t : p)
        for (const auto& f : t.first) {
            const Algebra::Atom& a = algebra.atom(f.first);
            if (a.kind == Algebra::Atom::Atan2) return true;
            for (const Polynomial& argument : a.args)
                if (usesDirection(algebra, argument)) return true;
        }
    return false;
}

bool isWhole(double v) { return std::fabs(v - std::round(v)) < 1e-9; }

/// Whether a coordinate is an angle: it grows by turns when an angle in it does, or it is a
/// direction atan2(y, x). Refuses one that is neither that nor the same after a turn.
bool isAngle(const ModelData& model, const Expr& e, const std::string& what) {
    Algebra algebra;
    const Polynomial p = algebra.polynomial(e);
    bool angle = false;
    for (const StateData& s : model.states) {
        if (!s.angle || !(e.node()->dependence.states & s.symbol.node()->dependence.states)) continue;
        const Expr turned = substitute(e, {{s.symbol.node().get(), s.symbol + kTwoPi}});
        double shift;
        if (!Algebra::isConstant(Algebra::add(algebra.polynomial(turned), p, -1.0), shift) || !isWhole(shift / kTwoPi))
            throw std::invalid_argument(what + " is '" + e.text() + "', which does not come back, or go on by whole turns, "
                                        "when the angle '" + s.name + "' grows by 2 pi; use the angle in sin and cos, or "
                                        "in whole multiples");
        angle = angle || std::fabs(shift) > 1;
    }
    Polynomial rest;   // without directions in whole multiples: those jump by whole turns
    for (const auto& t : p)
        if (t.first.size() == 1 && t.first[0].second == 1 && isWhole(t.second.value) &&
            algebra.atom(t.first[0].first).kind == Algebra::Atom::Atan2) angle = true;
        else rest.insert(t);
    if (usesDirection(algebra, rest))
        throw std::invalid_argument(what + " is '" + e.text() + "', where atan2() jumps; use it as a coordinate of its own "
                                    "or in sin and cos");
    return angle;
}

/// The coordinates with their derivatives, checked.
struct Coordinates {
    std::vector<std::vector<Expr>> D;
    std::vector<bool> angle;
    std::vector<std::optional<End>> end;     // one with a base
};
Coordinates checked(const Problem& problem, const std::vector<std::string>& names, const std::vector<Expr>& coordinates) {
    const ModelData& m = problem.model().data();
    Coordinates out;
    for (std::size_t i = 0; i < coordinates.size(); ++i) {
        const Expr& e = coordinates[i];
        const std::string what = "reduce(): the coordinate '" + names[i] + "'";
        checkSymbols(m, e, what, false);
        if (e.node()->dependence.time) throw std::invalid_argument(what + " must not depend on time");
        checkSmooth(e, what);
        out.angle.push_back(isAngle(m, e, what));
        out.end.emplace_back();
        if (!out.angle.back())
            for (End& end : endsOf(e)) if (end.base && !out.end.back()) out.end.back() = std::move(end);
        out.D.emplace_back();
        for (const StateData& s : m.states) out.D.back().push_back(derivative(e, s.symbol).value);
    }
    return out;
}

// ---- the proof -------------------------------------------------------------------

/// A coordinate z with an end is written as base + s or base - s, where s is never negative. The
/// algebra knows then that abs(s) is s.
struct Distances {
    std::vector<Expr> symbols;   // s, or z itself without an end
    Replacements in, out;        // z by s, and s by z

    Distances(const std::vector<Expr>& z, const Coordinates& c) : symbols(z), ended_(c.end) {
        for (std::size_t i = 0; i < z.size(); ++i) {
            if (!ended_[i]) continue;
            const Expr base = *ended_[i]->base, minus_base = -base;
            const bool negative = base.isConstant() && base.constant() < 0;
            symbols[i] = symbol(Op::State, int(i), z[i].text());
            in.emplace(z[i].node().get(), ended_[i]->upper ? base - symbols[i] : base + symbols[i]);
            out.emplace(symbols[i].node().get(), ended_[i]->upper ? base - z[i] : negative ? z[i] + minus_base : z[i] - base);
        }
    }
    Algebra algebra() const {
        Algebra a;
        for (std::size_t i = 0; i < symbols.size(); ++i)
            if (ended_[i]) a.assumeNotNegative(symbols[i]);
        return a;
    }

private:
    std::vector<std::optional<End>> ended_;
};

/// Refuses an inverse that cannot be shown to lead to a state with the coordinates z.
void checkInverse(const std::vector<Expr>& z, const std::vector<std::string>& names, const Coordinates& c, const Distances& d,
                  const std::vector<Expr>& there) {
    Algebra algebra = d.algebra();
    for (std::size_t i = 0; i < z.size(); ++i) {
        const Expr error = there[i] - substitute(z[i], d.in);
        if (algebra.vanishes(algebra.polynomial(c.angle[i] ? cos(error) - 1 : error))) continue;
        fail("it cannot be shown that the inverse belongs to the coordinates: at the state that it gives, '" + names[i] + "' is '" +
             Algebra().simplify(substitute(algebra.simplify(there[i]), d.out)).text() + "'");
    }
}

/// Refuses coordinates if a part of the question is not the same at two states that share them:
/// the given one, and the one that the inverse finds for its coordinates.
void checkParts(const Problem& problem, const Game& game, const std::vector<std::string>& names, const Coordinates& c,
                const Replacements& other_state) {
    Algebra algebra;
    const Parts here = partsOf(algebra, problem, game, c.D);
    const Parts there = named("reduce(): a formula at the state that the inverse gives", [&] {
        return partsOf(algebra, problem, game, c.D, other_state);
    });
    const auto compare = [&](const Polynomial& a, const Polynomial& b, const auto& what) {
        const Polynomial difference = Algebra::add(a, b, -1.0);
        if (algebra.vanishes(difference)) return;
        const std::string term = algebra.formula(difference).text();
        const std::vector<std::string> states = statesIn(problem, algebra.dependence(difference));
        fail(what() + " cannot be shown to depend on the " + (names.size() > 1 ? "coordinates " : "coordinate ") + quoted(names) +
             " alone: at two states that share " + (names.size() > 1 ? "them" : "it") + ", it can differ" +
             (term.size() > 200 ? "" : " by '" + term + "'") + (states.empty() ? "" : ", depending on " + quoted(states)));
    };
    for (std::size_t i = 0; i < here.others.size(); ++i)
        compare(here.others[i], there.others[i], [&] { return here.names[i]; });
    for (std::size_t i = 0; i < names.size(); ++i)
        compare(here.drift[i], there.drift[i], [&] { return "the rate of '" + names[i] + "'"; });
    for (std::size_t k = 0; k < here.squares.size(); ++k) {
        std::string inputs = inputsOf(problem, game.terms[k]);
        // Say what it is if it is short and depends on the state, such as a thrust that ends at a top speed.
        const Game::Term& term = game.terms[k];
        for (std::size_t g = 0; g < term.gain.size(); ++g) {
            const Expr factor = term.weight * term.gain[g];
            const std::string text = factor.text();
            if (!factor.node()->dependence.states || text.size() > 120) continue;
            inputs += " (on '" + problem.model().stateNames()[g / std::size_t(term.size)] + "' it is '" + text + "')";
            break;
        }
        for (std::size_t i = 0; i < names.size(); ++i)
            for (std::size_t j = i; j < names.size(); ++j) {
                const std::size_t entry = i * names.size() + j;
                compare(here.squares[k][entry], there.squares[k][entry], [&] {
                    return "the effect of " + inputs + " on '" + names[i] + "'" + (i == j ? "" : " and '" + names[j] + "'");
                });
            }
    }
}

/// The limits of saturate() for the new states. A state that stops at a limit must stay a state of
/// its own: anything that mixes it with others would not know when it stops.
std::vector<std::optional<Range>> newLimits(const ModelData& model, const std::vector<std::string>& names,
                                            const std::vector<Expr>& coordinates, const Coordinates& c) {
    std::vector<std::optional<Range>> out(coordinates.size());
    Algebra algebra;
    for (std::size_t v = 0; v < model.states.size(); ++v) {
        const StateData& s = model.states[v];
        if (!s.limits) continue;
        std::vector<std::size_t> uses;
        for (std::size_t i = 0; i < coordinates.size(); ++i)
            if (!algebra.vanishes(algebra.polynomial(c.D[i][v]))) uses.push_back(i);
        if (uses.empty()) continue;
        const std::size_t i = uses[0];
        const auto alone = [&](const Expr& e) { return algebra.dependence(algebra.polynomial(e)).count() <= 1; };
        std::vector<Range> box(model.states.size());
        box[v] = *s.limits;
        Box at;
        at.x = box.data();
        const Range slope = range(c.D[i][v], at);
        const auto mixed = std::find_if(uses.begin(), uses.end(), [&](std::size_t k) { return !alone(coordinates[k]); });
        if (uses.size() > 1 || mixed != uses.end() || !slope.finite || !(slope.lo > 0 || slope.hi < 0)) {
            const std::size_t wrong = mixed != uses.end() ? *mixed : uses.back();
            fail("'" + s.name + "' stays within limits (saturate), so it must be a coordinate of its own that no other one " +
                 "contains, but '" + names[wrong] + "' is '" + coordinates[wrong].text() + "'");
        }
        std::vector<double> x(model.states.size());
        Point p;
        p.x = x.data();
        x[v] = s.limits->lo;
        const double a = evaluate(coordinates[i], p);
        x[v] = s.limits->hi;
        const double b = evaluate(coordinates[i], p);
        out[i] = Range(std::min(a, b), std::max(a, b));
    }
    return out;
}

/// How fast p can grow with the given states, as a power: 1 for x sin(y), 2 for x y. Infinite if
/// it can be infinite itself.
double growth(const Algebra& algebra, const Polynomial& p, std::uint64_t states) {
    double largest = 0.0;
    for (const auto& t : p) {
        double sum = 0.0;
        for (const auto& f : t.first) {
            const Algebra::Atom& a = algebra.atom(f.first);
            if (!(a.dependence.states & states)) continue;
            std::vector<double> inside;
            for (const Polynomial& argument : a.args) inside.push_back(growth(algebra, argument, states));
            double g = INFINITY;
            if (f.second > 0) switch (a.kind) {
                case Algebra::Atom::Symbol: g = 1; break;
                case Algebra::Atom::Sin: case Algebra::Atom::Cos: case Algebra::Atom::Atan2:
                case Algebra::Atom::Lookup: case Algebra::Atom::Negative: g = 0; break;
                case Algebra::Atom::Sqrt: g = inside[0] / 2; break;
                default: break;
            }
            sum += g * std::abs(f.second);
        }
        largest = std::max(largest, sum);
    }
    return largest;
}

/// True if e is certain to be finite where its symbols and the operations in `finite` are: nothing it
/// divides by can be 0.
bool isRegular(Algebra& algebra, const Expr& e, const std::set<const Node*>& finite = {}) {
    bool regular = true;
    forEachNode(e, [&](const Node& n) {
        if (!regular || !isPartial(n) || finite.count(&n)) return;
        regular = n.op == Op::Exp || algebra.positive(algebra.polynomial(n.args[n.op == Op::Divide ? 1 : 0]));
    });
    return regular;
}

std::string noInterest(const Problem& problem, const std::string& where) {
    return "the states where " + where + " are of no interest, or the grid begins about half a cell from them" +
           (endsInSet(problem) ? ", or they are inside the set" : "");
}

/// What the algebra takes for granted.
std::vector<std::string> assumptionsOf(const Problem& problem, const Game& game, const std::vector<std::string>& names,
                                       const std::vector<Expr>& coordinates, const Coordinates& c) {
    const ModelData& m = problem.model().data();
    std::vector<std::string> out;
    std::uint64_t dropped = 0;
    for (const StateData& s : m.states) dropped |= s.symbol.node()->dependence.states;
    if (coordinates.size() == m.states.size()) dropped = 0;
    for (const Expr& e : coordinates)
        if (e.node()->op == Op::State) dropped &= ~e.node()->dependence.states;
    Algebra algebra;
    std::vector<std::string> escaping;
    for (std::size_t i = 0; i < m.states.size(); ++i) {
        if (!(dropped >> i & 1)) continue;
        double g = growth(algebra, algebra.polynomial(game.drift[i]), dropped);
        for (const Game::Term& t : game.terms)
            for (std::size_t j = 0; j < std::size_t(t.size); ++j)
                g = std::max(g, growth(algebra, algebra.polynomial(t.weight * t.gain[i * std::size_t(t.size) + j]), dropped));
        if (g > 1) escaping.push_back(m.states[i].name);
    }
    if (!escaping.empty())
        out.push_back(quoted(escaping) + (escaping.size() > 1 ? " stay" : " stays") +
                      " finite up to the horizon, although the rate can grow faster than the state itself. The smaller "
                      "problem would not show it");
    std::vector<std::string> singular;
    for (std::size_t i = 0; i < names.size(); ++i) {
        const auto smooth = [&](const Expr& e) {
            bool kink = false;
            forEachNode(e, [&](const Node& n) { kink = kink || (n.op == Op::Select && n.dependence.states); });   // abs()
            return !kink && isRegular(algebra, e);
        };
        if (!std::all_of(c.D[i].begin(), c.D[i].end(), smooth)) singular.push_back(names[i]);
    }
    if (!singular.empty())
        out.push_back(noInterest(problem, quoted(singular) + (singular.size() > 1 ? " have" : " has") +
                                              " no slope, such as where a root or a divisor in the formula is 0,"));
    return out;
}

/// True if the coordinates are certain to change independently of each other wherever they have
/// slopes. At the states that the inverse gives they do if it has slopes itself, because z(x(z)) = z.
/// If the lengths and angles of the slopes of z depend on z alone, they do at all others too.
bool areIndependent(const Problem& problem, const std::vector<Expr>& coordinates, const Inverse& inverse) {
    const std::vector<Expr> x = problem.model().states(), there = inverse(coordinates);
    Model model;
    std::vector<Expr> z;
    Replacements to_x, to_there;
    for (std::size_t i = 0; i < coordinates.size(); ++i) {
        z.push_back(model.state("z" + std::to_string(i)));
        to_x.emplace(z[i].node().get(), coordinates[i]);
    }
    for (std::size_t j = 0; j < x.size(); ++j) to_there.emplace(x[j].node().get(), there[j]);
    std::set<const Node*> finite;
    for (const Expr& e : coordinates) forEachNode(e, [&](const Node& n) { finite.insert(&n); });
    Algebra algebra;
    try {
        for (const Expr& e : inverse(z))
            for (const Expr& s : z)
                if (!isRegular(algebra, substitute(derivative(e, s).value, to_x), finite)) return false;
        for (std::size_t i = 0; i < coordinates.size(); ++i)
            for (std::size_t k = i; k < coordinates.size(); ++k) {
                Expr sum;
                for (const Expr& s : x) sum += derivative(coordinates[i], s).value * derivative(coordinates[k], s).value;
                if (!algebra.vanishes(algebra.polynomial(sum - substitute(sum, to_there)))) return false;
            }
    } catch (const std::invalid_argument&) {   // a division by zero, or too much for the algebra
        return false;
    }
    return true;
}

/// A shorter way to write e, where abs() of what is never negative is gone.
Expr tidy(Algebra& algebra, const Expr& e) {
    const Expr simple = algebra.simplify(e);
    Replacements shorter;
    forEachNode(simple, [&](const Node& n) {
        if (n.op == Op::Abs && algebra.neverNegative(algebra.polynomial(n.args[0])))
            shorter.emplace(&n, substitute(n.args[0], shorter));
    });
    return substitute(simple, shorter);
}

} // namespace

std::vector<End> endsOf(const Expr& coordinate, const Given* given) {
    Algebra algebra;
    Polynomial fixed;   // the terms without states
    for (const auto& t : algebra.polynomial(coordinate))
        if (!algebra.dependence({t}).states) fixed.insert(t);
    const Expr offset = algebra.formula(fixed), rest = algebra.simplify(coordinate - offset);
    const std::vector<Range> anything(kMaxSymbols, Range(-INFINITY, INFINITY));
    const std::vector<std::shared_ptr<const Field::Data>> none;
    const auto& tables = given ? given->tables : none;
    Box everywhere;
    if (given) everywhere = given->boxOf(nullptr);
    everywhere.x = anything.data();
    Range r;
    Tape({rest}, tables).range(everywhere, &r);
    std::vector<End> out;
    for (const bool upper : {false, true}) {
        double v = upper ? r.hi : r.lo;
        if (std::isinf(v)) continue;
        if (std::fabs(v - std::round(v)) < 1e-12) v = std::round(v);   // ranges are rounded outwards
        const Expr end = offset + v, distance = upper ? end - coordinate : coordinate - end;
        double value;
        Tape({end}, tables).evaluate(given ? given->pointAt(nullptr) : Point{}, &value);
        out.push_back({upper, value, !algebra.positive(algebra.polynomial(distance)), {}});
        if (!rest.node()->dependence.parameters) out.back().base = (upper ? v > 0 : v < 0) ? end : offset;
    }
    return out;
}

Parts partsOf(Algebra& algebra, const Problem& problem, const Game& game, const std::vector<std::vector<Expr>>& D,
              const Replacements& at) {
    const std::size_t n = std::size_t(game.dim()), m = D.size();
    const auto value = [&](const Expr& e) { return algebra.polynomial(at.empty() ? e : substitute(e, at)); };
    std::vector<std::vector<Polynomial>> d(m);
    for (std::size_t i = 0; i < m; ++i)
        for (const Expr& e : D[i]) d[i].push_back(value(e));
    const auto times = [&](std::size_t row, const std::vector<Polynomial>& column) {
        Polynomial sum;
        for (std::size_t j = 0; j < n; ++j) sum = Algebra::add(sum, algebra.multiply(d[row][j], column[j]));
        return sum;
    };

    Parts out;
    out.others.push_back(value(problem.set()));
    out.names.push_back(nameOfSet(problem.goal()));
    if (problem.obstacle()) {
        out.others.push_back(value(*problem.obstacle()));
        out.names.push_back("the obstacle");
    }
    std::vector<Polynomial> column;
    for (const Expr& b : game.drift) column.push_back(value(b));
    for (std::size_t i = 0; i < m; ++i) out.drift.push_back(times(i, column));
    for (const Game::Term& t : game.terms) {
        const std::size_t size = std::size_t(t.size);
        Polynomial factor = Algebra::constant(1);
        if (goesIntoSquare(algebra, game, t)) {
            factor = value(t.weight);
        } else {
            out.others.push_back(value(t.weight));
            out.names.push_back("the size of " + inputsOf(problem, t));
        }
        std::vector<std::vector<Polynomial>> columns(size);   // r D G
        for (std::size_t j = 0; j < size; ++j) {
            column.clear();
            for (std::size_t i = 0; i < n; ++i) column.push_back(value(t.gain[i * size + j]));
            for (std::size_t i = 0; i < m; ++i) columns[j].push_back(algebra.multiply(factor, times(i, column)));
        }
        std::vector<Polynomial> square(m * m);
        for (std::size_t i = 0; i < m; ++i)
            for (std::size_t j = i; j < m; ++j) {
                for (const auto& g : columns) square[i * m + j] = Algebra::add(square[i * m + j], algebra.multiply(g[i], g[j]));
                square[j * m + i] = square[i * m + j];
            }
        out.squares.push_back(std::move(square));
    }
    return out;
}

Restated restate(const Problem& problem, const std::vector<std::string>& names, const std::vector<Expr>& coordinates,
                 const Inverse& inverse) {
    const ModelData& m = problem.model().data();
    const std::vector<Expr> x = problem.model().states();
    const std::size_t n = x.size(), count = coordinates.size();
    const Coordinates c = checked(problem, names, coordinates);
    const std::vector<std::optional<Range>> limits = newLimits(m, names, coordinates, c);

    // The parameters stay the same symbols, so that Solver::set() takes those of the original model.
    auto empty = std::make_shared<ModelData>();
    empty->time = m.time;
    empty->parameters = m.parameters;
    Model model(std::move(empty));
    std::vector<Expr> z;
    for (std::size_t i = 0; i < count; ++i) z.push_back(c.angle[i] ? model.angle(names[i]) : model.state(names[i]));
    const Distances distances(z, c);

    // The states that the inverse gives, for the new states, and for the coordinates of a state.
    const std::vector<Expr> back = inverse(z), round = inverse(coordinates);
    Replacements to, other_state;
    for (std::size_t j = 0; j < n; ++j) {
        const std::string what = "reduce(): '" + m.states[j].name + "' of the inverse";
        checkSymbols(model.data(), back[j], what, false);
        if (back[j].node()->dependence.time) throw std::invalid_argument(what + " must not depend on time");
        to.emplace(x[j].node().get(), named(what, [&] { return substitute(back[j], distances.in); }));
        other_state.emplace(x[j].node().get(), round[j]);
    }
    std::vector<Expr> there;
    for (const Expr& e : coordinates)
        there.push_back(named("reduce(): a coordinate at the state that the inverse gives", [&] { return substitute(e, to); }));
    checkInverse(z, names, c, distances, there);

    const Game game(problem.model(), problem.goal());
    checkParts(problem, game, names, c, other_state);

    Algebra algebra = distances.algebra(), plain;
    const auto restated = [&](const Expr& e) { return plain.simplify(substitute(tidy(algebra, substitute(e, to)), distances.out)); };

    // Inputs that act on nothing any more are left out.
    const Game pushed(game, c.D);
    for (std::size_t k = 0; k < m.inputs.size(); ++k) {
        const InputData& input = m.inputs[k];
        const std::size_t size = input.components.size();
        const std::vector<Expr>& gain = pushed.blocks[k].gain;
        const bool acts = std::any_of(gain.begin(), gain.end(), [](const Expr& g) { return !g.isConstant() || g.constant() != 0; });
        std::vector<Expr> w(size, Expr(0.0));
        const bool control = input.owner == Player::Control;
        if (acts && input.ball) {
            const Ball limit{int(size), restated(input.radius)};
            w = control ? model.control(input.name, limit) : model.disturbance(input.name, limit);
        } else if (acts) {
            const Interval limit{restated(input.lo), restated(input.hi)};
            w[0] = control ? model.control(input.name, limit) : model.disturbance(input.name, limit);
        }
        for (std::size_t j = 0; j < size; ++j) to.emplace(input.components[j].node().get(), w[j]);
    }
    const std::vector<Expr> rates = problem.model().rates();
    for (std::size_t i = 0; i < count; ++i) {
        Expr rate;
        for (std::size_t j = 0; j < n; ++j) rate += c.D[i][j] * rates[j];
        model.rate(z[i], restated(rate));
        if (limits[i]) model.saturate(z[i], limits[i]->lo, limits[i]->hi);
    }
    Problem out(model, problem.goal(), restated(problem.set()));
    if (problem.obstacle()) out.keepOut(restated(*problem.obstacle()));
    if (problem.endOnly()) out.atTheEndOnly();
    return {std::move(out), coordinates, assumptionsOf(problem, game, names, coordinates, c)};
}

// ---- the test that shares nothing with the algebra ---------------------------------

namespace {

/// H from the equations as they were written.
class TriedHamiltonian {
public:
    explicit TriedHamiltonian(const Problem& problem) : model_(problem.model()), avoid_(problem.goal() == Goal::Avoid) {
        std::vector<Expr> list = model_.rates();
        for (const InputData& i : model_.data().inputs) {
            list.push_back(i.ball ? -i.radius : i.lo);
            list.push_back(i.ball ? i.radius : i.hi);
        }
        tape_ = Tape(list);
    }

    /// `size` is the size of the terms, for round-off.
    double operator()(Point at, const std::vector<double>& p, double& size) const {
        const ModelData& m = model_.data();
        const std::size_t n = m.states.size();
        std::vector<double> w(std::size_t(m.components)), list(tape_.results().size());
        at.w = w.data();
        tape_.evaluate(at, list.data());
        const std::vector<double> limits(list.begin() + std::ptrdiff_t(n), list.end());
        for (std::size_t k = 0; k < m.inputs.size(); ++k)
            for (std::size_t j = 0; j < m.inputs[k].components.size(); ++j)
                w[std::size_t(m.inputs[k].first) + j] = m.inputs[k].ball ? 0.0 : 0.5 * (limits[2 * k] + limits[2 * k + 1]);
        tape_.evaluate(at, list.data());
        std::vector<double> centre(list.begin(), list.begin() + std::ptrdiff_t(n)), reach(n), sign(n);
        std::vector<bool> stopped(n);

        std::vector<std::vector<double>> effects;   // of every component, from the centre to its limit
        for (std::size_t k = 0; k < m.inputs.size(); ++k)
            for (std::size_t j = 0; j < m.inputs[k].components.size(); ++j) {
                const std::size_t c = std::size_t(m.inputs[k].first) + j;
                const double from = w[c];
                w[c] += 0.5 * (limits[2 * k + 1] - limits[2 * k]);
                tape_.evaluate(at, list.data());
                w[c] = from;
                effects.emplace_back(n);
                for (std::size_t i = 0; i < n; ++i) effects.back()[i] = list[i] - centre[i];
            }
        // A state on a limit moves only inwards. The one input that drives it drives nothing else.
        for (std::size_t i = 0; i < n; ++i) {
            const auto& limit = m.states[i].limits;
            if (!limit) continue;
            const double room = 1e-9 * (limit->hi - limit->lo);
            const int side = at.x[i] > limit->hi - room ? 1 : at.x[i] < limit->lo + room ? -1 : 0;
            stopped[i] = side != 0;
            if (side == 0) continue;
            for (std::size_t k = 0; k < m.inputs.size(); ++k) {
                const double e = effects[std::size_t(m.inputs[k].first)][i];
                if (e == 0) continue;
                reach[i] = std::fabs(e);
                sign[i] = raises(m.inputs[k]) ? 1.0 : -1.0;
            }
            Game::saturated(side, centre[i], reach[i]);
        }
        double h = 0.0;
        size = 0.0;
        const auto add = [&](double term) { h += term; size += std::fabs(term); };
        for (std::size_t i = 0; i < n; ++i) {
            add(centre[i] * p[i]);
            if (stopped[i]) add(sign[i] * reach[i] * std::fabs(p[i]));
        }
        for (const InputData& input : m.inputs) {
            double squares = 0.0;
            for (std::size_t j = 0; j < input.components.size(); ++j) {
                double sum = 0.0;
                for (std::size_t i = 0; i < n; ++i) {
                    const double e = stopped[i] ? 0.0 : effects[std::size_t(input.first) + j][i] * p[i];
                    sum += e;
                    size += std::fabs(e);
                }
                squares += sum * sum;
            }
            h += (raises(input) ? 1 : -1) * std::sqrt(squares);
        }
        return h;
    }

private:
    bool raises(const InputData& input) const { return (input.owner == Player::Control) == avoid_; }

    Model model_;
    bool avoid_;
    Tape tape_;
};

} // namespace

std::string contradiction(const Problem& original, const Problem& restated, const std::vector<Expr>& coordinates, int& tested) {
    constexpr int kTests = 1500;
    const ModelData& m = original.model().data();
    const std::size_t n = m.states.size(), count = coordinates.size();
    std::vector<Expr> list = coordinates;
    for (const Expr& e : coordinates)
        for (const StateData& s : m.states) list.push_back(derivative(e, s.symbol).value);
    const Tape change(list), sets({original.set(), original.obstacle().value_or(0.0)}),
        small_sets({restated.set(), restated.obstacle().value_or(0.0)});
    const TriedHamiltonian hamiltonian(original), small_hamiltonian(restated);
    Random random;
    std::vector<double> x(n), p(n), q(count), numbers(list.size()), parameters;
    tested = 0;
    for (int test = 0; test < kTests; ++test) {
        const double scale = std::pow(10.0, test % 3);
        for (std::size_t i = 0; i < n; ++i) {
            const auto& limits = m.states[i].limits;
            const int where = random.below(4);
            if (limits) x[i] = where == 0 ? limits->lo : where == 1 ? limits->hi : random(limits->lo, limits->hi);
            else x[i] = m.states[i].angle ? random(-7, 7) : random(-scale, scale);
        }
        parameters.clear();
        for (const ParameterData& a : m.parameters) parameters.push_back(a.value == 0 ? random(-1, 1) : a.value * random(0.5, 1.5));
        Point at;
        at.x = x.data();
        at.t = random(0, 10);
        at.parameters = parameters.data();
        change.evaluate(at, numbers.data());
        if (!std::all_of(numbers.begin(), numbers.begin() + std::ptrdiff_t(count), [](double v) { return std::isfinite(v); })) continue;
        for (double& v : q) v = random(-1, 1);
        double size = 0, set[2];
        for (std::size_t j = 0; j < n; ++j) {
            p[j] = 0.0;
            for (std::size_t i = 0; i < count; ++i) p[j] += q[i] * numbers[count + i * n + j];
        }
        const double h = hamiltonian(at, p, size);
        sets.evaluate(at, set);
        struct Values { double v[3], size; };   // H, set and obstacle of the smaller problem
        const auto smaller = [&](const double* z) {
            Point there = at;
            there.x = z;
            Values out;
            out.v[0] = small_hamiltonian(there, q, out.size);
            small_sets.evaluate(there, out.v + 1);
            return out;
        };
        const Values small = smaller(numbers.data());
        const double large[3] = {h, set[0], set[1]};
        if (!std::isfinite(h + set[0] + set[1]) || !std::isfinite(small.v[0] + small.v[1] + small.v[2])) continue;
        ++tested;
        const double rooms[3] = {size + small.size, std::fabs(set[0]) + scale, std::fabs(set[1]) + scale};
        int differs = 0;
        for (; differs < 3; ++differs) {
            const double difference = std::fabs(large[differs] - small.v[differs]);
            if (difference <= 1e-6 * rooms[differs] + 1e-12) continue;
            // Digits are lost in exp(x) - 1 for x = -30. What an error of the last ones changes is no contradiction.
            double noise = 0.0;
            for (std::size_t i = 0; i < count; ++i) {
                std::vector<double> z(numbers.begin(), numbers.begin() + std::ptrdiff_t(count));
                for (const double way : {-1.0, 1.0}) {
                    z[i] = numbers[i] + way * 1e-15 * (1 + std::fabs(numbers[i]));
                    noise += std::fabs(smaller(z.data()).v[differs] - small.v[differs]);
                }
            }
            if (difference > 100 * noise) break;   // false for NaN
        }
        if (differs == 3) continue;
        const char* what = differs == 0 ? "the Hamiltonian" : differs == 1 ? nameOfSet(original.goal()) : "the obstacle";
        std::string message = std::string(what) + " is not the same in both problems at ";
        for (std::size_t i = 0; i < n; ++i) message += (i ? ", " : "") + m.states[i].name + " = " + number(x[i]);
        return message;
    }
    return "";
}

// ---- all steps --------------------------------------------------------------------

namespace {

std::string stateCount(std::size_t n) { return std::to_string(n) + (n == 1 ? " state" : " states"); }

/// Throws if the restated question is refuted; adds an assumption if it could not be tested.
void test(const Problem& original, const std::vector<Expr>& coordinates, Restated& r) {
    int tested = 0;
    const std::string found = contradiction(original, r.problem, coordinates, tested);
    if (!found.empty()) fail("the algebra finds the same question in these coordinates, but " + found + ". Please report this");
    if (tested < 20)
        r.assumptions.push_back("the reduction is proved, but could not be tested as well, because a formula was not "
                                "finite at nearly all random states");
}

} // namespace

Leaf reduceFully(const Problem& problem, std::vector<std::string>& remarks) {
    Problem current = problem;
    std::vector<Expr> coordinates = problem.model().states();
    std::vector<ReductionStep> steps;
    Algebra algebra;
    if (!algebra.dependence(algebra.polynomial(problem.set())).states) {
        remarks.push_back(std::string(nameOfSet(problem.goal())) + " is '" + algebra.simplify(problem.set()).text() +
                          "' at every state, so no smaller problem was looked for");
        return Leaf(std::move(current), std::move(coordinates), {});
    }
    while (current.model().dim() > 1) {
        std::vector<std::string> open;
        const auto apply = [&](Search (*search)(const Problem&)) {
            Search s;
            std::vector<Expr> next;
            try {
                Search step = search(current);
                if (step.found) {
                    Replacements to;
                    const std::vector<Expr> states = current.model().states();
                    for (std::size_t i = 0; i < states.size(); ++i) to.emplace(states[i].node().get(), coordinates[i]);
                    for (const Expr& e : step.found->coordinates) next.push_back(substitute(e, to));
                    test(problem, next, *step.found);
                }
                s = std::move(step);
            } catch (const std::invalid_argument& e) {   // expanding the formulas goes too far
                s.remark = std::string("the search for a smaller problem had to stop: ") + e.what();
            }
            if (!s.remark.empty()) open.push_back(s.remark);
            if (!s.found) return false;
            const std::string from = std::to_string(coordinates.size()) + " -> " + stateCount(next.size()) + ": ";
            steps.push_back({from + s.what, Relation::Exact, s.found->assumptions});
            coordinates = std::move(next);
            current = s.found->problem;
            return true;
        };
        if (apply(withoutUnusedStates) || apply(withoutMotion)) continue;
        remarks.insert(remarks.end(), open.begin(), open.end());
        break;
    }
    return Leaf(std::move(current), std::move(coordinates), std::move(steps));
}

} // namespace detail

// ---- public ------------------------------------------------------------------------

Leaf::Leaf(Problem reduced, std::vector<Expr> coordinates, std::vector<ReductionStep> steps)
    : problem_(std::move(reduced)), coordinates_(std::move(coordinates)), steps_(std::move(steps)) {}

const Problem& Plan::original() const { return data_->original; }
const std::vector<Leaf>& Plan::leaves() const { return data_->leaves; }
Relation Plan::relation() const { return data_->relation; }

std::string Plan::describe() const {
    std::string out = "The question in " + detail::stateCount(std::size_t(original().model().dim())) + ":\n\n" + original().describe();
    const bool split = leaves().size() > 1;
    if (split) out += "\n" + detail::describeCombination(*data_);
    for (std::size_t k = 0; k < leaves().size(); ++k) {
        const Leaf& leaf = leaves()[k];
        out += "\n";
        if (split) out += "Part " + std::to_string(k + 1) + ":\n";
        if (leaf.steps().empty()) {
            out += "No smaller problem with the same answer was found.\n";
            continue;
        }
        for (const ReductionStep& s : leaf.steps()) {
            out += s.what + "; proved from the formulas\n";
            for (const std::string& a : s.assumptions) out += "    provided that " + a + "\n";
        }
        out += "\nwith the states\n";
        const std::vector<std::string>& names = leaf.problem().model().stateNames();
        for (std::size_t i = 0; i < names.size(); ++i) {
            out += "    " + names[i] + " = " + leaf.coordinates()[i].text();
            if (!leaf.problem().model().isAngle(int(i)))
                for (const detail::End& end : detail::endsOf(leaf.coordinates()[i]))
                    out += std::string("    (never ") + (end.upper ? "above " : "below ") + detail::number(end.value, 6) + ")";
            out += "\n";
        }
        out += "\n" + leaf.problem().describe();
    }
    if (!data_->remarks.empty()) out += "\nNot applied:\n";
    for (const std::string& r : data_->remarks) out += "    " + r + "\n";
    return out;
}

Grid Plan::gridFor(std::size_t leaf, const std::vector<double>& lo, const std::vector<double>& hi, const std::vector<int>& points) const {
    const auto fail = [](const std::string& message) { throw std::invalid_argument("Plan::gridFor: " + message); };
    if (leaf >= leaves().size()) fail("there is no leaf " + std::to_string(leaf) + ", only " + std::to_string(leaves().size()));
    const Model &small = leaves()[leaf].problem().model(), &whole = original().model();
    if (lo.size() != std::size_t(whole.dim()) || hi.size() != lo.size())
        fail("the box needs a lowest and a highest value for each of the states " + detail::quoted(whole.stateNames()));
    if (points.size() != std::size_t(small.dim())) fail("give a number of points for each of the states " + detail::quoted(small.stateNames()));
    std::vector<detail::Range> box, range(points.size());
    for (std::size_t i = 0; i < lo.size(); ++i) {
        if (!(lo[i] <= hi[i]) || !std::isfinite(hi[i] - lo[i])) fail("the box of '" + whole.stateNames()[i] + "' goes from " + detail::number(lo[i]) + " to " + detail::number(hi[i]));
        box.push_back({lo[i], hi[i]});
    }
    detail::Tape(leaves()[leaf].coordinates()).range({box.data(), 0.0, nullptr, nullptr, nullptr}, range.data());
    std::vector<GridAxis> axes;
    for (std::size_t i = 0; i < points.size(); ++i) {
        const detail::StateData& s = small.data().states[i];
        if (s.angle) range[i] = {0.0, 2 * M_PI};
        if (s.limits) range[i] = *s.limits;
        if (!range[i].finite || !(range[i].lo < range[i].hi))
            fail("over this box, '" + s.name + "' " + (range[i].finite ? "is always " + detail::number(range[i].lo) : "is not finite everywhere") +
                 "; choose another one, or make the grid with hjb::gridFor() in the states of the leaf");
        axes.push_back({range[i].lo, range[i].hi, points[i]});
    }
    return hjb::gridFor(small, axes);
}

namespace {

using Answer = std::shared_ptr<const ValueFunction>;

[[noreturn]] void fail(const std::string& message) { throw std::invalid_argument("Plan: " + message); }

/// All tables in the formulas of a problem.
std::vector<std::shared_ptr<const Field::Data>> tablesOf(const Problem& p) {
    std::vector<Expr> list = p.model().rates();
    for (const detail::InputData& input : p.model().data().inputs) list.insert(list.end(), {input.lo, input.hi, input.radius});
    list.push_back(p.set());
    if (p.obstacle()) list.push_back(*p.obstacle());
    return detail::Tape(list).fields();
}

bool sameGrid(const Grid& a, const Grid& b) {
    bool same = a.dim == b.dim;
    for (std::size_t d = 0; same && d < std::size_t(a.dim); ++d)
        same = a.min[d] == b.min[d] && a.max[d] == b.max[d] && a.N[d] == b.N[d] && a.bdry[d] == b.bdry[d];
    return same;
}

Plan planFor(const Problem& problem, Leaf leaf, std::vector<std::string> remarks = {}) {
    return Plan(std::make_shared<const Plan::Data>(Plan::Data{problem, {std::move(leaf)}, Relation::Exact, std::move(remarks), {problem}, {}, {}}));
}

} // namespace

struct PlanSolver::Impl {
    Impl(const Plan& plan, const std::vector<Grid>& grids, const SolverOptions& options);

    /// Solves every leaf with solve(solver) and puts the answers together.
    template <typename Solve>
    Answer answer(double horizon, Solve&& solve);

    /// How one leaf is solved.
    struct Part {
        std::shared_ptr<const detail::Lift> lift;
        std::optional<Solver> solver;   // none if that of another leaf answers this one as well
    };
    std::string fileOf(int kernel, const std::string& file) const;
    std::vector<Part> partsFor(bool at_the_end, SolverOptions options) const;
    template <typename Solve>
    std::shared_ptr<const Solution> solved(Part& part, const Grid& grid, double horizon, Solve&& solve);
    template <typename Solve>
    std::vector<std::shared_ptr<const detail::LeafAnswer>> allSolved(std::vector<Part>& parts, double horizon, Solve&& solve);

    const std::shared_ptr<const Plan::Data> plan_;
    std::vector<Grid> grids_;           // without Grid::xs
    std::vector<std::size_t> solves_;   // for every leaf the first one that the same solve answers
    detail::Given given_;               // the values for the next solve
    std::vector<Part> parts_;
    /// The same leaves if only the end counts, for an upper bound from the values at single moments until last_.
    std::vector<Part> moments_;
    double last_ = 0.0;
    int kernels_ = 0;
};

PlanSolver::Impl::Impl(const Plan& plan, const std::vector<Grid>& grids, const SolverOptions& options)
    : plan_(plan.data()), given_(plan.original().model(), tablesOf(plan.original())) {
    const std::vector<Leaf>& leaves = plan_->leaves;
    if (grids.size() != leaves.size())
        fail("there must be one grid for each of the " + std::to_string(leaves.size()) + " problems of leaves(), got " + std::to_string(grids.size()));
    for (std::size_t k = 0; k < leaves.size(); ++k) {
        const std::vector<std::string>& names = leaves[k].problem().model().stateNames();
        if (grids[k].dim != int(names.size()))
            fail("the grid needs one dimension for each of the states " + detail::quoted(names) + ", got " +
                 std::to_string(grids[k].dim) + "; make it with gridFor(leaves()[" + std::to_string(k) + "].problem().model(), ...)");
        grids_.push_back(grids[k].withoutXs());
        // Leaves that differ in names only need one solve for all of them.
        std::size_t same = 0;
        while (same < k && !(sameGrid(grids[same], grids[k]) && detail::sameQuestion(leaves[same].problem(), leaves[k].problem()))) ++same;
        solves_.push_back(same);
    }
    if (detail::momentsBound(*plan_) && !options.keep.empty()) last_ = *std::max_element(options.keep.begin(), options.keep.end());
    for (std::size_t k = 0; k < solves_.size(); ++k) kernels_ += (solves_[k] == k) * (last_ > 0 ? 2 : 1);
    parts_ = partsFor(false, options);
    if (!(last_ > 0)) return;
    SolverOptions kept = options;
    kept.keep.push_back(0.0);   // V is looked up between two times
    moments_ = partsFor(true, kept);
}

/// The file of one kernel, which counts from 1.
std::string PlanSolver::Impl::fileOf(int kernel, const std::string& file) const {
    return file.empty() || kernels_ == 1 ? file : file + "." + std::to_string(kernel);
}

std::vector<PlanSolver::Impl::Part> PlanSolver::Impl::partsFor(bool at_the_end, SolverOptions options) const {
    int kernel = at_the_end ? kernels_ / 2 : 0;
    const std::string file = options.kernel_file;
    std::vector<Part> out;
    for (std::size_t k = 0; k < solves_.size(); ++k) {
        const Leaf& leaf = plan_->leaves[k];
        Problem whole = plan_->parts[k], reduced = leaf.problem();
        if (at_the_end) whole.atTheEndOnly(), reduced.atTheEndOnly();
        out.push_back({std::make_shared<const detail::Lift>(whole, Leaf(reduced, leaf.coordinates(), leaf.steps())), {}});
        out[k].lift->gaps(grids_[k], 0.0, given_);   // lift() refuses every grid that will not do, this most of them before a kernel is compiled
        if (solves_[k] != k) continue;
        options.kernel_file = fileOf(++kernel, file);
        out[k].solver.emplace(reduced, grids_[k], options);
    }
    return out;
}

template <typename Solve>
std::shared_ptr<const Solution> PlanSolver::Impl::solved(Part& part, const Grid& grid, double horizon, Solve&& solve) {
    try {
        return solve(*part.solver);
    } catch (const CudaError&) {
        throw;
    } catch (const SolveError& e) {   // V falls faster and faster at the edge of a wide gap
        for (const detail::Gap& g : part.lift->gaps(grid, horizon, given_))
            if (g.wide)
                throw SolveError(std::string(e.what()) + ". The axis of '" + part.lift->leaf.problem().model().stateNames()[std::size_t(g.axis)] +
                                 "' leaves out states inside the set, and over a long horizon V falls there without limit: let it come "
                                 "closer to its end, or use solveUntilSettled()");
        throw;
    }
}

template <typename Solve>
std::vector<std::shared_ptr<const detail::LeafAnswer>> PlanSolver::Impl::allSolved(std::vector<Part>& parts, double horizon, Solve&& solve) {
    std::vector<std::shared_ptr<const Solution>> solutions;
    std::vector<std::shared_ptr<const detail::LeafAnswer>> out;
    for (std::size_t k = 0; k < parts.size(); ++k) {
        solutions.push_back(parts[k].solver ? solved(parts[k], grids_[k], horizon, solve) : solutions[solves_[k]]);
        out.push_back(detail::lift(parts[k].lift, solutions[k], given_));
    }
    return out;
}

template <typename Solve>
Answer PlanSolver::Impl::answer(double horizon, Solve&& solve) {
    if (parts_.size() == 1 && plan_->leaves[0].steps().empty()) return solved(parts_[0], grids_[0], horizon, solve);
    std::vector<std::shared_ptr<const detail::LeafAnswer>> leaves = allSolved(parts_, horizon, solve), moments;
    if (leaves.size() == 1) return leaves[0];
    std::string notes;
    const double last = std::min(last_, horizon);
    if (last > 0) {
        moments = allSolved(moments_, last, [&](Solver& s) { return s.solve(last); });
        notes = "The upper bound comes from the least of the values for single moments, up to " + detail::number(last) + " s.\n";
    } else if (detail::momentsBound(*plan_)) {
        notes = "Most lost states are only Undecided. With V at several times (SolverOptions::keep), there is an upper bound as well.\n";
    }
    return detail::combine(plan_, std::move(leaves), std::move(moments), solves_, notes, given_);
}

PlanSolver::PlanSolver(const Plan& plan, const std::vector<Grid>& grids, const SolverOptions& options)
    : impl_(std::make_unique<Impl>(plan, grids, options)) {}
PlanSolver::~PlanSolver() = default;
PlanSolver::PlanSolver(PlanSolver&&) noexcept = default;
PlanSolver& PlanSolver::operator=(PlanSolver&&) noexcept = default;

std::shared_ptr<const ValueFunction> PlanSolver::solve(double horizon) {
    return impl_->answer(horizon, [&](Solver& s) { return s.solve(horizon); });
}
std::shared_ptr<const ValueFunction> PlanSolver::solveUntilSettled(double max_horizon) {
    return impl_->answer(max_horizon, [&](Solver& s) { return s.solveUntilSettled(max_horizon); });
}

void PlanSolver::set(const Expr& parameter, double value) {
    const std::size_t k = detail::numberToSet(impl_->plan_->original.model().data().parameters, parameter, value, "PlanSolver::set");
    for (std::vector<Impl::Part>* parts : {&impl_->parts_, &impl_->moments_})
        for (Impl::Part& part : *parts) if (part.solver) part.solver->set(parameter, value);
    impl_->given_.parameters[k] = value;
}

void PlanSolver::set(const Field& field, const std::vector<double>& values) {
    const std::size_t k = detail::numberToSet(impl_->given_.tables, field, values, "PlanSolver::set");
    for (std::vector<Impl::Part>* parts : {&impl_->parts_, &impl_->moments_})
        for (Impl::Part& part : *parts) {
            if (!part.solver) continue;
            const auto used = tablesOf(part.lift->leaf.problem());
            if (std::find(used.begin(), used.end(), field.data()) != used.end()) part.solver->set(field, values);
        }
    impl_->given_.replace(k, values);
}

void PlanSolver::saveKernels(const std::string& file) const {
    int kernel = 0;
    for (const std::vector<Impl::Part>* parts : {&impl_->parts_, &impl_->moments_})
        for (const Impl::Part& part : *parts)
            if (part.solver) part.solver->saveKernel(impl_->fileOf(++kernel, file));
}

std::shared_ptr<const ValueFunction> Plan::solve(const std::vector<Grid>& grids, double horizon, const SolverOptions& options) const {
    return PlanSolver(*this, grids, options).solve(horizon);
}
std::shared_ptr<const ValueFunction> Plan::solveUntilSettled(const std::vector<Grid>& grids, double max_horizon,
                                                             const SolverOptions& options) const {
    return PlanSolver(*this, grids, options).solveUntilSettled(max_horizon);
}

Plan reduce(const Problem& problem) {
    std::vector<std::string> remarks;
    Leaf leaf = detail::reduceFully(problem, remarks);
    return planFor(problem, std::move(leaf), std::move(remarks));
}

Plan reduce(const Problem& problem, const std::vector<std::pair<std::string, Expr>>& coordinates,
            const std::function<std::vector<Expr>(const std::vector<Expr>&)>& inverse) {
    const auto fail = [](const std::string& message) { detail::fail(message); };
    const std::size_t n = std::size_t(problem.model().dim());
    if (coordinates.empty() || coordinates.size() > n)
        fail("give at least one coordinate and at most as many as there are states (" + std::to_string(n) + "), got " +
             std::to_string(coordinates.size()));
    if (!inverse) fail("the inverse is empty; it must return the original states for given coordinates");
    const auto taken = [](const auto& list, const std::string& name) {
        return std::any_of(list.begin(), list.end(), [&](const auto& s) { return s.name == name; });
    };
    std::vector<std::string> names;
    std::vector<Expr> formulas;
    for (const auto& c : coordinates) {
        const detail::ModelData& m = problem.model().data();
        if (taken(m.inputs, c.first) || taken(m.parameters, c.first))
            fail("the coordinate '" + c.first + "' has the name of an input or a parameter of the model; choose another one");
        names.push_back(c.first);
        formulas.push_back(c.second);
    }
    const detail::Inverse all_states = [&](const std::vector<Expr>& z) {
        std::vector<Expr> x = inverse(z);
        if (x.size() != n)
            fail("the inverse returns " + std::to_string(x.size()) + " states, but the model has " + std::to_string(n) + ": " +
                 detail::quoted(problem.model().stateNames()));
        return x;
    };
    detail::Restated r = detail::restate(problem, names, formulas, all_states);
    detail::test(problem, formulas, r);
    if (!detail::areIndependent(problem, formulas, all_states))
        r.assumptions.push_back(detail::noInterest(problem, names.size() == 1 ? "the slope of '" + names[0] + "' is 0"
                                                                              : "the slopes of " + detail::quoted(names) + " depend on each other") +
                                ". V can be too steep for the grid beside them; a distance does better there than its square");
    const std::string what = std::to_string(n) + " -> " + detail::stateCount(names.size()) + ": the coordinate" + (names.size() > 1 ? "s " : " ") + detail::quoted(names);
    return planFor(problem, Leaf(std::move(r.problem), formulas, {{what, Relation::Exact, r.assumptions}}));
}

} // namespace hjb
