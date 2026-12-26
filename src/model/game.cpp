// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Mirror AI, Corp.

#include "detail/game.hpp"
#include "detail/stage.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace hjb {
namespace detail {

std::string quoted(const std::vector<std::string>& names) {
    std::string out;
    for (std::size_t i = 0; i < names.size(); ++i)
        out += (i == 0 ? "'" : i + 1 == names.size() ? " and '" : ", '") + names[i] + "'";
    return out;
}

std::string brief(const Expr& formula) {
    const std::string text = formula.text();
    return text.size() > 80 ? text.substr(0, 77) + "..." : text;
}

namespace {

constexpr double kTwoPi = 6.28318530717958647693;

[[noreturn]] void fail(const std::string& message) { throw std::invalid_argument("Model: " + message); }

bool isZero(const Expr& e) { return e.isConstant() && e.constant() == 0; }

/// Refuses a formula unless the algebra shows that it stays the same when an angle grows by a
/// turn. Trying out numbers would miss a jump that is small, or that comes with other parameters.
void checkAngles(const ModelData& model, const Expr& e, const std::string& what) {
    for (std::size_t a = 0; a < model.states.size(); ++a) {
        if (!model.states[a].angle || !(e.node()->dependence.states >> a & 1)) continue;
        Algebra algebra;
        const Expr h = model.states[a].symbol;
        std::map<const Node*, Expr> turned = {{h.node().get(), h + kTwoPi}};
        std::string table;   // that does not repeat
        forEachNode(e, [&](const Node& n) {
            if (n.op != Op::Lookup) return;
            std::vector<Expr> at;
            for (std::size_t i = 0; i < n.args.size(); ++i) {
                const Expr &before = n.args[i], after = substitute(before, turned);
                const auto shift = Algebra::add(algebra.polynomial(after), algebra.polynomial(before), -1.0);
                const Field::Axis& axis = n.field->axes[i];
                double turns;
                bool same = Algebra::isConstant(shift, turns);
                turns /= axis.max - axis.min;
                // People write a period of 2 pi with five or more digits.
                same = same && (turns == 0 || (axis.periodic && std::fabs(turns - std::round(turns)) < 1e-5));
                at.push_back(same ? before : after);
                if (!same && table.empty()) table = n.field->name;
            }
            turned.emplace(&n, make(Op::Lookup, std::move(at), 0, n.field));
        });
        const Expr after = substitute(e, turned);
        if (Algebra::add(algebra.polynomial(after), algebra.polynomial(e), -1.0).empty()) continue;
        const std::string& name = model.states[a].name;
        const std::string advice = table.empty() ? "use sin and cos of it, or atan2(sin(" + name + "), cos(" + name +
                                                       ")) for its value between -pi and pi"
                                                 : "give the table '" + table +
                                                       "' a periodic axis for it, with a period of 2 * M_PI";
        throw std::invalid_argument(what + " is '" + e.text() + "', which changes when the angle '" + name +
                                    "' grows by 2 pi, or cannot be shown not to; " + advice);
    }
}

// ---- the rates as linear functions of the inputs ---------------------------------

/// constant + sum over the input components of factor * component
struct Linear {
    Expr constant;
    std::map<int, Expr> factors;
};

class LinearParts {
public:
    LinearParts(const ModelData& model, Algebra& algebra) : model_(model), algebra_(algebra) {}

    const Linear& operator()(const Expr& e) {
        const auto it = known_.find(e.node().get());
        if (it != known_.end()) return it->second;
        return known_[e.node().get()] = split(e);
    }

private:
    /// Without the factors that are zero after all.
    static void put(Linear& out, int component, const Expr& factor) {
        if (!isZero(factor)) out.factors[component] = factor;
    }

    static Linear scaled(const Linear& a, const std::function<Expr(const Expr&)>& scale) {
        Linear out;
        out.constant = scale(a.constant);
        for (const auto& f : a.factors) put(out, f.first, scale(f.second));
        return out;
    }

    static Linear combined(const Linear& a, const Linear& b,
                           const std::function<Expr(const Expr&, const Expr&)>& combine) {
        Linear out;
        out.constant = combine(a.constant, b.constant);
        std::map<int, std::pair<Expr, Expr>> both;
        for (const auto& f : a.factors) both[f.first].first = f.second;
        for (const auto& f : b.factors) both[f.first].second = f.second;
        for (const auto& f : both) put(out, f.first, combine(f.second.first, f.second.second));
        return out;
    }

    /// True if the inputs in a formula cancel; it is then a.constant.
    bool inputsCancel(const Linear& a) {
        return std::all_of(a.factors.begin(), a.factors.end(),
                           [&](const auto& f) { return isZero(algebra_.simplify(f.second)); });
    }

    [[noreturn]] void refuse(const Expr& e) {
        std::vector<std::string> names;
        for (const InputData& input : model_.inputs)
            for (const Expr& w : input.components)
                if (e.node()->dependence.inputs & w.node()->dependence.inputs) names.push_back(w.text());
        const Op op = e.node()->op;
        std::string why = "the term '" + e.text() + "' ";
        if (op == Op::Multiply && names.size() > 1) why += "multiplies the inputs " + quoted(names);
        else why += "is not linear in the input" + std::string(names.size() > 1 ? "s " : " ") + quoted(names);
        why += "; the rates must be linear in the inputs, without products of them.";
        if (names.size() == 1 && op != Op::Multiply && op != Op::Power)
            why += " If '" + names[0] + "' appears only like this, make the whole expression the input" +
                   " and give its range as the limits";
        else if (op == Op::Multiply)
            why += " Make one of them a state, whose rate is a new input, or keep it constant";
        else
            why += " Choose inputs that enter linearly";
        throw std::invalid_argument(why);
    }

    Linear split(const Expr& e) {
        const Node& n = *e.node();
        Linear out;
        if (!n.dependence.inputs) {
            out.constant = e;
            return out;
        }
        if (n.op == Op::Input) {
            out.factors[n.index] = 1.0;
            return out;
        }
        std::vector<Linear> a;
        for (const Expr& x : n.args) a.push_back((*this)(x));
        switch (n.op) {
            case Op::Negate: return scaled(a[0], [](const Expr& x) { return -x; });
            case Op::Add: return combined(a[0], a[1], [](const Expr& x, const Expr& y) { return x + y; });
            case Op::Subtract: return combined(a[0], a[1], [](const Expr& x, const Expr& y) { return x - y; });
            case Op::Multiply:
                if (inputsCancel(a[1])) return scaled(a[0], [&](const Expr& x) { return x * a[1].constant; });
                if (inputsCancel(a[0])) return scaled(a[1], [&](const Expr& x) { return a[0].constant * x; });
                break;
            case Op::Divide:
                if (inputsCancel(a[1])) return scaled(a[0], [&](const Expr& x) { return x / a[1].constant; });
                break;
            case Op::Select:
                if (inputsCancel(a[0]) && inputsCancel(a[1]))
                    return combined(a[2], a[3], [&](const Expr& x, const Expr& y) {
                        return make(Op::Select, {a[0].constant, a[1].constant, x, y}, n.index);
                    });
                break;
            default: break;
        }
        // The other functions are fine if the inputs in their arguments cancel.
        if (n.op != Op::Multiply && n.op != Op::Divide && n.op != Op::Select &&
            std::all_of(a.begin(), a.end(), [&](const Linear& x) { return inputsCancel(x); })) {
            std::vector<Expr> constants;
            for (const Linear& x : a) constants.push_back(x.constant);
            out.constant = make(n.op, std::move(constants), n.index, n.field);
            return out;
        }
        refuse(e);
    }

    const ModelData& model_;
    Algebra& algebra_;
    std::unordered_map<const Node*, Linear> known_;
};

// ---- collecting inputs that act alike --------------------------------------------

/// The entries of G G^T on and above the diagonal, times factor.
std::vector<Algebra::Polynomial> squared(Algebra& algebra, const std::vector<Expr>& gain, int rows, int columns,
                                         const Algebra::Polynomial& factor) {
    std::vector<Algebra::Polynomial> g, out;
    for (const Expr& e : gain) g.push_back(algebra.polynomial(e));
    for (int i = 0; i < rows; ++i)
        for (int j = i; j < rows; ++j) {
            Algebra::Polynomial sum;
            for (int k = 0; k < columns; ++k)
                sum = Algebra::add(sum, algebra.multiply(g[std::size_t(i * columns + k)], g[std::size_t(j * columns + k)]));
            out.push_back(algebra.multiply(factor, sum));
        }
    return out;
}

/// True if a = factor * b for whole matrices. Comparing single axes is not enough: a ball
/// couples its components.
bool proportional(const std::vector<Algebra::Polynomial>& a, const std::vector<Algebra::Polynomial>& b,
                  double& factor) {
    factor = 0.0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        if (a[i].empty() && b[i].empty()) continue;
        double here;
        if (b[i].empty() || !Algebra::proportional(a[i], b[i], here)) return false;
        if (factor == 0.0) factor = here;
        if (!Algebra::add(a[i], b[i], -factor).empty()) return false;
    }
    return factor > 0.0;
}

} // namespace

void checkSymbols(const ModelData& model, const Expr& e, const std::string& what, bool inputs_allowed) {
    named(what, [&] {
        checkDepth(e.node()->depth, kMaxWrittenDepth);
        return Algebra().polynomial(e);   // throws for a formula that is undefined everywhere
    });
    forEachNode(e, [&](const Node& n) {
        const auto known = [&](const Expr& symbol) { return symbol.node().get() == &n; };
        bool mine = true;
        std::string kind;
        if (n.op == Op::State) {
            kind = "state";
            mine = n.index < int(model.states.size()) && known(model.states[std::size_t(n.index)].symbol);
        } else if (n.op == Op::Parameter) {
            kind = "parameter";
            mine = n.index < int(model.parameters.size()) && known(model.parameters[std::size_t(n.index)].symbol);
        } else if (n.op == Op::Input) {
            kind = "input";
            mine = std::any_of(model.inputs.begin(), model.inputs.end(), [&](const InputData& input) {
                return std::any_of(input.components.begin(), input.components.end(), known);
            });
        }
        if (!mine)
            throw std::invalid_argument(what + " uses the " + kind + " '" + n.name + "', which belongs to another model");
        if (n.op == Op::Input && !inputs_allowed)
            throw std::invalid_argument(what + " must not depend on inputs, but uses '" + n.name + "'");
    });
}

void checkFormula(const ModelData& model, const Expr& e, const std::string& what, bool inputs_allowed) {
    checkSymbols(model, e, what, inputs_allowed);
    checkAngles(model, e, what);
}

// ---- Game ----------------------------------------------------------------------

Game::Game(const Model& model, Goal goal) : model_(model) {
    const ModelData& m = model_.data();
    const std::vector<Expr> rates = model_.rates();   // throws if one is missing
    const std::size_t n = rates.size();
    control_sign = goal == Goal::Avoid ? 1 : -1;
    Algebra algebra;

    // The simplified formula can be finite where the one that was written is not, as for x / x.
    const auto simplified = [&](const Expr& e, const std::string& name) {
        if (!e.node()->total) guards.push_back({e, {}, "", name});
        return algebra.simplify(e);
    };

    // Split every rate into its drift and one factor per input component.
    LinearParts parts(m, algebra);
    std::vector<Linear> linear;
    for (std::size_t i = 0; i < n; ++i) {
        const std::string state = "'" + m.states[i].name + "'", name = "the rate of " + state;
        named("Model: " + name, [&] {
            Linear l = parts(rates[i]);
            Expr b = l.constant;
            for (const InputData& input : m.inputs)
                for (const Expr& w : input.components) {
                    const auto f = l.factors.find(w.node()->index);
                    if (f == l.factors.end()) continue;
                    f->second = simplified(f->second, "the effect of '" + w.text() + "' on " + state);
                    b += f->second * input.centre;
                }
            drift.push_back(simplified(b, name));
            linear.push_back(std::move(l));
        });
    }

    for (std::size_t k = 0; k < m.inputs.size(); ++k) {
        const InputData& input = m.inputs[k];
        const bool raises = (input.owner == Player::Control) == (goal == Goal::Avoid);
        Block block{int(k), input.owner, raises ? 1 : -1, int(input.components.size()), input.centre, input.radius, {}};
        for (const Linear& l : linear)
            for (const Expr& w : input.components) {
                const auto f = l.factors.find(w.node()->index);
                block.gain.push_back(f == l.factors.end() ? Expr(0.0) : f->second);
            }
        blocks.push_back(std::move(block));
        if (input.ball && !input.radius.isConstant())
            guards.push_back({input.radius, Expr(0.0), "is negative", "the radius of '" + input.name + "'"});
        if (!input.ball && !(input.lo.isConstant() && input.hi.isConstant()))
            guards.push_back({input.hi, input.lo, "is below its lower limit", "the upper limit of '" + input.name + "'"});
    }
    findTerms(algebra);
    for (std::size_t i = 0; i < drift.size(); ++i) bounds.push_back(bound(algebra, i));
    findSaturations();

    std::vector<Expr> list = rates;
    for (const InputData& input : m.inputs) list.insert(list.end(), {input.lo, input.hi, input.radius});
    fields = Tape(list).fields();
    rates_ = Tape(rates, fields);
    list = drift;
    for (const Term& t : terms) {
        list.push_back(t.weight);
        list.insert(list.end(), t.gain.begin(), t.gain.end());
    }
    coefficients_ = Tape(list, fields);
    makeInputs();
    bounds_ = Tape(bounds, fields);
    list.clear();
    for (const Guard& g : guards) {
        list.push_back(g.value);
        list.push_back(g.at_least.value_or(0.0));
    }
    guards_ = Tape(list, fields);
}

Game::Game(const Game& other, const std::vector<std::vector<Expr>>& D) : fields(other.fields), blocks(other.blocks), model_(other.model_) {
    Algebra algebra;
    for (Block& block : blocks) {
        const std::size_t m = std::size_t(block.size);
        std::vector<Expr> gain;
        for (const std::vector<Expr>& row : D)
            for (std::size_t c = 0; c < m; ++c) {
                Expr sum;
                for (std::size_t j = 0; j < row.size(); ++j) sum += row[j] * block.gain[j * m + c];
                gain.push_back(algebra.vanishes(algebra.polynomial(sum)) ? Expr(0.0) : algebra.simplify(sum));
            }
        block.gain = std::move(gain);
    }
    makeInputs();
}

void Game::makeInputs() {
    std::vector<Expr> list;
    for (const Block& b : blocks) {
        list.push_back(b.centre);
        list.push_back(b.radius);
        list.insert(list.end(), b.gain.begin(), b.gain.end());
    }
    inputs_ = Tape(list, fields);
}

/// One term for each input, or for several that act along the same directions.
void Game::findTerms(Algebra& algebra) {
    struct Matrices {   // G G^T of the first input of a term, without and with its radius
        std::vector<Algebra::Polynomial> plain, weighted;
    };
    std::vector<Matrices> matrices;
    for (std::size_t k = 0; k < blocks.size(); ++k) {
        const Block& block = blocks[k];
        const Algebra::Polynomial radius = algebra.polynomial(block.radius);
        Matrices own;
        own.plain = squared(algebra, block.gain, dim(), block.size, Algebra::constant(1));
        const bool moves = std::any_of(own.plain.begin(), own.plain.end(), [](const auto& p) { return !p.empty(); });
        if (!moves || radius.empty()) continue;
        own.weighted = squared(algebra, block.gain, dim(), block.size, algebra.multiply(radius, radius));

        std::size_t t = 0;
        double c = 1.0;
        Expr added;
        for (; t < terms.size(); ++t) {
            if (proportional(own.plain, matrices[t].plain, c)) {
                added = block.radius;
                break;
            }
            if (proportional(own.weighted, matrices[t].weighted, c)) {
                added = blocks[std::size_t(terms[t].blocks[0])].radius;
                break;
            }
        }
        if (t == terms.size()) {
            terms.push_back({block.sign * block.radius, block.size, block.gain, {int(k)}});
            matrices.push_back(std::move(own));
            continue;
        }
        Term& term = terms[t];
        const double factor = block.sign * std::sqrt(c);
        const bool cancels = Algebra::add(algebra.polynomial(term.weight), algebra.polynomial(added), factor).empty();
        term.weight = cancels ? Expr(0.0) : algebra.simplify(term.weight + factor * added);
        term.blocks.push_back(int(k));
    }
    const auto gone = [](const Term& t) { return isZero(t.weight); };
    terms.erase(std::remove_if(terms.begin(), terms.end(), gone), terms.end());
}

/// alpha_i = |b_i| + sum |weight| |row i of G|, by the Cauchy-Schwarz inequality.
Expr Game::bound(Algebra& algebra, std::size_t state, const Term* without) const {
    Expr sum = abs(drift[state]);
    for (const Term& t : terms) {
        if (&t == without) continue;
        Expr squares, last;
        int entries = 0;
        for (std::size_t c = 0; c < std::size_t(t.size); ++c) {
            const Expr& g = t.gain[state * std::size_t(t.size) + c];
            if (isZero(g)) continue;
            ++entries;
            last = g;
            squares += pow(g, 2);
        }
        if (entries) sum += abs(t.weight) * (entries == 1 ? abs(last) : sqrt(algebra.simplify(squares)));
    }
    return sum;
}

/// Refuses a limit on a state that is not driven by one scalar input of its own: cutting
/// its range would then also change something else.
void Game::findSaturations() {
    const ModelData& m = model_.data();
    for (std::size_t i = 0; i < drift.size(); ++i) {
        const StateData& s = m.states[i];
        if (!s.limits) continue;
        const std::string name = "saturate('" + s.name + "')";
        std::vector<std::string> drivers;
        int driver = -1;
        for (std::size_t k = 0; k < blocks.size(); ++k)
            for (std::size_t c = 0; c < std::size_t(blocks[k].size); ++c)
                if (!isZero(blocks[k].gain[i * std::size_t(blocks[k].size) + c])) {
                    drivers.push_back(m.inputs[k].components[c].text());
                    driver = int(k);
                }
        const double little = 1e-4 * (s.limits->hi - s.limits->lo);
        if (drivers.empty()) {
            fail(name + ": no input drives '" + s.name + "'. If another state does and it stops at the limits, say this in its rate: select(" + s.name +
                 " <= " + number(s.limits->lo + little) + ", max(rate, 0), select(" + s.name + " >= " + number(s.limits->hi - little) + ", min(rate, 0), rate))");
        }
        const std::string instead = ". Leave the call out, because the control gains nothing by a move over the edge of the grid. If a disturbance or the drift leads there, too, "
                                    "end the limits of the inputs there, as in Interval{select(" + s.name + " <= " + number(s.limits->lo + little) + ", 0, -a), select(" +
                                    s.name + " >= " + number(s.limits->hi - little) + ", 0, a)}";
        if (drivers.size() > 1)
            fail(name + ": " + quoted(drivers) + " drive '" + s.name + "', but only a single scalar input may" + instead);
        const std::string input = "'" + drivers[0] + "'";
        const Block& block = blocks[std::size_t(driver)];
        if (block.size > 1)
            fail(name + ": " + input + " is part of a vector input, but only a scalar input of its own may drive '" +
                 s.name + "'" + instead);
        for (std::size_t j = 0; j < drift.size(); ++j)
            if (j != i && !isZero(block.gain[j]))
                fail(name + ": the input " + input + " also drives '" + m.states[j].name + "'" + instead);
        const auto term = std::find_if(terms.begin(), terms.end(), [&](const Term& t) { return t.blocks[0] == driver; });
        if (term == terms.end()) fail(name + ": the limits of " + input + " leave it no room");
        saturations.push_back({int(i), s.limits->lo, s.limits->hi, int(term - terms.begin())});

        const Expr reach = abs(term->weight * term->gain[i]);
        const std::string message = "is too weak to stop '" + s.name + "' at its limit";
        guards.push_back({reach, drift[i], message, "the input " + input, int(i), 1});
        guards.push_back({reach, -drift[i], message, "the input " + input, int(i), -1});
    }
}

std::string Game::failure(const Point& at, const int* side) const {
    const auto where = [&] {
        std::string out = " at ";
        for (std::size_t i = 0; i < drift.size(); ++i) out += model_.stateNames()[i] + " = " + number(at.x[i], 6) + ", ";
        return out + "t = " + number(at.t, 6);
    };
    std::vector<double> v(guards_.results().size());
    guards_.evaluate(at, v.data());
    for (std::size_t k = 0; k < guards.size(); ++k) {
        const Guard& g = guards[k];
        if (g.state >= 0 && (!side || side[g.state] != g.side)) continue;
        const double value = v[2 * k], least = v[2 * k + 1];
        if (!std::isfinite(value)) return g.name + " is not finite" + where();
        if (!std::isfinite(least)) return "the lower bound for " + g.name + " is not finite" + where();
        if (g.at_least && value < least - 1e-12 * (std::fabs(value) + std::fabs(least)))
            return g.name + " " + g.message + where() + " (" + number(value) + " < " + number(least) + ")";
    }
    return "";
}

void Game::saturated(int side, double& drift, double& reach) {
    double lo = drift - reach, hi = drift + reach;
    if (side > 0) {
        lo = std::min(lo, 0.0);
        hi = std::min(hi, 0.0);
    } else if (side < 0) {
        lo = std::max(lo, 0.0);
        hi = std::max(hi, 0.0);
    }
    drift = 0.5 * (lo + hi);
    reach = 0.5 * (hi - lo);
}

double Game::hamiltonian(const Point& at, const double* p, const int* side) const {
    const std::size_t n = drift.size();
    std::vector<double> c(coefficients_.results().size());
    coefficients_.evaluate(at, c.data());
    const double* next = c.data() + n;
    double h = 0.0;
    for (std::size_t k = 0; k < terms.size(); ++k) {
        const std::size_t m = std::size_t(terms[k].size);
        const double weight = *next++;
        double squares = 0.0;
        for (std::size_t j = 0; j < m; ++j) {
            double sum = 0.0;
            for (std::size_t i = 0; i < n; ++i) sum += next[i * m + j] * p[i];
            squares += sum * sum;
        }
        double value = weight * std::sqrt(squares);
        for (const Saturation& s : saturations) {
            if (s.term != int(k) || !side || side[s.state] == 0) continue;
            const std::size_t i = std::size_t(s.state);
            double reach = std::fabs(weight * next[i]);
            saturated(side[s.state], c[i], reach);
            value = (weight < 0 ? -reach : reach) * std::fabs(p[i]);
        }
        h += value;
        next += n * m;
    }
    for (std::size_t i = 0; i < n; ++i) h += c[i] * p[i];
    return h;
}

void Game::dissipation(const Point& at, double* alpha) const { bounds_.evaluate(at, alpha); }

int Game::signOf(const Term& term) const {
    if (term.weight.isConstant()) return term.weight.constant() < 0 ? -1 : 1;
    const int sign = blocks[std::size_t(term.blocks[0])].sign;
    const bool same = std::all_of(term.blocks.begin(), term.blocks.end(), [&](int b) { return blocks[std::size_t(b)].sign == sign; });
    return same ? sign : 0;
}

double Game::ridgeExcess(const Point& at, const double* dc, const double* hj, const double* near_dc, const double* near_hj, const Ridges<double>& asked, const int* side,
                         const int* end, const double* per_step) const {
    const std::size_t n = drift.size();
    std::vector<double> c(coefficients_.results().size());
    coefficients_.evaluate(at, c.data());
    const double* next = c.data() + n;
    const double up = control_sign;
    std::vector<double> alpha(n);
    dissipation(at, alpha.data());
    double excess = 0.0;
    for (const Term& term : terms) {
        const std::size_t m = std::size_t(term.size);
        const double weight = *next++, *gain = next;
        next += n * m;
        const auto limit = std::find_if(saturations.begin(), saturations.end(), [&](const Saturation& s) { return &terms[std::size_t(s.term)] == &term; });
        if (up * weight <= 0 || (limit != saturations.end() && side[limit->state])) continue;
        double squares = 0.0, spread = 0.0, along = 0.0, down = 0.0, most = 0.0, crossing = 0.0;
        for (std::size_t i = 0; i < n; ++i) {
            double row = 0.0;
            for (std::size_t j = 0; j < m; ++j) row += gain[i * m + j] * gain[i * m + j];
            spread += up * std::sqrt(row) * hj[i];
            const auto gains = term.gain.begin() + std::ptrdiff_t(i * m);   // the formulas, as in a kernel: a gain can be 0 at this state only
            if (!std::all_of(gains, gains + std::ptrdiff_t(m), isZero)) crossing += std::max(alpha[i] / std::fabs(weight) - std::sqrt(row), 0.0) * std::fabs(hj[i]);
        }
        bool at_edge = false;
        for (std::size_t j = 0; j < m; ++j) {
            double value = 0.0, slope = 0.0, fall = 0.0;
            bool out[2] = {};   // the way with the component, and against it
            double moves = 0.0;
            for (std::size_t i = 0; i < n; ++i) moves += std::fabs(gain[i * m + j]) * per_step[i];
            for (std::size_t i = 0; i < n; ++i) {
                const double effect = gain[i * m + j];
                value += effect * dc[i];
                slope += up * effect * near_dc[i];
                fall += up * std::fabs(effect) * near_hj[i];
                if (!(std::fabs(effect) * per_step[i] > 1e-3 * moves)) continue;
                out[0] = out[0] || effect * end[i] > 0;
                out[1] = out[1] || effect * end[i] < 0;
            }
            at_edge = at_edge || out[0] || out[1];
            squares += value * value;
            along += slope * slope;
            down += std::pow(std::min(fall, 0.0), 2);
            most += std::pow(std::max({0.0, out[0] ? 0.0 : fall + slope, out[1] ? 0.0 : fall - slope}), 2);
        }
        const double all = std::sqrt(squares) + spread, depth = std::sqrt(down);
        const double steepness = depth > 0 ? (std::sqrt(along) + 1e-3 * std::fabs(all)) / depth : asked.reach;
        const double share = at_edge ? 1.0 : asked.weight * std::min(std::max(2 * (asked.reach - steepness), 0.0), 1.0);
        excess += weight * share * (all - std::max(std::min(all, std::sqrt(most)), -asked.drift * crossing));
    }
    return excess;
}

std::vector<double> Game::driftAt(const Point& at) const {
    std::vector<double> c(coefficients_.results().size());
    coefficients_.evaluate(at, c.data());
    c.resize(drift.size());
    return c;
}

std::vector<double> Game::inputsAt(const Point& at) const {
    std::vector<double> c(inputs_.results().size());
    inputs_.evaluate(at, c.data());
    return c;
}

Game::Pull Game::pull(const double* gain, std::size_t rows, std::size_t size, const double* p, const double* noise) {
    Pull out{std::vector<double>(size), 0.0, false};
    double error = 0.0, squares = 0.0;
    for (std::size_t i = 0; i < rows; ++i) {
        double row = 0.0;   // its length, which stays the same if the components are rotated
        for (std::size_t j = 0; j < size; ++j) {
            const double g = *gain++;
            out.direction[j] += g * p[i];
            row += g * g;
        }
        error += std::sqrt(row) * (1e-12 * std::fabs(p[i]) + (noise ? noise[i] : 0.0));
    }
    for (const double d : out.direction) squares += d * d;
    out.length = std::sqrt(squares);
    out.clear = out.length > error;
    return out;
}

BestInputs Game::bestInputs(const Point& at, const double* p, const double* noise, const double* q, const double* q_noise, double least) const {
    const std::vector<double> c = inputsAt(at);
    const double* next = c.data();
    BestInputs best;
    for (const Block& block : blocks) {
        const std::size_t m = std::size_t(block.size), rows = block.gain.size() / m;
        const double centre = *next++, radius = *next++;
        Pull along = pull(next, rows, m, p, noise);
        if (q && block.owner == Player::Control && (!along.clear || radius * along.length < least)) along = pull(next, rows, m, q, q_noise);
        next += rows * m;
        const bool clear = along.clear;
        std::vector<double>& direction = along.direction;   // the quotient of a scalar is exactly +-1
        for (double& d : direction) d = centre + (clear ? block.sign * radius * (d / along.length) : 0.0);
        const bool matters = std::any_of(block.gain.begin(), block.gain.end(), [](const Expr& g) { return !isZero(g); });
        const std::string& name = model_.data().inputs[std::size_t(block.input)].name;
        (block.owner == Player::Control ? best.control : best.disturbance)[name] = direction;
        best.clear[name] = clear || !matters;
    }
    return best;
}

std::vector<double> Game::rates(const Point& at, const InputValues& control, const InputValues& disturbance) const {
    const ModelData& m = model_.data();
    std::vector<double> w(std::size_t(m.components)), out(m.states.size());
    for (const InputData& input : m.inputs) {
        const std::vector<double>& given = (input.owner == Player::Control ? control : disturbance).at(input.name);
        std::copy(given.begin(), given.end(), w.begin() + input.first);
    }
    Point with_inputs = at;
    with_inputs.w = w.data();
    rates_.evaluate(with_inputs, out.data());
    for (const Saturation& s : saturations) {
        double& rate = out[std::size_t(s.state)];
        const double x = at.x[s.state];
        if ((x >= s.hi && rate > 0) || (x <= s.lo && rate < 0)) rate = 0.0;
    }
    return out;
}

} // namespace detail
} // namespace hjb
