// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Mirror AI, Corp.

#include "detail/formula.hpp"

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <set>
#include <stdexcept>
#include <tuple>
#include <unordered_set>

namespace hjb {
namespace detail {

namespace {

using Polynomial = Algebra::Polynomial;
using Monomial = Algebra::Monomial;

constexpr double kTolerance = 1e-12;
constexpr std::size_t kMaxTerms = 4000;    // of a product
constexpr double kMaxWork = 5e6;           // of one Algebra, in terms: up to ten seconds
constexpr std::size_t kMaxAngles = 6;      // the sine of a longer sum is not expanded
constexpr std::size_t kMaxAngleConditions = 3;
constexpr int kMaxMultiple = 8;            // nor sin(9 x) and exp(9 x)
constexpr std::size_t kMaxConditions = 4;      // a formula doubles with each
constexpr int kMaxPower = 1000000;             // of products of powers
constexpr double kMaxExponent = 300;       // exp(x + 1000) is not expanded: exp(1000) is no number

bool isZero(const Algebra::Coefficient& c) { return std::fabs(c.value) <= kTolerance * c.scale; }

bool isSmallInteger(const Algebra::Coefficient& c) {
    const double whole = std::round(c.value);
    return whole != 0 && std::fabs(whole) <= kMaxMultiple && isZero({c.value - whole, c.scale});
}

/// Refuses a coefficient that would seem to be zero because its scale is infinite or 0.
void checkSize(const Algebra::Coefficient& c) {
    if (!(c.scale >= DBL_MIN && c.scale <= DBL_MAX))
        throw std::invalid_argument("a coefficient is too large or too small to compute with; choose other units");
}

/// Moves c * m into p.
void accumulate(Polynomial& p, const Monomial& m, const Algebra::Coefficient& c) {
    checkSize(c);
    if (isZero(c)) return;
    const auto inserted = p.emplace(m, c);
    if (inserted.second) return;
    Algebra::Coefficient& sum = inserted.first->second;
    sum.value += c.value;
    sum.scale += c.scale;
    checkSize(sum);
    if (isZero(sum)) p.erase(inserted.first);
}

/// The product of two monomials: the powers add up.
Monomial combine(const Monomial& a, const Monomial& b) {
    Monomial out;
    auto i = a.begin(), j = b.begin();
    while (i != a.end() || j != b.end()) {
        if (j == b.end() || (i != a.end() && i->first < j->first)) out.push_back(*i++);
        else if (i == a.end() || j->first < i->first) out.push_back(*j++);
        else {
            const int power = i->second + j->second;
            if (std::abs(power) > kMaxPower) throw std::invalid_argument("a power is too large");
            if (power != 0) out.emplace_back(i->first, power);
            ++i;
            ++j;
        }
    }
    return out;
}

bool same(const Polynomial& a, const Polynomial& b) {
    return a.size() == b.size() && std::equal(a.begin(), a.end(), b.begin(), [](const auto& s, const auto& t) {
        return s.first == t.first && isZero({s.second.value - t.second.value, s.second.scale + t.second.scale});
    });
}

/// The term that a polynomial is divided by to compare it with its multiples: the first one
/// whose coefficient is not small. A small one can have a large relative error.
Polynomial::const_iterator leadingTerm(const Polynomial& p) {
    double largest = 0.0;
    for (const auto& t : p) largest = std::max(largest, std::fabs(t.second.value));
    return std::find_if(p.begin(), p.end(), [&](const auto& t) { return std::fabs(t.second.value) > 0.0123 * largest; });
}

double leading(const Polynomial& p) { return leadingTerm(p)->second.value; }

Polynomial scaled(const Polynomial& p, double factor) { return Algebra::add({}, p, factor); }

} // namespace

// ---- arithmetic ----------------------------------------------------------------

Polynomial Algebra::constant(double value) {
    Polynomial p;
    if (value != 0) accumulate(p, {}, {value, std::fabs(value)});
    return p;
}

Polynomial Algebra::add(Polynomial a, const Polynomial& b, double factor) {
    for (const auto& t : b) accumulate(a, t.first, {factor * t.second.value, std::fabs(factor) * t.second.scale});
    return a;
}

/// c * m in normal form.
Polynomial Algebra::term(const Monomial& m, Coefficient c) {
    for (std::size_t i = 0; i < m.size(); ++i) {
        const int number = m[i].first, n = m[i].second;
        const Atom& a = atoms_[std::size_t(number)];
        const auto withPower = [&](int k) {
            Monomial rest = m;
            if (k == 0) rest.erase(rest.begin() + std::ptrdiff_t(i));
            else rest[i].second = k;
            return term(rest, c);
        };
        if (a.kind == Atom::Cos && n >= 2)
            return multiply(withPower(n - 2), add(constant(1), variable(a.parent, 2), -1.0));
        if (a.kind == Atom::Inverse && n > 0) return multiply(withPower(0), power(a.args[0], n));
        if (a.kind == Atom::Sqrt && std::abs(n) >= 2) return multiply(withPower(n % 2), power(a.args[0], n / 2));
        if (a.kind == Atom::Negative && n >= 2) return withPower(1);
    }
    return {{m, c}};
}

/// Fractions inside fractions could keep a search busy for hours and fill the memory.
void Algebra::spend(std::size_t terms) {
    work_ += double(terms);
    if (work_ > kMaxWork)
        throw std::invalid_argument("the formulas have too many terms when they are multiplied out, which happens with fractions inside fractions");
}

Polynomial Algebra::multiply(const Polynomial& a, const Polynomial& b) {
    if (a.size() * b.size() > kMaxTerms) {
        const double s = leading(a), t = leading(b);   // multiples of a product are the same atom
        Atom product;
        product.kind = Atom::Product;
        product.args = {scaled(a, 1 / s), scaled(b, 1 / t)};
        const auto before = [](const auto& u, const auto& v) {
            return std::tie(u.first, u.second.value) < std::tie(v.first, v.second.value);
        };
        if (std::lexicographical_compare(product.args[1].begin(), product.args[1].end(), product.args[0].begin(), product.args[0].end(), before))
            std::swap(product.args[0], product.args[1]);
        const auto known = [this](const Polynomial& p) {
            for (const auto& t : p)
                for (const auto& f : t.first)
                    if (!atoms_[std::size_t(f.first)].has_formula) return false;
            return true;
        };
        product.has_formula = known(a) && known(b);   // written down by formula() if it is needed
        return scaled(variable(intern(std::move(product))), s * t);
    }
    spend(a.size() * b.size());
    Polynomial out;
    for (const auto& s : a)
        for (const auto& t : b) {
            const Coefficient &x = s.second, &y = t.second;
            const double value = x.value * y.value;   // its relative error is the sum of theirs
            const Coefficient c{value, std::fabs(x.value) * y.scale + std::fabs(y.value) * x.scale - std::fabs(value)};
            for (const auto& u : term(combine(s.first, t.first), c)) accumulate(out, u.first, u.second);
        }
    return out;
}

Polynomial Algebra::power(const Polynomial& p, int n) {
    if (n < 0) return power(reciprocal(p), -n);
    Polynomial r = constant(1);
    for (int i = 0; i < n; ++i) r = multiply(r, p);
    return r;
}

Polynomial Algebra::reciprocal(const Polynomial& p) {
    if (p.empty()) throw std::invalid_argument("a formula divides by something that is always zero");
    if (p.size() == 1 && conditions(p).empty()) {
        Monomial inverse = p.begin()->first;
        for (auto& f : inverse) f.second = -f.second;
        const Coefficient& c = p.begin()->second;
        return term(inverse, {1 / c.value, c.scale / std::fabs(c.value) / std::fabs(c.value)});
    }
    const double c = leading(p);
    Atom a;
    a.kind = Atom::Inverse;
    a.args = {scaled(p, 1 / c)};
    a.formula = formula(a.args[0]);
    return scaled(variable(intern(std::move(a)), -1), 1 / c);
}

bool Algebra::proportional(const Polynomial& a, const Polynomial& b, double& factor) {
    if (a.empty() || a.size() != b.size()) return false;
    const auto in_b = leadingTerm(b), in_a = a.find(in_b->first);
    if (in_a == a.end()) return false;
    factor = in_a->second.value / in_b->second.value;
    return add(a, b, -factor).empty();
}

bool Algebra::isConstant(const Polynomial& p, double& value) {
    value = p.empty() ? 0.0 : leading(p);
    return p.empty() || (p.size() == 1 && p.begin()->first.empty());
}

/// Multiplies p by what it is divided by until no atom is left in a negative power.
bool Algebra::vanishes(Polynomial p) {
    while (true) {
        // An atom only contains atoms with lower numbers, so the highest one comes first.
        std::pair<int, int> divisor = {-1, 0};
        for (const auto& t : p)
            for (const auto& f : t.first)
                if (f.second < 0 && (f.first > divisor.first || (f.first == divisor.first && f.second < divisor.second)))
                    divisor = f;
        if (divisor.first < 0) return p.empty();
        spend(p.size());
        Polynomial product;
        for (const auto& t : p)
            for (const auto& u : term(combine(t.first, {{divisor.first, -divisor.second}}), t.second))
                accumulate(product, u.first, u.second);
        p = std::move(product);
    }
}

bool Algebra::multipliedOut() const {
    return std::none_of(atoms_.begin(), atoms_.end(), [](const Atom& a) { return a.kind == Atom::Product; });
}

void Algebra::assumeNotNegative(const Expr& symbol) { not_negative_.insert(polynomial(symbol).begin()->first[0].first); }

bool Algebra::neverNegative(const Polynomial& p) const {
    const std::set<int> all = conditions(p);
    if (!all.empty()) {   // p = condition * a + b, with a condition like q < 0
        const Polynomial& q = atom(*all.begin()).args[0];
        Polynomial a, b;
        split(p, *all.begin(), a, b);
        a = add(a, b);
        double factor;
        return (neverNegative(a) || (proportional(a, q, factor) && factor < 0)) &&
               (neverNegative(b) || (proportional(b, q, factor) && factor > 0));
    }
    const auto factorIsFine = [this](const std::pair<int, int>& f) {
        const Atom& a = atom(f.first);
        if (f.second % 2 == 0) return true;
        switch (a.kind) {
            case Atom::Exp: case Atom::Sqrt: return true;
            case Atom::Inverse: return neverNegative(a.args[0]);
            default: return not_negative_.count(f.first) > 0;
        }
    };
    return std::all_of(p.begin(), p.end(), [&](const auto& t) {
        return t.second.value > 0 && std::all_of(t.first.begin(), t.first.end(), factorIsFine);
    });
}

bool Algebra::positive(const Polynomial& p) const {
    if (!conditions(p).empty() || !neverNegative(p)) return false;
    return std::any_of(p.begin(), p.end(), [this](const auto& t) {   // one term is enough, such as a constant
        return std::all_of(t.first.begin(), t.first.end(), [this](const auto& f) {
            const Atom& a = atom(f.first);
            return f.second < 0 || a.kind == Atom::Exp || (a.kind == Atom::Sqrt && positive(a.args[0]));
        });
    });
}

// ---- atoms ---------------------------------------------------------------------

/// The number of an atom, which is an old one if the same function of the same arguments
/// is known.
int Algebra::intern(Atom a) {
    // A number for the atoms in the arguments. Many atoms share a long argument and differ in a short one, and it would take minutes to
    // compare all of them term by term.
    a.shape = 0;
    const auto mix = [&](std::size_t k) { a.shape = (a.shape ^ k) * 1099511628211u; };
    for (const Polynomial& p : a.args) {
        mix(p.size());
        for (const auto& t : p)
            for (const auto& f : t.first) mix(std::size_t(f.first)), mix(std::size_t(f.second));
    }
    for (std::size_t i = 0; i < atoms_.size(); ++i) {
        const Atom& b = atoms_[i];
        if (a.shape != b.shape || a.kind != b.kind || a.index != b.index || a.field != b.field || a.args.size() != b.args.size()) continue;
        if (a.kind == Atom::Rate && a.parent != b.parent) continue;
        if (a.kind == Atom::Symbol && a.formula.node()->op != b.formula.node()->op) continue;
        if (std::equal(a.args.begin(), a.args.end(), b.args.begin(), same)) return int(i);
    }
    if (a.kind == Atom::Symbol) a.dependence = a.formula.node()->dependence;
    a.dependence.fields = a.field != nullptr;
    for (const Polynomial& p : a.args) a.dependence.add(dependence(p));
    atoms_.push_back(std::move(a));
    return int(atoms_.size()) - 1;
}

Polynomial Algebra::variable(int atom, int exponent) {
    return term({{atom, exponent}}, {1, 1});
}

/// sin or cos, expanded into sines and cosines of the terms of the angle. The atom of
/// c * m is the sine of m if c is a small integer, and of |c| * m otherwise.
Polynomial Algebra::sine(const Polynomial& angle, bool cosine) {
    Polynomial s, c = constant(1);   // of the terms so far
    const auto turn = [&](const Polynomial& s1, const Polynomial& c1) {
        const Polynomial sum = add(multiply(s, c1), multiply(c, s1));
        c = add(multiply(c, c1), multiply(s, s1), -1.0);
        s = sum;
    };
    const auto add_angle = [&](const Polynomial& unit, int times) {
        const double sign = times < 0 ? -1.0 : 1.0;
        const Monomial& m = unit.begin()->first;
        if (unit.size() == 1 && m.size() == 1 && m[0].second == 1 && leading(unit) == 1 &&
            atom(m[0].first).kind == Atom::Atan2) {
            // The direction of (x, y): its sine and cosine are y / r and x / r.
            const std::vector<Expr> direction = atom(m[0].first).formula.node()->args;
            const Polynomial inverse = reciprocal(polynomial(hypot(direction[1], direction[0])));
            const Polynomial s1 = scaled(multiply(polynomial(direction[0]), inverse), sign);
            const Polynomial c1 = multiply(polynomial(direction[1]), inverse);
            for (int k = 0; k < std::abs(times); ++k) turn(s1, c1);
            return;
        }
        Atom sin_atom, cos_atom;
        sin_atom.kind = Atom::Sin;
        cos_atom.kind = Atom::Cos;
        sin_atom.args = cos_atom.args = {unit};
        const Expr formula_of_unit = formula(unit);
        sin_atom.formula = sin(formula_of_unit);
        cos_atom.formula = cos(formula_of_unit);
        const int i = intern(std::move(sin_atom)), j = intern(std::move(cos_atom));
        atoms_[std::size_t(i)].parent = j;
        atoms_[std::size_t(j)].parent = i;
        for (int k = 0; k < std::abs(times); ++k) turn(scaled(variable(i), sign), variable(j));
    };
    const std::set<int> all = conditions(angle);
    if (!all.empty() && all.size() <= kMaxAngleConditions) {   // the sine of either branch
        Polynomial a, b;
        split(angle, *all.begin(), a, b);
        const Polynomial otherwise = sine(b, cosine);
        return add(otherwise, multiply(variable(*all.begin()), add(sine(add(a, b), cosine), otherwise, -1.0)));
    }
    Polynomial rest = angle;
    const auto offset = rest.find({});
    if (offset != rest.end()) {
        const double value = offset->second.value, scale = 1 + std::fabs(value);
        Polynomial s1, c1;
        accumulate(s1, {}, {std::sin(value), scale});
        accumulate(c1, {}, {std::cos(value), scale});
        turn(s1, c1);
        rest.erase(offset);
    }
    if (rest.size() > kMaxAngles || !all.empty()) {
        const int sign = leading(rest) < 0 ? -1 : 1;
        add_angle(scaled(rest, sign), sign);
        return cosine ? c : s;
    }
    for (const auto& t : rest) {
        const double value = t.second.value;
        const bool multiple = isSmallInteger(t.second);
        add_angle({{t.first, {multiple ? 1.0 : std::fabs(value), multiple ? 1.0 : t.second.scale}}},
                  multiple ? int(std::round(value)) : value < 0 ? -1 : 1);
    }
    return cosine ? c : s;
}

std::set<int> Algebra::conditions(const Polynomial& p) const {
    std::set<int> out;
    for (const auto& t : p)
        for (const auto& f : t.first)
            if (atoms_[std::size_t(f.first)].kind == Atom::Negative) out.insert(f.first);
    return out;
}

/// p = condition * a + b
void Algebra::split(const Polynomial& p, int condition, Polynomial& a, Polynomial& b) {
    for (const auto& t : p) {
        Monomial m = t.first;
        const auto f = std::find(m.begin(), m.end(), std::make_pair(condition, 1));
        if (f != m.end()) m.erase(f);
        (m.size() < t.first.size() ? a : b).emplace(std::move(m), t.second);
    }
}

/// 1 where p < 0 (or <= 0 if not strict), 0 elsewhere, for p = less - more. The formula compares
/// the two as they were written: at a grid point on a limit, round-off in p would decide.
Polynomial Algebra::negative(const Polynomial& p, bool strict, const Expr& less, const Expr& more) {
    double value;
    if (isConstant(p, value)) return constant(strict ? value < 0 : value <= 0);
    if (strict && neverNegative(p)) return {};
    const double c = leading(p);
    if (c < 0) return add(constant(1), negative(scaled(p, -1.0), !strict, more, less), -1.0);
    Dependence written = less.node()->dependence;
    written.add(more.node()->dependence);
    const bool cancels = written.count() > dependence(p).count();
    Atom a;
    a.kind = Atom::Negative;
    a.index = strict;
    a.args = {scaled(p, 1 / c)};
    a.formula = make(Op::Select, {cancels ? simplify(less - more) : less, cancels ? 0.0 : more, 1.0, 0.0}, strict);
    return variable(intern(std::move(a)));
}

/// min(p, 0) for p = less - more. The value at p = 0 does not matter, so abs, min and max always
/// use the same condition.
Polynomial Algebra::negativePart(const Polynomial& p, const Expr& less, const Expr& more) {
    if (p.empty()) return p;
    if (leading(p) > 0) return multiply(negative(p, true, less, more), p);
    return add(p, multiply(negative(scaled(p, -1.0), true, more, less), p), -1.0);
}

/// exp(p), written as the product of the exponentials of its terms: that of c m is exp(m)^c if c is a
/// small integer and exp(|c| m) or 1 / exp(|c| m) otherwise, and that of n log(q) is q^n.
Polynomial Algebra::exponential(const Polynomial& p) {
    Polynomial product = constant(1);
    const auto times = [&](const Polynomial& exponent, int n) {
        Atom a;
        a.kind = Atom::Exp;
        a.args = {exponent};
        a.formula = exp(formula(exponent));
        product = multiply(product, variable(intern(std::move(a)), n));
    };
    const auto offset = p.find({});
    if (offset != p.end() && std::fabs(offset->second.value) > kMaxExponent) {
        const int sign = leading(p) < 0 ? -1 : 1;
        times(scaled(p, sign), sign);
        return product;
    }
    for (const auto& t : p) {
        const Monomial& m = t.first;
        const double c = t.second.value;
        const bool multiple = isSmallInteger(t.second);
        if (m.empty())
            product = multiply(product, term({}, {std::exp(c), std::exp(c) * (1 + t.second.scale)}));
        else if (multiple && m.size() == 1 && m[0].second == 1 && atom(m[0].first).kind == Atom::Log)
            product = multiply(product, power(Polynomial(atom(m[0].first).args[0]), int(std::round(c))));
        else
            times({{m, multiple ? Coefficient{1.0, 1.0} : Coefficient{std::fabs(c), t.second.scale}}},
                  multiple ? int(std::round(c)) : c < 0 ? -1 : 1);
    }
    return product;
}

/// log(p), where log(c exp(q)^n) is log(c) + n q, also for several exponentials.
Polynomial Algebra::logarithm(const Polynomial& p) {
    const auto is_exponential = [this](const auto& f) { return atom(f.first).kind == Atom::Exp; };
    if (p.size() == 1 && leading(p) > 0 && std::all_of(p.begin()->first.begin(), p.begin()->first.end(), is_exponential)) {
        Polynomial sum = constant(std::log(leading(p)));
        for (const auto& f : p.begin()->first) sum = add(sum, atom(f.first).args[0], f.second);
        return sum;
    }
    Atom a;
    a.kind = Atom::Log;
    a.args = {p};
    a.formula = log(formula(p));
    return variable(intern(std::move(a)));
}

Polynomial Algebra::polynomial(const Expr& e) {
    const auto it = known_.find(e.node().get());
    if (it != known_.end()) return it->second;
    Polynomial p = convert(e);
    alive_.push_back(e);
    known_.emplace(e.node().get(), p);
    return p;
}

/// min or max, also nested, of all the formulas in it.
Polynomial Algebra::extremum(const Expr& e) {
    const Op op = e.node()->op;
    std::vector<Expr> parts;
    std::set<const Node*> seen;
    const std::function<void(const Expr&)> collect = [&](const Expr& x) {
        if (!seen.insert(x.node().get()).second) return;
        if (x.node()->op != op) return parts.push_back(x);
        for (const Expr& y : x.node()->args) collect(y);
    };
    collect(e);
    std::vector<Polynomial> a;
    std::size_t count = parts.size() - 1;
    for (const Expr& x : parts) {
        a.push_back(polynomial(x));
        count += conditions(a.back()).size();
    }
    if (count > kMaxConditions) {
        Atom choice;
        choice.kind = Atom::Choice;
        choice.index = 2 * int(op);
        choice.formula = simplify(parts[0]);
        for (std::size_t i = 1; i < a.size(); ++i) choice.formula = make(op, {choice.formula, simplify(parts[i])});
        choice.args = std::move(a);
        return variable(intern(std::move(choice)));
    }
    Polynomial p = a[0];
    Expr so_far = parts[0];
    for (std::size_t i = 1; i < a.size(); ++i) {
        const Polynomial below = negativePart(add(p, a[i], -1.0), so_far, parts[i]);
        p = op == Op::Min ? add(a[i], below) : add(p, below, -1.0);
        so_far = make(op, {so_far, parts[i]});
    }
    return p;
}

Polynomial Algebra::convert(const Expr& e) {
    const Node& n = *e.node();
    if (n.op == Op::Constant) return constant(n.constant);
    if (n.op == Op::Min || n.op == Op::Max) return extremum(e);
    std::vector<Polynomial> a;
    for (const Expr& x : n.args) a.push_back(polynomial(x));

    // `args` are those of n, times factor.
    const auto atom = [&](Atom::Kind kind, std::vector<Polynomial> args, double factor = 1.0) {
        Atom f;
        f.kind = kind;
        f.args = std::move(args);
        f.field = n.field;
        if (kind == Atom::Symbol) {
            f.index = n.index;
            f.formula = e;
        } else {
            if (kind == Atom::Choice) f.index = 2 * int(n.op) + n.index;
            std::vector<Expr> formulas;
            for (const Expr& x : n.args) formulas.push_back(factor * simplify(x));
            f.formula = make(n.op, std::move(formulas), n.index, n.field);
            if (f.formula.isConstant()) return constant(f.formula.constant());
        }
        return variable(intern(std::move(f)));
    };
    if (n.op == Op::Abs || n.op == Op::Select) {
        std::size_t count = 0;
        for (const Polynomial& p : a) count += conditions(p).size();
        if (count >= kMaxConditions) return atom(Atom::Choice, a);
    }
    switch (n.op) {
        case Op::State: case Op::Input: case Op::Parameter: case Op::Time: return atom(Atom::Symbol, {});
        case Op::Negate: return scaled(a[0], -1.0);
        case Op::Add: return add(a[0], a[1]);
        case Op::Subtract: return add(a[0], a[1], -1.0);
        case Op::Multiply: return multiply(a[0], a[1]);
        case Op::Divide: {
            double factor;
            return proportional(a[0], a[1], factor) ? constant(factor) : multiply(a[0], reciprocal(a[1]));
        }
        case Op::Power: return power(a[0], n.index);
        case Op::Sin: return sine(a[0], false);
        case Op::Cos: return sine(a[0], true);
        case Op::Tan: return multiply(sine(a[0], false), reciprocal(sine(a[0], true)));
        case Op::Sqrt: {
            if (a[0].empty()) return {};
            const double c = std::fabs(leading(a[0]));
            const Monomial& m = a[0].begin()->first;
            if (a[0].size() == 1 && leading(a[0]) > 0 && std::all_of(m.begin(), m.end(), [](const auto& f) { return f.second % 2 == 0; })) {
                Monomial half = m;   // the root of a square is an absolute value
                for (auto& f : half) f.second /= 2;
                const Polynomial inside = term(half, {1, 1});
                return scaled(add(inside, negativePart(inside, formula(inside), 0.0), -2.0), std::sqrt(c));
            }
            return scaled(atom(Atom::Sqrt, {scaled(a[0], 1 / c)}, 1 / c), std::sqrt(c));
        }
        case Op::Abs: return add(a[0], negativePart(a[0], n.args[0], 0.0), -2.0);
        case Op::Select:
            return add(a[3], multiply(negative(add(a[0], a[1], -1.0), n.index != 0, n.args[0], n.args[1]),
                                      add(a[2], a[3], -1.0)));
        case Op::Exp: return exponential(a[0]);
        case Op::Log: return logarithm(a[0]);
        case Op::Atan2: return atom(Atom::Atan2, a);
        case Op::Lookup: return atom(Atom::Lookup, a);
        case Op::Slope: {
            Atom table;
            table.kind = Atom::Lookup;
            table.args = a;
            table.field = n.field;
            table.formula = make(Op::Lookup, n.args, 0, n.field);
            Atom slope = table;
            slope.kind = Atom::Rate;
            slope.parent = intern(std::move(table));
            slope.index = n.index;
            slope.formula = e;
            return variable(intern(std::move(slope)));
        }
        default: throw std::logic_error("formula without an algebraic form");
    }
}

Dependence Algebra::dependence(const Polynomial& p) const {
    Dependence d;
    for (const auto& t : p)
        for (const auto& f : t.first) d.add(atoms_[std::size_t(f.first)].dependence);
    return d;
}

// ---- derivatives ---------------------------------------------------------------

Polynomial Algebra::derivative(const Polynomial& p, const Expr& symbol) {
    const Polynomial s = polynomial(symbol);
    if (s.size() != 1 || symbol.node()->op == Op::Constant || !symbol.node()->args.empty())
        throw std::logic_error("derivative by something that is not a symbol");
    const int number = s.begin()->first[0].first;
    Polynomial out;
    for (const auto& t : p)
        for (std::size_t i = 0; i < t.first.size(); ++i) {
            const int n = t.first[i].second;
            if (atom(t.first[i].first).kind == Atom::Negative) continue;
            const Polynomial d = atomDerivative(t.first[i].first, number);
            if (d.empty()) continue;
            Monomial rest = t.first;
            if (n == 1) rest.erase(rest.begin() + std::ptrdiff_t(i));
            else rest[i].second = n - 1;
            out = add(std::move(out), multiply(term(rest, {n * t.second.value, std::abs(n) * t.second.scale}), d));
            // x / sqrt(x^2) has the derivative 0, but jumps where the root is 0.
            if (n < 0 && atom(t.first[i].first).kind == Atom::Sqrt) {
                const Polynomial inside = derivative(atom(t.first[i].first).args[0], symbol);
                out = add(std::move(out), multiply(unknownRate(t.first[i].first, 0), inside));
            }
        }
    // Where a condition switches, p = condition * a + b jumps by a. There, the condition's
    // argument is 0, so a multiple of it does not jump: abs, min and max only have kinks.
    for (const int c : conditions(p)) {
        const Polynomial d = atomDerivative(c, number);
        if (d.empty()) continue;
        Polynomial a, b;
        split(p, c, a, b);
        double factor;
        if (!proportional(a, atom(c).args[0], factor)) out = add(std::move(out), multiply(a, d));
    }
    return out;
}

Polynomial Algebra::unknownRate(int number, int argument) {
    const Atom& a = atoms_[std::size_t(number)];
    Atom rate;
    rate.kind = Atom::Rate;
    rate.args = a.args;
    rate.index = argument;
    rate.parent = number;
    rate.has_formula = a.kind == Atom::Lookup;
    if (rate.has_formula) rate.formula = make(Op::Slope, a.formula.node()->args, argument, a.field);
    if (rate.has_formula) rate.field = a.field;
    return variable(intern(std::move(rate)));
}

Polynomial Algebra::atomDerivative(int number, int symbol) {
    if (number == symbol) return constant(1);
    const Atom a = atoms_[std::size_t(number)];
    const auto key = std::make_pair(number, symbol);
    const auto it = derivatives_.find(key);
    if (it != derivatives_.end()) return it->second;

    const Expr by = atoms_[std::size_t(symbol)].formula;
    std::vector<Polynomial> d;
    bool changes = false;
    for (const Polynomial& p : a.args) {
        d.push_back(derivative(p, by));
        changes = changes || !d.back().empty();
    }
    Polynomial out;
    if (changes) {
        switch (a.kind) {
            case Atom::Sin: out = multiply(variable(a.parent), d[0]); break;
            case Atom::Cos: out = scaled(multiply(variable(a.parent), d[0]), -1.0); break;
            case Atom::Inverse: out = d[0]; break;
            case Atom::Sqrt: out = scaled(multiply(variable(number, -1), d[0]), 0.5); break;
            case Atom::Exp: out = multiply(variable(number), d[0]); break;
            case Atom::Log: out = multiply(reciprocal(a.args[0]), d[0]); break;
            case Atom::Product: out = add(multiply(d[0], a.args[1]), multiply(a.args[0], d[1])); break;
            default:   // tables, choices, unknown rates, and what jumps: conditions and atan2
                for (std::size_t i = 0; i < d.size(); ++i)
                    if (!d[i].empty()) out = add(std::move(out), multiply(unknownRate(number, int(i)), d[i]));
        }
    }
    derivatives_.emplace(key, out);
    return out;
}

// ---- back to formulas ----------------------------------------------------------

Expr Algebra::formula(const Polynomial& p) {
    // Conditions become select() again, so that a branch is only evaluated where it is
    // meant to be: p = condition * a + b, which is a + b where it holds and b elsewhere.
    const std::set<int> all = conditions(p);
    if (!all.empty()) {
        const int condition = *all.rbegin();
        Polynomial a, b;
        split(p, condition, a, b);
        const Node& s = *atoms_[std::size_t(condition)].formula.node();
        if (all.size() <= kMaxConditions)
            return make(Op::Select, {s.args[0], s.args[1], formula(add(a, b)), formula(b)}, s.index);
        // With many of them that would take too long.
        return formula(b) + make(Op::Select, {s.args[0], s.args[1], formula(a), 0.0}, s.index);
    }

    spend(p.size());
    Expr sum;
    const auto addTerm = [&](const Monomial& m, double c) {
        Expr above = std::fabs(c), below = 1.0;
        for (const auto& f : m) {
            Atom& a = atoms_[std::size_t(f.first)];
            if (!a.has_formula) throw std::logic_error("the derivative of a jump has no formula");
            if (a.kind == Atom::Product && a.formula.isConstant()) a.formula = formula(a.args[0]) * formula(a.args[1]);
            const bool exponential = a.kind == Atom::Exp && f.second < 0;   // 1 / exp(x) would overflow first
            Expr& side = f.second > 0 || exponential ? above : below;
            side *= make(Op::Power, {exponential ? exp(-a.formula.node()->args[0]) : a.formula}, std::abs(f.second));
        }
        const Expr term = above / below;
        if (c < 0) sum -= term;
        else sum += term;
    };
    for (const auto& t : p)
        if (!t.first.empty()) addTerm(t.first, t.second.value);
    // The constant comes last, as people write it.
    if (!p.empty() && p.begin()->first.empty()) addTerm({}, p.begin()->second.value);
    return sum;
}

namespace {

/// The parts of a sum with their constant factors, or nothing for another formula.
std::vector<std::pair<Expr, double>> parts(const Expr& e) {
    const std::vector<Expr>& a = e.node()->args;
    switch (e.node()->op) {
        case Op::Add: return {{a[0], 1.0}, {a[1], 1.0}};
        case Op::Subtract: return {{a[0], 1.0}, {a[1], -1.0}};
        case Op::Negate: return {{a[0], -1.0}};
        case Op::Multiply:
            if (a[0].isConstant()) return {{a[1], a[0].constant()}};
            return {};
        default: return {};
    }
}

} // namespace

/// A sum with its equal terms put together, if it then depends on less or is shorter. The terms are
/// simplified, and otherwise stay as they were written.
Expr Algebra::collectTerms(const Expr& e) {
    // Sums can share their parts, so each is visited once, after everything that contains it.
    std::vector<Expr> order;
    std::unordered_set<const Node*> seen;
    const std::function<void(const Expr&)> visit = [&](const Expr& x) {
        if (!seen.insert(x.node().get()).second) return;
        const auto p = parts(x);
        for (auto part = p.rbegin(); part != p.rend(); ++part) visit(part->first);
        order.push_back(x);
    };
    visit(e);
    std::reverse(order.begin(), order.end());

    struct Term { Expr formula; Coefficient factor; Polynomial value; };
    std::vector<Term> terms;
    std::unordered_map<const Node*, Coefficient> factors = {{e.node().get(), {1.0, 1.0}}};
    std::map<const Node*, Expr> simpler;
    for (const Expr& x : order) {
        const Coefficient f = factors[x.node().get()];
        const auto p = parts(x);
        for (const auto& part : p) {
            Coefficient& sum = factors[part.first.node().get()];
            sum.value += part.second * f.value;
            sum.scale += std::fabs(part.second) * f.scale;
        }
        if (!p.empty()) continue;
        const Expr s = simpler[x.node().get()] = simplify(x);
        const Polynomial value = polynomial(s);
        double ratio = 1.0;
        const auto equal = std::find_if(terms.begin(), terms.end(),
                                        [&](const Term& t) { return proportional(value, t.value, ratio); });
        if (equal != terms.end()) {
            equal->factor.value += ratio * f.value;
            equal->factor.scale += std::fabs(ratio) * f.scale;
        } else {
            terms.push_back({s, f, value});
        }
    }
    Expr sum;
    for (const Term& t : terms)
        if (!isZero(t.factor)) sum += t.factor.value * t.formula;
    const Expr written = substitute(e, simpler);
    const auto rank = [](const Expr& x) { return std::make_pair(x.node()->dependence.count(), Tape({x}).cost()); };
    return rank(sum) < rank(written) ? sum : written;
}

/// True if q is 0 or undefined wherever p = 0, for products p and q.
bool Algebra::dividesProduct(const Polynomial& p, const Polynomial& q) {
    if (p.size() != 1 || q.size() != 1) return false;
    const Monomial &factors = p.begin()->first, &all = q.begin()->first;
    return std::all_of(factors.begin(), factors.end(), [&](const auto& f) {
        return std::any_of(all.begin(), all.end(), [&](const auto& g) { return g.first == f.first; });
    });
}

/// True if e is finite wherever `original` is, because it has no other divisors, roots and so on.
bool Algebra::isDefinedLike(const Expr& e, const Expr& original) {
    if (e.node()->total) return true;
    std::vector<std::pair<Op, Polynomial>> allowed;
    const auto risk = [this](const Node& n) {
        return std::make_pair(n.op == Op::Power ? Op::Divide : n.op, polynomial(n.args[n.op == Op::Divide ? 1 : 0]));
    };
    forEachNode(original, [&](const Node& n) { if (isPartial(n)) allowed.push_back(risk(n)); });
    bool fine = true;
    forEachNode(e, [&](const Node& n) {
        if (!fine || !isPartial(n)) return;
        const auto r = risk(n);
        fine = std::any_of(allowed.begin(), allowed.end(), [&](const auto& a) {
            return a.first == r.first && (same(a.second, r.second) || (r.first == Op::Divide && dividesProduct(r.second, a.second)));
        });
    });
    return fine;
}

/// The same as e without the symbols and tables that are not in its polynomial p, if there is a way
/// to write it. Any values will do for them, except where a direction atan2(y, x) jumps. Writing
/// down p instead would lose digits.
Expr Algebra::withoutUnused(const Expr& e, const Polynomial& p) {
    const Dependence needed = dependence(p);
    std::vector<const Node*> unused;
    forEachNode(e, [&](const Node& n) {
        Dependence both = needed;
        both.add(n.dependence);
        if ((n.args.empty() || n.field) && both.count() > needed.count()) unused.push_back(&n);
    });
    for (const double value : {0.0, 1.0}) {
        std::map<const Node*, Expr> values;
        for (const Node* n : unused) values.emplace(n, value);
        try {
            const Expr x = substitute(e, values);
            if (same(polynomial(x), p) && isDefinedLike(x, e)) return simplify(x);
        } catch (const std::invalid_argument&) {}   // it divides by one of them
    }
    return e;
}

/// True for a product of atoms whose formulas are as they were written. Multiplying it out loses no
/// digits.
bool Algebra::isProduct(const Polynomial& p) const {
    return p.size() == 1 && std::all_of(p.begin()->first.begin(), p.begin()->first.end(), [this](const auto& f) {
        const Atom::Kind kind = atom(f.first).kind;
        return kind == Atom::Symbol || kind == Atom::Sin || kind == Atom::Cos || kind == Atom::Sqrt || kind == Atom::Lookup;
    });
}

Expr Algebra::simplify(const Expr& e) {
    const Node& n = *e.node();
    if (n.args.empty()) return e;
    const auto it = simplified_.find(&n);
    if (it != simplified_.end()) return it->second;
    const Polynomial p = polynomial(e);
    Expr best;
    double value;
    if (isConstant(p, value)) {
        best = value;
    } else if (!parts(e).empty()) {
        best = collectTerms(e);
    } else {
        std::vector<Expr> args = n.args;
        bool changed = false;
        for (std::size_t i = n.op == Op::Select ? 2 : 0; i < args.size(); ++i) {   // conditions stay, see negative()
            const Expr s = simplify(args[i]);
            changed = changed || s.node() != args[i].node();
            args[i] = s;
        }
        best = changed ? make(n.op, std::move(args), n.index, n.field) : e;
    }
    if (best.node()->dependence.count() > dependence(p).count()) best = withoutUnused(best, p);
    if (isProduct(p)) {   // a / 2 * b * 2
        const Expr product = formula(p);
        if (Tape({product}).cost() < Tape({best}).cost() && isDefinedLike(product, e)) best = product;
    }
    simplified_.emplace(&n, best);
    return best;
}

} // namespace detail
} // namespace hjb
