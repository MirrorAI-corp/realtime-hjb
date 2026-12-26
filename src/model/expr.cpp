// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Mirror AI, Corp.

#include "hjb/expr.hpp"
#include "detail/formula.hpp"

#include <algorithm>
#include <bitset>
#include <cmath>
#include <limits>
#include <locale>
#include <sstream>
#include <stdexcept>
#include <unordered_set>

namespace hjb {
namespace detail {

namespace {

/// Everything that walks over formulas is recursive, and the stack of a thread is 8 MB on
/// Linux.
constexpr int kMaxDepth = 5 * kMaxWrittenDepth;
constexpr std::size_t kMaxText = 4000;

bool isOp(const Expr& e, Op op) { return e.node()->op == op; }
bool isConstant(const Expr& e, double c) { return isOp(e, Op::Constant) && e.node()->constant == c; }
const Expr& argument(const Expr& e) { return e.node()->args[0]; }

// ---- text ----------------------------------------------------------------------

/// How tightly an operation binds, to leave out parentheses.
int precedence(const Node& n) {
    switch (n.op) {
        case Op::Add: case Op::Subtract: return 1;
        case Op::Negate: case Op::Multiply: case Op::Divide: return 2;
        case Op::Constant: return n.constant < 0 ? 2 : 5;
        case Op::Power: return 4;
        default: return 5;
    }
}

/// `needed`: the least precedence that needs no parentheses. -1 for one of the arguments of a function.
void print(const Expr& e, int needed, std::string& out) {
    if (out.size() > kMaxText) return;   // shared parts can make the text exponentially long
    const Node& n = *e.node();
    const auto list = [&](const std::string& function) {
        out += function + "(";
        for (std::size_t i = 0; i < n.args.size(); ++i) {
            if (i) out += ", ";
            print(n.args[i], -1, out);
        }
        out += ")";
    };
    const bool parentheses = precedence(n) < needed;
    if (parentheses) out += "(";
    switch (n.op) {
        case Op::Constant: out += number(n.constant); break;
        case Op::State: case Op::Input: case Op::Parameter: case Op::Time:   // reduce() has names like (x1 - x2)
            out += needed < 0 && n.name.size() > 2 && n.name.front() == '(' && n.name.back() == ')' ? n.name.substr(1, n.name.size() - 2) : n.name;
            break;
        case Op::Negate: out += "-"; print(n.args[0], 2, out); break;
        case Op::Add: case Op::Subtract: {
            print(n.args[0], 1, out);
            const bool plus = n.op == Op::Add;
            out += plus ? " + " : " - ";
            const std::size_t begin = out.size();
            print(n.args[1], plus ? 1 : 2, out);
            if (begin >= out.size() || out[begin] != '-') break;
            if (plus) out.replace(begin - 3, 4, " - ");   // a + -b
            else out = out.substr(0, begin) + "(" + out.substr(begin) + ")";
            break;
        }
        case Op::Multiply:
            print(n.args[0], 2, out);
            out += " * ";
            print(n.args[1], isOp(n.args[1], Op::Multiply) ? 2 : 3, out);
            break;
        case Op::Divide: print(n.args[0], 2, out); out += " / "; print(n.args[1], 3, out); break;
        case Op::Power: print(n.args[0], 5, out); out += "^" + std::to_string(n.index); break;
        case Op::Sin: list("sin"); break;
        case Op::Cos: list("cos"); break;
        case Op::Tan: list("tan"); break;
        case Op::Atan2: list("atan2"); break;
        case Op::Exp: list("exp"); break;
        case Op::Log: list("log"); break;
        case Op::Sqrt: list("sqrt"); break;
        case Op::Abs: list("abs"); break;
        case Op::Min: list("min"); break;
        case Op::Max: list("max"); break;
        case Op::Select:
            out += "select(";
            print(n.args[0], 0, out);
            out += n.index ? " < " : " <= ";
            print(n.args[1], 0, out);
            out += ", ";
            print(n.args[2], 0, out);
            out += ", ";
            print(n.args[3], 0, out);
            out += ")";
            break;
        case Op::Lookup: list(n.field->name); break;
        case Op::Slope: list(n.field->name + ".slope" + std::to_string(n.index)); break;
    }
    if (parentheses) out += ")";
}

/// The operation as it was asked for, for a message.
std::string describe(Op op, const std::vector<Expr>& args, int index) {
    Node n;
    n.op = op;
    n.index = index;
    n.args = args;
    std::string out;
    print(Expr(std::make_shared<const Node>(std::move(n))), 0, out);
    return out;
}

} // namespace

std::string number(double value, int digits) {
    std::ostringstream s;
    s.imbue(std::locale::classic());
    s.precision(digits);
    s << value;
    return s.str();
}

bool isPartial(const Node& n) {
    switch (n.op) {
        case Op::Tan: case Op::Exp: case Op::Log: case Op::Sqrt: return true;
        case Op::Power: return n.index < 0;
        case Op::Divide: return !n.args[1].isConstant();
        default: return false;
    }
}

void Dependence::add(const Dependence& d) {
    states |= d.states;
    inputs |= d.inputs;
    parameters |= d.parameters;
    time |= d.time;
    fields |= d.fields;
}

int Dependence::count() const {
    const auto bits = [](std::uint64_t m) { return int(std::bitset<64>(m).count()); };
    return bits(states) + bits(inputs) + bits(parameters) + time + fields;
}

// ---- construction --------------------------------------------------------------

Expr symbol(Op op, int index, const std::string& name, double value) {
    Node n;
    n.op = op;
    n.index = index;
    n.name = name;
    n.constant = value;
    const std::uint64_t bit = std::uint64_t(1) << index;
    if (op == Op::State) n.dependence.states = bit;
    if (op == Op::Input) n.dependence.inputs = bit;
    if (op == Op::Parameter) n.dependence.parameters = bit;
    n.dependence.time = op == Op::Time;
    return Expr(std::make_shared<const Node>(std::move(n)));
}

void checkDepth(int depth, int limit) {
    if (depth > limit)
        throw std::invalid_argument("a formula is nested more than " + std::to_string(limit) +
                                    " operations deep; combine its parts in pairs, or put the data into a Field");
}

Expr make(Op op, std::vector<Expr> args, int index, std::shared_ptr<const Field::Data> field) {
    const std::vector<Expr>& a = args;
    const auto total = [&](int i) { return a[std::size_t(i)].node()->total; };
    switch (op) {
        case Op::Negate:
            if (isOp(a[0], Op::Negate)) return argument(a[0]);
            break;
        case Op::Add:
            if (isConstant(a[0], 0)) return a[1];
            if (isConstant(a[1], 0)) return a[0];
            if (isOp(a[1], Op::Negate)) return make(Op::Subtract, {a[0], argument(a[1])});
            if (isOp(a[0], Op::Negate)) return make(Op::Subtract, {a[1], argument(a[0])});
            break;
        case Op::Subtract:
            if (isConstant(a[1], 0)) return a[0];
            if (isConstant(a[0], 0)) return make(Op::Negate, {a[1]});
            if (isOp(a[1], Op::Negate)) return make(Op::Add, {a[0], argument(a[1])});
            if (a[0].node() == a[1].node() && total(0)) return 0.0;
            break;
        case Op::Multiply:
            if (a[1].isConstant() && !a[0].isConstant()) return make(op, {a[1], a[0]});
            for (int i = 0; i < 2; ++i) {
                const Expr &one = a[std::size_t(i)], &other = a[std::size_t(1 - i)];
                if (isConstant(one, 0) && total(1 - i)) return 0.0;
                if (isConstant(one, 1)) return other;
                if (isConstant(one, -1)) return make(Op::Negate, {other});
                if (isOp(one, Op::Negate)) return make(Op::Negate, {make(Op::Multiply, {argument(one), other})});
            }
            if (a[0].node() == a[1].node()) return make(Op::Power, {a[0]}, 2);
            break;
        case Op::Divide:
            if (isConstant(a[1], 1)) return a[0];
            if (isConstant(a[1], 0))
                throw std::invalid_argument("'" + describe(op, a, index) + "' divides by zero");
            break;
        case Op::Power:
            if (index == 1) return a[0];
            if (index == 0) return make(Op::Add, {1.0, make(Op::Multiply, {0.0, a[0]})});
            break;
        case Op::Sqrt:   // of a square: also right where the square would overflow
            if (isOp(a[0], Op::Power) && a[0].node()->index == 2) return make(Op::Abs, {argument(a[0])});
            break;
        case Op::Abs:
            if (isOp(a[0], Op::Abs)) return a[0];
            if (isOp(a[0], Op::Negate)) return make(Op::Abs, {argument(a[0])});
            break;
        case Op::Min: case Op::Max:
            if (a[0].node() == a[1].node()) return a[0];
            break;
        case Op::Select:
            if (a[0].isConstant() && a[1].isConstant()) {
                const double x = a[0].constant(), y = a[1].constant();
                return (index ? x < y : x <= y) ? a[2] : a[3];
            }
            if (a[2].node() == a[3].node() && total(0) && total(1)) return a[2];
            break;
        default: break;
    }

    Node n;
    n.op = op;
    n.index = index;
    n.field = std::move(field);
    n.args = std::move(args);
    n.dependence.fields = n.field != nullptr;
    n.total = !isPartial(n);
    bool constant = !n.field;
    for (const Expr& e : n.args) {
        n.dependence.add(e.node()->dependence);
        n.total = n.total && e.node()->total;
        n.depth = std::max(n.depth, e.node()->depth + 1);
        constant = constant && e.isConstant();
    }
    checkDepth(n.depth, kMaxDepth);
    if (constant) {
        double values[4];
        for (std::size_t i = 0; i < n.args.size(); ++i) values[i] = n.args[i].constant();
        const double result = apply(op, index, values);
        if (!std::isfinite(result))
            throw std::invalid_argument("'" + describe(op, n.args, index) + "' is not a finite number");
        return result;
    }
    return Expr(std::make_shared<const Node>(std::move(n)));
}

// ---- calculus ------------------------------------------------------------------

namespace {

struct Differentiator {
    const Node* symbol;
    Derivative result;   // only the flags
    std::unordered_map<const Node*, Expr> known;

    Expr operator()(const Expr& e) {
        const Node& n = *e.node();
        if (&n == symbol) return 1.0;
        if (n.args.empty()) return 0.0;
        const auto it = known.find(&n);
        if (it != known.end()) return it->second;
        const Expr d = rule(e, n);
        known.emplace(&n, d);
        return d;
    }

    Expr rule(const Expr& e, const Node& n) {
        const std::vector<Expr>& a = n.args;
        std::vector<Expr> d;
        for (const Expr& x : a) d.push_back((*this)(x));
        const auto changes = [&](std::size_t i) { return !isConstant(d[i], 0); };
        const bool any = std::any_of(d.begin(), d.end(), [](const Expr& x) { return !isConstant(x, 0); });
        if (!any) return 0.0;
        switch (n.op) {
            case Op::Negate: return -d[0];
            case Op::Add: return d[0] + d[1];
            case Op::Subtract: return d[0] - d[1];
            case Op::Multiply: return d[0] * a[1] + a[0] * d[1];
            case Op::Divide: return d[0] / a[1] - a[0] * d[1] / pow(a[1], 2);
            case Op::Power: return double(n.index) * pow(a[0], n.index - 1) * d[0];
            case Op::Sin: return cos(a[0]) * d[0];
            case Op::Cos: return -sin(a[0]) * d[0];
            case Op::Tan: return (1 + pow(e, 2)) * d[0];
            case Op::Exp: return e * d[0];
            case Op::Log: return d[0] / a[0];
            case Op::Sqrt: return d[0] / (2 * e);
            case Op::Atan2:
                result.continuous = false;
                return (a[1] * d[0] - a[0] * d[1]) / (pow(a[0], 2) + pow(a[1], 2));
            case Op::Abs: result.smooth = false; return select(a[0] < 0, -d[0], d[0]);
            case Op::Min: result.smooth = false; return select(a[1] < a[0], d[1], d[0]);
            case Op::Max: result.smooth = false; return select(a[0] < a[1], d[1], d[0]);
            case Op::Select:
                if (changes(0) || changes(1)) result.smooth = result.continuous = false;
                return make(Op::Select, {a[0], a[1], d[2], d[3]}, n.index);
            case Op::Lookup: {
                result.smooth = false;
                Expr sum;
                for (std::size_t i = 0; i < a.size(); ++i) sum += make(Op::Slope, a, int(i), n.field) * d[i];
                return sum;
            }
            case Op::Slope:
                throw std::invalid_argument("the table '" + n.field->name + "' has no second derivative");
            default: throw std::logic_error("derivative of a symbol");
        }
    }
};

} // namespace

Derivative derivative(const Expr& e, const Expr& symbol) {
    Differentiator d;
    d.symbol = symbol.node().get();
    d.result.value = d(e);
    return d.result;
}

Expr substitute(const Expr& e, const std::map<const Node*, Expr>& replacements) {
    std::unordered_map<const Node*, Expr> known;
    const std::function<Expr(const Expr&)> visit = [&](const Expr& f) -> Expr {
        const Node& n = *f.node();
        const auto replacement = replacements.find(&n);
        if (replacement != replacements.end()) return replacement->second;
        if (n.args.empty()) return f;
        const auto it = known.find(&n);
        if (it != known.end()) return it->second;
        std::vector<Expr> args;
        bool changed = false;
        for (const Expr& a : n.args) {
            args.push_back(visit(a));
            changed = changed || args.back().node() != a.node();
        }
        const Expr result = changed ? make(n.op, std::move(args), n.index, n.field) : f;
        known.emplace(&n, result);
        return result;
    };
    return visit(e);
}

void forEachNode(const Expr& e, const std::function<void(const Node&)>& visit) {
    std::unordered_set<const Node*> seen;
    const std::function<void(const Node&)> walk = [&](const Node& n) {
        if (!seen.insert(&n).second) return;
        for (const Expr& a : n.args) walk(*a.node());
        visit(n);
    };
    walk(*e.node());
}

} // namespace detail

// ---- Expr ----------------------------------------------------------------------

using detail::make;
using detail::Op;

Expr::Expr(double constant) {
    if (!std::isfinite(constant))
        throw std::invalid_argument(std::string("a formula cannot contain ") + (std::isnan(constant) ? "NaN" : "infinity"));
    detail::Node n;
    n.op = Op::Constant;
    n.constant = constant == 0 ? 0.0 : constant;   // no negative zero
    node_ = std::make_shared<const detail::Node>(std::move(n));
}

Expr::Expr(std::shared_ptr<const detail::Node> node) : node_(std::move(node)) {}

bool Expr::isConstant() const { return node_->op == Op::Constant; }

double Expr::constant() const {
    if (!isConstant()) throw std::logic_error("'" + text() + "' is not a constant");
    return node_->constant;
}

std::string Expr::text() const {
    std::string out;
    detail::print(*this, 0, out);
    if (out.size() > detail::kMaxText) {
        out.resize(detail::kMaxText);
        out += " ...";
    }
    return out;
}

Expr Expr::operator-() const { return make(Op::Negate, {*this}); }
Expr& Expr::operator+=(const Expr& b) { return *this = *this + b; }
Expr& Expr::operator-=(const Expr& b) { return *this = *this - b; }
Expr& Expr::operator*=(const Expr& b) { return *this = *this * b; }
Expr& Expr::operator/=(const Expr& b) { return *this = *this / b; }

Expr operator+(const Expr& a, const Expr& b) { return make(Op::Add, {a, b}); }
Expr operator-(const Expr& a, const Expr& b) { return make(Op::Subtract, {a, b}); }
Expr operator*(const Expr& a, const Expr& b) { return make(Op::Multiply, {a, b}); }
Expr operator/(const Expr& a, const Expr& b) { return make(Op::Divide, {a, b}); }
Condition operator<(const Expr& a, const Expr& b) { return Condition(a, b, true); }
Condition operator<=(const Expr& a, const Expr& b) { return Condition(a, b, false); }
Condition operator>(const Expr& a, const Expr& b) { return Condition(b, a, true); }
Condition operator>=(const Expr& a, const Expr& b) { return Condition(b, a, false); }

Expr select(const Condition& c, const Expr& a, const Expr& b) {
    return make(Op::Select, {c.less(), c.more(), a, b}, c.strict());
}

Expr sin(const Expr& x) { return make(Op::Sin, {x}); }
Expr cos(const Expr& x) { return make(Op::Cos, {x}); }
Expr tan(const Expr& x) { return make(Op::Tan, {x}); }
Expr atan2(const Expr& y, const Expr& x) { return make(Op::Atan2, {y, x}); }
Expr exp(const Expr& x) { return make(Op::Exp, {x}); }
Expr log(const Expr& x) { return make(Op::Log, {x}); }
Expr sqrt(const Expr& x) { return make(Op::Sqrt, {x}); }
Expr abs(const Expr& x) { return make(Op::Abs, {x}); }
Expr fabs(const Expr& x) { return abs(x); }
Expr pow(const Expr& x, int n) {
    if (std::abs(n) > 64)
        throw std::invalid_argument("the power " + std::to_string(n) + " is too large; use exp(n * log(x))");
    return make(Op::Power, {x}, n);
}
Expr min(const Expr& a, const Expr& b) { return make(Op::Min, {a, b}); }
Expr max(const Expr& a, const Expr& b) { return make(Op::Max, {a, b}); }
// As a root of squares, the algebra sees that a distance does not change with a rotation.
Expr hypot(const Expr& a, const Expr& b) { return sqrt(pow(a, 2) + pow(b, 2)); }
Expr hypot(const Expr& a, const Expr& b, const Expr& c) { return sqrt(pow(a, 2) + pow(b, 2) + pow(c, 2)); }

// ---- Field ---------------------------------------------------------------------

Field::Field(std::string name, std::vector<Axis> axes, std::vector<double> values) {
    if (name.empty()) throw std::invalid_argument("Field: the name is empty");
    const auto fail = [&](const std::string& message) { throw std::invalid_argument("Field '" + name + "': " + message); };
    if (axes.empty() || axes.size() > 6) fail("needs one to six axes, got " + std::to_string(axes.size()));
    double expected = 1;
    for (std::size_t i = 0; i < axes.size(); ++i) {
        const Axis& a = axes[i];
        const std::string axis = "axis " + std::to_string(i) + " ";
        if (!std::isfinite(a.min) || !std::isfinite(a.max) || !(a.min < a.max) || !std::isfinite(a.max - a.min))
            fail(axis + "needs finite min < max, got " + detail::number(a.min) + " and " + detail::number(a.max));
        if (a.points < 2) fail(axis + "needs at least two points, got " + std::to_string(a.points));
        expected *= a.points;
    }
    if (double(values.size()) != expected)
        fail("has " + std::to_string(values.size()) + " values, its axes need " + detail::number(expected));
    for (std::size_t i = 0; i < values.size(); ++i)
        if (!std::isfinite(values[i])) fail("values[" + std::to_string(i) + "] is not finite");
    data_ = std::make_shared<const Data>(Data{std::move(name), std::move(axes), std::move(values)});
}

Expr Field::operator()(const std::vector<Expr>& at) const {
    if (at.size() != axes().size())
        throw std::invalid_argument("Field '" + name() + "' has " + std::to_string(axes().size()) +
                                    " axes, got a position with " + std::to_string(at.size()) + " coordinates");
    return make(Op::Lookup, at, 0, data_);
}

const std::string& Field::name() const { return data_->name; }
const std::vector<Field::Axis>& Field::axes() const { return data_->axes; }
const std::vector<double>& Field::values() const { return data_->values; }

} // namespace hjb
