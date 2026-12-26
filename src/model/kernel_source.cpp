// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Mirror AI, Corp.

#include "detail/kernel_source.hpp"
#include "detail/stage.hpp"

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <stdexcept>

namespace hjb {
namespace detail {

namespace {

std::string text(int i) { return std::to_string(i); }

/// The same operations on the same tables.
bool isSame(const Tape& a, const Tape& b) {
    return std::equal(a.entries().begin(), a.entries().end(), b.entries().begin(), b.entries().end(), [](const Tape::Entry& p, const Tape::Entry& q) {
        return p.op == q.op && std::equal(p.args, p.args + 6, q.args) && p.index == q.index && p.field == q.field && p.constant == q.constant;
    });
}

int countBits(std::uint64_t bits) {
    int n = 0;
    for (; bits; bits &= bits - 1) ++n;
    return n;
}

} // namespace

std::vector<double> KernelSource::Numbers::at(const Point& p) const {
    std::vector<double> v(values_.results().size()), out;
    values_.evaluate(p, v.data());
    for (const Number& n : entries_) {
        const double value = n.result < 0 ? n.value : v[std::size_t(n.result)];
        out.push_back(n.inverse ? 1.0 / value : value);
    }
    return out;
}

std::optional<double> KernelSource::Function::misfit(const Range* values) const {
    const auto most = [&](int k) { return std::max(std::fabs(values[k].lo), std::fabs(values[k].hi)); };
    const auto least = [&](int k) { return values[k].lo > 0 ? values[k].lo : values[k].hi < 0 ? -values[k].hi : 0.0; };
    std::vector<char> needed(computed.size());
    for (const int r : results) needed[std::size_t(r)] = 1;
    for (int k = int(computed.size()); k-- > 0;) {
        if (!needed[std::size_t(k)]) continue;
        if (most(k) > FLT_MAX) return most(k);
        if (!computed[std::size_t(k)]) continue;
        const Tape::Entry& e = tape.entries()[std::size_t(k)];
        const int a = e.args[0], b = e.args[1];
        if (e.op == Op::Divide && least(b) < FLT_MIN) return least(b);
        if (e.op == Op::Log && least(a) < FLT_MIN) return least(a);
        if (e.op == Op::Power) {   // a negative one is 1 / power<n>()
            const double large = std::pow(most(a), std::abs(e.index)), small = std::pow(least(a), std::abs(e.index));
            if (large > FLT_MAX) return large;
            if (e.index < 0 && small < FLT_MIN) return small;
        }
        for (int j = 0; j < 6 && e.args[j] >= 0; ++j) {
            // The branch of a condition that is not taken may be anything.
            const bool other = e.op == Op::Select && (j == 2 ? values[a].lo > values[b].hi : j == 3 && values[a].hi < values[b].lo);
            if (!other) needed[std::size_t(e.args[j])] = 1;
        }
    }
    return {};
}

/// Writes the statements of one function of the system. Every entry of the tape becomes a
/// number or a table that the host computes, or a variable.
///
/// Numbers are counted when operand(), result() or factor() first ask for them. Compilers
/// evaluate the operands of + in different orders, so no expression may have two such calls:
/// the text must be the same on every computer.
class KernelWriter {
public:
    KernelWriter(KernelSource& source, Tape tape, int dim, const std::string& numbers)
        : source_(source), tape_(std::move(tape)), dim_(dim), numbers_name_(numbers), use_(tape_.entries().size(), Use::None) {
        chooseTables();
        writeStatements();
    }

    /// The statements, then the numbers that they use.
    std::string body;
    KernelSource::Numbers numbers() {
        std::vector<int> results;
        for (Numbers::Number& n : numbers_) {
            if (n.result < 0) continue;
            results.push_back(n.result);   // was the number of an entry
            n.result = int(results.size()) - 1;
        }
        KernelSource::Numbers out;
        out.values_ = tape_.part(results);
        out.entries_ = numbers_;
        out.moving_ = std::any_of(results.begin(), results.end(), [&](int e) { return entry(e).dependence.time; });
        return out;
    }

    KernelSource::Function function() const {
        KernelSource::Function f;
        std::vector<int> all;
        for (int k = 0; k < int(use_.size()); ++k) {
            all.push_back(k);
            f.computed.push_back(use_[std::size_t(k)] == Use::Variable);
        }
        f.tape = tape_.part(all);
        f.results = tape_.results();
        return f;
    }

    /// The result number k as an operand, and as a factor: "" for 1, "-" for -1, "0" for 0.
    std::string result(std::size_t k) { return operand(tape_.results()[k]); }
    std::string factor(std::size_t k) {
        const Tape::Entry& e = entry(tape_.results()[k]);
        if (e.op == Op::Constant && e.constant == 0) return "0";
        if (e.op == Op::Constant && std::fabs(e.constant) == 1) return e.constant < 0 ? "-" : "";
        return result(k) + " * ";
    }
    /// The result number k of a set.
    std::string set(std::size_t k) { return use_[std::size_t(tape_.results()[k])] == Use::Variable ? "finiteSet(" + result(k) + ")" : result(k); }
    /// -1, 1, or 0 if it can change.
    int sign(std::size_t k) const {
        const Tape::Entry& e = entry(tape_.results()[k]);
        return e.op != Op::Constant ? 0 : e.constant < 0 ? -1 : 1;
    }

private:
    using Numbers = KernelSource::Numbers;
    enum class Use { None, Number, Table, Variable };

    const Tape::Entry& entry(int k) const { return tape_.entries()[std::size_t(k)]; }

    template <typename Fn>
    void forEachArgument(int k, Fn&& fn) const {
        for (int j = 0; j < 6 && entry(k).args[j] >= 0; ++j) fn(entry(k).args[j]);
    }

    // ---- what goes into tables ----------------------------------------------------

    /// The cost of an entry in the kernel if the parts that need fewer axes are tables, and
    /// those that are in use as tables anyway.
    double cost(int k, bool& costly) const {
        const std::uint64_t axes = entry(k).dependence.states;
        std::vector<char> seen(std::size_t(k) + 1);
        std::vector<int> open = {k};
        double sum = 0;
        while (!open.empty()) {
            const int e = open.back();
            open.pop_back();
            if (seen[std::size_t(e)] || !entry(e).dependence.states) continue;
            seen[std::size_t(e)] = 1;
            if (e != k && tabulated_[std::size_t(e)] && (entry(e).dependence.states != axes || use_[std::size_t(e)] == Use::Table)) {
                sum += 1;
                continue;
            }
            sum += entry(e).cost();
            costly = costly || entry(e).cost() >= 4 || entry(e).op == Op::Select;
            forEachArgument(e, [&](int a) { open.push_back(a); });
        }
        return sum;
    }

    /// A table of one axis is a handful of numbers, so whatever is not plain arithmetic goes
    /// there. It also settles a condition on one state in double precision, the same way for
    /// every precision of the solve. Two or three axes have to save more than the load costs.
    /// Tables of more would be large and take long to fill for new values, and hardly save
    /// anything.
    bool worthTable(int k) const {
        const Tape::Entry& e = entry(k);
        const int axes = countBits(e.dependence.states);
        if (axes == 0 || e.dependence.time || e.op == Op::State) return false;
        if (e.op == Op::Lookup || e.op == Op::Slope) return true;
        if (axes > 3 || e.op == Op::Abs || e.op == Op::Negate) return false;   // a sign costs nothing on a GPU
        bool costly = false;
        const double saved = cost(k, costly);
        return axes == 1 ? costly : saved >= 8;
    }

    void use(int k) {
        Use& u = use_[std::size_t(k)];
        if (u != Use::None) return;
        const Dependence& d = entry(k).dependence;
        u = !d.states ? Use::Number : tabulated_[std::size_t(k)] ? Use::Table : Use::Variable;
        if (u == Use::Variable) forEachArgument(k, [&](int a) { use(a); });
    }

    void useResults() {
        std::fill(use_.begin(), use_.end(), Use::None);
        for (const int r : tape_.results()) use(r);
    }

    void chooseTables() {
        for (std::size_t k = 0; k < use_.size(); ++k) tabulated_.push_back(worthTable(int(k)));
        useResults();
        // 2 cos(h) needs no table of its own where there is one for cos(h) already.
        for (std::size_t k = use_.size(); k-- > 0;) {
            if (use_[k] != Use::Table || worthTable(int(k))) continue;
            tabulated_[k] = false;
            useResults();
        }
        // Where a condition compares two states, or a state with the time, the last digit of a
        // coordinate can decide. Take those of the host, not lo + i * dx in the precision of the kernel.
        std::vector<int> open;
        for (std::size_t k = 0; k < use_.size(); ++k)
            if (use_[k] == Use::Variable && entry(int(k)).op == Op::Select) open.insert(open.end(), {entry(int(k)).args[0], entry(int(k)).args[1]});
        while (!open.empty()) {
            const int e = open.back();
            open.pop_back();
            if (use_[std::size_t(e)] != Use::Variable) continue;
            if (entry(e).op == Op::State) use_[std::size_t(e)] = Use::Table;
            forEachArgument(e, [&](int a) { open.push_back(a); });
        }
    }

    // ---- text ---------------------------------------------------------------------

    std::string number(int e, bool inverse, double value = 0.0) {
        const auto same = [&](const Numbers::Number& n) { return n.result == e && n.inverse == inverse && n.value == value; };
        auto it = std::find_if(numbers_.begin(), numbers_.end(), same);
        if (it == numbers_.end()) it = numbers_.insert(it, {e, inverse, value});
        return numbers_name_ + "[" + text(int(it - numbers_.begin())) + "]";
    }

    std::string operand(int k) {
        const Tape::Entry& e = entry(k);
        if (e.op == Op::Constant) {
            const double quarters = 4 * e.constant;
            if (quarters == std::floor(quarters) && std::fabs(quarters) < 1e6) {
                static const char* const kFraction[] = {"", ".25", ".5", ".75"};
                const int q = int(std::fabs(quarters));
                return "Real(" + std::string(quarters < 0 ? "-" : "") + text(q / 4) + kFraction[q % 4] + ")";
            }
        }
        if (!e.dependence.states) return number(k, false);
        return (e.op == Op::State ? "x" : "v") + text(e.op == Op::State ? e.index : k);
    }

    /// The point of a table at a cell, for the axes given by bits.
    std::string position(std::uint64_t axes) const {
        if (countBits(axes) == dim_) return "c.idx";
        std::string out;
        int terms = 0;
        for (int d = 0; d < dim_; ++d)
            if (axes >> d & 1) {
                if (terms++) out = (terms > 2 ? "(" + out + ")" : out) + " * g.N[" + text(d) + "] + ";
                out += "c.i[" + text(d) + "]";
            }
        return out;
    }

    std::string lookup(int k) {
        const Tape::Entry& e = entry(k);
        const Field::Data& data = *tape_.fields()[std::size_t(e.field)];
        auto it = std::find(source_.fields.begin(), source_.fields.end(), e.field);
        if (it == source_.fields.end()) it = source_.fields.insert(it, e.field);
        const std::string field = "field[" + text(int(it - source_.fields.begin())) + "]";
        std::string places, points, scale;
        for (std::size_t d = 0; d < data.axes.size(); ++d) {
            const Field::Axis& a = data.axes[d];
            const std::string at = operand(e.args[d]), start = number(-1, false, a.min);
            const std::string per_unit = number(-1, false, (a.periodic ? a.points : a.points - 1) / (a.max - a.min));
            places += (d ? ", " : "") + ("place<" + text(a.points)) + (a.periodic ? ", true>(" : ", false>(") + at + ", " + start + ", " +
                      per_unit + ")";
            points += (d ? ", " : "") + text(a.points);
            if (e.op == Op::Slope && int(d) == e.index) scale = " * " + per_unit;
        }
        const std::string n = text(int(data.axes.size())), id = text(k);
        body += "        const Place<Real> at" + id + "[" + n + "] = {" + places + "};\n" +
                "        const int points" + id + "[" + n + "] = {" + points + "};\n";
        return "interpolate<" + text(e.op == Op::Slope ? e.index : -1) + ">(" + field + ", at" + id + ", points" + id + ")" + scale;
    }

    /// a / b as a product, with 1 / b computed once.
    std::string quotient(int a, int b) {
        const std::string over = !entry(b).dependence.states ? number(b, true) : "r" + text(b);
        if (entry(b).dependence.states && !inverted_[std::size_t(b)]) {
            inverted_[std::size_t(b)] = 1;
            body += "        const Real " + over + " = Real(1) / " + operand(b) + ";\n";
        }
        const bool one = entry(a).op == Op::Constant && entry(a).constant == 1;
        return one ? over : operand(a) + " * " + over;
    }

    std::string formula(int k) {
        const Tape::Entry& e = entry(k);
        if (e.op == Op::Divide) return quotient(e.args[0], e.args[1]);
        if (e.op == Op::Lookup || e.op == Op::Slope) return lookup(k);
        std::vector<std::string> a;
        forEachArgument(k, [&](int j) { a.push_back(operand(j)); });
        const auto call = [&](const char* name) { return name + ("(" + a[0]) + (a.size() > 1 ? ", " + a[1] + ")" : ")"); };
        switch (e.op) {
            case Op::Negate: return "-" + a[0];
            case Op::Add: return a[0] + " + " + a[1];
            case Op::Subtract: return a[0] + " - " + a[1];
            case Op::Multiply: return a[0] + " * " + a[1];
            case Op::Power: return (e.index < 0 ? "Real(1) / power<" : "power<") + text(std::abs(e.index)) + ">(" + a[0] + ")";
            case Op::Sin: return call("sin");
            case Op::Cos: return call("cos");
            case Op::Tan: return call("tan");
            case Op::Atan2: return call("atan2");
            case Op::Exp: return call("exp");
            case Op::Log: return call("log");
            case Op::Sqrt: return call("sqrt");
            case Op::Abs: return call("fabs");
            case Op::Min: return call("minimum");
            case Op::Max: return call("maximum");
            case Op::Select: return a[0] + (e.index ? " < " : " <= ") + a[1] + " ? " + a[2] + " : " + a[3];
            default: throw std::logic_error("KernelWriter: an operation without a text");
        }
    }

    void writeStatements() {
        inverted_.assign(use_.size(), 0);
        for (int k = 0; k < int(use_.size()); ++k) {
            const Tape::Entry& e = entry(k);
            if (use_[std::size_t(k)] == Use::Number || use_[std::size_t(k)] == Use::None) continue;
            std::string value;
            if (use_[std::size_t(k)] == Use::Table) {
                // Another function of the system may have it already.
                const Tape formula = tape_.part({k});
                std::vector<KernelSource::Table>& tables = source_.tables;
                const auto known = std::find_if(tables.begin(), tables.end(), [&](const KernelSource::Table& t) { return isSame(t.formula, formula); });
                value = "table[" + text(int(known - tables.begin())) + "][" + position(e.dependence.states) + "]";
                if (known == tables.end()) tables.push_back({formula, e.dependence.states});
            } else {
                value = e.op == Op::State ? "g.coord(" + text(e.index) + ", c.i[" + text(e.index) + "])" : formula(k);
            }
            body += "        const Real " + operand(k) + " = " + value + ";\n";
        }
    }

    KernelSource& source_;
    const Tape tape_;
    const int dim_;
    const std::string numbers_name_;
    std::vector<char> tabulated_;   // the entry is worth a table
    std::vector<Use> use_;
    std::vector<char> inverted_;
    std::vector<Numbers::Number> numbers_;   // result: of tape_ until numbers() is called
};

namespace {

/// A sum of terms like "-a", "b".
std::string sum(const std::vector<std::string>& terms) {
    std::string out;
    for (const std::string& t : terms) out += out.empty() ? t : t[0] == '-' ? " - " + t.substr(1) : " + " + t;
    return out.empty() ? "Real(0)" : out;
}

/// "a, b, c"
std::string list(const std::vector<std::string>& items) {
    std::string out;
    for (const std::string& s : items) out += (out.empty() ? "" : ", ") + s;
    return out;
}

/// rhs() of the system: H at dc plus the dissipation. Must agree with Game::hamiltonian().
std::string ratesFunction(const Game& game, KernelWriter& w) {
    const std::size_t n = game.drift.size();
    std::string more;   // statements after those of the formulas
    std::vector<std::string> h, dissipation;
    const auto add = [](std::vector<std::string>& terms, const std::string& factor, const std::string& what) {
        if (factor != "0") terms.push_back(factor + what);
    };
    const auto limitOf = [&](std::size_t i) {
        return std::find_if(game.saturations.begin(), game.saturations.end(), [&](const auto& s) { return s.state == int(i); });
    };
    for (std::size_t i = 0; i < n; ++i)
        if (limitOf(i) == game.saturations.end()) add(h, w.factor(i), "dc[" + std::to_string(i) + "]");

    std::size_t at = n;
    for (std::size_t k = 0; k < game.terms.size(); ++k) {
        const Game::Term& t = game.terms[k];
        const std::size_t m = std::size_t(t.size), weight = at;
        const std::string id = std::to_string(k);
        const auto limited = std::find_if(game.saturations.begin(), game.saturations.end(), [&](const auto& s) { return s.term == int(k); });
        if (limited != game.saturations.end()) {
            // One interval that drives one state: at its limits, the part that leads outwards is cut.
            const std::size_t i = std::size_t(limited->state);
            const std::string d = std::to_string(i), centre = w.result(i), size = w.factor(weight), gain = w.result(at + 1 + i);
            more += "        Real centre" + d + " = " + centre + ", reach" + d + " = fabs(" + size + gain + ");\n" +
                    "        Real dc" + d + " = dc[" + d + "], hj" + d + " = hj[" + d + "];\n" +
                    "        keepInside<" + d + ">(g, c, centre" + d + ", reach" + d + ", dc" + d + ", hj" + d + ");\n";
            h.push_back("centre" + d + " * dc" + d);
            const std::string pull = "reach" + d + " * fabs(dc" + d + ")";
            if (w.sign(weight)) h.push_back((w.sign(weight) < 0 ? "-" : "") + pull);
            else h.push_back("(" + w.result(weight) + " < Real(0) ? -reach" + d + " : reach" + d + ") * fabs(dc" + d + ")");
            dissipation.push_back("(fabs(centre" + d + ") + reach" + d + ") * hj" + d);
        } else {
            std::string squares;
            for (std::size_t j = 0; j < m; ++j) {
                std::vector<std::string> s;
                for (std::size_t i = 0; i < n; ++i) add(s, w.factor(at + 1 + i * m + j), "dc[" + std::to_string(i) + "]");
                const std::string name = "s" + id + "_" + std::to_string(j);
                more += "        const Real " + name + " = " + sum(s) + ";\n";
                squares += (j ? " + " : "") + name + " * " + name;
            }
            add(h, w.factor(weight), m == 1 ? "fabs(s" + id + "_0)" : "sqrt(" + squares + ")");
        }
        at += 1 + n * m;
    }
    for (std::size_t i = 0; i < n; ++i)
        if (limitOf(i) == game.saturations.end()) add(dissipation, w.factor(at + i), "hj[" + std::to_string(i) + "]");
    return w.body + more + "        return " + sum(h) + " + (" + sum(dissipation) + ");\n";
}

/// ridges() of the system: ridgeExcess() for every term that the control wins. Must agree with Game::ridgeExcess(). The results of `w` are the
/// weight and the gain of each of these terms and, for a danger, one number for each state: how fast everything else moves it, over the weight.
std::string ridgesFunction(const Question& q, const std::vector<const Game::Term*>& terms, KernelWriter& w) {
    const Game& game = q.game;
    const std::size_t n = game.drift.size();
    const bool raises = game.control_sign > 0;
    const auto oriented = [&](const std::string& e) { return raises ? e : "-(" + e + ")"; };
    std::string more;
    std::vector<std::string> total;
    std::size_t weight = 0;
    for (const Game::Term* const t : terms) {
        const std::size_t m = std::size_t(t->size), first = weight + 1;
        // A state with a limit cannot leave the grid, and on its limit there is no ridge to stay on.
        const bool limited = std::any_of(game.saturations.begin(), game.saturations.end(), [&](const auto& s) { return &game.terms[std::size_t(s.term)] == t; });
        std::vector<std::string> values, slopes, falls, leaving;
        std::vector<std::vector<std::string>> rows(n);   // the sizes of the entries
        for (std::size_t j = 0; j < m; ++j) {
            std::vector<std::string> value, slope, fall, moves;
            std::vector<std::pair<std::string, std::string>> ends;   // axis and gain
            for (std::size_t i = 0; i < n; ++i) {
                const std::string axis = std::to_string(i), entry = "[" + axis + "]", factor = w.factor(first + i * m + j);
                if (factor == "0") continue;
                const std::string gain = w.result(first + i * m + j), size = factor.size() < 2 ? "" : "fabs(" + gain + ") * ";   // of 1 or -1
                value.push_back(factor + "dc" + entry);
                slope.push_back(factor + "near_dc" + entry);
                fall.push_back(size + (limited ? "(isEnd<" + axis + ">(g, c) ? Real(0) : near_hj" + entry + ")" : "near_hj" + entry));
                rows[i].push_back(size.empty() ? "Real(1)" : "fabs(" + gain + ")");
                moves.push_back("fabs(" + gain + ") * g.half_inv_dx[" + axis + "]");
                if (!limited && !q.problem.model().isAngle(int(i))) ends.push_back({axis, gain});
            }
            values.push_back(sum(value));
            slopes.push_back(oriented(sum(slope)));
            falls.push_back(oriented(sum(fall)));
            std::string ways;
            const std::string all = moves.size() > 1 ? ", " + sum(moves) : "";
            for (const auto& [axis, gain] : ends) ways += (ways.empty() ? "leaving<" : " | leaving<") + axis + ">(g, c, " + gain + all + ")";
            leaving.push_back(ways.empty() ? "0" : "EDGES ? " + ways + " : 0");
        }
        std::vector<std::string> spread, crossing;
        for (std::size_t i = 0; i < n; ++i) {
            if (rows[i].empty()) continue;
            std::string squares;
            for (const std::string& e : rows[i]) squares += (squares.empty() ? "" : " + ") + e + " * " + e;
            spread.push_back((rows[i].size() > 1 ? "sqrt(" + squares + ")" : rows[i][0]) + " * hj[" + std::to_string(i) + "]");
            const std::string others = q.meaning == kDanger ? w.factor(first + n * m + i) : "0";
            if (others != "0") crossing.push_back(others + "fabs(hj[" + std::to_string(i) + "])");
        }
        const std::string id = std::to_string(total.size()), size = "[" + std::to_string(m) + "] = {", factor = w.factor(weight);
        more += "        const Real value" + id + size + list(values) + "}, slope" + id + size + list(slopes) + "}, fall" + id + size + list(falls) + "};\n" +
                "        const int leaving" + id + size + list(leaving) + "};\n";
        std::string excess = "ridgeExcess(value" + id + ", " + oriented(sum(spread)) + ", slope" + id + ", fall" + id + ", leaving" + id + ", " + sum(crossing) + ", asked)";
        if (!game.signOf(*t)) excess = "(" + w.result(weight) + (raises ? " > " : " < ") + "Real(0) ? " + excess + " : Real(0))";
        total.push_back(factor + excess);
        weight = first + n * m + (q.meaning == kDanger ? n : 0);
    }
    return w.body + more + "        return " + sum(total) + ";\n";
}

} // namespace

KernelSource::KernelSource(const Question& q, Precision precision, int order) {
    const int dim = q.game.dim();
    const std::string real = precision == Precision::FP64 ? "double" : "float", D = std::to_string(dim);
    const std::string at = "(const GridView<Real, " + D + ">& g, const Cell<" + D + ">& c, Real";

    KernelWriter rates(*this, Tape(q.rateFormulas(), q.fields), dim, "rate_number");
    std::string body = "    HJB_HD Real rhs" + at + ", const Real* dc, const Real* hj) const {\n" + ratesFunction(q.game, rates) + "    }\n";
    numbers[0] = rates.numbers();
    functions.push_back(rates.function());

    KernelWriter target(*this, Tape({q.target}, q.fields), dim, "target_number");
    const std::string v = target.set(0);
    body += "    HJB_HD Real target" + at + ") const {\n" + target.body + "        return " +
            (q.meaning == kDanger ? "-withEdge(-" + v + ", target_room, target_room)" : v) + ";\n    }\n";
    numbers[1] = target.numbers();
    functions.push_back(target.function());

    if (q.wall) {
        KernelWriter wall(*this, Tape({*q.wall}, q.fields), dim, "wall_number");
        body += "    HJB_HD Real constraint" + at + ") const {\n" + wall.body + "        return withEdge(wall_slope * " + wall.set(0) +
                     ", wall_room, wall_depth);\n    }\n";
        numbers[2] = wall.numbers();
        functions.push_back(wall.function());
    }

    std::vector<const Game::Term*> steered;   // the control wins, at least at some states
    std::vector<Expr> formulas;
    Algebra algebra;
    for (const Game::Term& t : q.game.terms) {
        if (q.game.signOf(t) == -q.game.control_sign) continue;
        steered.push_back(&t);
        formulas.push_back(t.weight);
        formulas.insert(formulas.end(), t.gain.begin(), t.gain.end());
        for (int i = 0; i < dim && q.meaning == kDanger; ++i) {
            const auto row = t.gain.begin() + std::ptrdiff_t(i) * t.size;
            const bool moves = !std::all_of(row, row + t.size, [](const Expr& e) { return e.isConstant() && e.constant() == 0; });
            formulas.push_back(moves ? q.game.bound(algebra, std::size_t(i), &t) / max(abs(t.weight), 1e-30) : Expr(0.0));
        }
    }
    if (!steered.empty()) {
        KernelWriter ridges(*this, Tape(formulas, q.fields), dim, "ridge_number");
        body += std::string("    HJB_HD bool onlyAtEdges() const { return ") + (q.onlyEdgesMatter() ? "true" : "false") + "; }\n" +
                "    template <bool EDGES>\n    HJB_HD Real ridges" + at + ", const Real* dc, const Real* hj, const Real* near_dc, const Real* near_hj,\n" +
                "                       const Ridges<Real>& asked) const {\n" + ridgesFunction(q, steered, ridges) + "    }\n";
        numbers[3] = ridges.numbers();
    }

    const auto member = [](const char* type, const char* name, std::size_t n) {
        return n ? std::string("    ") + type + " " + name + "[" + std::to_string(n) + "];\n" : std::string();
    };
    text = "#include \"detail/operations.hpp\"\n\nnamespace hjb {\nnamespace detail {\n\n"
           "struct System : SystemDefaults<" + real + ", " + D + ", " + std::to_string(int(q.meaning)) + "> {\n"
           "    static constexpr bool kTube = " + (q.tube ? "true" : "false") + ", kConstrained = " + (q.wall ? "true" : "false") +
           ", kRidges = " + (steered.empty() ? "false" : "true") + ";\n" +
           member("const Real*", "table", tables.size()) + member("const Real*", "field", fields.size()) +
           member("Real", "rate_number", numbers[0].size()) + member("Real", "target_number", numbers[1].size()) +
           member("Real", "wall_number", numbers[2].size()) + member("Real", "ridge_number", numbers[3].size()) +
           member("Real", "axis_epsilon", std::size_t(dim)) + "    Real target_room;\n" +
           (q.wall ? "    Real wall_slope, wall_room, wall_depth;\n" : "") + "\n    HJB_HD Real epsilon(int d) const { return axis_epsilon[d]; }\n" + body +
           "};\n\n} // namespace detail\n} // namespace hjb\n";

    kernels.push_back("hjb::detail::general_start_kernel<hjb::detail::System>");
    for (int k = 1; k <= stagesOf(order); ++k)
        kernels.push_back("hjb::detail::general_stage_kernel<hjb::detail::System, " + std::to_string(order) + ", " + std::to_string(k) + ">");
    if (!q.moving) kernels.push_back("hjb::detail::movement_kernel<" + real + ", " + D + ">");
}

} // namespace detail
} // namespace hjb
