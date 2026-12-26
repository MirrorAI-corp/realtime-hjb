// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Mirror AI, Corp.

#include "detail/formula.hpp"

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstring>
#include <limits>

namespace hjb {
namespace detail {

namespace {

constexpr double kInf = std::numeric_limits<double>::infinity();
constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();
constexpr double kPi = 3.14159265358979323846;

double power(double x, int n) {
    double r = x;
    for (int i = 1; i < std::abs(n); ++i) r *= x;
    return n < 0 ? 1.0 / r : r;
}

} // namespace

double apply(Op op, int index, const double* a) {
    switch (op) {
        case Op::Negate: return -a[0];
        case Op::Add: return a[0] + a[1];
        case Op::Subtract: return a[0] - a[1];
        case Op::Multiply: return a[0] * a[1];
        case Op::Divide: return a[0] / a[1];
        case Op::Power: return power(a[0], index);
        case Op::Sin: return std::sin(a[0]);
        case Op::Cos: return std::cos(a[0]);
        case Op::Tan: return std::tan(a[0]);
        case Op::Atan2: return std::atan2(a[0], a[1]);
        case Op::Exp: return std::exp(a[0]);
        case Op::Log: return std::log(a[0]);
        case Op::Sqrt: return std::sqrt(a[0]);
        case Op::Abs: return std::fabs(a[0]);
        case Op::Min: return a[0] < a[1] ? a[0] : a[1] <= a[0] ? a[1] : kNaN;
        case Op::Max: return a[0] > a[1] ? a[0] : a[1] >= a[0] ? a[1] : kNaN;
        case Op::Select:
            if (std::isnan(a[0]) || std::isnan(a[1])) return kNaN;
            return (index ? a[0] < a[1] : a[0] <= a[1]) ? a[2] : a[3];
        default: return kNaN;
    }
}

// ---- tables --------------------------------------------------------------------

namespace {

int cellsOf(const Field::Axis& a) { return a.periodic ? a.points : a.points - 1; }

} // namespace

double lookup(const Field::Data& data, const double* values, const double* at, int slope_axis) {
    const int dim = int(data.axes.size());
    std::size_t stride = 1, lower[6], upper[6];
    double fraction[6], scale = 1.0;
    for (int d = dim - 1; d >= 0; --d) {
        const Field::Axis& a = data.axes[std::size_t(d)];
        const int cells = cellsOf(a);
        double s = (at[d] - a.min) / (a.max - a.min);
        if (a.periodic) s -= std::floor(s);
        if (std::isnan(s)) return kNaN;   // also where a periodic axis is infinitely far away
        s *= cells;
        if (d == slope_axis) scale = s < 0 || s > cells ? 0.0 : cells / (a.max - a.min);
        s = std::min(std::max(s, 0.0), double(cells));
        const int i = std::min(int(s), cells - 1);
        fraction[d] = s - i;
        lower[d] = std::size_t(i) * stride;
        upper[d] = std::size_t((i + 1) % a.points) * stride;
        stride *= std::size_t(a.points);
    }
    double sum = 0.0;
    for (int corner = 0; corner < 1 << dim; ++corner) {
        double weight = 1.0;
        std::size_t index = 0;
        for (int d = 0; d < dim; ++d) {
            const bool high = corner >> d & 1;
            index += high ? upper[d] : lower[d];
            weight *= d == slope_axis ? (high ? 1.0 : -1.0) : high ? fraction[d] : 1.0 - fraction[d];
        }
        sum += weight * values[index];
    }
    return sum * scale;
}

// ---- ranges --------------------------------------------------------------------

// Every bound is rounded away from the interval, unless the operation was exact: 0 must
// stay 0, or the root of a sum of squares would seem to be undefined.

namespace {

double down(double v) { return std::nextafter(v, -kInf); }
double up(double v) { return std::nextafter(v, kInf); }
Range everything() { return {-kInf, kInf, false}; }

/// Bounds of an operation whose result `v` has the error `exact - v`, or an unknown one if
/// the error can underflow.
double lowerBound(double v, double error, bool tiny) { return std::isnan(v) ? -kInf : error < 0 || tiny ? down(v) : v; }
double upperBound(double v, double error, bool tiny) { return std::isnan(v) ? kInf : error > 0 || tiny ? up(v) : v; }

double sumError(double a, double b, double s) {
    if (!std::isfinite(s)) return 0.0;
    const double bb = s - a;
    return (a - (s - bb)) + (b - bb);
}

Range add(const Range& a, const Range& b) {
    const double lo = a.lo + b.lo, hi = a.hi + b.hi;
    return {lowerBound(lo, sumError(a.lo, b.lo, lo), false), upperBound(hi, sumError(a.hi, b.hi, hi), false)};
}

Range negate(const Range& a) { return {-a.hi, -a.lo}; }

Range multiply(const Range& a, const Range& b) {
    Range r(kInf, -kInf);
    for (const double x : {a.lo, a.hi})
        for (const double y : {b.lo, b.hi}) {
            if (x == 0 || y == 0) {   // also 0 * infinity: the bound itself is not a value
                r = {std::min(r.lo, 0.0), std::max(r.hi, 0.0)};
                continue;
            }
            const double p = x * y, error = std::isfinite(p) ? std::fma(x, y, -p) : 0.0;
            const bool tiny = std::fabs(p) < 1e-280;
            r = {std::min(r.lo, lowerBound(p, error, tiny)), std::max(r.hi, upperBound(p, error, tiny))};
        }
    return r;
}

Range divide(const Range& a, const Range& b) {
    if (b.lo < 0 && b.hi == 0) return divide(negate(a), negate(b));
    if (b.lo == 0 && b.hi > 0) {   // the quotient grows without limit, but keeps its sign
        if (a.lo >= 0) return {std::max(0.0, divide(a.lo, b.hi).lo), kInf, false};
        if (a.hi <= 0) return {-kInf, std::min(0.0, divide(a.hi, b.hi).hi), false};
    }
    if (b.lo <= 0 && b.hi >= 0) return everything();
    Range r(kInf, -kInf);
    for (const double x : {a.lo, a.hi})
        for (const double y : {b.lo, b.hi}) {
            const double q = x / y;
            const bool exact = x == 0 || (std::isfinite(q) && std::fabs(x) > 1e-280 && std::fma(q, y, -x) == 0);
            r = {std::min(r.lo, lowerBound(q, 0, !exact)), std::max(r.hi, upperBound(q, 0, !exact))};
        }
    return r;
}

Range magnitude(const Range& a) {
    if (a.lo >= 0) return a;
    if (a.hi <= 0) return negate(a);
    return {0.0, std::max(-a.lo, a.hi)};
}

Range power(const Range& a, int n) {
    const auto raise = [n](const Range& positive) {   // the same products as in evaluate()
        Range r = positive;
        for (int i = 1; i < std::abs(n); ++i) r = multiply(r, positive);
        return r;
    };
    Range r;
    if (n % 2 == 0) {
        r = raise(magnitude(a));
    } else {
        const auto odd = [&](double v) { return v < 0 ? negate(raise(-v)) : raise(v); };
        r = {odd(a.lo).lo, odd(a.hi).hi};
    }
    return n < 0 ? divide(1.0, r) : r;
}

/// Leaves room for library functions that are not rounded correctly.
Range loosened(double lo, double hi) {
    const auto room = [](double v) { return std::isfinite(v) ? 4 * DBL_EPSILON * std::fabs(v) + DBL_MIN : 0.0; };
    return {lo - room(lo), hi + room(hi)};
}

/// Whether [lo, hi] contains offset + k * period, or comes so close that round-off
/// decides.
bool contains(const Range& a, double offset, double period) {
    const double room = 1e-12 * (1 + std::fabs(a.lo) + std::fabs(a.hi));
    const double k = std::ceil((a.lo - room - offset) / period);
    return offset + k * period <= a.hi + room;
}

/// sin and cos: `maximum` is where the function is 1.
Range wave(const Range& a, double maximum, double (*f)(double)) {
    if (!(a.hi - a.lo < 2 * kPi)) return {-1.0, 1.0};
    const double x = f(a.lo), y = f(a.hi);
    const Range r = loosened(std::min(x, y), std::max(x, y));
    return {contains(a, maximum + kPi, 2 * kPi) ? -1.0 : std::max(-1.0, r.lo),
            contains(a, maximum, 2 * kPi) ? 1.0 : std::min(1.0, r.hi)};
}

Range tangent(const Range& a) {
    if (!(a.hi - a.lo < kPi) || contains(a, 0.5 * kPi, kPi)) return everything();
    return loosened(std::tan(a.lo), std::tan(a.hi));
}

Range angle(const Range& y, const Range& x) {
    if (x.lo <= 0 && y.lo <= 0 && y.hi >= 0) return loosened(-kPi, kPi);
    Range r(kInf, -kInf);
    for (const double v : {y.lo, y.hi})
        for (const double u : {x.lo, x.hi}) {
            const double phi = std::atan2(v, u);
            r = {std::min(r.lo, phi), std::max(r.hi, phi)};
        }
    return loosened(r.lo, r.hi);
}

Range select(const Range* a, bool strict) {
    const bool always = strict ? a[0].hi < a[1].lo : a[0].hi <= a[1].lo;
    const bool never = strict ? a[0].lo >= a[1].hi : a[0].lo > a[1].hi;
    Range r = always ? a[2] : never ? a[3]
                     : Range(std::min(a[2].lo, a[3].lo), std::max(a[2].hi, a[3].hi), a[2].finite && a[3].finite);
    r.finite = r.finite && a[0].finite && a[1].finite;
    return r;
}

/// A table over a box of positions. Between its points it is linear along every axis, so its
/// extremes are at the corners of the parts into which the points cut the box. A slope is
/// constant along its own axis within a cell.
Range lookupRange(const Field::Data& data, const double* values, const Range* at, int slope_axis) {
    const int dim = int(data.axes.size());
    struct Stop { std::size_t lower, upper; double fraction; };   // a place on an axis
    std::vector<Stop> stops[6];
    std::size_t stride = 1;
    double scale = 1.0;
    bool flat = false;            // the box reaches where the slope is 0
    for (int d = dim - 1; d >= 0; --d) {
        const Field::Axis& a = data.axes[std::size_t(d)];
        const int cells = cellsOf(a);
        const double span = a.max - a.min, size = std::fabs(at[d].lo) + std::fabs(at[d].hi) + std::fabs(a.min);
        const double room = (d == slope_axis ? 1e-9 : 0.0) + 8 * DBL_EPSILON * (1 + size / span) * cells;
        double lo = (at[d].lo - a.min) / span * cells - room, hi = (at[d].hi - a.min) / span * cells + room;
        if (!(lo < kInf && hi > -kInf) || (a.periodic && !(lo > -kInf && hi < kInf))) return everything();
        const auto stop = [&](double point, double fraction) {
            const double i = a.periodic ? point - std::floor(point / a.points) * a.points : point;
            stops[d].push_back({std::size_t(i) * stride, std::size_t(int(i) + 1) % std::size_t(a.points) * stride, fraction});
        };
        if (d == slope_axis) {
            scale = cells / span;
            flat = !a.periodic && (lo < 0 || hi > cells);
            if (!a.periodic && (hi < 0 || lo > cells)) return 0.0;
        }
        if (a.periodic && hi - lo >= cells) lo = 0.0, hi = cells - 1;
        if (!a.periodic) lo = std::min(std::max(lo, 0.0), double(cells)), hi = std::min(std::max(hi, 0.0), double(cells));
        const double last = a.periodic ? kInf : cells - 1;
        if (d == slope_axis) {
            for (double i = std::min(std::floor(lo), last); i <= std::min(std::floor(hi), last); ++i) stop(i, 1.0);
        } else {
            stop(std::floor(lo), lo - std::floor(lo));
            for (double i = std::floor(lo) + 1; i < hi; ++i) stop(i, 0.0);
            if (hi > lo) stop(std::floor(hi), hi - std::floor(hi));
        }
        stride *= std::size_t(a.points);
    }
    Range r = flat ? Range(0.0) : Range(kInf, -kInf);
    double largest = 0.0;
    std::size_t counter[6] = {};
    for (int d = 0; d >= 0;) {
        double v = 0.0;
        for (int corner = 0; corner < 1 << dim; ++corner) {
            double weight = 1.0;
            std::size_t index = 0;
            for (int k = 0; k < dim && weight != 0; ++k) {
                const Stop& s = stops[k][counter[k]];
                const bool high = corner >> k & 1;
                index += high ? s.upper : s.lower;
                weight *= k == slope_axis ? (high ? 1.0 : -1.0) : high ? s.fraction : 1.0 - s.fraction;
            }
            if (weight == 0) continue;
            v += weight * values[index];
            largest = std::max(largest, std::fabs(values[index]));
        }
        r = {std::min(r.lo, v * scale), std::max(r.hi, v * scale)};
        for (d = dim - 1; d >= 0 && ++counter[d] == stops[d].size(); --d) counter[d] = 0;
    }
    const double room = 1e-14 * largest * scale;   // round-off of the interpolation
    return {r.lo - room, r.hi + room};
}

Range enclose(const Tape::Entry& e, const Range* a) {
    switch (e.op) {
        case Op::Negate: return negate(a[0]);
        case Op::Add: return add(a[0], a[1]);
        case Op::Subtract: return add(a[0], negate(a[1]));
        case Op::Multiply: return multiply(a[0], a[1]);
        case Op::Divide: return divide(a[0], a[1]);
        case Op::Power: return power(a[0], e.index);
        case Op::Sin: return wave(a[0], 0.5 * kPi, std::sin);
        case Op::Cos: return wave(a[0], 0.0, std::cos);
        case Op::Tan: return tangent(a[0]);
        case Op::Atan2: return angle(a[0], a[1]);
        case Op::Exp: {
            const Range r = loosened(std::exp(a[0].lo), std::exp(a[0].hi));
            return {std::max(0.0, r.lo), r.hi};
        }
        case Op::Log: {
            if (a[0].hi <= 0) return everything();
            return loosened(std::log(std::max(a[0].lo, 0.0)), std::log(a[0].hi));   // -infinity if it can be 0
        }
        case Op::Sqrt: {
            if (a[0].hi < 0) return everything();
            const double x = std::max(a[0].lo, 0.0), lo = std::sqrt(x), hi = std::sqrt(a[0].hi);
            return {std::fma(lo, lo, -x) == 0 ? lo : down(lo), hi == 0 ? 0.0 : up(hi), a[0].lo >= 0};
        }
        case Op::Abs: return magnitude(a[0]);
        case Op::Min: return {std::min(a[0].lo, a[1].lo), std::min(a[0].hi, a[1].hi)};
        case Op::Max: return {std::max(a[0].lo, a[1].lo), std::max(a[0].hi, a[1].hi)};
        case Op::Select: return select(a, e.index != 0);
        default: return everything();
    }
}

} // namespace

// ---- Tape ----------------------------------------------------------------------

struct Tape::Known {
    std::unordered_map<const Node*, int> nodes;
    std::map<std::vector<std::uint64_t>, int> operations;
};

Tape::Tape(const std::vector<Expr>& formulas, std::vector<std::shared_ptr<const Field::Data>> fields)
    : fields_(std::move(fields)) {
    Known known;
    for (const Expr& e : formulas) results_.push_back(add(e, known));
}

int Tape::add(const Expr& e, Known& known) {
    const Node& n = *e.node();
    const auto it = known.nodes.find(&n);
    if (it != known.nodes.end()) return it->second;

    Entry entry{n.op, {-1, -1, -1, -1, -1, -1}, n.constant, n.index, -1, n.dependence};
    for (std::size_t i = 0; i < n.args.size(); ++i) entry.args[i] = add(n.args[i], known);
    if (n.field) {
        const auto f = std::find(fields_.begin(), fields_.end(), n.field);
        entry.field = int(f - fields_.begin());
        if (f == fields_.end()) fields_.push_back(n.field);
    }
    // The same operation on the same arguments is one entry, also if the user wrote it twice.
    std::vector<std::uint64_t> key(3);
    key[0] = std::uint64_t(n.op) << 32 | std::uint32_t(n.index);
    std::memcpy(&key[1], &n.constant, sizeof(double));
    key[2] = std::uint64_t(entry.field + 1);
    for (std::size_t i = 0; i < n.args.size(); ++i) key.push_back(std::uint64_t(entry.args[i]));
    const bool symmetric = n.op == Op::Add || n.op == Op::Multiply || n.op == Op::Min || n.op == Op::Max;
    if (symmetric) std::sort(key.begin() + 3, key.end());
    const auto inserted = known.operations.emplace(std::move(key), int(entries_.size()));
    if (inserted.second) entries_.push_back(entry);
    return known.nodes[&n] = inserted.first->second;
}

void Tape::evaluate(const Point& at, double* out) const {
    static thread_local std::vector<double> v;
    v.resize(entries_.size());
    double a[6];
    for (std::size_t k = 0; k < entries_.size(); ++k) {
        const Entry& e = entries_[k];
        const std::size_t i = std::size_t(e.index);
        for (int j = 0; j < 6 && e.args[j] >= 0; ++j) a[j] = v[std::size_t(e.args[j])];
        switch (e.op) {
            case Op::Constant: v[k] = e.constant; break;
            case Op::State: v[k] = at.x[i]; break;
            case Op::Input: v[k] = at.w ? at.w[i] : kNaN; break;
            case Op::Parameter: v[k] = at.parameters ? at.parameters[i] : e.constant; break;
            case Op::Time: v[k] = at.t; break;
            case Op::Lookup: case Op::Slope: {
                const std::size_t f = std::size_t(e.field);
                const double* values = at.fields && at.fields[f] ? at.fields[f] : fields_[f]->values.data();
                v[k] = lookup(*fields_[f], values, a, e.op == Op::Slope ? e.index : -1);
                break;
            }
            default: v[k] = apply(e.op, e.index, a);
        }
        if (!std::isfinite(v[k])) v[k] = kNaN;   // atan2 or 1 / x would make infinity finite again
    }
    for (std::size_t r = 0; r < results_.size(); ++r) out[r] = v[std::size_t(results_[r])];
}

void Tape::range(const Box& box, Range* out, Dependence* doubtful) const {
    std::vector<Range> v(entries_.size());
    const auto given = [](const Range& r) {
        return r.lo <= r.hi ? Range(r.lo, r.hi, std::isfinite(r.lo) && std::isfinite(r.hi)) : everything();
    };
    Range a[6];
    for (std::size_t k = 0; k < entries_.size(); ++k) {
        const Entry& e = entries_[k];
        const std::size_t i = std::size_t(e.index);
        bool finite = true;
        for (int j = 0; j < 6 && e.args[j] >= 0; ++j) {
            a[j] = v[std::size_t(e.args[j])];
            finite = finite && a[j].finite;
        }
        switch (e.op) {
            case Op::Constant: v[k] = e.constant; break;
            case Op::State: v[k] = given(box.x[i]); break;
            case Op::Input: v[k] = box.w ? given(box.w[i]) : everything(); break;
            case Op::Parameter: v[k] = box.parameters ? given(box.parameters[i]) : Range(e.constant); break;
            case Op::Time: v[k] = given(box.t); break;
            case Op::Select: v[k] = select(a, e.index != 0); break;   // the branch that is not taken may be undefined
            case Op::Multiply:
                v[k] = e.args[0] == e.args[1] ? power(a[0], 2) : multiply(a[0], a[1]);
                for (const int way : {0, 1}) {   // x * x is a square in (0.5 * x) * x, too
                    const Entry& product = entries_[std::size_t(e.args[way])];
                    const int x = e.args[1 - way];
                    if (product.op == Op::Multiply && (product.args[0] == x || product.args[1] == x))
                        v[k] = multiply(v[std::size_t(product.args[product.args[0] == x])], power(a[1 - way], 2));
                }
                v[k].finite = v[k].finite && finite;
                break;
            case Op::Lookup: case Op::Slope: {
                const std::size_t f = std::size_t(e.field);
                const double* values = box.fields && box.fields[f] ? box.fields[f] : fields_[f]->values.data();
                v[k] = lookupRange(*fields_[f], values, a, e.op == Op::Slope ? e.index : -1);
                v[k].finite = finite;
                break;
            }
            default:
                v[k] = enclose(e, a);
                v[k].finite = v[k].finite && finite;
        }
        v[k].finite = v[k].finite && std::isfinite(v[k].lo) && std::isfinite(v[k].hi);
        if (!v[k].finite && doubtful) {
            const bool division = e.op == Op::Divide && a[1].lo <= 0 && a[1].hi >= 0;
            *doubtful = division ? entries_[std::size_t(e.args[1])].dependence : e.dependence;
            doubtful = nullptr;
        }
    }
    for (std::size_t r = 0; r < results_.size(); ++r) out[r] = v[std::size_t(results_[r])];
}

double Tape::Entry::cost() const {
    switch (op) {
        case Op::Constant: case Op::State: case Op::Input: case Op::Parameter: case Op::Time: return 0;
        case Op::Sin: case Op::Cos: case Op::Tan: case Op::Atan2: case Op::Exp: case Op::Log: return 10;
        case Op::Lookup: case Op::Slope: return 20;
        case Op::Divide: case Op::Sqrt: return 4;
        case Op::Power: return std::abs(index) - 1 + (index < 0 ? 4 : 0);
        default: return 1;
    }
}

double Tape::cost() const {
    double sum = 0;
    for (const Entry& e : entries_) sum += e.cost();
    return sum;
}

Tape Tape::part(const std::vector<int>& results) const {
    std::vector<int> number(entries_.size(), -1);
    for (const int r : results) number[std::size_t(r)] = 0;
    for (std::size_t k = entries_.size(); k-- > 0;)
        for (int j = 0; j < 6 && number[k] == 0 && entries_[k].args[j] >= 0; ++j) number[std::size_t(entries_[k].args[j])] = 0;
    Tape out;
    out.fields_ = fields_;
    for (std::size_t k = 0; k < entries_.size(); ++k) {
        if (number[k] < 0) continue;
        number[k] = int(out.entries_.size());
        out.entries_.push_back(entries_[k]);
        for (int& a : out.entries_.back().args)
            if (a >= 0) a = number[std::size_t(a)];
    }
    for (const int r : results) out.results_.push_back(number[std::size_t(r)]);
    return out;
}

double evaluate(const Expr& e, const Point& at) {
    double value;
    Tape({e}).evaluate(at, &value);
    return value;
}

Range range(const Expr& e, const Box& box) {
    Range r;
    Tape({e}).range(box, &r);
    return r;
}

} // namespace detail
} // namespace hjb
