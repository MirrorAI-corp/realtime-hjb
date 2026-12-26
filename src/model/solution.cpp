// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Mirror AI, Corp.

#include "detail/solution.hpp"
#include "hjb/error.hpp"
#include "hjb/query.hpp"

#include <algorithm>
#include <cmath>
#include <map>
#include <numeric>
#include <stdexcept>

namespace hjb {
namespace detail {

namespace {

constexpr double kInf = std::numeric_limits<double>::infinity();

/// Parts of a component of the slope that mean nothing. It is compared with the terms that cancel in
/// G^T p and not with the slopes along other axes: braking slowly before an obstacle has a small
/// slope beside a steep one, and matters.
constexpr double kSlopeError = 3e-3;
/// Where V should be flat, WENO5 leaves changes from point to point of up to 3e-3 of those at the edge
/// of the set, in both precisions.
constexpr double kFlat = 5e-3;

/// Round-off in the results of a solve, as a part of their size.
double roundOff(Precision p) { return p == Precision::FP32 ? 1e-6 : 1e-12; }

double square(double x) { return x * x; }

std::string percent(double share) { return number(std::round(1000 * share) / 10) + " %"; }
std::string brief(double value) { return number(value, 4); }

std::string list(const std::vector<std::string>& items) {
    std::string out;
    for (const std::string& s : items) out += (out.empty() ? "" : ", ") + s;
    return out;
}

std::vector<std::string> texts(const std::vector<double>& numbers) {
    std::vector<std::string> out;
    for (const double n : numbers) out.push_back(number(n));
    return out;
}

/// Checks a field of the solve and returns its largest size.
double checkedSize(const ArrayND& f, const Grid& grid, const std::string& name) {
    if (f.size() != grid.total_points)
        throw std::invalid_argument("makeSolution: " + name + " has " + std::to_string(f.size()) + " values for " +
                                    std::to_string(grid.total_points) + " grid points");
    double size = 0.0;
    for (int i = 0; i < f.size(); ++i) {
        if (!std::isfinite(f[i])) throw SolveError(name + " is not a finite number at grid point " + std::to_string(i));
        size = std::max(size, std::fabs(f[i]));
    }
    return size;
}

/// Calls fn(coordinates) for all grid points, or for not many more than `limit` of them, spread
/// evenly over the grid with its corners among them, and returns how many there were.
template <typename Fn>
int forSomePoints(const Grid& grid, int limit, Fn&& fn) {
    int most = 2;   // points on one axis
    const auto count = [&] {
        double n = 1;
        for (int d = 0; d < grid.dim; ++d) n *= std::min(grid.N[d], most);
        return n;
    };
    while (count() < grid.total_points && count() <= limit) ++most;
    const int total = int(count());
    std::vector<double> x(std::size_t(grid.dim));
    for (int k = 0; k < total; ++k) {
        for (int d = grid.dim - 1, rest = k; d >= 0; --d) {
            const int n = std::min(grid.N[d], most);
            x[std::size_t(d)] = grid.coord(d, int((long long)(rest % n) * (grid.N[d] - 1) / (n - 1)));
            rest /= n;
        }
        fn(x);
    }
    return total;
}

/// The larger change of V from a grid point to its neighbours along an axis.
double largestStep(const double* f, int flat, int i, int n, int stride, bool periodic) {
    double step = 0.0;
    for (const int side : {-1, 1}) {
        const int k = neighbour(flat, i, n, stride, periodic, side);
        if (k >= 0) step = std::max(step, std::fabs(f[k] - f[flat]));
    }
    return step;
}

/// The slope of V that an input should follow. Beside a kink, the central difference is a mixture of both sides, which leads to a place
/// that is good for neither. So at every grid point with a kink along an axis, where the changes to both sides differ by more than a tenth
/// of the steepest one there, it is limited to twice the smaller one of the two, and to 0 if they have different signs.
State slopeAt(const Grid& grid, const ArrayND& field, const State& x) {
    const Neighbours c = locate("V", grid, field, x);
    State p{};
    forEachCorner(c, grid.dim, [&](double w, int flat, const int* idx) {
        Changes to[kMaxDim];
        double steepest = 0.0;
        for (int d = 0; d < grid.dim; ++d) {
            Changes& t = to[d] = changes(field.data(), flat, idx[d], grid.N[d], c.stride[d], isPeriodic(grid, d));
            if (std::isinf(t.below)) t.below = t.above;
            if (std::isinf(t.above)) t.above = t.below;
            steepest = std::max({steepest, std::fabs(t.below), std::fabs(t.above)});
        }
        for (int d = 0; d < grid.dim; ++d) {
            const Changes& t = to[d];
            double change = 0.5 * (t.below + t.above);
            if (std::fabs(t.above - t.below) > 0.1 * steepest) {
                const double most = t.below * t.above > 0 ? 2 * std::min(std::fabs(t.below), std::fabs(t.above)) : 0.0;
                change = std::min(std::max(change, -most), most);
            }
            p[d] += w * change / grid.dx[d];
        }
    });
    return p;
}

/// By how much V can be too large at a grid point because the scheme fills the bottom of a narrow valley. If V is larger two steps away on both
/// sides of an axis, this continues the slopes that it has from there on. 0 if they do not lead below V, and at the end of the grid.
double filled(const double* f, double sign, int flat, int i, int n, int stride, bool periodic) {
    double below = -kInf;
    for (const int side : {-1, 1}) {
        double u[3];
        for (int k = 0; k < 3; ++k) {
            int at = i + side * (k + 2);
            if (periodic) at = (at % n + n) % n;
            else if (at < 0 || at >= n) return 0.0;
            u[k] = sign * f[flat + (at - i) * stride];
        }
        if (!(u[0] > sign * f[flat])) return 0.0;
        const double slope = u[1] - u[0], bend = std::max(u[2] - u[1] - slope, 0.0);
        below = std::max(below, u[0] - 2 * slope + 3 * bend);
    }
    return std::max(sign * f[flat] - below, 0.0);
}

} // namespace

std::shared_ptr<const Game> gameOf(const ValueFunction& answer) {
    if (const auto* solved = dynamic_cast<const GridSolution*>(&answer)) return solved->data().game;
    return std::make_shared<const Game>(answer.problem().model(), answer.problem().goal());
}

Given givenBy(const ValueFunction& answer, const std::vector<std::shared_ptr<const Field::Data>>& tables) {
    const auto* details = dynamic_cast<const Details*>(&answer);
    const Given* const own = details ? details->given() : nullptr;
    return own ? own->with(tables) : Given(answer.problem().model(), tables);
}

Given::Given(const Model& model, const std::vector<std::shared_ptr<const Field::Data>>& t) : tables(t), owned(t.size()) {
    for (const ParameterData& p : model.data().parameters) parameters.push_back(p.value);
    for (const auto& table : tables) fields.push_back(table->values.data());
}

Given Given::with(const std::vector<std::shared_ptr<const Field::Data>>& others) const {
    Given out;
    out.parameters = parameters;
    out.tables = others;
    for (const auto& table : others) {
        const std::size_t k = std::size_t(std::find(tables.begin(), tables.end(), table) - tables.begin());
        const bool known = k < tables.size();
        out.fields.push_back(known ? fields[k] : table->values.data());
        out.owned.push_back(known ? owned[k] : nullptr);
    }
    return out;
}

GridSolution::GridSolution(SolutionData data) : data_(std::move(data)), given_(data_.problem.model(), {}) {
    const auto fail = [](const std::string& message) { throw std::invalid_argument("makeSolution: " + message); };
    const Grid& grid = data_.grid;
    const ModelData& model = data_.problem.model().data();
    if (grid.dim != data_.problem.model().dim())
        fail("the grid has " + std::to_string(grid.dim) + " axes, the model " + std::to_string(model.states.size()) + " states");
    if (!data_.game) data_.game = std::make_shared<Game>(data_.problem.model(), data_.problem.goal());

    if (data_.parameters.size() != model.parameters.size())
        fail(std::to_string(data_.parameters.size()) + " values for " + std::to_string(model.parameters.size()) + " parameters");
    if (data_.fields.size() < game().fields.size())
        fail(std::to_string(data_.fields.size()) + " tables, the rates and limits use " + std::to_string(game().fields.size()));
    sets_ = Tape({data_.problem.set(), data_.problem.obstacle().value_or(1.0)}, game().fields);
    const auto& tables = sets_.fields();
    for (std::size_t k = 0; k < std::min(tables.size(), data_.fields.size()); ++k)
        if (data_.fields[k].size() != tables[k]->values.size())
            fail("the table '" + tables[k]->name + "' has " + std::to_string(data_.fields[k].size()) + " values, not " +
                 std::to_string(tables[k]->values.size()));
    given_ = given_.with(tables);
    given_.parameters = data_.parameters;
    for (std::size_t k = 0; k < std::min(tables.size(), data_.fields.size()); ++k) given_.fields[k] = data_.fields[k].data();

    if (!(data_.horizon >= 0) || !std::isfinite(data_.horizon)) fail("the horizon is " + number(data_.horizon));
    if (!(data_.cut > 0)) fail("V is cut at " + number(data_.cut));
    if (!(data_.steepness > 0)) fail("the obstacle was made " + number(data_.steepness) + " times steeper, which is not above 0");
    if (data_.settled && data_.time_varying) fail("data that change over time cannot settle");
    // V stems from the formula of the set, and has its round-off. It can also grow without limit where the edge of the
    // grid lets a fast system go on, which says nothing about the rest.
    const bool checked = data_.largest >= 0;
    const double size = checked ? data_.largest : checkedSize(data_.values, grid, "V");
    double of_set = 0.0;
    forSomePoints(grid, 500, [&](const std::vector<double>& x) {
        double s[2];
        sets_.evaluate(pointAt(x, 0.0), s);
        if (std::isfinite(s[0])) of_set = std::max(of_set, std::fabs(s[0]));
    });
    round_off_ = roundOff(data_.precision) * std::min(size, of_set);

    if (data_.kept.size() != data_.kept_times.size())
        fail(std::to_string(data_.kept.size()) + " kept values for " + std::to_string(data_.kept_times.size()) + " times");
    for (std::size_t k = 0; k < data_.kept.size(); ++k) {
        const double t = data_.kept_times[k];
        if (!(t >= (k ? data_.kept_times[k - 1] : 0.0)) || !(t <= data_.horizon * (1 + kSameTime)))
            fail("V was kept at " + number(t) + " s, but the times must increase from 0 to the horizon");
        if (!checked) checkedSize(data_.kept[k], grid, "V at " + number(t) + " s to go");
        const bool again = !slices_.empty() && t <= slices_.back().first + kSameTime * data_.horizon;
        if (!again && t < data_.horizon * (1 - kSameTime)) slices_.push_back({t, &data_.kept[k]});
    }
    slices_.push_back({data_.horizon, &data_.values});

    if (arrivalKind() != ArrivalKind::None) {
        if (data_.arrivals.size() != grid.total_points) fail("a reach problem needs the arrival time of every grid point");
        for (int i = 0; i < data_.arrivals.size() && !checked; ++i)
            if (!(data_.arrivals[i] >= 0)) throw SolveError("the arrival time is not a number at grid point " + std::to_string(i));
    }
    for (int d = grid.dim - 1, s = 1; d >= 0; s *= grid.N[d--]) stride_[d] = s;
}

/// changeAtEdge() of V with the least time to go. 0 with TravelTime, which does not need it.
double GridSolution::cellAtEdge() const {
    std::call_once(looked_at_edge_, [&] {
        if (arrivalKind() != ArrivalKind::TravelTime) cell_at_edge_ = changeAtEdge(*slices_.front().second);
    });
    return cell_at_edge_;
}

/// The change of V from one grid point to the next, along the axis where it is largest, at the edge of the
/// set {V <= 0}. Far away, a formula like x^2 - r^2 is much steeper, and a set of several parts can be steep at
/// some of them, so this is the least that occurs. 0 without an edge on the grid.
double GridSolution::changeAtEdge(const ArrayND& values) const {
    const Grid& g = grid();
    const double* f = values.data();
    // Some thousand places are enough. To find them soon on a large grid, take its parts in an order that jumps about.
    const int size = values.size(), length = 256, parts = (size - 1) / length + 1;
    int jump = int(0.618 * parts);
    while (std::gcd(jump, parts) > 1) ++jump;
    double least = kInf;
    int seen = 0;
    for (int n = 0, part = 0; n < parts && seen < 5000; ++n, part = int((part + (long long)jump) % parts))
        for (int d = 0; d < g.dim; ++d) {
            const int begin = part * length, next = stride_[d], end = begin + std::min(length, size - next - begin);
            int crossings = 0;   // the compiler can count several at once
            for (int i = begin; i < end; ++i) crossings += (f[i] <= 0) != (f[i + next] <= 0);
            for (int i = begin; crossings > 0; ++i) {
                if ((f[i] <= 0) == (f[i + next] <= 0)) continue;
                --crossings;
                int idx[kMaxDim];
                g.unflatIndex(i, idx);
                if (idx[d] == g.N[d] - 1) continue;   // the next value belongs to another line
                double change = 0.0;
                for (int e = 0; e < g.dim; ++e)
                    change = std::max(change, largestStep(f, i, idx[e], g.N[e], stride_[e], isPeriodic(g, e)));
                least = std::min(least, change);
                ++seen;
            }
        }
    return std::isinf(least) ? 0.0 : least;
}

double GridSolution::horizon() const { return data_.settled ? kInf : data_.horizon; }

State GridSolution::checked(const std::vector<double>& x, const char* what) const {
    if (x.size() != std::size_t(grid().dim))
        throw std::invalid_argument(std::string(what) + ": a state of this problem has " + std::to_string(grid().dim) + " entries (" +
                                    list(problem().model().stateNames()) + "), this one has " + std::to_string(x.size()));
    State out{};
    std::copy(x.begin(), x.end(), out.begin());
    return out;
}

State GridSolution::onGrid(const std::vector<double>& x, const char* what) const {
    const State at = checked(x, what);
    for (int d = 0; d < grid().dim; ++d)
        if (!covers(grid(), d, at[d]))
            throw std::out_of_range(std::string(what) + ": " + problem().model().stateNames()[d] + " = " + number(at[d]) +
                                    " is outside the grid, which covers " + number(grid().min[d]) + " to " +
                                    number(grid().max[d]) + "; ask verdict() first, or solve on a larger grid");
    return at;
}

// ---- values and verdicts -------------------------------------------------------

Bounds GridSolution::value(const std::vector<double>& x) const {
    const State at = checked(x, "value()");
    if (!contains(grid(), at)) return {};
    const double v = valueAt(grid(), values(), at);
    Bounds b{v, v};
    // The cut came from a solve in single precision, perhaps.
    const double cut = data_.cut * (1 - 1e-6);
    forEachCorner(locate("value()", grid(), values(), at), grid().dim, [&](double w, int flat, const int*) {
        if (w <= kNegligibleWeight) return;
        if (values()[flat] >= cut) b.upper = kInf;
        if (values()[flat] <= -cut) b.lower = -kInf;
    });
    if (problem().obstacle()) {
        const double unscaled = v / data_.steepness;
        b.lower = std::min(b.lower, unscaled);
        b.upper = std::max(b.upper, unscaled);
    }
    return b;
}

GridSolution::Span GridSolution::span(int axis, double lo, double hi) const {
    const int n = grid().N[axis];
    const double from = inCells(grid(), axis, lo);
    if (isPeriodic(grid(), axis)) {
        const double to = from + std::min((hi - lo) / grid().dx[axis], double(n));
        return {int(from), int(to), from, to};
    }
    const double to = inCells(grid(), axis, hi);
    return {std::min(int(from), n - 2), std::min(int(to), n - 2), from, to};
}

/// V cut to +-cut is the exact value for the set cut in the same way, so the cut needs no
/// attention here: with a larger margin nothing is decided.
Verdict GridSolution::verdictInCell(const Spans& spans, const int* cell, double margin) const {
    const Grid& g = grid();
    const double* f = values().data();
    const int corners = 1 << g.dim;
    double v[1 << kMaxDim], step[kMaxDim] = {}, doubt = 0.0;   // more about what counts as good
    const double good = problem().goal() == Goal::Avoid ? 1.0 : -1.0;
    int end[kMaxDim][2];
    for (int d = 0; d < g.dim; ++d) {
        end[d][0] = cell[d] % g.N[d];
        end[d][1] = (end[d][0] + 1) % g.N[d];
    }
    for (int k = 0; k < corners; ++k) {
        int flat = 0;
        for (int d = 0; d < g.dim; ++d) flat += end[d][k >> d & 1] * stride_[d];
        v[k] = f[flat];
        if (margin >= 0) continue;
        for (int d = 0; d < g.dim; ++d) {
            const int i = end[d][k >> d & 1];
            step[d] = std::max(step[d], largestStep(f, flat, i, g.N[d], stride_[d], isPeriodic(g, d)));
            doubt = std::max(doubt, filled(f, good, flat, i, g.N[d], stride_[d], isPeriodic(g, d)));
        }
    }
    double promise = margin;   // what Guaranteed needs, and `margin` what NotGuaranteed does
    if (margin < 0) {
        double sum = 0.0;
        for (int d = 0; d < g.dim; ++d) sum += square(step[d]);
        margin = 0.5 * std::sqrt(sum) + round_off_;
        promise = std::max(margin + doubt, data_.least_margin);
        margin = std::max(margin, data_.least_doubt);
    }
    // Along every axis the interpolated V is linear, so over the part of the cell that belongs to
    // the box it is largest and smallest at corners of that part. Move the values there.
    for (int d = 0; d < g.dim; ++d) {
        const double a = std::min(std::max(spans[d].from - cell[d], 0.0), 1.0), b = std::min(std::max(spans[d].to - cell[d], 0.0), 1.0);
        for (int k = 0; k < corners; ++k) {
            if (k >> d & 1) continue;
            const double low = v[k], high = v[k | 1 << d];
            v[k] = (1 - a) * low + a * high;
            v[k | 1 << d] = (1 - b) * low + b * high;
        }
    }
    if (problem().goal() == Goal::Avoid) {   // V <= 0 is unsafe
        const double worst = *std::min_element(v, v + corners);
        return worst > promise ? Verdict::Guaranteed : worst <= -margin ? Verdict::NotGuaranteed : Verdict::Undecided;
    }
    const double worst = *std::max_element(v, v + corners);
    return worst <= -promise ? Verdict::Guaranteed : worst > margin ? Verdict::NotGuaranteed : Verdict::Undecided;
}

Verdict GridSolution::verdictOver(const Spans& spans, double margin) const {
    if (problem().goal() == Goal::Worst)
        throw std::logic_error("verdict(): the largest error is a number without a limit; compare value(x).upper with your "
                               "limit, or ask stay(model, error - limit)");
    if (std::isnan(margin)) throw std::invalid_argument("verdict(): the margin is not a number");
    Verdict verdict = Verdict::Guaranteed;
    int cell[kMaxDim];
    for (int d = 0; d < grid().dim; ++d) cell[d] = spans[d].first;
    while (true) {
        const Verdict here = verdictInCell(spans, cell, margin);
        if (here == Verdict::NotGuaranteed) return here;
        if (here == Verdict::Undecided) verdict = here;
        int d = 0;
        for (; d < grid().dim; ++d) {
            if (++cell[d] <= spans[d].last) break;
            cell[d] = spans[d].first;
        }
        if (d == grid().dim) return verdict;
    }
}

Verdict GridSolution::verdict(const std::vector<double>& x, double margin) const {
    const State at = checked(x, "verdict()");
    if (!contains(grid(), at)) return Verdict::OutsideGrid;
    Spans spans{};
    for (int d = 0; d < grid().dim; ++d) spans[d] = span(d, at[d], at[d]);
    return verdictOver(spans, margin);
}

Verdict GridSolution::verdictOverBox(const std::vector<double>& lo, const std::vector<double>& hi, double margin) const {
    const State from = checked(lo, "verdictOverBox()"), to = checked(hi, "verdictOverBox()");
    Spans spans{};
    bool inside = true;
    for (int d = 0; d < grid().dim; ++d) {
        const bool periodic = isPeriodic(grid(), d);
        if (from[d] > to[d])
            throw std::invalid_argument("verdictOverBox(): " + problem().model().stateNames()[d] + " goes from " + number(from[d]) +
                                        " to " + number(to[d]) + "; the lower end comes first" +
                                        (periodic ? ", so add 2 pi to the upper end of an interval that contains the seam" : ""));
        if (std::isnan(from[d]) || std::isnan(to[d]) || (periodic && !std::isfinite(to[d] - from[d]))) return Verdict::OutsideGrid;
        double a = from[d], b = to[d];
        if (!periodic) {
            inside = inside && covers(grid(), d, a) && covers(grid(), d, b);
            a = std::max(a, grid().min[d]);
            b = std::min(b, grid().max[d]);
            if (a > b && !inside) return Verdict::OutsideGrid;   // all of the box
        }
        spans[d] = span(d, a, b);
    }
    const Verdict verdict = verdictOver(spans, margin);
    return inside || verdict == Verdict::NotGuaranteed ? verdict : Verdict::OutsideGrid;
}

// ---- slopes and inputs ---------------------------------------------------------

std::vector<double> GridSolution::gradient(const std::vector<double>& x) const {
    const State p = gradientAt(grid(), values(), onGrid(x, "gradient()"));
    return {p.begin(), p.begin() + grid().dim};
}

std::vector<double> GridSolution::slopeToFollow(const std::vector<double>& x) const {
    const State p = slopeAt(grid(), values(), onGrid(x, "gradient()"));
    return {p.begin(), p.begin() + grid().dim};
}

const ArrayND* GridSolution::valuesAt(double remaining, const State& x) const {
    const double same = kSameTime * data_.horizon;
    const auto next = std::find_if(slices_.begin(), slices_.end(), [&](const auto& s) { return s.first >= remaining - same; });
    if (next == slices_.end()) return nullptr;
    if (next->first <= remaining + same) return next->second;
    if (next == slices_.begin()) return nullptr;
    const ArrayND *more = next->second, *less = (next - 1)->second;
    const bool more_is_smaller = valueAt(grid(), *more, x) <= valueAt(grid(), *less, x);
    return more_is_smaller == (problem().goal() == Goal::Avoid) ? more : less;
}

std::vector<double> GridSolution::times() const {
    std::vector<double> out;
    for (const auto& s : slices_) out.push_back(s.first);
    return out;
}

Details::Moment GridSolution::moment(const std::vector<double>& x, double remaining) const {
    const State at = onGrid(x, "V");
    const double same = kSameTime * data_.horizon;
    auto after = std::find_if(slices_.begin(), slices_.end(), [&](const auto& s) { return s.first >= remaining - same; });
    if (slices_.size() < 2 || after == slices_.end() || !(remaining >= slices_.front().first - same))
        throw std::logic_error("V is known with " + list(texts(times())) + " s to go, but not with " + number(remaining) +
                               " s; put times on both sides of it into SolverOptions::keep");
    if (after == slices_.begin()) ++after;   // at a kept time, what counts is the change until the one before
    const auto before = after - 1;
    const double gap = after->first - before->first, share = (remaining - before->first) / gap;
    const double less = valueAt(grid(), *before->second, at), more = valueAt(grid(), *after->second, at);
    const State p = slopeAt(grid(), *before->second, at), q = slopeAt(grid(), *after->second, at);
    Moment out{less + share * (more - less), {}, (more - less) / gap};
    for (int d = 0; d < grid().dim; ++d) out.slope.push_back(p[d] + share * (q[d] - p[d]));
    return out;
}

/// Leaves out one kept time after the other and compares V there with what its neighbours say. For a smooth V that is four
/// times the error with all of them, and where V has a kink in time it can be as large as the error.
double GridSolution::errorBetweenTimes(double height) const {
    if (slices_.size() < 3) return kInf;
    double worst = 0.0;
    for (std::size_t k = 1; k + 1 < slices_.size(); ++k) {
        const auto &before = slices_[k - 1], &here = slices_[k], &after = slices_[k + 1];
        const double share = (here.first - before.first) / (after.first - before.first);
        const double *a = before.second->data(), *b = here.second->data(), *c = after.second->data();
        for (int i = 0; i < here.second->size(); ++i) {
            const auto range = std::minmax({a[i], b[i], c[i]});
            if (range.first <= height && range.second >= -height) worst = std::max(worst, std::fabs(a[i] + share * (c[i] - a[i]) - b[i]));
        }
    }
    return worst;
}

double GridSolution::cellOfValue(const std::vector<double>& x) const {
    const State at = checked(x, "cellOfValue()");
    if (!contains(grid(), at)) return 0.0;
    double squares = 0.0;
    for (int d = 0; d < grid().dim; ++d) {
        double step = 0.0;
        forEachCorner(locate("cellOfValue()", grid(), values(), at), grid().dim, [&](double, int flat, const int* idx) {
            step = std::max(step, largestStep(values().data(), flat, idx[d], grid().N[d], stride_[d], isPeriodic(grid(), d)));
        });
        squares += square(step);
    }
    return std::sqrt(squares);
}

Details::OfSets GridSolution::cellOfSets(const std::vector<double>& x, double time) const {
    if (!contains(grid(), checked(x, "cellOfSets()"))) return {0.0, 0.0};
    std::vector<double> z = x;
    double here[2], there[2], squares[2] = {};
    sets_.evaluate(pointAt(x, time), here);
    for (int d = 0; d < grid().dim; ++d) {
        double step[2] = {};
        for (const int side : {-1, 1}) {
            z[std::size_t(d)] = x[std::size_t(d)] + side * grid().dx[d];
            sets_.evaluate(pointAt(z, time), there);
            for (const int k : {0, 1})   // a formula may end at the edge of the grid
                if (std::isfinite(there[k] - here[k])) step[k] = std::max(step[k], std::fabs(there[k] - here[k]));
        }
        z[std::size_t(d)] = x[std::size_t(d)];
        for (const int k : {0, 1}) squares[k] += square(step[k]);
    }
    return {std::sqrt(squares[0]), std::sqrt(squares[1])};
}

/// The arrival time and its slope from the grid points around a state that are reached. The
/// others, such as those in an obstacle, would make both infinite.
GridSolution::Reached GridSolution::reachedAround(const State& x) const {
    const Grid& g = grid();
    const double* f = arrivals().data();
    const Neighbours c = locate("arrival()", g, arrivals(), x);
    Reached r{};
    double weight = 0.0;
    forEachCorner(c, g.dim, [&](double w, int flat, const int* idx) {
        if (std::isinf(f[flat])) return;
        double time = f[flat];
        for (int d = 0; d < g.dim; ++d) {
            double p = slope(f, flat, idx[d], g.N[d], c.stride[d], isPeriodic(g, d), g.dx[d]);
            if (std::isnan(p)) p = 0.0;   // no neighbour along this axis is reached
            r.slope[d] += w * p;
            time += p * g.dx[d] * (c.weight[d] - (idx[d] == c.upper[d]));
        }
        weight += w;
        r.time += w * time;
    });
    r.time = weight > 0 ? std::max(r.time / weight, 0.0) : kInf;
    if (weight > 0)
        for (double& p : r.slope) p /= weight;
    return r;
}

/// True if the inputs of the control in a policy would bring V above 0 before the state has crossed
/// a cell, while the disturbance does its worst. The fastest way often runs along the edge of the
/// states that arrive at all, and beyond that edge nothing leads back.
bool GridSolution::leavesReached(const std::vector<double>& x, double v, const Policy& by_value, const Policy& control) const {
    double most = v;
    for (int d = 0; d < grid().dim; ++d) most += std::fabs(by_value.slope[d]) * grid().dx[d];
    if (most <= 0) return false;
    const Point at = pointAt(x, 0.0);
    const std::vector<double> rates = game().rates(at, control.inputs(game(), at, x.size()).control,
                                                   game().bestInputs(at, by_value.slope.data(), by_value.noise.data()).disturbance);
    double rise = 0.0, cells = 0.0;   // per second
    for (int d = 0; d < grid().dim; ++d) {
        rise += by_value.slope[d] * rates[d];
        cells = std::max(cells, std::fabs(rates[d]) / grid().dx[d]);
    }
    return v * cells + rise > 0;
}

/// Straight ahead of an obstacle it is as good to pass on the left as on the right, but not to go on. The slopes
/// of both sides cancel there, so that they do not choose an input. For each input of a player without
/// a preference, this looks a cell to either side along its effect. If that helps, the slope there counts.
///
/// Beside a valley of V, where two ways to go on are equally good, the slopes of both sides mix, and the steeper one chooses the
/// input, also on the other side. So with `valleys`, this looks at the slopes a cell to either side also for inputs that have a
/// preference. One that leads elsewhere counts if V is better after a cell on that way, whatever the disturbance does.
template <typename Value, typename Slope>
Policy GridSolution::besideKinks(const State& x, const Policy& here, Player player, bool valleys, Value&& value, Slope&& slope) const {
    const std::size_t n = std::size_t(grid().dim);
    const std::vector<double> state(x.begin(), x.begin() + grid().dim);
    const Point now = pointAt(state, here.time);
    const std::vector<double> inputs = game().inputsAt(now);
    const double* next = inputs.data();
    /// The value a cell further on, where the control follows one slope, and the disturbance that of two slopes that is worse for it. If it
    /// may stop on the way, the place where this crosses the next grid points counts too, if it is better.
    const auto ahead = [&](const BestInputs& control, const BestInputs& one, const BestInputs& two, int sign, bool stops) {
        double least = kInf;
        for (const BestInputs* other : {&one, &two}) {
            const std::vector<double> rates = game().rates(now, control.control, other->disturbance);
            double cells = 0.0, crossing = 0.0;   // the part of the way after which it crosses them
            for (std::size_t d = 0; d < n; ++d) {
                if (!(std::fabs(rates[d]) / grid().dx[d] > cells)) continue;
                cells = std::fabs(rates[d]) / grid().dx[d];
                const double at_axis = inCells(grid(), int(d), x[d]), above = at_axis - std::floor(at_axis);
                crossing = rates[d] > 0 ? 1 - above : above;
            }
            double best = -kInf;
            for (const double part : {stops ? crossing : 1.0, 1.0}) {
                State z = x;
                for (std::size_t d = 0; d < n && cells > 0; ++d) z[d] += part * rates[d] / cells;
                if (contains(grid(), z)) best = std::max(best, sign * value(z));
            }
            least = std::min(least, best);
        }
        return least;
    };
    double steepest = 0.0;   // change over a cell
    for (std::size_t d = 0; d < here.slope.size(); ++d) steepest = std::max(steepest, std::fabs(here.slope[d]) * grid().dx[d]);
    Policy out = here;
    State at = x;
    for (const Game::Block& b : game().blocks) {
        const std::size_t m = std::size_t(b.size);
        const double radius = next[1], *gain = next + 2;
        next = gain + n * m;
        if (b.owner != player || !(radius > 0)) continue;
        const auto pull = [&](const Policy& p) { return Game::pull(gain, n, m, p.slope.data(), p.noise.data()); };
        const Game::Pull mine = here.slope.empty() ? Game::Pull{{}, 0.0, false} : pull(here);
        if (mine.clear && !valleys) continue;
        if (player == Player::Control && !here.rest_slope.empty() && (!mine.clear || radius * mine.length < here.least)) continue;
        const double from = mine.clear ? NAN : value(at);
        if (std::isinf(from)) continue;   // the target is out of reach
        double most = 0.02 * steepest;   // less than a part of the steepest change is noise
        State best = at;
        for (std::size_t j = 0; j < m; ++j) {
            double cells = 0.0;
            for (std::size_t d = 0; d < n; ++d) cells = std::max(cells, std::fabs(gain[d * m + j]) / grid().dx[d]);
            if (!(cells > 0)) continue;
            for (const int side : {1, -1}) {
                const auto beside = [&](int steps) {
                    State z = at;
                    for (std::size_t d = 0; d < n; ++d) z[d] += side * steps * gain[d * m + j] / cells;
                    return z;
                };
                const State there = beside(1), further = beside(3);
                if (!contains(grid(), there)) continue;
                double gained = 0.0;
                if (!mine.clear) {
                    gained = b.sign * (value(there) - from);
                    if (!(gained > most)) continue;
                    // A bend, not a kink, gains nine times as much over three cells.
                    if (contains(grid(), further) && b.sign * (value(further) - from) > 6 * gained) continue;
                }
                const Policy p = slope(there);
                if (p.slope.empty()) continue;
                const Game::Pull its = pull(p);
                if (!its.clear) continue;
                if (mine.clear) {
                    double along = 0.0;
                    for (std::size_t i = 0; i < m; ++i) along += mine.direction[i] * its.direction[i];
                    if (along > 0) continue;   // mostly the same way
                    const BestInputs one = here.inputs(game(), now, n), two = p.inputs(game(), now, n);
                    gained = ahead(two, one, two, b.sign, false) - ahead(one, one, two, b.sign, true);
                    if (!(gained > most) || std::isinf(gained)) continue;
                } else {
                    out.mixed_slope = here.slope.empty() ? std::vector<double>(n) : here.slope;
                    out.mixed_noise = here.slope.empty() ? std::vector<double>(n) : here.noise;
                    best = there;
                }
                most = gained;
                out.slope = p.slope;
                out.noise = p.noise;
            }
        }
        at = best;
    }
    return out;
}

Policy GridSolution::policy(const std::vector<double>& x, double remaining) const {
    const State at = onGrid(x, "inputs()");
    if (std::isnan(remaining)) throw std::invalid_argument("inputs(): the remaining time is not a number");
    const auto refuse = [&](const std::string& why) {
        throw std::logic_error("inputs(): this answer is for " + number(data_.horizon) + " s and has not settled, " + why);
    };
    remaining = withoutRoundOff(remaining, data_.horizon);
    if (!data_.settled && remaining > data_.horizon * (1 + kSameTime))
        refuse("but " + number(remaining) + " s remain; solve for a longer time");

    const ArrayND* v = &values();
    double time = 0.0;
    if (arrivalKind() != ArrivalKind::TravelTime) {
        const ArrayND* kept = remaining >= 0 ? valuesAt(remaining, at) : nullptr;
        if (kept) {
            v = kept;
            time = std::max(data_.horizon - remaining, 0.0);
        } else if (!data_.settled && remaining < 0) {
            refuse(std::string("so the best input depends on the time that is left. Say how much that is, and keep V at such times with "
                               "SolverOptions::keep") + (data_.time_varying ? "" : ", or use solveUntilSettled() with a limit that is long enough"));
        } else if (!data_.settled) {
            throw std::logic_error("inputs(): V is known with " + list(texts(times())) + " s to go, but not around " + number(remaining) +
                                   " s; put more times into SolverOptions::keep");
        }
    }

    // Follows the slope p of values of this size, or nothing if they change by no more than `least` per cell.
    const auto follow = [&](const State& p, double size, double least) {
        Policy out;
        out.time = time;
        bool flat = true;
        for (int d = 0; d < grid().dim; ++d) flat = flat && std::fabs(p[d]) * grid().dx[d] <= least;
        if (flat) return out;
        out.slope.assign(p.begin(), p.begin() + grid().dim);
        for (int d = 0; d < grid().dim; ++d)
            out.noise.push_back(kSlopeError * std::fabs(p[d]) + roundOff(data_.precision) * size / grid().dx[d]);
        return out;
    };
    const auto value = [&](const State& z) { return valueAt(grid(), *v, z); };
    // In a reach problem V rises much faster into an obstacle than before it, and the flatter side would not show the obstacle.
    const auto byValue = [&](const State& z) {
        return follow(problem().goal() == Goal::Reach ? gradientAt(grid(), *v, z) : slopeAt(grid(), *v, z), std::fabs(value(z)), kFlat * cellAtEdge());
    };
    const auto byArrival = [&](const State& z) { return follow(reachedAround(z).slope, data_.horizon, 0.0); };
    // Where the control chooses a side, the disturbance works against it there. Otherwise it can choose one of its own.
    const auto followBoth = [&](const Policy& p, bool valleys, const auto& its_value, const auto& its_slope) {
        Policy out = besideKinks(at, p, Player::Control, valleys, its_value, its_slope);
        if (!out.mixed_slope.empty()) return out;
        const Policy other = besideKinks(at, out, Player::Disturbance, false, its_value, its_slope);
        if (other.mixed_slope.empty()) return out;
        out.other_slope = other.slope;
        out.other_noise = other.noise;
        out.mixed_slope = other.mixed_slope;
        out.mixed_noise = other.mixed_noise;
        return out;
    };
    const auto followValue = [&](const Policy& p) { return followBoth(p, true, value, byValue); };
    const auto followArrival = [&](const Policy& p) {
        Policy out = followBoth(p, false, [&](const State& z) { return reachedAround(z).time; }, byArrival);
        if (out.slope.empty()) return out;
        // One second takes one second off the arrival time. Where the slope does not say so, it is a mixture of ways that do not
        // fit together, as beside a jump, and its inputs can hold the state there.
        const Point here = pointAt(x, time);
        const BestInputs best = out.inputs(game(), here, x.size());
        const std::vector<double> rates = game().rates(here, best.control, best.disturbance);
        out.stuck = std::inner_product(rates.begin(), rates.end(), out.slope.begin(), 0.0) > -0.5;
        return out;
    };

    const double height = value(at);
    const Policy by_value = byValue(at);
    if (arrivalKind() == ArrivalKind::None) return followValue(by_value);
    // With time to spare every input keeps the promise as long as V is flat, but only the arrival time leads on.
    if (arrivalKind() == ArrivalKind::LatestDeparture && !by_value.slope.empty()) return followValue(by_value);
    const Policy by_arrival = byArrival(at);
    if (by_value.slope.empty()) return followArrival(by_arrival);
    // A state that slipped off the reached ones finds the way back by V.
    if (by_arrival.slope.empty() && verdict(x, -1.0) == Verdict::Undecided) return followValue(by_value);
    if (by_arrival.slope.empty() || !leavesReached(x, height, by_value, by_arrival)) return followArrival(by_arrival);
    // V guards the edge, with as few inputs as it takes, those first that change it most. The others follow the arrival time, or the state
    // would stay beside an obstacle, where V says little about them.
    Policy guard = by_value;
    guard.rest_slope = by_arrival.slope;
    guard.rest_noise = by_arrival.noise;
    const std::vector<double> inputs = game().inputsAt(pointAt(x, time));
    std::vector<double> effects;
    const double* next = inputs.data();
    for (const Game::Block& b : game().blocks) {
        const std::size_t m = std::size_t(b.size);
        if (b.owner == Player::Control) effects.push_back(next[1] * Game::pull(next + 2, x.size(), m, by_value.slope.data(), by_value.noise.data()).length);
        next += 2 + x.size() * m;
    }
    std::sort(effects.rbegin(), effects.rend());
    for (const double effect : effects) {
        guard.least = effect * (1 - 1e-9);   // the game of an answer that was found with fewer states has another round-off
        if (!leavesReached(x, height, by_value, guard)) break;
    }
    return followValue(guard);
}

BestInputs GridSolution::inputs(const std::vector<double>& x, double remaining) const {
    const Policy p = policy(x, remaining);
    return p.inputs(game(), pointAt(x, p.time), x.size());
}

ArrivalKind GridSolution::arrivalKind() const {
    if (problem().goal() != Goal::Reach || problem().endOnly()) return ArrivalKind::None;
    return data_.time_varying ? ArrivalKind::LatestDeparture : ArrivalKind::TravelTime;
}

double GridSolution::arrival(const std::vector<double>& x) const {
    if (arrivalKind() == ArrivalKind::None)
        throw std::logic_error("arrival(): only a reach problem whose target counts on the way has an arrival time; see arrivalKind()");
    const State at = checked(x, "arrival()");
    if (!contains(grid(), at)) return kInf;
    // Beside an obstacle or at the edge of the reached states, V decides whether this one is reached.
    const double time = valueAt(grid(), arrivals(), at);
    return std::isinf(time) && valueAt(grid(), values(), at) <= 0 ? reachedAround(at).time : time;
}

// ---- the report ----------------------------------------------------------------

/// Whether the sets have decided about a state, so that it does not matter where it goes from there.
bool GridSolution::isOver(const Box& box) const {
    Range set[2];
    sets_.range(box, set);
    if (problem().obstacle() && set[1].hi <= 0) return true;
    if (problem().endOnly() || problem().goal() == Goal::Worst) return false;
    return problem().goal() == Goal::Stay ? set[0].lo > 0 : set[0].hi <= 0;
}

/// Whether one scalar input drives this state and no other, as Model::saturate() needs it.
bool GridSolution::hasOwnInput(std::size_t state) const {
    const auto isZero = [](const Expr& e) { return e.isConstant() && e.constant() == 0; };
    int own = 0, others = 0;
    for (const Game::Term& t : game().terms) {
        const std::size_t m = std::size_t(t.size);
        const auto moves = [&](std::size_t d) { return !std::all_of(t.gain.begin() + std::ptrdiff_t(d * m), t.gain.begin() + std::ptrdiff_t((d + 1) * m), isZero); };
        if (!moves(state)) continue;
        bool alone = m == 1 && t.blocks.size() == 1;
        for (std::size_t d = 0; d < game().drift.size(); ++d) alone = alone && (d == state || !moves(d));
        ++(alone ? own : others);
    }
    return own == 1 && others == 0;
}

/// The axes along which V goes from one cut to the other within about four grid steps, at more than a tenth of the places
/// where its edge crosses the axis. The scheme knows too little about the slope of V there to find the edge between two points.
std::vector<std::string> GridSolution::steepAxes() const {
    const Grid& g = grid();
    const double* f = values().data();
    std::vector<std::string> out;
    for (int d = 0; d < g.dim; ++d) {
        const int next = stride_[d];
        long long crossings = 0, steep = 0;
        for (int i = 0; i + next < g.total_points; ++i) {
            const int k = i / next % g.N[d];
            if ((f[i] <= 0) == (f[i + next] <= 0) || k == g.N[d] - 1) continue;
            const int before = k > 0, after = 1 + (k < g.N[d] - 2);
            ++crossings;
            steep += std::fabs(f[i + after * next] - f[i - before * next]) > 0.5 * (before + after) * data_.cut;
        }
        if (10 * steep > crossings) out.push_back(problem().model().stateNames()[std::size_t(d)]);
    }
    return out;
}

/// The tables that end before the horizon does. Field goes on with the value at the end, which is seldom right for a forecast.
std::string GridSolution::aboutShortTables() const {
    std::vector<Expr> formulas = game().drift;
    for (const Game::Block& b : game().blocks) {
        formulas.insert(formulas.end(), {b.centre, b.radius});
        formulas.insert(formulas.end(), b.gain.begin(), b.gain.end());
    }
    formulas.push_back(problem().set());
    formulas.push_back(problem().obstacle().value_or(0.0));
    constexpr int kParts = 1000;   // of the horizon
    std::map<std::string, std::pair<int, int>> beyond;   // the first of them that a table does not cover, and how many there are
    for (const Expr& f : formulas)
        forEachNode(f, [&](const Node& n) {
            for (std::size_t k = 0; n.op == Op::Lookup && k < n.args.size(); ++k) {
                const Field::Axis& axis = n.field->axes[k];
                if (!n.args[k].node()->dependence.time || n.args[k].node()->dependence.states || axis.periodic) continue;
                const Tape position({n.args[k]}, sets_.fields());
                int first = 0, count = 0;
                for (int i = kParts - 1; i >= 0; --i) {
                    double at;
                    position.evaluate(given_.pointAt(nullptr, data_.horizon * (i + 0.5) / kParts), &at);
                    if (!(at < axis.min || at > axis.max)) continue;
                    first = i;
                    ++count;
                }
                std::pair<int, int>& known = beyond[n.field->name];
                if (count > known.second) known = {first, count};
            }
        });
    std::string out;
    for (const auto& [name, parts] : beyond)
        if (parts.second > 0)
            out += "The table '" + name + "' does not cover the whole horizon: from t = " + number(data_.horizon * parts.first / kParts, 3) + " on, the value at its end was used for " +
                   number(data_.horizon * parts.second / kParts, 3) + " s.\n";
    return out;
}

std::string GridSolution::report() const {
    const Grid& g = grid();
    const std::vector<std::string>& names = problem().model().stateNames();
    const std::size_t dim = std::size_t(g.dim);
    const std::string time = brief(data_.horizon) + " s";

    const std::string question = problem().describe();
    std::string out = question.substr(0, question.find("\n\n")) + "\n";
    std::vector<std::string> given;
    for (const ParameterData& p : problem().model().data().parameters)
        given.push_back(p.name + " = " + number(data_.parameters[given.size()]));
    if (!given.empty()) out += "With " + list(given) + ".\n";
    if (data_.settled) out += "Settled after " + time + ": the answer holds without a time limit.\n";
    else out += "Solved for " + time + ", not settled: the answer holds for that time only.\n";
    if (data_.time_varying)
        out += std::string("The formulas change over time: ") + (arrivalKind() == ArrivalKind::LatestDeparture ? "an arrival time is how long before the end one has to leave at the latest" : "the answer is for a start at t = 0") +
               ".\n" + aboutShortTables();
    if (!data_.settled && arrivalKind() != ArrivalKind::TravelTime) {
        double gap = 0.0, last = 0.0;
        for (const auto& s : slices_) {
            gap = std::max(gap, s.first - last);
            last = s.first;
        }
        out += "The best inputs depend on the time that is left. V was kept at " + std::to_string(data_.kept.size()) +
               " times, which leaves gaps of up to " + brief(gap) + " s.\n";
    }

    // The speeds outwards, and what limits the time step, at a part of the points if there are many. A
    // rate can peak for a short time, so the time counts in intervals.
    std::vector<Expr> formulas = game().drift;
    Algebra algebra;
    for (std::size_t d = 0; d < dim; ++d)   // what the inputs add
        formulas.push_back(algebra.simplify(game().bounds[d] - abs(game().drift[d])));
    const Tape speeds(formulas, game().fields);
    std::vector<double> lower(dim), upper(dim), cells(dim), slowest(dim);   // the last two in grid steps
    std::vector<char> below(dim), above(dim);   // states leave the grid at these ends
    std::vector<Range> state(dim), v(2 * dim);
    Box box = given_.boxOf(state.data());
    double sum_of_slowest = 0.0;
    const int intervals = data_.time_varying ? 20 : 1;
    forSomePoints(g, 100000 / intervals, [&](const std::vector<double>& x) {
        std::copy(x.begin(), x.end(), state.begin());
        for (int k = 0; k < intervals; ++k) {
            box.t = {data_.horizon * k / intervals, data_.horizon * (k + 1) / intervals};
            speeds.range(box, v.data());
            const bool over = isOver(box);
            double sum = 0.0;
            for (std::size_t d = 0; d < dim; ++d) {
                const double down = v[dim + d].hi - v[d].lo, up = v[dim + d].hi + v[d].hi;
                lower[d] = std::max(lower[d], down);
                upper[d] = std::max(upper[d], up);
                if (!over && down > 0 && x[d] == g.min[d]) below[d] = 1;
                if (!over && up > 0 && x[d] == g.coord(int(d), g.N[d] - 1)) above[d] = 1;
                cells[d] = std::max(down, up) / g.dx[d];
                sum += cells[d];
            }
            if (!(sum > sum_of_slowest)) continue;
            sum_of_slowest = sum;
            slowest = cells;
        }
    });
    for (const Game::Saturation& s : game().saturations) below[std::size_t(s.state)] = above[std::size_t(s.state)] = 0;
    std::vector<std::string> exits, limited, coarse;
    for (std::size_t d = 0; d < dim; ++d) {
        if (!below[d] || isPeriodic(g, int(d))) lower[d] = 0.0;
        if (!above[d] || isPeriodic(g, int(d))) upper[d] = 0.0;
        const double fastest = std::max(lower[d], upper[d]);
        if (fastest > 0) exits.push_back("'" + names[d] + "' (up to " + brief(fastest) + " per second)");
        if (fastest > 0 && hasOwnInput(d)) limited.push_back(names[d]);
        if (g.N[d] < 15) coarse.push_back("'" + names[d] + "' (" + std::to_string(g.N[d]) + ")");
    }

    int verdicts[4] = {}, near_edge = 0;
    const bool sets = problem().goal() != Goal::Worst;
    const int seen = forSomePoints(g, 100000, [&](const std::vector<double>& x) {
        if (sets) ++verdicts[int(verdict(x, -1.0))];
        bool near = false;
        for (std::size_t d = 0; d < dim; ++d)
            near = near || (lower[d] > 0 && x[d] - g.min[d] <= lower[d] * data_.horizon) ||
                   (upper[d] > 0 && g.max[d] - x[d] <= upper[d] * data_.horizon);
        near_edge += near;
    });
    if (sets) {
        const auto share = [&](Verdict which) { return percent(double(verdicts[int(which)]) / seen); };
        out += share(Verdict::Guaranteed) + " of the grid points are guaranteed, " + share(Verdict::NotGuaranteed) + " not guaranteed, " +
               share(Verdict::Undecided) + " too close to call.\n";
    } else {
        const auto ends = std::minmax_element(values().hostVec().begin(), values().hostVec().end());
        out += "The largest error is between " + brief(*ends.first) + " and " + brief(*ends.second) + ", depending on the state.\n";
    }
    // V depends on what is assumed beyond the edge where the speeds, without what the players cancel, lead there.
    if (exits.empty()) out += "The edge of the grid has no influence on this answer.\n";
    else
        out += "The edge of the grid can influence " + (near_edge == seen ? "all" : percent(double(near_edge) / seen)) + " of the grid points within " + time +
               ", because states can leave it along " + list(exits) + ". Nothing is known outside, and " +
               (problem().goal() == Goal::Reach ? "even a guaranteed path may lead there: a larger grid, or an obstacle along its edge, keeps more of them inside.\n"
                : sets ? "states that are safe only because they leave the grid count as safe: a larger grid, or its edge as a part of the unsafe set, shows which ones.\n"
                       : "even the best path may lead there: a larger grid keeps more of them inside.\n");
    if (!limited.empty())
        out += "The input of " + quoted(limited) + " can go on at the ends of the grid. If the system itself cannot, like a speed at its limit, say so with Model::saturate(), "
               "or the answer is about a system that does not exist.\n";
    if (!coarse.empty()) out += "Fewer than 15 points on an axis make large errors likely: " + list(coarse) + ".\n";

    if (sum_of_slowest > 0) {
        const std::size_t d = std::size_t(std::max_element(slowest.begin(), slowest.end()) - slowest.begin());
        out += "The time step depends most on '" + names[d] + "': " + percent(slowest[d] / sum_of_slowest) + " of the sum of speed / spacing.\n";
    }
    if (std::isfinite(data_.cut))
        out += "V is cut off at +-" + brief(data_.cut) + ": beyond that, value() knows only one bound, and gradient() means nothing.\n";
    const std::vector<std::string> steep = steepAxes();
    if (!steep.empty())
        out += "V jumps or is steep along " + quoted(steep) + ": within two grid steps from the edge of the answer it reaches the height where it is cut off, so the edge is only known to about one "
               "grid step" + (problem().obstacle() ? ", and where the way follows an obstacle for long, states that arrive can be missing over several steps. More points on the axis across the obstacle help most.\n"
                              : std::string(". A finer axis makes it more exact") + (data_.settled ? ", or, where V is only steep, a larger SolverOptions::cut.\n" : ".\n"));
    out += std::string("Solved in ") + (data_.precision == Precision::FP32 ? "single" : "double") + " precision on the " +
           (data_.backend == Backend::Gpu ? "GPU" : "CPU") + ": " + std::to_string(data_.steps) + " steps, " + brief(data_.seconds) + " s.\n";
    for (const std::string& note : data_.notes) out += note + "\n";
    return out;
}

std::shared_ptr<const PolicySolution> makeSolution(SolutionData data) { return std::make_shared<GridSolution>(std::move(data)); }

} // namespace detail
} // namespace hjb
