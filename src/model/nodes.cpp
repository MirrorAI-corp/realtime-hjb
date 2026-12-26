// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Mirror AI, Corp.

#include "detail/nodes.hpp"
#include "detail/thread_team.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <limits>
#include <mutex>
#include <queue>

namespace hjb {
namespace detail {

namespace {

constexpr double kInf = std::numeric_limits<double>::infinity();
constexpr int kTime = kMaxDim;   // the entry of a box

/// The states and the time that the formulas of a tape need.
Dependence needs(const Tape& tape) {
    Dependence d;
    for (const int r : tape.results()) d.add(tape.entries()[std::size_t(r)].dependence);
    return d;
}

/// The points of some axes of a grid, the last axis fastest. The other axes stay at their
/// first point.
class SubGrid {
public:
    SubGrid(const Grid& grid, std::uint64_t axes, long long most = std::numeric_limits<int>::max()) : grid_(grid) {
        for (int d = 0; d < grid.dim; ++d)
            if (axes >> d & 1) axes_.push_back(d);
        long long all = 1;
        for (const int d : axes_) all *= grid.N[std::size_t(d)];
        // Too many: take every k-th point of every axis.
        for (step_ = 1; all / std::pow(step_, axes_.size()) > double(most); ++step_) {}
        for (const int d : axes_) size_ *= count(d);
    }

    const std::vector<int>& axes() const { return axes_; }
    int size() const { return size_; }
    int step() const { return step_; }
    int count(int d) const { return (grid_.N[std::size_t(d)] + step_ - 1) / step_; }
    /// The indices of a point on the axes, and its state.
    void indices(int number, int* index) const {
        for (std::size_t k = axes_.size(); k-- > 0;) {
            const int d = axes_[k];
            index[d] = number % count(d) * step_;
            number /= count(d);
        }
    }
    void point(int number, double* x, int* index) const {
        indices(number, index);
        for (int d = 0; d < grid_.dim; ++d) x[d] = grid_.min[std::size_t(d)];
        for (const int d : axes_) x[d] = grid_.coord(d, index[d]);
    }

private:
    const Grid& grid_;
    std::vector<int> axes_;
    int step_ = 1, size_ = 1;
};

} // namespace

NodeSearch::NodeSearch(const Grid& grid, const double* parameters, const double* const* fields)
    : grid_(grid), parameters_(parameters), fields_(fields) {}
NodeSearch::~NodeSearch() = default;

ThreadTeam& NodeSearch::team() const {
    if (!team_) team_ = std::make_unique<ThreadTeam>(0);
    return *team_;
}

/// Calls body(begin, end) for parts of [0, n), in several threads if there is enough to do: `work` says how much
/// one of them takes, compared with a look at a formula.
template <class Body>
void NodeSearch::inParts(int n, const Body& body, int work) const {
    if ((long long)(n) * work < 5000) body(0, n);
    else team().run(n, body, std::max(1, 1024 / work));
}

NodeSearch::Box NodeSearch::wholeGrid(const Tape& tape, const Times& times) const {
    const Dependence d = needs(tape);
    Box box = {};
    for (int k = 0; k < grid_.dim; ++k)
        if (d.states >> k & 1) box.hi[k] = grid_.N[std::size_t(k)] - 1;
    if (d.time) box.hi[kTime] = times.parts() - 1;
    return box;
}

void NodeSearch::ranges(const Tape& tape, const Times& times, const Box& box, Range* out, unsigned& divide) const {
    Range x[kMaxDim];
    for (int d = 0; d < grid_.dim && d < kMaxDim; ++d) x[d] = {grid_.coord(d, box.lo[d]), grid_.coord(d, box.hi[d])};
    Dependence doubtful;
    tape.range({x, times.range(box.lo[kTime], box.hi[kTime]), nullptr, parameters_, fields_}, out, &doubtful);
    divide = unsigned(doubtful.states) | (doubtful.time ? 1u << kTime : 0u);
    if (!divide) divide = ~0u;
}

GridPoint NodeSearch::middle(const Times& times, const Box& box) const {
    GridPoint p;
    for (int d = 0; d < grid_.dim; ++d) {
        const int i = (box.lo[d] + box.hi[d]) / 2;
        p.x[d] = grid_.coord(d, i);
        p.side[d] = i == 0 ? -1 : i == grid_.N[std::size_t(d)] - 1 ? 1 : 0;
    }
    const int k = (box.lo[kTime] + box.hi[kTime]) / 2;
    p.t = times.range(k, k).lo;
    p.part = k;
    return p;
}

bool NodeSearch::isPoint(const Box& box) { return std::equal(box.lo, box.lo + kTime + 1, box.hi); }

NodeSearch::Box NodeSearch::split(Box& box, const Box& whole, unsigned divide) {
    int longest = 0;
    double length = 0.0;
    for (const unsigned axes : {divide, ~0u})
        for (int d = 0; d <= kTime && (axes == divide || length == 0.0); ++d) {
            const double part = double(box.hi[d] - box.lo[d]) / std::max(1, whole.hi[d]);
            if (axes >> d & 1 && part > length) length = part, longest = d;
        }
    Box rest = box;
    box.hi[longest] = (box.lo[longest] + box.hi[longest]) / 2;
    rest.lo[longest] = box.hi[longest] + 1;
    return rest;
}

double NodeSearch::largest(const Tape& tape, const Times& times, GridPoint& where) const {
    struct Candidate {
        double bound;
        Box box;
        unsigned divide;
        bool operator<(const Candidate& b) const { return bound < b.bound; }
    };
    std::priority_queue<Candidate> open;
    const Dependence needed = needs(tape);
    double found = 0.0;   // the largest value at a point so far
    const SubGrid points(grid_, needed.states);
    int left = std::min(20000, 1000 + points.size() / 100);   // boxes
    const auto look = [&](const Box& box) {
        Range r;
        unsigned divide;
        ranges(tape, times, box, &r, divide);
        --left;
        double value, bound = r.finite ? r.hi : kInf;
        tape.evaluate(at(middle(times, box)), &value);
        if (std::isfinite(value)) {
            found = std::max(found, value);
            if (!needed.time && isPoint(box)) bound = value;   // the range can be a little wider
        }
        open.push({bound, box, divide});
    };
    const Box whole = wholeGrid(tape, times);
    look(whole);
    while (true) {
        Candidate c = open.top();
        if (c.bound <= found * 1.001) return c.bound;
        where = middle(times, c.box);
        if (isPoint(c.box)) return c.bound;
        if (left <= 0) break;
        open.pop();
        Box rest = split(c.box, whole, c.divide);
        look(c.box);
        look(rest);
    }

    // Too rough for ranges over parts of the grid: look at every point.
    double bound = found;
    std::mutex mutex;
    inParts(points.size(), [&](int begin, int end) {
        double most = found;   // not `bound`, or the result would depend on which thread is faster
        GridPoint worst;
        Box point = {};
        point.hi[kTime] = whole.hi[kTime];
        for (int i = begin; i < end; ++i) {
            points.indices(i, point.lo);
            std::copy(point.lo, point.lo + kMaxDim, point.hi);
            raise(tape, times, point, most, worst);
        }
        std::lock_guard<std::mutex> lock(mutex);
        if (most > bound) bound = most, where = worst;
    });
    return bound;
}

void NodeSearch::raise(const Tape& tape, const Times& times, const Box& point, double& bound, GridPoint& where) const {
    std::vector<Box> open = {point};
    const bool exact = times.moments() || !needs(tape).time;   // every part of the time is a moment
    int left = 1000;   // boxes
    while (!open.empty() && bound < kInf) {
        Box box = open.back();
        open.pop_back();
        const GridPoint p = middle(times, box);
        double value;
        tape.evaluate(at(p), &value);
        const bool moment = box.lo[kTime] == box.hi[kTime];
        if (moment && exact) {
            if (!(value <= bound)) bound = std::isfinite(value) ? value : kInf, where = p;
            continue;
        }
        if (value > bound) bound = 1.001 * value, where = p;
        Range r;
        unsigned divide;
        ranges(tape, times, box, &r, divide);
        const double most = r.finite ? r.hi : kInf;
        if (most <= bound) continue;
        if (moment || --left < 0) {
            bound = most;
            where = p;
            continue;
        }
        Box rest = split(box, point, 1u << kTime);
        open.push_back(rest);
        open.push_back(box);
    }
}

bool NodeSearch::find(const Tape& tape, const Times& times, const std::function<bool(const Range*)>& holds,
                      const std::function<bool(const GridPoint&)>& fails, GridPoint& where, int axis, int side) const {
    const Box whole = wholeGrid(tape, times);
    // Goes through some boxes and their parts, at most `most` of them.
    const auto search = [&](std::vector<Box>& open, int most, GridPoint& place) {
        std::vector<Range> r(tape.results().size());
        for (; !open.empty() && most > 0; --most) {
            Box box = open.back();
            open.pop_back();
            unsigned divide;
            ranges(tape, times, box, r.data(), divide);
            if (holds(r.data())) continue;
            if (isPoint(box)) {
                place = middle(times, box);
                if (fails(place)) return true;
                continue;
            }
            open.push_back(split(box, whole, divide));
            open.push_back(box);
        }
        return false;
    };
    std::vector<Box> open = {whole};
    if (axis >= 0) open[0].lo[axis] = open[0].hi[axis] = side < 0 ? 0 : grid_.N[std::size_t(axis)] - 1;
    if (search(open, 10000, where)) return true;

    // Much to do: share it among threads. The first box with a point counts, whichever thread is faster.
    for (std::size_t n = 0; n < open.size() && open.size() < 4096;) {
        n = open.size();
        for (std::size_t k = 0; k < n; ++k)
            if (!isPoint(open[k])) open.push_back(split(open[k], whole, ~0u));
    }
    std::atomic<std::size_t> next{0}, first{open.size()};
    std::mutex mutex;
    if (!open.empty())
        team().run(1 << 20, [&](int, int) {
            for (std::size_t k = next++; k < first; k = next++) {
                std::vector<Box> mine = {open[k]};
                GridPoint place;
                if (!search(mine, std::numeric_limits<int>::max(), place)) continue;
                std::lock_guard<std::mutex> lock(mutex);
                if (k < first) first = k, where = place;
            }
        });
    return first < open.size();
}

std::vector<double> NodeSearch::table(const Tape& tape, std::uint64_t axes) const {
    const SubGrid points(grid_, axes);
    std::vector<double> out(std::size_t(points.size()));
    inParts(points.size(), [&](int begin, int end) {
        GridPoint p;
        int index[kMaxDim];
        for (int i = begin; i < end; ++i) {
            points.point(i, p.x, index);
            tape.evaluate(at(p), &out[std::size_t(i)]);
        }
    });
    return out;
}

NodeSearch::Edge NodeSearch::edge(const Tape& tape, const std::vector<double>& times) const {
    const SubGrid points(grid_, needs(tape).states, 300000 / int(times.size()));
    struct Found { double smallest = kInf, largest = 0.0, slope = 0.0, anywhere = 0.0; int flattest = -1; };
    const auto look = [&](int number, double t, Found& out) {
        GridPoint p;
        int index[kMaxDim];
        points.point(number, p.x, index);
        p.t = t;
        double here, next, step = 0.0;
        tape.evaluate(at(p), &here);
        bool edge = false;
        for (const int d : points.axes()) {
            const int n = grid_.N[std::size_t(d)];
            const bool periodic = grid_.bdry[std::size_t(d)] == BoundaryType::Periodic;
            for (const int k : {index[d] - 1, index[d] + 1}) {
                if (!periodic && (k < 0 || k >= n)) continue;
                p.x[d] = grid_.coord(d, (k + n) % n);
                tape.evaluate(at(p), &next);
                step = std::max(step, std::fabs(next - here));
                edge = edge || next <= 0;
            }
            p.x[d] = grid_.coord(d, index[d]);
        }
        out.anywhere = std::max(out.anywhere, step);
        // Only points outside: a set can be flat inside. If points are left out, the edge can also be
        // between this one and the next taken.
        if (!(here > 0) || (!edge && !(points.step() > 1 && here < points.step() * step))) return;
        // Between two parts of a set that is flat inside, the change to the next points says little.
        double squares = 0.0, steepest = 0.0;
        int axis = points.axes()[0];   // of the largest slope
        for (const int d : points.axes()) {
            double slope = 0.0;
            for (const double close : {-1e-3, 1e-3}) {
                p.x[d] = grid_.coord(d, index[d]) + close * grid_.dx[std::size_t(d)];
                tape.evaluate(at(p), &next);
                slope = std::max(slope, 1e3 * std::fabs(next - here));
            }
            p.x[d] = grid_.coord(d, index[d]);
            if (slope > steepest) steepest = slope, axis = d;
            step = std::max(step, slope);
            squares += slope * slope;
        }
        out.slope = std::max(out.slope, std::sqrt(squares));
        if (step < out.smallest) out.smallest = step, out.flattest = axis;
        out.largest = std::max(out.largest, step);
    };

    // Parts of the points at one moment. Most of them are far from the edge, which their range shows.
    struct Part { Box box; double t; };   // from one point on every axis to another
    const auto isFar = [&](const Part& part) {
        Range x[kMaxDim], r;
        for (int d = 0; d < grid_.dim && d < kMaxDim; ++d) {
            const int step = points.step(), last = grid_.N[std::size_t(d)] - 1;
            int from = part.box.lo[d] * step - step, to = part.box.hi[d] * step + step;
            if (grid_.bdry[std::size_t(d)] != BoundaryType::Periodic) from = std::max(from, 0), to = std::min(to, last);
            x[d] = {grid_.coord(d, from), grid_.coord(d, to)};
        }
        tape.range({x, part.t, nullptr, parameters_, fields_}, &r);
        return r.finite && (r.lo > 0 || r.hi <= 0);
    };
    Part whole = {};
    for (const int d : points.axes()) whole.box.hi[d] = points.count(d) - 1;
    std::vector<Part> parts;
    for (const double t : times) parts.push_back({whole.box, t});
    while (!parts.empty() && parts.size() < 256) {   // for the threads
        std::vector<Part> next;
        for (Part& part : parts) {
            if (isFar(part)) continue;
            if (!isPoint(part.box)) next.push_back({split(part.box, whole.box, ~0u), part.t});
            next.push_back(part);
        }
        const bool done = next.size() == parts.size();
        parts = std::move(next);
        if (done) break;
    }
    Found all;
    std::mutex mutex;
    const auto add = [&](const Found& f) {
        std::lock_guard<std::mutex> lock(mutex);
        if (f.smallest < all.smallest || (f.smallest == all.smallest && f.flattest < all.flattest)) all.smallest = f.smallest, all.flattest = f.flattest;
        all.largest = std::max(all.largest, f.largest);
        all.slope = std::max(all.slope, f.slope);
        all.anywhere = std::max(all.anywhere, f.anywhere);
    };
    inParts(int(parts.size()), [&](int begin, int end) {
        Found found;
        std::vector<Part> open(parts.begin() + begin, parts.begin() + end);
        while (!open.empty()) {
            Part part = open.back();
            open.pop_back();
            if (isFar(part)) continue;
            if (!isPoint(part.box)) {
                open.push_back({split(part.box, whole.box, ~0u), part.t});
                open.push_back(part);
                continue;
            }
            int number = 0;
            for (const int d : points.axes()) number = number * points.count(d) + part.box.lo[d];
            look(number, part.t, found);
        }
        add(found);
    }, 1000);
    if (all.largest > 0) return {all.smallest, all.largest, all.slope, all.flattest};

    // No edge on the grid: the largest change anywhere.
    const int moments = int(times.size());
    inParts(points.size() * moments, [&](int begin, int end) {
        Found found;
        for (int i = begin; i < end; ++i) look(i / moments, times[std::size_t(i % moments)], found);
        add(found);
    });
    return {all.anywhere, all.anywhere, all.anywhere * std::sqrt(double(points.axes().size()))};
}

double NodeSearch::stepAt(const Tape& tape, const GridPoint& p) const {
    GridPoint q = p;
    double here, next, step = 0.0;
    tape.evaluate(at(p), &here);
    const std::vector<int> axes = SubGrid(grid_, needs(tape).states).axes();
    for (const int d : axes) {
        for (const int side : {-1, 1}) {
            if (side == p.side[d] && grid_.bdry[std::size_t(d)] != BoundaryType::Periodic) continue;
            q.x[d] = p.x[d] + side * grid_.dx[std::size_t(d)];
            tape.evaluate(at(q), &next);
            step = std::max(step, std::fabs(next - here));
        }
        q.x[d] = p.x[d];
    }
    return step;
}

bool NodeSearch::isBelow(const Tape& tape, const std::vector<int>& axes, const int* index, int first, int last, double t, double limit) const {
    GridPoint p;
    p.t = t;
    int offset[kMaxDim];
    std::fill(offset, offset + kMaxDim, first);
    for (std::size_t moved = 0; moved < axes.size();) {
        bool on_grid = true;
        for (const int d : axes) {
            const int n = grid_.N[std::size_t(d)], i = index[d] + offset[d];
            on_grid = on_grid && (grid_.bdry[std::size_t(d)] == BoundaryType::Periodic || (i >= 0 && i < n));
            p.x[d] = grid_.coord(d, (i + n) % n);
        }
        double value;
        tape.evaluate(at(p), &value);
        if (on_grid && value <= limit) return true;
        for (moved = 0; moved < axes.size() && ++offset[axes[moved]] > last; ++moved) offset[axes[moved]] = first;
    }
    return false;
}

bool NodeSearch::isShallow(const Tape& tape, const std::vector<double>& times, double depth) const {
    const SubGrid points(grid_, needs(tape).states, 300000 / int(times.size()));
    const int moments = int(times.size());
    std::atomic<bool> found{false};
    inParts(points.size() * moments, [&](int begin, int end) {
        GridPoint p;
        int index[kMaxDim];
        for (int i = begin; i < end && !found; ++i) {
            points.point(i / moments, p.x, index);
            p.t = times[std::size_t(i % moments)];
            double here;
            tape.evaluate(at(p), &here);
            if (here <= 0 && here > -depth && !isBelow(tape, points.axes(), index, -1, 1, p.t, -depth)) found = true;
        }
    });
    return found;
}

bool NodeSearch::findLost(const Tape& tape, const std::vector<double>& times, GridPoint& where) const {
    const std::vector<int> axes = SubGrid(grid_, needs(tape).states).axes();
    if (axes.empty() || axes.size() > 3) return false;
    const auto periodic = [&](int d) { return grid_.bdry[std::size_t(d)] == BoundaryType::Periodic; };
    double t = 0.0;
    /// The formula over a box of any size.
    const auto over = [&](const Range* x) {
        Range r;
        tape.range({x, t, nullptr, parameters_, fields_}, &r);
        return r;
    };
    // True if the set has a part in a box with these sides that is not the corner of a thicker one. If 1000 looks cannot exclude it, it
    // is a wall without thickness, a set that only touches the end of the box, or a formula like atan2(y, x), whose range is large where
    // it jumps. That one is not close to 0 at any of the places.
    const auto inside = [&](const Range* box, const std::vector<int>& sides) {
        struct Piece {
            std::array<Range, kMaxDim> x;
            int depth;
            GridPoint middle;
            double value;
        };
        std::vector<Piece> open;
        const auto add = [&](const std::array<Range, kMaxDim>& x, int depth) {
            if (depth > 20 * int(sides.size()) || over(x.data()).lo > 0) return;
            Piece piece{x, depth, {}, 0.0};
            piece.middle.t = t;
            for (const int d : axes) piece.middle.x[d] = 0.5 * (x[std::size_t(d)].lo + x[std::size_t(d)].hi);
            tape.evaluate(at(piece.middle), &piece.value);
            open.push_back(piece);
        };
        std::array<Range, kMaxDim> all;
        std::copy(box, box + kMaxDim, all.begin());
        add(all, 0);
        const auto isThin = [&](const GridPoint& at) {
            return std::any_of(axes.begin(), axes.end(), [&](int d) { GridPoint p = at; return thickness(tape, p, d, axes, ~0u, 2.0) < 2; });
        };
        for (std::size_t k = 0; k < open.size() && k < 1000; ++k) {
            const Piece piece = open[k];
            if (piece.value <= 0) return isThin(piece.middle);
            const std::size_t d = std::size_t(sides[std::size_t(piece.depth) % sides.size()]);
            std::array<Range, kMaxDim> low = piece.x, high = piece.x;
            low[d].hi = high[d].lo = piece.middle.x[d];
            add(low, piece.depth + 1);
            add(high, piece.depth + 1);
        }
        if (open.size() <= 1000) return false;
        const auto closest = std::min_element(open.begin() + 1000, open.end(), [](const Piece& p, const Piece& q) { return p.value < q.value; });
        return closest->value <= 0.1 * stepAt(tape, closest->middle) && isThin(closest->middle) && std::all_of(sides.begin(), sides.end(), [&](int d) {
            const double from = closest->middle.x[d] - box[d].lo, to = box[d].hi - closest->middle.x[d];
            return std::min(from, to) > 0.01 * (from + to);
        });
    };
    // Of the sides of a cell, those that begin at its first corner. A wall passes between two points that are not in the set.
    const auto crosses = [&](const Range* cell) {
        GridPoint p;
        p.t = t;
        for (const int d : axes) p.x[d] = cell[d].lo;
        const auto isFree = [&] {
            double value;
            tape.evaluate(at(p), &value);
            return value > 0;
        };
        return isFree() && std::any_of(axes.begin(), axes.end(), [&](int d) {
            p.x[d] = cell[d].hi;
            const bool both = isFree();
            p.x[d] = cell[d].lo;
            Range side[kMaxDim];
            for (const int other : axes) side[other] = p.x[other];
            side[d] = cell[d];
            return both && inside(side, {d});
        });
    };
    for (const double moment : times) {
        t = moment;
        Box whole = {};   // of cells, which have the number of the point before them
        for (const int d : axes) whole.hi[d] = grid_.N[std::size_t(d)] - (periodic(d) ? 1 : 2);
        std::vector<Box> open = {whole}, edges;   // the cells that an edge of the set may cross
        const auto extent = [&](const Box& box, Range* x) {
            for (const int d : axes) x[d] = {grid_.coord(d, box.lo[d]), grid_.coord(d, box.hi[d] + 1)};
        };
        while (!open.empty()) {
            Box box = open.back();
            open.pop_back();
            Range x[kMaxDim];
            extent(box, x);
            const Range r = over(x);
            if (r.lo > 0 || r.hi <= 0) continue;
            if (isPoint(box)) {
                edges.push_back(box);
            } else {
                open.push_back(split(box, whole, ~0u));
                open.push_back(box);
            }
        }
        // Most cells take a few looks, but one that the set only touches takes all of them. That is every cell
        // beside a wall that lies on grid points.
        std::atomic<int> first{int(edges.size())};
        inParts(int(edges.size()), [&](int begin, int end) {
            for (int i = begin; i < end && i < first; ++i) {
                Range x[kMaxDim];
                extent(edges[std::size_t(i)], x);
                if (!crosses(x) && (isBelow(tape, axes, edges[std::size_t(i)].lo, 0, 1, t, 0.0) || !inside(x, axes))) continue;
                for (int before = first; i < before && !first.compare_exchange_weak(before, i);) {}
            }
        }, 1000);
        if (first < int(edges.size())) {
            where = middle(Times({t}), edges[std::size_t(first)]);
            return true;
        }
    }
    return false;
}

bool NodeSearch::move(GridPoint& p, int axis, double steps) const {
    const std::size_t d = std::size_t(axis);
    const double lo = grid_.min[d], room = 1e-9 * grid_.dx[d], length = grid_.dx[d] * grid_.N[d];
    p.x[axis] += steps * grid_.dx[d];
    if (grid_.bdry[d] == BoundaryType::Periodic) p.x[axis] -= length * std::floor((p.x[axis] - lo) / length);
    return p.x[axis] >= lo - room && p.x[axis] <= grid_.coord(axis, grid_.N[d] - 1) + room;
}

double NodeSearch::across(const Tape& tape, GridPoint& p, int axis, bool beyond, double steps) const {
    const auto inside = [&](GridPoint q, double at) {
        if (!move(q, axis, at) && !beyond) return false;
        double value;
        tape.evaluate(this->at(q), &value);
        return value <= 0;
    };
    if (!inside(p, 0.0)) return 0.0;
    if (std::isfinite(steps) && grid_.bdry[std::size_t(axis)] != BoundaryType::Periodic) {   // mostly it is thick, which its range shows at once
        GridPoint first = p, last = p;
        const bool on_grid = move(first, axis, -0.5 * steps) && move(last, axis, 0.5 * steps);
        Range x[kMaxDim], along;
        for (int d = 0; d < grid_.dim; ++d) x[d] = d == axis ? Range(first.x[d], last.x[d]) : Range(p.x[d]);
        if (on_grid || beyond) tape.range({x, p.t, nullptr, parameters_, fields_}, &along);
        if ((on_grid || beyond) && along.finite && along.hi <= 0) return kInf;
    }
    double end[2];
    for (const int side : {-1, 1}) {
        double in = 0.0, out = 0.25;   // so that a gap beside the part does not go unnoticed
        for (; in < steps && inside(p, side * out); out += 0.25) in = out;
        if (in >= steps) return kInf;
        while (out - in > 1e-5) {
            const double middle = 0.5 * (in + out);
            (inside(p, side * middle) ? in : out) = middle;
        }
        end[side > 0] = side * out;   // so that round-off does not make an edge on a grid point fall short of it
    }
    if (end[1] - end[0] >= steps) return kInf;
    move(p, axis, 0.5 * (end[0] + end[1]));
    return end[1] - end[0];
}

bool NodeSearch::isEdge(const Tape& tape, const GridPoint& p, int axis, const std::vector<int>& axes, unsigned beyond_ends, double width, double steps) const {
    double into[kMaxDim] = {}, squares = 0.0;
    for (const int d : axes) {
        double value[2];
        for (const int side : {0, 1}) {
            GridPoint q = p;
            q.x[d] += (side ? 0.01 : -0.01) * grid_.dx[std::size_t(d)];
            tape.evaluate(at(q), &value[side]);
        }
        into[d] = value[0] - value[1];
        squares += into[d] * into[d];
    }
    GridPoint q;
    const auto isIn = [&](double way) {
        q = p;
        bool there = true;
        for (const int d : axes) there = (move(q, d, way * into[d] / std::sqrt(squares)) || (beyond_ends >> d & 1)) && there;
        double value;
        tape.evaluate(at(q), &value);
        return there && value <= 0;
    };
    if (!(squares > 0) || isIn(-std::max(width, 0.05))) return false;
    for (int k = 1; k <= 4; ++k)
        if (!isIn(0.2 * steps * k)) return false;
    return std::isinf(across(tape, q, axis, beyond_ends >> axis & 1, steps));
}

double NodeSearch::thickness(const Tape& tape, GridPoint& p, int axis, const std::vector<int>& axes, unsigned beyond_ends, double steps) const {
    const auto beyond = [&](int d) { return bool(beyond_ends >> d & 1); };
    double most = across(tape, p, axis, beyond(axis), steps);
    if (most > 0 && most < kInf && isEdge(tape, p, axis, axes, beyond_ends, most, steps)) return kInf;
    if (most < 0.01) {   // at the tip of an oblique corner, no axis leads into the set: look around
        const GridPoint tip = p;
        const int n = axes.size() > 3 ? 1 : 3;   // points on each side
        for (int k = 0, all = int(std::pow(2 * n + 1, axes.size())); k < all; ++k) {
            GridPoint q = tip;
            int rest = k;
            bool there = true;
            for (const int d : axes) {
                there = (move(q, d, 0.09 * (rest % (2 * n + 1) - n) / n) || beyond(d)) && there;
                rest /= 2 * n + 1;
            }
            const double here = there ? across(tape, q, axis, beyond(axis), steps) : 0.0;
            if (here > most) most = here, p = q;
        }
    }
    for (const int d : axes) {
        const GridPoint from = p;
        const double width = most;
        bool ends = false;   // a corner ends on one side. A thin door in a thick wall does not
        for (const int side : {-1, 1}) {
            GridPoint q = from;
            bool ended = false;
            // Steps so small that they do not leave an oblique corner.
            for (double here = width, way = 0.0; d != axis && here < kInf && 3 * here >= way && !ended;) {
                const double step = std::min(1.0, std::max(0.15 * here, 1e-4));
                way += step;
                here = move(q, d, side * step) || beyond(d) ? across(tape, q, axis, beyond(axis), steps) : 0.0;
                if (here > most) most = here, p = q;
                ended = here < 0.7 * width;
            }
            ends = ends || ended;
        }
        if (!ends) most = width, p = from;
    }
    return most;
}

NodeSearch::Thin NodeSearch::thinnest(const Tape& tape, const std::vector<double>& times, unsigned beyond_ends, double steps, unsigned along) const {
    const std::uint64_t states = needs(tape).states;
    const std::vector<int> axes = SubGrid(grid_, states).axes();
    // Looks: on all lines of up to 236^3 or 56^4 points. A thin part that moves comes to other lines. Of five states there are too many.
    const int moments = int(times.size()), most = moments > 1 ? 600000 : axes.size() > 4 ? 3200000 : 40000000;
    Thin all;
    for (const int axis : axes) {
        if (!(along >> axis & 1)) continue;
        const int n = grid_.N[std::size_t(axis)];
        const bool periodic = grid_.bdry[std::size_t(axis)] == BoundaryType::Periodic;
        const SubGrid lines(grid_, states & ~(std::uint64_t(1) << axis), std::max(1, most / (int(axes.size()) * n * moments)));
        int first = 0;   // of equally thin parts, the one on the first line counts
        std::mutex mutex;
        inParts(lines.size() * moments, [&](int begin, int end) {
            Thin least;
            least.steps = steps;
            int line = 0;
            GridPoint p;
            int index[kMaxDim];
            std::vector<char> inside(std::size_t(n) + 1);   // point i - 1
            for (int k = begin; k < end; ++k) {
                lines.point(k / moments, p.x, index);
                p.t = times[std::size_t(k % moments)];
                Range x[kMaxDim], all_along;   // most lines miss the set
                for (int d = 0; d < grid_.dim; ++d) x[d] = d == axis ? Range(grid_.min[std::size_t(d)], grid_.coord(d, n - 1)) : Range(p.x[d]);
                tape.range({x, p.t, nullptr, parameters_, fields_}, &all_along);
                if (all_along.lo > 0) continue;
                for (int i = 0; i <= n; ++i) {
                    p.x[axis] = grid_.coord(axis, (i - 1 + n) % n);
                    double value;
                    tape.evaluate(at(p), &value);
                    inside[std::size_t(i)] = value <= 0 && (periodic || i > 0);
                }
                for (int i = 1; i <= n; ++i) {
                    if (!inside[std::size_t(i)] || inside[std::size_t(i) - 1]) continue;
                    int last = i;   // of the points in a row
                    while (last < n && inside[std::size_t(last) + 1] && last - i < steps) ++last;
                    if (last - i >= steps) continue;
                    p.x[axis] = grid_.coord(axis, i - 1);
                    GridPoint place = p;
                    const double thick = thickness(tape, place, axis, axes, beyond_ends, least.steps);
                    if (thick < least.steps) least = {thick, axis, place}, line = k;
                }
            }
            if (least.axis < 0) return;
            std::lock_guard<std::mutex> lock(mutex);
            if (least.steps < all.steps || (least.steps == all.steps && least.axis == axis && all.axis == axis && line < first)) all = least, first = line;
        }, n);
    }
    return all;
}

} // namespace detail
} // namespace hjb
