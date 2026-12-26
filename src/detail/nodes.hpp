// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Mirror AI, Corp.

#pragma once

/// Formulas at all points of a grid and at all times of a solve: the largest value, a point
/// where something fails, tables. A formula mostly needs a few of the axes, and its range over
/// a part of the grid mostly settles the question for all points in there, so only few of
/// them are visited.

#include "detail/formula.hpp"
#include "hjb/core/grid.hpp"

#include <cstdint>
#include <functional>
#include <limits>
#include <memory>
#include <vector>

namespace hjb {
namespace detail {

class ThreadTeam;

/// The times of a solve, in parts that are not divided further.
class Times {
public:
    /// The times of a list in increasing order.
    explicit Times(std::vector<double> list = {0.0}) : list_(std::move(list)) {}
    /// What lies between them.
    static Times between(std::vector<double> list) {
        Times t(std::move(list));
        t.moments_ = t.list_.size() < 2;
        return t;
    }
    /// Everything from 0 to an end, in millionths.
    static Times upTo(double end) {
        Times t;
        t.end_ = end;
        t.moments_ = !(end > 0);
        return t;
    }

    bool moments() const { return moments_; }   // a part is a single time
    int parts() const { return moments_ ? int(list_.size()) : end_ > 0 ? 1 << 20 : int(list_.size()) - 1; }
    Range range(int first, int last) const {
        if (end_ > 0) return {end_ * first / parts(), end_ * (last + 1) / parts()};
        return {list_[std::size_t(first)], list_[std::size_t(moments_ ? last : last + 1)]};
    }

private:
    std::vector<double> list_;
    double end_ = 0.0;
    bool moments_ = true;
};

/// A point of the grid and the time at which a part of Times begins. `side` is -1 and 1 at the first and the last point of an
/// axis, as Game::failure() wants it.
struct GridPoint {
    double x[kMaxDim] = {};
    int side[kMaxDim] = {};
    double t = 0.0;
    int part = 0;   // of the Times
};

class NodeSearch {
public:
    /// Values of the parameters and tables as in Point. Keeps references. The threads that it needs stay for the next
    /// search, so use one of these for several, but only from one thread at a time.
    NodeSearch(const Grid& grid, const double* parameters, const double* const* fields);
    ~NodeSearch();

    Point at(const GridPoint& p) const { return {p.x, p.t, nullptr, parameters_, fields_}; }
    /// The values, without a state.
    Point values() const { return {nullptr, 0.0, nullptr, parameters_, fields_}; }

    /// A bound for the formula of the tape, which must not be negative: at most 0.1 % above
    /// its largest value. If the result is infinite, no bound was found near `where`: the
    /// formula is not finite there, grows beyond all bounds, or has a denominator that comes
    /// very close to 0 at some time.
    double largest(const Tape& tape, const Times& times, GridPoint& where) const;

    /// Looks for a point where fails() is true, leaving out all parts of the grid for which
    /// holds() is true, given the ranges of the formulas. With `side`, only at that end of `axis`.
    bool find(const Tape& tape, const Times& times, const std::function<bool(const Range*)>& holds,
              const std::function<bool(const GridPoint&)>& fails, GridPoint& where, int axis = -1, int side = 0) const;

    /// The only formula of a tape at every point of the axes given by bits, the last fastest.
    std::vector<double> table(const Tape& tape, std::uint64_t axes) const;

    /// Change of a formula in a grid step just outside the set {formula <= 0}, to the next point
    /// or by its slope, along the axis where it is largest. Without an edge on the grid, the
    /// largest one anywhere. `slope` is the largest change over a distance of one grid step in any direction.
    /// `flattest` is the axis of the smallest step, -1 without an edge.
    struct Edge { double smallest_step = 0.0, largest_step = 0.0, slope = 0.0; int flattest = -1; };
    Edge edge(const Tape& tape, const std::vector<double>& times) const;

    /// Change of the formula of a tape from a grid point to those next to it, along the axis where it
    /// is largest.
    double stepAt(const Tape& tape, const GridPoint& p) const;

    /// True if the formula is above -depth at some point of the set {formula <= 0} and at all points
    /// next to it, also diagonally.
    bool isShallow(const Tape& tape, const std::vector<double>& times, double depth) const;

    /// Looks for a part of the set {formula <= 0} that the grid points around it do not know about, such
    /// as a wall between two rows of points, but not a corner of a thicker part. Only for formulas of at most three states.
    bool findLost(const Tape& tape, const std::vector<double>& times, GridPoint& where) const;

    /// The part of the set {formula <= 0} that is thinnest along some axis, such as a wall, if that is less than `steps` grid
    /// steps. Only of parts with grid points. A tip is as thick as what comes behind it. A set ends where the
    /// grid does, but for the axes in `beyond_ends`, a bit for each. Looks along those in `along`.
    struct Thin {
        double steps = std::numeric_limits<double>::infinity();   // if there is none
        int axis = -1;
        GridPoint where = {};
    };
    Thin thinnest(const Tape& tape, const std::vector<double>& times, unsigned beyond_ends, double steps, unsigned along = ~0u) const;

private:
    struct Box { int lo[kMaxDim + 1], hi[kMaxDim + 1]; };   // the last entry is for the time

    ThreadTeam& team() const;
    template <class Body>
    void inParts(int n, const Body& body, int work = 1) const;

    Box wholeGrid(const Tape& tape, const Times& times) const;
    /// Encloses the formulas over a box. If one of them may not be finite in there, `divide` gets
    /// the axes that matter for it, a bit for each, and otherwise all.
    void ranges(const Tape& tape, const Times& times, const Box& box, Range* out, unsigned& divide) const;
    GridPoint middle(const Times& times, const Box& box) const;
    /// The largest of `bound` and a bound of the formula, 0.1 % above its values, at one grid point
    /// at all times. Raises `bound` to it, and sets `where` if it is infinite.
    void raise(const Tape& tape, const Times& times, const Box& point, double& bound, GridPoint& where) const;
    static bool isPoint(const Box& box);
    /// True if the formula is at most `limit` at one of the points index + first to index + last
    /// along each of the axes.
    bool isBelow(const Tape& tape, const std::vector<int>& axes, const int* index, int first, int last, double t, double limit) const;
    /// Moves a point along an axis. False if it leaves the grid.
    bool move(GridPoint& p, int axis, double steps) const;
    /// Moves a point of the set {formula <= 0} to the middle of the part of a line along `axis` that is in
    /// the set, and returns the length of that part in grid steps: infinity from `steps` on, 0 if the
    /// point is not in the set. The set ends where the grid does unless it goes on `beyond`.
    double across(const Tape& tape, GridPoint& p, int axis, bool beyond, double steps) const;
    /// The same, but at a corner it is the thickness of what comes behind it. This goes along the middle of the part, along one after
    /// the other of the `axes`, as long as it is a third as wide as the way is long, which is the case for corners from 19 degrees
    /// on. What gets thicker on one side only counts if it ends on the other, or a door would be as thick as the wall around it.
    double thickness(const Tape& tape, GridPoint& p, int axis, const std::vector<int>& axes, unsigned beyond_ends, double steps) const;
    /// True if a point of the set {formula <= 0}, where it is `width` across, is at the edge of a part that is thick along `axis`:
    /// straight against the slope, the set goes on to a place where it is, and the other way it ends within `width`.
    bool isEdge(const Tape& tape, const GridPoint& p, int axis, const std::vector<int>& axes, unsigned beyond_ends, double width, double steps) const;
    /// Cuts a box in two along its longest side, measured in parts of the whole grid, of the axes
    /// to divide, or of all if it is a point on those. Returns the second part.
    static Box split(Box& box, const Box& whole, unsigned divide);

    const Grid& grid_;
    const double* parameters_;
    const double* const* fields_;
    mutable std::unique_ptr<ThreadTeam> team_;   // none until it is needed
};

} // namespace detail
} // namespace hjb
