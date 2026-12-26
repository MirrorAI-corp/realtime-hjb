// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Mirror AI, Corp.

#pragma once

/// What every program that runs the stages of stage.hpp needs on the host: the grid as
/// the kernels see it, and the time loop of the general solver.

#include "detail/stage.hpp"
#include "hjb/core/grid.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>

namespace hjb {
namespace detail {

inline int boundaryCode(BoundaryType b) {
    switch (b) {
        case BoundaryType::Periodic:           return kPeriodic;
        case BoundaryType::ExtrapolateClamped: return kClamped;
        default:                               return kLinear;
    }
}

template <typename T, int D>
GridView<T, D> gridView(const Grid& grid) {
    if (grid.dim != D)
        throw std::invalid_argument("a system with " + std::to_string(D) + " states needs a grid of as many "
                                    "dimensions, this one has " + std::to_string(grid.dim));
    GridView<T, D> g;
    g.cells = grid.total_points;
    for (int d = D - 1; d >= 0; --d) {
        g.N[d] = grid.N[d];
        g.stride[d] = d == D - 1 ? 1 : g.stride[d + 1] * g.N[d + 1];
        g.bdry[d] = boundaryCode(grid.bdry[d]);
        g.lo[d] = T(grid.min[d]);
        g.dx[d] = T(grid.dx[d]);
        g.half_inv_dx[d] = T(0.5 / grid.dx[d]);
    }
    return g;
}

/// For systems whose rates and sets are formulas of the coordinates. T must tell them apart
/// to a small part of a cell, or a set becomes a staircase and the front goes wrong by as
/// much as the coordinates do.
template <typename T>
void checkCoordinates(const Grid& grid) {
    for (int d = 0; d < grid.dim; ++d) {
        const double farthest = std::max(std::fabs(grid.min[d]), std::fabs(grid.max[d]));
        if (farthest * std::numeric_limits<T>::epsilon() > 0.03 * grid.dx[d])
            throw std::invalid_argument("dimension " + std::to_string(d) + " of the grid has coordinates up to " +
                                        std::to_string(farthest) + " in steps of " + std::to_string(grid.dx[d]) +
                                        ", too fine for the precision of the solve; measure positions from a point "
                                        "near the grid, or use Precision::FP64");
    }
}

struct Schedule {
    int order;        // 5, 2 or 1, see stagesOf()
    double horizon;   // the end of the horizon in physical time; time to go counts from there
    double dt_max;
    double height = INFINITY, wall = INFINITY, ridges = 0.0;   // see StageNumbers
    /// Without its own height, the constraint is cut where V is: the stages within a step
    /// would look at the full height of a wall otherwise.
    double wallHeight() const { return std::min(wall, height); }
};

/// The numbers for startValue().
template <typename T>
StageNumbers<T> startNumbers(const Schedule& s) {
    return {T(0), T(s.horizon), T(s.horizon), T(s.height), T(s.wallHeight()), 0.0, 0.0, T(s.ridges)};
}

/// Takes V from time to go `from` to `to` and returns the number of steps. Calls
///     run(stage, src, vold, out, numbers)
/// for every stage. v ends on the buffer that holds the result, y1 on another of the
/// same size. Only order 5 uses the third, y2.
template <typename T, class RunStage>
int march(const Schedule& s, double from, double to, T*& v, T*& y1, T* y2, RunStage&& run) {
    // The values that the stages start from and give, in parts of a step after its start.
    static constexpr double kFrom[3] = {0.0, 1.0, 0.5}, kValue3[3] = {1.0, 0.5, 1.0};
    if (s.order != 5 && s.order != 2 && s.order != 1)
        throw std::invalid_argument("the order of a solve is 5, 2 or 1, got " + std::to_string(s.order));
    if (!(from <= to) || !(to <= s.horizon * (1 + 1e-12)))
        throw std::invalid_argument("a solve goes on to a later time to go, at most the horizon " + std::to_string(s.horizon) +
                                    "; asked to go from " + std::to_string(from) + " to " + std::to_string(to));
    if (from < to && !(T(s.dt_max) > T(0)))
        throw std::invalid_argument("the time step must be positive, got " + std::to_string(s.dt_max));
    if (!(T(s.height) > T(0)) || !(T(s.wall) > T(0)))
        throw std::invalid_argument("V and the constraint can only be cut above 0, got " + std::to_string(s.height) +
                                    " and " + std::to_string(s.wall));
    const int stages = stagesOf(s.order);
    int steps = 0;
    for (double t = from; t < to - 1e-12 * to; ++steps) {
        const double dt = std::min(s.dt_max, to - t);
        // Time to go runs backwards in physical time. Round-off must not lead to before 0,
        // where data that change over time may not exist.
        const auto physical = [&](double part) { return T(std::max(0.0, s.horizon - (t + part * dt))); };
        const T* src = v;
        for (int k = 0; k < stages; ++k) {
            const bool last = k == stages - 1;
            T* out = last && s.order > 1 ? v : k == 0 ? y1 : y2;
            const double value = s.order == 5 ? kValue3[k] : 1.0;
            run(k + 1, src, static_cast<const T*>(v), out,
                StageNumbers<T>{T(dt), physical(kFrom[k]), physical(value), T(s.height), T(s.wallHeight()), t, dt, T(s.ridges)});
            src = out;
        }
        if (s.order == 1) std::swap(v, y1);
        t += dt;
    }
    return steps;
}

} // namespace detail
} // namespace hjb
