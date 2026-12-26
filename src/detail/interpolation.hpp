// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Mirror AI, Corp.

#pragma once

/// Where a state lies in a grid, for everything that reads a field between its points.
/// Include it only in files of the library: with -ffast-math, the checks for NaN and
/// infinity would be compiled away.

#include "hjb/core/array_nd.hpp"
#include "hjb/core/grid.hpp"

#include <algorithm>
#include <array>
#include <climits>
#include <cmath>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>

namespace hjb {
namespace detail {

using State = std::array<double, kMaxDim>;

/// Infinite grid points with less weight than this are ignored. The weights
/// have a round-off of about 1e-16 |x| / dx.
constexpr double kNegligibleWeight = 1e-6;

/// The grid points around a state.
struct Neighbours {
    int stride[kMaxDim];
    int lower[kMaxDim], upper[kMaxDim];   // grid index on either side of the state
    double weight[kMaxDim];               // of the upper point, 0 to 1
};

inline bool isPeriodic(const Grid& grid, int d) { return grid.bdry[d] == BoundaryType::Periodic; }

inline bool covers(const Grid& grid, int d, double x) {
    if (!std::isfinite(x - grid.min[d])) return false;   // NaN or infinite if x is, or on overflow
    if (isPeriodic(grid, d)) return true;
    // Grid::coord() can put the last point above max, and by another amount in a program that is
    // compiled with fused multiply-add than here.
    const double round_off = 4 * std::numeric_limits<double>::epsilon() * std::max(std::fabs(grid.min[d]), std::fabs(grid.max[d]));
    return x >= grid.min[d] - round_off && x <= grid.max[d] + round_off;
}

/// A state that the grid covers, in cells from the first point of the axis: 0 to N - 1, or
/// below N on a periodic axis.
inline double inCells(const Grid& grid, int d, double x) {
    const int n = grid.N[d];
    double offset = x - grid.min[d];
    if (!isPeriodic(grid, d)) return std::min(std::max(offset / grid.dx[d], 0.0), n - 1.0);
    const double period = grid.max[d] - grid.min[d];
    offset = std::fmod(offset, period);
    if (offset < 0.0) offset += period;
    const double s = offset / grid.dx[d];
    return s < n ? s : 0.0;   // round-off reached the seam
}

inline Neighbours locate(const char* caller, const Grid& grid, const ArrayND& field, const State& x) {
    Neighbours c{};
    bool valid = grid.dim >= 1 && grid.dim <= kMaxDim;
    long long total = 1;
    for (int d = grid.dim - 1; valid && d >= 0; --d) {
        c.stride[d] = static_cast<int>(total);
        total *= grid.N[d];
        valid = grid.N[d] >= 2 && grid.dx[d] > 0.0 && total <= INT_MAX;
    }
    if (!valid)
        throw std::invalid_argument(std::string(caller) + ": the grid is not valid; build it with Grid::create");
    if (field.size() != total)
        throw std::invalid_argument(std::string(caller) + ": the field has " + std::to_string(field.size()) +
                                    " entries, the grid has " + std::to_string(total) + " points");

    for (int d = 0; d < grid.dim; ++d) {
        if (!covers(grid, d, x[d])) {
            std::ostringstream m;
            m << caller << ": x[" << d << "] = " << x[d] << " is outside the grid, which covers ["
              << grid.min[d] << ", " << grid.max[d] << "]";
            throw std::out_of_range(m.str());
        }
        const int n = grid.N[d];
        const double s = inCells(grid, d, x[d]);
        c.lower[d] = isPeriodic(grid, d) ? static_cast<int>(s) : std::min(static_cast<int>(s), n - 2);
        c.upper[d] = c.lower[d] + 1 < n ? c.lower[d] + 1 : 0;
        c.weight[d] = s - c.lower[d];
    }
    return c;
}

/// Calls fn(weight, flat index, index per dimension) for every surrounding
/// grid point that contributes.
template <typename Fn>
void forEachCorner(const Neighbours& c, int dim, Fn&& fn) {
    for (int corner = 0; corner < (1 << dim); ++corner) {
        double w = 1.0;
        int flat = 0;
        int idx[kMaxDim] = {};
        for (int d = 0; d < dim; ++d) {
            const bool up = (corner >> d) & 1;
            w *= up ? c.weight[d] : 1.0 - c.weight[d];
            idx[d] = up ? c.upper[d] : c.lower[d];
            flat += idx[d] * c.stride[d];
        }
        if (w > 0.0) fn(w, flat, idx);
    }
}

/// The flat index of the neighbour of a grid point along one dimension, below it for side = -1
/// and above it for side = 1. -1 beyond the edge of the grid.
inline int neighbour(int flat, int i, int n, int stride, bool periodic, int side) {
    if (side < 0) return i > 0 ? flat - stride : periodic ? flat + (n - 1) * stride : -1;
    return i < n - 1 ? flat + stride : periodic ? flat - (n - 1) * stride : -1;
}

/// The change of a field along one dimension on either side of a grid point, per grid step. Infinite where the
/// neighbour is missing or infinite.
struct Changes { double below, above; };
inline Changes changes(const double* f, int flat, int i, int n, int stride, bool periodic) {
    const auto change = [&](int side) {
        const int k = neighbour(flat, i, n, stride, periodic, side);
        return k < 0 || std::isinf(f[k]) ? std::numeric_limits<double>::infinity() : side * (f[k] - f[flat]);
    };
    return {change(-1), change(1)};
}

/// Derivative at a grid point along one dimension: the central difference, or
/// the one-sided one where a neighbour is missing or infinite. NaN if both are.
inline double slope(const double* f, int flat, int i, int n, int stride, bool periodic, double dx) {
    const Changes c = changes(f, flat, i, n, stride, periodic);
    if (std::isinf(c.below) && std::isinf(c.above)) return std::numeric_limits<double>::quiet_NaN();
    return (std::isinf(c.below) ? c.above : std::isinf(c.above) ? c.below : 0.5 * (c.below + c.above)) / dx;
}

} // namespace detail
} // namespace hjb
