// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Mirror AI, Corp.

// Compiled into the library rather than inline in the header, so that the NaN
// and infinity checks also hold for programs built with -ffast-math.

#include "hjb/query.hpp"

#include <algorithm>
#include <climits>
#include <cmath>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>

namespace hjb {

namespace {

using State = std::array<double, kMaxDim>;

/// Infinite grid points with less weight than this are ignored. The weights
/// have a round-off of about 1e-16 |x| / dx.
constexpr double kNegligibleWeight = 1e-6;

/// The grid points around a state.
struct Cell {
    int stride[kMaxDim];
    int lower[kMaxDim], upper[kMaxDim];   // grid index on either side of the state
    double weight[kMaxDim];               // of the upper point, 0 to 1
};

bool isPeriodic(const Grid& grid, int d) { return grid.bdry[d] == BoundaryType::Periodic; }

bool covers(const Grid& grid, int d, double x) {
    const double offset = x - grid.min[d];   // NaN or infinite if x is, or on overflow
    if (!std::isfinite(offset)) return false;
    if (isPeriodic(grid, d)) return true;
    // Round-off can put the last grid point just above max.
    return offset >= 0.0 && (x <= grid.max[d] || x <= grid.coord(d, grid.N[d] - 1));
}

Cell locate(const char* caller, const Grid& grid, const ArrayND& field, const State& x) {
    Cell c{};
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
        double offset = x[d] - grid.min[d];
        if (isPeriodic(grid, d)) {
            const double period = grid.max[d] - grid.min[d];
            offset = std::fmod(offset, period);
            if (offset < 0.0) offset += period;
            double s = offset / grid.dx[d];
            if (s >= n) s = 0.0;   // round-off reached the seam
            c.lower[d] = static_cast<int>(s);
            c.upper[d] = c.lower[d] + 1 < n ? c.lower[d] + 1 : 0;
            c.weight[d] = s - c.lower[d];
        } else {
            const double s = std::min(offset / grid.dx[d], n - 1.0);
            c.lower[d] = std::min(static_cast<int>(s), n - 2);
            c.upper[d] = c.lower[d] + 1;
            c.weight[d] = s - c.lower[d];
        }
    }
    return c;
}

/// Calls fn(weight, flat index, index per dimension) for every surrounding
/// grid point that contributes.
template <typename Fn>
void forEachCorner(const Cell& c, int dim, Fn&& fn) {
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

/// Derivative at a grid point along one dimension: the central difference, or
/// the one-sided one where a neighbour is missing or infinite.
double slope(const double* f, int flat, int i, int n, int stride, bool periodic, double dx) {
    double rise = 0.0;
    int cells = 0;
    if (i > 0 || periodic) {
        const double below = f[i > 0 ? flat - stride : flat + (n - 1) * stride];
        if (!std::isinf(below)) { rise += f[flat] - below; ++cells; }
    }
    if (i < n - 1 || periodic) {
        const double above = f[i < n - 1 ? flat + stride : flat - (n - 1) * stride];
        if (!std::isinf(above)) { rise += above - f[flat]; ++cells; }
    }
    return cells ? rise / (cells * dx) : std::numeric_limits<double>::quiet_NaN();
}

} // namespace

bool contains(const Grid& grid, const State& x) noexcept {
    if (grid.dim < 1 || grid.dim > kMaxDim) return false;
    for (int d = 0; d < grid.dim; ++d)
        if (!covers(grid, d, x[d])) return false;
    return true;
}

double valueAt(const Grid& grid, const ArrayND& field, const State& x) {
    const Cell c = locate("hjb::valueAt", grid, field, x);
    const double* f = field.data();
    double v = 0.0;
    forEachCorner(c, grid.dim, [&](double w, int flat, const int*) {
        if (w > kNegligibleWeight || std::isfinite(f[flat])) v += w * f[flat];
    });
    if (std::isnan(v))
        throw std::invalid_argument("hjb::valueAt: the field is NaN, or infinite with both signs, around this state");
    return v;
}

State gradientAt(const Grid& grid, const ArrayND& field, const State& x) {
    const Cell c = locate("hjb::gradientAt", grid, field, x);
    const double* f = field.data();
    State p{};
    forEachCorner(c, grid.dim, [&](double w, int flat, const int* idx) {
        for (int d = 0; d < grid.dim; ++d) {
            const double s = slope(f, flat, idx[d], grid.N[d], c.stride[d], isPeriodic(grid, d), grid.dx[d]);
            if (w > kNegligibleWeight || std::isfinite(s)) p[d] += w * s;
        }
    });
    for (int d = 0; d < grid.dim; ++d)
        if (!std::isfinite(p[d]))
            throw std::invalid_argument("hjb::gradientAt: the field is infinite or NaN around this state");
    return p;
}

} // namespace hjb
