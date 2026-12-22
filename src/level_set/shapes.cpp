// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Mirror AI, Corp.

#include "hjb/level_set/shapes.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <vector>

namespace hjb {

namespace {

/// Values of fn(coordinate) at the grid points of one dimension.
template <typename Fn>
std::vector<double> alongAxis(const Grid& grid, int d, Fn&& fn) {
    std::vector<double> v(grid.N[d]);
    for (int i = 0; i < grid.N[d]; ++i) v[i] = fn(grid.coord(d, i));
    return v;
}

/// Signed offset from c to x; in a periodic dimension, from the image of c
/// that is nearest to x.
double offset(const Grid& grid, int d, double x, double c) {
    if (grid.bdry[d] != BoundaryType::Periodic) return x - c;
    return std::remainder(x - c, grid.max[d] - grid.min[d]);
}

} // namespace

ArrayND shapeSphere(const Grid& grid,
                    const std::array<double, kMaxDim>& center,
                    double radius) {
    std::array<bool, kMaxDim> ignore{};
    return shapeCylinder(grid, ignore, center, radius);
}

ArrayND shapeCylinder(const Grid& grid,
                      const std::array<bool, kMaxDim>& ignore,
                      const std::array<double, kMaxDim>& center,
                      double radius) {
    if (!std::isfinite(radius)) throw std::invalid_argument("shapeSphere/shapeCylinder: the radius is not finite");
    std::vector<double> square[kMaxDim];   // of the offset, per dimension
    for (int d = 0; d < grid.dim; ++d) {
        if (ignore[d]) continue;
        if (!std::isfinite(center[d])) throw std::invalid_argument("shapeSphere/shapeCylinder: the center is not finite");
        square[d] = alongAxis(grid, d, [&](double x) {
            const double diff = offset(grid, d, x, center[d]);
            return diff * diff;
        });
    }

    ArrayND result(grid);
    int idx[kMaxDim] = {0};
    for (int i = 0; i < grid.total_points; ++i) {
        grid.unflatIndex(i, idx);
        double dist_sq = 0.0;
        for (int d = 0; d < grid.dim; ++d)
            if (!ignore[d]) dist_sq += square[d][idx[d]];
        result[i] = std::sqrt(dist_sq) - radius;
    }
    return result;
}

ArrayND shapeRectangle(const Grid& grid,
                       const std::array<double, kMaxDim>& lower,
                       const std::array<double, kMaxDim>& upper) {
    std::vector<double> face[kMaxDim];   // signed distance to the nearer face, per dimension
    for (int d = 0; d < grid.dim; ++d) {
        if (!(lower[d] < kInfinity) || !(upper[d] > -kInfinity))
            throw std::invalid_argument("shapeRectangle: a corner is NaN, or infinite on the wrong side");
        const bool periodic = grid.bdry[d] == BoundaryType::Periodic;
        const double middle = 0.5 * lower[d] + 0.5 * upper[d];
        const double half = 0.5 * upper[d] - 0.5 * lower[d];
        if (periodic && half >= 0.5 * (grid.max[d] - grid.min[d])) continue;   // the whole circle: no face
        face[d] = alongAxis(grid, d, [&](double x) {
            return periodic ? std::fabs(offset(grid, d, x, middle)) - half : std::max(lower[d] - x, x - upper[d]);
        });
    }

    ArrayND result(grid);
    int idx[kMaxDim] = {0};
    for (int i = 0; i < grid.total_points; ++i) {
        grid.unflatIndex(i, idx);
        double v = -1e300;
        for (int d = 0; d < grid.dim; ++d)
            if (!face[d].empty()) v = std::max(v, face[d][idx[d]]);
        result[i] = v;
    }
    return result;
}

} // namespace hjb
