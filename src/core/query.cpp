// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Mirror AI, Corp.

// Compiled into the library rather than inline in the header, so that the NaN
// and infinity checks also hold for programs built with -ffast-math.

#include "hjb/query.hpp"
#include "detail/interpolation.hpp"

namespace hjb {

using namespace detail;

bool contains(const Grid& grid, const State& x) noexcept {
    if (grid.dim < 1 || grid.dim > kMaxDim) return false;
    for (int d = 0; d < grid.dim; ++d)
        if (!covers(grid, d, x[d])) return false;
    return true;
}

double valueAt(const Grid& grid, const ArrayND& field, const State& x) {
    const Neighbours c = locate("hjb::valueAt", grid, field, x);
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
    const Neighbours c = locate("hjb::gradientAt", grid, field, x);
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
