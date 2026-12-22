// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Mirror AI, Corp.

#include "detail/obstacle_term.hpp"

#include <cmath>
#include <cstddef>
#include <utility>

namespace hjb {
namespace detail {

namespace {

/// Calls fn(first, stride) for every line of cells along axis d.
template <typename Fn>
void forEachLine(const Grid& grid, int d, Fn&& fn) {
    std::size_t stride = 1;
    for (int e = grid.dim - 1; e > d; --e) stride *= std::size_t(grid.N[e]);
    const std::size_t span = stride * std::size_t(grid.N[d]);
    for (std::size_t block = 0; block < std::size_t(grid.total_points); block += span)
        for (std::size_t i = block; i < block + stride; ++i) fn(i, stride);
}

/// Squared distance to the nearest cell where `site` is set, and that cell. One axis at a time,
/// the lower envelope of the parabolas dx^2 (p - q)^2 + f(q) over all q (Felzenszwalb
/// and Huttenlocher, 2012). Periodic axes see one more period on either side.
std::vector<double> squaredDistance(const Grid& grid, const std::vector<char>& site, std::vector<int>& nearest) {
    std::vector<double> f(site.size());
    nearest.resize(site.size());
    for (std::size_t i = 0; i < f.size(); ++i) {
        f[i] = site[i] ? 0.0 : kInfinity;
        nearest[i] = int(i);
    }
    for (int d = 0; d < grid.dim; ++d) {
        const int n = grid.N[d], wrap = grid.bdry[d] == BoundaryType::Periodic ? n : 0;
        const double dx2 = grid.dx[d] * grid.dx[d];
        std::vector<double> line(n), from(n + 2 * wrap + 1);   // from[k]: parabola k is lowest from here on
        std::vector<int> at(n + 2 * wrap), cell(n);             // position of its vertex; `nearest` on the line
        forEachLine(grid, d, [&](std::size_t first, std::size_t stride) {
            for (int p = 0; p < n; ++p) {
                line[p] = f[first + p * stride];
                cell[p] = nearest[first + p * stride];
            }
            const auto value = [&](int q) { return line[(q + n) % n]; };
            int k = -1;
            for (int q = -wrap; q < n + wrap; ++q) {
                if (value(q) == kInfinity) continue;
                double start = -kInfinity;
                while (k >= 0) {
                    const double a = at[k];
                    start = ((value(q) - value(at[k])) / dx2 + double(q) * q - a * a) / (2.0 * (q - a));
                    if (start > from[k]) break;
                    --k;
                }
                ++k;
                at[k] = q;
                from[k] = k == 0 ? -kInfinity : start;
            }
            if (k < 0) return;   // no site on this line yet
            from[k + 1] = kInfinity;
            for (int p = 0, m = 0; p < n; ++p) {
                while (from[m + 1] < p) ++m;
                f[first + p * stride] = dx2 * double(p - at[m]) * (p - at[m]) + value(at[m]);
                nearest[first + p * stride] = cell[(at[m] + n) % n];
            }
        });
    }
    return f;
}

} // namespace

std::vector<double> signedDistance(const Grid& grid, const std::vector<char>& inside, std::vector<int>* nearest_free) {
    std::vector<char> outside(inside.size());
    for (std::size_t i = 0; i < inside.size(); ++i) outside[i] = !inside[i];
    std::vector<int> free_cell, obstacle_cell;
    std::vector<double> to_free = squaredDistance(grid, outside, free_cell);
    const std::vector<double> to_obstacle = squaredDistance(grid, inside, obstacle_cell);
    if (nearest_free) *nearest_free = std::move(free_cell);
    const double half = 0.5 * *std::min_element(grid.dx.begin(), grid.dx.begin() + grid.dim);
    for (std::size_t i = 0; i < inside.size(); ++i)
        to_free[i] = inside[i] ? std::sqrt(to_free[i]) - half : half - std::sqrt(to_obstacle[i]);
    return to_free;
}

ObstacleTerm::ObstacleTerm(const Grid& grid, const ArrayND& initial_data, const SolveOptions& opts)
    : v0_(initial_data.hostVec()), obstacle_(opts.obstacle_sdf), target_(opts.target_sdf),
      at_start_(opts.tMax == 0.0), never_grows_(opts.restrictUpdate) {
    if (obstacle_.empty()) return;
    const Slopes slope = slopes(grid);
    // Much steeper than V0, obstacles act like masks; below a quarter of its slope the
    // front passes thin walls. slope.obstacle is 0 without a boundary.
    if (slope.obstacle > 6.0 * slope.v0 || (slope.obstacle > 0.0 && slope.obstacle < 0.25 * slope.v0) ||
        slope.v0_into_obstacle > 6.0 * slope.v0)
        convert(grid, 2.0 * slope.v0);
    double largest = 0.0;
    for (std::size_t i = 0; i < obstacle_.size(); ++i)
        if (!(obstacle_[i] > 0.0)) largest = std::max(largest, std::fabs(std::max(initialValue(i), values()[i])));
    if (largest > 0.0) height_ = largest;
}

ObstacleTerm::Slopes ObstacleTerm::slopes(const Grid& grid) const {
    // Only pairs of cells of different kind matter in the first pass.
    enum Kind : char { kFree, kTarget, kObstacle };
    std::vector<Kind> kind(v0_.size());
    double largest = 0.0;
    for (std::size_t i = 0; i < v0_.size(); ++i) {
        kind[i] = obstacle_[i] > 0.0 ? kObstacle : initialValue(i) <= 0.0 ? kTarget : kFree;
        if (kind[i] == kFree) largest = std::max(largest, initialValue(i));
    }
    const auto in = [&](std::size_t i) { return kind[i] == kObstacle; };
    const auto forEachPair = [&](int d, auto&& fn) {   // fn(before i, i, j, after j); the outer two may be missing
        const std::size_t n = std::size_t(grid.N[d]), none = std::size_t(-1);
        const bool wrap = grid.bdry[d] == BoundaryType::Periodic;
        forEachLine(grid, d, [&](std::size_t first, std::size_t stride) {
            const auto cell = [&](std::size_t p) { return first + p * stride; };
            for (std::size_t p = 0; p + (wrap ? 0 : 1) < n; ++p)
                fn(p > 0 ? cell(p - 1) : wrap ? cell(n - 1) : none, cell(p), cell((p + 1) % n),
                   p + 2 < n ? cell(p + 2) : wrap ? cell((p + 2) % n) : none);
        });
    };

    Slopes s;
    double dx = kInfinity, boundary[kMaxDim] = {}, any_boundary = 0.0;
    bool v0_varies[kMaxDim] = {};
    std::vector<double> front;   // slopes of V0 on the free side of its zero level
    for (int d = 0; d < grid.dim; ++d) {
        dx = std::min(dx, grid.dx[d]);
        forEachPair(d, [&](std::size_t before, std::size_t i, std::size_t j, std::size_t after) {
            if (kind[i] == kind[j]) return;
            const double a = initialValue(i), b = initialValue(j);
            if (in(i) || in(j)) {
                boundary[d] = std::max(boundary[d], std::fabs(obstacle_[i] - obstacle_[j]) / grid.dx[d]);
                s.v0_into_obstacle = std::max(s.v0_into_obstacle, (in(i) ? a - std::max(b, 0.0) : b - std::max(a, 0.0)) / grid.dx[d]);
            } else {
                // The step to the next cell outside the target: the target itself
                // may be a constant. If V0 is constant outside too, the step across.
                const std::size_t next = kind[i] == kTarget ? after : before;
                const double across = std::fabs(a - b), outside = std::max(a, b);
                double step = 0.0;
                if (next != std::size_t(-1) && kind[next] == kFree) step = std::fabs(initialValue(next) - outside);
                front.push_back((step > 1e-3 * across ? step : across) / grid.dx[d]);
                v0_varies[d] = true;
            }
        });
        any_boundary = std::max(any_boundary, boundary[d]);
    }
    if (front.empty()) {   // the target fills its surroundings, or an obstacle hides it: all slopes of V0
        for (int d = 0; d < grid.dim; ++d) {
            forEachPair(d, [&](std::size_t, std::size_t i, std::size_t j, std::size_t) {
                const double step = std::fabs(initialValue(i) - initialValue(j));
                if (in(i) || in(j) || !(step > 0.0) || step == kInfinity) return;
                front.push_back(step / grid.dx[d]);
                v0_varies[d] = true;
            });
        }
    }
    s.v0 = 1.0;
    if (!front.empty()) {
        // A quarter of the way up: a steep target among others must not hide them.
        const auto quarter = front.begin() + std::ptrdiff_t(front.size() / 4);
        std::nth_element(front.begin(), quarter, front.end());
        s.v0 = *quarter;
    }
    if (largest > 0.0) s.v0 = std::min(s.v0, largest / (4.0 * dx));
    // Axes on which V0 does not change have another unit, such as the heading of
    // Air3D, and count only if the obstacle has no boundary on the others.
    for (int d = 0; d < grid.dim; ++d) if (v0_varies[d]) s.obstacle = std::max(s.obstacle, boundary[d]);
    if (s.obstacle == 0.0) s.obstacle = any_boundary;
    return s;
}

void ObstacleTerm::convert(const Grid& grid, double slope) {
    std::vector<char> inside(obstacle_.size());
    for (std::size_t i = 0; i < inside.size(); ++i) inside[i] = obstacle_[i] > 0.0;
    std::vector<int> free_cell;
    distance_ = signedDistance(grid, inside, &free_cell);
    for (double& x : distance_) x *= slope;
    for (std::size_t i = 0; i < inside.size(); ++i) {
        // The target term is part of V0 here: it may be what is near the obstacle.
        const double ceiling = std::max(initialValue(std::size_t(free_cell[i])), 0.0) + 2.0 * distance_[i];
        if (!inside[i] || v0_[i] <= ceiling) continue;
        if (smoothed_v0_.empty()) smoothed_v0_ = v0_;
        smoothed_v0_[i] = ceiling;
    }
}

} // namespace detail
} // namespace hjb
