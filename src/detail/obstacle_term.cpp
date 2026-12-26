// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Mirror AI, Corp.

#include "detail/obstacle_term.hpp"

#include "detail/validate.hpp"

#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstring>
#include <utility>
#include <variant>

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

/// Squared distance in units of `unit` to the nearest cell where `site` is set, and that cell. One axis at a time,
/// the lower envelope of the parabolas dx^2 (p - q)^2 + f(q) over all q (Felzenszwalb
/// and Huttenlocher, 2012). Periodic axes see one more period on either side.
std::vector<double> squaredDistance(const Grid& grid, double unit, const std::vector<char>& site, std::vector<int>& nearest) {
    std::vector<double> f(site.size());
    nearest.resize(site.size());
    for (std::size_t i = 0; i < f.size(); ++i) {
        f[i] = site[i] ? 0.0 : kInfinity;
        nearest[i] = int(i);
    }
    for (int d = 0; d < grid.dim; ++d) {
        const int n = grid.N[d], wrap = grid.bdry[d] == BoundaryType::Periodic ? n : 0;
        const double dx2 = (grid.dx[d] / unit) * (grid.dx[d] / unit);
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
    const auto spacing = std::minmax_element(grid.dx.begin(), grid.dx.begin() + grid.dim);
    // A power of two, so that dividing by it is exact. Squares of the spacing itself
    // could overflow or vanish.
    const double unit = std::ldexp(1.0, std::ilogb(*spacing.second));
    std::vector<double> to_free = squaredDistance(grid, unit, outside, free_cell);
    const std::vector<double> to_obstacle = squaredDistance(grid, unit, inside, obstacle_cell);
    if (nearest_free) *nearest_free = std::move(free_cell);
    const double least = *spacing.first, half = 0.5 * least;
    for (std::size_t i = 0; i < inside.size(); ++i) {
        const double distance = std::max(unit * std::sqrt(inside[i] ? to_free[i] : to_obstacle[i]), least);
        to_free[i] = inside[i] ? distance - half : half - distance;
    }
    return to_free;
}

OneTimeWarning mask_warning{
    "obstacles given as an ObstacleMask are converted to a distance in every solve. If the map stays the same, "
    "convert it once and keep the result: opts.obstacles = hjb::obstacleDistance(grid, mask)."};
OneTimeWarning misfit_warning{
    "the values of an ObstacleDistance are much steeper or flatter than initial_data, or initial_data jumps at the "
    "obstacles. Only their sign is used, and the distance is computed in every solve. If they are a mask, use "
    "hjb::obstacleDistance(grid, hjb::ObstacleMask(blocked)); if they are a distance, give it in the units of initial_data."};

void OneTimeWarning::operator()() {
    if (!given.exchange(true)) std::fprintf(stderr, "RealtimeHJB: %s This message appears once.\n", text);
}

namespace {

ObstacleDistance fromMask(const Grid& grid, const SolveOptions& opts) {
    const auto* mask = std::get_if<ObstacleMask>(&opts.obstacles);
    if (!mask || mask->empty()) return {};
    mask_warning();
    return obstacleDistance(grid, *mask);
}

} // namespace

ObstacleTerm::ObstacleTerm(const Grid& grid, const ArrayND& initial_data, const SolveOptions& opts)
    : v0_(initial_data.hostVec()), target_(opts.target_sdf), from_mask_(fromMask(grid, opts)),
      given_(std::holds_alternative<ObstacleDistance>(opts.obstacles) ? std::get<ObstacleDistance>(opts.obstacles) : from_mask_),
      obstacle_(given_.values()),
      at_start_(opts.tMax == 0.0), never_grows_(opts.restrictUpdate) {
    if (obstacle_.empty()) return;
    const Slopes slope = slopes(grid);
    if (!given_.nearest_free_.empty()) {
        useScaled(given_, 2.0 * slope.v0);
    } else if (slope.obstacle > 6.0 * slope.v0 || (slope.obstacle > 0.0 && slope.obstacle < 0.25 * slope.v0) ||
               slope.v0_into_obstacle > 6.0 * slope.v0) {   // slope.obstacle is 0 without a boundary
        misfit_warning();
        std::vector<bool> blocked(obstacle_.size());
        for (std::size_t i = 0; i < blocked.size(); ++i) blocked[i] = obstacle_[i] > 0.0;
        useScaled(obstacleDistance(grid, ObstacleMask(std::move(blocked))), 2.0 * slope.v0);
    }
    double largest = 0.0;
    for (std::size_t i = 0; i < obstacle_.size(); ++i)
        if (obstacle_[i] > 0.0) blocks_ = true;
        else largest = std::max(largest, std::fabs(std::max(initialValue(i), values()[i])));
    if (largest > 0.0) height_ = largest;
}

ObstacleTerm::Slopes ObstacleTerm::slopes(const Grid& grid) const {
    enum Kind : char { kFree, kTarget, kObstacle };
    std::vector<char> kind(v0_.size());
    double largest = 0.0;
    for (std::size_t i = 0; i < v0_.size(); ++i) {
        const double v = initialValue(i);
        kind[i] = obstacle_[i] > 0.0 ? kObstacle : v <= 0.0 ? kTarget : kFree;
        if (kind[i] == kFree) largest = std::max(largest, v);
    }
    const auto in = [&](std::size_t i) { return kind[i] == kObstacle; };
    // fn(before i, i, j, after j) for neighbours i, j along axis d; the outer two may
    // be missing. With `edges_only`, just those of different kind, which are few:
    // most blocks and rows of cells are skipped with one comparison.
    const auto forEachPair = [&](int d, bool edges_only, auto&& fn) {
        const std::size_t n = std::size_t(grid.N[d]), none = std::size_t(-1), total = kind.size();
        const bool wrap = grid.bdry[d] == BoundaryType::Periodic;
        std::size_t stride = 1;
        for (int e = grid.dim - 1; e > d; --e) stride *= std::size_t(grid.N[e]);
        const auto alike = [&](std::size_t a, std::size_t b, std::size_t count) {
            return edges_only && std::memcmp(&kind[a], &kind[b], count) == 0;
        };
        for (std::size_t block = 0; block < total; block += n * stride) {
            const auto row = [&](std::size_t p) { return block + p * stride; };
            if (alike(block, row(1), (n - 1) * stride)) continue;   // then the seam is alike too
            for (std::size_t p = 0; p + (wrap ? 0 : 1) < n; ++p) {
                const std::size_t next = row((p + 1) % n);
                if (alike(row(p), next, stride)) continue;
                const std::size_t before = p > 0 ? row(p - 1) : wrap ? row(n - 1) : none;
                const std::size_t after = p + 2 < n ? row(p + 2) : wrap ? row((p + 2) % n) : none;
                for (std::size_t k = 0; k < stride; ++k)
                    if (!edges_only || kind[row(p) + k] != kind[next + k])
                        fn(before == none ? none : before + k, row(p) + k, next + k, after == none ? none : after + k);
            }
        }
    };

    Slopes s;
    double dx = kInfinity, boundary[kMaxDim] = {}, any_boundary = 0.0;
    bool v0_varies[kMaxDim] = {};
    std::vector<double> front;   // slopes of V0 on the free side of its zero level
    for (int d = 0; d < grid.dim; ++d) {
        dx = std::min(dx, grid.dx[d]);
        forEachPair(d, true, [&](std::size_t before, std::size_t i, std::size_t j, std::size_t after) {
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
            forEachPair(d, false, [&](std::size_t, std::size_t i, std::size_t j, std::size_t) {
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

void ObstacleTerm::useScaled(const ObstacleDistance& computed, double slope) {
    distance_ = computed.values();
    for (double& x : distance_) x *= slope;
    for (std::size_t i = 0; i < distance_.size(); ++i) {
        if (!(distance_[i] > 0.0)) continue;
        // The target term is part of V0 here: it may be what is near the obstacle.
        const double ceiling = std::max(initialValue(std::size_t(computed.nearest_free_[i])), 0.0) + 2.0 * distance_[i];
        if (v0_[i] <= ceiling) continue;
        if (smoothed_v0_.empty()) smoothed_v0_ = v0_;
        smoothed_v0_[i] = ceiling;
    }
}

} // namespace detail

ObstacleDistance obstacleDistance(const Grid& grid, const ObstacleMask& mask) {
    const detail::Validator check("hjb::obstacleDistance", grid, false);
    check.grid(grid.dim);
    check.entries("mask", mask.values().size());
    const std::vector<char> blocked(mask.values().begin(), mask.values().end());
    const std::ptrdiff_t n = std::count(blocked.begin(), blocked.end(), 1);
    if (n == std::ptrdiff_t(blocked.size())) check.fail("the mask blocks every point of the grid");
    ObstacleDistance result;
    if (n == 0) result.values_.assign(blocked.size(), -kInfinity);
    else result.values_ = detail::signedDistance(grid, blocked, &result.nearest_free_);
    result.dim_ = grid.dim;
    result.N_ = grid.N;
    result.min_ = grid.min;
    result.dx_ = grid.dx;
    for (int d = 0; d < grid.dim; ++d) result.periodic_[d] = grid.bdry[d] == BoundaryType::Periodic;
    return result;
}

bool ObstacleDistance::fits(const Grid& grid) const {
    if (dim_ == 0) return true;   // the caller's own values
    bool same = dim_ == grid.dim;
    for (int d = 0; same && d < dim_; ++d)
        same = N_[d] == grid.N[d] && min_[d] == grid.min[d] && dx_[d] == grid.dx[d] &&
               periodic_[d] == (grid.bdry[d] == BoundaryType::Periodic);
    return same;
}

} // namespace hjb
