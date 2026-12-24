// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Mirror AI, Corp.

#pragma once

/// Obstacles for SolveOptions::obstacles, as a mask or as a distance. The solvers
/// need a distance. Masks and distances are different types because one in place of
/// the other gives wrong results: beside the jump of a mask, WENO5 creates targets
/// where there are none.

#include "core/grid.hpp"
#include "core/types.hpp"

#include <array>
#include <utility>
#include <vector>

namespace hjb {

namespace detail { class ObstacleTerm; }

/// The blocked grid points: one entry per point, true inside an obstacle.
class ObstacleMask {
public:
    ObstacleMask() = default;
    explicit ObstacleMask(std::vector<bool> blocked) : blocked_(std::move(blocked)) {}

    const std::vector<bool>& values() const { return blocked_; }
    bool empty() const { return blocked_.empty(); }

private:
    std::vector<bool> blocked_;
};

/// The distance to the edge of the nearest obstacle at every grid point, positive
/// inside obstacles and negative outside. The shapes of level_set/shapes.hpp have
/// the opposite sign.
class ObstacleDistance {
public:
    ObstacleDistance() = default;

    /// A distance of your own, in the units of initial_data. -infinity is allowed
    /// where there is no obstacle. It keeps the edge to a fraction of a cell, which
    /// obstacleDistance() cannot. If it is more than 6 times as steep as
    /// initial_data at the front, or less than a quarter as steep, it is probably no
    /// distance or has another unit. The solve then uses only its sign, computes the
    /// distance from that, and says so once on stderr.
    explicit ObstacleDistance(std::vector<double> values) : values_(std::move(values)) {}

    const std::vector<double>& values() const { return values_; }
    bool empty() const { return values_.empty(); }

    /// False if obstacleDistance() computed this for another grid. The boundary type
    /// matters only as periodic or not.
    bool fits(const Grid& grid) const;

private:
    friend ObstacleDistance obstacleDistance(const Grid& grid, const ObstacleMask& mask);
    friend class detail::ObstacleTerm;

    std::vector<double> values_;
    // Set by obstacleDistance() only: the nearest free point of every point, and the grid.
    std::vector<int> nearest_free_;
    int dim_ = 0;
    std::array<int, kMaxDim> N_{};
    std::array<double, kMaxDim> min_{}, dx_{};
    std::array<bool, kMaxDim> periodic_{};
};

/// The distance for a mask, in the units of the grid's axes. The edge lies half the
/// smallest spacing outside the blocked points. Periodic axes wrap around.
///
/// Compute it once per map and keep it: it takes 1 ms on a 200 x 200 grid and 50 ms
/// on 101^3. It stays valid when initial_data changes, also in scale, but only for
/// this grid.
///
/// Throws std::invalid_argument if the mask does not have one entry per grid point,
/// or if every point is blocked.
ObstacleDistance obstacleDistance(const Grid& grid, const ObstacleMask& mask);

} // namespace hjb
