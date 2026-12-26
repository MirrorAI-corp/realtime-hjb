// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Mirror AI, Corp.

#pragma once

/// The obstacles of SolveOptions in the form that a solve needs.
///
/// Only the sign of an obstacle decides what is reached, but the scheme needs a
/// distance about as steep as V0 at the front. Beside a much steeper obstacle, such
/// as a mask or a distance in another unit, WENO5 undershoots, V becomes negative in
/// free cells, and those act as targets. A much flatter one lets the front through
/// thin walls.
///
/// A mask is converted by obstacleDistance(). Such a distance is then made twice as
/// steep as V0, whether the caller or the solve computed it. V0 may jump at the
/// obstacle too, so inside it is kept from rising faster than twice that above its
/// value at the nearest free cell.
///
/// A distance that the caller made is used as it is, with V0, if both fit. If not,
/// only its sign is used, as if it were a mask.
///
/// Obstacles are also cut at the largest |V0| outside them. The Hamiltonians are
/// homogeneous in grad V, so cutting all data at a height h > 0 cuts the solution
/// at h and changes nothing below, and V does not exceed that value outside. It
/// keeps the numbers near a steep obstacle small.

#include "hjb/core/array_nd.hpp"
#include "hjb/core/grid.hpp"
#include "hjb/obstacles.hpp"
#include "hjb/options.hpp"

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <vector>

namespace hjb {
namespace detail {

class ObstacleTerm {
public:
    /// Arguments that Validator::problem() has accepted. Keeps references.
    ObstacleTerm(const Grid& grid, const ArrayND& initial_data, const SolveOptions& opts);

    /// The values to solve with; empty if there is no obstacle.
    const std::vector<double>& values() const { return distance_.empty() ? obstacle_ : distance_; }

    /// True if at least one cell is blocked.
    bool blocks() const { return blocks_; }

    /// The V0 to solve with.
    const std::vector<double>& initialData() const { return smoothed_v0_.empty() ? v0_ : smoothed_v0_; }

    /// True if values() are not the caller's, but follow a distance from obstacleDistance().
    bool converted() const { return !distance_.empty(); }

    /// Height to cut the data at, or infinity if there is nothing to cut.
    double height() const { return height_; }

    /// Puts the result back in terms of the caller's data. V becomes at least the
    /// distance and, outside obstacles, at most target_sdf. A cell inside an
    /// obstacle whose V still sits at the cut, up to round-off, gets its value at
    /// time 0, and where V cannot have grown it is no higher than at time 0.
    template <typename T>
    void restore(std::vector<double>& v) const {
        if (obstacle_.empty()) return;
        const double cut = height_ * (1.0 - 1e-6);
        for (std::size_t i = 0; i < v.size(); ++i) {
            const double start = double(T(startValue(i)));
            if (obstacle_[i] > 0.0 && v[i] >= cut) v[i] = std::max(v[i], start);
            if (!converted()) continue;
            if (!target_.empty()) v[i] = std::min(v[i], double(T(target_[i])));
            v[i] = at_start_ ? start : std::max(v[i], double(T(obstacle_[i])));
            if (never_grows_) v[i] = std::min(v[i], start);
        }
    }

private:
    /// V0 with the target term, and V at time 0, which has the obstacle term too.
    double initialValue(std::size_t i) const { return target_.empty() ? v0_[i] : std::min(v0_[i], target_[i]); }
    double startValue(std::size_t i) const { return std::max(initialValue(i), obstacle_[i]); }

    /// Changes per unit of length between neighbours.
    struct Slopes {
        double v0 = 0.0;                 ///< of V0 just outside the target, a low quantile
        double obstacle = 0.0;           ///< of the distance where it crosses zero, the largest
        double v0_into_obstacle = 0.0;   ///< of V0 from a free cell up into an obstacle, the largest
    };
    Slopes slopes(const Grid& grid) const;
    void useScaled(const ObstacleDistance& computed, double slope);

    const std::vector<double>&v0_, &target_;
    const ObstacleDistance from_mask_;     // if the caller gave a mask
    const ObstacleDistance& given_;        // from_mask_ or the caller's distance
    const std::vector<double>& obstacle_;  // its values
    std::vector<double> distance_, smoothed_v0_;
    double height_ = kInfinity;
    bool at_start_, never_grows_, blocks_ = false;
};

/// A message on stderr the first time it is called, from any thread.
struct OneTimeWarning {
    const char* text;
    std::atomic<bool> given{false};
    void operator()();
};
extern OneTimeWarning mask_warning, misfit_warning;

/// Distance of every cell with inside[i] != 0 to the nearest cell with 0, and of
/// every other cell to the nearest with inside[i] != 0, less half the smallest
/// spacing; positive inside. Halfway between two cells of different kind it is 0.
/// Periodic axes wrap. Needs cells of both kinds. `nearest_free`, if given, receives
/// the nearest cell with 0 for every cell.
std::vector<double> signedDistance(const Grid& grid, const std::vector<char>& inside, std::vector<int>* nearest_free = nullptr);

} // namespace detail
} // namespace hjb
