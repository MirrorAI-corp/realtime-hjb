// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Mirror AI, Corp.

#pragma once

/// Limits the height of obstacles during a solve.
///
/// obstacle_sdf should be a signed distance, but masks of a large height H get
/// passed too, and the undershoot of WENO5 beside an obstacle and the rounding
/// errors there grow with H. Only the sign of an obstacle decides what is reached.
/// The Hamiltonians are homogeneous in grad V, so cutting all data at a height
/// h > 0 cuts the solution at h and changes nothing below. With h = the largest
/// |V0| outside the obstacles, which V does not exceed there, the cut touches no
/// value outside them, and a tall mask does no more harm than one of height h.

#include "hjb/core/types.hpp"
#include "hjb/options.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <vector>

namespace hjb {
namespace detail {

class ObstacleHeight {
public:
    /// Arguments that Validator::problem() has accepted. Keeps references.
    ObstacleHeight(const std::vector<double>& v0, const SolveOptions& opts)
        : v0_(v0), obstacle_(opts.obstacle_sdf), target_(opts.target_sdf) {
        double largest = 0.0;
        for (std::size_t i = 0; i < obstacle_.size(); ++i)
            if (!(obstacle_[i] > 0.0)) largest = std::max(largest, std::fabs(start(i)));
        if (largest > 0.0) height_ = largest;
    }

    /// The height h, or infinity if there is nothing to limit.
    double value() const { return height_; }

    /// Undoes the cut in the result: a cell inside an obstacle whose V still sits
    /// at the limit, up to round-off, gets its value at time 0 back.
    template <typename T>
    void restore(std::vector<double>& v) const {
        if (height_ == kInfinity) return;
        const double limit = height_ * (1.0 - 1e-6);
        for (std::size_t i = 0; i < obstacle_.size(); ++i)
            if (obstacle_[i] > 0.0 && v[i] >= limit && start(i) > v[i]) v[i] = double(T(start(i)));
    }

private:
    /// V at time 0: V0 with the target and obstacle terms.
    double start(std::size_t i) const {
        const double v = target_.empty() ? v0_[i] : std::min(v0_[i], target_[i]);
        return std::max(v, obstacle_[i]);
    }

    const std::vector<double>&v0_, &obstacle_, &target_;
    double height_ = kInfinity;
};

} // namespace detail
} // namespace hjb
