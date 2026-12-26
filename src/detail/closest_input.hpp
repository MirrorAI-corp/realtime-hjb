// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Mirror AI, Corp.

#pragma once

/// The optimisation problem of a safety filter: the point w closest to a wanted one, where w consists
/// of unit balls (an interval is a ball with one component) and has to satisfy linear constraints.

#include <vector>

namespace hjb {
namespace detail {

/// offset + normal . w >= 0
struct HalfSpace {
    double offset;
    std::vector<double> normal;
};

struct ClosestInput {
    std::vector<double> w;
    /// Some constraint cannot be satisfied by any w. Then w satisfies the others, and the largest shortfall of
    /// those, as a part of what w can change, is as small as possible.
    bool impossible;
    /// Each of the others can be satisfied, but not all together. Then their largest shortfall counts, and
    /// the impossible ones do not.
    bool contradiction;
    /// |w - closest one| is at most this: 0 if one constraint alone limits w, else about 1e-5.
    double error;

    /// w satisfies all constraints, up to 1e-6 of the most that w can change their left sides.
    bool feasible() const { return !impossible && !contradiction; }
};

/// `sizes` are the numbers of components of the balls, one after the other in w. `wanted` is in all of them.
ClosestInput closestInput(const std::vector<int>& sizes, const std::vector<double>& wanted, const std::vector<HalfSpace>& constraints);

} // namespace detail
} // namespace hjb
