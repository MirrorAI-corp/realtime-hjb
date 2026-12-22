// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Mirror AI, Corp.

#pragma once

#ifdef HJB_USE_CUDA

#include "core/grid.hpp"
#include "core/array_nd.hpp"
#include "options.hpp"

#include <vector>

namespace hjb {
namespace gpu {

/// Pursuit-evasion between two agents in the plane.
///
/// State (x_ego, y_ego, x_obs, y_obs). Our agent, the pursuer (control), moves
/// at speed up to v_ego; the other agent, the evader (disturbance), at speed up
/// to v_obs:
///     H(x, p) = -v_ego |(p0, p1)| + v_obs |(p2, p3)|
/// With the capture set (for example, the two agents closer than r) as the
/// zero sublevel set of initial_data, the result's {V <= 0} is the set of joint
/// states from which our agent can capture the evader within tMax, whatever
/// the evader does.
///
/// Edges. The result at a state is right only if the best runs from there stay
/// inside the grid, so the domain must extend past the region of interest by at
/// least v_obs * tMax on every side. Beyond the edge the solver extrapolates (or
/// wraps around, on BoundaryType::Periodic axes), and states whose evader could
/// run out of the grid are often reported as captured although they are not. If
/// the arena is closed, mask its outermost points as walls instead.
///
/// wall_mask (optional, one entry per grid point): 1 marks a state in which an
/// agent would be inside a wall, 0 a free state. Walls block: from a free state,
/// neither agent can move into a masked one. A wall reaches up to the free grid
/// points next to it. Capture itself is by initial_data alone, also through a
/// wall; make initial_data positive where that should not count.
///   Masked states are not part of the game. They keep their initial value and
/// influence no free state, not even where that value is negative, so do not
/// mask the capture set. ttr there is 0 where initial_data <= 0 and +inf
/// elsewhere, and the value clip does not apply. Give them a positive value to
/// keep them out of counts and plots of {V <= 0}.
///
/// ego_speed_map (optional, N0 * N1 entries, row-major): our agent's speed limit
/// as a function of its own position, instead of v_ego. Values must lie in
/// [0, v_ego].
///
/// Scheme: WENO5 + TVD-RK3 with the Godunov flux, or with global Lax-Friedrichs
/// dissipation if the library is built with HJB_PE4D_GLOBAL_LF; FP32 or FP64.
/// value_clip_lo / value_clip_hi are a guard against runaway values. The clip is
/// widened where it would cut into the range of initial_data, so it does not
/// change which states are captured.
///
/// Throws std::invalid_argument for a wall_mask or ego_speed_map of the wrong
/// length or with other values than the above, for obstacle_sdf or target_sdf,
/// which this solver does not support, and for value_clip_lo >= value_clip_hi;
/// SolveError if the result is not finite. See also hjb/error.hpp.
SolveResult solveGPU_PursuitEvasion4D(const Grid& grid,
                                      const ArrayND& initial_data,
                                      const SolveOptions& opts,
                                      double v_ego,
                                      double v_obs,
                                      const std::vector<double>& wall_mask = {},
                                      const std::vector<double>& ego_speed_map = {});

} // namespace gpu
} // namespace hjb

#endif
