// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Mirror AI, Corp.

#pragma once

#include "core/grid.hpp"
#include "core/array_nd.hpp"
#include "options.hpp"

#ifdef HJB_USE_CUDA

namespace hjb {
namespace gpu {

/// Air3D collision-avoidance game (Mitchell, Bayen and Tomlin, IEEE TAC 2005).
///
/// State (x, y, psi): the pursuer's position and heading relative to the
/// evader, in radians. The evader (control) turns at |omega_e| <= omega_max to
/// avoid collision, the pursuer (disturbance) at |omega_p| <= omega_max to
/// cause it:
///     x'   = -v_a + v_b cos(psi) + omega_e y
///     y'   =        v_b sin(psi) - omega_e x
///     psi' = omega_p - omega_e
///     H(x, p) = (-v_a + v_b cos psi) p0 + v_b sin(psi) p1
///               + omega_max |y p0 - x p1 - p2| - omega_max |p2|
/// With the collision set as the zero sublevel set of initial_data, the
/// result's {V <= 0} is the backward reachable tube: states from which the
/// pursuer can force a collision within tMax. States with V > 0 are safe for
/// that long.
///
/// Grid: 3D, with x and y in dimensions 0 and 1, and psi in dimension 2, which
/// must be Periodic and span 2 pi, starting anywhere ([0, 2 pi) or [-pi, pi)).
///
/// No-go regions: a further unsafe region in the relative coordinates belongs
/// in the initial data,
///     initial_data[i] = std::min(collision[i], no_go_sdf[i]);
/// Do not pass it as SolveOptions::obstacle_sdf. That option takes states out
/// of the tube, and here the tube is the unsafe set, so the states inside the
/// region would be reported as safe.
///
/// Scheme: WENO5 + TVD-RK3 with per-cell Lax-Friedrichs bounds, in FP32 or
/// FP64, whatever SolveOptions::accuracy says. Uses obstacle_sdf and
/// target_sdf when given. `verbose` prints one line before and one after the
/// solve.
///
/// Throws std::invalid_argument, before any GPU work, for a grid that does not
/// fit the description above, arrays of the wrong length, numbers that are not
/// finite in the chosen precision, negative v_a, v_b, omega_max or tMax, and
/// factorCFL outside (0, 1]. Throws CudaError if a CUDA call fails and
/// SolveError if the result is not finite (see error.hpp).
SolveResult solveGPU_Air3D(const Grid& grid, const ArrayND& initial_data,
                           const SolveOptions& opts,
                           double v_a, double v_b, double omega_max);

} // namespace gpu
} // namespace hjb

#endif
