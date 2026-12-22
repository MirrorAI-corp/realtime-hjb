// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Mirror AI, Corp.

#pragma once

#ifdef HJB_USE_CUDA

#include "core/grid.hpp"
#include "core/array_nd.hpp"
#include "options.hpp"

namespace hjb {
namespace gpu {

/// Vehicle in a 2D flow field ("drifter"): x' = w(x) + a_max u + b_max d,
/// |u| <= 1 (control), |d| <= 1 (disturbance).
///     H(x, p) = w(x) . p - (a_max - b_max) |p|
/// flow_x and flow_y hold w at every grid cell. Starting from the target as
/// the zero sublevel set of initial_data, SolveResult::ttr is the guaranteed
/// time for a vehicle starting at each cell to reach the target, despite the
/// disturbance. To get the region a vehicle starting at the target can reach
/// instead (forward reachability), pass the negated flow.
///
/// With SolveOptions::initial_labels the solve also tells which of several
/// agents each cell belongs to. "Which agent gets here first", starting from
/// the agents' positions, is forward reachability and needs the negated flow:
///
///     // v0 = min over agents k of |x - p_k| - r;  label[i] = k where v0 <= 0
///     for (int i = 0; i < n; ++i) { fx[i] = -wind_x[i]; fy[i] = -wind_y[i]; }
///     opts.initial_labels = label;
///     auto r = solveGPU_Drifter(grid, v0, opts, fx, fy, speed, 0.0);
///     // r.labels[i]: the first agent to arrive at cell i, after r.ttr[i]
///
/// All agents share one a_max. The labels add 0.2 to 0.4 ms at 200^2 on an RTX
/// 4000 Ada: one pass after the solve follows the optimal trajectories back.
///
/// Scheme: WENO5 + TVD-RK3 (VeryHigh/High) or first-order upwind + forward
/// Euler (Low/Medium), FP32 or FP64. Lax-Friedrichs dissipation with the exact
/// bound |w_i(x)| + |a_max - b_max| at each cell; the time step uses its
/// maximum over the grid. Uses obstacle_sdf, target_sdf and initial_labels.
///
/// Long horizons: with BoundaryType::Extrapolate and WENO5, round-off at the
/// edge of the grid grows, and after about three crossings of the domain
/// (width / |a_max - b_max|) V can fall to zero where nothing is reachable. Use
/// BoundaryType::ExtrapolateClamped, which prevents this, if parts of the
/// domain should stay unreached for that long.
///
/// Throws std::invalid_argument if the grid is not 2D, if initial_data, flow_x
/// or flow_y does not have one finite value per grid cell (in FP32: finite as
/// float), if a_max or b_max is negative or not finite, or if an option is
/// unusable (see SolveOptions). Throws SolveError or CudaError if the solve
/// fails (see error.hpp).
SolveResult solveGPU_Drifter(const Grid& grid, const ArrayND& initial_data,
                             const SolveOptions& opts,
                             const ArrayND& flow_x, const ArrayND& flow_y,
                             double a_max, double b_max);

/// solveGPU_Drifter with opts.accuracy forced to Low.
SolveResult solveGPU_DrifterLow(const Grid& grid, const ArrayND& initial_data,
                                const SolveOptions& opts,
                                const ArrayND& flow_x, const ArrayND& flow_y,
                                double a_max, double b_max);

} // namespace gpu
} // namespace hjb

#endif // HJB_USE_CUDA
