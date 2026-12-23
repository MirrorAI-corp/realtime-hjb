// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Mirror AI, Corp.

#pragma once

#ifdef HJB_USE_CUDA

#include "core/grid.hpp"
#include "core/array_nd.hpp"
#include "error.hpp"
#include "options.hpp"

namespace hjb {
namespace gpu {

// Both solvers integrate dV/ds = H(x, grad V) from V(x, 0) = initial_data,
// where s is the time to go and H = min over |u| <= inputBound of p . f(x, u):
// the control u drives the state into the target {initial_data <= 0}.
// SolveResult::ttr is the minimum time to reach it.
//
// They run in FP64 whatever opts.precision says, and read opts.tMax, factorCFL,
// computeTTR, restrictUpdate, obstacles and target_sdf.
//
// Exceptions: std::invalid_argument, before any GPU work, if
//   - the grid is not 2D, or was not built with Grid::create,
//   - initial_data does not have grid.total_points finite entries,
//   - obstacles or target_sdf is neither empty nor of that length, or holds
//     NaN, +infinity (obstacles) or -infinity (target),
//   - obstacles blocks every point, or was computed for another grid,
//   - opts.tMax or inputBound is negative or not finite, or opts.factorCFL is
//     outside (0, 1],
//   - the horizon needs more than 1e8 time steps;
// CudaError if a CUDA call or kernel launch fails, for example when device
// memory runs out; SolveError if the value function overflowed. After an
// exception all device memory is free again and the solve can be repeated.

/// Holonomic vehicle in 2D: x' = u, |u| <= inputBound.
/// Hamiltonian H(x, p) = -inputBound * |p|, optimal control
/// u = -inputBound * p / |p|. The target grows at speed inputBound, so ttr is
/// the distance to it divided by inputBound.
/// Scheme, set by opts.accuracy: WENO5 + TVD-RK3 (VeryHigh, High), ENO2 +
/// TVD-RK2 (Medium) or first-order upwind (Low); global Lax-Friedrichs.
SolveResult solveGPU_HolonomicL2(const Grid& grid, const ArrayND& initial_data,
                                 const SolveOptions& opts, double inputBound);

/// Double integrator in 2D: state (position, velocity), x1' = x2, x2' = u,
/// |u| <= inputBound. Hamiltonian H(x, p) = x2 * p1 - inputBound * |p2|,
/// optimal control u = -inputBound * sign(p2).
/// Always WENO5 + TVD-RK3, with per-cell Lax-Friedrichs bounds (|x2|,
/// inputBound); opts.accuracy is not used. The position may be periodic, for a
/// rotary joint or a circular track. A periodic velocity throws
/// std::invalid_argument.
SolveResult solveGPU_DoubleIntegrator2D(const Grid& grid, const ArrayND& initial_data,
                                        const SolveOptions& opts, double inputBound);

} // namespace gpu
} // namespace hjb

#endif // HJB_USE_CUDA
