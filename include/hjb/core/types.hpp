// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Mirror AI, Corp.

#pragma once

#include <cstddef>
#include <limits>
#include <cmath>

// Host/device annotation macros
#ifdef __CUDACC__
#define HJB_HD __host__ __device__
#define HJB_D  __device__
#else
#define HJB_HD
#define HJB_D
#endif

namespace hjb {

/// Maximum supported grid dimensions
constexpr int kMaxDim = 4;

/// Scheme order, for the solvers that offer a choice (holonomic and drifter):
/// Low (first-order upwind, forward Euler, the default) or VeryHigh
/// (fifth-order WENO, third-order TVD Runge-Kutta). High is treated as
/// VeryHigh; Medium is second-order ENO for the holonomic solver and first
/// order for the drifter. See SolveOptions::accuracy for how accurate they are.
enum class AccuracyLevel {
    Low,
    Medium,
    High,
    VeryHigh
};

/// Lax-Friedrichs dissipation type (reserved, has no effect; see
/// SolveOptions::dissipation)
enum class DissipationType {
    Global,     ///< Global Lax-Friedrichs (GLF)
    Local,      ///< Local Lax-Friedrichs (LLF)
    LocalLocal  ///< Local-Local Lax-Friedrichs (LLLF)
};

/// What the solver assumes beyond the edge of the grid, per dimension.
enum class BoundaryType {
    /// Continue the line through the two outermost points. Exact for a front
    /// that moves straight out of the domain. Where V is positive and falls
    /// towards the edge, the line reaches zero outside the grid, which acts
    /// like a target there. This happens beside and behind obstacles, and with
    /// WENO5 on horizons of about three domain crossings or more; see "Grid and
    /// boundaries" in docs/concepts.md.
    Extrapolate,
    /// Wrap around, for angles and other cyclic coordinates.
    Periodic,
    /// Like Extrapolate, but a positive V that falls towards the edge stays
    /// constant beyond it, so nothing outside the grid can act as a target. Use
    /// it whenever there are obstacles, and on long horizons. It can miss states
    /// near the edge that are only reachable by leaving the grid.
    ExtrapolateClamped
};

/// Floating-point precision of the GPU solve. FP32 is the real-time mode:
/// on consumer GPUs, where FP64 runs at 1/64 of the FP32 rate, it is 15 to 30
/// times faster with WENO5. On the problems of docs/performance.md both
/// precisions give the same reachable cells.
enum class Precision {
    FP64,  ///< Double precision (default)
    FP32   ///< Single precision
};

/// Time-to-reach value for cells the front never reaches
constexpr double kInfinity = std::numeric_limits<double>::infinity();

} // namespace hjb
