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

/// Scheme order. The GPU solvers implement two of these: Low (first-order
/// upwind, forward Euler) and VeryHigh (fifth-order WENO, third-order TVD
/// Runge-Kutta). High is treated as VeryHigh; Medium is second-order ENO for
/// the holonomic solver and first order elsewhere.
enum class AccuracyLevel {
    Low,
    Medium,
    High,
    VeryHigh
};

/// Lax-Friedrichs dissipation type (reserved; see SolveOptions::dissipation)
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
    /// like a target there; see "Grid and boundaries" in docs/concepts.md.
    Extrapolate,
    /// Wrap around, for angles and other cyclic coordinates.
    Periodic,
    /// Like Extrapolate, but a positive V that falls towards the edge stays
    /// constant beyond it, so nothing outside the grid can act as a target. Use
    /// it for reach problems where the target or the vehicle is enclosed by
    /// obstacles. It can miss states that are only reachable by leaving the grid.
    ExtrapolateClamped
};

/// Floating-point precision of the GPU solve. FP32 is the real-time mode:
/// on consumer GPUs, where FP64 runs at 1/64 of the FP32 rate, it is 20 to 30
/// times faster, and the reachable set differs from FP64 by at most a thin
/// band of cells along its boundary.
enum class Precision {
    FP64,  ///< Double precision (default)
    FP32   ///< Single precision
};

/// Time-to-reach value for cells the front never reaches
constexpr double kInfinity = std::numeric_limits<double>::infinity();

} // namespace hjb
