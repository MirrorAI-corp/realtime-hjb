// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Mirror AI, Corp.

#pragma once

#include <cstddef>
#include <limits>
#include <cmath>

namespace hjb {

/// Maximum supported grid dimensions
constexpr int kMaxDim = 6;

/// Order of the scheme in space and time, for hjb::Solver and for those of the five functions
/// that offer a choice (holonomic and drifter). SolveOptions of the five functions starts
/// with Low and says how accurate the levels are, SolverOptions of hjb::Solver with VeryHigh.
enum class AccuracyLevel {
    Low,       ///< first-order upwind, forward Euler
    Medium,    ///< second-order ENO, second-order Runge-Kutta; in the drifter function the same as Low
    High,      ///< the same as VeryHigh
    VeryHigh   ///< fifth-order WENO, third-order TVD Runge-Kutta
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
/// precisions give the same reachable cells. SolveOptions of the five functions
/// starts with FP64, SolverOptions of hjb::Solver with FP32.
enum class Precision {
    FP64,  ///< Double precision
    FP32   ///< Single precision
};

/// Time-to-reach value for cells the front never reaches
constexpr double kInfinity = std::numeric_limits<double>::infinity();

} // namespace hjb
