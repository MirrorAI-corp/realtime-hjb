// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Mirror AI, Corp.

#pragma once

/// Reads a solver result (or any other field on a grid) at a continuous state,
/// for example the measured state of a vehicle. The functions allocate no
/// memory unless they throw, keep no state and can be called from several
/// threads, so a control loop can use them directly.

#include "core/array_nd.hpp"
#include "core/grid.hpp"

#include <array>

namespace hjb {

/// True if the grid covers state x (entries beyond grid.dim are ignored).
/// Both ends of a non-periodic dimension belong to the grid, up to round-off. A
/// periodic dimension covers every finite value. NaN and infinity are never covered.
bool contains(const Grid& grid, const std::array<double, kMaxDim>& x) noexcept;

/// Value of `field` at state x by multilinear interpolation between the 2^dim
/// surrounding grid points; periodic dimensions wrap around.
///
/// Accuracy. The interpolation adds an error of at most
/// sum_d dx[d]^2 / 8 * max |d2V/dx_d^2| to the error of the solve. Around a
/// convex reachable set (a disk, say) the interpolated V is too large, so a
/// thin layer of states just inside the set reads V > 0. Keep a margin when the
/// set is unsafe: treat V <= margin, not V <= 0, as unsafe, with a margin that
/// covers the grid error of your problem, for example half a cell when |grad V|
/// is about 1.
///
/// Time-to-reach maps. Where a surrounding grid point is not reached (+inf),
/// the result is +inf. A state inside the reachable set but within one cell of
/// its edge can thus read +inf; decide membership with final_data, not ttr.
/// Infinite points with less than 1e-6 of the weight are left out, so that a
/// state at a grid point gives the value stored there despite round-off.
///
/// Throws std::out_of_range if x is not covered by the grid (see contains()),
/// and std::invalid_argument if the field does not have one value per grid
/// point or is NaN around x. It never returns NaN, which would fail a test
/// like V <= 0 and read as "safe".
double valueAt(const Grid& grid, const ArrayND& field, const std::array<double, kMaxDim>& x);

/// Gradient of `field` at state x: central differences at the surrounding grid
/// points, interpolated like valueAt(). Entries beyond grid.dim are 0.
///
/// At the edge of the grid, and next to infinite values, the difference is
/// one-sided. V has kinks where the optimal control or disturbance switches;
/// within two cells of one the result mixes the gradients of both sides, so its
/// length drops and its direction may belong to neither side. Where a control
/// law needs the sign of a component, treat a component near zero as undecided.
///
/// Throws like valueAt(), and std::invalid_argument also where valueAt() is
/// infinite: a time-to-reach map has no gradient at the edge of the reached
/// region. final_data is finite everywhere and has no such gaps.
std::array<double, kMaxDim> gradientAt(const Grid& grid, const ArrayND& field,
                                       const std::array<double, kMaxDim>& x);

} // namespace hjb
