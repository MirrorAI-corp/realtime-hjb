// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Mirror AI, Corp.

#pragma once

#include "types.hpp"
#include <array>
#include <vector>
#include <cassert>

namespace hjb {

/// N-dimensional rectilinear grid
struct Grid {
    int dim = 0;                              ///< Number of dimensions
    std::array<int, kMaxDim> N{};             ///< Points per dimension
    std::array<double, kMaxDim> dx{};         ///< Grid spacing
    std::array<double, kMaxDim> min{};        ///< Domain lower bounds
    std::array<double, kMaxDim> max{};        ///< Domain upper bounds
    std::array<BoundaryType, kMaxDim> bdry{}; ///< Boundary type per dim
    int total_points = 0;                     ///< Product of N[0..dim-1]

    /// Coordinate of every point: xs[d][i] == coord(d, idx[d]) for the
    /// multi-index idx of point i. Filled for up to 4 dimensions and empty beyond,
    /// where it would take far more memory than the solve; use unflatIndex() and
    /// coord() there.
    ///
    /// xs takes 8 * dim * total_points bytes: 25 MB for 101^3 points, 216 MB for
    /// 51^4. Copying a Grid copies it, so pass grids by reference. The library
    /// itself only uses coord(); a program that does not read xs can release
    /// the memory with `grid.xs = {}`.
    std::vector<std::vector<double>> xs;

    /// Create a grid. Throws std::invalid_argument unless 1 <= dim <= 6 and,
    /// in every dimension, min < max (both finite), N >= 2 and the points are
    /// distinct in double precision, with at most 2^31 - 1 points in total. With
    /// fill_xs = false, xs stays empty.
    static Grid create(int dim,
                       const std::array<double, kMaxDim>& gmin,
                       const std::array<double, kMaxDim>& gmax,
                       const std::array<int, kMaxDim>& gN,
                       const std::array<BoundaryType, kMaxDim>& gbdry,
                       bool fill_xs = true);

    /// A copy with an empty xs, which takes no memory.
    Grid withoutXs() const;

    /// Flat index from multi-index (row-major: last dimension varies fastest)
    int flatIndex(const int* idx) const;

    /// Multi-index from flat index
    void unflatIndex(int flat, int* idx) const;

    /// 2D specialization
    int flatIndex2D(int i, int j) const { return i * N[1] + j; }
    void unflatIndex2D(int flat, int& i, int& j) const {
        i = flat / N[1];
        j = flat % N[1];
    }

    /// 3D specialization
    int flatIndex3D(int i, int j, int k) const {
        return (i * N[1] + j) * N[2] + k;
    }

    /// Coordinate value along dimension d at grid index i
    double coord(int d, int i) const {
        return min[d] + i * dx[d];
    }
};

} // namespace hjb
