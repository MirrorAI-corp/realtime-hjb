// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Mirror AI, Corp.

#include "hjb/core/grid.hpp"

#include <algorithm>
#include <climits>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>

namespace hjb {

Grid Grid::create(int dim,
                  const std::array<double, kMaxDim>& gmin,
                  const std::array<double, kMaxDim>& gmax,
                  const std::array<int, kMaxDim>& gN,
                  const std::array<BoundaryType, kMaxDim>& gbdry,
                  bool fill_xs) {
    if (dim < 1 || dim > kMaxDim)
        throw std::invalid_argument("Grid::create: dim must be between 1 and " + std::to_string(kMaxDim));
    long long total = 1;
    for (int d = 0; d < dim; d++) {
        if (!std::isfinite(gmin[d]) || !std::isfinite(gmax[d]) || !(gmin[d] < gmax[d]) ||
            !std::isfinite(gmax[d] - gmin[d]))
            throw std::invalid_argument("Grid::create: need finite min < max in every dimension");
        if (gN[d] < 2)
            throw std::invalid_argument("Grid::create: need at least 2 points in every dimension");
        total *= gN[d];
        if (total > INT_MAX)
            throw std::invalid_argument("Grid::create: more than 2^31 - 1 grid points; use fewer per dimension");
    }

    Grid g;
    g.dim = dim;
    g.min = gmin;
    g.max = gmax;
    g.N = gN;
    g.bdry = gbdry;

    for (int d = 0; d < dim; d++) {
        // Periodic dims tile the domain with `gN[d]` cells of equal width:
        // grid points lie at gmin + i*dx for i=0..gN-1; gmax is identified
        // with gmin (one full period later). Non-periodic dims include both
        // endpoints as distinct points.
        if (gbdry[d] == BoundaryType::Periodic) {
            g.dx[d] = (gmax[d] - gmin[d]) / gN[d];
        } else {
            g.dx[d] = (gmax[d] - gmin[d]) / (gN[d] - 1);
        }
        const double magnitude = std::max(std::fabs(gmin[d]), std::fabs(gmax[d]));
        if (!(g.dx[d] > 4 * std::numeric_limits<double>::epsilon() * magnitude) ||
            !std::isfinite(g.coord(d, gN[d] - 1)))
            throw std::invalid_argument("Grid::create: the points between min and max are not distinct finite "
                                        "numbers in double precision");
    }
    g.total_points = static_cast<int>(total);

    if (dim > 4 || !fill_xs) return g;   // see the comment at Grid::xs

    // Coordinate arrays: xs[d] repeats a block in which each coordinate of
    // dimension d fills `run` consecutive entries.
    g.xs.resize(dim);
    std::size_t run = 1;
    for (int d = dim - 1; d >= 0; d--) {
        std::vector<double> block;
        block.reserve(run * gN[d]);
        for (int i = 0; i < gN[d]; i++) block.insert(block.end(), run, g.coord(d, i));
        run = block.size();
        if (d == 0) {
            g.xs[d] = std::move(block);
            break;
        }
        g.xs[d].reserve(total);
        for (long long n = 0; n < total; n += static_cast<long long>(run))
            g.xs[d].insert(g.xs[d].end(), block.begin(), block.end());
    }

    return g;
}

Grid Grid::withoutXs() const {
    Grid g;
    g.dim = dim;
    g.N = N;
    g.dx = dx;
    g.min = min;
    g.max = max;
    g.bdry = bdry;
    g.total_points = total_points;
    return g;
}

int Grid::flatIndex(const int* idx) const {
    int flat = 0;
    int stride = 1;
    for (int d = dim - 1; d >= 0; d--) {
        flat += idx[d] * stride;
        stride *= N[d];
    }
    return flat;
}

void Grid::unflatIndex(int flat, int* idx) const {
    for (int d = dim - 1; d >= 0; d--) {
        idx[d] = flat % N[d];
        flat /= N[d];
    }
}

} // namespace hjb
