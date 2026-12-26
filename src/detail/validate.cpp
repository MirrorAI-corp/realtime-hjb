// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Mirror AI, Corp.

#include "detail/validate.hpp"

#include <algorithm>
#include <cfloat>
#include <climits>
#include <cmath>
#include <sstream>
#include <stdexcept>
#include <variant>

namespace hjb {
namespace detail {

Validator::Validator(const char* solver, const Grid& grid, bool single_precision)
    : solver_(solver), grid_(grid), max_abs_(single_precision ? double(FLT_MAX) : DBL_MAX) {}

void Validator::fail(const std::string& message) const {
    throw std::invalid_argument(std::string(solver_) + ": " + message);
}

void Validator::grid(int dim) const {
    if (grid_.dim != dim)
        fail("needs a " + std::to_string(dim) + "D grid, got " + std::to_string(grid_.dim) + "D");
    long long total = 1;
    for (int d = 0; d < dim; ++d) {
        if (grid_.N[d] < 2 || !std::isfinite(grid_.min[d]) || !std::isfinite(grid_.dx[d]) || !(grid_.dx[d] > 0))
            fail("the grid is not valid; build it with Grid::create");
        total *= grid_.N[d];
        // The kernels index cells with int and round the launch size up to a
        // whole block of at most 256 threads.
        constexpr int kMostPoints = INT_MAX - 256;
        if (total > kMostPoints)
            fail("the grid has too many points for one solve, which takes at most " + std::to_string(kMostPoints) +
                 "; use fewer per dimension");
    }
    if (total != grid_.total_points) fail("the grid is not valid; build it with Grid::create");
}

void Validator::problem(int dim, const ArrayND& initial_data, const SolveOptions& opts,
                        bool constraints_supported) const {
    grid(dim);
    field("initial_data", initial_data.data(), std::size_t(initial_data.size()), std::size_t(grid_.total_points));

    if (!std::isfinite(opts.tMax) || opts.tMax < 0)
        fail("tMax must be finite and not negative, got " + std::to_string(opts.tMax));
    if (!(opts.factorCFL > 0) || !(opts.factorCFL <= 1))
        fail("factorCFL must be in (0, 1], got " + std::to_string(opts.factorCFL));

    const bool obstacles = !std::visit([](const auto& o) { return o.empty(); }, opts.obstacles);
    if (!constraints_supported && (obstacles || !opts.target_sdf.empty()))
        fail("obstacles and target_sdf are not supported by this solver (see docs/solvers.md)");
    // An entry that never takes effect may be infinite: -inf means "no
    // obstacle here", +inf "no target here".
    constraint("target_sdf", opts.target_sdf, +1.0);
    if (!obstacles) return;
    bool any_free = false;
    if (const auto* distance = std::get_if<ObstacleDistance>(&opts.obstacles)) {
        const std::vector<double>& d = distance->values();
        constraint("obstacles", d, -1.0);
        if (!distance->fits(grid_)) fail("obstacles is the distance for another grid; compute it for this one with obstacleDistance");
        any_free = *std::min_element(d.begin(), d.end()) <= 0.0;
    } else {
        const std::vector<bool>& blocked = std::get<ObstacleMask>(opts.obstacles).values();
        entries("obstacles", blocked.size());
        any_free = std::find(blocked.begin(), blocked.end(), false) != blocked.end();
    }
    if (!any_free) fail("obstacles block every point of the grid; a distance must be negative outside obstacles");
}

void Validator::entries(const char* name, std::size_t size) const {
    if (size != std::size_t(grid_.total_points))
        fail(std::string(name) + " has " + std::to_string(size) + " entries, the grid has " +
             std::to_string(grid_.total_points) + " points");
}

void Validator::constraint(const char* name, const std::vector<double>& data, double unused_sign) const {
    if (data.empty()) return;
    entries(name, data.size());
    for (std::size_t i = 0; i < data.size(); ++i) {
        // Rejects NaN and the infinity (or float overflow) that would take effect.
        if (!(data[i] * unused_sign >= -max_abs_)) {
            std::ostringstream m;
            m << name << "[" << i << "] = " << data[i] << " is not usable; use "
              << (unused_sign < 0 ? "a finite value inside obstacles (-infinity is allowed where there is none)"
                                  : "a finite value inside targets (+infinity is allowed where there is none)");
            fail(m.str());
        }
    }
}

void Validator::speed(const char* name, double value) const {
    if (!(value >= 0) || !(value <= max_abs_))
        fail(std::string(name) + " must be finite and not negative, got " + std::to_string(value));
}

void Validator::field(const char* name, const double* data, std::size_t size, std::size_t n) const {
    if (size != n)
        fail(std::string(name) + " has " + std::to_string(size) + " entries, expected " + std::to_string(n));
    for (std::size_t i = 0; i < n; ++i) {
        if (!(std::fabs(data[i]) <= max_abs_)) {
            std::ostringstream m;
            m << name << "[" << i << "] = " << data[i] << " is not finite"
              << (std::isfinite(data[i]) ? " in single precision" : "");
            fail(m.str());
        }
    }
}

double Validator::timeStep(const SolveOptions& opts, double wavespeed) const {
    if (wavespeed == 0 || (opts.tMax == 0 && wavespeed > 0)) return opts.tMax;   // no step needed
    const double dt = opts.factorCFL / wavespeed;
    if (!(dt > 0) || !(opts.tMax <= kMaxSteps * dt)) {   // also NaN
        std::ostringstream m;
        m << "tMax = " << opts.tMax << " needs more than " << kMaxSteps << " time steps of " << dt
          << "; check the units of tMax, the speeds and the grid";
        fail(m.str());
    }
    return dt;
}

} // namespace detail
} // namespace hjb
