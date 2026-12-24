// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Mirror AI, Corp.

#pragma once

/// Host-side argument checks shared by all solvers. Everything here throws
/// std::invalid_argument with the solver and argument name in the message.
///
/// The solvers report "not reached" as V > 0, which a caller may read as
/// "safe". A bad argument must therefore never produce a plausible result.

#include "hjb/core/array_nd.hpp"
#include "hjb/core/grid.hpp"
#include "hjb/options.hpp"

#include <cstddef>
#include <string>
#include <vector>

namespace hjb {
namespace detail {

class Validator {
public:
    /// `solver` is the public function name, used in messages. With
    /// `single_precision`, values must also be finite after conversion to float.
    Validator(const char* solver, const Grid& grid, bool single_precision);

    /// Grid of the right dimension, V0 of the right size and finite, usable
    /// tMax and factorCFL, obstacles / target_sdf of the right size without NaN
    /// (or empty), obstacles for this grid and with a free point. With
    /// `constraints_supported == false` obstacles and a non-empty target_sdf are
    /// rejected instead.
    void problem(int dim, const ArrayND& initial_data, const SolveOptions& opts,
                 bool constraints_supported = true) const;

    /// A grid of `dim` dimensions that Grid::create could have made.
    void grid(int dim) const;

    /// One entry per grid point.
    void entries(const char* name, std::size_t size) const;

    /// Finite and not negative.
    void speed(const char* name, double value) const;

    /// Exactly `n` entries, all finite.
    void field(const char* name, const double* data, std::size_t size, std::size_t n) const;

    /// Largest stable time step, factorCFL / wavespeed, where `wavespeed` is
    /// the sum over dimensions of max |dH/dp_i| / dx_i. Returns tMax when the
    /// system does not move. Throws if the horizon would need more than
    /// kMaxSteps steps, which in practice means a wrong unit or a corrupt input.
    double timeStep(const SolveOptions& opts, double wavespeed) const;

    static constexpr double kMaxSteps = 1e8;

    [[noreturn]] void fail(const std::string& message) const;

private:
    void constraint(const char* name, const std::vector<double>& data, double unused_sign) const;

    const char* solver_;
    const Grid& grid_;
    double max_abs_;   // largest finite value of the solve's precision
};

} // namespace detail
} // namespace hjb
