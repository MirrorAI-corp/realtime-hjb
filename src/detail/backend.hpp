// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Mirror AI, Corp.

#pragma once

/// What computes V for a Solver: generated kernels on the GPU, or the CPU in double
/// precision, which reads the formulas instead of a program that was made from them and is
/// therefore a check of that program.

#include "detail/kernel_source.hpp"
#include "detail/march.hpp"
#include "detail/nodes.hpp"
#include "detail/question.hpp"
#include "hjb/solver.hpp"

#include <memory>
#include <string>
#include <vector>

namespace hjb {
namespace detail {

/// What the scheme needs to know about the sets of a Question on this grid.
struct Tuning {
    /// For weno5_pair() along each axis.
    double epsilon[kMaxDim] = {1e-6, 1e-6, 1e-6, 1e-6, 1e-6, 1e-6};
    /// For withEdge(): the room and depth of a danger, 0 for a target that is wanted.
    double target_room = 0.0;
    /// The constraint is wall_slope * Question::wall. Only its sign matters, see stage.hpp.
    double wall_slope = 1.0, wall_room = 0.0, wall_depth = 0.0;
};

class SolverBackend {
public:
    virtual ~SolverBackend() = default;

    /// Takes new values of parameters, given by a bit for each, and of all tables if `fields`.
    /// `nodes` knows the values. For the next start().
    virtual void load(const NodeSearch& nodes, std::uint64_t parameters, bool fields) = 0;

    /// V with no time to go.
    virtual void start(const Schedule& schedule, const Tuning& tuning) = 0;
    /// Goes on to the time to go `to` and returns the number of steps.
    virtual int advance(double to) = 0;

    /// Keeps V for movement(), which says how far the edge of {V <= 0} has moved since, in
    /// grid steps, or how much V has changed or grown at most, in units of `step`. Only for
    /// data that do not change over time.
    virtual void remember() = 0;
    virtual double movement(double step, Movement what) = 0;

    /// Copies V, and returns how many values are not finite. If none is, `largest` is the largest |V|.
    virtual std::size_t values(std::vector<double>& out, double& largest) = 0;
    virtual void arrivals(std::vector<double>& out) = 0;

    /// The program for the GPU, null on the host.
    virtual const KernelSource* source() const = 0;
    /// As Solver::saveKernel(). Throws std::logic_error if there is no kernel.
    virtual void saveKernel(const std::string& file) const = 0;
};

/// `question` and `grid` must outlive the back end. Memory is allocated here and not later,
/// kernels are compiled here.
std::unique_ptr<SolverBackend> makeHostBackend(const Question& question, const Grid& grid);
std::unique_ptr<SolverBackend> makeGpuBackend(const Question& question, const Grid& grid, int order, const SolverOptions& options);

} // namespace detail
} // namespace hjb
