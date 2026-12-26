// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Mirror AI, Corp.

#pragma once

/// Solves a Problem on a grid. Works from plain C++: the GPU kernel is generated from
/// the formulas when the Solver is made, which takes a few tenths of a second and needs
/// NVIDIA's run-time compiler (libnvrtc, part of the CUDA toolkit). After that a solve
/// neither compiles nor allocates memory on the GPU.
///
///     hjb::Solver solver(problem, hjb::gridFor(model, {{-10, 10, 101}, {-10, 10, 101}, {0, 2 * M_PI, 72}}));
///     auto answer = solver.solve(3.0);
///     if (answer->verdict(state) != hjb::Verdict::Guaranteed) brake();

#include "core/array_nd.hpp"
#include "core/grid.hpp"
#include "core/types.hpp"
#include "problem.hpp"
#include "value_function.hpp"

#include <memory>
#include <string>
#include <vector>

namespace hjb {

struct GridAxis {
    double min, max;
    int points;
};

/// A grid with one axis per state, in the order of the states. Angles become periodic
/// and must span 2 pi. Other axes get BoundaryType::ExtrapolateClamped. Grid::xs stays empty.
Grid gridFor(const Model& model, const std::vector<GridAxis>& axes);

enum class Backend {
    Gpu,    ///< a kernel generated from the formulas
    Host    ///< the same steps in double precision on the CPU: slow, for tests and as a check
};

/// For hjb::Solver. The options of the five functions of solver_gpu*.hpp are SolveOptions, with other defaults.
struct SolverOptions {
    Precision precision = Precision::FP32;
    /// VeryHigh and High: WENO5 with RK3. Medium: ENO2 with RK2. Low: first order. For a SafetyFilter
    /// that has to balance a system, Medium is the better one, see "Staying safe" in docs/systems.md.
    AccuracyLevel accuracy = AccuracyLevel::VeryHigh;
    Backend backend = Backend::Gpu;
    double factorCFL = 0.75;
    /// Times to go at which V is kept, for inputs and filters with a remaining time. Between two
    /// of them, the best inputs are those for the V that is worse for the control, and a filter
    /// interpolates. Keep them close: a reach problem can miss its target if this moves by its
    /// own size, or the best input switches, in between. A filter needs 0 among them, and refuses
    /// times that are too far apart. Times beyond the horizon, or beyond the time at which a solve
    /// settles, are left out.
    std::vector<double> keep = {};
    /// solveUntilSettled() cuts V off at this height above and below 0, in the units of the set's formula. Not with
    /// keepOut(), where it always is at five grid steps. 0: at five grid steps, which is also the least. That is enough where V changes about as fast as the formula of the
    /// set. Where it changes faster along another axis, as the distance to a wall does over the speed of a system that
    /// has to brake, a larger height makes the edge of the answer more exact; report() names such axes. It also
    /// lets a SafetyFilter act from farther away. Where V jumps, a larger height makes the answer more careful than necessary.
    double cut = 0.0;
    /// File of a kernel that Solver::saveKernel() wrote. Used instead of compiling; throws
    /// if it was made for another problem, grid dimension, precision or GPU architecture.
    std::string kernel_file = {};
};

/// The result of one solve. Immutable, so one thread can read it while another solves.
class Solution : public ValueFunction {
public:
    /// Without Grid::xs, which would take more memory than the values.
    virtual const Grid& grid() const = 0;
    virtual const ArrayND& values() const = 0;
    /// The arrival time at every grid point, +infinity where there is none.
    virtual const ArrayND& arrivals() const = 0;
};

/// Several Solvers can work at the same time, but one only for one thread at a time.
///
/// A Solver works on the GPU that is current in the calling thread when it is made. Make the same one
/// current in every thread that calls it. It keeps its memory on the GPU until it is destroyed, also after
/// a solve that threw, and can be used again then.
class Solver {
public:
    Solver(const Problem& problem, const Grid& grid, const SolverOptions& options = {});
    ~Solver();
    Solver(Solver&&) noexcept;
    Solver& operator=(Solver&&) noexcept;

    /// Solves for the next `horizon` seconds.
    std::shared_ptr<const Solution> solve(double horizon);

    /// Solves until V no longer changes near the front, for questions without a time limit.
    /// It has to stand still, but for less than half a grid step, for as long as it took to get
    /// there, and at least for the time in which the state can cross the grid along the slowest
    /// axis, so allow more than twice the time that you expect. If that takes longer than `max_horizon`, the result says
    /// settled() == false and answers for that horizon only, and report() says how long would
    /// have been enough. For Goal::Worst, "still" is a change by less than one grid step of V, at every
    /// state, also at those that nobody can save. That often takes too long: keep V at several times with solve(),
    /// or ask with stay(model, error - limit) whether the error stays below a limit: then only an edge has to stand still.
    /// Throws for data that change over time and for Problem::atTheEndOnly().
    std::shared_ptr<const Solution> solveUntilSettled(double max_horizon);

    /// New values for the next solve, without compiling again.
    void set(const Expr& parameter, double value);
    void set(const Field& field, const std::vector<double>& values);

    /// Writes the compiled kernel, for a computer without the run-time compiler.
    void saveKernel(const std::string& file) const;

    /// The generated source, for inspection.
    std::string kernelSource() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace hjb
