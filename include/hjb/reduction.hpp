// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Mirror AI, Corp.

#pragma once

/// The same question with fewer states. Two bodies in the plane have six, but only their
/// relative position and heading matter: three. reduce() finds such reductions from the
/// formulas, proves them, and solves the smaller problem; the answer is asked in the
/// original states.

#include "problem.hpp"
#include "solver.hpp"
#include "value_function.hpp"

#include <cstddef>
#include <functional>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace hjb {

/// How the value W of a smaller problem relates to the value V of the original one.
enum class Relation {
    Exact,   ///< V = W
    Lower,   ///< W <= V: safe for Avoid, optimistic for Reach
    Upper    ///< W >= V: safe for Reach, optimistic for Avoid
};

/// Every step is proved from the formulas.
struct ReductionStep {
    std::string what;                       // in words
    Relation relation = Relation::Exact;
    std::vector<std::string> assumptions;   // conditions that the library cannot check
};

/// One smaller problem, and where its states come from.
class Leaf {
public:
    Leaf(Problem reduced, std::vector<Expr> coordinates, std::vector<ReductionStep> steps);
    const Problem& problem() const { return problem_; }
    /// The states of problem() as formulas in the original states.
    const std::vector<Expr>& coordinates() const { return coordinates_; }
    const std::vector<ReductionStep>& steps() const { return steps_; }

private:
    Problem problem_;
    std::vector<Expr> coordinates_;
    std::vector<ReductionStep> steps_;
};

/// How to answer a problem with smaller ones.
class Plan {
public:
    const Problem& original() const;
    const std::vector<Leaf>& leaves() const;
    /// Of the combined answer to the original value.
    Relation relation() const;
    /// Every step with its reason, and what else would be possible but is not applied.
    std::string describe() const;

    /// A grid for one of the leaves that covers a box of original states, for example of one body in the
    /// origin and the other one around it, with so many points on each axis. The coordinates that
    /// reduce() finds can run the other way than expected: behind one body is ahead of the other.
    Grid gridFor(std::size_t leaf, const std::vector<double>& lo, const std::vector<double>& hi, const std::vector<int>& points) const;

    /// Solves once, with a PlanSolver, which see. To solve again and again, keep a PlanSolver:
    /// every call here compiles the kernels again.
    std::shared_ptr<const ValueFunction> solve(const std::vector<Grid>& grids, double horizon, const SolverOptions& options = {}) const;
    std::shared_ptr<const ValueFunction> solveUntilSettled(const std::vector<Grid>& grids, double max_horizon,
                                                           const SolverOptions& options = {}) const;

    /// For the library.
    struct Data;
    explicit Plan(std::shared_ptr<const Data> data) : data_(std::move(data)) {}
    const std::shared_ptr<const Data>& data() const { return data_; }

private:
    std::shared_ptr<const Data> data_;
};

/// Solves every leaf of a plan on its grid and combines the answers, as often as needed. Like a
/// Solver, it compiles kernels and takes memory on the GPU only when it is made, for all leaves
/// at once, and works for one thread at a time.
///
///     hjb::PlanSolver solver(plan, {hjb::gridFor(plan.leaves()[0].problem().model(), {...})});
///     while (running) {
///         solver.set(wind, measured);
///         auto answer = solver.solve(3.0);
///     }
class PlanSolver {
public:
    /// `grids` has one grid per leaf, for the states of its problem. Equal leaves are solved
    /// once. For SolverOptions::kernel_file see saveKernels().
    ///
    /// Avoiding an intersection part by part gives a lower bound of V, so most states that are
    /// lost are only Undecided. If V is kept at several times (SolverOptions::keep), nothing
    /// changes over time and no disturbance acts on two parts, every leaf is solved a second
    /// time for its value at these moments alone. That gives an upper bound as well.
    PlanSolver(const Plan& plan, const std::vector<Grid>& grids, const SolverOptions& options = {});
    ~PlanSolver();
    PlanSolver(PlanSolver&&) noexcept;
    PlanSolver& operator=(PlanSolver&&) noexcept;

    /// As in Solver. An answer keeps the values of parameters and tables that it was solved with.
    std::shared_ptr<const ValueFunction> solve(double horizon);
    std::shared_ptr<const ValueFunction> solveUntilSettled(double max_horizon);

    /// New values for the next solve, for the parameters and tables of the original model. The
    /// coordinates of a leaf may use a parameter, as in the distance to a disc of radius R. The
    /// grids stay as they are, so a solve throws if they no longer fit.
    void set(const Expr& parameter, double value);
    void set(const Field& field, const std::vector<double>& values);

    /// As Solver::saveKernel(), for all kernels. If there are several, they get the names "file.1",
    /// "file.2" and so on. SolverOptions::kernel_file takes the same `file`.
    void saveKernels(const std::string& file) const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

/// Finds, proves and applies all exact reductions of the problem as a whole: states that
/// do not matter, relative coordinates, and common motions such as rotations. The plan
/// has one leaf; without any reduction it is the problem itself.
Plan reduce(const Problem& problem);

/// Reduces to the caller's own coordinates, given as formulas in the original states.
/// Throws std::invalid_argument that names the term if the problem depends on anything
/// else. As many coordinates as states are allowed: a change of variables.
/// `inverse` returns one original state for given coordinates.
Plan reduce(const Problem& problem, const std::vector<std::pair<std::string, Expr>>& coordinates,
            const std::function<std::vector<Expr>(const std::vector<Expr>&)>& inverse);

/// Splits a set that is a union or an intersection into its parts, reduces each part on
/// its own, and combines the answers. The result says whether it is exact or a bound, and
/// a combination that would err on the unsafe side is refused:
///
///   - Where one part is enough for the control, as in reaching a union or avoiding an
///     intersection, the parts can always be combined. The result can be a bound that
///     promises less than is possible, but nothing wrong.
///   - Where it has to win on all parts, as in avoiding a union or staying in an
///     intersection, those on which the same control acts are solved together, and the
///     result is exact. If only one part is left then, the set is refused: use reduce().
///   - An intersection can be reached part by part only atTheEndOnly(), because on the way
///     the parts can be reached at different times. This is refused too.
///
/// Parts that need no more states together than one of them alone stay together. States that
/// only an obstacle adds count for this if a disturbance acts on several parts, because then
/// just the whole is exact. A set with one part gives the same plan as reduce(). For sets with
/// hundreds of parts the search takes seconds; more than 1000, or more than 40 levels of min()
/// and max(), are refused.
Plan decompose(const Problem& problem);

} // namespace hjb
