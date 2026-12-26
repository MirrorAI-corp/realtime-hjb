// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Mirror AI, Corp.

#pragma once

/// The answer to one solve on one grid, for what needs more than ValueFunction offers,
/// such as V at the times that were kept.

#include "detail/interpolation.hpp"
#include "detail/solution_data.hpp"

#include <memory>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

namespace hjb {
namespace detail {

/// The game of an answer's problem. Deriving it can take tens of milliseconds, so a solution hands over its own.
std::shared_ptr<const Game> gameOf(const ValueFunction& answer);

/// For formulas with these tables.
Given givenBy(const ValueFunction& answer, const std::vector<std::shared_ptr<const Field::Data>>& tables);

class GridSolution : public PolicySolution {
public:
    /// Throws std::invalid_argument for data that do not fit together, and SolveError if V
    /// is not finite everywhere.
    explicit GridSolution(SolutionData data);
    GridSolution(const GridSolution&) = delete;
    GridSolution& operator=(const GridSolution&) = delete;

    const Problem& problem() const override { return data_.problem; }
    const Given* given() const override { return &given_; }
    double horizon() const override;
    bool settled() const override { return data_.settled; }
    Bounds value(const std::vector<double>& x) const override;
    Verdict verdict(const std::vector<double>& x, double margin) const override;
    Verdict verdictOverBox(const std::vector<double>& lo, const std::vector<double>& hi, double margin) const override;
    std::vector<double> gradient(const std::vector<double>& x) const override;
    BestInputs inputs(const std::vector<double>& x, double remaining) const override;
    Policy policy(const std::vector<double>& x, double remaining) const override;
    ArrivalKind arrivalKind() const override;
    double arrival(const std::vector<double>& x) const override;
    std::string report() const override;
    const Grid& grid() const override { return data_.grid; }
    const ArrayND& values() const override { return data_.values; }
    const ArrayND& arrivals() const override { return data_.arrivals; }

    std::vector<double> slopeToFollow(const std::vector<double>& x) const override;
    Moment moment(const std::vector<double>& x, double remaining) const override;
    std::vector<double> times() const override;
    double errorBetweenTimes(double height) const override;
    Extent extent() const override { return {cellAtEdge(), data_.cut - cellAtEdge(), data_.least_margin}; }
    double solvedFor() const override { return data_.horizon; }
    double timeStep() const override { return data_.steps > 0 ? data_.horizon / data_.steps : 0.0; }
    double cellOfValue(const std::vector<double>& x) const override;
    OfSets cellOfSets(const std::vector<double>& x, double time) const override;

    const SolutionData& data() const { return data_; }
    const Game& game() const { return *data_.game; }

    /// V with so much time to go. Between two of the kept times, it is the one of them that
    /// is worse for the control at this state. Null if `remaining` is not between kept times.
    const ArrayND* valuesAt(double remaining, const State& x) const;

    /// Where to evaluate the formulas of the game. The result points into x and into this object.
    Point pointAt(const std::vector<double>& x, double time) const { return given_.pointAt(x.data(), time); }

private:
    /// The cells of an axis that an interval reaches into, and the interval in cells.
    struct Span { int first, last; double from, to; };
    using Spans = std::array<Span, kMaxDim>;
    struct Reached { double time; State slope; };   // infinite and 0 if there is none

    /// Both throw for a wrong number of entries, the second also for a state off the grid.
    State checked(const std::vector<double>& x, const char* what) const;
    State onGrid(const std::vector<double>& x, const char* what) const;
    Span span(int axis, double lo, double hi) const;
    Verdict verdictOver(const Spans& spans, double margin) const;
    Verdict verdictInCell(const Spans& spans, const int* cell, double margin) const;
    Reached reachedAround(const State& x) const;
    double changeAtEdge(const ArrayND& values) const;
    double cellAtEdge() const;
    bool isOver(const Box& box) const;
    bool hasOwnInput(std::size_t state) const;
    std::vector<std::string> steepAxes() const;
    std::string aboutShortTables() const;
    bool leavesReached(const std::vector<double>& x, double v, const Policy& by_value, const Policy& control) const;
    template <typename Value, typename Slope>
    Policy besideKinks(const State& x, const Policy& here, Player player, bool valleys, Value&& value, Slope&& slope) const;

    SolutionData data_;
    std::array<int, kMaxDim> stride_{};
    std::vector<std::pair<double, const ArrayND*>> slices_;   // the kept times and the horizon
    Tape sets_;                       // the set and the obstacle
    Given given_;                     // for the tables of the game and then of the sets
    double round_off_ = 0.0;   // of V
    mutable std::once_flag looked_at_edge_;   // the inputs and a filter need it, but not every answer is asked for them
    mutable double cell_at_edge_ = 0.0;
};

} // namespace detail
} // namespace hjb
