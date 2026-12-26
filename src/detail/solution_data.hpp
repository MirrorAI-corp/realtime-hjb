// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Mirror AI, Corp.

#pragma once

/// What a solve leaves behind, and the Solution made from it. The solver fills this in
/// and knows nothing about queries; the queries know nothing about how it was solved.

#include "detail/game.hpp"
#include "hjb/solver.hpp"

#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace hjb {
namespace detail {

struct SolutionData {
    Problem problem;
    Grid grid;

    /// The values of the parameters and tables in this solve, in the order of the Game; the
    /// tables may go on with those of the sets. Later calls of Solver::set() do not change them.
    std::vector<double> parameters;
    std::vector<std::vector<double>> fields;

    /// V with the whole horizon to go, in the units and with the sign of problem.set().
    ArrayND values;
    /// Reach: the first time at which V reaches 0, +infinity where it does not. Else empty.
    ArrayND arrivals;
    /// V with kept_times[i] to go, in increasing order.
    std::vector<double> kept_times;
    std::vector<ArrayND> kept;

    double horizon = 0.0;       ///< solved for this long
    bool settled = false;       ///< and it no longer changed
    bool time_varying = false;  ///< the formulas depend on time

    /// V was cut off during the solve: at +-cut and beyond, only a bound is known.
    double cut = std::numeric_limits<double>::infinity();

    /// For report().
    Precision precision = Precision::FP32;
    Backend backend = Backend::Gpu;
    int steps = 0;
    double seconds = 0.0;
    std::vector<std::string> notes = {};

    /// The game of `problem`. Deriving it can take tens of milliseconds, too long after every
    /// solve, so a solver hands over its own. Null: makeSolution() derives it.
    std::shared_ptr<const Game> game = nullptr;

    /// The obstacle was made this much steeper for the solve, or flatter if it is less than 1, which can
    /// move V by up to this factor: the V of the problem is between V and V / steepness. 1: not at
    /// all. Infinite: unknown, so that only the sign of V counts.
    double steepness = std::numeric_limits<double>::infinity();

    /// Avoid and Stay: verdict() must not say Guaranteed closer to 0 than this, unless it is given a
    /// margin. V is too good by up to as much where an unsafe set that is thin for the grid passes.
    double least_margin = 0.0;

    /// The same for NotGuaranteed: V can be too careful by as much.
    double least_doubt = 0.0;

    /// The largest |V|. Below 0: not known, and makeSolution() looks at all fields, whether they are finite.
    double largest = -1.0;
};

/// The parameters and tables that an answer counts on, which are not those of the model after set().
struct Given {
    std::vector<double> parameters;
    std::vector<std::shared_ptr<const Field::Data>> tables;
    std::vector<const double*> fields;   // the values of each, for a Point
    std::vector<std::shared_ptr<const std::vector<double>>> owned;   // where they are, or null if they belong to the model or an answer

    Given() = default;
    /// What the model says.
    Given(const Model& model, const std::vector<std::shared_ptr<const Field::Data>>& tables);
    /// The same for formulas with other tables. Those that are not known here have the values of the model.
    Given with(const std::vector<std::shared_ptr<const Field::Data>>& others) const;
    /// New values of a table. Copies that were made before keep the old ones.
    void replace(std::size_t table, const std::vector<double>& values) {
        owned[table] = std::make_shared<const std::vector<double>>(values);
        fields[table] = owned[table]->data();
    }

    Point pointAt(const double* x, double time = 0.0) const { return {x, time, nullptr, parameters.data(), fields.data()}; }
    Box boxOf(const Range* x, const Range& time = 0.0) const { return {x, time, nullptr, parameters.data(), fields.data()}; }
};

/// What the safety filter and the audit ask an answer for that ValueFunction does not offer. They look for it
/// with dynamic_cast and do without where it is missing.
class Details {
public:
    virtual ~Details() = default;

    /// The pointers are good for as long as the answer. Null: what the model says.
    virtual const Given* given() const { return nullptr; }

    /// The slope of V that a filter follows, over the states of problem(). At a kink, where gradient() is a mixture of both sides, it is that of
    /// the flatter side. Throws like gradient().
    virtual std::vector<double> slopeToFollow(const std::vector<double>&) const { throw std::logic_error("V has no slope to follow"); }

    /// V with some time to go, its slopeToFollow(), and dV / d(time to go).
    struct Moment {
        double value;
        std::vector<double> slope;
        double growth;
    };
    /// For a filter. V is interpolated between the two kept times around `remaining`, and its growth is that
    /// between them, so that the two fit together. Throws like inputs(), and for an answer that is madeOf() others.
    virtual Moment moment(const std::vector<double>&, double) const { throw std::logic_error("V was not kept"); }
    /// Where slopeToFollow() finds none: that of one side, if there is one. Throws std::out_of_range otherwise.
    virtual std::vector<double> slopeBeside(const std::vector<double>&) const { throw std::out_of_range("no slope"); }
    /// The times to go between which moment() works, in increasing order.
    virtual std::vector<double> times() const { return {}; }
    /// How far moment() can be off between these times where |V| is not above `height`. Infinite if that is not known.
    virtual double errorBetweenTimes(double /*height*/) const { return std::numeric_limits<double>::infinity(); }

    /// How much V changes over one cell of the grid at the edge of its set, the height up to which V is known, because a
    /// solve cuts it off above, and SolutionData::least_margin.
    struct Extent { double cell, height, least_margin; };
    virtual Extent extent() const { return {0.0, std::numeric_limits<double>::infinity(), 0.0}; }

    /// The answers that have to hold at this state, all at once, so that this one does. An answer about a set with several parts
    /// that were solved one by one is made of such. Empty if it is not.
    virtual std::vector<const ValueFunction*> madeOf(const std::vector<double>& /*x*/, double /*remaining*/) const { return {}; }

    /// Whether a target can be reached before arrival(), which is then only the latest time that the control can count on.
    virtual bool canArriveEarlier() const { return false; }

    /// How long the solve went on, also if it settled. 0 if it is not known, as below.
    virtual double solvedFor() const { return 0.0; }
    /// The time in which no state moves by more than a grid step, along all axes together. 0 if it is not known.
    virtual double timeStep() const { return 0.0; }

    /// How much V changes over one cell of the grid around a state, and how much the formulas of the set and
    /// of the obstacle do.
    struct OfSets { double set, obstacle; };
    virtual double cellOfValue(const std::vector<double>&) const { return 0.0; }
    virtual OfSets cellOfSets(const std::vector<double>&, double /*time*/) const { return {0.0, 0.0}; }
};

/// Times that differ by less than this part of the horizon are the same.
constexpr double kSameTime = 1e-9;

/// 0 for a time to go that is negative by round-off: the horizon minus the time of a control loop can be. -1 stands for
/// one that was not given.
inline double withoutRoundOff(double remaining, double horizon) {
    return remaining < 0 && remaining >= -kSameTime * horizon && remaining > -1 ? 0.0 : remaining;
}

/// The slope that the best inputs of an answer follow, and when. An answer that was found
/// with fewer states turns it into a slope over the original ones, because the inputs of
/// the original model cannot be found from those of the smaller one.
struct Policy {
    /// Of V, or of the arrival time in a reach problem. Empty if there is no preference.
    std::vector<double> slope;
    /// The error of each entry on top of round-off, as in Game::bestInputs(). One number for all
    /// would not do: beside an axis in radians, it would hide the slope along one in metres.
    std::vector<double> noise;
    double time = 0.0;    ///< the physical time for the formulas
    /// The slope does not lead on, so that no input of the control has a clear preference.
    bool stuck = false;
    /// If `slope` or `other_slope` is that on one side of a kink, where both sides are equally good: the mixture of both sides. An input
    /// without a clear preference for this one has none.
    std::vector<double> mixed_slope = {}, mixed_noise = {};
    /// What an input of the control follows for which the slope says nothing, or that changes H by less than `least`. Empty if there is
    /// nothing else.
    std::vector<double> rest_slope = {}, rest_noise = {};
    double least = 0.0;
    /// What the disturbance follows instead, at a kink of its own. Empty if there is none.
    std::vector<double> other_slope = {}, other_noise = {};

    /// The inputs of a game in `dim` states, the centres of the limits without a slope.
    BestInputs inputs(const Game& game, const Point& at, std::size_t dim) const {
        const std::vector<double> flat(slope.empty() ? dim : 0);
        const auto follow = [&](const std::vector<double>& p, const std::vector<double>& error) {
            return game.bestInputs(at, p.empty() ? flat.data() : p.data(), p.empty() ? flat.data() : error.data(),
                                   rest_slope.empty() ? nullptr : rest_slope.data(), rest_noise.data(), least);
        };
        BestInputs best = follow(slope, noise);
        if (!other_slope.empty()) best.disturbance = follow(other_slope, other_noise).disturbance;
        if (!mixed_slope.empty())
            for (const auto& input : follow(mixed_slope, mixed_noise).clear) best.clear[input.first] = best.clear[input.first] && input.second;
        if (stuck)
            for (const auto& input : best.control) best.clear[input.first] = false;
        return best;
    }
};

/// Every Solution of the library. inputs() is Policy::inputs() of policy(), at its time.
class PolicySolution : public Solution, public Details {
public:
    /// Throws like inputs().
    virtual Policy policy(const std::vector<double>& x, double remaining) const = 0;
    std::vector<double> slopeToFollow(const std::vector<double>& x) const override { return gradient(x); }
};

std::shared_ptr<const PolicySolution> makeSolution(SolutionData data);

} // namespace detail
} // namespace hjb
