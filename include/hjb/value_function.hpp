// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Mirror AI, Corp.

#pragma once

/// The answer to a Problem, asked state by state, always in the states of the model
/// that the problem was stated for, also if it was solved with fewer.

#include "model.hpp"
#include "problem.hpp"

#include <limits>
#include <map>
#include <string>
#include <vector>

namespace hjb {

/// What the control can achieve from a state, whatever the disturbance does.
enum class Verdict {
    Guaranteed,      ///< the goal is met: the target is reached, the unsafe set avoided, ...
    NotGuaranteed,   ///< the disturbance can prevent it
    Undecided,       ///< too close to call for this grid, or the bounds leave it open
    OutsideGrid
};

/// V lies between the two. They are equal up to the error of the grid unless the
/// problem was solved by a reduction that gives bounds only. Where the solve cut V off, only
/// one of them is finite: far from the front in a solve until settled or beside an obstacle,
/// and otherwise beyond all values that the formula of the set has on the grid. In a problem with an
/// obstacle, they differ by a constant factor everywhere, mostly 3: the solver makes the obstacle
/// steeper than the target, which moves V by up to as much but not its sign.
struct Bounds {
    double lower = -std::numeric_limits<double>::infinity();
    double upper = std::numeric_limits<double>::infinity();
};

/// What an arrival time means.
enum class ArrivalKind {
    None,              ///< not computed, or not defined for this problem
    TravelTime,        ///< the time until the target is reached, or the latest one if the answer is a bound
    LatestDeparture    ///< with data that change over time: how long before the end one has to leave at the latest
};

struct BestInputs {
    InputValues control, disturbance;
    /// For every input of both, by its name: false if it has no clear preference here. That is where
    /// V is flat, at a kink of V, or in a reach problem at a state that does not reach the target.
    /// Such an input is at the centre of its limits, or at a kink where going to either side is
    /// equally good but going on is not, such as straight ahead of an obstacle, at the best value for
    /// one side. In a control loop, keep the last value of such an input, and take those of the others.
    ///
    /// Also false for every input of the control in a reach problem where the slope of the arrival time
    /// does not say that the target comes closer. There, inputs that change at every step can hold the
    /// state at one place for good. Keep the ones before or, away from obstacles, apply inputs until the
    /// state has moved by a grid step or two.
    std::map<std::string, bool> clear = {};
};

class ValueFunction {
public:
    virtual ~ValueFunction() = default;

    virtual const Problem& problem() const = 0;

    /// The longest time that the answer is about. Infinite if it has settled.
    virtual double horizon() const = 0;
    virtual bool settled() const = 0;

    /// V at a state, in the units of the set's formula. Reach, Stay: negative is good for
    /// the control. Avoid: positive is good. Worst: the largest error to expect.
    virtual Bounds value(const std::vector<double>& x) const = 0;

    /// `margin` is a distance in the units of V within which the grid cannot decide. The default is
    /// half a cell times the local slope, and more on the safe side if a part of the unsafe set is
    /// thin for the grid, or if the formula of a set is much flatter along one axis than along
    /// another one, see report().
    ///
    /// In a system that spreads states apart, such as one that is not stable, what is lost behind a
    /// thick unsafe set gets narrower with the distance. No margin finds a part of it that is less
    /// than about 0.4 grid steps across and lies between the grid points; only a finer grid does.
    virtual Verdict verdict(const std::vector<double>& x, double margin = -1.0) const = 0;

    /// The least certain verdict over a box of states, for a state that is only known
    /// approximately.
    virtual Verdict verdictOverBox(const std::vector<double>& lo, const std::vector<double>& hi, double margin = -1.0) const = 0;

    virtual std::vector<double> gradient(const std::vector<double>& x) const = 0;

    /// The best inputs of both players with `remaining` time left. Without it, the answer
    /// must have settled or, for Reach, be independent of time; otherwise this throws
    /// std::logic_error. In a reach problem they follow the arrival time, because V is
    /// flat where there is time to spare, and V where they would soon miss the target or
    /// touch the obstacle.
    virtual BestInputs inputs(const std::vector<double>& x, double remaining = -1.0) const = 0;

    virtual ArrivalKind arrivalKind() const = 0;
    /// In seconds, +infinity where the target is not reached. Ask verdict() first: beside an
    /// obstacle, and with data that change over time, it can also be finite where nothing is
    /// guaranteed. A state that an obstacle is about to hit still has a time from which on it would
    /// arrive before.
    virtual double arrival(const std::vector<double>& x) const = 0;

    /// What was solved and what limits the answer.
    virtual std::string report() const = 0;
};

} // namespace hjb
