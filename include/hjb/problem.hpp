// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Mirror AI, Corp.

#pragma once

/// The question about a Model. Sets are given by formulas that are negative or zero
/// inside, like the shapes of level_set/shapes.hpp: min(a, b) is a union, max(a, b)
/// an intersection.

#include "expr.hpp"
#include "model.hpp"
#include "obstacles.hpp"

#include <optional>
#include <string>
#include <vector>

namespace hjb {

enum class Goal {
    Reach,   ///< the control wants to get into the target, against every disturbance
    Avoid,   ///< the control wants to stay out of the unsafe set
    Stay,    ///< the control wants to remain in the allowed set
    Worst    ///< the control wants to keep the largest value of an error over time small
};

class Problem {
public:
    Problem(Model model, Goal goal, Expr set);

    /// States in {obstacle <= 0} may not be entered on the way to the target. Only for
    /// Reach: where the goal is to avoid, an obstacle belongs into the unsafe set, and
    /// this throws std::invalid_argument that says so.
    ///
    /// A Solver refuses an obstacle with a part that is less than two grid steps across, because
    /// states could get through it. Where a drift carries states along faster than the control can
    /// steer around the obstacle, it takes more, for example four grid steps for a way of 150,
    /// because the edge of what the obstacle shields gets less exact on the way. States up to half
    /// a grid step inside that edge can still count as arriving, and up to 0.7 grid steps where a
    /// weak control narrows the shielded part to a tip. keepOut(obstacle - margin) makes an
    /// obstacle thicker.
    ///
    /// Make gaps at least five grid steps wide. For a system that cannot turn at once and goes straight through a gap of
    /// three or four, arrival() can be too short by one or two grid steps of the way, and states up to 0.6 grid
    /// steps too far away count as arriving within the horizon. The inputs can also touch the edge of an obstacle where
    /// a shorter way just fits, so leave a little room: keepOut(distance - radius - margin).
    Problem& keepOut(const Expr& obstacle);

    /// Only the state at the end of the horizon counts, not the way there.
    Problem& atTheEndOnly();

    const Model& model() const { return model_; }
    Goal goal() const { return goal_; }
    const Expr& set() const { return set_; }
    const std::optional<Expr>& obstacle() const { return obstacle_; }
    bool endOnly() const { return end_only_; }

    /// The question in words, with the equations and the structure that was found.
    std::string describe() const;

private:
    Model model_;
    Goal goal_;
    Expr set_;
    std::optional<Expr> obstacle_;
    bool end_only_ = false;
};

Problem reach(const Model& model, const Expr& target);
Problem avoid(const Model& model, const Expr& unsafe);
Problem stay(const Model& model, const Expr& allowed);
Problem worst(const Model& model, const Expr& error);

/// Distances for keepOut() from a map of blocked points: positive outside, negative inside, and the length of the
/// map's diagonal everywhere if nothing is blocked. One value for every point of a map with these axes, the last axis
/// varying fastest. The edge lies half the smallest spacing outside the blocked points.
///
///     const std::vector<hjb::Field::Axis> axes = {{0, 8, 161}, {0, 6, 121}};
///     const hjb::Field walls("walls", axes, hjb::distanceMap(axes, hjb::ObstacleMask(blocked)));
///     problem.keepOut(walls({x, y}) - radius);
///
/// Not the same as obstacleDistance(), which has the opposite sign for SolveOptions::obstacles.
std::vector<double> distanceMap(const std::vector<Field::Axis>& axes, const ObstacleMask& mask);

} // namespace hjb
