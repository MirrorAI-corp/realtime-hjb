// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Mirror AI, Corp.

#pragma once

/// A Problem in the one form that is solved. V <= 0 means "gets into the target", where the
/// target is that of a reach problem, which the control wants, or an unsafe set, which it does
/// not. To stay in {k <= 0} is to avoid {-k <= 0}, and the largest value of k over time is
/// minus the smallest of -k, so for these goals V is solved with the other sign.

#include "detail/formula.hpp"
#include "detail/game.hpp"
#include "detail/stage.hpp"
#include "hjb/problem.hpp"

#include <optional>
#include <vector>

namespace hjb {
namespace detail {

struct Question {
    explicit Question(const Problem& problem);

    Problem problem;
    bool reach;                  // the control minimises V, otherwise it maximises it
    double sign;                 // V of the problem is this times V as solved
    Meaning meaning;             // of V as solved
    bool tube;                   // the way counts, not only the end
    Game game;                   // for V as solved
    Expr target;                 // V with no time to go, but for the obstacle
    std::optional<Expr> wall;    // positive in the obstacle
    /// The tables in the game's order, then those that only the sets use.
    std::vector<std::shared_ptr<const Field::Data>> fields;
    /// The rates or the sets depend on time.
    bool moving;
    /// One input of the control moves the state in every direction. Then nothing but the edge of the grid needs ridges(), see
    /// stage.hpp, unless V is a danger that counts on the way.
    bool steers_everywhere;
    bool onlyEdgesMatter() const { return steers_everywhere && (reach || !tube); }

    /// The formulas of the rates in a kernel: the drift, the weight and gain of every term, and
    /// the bounds, but 0 for a state with limits, whose bound depends on them.
    std::vector<Expr> rateFormulas() const;
    std::vector<Expr> setFormulas() const;
};

/// Which of the parameters or tables a caller of set() means. Throws std::invalid_argument, starting with `what`, if it is
/// none of them, or if the new values do not fit.
std::size_t numberToSet(const std::vector<ParameterData>& known, const Expr& parameter, double value, const std::string& what);
std::size_t numberToSet(const std::vector<std::shared_ptr<const Field::Data>>& known, const Field& field, const std::vector<double>& values,
                        const std::string& what);

} // namespace detail
} // namespace hjb
