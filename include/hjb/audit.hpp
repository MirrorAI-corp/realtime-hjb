// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Mirror AI, Corp.

#pragma once

/// An independent test of an answer: simulates the original system from random states with
/// the inputs that the answer recommends, against the best and against random
/// disturbances, and compares what happens with what was promised. It uses only the
/// formulas of the model, so it finds mistakes anywhere between them and the answer. It
/// can refute an answer but not prove it.

#include "value_function.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace hjb {

struct AuditOptions {
    int states = 2000;              ///< random starting states
    int random_disturbances = 2;    ///< per state, besides the best one
    /// Of the simulation, in seconds. The inputs stay constant for as long, as in a control loop.
    /// Where the best input switches back and forth, each step loses a little, which can add up to
    /// a broken promise. Default: a third of the time step of the solve, in which no state moves by
    /// more than a quarter of a grid step.
    double time_step = -1.0;
    /// Of each run. Default: the horizon, or three times the settling time. In shorter runs, a
    /// state that has not failed yet or not arrived yet proves nothing.
    double duration = -1.0;
    /// How much a promise may be missed, in units of V. Default: what V changes over one cell of
    /// the grid, plus one time step. States that the default margin of verdict() leaves undecided
    /// are tested as well if this one decides them.
    double tolerance = -1.0;
    std::uint64_t seed = 1;
    /// Box of the starting states, in the original states. Default: the grid, if the
    /// problem was solved without a reduction; otherwise it must be given.
    std::vector<double> lo = {}, hi = {};
};

/// A guaranteed state is promised as much as V says, and not only that the goal is met: if an
/// unsafe set should stay 2 away and comes as close as 1, that is a broken promise. In a reach
/// problem, the promise is to arrive within the horizon, and at the time that arrival() says. For
/// worst(), every state counts as guaranteed and as not guaranteed, because V is promised from both
/// sides.
struct AuditResult {
    int states = 0;              ///< those in the grid
    int guaranteed = 0;          ///< starts with the verdict Guaranteed
    int broken = 0;              ///< of these, how many failed by more than the tolerance
    /// Largest amount by which a promise was missed, also within the tolerance. That can be how far a
    /// state got into an obstacle, in the units of its formula.
    double worst_break = 0.0;
    /// Of the guaranteed ones, from how many the promise was missed by more than half of what the
    /// set's formula changes over a grid step, mostly within the tolerance. A few are usual. With
    /// more than 2 %, text() says that V is too good. The reason can be an axis with too few
    /// points, also another one than those of the set.
    int short_by_half = 0;
    int not_guaranteed = 0;
    int too_pessimistic = 0;     ///< of these, how many did better than promised against the best disturbance
    /// Of the guaranteed ones, how many reached the target earlier or later than arrival() says, by
    /// more than a twentieth and what the tolerance explains, or never, although they came as close
    /// as the tolerance. Only later counts if the answer is a bound, and nothing for data that
    /// change over time.
    int mistimed = 0;
    double time_step = 0.0;      ///< of the simulation
    int left_grid = 0;           ///< starts from which the state left the grid, where nothing is promised, before the end
    std::vector<std::vector<double>> examples;   ///< up to ten starting states of broken promises, the worst first
    /// Nothing contradicts the answer: some states were guaranteed, none of them failed, and no
    /// more than 1 in 20 did better than promised or arrived at another time. A few of these are
    /// usual where V has a kink.
    bool passed() const;
    std::string text() const;
};

/// The result depends on the options only, not on the number of threads. Uses `answer` from several
/// threads at the same time. Throws std::invalid_argument for options that do not fit the answer, and
/// whatever inputs() throws, for example if V was not kept at the times that it needs.
AuditResult audit(const ValueFunction& answer, const AuditOptions& options = {});

} // namespace hjb
