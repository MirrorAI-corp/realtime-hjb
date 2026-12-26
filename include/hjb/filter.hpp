// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Mirror AI, Corp.

#pragma once

/// Keeps a system safe with as little interference as possible: passes the input that
/// another controller wants if it is safe, and otherwise the closest one that is.

#include "value_function.hpp"

#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace hjb {

struct FilterResult {
    InputValues control;      ///< the input to apply
    bool changed = false;     ///< it differs from the nominal one
    /// False if no input within the limits keeps V as far from its limit as the rate and the margin
    /// ask for, or if the state is outside the grid. The input is then the one that helps most, if that
    /// is known. Inside the margin this is usual: V falls a little short there again and again, while
    /// the state stays safe. So it is not an alarm.
    bool feasible = true;
    /// True if V is beyond its limit, or the state outside the grid: nothing promises any more that the
    /// state can be kept safe. This is the one for an alarm.
    bool lost = false;
    std::string message;      ///< empty if there is nothing to say
};

class SafetyFilter {
public:
    /// One or several answers to Avoid or Stay problems for the same model. V may fall at most at
    /// `rate` per second towards its limit: small rates interfere early and gently, large ones late
    /// and hard. Precisely, dV/dt >= -rate (V - margin) has to hold for Avoid, whatever the
    /// disturbance does, and the opposite for Stay.
    ///
    /// V is not more exact than half a cell of the grid, so a margin is kept between V and the
    /// limit: half of what V changes over a cell around the state, as in verdict(), and more if the
    /// unsafe set is thin for the grid. In a system that is not stable, a state that gets beyond
    /// the limit is lost, so do not take less. Solve such a system with AccuracyLevel::Medium. It is
    /// not enough where two parts of the set limit the state from two sides and the control can only just
    /// keep between them, see "Staying safe" in docs/systems.md. Simulate the loop, with its delay.
    ///
    /// Call the filter many times within 1 / rate seconds, and so often that the state moves by
    /// less than two or three grid cells in between. A solve until settled knows V only within
    /// about five cells of its limit, or up to SolverOptions::cut. Further away the filter lets
    /// everything pass, however small the rate is, so a faster state jumps over the part in which
    /// it can be stopped. A finer grid makes this part smaller.
    ///
    /// Throws std::invalid_argument for an answer that has not settled, unless V was kept at
    /// several times and every call gives the remaining time. A value for a fixed horizon that is
    /// used again and again drives a safe state into the unsafe set. With the remaining time, the
    /// state is kept safe until the end, but what follows may be lost. V is interpolated between
    /// the kept times. They are refused if they are so far apart that this could be wrong by more
    /// than V changes over a grid cell, and more than the margin if it was given.
    ///
    /// With several answers the filter looks for one input that satisfies all of them. That
    /// there is one now does not guarantee that there will be one later.
    explicit SafetyFilter(std::vector<std::shared_ptr<const ValueFunction>> answers, double rate);

    /// With a margin of your own, the same at every state. One that does not fit into the part in
    /// which V is known is refused, and one that is too small for a thin set.
    SafetyFilter(std::vector<std::shared_ptr<const ValueFunction>> answers, double rate, double margin);

    /// The closest input is the one for which the sum of the squared changes is smallest, each
    /// change as a part of the range of its input. `nominal` needs every input of the control;
    /// one beyond its limits counts as the closest one within. A state that is measured a little
    /// beyond a limit of saturate(), where the grid ends, counts as one at the limit. If it is beyond
    /// by more than a hundredth of the range, `feasible` is false as well.
    ///
    /// Throws std::invalid_argument for numbers that are not finite, for inputs that are missing or
    /// unknown, without the remaining time where it matters, and for a state on the grid where the
    /// rates or the limits of an input are not finite. Several threads can use one filter.
    FilterResult operator()(const std::vector<double>& x, const InputValues& nominal, double remaining = -1.0) const;

private:
    struct Impl;
    /// Without a value, the margin is that of the grid.
    static std::shared_ptr<const Impl> make(std::vector<std::shared_ptr<const ValueFunction>> answers, double rate, std::optional<double> margin);
    std::shared_ptr<const Impl> impl_;
};

} // namespace hjb
