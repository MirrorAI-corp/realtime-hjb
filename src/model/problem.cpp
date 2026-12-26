// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Mirror AI, Corp.

#include "hjb/problem.hpp"
#include "detail/game.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>

namespace hjb {

const char* detail::nameOfSet(Goal goal) {
    switch (goal) {
        case Goal::Reach: return "the target";
        case Goal::Avoid: return "the unsafe set";
        case Goal::Stay: return "the allowed set";
        default: return "the error";
    }
}

namespace {

[[noreturn]] void fail(const std::string& message) { throw std::invalid_argument("Problem: " + message); }

std::string list(const std::vector<std::string>& names) {
    std::string out;
    for (const std::string& n : names) out += (out.empty() ? "" : ", ") + n;
    return out;
}

void checkSet(const Model& model, const Expr& set, const std::string& name) {
    if (!set.node()->dependence.states)
        fail(name + " is '" + set.text() + "', which does not depend on a state; it must be a formula in the states" +
             " that is negative inside");
    detail::checkFormula(model.data(), set, "Problem: " + name, false);
}

/// V_x for the state x, as in the Hamiltonian.
Expr costate(const std::string& state, int number) { return detail::symbol(detail::Op::State, number, "V_" + state); }

} // namespace

Problem::Problem(Model model, Goal goal, Expr set) : model_(std::move(model)), goal_(goal), set_(std::move(set)) {
    model_.check();
    checkSet(model_, set_, detail::nameOfSet(goal_));
}

Problem& Problem::keepOut(const Expr& obstacle) {
    if (goal_ == Goal::Avoid)
        fail("keepOut() is only for reach problems. Make the obstacle a part of the unsafe set: "
             "avoid(model, min(unsafe, obstacle))");
    if (goal_ == Goal::Stay)
        fail("keepOut() is only for reach problems. Take the obstacle out of the allowed set: "
             "stay(model, max(allowed, -obstacle))");
    if (goal_ == Goal::Worst) fail("keepOut() is only for reach problems; worst() has no obstacles");
    checkSet(model_, obstacle, "the obstacle");
    obstacle_ = obstacle_ ? min(*obstacle_, obstacle) : obstacle;
    return *this;
}

Problem& Problem::atTheEndOnly() {
    end_only_ = true;
    return *this;
}

std::string Problem::describe() const {
    const detail::Game game(model_, goal_);
    const detail::ModelData& m = model_.data();
    const std::string set = "{" + set_.text() + " <= 0}";
    const auto wants = [&](const char* all_the_time, const char* at_the_end) {
        return std::string("The control wants to ") + (end_only_ ? at_the_end : all_the_time);
    };
    std::string out;
    switch (goal_) {
        case Goal::Reach: out = wants("get into the target ", "be in the target ") + set; break;
        case Goal::Avoid: out = wants("stay outside the unsafe set ", "be outside the unsafe set ") + set; break;
        case Goal::Stay: out = wants("remain in the allowed set ", "be in the allowed set ") + set; break;
        case Goal::Worst: out = wants("keep ", "make ") + set_.text() + " small" + (end_only_ ? "" : " all the time");
    }
    if (end_only_) out += " at the end of the horizon";
    if (obstacle_) out += ",\nnever entering the obstacle {" + obstacle_->text() + " <= 0}";
    const bool disturbed = std::any_of(game.blocks.begin(), game.blocks.end(),
                                       [](const auto& b) { return b.owner == Player::Disturbance; });
    out += (disturbed ? ",\nwhatever the disturbance does.\n\n" : ".\n\n") + model_.describe();

    // The Hamiltonian, with V_x for the derivative of V by x.
    std::vector<Expr> p;
    Expr h;
    for (int i = 0; i < game.dim(); ++i) {
        p.push_back(costate(m.states[std::size_t(i)].name, i));
        h += game.drift[std::size_t(i)] * p.back();
    }
    for (const detail::Game::Term& t : game.terms) {
        std::vector<Expr> sums(std::size_t(t.size));
        for (std::size_t j = 0; j < sums.size(); ++j)
            for (std::size_t i = 0; i < p.size(); ++i) sums[j] += t.gain[i * sums.size() + j] * p[i];
        Expr squares;
        for (const Expr& s : sums) squares += pow(s, 2);
        h += t.weight * (t.size == 1 ? abs(sums[0]) : sqrt(squares));
    }
    out += "\nWith the time to go, V grows at the rate\n" + h.text() + "\n";

    detail::Dependence used = set_.node()->dependence;
    if (obstacle_) used.add(obstacle_->node()->dependence);
    detail::Dependence dynamics;
    for (const Expr& e : game.drift) dynamics.add(e.node()->dependence);
    for (const detail::Game::Term& t : game.terms) {
        dynamics.add(t.weight.node()->dependence);
        for (const Expr& e : t.gain) dynamics.add(e.node()->dependence);
        if (t.blocks.size() < 2) continue;
        std::vector<std::string> names;
        for (const int k : t.blocks) names.push_back(m.inputs[std::size_t(k)].name);
        out += list(names) + " act along the same directions and count as one input with the weight " +
               t.weight.text() + "\n";
    }
    std::vector<std::string> free, idle;
    for (int i = 0; i < game.dim(); ++i)
        if (!(dynamics.states >> i & 1)) free.push_back(m.states[std::size_t(i)].name);
    if (!free.empty()) out += "The rates do not depend on " + list(free) + "\n";
    for (const detail::Game::Block& b : game.blocks) {
        const bool counts = std::any_of(game.terms.begin(), game.terms.end(), [&](const detail::Game::Term& t) {
            return std::find(t.blocks.begin(), t.blocks.end(), b.input) != t.blocks.end();
        });
        if (!counts) idle.push_back(m.inputs[std::size_t(b.input)].name);
    }
    if (!idle.empty()) out += "Without influence on V: " + list(idle) + "\n";
    used.add(dynamics);
    if (used.time) out += "The formulas change over time\n";
    return out;
}

Problem reach(const Model& model, const Expr& target) { return Problem(model, Goal::Reach, target); }
Problem avoid(const Model& model, const Expr& unsafe) { return Problem(model, Goal::Avoid, unsafe); }
Problem stay(const Model& model, const Expr& allowed) { return Problem(model, Goal::Stay, allowed); }
Problem worst(const Model& model, const Expr& error) { return Problem(model, Goal::Worst, error); }

std::vector<double> distanceMap(const std::vector<Field::Axis>& axes, const ObstacleMask& mask) {
    if (axes.empty() || axes.size() > std::size_t(kMaxDim))
        throw std::invalid_argument("hjb::distanceMap: a map has 1 to " + std::to_string(kMaxDim) + " axes, got " + std::to_string(axes.size()));
    std::array<double, kMaxDim> lo{}, hi{};
    std::array<int, kMaxDim> points{};
    std::array<BoundaryType, kMaxDim> edges{};
    double diagonal = 0.0;
    for (std::size_t d = 0; d < axes.size(); ++d) {
        lo[d] = axes[d].min;
        hi[d] = axes[d].max;
        points[d] = axes[d].points;
        edges[d] = axes[d].periodic ? BoundaryType::Periodic : BoundaryType::Extrapolate;
        diagonal = std::hypot(diagonal, hi[d] - lo[d]);
    }
    std::vector<double> values = obstacleDistance(Grid::create(int(axes.size()), lo, hi, points, edges), mask).values();
    for (double& v : values) v = std::min(-v, diagonal);
    return values;
}

} // namespace hjb
