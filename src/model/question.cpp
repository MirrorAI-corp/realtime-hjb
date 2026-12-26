// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Mirror AI, Corp.

#include "detail/question.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace hjb {
namespace detail {

namespace {

bool changesOverTime(const std::vector<Expr>& formulas) {
    return std::any_of(formulas.begin(), formulas.end(), [](const Expr& e) { return e.node()->dependence.time; });
}

/// Whether every state has a component of the input of its own, which always moves it.
bool movesEveryState(const Game::Term& t, std::size_t dim) {
    if (std::size_t(t.size) != dim) return false;
    for (std::size_t i = 0; i < dim; ++i) {
        int row = 0, column = 0;
        for (std::size_t j = 0; j < dim; ++j) {
            const Expr &a = t.gain[i * dim + j], &b = t.gain[j * dim + i];
            if (!a.isConstant()) return false;
            row += a.constant() != 0;
            column += b.isConstant() && b.constant() != 0;
        }
        if (row != 1 || column != 1) return false;
    }
    return true;
}

} // namespace

Question::Question(const Problem& p)
    : problem(p), reach(p.goal() == Goal::Reach), sign(p.goal() == Goal::Stay || p.goal() == Goal::Worst ? -1.0 : 1.0),
      meaning(reach ? kReached : p.goal() == Goal::Worst ? kLargest : kDanger), tube(!p.endOnly()), game(p.model(), reach ? Goal::Reach : Goal::Avoid), target(sign * p.set()) {
    if (p.obstacle()) wall = -*p.obstacle();
    fields = Tape(setFormulas(), game.fields).fields();
    moving = changesOverTime(rateFormulas()) || changesOverTime(setFormulas());
    steers_everywhere = std::any_of(game.terms.begin(), game.terms.end(),
                                    [&](const Game::Term& t) { return game.signOf(t) == game.control_sign && movesEveryState(t, game.drift.size()); });
}

std::vector<Expr> Question::rateFormulas() const {
    std::vector<Expr> out = game.drift;
    for (const Game::Term& t : game.terms) {
        out.push_back(t.weight);
        out.insert(out.end(), t.gain.begin(), t.gain.end());
    }
    const std::size_t bounds = out.size();
    out.insert(out.end(), game.bounds.begin(), game.bounds.end());
    for (const Game::Saturation& s : game.saturations) out[bounds + std::size_t(s.state)] = 0.0;
    return out;
}

std::vector<Expr> Question::setFormulas() const {
    std::vector<Expr> out = {target};
    if (wall) out.push_back(*wall);
    return out;
}

std::size_t numberToSet(const std::vector<ParameterData>& known, const Expr& parameter, double value, const std::string& what) {
    const auto it = std::find_if(known.begin(), known.end(), [&](const ParameterData& p) { return p.symbol.node() == parameter.node(); });
    if (it == known.end())
        throw std::invalid_argument(what + ": '" + parameter.text() + "' is not a parameter of the model; make one with Model::parameter()");
    if (!std::isfinite(value)) throw std::invalid_argument(what + ": the value of '" + it->name + "' is not finite");
    return std::size_t(it - known.begin());
}

std::size_t numberToSet(const std::vector<std::shared_ptr<const Field::Data>>& known, const Field& field, const std::vector<double>& values,
                        const std::string& what) {
    const auto it = std::find(known.begin(), known.end(), field.data());
    const std::string name = what + ": the table '" + field.name() + "' ";
    if (it == known.end()) throw std::invalid_argument(name + "is not used by the problem");
    if (values.size() != field.values().size())
        throw std::invalid_argument(name + "has " + std::to_string(field.values().size()) + " values, got " + std::to_string(values.size()));
    for (const double v : values)
        if (!std::isfinite(v)) throw std::invalid_argument(name + "must have finite values");
    return std::size_t(it - known.begin());
}

} // namespace detail
} // namespace hjb
