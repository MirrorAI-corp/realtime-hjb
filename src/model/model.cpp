// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Mirror AI, Corp.

#include "hjb/model.hpp"
#include "detail/game.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace hjb {

using detail::Dependence;
using detail::InputData;
using detail::kMaxSymbols;
using detail::ModelData;
using detail::Op;
using detail::StateData;

namespace {

[[noreturn]] void fail(const std::string& message) { throw std::invalid_argument("Model: " + message); }

/// Copies of a Model share their data, which therefore never change: every change makes new ones.
ModelData& change(std::shared_ptr<ModelData>& data) {
    data = std::make_shared<ModelData>(*data);
    return *data;
}

void checkName(const ModelData& m, const std::string& name) {
    if (name.empty()) fail("a name is empty");
    const auto taken = [&](const auto& list) {
        return std::any_of(list.begin(), list.end(), [&](const auto& s) { return s.name == name; });
    };
    if (taken(m.states) || taken(m.inputs) || taken(m.parameters)) fail("the name '" + name + "' is used twice");
}

Expr addState(ModelData& m, const std::string& name, bool angle) {
    checkName(m, name);
    if (m.states.size() == std::size_t(kMaxSymbols)) fail("more than " + std::to_string(kMaxSymbols) + " states");
    m.states.push_back({name, angle, detail::symbol(Op::State, int(m.states.size()), name), {}, {}});
    m.state_names.push_back(name);
    return m.states.back().symbol;
}

/// The input without its limits.
InputData& addInput(ModelData& m, const std::string& name, Player owner, int size) {
    checkName(m, name);
    if (m.components + size > kMaxSymbols) fail("more than " + std::to_string(kMaxSymbols) + " input components");
    InputData input{name, owner, false, m.components, {}, {}, {}, {}, {}};
    for (int i = 0; i < size; ++i) {
        const std::string component = size == 1 ? name : name + "[" + std::to_string(i) + "]";
        input.components.push_back(detail::symbol(Op::Input, m.components + i, component));
    }
    m.components += size;
    m.inputs.push_back(input);
    return m.inputs.back();
}

Expr addInterval(std::shared_ptr<ModelData>& data, const std::string& name, Player owner, const Interval& limits) {
    const std::string what = "the limits of '" + name + "'";
    detail::checkFormula(*data, limits.lo, "Model: " + what, false);
    detail::checkFormula(*data, limits.hi, "Model: " + what, false);
    Expr centre, radius;
    detail::named("Model: " + what, [&] {
        detail::Algebra algebra;
        centre = algebra.simplify(0.5 * (limits.lo + limits.hi));
        radius = algebra.simplify(0.5 * (limits.hi - limits.lo));
    });
    if (radius.isConstant() && radius.constant() < 0)
        fail(what + " are swapped: lo = " + limits.lo.text() + ", hi = " + limits.hi.text());
    InputData& input = addInput(change(data), name, owner, 1);
    input.lo = limits.lo;
    input.hi = limits.hi;
    input.centre = centre;
    input.radius = radius;
    return input.components[0];
}

std::vector<Expr> addBall(std::shared_ptr<ModelData>& data, const std::string& name, Player owner, const Ball& limits) {
    if (limits.size < 1) fail("'" + name + "' needs at least one component, got " + std::to_string(limits.size));
    const std::string what = "the radius of '" + name + "'";
    detail::checkFormula(*data, limits.radius, "Model: " + what, false);
    const Expr radius = detail::Algebra().simplify(limits.radius);
    if (radius.isConstant() && radius.constant() < 0) fail(what + " is negative: " + limits.radius.text());
    InputData& input = addInput(change(data), name, owner, limits.size);
    input.ball = true;
    input.radius = limits.radius;
    return input.components;
}

/// The number of a state, given by its symbol.
std::size_t stateNumber(const ModelData& m, const Expr& state, const std::string& function) {
    for (std::size_t i = 0; i < m.states.size(); ++i)
        if (m.states[i].symbol.node() == state.node()) return i;
    fail("the first argument of " + function + "() must be a state of this model, got '" + state.text() + "'");
}

std::shared_ptr<const ModelData::Tapes> tapesOf(const ModelData& m, const std::vector<Expr>& rates) {
    auto tapes = std::atomic_load(&m.cache.tapes);
    if (tapes) return tapes;
    std::vector<Expr> centres;
    for (const InputData& input : m.inputs) centres.insert(centres.end(), input.components.size(), input.centre);
    tapes = std::make_shared<const ModelData::Tapes>(ModelData::Tapes{detail::Tape(centres), detail::Tape(rates)});
    std::atomic_store(&m.cache.tapes, tapes);
    return tapes;
}

} // namespace

Model::Model() : data_(std::make_shared<ModelData>()) {
    static const Expr time = detail::symbol(Op::Time, 0, "t");   // the same for all models
    data_->time = time;
}

Expr Model::state(const std::string& name) { return addState(change(data_), name, false); }
Expr Model::angle(const std::string& name) { return addState(change(data_), name, true); }
Expr Model::time() const { return data_->time; }

Expr Model::parameter(const std::string& name, double value) {
    if (!std::isfinite(value)) fail("the value of the parameter '" + name + "' is not finite");
    ModelData& m = change(data_);
    checkName(m, name);
    if (m.parameters.size() == std::size_t(kMaxSymbols)) fail("more than " + std::to_string(kMaxSymbols) + " parameters");
    m.parameters.push_back({name, value, detail::symbol(Op::Parameter, int(m.parameters.size()), name, value)});
    return m.parameters.back().symbol;
}

Expr Model::control(const std::string& name, const Interval& limits) {
    return addInterval(data_, name, Player::Control, limits);
}
std::vector<Expr> Model::control(const std::string& name, const Ball& limits) {
    return addBall(data_, name, Player::Control, limits);
}
Expr Model::disturbance(const std::string& name, const Interval& limits) {
    return addInterval(data_, name, Player::Disturbance, limits);
}
std::vector<Expr> Model::disturbance(const std::string& name, const Ball& limits) {
    return addBall(data_, name, Player::Disturbance, limits);
}

void Model::rate(const Expr& state, const Expr& value) {
    const std::size_t i = stateNumber(*data_, state, "rate");
    detail::checkFormula(*data_, value, "Model: the rate of '" + data_->states[i].name + "'", true);
    change(data_).states[i].rate = value;
}

void Model::saturate(const Expr& state, double lo, double hi) {
    const std::size_t i = stateNumber(*data_, state, "saturate");
    const StateData& s = data_->states[i];
    if (s.angle) fail("the angle '" + s.name + "' cannot be saturated; make it a state()");
    if (!std::isfinite(lo) || !std::isfinite(hi) || !(lo < hi))
        fail("saturate('" + s.name + "') needs finite lo < hi, got " + detail::number(lo) + " and " + detail::number(hi));
    change(data_).states[i].limits = detail::Range(lo, hi);
}

int Model::dim() const { return int(data_->states.size()); }
bool Model::isAngle(int state) const {
    if (state < 0 || state >= dim()) fail("there is no state " + std::to_string(state));
    return data_->states[std::size_t(state)].angle;
}

const std::vector<std::string>& Model::stateNames() const { return data_->state_names; }

std::vector<Expr> Model::states() const {
    std::vector<Expr> out;
    for (const StateData& s : data_->states) out.push_back(s.symbol);
    return out;
}

std::vector<Expr> Model::rates() const {
    if (data_->states.empty()) fail("there are no states");
    std::vector<Expr> out;
    for (const StateData& s : data_->states) {
        if (!s.rate) fail("the state '" + s.name + "' has no rate; set it with rate(), to 0 if the state is constant");
        out.push_back(*s.rate);
    }
    return out;
}

std::vector<double> Model::rates(const std::vector<double>& x, const InputValues& inputs, double t) const {
    const ModelData& m = *data_;
    const auto tapes = tapesOf(m, rates());
    if (x.size() != m.states.size())
        fail("rates() needs " + std::to_string(m.states.size()) + " states, got " + std::to_string(x.size()));
    std::vector<double> w(std::size_t(m.components)), out(x.size());
    detail::Point at;
    at.x = x.data();
    at.t = t;
    tapes->centres.evaluate(at, w.data());
    for (const auto& given : inputs) {
        const auto named = [&](const InputData& i) { return i.name == given.first; };
        const auto input = std::find_if(m.inputs.begin(), m.inputs.end(), named);
        if (input == m.inputs.end()) fail("there is no input '" + given.first + "'");
        if (given.second.size() != input->components.size())
            fail("the input '" + given.first + "' has " + std::to_string(input->components.size()) + " components, got " +
                 std::to_string(given.second.size()));
        std::copy(given.second.begin(), given.second.end(), w.begin() + input->first);
    }
    at.w = w.data();
    tapes->rates.evaluate(at, out.data());
    // On a limit of saturate() the state cannot go on.
    for (std::size_t i = 0; i < out.size(); ++i) {
        const auto& limits = m.states[i].limits;
        if (limits && ((x[i] >= limits->hi && out[i] > 0) || (x[i] <= limits->lo && out[i] < 0))) out[i] = 0.0;
    }
    return out;
}

std::string Model::describe() const {
    const ModelData& m = *data_;
    std::string out;
    for (const StateData& s : m.states) {
        out += s.name + "' = " + (s.rate ? s.rate->text() : "?  (no rate set)");
        if (s.angle) out += "    (" + s.name + " is an angle)";
        if (s.limits)
            out += "    (" + s.name + " stays within [" + detail::number(s.limits->lo) + ", " +
                   detail::number(s.limits->hi) + "])";
        out += "\n";
    }
    for (const Player owner : {Player::Control, Player::Disturbance})
        for (const InputData& i : m.inputs) {
            if (i.owner != owner) continue;
            out += owner == Player::Control ? "control " : "disturbance ";
            const std::string size = std::to_string(i.components.size());
            if (i.ball) out += "|" + i.name + "| <= " + i.radius.text() + "    (" + size + " components)\n";
            else out += i.name + " in [" + i.lo.text() + ", " + i.hi.text() + "]\n";
        }
    for (const detail::ParameterData& p : m.parameters)
        out += "parameter " + p.name + " = " + detail::number(p.value) + "\n";
    return out;
}

void Model::check() const { detail::Game(*this, Goal::Reach); }

} // namespace hjb
