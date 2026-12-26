// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Mirror AI, Corp.

#include "hjb/filter.hpp"
#include "detail/closest_input.hpp"
#include "detail/solution.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <functional>
#include <limits>
#include <stdexcept>

namespace hjb {

using detail::Details;
using detail::Game;
using detail::gameOf;
using detail::Given;
using detail::givenBy;
using detail::HalfSpace;
using detail::InputData;
using detail::number;
using detail::Tape;

namespace {

using Answer = std::shared_ptr<const ValueFunction>;

constexpr double kInf = std::numeric_limits<double>::infinity();

[[noreturn]] void fail(const std::string& message) { throw std::invalid_argument("SafetyFilter: " + message); }

/// The rates and the limits as a list of operations, the same one for formulas that are written in the same way. The
/// text of a long formula is cut off.
Tape operations(const Model& model) {
    std::vector<Expr> list = model.rates();
    for (const InputData& input : model.data().inputs) list.insert(list.end(), {input.lo, input.hi, input.radius});
    return Tape(list);
}
bool areSame(const Tape& a, const Tape& b) {
    const auto same = [](const Tape::Entry& p, const Tape::Entry& q) {
        return p.op == q.op && std::equal(p.args, p.args + 6, q.args) && p.index == q.index && p.field == q.field &&
               std::fabs(p.constant - q.constant) <= 1e-11 * std::fabs(p.constant);
    };
    return a.results() == b.results() && std::equal(a.entries().begin(), a.entries().end(), b.entries().begin(), b.entries().end(), same);
}

/// "" if two answers are about the same system, else what differs. The values of parameters and tables
/// count where the rates and the limits use them; the sets may use others.
std::string difference(const std::shared_ptr<const Game>& of_a, const Answer& a, const Answer& b) {
    const Model &m = a->problem().model(), &n = b->problem().model();
    const bool shared = &m.data() == &n.data();
    if (!shared && (m.describe() != n.describe() || !areSame(operations(m), operations(n)))) return "are about different models";
    const std::shared_ptr<const Game> of_b = shared ? of_a : gameOf(*b);
    const Game &game = *of_a, &other = *of_b;
    detail::Dependence used;
    for (const Expr& e : game.drift) used.add(e.node()->dependence);
    for (const Game::Block& block : game.blocks) {
        used.add(block.centre.node()->dependence);
        used.add(block.radius.node()->dependence);
        for (const Expr& e : block.gain) used.add(e.node()->dependence);
    }
    const Given x = givenBy(*a, game.fields), y = givenBy(*b, other.fields);
    for (std::size_t k = 0; k < x.parameters.size(); ++k)
        if ((used.parameters >> k & 1) && x.parameters[k] != y.parameters[k])
            return "were solved with " + m.data().parameters[k].name + " = " + number(x.parameters[k]) + " and " + number(y.parameters[k]);
    for (std::size_t k = 0; k < game.fields.size(); ++k) {
        const auto &one = game.fields[k]->axes, &two = other.fields[k]->axes;
        const std::size_t size = game.fields[k]->values.size();
        const bool same = std::equal(one.begin(), one.end(), two.begin(), two.end(), [](const Field::Axis& u, const Field::Axis& v) {
            return u.min == v.min && u.max == v.max && u.points == v.points && u.periodic == v.periodic;
        });
        if (!same || !std::equal(x.fields[k], x.fields[k] + size, y.fields[k]))
            return "were solved with different tables '" + game.fields[k]->name + "'";
    }
    return "";
}

/// An input at a state: u = centre + radius w with |w| <= 1, and the rates change by gain u.
struct Effect {
    double centre, radius;
    const double* gain;   // by rows, one for each state
};

/// What an answer asks of the input at a state.
struct Demand {
    bool known = false;     // V and its slope
    HalfSpace allowed;      // for the w of all inputs of the control, one after the other
    std::string failure;    // empty if some input satisfies it
    bool lost = false;      // V is beyond its limit
    bool can_help = true;   // if none does, whether it is known what comes closest
};

bool isOutside(const ValueFunction& answer, const std::vector<double>& x) { return answer.verdict(x) == Verdict::OutsideGrid; }

} // namespace

struct SafetyFilter::Impl {
    std::vector<Answer> answers;
    std::shared_ptr<const Game> game;
    Given given;             // the parameters and tables
    double rate;
    std::optional<double> margin;   // none: that of the grid
    double horizon = kInf;   // of the answers that have not settled

    const detail::ModelData& model() const { return answers[0]->problem().model().data(); }
    const InputData& inputOf(std::size_t block) const { return model().inputs[std::size_t(game->blocks[block].input)]; }
    std::string name(std::size_t k) const { return answers.size() == 1 ? "the answer" : "answer " + std::to_string(k + 1); }

    void check(const std::vector<double>& x, const InputValues& nominal, double& remaining) const;
    Demand demand(const ValueFunction& answer, const std::function<std::string()>& which, const std::vector<double>& x, double remaining,
                  const std::vector<double>& drift, const std::vector<Effect>& effects, const std::vector<Effect>& limits) const;
};

SafetyFilter::SafetyFilter(std::vector<Answer> answers, double rate) : impl_(make(std::move(answers), rate, {})) {}
SafetyFilter::SafetyFilter(std::vector<Answer> answers, double rate, double margin) : impl_(make(std::move(answers), rate, margin)) {}

std::shared_ptr<const SafetyFilter::Impl> SafetyFilter::make(std::vector<Answer> answers, double rate, std::optional<double> given) {
    const double margin = given.value_or(0.0);
    if (answers.empty()) fail("there is no answer");
    if (!(rate > 0) || !std::isfinite(rate)) fail("the rate must be a positive number, got " + number(rate));
    if (!(margin >= 0) || !std::isfinite(margin)) fail("the margin must be 0 or a positive number, got " + number(margin));
    auto impl = std::make_shared<Impl>();
    impl->answers = std::move(answers);
    impl->rate = rate;
    impl->margin = given;
    for (std::size_t k = 0; k < impl->answers.size(); ++k) {
        const Answer& answer = impl->answers[k];
        const std::string name = impl->name(k);
        if (!answer) fail(name + " is a null pointer");
        const Problem& p = answer->problem();
        const auto* details = dynamic_cast<const Details*>(answer.get());
        const Details::Extent v = details ? details->extent() : Details::Extent{0.0, kInf, 0.0};
        if (p.goal() != Goal::Avoid && p.goal() != Goal::Stay)
            fail(name + " is about a " + (p.goal() == Goal::Reach ? "reach" : "worst") + " problem; only avoid() and stay() say what is safe");
        if (p.endOnly()) fail(name + " is about the end of the horizon only and does not keep the state safe on the way there");
        // The messages round the numbers, and whoever takes one of them as the margin should not be refused again.
        const double round = 1.001;
        if (given && margin * round < v.least_margin)
            fail("the margin is " + number(margin) + ", but V of " + name + " can be too good by up to " + number(v.least_margin, 4) + ", because a part of its set is thin for the "
                 "grid, see report(). Use at least this margin or a finer grid");
        if (margin > v.height * round)
            fail("the margin is " + number(margin) + ", but V of " + name + " is known only up to " + number(v.height, 4) + ", because the solve cuts it off above. Use a smaller margin "
                 "or a coarser grid, or put the distance into the set: " + (p.goal() == Goal::Avoid ? "avoid(model, set - " : "stay(model, set + ") + number(margin) + ")");
        if (answer->settled()) continue;
        const std::string why = name + " is for " + number(answer->horizon()) + " s and has not settled. Used again and again, it would lead a safe state "
                                "into the unsafe set. Solve with solveUntilSettled() and a limit that is long enough (see report() if it still does not settle), or ";
        const std::vector<double> times = details ? details->times() : std::vector<double>();
        if (times.size() < 2) fail(why + "keep V at several times with SolverOptions::keep and give every call the remaining time");
        if (times.front() > 0) fail(why + "put 0 into SolverOptions::keep: V is known from " + number(times.front()) + " s to go");
        const double error = details->errorBetweenTimes(margin + 2 * v.cell);
        if (std::isinf(error)) fail(why + "keep V at more times: with " + std::to_string(times.size()) + " of them, nothing shows how it changes in between");
        if (error > std::max(margin, v.cell) * round)
            fail("the times at which V of " + name + " was kept are too far apart. Without one of them, V would be off by up to " + number(error, 3) + " there, which is more than " + (given ? "the margin and more than " : "") +
                 "its change over a grid cell, " + number(v.cell, 3) + ". Put more times into SolverOptions::keep" + (given ? ", or use a larger margin" : ""));
        if (std::isfinite(impl->horizon) && std::fabs(answer->horizon() - impl->horizon) > detail::kSameTime * impl->horizon)
            fail("the answers are for " + number(impl->horizon) + " s and for " + number(answer->horizon()) +
                 " s, but there is only one remaining time; solve them for the same horizon");
        impl->horizon = answer->horizon();
    }
    impl->game = gameOf(*impl->answers[0]);
    if (std::none_of(impl->game->blocks.begin(), impl->game->blocks.end(), [](const Game::Block& b) { return b.owner == Player::Control; }))
        fail("the model has no input of the control");
    impl->given = givenBy(*impl->answers[0], impl->game->fields);
    for (std::size_t k = 1; k < impl->answers.size(); ++k) {
        const std::string what = difference(impl->game, impl->answers[0], impl->answers[k]);
        if (!what.empty()) fail("answers 1 and " + std::to_string(k + 1) + " " + what + "; one input can only serve one system");
    }
    return impl;
}

void SafetyFilter::Impl::check(const std::vector<double>& x, const InputValues& nominal, double& remaining) const {
    const auto& states = model().states;
    if (x.size() != states.size()) fail("a state has " + std::to_string(states.size()) + " entries, this one has " + std::to_string(x.size()));
    for (std::size_t i = 0; i < x.size(); ++i)
        if (!std::isfinite(x[i])) fail("the state " + states[i].name + " is not a finite number");
    for (const InputData& input : model().inputs)
        if (input.owner == Player::Control && !nominal.count(input.name)) fail("the nominal input lacks '" + input.name + "'");
    for (const auto& given : nominal) {
        const auto& inputs = model().inputs;
        const auto input = std::find_if(inputs.begin(), inputs.end(), [&](const InputData& i) { return i.name == given.first; });
        if (input == inputs.end() || input->owner != Player::Control) fail("'" + given.first + "' is not an input of the control");
        if (given.second.size() != input->components.size())
            fail("the input '" + given.first + "' has " + std::to_string(input->components.size()) + " components, got " + std::to_string(given.second.size()));
        for (const double u : given.second)
            if (!std::isfinite(u)) fail("the nominal input '" + given.first + "' is not a finite number");
    }
    if (std::isinf(horizon)) return;
    remaining = detail::withoutRoundOff(remaining, horizon);
    if (!(remaining >= 0 && remaining <= horizon * (1 + detail::kSameTime)))
        fail("the answer is for " + number(horizon) + " s, so every call has to say how much of that is left" + (remaining == -1 ? "" : "; got " + number(remaining)));
}

/// d(+-V)/dt + rate (+-V - margin) >= 0, with the margin at this state, against the worst disturbance, with + where V > 0 is safe. `which` returns the
/// name of the answer for messages, or nothing if it is the only one.
Demand SafetyFilter::Impl::demand(const ValueFunction& answer, const std::function<std::string()>& which, const std::vector<double>& x, double remaining,
                                  const std::vector<double>& drift, const std::vector<Effect>& effects, const std::vector<Effect>& limits) const {
    const auto* details = dynamic_cast<const Details*>(&answer);
    const double sign = answer.problem().goal() == Goal::Avoid ? 1.0 : -1.0;
    const auto unlessAlone = [&](const std::string& word) {
        const std::string name = which();
        return name.empty() ? "" : " " + word + " " + name;
    };
    Demand out;
    Details::Moment v{sign * -kInf, {}, 0.0};
    const auto slope = [&] {
        try {
            return details ? details->slopeToFollow(x) : answer.gradient(x);
        } catch (const std::out_of_range&) {
            if (!details) throw;
            return details->slopeBeside(x);
        }
    };
    try {
        if (answer.settled()) {
            const Bounds b = answer.value(x);
            v.value = sign > 0 ? b.lower : b.upper;
            if (std::isfinite(v.value)) v.slope = slope();
        } else {
            v = details->moment(x, remaining);
        }
    } catch (const std::out_of_range&) {}
    out.lost = !(sign * v.value > 0);
    if (v.slope.empty()) {
        out.failure = isOutside(answer, x)     ? "the state is outside the grid" + unlessAlone("of") + ", where nothing is known"
                      : std::isfinite(v.value) ? "V has no slope at this state" + unlessAlone("for")
                                               : "the state is far from safe" + unlessAlone("for") + ", and V has no slope there";
        return out;
    }
    out.known = true;

    double kept = margin.value_or(0.0);
    if (!margin && details) {
        const Details::Extent extent = details->extent();
        kept = std::min(std::max(0.5 * details->cellOfValue(x), extent.least_margin), extent.height);
    }
    HalfSpace& c = out.allowed;
    c.offset = rate * (sign * v.value - kept) - sign * v.growth;
    for (std::size_t i = 0; i < x.size(); ++i) c.offset += sign * v.slope[i] * drift[i];
    double most = 0.0;             // that the control can do
    std::vector<double> lengths;   // of the parts of the normal
    for (std::size_t b = 0; b < effects.size(); ++b) {
        const Game::Pull pull = Game::pull(effects[b].gain, x.size(), std::size_t(game->blocks[b].size), v.slope.data(), nullptr);
        if (game->blocks[b].owner == Player::Disturbance) {
            c.offset -= effects[b].radius * pull.length;
            continue;
        }
        for (const double d : pull.direction) c.normal.push_back(sign * effects[b].radius * d);
        lengths.push_back(effects[b].radius * pull.length);
        most += lengths.back();
    }
    if (!std::isfinite(c.offset + most)) fail("the rates are not finite at this state");
    const double missing = -c.offset - most;
    if (missing <= 1e-7 * most) return out;

    // V is not exact enough for a shortfall that a small part of a grid cell would make up for.
    if (missing > 0.05 * rate * (details ? details->cellOfValue(x) : 0.0))
        out.failure = (out.lost ? "the state is not safe" : "the state is on the safe side, but no input within the limits keeps the distance that the rate and the margin ask for") + unlessAlone("for") +
                      ": V = " + number(v.value, 4);
    // What helps most are the best inputs of the answer. It knows how exact its slope is, and what to do at a kink,
    // where the slope is 0. A small weight for such an input leaves the condition impossible.
    const InputValues advice = answer.inputs(x, answer.settled() ? -1.0 : remaining).control;
    double can = 0.0;
    for (std::size_t b = 0, i = 0, n = 0; b < effects.size(); ++b) {
        if (game->blocks[b].owner != Player::Control) continue;
        const double weight = std::max(lengths[n++], 0.5 * missing / double(lengths.size()));
        double squares = 0.0;
        for (const double u : advice.at(inputOf(b).name)) {
            c.normal[i] = limits[b].radius > 0 ? weight * (u - limits[b].centre) / limits[b].radius : 0.0;
            squares += c.normal[i] * c.normal[i];
            ++i;
        }
        can += std::sqrt(squares);
    }
    out.can_help = can > 0;
    if (out.failure.empty()) c.offset = -can;   // these inputs are good enough, and nothing less
    return out;
}

FilterResult SafetyFilter::operator()(const std::vector<double>& state, const InputValues& nominal, double remaining) const {
    const Game& game = *impl_->game;
    impl_->check(state, nominal, remaining);
    FilterResult out;
    out.control = nominal;
    const auto say = [&](std::string what) {
        what[0] = char(std::toupper(what[0]));
        out.message += (out.message.empty() ? "" : " ") + what + ".";
    };

    // The grid ends at the limits of saturate(), so that a sensor that reads a little too much at the top speed
    // would leave it. The model says that the system cannot be there.
    std::vector<double> x = state;
    for (const Game::Saturation& s : game.saturations) {
        double& value = x[std::size_t(s.state)];
        const double measured = value;
        value = std::min(std::max(value, s.lo), s.hi);
        if (std::fabs(value - measured) <= 0.01 * (s.hi - s.lo)) continue;
        out.feasible = false;
        say("'" + impl_->model().states[std::size_t(s.state)].name + "' is " + number(measured, 4) + ", which the model excludes: it stays between " + number(s.lo, 4) +
            " and " + number(s.hi, 4) + ". The filter takes the closest one of these");
    }

    detail::Point at;
    at.x = x.data();
    at.t = std::isfinite(impl_->horizon) ? std::max(impl_->horizon - remaining, 0.0) : 0.0;
    at.parameters = impl_->given.parameters.data();
    at.fields = impl_->given.fields.data();
    std::vector<double> drift = game.driftAt(at);
    const std::vector<double> numbers = game.inputsAt(at);
    std::vector<Effect> limits;
    for (std::size_t k = 0, next = 0; k < game.blocks.size(); ++k) {
        Effect limit{numbers[next], numbers[next + 1], &numbers[next + 2]};
        next += 2 + x.size() * std::size_t(game.blocks[k].size);
        if (limit.radius < 0 && limit.radius >= -1e-12 * std::max(1.0, std::fabs(limit.centre))) limit.radius = 0;   // the limits meet, but for round-off
        if (!(limit.radius >= 0)) {   // or it is not a number
            const std::string what = "the limits of '" + impl_->inputOf(k).name + "' are not valid at this state";
            if (std::none_of(impl_->answers.begin(), impl_->answers.end(), [&](const Answer& a) { return isOutside(*a, x); })) fail(what);
            out.feasible = false;
            out.lost = true;
            say(what + ", which is outside the grid. The nominal input is passed on");
            return out;
        }
        limits.push_back(limit);
    }
    // On a limit of saturate() the state cannot go on, whatever the input that drives it. Of this input,
    // only the part that makes a difference counts.
    std::vector<Effect> effects = limits;
    for (const Game::Saturation& s : game.saturations) {
        const std::size_t i = std::size_t(s.state);
        const int side = x[i] >= s.hi ? 1 : x[i] <= s.lo ? -1 : 0;
        if (side == 0) continue;
        Effect& e = effects[std::size_t(game.terms[std::size_t(s.term)].blocks[0])];
        const double gain = e.gain[i], before = drift[i];
        double reach = std::fabs(e.radius * gain);
        Game::saturated(side, drift[i], reach);
        if (gain == 0) continue;   // the input does nothing here
        e.centre += (drift[i] - before) / gain;
        e.radius = reach / std::fabs(gain);
    }

    std::vector<std::size_t> steered;   // the blocks of the control
    std::vector<int> sizes;
    std::vector<double> wanted;
    for (std::size_t k = 0; k < game.blocks.size(); ++k) {
        if (game.blocks[k].owner != Player::Control) continue;
        const InputData& input = impl_->inputOf(k);
        const auto distance = [](const std::vector<double>& u, double centre) {
            double squares = 0.0;
            for (const double value : u) squares += (value - centre) * (value - centre);
            return std::sqrt(squares);
        };
        std::vector<double>& u = out.control[input.name];
        const Effect &limit = limits[k], &effect = effects[k];
        const double length = distance(u, limit.centre);
        if (length > limit.radius * (1 + 1e-9) + 1e-12 * std::fabs(limit.centre)) {
            say(input.ball ? "the nominal '" + input.name + "' has the length " + number(length, 4) + ", its limit is " + number(limit.radius, 4)
                           : "the nominal '" + input.name + "' is " + number(u[0], 4) + ", its limits are " + number(limit.centre - limit.radius, 4) +
                                 " and " + number(limit.centre + limit.radius, 4));
            for (double& value : u) value = limit.centre + (value - limit.centre) * (limit.radius / length);
        }
        const double scale = std::max(distance(u, effect.centre), effect.radius);
        for (const double value : u) wanted.push_back(scale > 0 ? (value - effect.centre) / scale : 0.0);
        steered.push_back(k);
        sizes.push_back(game.blocks[k].size);
    }

    std::vector<HalfSpace> allowed;
    bool failed = false, can_help = false;
    for (std::size_t k = 0; k < impl_->answers.size(); ++k) {
        const auto* details = dynamic_cast<const Details*>(impl_->answers[k].get());
        std::vector<const ValueFunction*> all;
        if (details) all = details->madeOf(x, remaining);
        if (all.empty()) all.push_back(impl_->answers[k].get());
        for (const ValueFunction* answer : all) {
            const auto which = [&]() -> std::string {   // the parts of one answer are told apart by their sets
                const std::string name = impl_->answers.size() == 1 ? "" : impl_->name(k);
                return all.size() == 1 ? name : "the part '" + detail::brief(answer->problem().set()) + "'" + (name.empty() ? "" : " of " + name);
            };
            const Demand c = impl_->demand(*answer, which, x, remaining, drift, effects, limits);
            if (c.known) allowed.push_back(c.allowed);
            can_help = can_help || (c.known && c.can_help);
            out.lost = out.lost || c.lost;
            if (c.failure.empty()) continue;
            failed = true;
            say(c.failure);
        }
    }
    const detail::ClosestInput best = detail::closestInput(sizes, wanted, allowed);
    for (std::size_t b = 0, i = 0; b < steered.size(); i += std::size_t(sizes[b++])) {
        const auto first = best.w.begin() + std::ptrdiff_t(i);
        if (std::equal(first, first + sizes[b], wanted.begin() + std::ptrdiff_t(i))) continue;   // the nominal one, without round-off
        const Effect& e = effects[steered[b]];
        std::vector<double>& u = out.control[impl_->inputOf(steered[b]).name];
        for (std::size_t j = 0; j < u.size(); ++j) u[j] = e.centre + e.radius * best.w[i + j];
    }
    if (best.contradiction) {
        failed = true;
        say("no input within the limits satisfies all answers at the same time");
    }
    out.feasible = out.feasible && !failed;
    if (failed) say(can_help ? "the input that helps most is applied" : "the nominal input is passed on, because V does not say what helps");
    if (best.feasible() && best.error > 1e-3) say("the input is safe, but perhaps not the closest one that is");
    out.changed = out.control != nominal;
    return out;
}

} // namespace hjb
