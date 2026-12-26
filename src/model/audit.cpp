// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Mirror AI, Corp.

#include "hjb/audit.hpp"
#include "detail/solution.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <exception>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <system_error>
#include <thread>

namespace hjb {

using detail::Details;
using detail::Game;
using detail::gameOf;
using detail::Given;
using detail::givenBy;
using detail::InputData;
using detail::number;
using detail::Point;
using detail::Tape;

namespace {

using State = std::vector<double>;

constexpr double kInf = std::numeric_limits<double>::infinity();
/// A right answer has some states at kinks of V or of the arrival time that do better or arrive at another time: at most
/// 2 % of them in 26 problems. A larger share than this is a mistake.
constexpr double kUsual = 0.05;

[[noreturn]] void fail(const std::string& message) { throw std::invalid_argument("audit(): " + message); }

/// Random numbers that are the same with every standard library (splitmix64), another sequence for every starting state.
class Random {
public:
    Random(std::uint64_t seed, std::uint64_t sequence) : state_(seed * 0x2545f4914f6cdd1dULL + bits(sequence)) {}
    double operator()(double lo, double hi) { return lo + (hi - lo) * double(next() >> 11) * 0x1p-53; }
    double normal() { return std::sqrt(-2 * std::log((*this)(0x1p-60, 1))) * std::cos((*this)(0, 6.283185307179586)); }

private:
    static std::uint64_t bits(std::uint64_t z) {
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        return z ^ (z >> 31);
    }
    std::uint64_t next() { return bits(state_ += 0x9e3779b97f4a7c15ULL); }
    std::uint64_t state_;
};

/// The question as it was written, with the values of the parameters and tables that the answer
/// counts on. Of what the library derives from the model, only the order of the tables is used.
class Original {
public:
    Original(const ValueFunction& answer, const Game& game) : model_(answer.problem().model().data()) {
        const Problem& p = answer.problem();
        std::vector<Expr> limits;
        for (const InputData& input : model_.inputs) {
            limits.push_back(input.ball ? Expr(0.0) : 0.5 * (input.lo + input.hi));
            limits.push_back(input.ball ? input.radius : 0.5 * (input.hi - input.lo));
        }
        rates_ = Tape(p.model().rates(), game.fields);
        limits_ = Tape(limits, game.fields);
        sets_ = Tape({p.set(), p.obstacle().value_or(1.0)}, game.fields);
        given_ = givenBy(answer, sets_.fields());
    }

    Point pointAt(const State& x, double t) const {
        Point at;
        at.x = x.data();
        at.t = t;
        at.parameters = given_.parameters.data();
        at.fields = given_.fields.data();
        return at;
    }

    /// The obstacle is 1 if there is none.
    Details::OfSets setsAt(const State& x, double t) const {
        double s[2];
        sets_.evaluate(pointAt(x, t), s);
        return {s[0], s[1]};
    }

    /// Centre and radius of every input.
    std::vector<double> limitsAt(const State& x, double t) const {
        std::vector<double> out(limits_.results().size());
        limits_.evaluate(pointAt(x, t), out.data());
        return out;
    }

    /// The state after dt with constant inputs, by a Runge-Kutta method of fourth order.
    State step(const State& x, double t, double dt, const std::vector<double>& inputs) const {
        const State a = rates(x, t, inputs), b = rates(moved(x, 0.5 * dt, a), t + 0.5 * dt, inputs),
                    c = rates(moved(x, 0.5 * dt, b), t + 0.5 * dt, inputs), d = rates(moved(x, dt, c), t + dt, inputs);
        State mean(x.size());
        for (std::size_t i = 0; i < x.size(); ++i) mean[i] = (a[i] + 2 * b[i] + 2 * c[i] + d[i]) / 6;
        return moved(x, dt, mean);
    }

    State rates(const State& x, double t, const std::vector<double>& inputs) const {
        State out(x.size());
        Point at = pointAt(x, t);
        at.w = inputs.data();
        rates_.evaluate(at, out.data());
        return out;
    }

private:
    State moved(State x, double dt, const State& rates) const {
        for (std::size_t i = 0; i < x.size(); ++i) {
            x[i] += dt * rates[i];
            const auto& limits = model_.states[i].limits;   // of saturate()
            if (limits) x[i] = std::min(std::max(x[i], limits->lo), limits->hi);
        }
        return x;
    }

    const detail::ModelData& model_;
    Tape rates_, limits_, sets_;
    Given given_;
};

class Audit {
public:
    Audit(const ValueFunction& answer, const AuditOptions& options)
        : answer_(answer), options_(options), problem_(answer.problem()), model_(problem_.model().data()),
          details_(dynamic_cast<const Details*>(&answer)), game_(gameOf(answer)), original_(answer, *game_),
          timed_(answer.arrivalKind() == ArrivalKind::TravelTime), latest_(details_ && details_->canArriveEarlier()) {
        if (options.states < 1) fail("states must be positive, got " + std::to_string(options.states));
        if (options.random_disturbances < 0) fail("random_disturbances must not be negative");
        if (options.time_step == 0 || !std::isfinite(options.time_step)) fail("time_step must be positive, got " + number(options.time_step));
        if (std::isnan(options.tolerance)) fail("the tolerance is not a number");
        if (std::isnan(options.duration) || options.duration == 0 || std::isinf(options.duration)) fail("the duration must be positive");
        chooseBox();
        starts_ = State(options.states * model_.states.size());
        for (int k = 0; k < options.states; ++k) {
            Random random(options.seed, std::uint64_t(k));
            for (std::size_t i = 0; i < lo_.size(); ++i) starts_[std::size_t(k) * lo_.size() + i] = random(lo_[i], hi_[i]);
        }
        findRates();
        chooseDuration();
    }

    AuditResult run();

private:
    State start(int k) const {
        const auto first = starts_.begin() + std::ptrdiff_t(std::size_t(k) * lo_.size());
        return {first, first + std::ptrdiff_t(lo_.size())};
    }

    void chooseBox() {
        const std::size_t n = model_.states.size();
        lo_ = options_.lo;
        hi_ = options_.hi;
        if (lo_.empty() && hi_.empty()) {
            const auto* solution = dynamic_cast<const Solution*>(&answer_);
            if (!solution) fail("the problem was solved in other states, so give the box of the starting states with AuditOptions::lo and hi, in the states of the problem");
            lo_.assign(solution->grid().min.begin(), solution->grid().min.begin() + std::ptrdiff_t(n));
            hi_.assign(solution->grid().max.begin(), solution->grid().max.begin() + std::ptrdiff_t(n));
        }
        if (lo_.size() != n || hi_.size() != n)
            fail("lo and hi need " + std::to_string(n) + " entries, got " + std::to_string(lo_.size()) + " and " + std::to_string(hi_.size()));
        for (std::size_t i = 0; i < n; ++i)
            if (!(lo_[i] <= hi_[i]) || !std::isfinite(hi_[i] - lo_[i]))
                fail("the box of the starting states goes from " + number(lo_[i]) + " to " + number(hi_[i]) + " in '" + model_.states[i].name + "'");
    }

    void chooseDuration() {
        const double horizon = answer_.settled() ? details_ ? details_->solvedFor() : 0.0 : answer_.horizon();
        double step = options_.time_step > 0 ? options_.time_step : smallStep();
        duration_ = options_.duration;
        if (!answer_.settled()) {
            if (duration_ < 0) duration_ = horizon;
            const bool at_the_end = problem_.goal() == Goal::Reach || problem_.endOnly();
            if (duration_ > horizon * (1 + 1e-9) || (at_the_end && duration_ < horizon * (1 - 1e-9)))
                fail("the answer is for " + number(horizon) + " s, so a duration of " + number(duration_) + " s does not test it");
        } else if (duration_ < 0) {
            // An answer that does not say how long it took to settle gets three times what the slowest state
            // needs to cross the box.
            duration_ = horizon > 0 ? 3 * horizon : std::min(3 * crossing(), 1e4 * step);
        }
        if (!answer_.settled() && !timed_ && details_) {
            const std::vector<double> times = details_->times();
            if (times.size() < 2 || times.front() > horizon - duration_ * (1 - 1e-9))
                fail("the answer is for " + number(horizon) + " s and has not settled, so its inputs depend on the time that is left. Keep V at several times from 0 on "
                     "with SolverOptions::keep, or use solveUntilSettled() with a limit that is long enough");
        }
        whole_ = duration_ >= horizon * (1 - 1e-9);
        if (options_.time_step < 0) step = std::min(step, 0.01 * duration_);
        const double steps = std::ceil(duration_ / step * (1 - 1e-9));
        if (steps < 10) fail("a time step of " + number(step) + " s is too long for " + number(duration_) + " s; set AuditOptions::time_step");
        if (steps > 1e8) fail("a time step of " + number(step) + " s is too short for " + number(duration_) + " s; set AuditOptions::time_step or duration");
        steps_ = int(steps);
        dt_ = duration_ / steps_;
    }

    /// The time that the slowest state which moves at all needs from one side of the box to the other.
    double crossing() const {
        double longest = 0.0;
        for (std::size_t i = 0; i < fastest_.size(); ++i)
            if (fastest_[i] > 0) longest = std::max(longest, (hi_[i] - lo_[i]) / fastest_[i]);
        return longest > 0 ? longest : 1.0;
    }

    /// A third of what the solver took, in which no state moves by more than a quarter of a grid step. If that is not known: the time in
    /// which no state moves by more than a thousandth of the box.
    double smallStep() const {
        if (details_ && details_->timeStep() > 0) return details_->timeStep() / 3;
        double shortest = kInf;
        for (std::size_t i = 0; i < fastest_.size(); ++i)
            if (fastest_[i] > 0 && hi_[i] > lo_[i]) shortest = std::min(shortest, 1e-3 * (hi_[i] - lo_[i]) / fastest_[i]);
        return shortest;
    }

    /// The largest rate of every state at the starts, for inputs at both ends of their limits.
    void findRates() {
        fastest_ = State(lo_.size());
        for (int k = 0; k < options_.states; ++k) {
            const State x = start(k);
            const double t = answer_.settled() ? 0.0 : answer_.horizon() * k / options_.states;
            const std::vector<double> limits = original_.limitsAt(x, t);
            for (const int side : {-1, 1}) {
                std::vector<double> inputs;
                for (std::size_t i = 0; i < model_.inputs.size(); ++i)
                    inputs.insert(inputs.end(), model_.inputs[i].components.size(), limits[2 * i] + side * limits[2 * i + 1]);
                const State rates = original_.rates(x, t, inputs);
                for (std::size_t i = 0; i < x.size(); ++i)
                    if (std::isfinite(rates[i])) fastest_[i] = std::max(fastest_[i], std::fabs(rates[i]));
            }
        }
    }

    /// What happened from one start with one disturbance. Success is the smallest value of the set's formula for
    /// Avoid, minus the largest one for Stay and Worst, and minus the smallest one before an obstacle was hit
    /// for Reach. So it is positive if the goal was met, and V promises as much of it.
    struct Outcome {
        double success;
        State where;            // it was decided
        double when;
        double tolerance = 0.0; // of the success
        double close = kInf;    // when the state first was within the tolerance of a target; `when` is when it got there
        double entered = 0.0;   // how far the state was in the obstacle, in the units of its formula
        bool blocked = false;   // by more than the tolerance there, and before it got to the target
        bool left = false;      // the grid, or the states for which the formulas are finite
        bool to_the_end = false;   // but success includes what the answer promises for the rest
    };
    Outcome simulate(State x, bool guaranteed, bool random_disturbance, Random& random) const;
    std::vector<double> inputsAt(const State& x, double t, bool guaranteed) const;
    std::vector<double> allowed(std::vector<double> inputs, const State& x, double t, std::vector<double>* directions, double pace, Random& random) const;

    /// What one start contributes to the result.
    struct Verdicts {
        bool inside = false, guaranteed = false, not_guaranteed = false, broken = false, too_pessimistic = false, mistimed = false, left = false, short_by_half = false;
        double missed = 0.0;
    };
    Verdicts judge(int k) const;

    const ValueFunction& answer_;
    const AuditOptions& options_;
    const Problem& problem_;
    const detail::ModelData& model_;
    const Details* details_;    // null if the answer has none
    std::shared_ptr<const Game> game_;
    Original original_;
    State lo_, hi_, starts_, fastest_;
    double duration_ = 0.0, dt_ = 0.0;
    bool whole_ = true;         // the runs take as long as V looks ahead
    bool timed_ = false;        // arrival() is the time until the target is reached
    bool latest_ = false;       // or a time by which it is
    int steps_ = 0;
    double cell_ = 0.0;         // how much V changes over a cell, for an answer without details
};

/// The inputs that the answer recommends, in the order of the model. Throws std::out_of_range
/// outside the grid.
std::vector<double> Audit::inputsAt(const State& x, double t, bool guaranteed) const {
    BestInputs best = answer_.inputs(x, answer_.settled() ? -1.0 : std::max(answer_.horizon() - t, 0.0));
    if (!guaranteed && problem_.goal() == Goal::Reach && std::any_of(best.clear.begin(), best.clear.end(), [](const auto& input) { return !input.second; })) {
        // Where the target is out of reach there is no recommendation. V still says what gets closer.
        const std::vector<double> p = answer_.gradient(x);
        const BestInputs closer = game_->bestInputs(original_.pointAt(x, t), p.data());
        for (const auto& input : best.clear) {
            const std::string& name = input.first;
            if (!input.second) (best.control.count(name) ? best.control : best.disturbance)[name] = (best.control.count(name) ? closer.control : closer.disturbance).at(name);
        }
    }
    std::vector<double> out;
    for (const InputData& input : model_.inputs) {
        const InputValues& given = input.owner == Player::Control ? best.control : best.disturbance;
        const auto values = given.find(input.name);
        if (values == given.end() || values->second.size() != input.components.size())
            fail("the answer recommends no value for '" + input.name + "', or one with the wrong size");
        for (const double w : values->second)
            if (!std::isfinite(w)) fail("the answer recommends a value for '" + input.name + "' that is not a finite number");
        out.insert(out.end(), values->second.begin(), values->second.end());
    }
    return out;
}

Audit::Outcome Audit::simulate(State x, bool guaranteed, bool random_disturbance, Random& random) const {
    const Goal goal = problem_.goal();
    const bool reach = goal == Goal::Reach, end_only = problem_.endOnly();
    Outcome out{reach ? -kInf : kInf, x, 0.0};
    double nearest = kInf, most = kInf; // the least value of the obstacle's formula, and the most success that it leaves
    std::vector<double> way;            // the success at every step, where the time of the arrival counts
    // A cell of the grid, and what one time step changes there: not more, because a formula like x^2 - 1 is steep elsewhere.
    const auto tolerance = [&](const State& at, double time, const Details::OfSets& step) {
        const Details::OfSets cell = details_ ? details_->cellOfSets(at, time) : Details::OfSets{cell_, cell_};
        const double given = options_.tolerance;
        return given >= 0 ? Details::OfSets{given, given} : Details::OfSets{cell.set + step.set, cell.obstacle + step.obstacle};
    };
    Details::OfSets decisive{0.0, 0.0};  // the change around out.where
    const auto finish = [&] {
        out.tolerance = tolerance(out.where, out.when, decisive).set;
        const auto close = std::find_if(way.begin(), way.end(), [&](double success) { return success >= -out.tolerance; });
        out.close = close == way.end() ? kInf : dt_ * double(close - way.begin());
        return out;
    };
    std::vector<double> directions;     // of the random disturbance, as parts of the radius
    // Quick changes average out and slow ones may miss the moment that matters, so each run has its own pace.
    const double pace = std::exp(random(0, std::log(double(steps_))));
    State last = x;
    Details::OfSets before{0.0, 0.0};   // how much the last time step changed the formulas
    for (int k = 0;; ++k) {
        const double t = k * dt_;
        const Details::OfSets now = original_.setsAt(x, t);

        // The next state comes first. At a kink, the time step before or the one after it can hide how far a state gets.
        State next;                     // stays empty at the end, outside the grid, and where the rates are not known
        Details::OfSets after{0.0, 0.0};
        if (k < steps_) try {
            next = original_.step(x, t, dt_, allowed(inputsAt(x, t, guaranteed), x, t, random_disturbance ? &directions : nullptr, pace, random));
            if (!std::all_of(next.begin(), next.end(), [](double v) { return std::isfinite(v); })) next.clear();
        } catch (const std::out_of_range&) {}
        if (!next.empty()) {
            const Details::OfSets then = original_.setsAt(next, t);
            after = {std::fabs(then.set - now.set), std::fabs(then.obstacle - now.obstacle)};
        }
        const Details::OfSets step{std::max(before.set, after.set), std::max(before.obstacle, after.obstacle)};

        if (now.obstacle < std::min(nearest, 0.0)) {
            // Its formula has units of its own, and so has its tolerance. There is none if nothing was promised.
            nearest = now.obstacle;
            if (guaranteed) out.entered = -nearest;
            if (!guaranteed || out.entered > tolerance(x, t, step).obstacle) {
                most = nearest;
                out.blocked = out.blocked || out.success < -tolerance(out.where, out.when, decisive).set;
            }
        }
        const double success = goal == Goal::Avoid ? now.set : std::min(-now.set, most);
        if (guaranteed && timed_) way.push_back(success);
        if (end_only ? k == steps_ : reach ? success > out.success : success < out.success) {
            out.success = success;
            out.where = x;
            out.when = t;
            decisive = step;
        }
        if (k == steps_ || (reach && !end_only && success >= 0)) return finish();
        if (next.empty()) {
            out.left = true;
            // A settled answer itself promises that from the last state in the grid on, it stays as good as V there for ever.
            if (!guaranteed && !reach && answer_.settled()) {
                const Bounds v = answer_.value(last);
                out.success = std::min(out.success, goal == Goal::Avoid ? v.lower : -v.upper);
                out.to_the_end = true;
            }
            return finish();
        }
        last = std::move(x);
        x = std::move(next);
        before = after;
    }
}

/// Whatever the answer recommends, the limits of the model hold. With `directions`, the disturbance follows these and not the
/// answer; they change now and then.
std::vector<double> Audit::allowed(std::vector<double> inputs, const State& x, double t, std::vector<double>* directions, double pace, Random& random) const {
    if (directions && (directions->empty() || random(0, pace) < 1)) {
        directions->assign(inputs.size(), 0.0);
        for (const InputData& input : model_.inputs) {
            double squares = 0.0;
            const std::size_t first = std::size_t(input.first), end = first + input.components.size();
            for (std::size_t i = first; i < end; ++i) squares += std::pow((*directions)[i] = random.normal(), 2);
            const double strength = std::min(random(0, 2), 1.0);   // often the full one
            for (std::size_t i = first; i < end; ++i) (*directions)[i] *= strength / std::sqrt(squares);
        }
    }
    const std::vector<double> limits = original_.limitsAt(x, t);
    for (std::size_t n = 0; n < model_.inputs.size(); ++n) {
        const InputData& input = model_.inputs[n];
        const double centre = limits[2 * n], radius = limits[2 * n + 1];
        const std::size_t first = std::size_t(input.first), end = first + input.components.size();
        double squares = 0.0;
        for (std::size_t i = first; i < end; ++i) {
            if (directions && input.owner == Player::Disturbance) inputs[i] = centre + radius * (*directions)[i];
            squares += std::pow(inputs[i] - centre, 2);
        }
        const double length = std::sqrt(squares);
        // Where the limits are not a number, neither are the inputs, and the run ends.
        if (!(length <= radius)) for (std::size_t i = first; i < end; ++i) inputs[i] = centre + (inputs[i] - centre) * (radius / length);
    }
    return inputs;
}

Audit::Verdicts Audit::judge(int k) const {
    Verdicts out;
    const State x = start(k);
    const Goal goal = problem_.goal();
    const bool sets = goal != Goal::Worst;
    const Bounds v = answer_.value(x);
    if (std::isnan(v.lower) || std::isnan(v.upper)) fail("the answer gives a V that is not a number");
    if (sets) {
        Verdict verdict = answer_.verdict(x);
        if (verdict == Verdict::Undecided && options_.tolerance >= 0) verdict = answer_.verdict(x, options_.tolerance);
        out.inside = verdict != Verdict::OutsideGrid;
        out.guaranteed = verdict == Verdict::Guaranteed;
        out.not_guaranteed = verdict == Verdict::NotGuaranteed;
    } else {   // the largest error is promised from both sides
        out.inside = out.guaranteed = out.not_guaranteed = std::isfinite(v.lower) || std::isfinite(v.upper);
    }
    if (!out.guaranteed && !out.not_guaranteed) return out;

    // The least and the largest success that is promised. A way to a target says nothing about how far
    // it goes into it, so there only the arrival counts.
    double least = goal == Goal::Avoid ? v.lower : -v.upper, most = goal == Goal::Avoid ? v.upper : -v.lower;
    if (sets) {
        least = std::max(least, 0.0);
        most = std::min(most, 0.0);
    }
    if (goal == Goal::Reach && !problem_.endOnly()) least = 0.0;

    Random random(options_.seed ^ 0x5851f42d4c957f2dULL, std::uint64_t(k));
    for (int run = 0; run <= (out.guaranteed ? options_.random_disturbances : 0); ++run) {
        const Outcome o = simulate(x, out.guaranteed, run > 0, random);
        out.left = out.left || o.left;
        const double tolerance = options_.tolerance >= 0 || !details_ ? o.tolerance : std::max(o.tolerance, details_->cellOfValue(x));
        // Of a run that left the grid, or did not take as long as V looks ahead, only what cannot change any more counts.
        const bool ended_early = o.left || !whole_;
        const bool can_improve = ended_early && (goal == Goal::Reach || problem_.endOnly());
        const bool can_get_worse = ended_early && !o.to_the_end && (goal != Goal::Reach || problem_.endOnly());
        if (out.guaranteed) {
            const double missed = can_improve ? 0.0 : least - o.success;
            out.missed = std::max({out.missed, missed, o.entered});
            out.broken = out.broken || o.blocked || missed > tolerance;
            out.short_by_half = out.short_by_half || missed > 0.5 * o.tolerance;
        }
        if (out.guaranteed && timed_ && std::isfinite(o.close)) {
            // Late is who is not even close to the target in time, or never gets into it, and early who would be in time if the way from close to
            // the target took twice as long. No disturbance may make it late, but only the best one has to prevent early, and
            // that only if arrival() is more than a bound.
            const double promised = answer_.arrival(x);
            const bool late = !(o.close <= 1.05 * promised) || (o.success < 0 && !can_improve && promised < 0.9 * duration_), early = run == 0 && !latest_ && o.success >= 0 && o.close > 0 && 2 * o.when - o.close < 0.95 * promised;
            out.mistimed = out.mistimed || late || early;
        }
        if (out.not_guaranteed && run == 0 && !can_get_worse) out.too_pessimistic = o.success - most > tolerance;
    }
    return out;
}

AuditResult Audit::run() {
    if (!details_ && options_.tolerance < 0 && problem_.goal() != Goal::Worst) {
        // An answer calls about half a cell too close to call. That is the largest |V| of such states or, if V is
        // much steeper at some of them, the smallest of the others.
        double undecided = 0.0, decided = kInf;
        for (int k = 0; k < options_.states; ++k) {
            const Bounds v = answer_.value(start(k));
            const double size = std::min(std::fabs(v.lower), std::fabs(v.upper));
            const Verdict verdict = answer_.verdict(start(k));
            if (verdict == Verdict::OutsideGrid || !std::isfinite(size)) continue;
            if (verdict == Verdict::Undecided) undecided = std::max(undecided, size);
            else decided = std::min(decided, size);
        }
        cell_ = 2 * std::min(undecided, decided);
    }

    std::vector<Verdicts> verdicts(std::size_t(options_.states));
    std::atomic<int> next{0};
    std::mutex mutex;
    int first_error = options_.states;
    std::exception_ptr error;
    const auto work = [&] {
        for (int k = next++; k < options_.states; k = next++) try {
                verdicts[std::size_t(k)] = judge(k);
            } catch (...) {
                next = options_.states;   // starts before this one are already being worked on
                const std::lock_guard<std::mutex> lock(mutex);
                if (k < first_error) {
                    first_error = k;
                    error = std::current_exception();
                }
            }
    };
    const unsigned workers = std::min(std::thread::hardware_concurrency(), unsigned(options_.states));
    std::vector<std::thread> threads;
    threads.reserve(workers);
    try {
        for (unsigned n = 1; n < workers; ++n) threads.emplace_back(work);
    } catch (const std::system_error&) {}   // no more threads; this one works too
    work();
    for (std::thread& t : threads) t.join();
    if (error) std::rethrow_exception(error);

    AuditResult out;
    out.time_step = dt_;
    std::vector<int> broken;
    for (int k = 0; k < options_.states; ++k) {
        const Verdicts& v = verdicts[std::size_t(k)];
        out.states += v.inside;
        out.guaranteed += v.guaranteed;
        out.broken += v.broken;
        out.worst_break = std::max(out.worst_break, v.missed);
        out.not_guaranteed += v.not_guaranteed;
        out.too_pessimistic += v.too_pessimistic;
        out.mistimed += v.mistimed;
        out.short_by_half += v.short_by_half;
        out.left_grid += v.left;
        if (v.broken) broken.push_back(k);
    }
    std::stable_sort(broken.begin(), broken.end(), [&](int a, int b) { return verdicts[std::size_t(a)].missed > verdicts[std::size_t(b)].missed; });
    for (std::size_t i = 0; i < std::min<std::size_t>(broken.size(), 10); ++i) out.examples.push_back(start(broken[i]));
    return out;
}

} // namespace

AuditResult audit(const ValueFunction& answer, const AuditOptions& options) { return Audit(answer, options).run(); }

bool AuditResult::passed() const {
    return guaranteed > 0 && broken == 0 && too_pessimistic <= kUsual * not_guaranteed && mistimed <= kUsual * guaranteed;
}

std::string AuditResult::text() const {
    if (states == 0) return "No starting state was in the grid, so nothing was tested.";
    const int undecided = std::max(states - guaranteed - not_guaranteed, 0);
    std::string out = std::to_string(states) + " starting states, in time steps of " + number(time_step, 2) + " s. ";
    const bool worst = guaranteed + not_guaranteed > states;   // only there, a state counts as both
    if (worst)
        out += "The error got larger than V says by at most " + number(worst_break, 3) + ", and from " + std::to_string(broken) +
               " of them by more than the tolerance. From " + std::to_string(too_pessimistic) + ", it stayed smaller against the best disturbance. ";
    else
        out += std::to_string(guaranteed) + " guaranteed, of which " + std::to_string(broken) + " failed; missed by at most " + number(worst_break, 3) + ". " +
               std::to_string(not_guaranteed) + " not guaranteed, of which " + std::to_string(too_pessimistic) + " did better than promised. " +
               std::to_string(undecided) + " too close to call. ";
    if (mistimed > 0) out += std::to_string(mistimed) + " of the guaranteed ones reached the target at another time than arrival() says, or stopped just short of it. ";
    if (left_grid > 0) out += "From " + std::to_string(left_grid) + ", the state left the grid before the end. ";
    if (broken > 0) {
        out += "So the answer or the inputs that it recommends are wrong there, for example at (";
        for (std::size_t i = 0; !examples.empty() && i < examples[0].size(); ++i) out += (i ? ", " : "") + number(examples[0][i], 4);
        out += "). If a shorter AuditOptions::time_step helps, only the control loop is too slow. ";
        if (broken < 0.01 * guaranteed) out += "If the few that failed are close to a kink of V or to the edge of what is reached, a finer grid or more kept times help. ";
    }
    if (worst && too_pessimistic > kUsual * not_guaranteed)
        out += "So V is too large by more than a grid step at these " + std::to_string(too_pessimistic) + " states. Solve on a finer grid: if there are not fewer then, the answer, or a reduction behind it, is wrong. ";
    else if (too_pessimistic > kUsual * not_guaranteed)
        out += "So many that do better mean that the answer, or a reduction behind it, is probably wrong, and not only too careful. ";
    if (mistimed > kUsual * guaranteed) out += "So many mean that the arrival times, or a reduction behind them, are probably wrong, or that the inputs lose time where the arrival "
                                                     "time jumps, as for a state that just misses its target and has to come round again. ";
    if (guaranteed == 0) out += "No state was guaranteed, so no promise was tested. ";
    if (undecided > states / 2) out += "Most states were too close to call, so little was tested. ";
    if (left_grid > states / 2) out += "What happened outside the grid was not tested. ";
    // A right answer had this at 0.7 % of the states at most, one with too few points on an axis at 2.6 % of those on the grid.
    const bool too_good = broken == 0 && short_by_half > 0.02 * guaranteed;
    if (too_good)
        out += "From " + std::to_string(short_by_half) + " states, V promises more than half a grid step too much, counted in changes of the set's formula. It is too good there: some axis may have too few points. ";
    if (passed()) out += "Nothing contradicts the answer" + std::string(too_good ? " by more than the error of the grid" : "") + (left_grid > states / 2 ? " in the part that was tested. " : ". ");
    out.pop_back();
    return out;
}

} // namespace hjb
