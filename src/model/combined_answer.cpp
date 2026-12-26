// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Mirror AI, Corp.

/// The answer to a problem whose set was split into parts, from the answers for the parts.

#include "detail/reduction.hpp"

#include <algorithm>
#include <cmath>
#include <functional>
#include <map>
#include <stdexcept>

namespace hjb {
namespace detail {

namespace {

using State = std::vector<double>;
using Leaves = std::vector<std::shared_ptr<const LeafAnswer>>;

constexpr double kUnknown = std::numeric_limits<double>::quiet_NaN();

class CombinedAnswer : public ValueFunction, public Details {
public:
    CombinedAnswer(std::shared_ptr<const Plan::Data> plan, Leaves leaves, Leaves moments, std::vector<std::size_t> solves, std::string notes, const Given& given)
        : plan_(std::move(plan)), leaves_(std::move(leaves)), moments_(std::move(moments)), solves_(std::move(solves)), notes_(std::move(notes)),
          sets_({problem().set(), problem().obstacle().value_or(1.0)}, given.tables), given_(given.with(sets_.fields())) {}

    const Problem& problem() const override { return plan_->original; }
    const Given* given() const override { return &given_; }
    double horizon() const override {
        double shortest = INFINITY;
        for (const auto& v : leaves_) shortest = std::min(shortest, v->horizon());
        return shortest;
    }
    bool settled() const override {
        return std::all_of(leaves_.begin(), leaves_.end(), [](const auto& v) { return v->settled(); });
    }

    Bounds value(const State& x) const override {
        Bounds b = combine<Bounds>([&](std::size_t i) { return leaves_[i]->value(x); }, [](const Combination& c, Bounds p, const Bounds& q) {
            p = c.largest ? Bounds{std::max(p.lower, q.lower), std::max(p.upper, q.upper)} : Bounds{std::min(p.lower, q.lower), std::min(p.upper, q.upper)};
            if (!c.exact) (c.largest ? p.upper : p.lower) = c.largest ? INFINITY : -INFINITY;
            return p;
        });
        const Bounds start = atTheStart(x);
        b = {std::max(b.lower, start.lower), std::min({b.upper, start.upper, highestAtMoments(x, 0.0)})};
        // The errors of the grid can bring the bounds past each other. Then the more careful one counts.
        if (b.lower > b.upper) (avoid() ? b.lower : b.upper) = avoid() ? b.upper : b.lower;
        return b;
    }

    Verdict verdict(const State& x, double margin) const override {
        const Verdict v = verdictOf([&](std::size_t i) { return leaves_[i]->verdict(x, margin); }, false);
        return isLost(x, margin) ? Verdict::NotGuaranteed : v;
    }

    Verdict verdictOverBox(const State& lo, const State& hi, double margin) const override {
        const Verdict v = verdictOf([&](std::size_t i) { return leaves_[i]->verdictOverBox(lo, hi, margin); }, true);
        if (v == Verdict::Guaranteed || v == Verdict::NotGuaranteed) return v;
        State centre(lo.size());
        for (std::size_t i = 0; i < lo.size(); ++i) centre[i] = 0.5 * (lo[i] + hi[i]);
        return worse(v, verdict(centre, margin));
    }

    State gradient(const State& x) const override { return leaves_[deciding(heights(x, -1.0))]->gradient(x); }

    /// Every input follows the part that decides among those on which it acts. For an input that has to win on
    /// all of them, that is the best one, and to help a part that does not decide can do no harm.
    BestInputs inputs(const State& x, double remaining) const override {
        if (!settled()) remaining = withoutRoundOff(remaining, horizon());
        if (!settled() && arrivalKind() != ArrivalKind::TravelTime && !(remaining >= 0 && remaining <= horizon() * (1 + kSameTime)))
            throw std::logic_error("inputs(): this answer is for " + number(horizon()) + " s and has not settled, so say how much of that is left, and keep V "
                                   "at such times with SolverOptions::keep");
        State h;
        if (arrivalKind() == ArrivalKind::TravelTime) h = arrivals(x);
        if (std::none_of(h.begin(), h.end(), [](double t) { return std::isfinite(t); })) h = heights(x, remaining);
        const std::size_t first = deciding(h);
        std::map<std::size_t, BestInputs> advice;
        BestInputs best;
        const std::vector<InputData>& inputs = problem().model().data().inputs;
        for (std::size_t k = 0; k < inputs.size(); ++k) {
            const int followed = follow(plan_->combination, h, int(k));
            const std::size_t i = followed < 0 ? first : std::size_t(followed);   // which has the centre of the limits for it
            if (!advice.count(i)) advice.emplace(i, leaves_[i]->inputs(x, remaining));
            const BestInputs& from = advice.at(i);
            const bool control = inputs[k].owner == Player::Control;
            const std::string& name = inputs[k].name;
            (control ? best.control : best.disturbance)[name] = (control ? from.control : from.disturbance).at(name);
            // If there is none to follow, it acts on nothing, or on parts of which nothing is known here.
            best.clear[name] = followed >= 0 ? from.clear.at(name) : std::none_of(plan_->acts.begin(), plan_->acts.end(), [&](const std::vector<bool>& acts) { return acts[k]; });
        }
        return best;
    }

    /// The parts count from different times on if only some of them change over time.
    ArrivalKind arrivalKind() const override {
        ArrivalKind kind = leaves_[0]->arrivalKind();
        for (const auto& v : leaves_) if (v->arrivalKind() == ArrivalKind::LatestDeparture) kind = ArrivalKind::LatestDeparture;
        return kind;
    }
    double arrival(const State& x) const override {   // only a union has one
        if (arrivalKind() == ArrivalKind::None) return leaves_[0]->arrival(x);
        double first = INFINITY;
        for (const double t : arrivals(x)) if (t < first) first = t;   // not for one that is unknown
        return first;
    }
    bool canArriveEarlier() const override { return plan_->relation != Relation::Exact; }

    /// Where the control has to win on all parts, a filter that looked after the one that decides would let the others get worse.
    std::vector<const ValueFunction*> madeOf(const State& x, double remaining) const override {
        std::vector<const ValueFunction*> out;
        collect(plan_->combination, heights(x, remaining), out);
        return out;
    }
    std::vector<double> times() const override {
        for (const auto& v : leaves_) if (!v->settled()) return v->times();
        return leaves_[0]->times();
    }
    double errorBetweenTimes(double height) const override {
        double most = 0.0;
        for (const auto& v : leaves_) if (!v->settled()) most = std::max(most, v->errorBetweenTimes(height));
        return most;
    }
    Extent extent() const override {   // that holds for all parts
        Extent all = leaves_[0]->extent();
        for (const auto& v : leaves_) {
            const Extent e = v->extent();
            all = {std::min(all.cell, e.cell), std::min(all.height, e.height), std::max(all.least_margin, e.least_margin)};
        }
        return all;
    }
    double solvedFor() const override {
        double longest = 0.0;
        for (const auto& v : leaves_) longest = std::max(longest, v->solvedFor());
        return longest;
    }
    double timeStep() const override {
        double shortest = leaves_[0]->timeStep();
        for (const auto& v : leaves_) shortest = std::min(shortest, v->timeStep());
        return shortest;
    }
    double cellOfValue(const State& x) const override {
        const int i = follow(plan_->combination, heights(x, -1.0), -1);
        return i < 0 ? 0.0 : leaves_[std::size_t(i)]->cellOfValue(x);
    }
    OfSets cellOfSets(const State& x, double time) const override {
        OfSets most{0.0, 0.0};
        for (const auto& v : leaves_) {
            const OfSets s = v->cellOfSets(x, time);
            most = {std::max(most.set, s.set), std::max(most.obstacle, s.obstacle)};
        }
        return most;
    }

    std::string report() const override {
        std::string out = describeCombination(*plan_) + notes_;
        for (std::size_t i = 0; i < leaves_.size(); ++i) {
            out += "\nPart " + std::to_string(i + 1) + ". " + leaves_[i]->origin();
            if (solves_[i] == i) {
                out += leaves_[i]->reportOfSolve();
                continue;
            }
            const std::vector<std::string> names = plan_->leaves[i].problem().model().stateNames(), others = plan_->leaves[solves_[i]].problem().model().stateNames();
            out += "The same question as for part " + std::to_string(solves_[i] + 1) + ", so that one solve answered both, with ";
            for (std::size_t k = 0; k < names.size(); ++k) out += (k ? ", '" : "'") + names[k] + "' for '" + others[k] + "'";
            out += ".\n";
        }
        return out;
    }

private:
    bool avoid() const { return problem().goal() == Goal::Avoid; }
    /// For the control. Else it has to win on all parts.
    bool oneIsEnough(const Combination& c) const { return c.largest == avoid(); }

    /// One value from those of the leaves: of(i) is that of leaf i, and join(c, a, b) puts two values of parts of c together.
    template <typename Value, typename Of, typename Join>
    Value combine(const Of& of, const Join& join) const { return combineParts<Value>(plan_->combination, of, join); }
    template <typename Value, typename Of, typename Join>
    static Value combineParts(const Combination& c, const Of& of, const Join& join) {
        if (c.parts.empty()) return of(c.leaf);
        Value v = combineParts<Value>(c.parts[0], of, join);
        for (std::size_t i = 1; i < c.parts.size(); ++i) v = join(c, v, combineParts<Value>(c.parts[i], of, join));
        return v;
    }

    /// Where one part is enough, all of them can fail without a failure of the whole: if they are only a bound, or
    /// each fails at another state of a box.
    template <typename Of>
    Verdict verdictOf(const Of& of, bool box) const {
        return combine<Verdict>(of, [&](const Combination& c, Verdict a, Verdict b) {
            if (!oneIsEnough(c)) return worse(a, b);
            for (const Verdict v : {Verdict::Guaranteed, Verdict::OutsideGrid, Verdict::Undecided}) if (a == v || b == v) return v;
            return c.exact && !box ? Verdict::NotGuaranteed : Verdict::Undecided;
        });
    }

    /// What the sets alone say about V, with the whole horizon to go: the payoff at the start is one of those on
    /// the way, and V is never below the depth in an obstacle.
    Bounds atTheStart(const State& x) const {
        double s[2];
        sets_.evaluate(given_.pointAt(x.data()), s);
        const double blocked = problem().obstacle() ? -s[1] : -INFINITY;
        if (!std::isfinite(s[0] + s[1])) return {};
        if (problem().endOnly()) return {blocked, INFINITY};
        if (avoid()) return {-INFINITY, s[0]};
        return problem().goal() == Goal::Reach ? Bounds{blocked, std::max(s[0], blocked)} : Bounds{s[0], INFINITY};
    }
    /// V is not above the value for any one moment.
    double highestAtMoments(const State& x, double margin) const {
        double least = INFINITY;
        for (const double t : moments_.empty() ? std::vector<double>() : moments_[0]->times())
            least = std::min(least, combine<double>([&](std::size_t i) { return moments_[i]->highest(x, t, margin); },
                                                    [](const Combination& c, double a, double b) { return c.largest ? std::max(a, b) : std::min(a, b); }));
        return least;
    }
    /// Whether a bound on the other side says that the control cannot win.
    bool isLost(const State& x, double margin) const {
        const Bounds start = atTheStart(x);   // without an error of the grid
        const double least = std::max(margin, 0.0);
        return avoid() ? start.upper <= -least || highestAtMoments(x, margin) <= 0 : start.lower > least;
    }

    /// V of a part as one number, where only one bound may be known.
    double height(const Bounds& b) const {
        const double careful = avoid() ? b.lower : b.upper, other = avoid() ? b.upper : b.lower;
        return std::isfinite(careful) ? careful : std::isfinite(other) ? other : kUnknown;
    }
    /// V of every part with some time to go, or with the whole horizon if remaining < 0. Unknown outside its grid.
    State heights(const State& x, double remaining) const {
        State out;
        for (const auto& v : leaves_) {
            const bool now = remaining < 0 || v->settled() || v->times().size() < 2;
            try {
                out.push_back(now ? height(v->value(x)) : v->moment(x, remaining).value);
            } catch (const std::out_of_range&) {
                out.push_back(kUnknown);
            }
        }
        return out;
    }
    /// When each part can be reached. Infinite if it cannot, and unknown outside its grid, where arrival() is infinite as well.
    State arrivals(const State& x) const {
        State out = heights(x, -1.0);
        for (std::size_t i = 0; i < out.size(); ++i) if (!std::isnan(out[i])) out[i] = leaves_[i]->arrival(x);
        return out;
    }

    /// The same for a combination. Unknown if it depends on a part that is.
    double heightOf(const Combination& c, const State& heights) const {
        return combineParts<double>(c, [&](std::size_t i) { return heights[i]; }, [&](const Combination& of, double a, double b) {
            if (std::isnan(a) || std::isnan(b)) return !oneIsEnough(of) ? kUnknown : std::isnan(a) ? b : a;
            return of.largest ? std::max(a, b) : std::min(a, b);
        });
    }
    /// The leaf that decides about V, or among those on which an input acts if input >= 0. -1 if there is none.
    int follow(const Combination& c, const State& heights, int input) const {
        if (c.parts.empty()) return input < 0 || plan_->acts[c.leaf][std::size_t(input)] ? int(c.leaf) : -1;
        int leaf = -1;
        double best = 0.0;
        for (const Combination& part : c.parts) {
            const int i = follow(part, heights, input);
            const double h = heightOf(part, heights);
            if (i < 0 || std::isnan(h) || (leaf >= 0 && (c.largest ? h <= best : h >= best))) continue;
            leaf = i;
            best = h;
        }
        return leaf;
    }
    /// The leaves that have to hold together: every part if the control has to win on all, else the best one. If none
    /// is known, any does.
    void collect(const Combination& c, const State& heights, std::vector<const ValueFunction*>& out) const {
        if (c.parts.empty()) return out.push_back(leaves_[c.leaf].get());
        if (!oneIsEnough(c)) {
            for (const Combination& part : c.parts) collect(part, heights, out);
            return;
        }
        const Combination* best = &c.parts[0];
        for (const Combination& part : c.parts) {
            const double h = heightOf(part, heights), b = heightOf(*best, heights);
            if (std::isnan(b) || (c.largest ? h > b : h < b)) best = &part;
        }
        collect(*best, heights, out);
    }
    std::size_t deciding(const State& heights) const {
        if (std::isnan(heightOf(plan_->combination, heights)))
            throw std::out_of_range("the state is outside the grids of the parts that decide here; ask verdict() first, or solve on larger grids");
        return std::size_t(follow(plan_->combination, heights, -1));
    }

    std::shared_ptr<const Plan::Data> plan_;
    Leaves leaves_, moments_;
    std::vector<std::size_t> solves_;   // for every leaf the first one that the same solve answers
    std::string notes_;
    Tape sets_;   // set and obstacle
    Given given_;   // also for tables that the sets do not use
};

} // namespace

std::shared_ptr<const ValueFunction> combine(std::shared_ptr<const Plan::Data> plan, Leaves leaves, Leaves moments, std::vector<std::size_t> solves,
                                             const std::string& notes, const Given& given) {
    return std::make_shared<const CombinedAnswer>(std::move(plan), std::move(leaves), std::move(moments), std::move(solves), notes, given);
}

} // namespace detail
} // namespace hjb
