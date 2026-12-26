// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Mirror AI, Corp.

#include "detail/reduction.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace hjb {
namespace detail {

namespace {

std::vector<Expr> setsOf(const Problem& p) { return {p.set(), p.obstacle().value_or(1.0)}; }

} // namespace

Lift::Lift(const Problem& p, const Leaf& l) : original(p), leaf(l), game(Game(p.model(), p.goal()), slopesOf(p.model(), l)) {
    sets = Tape(setsOf(p), game.fields);
    coordinates = Tape(leaf.coordinates(), sets.fields());
    tables = coordinates.fields();
    small_sets = Tape(setsOf(leaf.problem()), tables);
    std::vector<Expr> list;
    for (const std::vector<Expr>& row : slopesOf(p.model(), leaf)) list.insert(list.end(), row.begin(), row.end());
    slopes = Tape(list, tables);
    for (std::size_t i = 0; i < leaf.coordinates().size(); ++i)
        ends.push_back(leaf.problem().model().isAngle(int(i)) ? std::vector<End>() : endsOf(leaf.coordinates()[i]));
}

std::vector<Gap> Lift::gaps(const Grid& grid, double horizon, const Given& values) const {
    const Given given = values.with(tables);
    const Problem& p = leaf.problem();
    const std::uint64_t used = p.set().node()->dependence.states | p.obstacle().value_or(1.0).node()->dependence.states;
    std::vector<Gap> out;
    for (int i = 0; i < grid.dim; ++i) {
        const std::size_t axis = std::size_t(i);
        const std::string name = "'" + p.model().stateNames()[axis] + "'";
        const Dependence uses = leaf.coordinates()[axis].node()->dependence;
        const bool can_change = !p.model().isAngle(i) && (uses.parameters || uses.fields);
        for (const End& end : can_change ? endsOf(leaf.coordinates()[axis], &given) : ends[axis]) {
            Gap gap{i, end.upper, end.upper ? grid.max[axis] : grid.min[axis], false};
            const double width = end.upper ? end.value - gap.edge : gap.edge - end.value, round_off = 1e-9 * grid.dx[axis];
            const std::string where = number(end.value), edge = number(gap.edge);
            const auto fail = [&](const std::string& message) { throw std::invalid_argument("Plan: " + message); };
            if (width < -round_off)
                fail(name + (end.upper ? " is never above " : " is never below ") + where + ", but its axis " +
                     (end.upper ? "ends at " + edge + "; end it" : "begins at " + edge + "; begin it") +
                     (end.reached ? " half a cell" : "") + (end.upper ? " below " : " above ") + where);
            if (!end.reached) continue;
            if (grid.bdry[axis] == BoundaryType::Extrapolate)
                fail("a line that is continued beyond the " + std::string(end.upper ? "upper" : "lower") + " end of " + name +
                     " can create a set that does not exist; make the grid with gridFor()");
            gap.wide = width > grid.dx[axis] + round_off;
            if (gap.wide) {
                // Every grid point at that end of the axis, once for all that only differ in other states than the sets use.
                int index[kMaxDim] = {};
                index[i] = end.upper ? grid.N[axis] - 1 : 0;
                for (int d = 0; d >= 0;) {
                    std::vector<Range> x;
                    for (int k = 0; k < grid.dim; ++k) x.push_back(grid.coord(k, index[k]));
                    Range set[2];   // over the horizon, because the sets can move
                    small_sets.range(given.boxOf(x.data(), Range(0, horizon)), set);
                    const bool blocked = set[1].hi <= 0;   // V cannot fall there
                    if (!blocked && !(endsInSet(p) && set[0].hi <= 0))
                        fail("the axis of " + name + (end.upper ? " ends at " : " begins at ") + edge + ", so states with " +
                             (end.upper ? "larger" : "smaller") + " values, which others can pass through, are missing; " +
                             (end.upper ? "end" : "begin") + " it at most one cell (" + number(grid.dx[axis]) + ") " +
                             (end.upper ? "below " : "above ") + where +
                             (endsInSet(p) ? ", or where all states are inside " + std::string(nameOfSet(p.goal())) : ""));
                    if (!blocked) gap.known = std::max({gap.known, set[0].hi, p.obstacle() ? -set[1].lo : -INFINITY});
                    for (d = grid.dim - 1; d >= 0 && (d == i || !(used >> d & 1) || ++index[d] == grid.N[std::size_t(d)]); --d)
                        if (d != i) index[d] = 0;
                }
            }
            out.push_back(gap);
        }
    }
    return out;
}

std::vector<std::vector<Expr>> slopesOf(const Model& model, const Leaf& leaf) {
    std::vector<std::vector<Expr>> D;
    for (const Expr& z : leaf.coordinates()) {
        D.emplace_back();
        for (const Expr& x : model.states()) D.back().push_back(derivative(z, x).value);
    }
    return D;
}

Verdict worse(Verdict a, Verdict b) {
    for (const Verdict v : {Verdict::NotGuaranteed, Verdict::OutsideGrid, Verdict::Undecided})
        if (a == v || b == v) return v;
    return Verdict::Guaranteed;
}

namespace {

/// V(x) = W(z) with the coordinates z of x.
class LiftedAnswer : public LeafAnswer {
public:
    LiftedAnswer(std::shared_ptr<const Lift> lift, std::shared_ptr<const PolicySolution> small, const Given& given)
        : lift_(std::move(lift)), small_(std::move(small)), given_(given.with(lift_->tables)), gaps_(lift_->gaps(small_->grid(), small_->horizon(), given_)) {
        for (const Gap& g : gaps_) known_ = std::max(known_, g.known);
        const std::vector<Range> anything(problem().model().states().size(), Range(-INFINITY, INFINITY));
        const Sets all = setsOver(lift_->sets, anything, Range(0, horizon()));
        lowest_ = all.set.lo;
        highest_ = std::max(all.set.hi, all.constraint());
    }

    const Problem& problem() const override { return lift_->original; }
    const Given* given() const override { return &given_; }
    double horizon() const override { return small_->horizon(); }
    bool settled() const override { return small_->settled(); }
    ArrivalKind arrivalKind() const override { return small_->arrivalKind(); }

    Bounds value(const std::vector<double>& x) const override {
        const std::vector<double> z = coordinates(x);
        if (isOffGrid(z)) {
            const Sets now = setsAt(x, 0.0);
            if (bySets(now, 0.0) == Verdict::OutsideGrid) return {};
            return {now.constraint(), std::max(now.set.hi, now.constraint())};
        }
        const Bounds b = small_->value(z);
        if (std::isfinite(known_)) {
            // A control that wants to get in finds nothing beyond the edge of the grid. V stays above that of the edge there, by up to a cell.
            const double least = known_ + (problem().goal() == Goal::Reach ? small_->cellOfValue(z) : 0.0);
            if (b.lower < least) return {-INFINITY, std::max(b.upper, known_)};
        }
        return {possible(b.lower), possible(b.upper)};
    }

    Verdict verdict(const std::vector<double>& x, double margin) const override {
        const std::vector<double> z = coordinates(x);
        return isOffGrid(z) ? bySets(setsAt(x, 0.0), margin) : small_->verdict(z, margin);
    }

    /// The coordinates of a box fill no box, so this takes one that contains them. It can be larger
    /// than needed: the answer can be less certain than the states deserve, but not more.
    Verdict verdictOverBox(const std::vector<double>& lo, const std::vector<double>& hi, double margin) const override {
        check(lo);
        check(hi);
        std::vector<Range> x, z(lift_->coordinates.results().size());
        for (std::size_t i = 0; i < lo.size(); ++i) {
            if (!(lo[i] <= hi[i]))
                throw std::invalid_argument("verdictOverBox: lo > hi, or NaN, for '" + problem().model().stateNames()[i] + "'");
            x.push_back({lo[i], hi[i]});
        }
        const auto all_of_it = [&] { return bySets(setsOver(lift_->sets, x), margin); };
        lift_->coordinates.range(given_.boxOf(x.data()), z.data());
        for (const Range& r : z)
            if (!r.finite) return all_of_it();
        Verdict in_gaps = Verdict::Guaranteed;
        for (const Gap& g : gaps_) {
            Range& r = z[std::size_t(g.axis)];
            const Range moved = g.upper ? Range(std::min(r.lo, g.edge), std::min(r.hi, g.edge))
                                        : Range(std::max(r.lo, g.edge), std::max(r.hi, g.edge));
            if (moved.lo == r.lo && moved.hi == r.hi) continue;
            if (g.wide) {   // the sets decide about the part in the gap, and the grid about the rest
                std::vector<Range> part = z;
                part[std::size_t(g.axis)] = g.upper ? Range(std::max(r.lo, g.edge), r.hi) : Range(r.lo, std::min(r.hi, g.edge));
                in_gaps = worse(in_gaps, bySets(setsOver(lift_->small_sets, part), margin));
                if (moved.lo == moved.hi) return in_gaps;
            }
            r = moved;
        }
        std::vector<double> from, to;
        for (const Range& r : z) {
            from.push_back(r.lo);
            to.push_back(r.hi);
        }
        const Verdict v = worse(in_gaps, small_->verdictOverBox(from, to, margin));
        return v == Verdict::OutsideGrid ? all_of_it() : v;
    }

    std::vector<double> gradient(const std::vector<double>& x) const override {
        return lifted(x, small_->gradient(coordinatesOrThrow(x)));
    }

    /// The inputs of the original model, along the slope that the smaller answer follows.
    BestInputs inputs(const std::vector<double>& x, double remaining) const override {
        Policy policy;       // none where the sets have decided already
        if (!isOffGrid(coordinates(x)) || bySets(setsAt(x, timeWith(remaining)), 0.0) == Verdict::OutsideGrid)
            policy = small_->policy(coordinatesOrThrow(x), remaining);
        const auto at = [&](const std::vector<double>& state) { return policy.inputs(lift_->game, given_.pointAt(state.data(), policy.time), lift_->leaf.coordinates().size()); };
        BestInputs best = at(x);
        if (std::all_of(best.clear.begin(), best.clear.end(), [](const auto& input) { return input.second; })) return best;
        const std::vector<double> beside = besideKink(x);
        if (beside == x) return best;
        const std::map<std::string, bool> clear = best.clear;
        best = at(beside);
        best.clear = clear;
        return best;
    }

    double arrival(const std::vector<double>& x) const override {
        const bool there = arrivalKind() != ArrivalKind::None && bySets(setsAt(x, horizon()), 0.0) == Verdict::Guaranteed;
        return there ? 0.0 : small_->arrival(coordinatesOrThrow(x));
    }

    Moment moment(const std::vector<double>& x, double remaining) const override {
        if (problem().goal() == Goal::Reach && isOffGrid(coordinates(x))) {   // it can have arrived, as value() and inputs() know
            const Sets then = setsAt(x, timeWith(remaining));
            if (bySets(then, 0.0) == Verdict::Guaranteed) return {then.set.hi, std::vector<double>(x.size()), 0.0};
        }
        Moment out = small_->moment(coordinatesOrThrow(x), remaining);
        out.value = possible(out.value);
        try {
            out.slope = lifted(x, out.slope);
        } catch (const std::out_of_range&) {
            out.slope = lifted(besideKink(x), out.slope);
        }
        return out;
    }
    std::vector<double> slopeToFollow(const std::vector<double>& x) const override { return lifted(x, small_->slopeToFollow(coordinatesOrThrow(x))); }
    std::vector<double> slopeBeside(const std::vector<double>& x) const override {
        return lifted(besideKink(x), small_->slopeToFollow(coordinatesOrThrow(x)));
    }
    double highest(const std::vector<double>& x, double remaining, double margin) const override {
        const std::vector<double> z = coordinates(x);
        if (isOffGrid(z)) return INFINITY;
        const Moment m = small_->moment(z, remaining);
        if (margin >= 0) return m.value + margin;
        double squares = 0.0;
        for (std::size_t d = 0; d < z.size(); ++d) squares += std::pow(m.slope[d] * small_->grid().dx[d], 2);
        return m.value + 0.5 * std::max(std::sqrt(squares), small_->cellOfValue(z));   // the slope can be 0 at a kink
    }
    std::vector<double> times() const override { return small_->times(); }
    double errorBetweenTimes(double height) const override { return small_->errorBetweenTimes(height); }
    Extent extent() const override { return small_->extent(); }
    double solvedFor() const override { return small_->solvedFor(); }
    double timeStep() const override { return small_->timeStep(); }
    double cellOfValue(const std::vector<double>& x) const override {
        const std::vector<double> z = coordinates(x);
        return z.empty() ? 0.0 : small_->cellOfValue(z);
    }
    OfSets cellOfSets(const std::vector<double>& x, double time) const override {
        const std::vector<double> z = coordinates(x);
        return z.empty() ? OfSets{0.0, 0.0} : small_->cellOfSets(z, time);
    }

    std::string origin() const override {
        const std::vector<std::string>& names = lift_->leaf.problem().model().stateNames();
        std::string out = "Asked in the states " + quoted(problem().model().stateNames()) + ", solved in " + quoted(names) + ":\n";
        for (const ReductionStep& s : lift_->leaf.steps()) {
            out += "    " + s.what + "\n";
            for (const std::string& a : s.assumptions) out += "    provided that " + a + "\n";
        }
        for (const Gap& g : gaps_) {
            const std::string where = "'" + names[std::size_t(g.axis)] + (g.upper ? "' above " : "' below ") + number(g.edge, 6);
            out += "States with " + where + (g.wide ? " are left out of the grid; for them, only the sets were looked at.\n"
                                                    : " are answered as if they were there, where the grid ends.\n");
        }
        if (known_ > -INFINITY)
            out += "Because of that, V is not known where it is below " + number(known_, 6) + ": value() has only a bound there" +
                   (problem().goal() == Goal::Reach ? ", and up to a grid cell above that," : ",") + " and gradient() means nothing.\n";
        return out;
    }
    std::string reportOfSolve() const override { return small_->report(); }

private:
    /// The physical time with some time to go.
    double timeWith(double remaining) const { return remaining >= 0 && std::isfinite(horizon()) ? horizon() - remaining : 0.0; }

    /// Values of the set and the obstacle at some states.
    struct Sets {
        Range set, obstacle;
        bool has_obstacle;
        double constraint() const { return has_obstacle ? -obstacle.lo : -INFINITY; }   // V is never below it
    };
    Sets setsAt(const std::vector<double>& x, double time) const {
        check(x);
        double values[2];
        lift_->sets.evaluate(given_.pointAt(x.data(), time), values);
        return {values[0], values[1], problem().obstacle().has_value()};
    }
    /// Of a tape for the original or for the smaller problem.
    Sets setsOver(const Tape& tape, const std::vector<Range>& x, const Range& time = 0.0) const {
        Range values[2];
        tape.range(given_.boxOf(x.data(), time), values);
        return {values[0], values[1], problem().obstacle().has_value()};
    }
    /// A state in the target has arrived, one in the unsafe set or in an obstacle has failed, and no
    /// grid is needed to know that. OutsideGrid: the sets do not decide.
    Verdict bySets(const Sets& s, double margin) const {
        margin = std::max(margin, 0.0);
        const bool known = s.set.finite && s.obstacle.finite && !std::isnan(s.set.hi + s.obstacle.lo);
        if (!known || !endsInSet(problem())) return Verdict::OutsideGrid;
        if (problem().goal() == Goal::Avoid)
            return s.set.hi <= -margin ? Verdict::NotGuaranteed : s.set.hi <= 0 ? Verdict::Undecided : Verdict::OutsideGrid;
        const double highest = std::max(s.set.hi, s.constraint());
        if (s.has_obstacle && s.obstacle.hi <= -margin) return Verdict::NotGuaranteed;
        return highest <= -margin ? Verdict::Guaranteed : highest <= 0 || s.obstacle.hi <= 0 ? Verdict::Undecided : Verdict::OutsideGrid;
    }

    void check(const std::vector<double>& x) const {
        if (int(x.size()) != problem().model().dim())
            throw std::invalid_argument("the state needs " + std::to_string(problem().model().dim()) + " values, for " +
                                        quoted(problem().model().stateNames()) + "; got " + std::to_string(x.size()));
    }

    /// Nothing for a state without coordinates, such as log(x) for x < 0. A state in a narrow gap is
    /// moved to the grid: that changes V by less than a cell does.
    std::vector<double> coordinates(const std::vector<double>& x) const {
        check(x);
        std::vector<double> z(lift_->coordinates.results().size());
        lift_->coordinates.evaluate(given_.pointAt(x.data()), z.data());
        if (!std::all_of(z.begin(), z.end(), [](double v) { return std::isfinite(v); })) {
            // Round-off can make a root of 0 one of a negative number, as in sqrt(v^2 - a^2) where a = v. Then the
            // range of the formula is narrow right around the state. Where it has no value, as in 0 / 0, it is infinite.
            std::vector<Range> here, near(z.size());
            for (const double v : x) here.push_back({std::nextafter(v, -INFINITY), std::nextafter(v, INFINITY)});
            lift_->coordinates.range(given_.boxOf(here.data()), near.data());
            for (std::size_t i = 0; i < z.size(); ++i) {
                if (std::isfinite(z[i])) continue;
                if (!(near[i].hi - near[i].lo < 1e-3 * small_->grid().dx[i])) return {};
                z[i] = near[i].lo;
            }
        }
        for (const Gap& g : gaps_) {
            double& v = z[std::size_t(g.axis)];
            if (!g.wide) v = g.upper ? std::min(v, g.edge) : std::max(v, g.edge);
        }
        return z;
    }
    std::vector<double> coordinatesOrThrow(const std::vector<double>& x) const {
        std::vector<double> z = coordinates(x);
        if (z.empty()) throw std::out_of_range("the coordinates of the smaller problem are not finite at this state");
        return z;
    }
    /// How steep the coordinates are at a state: infinite where one of them has no slope.
    double steepness(const std::vector<double>& x) const {
        std::vector<double> slopes(lift_->slopes.results().size());
        lift_->slopes.evaluate(given_.pointAt(x.data()), slopes.data());
        double most = 0.0;
        for (const double s : slopes) most = std::isfinite(s) ? std::max(most, std::fabs(s)) : INFINITY;
        return most;
    }
    /// The state itself, or one right beside it where a coordinate has no slope, such as the speed across the line to a
    /// ball on a course straight at it. All sides are equally good there, and the state beside it stands for one of them.
    /// The state itself also where the slope is infinite or the coordinates jump.
    std::vector<double> besideKink(const std::vector<double>& x) const {
        if (std::isfinite(steepness(x))) return x;
        const std::vector<double> z = coordinates(x);
        const auto beside = [&](double distance) {
            std::vector<double> out = x;
            for (std::size_t j = 0; j < x.size(); ++j) out[j] += distance * std::sin(double(j) + 1);   // in no special direction
            return out;
        };
        for (double distance = 1.0; !z.empty() && distance > 1e-12; distance *= 0.1) {
            const std::vector<double> near = beside(distance), there = coordinates(near);
            bool close = !there.empty();
            for (std::size_t d = 0; d < z.size() && close; ++d) close = std::fabs(there[d] - z[d]) < 1e-3 * small_->grid().dx[d];
            if (close) return steepness(beside(0.01 * distance)) < 2 * steepness(near) ? near : x;
        }
        return x;
    }
    /// The slope over x for the slope q over z.
    std::vector<double> lifted(const std::vector<double>& x, const std::vector<double>& q) const {
        std::vector<double> slopes(lift_->slopes.results().size()), p(x.size());
        lift_->slopes.evaluate(given_.pointAt(x.data()), slopes.data());
        for (std::size_t i = 0; i < q.size(); ++i)
            for (std::size_t j = 0; j < p.size() && q[i] != 0; ++j) p[j] += q[i] * slopes[i * p.size() + j];   // 0 also if the other is infinite
        for (const double v : p)
            if (!std::isfinite(v)) throw std::out_of_range("V has no slope at this state, because the coordinates of the smaller problem have none");
        return p;
    }
    /// V is a value of the set or the obstacle somewhere on the way. Beside a narrow gap, the answer on the
    /// grid can leave their range, as if the coordinate went on beyond its end.
    double possible(double v) const { return std::isfinite(v) ? std::min(std::max(v, lowest_), highest_) : v; }

    bool isOffGrid(const std::vector<double>& z) const {
        const Grid& grid = small_->grid();
        for (std::size_t d = 0; d < z.size(); ++d) {
            const double round_off = 1e-12 * (std::fabs(grid.min[d]) + std::fabs(grid.max[d]));
            if (grid.bdry[d] != BoundaryType::Periodic && !(z[d] >= grid.min[d] - round_off && z[d] <= grid.max[d] + round_off)) return true;
        }
        return z.empty();
    }

    std::shared_ptr<const Lift> lift_;
    std::shared_ptr<const PolicySolution> small_;
    Given given_;
    std::vector<Gap> gaps_;
    double known_ = -INFINITY;               // values of V below this are not
    double lowest_, highest_;                // V is always between these
};

} // namespace

std::shared_ptr<const LeafAnswer> lift(std::shared_ptr<const Lift> lift, std::shared_ptr<const Solution> answer, const Given& given) {
    auto small = std::dynamic_pointer_cast<const PolicySolution>(answer);
    if (!small) throw std::logic_error("the answer to a smaller problem does not say which slope its inputs follow");
    return std::make_shared<const LiftedAnswer>(std::move(lift), std::move(small), given);
}

} // namespace detail
} // namespace hjb
