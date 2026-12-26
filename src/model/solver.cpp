// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Mirror AI, Corp.

#include "hjb/solver.hpp"
#include "detail/backend.hpp"
#include "detail/kernel_source.hpp"
#include "detail/march.hpp"
#include "detail/nodes.hpp"
#include "detail/question.hpp"
#include "detail/solution_data.hpp"
#include "detail/validate.hpp"
#include "hjb/error.hpp"

#include <algorithm>
#include <cfloat>
#include <chrono>
#include <cmath>
#include <limits>
#include <numeric>
#include <stdexcept>

namespace hjb {

using namespace detail;

namespace {

constexpr double kInf = std::numeric_limits<double>::infinity();
constexpr double kTwoPi = 6.28318530717958647693;

/// The height at which V is cut, in units of the change of the target from one grid point to the next. Lower
/// cuts cost accuracy at the front, with higher ones it creeps on for ever where V jumps.
constexpr double kCut = 5.0;
/// Up to this distance from the target, in the same units, the scheme looks for ridges of an unsafe set, see stage.hpp, and from two thirds of
/// it on less and less. With a limit of 1, some states stayed safe that a slow drift carries away, and with 1.25 none. Farther away, V has no
/// constraint that would restore a ridge.
constexpr double kRidges = 1.8;
/// Round-off in a formula at the edge of its set, more in single precision far from 0.
constexpr double kRoom = 1e-5;

/// What an unsafe set sweeps over is a valley of V. Every time step fills it a little, the more the thinner the set is, so that
/// V is too good there. For a set that is `thickness` grid steps across, by at most
///
///     depth exp(-thickness / (reach depth))
///
/// grid steps, where the depth grows with the number of time steps n. This was measured with balls that a wind carries along. A scheme of
/// order k smears V out over a width that grows as n^(1 / (k + 1)). With three states or more, the valley of the scheme of
/// fifth order trembles after some time and fills faster, as sqrt(n).
class Filling {
public:
    Filling(int order, int dim, double steps) {
        const double n = std::max(steps, 1.0);
        depth_ = (order == 5 ? 0.5 : 0.4) * std::sqrt(dim + 0.25) * std::pow(n, 1.0 / (order + 1));
        reach_ = order == 1 ? 4.0 : order == 2 ? 3.4 : dim > 2 ? 1.65 : 2.2;
        if (order == 5 && dim > 2) depth_ = std::max(depth_, 0.17 * std::sqrt(n));
    }
    double error(double thickness) const { return depth_ * std::exp(-thickness / (reach_ * depth_)); }
    /// The thickness from which on the error is at most this large.
    double enough(double error) const { return std::max(2.0, reach_ * depth_ * std::log(depth_ / error)); }
    /// The margin of verdict() is enough up to this error: half a grid step, but less at the bottom of a valley.
    static constexpr double kHarmless = 0.4;

private:
    double depth_, reach_;
};

/// The constraint gets this many times the slope of the target, so that it ends where the obstacle does, also between the grid points.
/// With a much steeper one, which its formula can be, the front takes longer around corners.
constexpr double kWallSteepness = 3.0;
/// If the control needs more time steps than this to move the state aside by one grid step, compared to where the drift takes it, the
/// drift decides what gets past an obstacle. What the obstacle shields then ends in a jump of V, which must be as high above 0
/// as it is deep below, or the scheme moves it inwards. So all points of the obstacle get the full height. Where the control needs fewer
/// steps, no ball from two grid steps on let a state through that it stops, with any order of the scheme.
constexpr double kDrift = 8.0;

// What counts as settled, see solveUntilSettled(): how far the edge of a set may move, in grid
// steps, and how much a largest value may change, in its changes from one grid point to the next.
// The margin of verdict() covers half a grid step. The edge of a cart with a pole trembles by up to 0.4 for ever.
constexpr double kStill = 0.5, kStillValue = 1.0;
/// Movement at the level of round-off.
constexpr double kNoise = 1e-5;

[[noreturn]] void fail(const std::string& message) { throw std::invalid_argument("Solver: " + message); }

/// People write 2 pi with five or more digits.
bool isTurn(double length) { return std::fabs(length - kTwoPi) < 1e-5 * kTwoPi; }

/// The axes that matter to a set.
std::vector<int> axesOf(const Tape& set) {
    std::vector<int> axes;
    for (int d = 0; d < kMaxDim; ++d)
        if (set.entries()[std::size_t(set.results()[0])].dependence.states >> d & 1) axes.push_back(d);
    return axes;
}

int orderOf(AccuracyLevel accuracy) {
    switch (accuracy) {
        case AccuracyLevel::Low: return 1;
        case AccuracyLevel::Medium: return 2;
        default: return 5;
    }
}

} // namespace

Grid gridFor(const Model& model, const std::vector<GridAxis>& axes) {
    const std::vector<std::string>& names = model.stateNames();
    if (names.size() > std::size_t(kMaxDim))
        throw std::invalid_argument("gridFor: the model has " + std::to_string(names.size()) + " states, but a grid has at most " +
                                    std::to_string(kMaxDim) + " axes; see whether reduce() or decompose() leaves fewer");
    if (axes.size() != names.size())
        throw std::invalid_argument("gridFor: the model has " + std::to_string(names.size()) + " states, got " +
                                    std::to_string(axes.size()) + " axes; give one for each state");
    std::array<double, kMaxDim> lo{}, hi{};
    std::array<int, kMaxDim> points{};
    std::array<BoundaryType, kMaxDim> edges{};
    for (std::size_t d = 0; d < axes.size(); ++d) {
        const GridAxis& a = axes[d];
        const bool angle = model.isAngle(int(d));
        if (!(a.min < a.max) || !std::isfinite(a.max - a.min) || a.points < 2)
            throw std::invalid_argument("gridFor: the axis of '" + names[d] + "' needs finite min < max and at least 2 points, got " +
                                        number(a.min) + ", " + number(a.max) + " and " + std::to_string(a.points));
        if (angle && !isTurn(a.max - a.min))
            throw std::invalid_argument("gridFor: '" + names[d] + "' is an angle, so its axis must span 2 * M_PI, got " +
                                        number(a.max - a.min));
        lo[d] = a.min;
        hi[d] = angle ? a.min + kTwoPi : a.max;
        points[d] = a.points;
        edges[d] = angle ? BoundaryType::Periodic : BoundaryType::ExtrapolateClamped;
    }
    return Grid::create(int(axes.size()), lo, hi, points, edges, false);
}

// ---- Solver ----------------------------------------------------------------------

struct Solver::Impl {
    Impl(const Problem& problem, const Grid& grid, const SolverOptions& options);

    std::shared_ptr<const Solution> solve(double horizon);
    std::shared_ptr<const Solution> solveUntilSettled(double max_horizon);

    const Question question_;
    const std::shared_ptr<const Game> answer_game_;   // of V with the sign of the problem
    Grid grid_;                                       // without Grid::xs
    SolverOptions options_;
    const int order_;

    // The values of the parameters and of Question::fields, and what changed since prepare().
    std::vector<double> parameters_;
    std::vector<std::vector<double>> fields_;
    std::uint64_t new_parameters_ = ~std::uint64_t(0);
    bool new_fields_ = true;

    std::unique_ptr<SolverBackend> backend_;

private:
    void checkGrid() const;
    void checkOptions();
    void checkHorizon(double horizon, const char* function) const;

    bool singlePrecision() const { return options_.backend == Backend::Gpu && options_.precision == Precision::FP32; }
    NodeSearch nodes() const { return {grid_, parameters_.data(), field_data_.data()}; }
    void prepare(const NodeSearch& nodes, double horizon);
    void findSets(const NodeSearch& nodes, double horizon);
    std::vector<double> moments(double horizon) const;
    NodeSearch::Thin thinnest(const NodeSearch& nodes, const Tape& set, const std::vector<double>& times, unsigned beyond_ends, double steps) const;
    std::string about(const NodeSearch::Thin& part, const Tape& set, const std::string& name) const;
    void findThinParts(const NodeSearch& nodes, double horizon);
    Expr timeAside() const;
    void findDrift(const NodeSearch& nodes, double horizon);
    double leastThickness(double steps, double thickness) const;
    /// How V came to rest: after some time steps, no value has grown by more than this any more.
    struct Rest { int steps; double growth; };
    double wayOfTrail(double steps);
    void lookAtDanger(SolutionData& data, const Rest& rest);
    void lookAtSlopes(SolutionData& data) const;
    void findTimeStep(const NodeSearch& nodes, double horizon);
    Tape withRate(const Expr& set) const;
    bool jumpsOver(const NodeSearch& nodes, double horizon, const Tape& set, const Tape& with_rate, double step, GridPoint& where) const;
    void checkSteps(double horizon) const;
    std::vector<double> timesOfSteps(double horizon, bool ends_only) const;
    void checkFormulas(const NodeSearch& nodes, const Times& times) const;
    void checkSinglePrecision(const NodeSearch& nodes, const Times& times) const;
    double crossingTime(const NodeSearch& nodes) const;
    std::string place(const GridPoint& p) const;
    std::string failureAt(const NodeSearch& nodes, const GridPoint& p) const;

    /// The parts of a solve.
    SolutionData start(double horizon, bool settle);
    void advance(SolutionData& data, double to);
    ArrayND values(double& largest);
    std::shared_ptr<const Solution> finish(SolutionData data, const Rest& rest);

    std::vector<const double*> field_data_;
    Tape speed_;                    // sum of alpha_i / dx_i
    Tape speed_of_set_;             // the same for the axes of the target only
    Tape target_, obstacle_;        // {formula <= 0}
    Tape target_moves_, obstacle_moves_;   // withRate()
    Tape time_aside_;               // timeAside(), with an obstacle
    Dependence sets_;               // what they depend on
    struct Guard { Tape tape; int state, side; };   // value, at_least and their difference
    std::vector<Guard> guards_;
    bool timed_;                    // some formula depends on time, if only one that is checked

    // Found out by prepare() for these values and, if timed_, for this horizon.
    double prepared_for_ = -1.0;    // < 0: for none
    double dt_ = 0.0;
    double sets_for_ = -1.0;        // the same for what findSets() finds out
    double step_ = 0.0, obstacle_step_ = 0.0;   // NodeSearch::Edge::largest_step
    double slope_ = 0.0;            // NodeSearch::Edge::slope of the target
    double evenness_ = 1.0;         // the smallest step of the target as a part of the largest one
    int flattest_ = -1;             // and its axis
    bool flat_inside_ = false;      // the formula of an unsafe set hardly falls any more inside it
    double height_ = 0.0;           // no value of the set on the grid is larger
    Tuning tuning_;
    bool shallow_ = false;          // the points of the obstacle say nothing about its depth
    double aside_ = 0.0;            // how many time steps the control needs at most to move the state aside by one grid step
    double thin_for_ = 0.0;         // the thickness below which findThinParts() has looked for a thin part of the obstacle
    NodeSearch::Thin wall_;         // and what it found
    std::string thin_;              // a note about a thin part of the target, or nothing
    double along_set_ = -1.0;       // how many grid steps V moves at most in a time step along the axes of the set, < 0: not known yet
    double danger_for_ = 0.0;       // the thickness below which lookAtDanger() has looked for a thin part of an unsafe set
    NodeSearch::Thin danger_;       // and what it found
    std::chrono::steady_clock::time_point begin_;
};

Solver::Impl::Impl(const Problem& problem, const Grid& grid, const SolverOptions& options)
    : question_(problem), answer_game_(std::make_shared<Game>(problem.model(), problem.goal())), grid_(grid.withoutXs()), options_(options),
      order_(orderOf(options.accuracy)) {
    checkGrid();
    checkOptions();
    for (const ParameterData& p : problem.model().data().parameters) parameters_.push_back(p.value);
    for (const auto& f : question_.fields) fields_.push_back(f->values);
    for (const auto& f : fields_) field_data_.push_back(f.data());

    target_ = Tape({question_.target}, question_.fields);
    const auto speedAlong = [&](const std::vector<int>& axes) {
        Expr speed;
        for (const int d : axes) speed += question_.game.bounds[std::size_t(d)] * (1.0 / grid_.dx[std::size_t(d)]);
        return Tape({speed}, question_.fields);
    };
    std::vector<int> all(std::size_t(grid_.dim));
    std::iota(all.begin(), all.end(), 0);
    speed_ = speedAlong(all);
    speed_of_set_ = speedAlong(axesOf(target_));
    target_moves_ = withRate(question_.target);
    if (question_.wall) {
        obstacle_ = Tape({-*question_.wall}, question_.fields);
        obstacle_moves_ = withRate(-*question_.wall);
        time_aside_ = Tape({timeAside()}, question_.fields);
    }
    timed_ = question_.moving;
    for (const Expr& set : question_.setFormulas()) sets_.add(set.node()->dependence);
    for (const Game::Guard& g : question_.game.guards) {
        const Expr least = g.at_least.value_or(0.0);
        timed_ = timed_ || g.value.node()->dependence.time || least.node()->dependence.time;
        // The limits c - r and c + r of an input overlap over every part of the grid where c varies
        // by more than r. Their difference is 2 r.
        guards_.push_back({Tape({g.value, least, g.at_least ? Algebra().simplify(g.value - least) : 0.0}, question_.fields), g.state, g.side});
    }

    backend_ = options_.backend == Backend::Host ? makeHostBackend(question_, grid_)
                                                 : makeGpuBackend(question_, grid_, order_, options_);
    if (timed_) return;
    const NodeSearch nodes = this->nodes();
    prepare(nodes, 0.0);   // so that a problem that cannot be solved is refused here
    findThinParts(nodes, 0.0);
}

void Solver::Impl::checkGrid() const {
    const ModelData& m = question_.problem.model().data();
    Validator("Solver", grid_, false).grid(int(m.states.size()));
    for (int d = 0; d < grid_.dim; ++d) {
        const std::size_t i = std::size_t(d);
        const StateData& s = m.states[i];
        const bool periodic = grid_.bdry[i] == BoundaryType::Periodic;
        const std::string axis = "the axis of '" + s.name + "' (number " + std::to_string(d) + ") ";
        if (s.angle && (!periodic || !isTurn(grid_.dx[i] * grid_.N[i])))
            fail(axis + "must be periodic and span 2 * M_PI, because '" + s.name + "' is an angle; gridFor() makes such a grid");
        if (!s.angle && periodic)
            fail(axis + "is periodic, but '" + s.name + "' is not an angle; make it one with Model::angle(), in radians, or use "
                 "another boundary type");
        if (!s.limits) continue;
        const double room = 1e-9 * grid_.dx[i];
        if (std::fabs(grid_.min[i] - s.limits->lo) > room || std::fabs(grid_.max[i] - s.limits->hi) > room)
            fail(axis + "must end at the limits of saturate(), " + number(s.limits->lo) + " and " + number(s.limits->hi) + ", but goes from " +
                 number(grid_.min[i]) + " to " + number(grid_.max[i]));
    }
}

void Solver::Impl::checkOptions() {
    if (!(options_.factorCFL > 0) || !(options_.factorCFL <= 1)) fail("factorCFL must be in (0, 1], got " + number(options_.factorCFL));
    for (const double t : options_.keep)
        if (!(t >= 0) || !std::isfinite(t)) fail("keep needs finite times that are not negative, got " + number(t));
    std::sort(options_.keep.begin(), options_.keep.end());
    options_.keep.erase(std::unique(options_.keep.begin(), options_.keep.end()), options_.keep.end());
    if (!(options_.cut >= 0)) fail("cut must be a height above 0, or 0 for five grid steps, got " + number(options_.cut));
    if (options_.cut > 0 && (question_.wall || question_.problem.goal() == Goal::Worst))
        fail(std::string("SolverOptions::cut ") + (question_.wall ? "is for problems without an obstacle: beside one, V has to be cut off at five grid steps" : "has no meaning for worst(), which never cuts V off"));
    if (options_.backend == Backend::Host && !options_.kernel_file.empty())
        fail("kernel_file is for Backend::Gpu; the host uses the formulas themselves");
}

void Solver::Impl::checkHorizon(double horizon, const char* function) const {
    if (!(horizon >= 0) || !std::isfinite(horizon))
        throw std::invalid_argument(std::string(function) + ": the horizon must be finite and not negative, got " + number(horizon));
}

// ---- before a solve ----------------------------------------------------------------

/// Takes over new values and finds out what follows from them. Does nothing if nothing changed.
void Solver::Impl::prepare(const NodeSearch& nodes, double horizon) {
    const bool changed = new_parameters_ || new_fields_;
    if (!changed && prepared_for_ >= 0 && (!timed_ || prepared_for_ == horizon)) return;
    prepared_for_ = -1.0;
    if ((new_parameters_ & sets_.parameters) || (new_fields_ && sets_.fields) || (sets_.time && sets_for_ != horizon)) sets_for_ = -1.0;
    if (changed) backend_->load(nodes, new_parameters_, new_fields_);
    new_parameters_ = 0;
    new_fields_ = false;
    if (sets_for_ < 0) findSets(nodes, horizon);
    findTimeStep(nodes, horizon);
    if (timed_) checkSteps(horizon);
    const Times times = timed_ ? Times(timesOfSteps(horizon, false)) : Times();
    checkFormulas(nodes, times);
    if (singlePrecision()) checkSinglePrecision(nodes, times);
    if (question_.wall) findDrift(nodes, horizon);
    prepared_for_ = horizon;
}

void Solver::Impl::checkSteps(double horizon) const {
    if (!(horizon <= Validator::kMaxSteps * dt_))
        fail("a horizon of " + number(horizon) + " s needs more than " + number(Validator::kMaxSteps) + " time steps of " + number(dt_) +
             " s; check the units of the horizon, the rates and the grid");
}

std::string Solver::Impl::place(const GridPoint& p) const {
    std::string out;
    for (int d = 0; d < grid_.dim; ++d) {
        const double x = std::fabs(p.x[d]) < 1e-9 * grid_.dx[std::size_t(d)] ? 0.0 : p.x[d];   // round-off
        out += question_.problem.model().stateNames()[std::size_t(d)] + " = " + number(x, 6) + ", ";
    }
    return out + "t = " + number(p.t, 6);
}

/// What fails at a point where Game::failure() is not empty. 1 / r is not finite at r = 0, where people let the axis of a
/// distance begin.
std::string Solver::Impl::failureAt(const NodeSearch& nodes, const GridPoint& p) const {
    const std::string out = question_.game.failure(nodes.at(p), p.side);
    for (int d = 0; d < grid_.dim; ++d) {
        const double dx = grid_.dx[std::size_t(d)];
        if (p.side[d] != -1 || std::fabs(p.x[d]) > 1e-9 * dx || grid_.bdry[std::size_t(d)] == BoundaryType::Periodic) continue;
        GridPoint above = p;
        above.x[d] = 0.5 * dx;
        above.side[d] = 0;
        if (question_.game.failure(nodes.at(above), above.side).empty())
            return out + "; begin the axis of '" + question_.problem.model().stateNames()[std::size_t(d)] + "' half a cell above 0, at " + number(above.x[d], 3);
    }
    return out;
}

/// What the sets ask from the scheme. For sets that move, from a look at 101 moments.
void Solver::Impl::findSets(const NodeSearch& nodes, double horizon) {
    const std::vector<double> times = moments(horizon);
    const NodeSearch::Edge target = nodes.edge(target_, times);
    step_ = target.largest_step > 0 ? target.largest_step : 1.0;   // the set may be all or nothing
    slope_ = std::max(target.slope, step_);
    evenness_ = target.flattest < 0 ? 1.0 : target.smallest_step / step_;
    flattest_ = target.flattest;
    flat_inside_ = question_.meaning == kDanger && target.flattest >= 0 && nodes.isShallow(target_, times, 0.3 * step_);
    // WENO5 compares squares of the slopes along an axis with a small number. If that did not have
    // their units, an answer in millimetres would be another one than in metres.
    const double least_step = std::max(target.smallest_step, 1e-3 * step_);
    for (int d = 0; d < grid_.dim; ++d) tuning_.epsilon[d] = 1e-6 * std::pow(least_step / grid_.dx[std::size_t(d)], 2);
    double room = kRoom;
    for (std::size_t d = 0; d < std::size_t(grid_.dim) && singlePrecision(); ++d)
        room = std::max(room, 4 * double(FLT_EPSILON) * std::max(std::fabs(grid_.min[d]), std::fabs(grid_.max[d])) / grid_.dx[d]);
    tuning_.target_room = question_.meaning == kDanger ? room * step_ : 0.0;
    if (question_.wall) {
        const NodeSearch::Edge edge = nodes.edge(obstacle_, times);
        obstacle_step_ = edge.largest_step;
        const double least = std::max(edge.smallest_step, 1e-6 * edge.largest_step);
        tuning_.wall_slope = least > 0 ? kWallSteepness * step_ / least : 1.0;
        tuning_.wall_room = std::min(room * edge.largest_step, 0.1 * least) * tuning_.wall_slope;
        // An obstacle can be 0 inside, like a distance without a sign, or its only points are close to its edge.
        shallow_ = nodes.isShallow(obstacle_, times, step_ / tuning_.wall_slope);
    }
    // Values above all of those that the set has on the grid come from beyond its edge, and in an
    // unstable system they grow exponentially. Then the front would lose cell after cell.
    GridPoint where;
    height_ = 1.001 * nodes.largest(Tape({abs(question_.target)}, question_.fields), sets_.time ? Times::upTo(horizon) : Times(), where);
    if (height_ == 0) height_ = step_;

    thin_for_ = 0.0;
    danger_for_ = 0.0;
    sets_for_ = horizon;
}

/// The times at which findSets() and its like look at sets that move.
std::vector<double> Solver::Impl::moments(double horizon) const {
    std::vector<double> times = {0.0};
    for (int k = 1; k <= 100 && sets_.time; ++k) times.push_back(horizon * k / 100);
    return times;
}

/// The thinnest part of a set below `steps` grid steps, or 0 grid steps for one between the grid points.
NodeSearch::Thin Solver::Impl::thinnest(const NodeSearch& nodes, const Tape& set, const std::vector<double>& times, unsigned beyond_ends, double steps) const {
    NodeSearch::Thin lost;
    std::vector<double> some;   // the search between the points takes longer
    for (std::size_t k = 0; k < times.size(); k += &set == &obstacle_ ? 10 : 100) some.push_back(times[k]);
    if (!nodes.findLost(set, some, lost.where)) return nodes.thinnest(set, times, beyond_ends, steps);
    lost.steps = 0.0;
    return lost;
}

/// Where a part of a set is too thin.
std::string Solver::Impl::about(const NodeSearch::Thin& part, const Tape& set, const std::string& name) const {
    const std::vector<std::string>& states = question_.problem.model().stateNames();
    std::string out = "part of " + name;
    if (part.axis >= 0) {
        out += (part.steps < 2 ? " is less than two" : " is " + number(std::floor(10 * part.steps + 1e-3) / 10)) + " grid steps across along '" + states[std::size_t(part.axis)] + "'";
    } else {
        std::vector<std::string> axes;
        for (const int d : axesOf(set)) axes.push_back(states[std::size_t(d)]);
        out += " lies between the grid points along " + quoted(axes);
    }
    return out + " near " + place(part.where);
}

/// How long the control needs at most to move the state by one grid step to where it wants, along the axes of the
/// obstacle, compared to where the drift takes it and whatever the disturbance does. Very long if it cannot.
Expr Solver::Impl::timeAside() const {
    // Along a slope p, the control does at least the root of p^T M p, with the sum M of r^2 G G^T over its inputs, since |a| + |b| >=
    // sqrt(a^2 + b^2). An input of the disturbance undoes at most r times the root of p^T G G^T p. The eigenvalues of a matrix lie within
    // its diagonal entries, each less or more the others in its row.
    const std::vector<int> axes = axesOf(obstacle_);
    Algebra algebra;
    const auto entry = [&](const Game::Term& t, int i, int j) {
        Expr sum;
        for (int c = 0; c < t.size; ++c) sum += t.gain[std::size_t(i * t.size + c)] * t.gain[std::size_t(j * t.size + c)];
        return sum * (1.0 / (grid_.dx[std::size_t(i)] * grid_.dx[std::size_t(j)]));
    };
    Expr least = 1e300, against;
    for (const int i : axes) {
        Expr row;
        for (const int j : axes) {
            Expr sum;
            for (const Game::Term& t : question_.game.terms) sum += pow(min(t.weight, 0.0), 2) * entry(t, i, j);   // the control wins where the weight is negative
            row += i == j ? algebra.simplify(sum) : -abs(algebra.simplify(sum));
        }
        least = min(least, row);
    }
    for (const Game::Term& t : question_.game.terms) {
        Expr most;
        for (const int i : axes) {
            Expr row;
            for (const int j : axes) row += abs(algebra.simplify(entry(t, i, j)));
            most = max(most, row);
        }
        against += max(t.weight, 0.0) * sqrt(most);
    }
    return 1 / max(sqrt(max(least, 0.0)) - against, 1e-30);
}

void Solver::Impl::findDrift(const NodeSearch& nodes, double horizon) {
    GridPoint where;
    aside_ = nodes.largest(time_aside_, question_.moving ? Times::upTo(horizon) : Times(), where) / dt_;
    tuning_.wall_depth = shallow_ || aside_ > kDrift ? kCut * step_ : tuning_.wall_room;
}

/// How many grid steps an obstacle has to be across in a solve with so many time steps, if its thinnest part has `thickness`. At least
/// two, or one that moves could pass between the points. More in a drift: every time step smears the edges of what the obstacle
/// shields out a little, until nothing is left in the middle. That goes on until the control has moved the state from there to the
/// edge, or the drift has carried it across the grid.
///
/// Measured in single precision with balls in winds of several directions, in two and three states, over ways from 10 to 640 grid steps.
/// Of the states that a ball of this size shields, at most 2 % counted as arriving, all of them less than half a grid step from the edge
/// of the shield. Where a weak control turns that into a cone, it was 6 % and 0.7 grid steps near the tip, and with the schemes of
/// lower order 5 % and 2 grid steps.
double Solver::Impl::leastThickness(double steps, double thickness) const {
    if (aside_ <= kDrift) return 2.0;
    double crossing = 0.0;
    for (int d = 0; d < grid_.dim; ++d) crossing += grid_.N[std::size_t(d)] / options_.factorCFL;
    steps = std::min({steps, crossing, 0.5 * thickness * aside_});
    const double smeared = order_ == 1 ? 1.5 * std::sqrt(steps) : order_ == 2 ? 0.5 * std::sqrt(steps) : std::pow(steps, 0.25);
    return std::max(2.0, std::sqrt(axesOf(obstacle_).size() - 1.0) * smeared);
}

/// Says that a part of a target is too thin for the grid, which can be one at the end of the grid, and refuses such an obstacle:
/// behind one that is thin, states that are carried into it can count as arriving. That would be a wrong promise, and
/// no margin helps, because V jumps there.
void Solver::Impl::findThinParts(const NodeSearch& nodes, double horizon) {
    const double steps = question_.wall ? leastThickness(horizon / dt_, kInf) : 2.0;
    if (thin_for_ < steps) {
        const std::vector<double> times = moments(horizon);
        if (question_.wall) wall_ = thinnest(nodes, obstacle_, times, ~0u, steps);
        thin_.clear();
        unsigned limited = 0;   // the state cannot leave the grid there
        for (const Game::Saturation& s : question_.game.saturations) limited |= 1u << s.state;
        const NodeSearch::Thin part = question_.reach ? thinnest(nodes, target_, times, limited, 2.0) : NodeSearch::Thin();
        if (part.steps < 2) thin_ = "A " + about(part, target_, "the target") + ". Some states that reach it can be missing: make it thicker than two grid steps, or the grid finer or larger";
        // V cannot get deeper than the target. Where it jumps beside an obstacle, it is five grid steps high on the other side, and the
        // edge moves towards the lower one. That matters at a limit of a state, such as a speed of 0, where a target is often thin.
        const NodeSearch::Thin end = question_.wall && limited && part.steps >= 2 ? nodes.thinnest(target_, times, 0u, kCut, limited) : NodeSearch::Thin();
        if (end.steps < kCut)
            thin_ = "A " + about(end, target_, "the target") + ", where this state has its limit. Beside an obstacle, many states that reach the target can be missing then: make it thicker than " + number(kCut) +
                    " grid steps, or that axis finer. To ask only whether the state can stay out of the obstacle, use avoid()";
        thin_for_ = steps;
    }
    const double least = question_.wall ? leastThickness(horizon / dt_, wall_.steps) : 0.0;
    if (question_.wall && wall_.steps < least)
        fail("a " + about(wall_, obstacle_, "the obstacle") + ". States behind it could count as arriving although it stops them" +
             (wall_.steps < 2 ? "" : ": a drift carries them along faster than the control can steer around it, and over this horizon it takes " +
                                     number(std::ceil(10 * least) / 10) + " grid steps to shield them") +
             ". Make the grid finer, or the obstacle thicker with keepOut(obstacle - margin)" + (wall_.steps >= 2 && order_ < 5 ? ", or use AccuracyLevel::VeryHigh" : ""));
}

/// The time steps that count for Filling. A trail gets filled where it moves across the grid points along the axes of its set. If another
/// state is much faster, as one that a strong motor drives, the trail moves by a small part of a grid step in most time steps, and V hardly changes
/// between them. The way along the other axes fills it too, but not more: a trail that they carry along is as much wider along them as
/// the way is longer. Hence the factor 2.
double Solver::Impl::wayOfTrail(double steps) {
    if (along_set_ < 0) {
        GridPoint where;
        along_set_ = dt_ * nodes().largest(speed_of_set_, question_.moving ? Times::upTo(prepared_for_) : Times(), where);
    }
    return std::min(steps, 2 * steps * along_set_ / 0.75);   // Filling was measured with this factorCFL
}

/// The same for an unsafe set after a solve, because it depends on the number of time steps which sets are too thin: a note,
/// and how close to 0 verdict() may promise anything. V of an unsafe set only grows by an error, so the time steps in which it
/// was at rest count as much as it still grew.
void Solver::Impl::lookAtDanger(SolutionData& data, const Rest& rest) {
    const Filling all(order_, grid_.dim, wayOfTrail(data.steps)), before(order_, grid_.dim, wayOfTrail(rest.steps));
    const double growth = rest.growth / slope_, left = Filling::kHarmless - growth;
    const auto error = [&](double thickness) { return std::min(all.error(thickness), before.error(thickness) + growth); };
    double enough = all.enough(Filling::kHarmless);
    if (left > 0) enough = std::min(enough, before.enough(left));
    enough = std::ceil(enough);
    if (danger_for_ < enough) {
        danger_for_ = enough;
        danger_ = thinnest(nodes(), target_, moments(sets_for_), ~0u, enough);
    }
    if (danger_.steps < enough) {
        data.least_margin = error(danger_.steps) * slope_;
        const bool fits = danger_.axis < 0 || enough < 0.5 * grid_.N[std::size_t(danger_.axis)];
        data.notes.push_back("A " + about(danger_, target_, question_.sign > 0 ? "the unsafe set" : "what lies outside the allowed set") + ". After " + std::to_string(rest.steps) +
                             " time steps, some states that get into it can be missing: make " + (fits ? "it thicker than " + number(enough) + " grid steps, or " : "") + "the grid finer" +
                             (order_ < 5 ? ", or use AccuracyLevel::VeryHigh" : "") + ". Until then, verdict() promises nothing closer to 0 than V = " + number(data.least_margin, 3));
    }
    const std::vector<double>& v = data.values.hostVec();
    if (std::none_of(v.begin(), v.end(), [&](double value) { return question_.sign * value <= 0; })) data.least_margin = error(0.0) * slope_;
    if (data.least_margin >= data.cut)
        data.notes.push_back("No state is guaranteed, because V was cut off at a lower height than verdict() asks for here, " + number(data.least_margin, 3));
}

/// The errors of V follow the axis along which the set's formula is steepest, and they are too large for the margin of verdict() where the
/// formula is much flatter: along another axis, or inside an unsafe set.
///
/// Measured with boxes whose sides have different slopes, in winds of 24 directions. States that got into an unsafe box had V up to 0.64
/// steps of the steep axis on the safe side, for ratios of the slopes from 0.3 to 0.0001. For reach(), V came out up to 0.25 steps too low, which matters
/// if the target is not much deeper than that: with 2.1 grid steps across from a ratio of 0.1 on, with 3.1 from 0.03 and with 4.1 from 0.001.
void Solver::Impl::lookAtSlopes(SolutionData& data) const {
    double least = 0.0;
    if (question_.reach && evenness_ < 0.5) {
        const double across = nodes().thinnest(target_, moments(sets_for_), ~0u, kCut).steps;
        if (evenness_ < 0.5 * std::pow(8.0, 2.0 - across)) least = 0.25 * step_;
    }
    if (question_.meaning == kDanger && (evenness_ < 0.35 || flat_inside_)) least = 0.65 * step_;
    if (!(least > data.least_margin)) return;
    data.least_margin = least;
    const bool inside = !question_.reach && !(evenness_ < 0.35);
    const std::string name = question_.reach ? "the target" : question_.sign > 0 ? "the unsafe set" : "what lies outside the allowed set";
    data.notes.push_back("The formula of " + name + (inside ? " hardly changes inside it" : " changes much less per grid step along '" + question_.problem.model().stateNames()[std::size_t(flattest_)] + "' than along another axis") +
                         ", so its edge is less exact. verdict() promises nothing closer to 0 than V = " + number(least, 3) + ". It is exact again if " +
                         (inside ? "the formula goes on falling inside the set, like a distance with a sign" : "each part of the formula is divided by the grid step of its axis") +
                         (question_.reach ? ", or if the target is six grid steps thick" : ""));
}

/// The largest stable time step, valid at all times up to the horizon, in which no set that moves
/// jumps over a state.
void Solver::Impl::findTimeStep(const NodeSearch& nodes, double horizon) {
    along_set_ = -1.0;
    const Times times = question_.moving ? Times::upTo(horizon) : Times();
    GridPoint where;
    const double speed = nodes.largest(speed_, times, where);
    if (std::isinf(speed)) {
        const std::string known = failureAt(nodes, where);
        if (!known.empty()) fail(known);
        int d = 0;
        while (d + 1 < grid_.dim && std::isfinite(nodes.largest(Tape({question_.game.bounds[std::size_t(d)]}, question_.fields), times, where))) ++d;
        fail("found no bound for the rate of '" + question_.problem.model().stateNames()[std::size_t(d)] + "' near " + place(where) +
             ": it grows beyond all bounds there, or a denominator comes too close to 0 to tell; write that as max(denominator, smallest value)");
    }
    dt_ = speed > 0 ? options_.factorCFL / speed : kInf;
    const auto jump = [&] {
        return (question_.tube && jumpsOver(nodes, horizon, target_, target_moves_, step_, where)) ||
               (question_.wall && jumpsOver(nodes, horizon, obstacle_, obstacle_moves_, obstacle_step_, where));
    };
    while (sets_.time && horizon > 0 && jump()) {
        dt_ = 0.7 * std::min(dt_, horizon);
        if (horizon > 1e7 * dt_)
            fail("a set comes and goes within less than " + number(dt_) + " s near " + place(where) + "; give it a longer time there");
    }
}

/// The formula of a set and how fast it changes over time, unless it can jump.
Tape Solver::Impl::withRate(const Expr& set) const {
    if (!set.node()->dependence.time) return Tape({set}, question_.fields);
    const Derivative rate = derivative(set, question_.problem.model().time());
    return rate.continuous ? Tape({set, rate.value}, question_.fields) : Tape({set}, question_.fields);
}

/// True if a set comes over a grid point and is gone again, all within one time step: the solve,
/// which looks at the sets at the end of a step, would call that point free though the set
/// covers it by more than half a grid step. `step` is the change of the formula in a grid step.
bool Solver::Impl::jumpsOver(const NodeSearch& all, double horizon, const Tape& set, const Tape& with_rate, double step, GridPoint& where) const {
    // A largest value can grow everywhere at any time, so ranges leave out nothing. Take some points.
    const bool everywhere = question_.meaning == kLargest;
    Grid grid = grid_;
    for (std::size_t d = 0; everywhere && d < std::size_t(grid.dim); ++d) {
        const int n = std::min(grid.N[d], int(std::pow(1000.0, 1.0 / grid.dim)));
        grid.dx[d] *= double(grid.N[d]) / n;
        grid.N[d] = n;
    }
    const NodeSearch some(grid, parameters_.data(), field_data_.data());
    const NodeSearch& nodes = everywhere ? some : all;
    const Times times = Times::between(timesOfSteps(horizon, true));

    const auto holds = [&](const Range* r) {
        if ((!everywhere && (r->lo > 0 || r->hi <= 0)) || r->hi - r->lo <= 0.05 * step) return true;
        return with_rate.results().size() > 1 && r[1].finite && (r[1].lo >= 0 || r[1].hi <= 0);   // it only comes, or only goes
    };
    const auto fails = [&](const GridPoint& p) {
        GridPoint end = p;
        end.t = times.range(p.part, p.part).hi;
        double before, after, deepest = kInf;
        set.evaluate(nodes.at(p), &before);
        set.evaluate(nodes.at(end), &after);
        Range x[kMaxDim];
        for (int d = 0; d < grid.dim; ++d) x[d] = p.x[d];
        for (int k = 0; k < 8; ++k) {   // tighter than the range over the whole time step
            const auto at = [&](int i) { return p.t + (end.t - p.t) * i / 8; };
            Range r;
            set.range({x, {at(k), at(k + 1)}, nullptr, parameters_.data(), field_data_.data()}, &r);
            deepest = std::min(deepest, r.lo);
        }
        const double local = everywhere ? step : std::max(nodes.stepAt(set, p), 0.1 * step);
        // Where it is not finite at one of the ends, checkFormulas() refuses it.
        return (everywhere || deepest <= 0) && deepest < before - 0.5 * local && deepest < after - 0.5 * local;
    };
    return nodes.find(with_rate, times, holds, fails, where);
}

/// The times that the steps of a solve use, or only those at which they begin and end.
std::vector<double> Solver::Impl::timesOfSteps(double horizon, bool ends_only) const {
    const Schedule s{order_, horizon, std::min(dt_, std::max(horizon, 1e-300))};
    std::vector<double> list = {horizon};
    const auto record = [&](auto real) {
        using T = decltype(real);
        T *v = nullptr, *y1 = nullptr;
        double from = 0.0;
        const auto go = [&](double to) {
            march<T>(s, from, to, v, y1, nullptr, [&](int stage, const T*, const T*, T*, const StageNumbers<T>& n) {
                if (!ends_only) list.push_back(double(n.t_from));
                if (!ends_only || stage == stagesOf(order_)) list.push_back(double(n.t_value));
            });
            from = to;
        };
        for (const double t : options_.keep)
            if (t < horizon) go(t);
        go(horizon);
    };
    if (singlePrecision()) record(0.0f);
    else record(0.0);
    std::sort(list.begin(), list.end());
    list.erase(std::unique(list.begin(), list.end()), list.end());
    return list;
}

/// Refuses formulas that are not finite, or limits that cross, at some grid point and some
/// time that a step uses.
void Solver::Impl::checkFormulas(const NodeSearch& nodes, const Times& times) const {
    GridPoint where;
    for (const Guard& g : guards_) {
        const auto holds = [](const Range* r) { return r[0].finite && r[1].finite && (r[0].lo >= r[1].hi || r[2].lo >= 0); };
        const auto fails = [&](const GridPoint& p) { return !question_.game.failure(nodes.at(p), p.side).empty(); };
        if (nodes.find(g.tape, times, holds, fails, where, g.state, g.side)) fail(failureAt(nodes, where));
    }
    const std::vector<Expr> sets = question_.setFormulas();
    for (std::size_t k = 0; k < sets.size(); ++k) {
        const Tape tape({sets[k]}, question_.fields);
        const auto fails = [&](const GridPoint& p) {
            double value;
            tape.evaluate(nodes.at(p), &value);
            return !std::isfinite(value);
        };
        if (!nodes.find(tape, times, [](const Range* r) { return r->finite; }, fails, where)) continue;
        fail("the formula '" + (k ? *question_.problem.obstacle() : question_.problem.set()).text() + "' of the " +
             (k ? "obstacle" : "set") + " is not finite at " + place(where));
    }
}

/// Refuses formulas that only double precision can compute.
void Solver::Impl::checkSinglePrecision(const NodeSearch& nodes, const Times& times) const {
    static const char* const kOf[] = {"the rates", "the set", "the obstacle"};
    const std::vector<KernelSource::Function>& functions = backend_->source()->functions;
    for (std::size_t k = 0; k < functions.size(); ++k) {
        const KernelSource::Function& f = functions[k];
        const auto misfit = [&](const GridPoint& p) {
            std::vector<double> values(f.computed.size());
            f.tape.evaluate(nodes.at(p), values.data());
            return f.misfit(std::vector<Range>(values.begin(), values.end()).data());
        };
        GridPoint where;
        if (!nodes.find(f.tape, times, [&](const Range* r) { return !f.misfit(r); }, [&](const GridPoint& p) { return bool(misfit(p)); }, where)) continue;
        const double value = *misfit(where);
        fail(std::string(kOf[k]) + (k ? " has" : " have") + " an intermediate result of " + number(value) + " at " + place(where) + ", too " +
             (value > 1 ? "large" : "small for a division or a logarithm") + " for single precision; use Precision::FP64, or units that give numbers closer to 1");
    }
}

// ---- a solve -----------------------------------------------------------------------

SolutionData Solver::Impl::start(double horizon, bool settle) {
    begin_ = std::chrono::steady_clock::now();
    {
        const NodeSearch nodes = this->nodes();
        prepare(nodes, horizon);
        if (!settle) checkSteps(horizon);   // otherwise the end is probably near
        findThinParts(nodes, horizon);
    }

    Schedule s{order_, horizon, std::min(dt_, std::max(horizon, std::numeric_limits<double>::min()))};
    // V is the answer itself for Goal::Worst and must not be cut.
    const bool low = question_.wall || settle;
    if (question_.problem.goal() != Goal::Worst) s.height = low ? kCut * step_ : height_;
    if (settle && options_.cut > 0) {
        if (options_.cut < s.height * (1 - 1e-9))
            fail("SolverOptions::cut is " + number(options_.cut) + ", but V has to be exact up to five grid steps of the set's formula, " + number(s.height, 4) +
                 "; use at least that, or a finer grid");
        s.height = std::min(options_.cut, height_);
    }
    s.ridges = 3 / (kRidges * step_);
    backend_->start(s, tuning_);

    SolutionData data{question_.problem, grid_, parameters_, fields_, {}, {}, {}, {}};
    data.horizon = horizon;
    data.time_varying = question_.moving;
    data.game = answer_game_;
    // The errors of the scheme reach into the part that a low cut makes flat, so just below it V is only a bound, too.
    data.cut = low ? s.height - 0.5 * step_ : s.height;
    if (singlePrecision()) data.cut = double(float(data.cut));
    data.precision = singlePrecision() ? Precision::FP32 : Precision::FP64;
    data.backend = options_.backend;
    data.steepness = question_.wall ? tuning_.wall_slope : 1.0;
    if (!thin_.empty()) data.notes.push_back(thin_);
    return data;
}

/// Goes on to the time to go `to`, and keeps V at the times that the caller asked for.
void Solver::Impl::advance(SolutionData& data, double to) {
    while (data.kept.size() < options_.keep.size() && options_.keep[data.kept.size()] <= to * (1 + 1e-12)) {
        const double t = std::min(options_.keep[data.kept.size()], to);
        data.steps += backend_->advance(t);
        data.kept_times.push_back(t);
        double largest;
        data.kept.push_back(values(largest));
    }
    data.steps += backend_->advance(to);
}

/// V in the units and with the sign of the problem.
ArrayND Solver::Impl::values(double& largest) {
    ArrayND v;
    const std::size_t bad = backend_->values(v.hostVec(), largest);
    if (question_.sign < 0)
        for (double& x : v.hostVec()) x = -x;
    if (bad)
        throw SolveError("the solve produced " + std::to_string(bad) + " values out of " + std::to_string(v.size()) +
                         " that are not finite. The formulas are too large or too small, which other units can cure, or V grows without a limit over " +
                         "this horizon, as in a system that is not stable" + (singlePrecision() ? "; Precision::FP64 goes further" : ""));
    return v;
}

std::shared_ptr<const Solution> Solver::Impl::finish(SolutionData data, const Rest& rest) {
    data.values = values(data.largest);
    if (question_.reach && question_.tube) backend_->arrivals(data.arrivals.hostVec());
    if (question_.meaning == kDanger) lookAtDanger(data, rest);
    if (question_.meaning != kLargest) lookAtSlopes(data);
    const auto inside = [&](double v) { return question_.sign * v <= 0; };
    const std::vector<double>& v = data.values.hostVec();
    // Against a disturbance, V loses a small part of a grid step again and again, so what can only just stay gets lost in a long solve.
    double best = question_.meaning == kDanger && question_.tube && std::all_of(v.begin(), v.end(), inside) ? -kInf : kInf;
    if (best < 0) for (const double x : v) best = std::max(best, question_.sign * x);
    if (best <= 0 && best > -2 * step_) {
        data.least_doubt = 2 * step_;
        data.notes.push_back("No state is guaranteed, but the best V is only " + number(-best / step_, 2) + " grid steps of the set's formula away from that. It gets a little too careful in long solves "
                             "against a disturbance, so there can be states that stay safe: a finer grid or a shorter horizon shows more");
    }
    if (question_.meaning != kLargest && std::none_of(v.begin(), v.end(), inside))
        data.notes.push_back(std::string("No grid point ") + (question_.reach ? "reaches the target" : "is in danger") +
                             ". If the set is smaller than the distance between grid points, it can have been lost between them");
    data.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - begin_).count();
    return makeSolution(std::move(data));
}

std::shared_ptr<const Solution> Solver::Impl::solve(double horizon) {
    checkHorizon(horizon, "Solver::solve");
    SolutionData data = start(horizon, false);
    advance(data, horizon);
    const Rest none{data.steps, 0.0};
    return finish(std::move(data), none);
}

/// How long the state needs to cross the grid along the slowest axis at the largest speed there.
double Solver::Impl::crossingTime(const NodeSearch& nodes) const {
    double time = 0.0;
    for (int d = 0; d < grid_.dim; ++d) {
        GridPoint where;
        const double speed = nodes.largest(Tape({question_.game.bounds[std::size_t(d)]}, question_.fields), Times(), where);
        if (speed > 0) time = std::max(time, grid_.dx[std::size_t(d)] * grid_.N[std::size_t(d)] / speed);
    }
    return time;
}

/// V has settled if the edge of {V <= 0} has not moved by more than kStill anywhere, for as long
/// as the solve had taken until then and at least for the time in which the grid can be crossed. A
/// shorter test would stop at a plateau: the edge can stand still in one place while it goes
/// around it elsewhere, or creep away from a balance. A stricter one would never end, because the
/// scheme lets an edge tremble where V jumps. Nor may the edge move steadily, however slowly.
///
/// For Goal::Worst all values count instead of an edge. The errors of the scheme let them grow with
/// the logarithm of the time where a disturbance keeps the state on an orbit.
std::shared_ptr<const Solution> Solver::Impl::solveUntilSettled(double max_horizon) {
    checkHorizon(max_horizon, "Solver::solveUntilSettled");
    if (question_.moving)
        throw std::invalid_argument("Solver::solveUntilSettled: the formulas change over time, so there is no answer without a time "
                                    "limit; use solve() with a horizon");
    if (!question_.tube)
        throw std::invalid_argument("Solver::solveUntilSettled: with atTheEndOnly() the answer is about the end of a horizon; use solve()");
    const bool number_matters = question_.problem.goal() == Goal::Worst;
    SolutionData data = start(max_horizon, true);
    const double patience = crossingTime(nodes());
    double now = 0.0, still_since = 0.0, moved = 0.0;
    double before = 0.0, last_move = 0.0;   // the last time that it was not still: how far it had moved since when
    int steps_until_still = 0;
    std::vector<std::pair<double, double>> looks = {{0.0, 0.0}};   // since then: the time, and how far the edge had moved
    backend_->remember();
    while (now < max_horizon) {
        now = std::min(now + std::max(10.0, 0.02 * data.steps) * dt_, max_horizon);
        advance(data, now);
        moved = number_matters ? backend_->movement(step_, kOfValues) / kStillValue : backend_->movement(0.1 * step_, kOfEdge) / kStill;
        if (moved > 1.0) {
            backend_->remember();
            before = still_since;
            last_move = moved;
            still_since = now;
            steps_until_still = data.steps;
            moved = 0.0;
            looks = {{now, 0.0}};
            continue;
        }
        looks.push_back({now, moved});
        const double span = now - still_since, middle = still_since + 0.5 * span;
        if (span < std::max(patience, still_since)) continue;
        // In half of the time, a steady motion went half as far, and one that slows down farther.
        std::size_t k = 1;
        while (looks[k].first < middle) ++k;
        const double part = (middle - looks[k - 1].first) / (looks[k].first - looks[k - 1].first);
        const double half = looks[k - 1].second + part * (looks[k].second - looks[k - 1].second);
        if (moved > kNoise && moved > 1.8 * half) continue;
        data.settled = true;
        break;
    }
    data.horizon = now;
    // Three digits are enough here.
    const auto brief = [](double v) {
        const double unit = v > 0 ? std::pow(10.0, std::floor(std::log10(v)) - 2) : 1.0;
        return number(std::round(v / unit) * unit);
    };
    const std::string what = number_matters ? "V" : "The edge of the answer";
    const double unit = number_matters ? kStillValue : kStill;   // in grid steps
    std::string note = what + (number_matters ? " changed" : " moved") + " by at most " + brief(moved * unit) + " grid steps from " + brief(still_since) + " s to " + brief(now) + " s";
    if (now - still_since <= 0.02 * now)
        note = what + (number_matters ? " still changed" : " still moved") + " at the end, at " + brief(now) + " s, by " + brief(last_move * unit) + " grid steps since " + brief(before) + " s";
    const double enough = still_since + std::max(patience, still_since);
    if (!data.settled) {
        note += now < enough ? ". To count as settled, it has to move by less than " + number(unit) + " grid steps until " + brief(enough) + " s" : ", and goes on steadily";
        if (!number_matters && order_ == 5) note += ". If it only trembles, a finer grid or AccuracyLevel::Medium helps";
    }
    data.notes.push_back(note);
    return finish(std::move(data), {steps_until_still, backend_->movement(1.0, kUpwards)});
}

// ---- the interface -----------------------------------------------------------------

Solver::Solver(const Problem& problem, const Grid& grid, const SolverOptions& options)
    : impl_(std::make_unique<Impl>(problem, grid, options)) {}
Solver::~Solver() = default;
Solver::Solver(Solver&&) noexcept = default;
Solver& Solver::operator=(Solver&&) noexcept = default;

std::shared_ptr<const Solution> Solver::solve(double horizon) { return impl_->solve(horizon); }
std::shared_ptr<const Solution> Solver::solveUntilSettled(double max_horizon) { return impl_->solveUntilSettled(max_horizon); }

void Solver::set(const Expr& parameter, double value) {
    const std::size_t k = numberToSet(impl_->question_.problem.model().data().parameters, parameter, value, "Solver::set");
    impl_->parameters_[k] = value;
    impl_->new_parameters_ |= std::uint64_t(1) << k;
}

void Solver::set(const Field& field, const std::vector<double>& values) {
    const std::size_t k = numberToSet(impl_->question_.fields, field, values, "Solver::set");
    std::copy(values.begin(), values.end(), impl_->fields_[k].begin());
    impl_->new_fields_ = true;
}

void Solver::saveKernel(const std::string& file) const { impl_->backend_->saveKernel(file); }

std::string Solver::kernelSource() const {
    const KernelSource* const used = impl_->backend_->source();
    return used ? used->text : KernelSource(impl_->question_, impl_->options_.precision, impl_->order_).text;
}

} // namespace hjb
