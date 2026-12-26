// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Mirror AI, Corp.

#pragma once

/// What a Model contains, and the game that the library derives from it:
///
///     x' = b(x, t) + sum over the inputs k of  r_k(x, t) G_k(x, t) w_k,   |w_k|_2 <= 1.
///
/// An interval is a ball with one component. The centre of the limits belongs to b. With
/// p = grad V, and s_k = +1 for an input that wants V large and -1 for one that wants it
/// small,
///
///     dV/dt = H(x, t, p) = b . p + sum_k s_k r_k |G_k^T p|_2.

#include "formula.hpp"
#include "hjb/model.hpp"
#include "hjb/problem.hpp"
#include "hjb/value_function.hpp"

#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace hjb {
namespace detail {

template <typename T> struct Ridges;   // of stage.hpp

struct StateData {
    std::string name;
    bool angle;
    Expr symbol;
    std::optional<Expr> rate;
    std::optional<Range> limits;   // of saturate()
};

struct InputData {
    std::string name;
    Player owner;
    bool ball;
    int first;                      // number of the first component among those of all inputs
    std::vector<Expr> components;
    Expr lo, hi;                    // of an interval
    Expr centre, radius;            // of an interval: middle and half width. A ball has the centre 0.
};

struct ParameterData {
    std::string name;
    double value;
    Expr symbol;
};

struct ModelData {
    std::vector<StateData> states;
    std::vector<std::string> state_names;
    std::vector<InputData> inputs;
    std::vector<ParameterData> parameters;
    int components = 0;             // of all inputs together
    Expr time;

    /// For Model::rates(x, ...), made on first use. A copy of the model starts without them:
    /// another thread may be storing them.
    struct Tapes { Tape centres, rates; };
    struct Cache {
        std::shared_ptr<const Tapes> tapes;
        Cache() = default;
        Cache(const Cache&) {}
    };
    mutable Cache cache;
};

/// Runs fn, and puts `what` in front of the message if it refuses its input.
template <typename Fn>
auto named(const std::string& what, Fn&& fn) {
    try {
        return fn();
    } catch (const std::invalid_argument& e) {
        throw std::invalid_argument(what + ": " + e.what());
    }
}

/// A list for a message: 'a', 'b' and 'c'.
std::string quoted(const std::vector<std::string>& names);
/// The text of a formula, cut off if it is long.
std::string brief(const Expr& formula);

/// Throws std::invalid_argument, starting with `what`, if e uses a state, an input or a
/// parameter that is not of this model, or an input at all unless `inputs_allowed`.
void checkSymbols(const ModelData& model, const Expr& e, const std::string& what, bool inputs_allowed);

/// Also if e uses an angle in a way that cannot be shown to repeat after a turn.
void checkFormula(const ModelData& model, const Expr& e, const std::string& what, bool inputs_allowed);

/// "the target", "the unsafe set", ...
const char* nameOfSet(Goal goal);

class Game {
public:
    /// Throws std::invalid_argument for a model that Model::check() rejects.
    Game(const Model& model, Goal goal);

    /// Only the inputs of another game, for bestInputs() with a slope over coordinates z(x) that have
    /// the derivatives D, one row for each: with D G for G, still as formulas in x. The slope D^T q in
    /// the other game leads the same way, but the parts of G that cancel in D G would count as errors.
    Game(const Game& other, const std::vector<std::vector<Expr>>& D);

    int dim() const { return int(drift.size()); }

    /// The tables in the rates and in the limits. The functions below take Point::fields in
    /// this order.
    std::vector<std::shared_ptr<const Field::Data>> fields;

    /// b, one formula per state. Terms that cancel are gone.
    std::vector<Expr> drift;

    /// The inputs in the order of the model.
    struct Block {
        int input;                  // number in ModelData::inputs
        Player owner;
        int sign;                   // s_k
        int size;                   // number of components m
        Expr centre, radius;
        std::vector<Expr> gain;     // G_k, dim() rows of m, not multiplied by the radius
    };
    std::vector<Block> blocks;

    /// s_k of the control.
    int control_sign = 1;

    /// The terms of H besides the drift, H = b . p + sum weight |gain^T p|_2. Inputs that act
    /// along the same directions share a term: if G_a G_a^T = c^2 G_b G_b^T with a constant
    /// c, the weights add up as c s_a r_a + s_b r_b. Inputs without effect have none.
    struct Term {
        Expr weight;                // signed: positive if the term raises V
        int size;
        std::vector<Expr> gain;     // as in Block
        std::vector<int> blocks;    // the inputs in it
    };
    std::vector<Term> terms;
    /// The sign of a weight, or 0 if it can change from state to state.
    int signOf(const Term& term) const;

    /// alpha_i >= |dH/dp_i| for every p, one formula per state.
    std::vector<Expr> bounds;
    /// The same for one state without the part of a term: how fast everything else can move it.
    Expr bound(Algebra& algebra, std::size_t state, const Term* without = nullptr) const;

    /// A state with limits. At a grid point on a limit, its rate, which without the limit
    /// covers drift +- |weight gain|, is cut at 0 by saturated().
    struct Saturation {
        int state;
        double lo, hi;
        int term;                   // the one term that moves this state, and nothing else
    };
    std::vector<Saturation> saturations;

    /// What must hold at every grid point, at all times, before the formulas can be trusted:
    /// `value` and `at_least` are finite, and value >= at_least. This covers the rates and the
    /// limits of the inputs. The sets of a Problem are not part of the game: whoever uses them
    /// must check that they are finite.
    struct Guard {
        Expr value;
        std::optional<Expr> at_least;
        std::string message;        // if value < at_least
        std::string name;           // of the quantity
        int state = -1, side = 0;   // if state >= 0: only on this side of its limits
    };
    std::vector<Guard> guards;

    /// The first guard that fails at a point, as a message with the point, or "". `side`
    /// has one entry per state: -1 on its lower limit, 1 on the upper one, 0 elsewhere.
    /// Without it, no state is on a limit.
    std::string failure(const Point& at, const int* side = nullptr) const;

    // The reference for all other implementations, in double precision.

    double hamiltonian(const Point& at, const double* p, const int* side = nullptr) const;
    void dissipation(const Point& at, double* alpha) const;
    /// By how much H plus its dissipation raises V too much on ridges for the control, or lowers it too much in valleys if
    /// it wants V small: what ridgeExcess() in stage.hpp gives for its terms. `end` as `side`, for the kClamped
    /// ends of all axes, and `per_step` = 1 / (2 dx).
    double ridgeExcess(const Point& at, const double* dc, const double* hj, const double* near_dc, const double* near_hj, const Ridges<double>& asked, const int* side,
                       const int* end, const double* per_step) const;

    /// b at a point.
    std::vector<double> driftAt(const Point& at) const;
    /// For every block, one after the other: centre, radius, and G by rows.
    std::vector<double> inputsAt(const Point& at) const;

    /// The inputs that reach the optimum of H. One has no clear preference if |G_k^T p| is
    /// within the round-off of its sum; `noise`, if given, is the error of each p_i on top of
    /// round-off. An input without any effect does not count as such.
    ///
    /// With a second slope q and its error, an input of the control follows that one if it has no clear preference for p, or changes H by
    /// less than `least`.
    BestInputs bestInputs(const Point& at, const double* p, const double* noise = nullptr, const double* q = nullptr, const double* q_noise = nullptr, double least = 0.0) const;

    /// G^T p for `rows` rows of G, and whether it is more than its error.
    struct Pull {
        std::vector<double> direction;
        double length;
        bool clear;
    };
    static Pull pull(const double* gain, std::size_t rows, std::size_t size, const double* p, const double* noise);

    /// x' under the given inputs of both players, all of them, with the limits of saturate().
    std::vector<double> rates(const Point& at, const InputValues& control, const InputValues& disturbance) const;

    /// The drift and reach (|weight gain|) of a rate on a limit: the part that would leave
    /// is cut off.
    static void saturated(int side, double& drift, double& reach);

private:
    void makeInputs();
    void findTerms(Algebra& algebra);
    void findSaturations();

    Model model_;                   // keeps the names
    Tape coefficients_;             // drift, then weight and gain of every term
    Tape inputs_;                   // centre, radius and gain of every block
    Tape rates_;                    // as they were written
    Tape bounds_;
    Tape guards_;                   // value and at_least of every guard
};

} // namespace detail
} // namespace hjb
