// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Mirror AI, Corp.

#pragma once

/// The same question in fewer states. Coordinates z = phi(x) state it if the set, the obstacle
/// and the Hamiltonian depend on x through them alone, that is, for D = d phi / dx,
///
///     the set and the obstacle,   D b,   and   (r D G)(r D G)^T of every term
///
/// are functions of z. Then V(x) = W(phi(x)), with W the value of the question
///
///     z' = D f   at any state x with the coordinates z.
///
/// All of these are formulas, so the algebra decides it: it writes them with x and with the
/// state that has the same coordinates, and looks whether everything cancels.

#include "detail/formula.hpp"
#include "detail/game.hpp"
#include "detail/solution_data.hpp"
#include "hjb/reduction.hpp"

#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <random>
#include <string>
#include <vector>

namespace hjb {

namespace detail {

/// How the values of the leaves become one: a leaf, or the largest or the smallest value of parts.
struct Combination {
    Expr formula;                      // of the set, in the original states
    std::vector<Combination> parts;    // none for a leaf
    bool largest = false;              // of the parts: an intersection of sets. Else the smallest: a union
    std::size_t leaf = 0;

    /// Whether that value is V. If not, V is above the largest, or below the smallest one.
    bool exact = true;
    /// Where one part is enough for the control, the disturbances that act on several of them.
    std::vector<std::string> shared;
};

} // namespace detail

struct Plan::Data {
    Problem original;
    std::vector<Leaf> leaves;
    Relation relation = Relation::Exact;
    std::vector<std::string> remarks;   ///< what would be possible but is not applied

    std::vector<Problem> parts;         ///< what each leaf is about, in the original states
    detail::Combination combination;    ///< of the leaves
    std::vector<std::vector<bool>> acts;   ///< of several leaves: whether each input of the model has an effect on them
};

namespace detail {

/// A state for given coordinates, with one entry for every state of the model.
using Inverse = std::function<std::vector<Expr>(const std::vector<Expr>&)>;

/// True if a state in the set of the problem has reached the target, or has failed, whatever comes
/// later.
inline bool endsInSet(const Problem& p) { return !p.endOnly() && (p.goal() == Goal::Reach || p.goal() == Goal::Avoid); }

/// A number that a coordinate never passes, whatever the state: 0 below a distance, R^2 above
/// R^2 - x^2.
struct End {
    bool upper;
    double value;
    bool reached;              // by a state, unless it is certain that none does: exp(x) is never 0
    /// The end for all values of the parameters, if that is known, or the constant part of the
    /// coordinate, if that is not reached before the end: R^2, or 0 for sqrt(x^2 + 1).
    std::optional<Expr> base;
};
/// All that are found, with the values of the model unless others are given. Not for an angle, which has none.
std::vector<End> endsOf(const Expr& coordinate, const Given* given = nullptr);

/// The functions of the states that make up a question, after a change to coordinates with the
/// derivatives D (one row for each).
struct Parts {
    std::vector<Algebra::Polynomial> drift;                  // D b
    /// Of every term, (r D G)(r D G)^T by rows, or without r, which is one of the others then. That
    /// is so if its sign may change, because a square hides the sign.
    std::vector<std::vector<Algebra::Polynomial>> squares;
    std::vector<Algebra::Polynomial> others;                 // the set, the obstacle and such r
    std::vector<std::string> names;                          // of the others
};
/// Every formula is taken at `at`, replacements for the states, if that is not empty.
Parts partsOf(Algebra& algebra, const Problem& problem, const Game& game, const std::vector<std::vector<Expr>>& D,
              const std::map<const Node*, Expr>& at = {});

/// A question in other coordinates.
struct Restated {
    Problem problem;
    std::vector<Expr> coordinates;           // the new states as formulas in the old ones
    std::vector<std::string> assumptions;
};

/// Throws std::invalid_argument that names the term if it is not the same question, or cannot be
/// shown to be.
Restated restate(const Problem& problem, const std::vector<std::string>& names, const std::vector<Expr>& coordinates,
                 const Inverse& inverse);

/// One step to fewer states, or why there is none.
struct Search {
    std::optional<Restated> found;
    std::string what;                        // about the step
    std::string remark;                      // about something that was not applied; can be empty
};
/// The smallest set of linear combinations of the states that states the question.
Search withoutUnusedStates(const Problem& problem);
/// Uses a common motion x' = A x + a of the states that changes nothing: every state can be moved
/// to where one of its entries is 0, and that entry is no longer needed.
Search withoutMotion(const Problem& problem);

/// How many of the rows are no linear combinations of others.
std::size_t rank(const std::vector<std::vector<double>>& rows);

/// All steps, one after the other.
Leaf reduceFully(const Problem& problem, std::vector<std::string>& remarks);

/// An independent test of a restated question: compares the set and the Hamiltonian at random
/// states, where the latter is found by trying out the inputs in the equations as they were
/// written. "" if nothing contradicts, else a message with the state. `tested` is the number of
/// states at which all formulas were finite.
std::string contradiction(const Problem& original, const Problem& restated, const std::vector<Expr>& coordinates, int& tested);

/// Where the axis of a coordinate does not go to an end that states reach. The states between are
/// no states beyond the world, as they are past the end of other axes: they are in the middle, and
/// others pass there.
struct Gap {
    int axis;
    bool upper;
    double edge;               // the end of the axis
    /// If the gap is wider than a cell, the set or the obstacle covers the edge, or the grid is
    /// refused. V is then at most `known` at the edge, and values below that mean nothing.
    bool wide;
    double known = -std::numeric_limits<double>::infinity();
};

/// What it takes to turn the answers of a leaf into answers in the original states. Deriving the formulas can
/// take longer than a solve, so a PlanSolver does it once.
struct Lift {
    Lift(const Problem& original, const Leaf& leaf);

    /// Throws std::invalid_argument if the grid leaves out states that matter, for these values of parameters and tables.
    std::vector<Gap> gaps(const Grid& grid, double horizon, const Given& given) const;

    Problem original;
    Leaf leaf;
    Game game;                               // for slopes over the coordinates
    std::vector<std::shared_ptr<const Field::Data>> tables;   // of the next ones, the first being Game::fields
    Tape coordinates, slopes;                // slopes by rows
    Tape sets, small_sets;                   // set and obstacle, or 1
    std::vector<std::vector<End>> ends;      // of every coordinate with the values of the model; none for an angle
};

/// Random numbers that are the same on every computer.
class Random {
public:
    double operator()(double lo, double hi) { return lo + (hi - lo) * double(engine_() >> 11) * 0x1p-53; }
    int below(int n) { return int(engine_() % std::uint64_t(n)); }

private:
    std::mt19937_64 engine_{1};
};

/// The one that counts for a box with a state of each: one that fails, before one that is not known.
Verdict worse(Verdict a, Verdict b);

/// The derivatives of the coordinates of a leaf by the states of the model, one row for each.
std::vector<std::vector<Expr>> slopesOf(const Model& model, const Leaf& leaf);

/// The answer of a leaf in the original states.
class LeafAnswer : public ValueFunction, public Details {
public:
    /// V with one of times() to go, plus the margin of verdict(): V is certain not to be above. Infinite outside the grid.
    virtual double highest(const std::vector<double>& x, double remaining, double margin) const = 0;

    /// report() in two halves: where the states of the leaf come from, and what the solve says about itself.
    virtual std::string origin() const = 0;
    virtual std::string reportOfSolve() const = 0;
    std::string report() const override { return origin() + reportOfSolve(); }
};

/// The answer to a problem from the one to its leaf, which was solved with the given values.
std::shared_ptr<const LeafAnswer> lift(std::shared_ptr<const Lift> lift, std::shared_ptr<const Solution> answer, const Given& given);

// ---- several leaves (decomposition.cpp, combined_answer.cpp) ----------------------------

/// What decompose() finds. Null if the set has one part only.
std::shared_ptr<const Plan::Data> split(const Problem& problem);

/// How the leaves are put together, and why the result is exact or a bound.
std::string describeCombination(const Plan::Data& plan);

/// True if the problems of two leaves differ in names only, so that one solve answers both.
bool sameQuestion(const Problem& a, const Problem& b);

/// Whether the values of the leaves at single moments bound V from above, see combine().
bool momentsBound(const Plan::Data& plan);

/// The answer from those of all leaves. `moments`, if there are any, are answers of the same leaves if
/// only the end counts: a state that cannot keep out of an unsafe set at one moment cannot do so all
/// the time. `solves` has for every leaf the first one that the same solve answers. `notes` go into the report.
std::shared_ptr<const ValueFunction> combine(std::shared_ptr<const Plan::Data> plan, std::vector<std::shared_ptr<const LeafAnswer>> leaves,
                                             std::vector<std::shared_ptr<const LeafAnswer>> moments, std::vector<std::size_t> solves, const std::string& notes,
                                             const Given& given);

} // namespace detail
} // namespace hjb
