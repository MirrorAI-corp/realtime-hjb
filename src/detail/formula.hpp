// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Mirror AI, Corp.

#pragma once

/// The inside of an Expr, for the code generator, the solvers and the reductions:
///
///   Node        one operation of a formula, immutable and shared
///   Tape        formulas as a list of operations without repetitions: evaluates them,
///               encloses their range over a box, and is what a code generator prints
///   derivative, substitute, simplify
///   Algebra     formulas as sums of products, in which equal terms cancel; decides
///               whether two formulas are the same

#include "hjb/expr.hpp"

#include <cstdint>
#include <deque>
#include <functional>
#include <map>
#include <set>
#include <unordered_map>
#include <utility>

namespace hjb {

struct Field::Data {
    std::string name;
    std::vector<Axis> axes;
    std::vector<double> values;   // the last axis varies fastest
};

namespace detail {

// ---- nodes ---------------------------------------------------------------------

enum class Op {
    Constant,    // the number `constant`
    State,       // state number `index` of the model
    Input,       // component `index`, counted over all inputs in the order of declaration
    Parameter,   // parameter number `index`; `constant` is its value in the model
    Time,
    Negate, Add, Subtract, Multiply, Divide,
    Power,       // args[0] to the power `index`, never 0 or 1
    Sin, Cos, Tan, Atan2, Exp, Log, Sqrt, Abs, Min, Max,
    Select,      // args[0] < args[1] (<= if index is 0) ? args[2] : args[3]
    Lookup,      // `field` at the position args
    Slope        // derivative of Lookup with respect to its position on axis `index`
};

/// What a formula depends on. One bit for each state, input component and parameter.
struct Dependence {
    std::uint64_t states = 0, inputs = 0, parameters = 0;
    bool time = false, fields = false;

    void add(const Dependence& d);
    int count() const;
};

struct Node {
    Op op;
    double constant = 0.0;
    int index = 0;
    std::string name;            // of a symbol
    std::vector<Expr> args;
    std::shared_ptr<const Field::Data> field;
    Dependence dependence;
    bool total = true;           // finite for all finite arguments
    int depth = 0;
};

/// The limit on states, input components and parameters, from the bits of Dependence.
constexpr int kMaxSymbols = 64;

/// How deeply the formulas of a model may be nested. Derivatives and expansions of them can
/// be deeper.
constexpr int kMaxWrittenDepth = 1000;

/// Throws std::invalid_argument that says what to do if depth > limit.
void checkDepth(int depth, int limit);

/// True for an operation that can turn finite numbers into infinity or NaN.
bool isPartial(const Node& n);

/// A formula with one more operation. Folds constants and drops what does nothing, but
/// keeps 0 * e if e can be infinite or NaN, so that the caller can find that out.
/// Throws std::invalid_argument if the result is certain not to be finite.
Expr make(Op op, std::vector<Expr> args, int index = 0, std::shared_ptr<const Field::Data> field = nullptr);

/// A state, input, parameter or the time.
Expr symbol(Op op, int index, const std::string& name, double value = 0.0);

/// One operation on numbers, except for symbols and tables. NaN comes through, but for the branch
/// of a Select that is not taken.
double apply(Op op, int index, const double* args);

/// A number as text, without trailing zeros, in every locale.
std::string number(double value, int digits = 12);

// ---- evaluation ----------------------------------------------------------------

/// Where to evaluate a formula.
struct Point {
    const double* x = nullptr;                     // states
    double t = 0.0;
    const double* w = nullptr;                     // input components; null if there are none in the formulas
    const double* parameters = nullptr;            // null: their values in the model
    const double* const* fields = nullptr;         // one array for each of Tape::fields(), or null for its own values
};

/// All values between lo and hi, which may be infinite.
struct Range {
    double lo, hi;
    bool finite = true;   // the formula is a finite number everywhere in the box

    Range(double value = 0.0) : lo(value), hi(value) {}
    Range(double lo_, double hi_, bool finite_ = true) : lo(lo_), hi(hi_), finite(finite_) {}
};

/// The box over which Tape::range() encloses the formulas.
struct Box {
    const Range* x = nullptr;
    Range t;
    const Range* w = nullptr;
    const double* parameters = nullptr;
    const double* const* fields = nullptr;
};

class Tape {
public:
    /// One operation. Its arguments come before it. Equal operations appear once.
    struct Entry {
        Op op;
        int args[6];        // numbers of entries, -1 if not used
        double constant;
        int index;          // as in Node
        int field;          // number in fields(), -1 if not used
        Dependence dependence;
        double cost() const;   // rough number of arithmetic operations
    };

    Tape() = default;
    /// The tables in the formulas are numbered as in `fields`, and new ones after them, so that
    /// several tapes can share the arrays of a Point.
    explicit Tape(const std::vector<Expr>& formulas, std::vector<std::shared_ptr<const Field::Data>> fields = {});

    const std::vector<Entry>& entries() const { return entries_; }
    /// The entry of every formula, in the order given.
    const std::vector<int>& results() const { return results_; }
    const std::vector<std::shared_ptr<const Field::Data>>& fields() const { return fields_; }

    /// The formulas at a point. NaN if any operation on the way is undefined or infinite, but
    /// for the branch of a select() that is not taken.
    void evaluate(const Point& at, double* out) const;

    /// Encloses each formula over a box: every value computed in double precision lies in
    /// the result. In single precision, leave room for its round-off. If something on the way
    /// may not be finite, `doubtful` gets what the first such operation depends on.
    void range(const Box& box, Range* out, Dependence* doubtful = nullptr) const;

    /// Rough number of arithmetic operations.
    double cost() const;

    /// The tape of some of the entries, given by their numbers.
    Tape part(const std::vector<int>& results) const;

private:
    struct Known;
    int add(const Expr& e, Known& known);

    std::vector<Entry> entries_;
    std::vector<int> results_;
    std::vector<std::shared_ptr<const Field::Data>> fields_;
};

double evaluate(const Expr& e, const Point& at);
Range range(const Expr& e, const Box& box);

/// The value of a table and its slope along one axis at a position. Outside, a table is
/// constant and the slope 0; at a grid point, the slope of the cell above.
double lookup(const Field::Data& data, const double* values, const double* at, int slope_axis = -1);

// ---- calculus ------------------------------------------------------------------

struct Derivative {
    Expr value;
    /// False if the formula has a kink there (abs, min, max, a table): `value` is then
    /// the derivative away from it.
    bool smooth = true;
    /// False if the formula may jump (a condition that depends on the symbol, atan2), so
    /// that `value` misses a part.
    bool continuous = true;
};

/// d e / d symbol. The derivative of a table is a Slope. Throws std::invalid_argument for
/// the derivative of a Slope.
Derivative derivative(const Expr& e, const Expr& symbol);

/// Replaces symbols, given by their nodes, by formulas, all at once.
Expr substitute(const Expr& e, const std::map<const Node*, Expr>& replacements);

/// Calls visit for every node of a formula once, arguments first.
void forEachNode(const Expr& e, const std::function<void(const Node&)>& visit);

// ---- algebra -------------------------------------------------------------------

/// Formulas as polynomials in atoms: the states, inputs, parameters and time, the sine
/// and cosine of single angles, and everything else (tables, roots, denominators,
/// conditions, ...) as unknown functions of their arguments. sin and cos of sums are
/// expanded and cos^2 is 1 - sin^2, so equal formulas mostly get equal polynomials. If a
/// polynomial is empty, the formula is zero wherever it is defined, up to the round-off
/// of its coefficients (relative 1e-12). The direction atan2(0, 0) counts as undefined. The
/// reverse does not hold: some identities are not seen, and those of fractions only by
/// vanishes().
///
/// Atoms are numbered per Algebra, so polynomials of two of them cannot be mixed. Throws
/// std::invalid_argument for formulas that would take too much time or memory.
class Algebra {
public:
    using Monomial = std::vector<std::pair<int, int>>;   // (atom, power), sorted by atom
    struct Coefficient {
        double value;
        double scale;   // how large the numbers were that formed it; below 1e-12 of that, the value is 0
    };
    using Polynomial = std::map<Monomial, Coefficient>;

    struct Atom {
        enum Kind {
            Symbol, Sin, Cos, Exp, Log, Sqrt, Atan2, Lookup,
            Inverse,      // args[0], in negative powers only
            Product,      // args[0] * args[1], where multiplying out would take too many terms. Its formula
                          // is written down when formula() needs it
            Negative,     // 1 where args[0] < 0 (<= 0 if index is 0), 0 elsewhere
            Choice,       // abs, select, or min or max of all args, with too many conditions to multiply out
            Rate          // unknown derivative of atom number `parent` by its argument `index`
        } kind;
        std::vector<Polynomial> args;
        int index = 0;
        int parent = -1;    // Rate: see above. Sin and Cos: the cosine or sine of the same angle
        std::shared_ptr<const Field::Data> field;
        Expr formula;
        bool has_formula = true;   // false for a Rate that is not the slope of a table
        Dependence dependence;
        std::size_t shape = 0;     // the same for atoms with the same atoms in their arguments
    };

    Polynomial polynomial(const Expr& e);
    const Atom& atom(int number) const { return atoms_[std::size_t(number)]; }

    static Polynomial constant(double value);
    /// a + factor * b
    static Polynomial add(Polynomial a, const Polynomial& b, double factor = 1.0);
    Polynomial multiply(const Polynomial& a, const Polynomial& b);
    Polynomial reciprocal(const Polynomial& p);

    /// By a state, input, parameter or the time. Jumps and tables contribute unknown atoms,
    /// so if the result is zero, the formula does not depend on the symbol at all.
    Polynomial derivative(const Polynomial& p, const Expr& symbol);

    /// True if a = factor * b with a constant factor, for b that is not zero.
    static bool proportional(const Polynomial& a, const Polynomial& b, double& factor);
    static bool isConstant(const Polynomial& p, double& value);
    Dependence dependence(const Polynomial& p) const;

    /// True if p is zero wherever it is defined, also if that takes a common divisor to see, as in
    /// x / (x + y) + y / (x + y) - 1.
    bool vanishes(Polynomial p);

    /// False if some product was too long to multiply out, so that equal formulas may look different.
    bool multipliedOut() const;

    /// True if p is certain not to be negative anywhere: roots, squares, abs() and their sums.
    bool neverNegative(const Polynomial& p) const;
    /// True if p is certain to be above 0 wherever it is finite.
    bool positive(const Polynomial& p) const;
    /// Counts on symbol >= 0 from now on, so that abs() of it is the symbol itself. Must come
    /// before any formula with that symbol.
    void assumeNotNegative(const Expr& symbol);

    /// As a formula. Throws std::logic_error for a Rate that has none. Multiplied out, it can lose
    /// digits: near x = y, x^2 - 2 x y + y^2 has fewer than (x - y)^2.
    Expr formula(const Polynomial& p);

    /// e without what cancels in it, otherwise as it was written. The result is finite wherever e
    /// is, and can be finite where e is not (x / x).
    Expr simplify(const Expr& e);

private:
    /// Counts the work, and throws if it is too much.
    void spend(std::size_t terms);
    Polynomial convert(const Expr& e);
    Polynomial extremum(const Expr& e);
    Polynomial term(const Monomial& m, Coefficient c);
    Polynomial power(const Polynomial& p, int n);
    Polynomial variable(int atom, int exponent = 1);
    Polynomial sine(const Polynomial& angle, bool cosine);
    Polynomial negative(const Polynomial& p, bool strict, const Expr& less, const Expr& more);
    Polynomial negativePart(const Polynomial& p, const Expr& less, const Expr& more);
    Polynomial exponential(const Polynomial& p);
    Polynomial logarithm(const Polynomial& p);
    Polynomial atomDerivative(int atom, int symbol);
    Polynomial unknownRate(int atom, int argument);
    int intern(Atom a);
    std::set<int> conditions(const Polynomial& p) const;
    static void split(const Polynomial& p, int condition, Polynomial& a, Polynomial& b);
    Expr collectTerms(const Expr& e);
    bool isProduct(const Polynomial& p) const;
    Expr withoutUnused(const Expr& e, const Polynomial& p);
    static bool dividesProduct(const Polynomial& p, const Polynomial& q);
    bool isDefinedLike(const Expr& e, const Expr& original);

    std::deque<Atom> atoms_;
    std::unordered_map<const Node*, Polynomial> known_;
    std::unordered_map<const Node*, Expr> simplified_;
    std::vector<Expr> alive_;   // the nodes of known_, so that no address is used twice
    std::map<std::pair<int, int>, Polynomial> derivatives_;
    std::set<int> not_negative_;   // atoms
    double work_ = 0.0;
};

} // namespace detail
} // namespace hjb
