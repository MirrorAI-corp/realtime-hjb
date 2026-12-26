// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Mirror AI, Corp.

// Formulas: values, tables, derivatives, ranges, and the algebra that decides whether
// two of them are the same. No GPU needed.

#include "harness.hpp"

#include "../src/detail/formula.hpp"

#include <algorithm>
#include <limits>
#include <random>
#include <type_traits>

using namespace test;
using hjb::Expr;
using namespace hjb::detail;

// A branch on a state would be taken once, while the formula is written.
static_assert(!std::is_convertible<hjb::Condition, bool>::value, "a comparison must not become a bool");
static_assert(!std::is_constructible<bool, hjb::Condition>::value, "if (x > 0) must not compile");

// pow(x, 1.5) would quietly become x.
template <typename Power, typename = void> struct HasPower : std::false_type {};
template <typename Power>
struct HasPower<Power, std::void_t<decltype(hjb::pow(std::declval<Expr>(), std::declval<Power>()))>> : std::true_type {};
static_assert(HasPower<int>::value && !HasPower<double>::value && !HasPower<float>::value, "only whole powers");

namespace {

constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();

/// Symbols and a table to build formulas from.
struct Symbols {
    Expr x = symbol(Op::State, 0, "x"), y = symbol(Op::State, 1, "y"), z = symbol(Op::State, 2, "z");
    Expr u = symbol(Op::Input, 0, "u"), k = symbol(Op::Parameter, 0, "k", 0.7), t = symbol(Op::Time, 0, "t");
    hjb::Field table = [] {
        Random random(3);
        std::vector<double> values(20);
        for (double& v : values) v = random(-1, 1);
        return hjb::Field("table", {{-2, 2, 5}, {0, 3, 4, true}}, values);
    }();

    double at(const Expr& e, double x_, double y_ = 0, double z_ = 0, double u_ = 0, double t_ = 0) const {
        const double states[3] = {x_, y_, z_};
        Point p;
        p.x = states;
        p.w = &u_;
        p.t = t_;
        return evaluate(e, p);
    }

    /// A random formula with every operation.
    Expr random(Random& r, int depth) const {
        if (depth == 0 || r.below(6) == 0) {
            const Expr leaves[] = {x, y, z, u, k, t, x, y, 1.0, 2.0, -1.0, 0.5, r(-2, 2)};
            return leaves[r.below(13)];
        }
        const auto next = [&] { return random(r, depth - 1); };
        const Expr a = next();
        switch (r.below(22)) {
            case 0: case 1: case 2: return a + next();
            case 3: case 4: case 5: return a - next();
            case 6: case 7: case 8: return a * next();
            case 9: return a / next();
            case 10: return sin(a);
            case 11: return cos(a);
            case 12: return tan(a);
            case 13: return hjb::abs(a);
            case 14: return min(a, next());
            case 15: return max(a, next());
            case 16: return select(a < next(), next(), next());
            case 17: return select(a <= next(), next(), next());
            case 18: return pow(a, r.below(5) - 1);
            case 19: return table({a, next()});
            case 20: return r.below(2) ? atan2(a, next()) : log(hjb::abs(a) + 1);
            default: return r.below(2) ? sqrt(a) : exp(min(a, 3));
        }
    }
};

/// Calls fn(formula) for n random formulas; those that are certainly undefined do not count.
template <typename Fn>
void forRandomFormulas(int n, int depth, std::uint64_t seed, const Symbols& s, Fn&& fn) {
    Random random(seed);
    for (int i = 0; i < n; ++i) {
        try {
            fn(s.random(random, depth), random);
        } catch (const std::invalid_argument&) {}
    }
}

bool same(const Expr& a, const Expr& b) {
    Algebra algebra;
    return algebra.polynomial(a - b).empty();
}

} // namespace

HJB_TEST(formula_text) {
    const Symbols s;
    const auto shows = [](const Expr& e, const std::string& text) { CHECK(e.text() == text, "%s", e.text().c_str()); };
    shows(5 * cos(s.x) + s.u, "5 * cos(x) + u");
    shows((s.x + s.y) * (s.x - 2) / (s.y * s.z), "(x + y) * (x - 2) / (y * z)");
    shows(s.x - (s.y - s.z) - (-3), "x - (y - z) - (-3)");
    shows(s.x + s.y * -2 + -1, "x - 2 * y - 1");
    shows(-(s.x + s.y) * s.z, "-(x + y) * z");
    shows(s.x * (s.y / s.z), "x * (y / z)");
    shows(hypot(s.x - s.y, s.z), "sqrt((x - y)^2 + z^2)");
    shows(select(s.x >= 1, pow(s.x, 3), 0.1 + 0.2), "select(1 <= x, x^3, 0.3)");
    shows(s.table({s.x, s.y + 1}), "table(x, y + 1)");
    shows(s.x * s.x, "x^2");
    shows(sqrt(pow(s.x, 2)), "abs(x)");
    Expr shared = s.x;
    for (int i = 0; i < 100; ++i) shared = shared * (shared + 1);
    CHECK(shared.text().size() < 5000, "a formula of 2^100 characters is cut to %zu", shared.text().size());
}

HJB_TEST(formula_refuses_what_is_not_a_number) {
    const Symbols s;
    CHECK(rejects([] { Expr e(kNaN); }, "cannot contain NaN"), "NaN");
    CHECK(rejects([] { Expr e(hjb::kInfinity); }, "cannot contain infinity"), "infinity");
    CHECK(rejects([&] { s.x / 0; }, "'x / 0' divides by zero"), "division by 0");
    CHECK(rejects([] { sqrt(Expr(-1)); }, "'sqrt(-1)' is not a finite number"), "sqrt(-1)");
    CHECK(rejects([] { log(Expr(0)); }, "is not a finite number"), "log(0)");
    CHECK(rejects([&] { pow(s.x, 1000); }, "too large"), "x^1000");
    CHECK(throws<std::logic_error>([&] { s.x.constant(); }), "x has no constant value");
    CHECK((Expr(2) * 3 + 1).constant() == 7, "2 * 3 + 1");
    CHECK(!std::signbit(Expr(-0.0).constant()), "there is only one zero");
    CHECK(rejects([&] {
        Expr sum = s.x;
        for (int i = 0; i < 100000; ++i) sum = hjb::min(sum, s.x + i);
    }, "nested more than"), "a formula that would overflow the stack");
}

/// The deepest formula that is allowed must work everywhere, and soon.
HJB_TEST(formula_deep) {
    const Symbols s;
    Expr sum = s.x, chain = s.x;
    for (int i = 1; i < 500; ++i) sum = 0.5 * sum + (i % 2 ? s.y : s.x);
    for (int i = 0; i < 999; ++i) chain = hjb::min(chain, s.y + i);
    for (const Expr& e : {sum, chain}) {
        const double value = s.at(e, 3, 2), simple = s.at(Algebra().simplify(e), 3, 2);
        const double difference = (s.at(e, 3, 2 + 1e-6) - value) / 1e-6, derived = s.at(derivative(e, s.y).value, 3, 2);
        CHECK(std::fabs(value - simple) < 1e-12 && std::fabs(difference - derived) < 1e-6 &&
              s.at(substitute(e, {{s.y.node().get(), s.x}}), 3) == s.at(e, 3, 3) && e.text().size() > 1000,
              "a formula with the value %g and the slope %g", value, derived);
        Algebra algebra;
        CHECK(!algebra.derivative(algebra.polynomial(e), s.y).empty() && algebra.derivative(algebra.polynomial(e), s.z).empty(),
              "depends on y and not on z");
    }
    // Forty steps of a simulation: every line uses the two before it twice.
    Expr position = s.x, speed = s.y;
    for (int i = 0; i < 40; ++i) {
        const Expr next = position + 0.05 * speed;
        speed = speed - 0.05 * (position + 0.4 * speed);
        position = next;
    }
    const Expr simple = Algebra().simplify(position);
    CHECK(near(s.at(simple, 3, 2), s.at(position, 3, 2), 1e-13) && simple.text().size() < 60, "%s", simple.text().c_str());
    // Shared factors, and forty conditions.
    Expr wave = s.x + s.y - s.y, fold = s.x;
    for (int i = 0; i < 40; ++i) {
        wave = sin(wave) * cos(wave + 1);
        fold = hjb::abs(fold - 1);
    }
    for (const Expr& e : {wave, fold})
        CHECK(std::fabs(s.at(Algebra().simplify(e), 50.25) - s.at(e, 50.25)) < 1e-13, "a value of %g", s.at(e, 50.25));
}

HJB_TEST(formula_values) {
    const Symbols s;
    Random r(1);
    double worst = 0;
    for (int i = 0; i < 1000; ++i) {
        const double x = r(-3, 3), y = r(-3, 3), z = r(0.1, 2), u = r(-1, 1), t = r(0, 5);
        const std::pair<Expr, double> cases[] = {
            {s.x + s.y - s.z * s.u / s.t, x + y - z * u / t},
            {-s.x, -x},
            {sin(s.x) + cos(s.y) * tan(s.u), std::sin(x) + std::cos(y) * std::tan(u)},
            {atan2(s.y, s.x), std::atan2(y, x)},
            {exp(s.x) + log(s.z) + sqrt(s.z), std::exp(x) + std::log(z) + std::sqrt(z)},
            {hjb::abs(s.x) + hjb::fabs(s.y), std::fabs(x) + std::fabs(y)},
            {pow(s.x, 5) + pow(s.z, -3) + pow(s.x, 0), x * x * x * x * x + 1 / (z * z * z) + 1},
            {hjb::min(s.x, s.y) - 2 * hjb::max(s.x, s.y), std::min(x, y) - 2 * std::max(x, y)},
            {select(s.x < s.y, s.z, s.u), x < y ? z : u},
            {hypot(s.x, s.y) + hypot(s.x, s.y, s.z), std::hypot(x, y) + std::sqrt(x * x + y * y + z * z)},
            {s.k * s.t, 0.7 * t}};
        for (const auto& c : cases) worst = std::max(worst, std::fabs(s.at(c.first, x, y, z, u, t) - c.second) / (1 + std::fabs(c.second)));
    }
    CHECK(worst < 1e-14, "largest relative difference to the same in C++: %.1e", worst);
    CHECK(s.at(select(s.x < s.y, 1, 0), 2, 2) == 0 && s.at(select(s.x <= s.y, 1, 0), 2, 2) == 1, "< and <= differ at equality");
    CHECK(s.at(select(s.x > s.y, 1, 0), 2, 2) == 0 && s.at(select(s.x >= s.y, 1, 0), 2, 2) == 1, "> and >= as well");
}

HJB_TEST(formula_undefined_values_come_through) {
    const Symbols s;
    const Expr bad = 1 / s.x;   // infinite at x = 0
    const auto undefined = [&](const Expr& e, const char* what) { CHECK(std::isnan(s.at(e, 0, 1)), "%s", what); };
    undefined(0 * bad, "0 * (1 / 0)");
    undefined(bad * 0, "(1 / 0) * 0");
    undefined(bad - bad, "1 / 0 - 1 / 0");
    undefined(pow(bad, 0), "(1 / 0)^0");
    undefined(1 / bad, "1 / (1 / 0)");
    undefined(atan2(s.y, bad), "atan2(1, 1 / 0)");
    undefined(hjb::min(s.y, bad), "min(1, 1 / 0)");
    undefined(hjb::max(sqrt(s.x - 1), s.y), "max(sqrt(-1), 1)");
    undefined(select(bad < 1, s.y, s.y), "select(1 / 0 < 1, ...)");
    undefined(s.table({bad, s.y}), "a table at infinity");
    CHECK(s.at(select(s.x > 0, bad, 7), 0) == 7, "a branch that is not taken may be undefined");
    CHECK((0 * s.x).isConstant() && (s.x - s.x).isConstant(), "0 * x and x - x are 0");
}

// ---- tables --------------------------------------------------------------------

namespace {

/// Interpolates one axis after the other, by its own rules for finding the cell.
double interpolate(const hjb::Field& f, const std::vector<double>& at, std::size_t axis = 0, std::size_t offset = 0) {
    if (axis == at.size()) return f.values()[offset];
    const hjb::Field::Axis& a = f.axes()[axis];
    std::size_t below = 1;
    for (std::size_t i = axis + 1; i < at.size(); ++i) below *= std::size_t(f.axes()[i].points);
    const auto value = [&](int i) { return interpolate(f, at, axis + 1, offset + std::size_t(i) * below); };
    double x = at[axis];
    if (a.periodic) {
        while (x < a.min) x += a.max - a.min;
        while (x >= a.max) x -= a.max - a.min;
    } else {
        x = std::min(std::max(x, a.min), a.max);
    }
    const double h = (a.max - a.min) / (a.periodic ? a.points : a.points - 1);
    for (int i = 0; i < a.points; ++i) {
        const double left = a.min + i * h;
        if (x > left + h && i + 1 < a.points) continue;
        const int next = i + 1 < a.points ? i + 1 : a.periodic ? 0 : i;
        return value(i) + (value(next) - value(i)) * (x - left) / h;
    }
    return kNaN;
}

} // namespace

HJB_TEST(field_interpolation) {
    const Symbols s;
    Random r(5);
    for (int dim = 1; dim <= 6; ++dim) {
        std::vector<hjb::Field::Axis> axes;
        std::size_t total = 1;
        for (int d = 0; d < dim; ++d) {
            const double lo = r(-2, 1);
            axes.push_back({lo, lo + r(0.5, 3), 2 + r.below(3), d % 2 == 1});
            total *= std::size_t(axes.back().points);
        }
        std::vector<double> values(total);
        for (double& v : values) v = r(-1, 1);
        const hjb::Field f("f", axes, values);
        double worst = 0;
        for (int i = 0; i < 2000; ++i) {
            std::vector<double> at;
            std::vector<Expr> position;
            for (const auto& a : axes) {
                at.push_back(i % 3 ? r(a.min - 1, a.max + 1) : r.below(2) ? a.min : a.max);
                position.push_back(at.back());
            }
            worst = std::max(worst, std::fabs(evaluate(f(position), {}) - interpolate(f, at)));
        }
        CHECK(worst < 1e-13, "%dD, periodic axes 1, 3, 5, also outside the axes: largest difference %.1e", dim, worst);
    }
    // One axis is time; a value depends on where and when.
    const hjb::Field wind("wind", {{0, 10, 3}, {0, 2, 2}}, {0, 1, 2, 3, 4, 7});
    CHECK(s.at(wind({s.x, s.t}), 5, 0, 0, 0, 1) == 2.5, "table over place and time: %g", s.at(wind({s.x, s.t}), 5, 0, 0, 0, 1));
    CHECK(wind({s.x, s.t}).node()->dependence.time && wind({s.x, s.t}).node()->dependence.states == 1, "it depends on x and t");
    CHECK(wind({1, 1}).node()->dependence.fields && !(s.x + s.t).node()->dependence.fields, "and on a table");
    CHECK(!wind({1, 1}).isConstant(), "a value at a fixed place is no constant, because set() can change it");
    const Tape tape({wind({s.x, s.t})});
    const std::vector<double> other = {0, 0, 0, 0, 10, 10};
    const double* arrays[] = {other.data()};
    const double x = 10;
    Point at;
    at.x = &x;
    at.fields = arrays;
    double value;
    tape.evaluate(at, &value);
    CHECK(value == 10, "other values for the same formula: %g", value);
}

HJB_TEST(field_rejects) {
    using Axes = std::vector<hjb::Field::Axis>;
    const auto refused = [](const Axes& axes, std::vector<double> values, const char* part) {
        CHECK(rejects([&] { hjb::Field("f", axes, values); }, part), "%s", part);
    };
    refused({{0, 1, 3}}, {1, 2}, "has 2 values, its axes need 3");
    refused({{0, 1, 3}}, {1, 2, kNaN}, "values[2] is not finite");
    refused({{0, 1, 1}}, {1}, "at least two points");
    refused({{1, 0, 2}}, {1, 2}, "min < max");
    refused({{0, kNaN, 2}}, {1, 2}, "min < max");
    refused({}, {1}, "one to six axes");
    refused(Axes(7, {0, 1, 2}), std::vector<double>(128), "one to six axes");
    CHECK(rejects([] { hjb::Field("", {{0, 1, 2}}, {1, 2}); }, "name is empty"), "no name");
    const Symbols s;
    CHECK(rejects([&] { s.table({s.x}); }, "has 2 axes, got a position with 1"), "one coordinate for two axes");
}

// ---- derivatives -----------------------------------------------------------------

HJB_TEST(formula_derivatives) {
    const Symbols s;
    int compared = 0, wrong = 0, algebraic = 0, algebra_wrong = 0, undefined = 0;
    forRandomFormulas(4000, 3, 11, s, [&](const Expr& e, Random& r) {
        const Derivative d = derivative(e, s.x);
        Algebra algebra;
        const Algebra::Polynomial dp = algebra.derivative(algebra.polynomial(e), s.x);
        Expr from_algebra;
        bool has_formula = true;
        try { from_algebra = algebra.formula(dp); } catch (const std::logic_error&) { has_formula = false; }
        const double h = 1e-5;
        for (int i = 0; i < 5; ++i) {
            const double x = r(-3, 3), y = r(-3, 3), z = r(-3, 3), u = r(-1, 1), t = r(0, 2);
            const double m2 = s.at(e, x - 2 * h, y, z, u, t), m = s.at(e, x - h, y, z, u, t);
            const double p = s.at(e, x + h, y, z, u, t), p2 = s.at(e, x + 2 * h, y, z, u, t);
            const double slope = (p - m) / (2 * h), wide = (p2 - m2) / (4 * h);
            if (!std::isfinite(slope) || !std::isfinite(wide) || std::fabs(slope - wide) > 1e-6 * (1 + std::fabs(slope))) continue;   // near a kink or pole
            const double derived = s.at(d.value, x, y, z, u, t);
            if (std::isnan(derived)) { ++undefined; continue; }   // sqrt(max(0, x)) for negative x
            ++compared;
            wrong += !(std::fabs(derived - slope) < 1e-4 * (1 + std::fabs(slope)));
            if (!has_formula) continue;
            ++algebraic;
            algebra_wrong += !(std::fabs(s.at(from_algebra, x, y, z, u, t) - slope) < 1e-4 * (1 + std::fabs(slope)));
        }
    });
    CHECK(compared > 15000 && wrong == 0, "%d of %d derivatives differ from the difference quotient", wrong, compared);
    CHECK(undefined < 10, "%d undefined where the formula is not", undefined);
    CHECK(algebraic > 12000 && algebra_wrong == 0, "%d of %d of the algebra's", algebra_wrong, algebraic);

    CHECK(derivative(s.x * sin(s.x), s.x).smooth, "x sin(x) is smooth");
    CHECK(!derivative(hjb::abs(s.x), s.x).smooth && derivative(hjb::abs(s.x), s.x).continuous, "|x| has a kink");
    CHECK(!derivative(hjb::min(s.x, s.y), s.x).smooth && !derivative(hjb::max(s.x, s.y), s.x).smooth, "min and max as well");
    CHECK(!derivative(select(s.x < 0, 1, 2), s.x).continuous, "select(x < 0, 1, 2) jumps");
    CHECK(derivative(select(s.y < 0, s.x, 2), s.x).smooth, "but not along another axis");
    CHECK(!derivative(atan2(s.y, s.x), s.x).continuous, "atan2 jumps");
    const Derivative slope = derivative(s.table({s.x, 2 * s.y}), s.y);
    CHECK(!slope.smooth && slope.value.node()->dependence.states == 3, "%s", slope.value.text().c_str());
    CHECK(rejects([&] { derivative(slope.value, s.x); }, "no second derivative"), "a table has one derivative");
}

/// If the derivative along a shift of x and y vanishes, the formula may not change with
/// the shift. A step is the trap: its derivative is 0 almost everywhere.
HJB_TEST(algebra_zero_derivative_means_invariant) {
    const Symbols s;
    int invariant = 0, broken = 0;
    const auto unchanged = [&](const Expr& e) {
        Algebra algebra;
        const Algebra::Polynomial p = algebra.polynomial(e);
        return Algebra::add(algebra.derivative(p, s.x), algebra.derivative(p, s.y)).empty();
    };
    forRandomFormulas(20000, 3, 12, s, [&](const Expr& e, Random& r) {
        if ((e.node()->dependence.states & 3) == 0 || !unchanged(e)) return;
        ++invariant;
        for (int i = 0; i < 20; ++i) {
            const double x = r(-3, 3), y = r(-3, 3), z = r(-3, 3), u = r(-1, 1), t = r(0, 2), shift = r(-3, 3);
            const double a = s.at(e, x, y, z, u, t), b = s.at(e, x + shift, y + shift, z, u, t);
            broken += std::isfinite(a) && std::isfinite(b) && std::fabs(a - b) > 1e-6 * (1 + std::fabs(a));
        }
    });
    CHECK(invariant > 100 && broken == 0, "%d random formulas do not change with x and y together, %d wrongly", invariant, broken);
    CHECK(!unchanged(select(s.x > 0, 2, 1)), "a step at x = 0");
    CHECK(unchanged(select(s.x > s.y, 2, 1)), "a step at x = y");
    CHECK(!unchanged(atan2(s.x - s.y + s.x, s.x)), "atan2 of something that changes");
    CHECK(!unchanged(atan2(2 * s.x, s.x)), "atan2(2 x, x), which jumps at x = 0");
    CHECK(!unchanged(s.x / sqrt(2 * pow(s.x, 2))), "x / sqrt(2 x^2), which is the sign of x");
    CHECK(unchanged((s.x - s.y) / hypot(s.x - s.y, s.z)), "a direction that depends on x - y");
    CHECK(unchanged(s.table({s.x - s.y, s.z}) * hjb::max(s.x, s.y) - s.y * s.table({s.x - s.y, s.z})), "T(x - y) max(x, y) - T(x - y) y");
    CHECK(!unchanged(s.table({s.x, s.y})), "a table of x and y");
    Expr smallest = s.x, largest = s.x;
    for (int i = 1; i < 8; ++i) {
        smallest = hjb::min(smallest, s.y * i);
        largest = hjb::max(largest, s.y * i);
    }
    CHECK(!unchanged(largest - smallest), "max - min of the same eight terms");
    Algebra algebra;
    const Algebra::Polynomial size = algebra.polynomial(hjb::abs(s.x));
    CHECK(Algebra::add(algebra.multiply(algebra.polynomial(s.x), algebra.derivative(size, s.x)), size, -1).empty(), "x d|x|/dx = |x|: a kink is no jump");
    Expr a, b;
    for (int i = 0; i < 70; ++i) {
        a += pow(s.x, i % 9) * pow(s.z, i / 9);
        b += pow(s.u, i % 9) * pow(s.z, i / 9);
    }
    CHECK(!unchanged(select(s.x < 0, a, 0) * b), "a jump in a product of 4900 terms");
}

HJB_TEST(formula_substitution) {
    const Symbols s;
    const Expr e = s.table({s.x, s.z}) + s.x * cos(s.y) - select(s.x < s.y, s.x, 1);
    const Expr swapped = substitute(e, {{s.x.node().get(), s.y}, {s.y.node().get(), s.x + 1}});
    Random r(2);
    double worst = 0;
    for (int i = 0; i < 1000; ++i) {
        const double x = r(-3, 3), y = r(-3, 3), z = r(-3, 3);
        worst = std::max(worst, std::fabs(s.at(swapped, x, y, z) - s.at(e, y, x + 1, z)));
    }
    CHECK(worst < 1e-14, "all symbols at once: largest difference %.1e", worst);
}

// ---- ranges ----------------------------------------------------------------------

HJB_TEST(formula_range_encloses_samples) {
    const Symbols s;
    long samples = 0, outside = 0, undefined = 0;
    forRandomFormulas(10000, 4, 21, s, [&](const Expr& e, Random& r) {
        Range x[3];
        for (Range& v : x) {
            const double lo = r(-3, 3);
            v = Range(lo, lo + (r.below(3) ? r(0, 3) : 0));   // also single points
        }
        const Range u(-0.5, 0.25);
        Box box;
        box.x = x;
        box.w = &u;
        box.t = Range(0.5, 1.5);
        const Range enclosure = range(e, box);
        const auto pick = [&](const Range& v) { const int c = r.below(6); return c == 0 ? v.lo : c == 1 ? v.hi : r(v.lo, v.hi); };
        for (int i = 0; i < 15; ++i) {
            const double value = s.at(e, pick(x[0]), pick(x[1]), pick(x[2]), pick(u), pick(box.t));
            ++samples;
            if (std::isfinite(value)) outside += value < enclosure.lo || value > enclosure.hi;
            else undefined += enclosure.finite;
        }
    });
    CHECK(samples > 100000 && outside == 0, "%ld of %ld samples outside the range", outside, samples);
    CHECK(undefined == 0, "%ld undefined samples in a range that is said to be finite", undefined);
}

/// The exact result of an operation lies in the range, also if the rounded one does not
/// equal it. long double stands for the exact result.
HJB_TEST(formula_range_is_rounded_outwards) {
    const Symbols s;
    const hjb::Field flat("flat", {{0, 1, 3}, {0, 1, 4}}, std::vector<double>(12, 0.1));
    Random r(8);
    int outside = 0, exact = 0;
    for (int i = 0; i < 2000; ++i) {
        const long double x = r(0.5, 3), y = r(0.5, 3);
        const Range box_x[3] = {double(x), double(y), 0.0};
        Box box;
        box.x = box_x;
        const std::pair<Expr, long double> cases[] = {
            {s.x + s.y, x + y}, {s.x - s.y, x - y}, {-s.x * s.y, -x * y}, {s.x / s.y, x / y}, {pow(s.x, 3), x * x * x},
            {pow(s.x, -1), 1 / x}, {sqrt(s.x), std::sqrt(x)}, {sin(s.x), std::sin(x)}, {cos(s.x), std::cos(x)},
            {tan(s.x * 0.25), std::tan(x / 4)}, {exp(s.x), std::exp(x)}, {log(s.x), std::log(x)}, {atan2(s.x, s.y), std::atan2(x, y)}};
        for (const auto& c : cases) {
            const Range v = range(c.first, box);
            outside += v.lo > c.second || v.hi < c.second;
        }
        const Range table = range(flat({s.x / 3, s.y / 3}), box);
        const double value = s.at(flat({s.x / 3, s.y / 3}), double(x), double(y));
        outside += value < table.lo || value > table.hi;
        const Range whole = range(s.x + 1, Box{std::vector<Range>{Range(i), 0.0, 0.0}.data(), {}, nullptr, nullptr, nullptr});
        exact += whole.lo == i + 1 && whole.hi == i + 1;
    }
    CHECK(outside == 0, "%d results outside", outside);
    CHECK(exact == 2000, "an exact sum stays exact");
}

HJB_TEST(formula_range_is_tight) {
    const Symbols s;
    const Range x[3] = {{-1, 2}, {0.5, 1}, {-0.5, 0.5}};
    Box box;
    box.x = x;
    const auto spans = [&](const Expr& e, double lo, double hi, bool finite = true) {
        const Range r = range(e, box);
        const auto close = [](double a, double b) { return a == b || std::fabs(a - b) < 1e-9; };
        CHECK(close(r.lo, lo) && close(r.hi, hi) && r.finite == finite, "%s in [%g, %g]%s", e.text().c_str(), r.lo, r.hi, r.finite ? "" : ", not everywhere finite");
    };
    const double inf = hjb::kInfinity;
    spans(pow(s.x, 2), 0, 4);
    spans(pow(s.x, 3), -1, 8);
    spans(pow(s.y, -2), 1, 4);
    spans(pow(s.x, -1), -inf, inf, false);
    spans(hypot(s.x, s.y), 0.5, std::sqrt(5));
    spans(hypot(s.x, s.z), 0, std::sqrt(4.25));   // round-off must not make the root undefined
    spans(sqrt(s.x), 0, std::sqrt(2), false);
    spans(s.y / s.x, -inf, inf, false);
    spans(s.y / pow(s.x, 2), 0.125, inf, false);   // a divisor that can be 0 but has one sign
    spans(s.y / -hjb::abs(s.x), -inf, -0.25, false);
    spans(-s.y / pow(s.x, 2), -inf, -0.125, false);
    spans(s.z / pow(s.x, 2), -inf, inf, false);
    spans(pow(s.x, -2), 0.25, inf, false);
    spans((s.x + s.z) * (s.z + s.x), 0, 6.25);   // the same factor twice
    spans(-0.5 * s.x * s.x, -2, 0);              // also in (-0.5 * x) * x
    for (const Expr& e : {s.x * s.y * s.x, s.y * s.x * s.x, s.x * (s.y * s.x), s.x * (s.x * s.y)}) spans(e, 0, 4);
    spans(s.x * s.x * s.x, -4, 8);
    spans(select(s.y > 0, 1 / s.y, 1 / s.x), 1, 2);
    spans(cos(s.z), std::cos(0.5), 1);
    spans(sin(s.x), std::sin(-1), 1);
    spans(sin(s.x * 10), -1, 1);
    spans(atan2(s.z, s.y), std::atan2(-0.5, 0.5), std::atan2(0.5, 0.5));
    spans(atan2(s.z, s.x), -M_PI, M_PI);
    spans(tan(s.y), std::tan(0.5), std::tan(1));
    spans(tan(s.x), -inf, inf, false);
    spans(log(s.y), std::log(0.5), 0);
    spans(log(s.z), -inf, std::log(0.5), false);
    spans(exp(1000 * s.x), 0, inf, false);
    const hjb::Field f("f", {{0, 4, 5}}, {0, 1, 5, -3, 9});
    spans(f({s.y}), 0.5, 1);      // a part of a cell
    spans(f({s.x}), 0, 5);        // up to 2, a point of the table
    spans(make(Op::Slope, {s.z + 5}, 0, f.data()), 0, 0);
    spans(make(Op::Slope, {s.z + 3.7}, 0, f.data()), 0, 12);
    spans(make(Op::Slope, {0.8 * s.z + 1.5}, 0, f.data()), 4, 4);
    spans(f({exp(1500 * s.y)}), -inf, inf, false);   // at infinity
    const hjb::Field narrow("narrow", {{0, 1e-10, 3, true}}, {1, 2, 3});
    spans(narrow({1e300 * s.y}), -inf, inf, false);
    spans(narrow({1e300 * s.z}), -inf, inf, false);
    spans(sin(1e300 * s.y), -1, 1);
    CHECK(std::isnan(s.at(narrow({s.x}), 1e300)), "a position that overflows in units of the table");
}

/// Next to a pole or a grid point of a table, round-off decides on which side a value is.
HJB_TEST(formula_range_at_limits) {
    const Symbols s;
    const hjb::Field ring("ring", {{0.1, 0.8, 7, true}}, {1, -2, 3, -4, 5, -6, 7});
    const Expr slope = make(Op::Slope, {s.x}, 0, ring.data());
    int outside = 0, missed = 0;
    for (int i = -3000; i < 3000; ++i) {
        const long double pole = M_PIl / 2 + i * M_PIl;
        const double nearest = double(pole), point = 0.1 + i * 0.1;
        const Range around(nearest < pole ? nearest : std::nextafter(nearest, -1e9), nearest < pole ? std::nextafter(nearest, 1e9) : nearest);
        const Range at(point);
        Box box;
        box.x = &around;
        missed += range(tan(s.x), box).finite;
        box.x = &at;
        for (const Expr& e : {ring({s.x}), slope}) {
            const Range r = range(e, box);
            outside += s.at(e, point) < r.lo || s.at(e, point) > r.hi;
        }
    }
    CHECK(missed == 0, "%d of 6000 poles of tan(x) are missed", missed);
    CHECK(outside == 0, "%d values at grid points of a periodic table are outside", outside);
}

/// Solver::set() replaces the values of parameters and tables.
HJB_TEST(formula_with_other_values) {
    const Symbols s;
    const hjb::Field one("one", {{0, 1, 2}}, {1, 1}), two("two", {{0, 1, 2}}, {2, 2});
    const Tape tape({s.k * one({s.x}) + two({s.x})}, {two.data()});
    CHECK(tape.fields().size() == 2 && tape.fields()[0] == two.data(), "the tables that were given come first");
    const double x = 0.5, k = 10, high[] = {30, 30}, low[] = {4, 4};
    const double* arrays[] = {high, low};
    const Range box_x(0, 1);
    Point at;
    Box box;
    at.x = &x;
    box.x = &box_x;
    const auto are = [&](double expected, const char* what) {
        double value;
        Range r;
        tape.evaluate(at, &value);
        tape.range(box, &r);
        CHECK(near(value, expected, 1e-14) && near(r.lo, expected, 1e-12) && near(r.hi, expected, 1e-12), "%s: %g in [%g, %g]", what, value, r.lo, r.hi);
    };
    are(2.7, "their own values");
    at.parameters = box.parameters = &k;
    are(12, "k = 10");
    at.fields = box.fields = arrays;
    are(70, "and other tables");
}

// ---- algebra ---------------------------------------------------------------------

HJB_TEST(algebra_finds_equal_formulas) {
    const Symbols s;
    const Expr wind = s.table({s.x, s.y});
    const auto equal = [&](const Expr& a, const Expr& b) { CHECK(same(a, b), "%s = %s", a.text().c_str(), b.text().c_str()); };
    equal((wind + s.x) - (s.y + wind), s.x - s.y);
    equal(pow(sin(s.x), 2) + pow(cos(s.x), 2), 1);
    equal(sin(s.x - s.y), sin(s.x) * cos(s.y) - cos(s.x) * sin(s.y));
    equal(cos(2 * s.x + s.y), (1 - 2 * pow(sin(s.x), 2)) * cos(s.y) - 2 * sin(s.x) * cos(s.x) * sin(s.y));
    equal(sin(s.x + M_PI / 2), cos(s.x));
    equal(sin(s.x + 2 * M_PI), sin(s.x));
    equal(tan(s.x) * cos(s.x), sin(s.x));
    equal(pow(s.x * cos(s.z) + s.y * sin(s.z), 2) + pow(s.y * cos(s.z) - s.x * sin(s.z), 2), pow(s.x, 2) + pow(s.y, 2));
    equal(hypot(2 * s.x, 2 * s.y), 2 * hypot(s.x, s.y));
    equal(pow(sqrt(s.x + s.y), 2) * sqrt(s.x + s.y), (s.x + s.y) * sqrt(s.y + s.x));
    equal(s.x / (2 * s.y) * s.y, 0.5 * s.x);
    equal((s.x + s.y) / (2 * s.y + 2 * s.x), 0.5);
    equal(hjb::abs(-2 * s.x), 2 * hjb::abs(s.x));
    equal(hjb::abs(s.x) * hjb::abs(s.x), pow(s.x, 2));
    equal(hjb::max(s.x, s.y), hjb::max(s.y, s.x));
    equal(hjb::max(s.x, s.y) + hjb::min(s.x, s.y), s.x + s.y);
    equal(hjb::max(s.x + wind, s.y + wind) - wind, hjb::max(s.x, s.y));
    equal(select(s.x < s.y, wind + s.u, wind) - wind, select(s.y <= s.x, 0, s.u));
    equal(sin(select(s.x < s.y, s.z, s.u)), select(s.x < s.y, sin(s.z), sin(s.u)));
    equal(s.table({s.x - s.y + s.y, s.z * 0.1 * 3}), s.table({s.x, 0.3 * s.z}));
    equal(exp(s.x + s.y) - exp(s.y + s.x), 0);
    equal(sin(atan2(sin(s.x), cos(s.x)) - s.y), sin(s.x - s.y));
    equal(hypot(s.x, s.y) * cos(atan2(s.y, s.x) - s.z), s.x * cos(s.z) + s.y * sin(s.z));
    equal(pow(s.x, 40) * pow(s.x, 40) / pow(s.x, 60), pow(s.x, 20));
    equal(1e-165 / pow(1e-55 * s.x, 3), pow(s.x, -3));
    equal(1 / cos(s.x + 2 * M_PI - 1e-7), 1 / cos(s.x - 1e-7));
    equal(pow(sin(s.x + 1e-7), 2) + pow(cos(s.x + 1e-7), 2), 1);
    equal(pow((1 + 1e-6) * s.x - s.x, 2), 1e-12 * pow(s.x, 2));
    equal(1 / (1 / (s.x + s.y)), s.x + s.y);
    equal(exp(log(s.x)), s.x);
    equal(exp(2 * log(s.x) - log(0.5) + s.y), 2 * pow(s.x, 2) * exp(s.y));
    equal(exp(s.x - s.y) * exp(s.y - s.x), 1);
    equal(log(3 * exp(s.x + s.y)), s.x + s.y + std::log(3.0));
    equal(log(1 / exp(s.x)), -s.x);
    equal(sqrt(pow(s.x + s.y, 2) - 2 * s.x * s.y - pow(s.y, 2)), hjb::abs(s.x));
    equal(sqrt(4 * exp(2 * s.x)), 2 * exp(s.x));
    equal(hjb::abs(hypot(s.x, s.y)), hypot(s.x, s.y));
    equal(select(sqrt(s.x) + pow(s.y, 2) < 0, s.x, s.z), s.z);
    const Expr six = s.x + s.y + s.z + s.u + s.t + s.x * s.y;
    for (const Expr& angle : {six, six + s.y * s.z}) equal(sin(angle + M_PI / 2), cos(angle));
    for (const Expr& sum : {six, six + s.y * s.z}) equal(exp(sum) * exp(1 - sum), std::exp(1.0));
    equal(exp(s.x - 1000) * exp(1000 - s.x), 1);             // exp(1000) alone is no number
    CHECK(near(s.at(Algebra().simplify(exp(s.x - 1000) + s.y - s.y), 999), std::exp(-1.0), 1e-12), "exp(x - 1000) has a value");
}

/// Fractions are only equal after a multiplication by their divisors.
HJB_TEST(algebra_fractions) {
    const Symbols s;
    const auto vanishes = [](const Expr& e) {
        Algebra algebra;
        return algebra.vanishes(algebra.polynomial(e));
    };
    const Expr sum = s.x + s.y, r = hypot(s.x, s.y);
    for (const Expr& e : {s.x / sum + s.y / sum - 1, 1 / s.x - 1 / sum - s.y / (s.x * sum), pow(s.x / r, 2) + pow(s.y / r, 2) - 1,
                          1 / cos(s.z) - cos(s.z) - sin(s.z) * tan(s.z), 1 / (1 + 1 / sum) - sum / (1 + sum), s.x / r - s.x * r / pow(r, 2)})
        CHECK(vanishes(e), "%s = 0", e.text().c_str());
    for (const Expr& e : {s.x / sum + s.y / sum - 1.001, 1 / s.x - 1 / sum, s.x / r - s.y / r, 1 / (1 + 1 / sum) - sum})
        CHECK(!vanishes(e), "%s is not 0", e.text().c_str());
}

HJB_TEST(algebra_signs) {
    const Symbols s;
    const auto neverNegative = [](const Expr& e) {
        Algebra algebra;
        return algebra.neverNegative(algebra.polynomial(e));
    };
    for (const Expr& e : {hypot(s.x, s.y), pow(s.x, 2) + 3 * exp(s.y), hjb::abs(s.x - s.y), hjb::max(s.x, 0), 2 * hjb::abs(s.x) * hjb::abs(s.x),
                          sqrt(s.x) / sqrt(s.y), 1 / (1 + pow(s.x, 2)), pow(s.x, -2), select(s.x < 0, 1, s.x)})
        CHECK(neverNegative(e), "%s >= 0", e.text().c_str());
    for (const Expr& e : {s.x, -hypot(s.x, s.y), pow(s.x, 2) - 1e-9, hjb::min(s.x, 0), hypot(s.x, s.y) - s.x, 1 / (s.x + pow(s.y, 2)), select(s.x < 0, s.x, 1),
                          sqrt(s.x) * s.y, s.table({s.x, s.y})})
        CHECK(!neverNegative(e), "%s can be negative", e.text().c_str());
    Algebra algebra;
    algebra.assumeNotNegative(s.x);
    CHECK(Algebra::add(algebra.polynomial(hjb::abs(s.x) + hjb::abs(s.y)), algebra.polynomial(s.x + hjb::abs(s.y)), -1).empty(), "|x| = x if x >= 0 is given");
}

HJB_TEST(algebra_positive) {
    const Symbols s;
    const auto positive = [](const Expr& e) {
        Algebra algebra;
        return algebra.positive(algebra.polynomial(e));
    };
    for (const Expr& e : {exp(s.x), pow(s.x, 2) + 0.1, pow(s.x, 2) + exp(s.y), 1 / hypot(s.x, s.y), sqrt(pow(s.x, 2) + 1), exp(s.x) * sqrt(1 + pow(s.y, 2)) + hypot(s.x, s.y)})
        CHECK(positive(e), "%s > 0", e.text().c_str());
    for (const Expr& e : {Expr(0.0), pow(s.x, 2), hypot(s.x, s.y), exp(s.x) * pow(s.y, 2), exp(s.x) - 1, -exp(s.x), hjb::abs(s.x - 1), 1 - pow(s.x, 2), sqrt(s.x)})
        CHECK(!positive(e), "%s can be 0", e.text().c_str());
}

HJB_TEST(algebra_dependence) {
    const Symbols s;
    const Expr wind = s.table({s.x, s.t});
    const auto dependsOn = [&](const Expr& e, std::uint64_t states, bool time, bool fields) {
        Algebra algebra;
        const Dependence d = algebra.dependence(algebra.polynomial(e));
        CHECK(d.states == states && d.time == time && d.fields == fields && !d.inputs && !d.parameters, "%s", e.text().c_str());
    };
    dependsOn(sqrt(wind + 9) * s.z, 5, true, true);
    dependsOn((wind + s.y) - (wind + s.z), 6, false, false);
    dependsOn(select(wind + s.y < wind + s.z, 1, s.k - s.k), 6, false, false);
}

/// A coefficient that is dropped takes its term with it.
HJB_TEST(algebra_coefficients) {
    const Symbols s;
    Algebra algebra;
    const Algebra::Polynomial small = algebra.polynomial(pow(1.01 * s.x - s.x, 6));
    CHECK(small.size() == 1 && near(small.begin()->second.value, 1e-12, 1e-12), "(0.01 x)^6 is not round-off");
    CHECK(rejects([&] { algebra.polynomial(pow(1e10 * s.x, 32)); }, "choose other units"), "1e320 x^32");
    CHECK(rejects([&] { algebra.polynomial(pow(1e-11 * s.x, 32)); }, "choose other units"), "1e-352 x^32");
    const Expr large = 0.8e308 * s.x;
    CHECK(rejects([&] { algebra.polynomial(large + large + large); }, "choose other units"), "2.4e308 x");
    Expr tower = s.x;
    for (int i = 0; i < 4; ++i) tower = pow(tower, 64);
    CHECK(rejects([&] { algebra.polynomial(tower); }, "a power is too large"), "x^(64^4)");
}

HJB_TEST(algebra_keeps_different_formulas_apart) {
    const Symbols s;
    const hjb::Field copy("table", s.table.axes(), s.table.values());
    const auto differ = [&](const Expr& a, const Expr& b) { CHECK(!same(a, b), "%s is not %s", a.text().c_str(), b.text().c_str()); };
    differ(s.x, s.x * (1 + 1e-9));
    differ(s.x, s.y);
    differ(s.x, s.u);     // a state and an input with the same number
    differ(s.k, 0.7);     // set() can change a parameter
    differ(s.x, sin(s.x));
    differ(sin(s.x), cos(s.x));
    differ(hjb::abs(s.x), s.x);
    differ(sqrt(pow(s.x, 2)), s.x);
    differ(select(s.x < s.y, 1, 0), select(s.x <= s.y, 1, 0));
    differ(select(s.x < 0, 1, 0), select(s.x < 1e-13, 1, 0));
    differ(s.table({s.x, s.y}), s.table({s.y, s.x}));
    differ(s.table({s.x, s.y}), copy({s.x, s.y}));   // set() can change one of them
    differ(derivative(s.table({s.x, s.y}), s.x).value, derivative(s.table({s.x, s.y}), s.y).value);
    differ(s.x + 1e-3, s.x);
    differ(sqrt(-4 * pow(s.x, 2)), 2 * hjb::abs(s.x));       // undefined
    differ(log(-exp(s.x)), s.x);
    differ(log(-exp(s.x)), log(exp(s.x)));
    const Expr many = hjb::abs(s.x) + hjb::abs(s.y) + hjb::abs(s.z) + hjb::abs(s.u);   // conditions
    differ(select(many < 1, 1, 0), select(many <= 1, 1, 0));
}

/// The algebra rewrites formulas; their values must stay.
HJB_TEST(algebra_keeps_values) {
    const Symbols s;
    long compared = 0, wrong = 0, simplified_wrong = 0, undefined = 0;
    Random round(32);
    forRandomFormulas(10000, 3, 31, s, [&](const Expr& e, Random& r) {
        Algebra algebra;
        const Expr expanded = algebra.formula(algebra.polynomial(e)), simple = algebra.simplify(e);
        for (int i = 0; i < 10; ++i) {
            const double x = r(-3, 3), y = r(-3, 3), z = r(-3, 3), u = r(-1, 1), t = r(0, 2);
            const double value = s.at(e, x, y, z, u, t), room = 1e-7 * (1 + std::fabs(value));
            if (!std::isfinite(value) || std::fabs(value) > 1e5) continue;
            ++compared;
            wrong += !(std::fabs(s.at(expanded, x, y, z, u, t) - value) <= room);
            simplified_wrong += !(std::fabs(s.at(simple, x, y, z, u, t) - value) <= room);
        }
        for (int i = 0; i < 20; ++i) {   // at round numbers, where something may be 0
            double v[5];
            for (double& c : v) c = round.below(5) - 2;
            undefined += std::isfinite(s.at(e, v[0], v[1], v[2], v[3], v[4])) && std::isnan(s.at(simple, v[0], v[1], v[2], v[3], v[4]));
        }
    });
    CHECK(compared > 90000 && wrong == 0, "%ld of %ld values differ after expansion", wrong, compared);
    CHECK(simplified_wrong == 0, "%ld of %ld after simplification", simplified_wrong, compared);
    CHECK(undefined == 0, "%ld values are only undefined after simplification", undefined);
}

HJB_TEST(algebra_simplifies) {
    const Symbols s;
    const Expr wind = s.table({s.x, s.y});
    const auto becomes = [&](const Expr& e, const std::string& text) {
        const std::string simple = Algebra().simplify(e).text();
        CHECK(simple == text, "%s -> %s", e.text().c_str(), simple.c_str());
    };
    becomes((3 * cos(s.x) + wind) - (4 * cos(s.y) + wind), "3 * cos(x) - 4 * cos(y)");
    becomes(s.x * hjb::abs(s.x) + wind - wind, "x * abs(x)");                 // the rest stays as written
    becomes((1 + s.x * (2 + s.x * 3)) + 0 * s.y, "1 + x * (2 + 3 * x)");      // also Horner's form
    becomes(pow(sin(s.x), 2) + pow(cos(s.x), 2), "1");
    becomes(0.5 * (s.k + s.k), "k");
    becomes(select(s.x > 0, 1 / s.x, s.y) + wind - wind, "select(0 < x, 1 / x, y)");
    // What cancels goes, and the rest is not multiplied out.
    const Expr d = s.x - s.y;
    becomes(pow(d * cos(s.z), 2) + pow(d * sin(s.z), 2), "(x - y)^2");
    becomes(s.k * (wind + s.x) - s.k * (wind + s.y), "k * x - k * y");
    becomes(pow((wind + s.x) - (wind + s.y), 2) * s.k, "(x - y)^2 * k");
    becomes(s.x / s.y * s.y, "x");
    becomes(select(41 <= s.z, wind, wind + 5) - wind, "select(41 <= z, 0, 5)");
    becomes(select(3 * s.x + s.u - s.u < 1, 1, 2), "select(3 * x < 1, 1, 2)");
    becomes(select(0.1 * s.x + 0.2 * s.x < 3, 0.5 * s.x + 0.25 * s.x, 2), "select(0.1 * x + 0.2 * x < 3, 0.75 * x, 2)");
    becomes(0.1 * (s.x + s.y + s.z), "0.1 * (x + y + z)");
    becomes(1 / s.x - 1 / s.x + s.x, "x");
    becomes(s.x * sin(s.y) / pow(s.x, 2), "sin(y) / x");      // undefined at the same places as before
    becomes(s.x * s.y / (s.y * s.z * s.x) * s.y, "y / z");
    becomes(s.x * s.y / (s.x * pow(s.y + s.z, 2)) * (s.y + s.z), "x * y / (x * (y + z)^2) * (y + z)");   // no product
    becomes(-2 * s.x * (1 / s.y) / 2 * s.z, "-x / y * z");
    becomes(exp(-s.x) + s.y - s.y, "exp(-x)");   // 1 / exp(x) would overflow
    const auto expanded = [](const Expr& e, const std::string& text) {
        Algebra algebra;
        const std::string got = algebra.formula(algebra.polynomial(e)).text();
        CHECK(got == text, "%s = %s", e.text().c_str(), got.c_str());
    };
    // The two sides of a condition stay, because a grid point can lie on the limit.
    expanded(select(s.x >= 41, s.y, s.y + 5), "select(41 <= x, y, y + 5)");
    expanded(select(wind + s.x > 41 + wind, 1, 0) * d, "select(41 - x < 0, x - y, 0)");
    expanded(s.z / select(s.x < 0, s.y, 0), "z / select(x < 0, y, 0)");
    expanded(sqrt(pow(d, 2) + 1) * (s.x + 1), "x * sqrt((x - y)^2 + 1) + sqrt((x - y)^2 + 1)");
    // Products with more terms than the algebra multiplies out.
    Expr a = s.x, b = s.y;
    for (int i = 1; i < 70; ++i) {
        a += pow(s.x, i % 9) * pow(s.y, i / 9);
        b += pow(s.z, i % 9) * pow(s.y, i / 9);
    }
    CHECK(same(a * b + s.x, s.x + b * a), "the product of two sums of 70 terms");
    CHECK(!same(a * b, a * a), "is not another one");
    Expr c;
    for (int i = 0; i < 70; ++i) c += s.table({s.x, i * s.y});
    CHECK(same(pow(c, 5) * s.x, s.x * pow(c, 5)), "a product that would have 16 million terms");
    CHECK(rejects([&] { Algebra().simplify(s.x / ((s.x + s.y) - (s.y + s.x))); }, "always zero"), "a division by x - x");
    const Expr place = s.table({s.x / (s.k * s.x), 0.5});   // depends on k, as 1 / k does
    const Expr straight = s.x * s.y * tan(atan2(3, s.y));    // 3 x, also if y = 0 is tried
    for (const Expr& e : {place, straight})
        CHECK(near(s.at(Algebra().simplify(e), 2, 0.4), s.at(e, 2, 0.4), 1e-14), "%s -> %s", e.text().c_str(), Algebra().simplify(e).text().c_str());
    // Written with y / r and x / r, these would be undefined at x = y = 0.
    for (const Expr& e : {sin(atan2(s.y, s.x)), -cos(atan2(s.y, s.x)) * exp(-hypot(s.x, s.y)),
                          s.k * (sin(atan2(s.y, s.x)) + wind) - s.k * wind})
        CHECK(std::isfinite(s.at(Algebra().simplify(e), 0, 0)), "%s -> %s", e.text().c_str(), Algebra().simplify(e).text().c_str());
    // The root of y is undefined in places where the one of y + z is not.
    const Expr root = s.y * sqrt(s.y + s.z) / sqrt(s.y + s.z);
    for (const Expr& e : {root, pow(sqrt(s.y + s.z), 2) - s.z + 1 / s.y})
        CHECK(s.at(Algebra().simplify(e), 0, -1, 1.5) == s.at(e, 0, -1, 1.5), "%s -> %s", e.text().c_str(), Algebra().simplify(e).text().c_str());
}

HJB_TEST(tape_has_no_repetitions) {
    const Symbols s;
    const Tape tape({sin(s.x) * s.y + 1, sin(s.x) * s.y + 2, s.y * sin(s.x) + 1});
    CHECK(tape.results()[0] == tape.results()[2], "x y and y x are one entry");
    CHECK(tape.entries().size() == 8, "%zu entries: x, sin, y, *, 1, +, 2, +", tape.entries().size());
}
