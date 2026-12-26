// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Mirror AI, Corp.

// Formulas, tables and models have the values that they stand for, and bad input is refused
// with a message that says what is wrong. Nothing here needs a GPU.

#include "systems.hpp"

#include <functional>
#include <type_traits>

using namespace test;
using hjb::Field;

// A comparison has no value while a formula is written, so `if (x > 0)` must not compile.
static_assert(!std::is_constructible<bool, hjb::Condition>::value, "a comparison of formulas is not a bool");
static_assert(!std::is_convertible<hjb::Condition, bool>::value, "a comparison of formulas is not a bool");

namespace {

constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();
constexpr double kInf = std::numeric_limits<double>::infinity();

/// The value of a formula of two states, computed by the library.
template <typename Fn>
double valueOf(Fn&& formula, double a, double b, double t = 0) {
    Model m;
    const Expr x = m.state("x"), y = m.state("y");
    m.rate(x, formula(x, y, m));
    m.rate(y, 0.0);
    return m.rates({a, b}, {}, t)[0];
}

/// A model with the rate x' = formula(x, u, v, d) and y' = 0 passes check() or is refused with a
/// message that contains `part`.
template <typename Fn>
bool rateRefused(Fn&& formula, const std::string& part) {
    return rejects([&] {
        Model m;
        const Expr x = m.state("x"), y = m.state("y");
        const Expr u = m.control("steer", Interval{-1, 1}), v = m.control("push", Interval{-1, 1}), d = m.disturbance("gust", Interval{-1, 1});
        m.rate(x, formula(x, u, v, d));
        m.rate(y, 0.0);
        m.check();
    }, part);
}

} // namespace

HJB_TEST(formulas_have_their_values) {
    Random random(1);
    double worst = 0;
    for (int k = 0; k < 200; ++k) {
        const double a = random(-3, 3), b = random(-3, 3), t = random(0, 2);
        const auto compare = [&](double value, double exact) { keepLargest(worst, std::fabs(value - exact) / (1 + std::fabs(exact))); };
        compare(valueOf([](Expr x, Expr y, Model&) { return -x * y + x / (y * y + 1) - 2 * (x - 3); }, a, b), -a * b + a / (b * b + 1) - 2 * (a - 3));
        compare(valueOf([](Expr x, Expr y, Model&) { return sin(x) * cos(y) + tan(x / 4) + atan2(y, x) + exp(x / 2) + log(y * y + 0.1) + sqrt(abs(x)); }, a, b),
                std::sin(a) * std::cos(b) + std::tan(a / 4) + std::atan2(b, a) + std::exp(a / 2) + std::log(b * b + 0.1) + std::sqrt(std::fabs(a)));
        compare(valueOf([](Expr x, Expr y, Model&) { return pow(x, 3) - pow(y, 2) + min(x, y) * max(x, 0.5) + hypot(x, y) + hypot(x, y, 2) + fabs(y); }, a, b),
                a * a * a - b * b + std::fmin(a, b) * std::fmax(a, 0.5) + std::hypot(a, b) + std::sqrt(a * a + b * b + 4) + std::fabs(b));
        compare(valueOf([](Expr x, Expr y, Model& m) { return select(x < y, x, 2 * y) + select(x >= 1, m.time(), y); }, a, b, t),
                (a < b ? a : 2 * b) + (a >= 1 ? t : b));
        compare(valueOf([](Expr x, Expr y, Model&) { Expr e = x; e += y; e *= 2; e -= x * y; e /= 3; return e; }, a, b), ((a + b) * 2 - a * b) / 3);
    }
    CHECK(worst < 1e-12, "largest relative error %.1e", worst);
    CHECK(valueOf([](Expr x, Expr, Model&) { return select(x < 1, 5.0, 6.0) + 10 * select(x <= 1, 5.0, 6.0); }, 1.0, 0) == 56, "< and <= differ at equality");
    const Expr three = Expr(1.0) + 2.0;
    CHECK(three.isConstant() && three.constant() == 3, "numbers are folded");
    Model m;
    const Expr speed = m.state("speed");
    CHECK(!speed.isConstant() && throws<std::logic_error>([&] { speed.constant(); }), "a state is no number");
    CHECK((speed * 2 + 1).text().find("speed") != std::string::npos, "text() names the state: %s", (speed * 2 + 1).text().c_str());
}

// Linear between the points, the end value beyond them, periodic axes wrap, and the last axis
// runs fastest.
HJB_TEST(tables_are_interpolated) {
    const Field f("map", {{0, 2, 3}, {10, 11, 2}}, {0, 1, 10, 11, 20, 21});   // 10 x + (y - 10)
    const auto at = [&](double a, double b) { return valueOf([&](Expr x, Expr y, Model&) { return f({x, y}); }, a, b); };
    CHECK(std::fabs(at(0.5, 10.25) - 5.25) < 1e-12 && std::fabs(at(2, 11) - 21) < 1e-12, "%.3f, %.3f (exact 5.25, 21)", at(0.5, 10.25), at(2, 11));
    CHECK(std::fabs(at(-5, 10) - 0) < 1e-12 && std::fabs(at(9, 99) - 21) < 1e-12, "beyond the ends the end value: %.3f, %.3f", at(-5, 10), at(9, 99));
    // Four points over one turn: 0, 1, 2, 3 at 0, 90, 180, 270 degrees, then back to 0.
    const Field p("turn", {{0, 2 * M_PI, 4, true}}, {0, 1, 2, 3});
    const auto turn = [&](double a) { return valueOf([&](Expr x, Expr, Model&) { return p({x}); }, a, 0); };
    CHECK(std::fabs(turn(M_PI / 4) - 0.5) < 1e-12 && std::fabs(turn(7 * M_PI / 4) - 1.5) < 1e-12, "between the last point and the first: %.3f (exact 1.5)",
          turn(7 * M_PI / 4));
    CHECK(std::fabs(turn(-M_PI / 2) - 3) < 1e-9 && std::fabs(turn(6.5 * M_PI) - 1) < 1e-9, "any number of turns");
    const Field moving("tide", {{0, 10, 3}}, {0, 5, 0});
    CHECK(std::fabs(valueOf([&](Expr, Expr, Model& m) { return moving({m.time()}); }, 0, 0, 7.5) - 2.5) < 1e-12, "an axis can stand for time");
    const Field six("six", std::vector<Field::Axis>(6, {0, 1, 2}), std::vector<double>(64, 4.0));
    CHECK(std::fabs(valueOf([&](Expr x, Expr y, Model&) { return six({x, y, x, y, x, y}); }, 0.3, 0.4) - 4) < 1e-12, "six axes");
}

// rates() against the equations of the five systems; inputs that are not given are at the
// middle of their limits, also where the limits depend on the state.
HJB_TEST(models_have_the_rates_of_their_equations) {
    const Air3D air(5, 4, 1);
    const Pursuit chase(1, 0.7);
    const DoubleIntegrator push(2);
    Random random(2);
    double worst = 0;
    for (int k = 0; k < 200; ++k) {
        const double x = random(-9, 9), y = random(-9, 9), psi = random(0, 6), e = random(-1, 1), p = random(-1, 1);
        const Vector a = air.m.rates({x, y, psi}, {{"evader turn", {e}}, {"pursuer turn", {p}}});
        keepLargest(worst, std::fabs(a[0] - (-5 + 4 * std::cos(psi) + e * y)) + std::fabs(a[1] - (4 * std::sin(psi) - e * x)) + std::fabs(a[2] - (p - e)));
        const Vector b = chase.m.rates({x, y, psi, e}, {{"u", {e, p}}, {"d", {p, x}}});
        keepLargest(worst, std::fabs(b[0] - e) + std::fabs(b[1] - p) + std::fabs(b[2] - p) + std::fabs(b[3] - x));
        const Vector c = push.m.rates({x, y}, {{"u", {e}}});
        keepLargest(worst, std::fabs(c[0] - y) + std::fabs(c[1] - e));
    }
    CHECK(worst < 1e-12, "largest error %.1e", worst);
    Model m;
    const Expr v = m.state("speed");
    const Expr gas = m.control("gas", Interval{0, 4 - v}), wind = m.disturbance("wind", Interval{-3, 1});
    m.rate(v, gas + 10 * wind);
    CHECK(m.rates({1.0}, {})[0] == 1.5 - 10, "middle of the limits: %.2f (exact -8.5)", m.rates({1.0}, {})[0]);
    CHECK(m.dim() == 1 && m.stateNames() == std::vector<std::string>{"speed"}, "names");
    const std::string text = m.describe();
    for (const char* word : {"speed", "gas", "wind"}) CHECK(text.find(word) != std::string::npos, "describe() mentions %s", word);
}

// What cannot be written as "linear in the inputs" must be refused, with the term, because
// every formula for the best input would be wrong for it.
HJB_TEST(rates_that_are_not_linear_in_the_inputs) {
    CHECK(rateRefused([](Expr, Expr u, Expr v, Expr) { return u * v; }, "steer"), "a product of two inputs of one player");
    CHECK(rateRefused([](Expr, Expr u, Expr, Expr d) { return u * d; }, "gust"), "a product of both players");
    CHECK(rateRefused([](Expr, Expr u, Expr, Expr) { return u * u; }, "steer"), "a square");
    CHECK(rateRefused([](Expr, Expr u, Expr, Expr) { return pow(u, 2); }, "steer"), "a power");
    CHECK(rateRefused([](Expr, Expr u, Expr, Expr) { return cos(u); }, "steer"), "a cosine");
    CHECK(rateRefused([](Expr, Expr u, Expr, Expr) { return abs(u); }, "steer"), "a magnitude");
    CHECK(rateRefused([](Expr x, Expr u, Expr, Expr) { return max(u, x); }, "steer"), "a maximum");
    CHECK(rateRefused([](Expr x, Expr u, Expr, Expr) { return select(u > 0, x, 0.0); }, "steer"), "a switch");
    CHECK(rateRefused([](Expr x, Expr u, Expr, Expr) { return x / (2 + u); }, "steer"), "a division by an input");
    CHECK(rateRefused([](Expr, Expr u, Expr, Expr) { return Field("f", {{-1, 1, 2}}, {0, 1})({u}); }, "steer"), "a table of an input");
    // These are linear, although they look like more.
    Model m;
    const Expr x = m.state("x"), u = m.control("u", Interval{-1, 1}), v = m.control("v", Interval{-1, 1});
    m.rate(x, (x + u) * (x - 2) / (1 + x * x) + select(x > 0, u, 3 * v) - (u - v) * sin(x));
    m.check();
    CHECK(std::fabs(m.rates({2.0}, {{"u", {0.5}}, {"v", {-1.0}}})[0] - (0.5 - 1.5 * std::sin(2.0))) < 1e-12, "a state may multiply an input");
}

HJB_TEST(models_refuse_bad_input) {
    Model m;
    const Expr x = m.state("altitude");
    CHECK(refused([&] { m.state("altitude"); }) && refused([&] { m.angle("altitude"); }), "two states with one name");
    const Expr u = m.control("u", Interval{-1, 1});
    CHECK(refused([&] { m.disturbance("u", Interval{-1, 1}); }) && refused([&] { m.control("altitude", Ball{2, 1.0}); }), "an input with a name that is taken");
    CHECK(rejects([&] { m.check(); }, "altitude"), "a state without a rate, and the message names it");
    CHECK(refused([&] { avoid(m, x); hjb::Solver s(avoid(m, x), hjb::gridFor(m, {{0, 1, 11}}), solverOptions()); }), "whatever uses the model checks it");
    m.rate(x, u);
    m.check();
    CHECK(refused([&] { m.rate(u, 1.0); }) && refused([&] { m.rate(x + 1, 1.0); }), "a rate for something that is no state");
    CHECK(refused([&] { m.control("w", Interval{1, -1}); }), "limits in the wrong order");
    CHECK(refused([&] { m.control("w", Ball{0, 1.0}); }) && refused([&] { m.control("w", Ball{2, -1.0}); }), "a ball without components or with a negative radius");
    CHECK(refused([&] { m.rates({0.0, 1.0}, {}); }) && refused([&] { m.rates({}, {}); }), "a state of the wrong size");
    CHECK(refused([&] { m.rates({0.0}, {{"typo", {1.0}}}); }) && refused([&] { m.rates({0.0}, {{"u", {1.0, 2.0}}}); }), "an unknown input, or one of the wrong size");

    // States of two models look alike; mixing them would read the wrong axis.
    Model other;
    const Expr y = other.state("y"), z = other.state("z");
    other.rate(y, 0.0);
    CHECK(refused([&] { other.rate(z, x); other.check(); }), "a rate with a state of another model");
    CHECK(refused([&] {
        Model third;
        const Expr a = third.state("a");
        third.rate(a, 1.0);
        hjb::Solver s(avoid(third, x), hjb::gridFor(third, {{0, 1, 11}}), solverOptions());
    }), "a set with a state of another model");
}

HJB_TEST(tables_refuse_bad_input) {
    const auto field = [](std::vector<Field::Axis> axes, std::vector<double> values) { return refused([&] { Field f("f", axes, values); }); };
    CHECK(field({{0, 1, 3}}, {1, 2}), "too few values");
    CHECK(field({{0, 1, 3}}, {1, 2, 3, 4}), "too many values");
    CHECK(field({{0, 1, 3}}, {1, kNaN, 3}) && field({{0, 1, 3}}, {1, kInf, 3}), "NaN and infinity");
    CHECK(field({{0, 1, 1}}, {1}), "one point");
    CHECK(field({{1, 0, 2}}, {1, 2}) && field({{0, 0, 2}}, {1, 2}) && field({{0, kNaN, 2}}, {1, 2}), "an axis without length");
    CHECK(field({}, {1}) && field(std::vector<Field::Axis>(7, {0, 1, 2}), std::vector<double>(128)), "no axis, seven axes");
    const Field f("f", {{0, 1, 2}}, {1, 2});
    Model m;
    const Expr x = m.state("x");
    CHECK(refused([&] { f({x, x}); }) && refused([&] { f({}); }), "looked up with the wrong number of coordinates");
}

// The speed limit is only right for a state that one scalar input of its own can hold.
HJB_TEST(speed_limits_refuse_what_they_cannot_hold) {
    const auto limited = [](const std::function<void(Model&, const Expr&, const Expr&)>& rates, double lo = 0, double hi = 2) {
        return [=] {
            Model m;
            const Expr v = m.state("v"), w = m.state("w");
            rates(m, v, w);
            m.saturate(v, 0, 2);
            hjb::Solver s(avoid(m, w), hjb::gridFor(m, {{lo, hi, 21}, {-1, 1, 21}}), solverOptions());
            s.solve(0.1);
        };
    };
    const auto good = [](Model& m, const Expr& v, const Expr& w) {
        m.rate(v, m.control("u", Interval{-1, 1}) - 0.2 * v);
        m.rate(w, v);
    };
    bool accepted = true;
    try { limited(good)(); } catch (const std::exception&) { accepted = false; }
    CHECK(accepted, "one input that is stronger than the drag");
    CHECK(refused(limited(good, 0, 2.5)) && refused(limited(good, 0.1, 2)), "a grid that does not end at the limits");
    CHECK(refused(limited([](Model& m, const Expr& v, const Expr& w) {
        m.rate(v, m.control("u", Interval{-1, 1}) + m.disturbance("d", Interval{-1, 1}));
        m.rate(w, 0.0);
    })), "two inputs");
    CHECK(refused(limited([](Model& m, const Expr& v, const Expr& w) {
        const Expr u = m.control("u", Interval{-1, 1});
        m.rate(v, u);
        m.rate(w, u);
    })), "an input that also moves another state");
    CHECK(refused(limited([](Model& m, const Expr& v, const Expr& w) {
        const auto u = m.control("u", Ball{2, 1.0});
        m.rate(v, u[0]);
        m.rate(w, 0.0);
    })), "a component of a round input");
    CHECK(refused(limited([](Model& m, const Expr& v, const Expr& w) {
        m.rate(v, m.control("u", Interval{-1, 1}) + 3);
        m.rate(w, 0.0);
    })), "a drift that the input cannot cancel");
    CHECK(refused(limited([](Model& m, const Expr& v, const Expr& w) {
        m.rate(v, 1.0);
        m.rate(w, 0.0);
    })), "no input at all");
}

HJB_TEST(problems_refuse_bad_input) {
    const DoubleIntegrator s(1);
    hjb::Problem away = avoid(s.m, s.x), inside = stay(s.m, s.x), error = worst(s.m, s.x);
    CHECK(rejects([&] { away.keepOut(s.v); }, "unsafe"), "avoid: an obstacle belongs into the unsafe set, and the message says so");
    CHECK(refused([&] { inside.keepOut(s.v); }) && refused([&] { error.keepOut(s.v); }), "stay and worst take no obstacle either");
    hjb::Problem p = reach(s.m, s.x);
    p.keepOut(s.v - 1);
    CHECK(p.obstacle().has_value() && !p.endOnly() && p.goal() == hjb::Goal::Reach, "reach takes an obstacle");
    Model m;
    const Expr x = m.state("altitude"), u = m.control("climb", Interval{-1, 1});
    m.rate(x, u);
    const std::string text = avoid(m, x - 4321).describe();
    for (const char* word : {"altitude", "climb", "4321"}) CHECK(text.find(word) != std::string::npos, "describe() mentions %s", word);
    CHECK(refused([&] { hjb::Solver q(avoid(m, x + u), hjb::gridFor(m, {{0, 1, 11}}), solverOptions()); }), "a set that depends on an input");
}

HJB_TEST(solvers_refuse_bad_input) {
    const DoubleIntegrator s(1);
    const hjb::Problem p = avoid(s.m, s.x);
    const hjb::Grid g = hjb::gridFor(s.m, {{-1, 1, 21}, {-1, 1, 21}});
    CHECK(refused([&] { hjb::gridFor(s.m, {{-1, 1, 21}}); }) && refused([&] { hjb::gridFor(s.m, {{-1, 1, 21}, {1, -1, 21}}); }), "axes that do not fit");
    const Air3D air(5, 5, 1);
    CHECK(refused([&] { hjb::gridFor(air.m, {{-9, 9, 21}, {-9, 9, 21}, {0, 3, 21}}); }), "an angle over half a turn");
    CHECK(refused([&] { hjb::Solver q(avoid(air.m, air.x), g, solverOptions()); }), "a grid with another number of axes");
    CHECK(refused([&] {
        hjb::Solver q(avoid(air.m, air.x), hjb::Grid::create(3, {-9, -9, 0}, {9, 9, 2 * M_PI}, {21, 21, 21}, {C, C, C}), solverOptions());
    }), "an angle on an axis that is not periodic");
    for (const double cfl : {0.0, -0.5, 1.5, kNaN}) {
        hjb::SolverOptions o = solverOptions();
        o.factorCFL = cfl;
        CHECK(refused([&] { hjb::Solver q(p, g, o); q.solve(0.1); }), "CFL number %g", cfl);
    }
    hjb::Solver solver(p, g, solverOptions());
    for (const double t : {-1.0, kNaN, kInf})
        CHECK(refused([&] { solver.solve(t); }) && refused([&] { solver.solveUntilSettled(t); }), "a horizon of %g", t);
    const auto r = solver.solve(0.0);
    CHECK(std::fabs(r->value({0.5, 0.5}).lower - 0.5) < 1e-6, "no time at all: the set itself");
    CHECK(throws<std::exception>([&] { r->value({0.5}); }) && throws<std::exception>([&] { r->verdict({0.5, 0.5, 0.5}); }), "a state of the wrong size");
    CHECK(r->verdict({kNaN, 0.0}) == Verdict::OutsideGrid || r->verdict({kNaN, 0.0}) == Verdict::Undecided, "NaN is not safe: %s", name(r->verdict({kNaN, 0.0})));

    // The data of a question without an end must not change over time.
    Model m;
    const Expr x = m.state("x");
    m.rate(x, m.control("u", Interval{-1, 1}) + sin(m.time()));
    hjb::Solver wind(avoid(m, x), hjb::gridFor(m, {{-1, 1, 21}}), solverOptions());
    CHECK(refused([&] { wind.solveUntilSettled(5); }), "a wind that changes over time never settles");
    Model f;
    const Expr z = f.state("z");
    f.rate(z, f.control("u", Interval{-1, 1}));
    hjb::Solver moving(avoid(f, z - f.time()), hjb::gridFor(f, {{-1, 1, 21}}), solverOptions());
    CHECK(refused([&] { moving.solveUntilSettled(5); }), "nor does a set that moves");
}

// Values that are not finite, or limits that cross, at some grid point.
HJB_TEST(formulas_that_fail_on_the_grid_are_refused) {
    const auto solveWith = [](const std::function<Expr(const Expr&)>& rate, const std::function<Expr(const Expr&)>& set,
                              const std::function<Interval(const Expr&)>& limits) {
        return throws<std::exception>([&] {
            Model m;
            const Expr x = m.state("x"), u = m.control("u", limits(x));
            m.rate(x, rate(x) + u);
            hjb::Solver s(avoid(m, set(x)), hjb::gridFor(m, {{-1, 1, 21}}), solverOptions());
            s.solve(0.1);
        });
    };
    const auto zero = [](const Expr&) { return Expr(0.0); };
    const auto self = [](const Expr& x) { return x; };
    const auto one = [](const Expr&) { return Interval{-1, 1}; };
    CHECK(!solveWith(zero, self, one), "nothing wrong");
    CHECK(solveWith([](const Expr& x) { return 1 / x; }, self, one), "a rate that is infinite at x = 0");
    CHECK(solveWith([](const Expr& x) { return sqrt(x); }, self, one), "a rate that is NaN for x < 0");
    CHECK(solveWith(zero, [](const Expr& x) { return log(x); }, one), "a set that is NaN for x < 0");
    CHECK(solveWith(zero, self, [](const Expr& x) { return Interval{x, 0.5}; }), "limits that cross at x = 0.5");
}

HJB_TEST(new_values_refuse_bad_input) {
    Model m;
    const Expr x = m.state("x"), size = m.parameter("size", 1.0), limit = m.parameter("limit", 1.0);
    const Field f("push", {{-1, 1, 3}}, {0, 1, 0}), unused("unused", {{-1, 1, 3}}, {0, 1, 0});
    m.rate(x, f({x}) + m.control("u", Interval{-limit, limit}));
    hjb::Solver s(avoid(m, x - 0.1 * size), hjb::gridFor(m, {{-1, 1, 21}}), solverOptions());
    CHECK(refused([&] { s.set(x, 1.0); }) && refused([&] { s.set(Expr(2.0), 1.0); }), "a state or a number instead of a parameter");
    Model other;
    CHECK(refused([&] { s.set(other.parameter("size", 1.0), 2.0); }), "a parameter of another model");
    CHECK(refused([&] { s.set(size, kNaN); }), "NaN");
    CHECK(refused([&] { s.set(f, {0, 1}); }) && refused([&] { s.set(f, {0, kNaN, 0}); }), "a table of the wrong size or with NaN");
    CHECK(refused([&] { s.set(unused, {0, 1, 0}); }), "a table that the problem does not use");
    CHECK(throws<std::exception>([&] { s.set(limit, -1.0); s.solve(0.1); }), "a value that turns the limits around");
}

HJB_TEST(plans_filters_and_audits_refuse_bad_input) {
    const Pursuit chase(1, 0.4);
    const hjb::Plan plan = reduce(reach(chase.m, chase.distance() - 0.5));
    const Model& small = plan.leaves()[0].problem().model();
    const hjb::Grid g = hjb::gridFor(small, std::vector<hjb::GridAxis>(small.dim(), {-2, 2, 21}));
    CHECK(refused([&] { plan.solve({}, 0.5, solverOptions()); }) && refused([&] { plan.solve({g, g}, 0.5, solverOptions()); }), "one grid for every part");
    CHECK(refused([&] { plan.solve({hjb::gridFor(chase.m, std::vector<hjb::GridAxis>(4, {-1, 1, 5}))}, 0.5, solverOptions()); }), "a grid for the original states");

    const Holonomic s(1);
    const std::vector<hjb::GridAxis> axes = {{-3, 3, 41}, {-3, 3, 41}};
    const std::shared_ptr<const hjb::ValueFunction> v = solveUntilSettled(avoid(s.m, hypot(s.x, s.y) - 1), axes, 20);
    CHECK(v->settled(), "settled");
    using Answers = std::vector<std::shared_ptr<const hjb::ValueFunction>>;
    const auto filter = [](const Answers& a, double rate, double margin = 0) { return refused([&] { hjb::SafetyFilter f(a, rate, margin); }); };
    CHECK(!filter({v}, 1), "a filter from a settled answer");
    CHECK(filter({}, 1) && filter({nullptr}, 1), "no answer");
    CHECK(filter({v}, -1) && filter({v}, kNaN) && filter({v}, 1, kNaN), "a rate or a margin that is none");
    CHECK(filter({solveUntilSettled(reach(s.m, hypot(s.x, s.y) - 1), axes, 20)}, 1), "reach is not a question of staying safe");
    const DoubleIntegrator push(1);
    CHECK(filter({v, solveUntilSettled(avoid(push.m, push.x), {{-3, 3, 41}, {-3, 3, 41}}, 20)}, 1), "answers for two different models");
    const hjb::SafetyFilter f({v}, 1.0);
    CHECK(throws<std::exception>([&] { f({2.0, 0.0}, {{"u", {0.0}}}); }), "a nominal input of the wrong size");
    CHECK(throws<std::exception>([&] { f({2.0, 0.0}, {{"typo", {0.0, 0.0}}}); }), "an unknown input");
    CHECK(throws<std::exception>([&] { f({2.0, 0.0}, {{"u", {kNaN, 0.0}}}); }), "a nominal input that is NaN");
    bool warned = false;   // outside the grid nothing is known
    try { warned = !f({9.0, 0.0}, {{"u", {0.0, 0.0}}}).feasible; } catch (const std::exception&) { warned = true; }
    CHECK(warned, "outside the grid the filter does not say that all is well");

    hjb::AuditOptions o;
    o.states = 10;
    o.lo = {-1};
    o.hi = {1};
    CHECK(refused([&] { audit(*v, o); }), "a box of starting states with the wrong size");
    o.lo = {1, 1};
    o.hi = {-1, -1};
    CHECK(refused([&] { audit(*v, o); }), "a box that is turned around");
    CHECK(!hjb::AuditResult().passed(), "an audit without states has not passed");
}
