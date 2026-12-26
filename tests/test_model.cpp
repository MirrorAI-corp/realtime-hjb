// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Mirror AI, Corp.

// Models and problems: the Hamiltonian, its bounds and the best inputs that the library
// derives from formulas, and what it refuses. No GPU needed.

#include "harness.hpp"

#include "../src/detail/game.hpp"

#include <algorithm>
#include <limits>
#include <random>

using namespace test;
using hjb::Ball;
using hjb::Expr;
using hjb::Goal;
using hjb::Interval;
using hjb::Model;
using hjb::detail::Game;
using hjb::detail::Op;
using hjb::detail::Point;

namespace {

constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();

Point pointAt(const std::vector<double>& x, double t = 0) {
    Point p;
    p.x = x.data();
    p.t = t;
    return p;
}

double sign(double v) { return (v > 0) - (v < 0); }

double dot(const std::vector<double>& a, const std::vector<double>& b) {
    double sum = 0;
    for (std::size_t i = 0; i < a.size(); ++i) sum += a[i] * b[i];
    return sum;
}

/// A formula of the states in single precision, as a solver may compute it.
float inSinglePrecision(const Expr& e, const std::vector<float>& x) {
    const hjb::detail::Tape tape({e});
    std::vector<float> v;
    for (const auto& entry : tape.entries()) {
        const auto a = [&](int i) { return v[std::size_t(entry.args[i])]; };
        switch (entry.op) {
            case Op::Constant: v.push_back(float(entry.constant)); break;
            case Op::State: v.push_back(x[std::size_t(entry.index)]); break;
            case Op::Negate: v.push_back(-a(0)); break;
            case Op::Add: v.push_back(a(0) + a(1)); break;
            case Op::Subtract: v.push_back(a(0) - a(1)); break;
            case Op::Multiply: v.push_back(a(0) * a(1)); break;
            case Op::Power: v.push_back(a(0) * (entry.index == 2 ? a(0) : NAN)); break;
            case Op::Sin: v.push_back(std::sin(a(0))); break;
            case Op::Cos: v.push_back(std::cos(a(0))); break;
            case Op::Sqrt: v.push_back(std::sqrt(a(0))); break;
            case Op::Abs: v.push_back(std::fabs(a(0))); break;
            case Op::Select: v.push_back((entry.index ? a(0) < a(1) : a(0) <= a(1)) ? a(2) : a(3)); break;
            default: v.push_back(NAN);
        }
    }
    return v[std::size_t(tape.results()[0])];
}

// ---- the five systems that also have a solver written by hand ----------------------

struct ByHand {
    double h;
    std::vector<double> alpha;
    hjb::InputValues control, disturbance;
};

/// Compares a Game with the formulas of the solver at random states and costates.
template <typename Formulas>
void compare(const char* name, const Model& model, Goal goal, Formulas&& formulas) {
    const Game game(model, goal);
    Random r(1);
    double h_error = 0, alpha_error = 0, input_error = 0;
    std::vector<double> alpha(std::size_t(game.dim()));
    for (int i = 0; i < 10000; ++i) {
        const auto x = r.vector(game.dim(), -5, 5), p = r.vector(game.dim(), -2, 2);
        const ByHand expected = formulas(x, p);
        const Point at = pointAt(x);
        h_error = std::max(h_error, std::fabs(game.hamiltonian(at, p.data()) - expected.h) / (1 + std::fabs(expected.h)));
        game.dissipation(at, alpha.data());
        for (std::size_t d = 0; d < alpha.size(); ++d) alpha_error = std::max(alpha_error, std::fabs(alpha[d] - expected.alpha[d]));
        const hjb::BestInputs best = game.bestInputs(at, p.data());
        for (const auto& pair : {std::make_pair(&best.control, &expected.control), std::make_pair(&best.disturbance, &expected.disturbance)})
            for (const auto& input : *pair.second)
                for (std::size_t c = 0; c < input.second.size(); ++c)
                    input_error = std::max(input_error, std::fabs(pair.first->at(input.first).at(c) - input.second[c]));
    }
    CHECK(h_error < 1e-13, "%s: H differs by at most %.1e", name, h_error);
    CHECK(alpha_error < 1e-13, "%s: the bounds by %.1e", name, alpha_error);
    CHECK(input_error < 1e-13, "%s: the best inputs by %.1e", name, input_error);
}

std::vector<double> along(double length, double a, double b) {
    const double n = std::sqrt(a * a + b * b);
    return {length * a / n, length * b / n};
}

} // namespace

HJB_TEST(model_of_the_holonomic_solver) {
    const double u = 1.3;
    Model m;
    const Expr x = m.state("x"), y = m.state("y");
    const auto move = m.control("move", Ball{2, u});
    m.rate(x, move[0]);
    m.rate(y, move[1]);
    compare("holonomic", m, Goal::Reach, [&](const auto&, const auto& p) {
        return ByHand{-u * std::hypot(p[0], p[1]), {u, u}, {{"move", along(-u, p[0], p[1])}}, {}};
    });
}

HJB_TEST(model_of_the_double_integrator_solver) {
    const double u = 0.7;
    Model m;
    const Expr x = m.state("x"), v = m.state("v");
    const Expr push = m.control("push", Interval{-u, u});
    m.rate(x, v);
    m.rate(v, push);
    compare("double integrator", m, Goal::Reach, [&](const auto& s, const auto& p) {
        return ByHand{s[1] * p[0] - u * std::fabs(p[1]), {std::fabs(s[1]), u}, {{"push", {-u * sign(p[1])}}}, {}};
    });
}

HJB_TEST(model_of_the_drifter_solver) {
    const double a = 1.0, b = 0.25;
    std::vector<double> wind_x, wind_y;
    const hjb::Grid g = square(11, 5);
    forEachPoint(g, [&](int, const double* s) {
        wind_x.push_back(std::sin(s[0]) + 0.1 * s[1]);
        wind_y.push_back(0.3 * s[0] * s[1]);
    });
    Model m;
    const Expr x = m.state("x"), y = m.state("y");
    const hjb::Field fx("wind_x", {{-5, 5, 11}, {-5, 5, 11}}, wind_x), fy("wind_y", {{-5, 5, 11}, {-5, 5, 11}}, wind_y);
    const auto own = m.control("own", Ball{2, a}), gust = m.disturbance("gust", Ball{2, b});
    m.rate(x, fx({x, y}) + own[0] + gust[0]);
    m.rate(y, fy({x, y}) + own[1] + gust[1]);
    const auto field = [&](const std::vector<double>& values) {
        hjb::ArrayND array(g);
        for (int i = 0; i < array.size(); ++i) array[i] = values[std::size_t(i)];
        return array;
    };
    const hjb::ArrayND ax = field(wind_x), ay = field(wind_y);
    compare("drifter", m, Goal::Reach, [&](const auto& s, const auto& p) {
        const double wx = hjb::valueAt(g, ax, {s[0], s[1]}), wy = hjb::valueAt(g, ay, {s[0], s[1]});
        return ByHand{wx * p[0] + wy * p[1] - (a - b) * std::hypot(p[0], p[1]),
                      {std::fabs(wx) + (a - b), std::fabs(wy) + (a - b)},
                      {{"own", along(-a, p[0], p[1])}},
                      {{"gust", along(b, p[0], p[1])}}};
    });
}

HJB_TEST(model_of_the_air3d_solver) {
    const double va = 5, vb = 4, w = 1.2;
    Model m;
    const Expr x = m.state("x"), y = m.state("y"), psi = m.angle("psi");
    const Expr evader = m.control("evader", Interval{-w, w}), pursuer = m.disturbance("pursuer", Interval{-w, w});
    m.rate(x, -va + vb * cos(psi) + evader * y);
    m.rate(y, vb * sin(psi) - evader * x);
    m.rate(psi, pursuer - evader);
    compare("Air3D", m, Goal::Avoid, [&](const auto& s, const auto& p) {
        const double f0 = -va + vb * std::cos(s[2]), f1 = vb * std::sin(s[2]), turn = s[1] * p[0] - s[0] * p[1] - p[2];
        return ByHand{f0 * p[0] + f1 * p[1] + w * std::fabs(turn) - w * std::fabs(p[2]),
                      {std::fabs(f0) + w * std::fabs(s[1]), std::fabs(f1) + w * std::fabs(s[0]), 2 * w},
                      {{"evader", {w * sign(turn)}}},
                      {{"pursuer", {-w * sign(p[2])}}}};
    });
}

HJB_TEST(model_of_the_pursuit_evasion_solver) {
    const double ego = 1.5, other = 0.8;
    Model m;
    const Expr x1 = m.state("x1"), y1 = m.state("y1"), x2 = m.state("x2"), y2 = m.state("y2");
    const auto u = m.control("u", Ball{2, ego}), d = m.disturbance("d", Ball{2, other});
    m.rate(x1, u[0]);
    m.rate(y1, u[1]);
    m.rate(x2, d[0]);
    m.rate(y2, d[1]);
    compare("pursuit-evasion", m, Goal::Reach, [&](const auto&, const auto& p) {
        return ByHand{-ego * std::hypot(p[0], p[1]) + other * std::hypot(p[2], p[3]),
                      {ego, ego, other, other},
                      {{"u", along(-ego, p[0], p[1])}},
                      {{"d", along(other, p[2], p[3])}}};
    });
}

// ---- random models ----------------------------------------------------------------

namespace {

/// A model with 1 to 4 states, two controls and two disturbances: intervals and balls
/// with limits that depend on the state, which partly act along the same directions.
Model randomModel(Random& r) {
    Model m;
    std::vector<Expr> states;
    const int n = 1 + r.below(4);
    for (int i = 0; i < n; ++i) states.push_back(i == 1 ? m.angle("h") : m.state("x" + std::to_string(i)));
    const auto any = [&]() -> Expr {
        const int i = r.below(n);
        const Expr s = i == 1 ? sin(states[1]) : states[std::size_t(i)];
        const Expr choices[] = {r(-2, 2), s, cos(states[std::size_t(i)] * 2), s * r(-1, 1) + 0.5, hjb::abs(s), select(s < 0.3, 1, s), sin(m.time() + s)};
        return choices[r.below(7)];
    };
    const Expr k = m.parameter("k", 0.8);
    std::vector<std::vector<Expr>> inputs;
    for (int j = 0; j < 4; ++j) {
        const std::string name = "w" + std::to_string(j);
        const bool ball = r.below(2);
        const Expr radius = r.below(3) ? Expr(r(0, 2)) : k * hjb::abs(any());
        const Expr centre = any();
        if (ball) inputs.push_back(j % 2 ? m.disturbance(name, Ball{2, radius}) : m.control(name, Ball{2, radius}));
        else {
            const Interval limits{centre - radius, centre + 2 * radius};
            inputs.push_back({j % 2 ? m.disturbance(name, limits) : m.control(name, limits)});
        }
    }
    for (int i = 0; i < n; ++i) {
        Expr rate = any() * any();
        for (const auto& input : inputs)
            for (const Expr& w : input)
                if (r.below(2)) rate += (r.below(2) ? Expr(r(-1, 1)) : any()) * w;
        // Two inputs with the same gain, and a gain that is there twice with opposite signs.
        const Expr shared = any();
        rate += shared * (inputs[0][0] + 0.5 * inputs[1][0]) + (any() - shared) * inputs[2][0] + inputs[2][0] * shared;
        m.rate(states[std::size_t(i)], rate);
    }
    return m;
}

/// The limits of an input in numbers, and points of its set: the ends, or a circle.
std::vector<std::vector<double>> allowed(const hjb::detail::InputData& input, const Point& at, int count) {
    if (!input.ball) return {{hjb::detail::evaluate(input.lo, at)}, {hjb::detail::evaluate(input.hi, at)}};
    const double radius = hjb::detail::evaluate(input.radius, at);
    std::vector<std::vector<double>> out;
    for (int i = 0; i < count; ++i) out.push_back({radius * std::cos(2 * M_PI * i / count), radius * std::sin(2 * M_PI * i / count)});
    return out;
}

} // namespace

/// p . f at the best inputs is H, and neither player can do better on his own. This uses
/// the rates as they were written, not what was derived from them.
HJB_TEST(model_best_inputs_are_a_saddle_point) {
    Random r(4);
    double worst = 0;
    int better = 0, tried = 0;
    for (int k = 0; k < 300; ++k) {
        const Model m = randomModel(r);
        const Goal goal = k % 2 ? Goal::Avoid : Goal::Worst;
        const double control_sign = goal == Goal::Avoid ? 1 : -1;
        const Game game(m, goal);
        for (int i = 0; i < 20; ++i) {
            const auto x = r.vector(m.dim(), -3, 3), p = r.vector(m.dim(), -2, 2);
            const double t = r(0, 5), h = game.hamiltonian(pointAt(x, t), p.data());
            const hjb::BestInputs best = game.bestInputs(pointAt(x, t), p.data());
            hjb::InputValues both = best.control;
            both.insert(best.disturbance.begin(), best.disturbance.end());
            worst = std::max(worst, std::fabs(dot(p, m.rates(x, both, t)) - h) / (1 + std::fabs(h)));
            for (const auto& input : m.data().inputs)
                for (const auto& w : allowed(input, pointAt(x, t), 16)) {
                    hjb::InputValues other = both;
                    other[input.name] = w;
                    const double gain = dot(p, m.rates(x, other, t)) - h;
                    const double wish = input.owner == hjb::Player::Control ? control_sign : -control_sign;
                    ++tried;
                    better += gain * wish > 1e-9 * (1 + std::fabs(h));
                }
        }
    }
    CHECK(worst < 1e-12, "p . f at the best inputs differs from H by at most %.1e", worst);
    CHECK(tried > 100000 && better == 0, "%d of %d other inputs are better for their player", better, tried);
}

HJB_TEST(model_hamiltonian_is_min_max) {
    Random r(6);
    double worst = 0;
    for (int k = 0; k < 40; ++k) {
        const Model m = randomModel(r);
        const Game game(m, Goal::Reach);
        const auto x = r.vector(m.dim(), -3, 3), p = r.vector(m.dim(), -2, 2);
        const Point at = pointAt(x, 1);
        const auto& in = m.data().inputs;
        const int count = 24;
        double lowest = hjb::kInfinity, size = 0;
        for (const auto& u0 : allowed(in[0], at, count))
            for (const auto& u1 : allowed(in[2], at, count)) {
                double highest = -hjb::kInfinity;
                for (const auto& d0 : allowed(in[1], at, count))
                    for (const auto& d1 : allowed(in[3], at, count))
                        highest = std::max(highest, dot(p, m.rates(x, {{"w0", u0}, {"w1", d0}, {"w2", u1}, {"w3", d1}}, 1)));
                lowest = std::min(lowest, highest);
            }
        std::vector<double> alpha(std::size_t(m.dim()));
        game.dissipation(at, alpha.data());
        for (std::size_t i = 0; i < alpha.size(); ++i) size += 2 * alpha[i] * std::fabs(p[i]);
        for (const auto& block : game.blocks)   // netting makes alpha smaller than what the inputs move
            for (std::size_t i = 0; i < block.gain.size(); ++i)
                size += hjb::detail::evaluate(block.radius * abs(block.gain[i]), at) * std::fabs(p[i / std::size_t(block.size)]);
        worst = std::max(worst, std::fabs(lowest - game.hamiltonian(at, p.data())) / (1e-9 + size));
    }
    // 24 directions miss the best one by at most 7.5 degrees, 1 - cos = 0.0086.
    CHECK(worst < 0.009, "against the smallest of the largest over the input sets: relative difference %.4f", worst);
}

HJB_TEST(model_bounds_hold) {
    Random r(5);
    int broken = 0, tried = 0, homogeneous = 0;
    double closest = 0;
    for (int k = 0; k < 500; ++k) {
        const Model m = randomModel(r);
        const Game game(m, Goal::Reach);
        std::vector<double> alpha(std::size_t(m.dim()));
        for (int i = 0; i < 100; ++i) {
            const auto x = r.vector(m.dim(), -3, 3), p = r.vector(m.dim(), -2, 2);
            auto q = p;
            if (i % 2) q[std::size_t(r.below(m.dim()))] += r(-1, 1);   // along one axis
            else q = r.vector(m.dim(), -2, 2);
            const Point at = pointAt(x, r(0, 5));
            game.dissipation(at, alpha.data());
            double limit = 0;
            for (std::size_t d = 0; d < q.size(); ++d) limit += alpha[d] * std::fabs(p[d] - q[d]);
            const double h = game.hamiltonian(at, p.data()), change = std::fabs(h - game.hamiltonian(at, q.data()));
            ++tried;
            broken += change > limit * (1 + 1e-12) + 1e-12;
            if (limit > 1e-9) closest = std::max(closest, change / limit);
            for (double& v : q) v = 0;
            for (std::size_t d = 0; d < q.size(); ++d) q[d] = 3 * p[d];
            homogeneous += std::fabs(game.hamiltonian(at, q.data()) - 3 * h) <= 1e-12 * (1 + std::fabs(h));
        }
    }
    CHECK(broken == 0, "|H(p) - H(q)| <= sum alpha |p - q|: %d of %d broken, closest %.3f", broken, tried, closest);
    CHECK(closest > 0.999, "the bounds are reached");
    CHECK(homogeneous == tried, "H(3 p) = 3 H(p) in %d of %d", homogeneous, tried);
}

// ---- inputs that act alike ----------------------------------------------------------

HJB_TEST(model_matched_inputs) {
    // H = -|p| + |p_1|: the ball couples its components, so nothing cancels.
    Model m;
    const Expr x = m.state("x"), y = m.state("y");
    const auto u = m.control("u", Ball{2, 1});
    const Expr d = m.disturbance("d", Interval{-1, 1});
    m.rate(x, u[0] + d);
    m.rate(y, u[1]);
    const Game ball(m, Goal::Reach);
    CHECK(ball.terms.size() == 2 && ball.bounds[0].constant() == 2 && ball.bounds[1].constant() == 1,
          "ball against interval: %zu terms, alpha = %s, %s", ball.terms.size(), ball.bounds[0].text().c_str(), ball.bounds[1].text().c_str());

    const auto weights = [](const Model& model) {
        const Game game(model, Goal::Reach);
        std::string out;
        for (const auto& t : game.terms) out += (out.empty() ? "" : ", ") + t.weight.text();
        return out;
    };
    const auto pair = [&](const char* what, const std::string& expected, const auto& build) {
        Model n;
        const Expr a = n.state("a"), b = n.state("b");
        build(n, a, b);
        const std::string got = weights(n);
        CHECK(got == expected, "%s: weights %s", what, got.c_str());
    };
    pair("two intervals along one line", "-0.7", [](Model& n, const Expr& a, const Expr& b) {
        const Expr p = n.control("p", Interval{-1, 1}), q = n.disturbance("q", Interval{-0.1, 0.1});
        n.rate(a, cos(b) * p + 3 * cos(b) * q);
        n.rate(b, b * p + 3 * b * q);
    });
    pair("two intervals along different lines", "-1, 0.1", [](Model& n, const Expr& a, const Expr& b) {
        const Expr p = n.control("p", Interval{-1, 1}), q = n.disturbance("q", Interval{-0.1, 0.1});
        n.rate(a, p + q);
        n.rate(b, p - q);
    });
    pair("a ball in a frame that turns", "-0.75", [](Model& n, const Expr& a, const Expr& b) {
        const Expr h = n.angle("h");
        const auto p = n.control("p", Ball{2, 1}), q = n.disturbance("q", Ball{2, 0.25});
        n.rate(a, cos(h) * p[0] - sin(h) * p[1] + q[0]);
        n.rate(b, sin(h) * p[0] + cos(h) * p[1] - q[1]);
        n.rate(h, 0);
    });
    pair("a skewed ball", "-1, 0.25", [](Model& n, const Expr& a, const Expr& b) {
        const auto p = n.control("p", Ball{2, 1}), q = n.disturbance("q", Ball{2, 0.25});
        n.rate(a, p[0] + q[0]);
        n.rate(b, p[1] + 2 * q[1]);
    });
    pair("strengths that are parameters", "qs - ps", [](Model& n, const Expr& a, const Expr& b) {
        const Expr ps = n.parameter("ps", 1), qs = n.parameter("qs", 0.5);
        const auto p = n.control("p", Ball{2, ps}), q = n.disturbance("q", Ball{2, qs});
        n.rate(a, p[0] + q[0]);
        n.rate(b, p[1] + q[1]);
    });
    pair("the same strength in the limits and in the gain", "-0.5 * abs(b)", [](Model& n, const Expr& a, const Expr& b) {
        const Expr p = n.control("p", Interval{-hjb::abs(b), hjb::abs(b)}), q = n.disturbance("q", Interval{-0.5, 0.5});
        n.rate(a, p + b * q);
        n.rate(b, 0);
    });
    pair("equal strengths", "", [](Model& n, const Expr& a, const Expr& b) {
        const Expr p = n.control("p", Interval{-0.3, 0.3}), q = n.disturbance("q", Interval{-0.1, 0.1});
        n.rate(a, p + 3 * q);
        n.rate(b, 0);
    });
}

HJB_TEST(model_common_terms_cancel) {
    const hjb::Field wind("wind", {{-1, 1, 2}}, {5, 7});
    Model m;
    const Expr x = m.state("x"), h1 = m.angle("h1"), h2 = m.angle("h2");
    m.rate(x, (cos(h1) + wind({x})) - (2 * cos(h2) + wind({x})));
    m.rate(h1, 0);
    m.rate(h2, 0);
    const Game game(m, Goal::Reach);
    CHECK(game.drift[0].text() == "cos(h1) - 2 * cos(h2)", "drift %s", game.drift[0].text().c_str());
    CHECK(!game.bounds[0].node()->dependence.fields, "bound %s", game.bounds[0].text().c_str());
}

/// What is derived from the rates must not be less accurate than the rates, also in single
/// precision: (x - y)^2 may not become x^2 - 2 x y + y^2, nor v >= 41 become v / 41 >= 1.
HJB_TEST(model_keeps_digits) {
    Model m;
    const Expr x = m.state("x"), y = m.state("y"), h = m.angle("h");
    const auto w = m.disturbance("w", Ball{2, 1});
    m.rate(x, (x - y) * (cos(h) * w[0] - sin(h) * w[1]) + pow((x - y) * cos(h), 2) + pow((x - y) * sin(h), 2));
    m.rate(y, 0);
    m.rate(h, 0);
    const Game game(m, Goal::Reach);
    double drift = 0, bound = 0;
    const float dx = 10.f / 100, dy = 10.f / 150;   // two axes from 995 to 1005 with other points
    for (int i = 0; i <= 100; ++i)
        for (int j = 3 * i / 2 - 3; j <= 3 * i / 2 + 3; ++j) {
            const std::vector<float> at = {995 + float(i) * dx, 995 + float(j) * dy, 0.3f};
            const double d = double(at[0]) - double(at[1]);
            drift = std::max(drift, std::fabs(inSinglePrecision(game.drift[0], at) - d * d));
            bound = std::max(bound, std::fabs(inSinglePrecision(game.bounds[0], at) - d * d - std::fabs(d)));
        }
    CHECK(drift < 1e-6 && bound < 1e-6, "near x = y, the drift %s is off by %.1e, the bound by %.1e", game.drift[0].text().c_str(), drift, bound);

    CHECK(game.bounds[0].node()->dependence.states == 3, "the bound does not depend on h: %s", game.bounds[0].text().c_str());

    int flipped = 0;
    for (int limit = 1; limit <= 200; ++limit) {
        Model n;
        const Expr s = n.state("s"), v = n.state("v"), current = n.state("current");
        n.rate(s, select(v >= limit, current, current + 5) - current);
        n.rate(v, 0);
        n.rate(current, 0);
        flipped += inSinglePrecision(Game(n, Goal::Reach).drift[0], {0, float(limit), 1}) != 0;
    }
    CHECK(flipped == 0, "at v = limit, v >= limit is wrong for %d of 200 limits", flipped);
}

/// Solver::set() replaces the values of tables. All functions of a Game number them alike.
HJB_TEST(model_tables_with_other_values) {
    const hjb::Field a("a", {{0, 1, 2}}, {1, 1}), b("b", {{0, 1, 2}}, {4, 4}), c("c", {{0, 1, 2}}, {7, 7});
    const hjb::Field shift("shift", {{0, 1, 2}}, {0, 0});
    Model m;
    const Expr x = m.state("x"), y = m.state("y");
    m.rate(x, m.control("u", Interval{-a({x}), a({x})}) + c({x}) - c({x}) + b({x}) - b({y}));
    m.rate(y, sqrt(b({x})) + 3 * m.disturbance("d", Interval{shift({x}) - 1, shift({x}) + 1}));
    const Game game(m, Goal::Reach);   // c cancels, so the formulas that are left begin with b
    CHECK(game.fields.size() == 4 && game.fields[0] == c.data() && game.fields[1] == b.data() && game.fields[3] == shift.data(),
          "%zu tables, in the order of the model", game.fields.size());
    const double high[] = {25, 25}, low[] = {10, 10}, zero[] = {0, 0}, negative[] = {-9, -9}, p[] = {1, 1};
    const double* arrays[] = {zero, high, low, zero};
    const std::vector<double> state = {0.5, 0.5};
    Point at = pointAt(state);
    double alpha[2];
    CHECK(game.hamiltonian(at, p) == -1 + 2 + 3, "H = %g", game.hamiltonian(at, p));
    at.fields = arrays;
    game.dissipation(at, alpha);
    CHECK(game.hamiltonian(at, p) == -10 + 5 + 3, "with b = 25 and a = 10, H = %g", game.hamiltonian(at, p));
    CHECK(alpha[0] == 10 && alpha[1] == 8 && game.bestInputs(at, p).control.at("u")[0] == -10, "bounds %g, %g", alpha[0], alpha[1]);
    const std::vector<double> rates = game.rates(at, {{"u", {-9}}}, {{"d", {0.5}}});
    CHECK(rates[0] == -9 && rates[1] == 5 + 1.5, "x' = %g, y' = %g for given inputs", rates[0], rates[1]);
    CHECK(game.failure(at).empty(), "all is finite: '%s'", game.failure(at).c_str());
    arrays[1] = negative;
    CHECK(game.failure(at).find("the rate of 'y' is not finite") != std::string::npos, "b = -9: '%s'", game.failure(at).c_str());
}

// ---- limits of states --------------------------------------------------------------

HJB_TEST(model_saturation) {
    Model m;
    const Expr x = m.state("x"), v = m.state("v");
    const Expr a = m.control("a", Interval{-6, 2});
    m.rate(x, v);
    m.rate(v, a - 0.01 * v * v);
    m.saturate(v, 0, 10);
    const Game game(m, Goal::Avoid);
    const std::vector<double> top = {0, 10}, bottom = {0, 0};
    const int up[] = {0, 1}, low[] = {0, -1};
    // At 10 the rate covers [-7, 1], cut to [-7, 0]; at 0 it covers [-6, 2], cut to [0, 2].
    const double p[] = {1, 1}, q[] = {1, -1};
    CHECK(game.hamiltonian(pointAt(top), p) == 11, "between grid points nothing is cut: %g", game.hamiltonian(pointAt(top), p));
    CHECK(near(game.hamiltonian(pointAt(top), p, up), 10, 1e-14) && near(game.hamiltonian(pointAt(top), q, up), 17, 1e-14), "on the upper limit");
    CHECK(near(game.hamiltonian(pointAt(bottom), p, low), 2, 1e-14) && std::fabs(game.hamiltonian(pointAt(bottom), q, low)) < 1e-14, "on the lower limit");
    CHECK(m.rates({0, 10}, {{"a", {2}}})[1] == 0 && m.rates({0, 10}, {{"a", {-6}}})[1] == -7, "the rates stop at the limit as well");
    CHECK(m.rates({0, 0}, {{"a", {-6}}})[1] == 0 && m.rates({0, 5}, {{"a", {2}}})[1] == 1.75, "and only there");
    CHECK(game.failure(pointAt(top), up).empty(), "the input can hold v at 10");

    const auto refused = [](const char* part, const auto& build) {
        Model n;
        const Expr s = n.state("s"), w = n.state("w");
        const Expr b = n.control("b", Interval{-1, 1}), c = n.disturbance("c", Interval{-1, 1});
        n.rate(s, w);
        CHECK(rejects([&] { build(n, s, w, b, c); n.check(); }, part), "%s", part);
    };
    refused("no input drives 'w'. If another state does and it stops at the limits, say this in its rate: select(w <= 0.0001, max(rate, 0), select(w >= 0.9999, min(rate, 0), rate))",
            [](Model& n, const Expr&, const Expr& w, const Expr&, const Expr&) { n.rate(w, 1); n.saturate(w, 0, 1); });
    refused("'b' and 'c' drive 'w'", [](Model& n, const Expr&, const Expr& w, const Expr& b, const Expr& c) { n.rate(w, b + c); n.saturate(w, 0, 1); });
    refused("Leave the call out, because the control gains nothing by a move over the edge", [](Model& n, const Expr& s, const Expr& w, const Expr& b, const Expr&) { n.rate(s, w + b); n.rate(w, b); n.saturate(w, 0, 1); });
    refused("'b' also drives 's'", [](Model& n, const Expr& s, const Expr& w, const Expr& b, const Expr&) { n.rate(s, w + b); n.rate(w, b); n.saturate(w, 0, 1); });
    refused("part of a vector input", [](Model& n, const Expr&, const Expr& w, const Expr&, const Expr&) {
        n.rate(w, n.control("push", Ball{2, 1})[0]);
        n.saturate(w, 0, 1);
    });
    refused("leave it no room", [](Model& n, const Expr&, const Expr& w, const Expr&, const Expr&) {
        n.rate(w, n.control("stuck", Interval{1, 1}));
        n.saturate(w, 0, 1);
    });
    refused("finite lo < hi", [](Model& n, const Expr&, const Expr& w, const Expr&, const Expr&) { n.saturate(w, 1, 1); });
    refused("finite lo < hi", [](Model& n, const Expr&, const Expr& w, const Expr&, const Expr&) { n.saturate(w, 0, hjb::kInfinity); });
    refused("finite lo < hi", [](Model& n, const Expr&, const Expr& w, const Expr&, const Expr&) { n.saturate(w, -hjb::kInfinity, 0); });
    refused("cannot be saturated", [](Model& n, const Expr&, const Expr&, const Expr&, const Expr&) { n.saturate(n.angle("h"), 0, 1); });

    Model weak;
    const Expr s = weak.state("s");
    weak.rate(s, weak.control("b", Interval{-1, 1}) + s);
    weak.saturate(s, 0, 2);
    const Game slope(weak, Goal::Avoid);
    const std::vector<double> end = {2};
    const int side[] = {1};
    const std::string message = slope.failure(pointAt(end), side);
    CHECK(message.find("'b' is too weak to stop 's' at its limit at s = 2") != std::string::npos, "%s", message.c_str());
    CHECK(slope.failure(pointAt(end)).empty(), "only on the limit");
    for (const int i : {1, -1}) {
        double drift = 3 * i, reach = 1;
        Game::saturated(i, drift, reach);
        CHECK(drift == 0 && reach == 0, "a rate that only points out becomes %g +- %g", drift, reach);
    }
}

/// On a limit, H is what the best inputs reach with the rates that stop there. One player moves the
/// state with limits, the other one the rest.
HJB_TEST(model_saturation_against_rates) {
    Random r(3);
    int tried = 0, wrong = 0, misjudged = 0, different = 0;
    for (int k = 0; k < 4000; ++k) {
        Model m;
        const Expr x = m.state("x"), v = m.state("v");
        const bool control = r.below(2);
        const double centre = r(-2, 2), radius = r(0.1, 3);
        const Expr lo = centre - radius + r.below(2) * 0.3 * x;
        const Expr d = m.disturbance("other", Interval{-1, 2});
        const Expr w = control ? m.control("w", Interval{lo, lo + 2 * radius}) : m.disturbance("w", Interval{lo, lo + 2 * radius});
        m.rate(x, v + x * d);
        m.rate(v, r(-2, 2) * (1 + r.below(2) * 0.2 * x) * w + r(-2, 2) * x - 0.1 * v * v);
        m.saturate(v, -1, 2);
        const Goal goal = Goal(r.below(4));
        const Game game(m, goal);
        const bool raises = control == (goal == Goal::Avoid);
        for (int i = 0; i < 10; ++i) {
            const int side[] = {0, r.below(3) - 1};
            const std::vector<double> at = {r(-2, 2), side[1] ? (side[1] > 0 ? 2 : -1) : r(-1, 2)}, p = r.vector(2, -1, 1);
            double low = hjb::kInfinity, high = -hjb::kInfinity, others[2], free[2];
            for (const int end : {0, 1}) {
                const double input = hjb::detail::evaluate(lo, pointAt(at)) + 2 * end * radius;
                const double rate = m.rates(at, {{"w", {input}}})[1] * p[1];
                low = std::min(low, rate);
                high = std::max(high, rate);
                others[end] = m.rates(at, {{"other", {end ? 2.0 : -1.0}}})[0] * p[0];
                const double values[] = {0, input};
                Point raw = pointAt(at);
                raw.w = values;
                free[end] = hjb::detail::evaluate(m.rates()[1], raw);
            }
            const hjb::InputValues own = {{"w", {hjb::detail::evaluate(lo, pointAt(at))}}}, other_input = {{"other", {0.5}}};
            hjb::InputValues all = own;
            all.insert(other_input.begin(), other_input.end());
            const hjb::InputValues none;
            different += game.rates(pointAt(at), control ? own : none, control ? other_input : all) != m.rates(at, all);
            const bool holds = !side[1] || std::min(free[0] * side[1], free[1] * side[1]) <= 0;
            misjudged += game.failure(pointAt(at), side).empty() != holds;
            if (!holds) continue;
            const double other = goal == Goal::Avoid ? std::min(others[0], others[1]) : std::max(others[0], others[1]);
            const double expected = other + (raises ? high : low);
            ++tried;
            wrong += !(std::fabs(game.hamiltonian(pointAt(at), p.data(), side) - expected) < 1e-12 * (1 + std::fabs(expected)));
        }
    }
    CHECK(tried > 20000 && wrong == 0, "%d of %d values of H are wrong", wrong, tried);
    CHECK(different == 0, "%d of the rates for given inputs are not those of the model", different);
    CHECK(misjudged == 0, "whether the input can hold the state is wrong %d times", misjudged);
}

// ---- what is refused ----------------------------------------------------------------

HJB_TEST(model_refuses_inputs_that_are_not_linear) {
    Model base;
    const Expr x = base.state("x");
    const Expr u = base.control("u", Interval{-1, 1}), d = base.disturbance("d", Interval{-1, 1});
    const hjb::Field table("table", {{0, 1, 2}}, {0, 1});
    const auto refused = [&](const Expr& rate, const std::string& part) {
        Model m = base;
        m.rate(x, rate);
        std::string message = "accepted";
        try { m.check(); } catch (const std::invalid_argument& e) { message = e.what(); }
        CHECK(message.find(part) != std::string::npos, "%s", message.c_str());
    };
    refused(1 + 2 * (u * d), "the term 'u * d' multiplies the inputs 'u' and 'd'");
    refused(x + cos(u), "the term 'cos(u)' is not linear in the input 'u'");
    refused(hjb::abs(u), "'abs(u)'");
    refused(u * u, "'u^2'");
    refused(u * (u + x), "'u * (u + x)'");
    refused(x / u, "'x / u'");
    refused(sqrt(u + 2), "'sqrt(u + 2)'");
    refused(hjb::max(u, 0), "'max(u, 0)'");
    refused(select(u < 0, 1, 2), "'select(u < 0, 1, 2)'");
    refused(table({x + u}), "'table(x + u)'");

    const auto accepted = [&](const Expr& rate, double at, double expected) {
        Model m = base;
        m.rate(x, rate);
        const Game game(m, Goal::Avoid);
        const std::vector<double> state = {at};
        const double p = 1;
        CHECK(near(game.hamiltonian(pointAt(state), &p), expected, 1e-14), "%s is fine: H = %g", rate.text().c_str(), game.hamiltonian(pointAt(state), &p));
    };
    accepted(select(x < 0, u, 2 * u + d) / (1 + x * x), 1, 0.5);
    accepted(select(x <= 1, u, 3 * u), 1, 1);
    accepted(select(x < 1, u, 3 * u), 1, 3);
    accepted(pow(x, 40) * pow(x, 40) + u, 1, 2);
    accepted(-(3 - u) * x, 2, -4);
    accepted(sin(u + x - u) + u, 0, 1);      // the input cancels
    accepted((x * u - u * x + 2) * d, 0, -2);
}

HJB_TEST(model_refuses_bad_input) {
    Model m, other;
    const Expr x = m.state("x"), h = m.angle("h"), foreign = other.state("foreign");
    const Expr u = m.control("u", Interval{-1, 1});
    const auto refused = [](const auto& fn, const char* part) {
        std::string message = "accepted";
        try { fn(); } catch (const std::invalid_argument& e) { message = e.what(); }
        CHECK(message.find(part) != std::string::npos, "%s", message.c_str());
    };
    refused([&] { m.state("x"); }, "'x' is used twice");
    refused([&] { m.control("x", Interval{0, 1}); }, "'x' is used twice");
    refused([&] { m.parameter("u", 1); }, "'u' is used twice");
    refused([&] { m.state(""); }, "name is empty");
    refused([&] { m.rate(x + 1, 0); }, "must be a state of this model, got 'x + 1'");
    refused([&] { m.rate(foreign, 0); }, "must be a state of this model");
    refused([&] { m.rate(x, foreign); }, "uses the state 'foreign', which belongs to another model");
    refused([&] { m.rate(x, other.parameter("k", 1)); }, "the parameter 'k', which belongs to another model");
    refused([&] { m.rate(x, other.control("w", Interval{0, 1})); }, "the input 'w', which belongs to another model");
    refused([&] { m.control("a", Interval{1, -1}); }, "swapped: lo = 1, hi = -1");
    refused([&] { m.control("a", Interval{x, x - 1}); }, "swapped");
    refused([&] { m.control("a", Interval{-u, 1}); }, "must not depend on inputs, but uses 'u'");
    refused([&] { m.control("a", Interval{0, foreign}); }, "belongs to another model");
    refused([&] { m.control("a", Interval{kNaN, 1}); }, "NaN");
    refused([&] { m.disturbance("a", Ball{2, -0.1}); }, "is negative");
    refused([&] { m.disturbance("a", Ball{0, 1}); }, "at least one component");
    refused([&] { m.parameter("p", kNaN); }, "not finite");
    refused([&] {
        Expr rate = x;
        for (int i = 0; i < 1001; ++i) rate = hjb::min(rate, x + i);
        m.rate(x, rate);
    }, "nested more than 1000 operations deep");
    const Expr zero = (x + h) - (h + x);
    refused([&] { m.rate(x, 1 / zero); }, "the rate of 'x': a formula divides by something that is always zero");
    refused([&] { m.control("a", Interval{-1, 1 / zero}); }, "the limits of 'a': a formula divides by");
    refused([&] { m.control("a", Interval{-1.7e308, 1.7e308}); }, "the limits of 'a': '1.7e+308 - (-1.7e+308)' is not a finite number");
    refused([&] { m.control("a", Ball{2, 1 / zero}); }, "the radius of 'a': a formula divides by");
    refused([&] { m.rate(x, 0.1 * h); }, "changes when the angle 'h' grows by 2 pi");
    refused([&] { m.rate(x, select(h > M_PI, h - 2 * M_PI, h)); }, "grows by 2 pi");
    refused([&] { m.rate(x, sin(h / 2)); }, "grows by 2 pi");
    refused([&] { m.rate(x, 100 * x + 1e-5 * h); }, "grows by 2 pi");
    m.rate(x, cos(h));
    refused([&] { m.check(); }, "the state 'h' has no rate");
    refused([&] { hjb::reach(m, x); }, "the state 'h' has no rate");
    refused([&] { m.rates({0, 0}, {}); }, "the state 'h' has no rate");
    refused([] { Model().check(); }, "there are no states");
    m.rate(h, u);
    m.check();
    refused([&] { m.rates({0}, {}); }, "needs 2 states, got 1");
    refused([&] { m.rates({0, 0}, {{"v", {0}}}); }, "no input 'v'");
    refused([&] { m.rates({0, 0}, {{"u", {0, 1}}}); }, "has 1 components, got 2");
    Model many;
    refused([&] { for (int i = 0; i < 65; ++i) many.state("x" + std::to_string(i)); }, "more than 64 states");
    refused([&] { for (int i = 0; i < 65; ++i) many.parameter("p" + std::to_string(i), 1); }, "more than 64 parameters");
    many.control("u", Ball{62, 1});
    refused([&] { many.control("v", Ball{3, 1}); }, "more than 64 input components");
    CHECK(many.control("w", Ball{2, 1}).size() == 2, "64 are allowed");
}

/// The two ends of the axis of an angle are the same state. A formula that differs there would
/// put a jump into the solution.
HJB_TEST(model_angles) {
    Model m;
    const Expr x = m.state("x"), h = m.angle("h"), g = m.angle("g"), k = m.parameter("k", 0), one = m.parameter("one", 1);
    const std::vector<double> four = {1, 5, 2, 3}, zeros = {0, 0, 0, 0};
    const hjb::Field polar("polar", {{0, 2 * M_PI, 4, true}}, four), half("half", {{0, M_PI, 4, true}}, four);
    const hjb::Field open("open", {{0, 2 * M_PI, 4}}, four), empty("empty", {{0, 1, 4}}, zeros);
    const auto period = [&](double p) { return hjb::Field("rounded", {{0, p, 4, true}}, four)({h}); };
    std::vector<Expr> chain;
    Expr sum;
    for (int i = 0; i < 7; ++i) sum += chain.emplace_back(m.angle("h" + std::to_string(i)));
    for (const Expr& e : {x * (pow(sin(h), 2) + pow(cos(h), 2)), atan2(sin(h), cos(h)) + pow(sin(h / 2), 2), sin(exp(x * cos(h))),
                          tan(h) + 1 / (2 + cos(h - g)), 1 / cos(h - 1e-7), hjb::abs(cos((h - g) / 2)), cos(9 * h), sin(sum),
                          select(sin(h) > 0.5, x, cos(h)), polar({h}), polar({x - 2 * h}), half({h}), polar({x}) * empty({cos(h)}),
                          period(6.28319), empty({atan2(sin(h), cos(h))})}) {
        std::string message;
        try { m.rate(x, e); } catch (const std::invalid_argument& error) { message = error.what(); }
        CHECK(message.empty(), "%s repeats %s", e.text().c_str(), message.c_str());
    }
    const auto refused = [&](const Expr& e, const char* part) { CHECK(rejects([&] { m.rate(x, e); }, part), "%s: %s", e.text().c_str(), part); };
    const char *advice = "use sin and cos of it", *table = "a periodic axis for it, with a period of 2 * M_PI";
    refused(x * x * sin(h) - 0.001 * h, advice);          // small beside the rest
    refused(k * h, advice);                               // k is 0 now, but set() can change it
    refused(cos(one * h), advice);
    refused(empty({x}) * h, advice);                      // and so can the table
    refused(sqrt(x - 1e6) * h, advice);                   // undefined for most x
    refused(select(x > 1e6, h, 0), advice);
    refused(sin((h - g) / 2), advice);                    // not if only one of them turns
    refused(open({h}), "the table 'open'");
    refused(open({h}), table);
    refused(empty({cos(h) * open({2 * h})}), "the table 'open'");
    refused(polar({h / 2}), table);
    refused(half({h * 0.75}), table);
    refused(polar({x * h}), table);
    refused(period(6.283), table);
}

/// Time is the same quantity in every model.
HJB_TEST(model_time_is_shared) {
    const Expr rate = Model().time() * 3;
    const Expr t = Model().time();
    CHECK(hjb::detail::derivative(rate, t).value.text() == "3", "d(3 t) / dt = %s", hjb::detail::derivative(rate, t).value.text().c_str());
    CHECK(hjb::detail::substitute(rate, {{t.node().get(), 2.0}}).constant() == 6, "t = 2");
}

/// What cancels in a formula may still be undefined somewhere, and limits that depend on
/// the state can cross. Both can only be seen at a state.
HJB_TEST(model_failures_at_a_state) {
    Model m;
    const Expr x = m.state("x"), y = m.state("y");
    m.rate(x, 0 * log(y) + m.control("u", Interval{-1, x}));
    m.rate(y, x / y * y + m.disturbance("d", Ball{2, y})[1]);
    const Game game(m, Goal::Reach);
    const auto at = [&](double a, double b) {
        const std::vector<double> state = {a, b};
        return game.failure(pointAt(state));
    };
    CHECK(at(1, 2).empty(), "x = 1, y = 2 is fine");
    CHECK(game.drift[1].text() == "x", "x / y * y becomes %s", game.drift[1].text().c_str());
    const auto fails = [&](double a, double b, const char* part) {
        const std::string message = at(a, b);
        CHECK(message.find(part) != std::string::npos, "%s", message.c_str());
    };
    fails(1, 0, "the rate of 'x' is not finite at x = 1, y = 0, t = 0");
    fails(-2, 1, "the upper limit of 'u' is below its lower limit at x = -2");
    Model q;
    const Expr s = q.state("s"), e = q.state("e");
    q.rate(s, e / s * s * q.control("u", Interval{-1, 1}));
    q.rate(e, q.control("v", Interval{s / 3, s * (1.0 / 3)}) + q.control("w", Interval{1, 1 + e}));
    const Game cancelled(q, Goal::Reach);
    int refusals = 0;
    for (int i = 1; i <= 100; ++i) refusals += !cancelled.failure(pointAt({double(i), 0})).empty();
    CHECK(refusals == 0, "limits that cross by round-off are fine");
    const auto failure = [&](const std::vector<double>& state) { return cancelled.failure(pointAt(state)); };
    CHECK(failure({0, 0}).find("the effect of 'u' on 's' is not finite at s = 0") != std::string::npos, "%s", failure({0, 0}).c_str());
    CHECK(failure({1, -1e-9}).find("the upper limit of 'w' is below") != std::string::npos, "%s", failure({1, -1e-9}).c_str());
    Model n;
    const Expr z = n.state("z");
    n.rate(z, n.disturbance("d", Ball{2, z})[1]);
    const std::vector<double> state = {-1};
    const std::string message = Game(n, Goal::Reach).failure(pointAt(state));
    CHECK(message.find("the radius of 'd' is negative at z = -1") != std::string::npos, "%s", message.c_str());
    Model o;
    const Expr v = o.state("v");
    o.rate(v, 0);
    o.control("idle", Interval{sqrt(v), 9});
    const std::string undefined = Game(o, Goal::Reach).failure(pointAt(state));
    CHECK(undefined.find("the lower bound for the upper limit of 'idle' is not finite at v = -1") != std::string::npos, "%s", undefined.c_str());
}

// ---- the rest of the interface -------------------------------------------------------

HJB_TEST(model_rates_in_numbers) {
    Model m;
    const Expr x = m.state("x"), y = m.state("y");
    const Expr k = m.parameter("k", 2);
    const Expr u = m.control("u", Interval{0, 2 * y});
    const auto d = m.disturbance("d", Ball{2, 1});
    m.rate(x, k * u + d[0]);
    m.rate(y, d[1] + m.time() * x);
    const auto centre = m.rates({1, 3}, {}, 4), given = m.rates({1, 3}, {{"u", {1}}, {"d", {0.5, -0.5}}}, 4);
    const double state[] = {1, 3}, changed[] = {5};
    Point at;
    at.x = state;
    at.t = 4;
    at.parameters = changed;
    const auto other = Game(m, Goal::Avoid).rates(at, {{"u", {1}}}, {{"d", {0.5, -0.5}}});
    CHECK(other[0] == 5.5 && other[1] == 3.5, "with another value of the parameter: %g, %g", other[0], other[1]);
    CHECK(centre[0] == 6 && centre[1] == 4, "inputs at their centres: %g, %g", centre[0], centre[1]);
    CHECK(given[0] == 2.5 && given[1] == 3.5, "given inputs: %g, %g", given[0], given[1]);
    CHECK(m.dim() == 2 && m.stateNames()[1] == "y" && m.states()[0].text() == "x" && m.rates()[0].text() == "k * u + d[0]", "states and rates");

    Model copy = m;
    copy.rate(x, 7);
    copy.state("extra");
    CHECK(m.dim() == 2 && m.rates({1, 3}, {}, 4)[0] == 6 && copy.dim() == 3, "a changed copy leaves the original as it was");
    m.rate(x, 8);
    CHECK(m.rates({1, 3}, {}, 4)[0] == 8, "a new rate is used");
}

// The algebra expands these to show that they repeat after a turn. That made them longer than it allows.
HJB_TEST(model_short_formulas_of_two_angles) {
    Model m;
    const Expr h = m.angle("h"), g = m.angle("g"), x = m.state("x");
    m.rate(h, sin(cos(3 * h + 2 * g)) + m.control("u", Interval{-1, 1}));
    m.rate(g, exp(cos(5 * h + 4 * g)));
    m.rate(x, cos(cos(3 * h) + x * sin(2 * h - 5 * g)));
    m.check();
    CHECK(near(m.rates({0.3, 0.7, 2}, {{"u", {0.5}}})[0], std::sin(std::cos(2.3)) + 0.5, 1e-12), "sin(cos(3 h + 2 g)) + u");
}

HJB_TEST(model_no_preference) {
    Model m;
    const Expr x = m.state("x"), y = m.state("y");
    const Expr u = m.control("u", Interval{0, 2});
    const auto d = m.disturbance("d", Ball{2, 1});
    m.disturbance("unused", Interval{0, 1});
    m.control("idle", Interval{0, 1});
    m.rate(x, u + d[0]);
    m.rate(y, 3 * u + d[1]);
    const Game game(m, Goal::Reach);
    const std::vector<double> state = {0, 0};
    const auto best = [&](double p0, double p1, double noise0 = 0, double noise1 = 0) {
        const double p[] = {p0, p1}, noise[] = {noise0, noise1};
        return game.bestInputs(pointAt(state), p, noise);
    };
    const auto kink = best(0.3, -0.1), clear = best(0.3, -0.11), flat = best(0, 0), noisy = best(1e-9, 1e-9, 1e-6, 0);
    CHECK(!controlClear(kink) && kink.control.at("u")[0] == 1 && disturbanceClear(kink), "3 * 0.1 - 0.3 is round-off: u stays at %g", kink.control.at("u")[0]);
    CHECK(controlClear(clear) && clear.control.at("u")[0] == 2, "a small difference is not: u = %g", clear.control.at("u")[0]);
    CHECK(!controlClear(flat) && !disturbanceClear(flat) && flat.disturbance.at("d")[0] == 0, "no gradient, no preference");
    CHECK(!disturbanceClear(noisy) && disturbanceClear(best(1e-9, 1e-9)), "a gradient below the given noise");
    CHECK(disturbanceClear(best(1e-9, 1, 1e-6, 0)) && !disturbanceClear(best(1e-9, 1, 0, 2)), "every state has its own noise");
    CHECK(controlClear(best(0, 1, 0, 0.5)) && !controlClear(best(0, 1, 0, 1.5)), "noise counts in proportion to the slope, however strong the input is");
    CHECK(game.terms.size() == 2, "%zu terms for two inputs with effect and two without", game.terms.size());
    for (const double angle : {0.0, 0.3, M_PI / 4}) {
        Model turned;
        const Expr a = turned.state("a"), b = turned.state("b");
        const auto w = turned.control("w", Ball{2, 1});
        turned.rate(a, std::cos(angle) * w[0] - std::sin(angle) * w[1]);
        turned.rate(b, std::sin(angle) * w[0] + std::cos(angle) * w[1]);
        const double p[] = {1, 0}, little[] = {0.95, 0}, much[] = {1.05, 0};
        const Game same(turned, Goal::Reach);
        CHECK(controlClear(same.bestInputs(pointAt(state), p, little)) && !controlClear(same.bestInputs(pointAt(state), p, much)), "a ball turned by %.2f", angle);
    }
    CHECK(disturbanceClear(best(1, 1)) && controlClear(best(1, 1)) && best(1, 1).disturbance.at("unused")[0] == 0.5, "an input without effect does not count");
}

// A scalar input comes back at its limit and not a rounding error beyond it, whatever the slope.
HJB_TEST(model_inputs_stay_within_their_limits) {
    Model m;
    const Expr x = m.state("x");
    m.rate(x, m.control("u", Interval{0, 7}));
    const Game game(m, Goal::Avoid);
    const std::vector<double> state = {0};
    Random random(3);
    int off = 0;
    for (int n = 0; n < 1000; ++n) {
        const double p = random(-1, 1), u = game.bestInputs(pointAt(state), &p).control.at("u")[0];
        off += u != (p > 0 ? 7 : 0);
    }
    CHECK(off == 0, "%d of 1000 inputs are not at a limit", off);
}

HJB_TEST(problem_refuses_bad_input) {
    Model m;
    const Expr x = m.state("x"), h = m.angle("h");
    const Expr u = m.control("u", Interval{-1, 1});
    m.rate(x, cos(h));
    m.rate(h, u);
    const auto refused = [](const auto& fn, const char* part) {
        std::string message = "accepted";
        try { fn(); } catch (const std::invalid_argument& e) { message = e.what(); }
        CHECK(message.find(part) != std::string::npos, "%s", message.c_str());
    };
    refused([&] { hjb::reach(m, 1); }, "the target is '1', which does not depend on a state");
    refused([&] { hjb::worst(m, m.time()); }, "the error is 't', which does not depend on a state");
    refused([&] { hjb::avoid(m, x - u); }, "the unsafe set must not depend on inputs");
    refused([&] { hjb::stay(m, Model().state("z")); }, "the allowed set uses the state 'z', which belongs to another model");
    refused([&] { hjb::reach(m, hypot(x, h) - 1); }, "changes when the angle 'h' grows by 2 pi");
    refused([&] { hjb::reach(m, x / (cos(h) - cos(h) * 1)); }, "the target: a formula divides by something that is always zero");
    refused([&] {
        Expr target = x;
        for (int i = 0; i < 1001; ++i) target = hjb::min(target, x + i);
        hjb::reach(m, target);
    }, "the target: a formula is nested more than 1000 operations deep");
    refused([&] { hjb::avoid(m, x).keepOut(x - 1); }, "avoid(model, min(unsafe, obstacle))");
    refused([&] { hjb::stay(m, x).keepOut(x - 1); }, "stay(model, max(allowed, -obstacle))");
    refused([&] { hjb::worst(m, x).keepOut(x - 1); }, "only for reach problems");
    refused([&] { hjb::reach(m, x).keepOut(1); }, "the obstacle is '1', which does not depend on a state");
    refused([&] { hjb::reach(m, x).keepOut(h); }, "the obstacle is 'h', which changes");
    hjb::Problem p = hjb::reach(m, x).keepOut(x - 1).keepOut(3 - x).atTheEndOnly();
    CHECK(p.obstacle()->text() == "min(x - 1, 3 - x)" && p.endOnly() && p.goal() == Goal::Reach, "two obstacles: %s", p.obstacle()->text().c_str());
    m.rate(x, 5);
    CHECK(p.model().rates()[0].text() == "cos(h)", "a problem keeps the model it was made with");
}

HJB_TEST(problem_description) {
    Model m;
    const Expr x = m.state("x"), y = m.state("y"), heading = m.angle("heading"), v = m.state("v");
    const Expr turn = m.control("turn", Interval{-1, 1}), push = m.control("push", Interval{-6, 2});
    const auto gust = m.disturbance("gust", Ball{2, 0.3});
    const auto own = m.control("own", Ball{2, 0.1});
    m.rate(x, v * cos(heading) + gust[0] + own[0]);
    m.rate(y, v * sin(heading) + gust[1] + own[1]);
    m.rate(heading, turn);
    m.rate(v, push);
    m.saturate(v, 0, 30);
    const std::string text = hjb::reach(m, hypot(x, y) - 1).keepOut(hjb::abs(x - 5) - 0.5).describe();
    CHECK(text ==
"The control wants to get into the target {sqrt(x^2 + y^2) - 1 <= 0},\n"
"never entering the obstacle {abs(x - 5) - 0.5 <= 0},\n"
"whatever the disturbance does.\n"
"\n"
"x' = v * cos(heading) + gust[0] + own[0]\n"
"y' = v * sin(heading) + gust[1] + own[1]\n"
"heading' = turn    (heading is an angle)\n"
"v' = push    (v stays within [0, 30])\n"
"control turn in [-1, 1]\n"
"control push in [-6, 2]\n"
"control |own| <= 0.1    (2 components)\n"
"disturbance |gust| <= 0.3    (2 components)\n"
"\n"
"With the time to go, V grows at the rate\n"
"v * cos(heading) * V_x + v * sin(heading) * V_y - 2 * V_v - abs(V_heading) - 4 * abs(V_v) + 0.2 * sqrt(V_x^2 + V_y^2)\n"
"gust, own act along the same directions and count as one input with the weight 0.2\n"
"The rates do not depend on x, y\n", "\n%s", text.c_str());

    Model n;
    const Expr z = n.state("z");
    n.rate(z, n.control("u", Interval{-1, 1}));
    n.control("idle", Interval{0, 0});
    const auto begins = [](const hjb::Problem& p, const std::string& expected) {
        const std::string got = p.describe();
        CHECK(got.compare(0, expected.size(), expected) == 0, "%s", got.substr(0, got.find('\n')).c_str());
    };
    begins(hjb::avoid(n, z), "The control wants to stay outside the unsafe set {z <= 0}.\n\nz' = u\n");
    begins(hjb::stay(n, z), "The control wants to remain in the allowed set {z <= 0}.\n");
    begins(hjb::worst(n, z), "The control wants to keep z small all the time.\n");
    begins(hjb::worst(n, z).atTheEndOnly(), "The control wants to make z small at the end of the horizon.\n");
    begins(hjb::avoid(n, z).atTheEndOnly(), "The control wants to be outside the unsafe set {z <= 0} at the end of the horizon.\n");
    const std::string moving = hjb::reach(n, z - n.time()).describe();
    CHECK(moving.find("Without influence on V: idle\nThe formulas change over time\n") != std::string::npos, "%s", moving.c_str());
    const std::string only_obstacle = hjb::reach(n, z).keepOut(z - n.time() - 1).describe();
    CHECK(only_obstacle.find("The formulas change over time\n") != std::string::npos, "an obstacle that moves");
}
