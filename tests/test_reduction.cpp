// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Mirror AI, Corp.

// Fewer states: what the algebra proves, what it refuses, and how the answer comes back to the
// original states. No GPU and no solver needed.

#include "reductions.hpp"

#include <array>
#include <chrono>
#include <limits>

using namespace test;
using hjb::Ball;
using hjb::Goal;
using hjb::Verdict;

namespace {

/// Two bodies in space, r1, v1, r2, v2, with their distance, closing speed and speed across.
struct Bodies {
    Model m;
    List s;
    Problem problem;
    explicit Bodies(double gravity)
        : problem([&] {
              for (const char* n : {"x1", "y1", "z1", "vx1", "vy1", "vz1", "x2", "y2", "z2", "vx2", "vy2", "vz2"}) s.push_back(m.state(n));
              const List u = m.control("u", Ball{3, 1.5}), d = m.disturbance("d", Ball{3, 0.5});
              for (std::size_t i = 0; i < 3; ++i) {
                  m.rate(s[i], s[3 + i]);
                  m.rate(s[3 + i], u[i] - (i == 2 ? gravity : 0));
                  m.rate(s[6 + i], s[9 + i]);
                  m.rate(s[9 + i], d[i] - (i == 2 ? gravity : 0));
              }
              return avoid(m, hypot(s[0] - s[6], s[1] - s[7], s[2] - s[8]) - 1);
          }()) {}
    std::vector<std::pair<std::string, Expr>> coordinates() const {
        const Expr r = hypot(s[0] - s[6], s[1] - s[7], s[2] - s[8]);
        Expr along = 0.0, square = 0.0;
        for (std::size_t i = 0; i < 3; ++i) {
            along += (s[i] - s[6 + i]) * (s[3 + i] - s[9 + i]) / r;
            square += pow(s[3 + i] - s[9 + i], 2);
        }
        return {{"r", r}, {"a", along}, {"b", sqrt(square - pow(along, 2))}};
    }
    static List inverse(const List& z) {
        List x(12, Expr(0.0));
        x[0] = z[0];
        x[3] = z[1];
        x[4] = z[2];
        return x;
    }
};

} // namespace

// ---- found and proved ------------------------------------------------------------------

// The relative motion of two vehicles, against the equations in the literature: H and the bounds of
// its slope, which must not know anything of a wind that cancels.
HJB_TEST(reduction_of_two_vehicles) {
    Pair s;
    s.a.drive(s.m, 5, 40 * sin(s.m.time()), -30);
    s.b.drive(s.m, 4, 40 * sin(s.m.time()), -30);
    const Plan plan = reduce(avoid(s.m, s.distance() - 5));
    CHECK(states(plan) == 3 && leafOf(plan).steps().size() == 2, "6 -> %d states in %zu steps", states(plan), leafOf(plan).steps().size());
    CHECK(leafOf(plan).problem().model().stateNames()[0] == "(x1 - x2 | h1 = 0)", "'%s'", leafOf(plan).problem().model().stateNames()[0].c_str());
    if (states(plan) != 3) return;
    const Game game(leafOf(plan).problem().model(), Goal::Avoid);
    Random r(1);
    double h = 0, bounds = 0, place = 0;
    for (int i = 0; i < 5000; ++i) {
        const Vector x = r.vector(6, -9, 9), p = r.vector(3, -2, 2), z = valuesOf(leafOf(plan).coordinates(), x);
        const double c = std::cos(x[2]), sn = std::sin(x[2]), dx = x[0] - x[3], dy = x[1] - x[4], psi = x[5] - x[2];
        place = std::max({place, std::fabs(z[0] - c * dx - sn * dy), std::fabs(z[1] - c * dy + sn * dx), std::fabs(z[2] - psi)});
        const double f0 = 5 - 4 * std::cos(psi), f1 = -4 * std::sin(psi);
        const double exact = f0 * p[0] + f1 * p[1] + std::fabs(z[1] * p[0] - z[0] * p[1] - p[2]) - std::fabs(p[2]);
        h = std::max(h, std::fabs(game.hamiltonian(pointAt(z, r(0, 9)), p.data()) - exact));
        double alpha[3];
        game.dissipation(pointAt(z), alpha);
        bounds = std::max({bounds, std::fabs(alpha[0] - std::fabs(f0) - std::fabs(z[1])),
                           std::fabs(alpha[1] - std::fabs(f1) - std::fabs(z[0])), std::fabs(alpha[2] - 2)});
    }
    CHECK(place < 1e-12, "in the frame of the first vehicle (%.0e)", place);
    CHECK(h < 1e-12 && bounds < 1e-12, "H differs by %.0e and the bounds by %.0e from the ones written by hand", h, bounds);
    CHECK(!leafOf(plan).problem().set().node()->dependence.time && !contains(leafOf(plan).problem().describe(), "over time"), "the wind is gone");
}

// H and the sets of a reduced problem are those of the original one along the coordinates.
HJB_TEST(reduction_keeps_the_question) {
    struct Case { const char* what; int to; Problem p; Plan plan; };
    std::vector<Case> cases;
    const auto add = [&](const char* what, int to, const Problem& p) { cases.push_back({what, to, p, reduce(p)}); };
    {
        Pair s;
        const List g = s.m.disturbance("gust", Ball{2, 0.7}), common = s.m.disturbance("common", Ball{2, 3.0});
        const Expr v = s.m.parameter("v", 5);
        s.a.drive(s.m, v, g[0] + common[0], g[1] + common[1]);
        s.b.drive(s.m, 4, common[0], common[1]);
        const Expr dx = s.b.x - s.a.x, dy = s.b.y - s.a.y;
        const Expr box = max(abs(dx * cos(s.a.h) + dy * sin(s.a.h)), abs(dy * cos(s.a.h) - dx * sin(s.a.h))) - 4;
        add("a target that is a box, two kinds of gusts", 3, reach(s.m, s.distance() - 1).keepOut(-box));
    }
    {
        Pair s;
        const Expr v = s.m.state("v"), w = s.m.state("w");
        s.a.drive(s.m, v);
        s.b.drive(s.m, w);
        s.m.rate(v, s.m.control("push", Interval{-6, 2}));
        s.m.rate(w, s.m.disturbance("pull", Interval{-1, 2}));
        add("two vehicles with speeds", 5, avoid(s.m, s.distance() - 2).atTheEndOnly());
        CHECK(leafOf(cases.back().plan).problem().model().stateNames()[3] == "v", "a state that stays the same keeps its name");
    }
    {
        Model m;
        const Expr x = m.state("x"), y = m.state("y"), X = m.state("X"), Y = m.state("Y");
        const List u = m.control("u", Ball{2, 1.0}), d = m.disturbance("d", Ball{2, 0.6});
        const auto flow = [](const Expr& a, const Expr& b, int i) { return i ? -0.1 + 0.4 * a + 0.1 * b : 0.3 + 0.2 * a - 0.5 * b; };
        m.rate(x, flow(x, y, 0) + u[0]);
        m.rate(y, flow(x, y, 1) + u[1]);
        m.rate(X, flow(X, Y, 0) + d[0]);
        m.rate(Y, flow(X, Y, 1) + d[1]);
        add("two boats in the same linear flow", 2, avoid(m, hypot(x - X, y - Y) - 1));
    }
    {
        Model m;
        const Expr x = m.state("x"), y = m.state("y"), s = m.state("s");
        m.rate(x, cos(0.3 * s));
        m.rate(y, sin(0.3 * s));
        m.rate(s, m.control("u", Interval{-1, 1}));
        add("a heading that is a length", 2, reach(m, hypot(x - 1, y) - 1));
    }
    {
        Model m;   // small frequencies, whose higher powers look like round-off
        List s;
        for (const char* n : {"x", "y", "h", "X", "Y", "H", "v", "V"}) s.push_back(m.state(n));
        const double degree = M_PI / 180;
        for (std::size_t k : {0, 3}) {
            const Expr speed = s[k ? 7 : 6];
            m.rate(s[k], speed * cos(degree * s[k + 2]));
            m.rate(s[k + 1], speed * sin(degree * s[k + 2]));
            m.rate(s[k + 2], k ? m.disturbance("turn2", Interval{-3, 3}) : m.control("turn1", Interval{-3, 3}));
            m.rate(speed, k ? m.disturbance("push2", Interval{-1, 1}) : m.control("push1", Interval{-1, 1}));
        }
        add("headings in degrees", 5, avoid(m, hypot(s[0] - s[3], s[1] - s[4]) - 5));
    }
    {
        Model m;   // along y' = 1, x' = h only x - y h stays the same
        const Expr x = m.state("x"), y = m.state("y"), h = m.state("h"), u = m.control("u", Interval{-1, 2}), w = m.disturbance("w", Interval{-1, 1});
        m.rate(x, y * u + h * w + sin(x - y * h));
        m.rate(y, w);
        m.rate(h, u);
        add("a motion that shears", 2, stay(m, abs(x - y * h) + abs(h) - 1));
    }
    {
        Model m;   // d moves x and y alike, which takes some algebra to see
        const Expr x = m.state("x"), y = m.state("y"), h = m.angle("h"), d = m.disturbance("shared", Interval{-1, 1});
        m.rate(x, m.control("u", Interval{-1, 1}) + d * pow(cos(h), 2) + d * pow(sin(h), 2));
        m.rate(y, d);
        m.rate(h, 1.0);
        add("two states with a shared input", 1, stay(m, abs(x - y) - 1));
        CHECK(!contains(leafOf(cases.back().plan).problem().describe(), "shared"), "the shared input is gone");
    }
    {
        Model m;   // an angle and a length in one state
        const Expr x = m.state("x"), h = m.angle("h");
        m.rate(h, 2 + m.control("u", Interval{-1, 1}));
        m.rate(x, 1 + 0.2 * sin(h - 3.7 * x));
        add("a wheel", 1, worst(m, cos(h - 3.7 * x)));
    }
    const Bodies space(9.81);
    add("two bodies", 6, space.problem);
    cases.push_back({"two bodies in the caller's coordinates", 3, space.problem, reduce(space.problem, space.coordinates(), Bodies::inverse)});
    for (const Case& c : cases) {
        const Differences d = compare(c.p, leafOf(c.plan));
        CHECK(states(c.plan) == c.to, "%s: %d -> %d states", c.what, c.p.model().dim(), states(c.plan));
        CHECK(d.h < 1e-8 && d.set < 1e-10, "    H differs by %.1e, the sets by %.1e", d.h, d.set);
    }
    {
        Model m;   // y is left out, although a formula divides by it
        const Expr x = m.state("x"), y = m.state("y");
        m.rate(x, x * y / y + m.control("u", Interval{-1, 1}));
        m.rate(y, 1.0);
        const Plan plan = reduce(reach(m, x));
        CHECK(states(plan) == 1 && compare(plan.original(), leafOf(plan)).h < 1e-9, "a state that cancels: %d", states(plan));
    }
    {
        Model m;   // the same where the states that are left out also appear in a difference
        const Expr x = m.state("x"), w = m.state("w"), y = m.state("y");
        m.rate(x, w * w + (x - w) * y / y + m.control("u", Interval{-1, 1}));
        m.rate(w, w * w);
        m.rate(y, 1 + y * y);
        const Plan plan = reduce(reach(m, x - w));
        CHECK(states(plan) == 1 && compare(plan.original(), leafOf(plan)).h < 1e-9, "x - w: %d", states(plan));
    }
    CHECK(!contains(leafOf(cases[0].plan).problem().describe(), "common"), "an input that acts on nothing any more is left out");
    CHECK(contains(leafOf(cases[7].plan).steps()[0].what, "only '(h - 3.7 * x)' matters"), "%s", leafOf(cases[7].plan).steps()[0].what.c_str());
}

/// A formula of some others, with few operations.
Expr randomFormula(Random& r, const List& z, int depth) {
    if (depth == 0 || r.below(5) == 0) return r.below(4) ? z[std::size_t(r.below(int(z.size())))] : Expr(r.below(5) - 2.0);
    const Expr a = randomFormula(r, z, depth - 1);
    const auto next = [&] { return randomFormula(r, z, depth - 1); };
    switch (r.below(9)) {
        case 0: case 1: return a + next();
        case 2: case 3: return a * next();
        case 4: return sin(a);
        case 5: return hjb::abs(a);
        case 6: return max(a, next());
        case 7: return select(a < next(), next(), 1.0);
        default: return a / sqrt(1 + pow(next(), 2));
    }
}

// Random games of one to three states, hidden among more states by a random linear map with whole
// numbers. No more and no fewer states may be left than of the game alone.
HJB_TEST(reduction_finds_hidden_games) {
    int games = 0, fewer = 0, more = 0, wrong = 0, reduced = 0;
    for (int seed = 0; seed < 150; ++seed) {
        Random size(static_cast<std::uint64_t>(seed));
        const int m = 1 + size.below(3), n = m + size.below(4);
        const auto game = [&](bool hidden) {
            Random r(static_cast<std::uint64_t>(seed) + 1000);
            const int count = hidden ? n : m;
            const std::size_t all = std::size_t(n);
            std::vector<Vector> A(all, Vector(all)), B = A;   // y = A x, x = B y
            for (std::size_t i = 0; i < A.size(); ++i) A[i][i] = B[i][i] = 1;
            for (int k = 0; hidden && k < 2 * n; ++k) {
                const std::size_t i = std::size_t(size.below(n)), j = std::size_t(size.below(n));
                const double c = size.below(3) - 1;
                if (i == j) continue;
                for (std::size_t l = 0; l < A.size(); ++l) A[i][l] += c * A[j][l];
                for (std::size_t l = 0; l < A.size(); ++l) B[l][j] -= c * B[l][i];
            }
            Model model;
            List x, y, rates;
            for (int i = 0; i < count; ++i) x.push_back(model.state("x" + std::to_string(i)));
            const auto times = [&](const std::vector<Vector>& M, const List& v) {
                List out(v.size());
                for (std::size_t i = 0; i < v.size(); ++i)
                    for (std::size_t j = 0; j < v.size(); ++j) out[i] += M[i][j] * v[j];
                return out;
            };
            y = times(A, x);
            const List z(y.begin(), y.begin() + m);
            const List u = model.control("u", Ball{2, 1 + pow(randomFormula(r, z, 1), 2)});
            const Expr d = model.disturbance("d", Interval{-1, 1 + hjb::abs(randomFormula(r, z, 1))});
            for (int i = 0; i < m; ++i)
                rates.push_back(randomFormula(r, z, 2) + randomFormula(r, z, 1) * u[0] + (r.below(3) - 1.0) * u[1] + r.below(2) * randomFormula(r, z, 1) * d);
            const Expr target = randomFormula(r, z, 2) + 7.3 * z[0];
            for (int i = m; i < count; ++i) rates.push_back(randomFormula(r, y, 2) + randomFormula(r, y, 1) * u[std::size_t(r.below(2))]);
            rates = times(B, rates);
            for (std::size_t i = 0; i < x.size(); ++i) model.rate(x[i], rates[i]);
            return avoid(model, target);
        };
        try {
            const Problem alone = game(false), hidden = game(true);
            const Plan a = reduce(alone), b = reduce(hidden);
            ++games;
            fewer += states(b) < states(a);
            more += states(b) > states(a);
            reduced += states(b) < n;
            const Differences d = compare(hidden, leafOf(b), 2, 50);
            wrong += !(d.h < 1e-5 && d.set < 1e-9) || contains(b.describe(), "report");
        } catch (const std::invalid_argument&) {}   // a formula divides by zero
    }
    CHECK(games > 130 && reduced > 90, "%d games, %d of them reduced", games, reduced);
    CHECK(fewer == 0 && more == 0, "%d with fewer states than the game alone, %d with more", fewer, more);
    CHECK(wrong == 0, "%d with another Hamiltonian or set", wrong);
}

// ---- refused ----------------------------------------------------------------------------

// Relative position in the frame of the first vehicle, with a term that spoils it. The message has
// to name it.
HJB_TEST(reduction_names_what_spoils_coordinates) {
    using Change = std::function<Problem(Pair&)>;
    const auto relative = [](const Change& change) {
        Pair s;
        const Problem p = change(s);
        const Expr dx = s.b.x - s.a.x, dy = s.b.y - s.a.y, h = s.a.h;
        return reduce(p, {{"ahead", dx * cos(h) + dy * sin(h)}, {"left", dy * cos(h) - dx * sin(h)}, {"turned", s.b.h - h}},
                      [](const List& z) { return List{0.0, 0.0, 0.0, z[0], z[1], z[2]}; });
    };
    const auto drive = [](Pair& s, const Expr& a, const Expr& b = 0.0) {
        s.a.drive(s.m, a);
        s.b.drive(s.m, 4, b);
    };
    const Plan fine = relative([&](Pair& s) {
        const List g = s.m.disturbance("gust", Ball{2, 1.0});
        s.a.drive(s.m, 5, g[0], g[1]);
        s.b.drive(s.m, 4);
        return avoid(s.m, s.distance() - 5);
    });
    CHECK(states(fine) == 3 && contains(leafOf(fine).problem().describe(), "|gust| <= 1"), "a round gust is no obstacle");
    const struct { const char* what; const char* name; Change change; } cases[] = {
        {"a square gust", "effect of 'gust", [&](Pair& s) {
             s.a.drive(s.m, 5, s.m.disturbance("gust x", Interval{-1, 1}), s.m.disturbance("gust y", Interval{-1, 1}));
             s.b.drive(s.m, 4);
             return avoid(s.m, s.distance() - 5);
         }},
        {"a zone of half speed, which fools every test of derivatives", "rate of 'ahead'", [&](Pair& s) {
             drive(s, select(s.a.x > 0, 2.5, 5.0));
             return avoid(s.m, s.distance() - 5);
         }},
        {"a wind for one vehicle", "rate of 'ahead'", [&](Pair& s) { drive(s, 5, 1); return avoid(s.m, s.distance() - 5); }},
        {"a table of the wind", "wind(", [&](Pair& s) {
             const hjb::Field wind("wind", {{-20, 20, 3}}, {0, 1, 0});
             drive(s, 5, wind({s.a.x}));
             return avoid(s.m, s.distance() - 5);
         }},
        {"a square fixed to the map", "the unsafe set", [&](Pair& s) {
             drive(s, 5);
             return avoid(s.m, max(abs(s.a.x - s.b.x), abs(s.a.y - s.b.y)) - 5);
         }},
        {"a wall for one vehicle", "the obstacle", [&](Pair& s) { drive(s, 5); return reach(s.m, s.distance() - 5).keepOut(s.a.x - 20); }},
        {"a turn rate that depends on the place", "effect of 'turn", [&](Pair& s) {
             drive(s, 5);
             s.m.rate(s.a.h, s.a.turn * (2 + sin(s.a.x)));
             return avoid(s.m, s.distance() - 5);
         }}};
    for (const auto& c : cases) CHECK(rejects([&] { relative(c.change); }, c.name), "%s: the message names \"%s\"", c.what, c.name);
}

HJB_TEST(reduction_refuses_bad_coordinates) {
    Model m, other;
    const Expr x = m.state("x"), y = m.state("y"), h = m.angle("h"), foreign = other.state("foreign");
    const List u = m.control("u", Ball{2, 1.0});
    m.rate(x, u[0]);
    m.rate(y, u[1]);
    m.rate(h, 1.0);
    const Expr size = m.parameter("size", 1);
    const Problem p = reach(m, hypot(x, y) - 1);
    const hjb::Field table("table", {{-1, 1, 3}}, {0, 1, 0});
    using Named = std::vector<std::pair<std::string, Expr>>;
    const auto line = [](const List& z) { return List{z[0], 0.0, 0.0}; };
    const auto says = [&](const Named& coordinates, const std::function<List(const List&)>& inverse, const char* part) {
        CHECK(rejects([&] { reduce(p, coordinates, inverse); }, part), "%s: \"%s\"", coordinates.empty() ? "none" : coordinates[0].second.text().c_str(), part);
    };
    const Expr r = hypot(x, y);
    CHECK(states(reduce(p, {{"r", r}}, line)) == 1 && contains(leafOf(reduce(p, {{"r", r}}, line)).steps()[0].what, "3 -> 1 state: the coordinate 'r'"), "the distance is fine");
    {   // What moves all states alike is gone, although the slopes of a distance are no numbers.
        Model both;
        const List q = {both.state("x"), both.state("y"), both.state("X"), both.state("Y")}, c = both.disturbance("common", Ball{2, 1.0}), v = both.control("v", Ball{2, 0.5});
        for (std::size_t i = 0; i < 4; ++i) both.rate(q[i], i < 2 ? c[i] + v[i] : c[i - 2]);
        const Expr apart = hypot(q[0] - q[2], q[1] - q[3]);
        const Plan one = reduce(avoid(both, apart - 1), {{"r", apart}}, [](const List& z) { return List{z[0], 0.0, 0.0, 0.0}; });
        CHECK(!contains(leafOf(one).problem().describe(), "common"), "a common disturbance is not in the equations of a distance");
    }
    says({}, line, "at least one");
    says({{"a", x}, {"b", y}, {"c", h}, {"d", x + y}}, line, "at most as many");
    says({{"r", r}}, nullptr, "inverse is empty");
    says({{"r", r}}, [](const List& z) { return List{z[0]}; }, "returns 1 states");
    says({{"r", r}}, [](const List& z) { return List{z[0], 0.0, 0.0, 0.0}; }, "returns 4 states");
    says({{"r", r}}, [&](const List& z) { return List{z[0], y, 0.0}; }, "another model");
    says({{"r", r}}, [&](const List& z) { return List{z[0] * m.time(), 0.0, 0.0}; }, "depend on time");
    says({{"r", r}}, [](const List& z) { return List{2 * z[0], 0.0, 0.0}; }, "'r' is '2 * r'");
    says({{"r", r}, {"s", r}}, line, "it cannot be shown that the inverse belongs to the coordinates: at the state that it gives, 's' is 'r'");
    says({{"h", h}}, [&](const List& z) { return List{0.0, 0.0, z[0] + M_PI}; }, "'h' is");   // half a turn off
    says({{"r", r}}, [calls = std::make_shared<int>(0)](const List& z) {
        return ++*calls % 2 ? List{z[0], 0.0, 0.0} : List{z[0]};
    }, "returns 1 states");   // an inverse that remembers something
    const Plan scaled = reduce(reach(m, hjb::abs(size * r * r) - 1), {{"s", size * r * r}}, [&](const List& z) { return List{sqrt(z[0] / size), 0.0, 0.0}; });
    CHECK(leafOf(scaled).problem().set().text() == "abs(s) - 1", "%s, because the sign of a parameter can change", leafOf(scaled).problem().set().text().c_str());
    says({{"r", foreign}}, line, "another model");
    says({{"r", r / size}}, [&](const List& z) { return List{z[0] * size, 0.0, 0.0}; }, "'r' is 'abs(r * size) / size'");
    says({{"r", r + u[0]}}, line, "must not depend on inputs");
    says({{"r", r + m.time()}}, line, "must not depend on time");
    says({{"r", max(r, 0.5)}}, line, "max()");
    says({{"r", select(x > 0, r, 2 * r)}}, line, "select()");
    says({{"r", table({r})}}, line, "the table 'table'");
    says({{"r", r + 0.5 * h}}, line, "grows by 2 pi");
    says({{"r", r + h * h}}, line, "grows by 2 pi");
    says({{"r", pow(atan2(y, x), 2)}}, line, "atan2() jumps");
    says({{"r", r + 0.5 * atan2(y, x)}}, line, "atan2() jumps");
    says({{"u", r}}, line, "the coordinate 'u' has the name of an input or a parameter of the model");
    says({{"size", r}}, line, "the coordinate 'size' has the name");
    says({{"r", r}, {"r", r}}, line, "'r' is used twice");
    // A square input does not fit the distance. The direction is missing, not only its value at one state.
    Model box;
    const Expr bx = box.state("x"), by = box.state("y");
    box.rate(bx, box.control("ux", Interval{-1, 1}));
    box.rate(by, box.control("uy", Interval{-1, 1}));
    CHECK(rejects([&] { reduce(reach(box, hypot(bx, by) - 1), {{"r", hypot(bx, by)}}, [](const List& z) { return List{z[0], 0.0}; }); }, "'ux'"),
          "a square input");
}

// The Hamiltonian contains the size of a net input, which can change its sign. Its square does not
// show that: here the control is stronger for x > 0 and weaker for x < 0, by the same amount.
HJB_TEST(reduction_sees_the_sign_of_an_input) {
    Model m;
    const Expr x = m.state("x"), y = m.state("y");
    m.rate(x, 0.0);
    const Expr u = m.control("u", Interval{-select(x > 0, 2, 0), select(x > 0, 2, 0)}), d = m.disturbance("d", Interval{-1, 1});
    m.rate(y, u + d);
    CHECK(states(reduce(reach(m, abs(y) - 1))) == 2, "%d states", states(reduce(reach(m, abs(y) - 1))));
    CHECK(rejects([&] { reduce(reach(m, abs(y) - 1), {{"y", y}}, [](const List& z) { return List{0.0, z[0]}; }); }, "the size of 'u' and 'd'"),
          "y alone is refused");
}

// ---- angles and limits --------------------------------------------------------------------

HJB_TEST(reduction_keeps_angles) {
    Model m;
    const Expr x = m.state("x"), y = m.state("y"), h = m.angle("h"), g = m.angle("g");
    m.rate(x, cos(h) + 0.5 * m.disturbance("wx", Interval{-1, 1}));
    m.rate(y, sin(h) + 0.5 * m.disturbance("wy", Interval{-1, 1}));
    m.rate(h, m.control("turn", Interval{-1, 1}));
    m.rate(g, 0.3);
    // Polar coordinates: as many as states that matter, although a box of inputs allows no fewer.
    const Problem p = avoid(m, hypot(x, y) - 1);
    const Plan polar = reduce(p, {{"r", hypot(x, y)}, {"bearing", atan2(y, x)}, {"h", h}},
                              [](const List& z) { return List{z[0] * cos(z[1]), z[0] * sin(z[1]), z[2], 0.0}; });
    const Model& small = leafOf(polar).problem().model();
    CHECK(states(polar) == 3 && !small.isAngle(0) && small.isAngle(1) && small.isAngle(2), "r is a length, the bearing and h are angles");
    const Differences d = compare(p, leafOf(polar));
    CHECK(d.h < 1e-8 && d.set < 1e-12, "H differs by %.1e", d.h);
    // Seen from the vehicle, the wind would turn.
    CHECK(rejects([&] {
        reduce(p, {{"r", hypot(x, y)}, {"bearing", atan2(y, x) - h}}, [](const List& z) { return List{z[0] * cos(z[1]), z[0] * sin(z[1]), 0.0, 0.0}; });
    }, "wx"), "not without the heading");

    Model gears;   // only 2 a - b matters, a whole number of turns of both
    const Expr a = gears.angle("a"), b = gears.angle("b");
    gears.rate(a, 1.0 + gears.control("u", Interval{-1, 1}));
    gears.rate(b, sin(2 * a - b));
    const Problem meshed = reach(gears, cos(2 * a - b));
    const Plan one = reduce(meshed);
    CHECK(states(one) == 1 && leafOf(one).problem().model().isAngle(0) && compare(meshed, leafOf(one)).h < 1e-9, "2 a - b: %s",
          leafOf(one).coordinates()[0].text().c_str());
}

// A vehicle that brakes for the one ahead. Where a speed stops at its limit depends on that speed,
// so it must stay a state, and keep the limit.
HJB_TEST(reduction_keeps_limits) {
    Model m;
    const Expr x = m.state("x"), v = m.state("v"), X = m.state("X"), V = m.state("V"), idle = m.state("idle");
    m.rate(x, v);
    m.rate(v, m.control("own", Interval{-6, 2}));
    m.rate(X, V);
    m.rate(V, m.disturbance("leader", Interval{-8, 2}));
    m.rate(idle, m.control("other", Interval{-1, 1}));
    m.saturate(v, 0, 30);
    m.saturate(idle, 0, 1);
    const Problem p = avoid(m, X - x);
    const Plan plan = reduce(p);
    CHECK(states(plan) == 3 && contains(leafOf(plan).problem().describe(), "v stays within [0, 30]"), "%d states, and v keeps its limits", states(plan));
    CHECK(leafOf(plan).problem().model().data().states[1].limits && !leafOf(plan).problem().model().data().states[2].limits, "the leader has none");
    const auto back = [](const List& z) { return List{0.0, z[1], z[0], z[1] + z[2], 0.0}; };
    CHECK(rejects([&] { reduce(p, {{"gap", X - x}, {"v", v}, {"opening", V - v}}, back); }, "a coordinate of its own"), "a relative speed is refused");
    CHECK(rejects([&] { reduce(p, {{"gap", X - x}, {"w", v + X - x}, {"V", V}}, [](const List& z) { return List{0.0, z[1] - z[0], z[0], z[2], 0.0}; }); },
                  "a coordinate of its own"), "a speed mixed with the gap as well");
    CHECK(!contains(plan.describe(), "Not applied"), "nothing else is proposed: moving both speeds would move their limits");
    // A scale of its own for the speed moves the limits along.
    const Plan scaled = reduce(p, {{"gap", X - x}, {"w", -log(1 + v)}, {"V", V}}, [](const List& z) { return List{0.0, exp(-z[1]) - 1, z[0], z[2], 0.0}; });
    const auto limits = leafOf(scaled).problem().model().data().states[1].limits;
    CHECK(limits && near(limits->lo, -std::log(31.0), 1e-12) && limits->hi == 0, "-log(1 + v) stays within [%.4f, %.4f]", limits ? limits->lo : 0, limits ? limits->hi : 0);
    CHECK(rejects([&] { reduce(p, {{"gap", X - x}, {"w", pow(v - 5, 2)}, {"V", V}}, [](const List& z) { return List{0.0, 5 + sqrt(z[1]), z[0], z[2], 0.0}; }); }, "saturate"),
          "a scale that turns around is refused");
}

// ---- which coordinates ----------------------------------------------------------------------

// Both frames give the same answer, but seen from the vehicle that turns fast everything moves fast.
HJB_TEST(reduction_takes_the_slower_frame) {
    for (const double fast : {0.2, 5.0}) {
        Model m;
        const Vehicle a(m, "1", true, 1), b(m, "2", false, fast);
        a.drive(m, 5);
        b.drive(m, 5);
        const Plan plan = reduce(avoid(m, hypot(a.x - b.x, a.y - b.y) - 5));
        const std::string text = leafOf(plan).coordinates()[0].text();
        CHECK(states(plan) == 3 && contains(text, fast > 1 ? "cos(h1)" : "cos(h2)"), "turn rates 1 and %g: %s", fast, text.c_str());
    }
    // Close by, the speeds count, but over some distance the turn rates do.
    Model m;
    const Vehicle a(m, "1", true, 1.15), b(m, "2", false, 1);
    a.drive(m, 5);
    b.drive(m, 4);
    const std::string text = leafOf(reduce(avoid(m, hypot(a.x - b.x, a.y - b.y) - 5))).coordinates()[0].text();
    CHECK(contains(text, "cos(h2)"), "the frame of the slower one that turns less: %s", text.c_str());
}

// What is found but not applied has to be told, and so do the conditions of what is applied.
HJB_TEST(reduction_describes_itself) {
    const Bodies s(0);
    const Plan plan = reduce(s.problem);
    const std::string text = plan.describe();
    for (const char* part : {"12 -> 6 states", "(x1 - x2) = x1 - x2", "(x1 - x2)' = (vx1 - vx2)", "Not applied", "from 6 to 3", "a distance"})
        CHECK(contains(text, part), "\"%s\"", part);
    CHECK(leafOf(plan).steps()[0].assumptions.empty() && plan.relation() == hjb::Relation::Exact, "no conditions");
    const Plan given = reduce(s.problem, s.coordinates(), Bodies::inverse);
    const auto conditionsOf = [](const Plan& p) { return leafOf(p).steps()[0].assumptions; };
    CHECK(conditionsOf(given).size() == 2 && contains(conditionsOf(given)[0], "where 'r', 'a' and 'b' have no slope") &&
              contains(conditionsOf(given)[1], "the slopes of 'r', 'a' and 'b' depend on each other"), "two conditions for the caller's coordinates");
    CHECK(contains(given.describe(), "- z2)^2)    (never below 0)\n    a = "), "and what is known about r");
    Problem at_the_end = s.problem;
    const auto conditions = [&](const Problem& p) { return leafOf(reduce(p, s.coordinates(), Bodies::inverse)).steps()[0].assumptions[0]; };
    CHECK(contains(conditions(s.problem), "inside the set") && !contains(conditions(at_the_end.atTheEndOnly()), "inside the set"),
          "a set does not hide a hole in the grid if only the end counts");
    const std::string equations = leafOf(given).problem().describe();
    CHECK(contains(equations, "b' = u[1] - a / r * b - d[1]"), "short equations");

    {   // Conditions that hold are not worth a word.
        Pair pair;
        pair.a.drive(pair.m, 5);
        pair.b.drive(pair.m, 4);
        const Problem p = avoid(pair.m, pair.distance() - 5);
        const Expr dx = pair.b.x - pair.a.x, dy = pair.b.y - pair.a.y, h = pair.a.h;
        CHECK(conditionsOf(reduce(p, {{"ahead", dx * cos(h) + dy * sin(h)}, {"left", dy * cos(h) - dx * sin(h)}, {"turned", pair.b.h - h}},
                                  [](const List& z) { return List{0.0, 0.0, 0.0, z[0], z[1], z[2]}; })).empty(), "none for the relative position");
        const auto polar = conditionsOf(reduce(p, {{"r", pair.distance()}, {"b", atan2(dy, dx) - h}, {"turned", pair.b.h - h}},
                                               [](const List& z) { return List{0.0, 0.0, 0.0, z[0] * cos(z[1]), z[0] * sin(z[1]), z[2]}; }));
        CHECK(polar.size() == 1 && contains(polar[0], "'r' and 'b' have no slope"), "one for a distance and a direction");

        Model line;
        const Expr x = line.state("x"), y = line.state("y");
        line.rate(x, line.control("u", Interval{-1, 1}) + x * x * x);   // x can become infinite
        line.rate(y, x);
        const Problem q = reach(line, y - 1);
        const Plan exponential = reduce(q, {{"w", exp(x)}, {"y", y}}, [](const List& z) { return List{log(z[0]), z[1]}; });
        CHECK(conditionsOf(exponential).empty() && contains(exponential.describe(), "w = exp(x)    (never below 0)"), "none for exp(x), and nothing is left out");
        const Expr u = line.data().inputs[0].components[0];
        line.rate(x, u);
        line.rate(y, hjb::abs(x));
        const auto folded = conditionsOf(reduce(reach(line, y - 1), {{"w", hjb::abs(x)}, {"y", y}}, [](const List& z) { return z; }));
        CHECK(folded.size() == 1 && contains(folded[0], "'w' has no slope"), "one for abs(x)");

        // One state in other coordinates.
        Model one;
        const Expr s = one.state("s"), turn = one.control("turn", Interval{-1, 1});
        one.rate(s, turn);
        const auto other = [&](const Expr& set, const Expr& z, const std::function<Expr(const Expr&)>& back) {
            return reduce(reach(one, set), {{"z", z}}, [&](const List& c) { return List{back(c[0])}; });
        };
        const Plan square = other(s * s - 1, s * s, [](const Expr& z) { return sqrt(z); });
        CHECK(conditionsOf(square).size() == 1 && contains(conditionsOf(square)[0], "the states where the slope of 'z' is 0 are") &&
                  contains(conditionsOf(square)[0], "a distance does better there than its square"), "the slope of s^2 is 0 at 0");
        const Plan bell = other(s * s - 1, 1 / (1 + s * s), [](const Expr& z) { return sqrt(1 / z - 1); });
        CHECK(contains(bell.describe(), "(never below 0)    (never above 1)"), "1 / (1 + s^2) has two ends");
        const Plan cosine = other(hjb::abs(cos(s)) - 0.1, cos(s), [](const Expr& z) { return atan2(sqrt(1 - z * z), z); });
        CHECK(leafOf(cosine).problem().set().text() == "abs(z) - 0.1", "cos(s) can be negative: %s", leafOf(cosine).problem().set().text().c_str());
        const Plan clearance = other(hjb::abs(s) - 1, hjb::abs(s) - 0.5, [](const Expr& z) { return z + 0.5; });
        CHECK(leafOf(clearance).problem().set().text() == "z - 0.5", "|s| - 1 for a clearance |s| - 0.5: %s", leafOf(clearance).problem().set().text().c_str());
    }

    Model m;
    const Expr x = m.state("x"), a = m.state("a"), b = m.state("b"), c = m.state("c");
    m.rate(x, 1.0);
    m.rate(a, a * hjb::abs(x));   // finite as long as x is
    m.rate(b, a * b);             // both are left out, and their product can grow without limit
    m.rate(c, sqrt(1 + c * c));
    const Expr d = m.state("d");
    m.rate(d, -1 / d);            // cannot go on once it is 0
    const Plan dropped = reduce(reach(m, x));
    CHECK(states(dropped) == 1 && leafOf(dropped).steps()[0].assumptions.size() == 1, "%d state, one condition", states(dropped));
    CHECK(contains(dropped.describe(), "provided that 'b' and 'd' stay finite"), "that b and the rate of d do not become infinite");

    Model disc;     // turning about a point beside the origin moves no state at a constant rate
    const Expr dx = disc.state("x"), dy = disc.state("y");
    const List du = disc.control("u", Ball{2, 1.0});
    disc.rate(dx, du[0]);
    disc.rate(dy, du[1]);
    CHECK(contains(reduce(reach(disc, hypot(dx - 1, dy - 2) - 1)).describe(), "can go down from 2 to 1"), "a disc beside the origin");

    Model spiral;   // s' = 1, z' = z changes nothing, but the library knows no exponential motions
    const Expr s0 = spiral.state("s"), z0 = spiral.state("z"), u0 = spiral.control("u", Interval{-1, 1});
    spiral.rate(s0, u0);
    spiral.rate(z0, z0 * u0 + exp(s0) * sin(z0 * exp(-s0)));
    const Plan grows = reduce(reach(spiral, abs(z0 * exp(-s0)) - 1));
    CHECK(states(grows) == 2 && contains(grows.describe(), "s' = 1, z' = z, so 's' can be 0, but the library cannot write down"), "an exponential motion is mentioned");
    const Plan written = reduce(grows.original(), {{"w", z0 * exp(-s0)}}, [](const List& z) { return List{0.0, z[0]}; });
    CHECK(leafOf(written).problem().model().rates()[0].text() == "sin(w)", "and used if the caller writes it down: w' = %s",
          leafOf(written).problem().model().rates()[0].text().c_str());

    Model same;
    const Expr y = same.state("y");
    same.rate(y, same.control("u", Interval{-1, 1}));
    const Problem small = reach(same, y);
    CHECK(states(reduce(small)) == 1 && leafOf(reduce(small)).steps().empty() && contains(reduce(small).describe(), "No smaller problem"),
          "nothing to do");
    const Expr z = same.state("z");
    same.rate(z, 0.0);
    CHECK(states(reduce(reach(same, y + z - z - y + 1))) == 2, "a set that is the same everywhere is left alone");
    CHECK(contains(reduce(reach(same, y + z - z - y + 1).keepOut(y)).describe(), "the target is '1' at every state, so no smaller problem was looked for"), "and that is said");
    CHECK(contains(reduce(reach(same, (y + z) - (z + y) + same.time())).describe(), "the target is 't' at every state"), "nor one that changes over time");
    same.rate(z, 1e307 * pow(z, 64));   // its derivative is larger than any number
    const Plan stopped = reduce(reach(same, y + z));
    CHECK(states(stopped) == 2 && contains(stopped.describe(), "had to stop: a coefficient is too large"), "a problem that is too much for the algebra");
    // A name that is taken already.
    const Expr w = same.disturbance("(y - z)", Interval{-1, 1});
    same.rate(z, w);
    CHECK(leafOf(reduce(reach(same, y - z))).problem().model().stateNames()[0] == "(y - z)'", "a name for an input and a state");
}

// Two bodies whose distance comes in through a formula with thousands of terms, such as a gust that falls off smoothly. A product that is not
// multiplied out was another one with each sign, and the relative position was not found.
HJB_TEST(reduce_through_products_that_stay_products) {
    Model m;
    const Expr x = m.state("x"), y = m.state("y"), X = m.state("X"), Y = m.state("Y"), square = pow(x - X, 2) + pow(y - Y, 2);
    const auto u = m.control("u", Ball{2, 1});
    const Expr d = m.disturbance("d", Interval{-1, 1});
    m.rate(y, u[1]);
    m.rate(X, 0.5);
    m.rate(Y, 0.0);
    for (int n = 1; n <= 4; ++n) {
        m.rate(x, u[0] + pow(max(0.0, min(1 - square / 9, 1)), n) * d);
        const Plan p = reduce(avoid(m, sqrt(square) - 1));
        CHECK(states(p) == 2, "the gust to the power of %d: %d states", n, states(p));
    }
    // Two smooth steps: the angle is not found. That there may be more is said.
    Model turning;
    const Expr a = turning.state("a"), b = turning.state("b"), h = turning.angle("h"), A = turning.state("A"), B = turning.state("B");
    const Expr ahead = cos(h) * (A - a) + sin(h) * (B - b), left = cos(h) * (B - b) - sin(h) * (A - a);
    const auto step = [](const Expr& s) { return pow(max(0.0, min(s, 1)), 3) * (10 - 15 * max(0.0, min(s, 1)) + 6 * pow(max(0.0, min(s, 1)), 2)); };
    turning.rate(h, turning.control("turn", Interval{-1, 1}));
    turning.rate(a, cos(h));
    turning.rate(b, sin(h));
    turning.rate(A, step(ahead / 5) * step(left / 3) * turning.disturbance("d", Interval{-1, 1}));
    turning.rate(B, 0.0);
    const Plan part = reduce(avoid(turning, hypot(ahead, left) - 1));
    CHECK(states(part) == 2 || contains(part.describe(), "too many terms when it is multiplied out, so there may be a smaller problem"), "%d states: %s", states(part), part.describe().c_str());
}

// Fractions inside fractions. The search took minutes and up to 16 GB for some of them.
HJB_TEST(reduce_gives_up_in_time) {
    Model m;
    const Expr x = m.state("x"), y = m.state("y"), h = m.angle("h"), X = m.state("X"), Y = m.state("Y");
    const Expr f = cos(h) * (X - x) + sin(h) * (Y - y);
    const auto saturated = [](const Expr& z, int k) { return pow(z, k) / (1 + pow(z, k + 1)); };
    Expr gain = saturated(saturated(f, 3), 5);
    gain = gain / (1 + abs(gain));
    const Expr e = m.disturbance("e", Interval{-1, 1});
    const auto run = m.disturbance("run", Ball{2, 1});
    m.rate(x, 5 * cos(h) - gain * e * sin(h));
    m.rate(y, 5 * sin(h) + gain * e * cos(h));
    m.rate(h, m.control("u", Interval{-1, 1}));
    m.rate(X, run[0]);
    m.rate(Y, run[1]);
    const auto begin = std::chrono::steady_clock::now();
    const Plan p = reduce(avoid(m, hypot(X - x, Y - y) - 1));
    const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - begin).count();
    CHECK(states(p) == 2 || contains(p.describe(), "had to stop: the formulas have too many terms"), "%d states after %.1f s", states(p), seconds);
    CHECK(seconds < 120, "%.1f s", seconds);
}

// The coordinate at fault is the one that mixes the state with another one.
HJB_TEST(reduce_names_the_coordinate_that_mixes_a_limit) {
    Model m;
    const Expr x = m.state("x"), v = m.state("v");
    m.rate(x, v);
    m.rate(v, m.control("u", Interval{-2, 3}));
    m.saturate(v, -1, 2);
    std::string message = "accepted";
    try {
        reduce(avoid(m, abs(x) - 0.5), {{"X", x + v}, {"v", v}}, [](const List& z) { return List{z[0] - z[1], z[1]}; });
    } catch (const std::invalid_argument& e) { message = e.what(); }
    CHECK(contains(message, "no other one contains, but 'X' is '"), "%s", message.c_str());
}

// ---- the test that does not trust the algebra --------------------------------------------------

HJB_TEST(reduction_test_finds_mistakes) {
    const auto model = [](double top, double speed, double turn, bool y_too) {
        Model m;
        const Expr x = m.state("x"), v = m.state("v");
        m.rate(x, speed * v + (y_too ? 0.1 * v * v : Expr(0.0)));
        m.rate(v, m.control("u", Interval{-turn, turn}) + 0.5);
        if (top > 0) m.saturate(v, 0, top);
        return m;
    };
    const auto states_of = [](const Model& m) { return m.states(); };
    const Model right = model(3, 1, 2, false);
    const List x = states_of(right);
    Problem p = reach(right, x[0]);
    p.keepOut(x[1] - 2);
    const auto finds = [&](const Model& m, bool set, bool obstacle, const char* what) {
        const List y = states_of(m);
        Problem q = reach(m, y[0] + (set ? 0.01 * hjb::abs(y[1]) : Expr(0.0)));
        q.keepOut(y[1] - (obstacle ? 2.1 : 2.0));
        int tested = 0;
        const std::string message = hjb::detail::contradiction(p, q, x, tested);
        CHECK(what[0] ? contains(message, what) : tested > 1000 && message.empty(), "%d states: %s", tested, message.empty() ? "no difference" : message.c_str());
    };
    finds(right, false, false, "");
    finds(model(3, 1.01, 2, false), false, false, "Hamiltonian");
    finds(model(3, 1, 1.99, false), false, false, "Hamiltonian");
    finds(model(3, 1, 2, true), false, false, "Hamiltonian");
    finds(model(0, 1, 2, false), false, false, "Hamiltonian");   // the limits are lost
    finds(right, true, false, "the target");
    finds(right, false, true, "the obstacle");
    // The players change sides.
    Model swapped;
    const Expr a = swapped.state("x"), v = swapped.state("v");
    swapped.rate(a, v);
    swapped.rate(v, swapped.disturbance("u", Interval{-2, 2}) + 0.5);
    swapped.saturate(v, 0, 3);
    finds(swapped, false, false, "Hamiltonian");

    // Mistakes that only show at other values of a parameter, at other times or far away.
    const auto line = [](const std::function<Expr(const Expr& x, const Expr& k, const Expr& t)>& rate) {
        Model m;
        const Expr x = m.state("x"), k = m.parameter("k", 2);
        m.rate(x, rate(x, k, m.time()) + m.control("u", Interval{-1, 1}));
        return reach(m, x);
    };
    const Problem origin = line([](const Expr&, const Expr& k, const Expr&) { return k; });
    const struct { const char* what; Problem p; } hidden[] = {
        {"2 for k", line([](const Expr&, const Expr&, const Expr&) { return 2.0; })},
        {"a rate that starts later", line([](const Expr&, const Expr& k, const Expr& t) { return k + select(t < 1, 0, 0.1); })},
        {"a rate that changes far away", line([](const Expr& x, const Expr& k, const Expr&) { return k + select(x < 50, 0, 0.1); })}};
    for (const auto& h : hidden) {
        int tested = 0;
        CHECK(contains(hjb::detail::contradiction(origin, h.p, origin.model().states(), tested), "Hamiltonian"), "%s", h.what);
    }
    // Digits that are lost are no mistake: exp(x) - 1 is -1 for x = -40.
    Model lossy;
    const Expr p1 = lossy.state("x"), p2 = lossy.state("y");
    lossy.rate(p1, lossy.control("u", Interval{-1, 1}));
    lossy.rate(p2, p1);
    const Plan scaled = reduce(reach(lossy, p2 * p2 + p1 * p1 - 1), {{"e", exp(p1) - 1}, {"y", p2}}, [](const List& z) { return List{log(1 + z[0]), z[1]}; });
    CHECK(states(scaled) == 2 && leafOf(scaled).steps()[0].assumptions.empty(), "exp(x) - 1 as a coordinate");
    lossy.rate(p2, p2 * lossy.disturbance("d", Interval{-1, 1}));
    const Plan positive = reduce(reach(lossy, p1 + hjb::abs(p2) - p2), {{"w", log(p2)}, {"x", p1}}, [](const List& z) { return List{z[1], exp(z[0])}; });
    CHECK(states(positive) == 2 && leafOf(positive).problem().set().text() == "x", "states without coordinates are no test");
    // And where almost no state has finite formulas, there is no test.
    Model narrow;
    const Expr q1 = narrow.state("x"), q2 = narrow.state("y");
    narrow.rate(q1, sqrt(q1 - 99.9) + narrow.control("u", Interval{-1, 1}));
    narrow.rate(q2, 0.0);
    const Plan untested = reduce(reach(narrow, q1 - 100));
    CHECK(states(untested) == 1 && contains(untested.describe(), "could not be tested"), "a formula that is finite almost nowhere");
}

// ---- answers in the original states ---------------------------------------------------------------

namespace {

/// A solution that is known in advance: W(z) = |z - c| - 1 with the policy slope 2 (z - c) and errors.
class KnownSolution : public hjb::detail::PolicySolution {
public:
    KnownSolution(Problem p, Vector centre, std::vector<hjb::GridAxis> axes = {})
        : problem_(std::move(p)), centre_(std::move(centre)), game_(problem_.model(), problem_.goal()) {
        std::array<double, hjb::kMaxDim> lo{}, hi{};
        std::array<int, hjb::kMaxDim> points{};
        std::array<hjb::BoundaryType, hjb::kMaxDim> edges{};
        for (std::size_t i = 0; i < centre_.size(); ++i) {
            const bool angle = problem_.model().isAngle(int(i));
            const hjb::GridAxis axis = !axes.empty() ? axes[i] : angle ? hjb::GridAxis{0, 2 * M_PI, 4} : hjb::GridAxis{-1e3, 1e3, 5};
            lo[i] = axis.min;
            hi[i] = axis.max;
            points[i] = axis.points;
            edges[i] = angle ? hjb::BoundaryType::Periodic : hjb::BoundaryType::ExtrapolateClamped;
        }
        grid_ = hjb::Grid::create(int(centre_.size()), lo, hi, points, edges);
    }

    const Problem& problem() const override { return problem_; }
    double horizon() const override { return 7; }
    bool settled() const override { return false; }
    hjb::Bounds value(const Vector& z) const override { return covers(z) ? hjb::Bounds{cut ? -INFINITY : distance(z) - 1, distance(z) - 1} : hjb::Bounds{}; }
    Verdict verdict(const Vector& z, double margin) const override {
        return !covers(z) ? Verdict::OutsideGrid : distance(z) - 1 > margin ? Verdict::Guaranteed : Verdict::Undecided;
    }
    Verdict verdictOverBox(const Vector& lo, const Vector& hi, double) const override {
        asked_lo = lo;
        asked_hi = hi;
        return covers(lo) && covers(hi) ? over_box : Verdict::OutsideGrid;
    }
    Vector gradient(const Vector& z) const override {
        if (!covers(z)) throw std::out_of_range("outside the grid");
        Vector q = z;
        for (std::size_t i = 0; i < q.size(); ++i) q[i] = flat ? 0 : (z[i] - centre_[i]) / distance(z);
        return q;
    }
    hjb::BestInputs inputs(const Vector& z, double remaining) const override {
        const hjb::detail::Policy p = policy(z, remaining);
        Point at = pointAt(z, p.time);
        hjb::BestInputs best = game_.bestInputs(at, p.slope.data(), p.noise.data());
        if (p.stuck) for (const auto& i : best.control) best.clear[i.first] = false;
        return best;
    }
    hjb::detail::Policy policy(const Vector& z, double remaining) const override {
        Vector q = gradient(z);
        if (!followed.slope.empty()) return followed;
        for (double& v : q) v *= 2;
        return {q, Vector(z.size(), noise), 7 - remaining, torn};
    }
    hjb::ArrivalKind arrivalKind() const override { return hjb::ArrivalKind::TravelTime; }
    double arrival(const Vector& z) const override { return 10 * distance(z); }
    std::string report() const override { return "the small report"; }
    Moment moment(const Vector& z, double remaining) const override { return {distance(z) - 1, gradient(z), remaining}; }
    Vector times() const override { return {0, 3, 7}; }
    double errorBetweenTimes(double height) const override { return 2 * height; }
    Extent extent() const override { return {1, 2, 3}; }
    double solvedFor() const override { return 7; }
    double cellOfValue(const Vector& z) const override { return 0.1 * distance(z); }
    OfSets cellOfSets(const Vector& z, double time) const override { return {time * distance(z), 1}; }
    const hjb::Grid& grid() const override { return grid_; }
    const hjb::ArrayND& values() const override { return empty_; }
    const hjb::ArrayND& arrivals() const override { return empty_; }

    double noise = 0;
    bool flat = false;
    bool torn = false;              // the control is, between two inputs that are equally good
    bool cut = false;               // only an upper bound of V is known
    hjb::detail::Policy followed;   // instead, if it has a slope
    Verdict over_box = Verdict::Undecided;
    mutable Vector asked_lo, asked_hi;

private:
    bool covers(const Vector& z) const {
        for (std::size_t i = 0; i < z.size(); ++i)
            if (grid_.bdry[i] != hjb::BoundaryType::Periodic && !(z[i] >= grid_.min[i] && z[i] <= grid_.max[i])) return false;
        return true;
    }
    double distance(const Vector& z) const {
        double sum = 0;
        for (std::size_t i = 0; i < z.size(); ++i) sum += (z[i] - centre_[i]) * (z[i] - centre_[i]);
        return std::sqrt(sum);
    }
    Problem problem_;
    Vector centre_;
    Game game_;
    hjb::Grid grid_;
    hjb::ArrayND empty_;
};

} // namespace

HJB_TEST(lift_of_a_known_answer) {
    Pair s;
    const Expr fuel = s.m.state("fuel"), pump = s.m.control("pump", Interval{0, 1});   // of no interest
    s.m.rate(fuel, pump);
    const List gust = s.m.disturbance("gust", Ball{2, 1 + 0.1 * s.m.time()}), common = s.m.disturbance("common", Ball{2, 1.0});
    const Expr wind = 1 + 0.2 * s.m.time();
    s.a.drive(s.m, 5, wind + gust[0] + common[0], gust[1] + common[1]);
    s.b.drive(s.m, 4, wind + common[0], common[1]);
    const Problem p = avoid(s.m, s.distance() - 5);
    const Plan plan = reduce(p);
    const auto known = std::make_shared<KnownSolution>(leafOf(plan).problem(), Vector{1, -2, 0.5});
    const auto v = lifted(p, leafOf(plan), known);
    const auto exact = [&](const Vector& x) { return known->value(valuesOf(leafOf(plan).coordinates(), x)).lower; };
    const Game game(s.m, Goal::Avoid);
    Random r(3);
    double value = 0, slope = 0, input = 0;
    int unclear = 0;
    for (int k = 0; k < 1000; ++k) {
        const Vector x = r.vector(7, -9, 9);
        value = std::max({value, std::fabs(v->value(x).lower - exact(x)), std::fabs(v->arrival(x) - 10 * (exact(x) + 1))});
        const Vector p_lifted = v->gradient(x);
        for (std::size_t i = 0; i < 7; ++i) {
            Vector up = x, down = x;
            up[i] += 1e-6;
            down[i] -= 1e-6;
            slope = std::max(slope, std::fabs((exact(up) - exact(down)) / 2e-6 - p_lifted[i]));
        }
        // The best inputs of the original model for this slope, without the common gust, which acts on nothing.
        const hjb::BestInputs best = v->inputs(x, 2.0), direct = game.bestInputs(pointAt(x, 5.0), p_lifted.data());
        for (const auto& pair : {std::make_pair(&best.control, &direct.control), std::make_pair(&best.disturbance, &direct.disturbance)})
            for (const auto& i : *pair.first)
                for (std::size_t c = 0; c < i.second.size(); ++c)
                    if (i.first != "common" && i.first != "pump") input = std::max(input, std::fabs(i.second[c] - pair.second->at(i.first)[c]));
        unclear += !controlClear(best) || !disturbanceClear(best);
        input = std::max(input, std::fabs(std::hypot(best.disturbance.at("gust")[0], best.disturbance.at("gust")[1]) - 1.5));
    }
    CHECK(value < 1e-10, "V and the arrival time differ by %.1e", value);
    CHECK(slope < 1e-6, "the slope by %.1e from difference quotients", slope);
    CHECK(input < 1e-9 && unclear == 0, "the inputs of the original model by %.1e, unclear in %d states", input, unclear);
    const Vector x = {1, 2, 0.3, 4, 1, -0.4, 0};
    CHECK(near(v->inputs(x, 1).control.at("pump")[0], 0.5, 1e-12), "the middle for an input that acts on nothing");
    CHECK(v->inputs(x, 1).control.count("turn1") && v->inputs(x, 1).disturbance.count("common"), "all inputs of the original model");
    CHECK(v->problem().model().dim() == 7 && v->horizon() == 7 && !v->settled() && v->arrivalKind() == hjb::ArrivalKind::TravelTime, "the rest is passed on");
    const auto& details = dynamic_cast<const hjb::detail::Details&>(*v);
    const auto moment = details.moment(x, 2);
    CHECK(moment.value == exact(x) && moment.slope == v->gradient(x) && moment.growth == 2 && details.times().size() == 3 && details.solvedFor() == 7 && details.errorBetweenTimes(4) == 8 &&
              details.extent().cell == 1 && details.extent().height == 2 && details.extent().least_margin == 3 &&
              near(details.cellOfValue(x), 0.1 * (exact(x) + 1), 1e-12) && near(details.cellOfSets(x, 3).set, 3 * (exact(x) + 1), 1e-12), "and what a filter asks for");
    CHECK(contains(v->report(), "7 -> 4") && contains(v->report(), "the small report"), "both parts of the report");
    CHECK(v->verdict(x, 0.0) == Verdict::Guaranteed && v->verdict(x, 1e9) == Verdict::Undecided, "the margin is passed on");
    known->cut = true;
    CHECK(std::isinf(v->value(x).lower) && v->value(x).upper > 0, "what is not known stays unknown");
    known->cut = false;
    known->noise = 100;   // no entry of the slope is larger than its error
    CHECK(!controlClear(v->inputs(x, 1)) && !disturbanceClear(v->inputs(x, 1)) && v->inputs(x, 1).control.at("turn1")[0] == 0, "errors are passed on");
    known->noise = 0;
    known->torn = true;
    CHECK(!controlClear(v->inputs(x, 1)) && disturbanceClear(v->inputs(x, 1)) && v->inputs(x, 1).control.at("turn1")[0] != 0, "and so is a tie");
    known->torn = false;
    known->flat = true;
    CHECK(!controlClear(v->inputs(x, 1)) && v->inputs(x, 1).disturbance.at("gust")[0] == 0, "without a slope there is no preference");
    CHECK(rejects([&] { v->value({1, 2, 3}); }, "needs 7 values") && rejects([&] { v->verdictOverBox({0, 0, 0}, {1, 1, 1}, -1); }, "needs 7 values"), "a state of the wrong size");
}

// The image of a box is no box. The library must take one that contains it.
HJB_TEST(lift_of_a_box) {
    Pair s;
    s.a.drive(s.m, 5);
    s.b.drive(s.m, 4);
    const Problem p = avoid(s.m, s.distance() - 5);
    const Plan plan = reduce(p);
    const auto known = std::make_shared<KnownSolution>(leafOf(plan).problem(), Vector{0, 0, 0});
    const auto v = lifted(p, leafOf(plan), known);
    Random r(5);
    int outside = 0;
    double loose = 0;
    for (int k = 0; k < 300; ++k) {
        const double size = k % 3 ? 0.1 : 3;
        const Vector lo = r.vector(6, -9, 9);
        Vector hi = lo;
        for (double& h : hi) h += r(0, size);
        v->verdictOverBox(lo, hi, -1);
        double widest = 0;
        Vector seen_lo(3, INFINITY), seen_hi(3, -INFINITY);
        for (int i = 0; i < 300; ++i) {
            Vector x = lo;
            for (std::size_t j = 0; j < 6; ++j) x[j] = r.below(3) ? r(lo[j], hi[j]) : r.below(2) ? lo[j] : hi[j];
            const Vector z = valuesOf(leafOf(plan).coordinates(), x);
            for (std::size_t j = 0; j < 3; ++j) {
                outside += !(z[j] >= known->asked_lo[j] && z[j] <= known->asked_hi[j]);
                seen_lo[j] = std::min(seen_lo[j], z[j]);
                seen_hi[j] = std::max(seen_hi[j], z[j]);
                widest = std::max(widest, known->asked_hi[j] - known->asked_lo[j]);
            }
        }
        if (size < 1) for (std::size_t j = 0; j < 3; ++j) loose = std::max(loose, known->asked_hi[j] - known->asked_lo[j] - (seen_hi[j] - seen_lo[j]));
    }
    CHECK(outside == 0, "%d coordinates outside the box that was asked for", outside);
    CHECK(loose < 2, "at most %.2f larger than needed for boxes of 0.1", loose);
    const double inf = std::numeric_limits<double>::infinity();
    CHECK(rejects([&] { v->verdictOverBox({1, 0, 0, 0, 0, 0}, {0, 0, 0, 0, 0, 0}, -1); }, "lo > hi, or NaN, for 'x1'") &&
              rejects([&] { v->verdictOverBox({NAN, 0, 0, 0, 0, 0}, {0, 0, 0, 0, 0, 0}, -1); }, "'x1'"), "a box that is none");
    CHECK(v->verdictOverBox({-inf, 0, 0, 0, 0, 0}, {0, 0, 0, 0, 0, 0}, -1) == Verdict::OutsideGrid, "an endless box");
}

// A state without coordinates has no answer, and says so.
HJB_TEST(lift_without_coordinates) {
    Model m;
    const Expr x = m.state("x"), u = m.control("u", Interval{-1, 1});
    m.rate(x, x * u);
    const Problem p = reach(m, x - 0.2).keepOut(x + 0.5);
    const Plan plan = reduce(p, {{"z", log(x)}}, [](const List& z) { return List{exp(z[0])}; });
    CHECK(leafOf(plan).problem().model().rates()[0].text() == "u", "z' = %s", leafOf(plan).problem().model().rates()[0].text().c_str());
    const auto v = lifted(p, leafOf(plan), std::make_shared<KnownSolution>(leafOf(plan).problem(), Vector{0}));
    CHECK(near(v->value({std::exp(3.0)}).lower, 2, 1e-12) && near(v->gradient({std::exp(3.0)})[0], std::exp(-3.0), 1e-12), "x = e^3");
    CHECK(v->verdict({NAN}, -1) == Verdict::OutsideGrid && std::isinf(v->value({NAN}).lower) && std::isinf(v->value({NAN}).upper), "NaN is no state");
    CHECK(v->verdictOverBox({-1.0}, {2.0}, -1) == Verdict::OutsideGrid, "a box around 0 has no logarithm");
    CHECK(throws<std::out_of_range>([&] { v->gradient({-1.0}); }) && throws<std::out_of_range>([&] { v->inputs({NAN}, 1); }) &&
              throws<std::out_of_range>([&] { v->arrival({-1.0}); }), "and no slope, inputs or arrival time");
    // The sets alone tell what a state without coordinates is about.
    CHECK(v->verdict({-1.0}, -1) == Verdict::NotGuaranteed && v->value({-1.0}).lower == 0.5, "x = -1 is in the obstacle");
    CHECK(v->verdict({-0.2}, -1) == Verdict::Guaranteed && v->value({-0.2}).upper == -0.3 && v->arrival({-0.2}) == 0, "x = -0.2 is in the target");
    CHECK(!controlClear(v->inputs({-0.2}, 1)), "where no input is better than another");
    CHECK(v->verdictOverBox({-0.3}, {-0.1}, -1) == Verdict::Guaranteed && v->verdictOverBox({-2.0}, {-1.0}, -1) == Verdict::NotGuaranteed, "nor do boxes in them");
    CHECK(rejects([&] { v->verdictOverBox({1.0}, {1.0, 2.0}, -1); }, "got 2"), "a box with corners that differ in size");

    // A root ends at 0, and beyond that there is neither a coordinate nor a value.
    const auto root = [&](const Expr& target, const Expr& obstacle) {
        const Problem q = reach(m, target).keepOut(obstacle);
        const Plan half = reduce(q, {{"z", sqrt(x)}}, [](const List& z) { return List{z[0] * z[0]}; });
        return lifted(q, leafOf(half), std::make_shared<KnownSolution>(leafOf(half).problem(), Vector{0}, std::vector<hjb::GridAxis>{{0.01, 9, 100}}));
    };
    CHECK(root(x - 0.2, 5 - x)->verdictOverBox({-1.0}, {1.0}, -1) == Verdict::OutsideGrid, "a box that is partly without coordinates");
    CHECK(root(sqrt(x) - 2, 5 - x)->verdictOverBox({-1.0}, {0.1}, -1) == Verdict::OutsideGrid, "a set that is not defined all over the box");
    CHECK(root(x - 0.2, 5 - sqrt(x))->verdict({-1.0}, -1) == Verdict::OutsideGrid, "an obstacle that is not defined");
}

// The slope that the inputs follow has an error in every entry, and what cancels in the gains must not
// carry it along: the same relative state, turned, gets the same inputs, as clear as in the smaller
// problem. The effect of the inputs is compared, because a ball can be turned.
HJB_TEST(lift_of_unclear_inputs) {
    struct Case { const char* what; Problem p; Plan plan; bool unclear; std::vector<hjb::GridAxis> axes; };
    std::vector<Case> cases;
    {
        Model m;   // pushes along its heading, slips sideways
        const Expr vx = m.state("vx"), vy = m.state("vy"), h = m.angle("h");
        const Expr push = m.control("push", Interval{-1, 1}), gust = m.disturbance("gust", Interval{-0.1, 0.1});
        const Expr along = vx * cos(h) + vy * sin(h), slip = vy * cos(h) - vx * sin(h), side = 0.004 * along + gust;
        m.rate(vx, push * cos(h) - side * sin(h));
        m.rate(vy, push * sin(h) + side * cos(h));
        m.rate(h, 0.0);
        const Problem p = avoid(m, 2 - slip);
        cases.push_back({"a heading", p, reduce(p), false, {}});
    }
    {
        Pair s;
        const List g = s.m.disturbance("gust", Ball{2, 0.7}), own = s.m.control("own", Ball{2, 0.2});
        s.a.drive(s.m, 5, g[0], g[1]);
        s.b.drive(s.m, 4, own[0], own[1]);
        const Problem p = avoid(s.m, s.distance() - 1);
        cases.push_back({"two vehicles, with gusts", p, reduce(p), true, {}});
    }
    {
        const Bodies s(9.81);
        cases.push_back({"two bodies", s.problem, reduce(s.problem, s.coordinates(), Bodies::inverse), false, {{0.01, 99, 5}, {-99, 99, 5}, {0.01, 99, 5}}});
    }
    for (const Case& c : cases) {
        const hjb::Leaf& leaf = leafOf(c.plan);
        const std::size_t n = std::size_t(c.p.model().dim()), m = leaf.coordinates().size();
        const auto known = std::make_shared<KnownSolution>(leaf.problem(), Vector(m), c.axes);
        const auto v = lifted(c.p, leaf, known);
        Random r(11);
        int flags = 0, unclear = 0;
        double effect = 0;
        for (int k = 0; k < 4000; ++k) {
            const Vector x = r.vector(int(n), -3, 3), z = valuesOf(leaf.coordinates(), x);
            known->followed.slope = r.vector(int(m), -1, 1);
            known->followed.noise.clear();
            for (double& q : known->followed.slope) {
                q *= std::pow(10.0, -r(0, 4));
                known->followed.noise.push_back((k % 2 ? 3e-3 : 0.3) * std::fabs(q));
            }
            const hjb::BestInputs small = known->inputs(z, 1), full = v->inputs(x, 1);
            flags += controlClear(small) != controlClear(full) || disturbanceClear(small) != disturbanceClear(full);
            unclear += !controlClear(small) || !disturbanceClear(small);
            const auto all = [](const hjb::BestInputs& b) {
                hjb::InputValues out = b.control;
                out.insert(b.disturbance.begin(), b.disturbance.end());
                return out;
            };
            const Vector dz = leaf.problem().model().rates(z, all(small)), dx = c.p.model().rates(x, all(full));
            Vector up = x, down = x;
            for (std::size_t j = 0; j < n; ++j) {
                up[j] += 1e-5 * dx[j];
                down[j] -= 1e-5 * dx[j];
            }
            const Vector z_up = valuesOf(leaf.coordinates(), up), z_down = valuesOf(leaf.coordinates(), down);
            for (std::size_t i = 0; i < m; ++i)   // along the slope: a direction in which it is flat does not matter
                effect = std::max(effect, std::fabs((z_up[i] - z_down[i]) / 2e-5 - dz[i]) * (std::fabs(known->followed.slope[i]) > 0));
        }
        CHECK(flags == 0 && (unclear > 100) == c.unclear, "%s: %d of 4000 states are clear in one problem only, %d in none", c.what, flags, unclear);
        CHECK(effect < 1e-5, "    the rates of the coordinates differ by %.1e", effect);
    }
}

// The speed across the line to the origin, sqrt(v^2 - along^2), is 0 on a course straight to it. Round-off
// makes that the root of a negative number at every third state.
HJB_TEST(lift_where_a_root_is_zero_but_for_round_off) {
    Model m;
    const Expr x = m.state("x"), y = m.state("y"), vx = m.state("vx"), vy = m.state("vy");
    const auto u = m.control("u", Ball{2, 1.0}), d = m.disturbance("d", Ball{2, 0.1});
    m.rate(x, vx);
    m.rate(y, vy);
    m.rate(vx, u[0] + d[0]);
    m.rate(vy, u[1] + d[1]);
    const Expr r = hypot(x, y), along = (x * vx + y * vy) / r, across = sqrt(vx * vx + vy * vy - along * along);
    const Problem p = avoid(m, r - 1);
    const Plan plan = reduce(p, {{"r", r}, {"along", along}, {"across", across}}, [](const List& z) { return List{z[0], 0.0, z[1], z[2]}; });
    const auto v = lifted(p, leafOf(plan), std::make_shared<KnownSolution>(leafOf(plan).problem(), Vector{0, 0, 0}, std::vector<hjb::GridAxis>{{0.8, 8, 37}, {-4, 4, 41}, {0.05, 4.05, 41}}));
    int roots = 0, missing = 0;
    double worst = 0;
    for (double a = 0; a < 2 * M_PI; a += 0.01) {
        const Vector state = {3 * std::cos(a), 3 * std::sin(a), -1.1 * std::cos(a), -1.1 * std::sin(a)};
        roots += std::isnan(valuesOf({across}, state)[0]);
        missing += v->verdict(state, 0) == Verdict::OutsideGrid;
        worst = std::max(worst, std::fabs(v->value(state).lower - (std::hypot(3, 1.1, 0.05) - 1)));
    }
    CHECK(roots > 50 && missing == 0 && worst < 1e-9, "%d roots of negative numbers, %d states without an answer, V wrong by at most %.1e", roots, missing, worst);
    CHECK(v->verdict({0, 0, 1, 0}, 0) == Verdict::NotGuaranteed && std::isinf(v->value({0, 0, 1, 0}).lower), "at r = 0, along is undefined, and only the set decides");

    // Where it is exactly 0, it has no slope. For inputs and filters, that of one side has to do.
    const Vector straight = {3, 0, -1, 0};
    const auto& details = dynamic_cast<const hjb::detail::Details&>(*v);
    const Vector q = {3 / std::hypot(3, 1, 0.05), -1 / std::hypot(3, 1, 0.05), 0.05 / std::hypot(3, 1, 0.05)};
    CHECK(throws<std::out_of_range>([&] { v->gradient(straight); }), "no gradient");
    for (const Vector& p : {details.slopeBeside(straight), details.moment(straight, 1).slope})
        CHECK(near(p[0], q[0], 1e-3) && near(p[2], q[1], 1e-3) && near(std::fabs(p[3]), q[2], 1e-3), "over x %.5f, vx %.5f, vy %+.5f (exact %.5f, %.5f, +-%.5f)", p[0], p[2], p[3], q[0], q[1], q[2]);
    const hjb::BestInputs best = v->inputs(straight, 1);
    CHECK(near(best.control.at("u")[0], q[1] / std::hypot(q[1], q[2]), 1e-4) && near(std::hypot(best.control.at("u")[0], best.control.at("u")[1]), 1, 1e-12) && !controlClear(best) && !disturbanceClear(best),
          "the input for one side: %.4f, %+.4f", best.control.at("u")[0], best.control.at("u")[1]);

    // On a grid so fine that the root of the round-off is not small beside a cell, there is no answer.
    const auto fine = lifted(p, leafOf(plan), std::make_shared<KnownSolution>(leafOf(plan).problem(), Vector{0, 0, 0}, std::vector<hjb::GridAxis>{{0.8, 8, 3}, {-4, 4, 3}, {5e-7, 1e-3, 1001}}));
    missing = 0;
    for (double a = 0; a < 2 * M_PI; a += 0.01) missing += fine->verdict({3 * std::cos(a), 3 * std::sin(a), -1.1 * std::cos(a), -1.1 * std::sin(a)}, 0) == Verdict::OutsideGrid;
    CHECK(missing == roots, "a cell of 1e-6: %d states without an answer", missing);

    // A state that has no such coordinate still has none.
    const Plan log = reduce(avoid(m, x - 1), {{"w", hjb::log(x)}, {"vx", vx}}, [](const List& z) { return List{exp(z[0]), 0.0, z[1], 0.0}; });
    const auto w = lifted(log.original(), leafOf(log), std::make_shared<KnownSolution>(leafOf(log).problem(), Vector{0, 0}, std::vector<hjb::GridAxis>{{-1, 3, 41}, {-4, 4, 41}}));
    CHECK(w->verdict({2, 0, 0, 0}, 0) != Verdict::OutsideGrid && std::isinf(w->value({-1e-9, 0, 0, 0}).lower), "log(x) for x < 0");
    Model line;
    const Expr q1 = line.state("q"), s = line.state("s");
    line.rate(q1, s);
    line.rate(s, line.control("u", Interval{-1, 1}));
    const Plan ratio = reduce(avoid(line, q1 - 1), {{"q", q1}, {"s / q", s * (1 / q1)}}, [](const List& z) { return List{z[0], z[1] * z[0]}; });
    const auto g = lifted(ratio.original(), leafOf(ratio), std::make_shared<KnownSolution>(leafOf(ratio).problem(), Vector{0, 0}, std::vector<hjb::GridAxis>{{-1, 3, 41}, {-4, 4, 41}}));
    CHECK(std::isfinite(g->value({0.1, 0}).lower) && std::isinf(g->value({0, 0}).lower), "0 / 0");
    // Nor has every coordinate a slope on one side: that of a root is infinite at its end.
    const Plan root = reduce(avoid(line, q1 - 1), {{"w", sqrt(q1)}, {"s", s}}, [](const List& z) { return List{z[0] * z[0], z[1]}; });
    const auto h = lifted(root.original(), leafOf(root), std::make_shared<KnownSolution>(leafOf(root).problem(), Vector{0, 0}, std::vector<hjb::GridAxis>{{0.05, 3.05, 31}, {-4, 4, 41}}));
    CHECK(throws<std::out_of_range>([&] { dynamic_cast<const hjb::detail::Details&>(*h).slopeBeside({0, 1}); }), "nor beside a root");
}

// Beside the end of a coordinate, a grid can leave out states in the middle of the others. They get an
// answer from the sets, or that of the end of the axis if it is less than a cell away.
HJB_TEST(lift_in_a_gap) {
    Model m;
    const Expr x = m.state("x"), y = m.state("y"), h = m.angle("h");
    m.rate(x, cos(h));
    m.rate(y, sin(h));
    m.rate(h, m.control("turn", Interval{-1, 1}));
    const Expr r = hypot(x, y);
    std::shared_ptr<KnownSolution> known;
    const auto answer = [&](const Problem& p, double begin, double centre = 0) {
        const Plan plan = reduce(p, {{"r", r}, {"bearing", atan2(y, x) - h}}, [](const List& z) { return List{z[0], 0.0, -z[1]}; });
        known = std::make_shared<KnownSolution>(leafOf(plan).problem(), Vector{centre, 0}, std::vector<hjb::GridAxis>{{begin, begin + 5, 51}, {0, 2 * M_PI, 8}});
        return lifted(p, leafOf(plan), known);
    };
    const auto is = [](Verdict got, Verdict expected, const char* what) { CHECK(got == expected, "%s", what); };
    const Verdict yes = Verdict::Guaranteed, no = Verdict::NotGuaranteed, open = Verdict::Undecided, off = Verdict::OutsideGrid;

    const auto target = answer(reach(m, r - 1), 0.9, 0.9);
    is(target->verdict({0.85, 0, 0}, -1), yes, "just below the axis, in the target");
    is(target->verdict({0, 0.1, 2}, -1), yes, "deep inside");
    is(target->verdict({0, 0, 0}, -1), yes, "at its centre");
    is(target->verdict({7, 0, 0}, -1), off, "beyond the upper end");
    is(target->verdict({0.85, 0, 0}, 0.5), open, "in the target, but closer to its edge than the margin");
    CHECK(target->arrival({0.3, 0, 0}) == 0 && near(target->value({0.3, 0, 0}).upper, -0.7, 1e-12) && std::isinf(target->value({0.3, 0, 0}).lower), "arrived, with V <= -0.7");
    CHECK(near(target->inputs({0.3, 0, 0}, 1).control.at("turn")[0], 0, 1e-12) && !controlClear(target->inputs({0.3, 0, 0}, 1)), "nothing left to do");
    CHECK(throws<std::out_of_range>([&] { target->inputs({7, 0, 0}, 1); }) && throws<std::out_of_range>([&] { target->gradient({0.3, 0, 0}); }), "no inputs off the grid, and no slope");
    is(target->verdictOverBox({0.1, 0.1, 0}, {0.3, 0.3, 6}, -1), yes, "a box in the gap");
    is(target->verdictOverBox({-0.3, -0.3, 0}, {0.3, 0.3, 6}, -1), yes, "around the centre");
    is(target->verdictOverBox({0.5, 0, 0}, {1.3, 0, 0}, -1), open, "a box on both sides is as good as its part on the grid");
    is(target->verdictOverBox({0.5, 0, 0}, {7, 0, 0}, -1), off, "or off it");
    CHECK(contains(target->report(), "'r' below 0.9 are left out") && contains(target->report(), "below -0.1"), "both are reported");
    // Below the target at the edge, V only has a bound: 0.9 - 1 = -0.1.
    const hjb::Bounds deep = target->value({1.1, 0, 0.1}), high = target->value({2.5, 0, 0.1});
    CHECK(std::isinf(deep.lower) && near(deep.upper, -0.1, 1e-12) && high.lower == high.upper, "V in [%g, %g] near the gap, %g elsewhere", deep.lower, deep.upper, high.lower);

    const auto unsafe = answer(avoid(m, r - 1), 0.9);
    is(unsafe->verdict({0.3, 0, 0}, -1), no, "a collision");
    is(unsafe->verdict({7, 0, 0}, -1), off, "far away");
    is(unsafe->verdict({0.85, 0, 0}, 0.5), open, "a collision by less than the margin");
    const auto fence = answer(reach(m, 4 - r), 0.05);
    is(fence->verdict({7, 0, 0}, -1), yes, "a target beyond the grid");
    is(fence->verdictOverBox({7, 0, 0}, {8, 0, 0}, -1), yes, "and a box there");
    is(fence->verdictOverBox({3, 0, 0}, {8, 0, 0}, -1), off, "but not one that is partly elsewhere");
    is(answer(Problem(reach(m, 4 - r)).atTheEndOnly(), 0.05)->verdict({7, 0, 0}, -1), off, "to be in it now does not help if only the end counts");
    const auto wavy = answer(reach(m, r - 1 + 0.05 * cos(atan2(y, x) - h)), 0.9);
    CHECK(contains(wavy->report(), "below -0.05:"), "the highest value at the edge counts");
    const auto fenced = answer(reach(m, r - 1).keepOut(0.93 - r + 0.02 * cos(atan2(y, x) - h)), 0.9);
    CHECK(contains(fenced->report(), "below -0.01:"), "and that of an obstacle close by");
    is(unsafe->verdict({0.95, 0, 0}, 0.1), Verdict::Undecided, "on the grid, the grid decides");
    is(unsafe->verdictOverBox({0.5, 0, 0}, {1.3, 0, 0}, -1), no, "a box with a collision in it");

    // Two gaps: beside that of a ring in r, nothing is known, and that in s is in the target.
    Model pair;
    const List q = {pair.state("x"), pair.state("y"), pair.state("X"), pair.state("Y")}, u1 = pair.control("u", Ball{2, 1.0}), u2 = pair.control("U", Ball{2, 1.0});
    for (std::size_t i = 0; i < 4; ++i) pair.rate(q[i], i < 2 ? u1[i] : u2[i - 2]);
    const Problem either = reach(pair, min(hjb::abs(hypot(q[0], q[1]) - 1) - 0.2, hypot(q[2], q[3]) - 1));
    const Plan two = reduce(either, {{"r", hypot(q[0], q[1])}, {"s", hypot(q[2], q[3])}}, [](const List& z) { return List{z[0], 0.0, z[1], 0.0}; });
    const auto both = lifted(either, leafOf(two), std::make_shared<KnownSolution>(leafOf(two).problem(), Vector{0, 0}, std::vector<hjb::GridAxis>{{0.9, 5, 42}, {0.9, 5, 42}}));
    is(both->verdictOverBox({0.3, 0, 0.5, 0}, {1.0, 0, 1.3, 0}, -1), off, "a box in both");
    is(both->verdictOverBox({0.9, 0, 0.5, 0}, {1.0, 0, 0.8, 0}, -1), yes, "in the second alone");

    // The gap is in an obstacle, beside a target.
    const auto blocked = answer(reach(m, r - 1.5).keepOut(r - 1), 0.9);
    is(blocked->verdict({0.3, 0, 0}, -1), no, "in the obstacle");
    CHECK(near(blocked->value({0.3, 0, 0}).lower, 0.7, 1e-12) && near(blocked->value({0.3, 0, 0}).upper, 0.7, 1e-12) && blocked->value({1.05, 0, 0}).lower == blocked->value({1.05, 0, 0}).upper,
          "V = 0.7 in it, and known beside it");
    is(blocked->verdictOverBox({0.1, 0.1, 0}, {0.3, 0.3, 6}, -1), no, "a box in the obstacle");

    // The gap is a ring in the target, but the middle is not.
    const auto ring = answer(reach(m, abs(r - 1) - 0.2), 0.9);
    is(ring->verdict({0.85, 0, 0}, -1), yes, "in the ring");
    is(ring->verdict({0.3, 0, 0}, -1), off, "in its middle, nothing is known");
    is(ring->verdictOverBox({0.3, 0, 0}, {1.0, 0, 0}, -1), off, "nor for a box with a part of it");
    CHECK(std::isinf(ring->value({0.3, 0, 0}).lower) && std::isinf(ring->value({0.3, 0, 0}).upper), "and no value");
    // A box with several parts is as good as its worst state, wherever that is.
    known->over_box = no;
    is(ring->verdictOverBox({0.3, 0, 0}, {1.0, 0, 0}, -1), no, "it fails on the grid, whatever is in the middle");
    is(ring->verdictOverBox({0.3, 0, 0}, {0.7, 0, 0}, -1), off, "without a part on the grid");
    const auto close = answer(avoid(m, r - 1), 0.9);
    known->over_box = no;
    is(close->verdictOverBox({0.85, 0, 0}, {1.3, 0, 0}, 0.5), no, "or in the gap, by less than the margin");
    is(close->verdictOverBox({0.85, 0, 0}, {7, 0, 0}, 0.5), off, "the same with a part beyond the upper end");

    // Less than a cell is left out, so V changes by less than from one point to the next.
    const auto narrow = answer(reach(m, r - 1), 0.05);
    is(narrow->verdict({0, 0, 0}, 0), open, "the state at the centre");
    CHECK(narrow->value({0.01, 0, 0}).lower == narrow->value({0.05, 0, 0}).lower && contains(narrow->report(), "'r' below 0.05 are answered as if"), "as at the end of the axis");
    is(narrow->verdictOverBox({-0.1, -0.1, 0}, {0.1, 0.1, 0}, -1), open, "a box around it");
    CHECK(controlClear(narrow->inputs({0.01, 0, 1}, 1)), "and inputs");
    CHECK(throws<std::out_of_range>([&] { narrow->gradient({0, 0, 0}); }), "but no slope where the coordinates have none");
    known->flat = true;
    CHECK(narrow->gradient({0, 0, 0}) == Vector(3, 0.0), "unless V is flat, as where a solve cuts it off");
    const auto sunk = answer(reach(m, r - 0.02), 0.05, 0.05);   // W is -1 there, although the set is never below -0.02
    CHECK(near(sunk->value({0.05, 0, 0}).lower, -0.02, 1e-12) && near(dynamic_cast<const hjb::detail::Details&>(*sunk).moment({0.06, 0, 0}, 1).value, -0.02, 1e-12),
          "V is not below all values of the set");
    CHECK(near(answer(reach(m, r - 0.02 - 0.1 * m.time()), 0.05, 0.05)->value({0.05, 0, 0}).lower, -0.72, 1e-12), "at any time");
    const auto risen = answer(avoid(m, -1.5 - r), 0.05, 0.05);   // and W = -1 is too high here
    CHECK(near(risen->value({0.05, 0, 0}).upper, -1.5, 1e-12) && near(dynamic_cast<const hjb::detail::Details&>(*risen).moment({0.06, 0, 0}, 1).value, -1.5, 1e-12), "nor above all of them");
    CHECK(near(answer(reach(m, -1.5 - r).keepOut(r + 1.2), 0.05, 0.05)->value({0.05, 0, 0}).upper, -1.2, 1e-12), "and of the obstacle");

    // The same with a coordinate that has an upper end.
    const auto room = [&] {
        const Problem p = avoid(m, r - 1);
        const Plan plan = reduce(p, {{"room", 9 - r}, {"bearing", atan2(y, x) - h}}, [](const List& z) { return List{9 - z[0], 0.0, -z[1]}; });
        return lifted(p, leafOf(plan), std::make_shared<KnownSolution>(leafOf(plan).problem(), Vector{0, 0}, std::vector<hjb::GridAxis>{{2, 8.1, 51}, {0, 2 * M_PI, 8}}));
    }();
    is(room->verdict({0.3, 0, 0}, -1), no, "above the axis, in the unsafe set");
    is(room->verdict({8, 0, 0}, -1), off, "below the axis");
    is(room->verdictOverBox({0.5, 0, 0}, {1.3, 0, 0}, -1), no, "a box on both sides");
    CHECK(near(room->value({0.9, 0, 0}).upper, 7.1, 1e-9), "V is what the smaller answer says");

    // Moving sets: the state counts now, an arrival at the end.
    const auto leaves = answer(reach(m, r - 1 - 0.1 * m.time()), 0.9);
    is(leaves->verdict({0.85, 0, 0}, -1), yes, "in a growing target");
    is(leaves->verdict({0, 0, 0}, 1.2), open, "V <= -1 now");
    CHECK(leaves->arrival({1.5, 0, 0}) == 0 && leaves->arrival({2, 0, 0}) > 0, "in the target once it has grown");
    const auto comes = answer(reach(m, 13 - 2 * m.time() - r), 0.05);   // the horizon is 7, so r = 6 is in the target after 3.5
    CHECK(!controlClear(comes->inputs({6, 0, 0}, 3)) && throws<std::out_of_range>([&] { comes->inputs({6, 0, 0}, 4); }), "no preference with 3 to go, unknown with 4");
    const auto only_end = answer(Problem(reach(m, r - 1)).atTheEndOnly(), 0.05);
    is(only_end->verdict({7, 0, 0}, -1), off, "if only the end counts, the sets decide nothing");
    CHECK(rejects([&] { answer(Problem(reach(m, r - 1)).atTheEndOnly(), 0.9); }, "begins at 0.9"), "and no gap is allowed");
}

HJB_TEST(lift_needs_a_policy) {
    Model m;
    const Expr x = m.state("x");
    m.rate(x, m.control("u", Interval{-1, 1}));
    const Problem p = reach(m, x);
    CHECK(throws<std::logic_error>([&] { lifted(p, leafOf(reduce(p)), nullptr); }), "an answer that does not say what its inputs follow");
}

HJB_TEST(plan_refuses_wrong_grids) {
    const Bodies s(0);
    const auto plan = [&](Problem p) { return reduce(p, s.coordinates(), Bodies::inverse); };
    const auto C = hjb::BoundaryType::ExtrapolateClamped, E = hjb::BoundaryType::Extrapolate;
    const auto grid = [&](int dim, double r, double b = 0.1, hjb::BoundaryType edge = hjb::BoundaryType::ExtrapolateClamped) {
        return hjb::Grid::create(dim, {r, -1, b, 0}, {5, 1, 2, 1}, {21, 5, 5, 5}, {edge, E, C, C});
    };
    // What the solver says about a grid that the plan accepts does not matter here.
    const auto message = [&](const Plan& p, const hjb::Grid& g) -> std::string {
        hjb::SolverOptions host;
        host.backend = hjb::Backend::Host;
        try { p.solve({g}, 0.1, host); } catch (const std::exception& e) { return contains(e.what(), "Plan:") ? e.what() : "accepted"; }
        return "accepted";
    };
    const auto says = [&](const Plan& p, const hjb::Grid& g, const char* part) {
        const std::string text = message(p, g);
        CHECK(contains(text, part), "%s", text.c_str());
    };
    const Plan avoided = plan(s.problem);
    CHECK(rejects([&] { avoided.solve({}, 1); }, "one grid for each") &&
              rejects([&] { avoided.solveUntilSettled({grid(3, 1), grid(3, 1)}, 1); }, "one grid for each"), "the number of grids");
    says(avoided, grid(4, 1), "'r', 'a' and 'b', got 4");
    says(avoided, grid(3, -1), "'r' is never below 0, but its axis begins at -1; begin it half a cell above 0");
    says(avoided, grid(3, 0.8, 0.1, E), "gridFor()");
    // V = |r| - 1, so r = 1 is just inside the unsafe set and 1.1 is not.
    says(avoided, grid(3, 0.1), "accepted");
    says(avoided, grid(3, 1), "accepted");
    says(avoided, grid(3, 1.1), "begins at 1.1");
    says(avoided, grid(3, 1, 1), "the axis of 'b' begins at 1");
    says(plan(Problem(s.problem).atTheEndOnly()), grid(3, 1), "begins at 1");
    const Plan kept = plan(stay(s.m, s.problem.set() - 2));
    says(kept, grid(3, 0.2), "accepted");
    says(kept, grid(3, 0.3), "at most one cell (0.235) above 0");
    says(plan(avoid(s.m, s.problem.set() + 0.05 * s.m.time())), grid(3, 0.9), "accepted");
    says(plan(avoid(s.m, s.problem.set() + 2 * s.m.time())), grid(3, 0.9), "begins at 0.9");   // no longer inside after 0.05 s
    says(kept, grid(3, 1), "begins at 1");
    says(plan(reach(s.m, 2 - s.problem.set())), grid(3, 1), "begins at 1");
    says(plan(reach(s.m, 2 - s.problem.set()).keepOut(s.problem.set())), grid(3, 1), "accepted");

    // The same hole, whatever the coordinate is called.
    Model m;
    const Expr x = m.state("x"), y = m.state("y"), R = m.parameter("R", 0.5);
    const List u = m.control("u", Ball{2, 1.0});
    m.rate(x, u[0]);
    m.rate(y, u[1]);
    const Expr r2 = x * x + y * y, r = hypot(x, y);
    const Problem far = avoid(m, 5 - r);
    const auto line = [&](const char* name, const Expr& z, const std::function<Expr(const Expr&)>& distance, double lo, double hi, const char* part) {
        const Plan p = reduce(far, {{name, z}}, [&](const List& c) { return List{distance(c[0]), 0.0}; });
        says(p, hjb::Grid::create(1, {lo}, {hi}, {41}, {C}), part);
    };
    line("r2", r2, [](const Expr& z) { return sqrt(z); }, 1, 36, "'r2' begins at 1");
    line("s", r2 - 1, [](const Expr& z) { return sqrt(z + 1); }, 0, 35, "the axis of 's' begins at 0, so states with smaller values, which others can pass through, are missing; "
         "begin it at most one cell (0.875) above -1");
    line("s", r2 - 1, [](const Expr& z) { return sqrt(z + 1); }, -0.5, 35, "accepted");
    line("s", r2 - 1, [](const Expr& z) { return sqrt(z + 1); }, -1.5, 35, "'s' is never below -1, but its axis begins at -1.5; begin it half a cell above -1");
    line("room", 25 - r2, [](const Expr& z) { return sqrt(25 - z); }, -11, 21, "'room' ends at 21, so states with larger values, which others can pass through, are missing; "
         "end it at most one cell (0.8) below 25");
    line("room", 25 - r2, [](const Expr& z) { return sqrt(25 - z); }, -11, 24.5, "accepted");
    line("room", 25 - r2, [](const Expr& z) { return sqrt(25 - z); }, -11, 26, "'room' is never above 25, but its axis ends at 26; end it half a cell below 25");
    line("clearance", r - R, [&](const Expr& z) { return z + R; }, 0, 5, "'clearance' begins at 0");
    line("clearance", r - R, [&](const Expr& z) { return z + R; }, -0.45, 5, "accepted");
    line("soft", sqrt(r2 + 1), [](const Expr& z) { return sqrt(z * z - 1); }, 1, 5, "accepted");
    line("soft", sqrt(r2 + 1), [](const Expr& z) { return sqrt(z * z - 1); }, 0.05, 5, "'soft' is never below 1");
    line("soft", sqrt(r2 + 1), [](const Expr& z) { return sqrt(z * z - 1); }, 1.5, 5, "above 1");

    // exp(x) is never 0, so nothing passes there, and its axis has an end like any other.
    Model free;
    const Expr v = free.state("v"), w = free.state("w");
    free.rate(v, free.control("u", Interval{-1, 1}));
    free.rate(w, 0.3 * v);
    const Plan exponential = reduce(reach(free, w), {{"e", exp(v) - 1}, {"w", w}}, [](const List& z) { return List{log(z[0] + 1), z[1]}; });
    says(exponential, hjb::Grid::create(2, {-0.6, -1}, {3, 1}, {41, 21}, {E, E}), "accepted");
    // The direction from the origin has no ends, and a grid may begin one cell from the end of an axis.
    const Plan polar = reduce(reach(m, r - 1), {{"r", r}, {"b", atan2(y, x)}}, [](const List& z) { return List{z[0] * cos(z[1]), z[0] * sin(z[1])}; });
    says(polar, hjb::Grid::create(2, {0.05, 0}, {5, 2 * M_PI}, {100, 36}, {C, hjb::BoundaryType::Periodic}), "accepted");
    CHECK(!contains(polar.describe(), "3.14"), "nor are any mentioned");
    int refused = 0;
    for (int n = 20; n < 200; n += 9) refused += message(kept, hjb::Grid::create(3, {5.0 / n, -1, 0.1}, {5, 1, 2}, {n, 5, 5}, {C, C, C})) != "accepted";
    CHECK(refused == 0, "%d of 20 grids that begin at one cell are refused", refused);
    says(exponential, hjb::Grid::create(2, {-1.1, -1}, {3, 1}, {41, 21}, {C, C}), "'e' is never below -1, but its axis begins at -1.1; begin it above -1");

    line("clearance", r - 0.3, [](const Expr& z) { return z + 0.3; }, -0.1 - 0.2, 5, "accepted");   // less than -0.3 by round-off
    // An energy, as one would write it.
    Model mass;
    const Expr s1 = mass.state("s"), v1 = mass.state("v"), f1 = mass.control("f", Interval{-1, 1});
    mass.rate(s1, 1.0);
    mass.rate(v1, f1);
    const Plan energy = reduce(avoid(mass, 5 - 0.5 * v1 * v1), {{"e", 0.5 * v1 * v1}}, [](const List& z) { return List{0.0, sqrt(2 * z[0])}; });
    says(energy, hjb::Grid::create(1, {1}, {6}, {51}, {C}), "'e' begins at 1");
}
