// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Mirror AI, Corp.

// The Solver without the questions that its answers can be asked: what it solves, how it
// takes new values, what it refuses. Compiled twice: for the host, and for the GPU in FP32.

#include "harness.hpp"
#include "recorded_solve.hpp"
#include "systems.hpp"

#include "detail/host_loop.hpp"

#include <hjb/solver.hpp>

#include <limits>

using namespace test;
using hjb::AccuracyLevel;
using hjb::Expr;
using hjb::Interval;
using hjb::Model;
using hjb::Solver;
using hjb::SolverOptions;

namespace {

constexpr double kInf = std::numeric_limits<double>::infinity();
constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();

#ifdef HJB_GENERAL_TESTS_ON_GPU
constexpr hjb::Backend kBackend = hjb::Backend::Gpu;
constexpr double kRound = 1e-6;   // relative round-off of one operation, and some room
#else
constexpr hjb::Backend kBackend = hjb::Backend::Host;
constexpr double kRound = 1e-14;
#endif

SolverOptions options(AccuracyLevel accuracy = AccuracyLevel::VeryHigh, std::vector<double> keep = {}) {
    SolverOptions o;
    o.backend = kBackend;
    o.accuracy = accuracy;
    o.keep = std::move(keep);
    return o;
}

/// x' = u, |u| <= speed, on [-half, half].
struct Line {
    Model m;
    Expr x = m.state("x"), speed = m.parameter("speed", 1.0);
    Line() { m.rate(x, m.control("u", Interval{-speed, speed})); }
    hjb::Grid grid(int n, double half) const { return gridFor(m, {{-half, half, n}}); }
};

double largestDifference(const hjb::ArrayND& a, const hjb::ArrayND& b) {
    double most = a.size() == b.size() ? 0 : kInf;
    for (int i = 0; i < std::min(a.size(), b.size()); ++i)
        if (!(std::fabs(a[i] - b[i]) <= most)) most = std::fabs(a[i] - b[i]);
    return most;
}

std::string messageOf(const std::function<void()>& fn) {
    try { fn(); } catch (const std::invalid_argument& e) { return e.what(); } catch (const std::exception& e) { return std::string("another exception: ") + e.what(); }
    return "nothing thrown";
}
bool says(const hjb::Solution& r, const std::string& part) {
    for (const std::string& n : recorded(r).notes) if (contains(n, part)) return true;
    return false;
}

int cellsThatDiffer(const hjb::ArrayND& a, const hjb::ArrayND& b) {
    int n = a.size() == b.size() ? 0 : a.size() + b.size();
    for (int i = 0; i < std::min(a.size(), b.size()); ++i) n += (a[i] <= 0) != (b[i] <= 0);
    return n;
}

/// x' = v, v' = u, |u| <= 1.
struct Cart {
    Model m;
    Expr x = m.state("x"), v = m.state("v");
    Cart() { m.rate(x, v), m.rate(v, m.control("u", Interval{-1, 1})); }
};

} // namespace

HJB_TEST(solver_grid_for_a_model) {
    Model m;
    const Expr x = m.state("x"), h = m.angle("h");
    m.rate(x, cos(h));
    m.rate(h, 1.0);
    const hjb::Grid g = hjb::gridFor(m, {{-1, 2, 31}, {-3.14159, 3.14159, 20}});
    CHECK(g.bdry[0] == C && g.bdry[1] == P && std::fabs(20 * g.dx[1] - 2 * M_PI) < 1e-14, "edges by the kind of state, and a turn is exactly 2 pi");
    const std::vector<hjb::GridAxis> bad[] = {{{-1, 2, 31}}, {{2, -1, 31}, {0, 2 * M_PI, 20}}, {{-1, kNaN, 31}, {0, 2 * M_PI, 20}},
                                              {{-1, 2, 1}, {0, 2 * M_PI, 20}}, {{-1, 2, 31}, {0, 6.2, 20}}};
    const char* const about[] = {"2 states", "'x'", "'x'", "2 points", "2 * M_PI"};
    for (int k = 0; k < 5; ++k) CHECK(contains(messageOf([&] { hjb::gridFor(m, bad[k]); }), about[k]), "%s", messageOf([&] { hjb::gridFor(m, bad[k]); }).c_str());
    Model big;
    for (const char* name : {"a", "b", "c", "d", "e", "f", "g"}) big.rate(big.state(name), 0.0);
    CHECK(contains(messageOf([&] { hjb::gridFor(big, std::vector<hjb::GridAxis>(7, {-1, 1, 5})); }), "at most 6 axes; see whether reduce()"), "too many states");
}

// The generated system against the same one written by hand on the same steps.
HJB_TEST(solver_equals_a_system_written_by_hand) {
    Model m;
    const Expr x = m.state("x"), y = m.state("y"), psi = m.angle("psi");
    const Expr e = m.control("e", Interval{-1, 1}), p = m.disturbance("p", Interval{-1, 1});
    m.rate(x, 5 * cos(psi) - 5 + e * y);
    m.rate(y, 5 * sin(psi) - e * x);
    m.rate(psi, p - e);
    const hjb::Grid g = hjb::gridFor(m, {{-20, 20, 31}, {-20, 20, 31}, {0, 2 * M_PI, 24}});
    double speed = 0;
    for (int k = 0; k < 24; ++k)
        speed = std::max(speed, (5 - 5 * std::cos(g.coord(2, k)) + 5 * std::fabs(std::sin(g.coord(2, k))) + 40) / g.dx[0] + 2 / g.dx[2]);
    const auto s = Solver(avoid(m, hypot(x, y) - 5), g, options()).solve(1.0);
    const int steps = recorded(*s).steps;
    CHECK(steps == int(std::ceil(speed / 0.75 - 1e-9)) || steps == int(std::ceil(speed / 0.75 * 1.001)), "%d steps, the largest speed needs %.2f", steps, speed / 0.75);
    double dt = 0.75 / speed, least = kInf;   // the Solver's bound of the speed is up to 0.1 % above
    for (int k = 0; k <= 20; ++k) {
        hjb::detail::HostLoop<Evader<double>> loop(g, {}, {5, 1.0, dt / (1 + 5e-5 * k), kInf, kInf, 3 / (1.8 * g.dx[0])});
        loop.advance(1.0);
        hjb::ArrayND v(g);
        for (int i = 0; i < v.size(); ++i) v[i] = loop.values()[i];
        least = std::min(least, largestDifference(v, s->values()));
    }
    CHECK(least < 2e-3, "V differs by at most %.1e with nearly the same time step", least);
}

HJB_TEST(solver_keeps_v_at_exact_times) {
    const Line s;
    const hjb::Grid g = s.grid(101, 2);
    const hjb::Problem p = reach(s.m, abs(s.x) - 0.3);
    const auto r = Solver(p, g, options(AccuracyLevel::VeryHigh, {0.7, 0.0, 0.25, 0.7, 3.0})).solve(1.0);
    const auto& d = recorded(*r);
    CHECK(d.kept_times == std::vector<double>({0.0, 0.25, 0.7}), "in order, without repetitions, and not beyond the horizon (%d)", int(d.kept_times.size()));
    for (std::size_t k = 0; k < d.kept.size(); ++k) {
        double worst = 0;
        forEachPoint(g, [&](int i, const double* x) {
            const double v = std::fmax(std::fabs(x[0]) - d.kept_times[k], 0.0) - 0.3;
            if (std::fabs(v) < 0.2) worst = std::max(worst, std::fabs(d.kept[k][i] - v));
        });
        CHECK(worst < 2e-3, "V with %g s to go: largest error %.1e", d.kept_times[k], worst);
    }
    const auto end = Solver(p, g, options(AccuracyLevel::VeryHigh, {1.0})).solve(1.0);
    CHECK(recorded(*end).kept.size() == 1 && recorded(*end).kept[0].hostVec() == end->values().hostVec(), "V at the horizon itself");
    const auto settled = Solver(p, g, options(AccuracyLevel::VeryHigh, {0.5, 100.0})).solveUntilSettled(200);
    CHECK(settled->settled() && recorded(*settled).kept_times == std::vector<double>{0.5}, "in a solve until settled, as far as it goes");
}

HJB_TEST(solver_orders_of_accuracy) {
    Model m;
    const Expr x = m.state("x"), y = m.state("y");
    const auto u = m.control("u", hjb::Ball{2, 1.0});
    m.rate(x, u[0]);
    m.rate(y, u[1]);
    const hjb::Grid g = hjb::gridFor(m, {{-1.5, 1.5, 61}, {-1.5, 1.5, 61}});
    double mean[4];
    const AccuracyLevel levels[4] = {AccuracyLevel::Low, AccuracyLevel::Medium, AccuracyLevel::High, AccuracyLevel::VeryHigh};
    for (int k = 0; k < 4; ++k) {
        const auto r = Solver(reach(m, hypot(x, y) - 0.4), g, options(levels[k])).solve(0.5);
        double sum = 0;
        int n = 0;
        forEachPoint(g, [&](int i, const double* z) {
            if (std::hypot(z[0], z[1]) > 0.7) sum += std::fabs(r->values()[i] - (std::hypot(z[0], z[1]) - 0.9)), ++n;
        });
        mean[k] = sum / n;
    }
    CHECK(mean[1] < 0.2 * mean[0] && mean[2] < 0.2 * mean[1] && mean[3] == mean[2], "mean error %.1e, %.1e, %.1e, %.1e", mean[0], mean[1], mean[2], mean[3]);
}

// V in the units and with the sign of the problem, for every goal.
HJB_TEST(solver_signs_of_the_goals) {
    Model m;
    const Expr x = m.state("x");
    m.rate(x, 1.0);   // everything moves to the right
    const hjb::Grid g = hjb::gridFor(m, {{-3, 3, 121}});
    const auto at = [&](const hjb::Problem& p, double z) { return hjb::valueAt(g, Solver(p, g, options()).solve(1.0)->values(), {z}); };
    CHECK(near(at(reach(m, x - 0.5), 0.0), -0.5, 1e-3) && near(at(reach(m, x - 0.5).atTheEndOnly(), 0.0), 0.5, 1e-3), "reach: the smallest value on the way, or that at the end");
    CHECK(near(at(avoid(m, 0.5 - x), 0.0), -0.5, 1e-3) && near(at(avoid(m, x - 0.5), 1.0), 0.5, 1e-3), "avoid: the smallest");
    CHECK(near(at(stay(m, x - 0.5), 0.0), 0.5, 1e-3) && near(at(stay(m, 0.5 - x), 1.0), -0.5, 1e-3), "stay: the largest");
    CHECK(near(at(worst(m, x + 7), 0.0), 8, 1e-3) && near(at(worst(m, 7 - x).atTheEndOnly(), 0.0), 6, 1e-3), "worst: the largest, or that at the end");
}

HJB_TEST(solver_new_values_equal_a_new_solver) {
    Model m;
    const Expr x = m.state("x"), y = m.state("y"), speed = m.parameter("speed", 1.0), size = m.parameter("size", 0.3), unused = m.parameter("unused", 1.0);
    const std::vector<hjb::Field::Axis> axes = {{-1, 1, 3}, {-1, 1, 2}};
    const hjb::Field flow("flow", axes, std::vector<double>(6, 0.0)), wall("wall", {{-1, 1, 3}}, {1, 1, 1});
    const hjb::Field gust("gust", {{-1, 1, 2}, {0, 1, 2}}, {0, 0, 0, 0});
    const auto u = m.control("u", hjb::Ball{2, speed});
    m.rate(x, u[0] + flow({x, y}) + 0 * unused);
    m.rate(y, u[1] * exp(-size * size) + 0.2 * sin(size * x) + gust({y, m.time()}));
    hjb::Problem p = reach(m, hypot(x, y) - size);
    p.keepOut(wall({x}));
    const hjb::Grid g = hjb::gridFor(m, {{-1, 1, 41}, {-1, 1, 41}});
    Solver solver(p, g, options());
    const auto before = solver.solve(0.3);
    const std::vector<double> flow_values = {0.3, 0.1, -0.2, 0.4, 0, 0.1}, wall_values = {-1, 1, 1}, gust_values = {0.1, 0.3, 0, -0.4};
    solver.set(speed, 1.7);
    solver.set(size, 0.2);
    solver.set(flow, flow_values);
    solver.set(wall, wall_values);
    solver.set(gust, gust_values);
    const auto after = solver.solve(0.3);

    Model n;
    const Expr a = n.state("x"), b = n.state("y"), k = n.parameter("speed", 1.7), s = n.parameter("size", 0.2);
    n.parameter("unused", 1.0);
    const hjb::Field flow2("flow", axes, flow_values), wall2("wall", {{-1, 1, 3}}, wall_values);
    const hjb::Field gust2("gust", {{-1, 1, 2}, {0, 1, 2}}, gust_values);
    const auto w = n.control("u", hjb::Ball{2, k});
    n.rate(a, w[0] + flow2({a, b}));
    n.rate(b, w[1] * exp(-s * s) + 0.2 * sin(s * a) + gust2({b, n.time()}));
    hjb::Problem q = reach(n, hypot(a, b) - s);
    q.keepOut(wall2({a}));
    const auto fresh = Solver(q, g, options()).solve(0.3);
    CHECK(fresh->values().hostVec() == after->values().hostVec() && fresh->arrivals().hostVec() == after->arrivals().hostVec() &&
              recorded(*fresh).steps == recorded(*after).steps, "bit for bit, in %d steps", recorded(*after).steps);
    CHECK(largestDifference(before->values(), after->values()) > 0.05, "the new values matter");
    const auto &d = recorded(*after), &e = recorded(*before);
    CHECK(d.parameters == std::vector<double>({1.7, 0.2, 1}) && d.fields == std::vector<std::vector<double>>({flow_values, gust_values, wall_values}) &&
              e.parameters == std::vector<double>({1, 0.3, 1}) && e.fields[2] == std::vector<double>({1, 1, 1}), "each answer has the values of its solve");
    CHECK(solver.solve(0.3)->values().hostVec() == after->values().hostVec(), "again without new values");
    Solver only_table(q, g, options());
    only_table.solve(0.3);
    const std::vector<double> faster = {3, 1, -2, 4, 0, 1};   // needs a smaller time step
    only_table.set(flow2, faster);
    Solver second(q, g, options());
    second.set(flow2, faster);
    const auto c = only_table.solve(0.3), d2 = second.solve(0.3);
    CHECK(c->values().hostVec() == d2->values().hostVec() && recorded(*c).steps > 1.5 * recorded(*after).steps, "a new table alone, in %d steps", recorded(*c).steps);
}

// What the Solver knows about the sets, such as where V may be cut, follows their new values.
HJB_TEST(solver_new_values_of_sets) {
    Model m;
    const Expr x = m.state("x"), start = m.parameter("start", 0.0);
    m.rate(x, m.control("u", Interval{-1, 1}));
    const std::vector<hjb::Field::Axis> axis = {{-1, 1, 3}};
    const std::vector<double> small = {0.5, -0.5, 0.5}, large = {50, -50, 50};
    const hjb::Field depth("depth", axis, small);
    const hjb::Grid g = hjb::gridFor(m, {{-1, 1, 41}});
    Solver solver(avoid(m, depth({x}) + start + 100 * max(m.time() - 1, 0.0)), g, options());
    const auto same = [&](const hjb::Solution& r, const std::vector<double>& values, double add, double horizon) {
        const hjb::Field d("depth", axis, values);
        const auto fresh = Solver(avoid(m, d({x}) + add + 100 * max(m.time() - 1, 0.0)), g, options()).solve(horizon);
        return fresh->values().hostVec() == r.values().hostVec() && recorded(*fresh).cut == recorded(r).cut ? recorded(r).cut : 0.0;
    };
    const double first = same(*solver.solve(0.5), small, 0, 0.5);
    solver.set(depth, large);
    const double table = same(*solver.solve(0.5), large, 0, 0.5);
    solver.set(start, 10);
    const double number = same(*solver.solve(0.5), large, 10, 0.5);
    const double horizon = same(*solver.solve(1.5), large, 10, 1.5);
    CHECK(near(first, 0.5, 0.01) && near(table, 50, 0.2) && near(number, 60, 0.2) && near(horizon, 110, 0.4),
          "V is cut at %.3g, %.3g with another table, %.3g with another parameter, %.3g until later", first, table, number, horizon);
}

// An obstacle whose edge lies on grid points belongs to the obstacle, and one of a single
// column of points is closed. Its formula may have any unit.
HJB_TEST(solver_obstacles) {
    Model m;
    const Expr x = m.state("x"), y = m.state("y");
    const auto u = m.control("u", hjb::Ball{2, 1.0});
    m.rate(x, u[0]);
    m.rate(y, u[1]);
    const hjb::Grid g = hjb::gridFor(m, {{-1, 1, 65}, {-1, 1, 65}});   // grid step 1 / 32, so that the edge is exactly on points
    int first = 0;
    for (const double unit : {1.0, 1e-4, 1e4}) {
        const auto r = Solver(reach(m, hypot(x + 0.7, y) - 0.15).keepOut(unit * (abs(x) - 0.03125)), g, options()).solve(3.0);
        int through = 0, inside = 0, here = 0;
        forEachPoint(g, [&](int i, const double* z) {
            const bool reached = r->values()[i] <= 0 || std::isfinite(r->arrivals()[i]);
            through += reached && z[0] > 0.04;
            inside += reached && std::fabs(z[0]) < 0.0313;
            here += reached;
        });
        if (unit == 1) first = here;
        CHECK(through == 0 && inside == 0 && here > 1900 && here == first, "wall in units of %g: %d states behind it and %d in it are reached, %d in front",
              unit, through, inside, here);
        CHECK(near(recorded(*r).cut, 0.9 * 0.15625, 0.01) && near(recorded(*r).steepness * unit, 3, 0.01),
              "values from 4.5 grid steps on are only a bound (%.4f), and the obstacle is %g times as steep", recorded(*r).cut, recorded(*r).steepness);
    }
    // One wall a million times as steep as the other: round-off in the first must not make the second thicker.
    const Line line;
    const auto both = Solver(reach(line.m, abs(line.x) - 0.1).keepOut(min(1e6 * (abs(line.x - 0.8) - 0.05), abs(line.x + 0.8) - 0.05)), line.grid(101, 1), options()).solve(2.0);
    int to_left = 0, to_right = 0;
    forEachPoint(both->grid(), [&](int i, const double* z) { (z[0] < 0 ? to_left : to_right) += std::isfinite(both->arrivals()[i]); });
    CHECK(to_left == 37 && to_right == 38, "states up to both walls are reached: %d to the left and %d from 0 on, of 37 and 38", to_left, to_right);
    const auto free = Solver(reach(m, hypot(x + 0.7, y) - 0.15), g, options()).solve(0.1);
    CHECK(recorded(*free).steepness == 1 && *std::max_element(free->values().hostVec().begin(), free->values().hostVec().end()) > 1, "without an obstacle V is not cut there");
}

// People have distances without a sign, and maps of 0 and 1. What is 0 inside is a wall as well.
HJB_TEST(solver_obstacles_that_are_zero_inside) {
    Model m;
    const Expr x = m.state("x"), y = m.state("y");
    const auto u = m.control("u", hjb::Ball{2, 1.0});
    m.rate(x, u[0]);
    m.rate(y, u[1]);
    const hjb::Grid g = hjb::gridFor(m, {{-1, 1, 65}, {-1, 1, 33}});
    const auto wall = [&](const Expr& e, double half) {
        const auto r = Solver(reach(m, hypot(x + 0.7, y) - 0.2).keepOut(e), g, options()).solve(6.0);
        int through = 0, front = 0;
        forEachPoint(g, [&](int i, const double* z) {
            const bool reached = r->values()[i] <= 0 || std::isfinite(r->arrivals()[i]);
            (z[0] > -half - 0.01 ? through : front) += reached;
        });
        CHECK(through == 0 && front > 33 * 24, "%s: %d states in and behind the wall are reached, %d in front", e.text().substr(0, 40).c_str(), through, front);
        double lowest = kInf;
        forEachPoint(g, [&](int i, const double* z) { if (z[0] > half + 0.01) lowest = std::min(lowest, r->values()[i]); });
        CHECK(lowest > 0.03, "which is no close call: V is at least %.3g behind it, and changes by 0.03 in a grid step", lowest);
        return front;
    };
    std::vector<double> distances;
    for (int i = 0; i < 65; ++i) distances.push_back(std::max(std::fabs(g.coord(0, i)) - 0.125, 0.0));
    const hjb::Field map("map", {{-1, 1, 65}}, distances);
    const int expected = wall(abs(x) - 0.125, 0.125);   // edges on grid points
    CHECK(wall(max(abs(x) - 0.125, 0.0), 0.125) == expected && wall(map({x}), 0.125) == expected && wall(select(abs(x) <= 0.125, 0.0, 1.0), 0.125) == expected,
          "as with a sign");
    wall(max(abs(x) - 0.03125, 0.0), 0.03125);
    CHECK(contains(messageOf([&] { wall(abs(x), 0.0); }), "less than two grid steps"), "a single row of points is refused");
    const hjb::Grid odd = hjb::gridFor(m, {{-1, 1, 101}, {-1, 1, 33}});   // round-off puts its points beside the edge
    for (const Expr& e : {abs(x) - 0.02, max(abs(x) - 0.02, 0.0), max(100 * abs(x) - 2, 0.0), max(max(abs(x) - 0.06, 0.0), abs(x + 1) - 5)}) {
        const auto r = Solver(reach(m, hypot(x + 0.7, y) - 0.2).keepOut(e), odd, options()).solve(6.0);
        int through = 0;
        forEachPoint(odd, [&](int i, const double* z) { through += z[0] > -0.021 && (r->values()[i] <= 0 || std::isfinite(r->arrivals()[i])); });
        CHECK(through == 0, "%s with edges on 0.02 or 0.06 in steps of 0.02: %d states in and behind the wall are reached", e.text().c_str(), through);
    }
}

// A user writes a box and lets the grid end there. What leaves it is lost, also where round-off
// puts the last grid point a little inside.
HJB_TEST(solver_grid_that_ends_with_the_allowed_set) {
    const Cart s;
    const auto falsely = [&](const hjb::Solution& r, int& lost) {
        int kept = 0;
        forEachPoint(r.grid(), [&](int i, const double* z) {
            const double out = std::max({std::fabs(z[0]) - 3, std::fabs(z[1]) - 3, std::fabs(z[0] + z[1] * std::fabs(z[1]) / 2) - 3});
            kept += r.values()[i] <= 0 && out > 1e-6;
            lost += r.values()[i] > 0 && out < -1e-6;
        });
        return kept;
    };
    for (const int more : {0, 2}) {   // cells beyond the box
        const double end = 3 + 0.1 * more;
        Solver solver(stay(s.m, max(abs(s.x) - 3, abs(s.v) - 3)), hjb::gridFor(s.m, {{-end, end, 61 + 2 * more}, {-end, end, 61 + 2 * more}}), options());
        int lost = 0;
        const int a = falsely(*solver.solve(8), lost), b = falsely(*solver.solveUntilSettled(100), lost);
        CHECK(a == 0 && b == 0 && lost <= 20, "grid %d cells larger: %d and %d states that must leave are said to stay, %d lost", more, a, b, lost);
    }
    Model m;
    const Expr x = m.state("x");
    m.rate(x, 1.0);
    int wrong = 0, all = 0;
    for (const double middle : {0.0, 70.0})
        for (const double half : {0.3, 0.7, 1.1, 2.4, 3.3})
            for (const int n : {21, 41, 61, 101, 601})
                for (const AccuracyLevel level : {AccuracyLevel::Low, AccuracyLevel::Medium, AccuracyLevel::VeryHigh}) {
                    const hjb::Grid g = hjb::gridFor(m, {{middle - half, middle + half, n}});
                    const auto r = Solver(stay(m, x - (middle + half)), g, options(level)).solve(half);
                    int kept = 0;   // from the middle on, but for two cells, everything leaves
                    for (int i = n / 2 + 3; i < n; ++i) kept += r->values()[i] <= 0;
                    wrong += kept > 0;
                    ++all;
                }
    CHECK(wrong == 0, "x' = 1 in a box: wrong on %d of %d grids", wrong, all);

    // Outside, an error goes on growing and does not come down again.
    const hjb::Grid g = hjb::gridFor(m, {{0, 2, 41}});
    const auto up = Solver(worst(m, x - 7), g, options()).solve(1.0), down = Solver(worst(m, 7 - x), g, options()).solve(1.0);
    CHECK(near(up->values()[40], -4, 1e-3) && near(down->values()[40], 5, 1e-3), "worst: %.3f at the end of the grid, exact -4, and %.3f, exact 5", up->values()[40], down->values()[40]);
}

// The slopes that WENO5 compares have the units of the set over those of an axis.
HJB_TEST(solver_answers_do_not_depend_on_units) {
    const auto solve = [&](double unit, double metre, bool wall) {
        Model m;
        const Expr x = m.state("x"), y = m.state("y"), h = m.angle("h");
        const Expr e = m.control("e", Interval{-1, 1}), p = m.disturbance("p", Interval{-1, 1});
        m.rate(x, metre * (5 * cos(h) - 5) + e * y);
        m.rate(y, metre * 5 * sin(h) - e * x);
        m.rate(h, p - e);
        const Expr disc = unit * (hypot(x, y) / metre - 5);
        const hjb::Grid g = hjb::gridFor(m, {{-20 * metre, 20 * metre, 31}, {-20 * metre, 20 * metre, 31}, {0, 2 * M_PI, 20}});
        return Solver(wall ? reach(m, disc).keepOut(unit * (hypot(x / metre - 9, y / metre - 3) - 3)) : avoid(m, disc), g, options()).solve(2.0);
    };
    for (const bool wall : {false, true}) {
        const auto one = solve(1, 1, wall), four = solve(0.25, 1, wall);
        bool same = recorded(*four).cut == 0.25 * recorded(*one).cut;
        for (int i = 0; i < one->values().size(); ++i) same = same && four->values()[i] == 0.25 * one->values()[i];
        CHECK(same && (!wall || four->arrivals().hostVec() == one->arrivals().hostVec()), "a set in quarters: the same bits%s", wall ? ", with an obstacle" : "");
        for (const double unit : {1e-6, 1e-3, 1e6}) {
            const auto r = solve(unit, 1, wall);
            const int n = cellsThatDiffer(r->values(), one->values());
            double most = 0;
            for (int i = 0; i < one->values().size(); ++i) most = std::max(most, std::fabs(r->values()[i] / unit - one->values()[i]));
            CHECK(n <= 2 && most < 0.01, "units of %g: %d cells differ, V by %.1e", unit, n, most);
        }
        for (const double metre : {1e-3, 1e3}) {
            const int n = cellsThatDiffer(solve(1, metre, wall)->values(), one->values());
            CHECK(n <= 2, "lengths in units of 1 / %g: %d cells differ", metre, n);
        }
    }
}

// Beyond the edge of the grid V of an unstable system grows as exp(3 t). The front must not notice.
HJB_TEST(solver_front_of_an_unstable_system) {
    Model m;
    const Expr x = m.state("x");
    m.rate(x, 3 * (x + m.disturbance("d", Interval{-0.5, 0.5})));
    const hjb::Grid g = hjb::gridFor(m, {{-1.5, 1.5, 151}});
    Solver solver(reach(m, 1 - abs(x)), g, options());
    for (const double horizon : {1.0, 4.0, 12.0, 60.0}) {
        const auto r = solver.solve(horizon);
        double first = 9;
        for (int i = 75; i < 151; ++i) if (r->values()[i] <= 0) first = std::min(first, g.coord(0, i));
        const double exact = 0.5 + 0.5 * std::exp(-3 * horizon);
        CHECK(first > exact - 0.011 && first < exact + 0.021, "in %g s: certain to get out from %.2f on, exact %.4f", horizon, first, exact);
        CHECK(near(recorded(*r).cut, 1.001, 1e-6), "what is above all values of the set on the grid is only a bound");
    }

    // The torque of 3 holds a pendulum of 9.81 sin(q) against falling only near the top.
    Model p;
    const Expr q = p.state("q"), w = p.state("w");
    p.rate(q, w);
    p.rate(w, 9.81 * sin(q) + p.control("u", Interval{-3, 3}));
    const auto r = Solver(avoid(p, 0.5 - abs(q)), hjb::gridFor(p, {{-1, 1, 101}, {-4, 4, 101}}), options()).solve(5.0);
    int exact = 0, lost = 0, falsely = 0;
    forEachPoint(r->grid(), [&](int i, const double* z) {
        bool holds = true;
        for (const double side : {-1.0, 1.0}) {   // falling to this side, the torque pushes to the other
            double a = side * z[0], b = side * z[1];
            for (int k = 0; k < 2500 && a < 0.5 && a > -0.5; ++k) {
                const double middle = a + 0.001 * b, faster = b + 0.001 * (9.81 * std::sin(a) - 3);
                a += 0.002 * faster;
                b += 0.002 * (9.81 * std::sin(middle) - 3);
            }
            holds = holds && a < 0.5;
        }
        exact += holds;
        lost += holds && r->values()[i] <= 0;
        falsely += !holds && r->values()[i] > 0;
    });
    CHECK(std::abs(exact - 1183) <= 4 && falsely == 0 && lost < 90, "a pendulum for 5 s: %d of %d safe points lost, %d falsely safe", lost, exact, falsely);
}

// An unsafe set of two grid points crosses the grid at 20 / s and catches every state in its way,
// which move at 0.1 / s. In the time step that those allow, it would jump over most of them.
HJB_TEST(solver_does_not_miss_what_a_fast_target_sweeps_over) {
    Model m;
    const Expr x = m.state("x");
    m.rate(x, m.control("u", Interval{-0.1, 0.1}));
    const hjb::Grid g = hjb::gridFor(m, {{-1, 1, 101}});
    const auto r = Solver(avoid(m, abs(x + 0.9 - 20 * m.time()) - 0.021), g, options()).solve(0.09);
    int missed = 0;
    forEachPoint(g, [&](int i, const double* z) { missed += std::fabs(z[0]) < 0.85 && r->values()[i] > 0; });
    CHECK(missed == 0 && recorded(*r).steps >= 45, "%d states missed, %d steps", missed, recorded(*r).steps);

    // Smooth, but fast for a twentieth of a second of the 20 s.
    Model n;
    const Expr z = n.state("z"), t = n.time() - 0.5;
    n.rate(z, n.control("u", Interval{-0.02, 0.02}));
    const hjb::Grid line = hjb::gridFor(n, {{-1, 1, 101}});
    const auto steps = [&](const Expr& set) { return recorded(*Solver(avoid(n, set), line, options()).solve(20)).steps; };
    const auto sweep = Solver(avoid(n, abs(z - 1.5 * t / sqrt(t * t + 0.0004)) - 0.041), line, options()).solve(20);
    int safe = 0;
    for (const double v : sweep->values().hostVec()) safe += v > 0;
    CHECK(safe == 0, "%d of 101 states are called safe from a set that sweeps over all of them, %d steps", safe, recorded(*sweep).steps);
    const auto pulse = Solver(avoid(n, select(t < 0, 1.0, select(t < 0.01, abs(z) - 0.5, 1.0))), line, options()).solve(20);
    CHECK(pulse->values()[50] <= 0 && pulse->values()[95] > 0, "a set that exists for 0.01 s");
    const int still = steps(z - 0.7);
    CHECK(steps(select(t < 3, z - 0.5, z - 0.7)) == still && steps(z - 0.7 + sqrt(20 - n.time())) == still && steps(z - 0.7 + 0.0001 * sin(50 * t)) == still,
          "a set that changes once, or hardly, needs no smaller steps than one at rest (%d)", still);
    const std::string flash = messageOf([&] { steps(select(t < 0.0123, 1.0, select(t < 0.0123 + 1e-9, z, 1.0))); });
    CHECK(contains(flash, "comes and goes") && contains(flash, "t = 0.512"), "%s", flash.c_str());

    // The largest distance to a reference that turns back within less than a time step of the state.
    const auto far = Solver(worst(n, abs(z - 3 * max(1 - 20 * abs(t - 1.03), 0.0)) - 5), line, options()).solve(4);
    CHECK(near(far->values()[50], 3 - 5, 0.03), "a reference that is 3 away for a moment: %.3f", far->values()[50]);
}

// A vehicle at a constant 10 m/s behind one that brakes with 6 m/s^2 and then stands still: the
// gap that it needs grows for as long as the horizon lasts, and an error at the speed limit too.
HJB_TEST(solver_speed_limit) {
    Model m;
    const Expr gap = m.state("gap"), lead = m.state("lead");
    m.rate(gap, lead - 10);
    m.rate(lead, m.disturbance("a", Interval{-6, 6}));
    m.saturate(lead, 0, 36);
    const hjb::Grid g = hjb::gridFor(m, {{-40, 260, 301}, {0, 36, 37}});
    const auto r = Solver(avoid(m, gap), g, options()).solve(20);
    double needed = 0;
    for (int i = 0; i < 301; ++i) if (r->values()[37 * i] <= 0) needed = g.coord(0, i);
    CHECK(std::fabs(needed - 200) <= 1, "behind a standing vehicle for 20 s: %.0f m, exact 200", needed);
}

HJB_TEST(solver_settles) {
    const Line s;
    const auto r = Solver(avoid(s.m, abs(s.x) - 0.5), s.grid(101, 2), options()).solveUntilSettled(100);
    CHECK(r->settled() && r->horizon() >= 4 && r->horizon() < 10, "an edge at rest is watched for as long as it takes to cross the grid: %.2f s", r->horizon());
    CHECK(near(r->values()[0], 5 * 0.04, 1e-6) && near(recorded(*r).cut, 4.5 * 0.04, 1e-6), "V is cut at five grid steps, %.4f, and a bound from %.4f on", r->values()[0], recorded(*r).cut);
    const auto early = Solver(avoid(s.m, abs(s.x) - 0.5), s.grid(101, 2), options()).solveUntilSettled(3);
    CHECK(!early->settled() && early->horizon() == 3 && contains(recorded(*early).notes.at(0), "until 4.04 s"), "3 s are not enough: %s", recorded(*early).notes.at(0).c_str());

    // x' = x^2 passes 1 after 1 / x - 1 seconds, so only x <= 0 is safe, but the edge creeps there
    // as 1 / (1 + t). A look at a fixed time span finds nothing new when it is still 5 steps away.
    Model m;
    const Expr x = m.state("x");
    m.rate(x, x * x);
    const hjb::Grid g = hjb::gridFor(m, {{-0.5, 1.5, 201}});
    const auto creep = Solver(avoid(m, 1 - x), g, options()).solveUntilSettled(3000);
    double edge = -1;
    forEachPoint(g, [&](int i, const double* z) { if (creep->values()[i] > 0) edge = std::max(edge, z[0]); });
    CHECK(creep->settled() && edge > -0.001 && edge < 0.011 && creep->horizon() > 300, "an edge that creeps: x <= %.3f is called safe after %.0f s, exact 0", edge, creep->horizon());

    // Below 0.8 a battery loses 0.002 / s, above it charges at 1 / s. The edge of what runs empty moves
    // by a small part of a cell in the time in which the grid can be crossed at 1 / s.
    Model leak;
    const Expr c = leak.state("c");
    leak.rate(c, select(c < 0.8, -0.002, 1.0));
    const auto empty = Solver(avoid(leak, c - 0.1), hjb::gridFor(leak, {{0, 1, 51}}), options()).solveUntilSettled(3000);
    int full = 0;
    for (const double v : empty->values().hostVec()) full += v > 0;
    CHECK(empty->settled() && full >= 10 && full <= 11, "a slow leak: %d of 51 states are safe after %.0f s, exact 11", full, empty->horizon());
    Model slower;
    const Expr e = slower.state("e");
    slower.rate(e, select(e < 0.8, -0.00002, 1.0));
    const auto halfway = Solver(avoid(slower, e - 0.1), hjb::gridFor(slower, {{0, 1, 51}}), options()).solveUntilSettled(2.0);
    CHECK(!halfway->settled() && says(*halfway, "steadily"), "after 2 s: %s", recorded(*halfway).notes.at(0).c_str());

    // The slowest axis decides how long an edge has to stand still.
    Model two;
    const Expr a = two.state("a"), b = two.state("b");
    two.rate(a, two.control("u", Interval{-1, 1}));
    two.rate(b, two.control("w", Interval{-0.1, 0.1}));
    const auto slow = Solver(avoid(two, max(abs(a), abs(b)) - 0.5), hjb::gridFor(two, {{-1, 1, 21}, {-1, 1, 21}}), options()).solveUntilSettled(100);
    CHECK(slow->settled() && slow->horizon() > 20 && slow->horizon() < 30, "%.1f s, of which it takes 20 to cross the grid along b", slow->horizon());

    Model still;
    const Expr y = still.state("y");
    still.rate(y, 0.0);
    CHECK(Solver(avoid(still, y), hjb::gridFor(still, {{-1, 1, 21}}), options()).solveUntilSettled(1e9)->settled(), "where nothing moves");
    CHECK(Solver(avoid(s.m, abs(s.x) - 0.5), s.grid(101, 2), options()).solveUntilSettled(1e12)->settled(), "without a limit that would matter");
    const auto sum = Solver(worst(s.m, abs(s.x)), s.grid(101, 2), options()).solveUntilSettled(100);
    CHECK(sum->settled() && std::isinf(recorded(*sum).cut) && near(sum->values()[0], 2, 1e-5), "the largest error is not cut: %.4f", sum->values()[0]);
    CHECK(contains(messageOf([&] { Solver(reach(s.m, s.x).atTheEndOnly(), s.grid(21, 1), options()).solveUntilSettled(10); }), "atTheEndOnly()"),
          "without a time limit there is no end");
}

// A gust of 0.1 swings an oscillator with little damping up to 0.1 / tanh(0.1 pi / 2 / sqrt(0.99)). The
// error of the scheme lets the value grow for ever, by less than a grid step in twice the time.
HJB_TEST(solver_settles_for_a_largest_value) {
    Model m;
    const Expr x = m.state("x"), v = m.state("v");
    m.rate(x, v);
    m.rate(v, -x - 0.2 * v + m.disturbance("d", Interval{-0.1, 0.1}));
    const double exact = 0.1 / std::tanh(0.1 * M_PI / 2 / std::sqrt(0.99)), step = 0.1;
    Solver solver(worst(m, abs(x)), hjb::gridFor(m, {{-2, 2, 41}, {-2, 2, 41}}), options());
    const auto r = solver.solveUntilSettled(1000);
    const double value = r->values()[20 * 41 + 20];
    CHECK(r->settled() && value > exact - step && value < exact + 1.5 * step, "from rest %.4f after %.0f s, exact %.4f", value, r->horizon(), exact);
    CHECK(says(*r, "V changed by at most"), "%s", recorded(*r).notes.at(0).c_str());
    const auto early = solver.solveUntilSettled(1);
    CHECK(!early->settled() && says(*early, "V still changed at the end, at 1 s"), "%s", recorded(*early).notes.at(0).c_str());
}

// The V of an unsafe set never grows but for errors of the scheme. As far as it still does while the edge stands still, verdict() must
// not trust it, also behind a set that is thick enough otherwise.
HJB_TEST(solver_counts_what_v_grows_at_rest) {
    Model m;
    const Expr x = m.state("x"), y = m.state("y"), slow = m.state("slow");
    const std::vector<Expr> gust = m.disturbance("gust", hjb::Ball{2, 0.1});
    m.rate(x, 0.8 + gust[0]);
    m.rate(y, 0.6 + gust[1]);
    m.rate(slow, m.control("u", Interval{-0.02, 0.02}));
    std::vector<double> keep;
    for (int k = 0; k <= 200; ++k) keep.push_back(k);
    const auto r = Solver(avoid(m, hypot(x - 45.3, y - 34.6) - 5), hjb::gridFor(m, {{0, 55, 56}, {0, 45, 46}, {0, 2, 3}}), options(AccuracyLevel::VeryHigh, keep)).solveUntilSettled(1000);
    const hjb::detail::SolutionData& data = recorded(*r);
    const std::string& note = data.notes.at(0);   // the edge moved by at most ... from 59.4 s to 119 s
    const double still = std::stod(note.substr(note.rfind(" from ") + 6));
    double growth = 0;
    std::size_t k = 0;
    while (data.kept_times[k] < still + 0.5) ++k;
    for (int i = 0; i < data.values.size(); ++i) growth = std::max(growth, data.values[i] - data.kept[k][i]);
    CHECK(r->settled() && growth > 0.01 && data.least_margin >= growth, "V grew by %.3f after %.0f s, and the margin is at least %.3f", growth, data.kept_times[k], data.least_margin);
}

// What the wind carries past an unsafe ball of less than two grid steps comes out with a V above 0.
// The answers must know by how much, or they call those states safe.
HJB_TEST(solver_thin_unsafe_sets) {
    int mistaken = 0;
    double thicker = 3;   // the margin of the set before
    for (const double radius : {0.1, 0.5, 0.9, 1.5}) {
        for (const double gust : {0.0, 0.05}) {
            for (const bool allowed : {false, true}) {
                Model m;
                const Expr x = m.state("x"), y = m.state("y");
                const auto d = m.disturbance("d", hjb::Ball{2, gust});
                m.rate(x, 1 + d[0]);
                m.rate(y, 0.1 + d[1]);
                const hjb::Grid g = hjb::gridFor(m, {{0, 100, 101}, {0, 40, 41}});
                const Expr outside = hypot(x - 90.4, y - 20.5) - radius;
                const auto r = Solver(allowed ? stay(m, -outside) : avoid(m, outside), g, options()).solve(80);
                const double margin = recorded(*r).least_margin;
                int unsafe = 0, above = 0;
                forEachPoint(g, [&](int i, const double* z) {
                    double closest = 1e9;   // of the ways that the gust can choose, over time
                    for (double t = 0; t <= 80; t += 0.05) closest = std::min(closest, std::hypot(z[0] + t - 90.4, z[1] + 0.1 * t - 20.5) - radius - gust * t);
                    if (closest > 0) return;
                    const double v = allowed ? -r->values()[i] : r->values()[i];
                    ++unsafe;
                    above += v > std::max(margin, 0.75);
                    mistaken += v > 0.75;
                });
                CHECK(above == 0 && unsafe > 0 && margin > 0.5 && margin < 2.5, "radius %g, gust %g, %s: %d of %d unsafe states above the margin of %g",
                      radius, gust, allowed ? "stay" : "avoid", above, unsafe, margin);
                CHECK(margin < thicker * 1.05, "a thicker set has no larger margin");   // but for the few more steps with a gust
                thicker = margin;
            }
        }
    }
    CHECK(mistaken > 10, "three quarters of a grid step would not do for %d of them", mistaken);
    const Line s;
    CHECK(near(recorded(*Solver(avoid(s.m, abs(s.x - 0.02) - 0.015), s.grid(101, 2), options()).solve(0.0)).least_margin, 0.022, 0.05), "in units of V: half a grid step before the first step in time");
    Model four;   // too many states to look for a lost set, but no point is in this one
    Expr squares = 0.0;
    for (const char* name : {"a", "b", "c", "d"}) {
        const Expr z = four.state(name);
        four.rate(z, 1.0);
        squares += pow(z - 0.1, 2);
    }
    const hjb::Grid g = hjb::gridFor(four, {{-1, 1, 11}, {-1, 1, 11}, {-1, 1, 11}, {-1, 1, 11}});
    CHECK(recorded(*Solver(avoid(four, sqrt(squares) - 0.05), g, options()).solve(0.0)).least_margin > 0.3, "a ball between 16 points");
}

// How large the margin has to be depends on the set and on the number of time steps, and both can be other ones in the next solve.
HJB_TEST(solver_thin_unsafe_sets_in_later_solves) {
    Model m;
    const Expr x = m.state("x"), y = m.state("y"), radius = m.parameter("radius", 1.5);
    m.rate(x, 1.0);
    m.rate(y, 0.4);
    Solver solver(avoid(m, hypot(x - 90.4, y - 50.5) - radius), hjb::gridFor(m, {{0, 100, 101}, {0, 60, 61}}), options());
    double given = 1.5;
    const auto margin = [&](double r, double horizon) {
        if (r != given) solver.set(radius, given = r);
        return recorded(*solver.solve(horizon)).least_margin;
    };
    const double near_by = margin(1.5, 2), far = margin(1.5, 80), farther = margin(1.5, 160), thick = margin(5, 80), again = margin(1.5, 80), thin = margin(0.6, 80);
    CHECK(near_by == 0 && far > 0.5 && farther > far && thick == 0 && again == far && thin > far,
          "3 grid steps: %.2f after a short way, %.2f and %.2f after long ones; 10 steps: %.2f; again %.2f, and with 1.2 steps %.2f", near_by, far, farther, thick, again, thin);
}

// A motor of another state makes the time steps short. The trail of an unsafe set then moves by a small part of a grid step in each of them, and needs
// no larger margin. An arm with strong motors was not guaranteed anywhere because of that.
HJB_TEST(solver_thin_unsafe_sets_beside_a_fast_state) {
    for (const double radius : {1.2, 2.5, 4.5}) {
        double margin[2];
        int steps[2], lost = 0, above = 0;
        for (const bool strong : {false, true}) {
            Model m;
            const Expr x = m.state("x"), y = m.state("y"), motor = m.state("motor"), torque = m.control("torque", Interval{-1, 1});
            m.rate(x, 1.0);
            m.rate(y, 0.1);
            m.rate(motor, (strong ? 15.0 : 0.01) * torque);
            const hjb::Grid g = hjb::gridFor(m, {{0, 60, 61}, {0, 20, 21}, {-1, 1, 5}});
            const auto r = Solver(avoid(m, hypot(x - 52.3, y - 12.4) - radius), g, options()).solve(50);
            margin[strong] = recorded(*r).least_margin;
            steps[strong] = recorded(*r).steps;
            forEachPoint(g, [&](int i, const double* z) {
                const double t = std::min(std::max((52.3 - z[0] + 0.1 * (12.4 - z[1])) / 1.01, 0.0), 50.0);   // of the closest approach
                if (std::hypot(z[0] + t - 52.3, z[1] + 0.1 * t - 12.4) > radius) return;
                ++lost;
                above += r->values()[i] > std::max(margin[strong], 0.5);
            });
        }
        CHECK(steps[1] > 20 * steps[0] && margin[1] < 1.6 * margin[0] + 0.1 && above == 0 && lost > 0, "radius %g: margin %.2f with %d time steps, %.2f with %d; %d of %d lost states above it", radius, margin[0], steps[0], margin[1],
              steps[1], above, lost);
    }
}

HJB_TEST(solver_notes) {
    const Line s;
    CHECK(says(*Solver(avoid(s.m, abs(s.x - 0.02) - 0.005), s.grid(101, 2), options()).solve(0.0), "lost between them"), "an unsafe set between two grid points");
    CHECK(!says(*Solver(avoid(s.m, abs(s.x) - 0.005), s.grid(101, 2), options()).solve(0.0), "lost between them"), "one that contains a point");
    CHECK(!says(*Solver(stay(s.m, abs(s.x) - 1), s.grid(101, 2), options()).solve(0.0), "in danger"), "stay, with states that are not allowed");
    const auto unsafe = [&](double middle, double half) { return Solver(avoid(s.m, min(abs(s.x - middle) - half, s.x + 1)), s.grid(101, 2), options()).solve(0.0); };
    CHECK(says(*unsafe(0.02, 0.005), "unsafe set lies between the grid points") && says(*unsafe(0.0, 0.005), "unsafe set is less than two grid steps") &&
              says(*unsafe(0.02, 0.035), "less than two grid steps") && !says(*unsafe(0.02, 0.045), "A part of the") &&
              says(*Solver(stay(s.m, 0.005 - abs(s.x)), s.grid(101, 2), options()).solve(0.0), "outside the allowed set is less than two"),
          "a part of an unsafe set between two grid points, with one, with two, and a thick one");
    const auto target = [&](double half) { return Solver(reach(s.m, abs(s.x - 0.02) - half), s.grid(101, 2), options()).solve(0.0); };
    CHECK(says(*target(0.015), "target lies between") && says(*target(0.035), "target is less than") && !says(*target(0.045), "A part of the"), "or of a target");
    CHECK(recorded(*target(0.015)).least_margin == 0, "which promises nothing");

    // Leaving a box with the grid ending there: the ghost values beyond it go up again.
    const Cart c;
    const auto leave = [&](int more) {
        const double end = 3 + 0.1 * more;
        return Solver(reach(c.m, -max(abs(c.x) - 3, abs(c.v) - 3)), hjb::gridFor(c.m, {{-end, end, 61 + 2 * more}, {-end, end, 61 + 2 * more}}), options()).solve(2.0);
    };
    CHECK(says(*leave(0), "finer or larger") && !says(*leave(3), "A part of the"), "%s", recorded(*leave(0)).notes.at(0).c_str());
    Model m;
    const Expr v = m.state("v");
    m.rate(v, m.control("a", Interval{-1, 1}));
    m.saturate(v, 0, 1);
    CHECK(!says(*Solver(reach(m, v), hjb::gridFor(m, {{0, 1, 21}}), options()).solve(1.0), "A part of the"), "a target at a limit of its state");

    // To brake before a wall, a target of a few steps at the speed 0 is not enough. With 1 m/s of 32 m/s, states up to 6 m beyond the
    // 85 m that it takes at most counted as lost. That is not true for one of 5 m/s.
    Model brakes;
    const Expr gap = brakes.state("gap"), speed = brakes.state("speed");
    brakes.rate(gap, -speed);
    brakes.rate(speed, brakes.control("a", Interval{-6, 2}));
    brakes.saturate(speed, 0, 32);
    const auto stop = [&](double at_most, bool wall) {
        hjb::Problem p = reach(brakes, speed - at_most);
        if (wall) p.keepOut(gap);
        return Solver(p, hjb::gridFor(brakes, {{-10, 126, 69}, {0, 32, 33}}), options()).solve(1.0);
    };
    CHECK(says(*stop(1.5, true), "along 'speed'") && says(*stop(1.5, true), "avoid()") && !says(*stop(5.5, true), "A part of the") && !says(*stop(1.5, false), "A part of the"), "%s", recorded(*stop(1.5, true)).notes.at(0).c_str());
}

// Behind an obstacle that is thin for the grid, verdict() could promise too much.
HJB_TEST(solver_refuses_thin_obstacles) {
    const Line s;   // steps of 0.04
    const auto wall = [&](double middle, double half) {
        return messageOf([&] { Solver(reach(s.m, s.x + 1).keepOut(min(abs(s.x - middle) - half, 1.5 - s.x)), s.grid(101, 2), options()); });
    };
    const std::string between = wall(0.02, 0.015), thin = wall(0.02, 0.035);
    CHECK(contains(between, "obstacle lies between the grid points along 'x' near") && contains(between, "x = 0") && contains(between, "keepOut(obstacle - margin)"), "%s", between.c_str());
    CHECK(contains(thin, "obstacle is less than two grid steps across along 'x'") && contains(thin, "x = 0.0") && contains(thin, "finer") && contains(thin, "keepOut(obstacle - margin)"), "%s", thin.c_str());
    CHECK(wall(0.02, 0.045) == "nothing thrown", "one that is thick enough: %s", wall(0.02, 0.045).c_str());

    // Only new values or a longer horizon can show it, and good ones make the solver work again.
    Model m;
    const Expr x = m.state("x"), y = m.state("y"), half = m.parameter("half", 0.2);
    const auto u = m.control("u", hjb::Ball{2, 1.0});
    m.rate(x, u[0]);
    m.rate(y, u[1]);
    const hjb::Grid g = hjb::gridFor(m, {{-1, 1, 41}, {-1, 1, 41}});   // steps of 0.05
    Solver door(reach(m, x + 0.8).keepOut(max(abs(x), abs(y)) - half), g, options());
    const auto first = door.solve(1.0);
    door.set(half, 0.04);
    CHECK(contains(messageOf([&] { door.solve(1.0); }), "less than two grid steps") && contains(messageOf([&] { door.solve(1.0); }), "less than two"), "a thinner one, also when asked twice");
    door.set(half, 0.2);
    CHECK(door.solve(1.0)->values().hostVec() == first->values().hostVec(), "and the first one again");
    const auto melting = [&](double horizon) {   // from 0.2 to 0.03
        return messageOf([&] { Solver(reach(m, x + 0.8).keepOut(max(abs(x - 0.2 * m.time()), abs(y - 0.013)) - 0.2 + 0.17 * m.time()), g, options()).solve(horizon); });
    };
    CHECK(melting(0.8) == "nothing thrown" && contains(melting(1.0), "less than two grid steps") && contains(melting(1.0), "t = 1"), "one that melts: %s", melting(1.0).c_str());

    const std::string visitor = messageOf([&] {   // between the points, and only from 0.35 s to 0.65 s
        Solver(reach(m, x + 0.8).keepOut(abs(x - 0.025) - 0.01 + select(abs(m.time() - 0.5) < 0.15, 0.0, 1.0)), g, options()).solve(1.0);
    });
    CHECK(contains(visitor, "lies between the grid points") && contains(visitor, "t = 0."), "one that comes and goes: %s", visitor.c_str());

    // Behind a disc of 2.5 grid steps, the errors of the scheme win over a long way if the control does not beat the disturbance of 0.1.
    const auto carried = [&](double control, double way, double radius, AccuracyLevel level = AccuracyLevel::VeryHigh) {
        Model wind;
        const Expr a = wind.state("a"), b = wind.state("b");
        const auto w = wind.control("w", hjb::Ball{2, control}), d = wind.disturbance("d", hjb::Ball{2, 0.1});
        wind.rate(a, 0.9 + w[0] + d[0]);
        wind.rate(b, 0.4 + w[1] + d[1]);
        return messageOf([&] { Solver(reach(wind, 95 - a).keepOut(hypot(a - 90, b - 45) - radius), hjb::gridFor(wind, {{0, 100, 101}, {0, 60, 61}}), options(level)).solve(way); });
    };
    const std::string far = carried(0, 90, 1.25);
    CHECK(contains(far, "obstacle is 2.4 grid steps") && contains(far, "a drift carries them along") && contains(far, "takes 3.7 grid steps") && contains(far, "keepOut(obstacle - margin)"), "%s", far.c_str());
    CHECK(carried(0, 5, 1.25) == "nothing thrown" && carried(0, 90, 2.5) == "nothing thrown" && carried(0.3, 90, 1.25) == "nothing thrown",
          "but not over a short way, a thicker one, or with a control: %s %s %s", carried(0, 5, 1.25).c_str(), carried(0, 90, 2.5).c_str(), carried(0.3, 90, 1.25).c_str());
    CHECK(contains(carried(0.13, 90, 1.25), "takes 3 grid steps"), "with one that is too weak: %s", carried(0.13, 90, 1.25).c_str());
    CHECK(contains(carried(0, 1000, 1.25), "takes 3.9 grid steps"), "no way is longer than the grid: %s", carried(0, 1000, 1.25).c_str());
    const std::string low = carried(0, 90, 2.5, AccuracyLevel::Low), medium = carried(0, 90, 2.5, AccuracyLevel::Medium);
    CHECK(contains(low, "takes 20.2 grid steps") && contains(low, "AccuracyLevel::VeryHigh") && contains(medium, "takes 6.8 grid steps"), "schemes of lower order: %s; %s", low.c_str(), medium.c_str());

    CHECK(carried(1.2, 90, 1.25, AccuracyLevel::Low) == "nothing thrown", "but not where the control leaves the obstacle behind within a few steps: %s", carried(1.2, 90, 1.25, AccuracyLevel::Low).c_str());

    // What a ball shields in three states can get lost from more sides.
    Model space;
    const Expr p = space.state("p"), q = space.state("q"), r = space.state("r");
    for (const Expr& e : {p, q, r}) space.rate(e, 1.0);
    const auto ball = [&](const Expr& distance) {
        return messageOf([&] { Solver(reach(space, 38 - p).keepOut(distance - 2), hjb::gridFor(space, {{0, 40, 41}, {0, 40, 41}, {0, 40, 41}}), options()).solve(30); });
    };
    CHECK(contains(ball(hypot(p - 30, q - 30, r - 30)), "takes 4.7 grid steps") && ball(hypot(p - 30, q - 30)) == "nothing thrown", "a ball and a cylinder of 4 grid steps: %s", ball(hypot(p - 30, q - 30, r - 30)).c_str());
}

// A control only helps past an obstacle if it moves the state aside. The wind blows with (0.9, 0.4), and the disc is 2.5 grid steps across.
HJB_TEST(solver_knows_who_steers) {
    const auto refused = [&](const std::function<void(Model&, const Expr&, const Expr&, const Expr&)>& drive, bool angle = false, double set_to = -1) {
        Model m;
        const Expr a = m.state("a"), b = m.state("b"), power = m.parameter("power", 0.0);
        drive(m, a, b, power);
        std::vector<hjb::GridAxis> axes = {{0, 100, 101}, {0, 60, 61}};
        if (m.stateNames().size() > 2) axes.push_back({0, angle ? 2 * M_PI : 4.0, angle ? 8 : 5});
        Solver solver(reach(m, 95 - a).keepOut(hypot(a - 90, b - 45) - 1.25), hjb::gridFor(m, axes), options());
        if (set_to >= 0) solver.set(power, set_to);
        const std::string message = messageOf([&] { solver.solve(90); });
        CHECK(message == "nothing thrown" || contains(message, "a drift carries"), "%s", message.c_str());
        return message != "nothing thrown";
    };
    const auto wind = [](Model& m, const Expr& a, const Expr& b, const Expr& more_a, const Expr& more_b) { m.rate(a, 0.9 + more_a); m.rate(b, 0.4 + more_b); };
    const Interval all{-0.5, 0.5};
    CHECK(refused([&](Model& m, const Expr& a, const Expr& b, const Expr&) { const Expr u = m.control("u", all); wind(m, a, b, 0.9 * u, 0.4 * u); }), "a throttle");
    CHECK(refused([&](Model& m, const Expr& a, const Expr& b, const Expr&) { const Expr u = m.control("u", all), v = m.control("v", all); wind(m, a, b, u + 0.99 * v, 0.99 * u + v); }), "two that do nearly the same");
    CHECK(refused([&](Model& m, const Expr& a, const Expr& b, const Expr&) { const Expr c = m.state("c"); m.rate(c, m.control("u", all)); wind(m, a, b, 0.0, 0.0); }), "a control of another state");
    CHECK(!refused([&](Model& m, const Expr& a, const Expr& b, const Expr&) { wind(m, a, b, m.control("u", all), m.control("v", all)); }), "one for each axis");
    const auto gusts = [&](double most) {
        return [&, most](Model& m, const Expr& a, const Expr& b, const Expr&) {
            const auto g = m.disturbance("g", hjb::Ball{2, most});
            wind(m, a, b, m.control("u", all) + g[0], m.control("v", all) + g[1]);
        };
    };
    CHECK(!refused(gusts(0.15)) && refused(gusts(0.45)), "and against gusts");
    const auto turned = [&](double most) {
        return [&, most](Model& m, const Expr& a, const Expr& b, const Expr&) {
            const Expr h = m.angle("h"), u = m.control("u", all), v = m.control("v", Interval{-most, most});
            m.rate(h, 0.1);
            wind(m, a, b, u * cos(h) - v * sin(h), u * sin(h) + v * cos(h));
        };
    };
    CHECK(!refused(turned(0.5), true) && refused(turned(0.05), true), "forwards and sideways in the frame of a vehicle, and hardly sideways");
    const auto adjustable = [&](Model& m, const Expr& a, const Expr& b, const Expr& power) {
        const auto u = m.control("u", hjb::Ball{2, power});
        wind(m, a, b, u[0], u[1]);
    };
    CHECK(refused(adjustable) && !refused(adjustable, false, 0.5), "a control whose limit is a parameter with the value 0, and with another");
}

HJB_TEST(solver_refuses_bad_input) {
    const Line s;
    const hjb::Problem p = avoid(s.m, s.x);
    const hjb::Grid g = s.grid(21, 1);
    const auto with = [&](const std::function<void(SolverOptions&)>& change) {
        SolverOptions o = options();
        change(o);
        return messageOf([&] { Solver q(p, g, o); });
    };
    CHECK(contains(with([](SolverOptions& o) { o.factorCFL = 1.01; }), "factorCFL"), "%s", with([](SolverOptions& o) { o.factorCFL = 1.01; }).c_str());
    CHECK(contains(with([](SolverOptions& o) { o.keep = {0.1, -1}; }), "keep") && contains(with([](SolverOptions& o) { o.keep = {kInf}; }), "keep"), "times to keep V at");
    CHECK(contains(with([](SolverOptions& o) { o.backend = hjb::Backend::Host; o.kernel_file = "x"; }), "Backend::Gpu"), "a kernel for the host");
    Solver solver(p, g, options());
    CHECK(contains(messageOf([&] { solver.solve(kNaN); }), "horizon") && contains(messageOf([&] { solver.solveUntilSettled(-1); }), "horizon"), "a horizon");
    CHECK(contains(messageOf([&] { solver.solve(1e12); }), "units"), "%s", messageOf([&] { solver.solve(1e12); }).c_str());

    const hjb::Grid ring = hjb::Grid::create(1, {-1}, {1}, {21}, {P});
    CHECK(contains(messageOf([&] { Solver q(p, ring, options()); }), "Model::angle()"), "%s", messageOf([&] { Solver q(p, ring, options()); }).c_str());
    Model m;
    const Expr v = m.state("v");
    m.rate(v, m.control("u", Interval{-1, 1}));
    m.saturate(v, 0, 1);
    CHECK(contains(messageOf([&] { Solver q(avoid(m, v), hjb::gridFor(m, {{0, 1.001, 21}}), options()); }), "limits of saturate()"), "a grid that goes beyond the limits");
    CHECK(messageOf([&] { Solver q(avoid(m, v), hjb::gridFor(m, {{0, 1, 21}}), options()); }) == "nothing thrown", "and one that does not");
    hjb::Grid broken = g;
    broken.N[0] = 7;
    CHECK(contains(messageOf([&] { Solver q(p, broken, options()); }), "Grid::create"), "a grid that was changed by hand");
}

// A formula can fail at one time only, or for new values. The Solver can be used again.
HJB_TEST(solver_refuses_formulas_that_fail) {
    Model m;
    const Expr x = m.state("x"), limit = m.parameter("limit", 1.0), t = m.time();
    m.rate(x, m.control("u", Interval{-1, limit - 3 * select(t > 0.4, select(t < 0.45, 1.0, 0.0), 0.0) * select(x > 0.88, 1.0, 0.0)}));
    Solver solver(avoid(m, x), hjb::gridFor(m, {{-1, 1, 41}}), options());
    CHECK(solver.solve(0.3)->values().size() == 41, "a horizon that ends before");
    const std::string message = messageOf([&] { solver.solve(1.0); });
    CHECK(contains(message, "upper limit of 'u'") && contains(message, "x = 0.9") && contains(message, "t = 0.4"), "%s", message.c_str());
    CHECK(solver.solve(0.3)->values().size() == 41, "good again");
    solver.set(limit, -5);
    CHECK(contains(messageOf([&] { solver.solve(0.3); }), "upper limit of 'u'") && contains(messageOf([&] { solver.solve(0.3); }), "upper limit of 'u'"),
          "new values that turn the limits around, also when asked twice");
    solver.set(limit, 1);
    CHECK(solver.solve(0.3)->values().size() == 41, "and good again");

    Model n;
    const Expr y = n.state("y");
    n.rate(y, 1.0);
    const auto set = [&](const Expr& e) { return messageOf([&] { Solver(avoid(n, e), hjb::gridFor(n, {{-1, 1, 41}}), options()).solve(1.0); }); };
    CHECK(contains(set(y + log(0.5 - n.time())), "log(0.5 - t)") && contains(set(y + log(0.5 - n.time())), "t = 0.5"), "%s", set(y + log(0.5 - n.time())).c_str());
    CHECK(set(y + sqrt(1 - n.time())) == "nothing thrown", "a set that is finite until the end");
    Model k;
    const Expr z = k.state("z");
    k.rate(z, 0.01 / (k.time() - 0.50001));
    const std::string pole = messageOf([&] { Solver(avoid(k, z), hjb::gridFor(k, {{-1, 1, 41}}), options()).solve(1.0); });
    CHECK(contains(pole, "beyond all bounds") && contains(pole, "'z'") && contains(pole, "t = 0.5"), "%s", pole.c_str());
    Model far;
    const Expr e = far.state("e");
    far.rate(e, sin(far.time()));
    CHECK(contains(messageOf([&] { Solver(avoid(far, e), hjb::gridFor(far, {{-1, 1, 41}}), options()).solve(1e12); }), "units"), "too many steps to list their times");
    const auto wall = messageOf([&] { Solver(reach(n, y).keepOut(sqrt(y)), hjb::gridFor(n, {{-1, 1, 41}}), options()).solve(1.0); });
    CHECK(contains(wall, "obstacle") && contains(wall, "sqrt(y)"), "%s", wall.c_str());
}

// Equations over a distance divide by it, and people let its axis begin at 0.
HJB_TEST(solver_advises_on_axes_that_begin_at_zero) {
    Model m;
    const Expr r = m.state("r"), b = m.angle("b"), s = m.state("s");
    m.rate(r, -cos(b));
    m.rate(b, sin(b) / r + m.control("turn", Interval{-1, 1}));
    m.rate(s, 0.0);
    const auto refusal = [](const Model& model, const Expr& set, const std::vector<hjb::GridAxis>& axes) {
        return messageOf([&] { Solver(avoid(model, set), hjb::gridFor(model, axes), options()); });
    };
    const std::string one = refusal(m, r - 1, {{0, 4, 41}, {0, 2 * M_PI, 24}, {0, 1, 3}});
    CHECK(contains(one, "the rate of 'b' is not finite at r = 0") && contains(one, "; begin the axis of 'r' half a cell above 0, at 0.05") && !contains(one, "axis of 's'"), "%s", one.c_str());
    CHECK(refusal(m, r - 1, {{0.05, 4, 41}, {0, 2 * M_PI, 24}, {0, 1, 3}}) == "nothing thrown", "which helps");
    const std::string elsewhere = refusal(m, r - 1, {{-1, 4, 41}, {0, 2 * M_PI, 24}, {0, 1, 3}});
    CHECK(contains(elsewhere, "is not finite at r = 0") && !contains(elsewhere, "begin"), "not where the axis goes through 0: %s", elsewhere.c_str());

    Model never;
    const Expr v = never.state("v"), a = never.angle("a");
    never.rate(v, 1 / sin(a) + sqrt(v - 1));
    never.rate(a, 1.0);
    const std::string useless = refusal(never, v - 2, {{0, 4, 21}, {0, 2 * M_PI, 12}});
    CHECK(contains(useless, "not finite") && !contains(useless, "begin"), "nor where that does not help: %s", useless.c_str());
}

// A denominator that is never 0, which ranges over parts of the grid and of the time cannot see.
HJB_TEST(solver_finds_bounds_for_rates_that_move) {
    Model m;
    const Expr x = m.state("x"), y = m.state("y"), h = m.angle("h"), shift = m.parameter("shift", 0.0);
    m.rate(x, 5 * cos(h) + 1 / sqrt(x * x + y * y - 2 * x * y * cos(h + shift * m.time()) + 0.1));
    m.rate(y, 5 * sin(h));
    m.rate(h, m.control("turn", Interval{-1, 1}));
    Solver solver(avoid(m, hypot(x, y) - 2), hjb::gridFor(m, {{-10, 10, 41}, {-10, 10, 41}, {0, 2 * M_PI, 24}}), options(AccuracyLevel::Low));
    const int still = recorded(*solver.solve(1.0)).steps;
    solver.set(shift, 0.1);
    const int moving = recorded(*solver.solve(1.0)).steps;
    CHECK(moving >= still && moving <= still + 2, "%d steps, and %d if it moves", still, moving);
}

// Values too large for the arithmetic must not come back as numbers.
HJB_TEST(solver_overflow_is_an_error) {
    Model m;
    const Expr x = m.state("x"), size = m.parameter("size", 1.0);
    m.rate(x, m.control("u", Interval{-1, 1}));
    Solver solver(avoid(m, size * (x * x - 0.3)), hjb::gridFor(m, {{-1, 1, 41}}), options());
    const auto good = solver.solve(0.3);
    solver.set(size, kRound < 1e-10 ? 1e300 : 1e36);
    CHECK(throws<hjb::SolveError>([&] { solver.solve(0.3); }), "a set of 1e36 or 1e300 per grid step");
    Model n;
    const Expr z = n.state("z");
    n.rate(z, z);
    std::string message;
    try { Solver(worst(n, abs(z)), hjb::gridFor(n, {{-1, 1, 41}}), options()).solve(2000); } catch (const hjb::SolveError& e) { message = e.what(); }
    CHECK(contains(message, "not stable"), "a largest value that grows as exp(t): %s", message.c_str());
    solver.set(size, 1);
    CHECK(solver.solve(0.3)->values().hostVec() == good->values().hostVec(), "and then the same answer as before");
}
