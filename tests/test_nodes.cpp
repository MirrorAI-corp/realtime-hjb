// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Mirror AI, Corp.

// What the Solver finds out about formulas on a grid before it solves, against a look at
// every point, and the program that it writes for the GPU. Nothing here needs a GPU.

#include "harness.hpp"

#include "detail/kernel_source.hpp"
#include "detail/march.hpp"
#include "detail/nodes.hpp"
#include "detail/operations.hpp"
#include "detail/question.hpp"
#include "detail/thread_team.hpp"

#include <algorithm>
#include <atomic>
#include <limits>
#include <random>
#include <regex>

using namespace test;
using hjb::Expr;
using hjb::Interval;
using hjb::Model;
using hjb::detail::GridPoint;
using hjb::detail::NodeSearch;
using hjb::detail::Range;
using hjb::detail::Tape;
using hjb::detail::Times;

namespace {

hjb::Field roughTable(int n) {
    std::mt19937 rng(3);
    std::vector<double> values(std::size_t(n * n));
    for (double& v : values) v = double(rng()) / 4294967296.0;
    return hjb::Field("rough", {{-1, 1, n}, {-1, 1, n}}, values);
}

/// The largest value at the grid points and at n + 1 times from 0 to `end`.
double largestByLooking(const hjb::Grid& g, const Tape& tape, double end, int n) {
    double most = 0;
    forEachPoint(g, [&](int, const double* x) {
        for (int k = 0; k <= n; ++k) {
            double v;
            tape.evaluate({x, end * k / n, nullptr, nullptr, nullptr}, &v);
            most = std::max(most, v);
        }
    });
    return most;
}

} // namespace

HJB_TEST(nodes_largest_value) {
    Model m;
    const Expr x = m.state("x"), y = m.state("y"), t = m.time();
    const hjb::Grid g = square(81);
    const NodeSearch nodes(g, nullptr, nullptr);
    GridPoint where;
    const struct { const char* what; Expr formula; double end; double room; } cases[] = {
        {"at a corner", abs(x) + 2 * abs(y), 0, 1e-3},
        {"inside", exp(-10 * (pow(x - 0.31, 2) + pow(y + 0.42, 2))), 0, 1e-3},
        {"a rough table, where ranges say nothing", roughTable(81)({x, y}) + roughTable(81)({y, x}), 0, 1e-3},
        {"nowhere", 0 * x, 0, 1e-3},
        {"over time, in the middle", abs(x) + sin(5 * t), 1, 1e-3},
        {"over time, for a moment", abs(x) * select(t < 0.7, 1.0, select(t < 0.71, 5.0, 2.0)), 1, 1e-3},
        {"over time, a rough table", roughTable(81)({x, y}) * abs(sin(5 * t)) + roughTable(81)({y, x}), 1, 1e-3},
        {"over time, with a denominator that is never 0", 1 / (x * x + y * y - 2 * x * y * cos(t) + 0.01), 1, 1e-3},
    };
    for (const auto& c : cases) {
        const Tape tape({c.formula});
        const double found = nodes.largest(tape, c.end > 0 ? Times::upTo(c.end) : Times(), where);
        const double most = largestByLooking(g, tape, c.end, c.end > 0 ? 400 : 1);
        CHECK(found >= most * (1 - 1e-12) && found <= most * (1 + 2 * c.room), "%s: %.6f, by looking at all points %.6f", c.what, found, most);
    }
    const hjb::Grid fine = square(201);
    const hjb::Field rough = roughTable(201);
    const Tape sum({rough({x, y}) + rough({y, x})});
    const double found = NodeSearch(fine, nullptr, nullptr).largest(sum, Times(), where), most = largestByLooking(fine, sum, 0, 1);
    CHECK(near(found, most, 1.1e-3) && found >= most, "a larger rough table: %.6f, by looking at all points %.6f", found, most);

    // 1 / x is infinite at the point 0, which is exact in steps of 1 / 32, but on a grid that leaves
    // 0 out it is finite.
    const hjb::Grid with_zero = square(65), without_zero = square(80);
    CHECK(std::isinf(NodeSearch(with_zero, nullptr, nullptr).largest(Tape({abs(y / x)}), Times(), where)) && where.x[0] == 0,
          "a division by zero at x = %g", where.x[0]);
    CHECK(near(NodeSearch(without_zero, nullptr, nullptr).largest(Tape({abs(y / x)}), Times(), where), 79, 2e-3), "no grid point at zero");
    CHECK(std::isinf(nodes.largest(Tape({abs(x / (t - 0.5))}), Times::upTo(1), where)) && std::fabs(where.t - 0.5) < 1e-5, "infinite near t = %g", where.t);
    // The same where every point has to be looked at, and with a pole between two of the moments at which
    // the formula is evaluated.
    const auto rough3 = [&](const Expr& e) { return nodes.largest(Tape({e + 1 / (x * x + y * y - 2 * x * y * cos(t) + 0.01)}), Times::upTo(1), where); };
    CHECK(near(rough3(1e-9 / abs(t - 1.5)), 100, 0.2) && std::isinf(rough3(1e-9 / abs(t - 0.3000005))) && near(where.t, 0.3, 1e-5), "a pole at t = %g", where.t);
}

HJB_TEST(nodes_find_a_point) {
    Model m;
    const Expr x = m.state("x"), y = m.state("y"), t = m.time();
    const hjb::Grid g = square(81);
    const NodeSearch nodes(g, nullptr, nullptr);
    GridPoint where;
    int visited = 0;
    const auto finite = [&](const Range* r) { ++visited; return r->finite; };
    const auto infiniteAt = [&](const Tape& tape) {
        return [&](const GridPoint& p) {
            double v;
            tape.evaluate(nodes.at(p), &v);
            return !std::isfinite(v);
        };
    };
    const Tape root({sqrt(0.98 - x)}), pole({y / (t - 0.5)}), edge({log(1 - x)});
    CHECK(nodes.find(root, Times(), finite, infiniteAt(root), where) && where.x[0] == 1 && where.side[0] == 1, "the root fails at x = %g only", where.x[0]);
    CHECK(nodes.find(Tape({sqrt(0.98 + x)}), Times(), finite, infiniteAt(Tape({sqrt(0.98 + x)})), where) && where.side[0] == -1, "and at the other end");
    visited = 0;
    CHECK(!nodes.find(Tape({sqrt(1 - x)}), Times(), finite, infiniteAt(Tape({sqrt(1 - x)})), where) && visited < 100, "one that fails nowhere (%d looks)", visited);
    CHECK(nodes.find(pole, Times({0, 0.25, 0.5, 1}), finite, infiniteAt(pole), where) && where.t == 0.5, "at t = %g", where.t);
    CHECK(!nodes.find(pole, Times({0, 0.25, 0.75, 1}), finite, infiniteAt(pole), where), "a time that no step uses does not count");
    CHECK(!nodes.find(edge, Times(), finite, infiniteAt(edge), where, 0, -1) && nodes.find(edge, Times(), finite, infiniteAt(edge), where, 0, 1),
          "only at one end of an axis");

    // Ranges say nothing about two rough tables that add up to 1, so that threads share the points. Two of them fail.
    std::vector<double> bumps(401 * 401, 0.0);
    bumps[401 * 200 + 77] = bumps[401 * 300 + 5] = 1;
    const hjb::Field bump("bump", {{-1, 1, 401}, {-1, 1, 401}}, bumps), rough = roughTable(401);
    std::vector<double> others = rough.values();
    for (double& v : others) v = 1 - v;
    const hjb::Field other("other", {{-1, 1, 401}, {-1, 1, 401}}, others);
    const hjb::Grid fine = square(401);
    const Tape sum({rough({x, y}) + other({x, y}) + 9 * bump({x, y})});
    int different = 0;
    for (int k = 0; k < 5; ++k) {
        const bool found = NodeSearch(fine, nullptr, nullptr).find(sum, Times(), [](const Range* r) { return r->hi < 1.01; }, [&](const GridPoint& p) {
            double v;
            sum.evaluate({p.x, p.t, nullptr, nullptr, nullptr}, &v);
            return v > 5;
        }, where);
        different += !found || where.x[0] != fine.coord(0, 200) || where.x[1] != fine.coord(1, 77);
    }
    CHECK(different == 0, "the same of two points every time, x = %g, y = %g", where.x[0], where.x[1]);

    // Only y decides whether this is finite, so only y is divided. The bottom is (y - 0.3)^2 + 1e-4.
    const Expr z = m.state("z");
    const hjb::Grid deep = hjb::Grid::create(3, {-1, -1, -1}, {1, 1, 1}, {81, 81, 81}, {C, C, C});
    visited = 0;
    const Tape ratio({(x * z + t) / (y * y - 0.6 * y + 0.0901)});
    CHECK(!NodeSearch(deep, nullptr, nullptr).find(ratio, Times({0, 0.1, 0.2, 0.3}), finite, infiniteAt(ratio), where) && visited < 200, "%d looks at a division", visited);
}

HJB_TEST(nodes_tables_and_edges) {
    Model m;
    const Expr x = m.state("x"), y = m.state("y"), z = m.state("z"), t = m.time();
    const hjb::Grid g = hjb::Grid::create(3, {-1, -2, 0}, {1, 2, 1}, {41, 90, 7}, {C, C, C});
    const NodeSearch nodes(g, nullptr, nullptr);
    const std::vector<double> table = nodes.table(Tape({x * z}), 0b101);
    bool same = table.size() == 41 * 7;
    for (int i = 0; i < 41 && same; ++i)
        for (int k = 0; k < 7; ++k) same = same && table[std::size_t(7 * i + k)] == g.coord(0, i) * g.coord(2, k);
    CHECK(same, "a table of the first and the last axis");
    CHECK(nodes.table(Tape({x * z + y}), 0b111).size() == 41 * 90 * 7, "a large table, made in several threads");

    // Grid steps: 0.05 along x, 0.0449 along y. The distance changes most along the steeper axis.
    const auto disc = nodes.edge(Tape({3 * hypot(x, y) - 1.5}), {0.0});
    CHECK(disc.largest_step > 0.1495 && disc.largest_step < 0.1501 && disc.smallest_step > 0.09, "a disc: %.4f to %.4f per grid step",
          disc.smallest_step, disc.largest_step);
    // At a corner that lies on a grid point, only the points on one side of it differ.
    const hjb::Grid fine = square(101);
    std::vector<double> times;
    for (int k = 0; k <= 100; ++k) times.push_back(0.01 * k);
    const auto box = NodeSearch(fine, nullptr, nullptr).edge(Tape({max(abs(x), abs(y - 0.75 + 1.5 * t)) - 0.2}), times);
    CHECK(box.smallest_step > 0.0199 && box.largest_step < 0.0201, "a square that moves: at least %.4f per grid step", box.smallest_step);
    CHECK(nodes.edge(Tape({x + 5}), {0.0}).largest_step > 0.0499, "a set that is not on the grid");
    // 0 inside: a wall that ends close to a point, and a gap with a single point.
    const auto hollow = nodes.edge(Tape({max(abs(x) - 0.299, 0.0)}), {0.0}), gap = nodes.edge(Tape({max(0.04 - abs(x - 0.01), 0.0)}), {0.0}), kink = nodes.edge(Tape({max(0.03 - abs(x), 0.0)}), {0.0});
    CHECK(near(hollow.smallest_step, 0.05, 1e-9) && near(gap.smallest_step, 0.05, 1e-9) && near(kink.smallest_step, 0.05, 1e-9), "sets that are flat inside: %.4f, %.4f and %.4f per grid step",
          hollow.smallest_step, gap.smallest_step, kink.smallest_step);
}

HJB_TEST(threads_do_every_iteration_once) {
    std::atomic<int> wrong{0};
    for (const int part : {1, 7, 1024})
        for (const int n : {0, 1, 8, 5000}) {
            std::vector<std::atomic<int>> done(std::size_t(n) + 1);
            hjb::detail::ThreadTeam(4).run(n, [&](int begin, int end) {
                wrong += end - begin > part;
                for (int i = begin; i < end; ++i) ++done[std::size_t(i)];
            }, part);
            for (int i = 0; i <= n; ++i) wrong += done[std::size_t(i)] != (i < n);
        }
    CHECK(wrong == 0, "%d iterations left out or done twice, or parts too large", wrong.load());
}

// Parts of a set that lie between the grid points, which are 0.05 apart.
HJB_TEST(nodes_find_what_is_lost) {
    Model m;
    const Expr x = m.state("x"), y = m.state("y"), h = m.angle("h"), t = m.time();
    const hjb::Grid g = hjb::Grid::create(3, {-1, -1, 0}, {1, 1, 2 * M_PI}, {41, 41, 40}, {C, C, P});
    const NodeSearch nodes(g, nullptr, nullptr);
    GridPoint where;
    const auto lost = [&](const Expr& e, std::vector<double> times = {0.0}) { return nodes.findLost(Tape({e}), times, where); };
    CHECK(lost(abs(x - 0.025) - 0.01) && std::fabs(where.x[0]) < 1e-12, "a wall between two rows of points, after x = %g", where.x[0]);
    CHECK(!lost(abs(x) - 0.01) && !lost(abs(x - 0.01) - 0.02), "walls with points in them");
    CHECK(lost(abs(x - 0.3 * y - 0.61) - 0.005), "an oblique wall, which has a point here and there");
    CHECK(lost(max(abs(x - 0.025), y) - 0.001) && lost(min(hypot(x, y) - 0.4, abs(x - 0.825) - 0.002)), "half a wall, and one beside a disc");
    CHECK(!lost(hypot(x - 0.013, y + 0.021) - 0.41) && !lost(max(abs(x - 0.013), abs(y + 0.021)) - 0.31) && !lost(max(abs(x - y), abs(x + y)) - 0.52), "edges and corners of thick sets");
    CHECK(!lost(hypot(x - 0.025, y - 0.0404) - 0.41), "the top of a disc between two points, with others below");
    CHECK(lost(hypot(x - 0.025, y - 0.025) - 0.02) && !lost(hypot(x - 0.025, y - 0.025) - 0.04), "a disc between four points, and one that has them");
    CHECK(lost(abs(sin((h - 0.05 * M_PI / 2) / 2)) - 0.01) && !lost(abs(sin(h / 2)) - 0.01), "across the seam of an angle");
    CHECK(!lost(max(max(abs(x + 0.2), abs(y)), 1 - cos(h)) - 0.3) && lost(max(max(abs(x + 0.225), abs(y)), 1 - cos(h)) - 0.02), "in three dimensions");
    CHECK(!lost(abs(x - t) - 0.01) && lost(abs(x - t) - 0.01, {0.0, 0.025}), "at one of two times");
    CHECK(lost(abs(x - 0.31 * y - 0.6121) - 1e-7) && lost(abs(x - 0.31 * y - 0.6121)) && lost(select(abs(x - 0.31 * y - 0.6121) < 0.004, -1.0, 1.0)), "however thin, and one without a slope");
    const auto door = [&](double width, double leaf) { return min(max(abs(x - 0.025) - 0.15, width / 2 - abs(y)), max(abs(x - 0.025) - leaf / 2, abs(y) - 0.2)); };
    CHECK(lost(door(0.12, 0.02)) && lost(door(0.09, 0.02)) && !lost(door(0.12, 0.13)), "a thin door in a narrow opening of a thick wall, and a thick one");
    // Many threads look at the cells. Of several parts the first in the order of the cells counts, whoever finds one first.
    Expr many = max(abs(x) - 0.5, abs(y) - 0.5);   // its edges lie on grid lines, which takes the most looks
    for (int k = 0; k < 30; ++k) many = min(many, hypot(x - 0.725 + 0.05 * (k % 5), y + 0.725 - 0.05 * k) - 0.01);
    int others = 0;
    CHECK(lost(many), "small discs beside a square");
    const GridPoint before = where;
    for (int k = 0; k < 20; ++k) others += !lost(many) || where.x[0] != before.x[0] || where.x[1] != before.x[1];
    CHECK(others == 0 && !lost(max(abs(x) - 0.5, abs(y) - 0.5)), "%d of 20 times another disc", others);
    int touching = 0;   // the grid with a tip, on a point or a line, as round numbers do
    for (int k = 0; k < 90; ++k) {
        const double a = 0.0698 * k, at = k % 3 ? 0.0 : 0.0123;
        const Expr along = x * std::cos(a) + (y - at) * std::sin(a), aside = (y - at) * std::cos(a) - x * std::sin(a), corner = max(abs(aside) - 0.35 * along, along - 0.8);
        touching += lost(corner) || nodes.thinnest(Tape({corner}), {0.0}, ~0u, 2).steps < 2;
    }
    CHECK(touching == 0, "%d of 90 corners of 39 degrees with the tip on a grid point or line are thin", touching);
    int corners = 0, needles = 0;   // of large triangles that point anywhere, and may pass between the points
    for (int k = 0; k < 72; ++k) {
        const double a = 0.0873 * k, px = 0.011 * (k % 7), py = 0.007 * (k % 5);
        const Expr along = (x - px) * std::cos(a) + (y - py) * std::sin(a), aside = (y - py) * std::cos(a) - (x - px) * std::sin(a);
        const auto triangle = [&](double degrees) { return max(abs(aside) - std::tan(degrees * M_PI / 360) * along, along - 0.8); };
        for (const double degrees : {25.0, 40.0, 70.0}) corners += lost(triangle(degrees)) || nodes.thinnest(Tape({triangle(degrees)}), {0.0}, ~0u, 2).steps < 2;
        needles += lost(triangle(6)) || nodes.thinnest(Tape({triangle(6)}), {0.0}, ~0u, 2).steps < 2;
    }
    CHECK(corners == 0 && needles == 72, "corners of thick triangles: %d of 216 are thin, and %d of 72 of 6 degrees", corners, needles);
}

// Parts of a set that are less than two grid steps of 0.05 across, but have a point.
HJB_TEST(nodes_find_what_is_thin) {
    Model m;
    const Expr x = m.state("x"), y = m.state("y"), h = m.angle("h"), t = m.time();
    const hjb::Grid g = hjb::Grid::create(3, {-1, -1, 0}, {1, 1, 2 * M_PI}, {41, 41, 40}, {C, C, P});
    const NodeSearch nodes(g, nullptr, nullptr);
    GridPoint where;
    int axis = -1;
    const auto thickness = [&](const Expr& e, double steps, std::vector<double> times = {0.0}, unsigned beyond_ends = ~0u) {
        const NodeSearch::Thin part = nodes.thinnest(Tape({e}), times, beyond_ends, steps);
        where = part.where;
        axis = part.axis;
        return part.steps;
    };
    const auto thin = [&](const Expr& e, std::vector<double> times = {0.0}, unsigned beyond_ends = ~0u) { return thickness(e, 2, times, beyond_ends) < 2; };
    for (const double middle : {0.0, 0.01, 0.024}) {
        int wrong = 0;
        for (const double half : {0.026, 0.03, 0.049, 0.051, 0.06, 0.09}) {   // each of them has a point
            wrong += thin(abs(x - middle) - half) != (half < 0.05);
            wrong += thin(max(abs(y - middle), abs(x)) - half) != (half < 0.05);
            wrong += thin(select(abs(x - middle) <= half, -1.0, 1.0)) != (half < 0.05);
        }
        CHECK(wrong == 0, "walls around %g: %d of 18 wrong", middle, wrong);
    }
    CHECK(thin(abs(x) - 1e-9) && thin(max(abs(x) - 0.03, 0.0)) && thin(abs(x + y) / std::sqrt(2) - 0.03) && !thin(abs(x + y) / std::sqrt(2) - 0.04), "a line, a wall of 0, and oblique walls, which are 1.4 times as thick along the axes");
    CHECK(thin(min(hypot(x, y) - 0.4, max(abs(x - 0.8) - 0.03, y))) && near(where.x[0], 0.8, 0.026), "half a wall beside a disc, at x = %g", where.x[0]);
    int tips = 0;
    for (int k = 0; k < 40; ++k) {
        const double a = 0.013 * k, b = 0.007 * k;
        const Expr along = (x - b) * std::cos(a) + y * std::sin(a), aside = y * std::cos(a) - (x - b) * std::sin(a);
        const Expr wedge = abs(y - b) - 0.7 * (x - 0.01 * b + 0.5);   // 1.4 grid steps wider with every step
        tips += thin(max(wedge, x - 0.5)) + thin(hypot(x - a, y + b) - 0.41) + thin(max(abs(along), abs(aside)) - 0.31) + thin(hypot(x - b, y - 0.3 * b) - 0.11) + thin(-hypot(x - a, y + b) + 0.11);
    }
    CHECK(tips == 0, "the edges and corners of thick sets are not thin: %d of 200", tips);
    const auto door = [&](double leaf) { return min(max(abs(x) - 0.15, 0.1 - abs(y)), max(abs(x) - leaf / 2, abs(y) - 0.2)); };
    CHECK(thin(door(0.08)) && std::fabs(where.x[1]) < 0.11 && !thin(door(0.12)), "a door of 1.6 grid steps in a wall of 6, at y = %g, and one of 2.4", where.x[1]);
    CHECK(thin(sqrt(0.0009 - x * x) - 1), "a wall beside which the formula is not finite");
    CHECK(thin(abs(x) - 0.035 - 0.5 * abs(y - 0.02)) && !thin(abs(x) - 0.055 - 0.5 * abs(y - 0.02)), "the neck of an hourglass");
    CHECK(!thin(max(abs(y - 0.013) - 0.35 * (x - 0.93), x - 2)) && thin(max(abs(y - 0.013) - 0.35 * (x - 0.93), x - 2), {0.0}, 0), "a corner that only reaches into the grid, and one that ends there");
    CHECK(!thin(hypot(x - 1.35, y - 0.013) - 0.37) && !thin(max(abs(x + 1.2) - 0.23, abs(y - 0.013) - 0.2)), "what only reaches into the grid is as thick as beyond its end");
    CHECK(!thin(hypot(x - 0.95, y) - 0.1) && !thin(x + 0.97) && !thin(0.97 - x) && !thin(x + 5) && !thin(x - 5), "sets may go on beyond the grid");
    CHECK(thin(abs(x - 1) - 0.03) && thin(max(abs(x) - 0.03, 0.9 - y), {0.0, 1.0}), "or not, and a wall in the last of all lines");
    CHECK(thin(x + 0.97, {0.0}, 0b110) && thin(0.97 - x, {0.0}, 0b110) && !thin(x + 0.87, {0.0}, 0) && !thin(x + 5, {0.0}, 0) && !thin(x - 5, {0.0}, 0),
          "or end there");
    CHECK(thin(abs(sin(h / 2)) - 0.05) && !thin(abs(sin(h / 2)) - 0.09), "across the seam of an angle, in steps of 0.157");
    CHECK(!thin(hypot(x, y, 0.3 * sin(h)) - 0.2) && thin(max(hypot(x, y) - 0.2, abs(sin(h / 2)) - 0.05)), "in three dimensions");
    CHECK(!thin(min(hypot(x, y) - 0.3, x - t)) && thin(select(t < 0.5, hypot(x, y) - 0.3, abs(x) - 0.01), {0.0, 1.0}) && where.t == 1, "at one of two times");

    int sharp = 0, spurs = 0;   // the corner of a triangle, whatever the angle, and a wall that sticks out of a building
    for (int k = 0; k < 20; ++k) {
        const double at = 0.0043 * k;
        for (const double degrees : {20.0, 30.0, 45.0, 60.0}) sharp += thin(max(abs(y - at) - std::tan(degrees * M_PI / 360) * (x - at + 0.6), x - 0.7));
        spurs += thin(max(abs(y - at) - 0.026, min(max(x - at, -0.9 - x), max(x - 0.4, 0.0 - x))));
        spurs += thin(min(max(abs(y - at) - 0.04, abs(x) - 0.4), max(abs(y), abs(x + 0.6)) - 0.21));
    }
    CHECK(sharp == 0 && spurs == 40 && thin(max(abs(y) - 0.04 * (x + 0.8), x - 0.7)), "%d of 80 corners, %d of 40 spurs, and a needle of 5 degrees", sharp, spurs);
    int horns = 0;   // of a crescent that is three grid steps thick, on lines that also cross its body
    for (int k = 0; k < 40; ++k) {
        const double a = 0.0031 * k, b = 0.0047 * k;
        horns += thin(max(hypot(x - a, y - b) - 0.4, 0.4 - hypot(x - a - 0.15, y - b)));
    }
    CHECK(horns == 0, "%d of 40 crescents are thin", horns);
    int refused = 0;   // round-off puts some of the points beside the edges
    for (int k = 2; k < 39; ++k) refused += thin(abs(x - (0.05 * k - 1)) - 0.05) + thin(abs(y - 0.05 * (k - 20)) - 0.05);
    CHECK(refused == 0, "%d of 74 walls of two steps with their edges on grid points", refused);

    // How thick they are, for limits other than two steps.
    const double disc = thickness(hypot(x - 0.01, y + 0.02) - 0.11, 6), wall = thickness(max(abs(y - 0.013) - 0.07, x), 6);
    CHECK(near(disc, 4.4, 0.02) && near(wall, 2.8, 1e-3) && axis == 1 && near(where.x[1], 0.013, 0.01), "a disc of 4.4 steps: %.2f, and a wall of 2.8 across y: %.3f", disc, wall);
    CHECK(std::isinf(thickness(hypot(x, y) - 0.16, 6)) && std::isinf(thickness(max(abs(x + y), abs(x - y)) - 0.25, 6)), "a disc of 6.4 steps and a square on its corner");
    const double corner = thickness(min(hypot(x - 0.45, y - 0.45) - 0.06, min(x, y) - 0.3), 6);
    CHECK(near(corner, 2.4, 0.05) && near(where.x[1], 0.45, 0.15), "a disc of 2.4 steps, two steps from the walls of a corner: %.2f", corner);
    // A ball with one point, on a grid with many lines, and on one with more than are looked at when it stands still.
    const Expr z = m.state("z");
    const hjb::Grid deep = hjb::Grid::create(4, {-1, -1, 0, -1}, {1, 1, 2 * M_PI, 1}, {201, 201, 4, 201}, {C, C, P, C});
    int found = 0;
    for (int k = 0; k < 8; ++k) {
        const double at[3] = {0.01 * (k & 1), 0.01 * (k >> 1 & 1), 0.01 * (k >> 2 & 1)};
        found += NodeSearch(deep, nullptr, nullptr).thinnest(Tape({hypot(x - at[0], y - at[1], z - at[2]) - 0.005}), {0.0}, ~0u, 2).steps < 2;
    }
    double least = 9, largest = 0;
    for (int k = 0; k < 27; ++k) {   // a line that touches it beside its middle is no reason to call a ball of 2.6 steps thin
        const double at[3] = {0.005 * (k % 3), 0.005 * (k / 3 % 3), 0.005 * (k / 9)};
        const double steps = NodeSearch(deep, nullptr, nullptr).thinnest(Tape({hypot(x - at[0], y - at[1], z - at[2]) - 0.013}), {0.0}, ~0u, 4).steps;
        least = std::min(least, steps);
        largest = std::max(largest, steps);
    }
    CHECK(least > 2.5 && largest < 2.61, "a ball of 2.6 grid steps has %.2f to %.2f", least, largest);
    CHECK(found == 8, "a ball of one grid step is found at %d of 8 places on 201^3 points", found);
}

// Whether a set is hollow: no point near one of its points is deep in it. Edges and corners on grid
// points are not.
HJB_TEST(nodes_shallow_sets) {
    Model m;
    const Expr x = m.state("x"), y = m.state("y"), t = m.time();
    const hjb::Grid g = square(41);   // steps of 0.05
    const NodeSearch nodes(g, nullptr, nullptr);
    const auto shallow = [&](const Expr& e, std::vector<double> times = {0.0}) { return nodes.isShallow(Tape({e}), times, 0.02); };
    CHECK(!shallow(max(abs(x), abs(y)) - 0.25) && !shallow(hypot(x, y) - 0.33) && !shallow(max(abs(x - 0.02), y) - 0.06) && !shallow(x + 5), "signed distances");
    CHECK(shallow(max(max(abs(x), abs(y)) - 0.25, 0.0)) && shallow(select(x < 0.3, 0.0, 1.0)) && shallow(abs(x) - 1e-9) && shallow(abs(x) - 0.01), "0 inside, or a single row of points near its edge");
    CHECK(shallow(min(max(abs(x), abs(y)) - 0.25, max(hypot(x - 0.6, y) - 0.2, 0.0))), "one of two parts");
    CHECK(shallow(select(t < 0.5, abs(x) - 0.25, max(abs(x) - 0.25, 0.0)), {0.0, 1.0}), "at one of two times");
}

HJB_TEST(movement_of_an_edge) {
    const double before[5] = {-0.1, 0.4, 1.0, 1.5, 0.8}, now[5] = {-0.1, 0.4, 0.8, 1.5, 0.4};
    for (const hjb::BoundaryType edge : {P, C}) {
        const auto view = hjb::detail::gridView<double, 1>(hjb::Grid::create(1, {0}, {1}, {5}, {edge}));
        const auto at = [&](int i, double step) { return hjb::detail::edgeMovement(view, hjb::detail::Cell<1>{i, {i}}, now, before, step); };
        CHECK(at(2, 0.1) == 0 && at(1, 0.1) == 0, "no movement away from the edge, or where V is as before");
        if (edge == P) CHECK(near(at(4, 0.1), 0.4 / 1.1, 1e-12), "the edge can lie on the seam of a periodic axis: %.3f steps", at(4, 0.1));
        else CHECK(at(4, 0.1) == 0, "and there is none beyond the end of another axis");
    }
    const double was[3] = {1.0, 1.0, 1.0}, is[3] = {1.0, -0.2, 1.0};
    const auto view = hjb::detail::gridView<double, 1>(hjb::Grid::create(1, {0}, {1}, {3}, {C}));
    const auto middle = [&](const double* a, const double* b, double step) { return hjb::detail::edgeMovement(view, hjb::detail::Cell<1>{1, {1}}, a, b, step); };
    CHECK(near(middle(is, was, 0.1), 1, 1e-12) && near(middle(is, was, 2.4), 0.5, 1e-12), "in steps of the change to the next cell, or of a given one if that is larger");
    const double flat[3] = {1.0, 1.0, 1.0}, dip[3] = {1.0, -0.2, 1.0};
    CHECK(near(middle(flat, dip, 0.1), 12, 1e-12), "an edge that is gone has moved");
    const auto changed = [&](const double* a, const double* b, hjb::detail::Movement what) { return hjb::detail::movement(view, hjb::detail::Cell<1>{1, {1}}, a, b, 0.1, what); };
    CHECK(near(changed(is, was, hjb::detail::kOfValues), 12, 1e-12) && changed(is, was, hjb::detail::kUpwards) == 0 && near(changed(flat, dip, hjb::detail::kUpwards), 12, 1e-12),
          "all changes, or only those upwards");
}

// Tables are read in the kernel by another function than in the reference.
HJB_TEST(kernel_tables_equal_the_reference) {
    std::mt19937 rng(5);
    const auto number = [&](double lo, double hi) { return lo + (hi - lo) * double(rng()) / 4294967296.0; };
    std::vector<double> values(5 * 4 * 3);
    for (double& v : values) v = number(-1, 1);
    const hjb::Field f("f", {{-1, 1, 5}, {0, 2, 4, true}, {3, 4, 3}}, values);
    const int points[3] = {5, 4, 3};
    double worst = 0, slope = 0, most = 0;
    for (int k = 0; k < 20000; ++k) {
        const double at[3] = {number(-1.5, 1.5), number(-7, 7), number(2.5, 4.5)};
        const hjb::detail::Place<double> places[3] = {hjb::detail::place<5, false>(at[0], -1.0, 2.0), hjb::detail::place<4, true>(at[1], 0.0, 2.0),
                                                      hjb::detail::place<3, false>(at[2], 3.0, 2.0)};
        const auto reference = [&](int axis) { return hjb::detail::lookup(*f.data(), values.data(), at, axis); };
        worst = std::max(worst, std::fabs(hjb::detail::interpolate(values.data(), places, points) - reference(-1)));
        slope = std::max(slope, std::fabs(2 * hjb::detail::interpolate<0>(values.data(), places, points) - reference(0)));
        slope = std::max(slope, std::fabs(2 * hjb::detail::interpolate<1>(values.data(), places, points) - reference(1)));
        most = std::max(most, std::fabs(reference(1)));
    }
    CHECK(worst < 1e-12 && slope < 1e-11 && most > 1, "values differ by %.1e, slopes by %.1e", worst, slope);
    const double nan = std::numeric_limits<double>::quiet_NaN();
    using hjb::detail::maximum;
    using hjb::detail::minimum;
    CHECK(std::isnan(minimum(nan, 1.0)) && std::isnan(minimum(1.0, nan)) && std::isnan(maximum(nan, 1.0)) && std::isnan(maximum(1.0, nan)) &&
              minimum(1.0, 2.0) == 1 && maximum(1.0, 2.0) == 2, "min and max let NaN through");
    CHECK(hjb::detail::power<1>(3.0) == 3 && hjb::detail::power<5>(3.0) == 243 && hjb::detail::power<8>(2.0) == 256, "powers");
}

namespace {

struct Car {
    Model m;
    Expr x = m.state("x"), y = m.state("y"), v = m.state("v"), h = m.angle("h");
    explicit Car(double wind) {
        const Expr drag = 1 / (2 + v * v + cos(h));
        m.rate(x, v * cos(h) + wind);
        m.rate(y, v * sin(h));
        m.rate(v, (m.control("a", Interval{-wind, 1.5}) - 0.1 * v) * drag);
        m.rate(h, m.control("w", Interval{-1, 1}) * drag * m.parameter("grip", 1));
    }
};
hjb::detail::KernelSource source(const hjb::Problem& p, hjb::Precision precision = hjb::Precision::FP32) {
    return {hjb::detail::Question(p), precision, 5};
}
int count(const std::string& text, const std::string& part) {
    int n = 0;
    for (std::size_t at = text.find(part); at != std::string::npos; at = text.find(part, at + 1)) ++n;
    return n;
}

} // namespace

// A saved kernel is used on another computer if the text is the same to the last character, but
// cos(0.3) can differ there in its last digit.
HJB_TEST(source_does_not_depend_on_the_last_digit) {
    const Car a(0.3), b(std::nextafter(0.3, 1));
    const std::string text = source(avoid(a.m, hypot(a.x, a.y) - 2)).text;
    CHECK(text == source(avoid(b.m, hypot(b.x, b.y) - 2)).text, "the same text for 0.3 and the next number");
    std::regex numbers("(Real\\()?-?[0-9]*\\.[0-9]+");
    int bad = 0;
    for (std::sregex_iterator i(text.begin(), text.end(), numbers), end; i != end; ++i) {
        const std::string n = i->str();
        bad += n.rfind("Real(", 0) != 0 || (n.find(".25") == std::string::npos && n.find(".5") == std::string::npos && n.find(".75") == std::string::npos);
    }
    CHECK(bad == 0, "only halves and quarters, each with its type");
    CHECK(text.find("double") == std::string::npos, "no double in a kernel for FP32");
}

// The numbers are counted in the order in which one reads them. If the compiler of the library
// decided the order, the text would be another one on another computer.
HJB_TEST(source_does_not_depend_on_the_compiler) {
    Model m;
    const Expr x = m.state("x"), y = m.state("y"), t = m.time();
    m.rate(x, 1.0);
    m.rate(y, 1.0);
    const hjb::Field f("f", {{-1.1, 1.3, 5}, {0.1, 2.3, 4}}, std::vector<double>(20, 1.0));
    const Expr set = select(x * t + 0.11 < y - 0.12, x * 0.13 + t, sin(t * y) * 0.14) + f({x + 0.15, 0.16 * t}) + max(min(x * t, 0.17), 0.18) +
                     (0.19 - x * t) / (0.21 + pow(x + t, 2)) + atan2(0.22, x * t);
    const std::string text = source(avoid(m, set)).text;
    const std::regex use("target_number\\[([0-9]+)\\]");
    int next = 0, wrong = 0;
    for (std::sregex_iterator i(text.begin() + std::ptrdiff_t(text.find("Real target(")), text.end(), use), end; i != end; ++i) {
        const int k = std::stoi((*i)[1]);
        wrong += k > next;
        next += k == next;
    }
    CHECK(wrong == 0 && next > 15, "%d numbers, %d out of order", next, wrong);
}

// Single precision ends at 3.4e38, and 1 / x of a number below 1.2e-38 is infinite there.
HJB_TEST(source_knows_what_single_precision_cannot_do) {
    Model m;
    const Expr x = m.state("x"), y = m.state("y"), t = m.time();
    m.rate(x, 1.0);
    m.rate(y, 1.0);
    const auto misfit = [&](const Expr& e, double at_x, double at_y) {   // with t = 1, which the kernel must not leave to the host
        const hjb::detail::KernelSource s = source(avoid(m, e));
        const hjb::detail::KernelSource::Function& f = s.functions.at(1);
        const double state[2] = {at_x, at_y};
        std::vector<double> values(f.computed.size());
        f.tape.evaluate({state, 1.0, nullptr, nullptr, nullptr}, values.data());
        return f.misfit(std::vector<Range>(values.begin(), values.end()).data()).value_or(1.0);
    };
    const Expr r = 7e6 * x * t + y;
    CHECK(near(misfit(1e40 / pow(r, 7), 1, 0) / std::pow(7e6, 7), 1, 1e-9), "the seventh power of 7e6 m is %.3g", misfit(1e40 / pow(r, 7), 1, 0));
    CHECK(misfit(1e30 * pow(r, -7), 1, 0) > 1e47 && misfit(1e30 * pow(r, -5), 1, 0) == 1 && misfit(pow(r, 5), 1, 0) == 1, "also as a negative power; the fifth fits");
    CHECK(misfit(1e-5 * y / (1e-40 * x * t), 1, 1) < 1e-39 && misfit(1e-20 * exp(-100 * x * t) + y, 1, 1) == 1, "a small divisor (%.3g), and a small number that is only added (%.3g)", misfit(1e-5 * y / (1e-40 * x * t), 1, 1), misfit(1e-20 * exp(-100 * x * t) + y, 1, 1));
    CHECK(misfit(select(x * t < 2, x * t, exp(100 * x * t)), 1, 1) == 1 && misfit(select(x * t < 2, x * t, exp(100 * x * t)), 3, 1) > 1e38, "a branch that is not taken does not count");
    CHECK(misfit(1e-60 * pow(1e10 * x, 6) + y * t, 1, 1) == 1 && misfit(1e60 * x + y * t, 1, 1) > 1e38, "tables are made in double precision, but have to fit in the end");
}

HJB_TEST(source_computes_things_once) {
    const Car car(0.3);
    const auto s = source(avoid(car.m, hypot(car.x, car.y) - 2));
    int one_axis = 0, two_axes = 0;
    for (const auto& t : s.tables) (t.axes == 0b1000 || t.axes == 0b0100 ? one_axis : two_axes)++;
    CHECK(one_axis == 2 && count(s.text, "cos(") + count(s.text, "sin(") == 0, "tables for cos(h) and sin(h) (%d of one axis)", one_axis);
    CHECK(two_axes >= 1 && count(s.text, "sqrt(") == 0, "and for the distance to the target (%d of two)", two_axes);
    CHECK(count(s.text, "Real(1) / ") <= 1, "at most one division: %d", count(s.text, "Real(1) / "));
    Model twice;
    const Expr p = twice.state("p"), h = twice.angle("h");
    twice.rate(p, p * cos(h) + exp(p) * (2 * cos(h)));
    twice.rate(h, 1.0);
    CHECK(source(avoid(twice, p)).tables.size() == 2, "one table for exp(p) and one for cos(h), none for 2 cos(h)");
    // Nothing is a table that depends on time, or on more than three states.
    Model m;
    std::vector<Expr> x;
    Expr sum = 0.0;
    for (int d = 0; d < 5; ++d) x.push_back(m.state("x" + std::to_string(d)));
    for (int d = 0; d < 4; ++d) sum += x[std::size_t(d)] * x[std::size_t(d)];
    for (const Expr& e : x) m.rate(e, sin(sum) + sin(m.time() + e));
    CHECK(source(avoid(m, x[0])).tables.empty(), "no table of four axes or of the time");
}
