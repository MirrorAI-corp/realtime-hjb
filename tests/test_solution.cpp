// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Mirror AI, Corp.

// The answers of a Solution, on values that come from closed forms and not from a solver.
// No GPU needed.

#include "hand_made.hpp"

using namespace test;

namespace {

/// x' = speed on a line, for questions about V alone.
struct Line {
    Model m;
    Expr x = m.state("x");
    explicit Line(double speed = 0) { m.rate(x, speed); }
};

/// x' = v, v' = u, |u| <= 1: the shortest time to the origin.
double timeToRest(double x, double v) {
    if (x + v * std::fabs(v) / 2 < 0) { x = -x; v = -v; }
    return v + 2 * std::sqrt(std::fmax(v * v / 2 + x, 0.0));
}

} // namespace

// ---- verdicts ------------------------------------------------------------------

// Far from the edge everybody agrees; the edge itself, V = 0, belongs to the set of the formula.
HJB_TEST(solution_verdicts_by_goal) {
    const Line s;
    const Expr set = abs(s.x) - 1;
    const hjb::Grid g = hjb::Grid::create(1, {-2}, {2}, {33}, {C});   // exact in binary
    const auto v = [](const double* x) { return std::fabs(x[0]) - 1; };
    const struct { Problem p; Verdict in, out; } cases[] = {{reach(s.m, set), Verdict::Guaranteed, Verdict::NotGuaranteed},
                                                           {stay(s.m, set), Verdict::Guaranteed, Verdict::NotGuaranteed},
                                                           {avoid(s.m, set), Verdict::NotGuaranteed, Verdict::Guaranteed}};
    for (const auto& c : cases) {
        const Answer a = makeSolution(settled(c.p, g, v));
        CHECK(a->verdict({1.0}, 0) == c.in && a->verdict({1.001}, 0) == c.out && a->verdict({0.999}, 0) == c.in, "at the edge: %s", name(a->verdict({1.0}, 0)));
        CHECK(a->verdict({1.07}) == c.out && a->verdict({1.05}) == Verdict::Undecided && a->verdict({0.95}) == Verdict::Undecided &&
              a->verdict({0.93}) == c.in, "half a cell of 0.125 on both sides is undecided");
        CHECK(a->verdict({2.0}) == c.out && a->verdict({-2.0}) == c.out && a->verdict({2.01}) == Verdict::OutsideGrid &&
              a->verdict({kNaN}) == Verdict::OutsideGrid && a->verdict({kInf}) == Verdict::OutsideGrid, "the ends of the grid belong to it");
        CHECK(a->verdict({0.0}, 1.5) == Verdict::Undecided, "a margin larger than |V|");
    }
}

// A safe corridor of 0.6 cells: V = 0.3 - |x|, in cells. Between two grid points on either side of
// its middle V has no slope, and beside one point the difference to both sides cancels.
HJB_TEST(solution_margin_sees_a_kink) {
    const Line s;
    for (const double shift : {0.0, 0.5, 0.2}) {
        const hjb::Grid g = hjb::Grid::create(1, {-10 + shift}, {10 + shift}, {21}, {C});
        const Answer a = makeSolution(settled(avoid(s.m, 0.3 - abs(s.x)), g, [](const double* x) { return 0.8 - std::fabs(x[0]); }));
        int guaranteed = 0;
        for (double x = -1.5; x < 1.5; x += 0.01) guaranteed += a->verdict({x}) == Verdict::Guaranteed && 0.8 - std::fabs(x) < 0.5;
        CHECK(a->verdict({0.0}) != Verdict::NotGuaranteed && guaranteed == 0, "shifted by %.1f cells: %d states with less than half a cell of room", shift, guaranteed);
    }
}

// The solver can say how much too good V may be. That limits what is promised, not what is refused.
HJB_TEST(solution_least_margin) {
    const Line s;
    const hjb::Grid g = hjb::Grid::create(1, {-2}, {2}, {33}, {C});   // half a cell is 0.0625
    for (const double sign : {1.0, -1.0}) {
        SolutionData d = settled(sign > 0 ? avoid(s.m, s.x) : stay(s.m, -s.x), g, [=](const double* x) { return sign * x[0]; });
        d.least_margin = 0.25;
        const Answer a = makeSolution(d);
        CHECK(a->verdict({0.2}) == Verdict::Undecided && a->verdict({0.3}) == Verdict::Guaranteed && a->verdict({0.2}, 0.1) == Verdict::Guaranteed && a->verdict({-0.1}) == Verdict::NotGuaranteed &&
              a->verdictOverBox({0.2}, {1}) == Verdict::Undecided, "0.2 from the edge: %s", name(a->verdict({0.2})));
        CHECK(a->extent().least_margin == 0.25, "and the filter gets to know it");
    }
}

// The scheme fills the bottom of a narrow valley: sqrt(x^2 + 1.44) - 0.5 cells is |x| - 0.5 further out, which is unsafe in
// the middle. A valley that is as wide as its bottom says is safe with V = 0.3, and so is the top of a ridge.
HJB_TEST(solution_margin_sees_a_filled_valley) {
    Model m;
    const Expr x = m.state("x"), h = m.angle("h");
    m.rate(x, 0);
    m.rate(h, 0);
    const hjb::Grid g = hjb::Grid::create(2, {-10, 0}, {10, 2 * kPi}, {21, 40}, {C, P});
    const auto cells = [](double angle) { return std::remainder(angle, 2 * kPi) / (2 * kPi / 40); };
    const auto verdict = [&](bool avoids, const std::function<double(const double*)>& V, const Vector& at) {
        const Problem p = avoids ? avoid(m, abs(x) - 0.5) : stay(m, 0.5 - abs(x));
        return makeSolution(settled(p, g, [&](const double* z) { return avoids ? V(z) : -V(z); }))->verdict(at);
    };
    const auto valley = [](double s) { return std::sqrt(s * s + 1.44) - 0.5; };
    int wrong = 0;
    for (const bool avoids : {true, false}) {
        for (const double at : {0.0, 0.3, 0.5}) {
            wrong += verdict(avoids, [&](const double* z) { return valley(z[0]); }, {at, 1}) != Verdict::Undecided;
            wrong += verdict(avoids, [&](const double* z) { return valley(cells(z[1])); }, {1.5, at * 2 * kPi / 40}) != Verdict::Undecided;   // across the seam
            wrong += verdict(avoids, [&](const double* z) { return 0.3 + 0.05 * z[0] * z[0]; }, {at, 1}) != Verdict::Guaranteed;
            wrong += verdict(avoids, [&](const double* z) { return 1.5 - valley(z[0]); }, {at, 1}) != Verdict::Guaranteed;
            wrong += verdict(avoids, [&](const double* z) { return std::fabs(z[0]) < 1.5 ? 3 : -2 + 1e-9 * std::fabs(z[0]); }, {0.5 * at, 1}) != Verdict::Guaranteed;   // between walls
        }
        wrong += verdict(avoids, [&](const double* z) { return valley(z[0] - 2); }, {5, 1}) != Verdict::Guaranteed;   // three cells beside it
    }
    CHECK(wrong == 0, "%d of 32 verdicts are wrong", wrong);
}

// The margin is the change of V over half a cell in its steepest direction, on axes with
// different units; next to a jump, half of the jump.
HJB_TEST(solution_margin_on_unequal_axes) {
    Model m;
    const Expr x = m.state("x"), y = m.state("y");
    m.rate(x, 0);
    m.rate(y, 0);
    const hjb::Grid g = hjb::Grid::create(2, {-100, -1}, {100, 1}, {41, 41}, {C, C});   // cells of 5 and 0.05
    const Answer a = makeSolution(settled(avoid(m, 0.06 * x + 8 * y), g, [](const double* z) { return 0.06 * z[0] + 8 * z[1]; }));
    // Half of hypot(0.3, 0.4) = 0.25.
    CHECK(a->verdict({4.3, 0}) == Verdict::Guaranteed && a->verdict({4.1, 0}) == Verdict::Undecided, "V = %.3f and %.3f, margin 0.25", 0.06 * 4.3, 0.06 * 4.1);
    CHECK(a->verdict({0, -0.0325}) == Verdict::NotGuaranteed && a->verdict({0, -0.03}) == Verdict::Undecided, "and below");

    const Line s;
    const Answer jump = makeSolution(settled(avoid(s.m, s.x), hjb::Grid::create(1, {-1}, {1}, {21}, {C}), [](const double* z) { return z[0] > 0.05 ? 3.0 : -3.0; }));
    CHECK(jump->verdict({0.1}) == Verdict::Undecided && jump->verdict({0.09}) == Verdict::Undecided && jump->verdict({0.01}) == Verdict::Undecided &&
          jump->verdict({0.21}) == Verdict::Guaranteed && jump->verdict({-0.11}) == Verdict::NotGuaranteed, "V jumps from -3 to 3 between 0 and 0.1");
}

// Where the edge of the grid lets a fast system go on, V can grow without limit. That does not blur the rest.
HJB_TEST(solution_large_values_in_a_corner) {
    const Line s;
    SolutionData d = settled(avoid(s.m, s.x), hjb::Grid::create(1, {-1}, {1}, {21}, {C}), [](const double* z) { return z[0] < -0.95 ? -1e13 : z[0]; });
    d.precision = hjb::Precision::FP32;
    const Answer a = makeSolution(d);
    CHECK(a->verdict({0.3}) == Verdict::Guaranteed && a->verdict({-0.3}) == Verdict::NotGuaranteed && a->verdict({-1}) != Verdict::Guaranteed, "V = -1e13 at one end: %s", name(a->verdict({0.3})));
    SolutionData steep = settled(avoid(s.m, 1e8 * pow(s.x, 7)), d.grid, [](const double* z) { return std::fmin(std::fmax(1e8 * std::pow(z[0], 7), -1), 1); });
    steep.precision = hjb::Precision::FP32;
    steep.cut = 1;
    CHECK(makeSolution(steep)->verdict({0.9}) == Verdict::Guaranteed, "nor does a formula that is large where V was cut off");
}

// Round-off beside 0 decides nothing, but with a margin of 0 the sign does.
HJB_TEST(solution_round_off_is_undecided) {
    const Line s;
    const hjb::Grid g = hjb::Grid::create(1, {-1}, {1}, {21}, {C});
    SolutionData d = settled(avoid(s.m, max(s.x, 0)), g, [](const double* z) { return z[0] > 0.05 ? z[0] : 1e-8; });
    d.precision = hjb::Precision::FP32;
    const Answer a = makeSolution(d);
    CHECK(a->verdict({-0.5}) == Verdict::Undecided && a->verdict({-0.5}, 0) == Verdict::Guaranteed, "V = 1e-8 in the middle of the unsafe set: %s",
          name(a->verdict({-0.5})));
}

// Random values on random grids with periodic axes. The interpolated V is multilinear, so its extremes over
// a box lie where the ends of the box and the lines of the grid meet, and are found here by trying them all.
HJB_TEST(solution_box_finds_the_extreme) {
    Random random(5);
    int wrong = 0, better_than_a_point = 0, boxes = 0, seams = 0, corners_miss = 0;
    for (int n = 0; n < 300; ++n) {
        const int dim = 1 + random.below(3);
        Model m;
        std::array<double, hjb::kMaxDim> lo{}, hi{};
        std::array<int, hjb::kMaxDim> N{};
        std::array<hjb::BoundaryType, hjb::kMaxDim> bdry{};
        Expr set = 0.0;
        for (int d = 0; d < dim; ++d) {
            const bool angle = random.below(2) == 0;
            const Expr s = angle ? m.angle("s" + std::to_string(d)) : m.state("s" + std::to_string(d));
            m.rate(s, 0);
            set += angle ? cos(s) : s;
            lo[d] = random(-3, 3);
            hi[d] = lo[d] + (angle ? 2 * kPi : random(1, 5));
            N[d] = 2 + random.below(6);
            bdry[d] = angle ? P : C;
        }
        const hjb::Grid g = hjb::Grid::create(dim, lo, hi, N, bdry);
        const bool is_avoid = random.below(2) == 0;
        const Answer a = makeSolution(settled(is_avoid ? avoid(m, set) : stay(m, set), g, [&](const double*) { return random(-1, 1); }));

        Vector from(dim), to(dim);
        std::vector<Vector> at(dim);   // ends of the box and grid lines inside it
        for (int d = 0; d < dim; ++d) {
            const double width = hi[d] - lo[d];
            from[d] = random(lo[d], hi[d]);
            to[d] = random(from[d], bdry[d] == P ? from[d] + 1.2 * width : hi[d]);
            if (random.below(4) == 0) from[d] = lo[d];
            if (random.below(4) == 0) to[d] = std::fmax(from[d], hi[d]);
            if (random.below(4) == 0) to[d] = from[d];
            seams += to[d] > hi[d] + 1e-9;
            at[d] = {from[d], to[d]};
            for (int i = 0; i < 3 * N[d]; ++i) {
                const double line = lo[d] + i * g.dx[d];
                if (line > from[d] && line < to[d]) at[d].push_back(line);
            }
        }
        double extreme = is_avoid ? kInf : -kInf, corner = extreme;
        std::vector<Vector> points(1);
        for (int d = 0; d < dim; ++d) {
            std::vector<Vector> next;
            for (const Vector& p : points) for (const double x : at[d]) { next.push_back(p); next.back().push_back(x); }
            points = next;
        }
        for (const Vector& p : points) {
            const double v = a->value(p).lower;
            extreme = is_avoid ? std::fmin(extreme, v) : std::fmax(extreme, v);
            bool at_corner = true;
            for (int d = 0; d < dim; ++d) at_corner &= p[d] == from[d] || p[d] == to[d];
            if (at_corner) corner = is_avoid ? std::fmin(corner, v) : std::fmax(corner, v);
        }
        corners_miss += std::fabs(corner - extreme) > 1e-6;
        // The control's side of the extreme value, a little less and a little more than the margin.
        const double good = is_avoid ? extreme : -extreme;
        if (std::fabs(good) < 1e-6) continue;
        ++boxes;
        const Verdict less = a->verdictOverBox(from, to, std::fabs(good) - 1e-7), more = a->verdictOverBox(from, to, std::fabs(good) + 1e-7);
        wrong += less != (good > 0 ? Verdict::Guaranteed : Verdict::NotGuaranteed) || more != Verdict::Undecided;

        // With the default margin, which differs from state to state, no state in the box is worse than the box.
        const Verdict box = a->verdictOverBox(from, to);
        const auto rank = [](Verdict v) { return v == Verdict::Guaranteed ? 2 : v == Verdict::Undecided ? 1 : 0; };
        for (int k = 0; k < 100; ++k) {
            Vector p(dim);
            for (int d = 0; d < dim; ++d) p[d] = random.below(3) ? random(from[d], to[d]) : at[d][std::size_t(random.below(int(at[d].size())))];
            better_than_a_point += rank(box) > rank(a->verdict(p));
        }
    }
    CHECK(wrong == 0 && boxes > 290, "%d of %d boxes with another extreme value", wrong, boxes);
    CHECK(better_than_a_point == 0, "%d states with a worse verdict than their box", better_than_a_point);
    CHECK(seams > 30 && corners_miss > 100, "%d intervals across the seam, %d extremes that no corner of the box has", seams, corners_miss);
}

HJB_TEST(solution_box_that_leaves_the_grid) {
    const Turning s;
    const Answer a = makeSolution(settled(s.p, s.g, Turning::value));
    CHECK(a->verdictOverBox({1.5, -0.5, -0.5}, {3, 0.5, 0.5}) == Verdict::Guaranteed, "inside, across the seam of the angle");
    CHECK(a->verdictOverBox({1.5, -0.5, 6}, {3, 0.5, 7}) == Verdict::Guaranteed && a->verdictOverBox({0.5, 0, 0}, {0.6, 0, 100}) == Verdict::NotGuaranteed,
          "beyond a turn, and all the way round");
    CHECK(a->verdictOverBox({1.5, -0.5, 0}, {4.5, 0.5, 0}) == Verdict::OutsideGrid && a->verdictOverBox({5, 0, 0}, {6, 0, 0}) == Verdict::OutsideGrid,
          "a part outside, and all of it");
    CHECK(a->verdictOverBox({-0.9, 0, 0}, {4.5, 0, 0}) == Verdict::NotGuaranteed && a->verdictOverBox({-3, 0, 0}, {-2, 0, 0}) == Verdict::OutsideGrid,
          "what is known to be bad stays bad, but beyond the edge nothing is known");
    CHECK(a->verdictOverBox({2.5, 0, 0}, {3, 0, 1e300}) == Verdict::Guaranteed && a->verdictOverBox({0.5, 0, 0}, {0.6, 0, 1e300}) == Verdict::NotGuaranteed,
          "an angle that is not known at all");
    CHECK(a->verdictOverBox({kNaN, 0, 0}, {1, 0, 0}) == Verdict::OutsideGrid && a->verdictOverBox({1, 0, 0}, {1, 0, kInf}) == Verdict::OutsideGrid &&
          a->verdictOverBox({-kInf, 0, 0}, {kInf, 0, 0}) == Verdict::NotGuaranteed, "NaN and infinity");
    const Line line;   // the last value of the grid is bad
    const Answer end = makeSolution(settled(avoid(line.m, 1 - line.x), hjb::Grid::create(1, {-1}, {1}, {21}, {C}), [](const double* z) { return 0.5 - z[0]; }));
    CHECK(end->verdictOverBox({2}, {3}) == Verdict::OutsideGrid && end->verdictOverBox({0.9}, {3}) == Verdict::NotGuaranteed, "beyond the upper end");
    const Answer jump = makeSolution(settled(avoid(line.m, line.x + 1), hjb::Grid::create(1, {-1}, {1}, {21}, {C}), [](const double* z) { return z[0] < -0.95 ? 100 : 1; }));
    CHECK(jump->verdictOverBox({0.9}, {1}) == Verdict::Guaranteed && jump->verdictOverBox({-1}, {-0.9}) == Verdict::Undecided, "the slope at one end does not count at the other");
    const double last = std::nextafter(1.0, 2.0);   // Grid::coord() can put the last point above max
    CHECK(jump->verdictOverBox({last}, {last}) == Verdict::Guaranteed, "round-off at the end");
    const std::string seam = message<std::invalid_argument>([&] { a->verdictOverBox({1.5, 0, 6}, {1.6, 0, 0.5}); });
    CHECK(contains(seam, "h goes from 6 to 0.5") && contains(seam, "add 2 pi"), "%s", seam.c_str());
}

// The points on both sides of the seam of an angle are neighbours.
HJB_TEST(solution_slopes_across_the_seam) {
    Model m;
    const Expr h = m.angle("h");
    m.rate(h, m.control("u", Interval{-1, 1}));
    const hjb::Grid g = hjb::Grid::create(1, {0}, {2 * kPi}, {36}, {P});
    const Answer a = makeSolution(settled(avoid(m, cos(h)), g, [](const double* z) { return z[0] > 6 ? -30 : 1; }));
    CHECK(a->verdict({0.01}) == Verdict::Undecided && a->verdict({0.2}) == Verdict::Guaranteed, "V jumps at the seam: %s", name(a->verdict({0.01})));
    SolutionData d = blank(reach(m, 0.5 - cos(h)), g);
    d.values = sample(g, [](const double*) { return -0.5; });
    d.arrivals = sample(g, [](const double* z) { return std::fmin(z[0], 2 * kPi - z[0]); });
    d.horizon = 5;
    const Answer b = makeSolution(d);
    CHECK(!controlClear(b->inputs({0})) && b->inputs({0.05}).control.at("u")[0] == -1 && b->inputs({-0.05}).control.at("u")[0] == 1, "the shorter way to the seam from both sides");
}

// ---- values --------------------------------------------------------------------

HJB_TEST(solution_values_beyond_a_cut) {
    const Line s;
    const hjb::Grid g = hjb::Grid::create(1, {-2}, {2}, {41}, {C});
    SolutionData d = settled(avoid(s.m, s.x), g, [](const double* x) { return double(float(std::fmin(std::fmax(x[0], -0.7), 0.7))); });
    d.cut = 0.7;   // which is a little more than float(0.7)
    const Answer a = makeSolution(d);
    const Bounds high = a->value({1.5}), low = a->value({-1.5}), near = a->value({0.42}), edge = a->value({0.62}), outside = a->value({2.5});
    CHECK(std::fabs(high.lower - 0.7) < 1e-6 && high.upper == kInf && std::fabs(low.upper + 0.7) < 1e-6 && low.lower == -kInf, "beyond the cut: [%.2f, %g] and [%g, %.2f]",
          high.lower, high.upper, low.lower, low.upper);
    CHECK(std::fabs(near.lower - 0.42) < 1e-6 && near.lower == near.upper && edge.upper == kInf && std::fabs(edge.lower - 0.62) < 1e-6, "below it a number, in the cell of the cut a bound");
    CHECK(a->value({0.6 + 1e-14}).upper < 0.61, "at the grid point below the cut, V is known despite round-off");
    CHECK(outside.lower == -kInf && outside.upper == kInf, "outside the grid nothing is known");
    CHECK(a->verdict({1.5}) == Verdict::Guaranteed && a->verdict({1.5}, 0.8) == Verdict::Undecided, "a margin beyond the cut decides nothing");
}

HJB_TEST(solution_describes_how_long_it_holds) {
    const Braking s;
    SolutionData d = settled(s.p, s.g, Braking::value);
    CHECK(makeSolution(d)->horizon() == kInf && makeSolution(d)->settled(), "settled: for ever");
    d.settled = false;
    CHECK(makeSolution(d)->horizon() == 10 && !makeSolution(d)->settled(), "otherwise for its horizon");
    CHECK(makeSolution(d)->problem().goal() == Goal::Avoid && makeSolution(d)->grid().N[0] == 101 && makeSolution(d)->values().size() == 101 * 101, "what it was made from");
}

// ---- inputs of avoid problems --------------------------------------------------

// dV/dv = -v / 2 > 0 for v < 0: brake. That is a hundredth of the slope along x at v = -0.02, and still no noise.
HJB_TEST(solution_brakes_before_a_wall) {
    const Braking s;
    const Answer a = makeSolution(settled(s.p, s.g, Braking::value));
    Random random(1);
    int wrong = 0;
    for (int n = 0; n < 2000; ++n) {
        const Vector z = {random(-1, 9), random(-3, -0.02)};
        const BestInputs best = a->inputs(z);
        wrong += !controlClear(best) || best.control.at("u")[0] != 2;
    }
    CHECK(wrong == 0, "%d of 2000 states that must brake do not", wrong);
    const BestInputs away = a->inputs({3, 1});
    CHECK(!controlClear(away) && away.control.at("u")[0] == 0 && disturbanceClear(away), "moving away, no input matters");
    const Vector p = a->gradient({3, -1});
    CHECK(p.size() == 2 && std::fabs(p[0] - 1) < 1e-9 && std::fabs(p[1] - 0.5) < 1e-9, "gradient (%.3f, %.3f), exact (1, 0.5)", p[0], p[1]);

    // Two millimetres on a grid with cells of 5 m and 0.02 m/s: the slope along v is 1e-4 of the other per cell.
    const hjb::Grid coarse = hjb::Grid::create(2, {-5, -1}, {495, 1}, {101, 101}, {C, C});
    CHECK(makeSolution(settled(s.p, coarse, Braking::value))->inputs({5, -0.05}).control.at("u")[0] == 2, "also on axes with very different cells");
}

// Where V was cut off, only noise is left, which must not choose an input. The set is given as
// 40 (x^2 - 1), 20 times as steep at the end of the grid as at its edge: the edge tells what is flat.
HJB_TEST(solution_has_no_preference_where_v_is_flat) {
    Model m;
    const Expr x = m.state("x");
    m.rate(x, m.control("u", Interval{-1, 1}));
    const hjb::Grid g = hjb::Grid::create(1, {-20}, {20}, {401}, {C});
    for (const bool is_avoid : {true, false}) for (const auto precision : {hjb::Precision::FP32, hjb::Precision::FP64}) {
        const Expr set = 40 * (pow(x, 2) - 1);
        Random random(6);
        SolutionData d = settled(is_avoid ? avoid(m, set) : stay(m, set), g, [&](const double* z) {
            const double v = 40 * (z[0] * z[0] - 1);
            return v > 48 ? 48 + random(-0.01, 0.01) : v;   // one cell at the edge is 8.4
        });
        d.cut = 48;
        d.precision = precision;
        const Answer a = makeSolution(d);
        int clear = 0, wrong = 0;
        for (double z = 1.7; z < 19.9; z += 0.03) clear += controlClear(a->inputs({z})) || controlClear(a->inputs({-z}));
        const double out = is_avoid ? 1 : -1;
        for (double z = 0.3; z < 1.3; z += 0.03) wrong += a->inputs({z}).control.at("u")[0] != out || a->inputs({-z}).control.at("u")[0] != -out;
        // Near the bottom, the change is 8 z per cell, and flat is what changes by less than 0.042.
        const BestInputs bottom = a->inputs({0.004}), slope = a->inputs({0.0125});
        CHECK(!controlClear(bottom) && controlClear(slope) && slope.control.at("u")[0] == out, "a small slope is no noise");
        CHECK(clear == 0 && wrong == 0, "%s: %d states with a preference beyond the cut, %d without the right one near the edge", is_avoid ? "avoid" : "stay", clear, wrong);
    }

    // Without a cut, V is 6e7 at the ends of the grid. Its round-off there hides nothing near the set.
    SolutionData steep = settled(avoid(m, pow(x, 6) - 1), g, [](const double* z) { return std::pow(z[0], 6) - 1; });
    steep.precision = hjb::Precision::FP32;
    const Answer large = makeSolution(steep);
    CHECK(large->inputs({1.1}).control.at("u")[0] == 1 && large->inputs({-1.1}).control.at("u")[0] == -1 && controlClear(large->inputs({19})), "V grows with the sixth power");

    // To stay, |p| <= 1 and |q| <= 1 in units 1000 times larger. Beside q = 1, V changes by 1e-3 of what it does beside p = 1.
    Model two;
    const Expr p = two.state("p"), q = two.state("q");
    two.rate(p, two.control("u", Interval{-1, 1}));
    two.rate(q, two.control("w", Interval{-1, 1}));
    const hjb::Grid h = hjb::Grid::create(2, {-2, -2}, {2, 2}, {41, 41}, {C, C});
    const Answer mixed = makeSolution(settled(stay(two, max(1000 * (abs(p) - 1), abs(q) - 1)), h, [](const double* z) {
        return std::fmax(1000 * (std::fabs(z[0]) - 1), std::fabs(z[1]) - 1);
    }));
    CHECK(mixed->inputs({0.2, 0.85}).control.at("w")[0] == -1 && mixed->inputs({0.97, 0.2}).control.at("u")[0] == -1, "both parts of a set count, also the one that is not steep");

    Random random(10);
    const auto cut = [&](double v) { return std::fmin(std::fmax(v, -0.3), 0.3) + random(-1e-4, 1e-4); };
    const Answer first = makeSolution(settled(stay(two, 1.5 - p), h, [&](const double* z) { return cut(1.5 - z[0]); })),
                 second = makeSolution(settled(stay(two, -q), h, [&](const double* z) { return cut(-z[1]); }));
    for (const Answer& a : {first, second})
        CHECK(!controlClear(a->inputs({-1.23, -1.12})) && !controlClear(a->inputs({1.92, 1.12})), "cut off on both sides of an edge along one of two axes");

    // V = 1e7 + x: single precision keeps nothing of the slope.
    SolutionData high = settled(avoid(m, x + 1e7), g, [](const double* z) { return 1e7 + z[0]; });
    const bool exact = controlClear(makeSolution(high)->inputs({0.5}));
    high.precision = hjb::Precision::FP32;
    CHECK(exact && !controlClear(makeSolution(high)->inputs({0.5})), "a small slope of large values needs double precision");

    // An arrival time in single precision that does not depend on q, or a little.
    for (const double tilt : {0.0, 2e-3}) {
        SolutionData d = blank(reach(two, p + 1.5), h);
        d.values = sample(h, [](const double*) { return -0.5; });
        d.arrivals = sample(h, [&](const double* z) { return 3 + z[0] + tilt * z[1] + random(-4e-6, 4e-6); });
        d.horizon = 10;
        const Answer a = makeSolution(d);
        int right = 0;
        for (int k = 0; k < 50; ++k) {
            const BestInputs best = a->inputs({0.21, -1.5 + 0.05 * k});
            right += best.control.at("u")[0] == -1 && controlClear(best) == (tilt > 0) && best.control.at("w")[0] == (tilt > 0 ? -1 : 0);
        }
        CHECK(right == 50, "slope %g along q: %d of 50 states with the right w", tilt, right);
    }
}

HJB_TEST(solution_turns_the_shorter_way) {
    const Turning s;
    const Answer a = makeSolution(settled(s.p, s.g, Turning::value));
    const auto turn = [&](double h) { return a->inputs({1.5, 0.1, h}).control.at("turn")[0]; };
    CHECK(turn(2.5) == -1 && turn(3.8) == 1, "heading 2.5: %+g, 3.8: %+g", turn(2.5), turn(3.8));
    CHECK(turn(2.5 - 2 * kPi) == -1 && turn(3.8 + 20 * kPi) == 1 && a->verdict({1.5, 0.1, 2.5 - 2 * kPi}) == a->verdict({1.5, 0.1, 2.5}), "turns more or less do not matter");
    const BestInputs straight = a->inputs({1.5, 0.1, kPi}), away = a->inputs({1.5, 0.1, 0.3});
    CHECK(!controlClear(straight) && std::fabs(straight.control.at("turn")[0]) == 1 && !a->policy({1.5, 0.1, kPi}, -1).mixed_slope.empty(), "straight at the wall both ways are equally good, but going on is not: %+g", straight.control.at("turn")[0]);
    CHECK(!controlClear(away), "driving away, no turn matters");
    CHECK(a->inputs({4, 1, 2.5}).control.at("turn")[0] == -1 && a->inputs({-1, -1, 2.5}).control.at("turn")[0] == -1, "on the corners of the grid");

    // In closed loop the vehicle gets as close as V says, 0.1 cells off.
    Random random(2);
    double worst = 0;
    for (int n = 0; n < 200; ++n) {
        double x = random(1.3, 3), h = random(0, 2 * kPi), closest = x;
        const double z[3] = {x, 0, h}, v = Turning::value(z);
        for (int k = 0; k < 400 && x < 3.9; ++k) {
            h += 0.005 * a->inputs({x, 0, h}).control.at("turn")[0];
            x += 0.005 * std::cos(h);
            closest = std::fmin(closest, x);
        }
        worst = std::fmax(worst, v - closest);
    }
    CHECK(worst < 0.01, "at most %.4f closer to the wall than V", worst);
}

// Kinks that a player can fall off on either side, and those that it is held on. V has no slope at x = 0 in all of them.
HJB_TEST(solution_at_a_kink) {
    Model m;
    const Expr x = m.state("x"), y = m.state("y");
    m.rate(x, m.control("u", Interval{-1, 1}) + m.disturbance("d", Interval{-1, 1}));
    m.rate(y, m.control("w", Interval{-1, 1}));
    const hjb::Grid g = hjb::Grid::create(2, {-2, -2}, {2, 2}, {41, 41}, {C, C});
    const auto input = [&](const Problem& p, const auto& v, double at) {
        return makeSolution(settled(p, g, [&](const double* z) { return v(z[0], z[1]); }))->inputs({at, 0.3});
    };
    using Function = std::function<double(double, double)>;
    const Function valley = [](double a, double b) { return std::fabs(a) + 0.5 * b; }, ridge = [](double a, double b) { return -std::fabs(a) + 0.5 * b; },
                   bend = [](double a, double b) { return 0.5 * a * a + 0.5 * b; }, cut = [](double, double) { return 0.4; };
    for (const double at : {0.0, 0.05}) {   // on a grid line and between two
        const auto shifted = [&](const Function& v) { return [&v, at](double a, double b) { return v(a - at, b); }; };
        const BestInputs up = input(avoid(m, x), shifted(valley), at), held = input(avoid(m, x), shifted(ridge), at), out = input(stay(m, x), shifted(ridge), at), in = input(stay(m, x), shifted(valley), at),
                         round = input(avoid(m, x), shifted(bend), at), flat = input(avoid(m, x), shifted(cut), at);
        CHECK(std::fabs(up.control.at("u")[0]) == 1 && up.control.at("w")[0] == 1 && !controlClear(up) && std::fabs(out.control.at("u")[0]) == 1 && out.control.at("w")[0] == -1 && !controlClear(out),
              "off the kink to one side, avoid %+g, stay %+g, and the other input as before", up.control.at("u")[0], out.control.at("u")[0]);
        CHECK(!up.clear.at("u") && up.clear.at("w") && !out.clear.at("u") && out.clear.at("w") && !flat.clear.at("u") && !flat.clear.at("w"), "only the input at the kink has no clear preference");
        CHECK(held.control.at("u")[0] == 0 && in.control.at("u")[0] == 0 && round.control.at("u")[0] == 0 && flat.control.at("u")[0] == 0 && !controlClear(flat), "stays where both sides are worse, or V only bends, or is flat");
    }
    // Two inputs at once, each of them at a kink.
    const auto both = [](double a, double b) { return std::fabs(a) + std::fabs(b - 0.3) + 0.5; };
    const BestInputs two = input(avoid(m, x), both, 0);
    CHECK(std::fabs(two.control.at("u")[0]) == 1 && std::fabs(two.control.at("w")[0]) == 1 && !controlClear(two), "two kinks: %+g, %+g", two.control.at("u")[0], two.control.at("w")[0]);
    // Close to the edge of the grid.
    const auto edge = [](double a, double b) { return std::fabs(std::fabs(a) - 1.9) + b; };
    CHECK(std::fabs(input(avoid(m, x), edge, 1.9).control.at("u")[0]) == 1 && std::fabs(input(avoid(m, x), edge, -1.9).control.at("u")[0]) == 1, "one cell from the edge");
    // One side only seems to be better: from the next cell, V falls again.
    for (const int side : {1, -1}) for (const double after : {0.0, -0.2}) {
        const auto bump = [=](double a, double b) { const double c = std::round(side * a / 0.1); return b + (c <= 0 ? -0.1 * c : c == 1 ? 0.1 + 1e-13 : after); };
        CHECK(input(avoid(m, x), bump, 0).control.at("u")[0] == -side, "to the other side of a bump at %+d", side);
    }
    const auto tiny = [](double a, double b) { return 1e-3 * std::fabs(a) + 0.5 * b; };
    CHECK(input(avoid(m, x), tiny, 0).control.at("u")[0] == 0, "a valley of a five-hundredth of the slope is noise");
}

// Behind a wall with the target on its other side, a way round either end takes as long. At the wall itself, the
// arrival time has no slope.
HJB_TEST(solution_behind_a_wall) {
    Model m;
    const Expr x = m.state("x"), y = m.state("y");
    const auto u = m.control("u", Ball{2, 1.0});
    m.rate(x, u[0]);
    m.rate(y, u[1]);
    const hjb::Grid g = hjb::Grid::create(2, {-2, -2}, {2, 2}, {41, 41}, {C, C});
    SolutionData d = blank(reach(m, 1 - y).keepOut(max(abs(x) - 1, abs(y) - 0.05)), g);
    d.values = sample(g, [](const double*) { return -0.5; });
    d.arrivals = sample(g, [](const double* z) { return 3 - std::fabs(z[0]); });   // beside the wall, over one of its ends
    d.horizon = 5;
    const Answer a = makeSolution(d);
    const BestInputs in = a->inputs({0, -0.1});
    // One cell from the states that are reached, but not reached itself.
    d.arrivals = sample(g, [](const double* z) { return z[0] < 0.55 ? 3 + z[0] : kInf; });
    d.values = sample(g, [](const double* z) { return z[0] < 0.55 ? -0.01 : 0.5; });
    const BestInputs out = makeSolution(d)->inputs({0.65, 1.5});
    CHECK(!controlClear(out) && out.control.at("u")[0] == 0, "no preference beside the states that are reached");
    CHECK(std::fabs(in.control.at("u")[0]) > 0.99 && !controlClear(in) && a->inputs({0.3, -0.1}).control.at("u")[0] > 0.99 && controlClear(a->inputs({0.3, -0.1})), "goes %+.2f from the middle", in.control.at("u")[0]);
}

// x' = -y u, y' = x u turns around the origin, and V = distance - 1 does not change. The two terms
// of G^T p cancel up to the error of the slope on this grid, which must not choose a direction.
HJB_TEST(solution_has_no_preference_where_terms_cancel) {
    Model m;
    const Expr x = m.state("x"), y = m.state("y");
    const Expr u = m.control("u", Interval{-1, 3});
    m.rate(x, -y * u);
    m.rate(y, x * u);
    const hjb::Grid g = hjb::Grid::create(2, {-5, -5}, {5, 5}, {101, 101}, {C, C});
    const Answer a = makeSolution(settled(avoid(m, hypot(x, y) - 1), g, [](const double* z) { return std::hypot(z[0], z[1]) - 1; }));
    Random random(3);
    int clear = 0, centre = 0;
    for (int n = 0; n < 1000; ++n) {
        const double r = random(1.5, 4.5), h = random(0, 2 * kPi);
        const BestInputs best = a->inputs({r * std::cos(h), r * std::sin(h)});
        clear += controlClear(best);
        centre += best.control.at("u")[0] == 1;
    }
    CHECK(clear == 0 && centre == 1000, "%d of 1000 states with a preference, %d at the centre of the limits", clear, centre);
}

// ---- inputs of reach problems --------------------------------------------------

// To the origin and at rest there. V is flat wherever there is time to spare, with a little noise, and the
// arrival time knows the way: u = -1 above the switching line x = -v |v| / 2. The large units of V do not
// make the arrival time less exact.
HJB_TEST(solution_reach_follows_the_arrival_time) {
    Model m;
    const Expr x = m.state("x"), v = m.state("v");
    m.rate(x, v);
    m.rate(v, m.control("u", Interval{-1, 1}));
    const hjb::Grid g = hjb::Grid::create(2, {-4, -3}, {4, 3}, {161, 121}, {C, C});
    const double T = 4, r = 0.2;   // the target is what is at most r seconds away
    Random random(4);
    SolutionData d = blank(reach(m, 1e6 * (hypot(x, v) - r)), g);
    d.values = sample(g, [&](const double* z) { return 1e6 * (timeToRest(z[0], z[1]) - r <= T ? -0.1 + random(-1e-4, 1e-4) : 0.5); });
    d.arrivals = sample(g, [&](const double* z) { const double t = std::fmax(timeToRest(z[0], z[1]) - r, 0.0); return t <= T ? t : kInf; });
    d.horizon = T;
    const Answer a = makeSolution(d);
    CHECK(a->arrivalKind() == ArrivalKind::TravelTime, "the formulas do not change");

    int starts = 0, arrived = 0, promised = 0;
    double late = 0;
    while (starts < 300) {
        double px = random(-4, 4), pv = random(-2.5, 2.5), t = 0;
        const double best = timeToRest(px, pv) - r;
        if (best < 0.2 || best > T - 0.3 || std::fabs(px + pv * std::fabs(pv) / 2) > 3.5) continue;
        ++starts;
        const double expected = a->arrival({px, pv});
        promised += std::fabs(expected - best) < 0.1;
        for (; t < 2 * T && timeToRest(px, pv) > r + 0.05; t += 0.01) {
            const double u = a->inputs({px, pv}, T - std::fmin(t, T)).control.at("u")[0];
            px += 0.01 * pv + 0.5e-4 * u;
            pv += 0.01 * u;
        }
        arrived += t < 2 * T;
        late = std::fmax(late, t - best);
    }
    CHECK(arrived == starts && late < 0.25, "%d of %d arrive, at most %.3f s late", arrived, starts, late);
    CHECK(promised >= 0.97 * starts, "arrival time within 0.1 s for %d", promised);
    const BestInputs beyond = a->inputs({3.9, 2.9}), there = a->inputs({0, 0});
    CHECK(!controlClear(beyond) && beyond.control.at("u")[0] == 0 && a->arrival({3.9, 2.9}) == kInf, "no preference where the target is out of reach");
    CHECK(!controlClear(there) && a->arrival({0, 0}) == 0, "nor in the target");
}

// A wall at y <= 0 along which the way to the target x <= 0 leads. The points in it are not reached: beside
// it, the slope comes from the free side. A time that falls towards the wall leads along it, not into it.
HJB_TEST(solution_reach_beside_a_wall) {
    Model m;
    const Expr x = m.state("x"), y = m.state("y");
    const auto u = m.control("u", Ball{2, 1.0});
    m.rate(x, u[0]);
    m.rate(y, u[1]);
    const hjb::Grid g = hjb::Grid::create(2, {0, -1}, {4, 1}, {41, 21}, {C, C});
    for (const double side : {1.0, -1.0}) for (const double tilt : {0.0, 0.5, -0.5}) {   // of the arrival time away from the wall
        const auto wall = [&](const double* z) { return side * z[1] < 0.05; };
        SolutionData d = blank(reach(m, x).keepOut(side * y), g);
        d.values = sample(g, [&](const double* z) { return std::fmin(std::fmax(-side * z[1], -0.5), 0.2); });
        d.arrivals = sample(g, [&](const double* z) { return wall(z) ? kInf : 1 + z[0] + tilt * side * z[1]; });
        d.horizon = 5;
        const Answer a = makeSolution(d);
        const double size = std::hypot(1.0, tilt);
        const auto input = [&](double distance) {
            const Vector w = a->inputs({1.0, side * distance}).control.at("u");
            return Vector{w[0], side * w[1]};
        };
        const Vector free = input(0.7), close = input(0.08), edge = input(0.005);
        CHECK(std::fabs(free[0] + 1 / size) < 1e-6 && std::fabs(free[1] + tilt / size) < 1e-6 && std::fabs(close[0] + 1 / size) < 1e-6, "(%.2f, %.2f) away from it, (%.2f, %.2f) in its last cell",
              free[0], free[1], close[0], close[1]);
        CHECK(tilt > 0 ? edge[1] == 1 : std::fabs(edge[0] + 1 / size) < 1e-6, "tilt %+.1f: (%.2f, %.2f) at its edge", tilt, edge[0], edge[1]);
        const Vector p = a->policy({1.0, side * 0.08}, -1).slope;
        CHECK(std::fabs(p[0] - 1) < 1e-6 && std::fabs(p[1] - side * tilt) < 1e-6, "slope (%.2f, %.2f)", p[0], p[1]);
        double px = 3.5, py = 0.45, nearest = 1;
        for (int k = 0; k < 2000 && px > 0; ++k) {
            const Vector w = a->inputs({px, side * py}).control.at("u");
            px += 0.005 * w[0];
            py = std::fmin(py + side * 0.005 * w[1], 1.0);
            nearest = std::fmin(nearest, py);
        }
        CHECK(px <= 0 && nearest > 0.04, "gets to the target, %.3f away from the wall", nearest);
        const BestInputs inside = a->inputs({1.0, -side * 0.5});
        CHECK(!controlClear(inside) && a->policy({1.0, -side * 0.5}, -1).slope.empty() && a->arrival({1.0, -side * 0.5}) == kInf, "in the wall");
        const double t = a->arrival({1.0, side * 0.03});
        CHECK(std::fabs(t - (2 + tilt * 0.03)) < 1e-6 && a->arrival({1.0, -side * 0.004}) == kInf, "arrives where V <= 0: %.3f", t);

        // V = -0.5 in the free part and 0.2 in the wall, from an obstacle that is 2 times too steep.
        const auto value = [&](double steepness, double cut, double distance) {
            d.steepness = steepness;
            d.cut = cut;
            return makeSolution(d)->value({1.0, side * distance});
        };
        const Bounds exact = value(1, kInf, 0.7), good = value(2, kInf, 0.7), bad = value(2, kInf, -0.5), deep = value(2, 0.2, -0.5), far = value(2, 0.2, 0.7), sign = value(kInf, kInf, 0.7);
        const Bounds flatter = value(0.5, kInf, 0.7);
        CHECK(exact.lower == -0.5 && exact.upper == -0.5 && good.lower == -0.5 && good.upper == -0.25 && std::fabs(bad.lower - 0.1) < 1e-15 && bad.upper == 0.2, "V in [%g, %g], in the wall [%g, %g]",
              good.lower, good.upper, bad.lower, bad.upper);
        CHECK(flatter.lower == -1 && flatter.upper == -0.5, "an obstacle that was made flatter: V in [%g, %g]", flatter.lower, flatter.upper);
        CHECK(std::fabs(deep.lower - 0.1) < 1e-15 && deep.upper == kInf && far.lower == -kInf && far.upper == -0.25 && sign.lower == -0.5 && sign.upper == 0, "and where V was cut, or the factor is not known");
    }
}

// A gust can push into the wall. It costs no time, so only V knows of it.
HJB_TEST(solution_reach_beside_a_wall_in_a_gust) {
    Model m;
    const Expr x = m.state("x"), y = m.state("y");
    m.rate(x, m.control("u", Interval{-1, 1}));
    m.rate(y, m.control("w", Interval{-1, 1}) + m.disturbance("gust", Interval{-0.5, 0.5}));
    const hjb::Grid g = hjb::Grid::create(2, {0, -1}, {4, 1}, {41, 21}, {C, C});
    SolutionData d = blank(reach(m, x).keepOut(y), g);
    d.values = sample(g, [](const double* z) { return std::fmin(std::fmax(-z[1], -0.5), 0.2); });
    d.arrivals = sample(g, [](const double* z) { return z[1] < 0.05 ? kInf : z[0]; });
    d.horizon = 5;
    const Answer a = makeSolution(d);
    const BestInputs far = a->inputs({1, 0.08}), close = a->inputs({1, 0.03});
    CHECK(far.control.at("u")[0] == -1 && far.control.at("w")[0] == 0, "a cell takes 0.1 s, in which it moves by 0.05");
    CHECK(close.control.at("w")[0] == 1 && close.disturbance.at("gust")[0] == -0.5, "closer than that it goes away from the wall");
}

// A passage that is one grid row wide: beside it nothing is reached, and still it leads on.
HJB_TEST(solution_reach_through_a_narrow_passage) {
    Model m;
    const Expr x = m.state("x"), y = m.state("y");
    const auto u = m.control("u", Ball{2, 1.0});
    m.rate(x, u[0]);
    m.rate(y, u[1]);
    const hjb::Grid g = hjb::Grid::create(2, {0, -1}, {4, 1}, {41, 21}, {C, C});
    SolutionData d = blank(reach(m, x - 0.39).keepOut(0.08 - abs(y)), g);
    d.values = sample(g, [](const double* z) { return std::fmin(std::fabs(z[1]) - 0.08, 0.2); });
    d.arrivals = sample(g, [](const double* z) { return std::fabs(z[1]) < 0.05 ? std::fmax(z[0] - 0.39, 0.0) : kInf; });
    d.horizon = 5;
    const Answer a = makeSolution(d);
    const BestInputs best = a->inputs({2, 0});
    CHECK(controlClear(best) && std::fabs(best.control.at("u")[0] + 1) < 1e-6 && std::fabs(a->arrival({2.03, 0.02}) - 1.64) < 1e-6, "u = (%.2f, %.2f), arrives after %.3f s", best.control.at("u")[0],
          best.control.at("u")[1], a->arrival({2.03, 0.02}));
    CHECK(a->arrival({0.32, 0.02}) == 0, "never before the start: %g", a->arrival({0.32, 0.02}));
    double px = 3.5, py = 0.03, widest = 0;
    int k = 0;
    for (; k < 1000 && px > 0.39; ++k) {
        const Vector w = a->inputs({px, py}).control.at("u");
        px += 0.005 * w[0];
        py += 0.005 * w[1];
        widest = std::fmax(widest, std::fabs(py));
    }
    CHECK(px <= 0.39 && k < 650 && widest < 0.05, "leaves it after %.2f s, at most %.3f from its middle", 0.005 * k, widest);
    CHECK(a->inputs({2, 0.09}).control.at("u")[1] == -1 && a->inputs({2, 0.105}).control.at("u")[1] == -1 && !controlClear(a->inputs({2, 0.19})), "a state that slipped off a little finds back, one in the wall does not");
}

// The vehicle of Turning wants to go up along the wall, to y = 2. If it heads for the wall and down, the short turn
// leads through x = 1 + |sin h| to the wall, which is close enough or not. There the arrival time jumps, and
// the fastest way grazes the edge of the states that arrive at all.
HJB_TEST(solution_turns_before_a_wall_on_the_way) {
    const Turning s;
    const auto arrival = [](const double* z) {
        const double c = std::cos(z[2]), up = std::fmod(2.5 * kPi - z[2], 2 * kPi) - c, down = z[2] - 0.5 * kPi + c;   // turning up or down in h
        if (Turning::value(z) <= 0) return kInf;
        const bool short_way = c < 0 && (z[2] <= kPi || z[0] > 1 + std::fabs(std::sin(z[2])));
        return std::fmax((short_way ? down : up) + 2 - z[1], 0.0);
    };
    const hjb::Grid g = hjb::Grid::create(3, {-1, -7, 0}, {6, 2, 2 * kPi}, {71, 10, 72}, {C, C, P});
    SolutionData d = blank(reach(s.m, 2 - s.y).keepOut(s.x), g);
    d.values = sample(g, [](const double* z) { return std::fmin(std::fmax(-Turning::value(z), -0.5), 0.2); });
    d.arrivals = sample(g, arrival);
    d.horizon = 12;
    const Answer a = makeSolution(d);
    Random random(7);
    int starts = 0, arrived = 0;
    double nearest = kInf, late = 0;
    while (starts < 1000) {
        double x = random(0, 3), y = -2.5, h = random(0, 2 * kPi), t = 0;
        if (a->verdict({x, y, h}) != Verdict::Guaranteed) continue;
        ++starts;
        const double start[3] = {x, y, h};
        for (; t < 12 && y < 0.5; t += 0.01) {
            const double turn = a->inputs({x, y, h}).control.at("turn")[0];
            h += 0.005 * turn;
            x += 0.01 * std::cos(h);
            y += 0.01 * std::sin(h);
            h += 0.005 * turn;
            nearest = std::fmin(nearest, x);
        }
        arrived += y >= 0.5;
        late = std::fmax(late, t + 1.5 - arrival(start));
    }
    CHECK(arrived == starts && nearest > -0.02, "%d of %d arrive, none closer to the wall than %.3f", arrived, starts, nearest);
    CHECK(late < 2 * kPi, "at most %.2f s late, less than a full turn", late);
}

// ---- answers that depend on the time left --------------------------------------

namespace {

/// A target at speed t + from passes by a vehicle with |x' - drift| <= 1. The set is |distance| - half, or
/// distance^2 - half^2.
struct Moving {
    double T = 2, speed = 2, from = -3, drift = 0, half = 0.25, width = 5;
    bool squares = false;

    double distance(double x, double t) const { return std::fabs(x - speed * t - from); }
    /// V with r seconds left, from the least distance that is left after s of them.
    double value(double x, double r) const {
        double best = kInf;
        for (int k = 0; k <= 400; ++k) {
            const double s = r * k / 400;
            best = std::fmin(best, std::fmax(distance(x + drift * s, T - r + s) - s, 0.0));
        }
        return squares ? best * best - half * half : best - half;
    }
    /// With `noise` in V.
    SolutionData data(const std::vector<double>& kept, double noise = 0) const {
        Model m;
        const Expr x = m.state("x"), gap = x - speed * m.time() - from;
        m.rate(x, m.control("u", Interval{-1, 1}) + drift);
        Random random(9);
        const auto v = [&](double r) { return [&, r](const double* z) { return value(z[0], r) + random(-noise, noise); }; };
        SolutionData d = blank(reach(m, squares ? pow(gap, 2) - half * half : abs(gap) - half), hjb::Grid::create(1, {-width}, {width}, {int(40 * width) + 1}, {C}));
        d.values = sample(d.grid, v(T));
        d.arrivals = sample(d.grid, [&](const double* z) {   // the least time left with V <= 0
            for (int k = 0; k <= 200; ++k) if (value(z[0], T * k / 200) <= 0) return T * k / 200;
            return kInf;
        });
        for (const double r : kept) d.kept.push_back(sample(d.grid, v(r)));
        d.kept_times = kept;
        d.horizon = T;
        d.time_varying = true;
        d.precision = hjb::Precision::FP64;
        return d;
    }
    /// Counts the guaranteed starts, 0.1 apart, and those that get to the target up to half a cell.
    void fly(const Answer& a, int& starts, int& caught) const {
        starts = caught = 0;
        for (double start = -width + 0.1; start < width; start += 0.1) {
            if (a->verdict({start}) != Verdict::Guaranteed) continue;
            ++starts;
            double x = start, nearest = distance(x, 0);
            for (int k = 0; k < 1000 && nearest > half && std::fabs(x) < width; ++k) {
                const double t = T * k / 1000;
                x += T / 1000 * (a->inputs({x}, T - t).control.at("u")[0] + drift);
                nearest = std::fmin(nearest, distance(x, t + T / 1000));
            }
            caught += nearest < half + 0.026;
        }
    }
};

std::vector<double> upTo(double end, int parts) {
    std::vector<double> times;
    for (int k = 0; k <= parts; ++k) times.push_back(end * k / parts);
    return times;
}

} // namespace

HJB_TEST(solution_catches_a_moving_target) {
    const Moving s;
    const Answer a = makeSolution(s.data(upTo(2, 20)));
    CHECK(a->arrivalKind() == ArrivalKind::LatestDeparture, "the target moves");
    CHECK(a->verdict({4.5}) == Verdict::NotGuaranteed && a->verdict({-2.0}) == Verdict::Guaranteed, "too far, and on its way");
    int starts = 0, caught = 0;
    s.fly(a, starts, caught);
    CHECK(caught == starts && starts > 30, "%d of %d starts get to the target", caught, starts);
    const std::string no_time = message<std::logic_error>([&] { a->inputs({0.0}); });
    CHECK(contains(no_time, "SolverOptions::keep") && !contains(no_time, "solveUntilSettled"), "%s", no_time.c_str());

    CHECK(std::fabs(a->policy({-1.2}, 1).slope[0] + 1) < 1e-6, "not enough time to spare: V has the slope -1, the latest departure -0.5");

    // As distance^2 - half^2, V is 400 times as steep at the ends of the grid as at the edge of the target.
    Moving far;
    far.squares = true;
    far.half = 0.1;
    far.width = 40;
    far.fly(makeSolution(far.data(upTo(2, 20))), starts, caught);
    CHECK(caught == starts && starts > 30, "%d of %d with squares", caught, starts);
}

// With time to spare V is flat but for the noise of a solve. A drift would carry a vehicle that waits off the
// grid, while the latest departure leads to the target.
HJB_TEST(solution_uses_the_time_to_spare) {
    Moving s;
    s.T = 15;
    s.speed = 0.02;
    s.from = 0;
    s.drift = 0.3;
    const Answer a = makeSolution(s.data(upTo(15, 75), 1e-4));
    int starts = 0, caught = 0;
    s.fly(a, starts, caught);
    CHECK(caught == starts && starts > 90, "%d of %d starts get to the target", caught, starts);
    const BestInputs left = a->inputs({-3}, 12), right = a->inputs({3}, 12), there = a->inputs({0.3}, 12);
    CHECK(left.control.at("u")[0] == 1 && right.control.at("u")[0] == -1 && !controlClear(there), "towards it from both sides, and no preference where it will be in the end");
}

// The horizon minus the time of a control loop ends a little below 0.
HJB_TEST(solution_answers_at_the_last_step) {
    const Moving s;
    const Answer a = makeSolution(s.data(upTo(2, 20)));
    int refused = 0, below = 0;
    for (const double dt : {0.1, 0.05, 0.02, 0.01, 0.005, 0.001}) {
        double left = s.T;
        for (int k = 0; k <= std::lround(s.T / dt); ++k, left -= dt) {
            below += left < 0;
            refused += throws<std::logic_error>([&] { a->inputs({0.0}, left); });
        }
    }
    CHECK(refused == 0 && below > 1, "%d steps refused, %d below 0", refused, below);
    CHECK(throws<std::logic_error>([&] { a->inputs({0.0}, -1e-3); }) && !throws<std::logic_error>([&] { a->inputs({0.0}, 2 + 1e-10); }) && throws<std::logic_error>([&] { a->inputs({0.0}, 2.001); }), "but not earlier or later");
    SolutionData ages = s.data({0, 2});
    ages.horizon = ages.kept_times[1] = 3e9;
    CHECK(throws<std::logic_error>([&] { makeSolution(ages)->inputs({0.0}); }), "no time given is not 0, however long the horizon");
}

// Between two kept times, the one that is worse for the control decides. x' = -1.5 + d and |u| <= 1: with
// more time left more can go wrong, so an avoid problem takes the longer time.
HJB_TEST(solution_between_two_kept_times) {
    Model m;
    const Expr x = m.state("x"), u = m.control("u", Interval{-1, 1});
    m.rate(x, u);
    const hjb::Grid g = hjb::Grid::create(1, {-1}, {1}, {21}, {C});
    // Slopes of different signs tell which one was taken; the values are lower by 0.5 in the second.
    const auto data = [&](const Problem& p) {
        SolutionData d = settled(p, g, [](const double* z) { return z[0]; });
        d.settled = false;
        d.horizon = 3;
        d.kept_times = {1, 2};
        d.kept = {sample(g, [](const double* z) { return z[0]; }), sample(g, [](const double* z) { return -z[0] - 0.5; })};
        return d;
    };
    const auto input = [](const Answer& a, double z, double left) { return a->inputs({z}, left).control.at("u")[0]; };
    const Answer careful = makeSolution(data(avoid(m, x))), inside = makeSolution(data(stay(m, x)));
    // At x = 0 V is 0 and -0.5: avoid takes the second and wants it larger, so x smaller; stay takes the first.
    CHECK(input(careful, 0, 1.5) == -1 && input(careful, -0.5, 1.5) == 1, "avoid: %+g where the later is worse, %+g where the earlier is", input(careful, 0, 1.5), input(careful, -0.5, 1.5));
    CHECK(input(inside, 0, 1.5) == -1 && input(inside, -0.5, 1.5) == 1, "stay: %+g where the earlier is worse, %+g where the later is", input(inside, 0, 1.5), input(inside, -0.5, 1.5));
    CHECK(input(careful, 0, 1) == 1 && input(careful, 0, 1 + 1e-12) == 1 && input(careful, 0, 1.003) == -1 && input(careful, -0.5, 2) == -1 && input(careful, 0, 3) == 1, "at a kept time that one, at the horizon the result");

    const Answer a = makeSolution(data(avoid(m, x)));
    const std::string none = message<std::logic_error>([&] { a->inputs({0.0}); }), early = message<std::logic_error>([&] { a->inputs({0.0}, 0.5); }),
                      late = message<std::logic_error>([&] { a->inputs({0.0}, 3.5); });
    CHECK(contains(none, "SolverOptions::keep") && contains(none, "solveUntilSettled()"), "%s", none.c_str());
    CHECK(contains(early, "1, 2, 3 s to go") && contains(early, "0.5 s"), "%s", early.c_str());
    CHECK(contains(late, "3.5 s remain") && contains(late, "longer"), "%s", late.c_str());
    SolutionData for_ever = data(avoid(m, x));
    for_ever.settled = true;
    const Answer b = makeSolution(for_ever);
    CHECK(input(b, 0, -1) == 1 && input(b, 0, 100) == 1 && input(b, 0, 0.5) == 1 && input(b, 0, 2) == -1, "a settled answer needs no time, and uses it where V was kept");
    // Only the end counts: no arrival time to follow.
    Problem at_the_end = reach(m, x);
    SolutionData end = data(at_the_end.atTheEndOnly());
    CHECK(throws<std::logic_error>([&] { makeSolution(end)->inputs({0.0}); }) && input(makeSolution(end), 0, 1) == -1, "a set at the end needs the time that is left");
}

// The limits, a table and the formulas are those of the solve and of the moment that is asked for.
HJB_TEST(solution_uses_the_data_of_its_solve) {
    Model m;
    const Expr x = m.state("x"), top = m.parameter("top", 1.0);
    const hjb::Field push("push", {{-1, 1, 2}}, {1, 1});
    m.rate(x, m.control("u", Interval{-top, top + m.time()}) + m.disturbance("d", Interval{-push({x}), 0}));
    const hjb::Grid g = hjb::Grid::create(1, {-1}, {1}, {21}, {C});
    SolutionData d = settled(avoid(m, x), g, [](const double* z) { return z[0]; });
    d.settled = false;
    d.time_varying = true;
    d.horizon = 2;
    d.kept_times = {0, 0.5};
    d.kept = {d.values, d.values};
    d.parameters = {3};
    d.fields = {{5, 7}, {1, 2, 3}};   // the second would be a table of the set
    const Answer a = makeSolution(d);
    const BestInputs start = a->inputs({1.0}, 2), later = a->inputs({0.0}, 0.5);
    CHECK(start.control.at("u")[0] == 3 && later.control.at("u")[0] == 4.5, "u = 3 + t: %g at the start, %g at 1.5 s", start.control.at("u")[0], later.control.at("u")[0]);
    CHECK(start.disturbance.at("d")[0] == -7 && std::fabs(later.disturbance.at("d")[0] + 6) < 1e-12 && disturbanceClear(start), "the disturbance pushes down, exactly at its limit: %g and %g",
          start.disturbance.at("d")[0], later.disturbance.at("d")[0]);
    CHECK(a->policy({0.0}, 2 + 1e-10).time == 0, "round-off does not lead before the start");
    const hjb::detail::Policy p = a->policy({0.0}, 0.5);
    CHECK(p.time == 1.5 && p.slope.size() == 1 && std::fabs(p.slope[0] - 1) < 1e-9 && p.noise.size() == 1 && p.noise[0] < 0.01, "slope %.2f at %.1f s", p.slope[0], p.time);
}

// What a filter and an audit ask for.
HJB_TEST(solution_details) {
    Model m;
    const Expr x = m.state("x"), y = m.state("y");
    m.rate(x, 1);
    m.rate(y, 0);
    const hjb::Grid g = hjb::Grid::create(2, {-2, -2}, {2, 2}, {41, 21}, {C, C});   // cells of 0.1 and 0.2
    SolutionData d = settled(reach(m, min(x, 3 * x) + y).keepOut(max(5 * x, y) + m.time()), g, [](const double* z) { return 2 * z[0]; });
    d.settled = false;
    d.time_varying = true;
    d.horizon = 2;
    const auto shifted = [&](double by) { return sample(g, [=](const double* z) { return (2 + by) * z[0] - by; }); };
    d.kept_times = {0, 0, 1, 1 + 1e-12, 2};
    d.kept = {shifted(0), shifted(0), shifted(1), shifted(1), shifted(4)};
    d.values = shifted(4);
    const Answer a = makeSolution(d);
    CHECK((a->times() == Vector{0, 1, 2}) && a->solvedFor() == 2, "V is known at %d different times", int(a->times().size()));
    const auto moment = [&](double left) { return a->moment({0.5, 0.1}, left); };
    const struct { double left, value, slope, growth; } cases[] = {{0, 1, 2, -0.5}, {0.5, 0.75, 2.5, -0.5}, {1, 0.5, 3, -0.5}, {1.5, -0.25, 4.5, -1.5}, {2, -1, 6, -1.5}, {2 + 1e-10, -1, 6, -1.5}};
    for (const auto& c : cases) {
        const auto v = moment(c.left);
        CHECK(std::fabs(v.value - c.value) < 1e-8 && std::fabs(v.slope[0] - c.slope) < 1e-8 && std::fabs(v.slope[1]) < 1e-8 && std::fabs(v.growth - c.growth) < 1e-8, "%g s to go: V = %.3f, slope %.3f, growth %.3f", c.left, v.value, v.slope[0], v.growth);
    }
    const std::string late = message<std::logic_error>([&] { moment(2.1); });
    CHECK(contains(late, "0, 1, 2 s to go, but not with 2.1 s") && throws<std::logic_error>([&] { moment(-0.1); }) && throws<std::logic_error>([&] { moment(kNaN); }), "%s", late.c_str());
    CHECK(throws<std::out_of_range>([&] { a->moment({3, 0}, 1); }) && throws<std::invalid_argument>([&] { a->moment({3}, 1); }), "a state outside the grid, and one of the wrong size");
    // V is 2 x, 3 x - 1 and 6 x - 4 at the three times. The mean of the outer ones is x - 1 above the middle one; between 0 and 2 / 3,
    // one of them is 0 or they are on both sides of it.
    CHECK(std::fabs(a->errorBetweenTimes(0) - 1) < 1e-9 && std::fabs(a->errorBetweenTimes(100) - 3) < 1e-9, "between the times V can be off by %.3f, and %.3f far away", a->errorBetweenTimes(0), a->errorBetweenTimes(100));
    d.kept_times = {0, 0.5};
    d.kept = {shifted(0), shifted(1)};
    CHECK(makeSolution(d)->errorBetweenTimes(100) < 1e-9, "V = 2 x + 2 t (x - 1) at 0, 0.5 and 2 s is as interpolated: off by %.1e", makeSolution(d)->errorBetweenTimes(100));
    d.kept_times = {0};
    d.kept = {shifted(0)};
    d.cut = 5;
    const Answer b = makeSolution(d);
    CHECK(std::isinf(b->errorBetweenTimes(0)) && std::fabs(b->extent().cell - 0.2) < 1e-9 && std::fabs(b->extent().height - 4.8) < 1e-9, "with two times nobody knows; cells of %.2f, known up to %.2f", b->extent().cell, b->extent().height);
    // V changes by 0.6 per cell. The set by 0.3 to the left of 0 and 0.2 up or down, and the obstacle by 0.5 to the right.
    CHECK(std::fabs(a->cellOfValue({0.52, 0.1}) - 0.6) < 1e-9 && std::fabs(a->cellOfSets({0, 0}, 0).set - std::hypot(0.3, 0.2)) < 1e-9 && std::fabs(a->cellOfSets({0, 0}, 0).obstacle - std::hypot(0.5, 0.2)) < 1e-9,
          "over a cell V changes by %.3f, the set by %.3f and the obstacle by %.3f", a->cellOfValue({0.52, 0.1}), a->cellOfSets({0, 0}, 0).set, a->cellOfSets({0, 0}, 0).obstacle);
    CHECK(a->cellOfValue({3, 0}) == 0 && a->cellOfSets({3, 0}, 0).set == 0, "nothing outside the grid");
}

// ---- arrival times -------------------------------------------------------------

HJB_TEST(solution_arrival_times) {
    const Line s(-1);
    const hjb::Grid g = hjb::Grid::create(1, {-1}, {4}, {51}, {C});
    SolutionData d = blank(reach(s.m, s.x), g);
    d.values = sample(g, [](const double* z) { return z[0] - 2.03; });   // 2.03 s, reached up to there
    d.arrivals = sample(g, [](const double* z) { return z[0] <= 2.03 ? std::fmax(z[0], 0.0) : kInf; });
    d.horizon = 2.03;
    const Answer a = makeSolution(d);
    CHECK(std::fabs(a->arrival({1.23}) - 1.23) < 1e-9 && a->arrival({-0.5}) == 0, "%.3f, exact 1.23", a->arrival({1.23}));
    CHECK(std::fabs(a->arrival({2.02}) - 2.02) < 1e-9 && a->arrival({2.04}) == kInf, "to the edge of what is reached: %.3f, exact 2.02", a->arrival({2.02}));
    CHECK(a->arrival({5.0}) == kInf, "outside the grid it is not known to arrive");
    const Answer safe = makeSolution(settled(avoid(s.m, s.x), g, [](const double* z) { return z[0]; }));
    const std::string none = message<std::logic_error>([&] { safe->arrival({1.0}); });
    CHECK(safe->arrivalKind() == ArrivalKind::None && contains(none, "see arrivalKind()"), "%s", none.c_str());
}

// ---- refusals ------------------------------------------------------------------

HJB_TEST(solution_refuses_bad_questions) {
    const Braking s;
    const Answer a = makeSolution(settled(s.p, s.g, Braking::value));
    const std::string size = message<std::invalid_argument>([&] { a->verdict({1.0}); });
    CHECK(contains(size, "2 entries (x, v)") && contains(size, "this one has 1"), "%s", size.c_str());
    for (const Vector& z : {Vector{}, Vector{1}, Vector{1, 2, 3}})
        CHECK(throws<std::invalid_argument>([&] { a->value(z); }) && throws<std::invalid_argument>([&] { a->gradient(z); }) && throws<std::invalid_argument>([&] { a->inputs(z); }) &&
              throws<std::invalid_argument>([&] { a->verdictOverBox({1, 1}, z); }) && throws<std::invalid_argument>([&] { a->verdictOverBox(z, {1, 1}); }), "%d entries", int(z.size()));
    const std::string outside = message<std::out_of_range>([&] { a->inputs({20.0, 0.0}); });
    CHECK(contains(outside, "x = 20") && contains(outside, "-1 to 9") && throws<std::out_of_range>([&] { a->gradient({0.0, kNaN}); }), "%s", outside.c_str());
    CHECK(throws<std::invalid_argument>([&] { a->verdict({1, 1}, kNaN); }) && throws<std::invalid_argument>([&] { a->inputs({1, 1}, kNaN); }), "NaN as a margin or a time");
    const Problem w = worst(s.m, s.x);
    const Answer number = makeSolution(settled(w, s.g, Braking::value));
    const std::string limit = message<std::logic_error>([&] { number->verdict({1, 1}); });
    CHECK(contains(limit, "value(x).upper") && throws<std::logic_error>([&] { number->verdictOverBox({1, 1}, {2, 2}); }), "%s", limit.c_str());
    CHECK(number->value({3, 1}).upper == number->value({3, 1}).lower && std::fabs(number->value({3, 1}).upper - 3) < 1e-9, "the largest error is %g", number->value({3, 1}).upper);
}

HJB_TEST(solution_refuses_bad_data) {
    Model m;
    const Expr x = m.state("x"), top = m.parameter("top", 1.0);
    const hjb::Field table("wind", {{-1, 1, 3}}, {1, 1, 1});
    m.rate(x, m.control("u", Interval{-1, top}) + table({x}));
    const hjb::Grid g = hjb::Grid::create(1, {-1}, {1}, {21}, {C});
    const auto good = [&] {
        SolutionData d = settled(reach(m, x), g, [](const double* z) { return z[0]; });
        d.fields = {{1, 1, 1}};
        d.kept_times = {0, 5};
        d.kept = {d.values, d.values};
        return d;
    };
    CHECK(makeSolution(good()) != nullptr, "the data without a fault");
    const struct { const char* part; std::function<void(SolutionData&)> spoil; } cases[] = {
        {"grid has 2 axes", [](SolutionData& d) { d.grid = square(5); }},
        {"V has 20 values", [](SolutionData& d) { d.values.resize(20); }},
        {"0 values for 1 parameters", [](SolutionData& d) { d.parameters.clear(); }},
        {"0 tables", [](SolutionData& d) { d.fields.clear(); }},
        {"'wind' has 2 values, not 3", [](SolutionData& d) { d.fields[0].pop_back(); }},
        {"'edge' has 2 values, not 3", [&](SolutionData& d) { d.problem = reach(m, x - hjb::Field("edge", {{-1, 1, 3}}, {0, 0, 0})({x})); d.game = nullptr; d.fields = {{1, 1, 1}, {0, 0}}; }},
        {"horizon", [](SolutionData& d) { d.horizon = kInf; }},
        {"horizon", [](SolutionData& d) { d.horizon = -1; }},
        {"cut", [](SolutionData& d) { d.cut = 0; }},
        {"steeper", [](SolutionData& d) { d.steepness = 0; }},
        {"cannot settle", [](SolutionData& d) { d.time_varying = true; }},
        {"2 kept values for 1 times", [](SolutionData& d) { d.kept_times.pop_back(); }},
        {"must increase", [](SolutionData& d) { std::swap(d.kept_times[0], d.kept_times[1]); }},
        {"must increase", [](SolutionData& d) { d.kept_times[1] = 11; }},
        {"must increase", [](SolutionData& d) { d.kept_times[0] = kNaN; }},
        {"V at 5 s to go has 3 values", [](SolutionData& d) { d.kept[1].resize(3); }},
        {"arrival time of every grid point", [](SolutionData& d) { d.arrivals = {}; }}};
    for (const auto& c : cases) {
        SolutionData d = good();
        c.spoil(d);
        const std::string text = message<std::invalid_argument>([&] { makeSolution(d); });
        CHECK(contains(text, c.part), "%s", text.c_str());
    }
    const std::function<void(SolutionData&)> not_numbers[] = {[](SolutionData& d) { d.values[7] = kNaN; }, [](SolutionData& d) { d.values[7] = kInf; },
                                                              [](SolutionData& d) { d.kept[1][7] = kNaN; }, [](SolutionData& d) { d.arrivals[7] = kNaN; },
                                                              [](SolutionData& d) { d.arrivals[7] = -1; }};
    for (const auto& spoil : not_numbers) {
        SolutionData d = good();
        spoil(d);
        const std::string text = message<hjb::SolveError>([&] { makeSolution(d); });
        CHECK(contains(text, "at grid point 7"), "%s", text.c_str());
    }
}

// ---- the report ----------------------------------------------------------------

HJB_TEST(solution_report) {
    const Braking s;
    SolutionData d = settled(s.p, hjb::Grid::create(2, {-1, -3}, {9, 2}, {101, 11}, {C, C}), Braking::value);
    d.horizon = 0.5;
    d.settled = false;
    d.steps = 321;
    d.seconds = 0.25;
    d.cut = 7;
    d.notes = {"A note of the solver."};
    const Answer a = makeSolution(d);
    const std::string r = a->report();
    std::printf("%s", r.c_str());
    CHECK(contains(r, "stay outside the unsafe set {x <= 0}") && !contains(r, "x' ="), "the question, without the equations");
    CHECK(contains(r, "Solved for 0.5 s, not settled") && contains(r, "that time only"), "how long it holds");
    int count[4] = {}, near_edge = 0;
    forEachPoint(a->grid(), [&](int, const double* z) {
        ++count[int(a->verdict({z[0], z[1]}))];
        // |x'| <= 2 upwards and |v'| <= 2, for half a second. Below, all states are unsafe, and what comes after does not matter.
        near_edge += 9 - z[0] <= 1 + 1e-9 || z[1] + 3 <= 1 + 1e-9 || 2 - z[1] <= 1 + 1e-9;
    });
    const auto percent = [&](int n) { return hjb::detail::number(std::round(1000.0 * n / 1111) / 10) + " %"; };
    CHECK(contains(r, percent(count[0]) + " of the grid points are guaranteed, " + percent(count[1]) + " not guaranteed, " + percent(count[2]) + " too close"),
          "%d, %d and %d of 1111 points", count[0], count[1], count[2]);
    CHECK(contains(r, "V was kept at 0 times") && contains(r, "gaps of up to 0.5 s") && !contains(r, "With "), "what inputs() can answer");
    CHECK(contains(r, "influence " + percent(near_edge)) && contains(r, "'x' (up to 2 per second)") && contains(r, "'v' (up to 2 per second)"), "%d points close to the edge", near_edge);
    CHECK(contains(r, "The input of 'v' can go on") && contains(r, "Model::saturate()"), "a speed without limits");
    CHECK(contains(r, "Fewer than 15 points") && contains(r, "'v' (11)") && !contains(r, "'x' (101)"), "the coarse axis");
    CHECK(contains(r, "depends most on 'x': 88.2 %"), "speed / spacing: 3 / 0.1 along x, 2 / 0.5 along v");
    CHECK(contains(r, "+-7") && contains(r, "double precision") && contains(r, "321 steps, 0.25 s") && contains(r, "A note of the solver."), "cut, precision, cost, notes");

    d.settled = true;
    CHECK(contains(makeSolution(d)->report(), "influence " + percent(near_edge)), "after it has settled, the edge has no more influence than before");

    // A settled answer on axes that no state can leave: an angle, and a speed with limits.
    Model m;
    const Expr v = m.state("v"), h = m.angle("h");
    m.rate(v, m.control("u", Interval{-1, 1}));
    m.rate(h, 1);
    m.saturate(v, 0, 1);
    SolutionData closed = settled(worst(m, v), hjb::Grid::create(2, {0, 0}, {1, 2 * kPi}, {15, 40}, {C, P}), [](const double* z) { return z[0] - 0.25; });
    closed.precision = hjb::Precision::FP32;
    closed.backend = hjb::Backend::Host;
    closed.horizon = 8.10574831662;
    const std::string c = makeSolution(closed)->report();
    std::printf("%s", c.c_str());
    CHECK(contains(c, "Settled after 8.106 s") && contains(c, "The edge of the grid has no influence") && !contains(c, "kept") && contains(c, "between -0.25 and 0.75") && contains(c, "single precision on the CPU") && !contains(c, "cut off") &&
          !contains(c, "15 points"), "settled, closed axes, the worst error");

    const std::string moving = makeSolution(Moving().data({0.5, 1.3}))->report();
    CHECK(contains(moving, "leave at the latest") && contains(moving, "V was kept at 2 times") && contains(moving, "gaps of up to 0.8 s"), "moving data: what an arrival time means, and when V is known");
    // A wind that comes up later counts, and a short gust.
    Model late;
    const Expr z = late.state("z"), top = late.parameter("top", 1.0), size = late.parameter("size", 2.0);
    late.rate(z, 4 * late.time() + top * exp(-pow(200 * (late.time() - 0.0375), 2)));
    SolutionData wind = settled(avoid(late, z - size), hjb::Grid::create(1, {-1}, {1}, {21}, {C}), [](const double* q) { return q[0]; });
    wind.settled = false;
    wind.time_varying = true;
    wind.horizon = 0.1;
    wind.parameters = {0, 0.123456};
    const std::string calm = makeSolution(wind)->report();
    CHECK(contains(calm, "'z' (up to 0.4 per second)") && contains(calm, "With top = 0, size = 0.123456."), "%s", calm.c_str());
    wind.parameters = {3, 0.5};
    CHECK(contains(makeSolution(wind)->report(), "'z' (up to 3.16 per second)"), "a gust of 3 for a tenth of the time");
    CHECK(contains(calm, "The formulas change over time: the answer is for a start at t = 0.") && !contains(calm, "The table"), "for every question, not only for arrival times");
}

// Beyond its ends a table goes on with the last value, which says nothing about the weather after the forecast.
HJB_TEST(solution_report_of_short_tables) {
    Model m;
    const Expr z = m.state("z"), clock = m.parameter("clock", 0.0);
    const hjb::Field forecast("forecast", {{0, 3, 4}}, {0.0, 0.5, 0.9, 0.9}), shore("shore", {{0, 1, 2}}, {0.0, 0.0}), tide("tide", {{0, 1, 3, true}}, {0.0, 1.0, 0.0});
    m.rate(z, forecast({clock + m.time()}) + shore({z}) + tide({m.time()}) + m.control("u", Interval{-1, 1}));
    const auto report = [&](double from, double horizon) {
        SolutionData d = settled(avoid(m, 1 - z), hjb::Grid::create(1, {-5}, {5}, {21}, {C}), [](const double* q) { return 1 - q[0]; });
        d.settled = false;
        d.time_varying = true;
        d.horizon = horizon;
        d.parameters = {from};
        for (const auto& table : hjb::detail::Game(m, hjb::Goal::Avoid).fields) d.fields.push_back(table->values);
        return makeSolution(d)->report();
    };
    CHECK(contains(report(0, 12), "The table 'forecast' does not cover the whole horizon: from t = 3 on, the value at its end was used for 9 s."), "%s", report(0, 12).c_str());
    CHECK(contains(report(-1, 4), "from t = 0 on, the value at its end was used for 1 s"), "or before it begins");
    CHECK(!contains(report(0, 3), "The table") && !contains(report(1, 2), "The table"), "a table that is long enough, one that repeats and one that does not depend on time");
}

// Large grids are read at a part of their points, with the corners among them.
HJB_TEST(solution_report_of_a_large_grid) {
    Model m;
    std::vector<Expr> x;
    for (int d = 0; d < 6; ++d) {
        x.push_back(m.state("x" + std::to_string(d)));
        m.rate(x.back(), 0);
    }
    m.rate(x[5], x[4]);
    const hjb::Grid g = hjb::Grid::create(6, {-1, -1, -1, -1, -1, -1}, {1, 1, 1, 1, 1, 1}, {14, 11, 11, 11, 11, 11}, {C, C, C, C, C, C});
    const std::string r = makeSolution(settled(avoid(m, x[0]), g, [](const double* z) { return z[0]; }))->report();
    CHECK(contains(r, "'x5' (up to 1 per second)") && contains(r, "'x0' (14)"), "the fastest rate is on the corners: %s", r.c_str());
}
