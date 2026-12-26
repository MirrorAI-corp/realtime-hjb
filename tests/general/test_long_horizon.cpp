// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Mirror AI, Corp.

// Questions without a time limit: solveUntilSettled() against simulations and closed forms.

#include "systems.hpp"

using namespace test;

// A generator after a fault (swing equation of Koo, Qin, Yang and Susuki 2009):
// x' = w, w' = P - b sin x - k w, P = 0.2, b = 0.7, k = 0.05. "Unsafe" is the loss of
// synchronism, so what remains is the basin of attraction: 1346 of the 6561 grid points
// (0.205 of the box), by a simulation of each of them. V jumps across its edge from 3 to -90,
// and without the two-sided clamp the front creeps on for ever (0.09 at 20 s, 0.01 at 40 s).
// With it the front still trembles by about an eighth of a cell, which is settled.
HJB_TEST(basin_of_attraction_does_not_erode) {
    const double P0 = 0.2, b = 0.7, k = 0.05, saddle = M_PI - std::asin(P0 / b);
    Model m;
    const Expr x = m.state("angle"), w = m.state("speed");
    m.rate(x, w);
    m.rate(w, P0 - b * sin(x) - k * w);
    const auto r = solveUntilSettled(avoid(m, min(saddle + 0.35 - x, x - (saddle - 2 * M_PI - 0.35))),
                                     {{-4.2, 3.6, 81}, {-3, 3, 81}}, 160.0);
    CHECK(r->settled(), "settled");

    const auto stays = [&](double a, double s) {
        const auto energy = [&](double q, double v) { return v * v / 2 - P0 * q - b * std::cos(q); };
        const double h = 0.02;
        for (int i = 0; i < 20000; ++i) {
            if (a > saddle + 0.35 || a < saddle - 2 * M_PI - 0.35) return false;
            if (a < saddle && a > saddle - 2 * M_PI && energy(a, s) < energy(saddle, 0) - 1e-3) return true;   // energy only falls
            const auto f = [&](double q, double v) { return P0 - b * std::sin(q) - k * v; };
            const double a1 = s, s1 = f(a, s), a2 = s + h / 2 * s1, s2 = f(a + h / 2 * a1, a2);
            const double a3 = s + h / 2 * s2, s3 = f(a + h / 2 * a2, a3), a4 = s + h * s3, s4 = f(a + h * a3, a4);
            a += h / 6 * (a1 + 2 * a2 + 2 * a3 + a4);
            s += h / 6 * (s1 + 2 * s2 + 2 * s3 + s4);
        }
        return true;
    };
    int exact = 0, found = 0, unsafe_called_safe = 0;
    forEachPoint(r->grid(), [&](int i, const double* z) {
        const bool good = stays(z[0], z[1]), v = r->values()[i] > 0;
        exact += good;
        found += v;
        unsafe_called_safe += v && !good;
    });
    CHECK(std::abs(exact - 1346) <= 1, "simulated basin: %d points (known: 1346)", exact);
    CHECK(found > 1280 && found < 1375, "computed basin: %d points", found);
    CHECK(unsafe_called_safe <= 5, "%d points outside the basin called safe", unsafe_called_safe);
}

// An epidemic with a limit on the infected share: s' = -B (1 - a) s i, i' = B (1 - a) s i - g i,
// 0 <= a <= A, i <= 0.056. From s <= psi(i) the limit can be kept for ever, where psi solves
// -s + K log s = i - 0.056 + K log K - K with K = g / (B (1 - A)) (Freddi, Goreac and Li 2022,
// theorem 1; B = 1/3, g = 1/14). Their numbers for i -> 0: 0.8193 with A = 0.6 and 0.4086
// with A = 0. An answer for a limited horizon is too large, because small outbreaks take long.
HJB_TEST(epidemic_with_a_limit) {
    const double B = 1.0 / 3, g = 1.0 / 14, cap = 0.056;
    const auto psi = [&](double i, double A) {
        const double K = g / (B * (1 - A)), rhs = i - cap + K * std::log(K) - K;
        double lo = K, hi = 5;   // the left side falls beyond s = K
        for (int n = 0; n < 80; ++n) {
            const double s = (lo + hi) / 2;
            (-s + K * std::log(s) > rhs ? lo : hi) = s;
        }
        return lo;
    };
    CHECK(std::fabs(psi(0, 0.6) - 0.8193) < 1e-4 && std::fabs(psi(0, 0) - 0.4086) < 1e-4, "published limits %.4f, %.4f",
          psi(0, 0.6), psi(0, 0));
    Model m;
    const Expr s = m.state("s"), i = m.state("i"), A = m.parameter("A", 0.6);
    const Expr a = m.control("a", Interval{0, A});
    m.rate(s, -B * (1 - a) * s * i);
    m.rate(i, B * (1 - a) * s * i - g * i);
    hjb::Solver solver(stay(m, i - cap), hjb::gridFor(m, {{0, 1, 81}, {0, 0.07, 21}}), solverOptions());
    for (const double limit : {0.6, 0.0}) {
        solver.set(A, limit);
        const auto r = solver.solveUntilSettled(1500);
        double worst = 0;
        for (const double infected : {0.0105, 0.021, 0.035, 0.049}) {
            double lo = 0, hi = 1;
            for (int n = 0; n < 40; ++n) {
                const double q = (lo + hi) / 2;
                (r->value({q, infected}).upper <= 0 ? lo : hi) = q;
            }
            keepLargest(worst, std::fabs(lo - std::fmin(psi(infected, limit), 1.0)));
        }
        CHECK(worst < 0.0125, "largest action %.1f: edge of the safe states off by at most %.4f (cell 0.0125)", limit, worst);
        CHECK(r->settled() || std::fabs(r->horizon() - 1500) < 1e-6, "says for how long it holds (%s)", r->settled() ? "settled" : "limited");
    }
}

// A settled solve cuts V off some cells away from the front, which is a bound and not the value:
// at (3, 0), 2 away from a disc that nothing can move, V is 2.
HJB_TEST(a_value_that_was_cut_off_is_only_a_bound) {
    const Holonomic s(1);
    const auto v = solveUntilSettled(avoid(s.m, hypot(s.x, s.y) - 1), {{-4, 4, 81}, {-4, 4, 81}}, 30);
    const hjb::Bounds far = v->value({3.0, 0.0}), close = v->value({1.2, 0.0});
    CHECK(far.lower <= 2.01 && far.upper >= 1.99, "V in [%.3f, %.3f], exact 2", far.lower, far.upper);
    CHECK(std::fabs(close.lower - 0.2) < 0.01 && std::fabs(close.upper - 0.2) < 0.01, "near the front a number: %.3f, exact 0.2", close.lower);
    CHECK(v->verdict({3.0, 0.0}) == Verdict::Guaranteed, "and the verdict is clear");

    // Staying within [-1, 1] with accelerations of at least 0.7 to both sides. The errors of the scheme leave V a little below the cut
    // where the exact V is up to 0.8 higher. Said to be the value, that would be wrong.
    Model m;
    const Expr x = m.state("x"), speed = m.state("v");
    m.rate(x, speed);
    m.rate(speed, m.control("a", Interval{-1, 1}) + m.disturbance("d", Interval{-0.3, 0.3}));
    const auto room = solveUntilSettled(stay(m, abs(x) - 1), {{-2, 2, 101}, {-2, 2, 101}}, 30);
    int wrong = 0, numbers = 0;
    forEachPoint(room->grid(), [&](int, const double* p) {
        const double stop = p[0] + p[1] * std::fabs(p[1]) / 1.4, exact = std::max(std::fabs(p[0]), std::fabs(stop)) - 1;
        const hjb::Bounds b = room->value({p[0], p[1]});
        wrong += !(exact >= b.lower - 0.15 && exact <= b.upper + 0.15);
        numbers += b.lower == b.upper;
    });
    CHECK(wrong == 0 && numbers > 1500, "the exact V is outside the bounds by more than V changes over a grid step at %d states; %d have a number", wrong, numbers);
}

// A car that turns at most at radius 1 chases a pedestrian with 0.8 of its speed. Near the
// car nothing changes between 10 and 30 s, and then a second pass catches more (0.33 of the
// disc |x| < 2 at 30 s, 0.47 at 40 s). A test for "settled" that looks at a part of the grid,
// or not long enough, stops too early.
HJB_TEST(a_plateau_is_not_called_settled) {
    Model m;
    const Expr x = m.state("x"), y = m.state("y");
    const Expr u = m.control("turn", Interval{-1, 1});
    const auto d = m.disturbance("walk", Ball{2, 0.8});
    m.rate(x, -y * u + d[0]);
    m.rate(y, x * u - 1 + d[1]);
    const double capture = 2.5 * (std::sqrt(1 - 0.64) + 0.8 * std::asin(0.8) - 1);
    const auto r = solveUntilSettled(reach(m, hypot(x, y) - capture), {{-5, 5, 101}, {-5, 5, 101}}, 20.0);
    CHECK(!r->settled(), "20 s: %s", r->settled() ? "called settled" : "not settled");
    CHECK(std::fabs(r->horizon() - 20) < 1e-6, "the answer is for %.2f s", r->horizon());
}

// A wind carries states past an unsafe ball. Behind a small one, the scheme fills the valley of V little by little: after
// 160 grid steps, a margin of half a cell would call hundreds of lost states safe, also for a ball of three cells. V is
// exact in closed form: the least distance on the way. With a control that is weaker than the wind, the lost states behind a ball of any size
// end in a narrow tip, where the same happens. A state is lost if the ball contains all that it can reach at some time.
HJB_TEST(small_unsafe_sets_after_a_long_way) {
    const auto check = [](const Vector& wind, const std::vector<hjb::GridAxis>& axes, const Vector& centre, double radius, double way, double control = 0) {
        Model m;
        Expr squares = 0.0;
        const std::vector<Expr> u = m.control("u", Ball{int(wind.size()), control});
        for (std::size_t i = 0; i < wind.size(); ++i) {
            const Expr x = m.state("x" + std::to_string(i + 1));
            m.rate(x, wind[i] + u[i]);
            squares += pow(x - centre[i], 2);
        }
        const auto v = solve(avoid(m, sqrt(squares) - radius), axes, way);
        Random random(7);
        int lost = 0, wrong = 0, half = 0, safe = 0, open = 0;
        const auto look = [&](int, const double* point) {   // at a random state in the cell
            Vector x;
            double ahead = 0, distance = 0;
            for (std::size_t i = 0; i < wind.size(); ++i) {
                x.push_back(std::min(point[i] + random(0, 1), axes[i].max));
                ahead += (centre[i] - x[i]) * wind[i];
            }
            for (std::size_t i = 0; i < wind.size(); ++i) distance += std::pow(x[i] + ahead * wind[i] - centre[i], 2);
            ahead = std::min(std::max(ahead - control * std::sqrt(distance / (1 - control * control)), 0.0), way);
            distance = 0;
            for (std::size_t i = 0; i < wind.size(); ++i) distance += std::pow(x[i] + ahead * wind[i] - centre[i], 2);
            const double exact = std::sqrt(distance) + control * ahead - radius;
            const Verdict verdict = v->verdict(x);
            if (exact <= 0) {
                ++lost;
                wrong += verdict == Verdict::Guaranteed;
                half += v->verdict(x, 0.5) == Verdict::Guaranteed;
            } else if (exact > 2) {
                ++safe;
                open += verdict != Verdict::Guaranteed;
            }
        };
        for (int k = 0; k < (control > 0 ? 10 : 1); ++k) forEachPoint(v->grid(), look);
        CHECK(wrong == 0 && open < 0.02 * safe, "%zu states, radius %.2f, control %.1f: %d of %d lost states called safe (%d with half a cell), and %d of %d that pass at 2 cells or more not",
              wind.size(), radius, control, wrong, lost, half, open, safe);
        return half;
    };
    int half = 0;
    for (const double radius : {0.4, 1.0, 1.25, 1.5, 2.0, 3.0})
        half += check({0.92, std::sqrt(1 - 0.92 * 0.92)}, {{0, 168, 169}, {0, 80, 81}}, {159.3, 71.6}, radius, 160);
    CHECK(half > 100, "the margin of half a cell is wrong at %d states", half);
    for (const double radius : {2.0, 3.0, 4.0, 6.0}) check({0.92, std::sqrt(1 - 0.92 * 0.92)}, {{0, 98, 99}, {0, 60, 61}}, {85.3, 41.6}, radius, 70, 0.1);
#ifdef HJB_GENERAL_TESTS_ON_GPU   // slow on a CPU
    const double w = std::sqrt(1.0 / 3);
    for (const double radius : {1.0, 2.0, 3.0}) check({w, w, w}, std::vector<hjb::GridAxis>(3, {0, 84, 85}), {74.3, 74.6, 74.1}, radius, 120);
#endif
}

// The same until settled, with a third state that is slow and does not matter. V stands still for a long time then, and these time
// steps do not fill the valley any more. The margin must not grow with them, or it ends above the height where V is cut off, and no
// state is guaranteed.
HJB_TEST(time_steps_at_rest_do_not_widen_the_margin) {
    const double wx = 0.92, wy = std::sqrt(1 - wx * wx);
    for (const double radius : {0.7, 2.5}) {
        Model m;
        const Expr x = m.state("x"), y = m.state("y"), slow = m.state("slow");
        m.rate(x, wx);
        m.rate(y, wy);
        m.rate(slow, m.control("u", Interval{-0.005, 0.005}));
        const auto v = solveUntilSettled(avoid(m, hypot(x - 50.3, y - 30.6) - radius), {{0, 60, 61}, {0, 40, 41}, {0, 2, 3}}, 3000);
        CHECK(v->settled(), "settled");
        Random random(3);
        const double far = radius < 1 ? 2 : 1.2;   // behind a small disc, V is less exact
        int lost = 0, wrong = 0, safe = 0, open = 0;
        for (int k = 0; k < 20000; ++k) {
            const Vector at = {random(0, 60), random(0, 40), 1.0};
            const double ahead = std::max((50.3 - at[0]) * wx + (30.6 - at[1]) * wy, 0.0);
            const double exact = std::hypot(at[0] + ahead * wx - 50.3, at[1] + ahead * wy - 30.6) - radius;
            const Verdict verdict = v->verdict(at);
            lost += exact <= 0;
            wrong += exact <= 0 && verdict == Verdict::Guaranteed;
            safe += exact > far;
            open += exact > far && verdict != Verdict::Guaranteed;
        }
        CHECK(wrong == 0 && open < 0.01 * safe, "radius %.1f: %d of %d lost states called safe, and %d of %d that pass at %.1f cells or more not", radius, wrong, lost, open, safe, far);
    }
}

// Braking before a wall with 2 m/s^2, speeds up to 16 m/s. V falls by 8 m from one speed to the next at the top, and is cut off at
// 5 m, five steps of the distance. Then the edge is only known to about one step of the speed. report() says so, and a larger cut helps.
HJB_TEST(a_larger_cut_where_v_is_steep) {
    Model m;
    const Expr x = m.state("distance"), v = m.state("speed");
    m.rate(x, -v);
    m.rate(v, m.control("u", Interval{-2, 2}));
    m.saturate(v, 0, 16);
    const hjb::Grid grid = hjb::gridFor(m, {{-10, 80, 91}, {0, 16, 17}});
    const auto error = [&](const hjb::ValueFunction& answer) {
        double most = 0;
        for (double speed = 1.3; speed < 15.5; speed += 0.7) {
            double lo = 0, hi = 80;
            for (int k = 0; k < 40; ++k) (answer.value({(lo + hi) / 2, speed}).upper > 0 ? hi : lo) = (lo + hi) / 2;
            keepLargest(most, std::fabs(lo - speed * speed / 4));
        }
        return most;
    };
    hjb::SolverOptions options = solverOptions();
    const auto low = hjb::Solver(avoid(m, x), grid, options).solveUntilSettled(100);
    options.cut = 40;
    hjb::Solver solver(avoid(m, x), grid, options);
    const auto high = solver.solveUntilSettled(100);
    const auto steep = [](const hjb::ValueFunction& a) { return a.report().find("V jumps or is steep along 'speed'") != std::string::npos; };
    CHECK(low->settled() && high->settled() && error(*low) > 1.5 && error(*high) < 0.5, "the distance needed is off by %.2f m, and by %.2f m with the larger cut", error(*low), error(*high));
    CHECK(steep(*low) && !steep(*high), "the report says where it is not exact");
    CHECK(std::fabs(high->value({20, 0}).lower - 20) < 0.01 && std::isinf(high->value({60, 0}).upper), "V is known up to the cut");
    const auto message = [&](const hjb::Problem& p, double cut) {
        options.cut = cut;
        try { hjb::Solver(p, grid, options).solveUntilSettled(100); } catch (const std::invalid_argument& e) { return std::string(e.what()); }
        return std::string();
    };
    hjb::Problem stop = reach(m, v - 1);
    stop.keepOut(x);
    CHECK(message(avoid(m, x), 3).find("five grid steps") != std::string::npos && message(stop, 40).find("obstacle") != std::string::npos && message(worst(m, x), 40).find("worst()") != std::string::npos &&
          !message(avoid(m, x), -1).empty() && !message(avoid(m, x), NAN).empty(), "a cut that is too low, not a number, or without a meaning is refused");
}
