// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Mirror AI, Corp.

// The general solver's steps, run on the CPU in double precision, against closed forms.
// The GPU runs the same functions; test_general_kernel.cu compares the two.

#include "harness.hpp"
#include "systems.hpp"

#include "detail/host_loop.hpp"

#include <algorithm>
#include <array>
#include <cstring>
#include <limits>
#include <random>
#include <vector>

using namespace test;
using hjb::Grid;
using hjb::detail::generalStage;
using hjb::detail::HostLoop;
using hjb::detail::Schedule;
using hjb::detail::StageNumbers;
using hjb::detail::gridView;

namespace {

constexpr double kInf = std::numeric_limits<double>::infinity();
constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();

/// 0.75 / sum_i speed_i / dx_i.
double timeStep(const Grid& g, const std::vector<double>& speed) {
    double sum = 0;
    for (int d = 0; d < g.dim; ++d) sum += speed[d] / g.dx[d];
    return 0.75 / sum;
}

Grid cube(int dim, int n, double half, hjb::BoundaryType b = E) {
    std::array<double, hjb::kMaxDim> lo, hi;
    std::array<int, hjb::kMaxDim> N;
    std::array<hjb::BoundaryType, hjb::kMaxDim> bdry;
    lo.fill(-half);
    hi.fill(half);
    N.fill(n);
    bdry.fill(b);
    return Grid::create(dim, lo, hi, N, bdry);
}

/// The errors of V against exact(x), and how many points with V <= 0 there are.
struct Errors {
    double mean = 0, largest = 0;
    int inside = 0, exact_inside = 0, wrong = 0;
};
template <typename T, class Fn>
Errors compare(const Grid& g, const T* v, Fn&& exact, double within = kInf) {
    Errors e;
    long long n = 0;
    forEachPoint(g, [&](int i, const double* x) {
        const double want = exact(x), error = std::fabs(v[i] - want);
        e.inside += v[i] <= 0;
        e.exact_inside += want <= 0;
        e.wrong += (v[i] <= 0) != (want <= 0);
        if (std::fabs(want) > within) return;
        e.mean += error;
        e.largest = std::max(e.largest, error);
        ++n;
    });
    e.mean /= double(std::max(n, 1LL));
    return e;
}

/// Where V, given on a line of points along axis 0, crosses zero for the last time.
template <typename T>
double upperEdge(const Grid& g, const T* v) {
    for (int i = g.N[0] - 2; i >= 0; --i)
        if (v[i] <= 0 && v[i + 1] > 0) return g.coord(0, i) + g.dx[0] * double(v[i]) / (double(v[i]) - double(v[i + 1]));
    return kNaN;
}
template <typename T>
double lowerEdge(const Grid& g, const T* v) {
    for (int i = 0; i < g.N[0] - 1; ++i)
        if (v[i] > 0 && v[i + 1] <= 0) return g.coord(0, i) + g.dx[0] * double(v[i]) / (double(v[i]) - double(v[i + 1]));
    return kNaN;
}

template <int D>
void ball(int n, double time) {
    const Grid g = cube(D, n, 1.0);
    HostLoop<Ball<double, D>> loop(g, {{}, 0.4}, {5, time, timeStep(g, std::vector<double>(D, 1.0))});
    loop.advance(time);
    const auto length = [](const double* x) {
        double sum = 0;
        for (int d = 0; d < D; ++d) sum += x[d] * x[d];
        return std::sqrt(sum);
    };
    const Errors e = compare(g, loop.values(), [&](const double* x) { return std::max(length(x) - time, 0.0) - 0.4; }, g.dx[0]);
    // An arrival time is within one cell of the front of what the closed form says.
    double arrival = 0;
    int lost = 0;
    forEachPoint(g, [&](int i, const double* x) {
        const double exact = std::max(length(x) - 0.4, 0.0), t = loop.arrivals()[i];
        lost += std::isinf(t) != (loop.values()[i] > 0);
        if (!std::isinf(t)) arrival = std::max(arrival, std::fabs(t - exact));
    });
    CHECK(e.mean < 0.05 * g.dx[0] && e.largest < 0.2 * g.dx[0], "%dD, %d points per axis: error of V near the front %.4f cells, at most %.3f",
          D, n, e.mean / g.dx[0], e.largest / g.dx[0]);
    CHECK(lost == 0 && arrival < 0.2 * g.dx[0], "    arrival times: largest error %.3f cells, %d that do not fit V", arrival / g.dx[0], lost);
}

} // namespace

// ---- closed forms --------------------------------------------------------------

HJB_TEST(host_loop_ball_in_1d_to_6d) {
    ball<1>(101, 0.4);
    ball<2>(61, 0.4);
    ball<3>(31, 0.4);
    ball<4>(16, 0.4);
    ball<5>(11, 0.3);
    ball<6>(9, 0.3);
}

// On grids refined two and four times, 11181 of these points cannot avoid the other
// vehicle. solveGPU_Air3D finds 11197: it never lets V rise again, which also keeps every
// small undershoot of the scheme.
HJB_TEST(host_loop_air3d) {
    const Grid g = Grid::create(3, {-20, -20, 0}, {20, 20, 2 * M_PI}, {51, 51, 51}, {E, E, P});
    double speed = 0;   // the largest of the sum over the axes
    for (int k = 0; k < 51; ++k) {
        const double psi = g.coord(2, k);
        speed = std::max(speed, (5 - 5 * std::cos(psi) + 5 * std::fabs(std::sin(psi)) + 40) / g.dx[0] + 2 / g.dx[2]);
    }
    HostLoop<TwoVehicles<double>> loop(g, {}, {5, 2.0, 0.75 / speed});
    loop.advance(2.0);
    const int n = int(std::count_if(loop.values(), loop.values() + g.total_points, [](double v) { return v <= 0; }));
    CHECK(std::abs(n - 11181) <= 10, "%d states cannot avoid the other vehicle (expect 11181)", n);
}

namespace {

/// Solves a, b and both side by side with the same time step. Returns the largest
/// difference between V and the sum of the two.
template <class A, class B>
double sideBySide(const Grid& ga, const A& a, const Grid& gb, const B& b, const std::vector<double>& speed, std::vector<double>& result) {
    std::array<double, hjb::kMaxDim> lo{}, hi{};
    std::array<int, hjb::kMaxDim> n{};
    std::array<hjb::BoundaryType, hjb::kMaxDim> bdry{};
    for (int d = 0; d < ga.dim + gb.dim; ++d) {
        const Grid& from = d < ga.dim ? ga : gb;
        const int k = d < ga.dim ? d : d - ga.dim;
        lo[d] = from.min[k];
        hi[d] = from.max[k];
        n[d] = from.N[k];
        bdry[d] = from.bdry[k];
    }
    const Grid g = Grid::create(ga.dim + gb.dim, lo, hi, n, bdry);
    const Schedule s{5, 0.5, timeStep(g, speed)};
    HostLoop<A> alone_a(ga, a, s);
    HostLoop<B> alone_b(gb, b, s);
    HostLoop<Both<A, B>> both(g, {{}, a, b, gridView<double, A::kDim>(ga), gridView<double, B::kDim>(gb)}, s);
    alone_a.advance(0.5);
    alone_b.advance(0.5);
    both.advance(0.5);
    double worst = 0;
    for (int i = 0; i < g.total_points; ++i)
        worst = std::max(worst, std::fabs(both.values()[i] - alone_a.values()[i / gb.total_points] - alone_b.values()[i % gb.total_points]));
    result.assign(both.values(), both.values() + g.total_points);
    return worst;
}

} // namespace

// Every pair of axes mixed up, and every wrong stride, shows here at the level of
// round-off, on axes of different lengths, spacings and kinds.
HJB_TEST(host_loop_sums_of_independent_problems) {
    const Grid street = Grid::create(2, {-3, 0}, {3, 2 * M_PI}, {8, 12}, {E, P});
    const Grid road = Grid::create(2, {-2, 0}, {5, 3}, {9, 7}, {E, E});
    const Grid sky = Grid::create(3, {-20, -20, 0}, {20, 20, 2 * M_PI}, {9, 8, 10}, {E, E, P});
    const Grid belt = Grid::create(1, {-1}, {1}, {2}, {E});
    const Turning<double> turning{};
    const AtTheEnd<SpeedLimit<double>> speeding{{{}, 1.5, 0.5, -1.0, true}};
    const AtTheEnd<TwoVehicles<double>> vehicles{};
    std::vector<double> v;
    double e = sideBySide(street, turning, road, speeding, {2, 1, 2.5, 1.5}, v);
    CHECK(e < 1e-11, "4D as 2D + 2D: largest difference %.1e", e);
    e = sideBySide(sky, vehicles, street, turning, {30, 25, 2, 2, 1}, v);
    CHECK(e < 1e-11, "5D as 3D + 2D: largest difference %.1e", e);
    e = sideBySide(street, turning, sky, vehicles, {2, 1, 30, 25, 2}, v);
    CHECK(e < 1e-11, "5D as 2D + 3D: largest difference %.1e", e);

    const Grid four = Grid::create(4, {-3, 0, -2, 0}, {3, 2 * M_PI, 5, 3}, {8, 12, 9, 7}, {E, P, E, E});
    const Both<Turning<double>, AtTheEnd<SpeedLimit<double>>> pair{{}, turning, speeding, gridView<double, 2>(street), gridView<double, 2>(road)};
    e = sideBySide(four, pair, street, turning, {2, 1, 2.5, 1.5, 2, 1}, v);
    CHECK(e < 1e-11, "6D as 4D + 2D: largest difference %.1e", e);

    // An axis with two points has nothing but ghost values around it.
    e = sideBySide(belt, Conveyor<double>{{}, 0.7}, road, speeding, {0.7, 2.5, 1.5}, v);
    CHECK(e < 1e-11, "3D as 1D (two points) + 2D: largest difference %.1e", e);
}

// The state cannot leave the range of speeds, so a vehicle that brakes from v stops after
// v^2 / (2 push), and one that speeds up drives at the limit from then on. Beyond the
// limits there is nothing, so the boundary rule there must not matter.
HJB_TEST(host_loop_speed_limits) {
    const double push = 6, top = 36, time = 4;
    const auto stopping = [&](double v) { return v < push * time ? v * v / (2 * push) : v * time - push * time * time / 2; };
    const auto speeding = [&](double v) { return top - v < push * time ? top * time - (top - v) * (top - v) / (2 * push)
                                                                        : v * time + push * time * time / 2; };
    // Behind a lead vehicle, at the constant speed `top`: the gap that it can take away.
    const auto gap = [&](const double* x) { return x[0] - top * time + stopping(x[1]); };
    const auto rest = [&](const double* x) { return -x[0] - speeding(x[1]); };
    for (const hjb::BoundaryType edge : {E, C}) {
        const Grid g = Grid::create(2, {-200, 0}, {200, top}, {41, 73}, {E, edge});
        const auto solve = [&](double frame, double side, bool limited) {
            HostLoop<SpeedLimit<double>> loop(g, {{}, push, frame, side, limited}, {5, time, timeStep(g, {top, push})});
            loop.advance(time);
            return std::vector<double>(loop.values(), loop.values() + g.total_points);
        };
        const char* rule = edge == E ? "Extrapolate" : "ExtrapolateClamped";
        Errors e = compare(g, solve(top, 1, true).data(), gap);
        CHECK(e.largest < 0.05, "%s, braking to a stop: largest error of the gap %.3f m", rule, e.largest);
        e = compare(g, solve(top, 1, false).data(), gap);
        // Beyond a clamped edge nothing is better than at the edge, which is as good as a limit here.
        CHECK(edge == E ? e.largest > 20 : e.largest < 0.05, "without the limit: %.1f m%s", e.largest, edge == E ? ", as if the vehicle went on backwards" : "");
        e = compare(g, solve(0, -1, true).data(), rest);
        CHECK(e.largest < 0.05, "%s, speeding up to the limit: largest error of the distance %.3f m", rule, e.largest);
        e = compare(g, solve(0, -1, false).data(), rest);
        CHECK(edge == E ? e.largest > 20 : e.largest < 0.05, "without the limit: %.1f m", e.largest);
    }
}

// The lead vehicle stands still, so the gap that it takes away grows with its follower's
// speed for as long as the horizon lasts. An error at the edge would grow with it.
HJB_TEST(host_loop_speed_limit_over_a_long_time) {
    const double push = 6, top = 36, speed = 10;
    const Grid g = Grid::create(2, {-80, 0}, {380, top}, {461, 37}, {C, C});
    for (const double time : {8.0, 30.0}) {
        HostLoop<SpeedLimit<double>> loop(g, {{}, push, speed, 1, true}, {5, time, timeStep(g, {top - speed, push})});
        loop.advance(time);
        std::vector<double> standing(g.N[0]);
        for (int i = 0; i < g.N[0]; ++i) standing[i] = loop.values()[i * g.N[1]];
        const double edge = upperEdge(g, standing.data());
        CHECK(std::fabs(edge - speed * time) < 0.2, "after %g s: a gap of %.2f m is not enough, exact %g", time, edge, speed * time);
    }
}

// Every way in which the rates of a state can lie around 0, at both ends of its axis.
HJB_TEST(host_loop_keeps_a_state_inside) {
    const Grid g = Grid::create(1, {0}, {1}, {4}, {E});
    const GridView<double, 1> view = gridView<double, 1>(g);
    const double left = 0.3, right = -1.1;   // derivatives on the two sides
    int wrong = 0;
    for (const int i : {0, 1, 3}) {
        for (const std::array<double, 2> rate : {std::array<double, 2>{-2, -1}, {-1, 2}, {1, 2}}) {
            double lo = rate[0], hi = rate[1], dl = left, dr = right;
            if (i == 0) lo = std::max(lo, 0.0), hi = std::max(hi, 0.0), dl = right;
            if (i == 3) lo = std::min(lo, 0.0), hi = std::min(hi, 0.0), dr = left;
            double centre = 0.5 * (rate[0] + rate[1]), radius = 0.5 * (rate[1] - rate[0]);
            double dc = 0.5 * (left + right), hj = 0.5 * (right - left);
            hjb::detail::keepInside<0>(view, Cell<1>{i, {i}}, centre, radius, dc, hj);
            wrong += !(near(centre - radius, lo, 1e-15) && near(centre + radius, hi, 1e-15) &&
                       near(dc - hj, dl, 1e-15) && near(dc + hj, dr, 1e-15));
        }
    }
    CHECK(wrong == 0, "%d of 9 cases are wrong", wrong);
}

// In FP32 the last point of many axes lies below their end. The limit must act there too.
HJB_TEST(host_loop_speed_limit_in_fp32) {
    const float push = 6, time = 4;
    int tried = 0;
    double worst = 0;
    for (int n = 21; n < 60 && tried < 3; ++n) {
        const double top = 0.7 * (n - 1) + 0.1;
        const Grid g = Grid::create(2, {-200, 0}, {200, top}, {21, n}, {E, E});
        if (!(gridView<float, 2>(g).coord(1, n - 1) < float(top))) continue;
        ++tried;
        HostLoop<SpeedLimit<float>> loop(g, {{}, push, 0, -1, true}, {5, time, timeStep(g, {top, push})});
        loop.advance(time);
        for (int i = 0; i < 21; ++i) {   // at top speed there is nothing to gain
            const double v = loop.values()[i * n + n - 1];
            worst = std::max(worst, std::fabs(v + g.coord(0, i) + top * time));
        }
    }
    CHECK(tried == 3 && worst < 0.01, "%d axes whose last point is below the top speed: largest error there %.4f m", tried, worst);
}

// ---- time ----------------------------------------------------------------------

// A wind of 3 blows until t = 1, against which the control cannot stand still. From x > 0.5
// it carries the vehicle away before it stops. If time ran the wrong way, x = 1.5 would be
// the last state that arrives.
HJB_TEST(host_loop_data_that_change_over_time) {
    const Grid g = Grid::create(1, {-8}, {4}, {601}, {E});
    const double T = 2, dt = timeStep(g, {4});
    HostLoop<SwitchingWind<double>> wind(g, {}, {5, T, dt});
    wind.advance(T);
    double lower = lowerEdge(g, wind.values()), upper = upperEdge(g, wind.values());
    CHECK(std::fabs(lower + 5.5) < 0.03 && std::fabs(upper - 0.5) < 0.03, "wind: arrives from [%.3f, %.3f], exact [-5.5, 0.5]", lower, upper);
    // Leaving later, when the wind has stopped, x = 1 does arrive: that is what a crossing
    // time says, and why V at the end decides.
    const int at_one = 450;
    CHECK(near(g.coord(0, at_one), 1.0, 1e-9) && wind.values()[at_one] > 0 && std::fabs(wind.arrivals()[at_one] - 0.5) < 0.03,
          "x = 1: V = %.3f, but it could leave 0.5 s before the end (%.3f)", wind.values()[at_one], wind.arrivals()[at_one]);

    // Time is that of the horizon, not of the call.
    HostLoop<SwitchingWind<double>> parts(g, {}, {5, T, dt});
    for (double t : {0.3, 1.0, 1.7, T}) parts.advance(t);
    lower = lowerEdge(g, parts.values());
    upper = upperEdge(g, parts.values());
    CHECK(std::fabs(lower + 5.5) < 0.03 && std::fabs(upper - 0.5) < 0.03, "the same in four parts: [%.3f, %.3f]", lower, upper);

    HostLoop<MovingTarget<double>> target(g, {}, {5, T, timeStep(g, {1})});
    target.advance(T);
    lower = lowerEdge(g, target.values());
    upper = upperEdge(g, target.values());
    CHECK(std::fabs(lower + 5.5) < 0.03 && std::fabs(upper - 0.5) < 0.03, "moving target: from [%.3f, %.3f], exact [-5.5, 0.5]", lower, upper);

    // The wall reaches x at (3 - x) / 1.5. The vehicle needs x - 0.5 to the target, or
    // -x - 0.5 from the other side, where the wall covers the target 7 / 3 after the start.
    HostLoop<MovingWall<double>> wall(g, {}, {5, 2.5, timeStep(g, {1})});
    wall.advance(2.5);
    lower = lowerEdge(g, wall.values());
    upper = upperEdge(g, wall.values());
    CHECK(std::fabs(lower + 17.0 / 6) < 0.03 && std::fabs(upper - 13.0 / 6) < 0.03, "moving wall: from [%.3f, %.3f], exact [-17/6, 13/6]", lower, upper);
    const double first = *std::min_element(wall.arrivals().begin(), wall.arrivals().end());
    CHECK(std::fabs(first - (2.5 - 7.0 / 3)) < 0.03, "nobody arrives while the wall covers the target: first time to go %.3f, exact 1/6", first);
}

namespace {

/// Nothing moves; dV/dtau = 4 t^3 - 3 t^2 + 1 and V >= bump(t). Not a Hamiltonian, but it
/// shows at which times the stages look.
struct Clock : SystemDefaults<double, 1> {
    static constexpr bool kTube = false, kConstrained = true;
    int degree;       // highest power of t in the rate
    double centre;    // of the bump, whose height is 1
    static double bump(double t, double centre) { return 1 - 1000 * std::fabs(t - centre); }
    double rhs(const GridView<double, 1>&, const Cell<1>&, double t, const double*, const double*) const {
        return degree == 3 ? 4 * t * t * t - 3 * t * t + 1 : degree == 1 ? 2 * t + 1 : 1;
    }
    double target(const GridView<double, 1>&, const Cell<1>&, double) const { return 0; }
    double constraint(const GridView<double, 1>&, const Cell<1>&, double t) const { return bump(t, centre); }
};

/// Nothing moves, and the target is the physical time, which falls during a solve: V is t.
struct Countdown : SystemDefaults<double, 1> {
    static constexpr bool kTube = true, kConstrained = false;
    double rhs(const GridView<double, 1>&, const Cell<1>&, double, const double*, const double*) const { return 0; }
    double target(const GridView<double, 1>&, const Cell<1>&, double t) const { return t; }
};

} // namespace

// The rates at the right times integrate a polynomial exactly: Simpson's rule for order 5,
// the trapezoidal rule for order 2. One wrong time makes the error a million times larger.
HJB_TEST(host_loop_stages_look_at_the_right_times) {
    const Grid g = Grid::create(1, {0}, {1}, {4}, {E});
    const double T = 2;
    for (const int order : {5, 2, 1}) {
        const int degree = order == 5 ? 3 : order == 2 ? 1 : 0;
        const auto integral = [&](double t) { return degree == 3 ? t * t * t * t - t * t * t + t : degree == 1 ? t * t + t : t; };
        HostLoop<Clock> loop(g, {{}, degree, -100}, {order, T, 0.3});
        loop.advance(1.0);
        const double exact = integral(T) - integral(T - 1.0), error = std::fabs(loop.values()[0] - exact);
        CHECK(loop.steps() == 4 && error < 1e-12, "order %d: error of the integral %.1e after %d steps", order, error, loop.steps());
    }

    HostLoop<Countdown> countdown(g, {}, {5, T, 0.3});
    countdown.advance(1.0);
    CHECK(near(countdown.values()[0], T - 1.0, 1e-12), "the target at the end of the step: %.3f, exact %g", countdown.values()[0], T - 1.0);

    // Each stage value is held above the constraint at its own time. The bump is narrower
    // than a step, so a stage that does not look, or looks at another time, misses it.
    const double dt = 0.25, half = 0.5 * dt;
    std::vector<double> v(4, -5.0), y1(4), y2(4);
    double *pv = v.data(), *p1 = y1.data();
    const auto run = [&](double centre) {
        std::fill(v.begin(), v.end(), -5.0);
        std::array<double, 3> after{};
        const auto grid = gridView<double, 1>(g);
        const Clock clock{{}, 0, centre};
        const auto stage = [&](int k, const double* src, const double* vold, double* out, const StageNumbers<double>& s) {
            const Cell<1> c{1, {1}};
            const std::array<double, 4> src_copy{src[0], src[1], src[2], src[3]};
            if (k == 1) generalStage<5, 1>(grid, clock, c, src_copy.data(), vold, out, (double*)nullptr, s);
            if (k == 2) generalStage<5, 2>(grid, clock, c, src_copy.data(), vold, out, (double*)nullptr, s);
            if (k == 3) generalStage<5, 3>(grid, clock, c, src_copy.data(), vold, out, (double*)nullptr, s);
            after[k - 1] = out[1];
        };
        hjb::detail::march({5, T, dt}, 0.0, dt, pv, p1, y2.data(), stage);
        return after;
    };
    const std::array<double, 3> none = run(-100), first = run(T - dt), middle = run(T - half);
    CHECK(none[0] < -4 && none[1] < -4 && none[2] < -4, "far from the bump: %.3f, %.3f, %.3f", none[0], none[1], none[2]);
    CHECK(first[0] == 1 && first[1] < 0 && first[2] == 1, "bump at the end of the step: %.3f, %.3f, %.3f", first[0], first[1], first[2]);
    CHECK(middle[0] < -4 && middle[1] == 1 && middle[2] < 0 && middle[2] > none[2] + 3, "bump in its middle: %.3f, %.3f, %.3f",
          middle[0], middle[1], middle[2]);
}

// Data that change over time may exist from t = 0 on only, and a sum of steps rarely ends
// exactly on the horizon.
HJB_TEST(host_loop_time_stays_within_the_horizon) {
    double least = kInf, most = -kInf;
    int not_at_end = 0;
    std::vector<double> v(1), y1(1), y2(1);
    for (int k = 1; k < 2000; ++k) {
        const double T = 0.01 * k, dt = k % 2 ? 0.1 : 100;   // many steps, or one after a first part
        double *pv = v.data(), *p1 = y1.data(), last = 0;
        hjb::detail::march({5, T, dt}, k % 2 ? 0.0 : 0.3 * T, T, pv, p1, y2.data(),
                           [&](int stage, const double*, const double*, double*, const StageNumbers<double>& s) {
            least = std::min({least, s.t_from, s.t_value});
            most = std::max({most, s.t_from - T, s.t_value - T});
            if (stage == 3) last = s.t_value;
        });
        not_at_end += std::fabs(last) > 1e-9;
    }
    double *pv = v.data(), *p1 = y1.data();
    const int steps = hjb::detail::march({1, 1.0, 0.1}, 0.0, 1.0, pv, p1, y2.data(),
                                         [](int, const double*, const double*, double*, const StageNumbers<double>&) {});
    CHECK(steps == 10, "10 steps of 0.1 add up to a little less than 1, and an 11th must not follow: %d", steps);
    CHECK(least == 0 && most == 0 && not_at_end == 0, "times from %.1e to T + %.1e, %d of 1999 solves do not end at t = 0", least, most, not_at_end);
}

// ---- the pieces ----------------------------------------------------------------

// Against a lookup that extends the axis one point at a time, for every length and position.
template <int MEANING>
static void checkValuesBeyondTheEdge() {
    std::mt19937 rng(5);
    std::uniform_real_distribution<double> random(-1, 1);
    int wrong = 0, checked = 0;
    for (int n = 2; n <= 9; ++n) {
        for (const int bdry : {hjb::detail::kLinear, hjb::detail::kPeriodic, hjb::detail::kClamped}) {
            for (int repeat = 0; repeat < 8; ++repeat) {
                const int stride = 1 + repeat % 3, base = repeat;
                std::vector<double> line(n), field(base + n * stride, kNaN);
                for (int i = 0; i < n; ++i) field[base + i * stride] = line[i] = random(rng);
                const auto at = [&](int p) {
                    if (bdry == hjb::detail::kPeriodic) return line[(p + 6 * n) % n];
                    double edge = p < 0 ? line[0] : line[n - 1], slope = edge - (p < 0 ? line[1] : line[n - 2]);
                    if (p >= 0 && p < n) return line[p];
                    if (bdry == hjb::detail::kClamped && MEANING != hjb::detail::kLargest && edge > 0 && slope < 0) slope = 0;
                    if (bdry == hjb::detail::kClamped && MEANING == hjb::detail::kReached && slope < 0) slope = 0;
                    if (bdry == hjb::detail::kClamped && MEANING == hjb::detail::kDanger && edge <= 0 && slope > 0) slope = 0;
                    if (bdry == hjb::detail::kClamped && MEANING == hjb::detail::kLargest && slope > 0) slope = 0;
                    for (int k = p < 0 ? -p : p - (n - 1); k > 0; --k) edge += slope;
                    return edge;
                };
                for (int i = 0; i < n; ++i) {
                    double f[7];
                    hjb::detail::fetch7<double, MEANING>(field.data(), i, n, base, stride, bdry, f);
                    for (int k = -3; k <= 3; ++k, ++checked) {
                        const double other = hjb::detail::fetchB<double, MEANING>(field.data(), i + k, n, base, stride, bdry);
                        wrong += !(std::fabs(f[k + 3] - at(i + k)) < 1e-14 && std::fabs(other - at(i + k)) < 1e-14);
                    }
                }
            }
        }
    }
    CHECK(wrong == 0, "%d of %d values are wrong", wrong, checked);
}

HJB_TEST(host_loop_values_beyond_the_edge) {
    checkValuesBeyondTheEdge<hjb::detail::kReached>();
    checkValuesBeyondTheEdge<hjb::detail::kDanger>();
    checkValuesBeyondTheEdge<hjb::detail::kLargest>();
    checkValuesBeyondTheEdge<hjb::detail::kContinued>();
}

namespace {

struct Wave : SystemDefaults<double, 1> {
    static constexpr bool kTube = false, kConstrained = false;
    double rhs(const GridView<double, 1>&, const Cell<1>&, double, const double dc[1], const double hj[1]) const { return dc[0] + hj[0]; }
    double target(const GridView<double, 1>& g, const Cell<1>& c, double) const { return std::sin(g.coord(0, c.i[0])); }
};

} // namespace

// A periodic wave comes back unchanged after one turn, through the seam.
HJB_TEST(host_loop_periodic_axis) {
    const Grid g = Grid::create(1, {0}, {2 * M_PI}, {80}, {P});
    HostLoop<Wave> loop(g, {}, {5, 2 * M_PI, timeStep(g, {1})});
    loop.advance(2 * M_PI);
    const Errors e = compare(g, loop.values(), [](const double* x) { return std::sin(x[0]); });
    CHECK(e.largest < 2e-4, "largest error after one turn %.1e", e.largest);
}

// Everything moves to the edge at x = 0.1, and beyond it to where Extrapolate continues the
// target x <= 0. ExtrapolateClamped does not make up a target that is not on the grid.
HJB_TEST(host_loop_target_beyond_the_edge) {
    const double time = 0.495;   // no point is on the front
    for (const hjb::BoundaryType edge : {E, C}) {
        const Grid g = Grid::create(1, {0.1}, {1}, {91}, {edge});
        HostLoop<Conveyor<double>> loop(g, {{}, -1}, {5, time, timeStep(g, {1})});
        loop.advance(time);
        const Errors e = compare(g, loop.values(), [&](const double* x) { return edge == E ? x[0] - time : std::max(x[0] - time, 0.1); });
        CHECK(e.largest < 0.01 && e.inside == (edge == E ? 40 : 0), "%s: %d states arrive, largest error of V %.4f",
              edge == E ? "Extrapolate" : "ExtrapolateClamped", e.inside, e.largest);
    }
}

HJB_TEST(host_loop_lower_orders) {
    const Grid g = cube(2, 81, 1.0);
    double mean[3];
    for (int k = 0; k < 3; ++k) {
        const int order = k == 0 ? 1 : k == 1 ? 2 : 5;
        HostLoop<Ball<double, 2>> loop(g, {{}, 0.3}, {order, 0.4, timeStep(g, {1, 1})});
        loop.advance(0.4);
        mean[k] = compare(g, loop.values(), [](const double* x) { return std::max(std::hypot(x[0], x[1]) - 0.4, 0.0) - 0.3; },
                          3 * g.dx[0]).mean / g.dx[0];
    }
    CHECK(mean[0] < 1.0 && mean[1] < 0.1 && mean[2] < 0.01, "error near the front in cells: %.3f, %.4f, %.5f with orders 1, 2, 5",
          mean[0], mean[1], mean[2]);
}

HJB_TEST(host_loop_does_not_depend_on_threads) {
    const Grid g = cube(4, 11, 1.0);
    std::vector<double> first;
    std::vector<double> times;
    bool same = true;
    for (const unsigned threads : {1u, 2u, 3u, 7u, 0u}) {
        HostLoop<Ball<double, 4>> loop(g, {{}, 0.4}, {5, 0.3, timeStep(g, {1, 1, 1, 1})}, threads);
        loop.advance(0.3);
        const std::vector<double> v(loop.values(), loop.values() + g.total_points);
        if (first.empty()) {
            first = v;
            times = loop.arrivals();
        }
        same = same && std::memcmp(v.data(), first.data(), v.size() * sizeof(double)) == 0 &&
               std::memcmp(loop.arrivals().data(), times.data(), v.size() * sizeof(double)) == 0;
    }
    CHECK(same, "the same bits with 1, 2, 3, 7 and all threads");
}

// H is homogeneous, so cutting all data at a height cuts V there and changes nothing below.
HJB_TEST(host_loop_cut_at_a_height) {
    const Grid g = cube(2, 81, 2.0);
    const double height = 5 * g.dx[0];
    HostLoop<Ball<double, 2>> loop(g, {{}, 0.5}, {5, 1.0, timeStep(g, {1, 1}), height});
    const auto exact = [&](double time) {
        return [=](const double* x) { return std::max(-height, std::min(height, std::max(std::hypot(x[0], x[1]) - time, 0.0) - 0.5)); };
    };
    double largest = 0;
    for (int i = 0; i < g.total_points; ++i) largest = std::max(largest, std::fabs(loop.values()[i]));
    CHECK(largest == height, "V starts within +-%.3f: %.3f", height, largest);
    loop.advance(1.0);
    largest = 0;
    for (int i = 0; i < g.total_points; ++i) largest = std::max(largest, std::fabs(loop.values()[i]));
    const Errors e = compare(g, loop.values(), exact(1.0), g.dx[0]);
    CHECK(largest == height, "and stays there: %.3f", largest);
    CHECK(e.mean < 0.02 * g.dx[0] && e.largest < 0.1 * g.dx[0], "error near the front %.4f cells, at most %.3f", e.mean / g.dx[0], e.largest / g.dx[0]);
}

// Beside a steep wall that is not cut, WENO5 undershoots, which shows best in a door three points wide. The
// states behind it then arrive sooner than in a straight line, which nobody can.
HJB_TEST(host_loop_steep_walls) {
    const Grid g = cube(2, 81, 1.0, C);
    const double dx = g.dx[0], time = 2;
    const auto solve = [&](double slope, double height, double wall, int& reached) {
        HostLoop<Door<double>> loop(g, {{{}, 0.2}, slope, 1.2 * dx}, {5, time, timeStep(g, {1, 1}), height, wall});
        loop.advance(time);
        int early = 0;
        reached = 0;
        forEachPoint(g, [&](int i, const double* x) {
            early += loop.arrivals()[i] < std::max(0.0, std::hypot(x[0], x[1] + 0.6) - 0.2) - 2 * dx;
            reached += loop.values()[i] <= 0;
        });
        return early;
    };
    int reached = 0, first = 0;
    int early = solve(10, kInf, kInf, reached);
    CHECK(early > 100, "a wall of slope 10 as it is: %d states arrive too soon", early);
    for (const bool only_wall : {false, true}) {
        for (const double slope : {10.0, 1e3, 1e30}) {
            early = solve(slope, only_wall ? kInf : 5 * dx, only_wall ? 2 * dx : kInf, reached);
            if (slope == 10) first = reached;
            CHECK(early == 0 && std::abs(reached - first) <= 5, "slope %g, %s cut: %d arrive too soon, %d arrive", slope,
                  only_wall ? "only the wall" : "V", early, reached);
        }
    }
}

namespace {

struct Broken : SystemDefaults<double, 1> {
    static constexpr bool kTube = true, kConstrained = true;
    double rate, l, k;
    double rhs(const GridView<double, 1>&, const Cell<1>&, double, const double*, const double*) const { return rate; }
    double target(const GridView<double, 1>&, const Cell<1>&, double) const { return l; }
    double constraint(const GridView<double, 1>&, const Cell<1>&, double) const { return k; }
};
struct Danger : Broken { static constexpr int kMeaning = hjb::detail::kDanger; };

} // namespace

// A cell that failed must not turn into a plausible value, whatever comes after it.
HJB_TEST(host_loop_failures_stay_visible) {
    const auto grid = gridView<double, 1>(Grid::create(1, {0}, {1}, {4}, {E}));
    std::vector<double> src(4, 1.0);
    const Cell<1> c{1, {1}};
    const auto last = [&](double rate, double l, double k, double* arrival = nullptr) {
        std::vector<double> out(4);
        generalStage<5, 3>(grid, Broken{{}, rate, l, k}, c, src.data(), src.data(), out.data(), arrival, StageNumbers<double>{1, 0, 0, 10, 8, 0, 1});
        return out[1];
    };
    const auto middle = [&](double rate, double k) {
        std::vector<double> out(4);
        generalStage<5, 1>(grid, Broken{{}, rate, 0, k}, c, src.data(), src.data(), out.data(), (double*)nullptr, StageNumbers<double>{1, 0, 0, 10, 8, 0, 1});
        return out[1];
    };
    CHECK(last(0, 2, 0) == 1 && last(0, 0.5, 0) == 0.5 && last(0, 0.5, 0.7) == 0.7 && last(100, 50, 0) == 10 && last(0, 0.5, kInf) == 8,
          "target, constraint and cut on good values");
    CHECK(last(-100, 50, -50) == 1 && middle(-100, -50) == 1, "above 0, V does not fall below its neighbours");
    for (const int side : {0, 2, 1, 3}) {   // the smallest value is on either side, in the middle, or there before the step
        std::vector<double> around(4, 1.0), before(4, 1.0), out(4);
        (side == 3 ? before[1] : around[std::size_t(side)]) = 0.5;
        const Broken falls{{}, -100, 50, -50};
        const StageNumbers<double> n{1, 0, 0, 10, 8, 0, 1};
        generalStage<5, 3>(grid, falls, c, around.data(), before.data(), out.data(), (double*)nullptr, n);
        const double fifth = out[1];
        generalStage<2, 2>(grid, falls, c, around.data(), before.data(), out.data(), (double*)nullptr, n);
        const double second = out[1];
        // Stage 1 starts from the values before the step: one array for both.
        double* start = side == 3 ? before.data() : around.data();
        generalStage<1, 1>(grid, falls, c, start, start, out.data(), (double*)nullptr, n);
        CHECK(fifth == 0.5 && second == 0.5 && out[1] == 0.5, "the smallest of them: %g, %g and %g", fifth, second, out[1]);
    }
    Danger danger;
    danger.rate = -100, danger.l = 50, danger.k = -50;
    std::vector<double> out(4);
    generalStage<5, 1>(grid, danger, c, src.data(), src.data(), out.data(), (double*)nullptr, StageNumbers<double>{1, 0, 0, 10, 8, 0, 1});
    CHECK(out[1] == -50, "but a danger may come from between the points");
    src[2] = -3;
    CHECK(last(-100, 50, -50) == -10 && middle(-100, -50) == -50, "unless one of them has arrived");
    src[2] = 1;
    CHECK(std::isnan(last(kNaN, 0, 0)) && std::isinf(last(kInf, 0, 0)) && std::isinf(last(-kInf, 0, 0)), "a rate that is not finite");
    CHECK(std::isnan(last(0, kNaN, 0)) && std::isnan(last(0, 0, kNaN)), "a target or a constraint that is NaN");
    CHECK(std::isnan(middle(kNaN, 0)) && std::isinf(middle(-kInf, 0)) && std::isnan(middle(0, kNaN)) && middle(0, 3) == 3 && middle(0, kInf) == 8,
          "the same in an earlier stage");
    CHECK(middle(100, 0) == 101, "the target and the cut of V wait for the end of the step");
    CHECK(last(0, kInf, -kInf) == 1, "infinite where there is no target and no constraint");
    std::vector<double> arrival(4, kInf);
    last(kNaN, 0, 0, arrival.data());
    last(-kInf, 0, 0, arrival.data());
    CHECK(std::isinf(arrival[1]), "a failed cell has not arrived");
    const auto start = hjb::detail::startNumbers<double>({5, 1, 1, 10, 8});
    CHECK(std::isnan(startValue(grid, Broken{{}, 0, kNaN, 0}, c, start)) && std::isnan(startValue(grid, Broken{{}, 0, 0, kNaN}, c, start)),
          "at the start");
}

HJB_TEST(host_loop_wants_a_grid_that_fits) {
    CHECK(rejects([] { HostLoop<Ball<double, 3>> loop(square(5), {{}, 0.4}, {5, 1.0, 0.1}); }, "needs a grid"), "a 2D grid for three states");
    // In FP32 the coordinates round to steps of 0.5 at 5e6.
    const Grid far = Grid::create(2, {0, 5e6}, {10, 5e6 + 10}, {101, 101}, {C, C});
    CHECK(rejects([&] { HostLoop<Ball<float, 2>> loop(far, {{}, 1}, {5, 1.0, 0.1}); }, "dimension 1 of the grid has coordinates up to"),
          "coordinates that FP32 cannot tell apart");
    for (const double end : {-1.0, 1.0}) {
        const Grid fine = Grid::create(1, {std::min(end, 0.0)}, {std::max(end, 0.0)}, {300001}, {C});
        CHECK(rejects([&] { hjb::detail::checkCoordinates<float>(fine); }, "dimension 0"), "300001 points from 0 to %g", end);
    }
    HostLoop<Ball<double, 2>> loop(far, {{}, 1}, {5, 1.0, 0.1});
    HostLoop<Ball<float, 2>> close(Grid::create(2, {0, 5e3}, {10, 5e3 + 10}, {101, 101}, {C, C}), {{}, 1}, {5, 1.0, 0.1});
    CHECK(true, "the same in FP64, and closer by in FP32");
}

// Any of these would come back as a plausible V, or never.
HJB_TEST(host_loop_rejects_a_wrong_schedule) {
    const auto solve = [](Schedule s, std::vector<double> to) {
        return [=] {
            HostLoop<Ball<double, 2>> loop(square(5), {{}, 0.4}, s);
            for (double t : to) loop.advance(t);
        };
    };
    CHECK(rejects(solve({3, 1.0, 0.1}, {1.0}), "the order of a solve"), "order 3");
    CHECK(rejects(solve({5, 1.0, 0.1}, {1.5}), "at most the horizon"), "beyond the horizon");
    CHECK(rejects(solve({5, 1.0, 0.1}, {0.6, 0.3}), "a later time"), "backwards");
    CHECK(rejects(solve({5, 1.0, 0.1}, {kNaN}), "a later time"), "to NaN");
    for (double dt : {0.0, -0.1, kNaN}) CHECK(rejects(solve({5, 1.0, dt}, {1.0}), "must be positive"), "a time step of %g", dt);
    for (double height : {0.0, -0.1, kNaN})
        CHECK(rejects(solve({5, 1.0, 0.1, height}, {1.0}), "above 0") && rejects(solve({5, 1.0, 0.1, 1, height}, {1.0}), "above 0"),
              "V or the constraint cut at %g", height);
}
