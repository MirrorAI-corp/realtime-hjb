// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Mirror AI, Corp.

// The general solver's kernels against the host loop, which test_host_loop.cpp compares
// with closed forms, in 1 to 6 dimensions.

#include "general_gpu.cuh"
#include "harness.hpp"
#include "systems.hpp"

#include "detail/host_loop.hpp"

#include <array>
#include <cmath>
#include <vector>

using namespace test;
using hjb::Grid;
using hjb::detail::Cell;
using hjb::detail::GridView;
using hjb::detail::gridView;
using hjb::detail::HostLoop;
using hjb::detail::Schedule;

namespace {

Grid box(int dim, const std::array<int, hjb::kMaxDim>& n, double half, hjb::BoundaryType last = E) {
    std::array<double, hjb::kMaxDim> lo, hi;
    std::array<hjb::BoundaryType, hjb::kMaxDim> bdry;
    lo.fill(-half);
    hi.fill(half);
    bdry.fill(E);
    bdry[dim - 1] = last;
    return Grid::create(dim, lo, hi, n, bdry);
}

/// Counts the threads that come to each cell, and those with a wrong index.
template <typename T, int D>
__global__ void visit_kernel(GridView<T, D> g, int* visits, int* wrong) {
    Cell<D> c;
    if (!hjb::detail::threadCell(g, c)) return;
    int idx = 0;
    bool inside = true;
    for (int d = 0; d < D; ++d) {
        idx = idx * g.N[d] + c.i[d];
        inside = inside && c.i[d] >= 0 && c.i[d] < g.N[d];
    }
    if (idx != c.idx || !inside) atomicAdd(wrong, 1);
    else atomicAdd(&visits[idx], 1);
}

template <typename T, int D>
void visitAll(const std::array<int, hjb::kMaxDim>& n) {
    const GridView<T, D> g = gridView<T, D>(box(D, n, 1.0));
    hjb::gpu::Session s;
    std::vector<int> visits(g.cells, 0), wrong(1, 0);
    int *v = s.uploadRaw(visits.data(), visits.size()), *w = s.uploadRaw(wrong.data(), 1);
    const hjb::detail::LaunchShape shape = hjb::detail::launchShape(g);
    visit_kernel<T, D><<<shape.blocks, shape.block, 0, s.stream()>>>(g, v, w);
    s.launched("visit_kernel");
    s.downloadRaw(visits.data(), v, visits.size());
    s.downloadRaw(wrong.data(), w, 1);
    int once = 0;
    for (int count : visits) once += count == 1;
    CHECK(once == g.cells && wrong[0] == 0, "%dD, %s, blocks of %d x %d x %d: %d of %d cells visited once, %d threads lost", D,
          sizeof(T) == 4 ? "FP32" : "FP64", int(shape.block.x), int(shape.block.y), int(shape.block.z), once, g.cells, wrong[0]);
}

/// Solves with the kernels in both precisions and on the host.
template <template <typename> class System>
void agree(const char* name, const Grid& g, const System<double>& in_double, const System<float>& in_float, const Schedule& s,
           double tolerance = 1e-11) {
    HostLoop<System<double>> host(g, in_double, s);
    host.advance(s.horizon);
    GpuLoop<System<double>, double> fp64(g, in_double, s);
    GpuLoop<System<float>, float> fp32(g, in_float, s);
    GpuLoop<System<float>, double> mixed(g, in_float, s);   // arrival times in FP64
    const int steps = fp64.advance(s.horizon);
    fp32.advance(s.horizon);
    mixed.advance(s.horizon);
    const std::vector<double> v64 = fp64.values(), v32 = fp32.values(), t64 = fp64.arrivals(), t32 = fp32.arrivals(), tm = mixed.arrivals();
    double range = 0, e64 = 0, e32 = 0, et = 0, etf = 0;
    int reached = 0;
    for (int i = 0; i < g.total_points; ++i) {
        const double v = host.values()[i], t = host.arrivals()[i];
        range = std::max(range, std::fabs(v));
        e64 = std::max(e64, std::fabs(v64[i] - v));
        e32 = std::max(e32, std::fabs(v32[i] - v));
        // At a front that only grazes a cell, round-off decides whether and when it arrives.
        if (!std::isinf(t) && std::fabs(v) > 1e-3 * range) {
            ++reached;
            et = std::max(et, std::fabs(t64[i] - t));
            etf = std::max(etf, std::max(std::fabs(t32[i] - t), std::fabs(tm[i] - t)));
        }
    }
    CHECK(e64 <= tolerance * range && et <= 1e-9 * s.horizon, "%s, FP64: V differs by %.1e of its range, %d arrival times by %.1e", name, e64 / range,
          reached, et);
    CHECK(e32 <= 2e-4 * range && etf <= 2e-2 * s.horizon, "%s, FP32: V differs by %.1e of its range, arrival times by %.1e", name, e32 / range, etf);
    CHECK(steps == host.steps(), "    %d steps, %d on the host", steps, host.steps());
}

template <typename T> using Ball1 = Ball<T, 1>;
template <typename T> using Ball2 = Ball<T, 2>;
template <typename T> using Ball3 = Ball<T, 3>;
template <typename T> using Ball4 = Ball<T, 4>;
template <typename T> using Ball5 = Ball<T, 5>;
template <typename T> using Ball6 = Ball<T, 6>;

double ballStep(const Grid& g) {
    double sum = 0;
    for (int d = 0; d < g.dim; ++d) sum += 1 / g.dx[d];
    return 0.75 / sum;
}

/// A ball that goes wrong at one point after the start, at t = 1: the rate, the target
/// or the constraint is NaN, or the rate is infinite.
template <typename T>
struct Faulty : Ball<T, 2> {
    static constexpr bool kConstrained = true;
    int part, at;
    HJB_HD T fault(const Cell<2>& c, int which, T value) const { return part == which && c.idx == at ? value : T(0); }
    HJB_HD T rhs(const GridView<T, 2>& g, const Cell<2>& c, T t, const T dc[2], const T hj[2]) const {
        return Ball<T, 2>::rhs(g, c, t, dc, hj) + fault(c, 0, T(NAN)) + fault(c, 3, T(INFINITY)) +
               fault(c, 4, -T(INFINITY));
    }
    HJB_HD T target(const GridView<T, 2>& g, const Cell<2>& c, T t) const { return Ball<T, 2>::target(g, c, t) + (t < T(1) ? fault(c, 1, T(NAN)) : T(0)); }
    HJB_HD T constraint(const GridView<T, 2>&, const Cell<2>& c, T t) const { return T(-100) + (t < T(1) ? fault(c, 2, T(NAN)) : T(0)); }
};

template <typename T>
int failedPoints(int part) {
    const Grid g = square(21);
    // With V cut at 5, for a cut can hide NaN too.
    GpuLoop<Faulty<T>> loop(g, {{{}, T(0.3)}, part, 200}, {1, 1.0, 0.01, 5});
    loop.advance(0.01);
    int bad = 0;
    for (double v : loop.values()) bad += !std::isfinite(v);
    return bad;
}

} // namespace

HJB_TEST(kernel_threads_cover_every_cell) {
    visitAll<float, 1>({1000});
    visitAll<double, 1>({3});
    visitAll<float, 2>({33, 50});
    visitAll<double, 2>({33, 50});
    visitAll<float, 3>({40, 40, 40});
    visitAll<float, 3>({39, 38, 47});
    visitAll<float, 3>({5, 7, 9});
    visitAll<double, 3>({5, 7, 9});
    visitAll<float, 4>({7, 6, 5, 9});
    visitAll<float, 5>({7, 2, 5, 9, 4});
    visitAll<double, 5>({2, 3, 4, 5, 6});
    visitAll<float, 6>({3, 2, 7, 4, 5, 6});
    visitAll<double, 6>({6, 5, 4, 3, 2, 7});
}

HJB_TEST(kernel_agrees_with_host_loop_in_1d_to_6d) {
    Grid g = box(1, {101}, 1);
    agree<Ball1>("1D", g, {{}, 0.4}, {{}, 0.4f}, {5, 0.4, ballStep(g)});
    g = box(2, {51, 40}, 1);
    agree<Ball2>("2D", g, {{}, 0.4}, {{}, 0.4f}, {5, 0.4, ballStep(g)});
    agree<Ball2>("2D, order 2", g, {{}, 0.4}, {{}, 0.4f}, {2, 0.4, ballStep(g)});
    agree<Ball2>("2D, order 1", g, {{}, 0.4}, {{}, 0.4f}, {1, 0.4, ballStep(g)});
    g = box(3, {21, 24, 31}, 1);
    agree<Ball3>("3D", g, {{}, 0.4}, {{}, 0.4f}, {5, 0.4, ballStep(g)});
    g = box(4, {11, 14, 12, 13}, 1);
    agree<Ball4>("4D", g, {{}, 0.4}, {{}, 0.4f}, {5, 0.3, ballStep(g), 0.5});
    g = box(5, {8, 7, 10, 9, 11}, 1);
    agree<Ball5>("5D", g, {{}, 0.4}, {{}, 0.4f}, {5, 0.3, ballStep(g)});
    g = box(6, {7, 8, 9, 6, 7, 8}, 1);
    agree<Ball6>("6D", g, {{}, 0.4}, {{}, 0.4f}, {5, 0.3, ballStep(g)});
}

HJB_TEST(kernel_agrees_with_host_loop_on_other_systems) {
    const Grid sky = Grid::create(3, {-20, -20, 0}, {20, 20, 2 * M_PI}, {31, 30, 32}, {E, E, P});
    agree<TwoVehicles>("two vehicles", sky, {}, {}, {5, 1.0, 0.012});
    const Grid road = Grid::create(2, {-200, 0}, {200, 36}, {41, 37}, {E, C});
    agree<SpeedLimit>("speed limit", road, {{}, 6, 36, 1, true}, {{}, 6, 36, 1, true}, {5, 4.0, 0.07});
    const Grid room = box(2, {81, 81}, 1);
    agree<Door>("steep wall", room, {{{}, 0.2}, 1e3, 0.03}, {{{}, 0.2f}, 1e3f, 0.03f}, {5, 2.0, ballStep(room), 0.125, 0.05});
    // Behind a front that passes, V is flat and H = -|p| has its kink. There the scheme lets
    // round-off grow to about 1e-5, on the CPU as well between two compiler settings.
    const Grid line = Grid::create(1, {-8}, {4}, {601}, {E});
    agree<SwitchingWind>("switching wind", line, {}, {}, {5, 2.0, 0.003}, 1e-5);
    agree<MovingTarget>("moving target", line, {}, {}, {5, 2.0, 0.015}, 1e-5);
    agree<MovingWall>("moving wall", line, {}, {}, {5, 2.5, 0.015}, 1e-5);
}

// The same steps without a target in between are those of the solver written by hand.
HJB_TEST(kernel_agrees_with_solveGPU_Air3D) {
    const Grid g = Grid::create(3, {-20, -20, 0}, {20, 20, 2 * M_PI}, {41, 41, 41}, {E, E, P});
    const hjb::ArrayND v0 = hjb::shapeCylinder(g, {false, false, true}, {0, 0, 0}, 5.0);
    double speed = 0;
    for (int k = 0; k < g.N[2]; ++k) {
        const double psi = g.coord(2, k);
        speed = std::max(speed, (std::fabs(-5 + 5 * std::cos(psi)) + 5 * std::fabs(std::sin(psi)) + 40) / g.dx[0] + 2 / g.dx[2]);
    }
    hjb::SolveOptions o = options(1.0);
    o.restrictUpdate = false;
    const hjb::SolveResult by_hand = hjb::gpu::solveGPU_Air3D(g, v0, o, 5, 5, 1);
    GpuLoop<AtTheEnd<TwoVehicles<double>>> loop(g, {}, {5, 1.0, 0.75 / speed});
    loop.advance(1.0);
    const std::vector<double> v = loop.values();
    double worst = 0;
    for (int i = 0; i < g.total_points; ++i) worst = std::max(worst, std::fabs(v[i] - by_hand.final_data[i]));
    CHECK(worst < 1e-10, "largest difference %.1e", worst);
}

// The driver of the solvers written by hand gives rhs() the same time. If it did not, the
// wind would never stop, and only x < -8 would arrive.
HJB_TEST(kernel_time_loop_passes_the_time) {
    const Grid g = Grid::create(1, {-8}, {4}, {601}, {E});
    const double time = 2, dt = 0.0037;
    const SwitchingWind<double> wind{};
    GpuLoop<SwitchingWind<double>> loop(g, wind, {5, time, dt});
    loop.advance(time);
    hjb::SolveOptions o = options(time);
    o.restrictUpdate = false;
    std::vector<double> target(g.total_points);
    for (int i = 0; i < g.total_points; ++i) target[i] = std::fabs(g.coord(0, i)) - 0.5;
    hjb::gpu::Session s;
    double* v = s.upload<double>(target.data(), target.size());
    const double *l = s.upload<double>(target.data(), target.size()), *none = nullptr;
    double *y1 = s.alloc<double>(target.size()), *y2 = s.alloc<double>(target.size()), *no_ttr = nullptr;
    hjb::gpu::timeLoop(s, gridView<double, 1>(g), wind, 5, o, dt, v, y1, y2, none, l, no_ttr, false, [](double, double) {});
    std::vector<double> by_hand;
    s.downloadValue<double>(by_hand, v, target.size());
    const std::vector<double> general = loop.values();
    double worst = 0;
    for (int i = 0; i < g.total_points; ++i) worst = std::max(worst, std::fabs(by_hand[i] - general[i]));
    CHECK(worst < 1e-4, "largest difference %.1e", worst);
}

// The kernels are compiled with --use_fast_math, under which NaN must still get through.
HJB_TEST(kernel_failures_stay_visible) {
    CHECK(failedPoints<float>(-1) == 0 && failedPoints<double>(-1) == 0, "nothing fails without a fault");
    const char* fault[5] = {"a rate of NaN", "a target of NaN", "a constraint of NaN", "a rate of +infinity", "a rate of -infinity"};
    for (int k = 0; k < 5; ++k)
        CHECK(failedPoints<float>(k) == 1 && failedPoints<double>(k) == 1, "%s: %d point in FP32, %d in FP64", fault[k],
              failedPoints<float>(k), failedPoints<double>(k));
}
