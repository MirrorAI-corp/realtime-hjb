// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Mirror AI, Corp.

// Times the problems of docs/performance.md on your GPU.
//
//   cmake -S . -B build -DHJB_BUILD_BENCHMARKS=ON && cmake --build build
//   ./build/benchmarks/hjb_benchmark              all problems, one to two minutes
//   ./build/benchmarks/hjb_benchmark FP32         names that contain "FP32"
//   ./build/benchmarks/hjb_benchmark Air3D 50     50 repeats of each
//
// One repeat is one call of the solver, from host arrays to host arrays, over
// the whole horizon. It includes the argument checks and the copies to and from
// the GPU. Two calls before the first repeat are not timed: they load the
// kernels and bring the GPU to its working clock. TTR is off, as in the tables,
// but a Solver always computes the arrival times of a reach problem.
// Without a repeat count, a problem runs 20 times, or fewer if that takes more
// than 10 seconds, but at least 5 times.
//
// "formulas" are the same problems, and larger ones, as an hjb::Model that an
// hjb::Solver solves. The last column is the time to set up a problem once: the
// grid, the arrays and, for formulas, generating and compiling the kernels.

#include <hjb/hjb.hpp>

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <functional>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

using namespace hjb;

namespace {

constexpr BoundaryType E = BoundaryType::Extrapolate, P = BoundaryType::Periodic;

/// One solve. Returns V at the end, with whatever holds it.
using Solve = std::function<std::shared_ptr<const ArrayND>()>;

/// A documented problem. setup() allocates its arrays and returns the solve.
struct Benchmark {
    std::string name;
    std::string grid;
    Precision precision;
    std::function<Solve()> setup;
};

template <typename Fn>
Solve solveWith(Fn solve) {
    return [solve] {
        const auto result = std::make_shared<const SolveResult>(solve());
        return std::shared_ptr<const ArrayND>(result, &result->final_data);
    };
}

SolveOptions options(double tMax, Precision precision) {
    SolveOptions o;
    o.accuracy = AccuracyLevel::VeryHigh;
    o.precision = precision;
    o.tMax = tMax;
    o.computeTTR = false;
    return o;
}

/// Disk of radius 5 in the relative position, both vehicles at speed 5 with a
/// turn rate of up to 1, horizon 2.
Benchmark air3d(int n, Precision precision) {
    return {"Air3D", std::to_string(n) + "^3", precision, [=] {
        const Grid g = Grid::create(3, {-20, -20, 0}, {20, 20, 2 * M_PI}, {n, n, n}, {E, E, P});
        const ArrayND v0 = shapeCylinder(g, {false, false, true}, {0, 0, 0}, 5.0);
        const SolveOptions o = options(2.0, precision);
        return solveWith([=] { return gpu::solveGPU_Air3D(g, v0, o, 5.0, 5.0, 1.0); });
    }};
}

/// Capture radius 0.2, speeds 1 and 0.7, horizon 0.8, no walls.
Benchmark pursuitEvasion(int n, Precision precision) {
    return {"Pursuit-evasion 4D", std::to_string(n) + "^4", precision, [=] {
        const Grid g = Grid::create(4, {-1, -1, -1, -1}, {1, 1, 1, 1}, {n, n, n, n}, {E, E, E, E});
        ArrayND v0(g);
        for (int i = 0; i < g.total_points; ++i)
            v0[i] = std::hypot(g.xs[0][i] - g.xs[2][i], g.xs[1][i] - g.xs[3][i]) - 0.2;
        const SolveOptions o = options(0.8, precision);
        return solveWith([=] { return gpu::solveGPU_PursuitEvasion4D(g, v0, o, 1.0, 0.7); });
    }};
}

const char* const kFlat = "200^2";
Grid plane(int n = 200) { return Grid::create(2, {-1, -1}, {1, 1}, {n, n}, {E, E}); }

/// Wind (0.4, 0), a_max 1, b_max 0.25, horizon 1.5.
Benchmark constantWind(Precision precision) {
    return {"Drifter, constant wind", kFlat, precision, [=] {
        const Grid g = plane();
        const ArrayND v0 = shapeSphere(g, {0, 0}, 0.1);
        ArrayND wx(g), wy(g);
        wx.fill(0.4);
        const SolveOptions o = options(1.5, precision);
        return solveWith([=] { return gpu::solveGPU_Drifter(g, v0, o, wx, wy, 1.0, 0.25); });
    }};
}

/// A channel flow along x plus an eddy.
void flow(const Grid& g, ArrayND& wx, ArrayND& wy) {
    for (int i = 0; i < g.total_points; ++i) {
        const double x = g.xs[0][i], y = g.xs[1][i];
        const double channel = 0.5 * std::max(0.0, 1.0 - (y / 0.8) * (y / 0.8));
        const double ex = (x - 0.4) / 0.35, ey = (y - 0.3) / 0.35;
        const double eddy = 0.35 * std::exp(-(ex * ex + ey * ey));
        wx[i] = channel - eddy * ey;
        wy[i] = eddy * ex;
    }
}

/// In flow(), a_max 0.6, b_max 0.1, horizon 4.
Benchmark varyingWind(Precision precision) {
    return {"Drifter, varying wind", kFlat, precision, [=] {
        const Grid g = plane();
        const ArrayND v0 = shapeSphere(g, {-0.7, -0.5}, 0.1);
        ArrayND wx(g), wy(g);
        flow(g, wx, wy);
        const SolveOptions o = options(4.0, precision);
        return solveWith([=] { return gpu::solveGPU_Drifter(g, v0, o, wx, wy, 0.6, 0.1); });
    }};
}

/// The same with the default accuracy of SolveOptions, on a finer grid and for a longer time.
Benchmark firstOrder() {
    return {"Drifter, first order", "400^2", Precision::FP32, [] {
        const Grid g = plane(400);
        const ArrayND v0 = shapeSphere(g, {-0.7, -0.5}, 0.1);
        ArrayND wx(g), wy(g);
        flow(g, wx, wy);
        SolveOptions o = options(12.0, Precision::FP32);
        o.accuracy = AccuracyLevel::Low;
        return solveWith([=] { return gpu::solveGPU_Drifter(g, v0, o, wx, wy, 0.6, 0.1); });
    }};
}

/// Disk of radius 0.1, input bound 1. These two solvers have no FP32 version.
Benchmark holonomic() {
    return {"Holonomic", kFlat, Precision::FP64, [] {
        const Grid g = plane();
        const ArrayND v0 = shapeSphere(g, {0, 0}, 0.1);
        const SolveOptions o = options(1.0, Precision::FP64);
        return solveWith([=] { return gpu::solveGPU_HolonomicL2(g, v0, o, 1.0); });
    }};
}
Benchmark doubleIntegrator() {
    return {"Double integrator", kFlat, Precision::FP64, [] {
        const Grid g = plane();
        const ArrayND v0 = shapeSphere(g, {0, 0}, 0.1);
        const SolveOptions o = options(2.0, Precision::FP64);
        return solveWith([=] { return gpu::solveGPU_DoubleIntegrator2D(g, v0, o, 1.0); });
    }};
}

// ---- the same as formulas, and problems that have no function of their own ----------

Benchmark formulas(const std::string& name, const std::string& points, Precision precision, const Problem& problem,
                   const Grid& grid, double horizon) {
    return {name + ", formulas", points, precision, [=] {
        SolverOptions o;
        o.precision = precision;
        const auto solver = std::make_shared<Solver>(problem, grid, o);
        return [=] {
            const auto answer = solver->solve(horizon);
            return std::shared_ptr<const ArrayND>(answer, &answer->values());
        };
    }};
}

Benchmark air3dFormulas(int n, Precision precision) {
    Model m;
    const Expr x = m.state("x"), y = m.state("y"), psi = m.angle("psi");
    const Expr e = m.control("evader turn", Interval{-1, 1}), p = m.disturbance("pursuer turn", Interval{-1, 1});
    m.rate(x, -5 + 5 * cos(psi) + e * y);
    m.rate(y, 5 * sin(psi) - e * x);
    m.rate(psi, p - e);
    const Grid g = Grid::create(3, {-20, -20, 0}, {20, 20, 2 * M_PI}, {n, n, n}, {E, E, P});
    return formulas("Air3D", std::to_string(n) + "^3", precision, avoid(m, hypot(x, y) - 5), g, 2.0);
}

Benchmark varyingWindFormulas(Precision precision) {
    const Grid g = plane();
    ArrayND wx(g), wy(g);
    flow(g, wx, wy);
    const std::vector<Field::Axis> axes = {{-1, 1, 200}, {-1, 1, 200}};
    const Field fx("flow x", axes, wx.hostVec()), fy("flow y", axes, wy.hostVec());
    Model m;
    const Expr x = m.state("x"), y = m.state("y");
    const auto u = m.control("u", Ball{2, 0.6}), d = m.disturbance("d", Ball{2, 0.1});
    m.rate(x, fx({x, y}) + u[0] + d[0]);
    m.rate(y, fy({x, y}) + u[1] + d[1]);
    return formulas("Drifter, varying wind", kFlat, precision, reach(m, hypot(x + 0.7, y + 0.5) - 0.1), g, 4.0);
}

Benchmark pursuitFormulas(int n, Precision precision) {
    Model m;
    const Expr x = m.state("x"), y = m.state("y"), ox = m.state("ox"), oy = m.state("oy");
    const auto u = m.control("u", Ball{2, 1.0}), d = m.disturbance("d", Ball{2, 0.7});
    m.rate(x, u[0]);
    m.rate(y, u[1]);
    m.rate(ox, d[0]);
    m.rate(oy, d[1]);
    const Grid g = Grid::create(4, {-1, -1, -1, -1}, {1, 1, 1, 1}, {n, n, n, n}, {E, E, E, E});
    return formulas("Pursuit-evasion 4D", std::to_string(n) + "^4", precision, reach(m, hypot(x - ox, y - oy) - 0.2), g, 0.8);
}

/// Position, heading, speed and steering angle of a car with a wheelbase of 2.5, in a
/// wind of up to 0.2.
Benchmark car(int n, Precision precision) {
    Model m;
    const Expr x = m.state("x"), y = m.state("y"), heading = m.angle("heading"), v = m.state("v"), steer = m.state("steer");
    const auto wind = m.disturbance("wind", Ball{2, 0.2});
    m.rate(x, v * cos(heading) + wind[0]);
    m.rate(y, v * sin(heading) + wind[1]);
    m.rate(heading, v * tan(steer) / 2.5);
    m.rate(v, m.control("acceleration", Interval{-3, 3}));
    m.rate(steer, m.control("steering", Interval{-0.7, 0.7}));
    const Grid g = gridFor(m, {{-10, 10, n}, {-10, 10, n}, {0, 2 * M_PI, n}, {0, 6, n}, {-0.6, 0.6, n}});
    return formulas("Car, 5 states", std::to_string(n) + "^5", precision, reach(m, hypot(x, y) - 2.03), g, 1.0);
}

/// A flying body with one thrust that it tilts, which must not touch the floor.
Benchmark hover(int n, Precision precision) {
    Model m;
    const Expr x = m.state("x"), vx = m.state("vx"), z = m.state("z"), vz = m.state("vz"), tilt = m.angle("tilt"), spin = m.state("spin");
    const Expr thrust = m.control("thrust", Interval{0, 20});
    const auto gust = m.disturbance("gust", Ball{2, 0.5});
    m.rate(x, vx);
    m.rate(vx, thrust * sin(tilt) + gust[0]);
    m.rate(z, vz);
    m.rate(vz, thrust * cos(tilt) - 9.81 + gust[1]);
    m.rate(tilt, spin);
    m.rate(spin, m.control("torque", Interval{-15, 15}));
    const Grid g = gridFor(m, {{-3, 3, n}, {-3, 3, n}, {-1, 5, n}, {-4, 4, n}, {-M_PI, M_PI, n}, {-6, 6, n}});
    return formulas("Hover, 6 states", std::to_string(n) + "^6", precision, avoid(m, z), g, 0.3);
}

double milliseconds(const std::function<void()>& run) {
    const auto start = std::chrono::steady_clock::now();
    run();
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
}

/// Frees the result after the clock stops.
double timeOf(const Solve& solve) {
    std::shared_ptr<const ArrayND> result;
    return milliseconds([&] { result = solve(); });
}

void printHeader() {
    cudaDeviceProp device{};
    int id = 0, runtime = 0;
    if (cudaGetDevice(&id) != cudaSuccess || cudaGetDeviceProperties(&device, id) != cudaSuccess)
        throw std::runtime_error("no usable GPU");
    cudaRuntimeGetVersion(&runtime);
    std::printf("RealtimeHJB %s, %s, CUDA %d.%d\n", HJB_VERSION_STRING, device.name, runtime / 1000, runtime / 10 % 100);
    std::printf("%-33s %-6s %-9s %7s %10s %10s %14s %10s\n", "problem", "grid", "precision", "repeats", "min ms",
                "median ms", "cells V <= 0", "set-up ms");
}

void run(const Benchmark& b, int repeats) {
    Solve solve;
    const double setup = milliseconds([&] { solve = b.setup(); });
    const std::shared_ptr<const ArrayND> result = solve();
    int inside = 0;
    for (double v : result->hostVec()) inside += v <= 0;
    const double estimate = timeOf(solve);
    if (repeats == 0) repeats = std::max(5, int(std::min(20.0, 10000.0 / estimate)));

    std::vector<double> t(repeats);
    for (double& ms : t) ms = timeOf(solve);
    std::sort(t.begin(), t.end());
    const double median = 0.5 * (t[(repeats - 1) / 2] + t[repeats / 2]);
    std::printf("%-33s %-6s %-9s %7d %10.2f %10.2f %14d %10.0f\n", b.name.c_str(), b.grid.c_str(),
                b.precision == Precision::FP32 ? "FP32" : "FP64", repeats, t[0], median, inside, setup);
    std::fflush(stdout);
}

} // namespace

int main(int argc, char** argv) {
    const std::string filter = argc > 1 ? argv[1] : "";
    const int repeats = argc > 2 ? std::atoi(argv[2]) : 0;
    if (argc > 3 || (argc > 2 && repeats < 1) || filter == "--help" || filter == "-h") {
        std::printf("Usage: hjb_benchmark [part of a name, a grid or a precision] [repeats]\n");
        return filter == "--help" || filter == "-h" ? 0 : 1;
    }
    const Precision F32 = Precision::FP32, F64 = Precision::FP64;
    const std::vector<Benchmark> all = {
        air3d(41, F32), air3d(51, F32), air3d(101, F32),
        constantWind(F32), varyingWind(F32), firstOrder(),
        pursuitEvasion(31, F32), pursuitEvasion(51, F32),
        holonomic(), doubleIntegrator(),
        constantWind(F64), varyingWind(F64),
        air3d(101, F64), pursuitEvasion(51, F64),
        air3dFormulas(41, F32), air3dFormulas(51, F32), air3dFormulas(101, F32),
        varyingWindFormulas(F32),
        pursuitFormulas(31, F32), pursuitFormulas(51, F32),
        car(21, F32), hover(15, F32),
    };
    try {
        printHeader();
        int matches = 0;
        for (const Benchmark& b : all) {
            const std::string text = b.name + " " + b.grid + (b.precision == F32 ? " FP32" : " FP64");
            if (text.find(filter) == std::string::npos) continue;
            ++matches;
            run(b, repeats);
        }
        if (matches == 0) throw std::runtime_error("no problem matches \"" + filter + "\"");
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
    return 0;
}
