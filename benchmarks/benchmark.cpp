// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Mirror AI, Corp.

// Times the problems of docs/performance.md on your GPU.
//
//   cmake -S . -B build -DHJB_BUILD_BENCHMARKS=ON && cmake --build build
//   ./build/benchmarks/hjb_benchmark              all problems, about a minute
//   ./build/benchmarks/hjb_benchmark FP32         names that contain "FP32"
//   ./build/benchmarks/hjb_benchmark Air3D 50     50 repeats of each
//
// One repeat is one call of the solver, from host arrays to host arrays, over
// the whole horizon. It includes the argument checks and the copies to and from
// the GPU. Two calls before the first repeat are not timed: they load the
// kernels and bring the GPU to its working clock. TTR is off, as in the tables.
// Without a repeat count, a problem runs 20 times, or fewer if that takes more
// than 10 seconds, but at least 5 times.

#include <hjb/hjb.hpp>

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <functional>
#include <stdexcept>
#include <string>
#include <vector>

using namespace hjb;

namespace {

constexpr BoundaryType E = BoundaryType::Extrapolate, P = BoundaryType::Periodic;

/// A documented problem. setup() allocates its arrays and returns the solve.
struct Benchmark {
    std::string name;
    std::string grid;
    Precision precision;
    std::function<std::function<SolveResult()>()> setup;
};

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
        return [=] { return gpu::solveGPU_Air3D(g, v0, o, 5.0, 5.0, 1.0); };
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
        return [=] { return gpu::solveGPU_PursuitEvasion4D(g, v0, o, 1.0, 0.7); };
    }};
}

const char* const kFlat = "200^2";
Grid plane() { return Grid::create(2, {-1, -1}, {1, 1}, {200, 200}, {E, E}); }

/// Wind (0.4, 0), a_max 1, b_max 0.25, horizon 1.5.
Benchmark constantWind(Precision precision) {
    return {"Drifter, constant wind", kFlat, precision, [=] {
        const Grid g = plane();
        const ArrayND v0 = shapeSphere(g, {0, 0}, 0.1);
        ArrayND wx(g), wy(g);
        wx.fill(0.4);
        const SolveOptions o = options(1.5, precision);
        return [=] { return gpu::solveGPU_Drifter(g, v0, o, wx, wy, 1.0, 0.25); };
    }};
}

/// A channel flow along x plus an eddy, a_max 0.6, b_max 0.1, horizon 4.
Benchmark varyingWind(Precision precision) {
    return {"Drifter, varying wind", kFlat, precision, [=] {
        const Grid g = plane();
        const ArrayND v0 = shapeSphere(g, {-0.7, -0.5}, 0.1);
        ArrayND wx(g), wy(g);
        for (int i = 0; i < g.total_points; ++i) {
            const double x = g.xs[0][i], y = g.xs[1][i];
            const double channel = 0.5 * std::max(0.0, 1.0 - (y / 0.8) * (y / 0.8));
            const double ex = (x - 0.4) / 0.35, ey = (y - 0.3) / 0.35;
            const double eddy = 0.35 * std::exp(-(ex * ex + ey * ey));
            wx[i] = channel - eddy * ey;
            wy[i] = eddy * ex;
        }
        const SolveOptions o = options(4.0, precision);
        return [=] { return gpu::solveGPU_Drifter(g, v0, o, wx, wy, 0.6, 0.1); };
    }};
}

/// Disk of radius 0.1, input bound 1. These two solvers have no FP32 version.
Benchmark holonomic() {
    return {"Holonomic", kFlat, Precision::FP64, [] {
        const Grid g = plane();
        const ArrayND v0 = shapeSphere(g, {0, 0}, 0.1);
        const SolveOptions o = options(1.0, Precision::FP64);
        return [=] { return gpu::solveGPU_HolonomicL2(g, v0, o, 1.0); };
    }};
}
Benchmark doubleIntegrator() {
    return {"Double integrator", kFlat, Precision::FP64, [] {
        const Grid g = plane();
        const ArrayND v0 = shapeSphere(g, {0, 0}, 0.1);
        const SolveOptions o = options(2.0, Precision::FP64);
        return [=] { return gpu::solveGPU_DoubleIntegrator2D(g, v0, o, 1.0); };
    }};
}

double milliseconds(const std::function<SolveResult()>& solve) {
    const auto start = std::chrono::steady_clock::now();
    const SolveResult result = solve();   // freed after the clock stops
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
}

void printHeader() {
    cudaDeviceProp device{};
    int id = 0, runtime = 0;
    if (cudaGetDevice(&id) != cudaSuccess || cudaGetDeviceProperties(&device, id) != cudaSuccess)
        throw std::runtime_error("no usable GPU");
    cudaRuntimeGetVersion(&runtime);
    std::printf("RealtimeHJB %s, %s, CUDA %d.%d\n", HJB_VERSION_STRING, device.name, runtime / 1000, runtime / 10 % 100);
    std::printf("%-24s %-6s %-9s %7s %10s %10s %14s\n", "problem", "grid", "precision", "repeats", "min ms", "median ms",
                "cells V <= 0");
}

void run(const Benchmark& b, int repeats) {
    const std::function<SolveResult()> solve = b.setup();
    const SolveResult result = solve();
    int inside = 0;
    for (double v : result.final_data.hostVec()) inside += v <= 0;
    const double estimate = milliseconds(solve);
    if (repeats == 0) repeats = std::max(5, int(std::min(20.0, 10000.0 / estimate)));

    std::vector<double> t(repeats);
    for (double& ms : t) ms = milliseconds(solve);
    std::sort(t.begin(), t.end());
    const double median = 0.5 * (t[(repeats - 1) / 2] + t[repeats / 2]);
    std::printf("%-24s %-6s %-9s %7d %10.2f %10.2f %14d\n", b.name.c_str(), b.grid.c_str(),
                b.precision == Precision::FP32 ? "FP32" : "FP64", repeats, t[0], median, inside);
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
        constantWind(F32), varyingWind(F32),
        pursuitEvasion(31, F32), pursuitEvasion(51, F32),
        holonomic(), doubleIntegrator(),
        constantWind(F64), varyingWind(F64),
        air3d(101, F64), pursuitEvasion(51, F64),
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
