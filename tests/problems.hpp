// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Mirror AI, Corp.

// One small problem for every solver and scheme, with all the optional inputs
// it takes, for tests of behaviour that the solvers share. The solves take
// about a millisecond each; whether their results are right is tested elsewhere.

#pragma once

#include "harness.hpp"

#include <algorithm>
#include <cstring>
#include <string>
#include <vector>

namespace test {

struct Problem {
    std::string name;
    hjb::Grid grid;
    hjb::ArrayND v0;
    hjb::SolveOptions options;
    std::vector<double> speeds;     // the scalar arguments, in their order
    std::vector<hjb::ArrayND> fields;   // flow_x and flow_y, or wall_mask and ego_speed_map
    hjb::SolveResult (*call)(const Problem&);

    hjb::SolveResult solve() const { return call(*this); }
    bool singlePrecision() const { return options.precision == hjb::Precision::FP32; }
};

/// V0 with the obstacle and target terms applied: V at time 0.
inline std::vector<double> constrainedV0(const Problem& p) {
    std::vector<double> v = p.v0.hostVec();
    const std::vector<double> obstacle = obstacleValues(p.options);
    for (std::size_t i = 0; i < v.size(); ++i) {
        if (!p.options.target_sdf.empty()) v[i] = std::min(v[i], p.options.target_sdf[i]);
        if (!obstacle.empty()) v[i] = std::max(v[i], obstacle[i]);
        if (p.singlePrecision()) v[i] = float(v[i]);
    }
    return v;
}

/// Equal bit for bit.
template <typename T>
bool same(const std::vector<T>& a, const std::vector<T>& b) {
    return a.size() == b.size() && (a.empty() || std::memcmp(a.data(), b.data(), a.size() * sizeof(T)) == 0);
}
inline bool same(const hjb::SolveResult& a, const hjb::SolveResult& b) {
    return same(a.final_data.hostVec(), b.final_data.hostVec()) && same(a.ttr.hostVec(), b.ttr.hostVec()) &&
           same(a.labels, b.labels) && a.final_time == b.final_time;
}

inline std::vector<Problem> problems() {
    using namespace hjb;
    using A = AccuracyLevel;
    const Precision F32 = Precision::FP32, F64 = Precision::FP64;
    std::vector<Problem> all;

    // An obstacle that covers part of the initial set and of the target term.
    auto constrain = [](Problem& p, double size) {
        std::array<double, kMaxDim> lower{}, upper{}, center{};
        lower.fill(-kInfinity);
        upper.fill(kInfinity);
        lower[0] = -0.1 * size;
        upper[0] = 0.3 * size;
        center[0] = 0.5 * size;
        p.options.obstacles = ObstacleDistance(negated(shapeRectangle(p.grid, lower, upper).hostVec()));
        p.options.target_sdf = shapeCylinder(p.grid, {false, false, true, true}, center, 0.3 * size).hostVec();
    };

    const Grid plane = Grid::create(2, {-1, -1.1}, {1.2, 1}, {48, 41}, {E, C});
    const ArrayND disk = shapeSphere(plane, {-0.2, 0.1}, 0.3);

    struct Scheme { const char* name; A accuracy; };
    for (const Scheme& s : {Scheme{"WENO5", A::VeryHigh}, Scheme{"ENO2", A::Medium}, Scheme{"first order", A::Low}}) {
        Problem p{std::string("holonomic, ") + s.name, plane, disk, test::options(0.3, s.accuracy, F64), {1.0}, {},
                  [](const Problem& q) { return gpu::solveGPU_HolonomicL2(q.grid, q.v0, q.options, q.speeds[0]); }};
        constrain(p, 1.0);
        all.push_back(p);
    }
    {
        Problem p{"double integrator", plane, disk, test::options(0.3, A::VeryHigh, F64), {1.0}, {},
                  [](const Problem& q) { return gpu::solveGPU_DoubleIntegrator2D(q.grid, q.v0, q.options, q.speeds[0]); }};
        constrain(p, 1.0);
        all.push_back(p);
    }
    for (Precision precision : {F32, F64}) {
        const char* suffix = precision == F32 ? " FP32" : " FP64";
        {
            // 24 x 20 x 16 cells fill the compact blocks of the FP32 launch.
            const Grid g = Grid::create(3, {-20, -20, 0}, {20, 20, 2 * M_PI}, {24, 20, 16}, {E, E, P});
            Problem p{std::string("Air3D") + suffix, g, shapeCylinder(g, {false, false, true}, {0, 0, 0}, 5.0),
                      test::options(1.0, A::VeryHigh, precision), {5.0, 4.0, 1.0}, {}, [](const Problem& q) {
                          return gpu::solveGPU_Air3D(q.grid, q.v0, q.options, q.speeds[0], q.speeds[1], q.speeds[2]);
                      }};
            constrain(p, 10.0);
            all.push_back(p);
        }
        {
            const Grid g = Grid::create(4, {-1, -1, -1, -1}, {1, 1, 1, 1}, {11, 10, 9, 12}, {E, C, E, E});
            Problem p{std::string("pursuit-evasion") + suffix, g, ArrayND(g),
                      test::options(0.4, A::VeryHigh, precision), {1.0, 0.7}, {ArrayND(g), ArrayND(110)}, [](const Problem& q) {
                          return gpu::solveGPU_PursuitEvasion4D(q.grid, q.v0, q.options, q.speeds[0], q.speeds[1],
                                                               q.fields[0].hostVec(), q.fields[1].hostVec());
                      }};
            forEachPoint(g, [&](int i, const double* x) {
                p.v0[i] = std::hypot(x[0] - x[2], x[1] - x[3]) - 0.3;
                const bool ego_in_wall = x[0] > 0.3 && x[0] < 0.7 && x[1] > 0;
                if (ego_in_wall && p.v0[i] > 0) p.fields[0][i] = 1.0;
            });
            for (int i = 0; i < 110; ++i) p.fields[1][i] = i % 10 < 5 ? 0.6 : 1.0;
            all.push_back(p);
        }
        for (const Scheme& s : {Scheme{"WENO5", A::VeryHigh}, Scheme{"first order", A::Low}}) {
            Problem p{std::string("drifter, ") + s.name + suffix, plane, disk, test::options(0.3, s.accuracy, precision),
                      {1.0, 0.25}, {ArrayND(plane), ArrayND(plane)}, [](const Problem& q) {
                          return gpu::solveGPU_Drifter(q.grid, q.v0, q.options, q.fields[0], q.fields[1], q.speeds[0], q.speeds[1]);
                      }};
            constrain(p, 1.0);
            // Two agents: one per half of the initial set.
            p.options.initial_labels.assign(plane.total_points, kVoronoiLabelInvalid);
            forEachPoint(plane, [&](int i, const double* x) {
                p.fields[0][i] = 0.4 - 0.3 * x[1];
                p.fields[1][i] = 0.3 * x[0];
                if (p.v0[i] <= 0) p.options.initial_labels[i] = x[1] < 0.1 ? 0 : 1;
            });
            all.push_back(p);
        }
    }
    return all;
}

} // namespace test
