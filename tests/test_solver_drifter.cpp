// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Mirror AI, Corp.

// Drifter solver and agent labels against closed-form solutions.

#include "harness.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <limits>
#include <random>

using namespace test;
using hjb::AccuracyLevel;
using hjb::ArrayND;
using hjb::Grid;
using hjb::Precision;
using hjb::SolveOptions;
using hjb::SolveResult;
using hjb::kVoronoiLabelInvalid;

namespace {

constexpr double kInf = std::numeric_limits<double>::infinity();

struct Vec2 { double x, y; };

struct Level { AccuracyLevel accuracy; Precision precision; const char* name; };
const Level kLevels[] = {
    {AccuracyLevel::VeryHigh, Precision::FP32, "WENO5 FP32"},
    {AccuracyLevel::VeryHigh, Precision::FP64, "WENO5 FP64"},
    {AccuracyLevel::Low, Precision::FP32, "first order FP32"},
    {AccuracyLevel::Low, Precision::FP64, "first order FP64"},
};

/// Uniform flow w, net speed c = a_max - b_max of either sign, target disk of
/// radius r around p. A trajectory that starts at x reaches the target at the
/// smallest t >= 0 with |x + w t - p| <= r + c t (and r + c t >= 0).
double arrivalTime(double x, double y, Vec2 p, Vec2 w, double c, double r) {
    const double dx = x - p.x, dy = y - p.y;
    const double C = dx * dx + dy * dy - r * r;
    if (C <= 0) return 0.0;
    // A t^2 + 2 B t + C = 0
    const double A = w.x * w.x + w.y * w.y - c * c, B = dx * w.x + dy * w.y - r * c;
    if (std::fabs(A) < 1e-14) return B < 0 ? -C / (2 * B) : kInf;
    const double D = B * B - A * C;
    if (D < 0) return kInf;
    const double t1 = (-B - std::sqrt(D)) / A, t2 = (-B + std::sqrt(D)) / A;
    for (double t : {std::min(t1, t2), std::max(t1, t2)})
        if (t >= 0 && r + c * t >= 0) return t;
    return kInf;
}

struct Flow {
    ArrayND x, y;
    Flow(const Grid& g, Vec2 w) : x(g), y(g) { x.fill(w.x); y.fill(w.y); }
};

/// Union of disks as V0, and its labels.
struct Fleet {
    ArrayND v0;
    std::vector<std::uint16_t> labels;
    Fleet(const Grid& g, const std::vector<Vec2>& agents, double r) : v0(g), labels(g.total_points, kVoronoiLabelInvalid) {
        forEachPoint(g, [&](int i, const double* x) {
            v0[i] = kInf;
            for (std::size_t k = 0; k < agents.size(); ++k) {
                const double d = std::hypot(x[0] - agents[k].x, x[1] - agents[k].y) - r;
                if (d < v0[i]) {
                    v0[i] = d;
                    labels[i] = d <= 0 ? std::uint16_t(k) : kVoronoiLabelInvalid;
                }
            }
        });
    }
};

/// Errors of a TTR map over the cells that should be reached between t_lo and
/// t_hi, and the cells reached although they need longer than t_max.
struct TtrErrors {
    double mean = 0, max = 0, missed = 0;   // missed: fraction of the due cells
    int early = 0;
};
template <typename Fn>
TtrErrors ttrErrors(const Grid& g, const SolveResult& r, double t_lo, double t_hi, double t_max, Fn&& exact) {
    TtrErrors e;
    int due = 0, reached = 0;
    forEachPoint(g, [&](int i, const double* x) {
        const double t = exact(x);
        if (t > t_max * (1 + 1e-6)) e.early += std::isfinite(r.ttr[i]);
        if (!(t >= t_lo && t <= t_hi)) return;
        ++due;
        if (!std::isfinite(r.ttr[i])) return;
        ++reached;
        e.mean += std::fabs(r.ttr[i] - t);
        e.max = std::max(e.max, std::fabs(r.ttr[i] - t));
    });
    e.mean /= std::max(1, reached);
    e.missed = 1.0 - double(reached) / std::max(1, due);
    return e;
}

/// How good the chosen agents are, given the exact arrival time of each agent.
struct LabelErrors {
    double wrong = 0;       // percentage of cells whose agent arrives later than the best
    double latest = 0;      // the largest delay, in units of dx / c
    int unlabelled = 0, late = 0;   // late: delay above 1 unit
};
template <typename Fn>
LabelErrors labelErrors(const Grid& g, const SolveResult& r, int agents, double tMax, double unit, Fn&& exact) {
    LabelErrors e;
    int n = 0, wrong = 0;
    forEachPoint(g, [&](int i, const double* x) {
        double best = kInf;
        for (int k = 0; k < agents; ++k) best = std::min(best, exact(k, i, x));
        if (!(best <= tMax) || !std::isfinite(r.ttr[i])) return;
        ++n;
        if (r.labels[i] == kVoronoiLabelInvalid) { ++e.unlabelled; return; }
        const double delay = (exact(r.labels[i], i, x) - best) / unit;
        wrong += delay > 1e-7;
        e.late += delay > 1.0;
        e.latest = std::max(e.latest, delay);
    });
    e.wrong = 100.0 * wrong / std::max(1, n);
    return e;
}

/// Cells where a label and a finite TTR do not go together.
int labelTtrMismatches(const SolveResult& r) {
    int n = 0;
    for (int i = 0; i < r.ttr.size(); ++i) n += std::isfinite(r.ttr[i]) != (r.labels[i] != kVoronoiLabelInvalid);
    return n;
}

int differences(const ArrayND& a, const ArrayND& b) {
    if (a.size() != b.size()) return -1;
    int n = 0;
    for (int i = 0; i < a.size(); ++i) n += !(a[i] == b[i]);
    return n;
}

} // namespace

HJB_TEST(drifter_ttr_in_diagonal_wind) {
    const Grid g = square(101);
    const Vec2 w{0.3, 0.3};
    const Flow flow(g, w);
    const ArrayND v0 = hjb::shapeSphere(g, {0, 0}, 0.1);
    for (const Level& l : kLevels) {
        const SolveResult r = hjb::gpu::solveGPU_Drifter(g, v0, options(0.9, l.accuracy, l.precision), flow.x, flow.y, 1.0, 0.25);
        const TtrErrors e = ttrErrors(g, r, 0, 0.7, 0.9, [&](const double* x) { return arrivalTime(x[0], x[1], {0, 0}, w, 0.75, 0.1); });
        const bool high = l.accuracy == AccuracyLevel::VeryHigh;
        const double tol = high ? 4e-4 : 0.25;
        CHECK(e.max < tol, "%s: TTR error max %.5f (limit %.4f), mean %.5f", l.name, e.max, tol, e.mean);
        CHECK(e.missed == 0.0, "%s: %.2f %% of the cells due by t = 0.7 are missed", l.name, 100 * e.missed);
        CHECK(e.early == 0, "%s: %d cells reached too early", l.name, e.early);
    }
}

// The dissipation follows a_max - b_max and the flow at each cell. With
// a_max + b_max, or the largest flow of the grid, the first-order scheme loses
// most of the tube here.
HJB_TEST(drifter_dissipation_is_no_larger_than_needed) {
    const Grid g = square(101);
    const ArrayND v0 = hjb::shapeSphere(g, {0, 0}, 0.1);
    const SolveOptions o = options(3.0, AccuracyLevel::Low, Precision::FP32);
    auto exact = [](const double* x) { return std::max(0.0, std::hypot(x[0], x[1]) - 0.1) / 0.2; };
    const Flow still(g, {0, 0});
    const TtrErrors e = ttrErrors(g, hjb::gpu::solveGPU_Drifter(g, v0, o, still.x, still.y, 1.0, 0.8), 0, 3, 3, exact);
    CHECK(e.missed < 0.12, "a = 1, b = 0.8: %.1f %% of the tube missed", 100 * e.missed);
    // The same with a jet of 5 times the net speed that no trajectory meets.
    Flow jet(g, {0, 0});
    forEachPoint(g, [&](int i, const double* x) { if (x[0] > 0.8) jet.y[i] = 1.0; });
    const TtrErrors j = ttrErrors(g, hjb::gpu::solveGPU_Drifter(g, v0, o, jet.x, jet.y, 1.0, 0.8), 0, 3, 3, exact);
    CHECK(j.missed < 0.15, "with a jet elsewhere: %.1f %% missed", 100 * j.missed);
}

// The disturbance is stronger than the control: the target shrinks while the
// flow carries it.
HJB_TEST(drifter_with_stronger_disturbance) {
    const Grid g = square(101);
    const Vec2 w{1.0, 0.3};
    const Flow flow(g, w);
    // No grid point lies on this circle. With 0.2 twelve do, and whether they are
    // in the target depends on the last bit, which differs between x86-64 and arm64.
    const double radius = 0.21;
    const ArrayND v0 = hjb::shapeSphere(g, {0, 0}, radius);
    for (const Level& l : kLevels) {
        const SolveResult r = hjb::gpu::solveGPU_Drifter(g, v0, options(0.25, l.accuracy, l.precision), flow.x, flow.y, 0.5, 1.0);
        const TtrErrors e = ttrErrors(g, r, 0, 0.25, 0.25, [&](const double* x) { return arrivalTime(x[0], x[1], {0, 0}, w, -0.5, radius); });
        const bool high = l.accuracy == AccuracyLevel::VeryHigh;
        CHECK(e.mean < (high ? 2e-4 : 6e-3), "%s: mean TTR error %.5f", l.name, e.mean);
        CHECK(e.missed < (high ? 0.005 : 0.06) && e.early == 0, "%s: %.2f %% missed, %d cells too early", l.name,
              100 * e.missed, e.early);
    }
}

// The zero level set does not depend on the scale of V0.
HJB_TEST(drifter_scaled_v0_in_fp32) {
    const Grid g = square(101);
    const Flow flow(g, {0.4, 0.1});
    const ArrayND v0 = hjb::shapeSphere(g, {0, 0}, 0.1);
    auto solve = [&](double scale, AccuracyLevel a) {
        ArrayND v = v0;
        for (int i = 0; i < v.size(); ++i) v[i] *= scale;
        return hjb::gpu::solveGPU_Drifter(g, v, options(0.7, a, Precision::FP32), flow.x, flow.y, 1.0, 0.0);
    };
    for (AccuracyLevel a : {AccuracyLevel::VeryHigh, AccuracyLevel::Low}) {
        const SolveResult ref = solve(1.0, a);
        for (double scale : {1e-2, 1e6}) {
            const SolveResult r = solve(scale, a);
            double worst = 0;
            int flipped = 0;
            for (int i = 0; i < r.ttr.size(); ++i) {
                if (std::isfinite(r.ttr[i]) != std::isfinite(ref.ttr[i])) ++flipped;
                else if (std::isfinite(r.ttr[i])) worst = std::max(worst, std::fabs(r.ttr[i] - ref.ttr[i]));
            }
            CHECK(flipped <= 2 && worst < 1e-3, "accuracy %d, V0 x %g: TTR changes by %.1e, %d cells differ in reach",
                  int(a), scale, worst, flipped);
        }
    }
}

// The target sits inside a closed ring wall, so nothing outside can reach it.
// With linear ghosts the values outside the wall fall to zero: at once in the
// cellular flow, and in uniform wind once round-off has grown. The clamped rule
// must keep both cases at zero cells.
HJB_TEST(drifter_sealed_ring_stays_sealed) {
    struct { int n; double t; bool cellular; } cases[] = {{81, 5.0, true}, {200, 24.0, false}};
    for (auto& c : cases) {
        const Grid g = square(c.n, 1.0, C);
        const ArrayND v0 = hjb::shapeSphere(g, {0, 0}, 0.15);
        Flow flow(g, {0.4, 0.0});
        SolveOptions o;
        std::vector<double> ring(g.total_points);
        std::vector<int> outside;
        forEachPoint(g, [&](int i, const double* x) {
            if (c.cellular) {
                flow.x[i] = 0.5 * std::sin(3 * x[1]);
                flow.y[i] = 0.5 * std::cos(2 * x[0]);
            }
            const double q = c.cellular ? std::max(std::fabs(x[0]), std::fabs(x[1])) : std::hypot(x[0], x[1]);
            ring[i] = 0.05 - std::fabs(q - 0.55);
            if (q > 0.6 + 1e-9) outside.push_back(i);
        });
        o.obstacles = hjb::ObstacleDistance(ring);
        o.tMax = c.t;
        for (const Level& l : kLevels) {
            if (c.n == 200 && l.precision == Precision::FP64) continue;   // slow
            o.accuracy = l.accuracy;
            o.precision = l.precision;
            const SolveResult r = hjb::gpu::solveGPU_Drifter(g, v0, o, flow.x, flow.y, 1.0, c.cellular ? 0.1 : 0.25);
            int reached = 0;
            for (int i : outside) reached += r.final_data[i] <= 0 || std::isfinite(r.ttr[i]);
            CHECK(reached == 0, "%s, %s: %d of %zu cells outside the ring reached", c.cellular ? "cellular flow" : "uniform wind",
                  l.name, reached, outside.size());
        }
    }
}

// Wind carries vehicles towards a target at the right edge, so V is negative at
// that edge and rises outwards. ExtrapolateClamped must continue the rise: with
// constant ghost values the outside of the edge would act as a target, and
// everything that drifts there would count as reached.
HJB_TEST(drifter_clamped_edge_in_outward_wind) {
    const Grid g = square(101, 1.0, C);
    const Vec2 w{1.0, 0.0};
    const Flow flow(g, w);
    const ArrayND v0 = hjb::shapeSphere(g, {0.9, 0.0}, 0.2);
    for (const Level& l : kLevels) {
        const SolveResult r = hjb::gpu::solveGPU_Drifter(g, v0, options(2.0, l.accuracy, l.precision), flow.x, flow.y, 0.5, 0.0);
        int due = 0, missed = 0, wrong = 0;
        forEachPoint(g, [&](int i, const double* x) {
            const bool exact = arrivalTime(x[0], x[1], {0.9, 0.0}, w, 0.5, 0.2) <= 2.0, reached = std::isfinite(r.ttr[i]);
            due += exact;
            missed += exact && !reached;
            wrong += reached && !exact;
        });
        CHECK(due > 7000 && missed <= 10 && wrong <= 50, "%s: %d cells reached that are out of reach, %d of %d missed",
              l.name, wrong, missed, due);
    }
}

// A closed round wall, three cells thick, given as a distance of +-H. As it is,
// WENO5 would undershoot beside it by about 2e-5 H, and from 1e4 on the values
// outside would drop below zero.
HJB_TEST(drifter_tall_walls_do_not_leak) {
    const Grid g = square(121, 1.0, C);
    const ArrayND v0 = hjb::shapeSphere(g, {0, 0}, 0.1);
    Flow flow(g, {0, 0});
    std::vector<char> wall(g.total_points), outside(g.total_points);
    forEachPoint(g, [&](int i, const double* x) {
        flow.x[i] = 0.6 * std::sin(5 * x[1] + 3.5);
        flow.y[i] = 0.6 * std::cos(4 * x[0] + 4.5);
        const double q = std::hypot(x[0], x[1]);
        wall[i] = q >= 0.35 && q <= 0.40;
        outside[i] = q > 0.40;
    });
    for (const Level& l : kLevels) {
        for (double height : {1.0, 1e4, 1e6}) {
            SolveResult without;
            for (bool in_v0 : {false, true}) {   // the wall also raises V0
                ArrayND start = v0;
                SolveOptions o = options(1.5, l.accuracy, l.precision);
                std::vector<double> high(g.total_points);
                for (int i = 0; i < v0.size(); ++i) {
                    high[i] = wall[i] ? height : -height;
                    if (in_v0 && wall[i]) start[i] = height;
                }
                o.obstacles = hjb::ObstacleDistance(high);
                const SolveResult r = hjb::gpu::solveGPU_Drifter(g, start, o, flow.x, flow.y, 1.0, 0.0);
                int leaked = 0, lowered = 0, inside = 0;
                for (int i = 0; i < v0.size(); ++i) {
                    const bool reached = std::isfinite(r.ttr[i]) || r.final_data[i] <= 0;
                    leaked += outside[i] && reached;
                    inside += !outside[i] && !wall[i] && reached;
                    lowered += wall[i] && r.final_data[i] != height;
                }
                if (in_v0) {
                    int differ = 0;
                    for (int i = 0; i < v0.size(); ++i) differ += std::isfinite(r.ttr[i]) != std::isfinite(without.ttr[i]);
                    CHECK(differ <= 4, "%s, height %g: raising V0 inside the wall changes %d reached cells", l.name, height, differ);
                } else {
                    without = r;
                }
                CHECK(leaked == 0 && lowered == 0 && inside > 1000,
                      "%s, height %g%s: %d cells reached outside, %d inside, V below the obstacle in %d cells",
                      l.name, height, in_v0 ? " also in V0" : "", leaked, inside, lowered);
            }
        }
    }
}

// V0 may be cut off at any positive value. It must not jump to one.
HJB_TEST(drifter_v0_with_a_ceiling) {
    const Grid g = square(101);
    const Vec2 w{0.4, 0.0};
    const Flow flow(g, w);
    const ArrayND distance = hjb::shapeSphere(g, {0, 0}, 0.1);
    ArrayND v0 = distance;
    for (int i = 0; i < v0.size(); ++i) v0[i] = std::min(v0[i], 0.3);
    for (const Level& l : kLevels) {
        const SolveOptions o = options(0.6, l.accuracy, l.precision);
        const SolveResult ref = hjb::gpu::solveGPU_Drifter(g, distance, o, flow.x, flow.y, 1.0, 0.0);
        const SolveResult r = hjb::gpu::solveGPU_Drifter(g, v0, o, flow.x, flow.y, 1.0, 0.0);
        int differ = 0;
        for (int i = 0; i < v0.size(); ++i) differ += std::isfinite(r.ttr[i]) != std::isfinite(ref.ttr[i]);
        CHECK(differ <= 4, "%s: %d of %d reached cells differ from those of the full distance", l.name, differ, cellsInside(ref.final_data));
    }
}

// The start disk of an agent may be as small as 0.71 cells. In a diagonal wind its
// lowest point passes between the grid points, where all neighbours of a cell can
// be positive although the disk moves over it. A limiter must not take it for noise.
HJB_TEST(drifter_smallest_target_in_wind) {
    const Grid g = square(101);
    const Vec2 w{std::sqrt(0.5), std::sqrt(0.5)}, p{0.4, 0.4};
    const Flow flow(g, w);
    const double r0 = 0.71 * g.dx[0], a = 0.2;
    const ArrayND v0 = hjb::shapeSphere(g, {p.x, p.y}, r0);
    for (Precision precision : {Precision::FP32, Precision::FP64}) {
        for (double cfl : {0.75, 1.0}) {
            SolveOptions o = options(0.6, AccuracyLevel::VeryHigh, precision);
            o.factorCFL = cfl;
            const SolveResult r = hjb::gpu::solveGPU_Drifter(g, v0, o, flow.x, flow.y, a, 0.0);
            const TtrErrors e = ttrErrors(g, r, 0, 0.6, 0.6, [&](const double* x) { return arrivalTime(x[0], x[1], p, w, a, r0); });
            CHECK(e.missed < 0.25 && e.early <= 4, "%s, factorCFL %.2f: %.0f %% missed, %d cells too early",
                  precision == Precision::FP32 ? "FP32" : "FP64", cfl, 100 * e.missed, e.early);
        }
    }
}

// Pure wind carries a smooth V > 0 along without a change of shape, minima included.
HJB_TEST(drifter_carries_positive_minima) {
    const Vec2 w{1.0, 0.6};
    const double T = 0.5;
    auto wave = [](double x, double y) { return 1.5 + std::sin(2 * M_PI * x) * std::cos(2 * M_PI * y); };
    double error[2];
    for (int k : {0, 1}) {
        const int n = 64 << k;
        const Grid g = Grid::create(2, {0, 0}, {1, 1}, {n, n}, {P, P});
        ArrayND v0(g);
        forEachPoint(g, [&](int i, const double* x) { v0[i] = wave(x[0], x[1]); });
        SolveOptions o = options(T, AccuracyLevel::VeryHigh, Precision::FP64);
        o.restrictUpdate = false;
        const Flow flow(g, w);
        const SolveResult r = hjb::gpu::solveGPU_Drifter(g, v0, o, flow.x, flow.y, 0.0, 0.0);
        error[k] = 0;
        forEachPoint(g, [&](int i, const double* x) {
            error[k] = std::max(error[k], std::fabs(r.final_data[i] - wave(x[0] + w.x * T, x[1] + w.y * T)));
        });
    }
    CHECK(error[1] < 1e-4 && std::log2(error[0] / error[1]) > 2.8, "max error %.1e at 64^2, %.1e at 128^2: order %.1f",
          error[0], error[1], std::log2(error[0] / error[1]));
}

// Twelve round obstacles of 5 to 12 cells radius with narrow gaps between them, as
// signed distances and as masks. No cell farther from the target than its radius plus the distance
// travelled can be reached, whatever happens in the gaps.
HJB_TEST(drifter_cluttered_map) {
    const Grid g = square(161, 1.0, C);
    const Flow still(g, {0, 0});
    const ArrayND v0 = hjb::shapeSphere(g, {0, 0}, 0.1);
    for (const Level& l : kLevels) {
        int wrong = 0, reached = 0, missed = 0;
        std::mt19937 rng(7);
        auto uniform = [&](double lo, double hi) { return lo + (hi - lo) * (rng() / 4294967296.0); };
        for (int map = 0; map < 10; ++map) {
            std::array<Vec2, 12> c;
            std::array<double, 12> radius;
            for (int k = 0; k < 12; ++k) {
                radius[k] = uniform(5, 12) * g.dx[0];
                do c[k] = {uniform(-0.9, 0.9), uniform(-0.9, 0.9)}; while (std::hypot(c[k].x, c[k].y) < 0.15 + radius[k]);
            }
            SolveOptions o = options(0.3, l.accuracy, l.precision);
            std::vector<double> discs(g.total_points, -kInf);
            forEachPoint(g, [&](int i, const double* x) {
                for (int k = 0; k < 12; ++k) discs[i] = std::max(discs[i], radius[k] - std::hypot(x[0] - c[k].x, x[1] - c[k].y));
            });
            o.obstacles = hjb::ObstacleDistance(discs);
            const SolveResult r = hjb::gpu::solveGPU_Drifter(g, v0, o, still.x, still.y, 1.0, 0.0);
            o.obstacles = maskOf(discs);
            ArrayND raised = v0;   // every other map has the mask in V0 too
            for (int i = 0; i < v0.size(); ++i) if (map % 2 && discs[i] > 0) raised[i] = 1e6;
            const SolveResult mask = hjb::gpu::solveGPU_Drifter(g, raised, o, still.x, still.y, 1.0, 0.0);
            for (int i = 0; i < v0.size(); ++i) {
                const bool far = v0[i] > 0.3 + 2 * g.dx[0];
                reached += r.final_data[i] <= 0;
                wrong += far && (r.final_data[i] <= 0 || mask.final_data[i] <= 0);
                missed += r.final_data[i] <= 0 && mask.final_data[i] > 0;
            }
        }
        CHECK(wrong == 0 && reached > 20000 && missed <= 0.02 * reached, "%s: %d cells reached in ten maps, %d out of reach; "
              "masks miss %.1f %% of them", l.name, reached, wrong, 100.0 * missed / reached);
    }
}

// Nobody gets into a closed room that stands at an angle. WENO5 lowers a V that is flat in the
// room a little at every corner, and after a few crossings the whole room would count as reached.
HJB_TEST(drifter_closed_rooms_stay_closed) {
    const Grid g = square(61, 30);   // one unit is one cell
    std::mt19937 rng(11);
    std::uniform_real_distribution<double> U(0, 1);
    for (double wall : {1.5, 2.0, 4.0, 8.0}) {
        int leaks = 0;
        for (int k = 0; k < 24; ++k) {
            const double angle = U(rng) * M_PI / 2, c = std::cos(angle), s = std::sin(angle), x0 = U(rng), y0 = U(rng);
            const double a = 4 + 5 * U(rng), b = 4 + 5 * U(rng), wind = k % 2 ? 0.7 : 0, to = 2 * M_PI * U(rng);
            ArrayND room(g), v0(g);   // room: negative inside
            std::vector<double> walls(g.total_points);
            forEachPoint(g, [&](int i, const double* x) {
                const double u = (x[0] - x0) * c + (x[1] - y0) * s, w = (x[1] - y0) * c - (x[0] - x0) * s;
                room[i] = std::max(std::fabs(u) - a, std::fabs(w) - b);
                walls[i] = std::min(room[i], wall - room[i]);
                v0[i] = wall + 3 - room[i];
            });
            SolveOptions o;
            o.accuracy = AccuracyLevel::VeryHigh;
            o.precision = k % 3 ? Precision::FP32 : Precision::FP64;
            o.tMax = 200;
            o.computeTTR = true;
            o.obstacles = hjb::ObstacleDistance(walls);
            const Flow f(g, {wind * std::cos(to), wind * std::sin(to)});
            const SolveResult r = hjb::gpu::solveGPU_Drifter(g, v0, o, f.x, f.y, 1.0, 0.0);
            int reached = 0;
            for (int i = 0; i < v0.size(); ++i) reached += room[i] <= 0 && (r.final_data[i] <= 0 || std::isfinite(r.ttr[i]));
            leaks += reached > 0;
        }
        CHECK(leaks == 0, "walls of %.1f cells: %d of 24 rooms leak", wall, leaks);
    }
}

// Wall across the domain with an opening at the top, still air. The shortest
// path behind the wall bends at its corner.
HJB_TEST(drifter_obstacle_and_target_terms) {
    const Grid g = square(161);
    const Flow still(g, {0, 0});
    const Vec2 p{-0.3, 0.0};
    const double r = 0.1;
    // Edges half a cell off the grid points, so that cells and wall agree.
    const double h = g.dx[0], x0 = 0.1 - h / 2, x1 = 0.2 + h / 2, top = 0.3 + h / 2;
    ArrayND v0(g);
    v0.fill(1.0);   // nothing reached at the start: the target comes from target_sdf
    SolveOptions o;
    o.target_sdf = hjb::shapeSphere(g, {p.x, p.y}, r).hostVec();
    std::vector<double> wall(g.total_points);
    forEachPoint(g, [&](int i, const double* x) { wall[i] = std::min(std::min(x[0] - x0, x1 - x[0]), top - x[1]); });
    o.obstacles = hjb::ObstacleDistance(wall);
    // Shortest path from x to p, minus r.
    const double from_left_corner = std::hypot(x0 - p.x, top - p.y) - r;
    auto exact = [&](const double* x) {
        if (x[0] > x0 && x[0] < x1 && x[1] < top) return kInf;
        const double height_at_wall = p.y + (x[1] - p.y) * (x0 - p.x) / (x[0] - p.x);   // of the straight line
        if (x[0] <= x0 || height_at_wall >= top) return std::max(0.0, std::hypot(x[0] - p.x, x[1] - p.y) - r);
        if (x[1] >= top) return std::hypot(x[0] - x0, x[1] - top) + from_left_corner;
        return std::hypot(x[0] - x1, x[1] - top) + (x1 - x0) + from_left_corner;
    };
    for (bool restrict_update : {true, false}) {
        for (const Level& l : kLevels) {
            o.tMax = 1.6;
            o.accuracy = l.accuracy;
            o.precision = l.precision;
            o.restrictUpdate = restrict_update;
            const SolveResult s = hjb::gpu::solveGPU_Drifter(g, v0, o, still.x, still.y, 1.0, 0.0);
            const TtrErrors e = ttrErrors(g, s, 0, 1.4, 1.6, exact);
            const bool high = l.accuracy == AccuracyLevel::VeryHigh;
            CHECK(e.max < (high ? 0.05 : 0.22) && e.mean < (high ? 0.007 : 0.06) && e.missed == 0.0,
                  "%s, restrict %d: TTR error max %.4f, mean %.4f, %.2f %% missed",
                  l.name, int(restrict_update), e.max, e.mean, 100 * e.missed);
        }
    }
}

// An obstacle wins where it overlaps the initial set or the target.
HJB_TEST(drifter_obstacle_overlaps_target) {
    const Grid g = square(101);
    const Flow flow(g, {0.2, 0.0});
    const Fleet fleet(g, {{-0.3, 0.0}, {0.3, 0.0}}, 0.15);
    SolveOptions o = options(0.8, AccuracyLevel::VeryHigh, Precision::FP32);
    o.initial_labels = fleet.labels;
    o.target_sdf = hjb::shapeSphere(g, {0.0, -0.6}, 0.15).hostVec();
    std::vector<double> wall(g.total_points);
    forEachPoint(g, [&](int i, const double* x) { wall[i] = x[0] + 0.3 - 1e-6; });   // blocks x > -0.3
    o.obstacles = hjb::ObstacleDistance(wall);
    const SolveResult r = hjb::gpu::solveGPU_Drifter(g, fleet.v0, o, flow.x, flow.y, 1.0, 0.0);
    int blocked = 0, wrong = 0, free_start = 0, second = 0;
    forEachPoint(g, [&](int i, const double*) {
        if (wall[i] > 0) {
            ++blocked;
            wrong += r.final_data[i] <= 0 || std::isfinite(r.ttr[i]) || r.labels[i] != kVoronoiLabelInvalid;
        } else if (fleet.v0[i] <= 0) {
            free_start += r.ttr[i] == 0.0 && r.labels[i] == 0 && r.final_data[i] <= 0;
        }
        second += r.labels[i] == 1;
    });
    CHECK(wrong == 0, "%d of %d cells inside the obstacle are reached or labelled", wrong, blocked);
    CHECK(free_start > 80, "%d start cells outside the obstacle keep TTR 0 and their label", free_start);
    CHECK(second == 0, "the agent inside the obstacle reaches %d cells", second);
}

// On a torus, moving the whole problem by some cells moves the result by as
// many cells, exactly, wherever the seam falls.
HJB_TEST(drifter_periodic_axes_are_seamless) {
    const Grid g = Grid::create(2, {-1, -0.6}, {1, 0.6}, {90, 70}, {P, P});
    const int N0 = g.N[0], N1 = g.N[1];
    auto shifted = [&](const auto& a, int s0, int s1) {
        auto b = a;
        for (int i = 0; i < N0; ++i)
            for (int j = 0; j < N1; ++j) b[((i + s0) % N0) * N1 + (j + s1) % N1] = a[i * N1 + j];
        return b;
    };
    ArrayND v0(g);
    std::vector<std::uint16_t> labels(g.total_points, kVoronoiLabelInvalid);
    Flow flow(g, {0, 0});
    forEachPoint(g, [&](int i, const double* x) {
        const double d0 = std::hypot(x[0] + 0.2, x[1]) - 0.07, d1 = std::hypot(x[0] - 0.35, x[1] - 0.1) - 0.07;
        v0[i] = std::min(d0, d1);
        if (v0[i] <= 0) labels[i] = d0 <= d1 ? 3 : 8;
        flow.x[i] = 0.5 + 0.3 * std::sin(2 * M_PI * x[1] / 1.2);
        flow.y[i] = 0.3 * std::cos(M_PI * x[0]);
    });
    for (const Level& l : kLevels) {
        SolveOptions o = options(1.0, l.accuracy, l.precision);
        o.initial_labels = labels;
        const SolveResult a = hjb::gpu::solveGPU_Drifter(g, v0, o, flow.x, flow.y, 1.0, 0.0);
        o.initial_labels = shifted(labels, 37, 44);
        const SolveResult b = hjb::gpu::solveGPU_Drifter(g, shifted(v0, 37, 44), o, shifted(flow.x, 37, 44), shifted(flow.y, 37, 44), 1.0, 0.0);
        const int dv = differences(shifted(a.final_data, 37, 44), b.final_data), dt = differences(shifted(a.ttr, 37, 44), b.ttr);
        const std::vector<std::uint16_t> la = shifted(a.labels, 37, 44);
        int dl = 0;
        for (std::size_t i = 0; i < la.size(); ++i) dl += la[i] != b.labels[i];
        CHECK(dv == 0 && dt == 0 && dl == 0, "%s: %d values, %d arrival times and %d labels change with the seam", l.name, dv, dt, dl);
        CHECK(labelTtrMismatches(a) == 0, "%s: %d cells with a label but no arrival time, or the reverse", l.name, labelTtrMismatches(a));
    }
}

// Vehicles at p_k with speed c in wind w reach x at the smallest t with
// |x - w t - p_k| <= r + c t. "From the agents" needs the negated flow.
HJB_TEST(drifter_labels_name_the_first_agent) {
    const std::vector<Vec2> agents = {{-0.45, -0.3}, {0.1, 0.35}, {0.3, -0.35}, {-0.35, -0.12}};
    struct { double wind; int n; double limit_high, limit_low; } cases[] = {
        {0.0, 101, 0.25, 0.2}, {0.5, 101, 0.45, 3.5}, {0.5, 201, 0.2, 1.5}, {0.9, 201, 0.25, 3.0}, {1.5, 201, 0.35, 2.8}};
    for (auto& c : cases) {
        const Grid g = square(c.n);
        const Vec2 w{0.8 * c.wind, -0.6 * c.wind}, minus_w{-w.x, -w.y};
        const Flow negated(g, minus_w);
        const Fleet fleet(g, agents, 0.05);
        for (AccuracyLevel a : {AccuracyLevel::VeryHigh, AccuracyLevel::Low}) {
            const bool high = a == AccuracyLevel::VeryHigh;
            SolveOptions o = options(0.7, a, Precision::FP32);
            o.initial_labels = fleet.labels;
            const SolveResult r = hjb::gpu::solveGPU_Drifter(g, fleet.v0, o, negated.x, negated.y, 1.0, 0.0);
            const LabelErrors e = labelErrors(g, r, int(agents.size()), 0.7, g.dx[0], [&](int k, int, const double* x) {
                return arrivalTime(x[0], x[1], agents[k], minus_w, 1.0, 0.05); });
            const double limit = high ? c.limit_high : c.limit_low;
            CHECK(e.wrong < limit, "%s, wind %.1f, N = %d: %.2f %% wrong (limit %.2f), %d cells late by more than dx/c, latest %.2f",
                  high ? "WENO5" : "first order", c.wind, c.n, e.wrong, limit, e.late, e.latest);
            CHECK(e.unlabelled == 0 && labelTtrMismatches(r) == 0, "every reached cell has a label, no other cell has one");
            if (high && c.wind < 1.0) CHECK(e.latest < 1.5, "the chosen agent is at most %.2f dx/c late", e.latest);
        }
    }
}

// The same partition in metres and seconds, on a 20 km domain in FP32.
HJB_TEST(drifter_labels_do_not_depend_on_units) {
    const double scale = 1e4, speed = 20.0;   // 1 length unit = 10 km, 1 time unit = 500 s
    const Vec2 w{0.6, 0.3};
    const std::vector<Vec2> agents = {{-0.45, -0.3}, {0.1, 0.35}, {0.3, -0.35}};
    std::vector<Vec2> agents_m;
    for (Vec2 p : agents) agents_m.push_back({p.x * scale, p.y * scale});
    const Grid g = square(201), gm = square(201, scale);
    const Fleet fleet(g, agents, 0.05), fleet_m(gm, agents_m, 0.05 * scale);
    const Flow flow(g, w), flow_m(gm, {w.x * speed, w.y * speed});
    SolveOptions o = options(0.7, AccuracyLevel::VeryHigh, Precision::FP32);
    o.initial_labels = fleet.labels;
    const SolveResult a = hjb::gpu::solveGPU_Drifter(g, fleet.v0, o, flow.x, flow.y, 1.0, 0.0);
    o.tMax = 0.7 * scale / speed;
    o.initial_labels = fleet_m.labels;
    const SolveResult b = hjb::gpu::solveGPU_Drifter(gm, fleet_m.v0, o, flow_m.x, flow_m.y, speed, 0.0);
    int differ = 0;
    for (std::size_t i = 0; i < a.labels.size(); ++i) differ += a.labels[i] != b.labels[i];
    CHECK(differ <= 10, "%d of %zu labels differ between units and metres", differ, a.labels.size());
}

// No closed form: a rotor flow and a wall with a gap, against one solve per
// agent on the same grid.
HJB_TEST(drifter_labels_in_a_flow_with_an_obstacle) {
    const Grid g = square(201);
    const std::vector<Vec2> agents = {{-0.4, -0.1}, {-0.2, 0.1}, {0.5, 0.5}};
    const Fleet fleet(g, agents, 0.05);
    Flow flow(g, {0, 0});
    SolveOptions o = options(0.9, AccuracyLevel::VeryHigh, Precision::FP32);
    std::vector<double> wall(g.total_points);
    forEachPoint(g, [&](int i, const double* x) {
        const double e = std::exp(-(x[0] * x[0] + x[1] * x[1]) / 0.18);
        flow.x[i] = 0.2 - 2 * x[1] * e;
        flow.y[i] = 2 * x[0] * e;
        wall[i] = std::min(0.05 - std::fabs(x[0] - 0.2), std::max(x[1], -0.15 - x[1]));
    });
    o.obstacles = hjb::ObstacleDistance(wall);
    for (AccuracyLevel a : {AccuracyLevel::VeryHigh, AccuracyLevel::Low}) {
        o.accuracy = a;
        std::vector<ArrayND> single;
        for (Vec2 p : agents) {
            const Fleet one(g, {p}, 0.05);
            single.push_back(hjb::gpu::solveGPU_Drifter(g, one.v0, o, flow.x, flow.y, 1.0, 0.0).ttr);
        }
        SolveOptions labelled = o;
        labelled.initial_labels = fleet.labels;
        const SolveResult r = hjb::gpu::solveGPU_Drifter(g, fleet.v0, labelled, flow.x, flow.y, 1.0, 0.0);
        const LabelErrors e = labelErrors(g, r, 3, 0.9, g.dx[0], [&](int k, int i, const double*) { return single[k][i]; });
        CHECK(e.wrong < 0.3 && e.late <= 3, "accuracy %d: %.2f %% differ from separate solves, %d cells late by more than dx/c, latest %.2f",
              int(a), e.wrong, e.late, e.latest);
        CHECK(e.unlabelled == 0, "accuracy %d: %d reached cells without a label", int(a), e.unlabelled);
    }
}

// Labels go with the arrival time in every mode, and an unlabelled target keeps
// the cells it is closest to.
HJB_TEST(drifter_labels_agree_with_ttr) {
    const Grid g = square(121);
    const Fleet fleet(g, {{0.5, 0.0}, {0.5, 0.4}}, 0.06);
    for (double wind : {0.5, 2.0}) {
        const Flow flow(g, {wind, 0.0});
        for (const Level& l : kLevels) {
            SolveOptions o = options(0.5, l.accuracy, l.precision);
            o.initial_labels = fleet.labels;
            o.restrictUpdate = false;
            const SolveResult r = hjb::gpu::solveGPU_Drifter(g, fleet.v0, o, flow.x, flow.y, 1.0, 0.0);
            const int n = labelTtrMismatches(r);
            CHECK(n == 0, "%s, wind %.1f, without restriction: %d cells where label and arrival time disagree", l.name, wind, n);

            o.computeTTR = false;
            const SolveResult q = hjb::gpu::solveGPU_Drifter(g, fleet.v0, o, flow.x, flow.y, 1.0, 0.0);
            CHECK(q.labels == r.labels && q.ttr.size() == 0, "%s, wind %.1f: same labels without computeTTR, which returns none", l.name, wind);
        }
    }

    const Flow still(g, {0, 0});
    SolveOptions o = options(0.6, AccuracyLevel::VeryHigh, Precision::FP32);
    o.initial_labels = fleet.labels;
    o.target_sdf = hjb::shapeSphere(g, {-0.1, 0.0}, 0.06).hostVec();
    const SolveResult r = hjb::gpu::solveGPU_Drifter(g, fleet.v0, o, still.x, still.y, 1.0, 0.0);
    int wrong = 0, none = 0;
    forEachPoint(g, [&](int i, const double* x) {
        const double agent = std::max(0.0, fleet.v0[i]), target = std::max(0.0, std::hypot(x[0] + 0.1, x[1]) - 0.06);
        if (std::fabs(agent - target) < 1.5 * g.dx[0] || !std::isfinite(r.ttr[i])) return;
        none += r.labels[i] == kVoronoiLabelInvalid;
        wrong += (r.labels[i] == kVoronoiLabelInvalid) != (target < agent);
    });
    CHECK(wrong == 0 && none > 1000, "target_sdf without a label: %d cells reached first from it have none, %d wrong", none, wrong);

    o.tMax = 0.0;
    o.target_sdf.clear();
    const SolveResult zero = hjb::gpu::solveGPU_Drifter(g, fleet.v0, o, still.x, still.y, 1.0, 0.0);
    CHECK(zero.labels == fleet.labels && zero.final_time == 0.0, "tMax = 0 returns the initial labels");
}

// A wall one cell wide that runs diagonally: axis-aligned neighbours never touch
// across it, so neither the first-order front nor a trace may pass.
HJB_TEST(drifter_labels_do_not_cross_a_diagonal_wall) {
    const Grid g = square(101, 1.0, C);
    const Fleet fleet(g, {{-0.5, 0.1}, {0.3, 0.2}}, 0.06);
    SolveOptions o = options(1.5, AccuracyLevel::Low, Precision::FP32);
    o.initial_labels = fleet.labels;
    std::vector<double> wall(g.total_points);
    for (int i = 0; i < g.total_points; ++i) wall[i] = (i / 101 == i % 101 ? 0.5 : -0.5) * g.dx[0];
    o.obstacles = hjb::ObstacleDistance(wall);
    for (double wind : {-0.5, 0.0, 0.5}) {
        const Flow flow(g, {wind, 0.0});
        const SolveResult r = hjb::gpu::solveGPU_Drifter(g, fleet.v0, o, flow.x, flow.y, 1.0, 0.0);
        int crossed = 0;
        for (int i = 0; i < g.total_points; ++i)
            crossed += r.labels[i] != kVoronoiLabelInvalid && r.labels[i] != (i % 101 > i / 101 ? 0 : 1);
        CHECK(crossed == 0, "wind %.1f: %d cells carry the agent from behind the wall", wind, crossed);
        CHECK(labelTtrMismatches(r) == 0, "wind %.1f: %d cells where label and arrival time disagree", wind, labelTtrMismatches(r));
    }
}

HJB_TEST(drifter_rejects_unusable_arguments) {
    const Grid g = square(41);
    const Fleet fleet(g, {{-0.4, 0.0}, {0.4, 0.0}}, 0.15);
    const Flow flow(g, {0.2, 0.0});
    const double nan = std::nan("");
    struct Args {
        Grid grid;
        ArrayND v0, wx, wy;
        SolveOptions opts;
        double a = 1.0, b = 0.0;
    };
    Args good{g, fleet.v0, flow.x, flow.y, options(0.1, AccuracyLevel::Low, Precision::FP32)};
    good.opts.initial_labels = fleet.labels;
    auto rejected = [&](const char* what, const std::string& message, auto&& change) {
        Args a = good;
        change(a);
        CHECK(rejects([&] { hjb::gpu::solveGPU_Drifter(a.grid, a.v0, a.opts, a.wx, a.wy, a.a, a.b); }, message), "rejects %s", what);
    };
    rejected("a flow_x of the wrong length", "flow_x has", [](Args& a) { a.wx.resize(40); });
    rejected("an empty flow_y", "flow_y has", [](Args& a) { a.wy = ArrayND(); });
    rejected("NaN in flow_x", "flow_x[7]", [&](Args& a) { a.wx[7] = nan; });
    rejected("infinity in flow_y", "flow_y[9]", [](Args& a) { a.wy[9] = kInf; });
    rejected("a flow too large for FP32", "single precision", [](Args& a) { a.wy[9] = 1e300; });
    rejected("a negative a_max", "a_max", [](Args& a) { a.a = -1.0; });
    rejected("NaN as a_max", "a_max", [&](Args& a) { a.a = nan; });
    rejected("a negative b_max", "b_max", [](Args& a) { a.b = -0.1; });
    rejected("infinity as b_max", "b_max", [](Args& a) { a.b = kInf; });
    rejected("labels of the wrong length", "initial_labels has", [](Args& a) { a.opts.initial_labels.pop_back(); });
    rejected("a start cell without a label", "initial_labels[", [&](Args& a) {
        for (int i = 0; i < a.v0.size(); ++i)
            if (a.opts.initial_labels[i] == 1) { a.opts.initial_labels[i] = kVoronoiLabelInvalid; break; }
    });
    rejected("an agent without a start cell", "agent 7 has no cell", [](Args& a) { a.opts.initial_labels[0] = 7; });
    rejected("a 1D grid", "2D grid", [](Args& a) { a.grid = Grid::create(1, {-1}, {1}, {41}, {E}); });
    rejected("an initial_data of the wrong length", "initial_data has", [](Args& a) { a.v0.resize(40); });
    rejected("NaN in initial_data", "initial_data[3]", [&](Args& a) { a.v0[3] = nan; });
    rejected("obstacles of the wrong length", "obstacles has", [](Args& a) { a.opts.obstacles = hjb::ObstacleMask(std::vector<bool>(5)); });
    rejected("NaN in target_sdf", "target_sdf[0]", [&](Args& a) { a.opts.target_sdf.assign(a.v0.size(), nan); });
    rejected("a negative tMax", "tMax", [](Args& a) { a.opts.tMax = -1.0; });
    rejected("infinity as tMax", "tMax", [](Args& a) { a.opts.tMax = kInf; });
    rejected("factorCFL = 0", "factorCFL", [](Args& a) { a.opts.factorCFL = 0.0; });
    rejected("a horizon of too many steps", "time steps", [](Args& a) { a.wx.fill(1e12); });

    // Not errors: labels that take no effect, an infinite "no obstacle here".
    Args a = good;
    for (int i = 0; i < a.v0.size(); ++i) a.opts.initial_labels[i] = i / 41 < 20 ? 0 : 1;
    a.opts.obstacles = hjb::ObstacleDistance(std::vector<double>(a.v0.size(), -kInf));
    const SolveResult r = hjb::gpu::solveGPU_Drifter(a.grid, a.v0, a.opts, a.wx, a.wy, a.a, a.b);
    CHECK(labelTtrMismatches(r) == 0, "labels on cells with V0 > 0 have no effect");
}
