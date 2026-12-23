// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Mirror AI, Corp.

// Minimal test harness. A test is a function that calls CHECK any number of
// times; it fails if any CHECK does. Run all tests or those whose name contains
// a filter: ./hjb_tests [filter].

#pragma once

#include <hjb/hjb.hpp>

#include <cmath>
#include <cstdio>
#include <functional>
#include <stdexcept>
#include <string>
#include <variant>
#include <vector>

namespace test {

struct Case { const char* name; void (*fn)(); };
inline std::vector<Case>& cases() { static std::vector<Case> c; return c; }
inline int& failedChecks() { static int n = 0; return n; }
struct Registrar { Registrar(const char* name, void (*fn)()) { cases().push_back({name, fn}); } };

#define HJB_TEST(name)                                              \
    static void name();                                             \
    static const ::test::Registrar registrar_##name(#name, name);   \
    static void name()

/// CHECK(condition, printf-style description of the numbers compared).
#define CHECK(cond, ...)                                            \
    do {                                                            \
        const bool ok_ = (cond);                                    \
        std::printf("  %s  ", ok_ ? "ok  " : "FAIL");               \
        std::printf(__VA_ARGS__);                                   \
        if (!ok_) {                                                 \
            std::printf("   [%s:%d: %s]", __FILE__, __LINE__, #cond); \
            ++::test::failedChecks();                               \
        }                                                           \
        std::printf("\n");                                          \
    } while (0)

/// True if fn throws exactly the given exception type (or one derived from it).
template <typename E, typename Fn>
bool throws(Fn&& fn) {
    try { fn(); } catch (const E&) { return true; } catch (...) { return false; }
    return false;
}
/// True if fn throws std::invalid_argument whose message contains `part`.
template <typename Fn>
bool rejects(Fn&& fn, const std::string& part) {
    try { fn(); } catch (const std::invalid_argument& e) {
        return std::string(e.what()).find(part) != std::string::npos;
    } catch (...) { return false; }
    return false;
}

inline int cellsInside(const hjb::ArrayND& v) {
    int n = 0;
    for (int i = 0; i < v.size(); ++i) n += v[i] <= 0.0;
    return n;
}
/// The values of the distance in `o`, or nothing.
inline std::vector<double> obstacleValues(const hjb::SolveOptions& o) {
    const auto* distance = std::get_if<hjb::ObstacleDistance>(&o.obstacles);
    return distance ? distance->values() : std::vector<double>();
}
/// The mask of the points where `distance` is positive.
inline hjb::ObstacleMask maskOf(const std::vector<double>& distance) {
    std::vector<bool> blocked(distance.size());
    for (std::size_t i = 0; i < distance.size(); ++i) blocked[i] = distance[i] > 0;
    return hjb::ObstacleMask(blocked);
}
inline std::vector<double> negated(std::vector<double> v) {
    for (double& x : v) x = -x;
    return v;
}
inline bool near(double a, double b, double rel) { return std::fabs(a - b) <= rel * std::fabs(b); }

constexpr hjb::BoundaryType E = hjb::BoundaryType::Extrapolate;
constexpr hjb::BoundaryType P = hjb::BoundaryType::Periodic;
constexpr hjb::BoundaryType C = hjb::BoundaryType::ExtrapolateClamped;

/// Square 2D grid on [-half, half]^2.
inline hjb::Grid square(int n, double half = 1.0, hjb::BoundaryType b = E) {
    return hjb::Grid::create(2, {-half, -half}, {half, half}, {n, n}, {b, b});
}

/// Calls fn(flat index, coordinates) for every grid point.
template <typename Fn>
void forEachPoint(const hjb::Grid& g, Fn&& fn) {
    int idx[hjb::kMaxDim] = {};
    double x[hjb::kMaxDim] = {};
    for (int i = 0; i < g.total_points; ++i) {
        g.unflatIndex(i, idx);
        for (int d = 0; d < g.dim; ++d) x[d] = g.coord(d, idx[d]);
        fn(i, x);
    }
}

inline hjb::SolveOptions options(double tMax, hjb::AccuracyLevel a = hjb::AccuracyLevel::VeryHigh,
                                 hjb::Precision p = hjb::Precision::FP64) {
    hjb::SolveOptions o;
    o.tMax = tMax;
    o.accuracy = a;
    o.precision = p;
    return o;
}

} // namespace test
