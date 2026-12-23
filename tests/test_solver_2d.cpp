// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Mirror AI, Corp.

// Holonomic vehicle and double integrator against closed-form solutions.
//
// Tolerances are about twice the measured error, so a change that makes a
// scheme noticeably less accurate fails here.

#include "harness.hpp"

#include <algorithm>
#include <cstring>
#include <limits>

using namespace test;
using hjb::AccuracyLevel;
using hjb::ArrayND;
using hjb::Grid;
using hjb::SolveOptions;
using hjb::SolveResult;
using hjb::gpu::solveGPU_DoubleIntegrator2D;
using hjb::gpu::solveGPU_HolonomicL2;

namespace {

const double kInf = std::numeric_limits<double>::infinity();
const double kNaN = std::numeric_limits<double>::quiet_NaN();

struct Level { AccuracyLevel a; const char* name; };
const Level kLevels[] = {{AccuracyLevel::Low, "first order"}, {AccuracyLevel::Medium, "ENO2"},
                         {AccuracyLevel::VeryHigh, "WENO5"}};

/// Fills an array with fn(coordinates).
template <typename Fn>
ArrayND sample(const Grid& g, Fn&& fn) {
    ArrayND v(g);
    forEachPoint(g, [&](int i, const double* x) { v[i] = fn(x); });
    return v;
}

/// worst = max(worst, error), where NaN counts as an infinite error.
void keepLargest(double& worst, double error) {
    if (!(error <= worst)) worst = std::isnan(error) ? kInf : error;
}

/// Largest |TTR - exact| over the cells where exact(x) lies in [t_lo, t_hi].
/// A cell that should be reached but is not counts as an infinite error.
template <typename Fn>
double maxTtrError(const Grid& g, const SolveResult& r, double t_lo, double t_hi, Fn&& exact) {
    double worst = 0.0;
    forEachPoint(g, [&](int i, const double* x) {
        const double t = exact(x);
        if (t >= t_lo && t <= t_hi) keepLargest(worst, std::fabs(r.ttr[i] - t));
    });
    return worst;
}

double maxDifference(const ArrayND& a, const ArrayND& b) {
    if (a.size() != b.size()) return kInf;
    double worst = 0.0;
    for (int i = 0; i < a.size(); ++i)
        if (a[i] != b[i]) keepLargest(worst, std::fabs(a[i] - b[i]));   // equal infinities count as 0
    return worst;
}

/// Cells that are inside one set and outside the other.
int cellsThatDiffer(const ArrayND& a, const ArrayND& b) {
    int n = 0;
    for (int i = 0; i < a.size(); ++i) n += (a[i] <= 0) != (b[i] <= 0);
    return n;
}

/// Cells where "V <= 0 at the end" and "has a finite TTR" disagree.
int inconsistentCells(const SolveResult& r) {
    int n = 0;
    for (int i = 0; i < r.ttr.size(); ++i) n += (r.final_data[i] <= 0) != std::isfinite(r.ttr[i]);
    return n;
}

/// Minimum time to the origin for x1' = x2, x2' = u, |u| <= U: full thrust one
/// way, then the other, switching on the parabola x1 = -x2 |x2| / (2 U).
double timeToOrigin(double x1, double x2, double U) {
    if (x1 + x2 * std::fabs(x2) / (2 * U) < 0) { x1 = -x1; x2 = -x2; }
    return (x2 + 2 * std::sqrt(std::max(0.0, 0.5 * x2 * x2 + U * x1))) / U;
}

/// Minimum time until x1 = 0 for a start at x1 >= 0: full thrust towards it.
double timeToWall(double x1, double x2, double U) {
    return (x2 + std::sqrt(x2 * x2 + 2 * U * std::max(0.0, x1))) / U;
}

/// Minimum time until |x1| <= r, from either side.
double timeToStrip(double x1, double x2, double r, double U) {
    if (std::fabs(x1) <= r) return 0;
    return x1 > 0 ? timeToWall(x1 - r, x2, U) : timeToWall(-x1 - r, -x2, U);
}

/// Minimum time until |(x1, x2)| <= r, or infinity if that takes longer than
/// t_max. The states reachable in exactly time t form a convex set; its distance
/// from the origin is the maximum over unit vectors d of
///     d . (x1 + x2 t, x2) - U * integral_0^t |d1 s + d2| ds.
/// Scanned over 360 directions, which is exact to 4e-5, and bisected in t.
double timeToDisk(double x1, double x2, double r, double U, double t_max) {
    auto distance = [&](double t) {
        double best = 0;
        for (int k = 0; k < 360; ++k) {
            const double a = (k + 0.5) * M_PI / 180, d1 = std::cos(a), d2 = std::sin(a), e = d1 * t + d2;
            const double integral = (e * std::fabs(e) - d2 * std::fabs(d2)) / (2 * d1);
            best = std::max(best, d1 * (x1 + x2 * t) + d2 * x2 - U * integral);
        }
        return best;
    };
    if (std::hypot(x1, x2) <= r) return 0;
    for (int k = 1; k <= 60; ++k) {
        double hi = t_max * k / 60, lo = t_max * (k - 1) / 60;
        if (distance(hi) > r) continue;
        for (int i = 0; i < 16; ++i) (distance(0.5 * (lo + hi)) <= r ? hi : lo) = 0.5 * (lo + hi);
        return hi;
    }
    return kInf;
}

} // namespace

// ---- holonomic vehicle ---------------------------------------------------------

// Speed u, disk target of radius r: TTR(x) = (|x| - r) / u. The grid is not
// square, not centred and has a different spacing on each axis.
HJB_TEST(holonomic_ttr_matches_distance) {
    const Grid g = Grid::create(2, {-1, -0.6}, {1.2, 1}, {111, 65}, {E, E});
    const ArrayND v0 = hjb::shapeSphere(g, {0.1, 0.1}, 0.1);
    const double u = 0.8;
    auto exact = [&](const double* x) { return (std::hypot(x[0] - 0.1, x[1] - 0.1) - 0.1) / u; };
    const double tol[] = {0.075, 0.0075, 0.0004};
    for (int k = 0; k < 3; ++k) {
        const SolveResult r = solveGPU_HolonomicL2(g, v0, options(0.8, kLevels[k].a), u);
        const double e = maxTtrError(g, r, 0.05, 0.6, exact);
        CHECK(e < tol[k], "%s: max TTR error %.6f (limit %g)", kLevels[k].name, e, tol[k]);
        CHECK(std::fabs(r.final_time - 0.8) < 1e-12, "%s: final time %.15g", kLevels[k].name, r.final_time);
        CHECK(inconsistentCells(r) == 0, "%s: %d cells with contradicting V and TTR", kLevels[k].name, inconsistentCells(r));
    }
    const SolveResult a = solveGPU_HolonomicL2(g, v0, options(0.3, AccuracyLevel::VeryHigh), u);
    const SolveResult b = solveGPU_HolonomicL2(g, v0, options(0.3, AccuracyLevel::High), u);
    CHECK(maxDifference(a.final_data, b.final_data) == 0, "High is the same scheme as VeryHigh");
}

// The error must fall with the grid spacing at the rate of the scheme.
HJB_TEST(holonomic_converges) {
    const double u = 0.8;
    auto exact = [&](const double* x) { return (std::hypot(x[0], x[1]) - 0.2) / u; };
    const double order[] = {0.9, 1.7, 4.5}, finest[] = {0.02, 0.00055, 2.5e-7};
    for (int k = 0; k < 3; ++k) {
        double e[3];
        for (int m = 0; m < 3; ++m) {
            const Grid g = square(40 * (1 << m) + 1);
            const SolveResult r = solveGPU_HolonomicL2(g, hjb::shapeSphere(g, {0, 0}, 0.2), options(0.7, kLevels[k].a), u);
            e[m] = maxTtrError(g, r, 0.05, 0.6, exact);
        }
        const double p1 = std::log2(e[0] / e[1]), p2 = std::log2(e[1] / e[2]);
        CHECK(p2 > order[k] && e[2] < finest[k], "%s: max TTR error %.3g, %.3g, %.3g for N = 41, 81, 161, order %.2f, %.2f",
              kLevels[k].name, e[0], e[1], e[2], p1, p2);
    }
}

// Exchanging the axes of the problem must exchange the axes of the result.
HJB_TEST(holonomic_treats_both_axes_alike) {
    const Grid g = Grid::create(2, {-1, -0.5}, {1, 0.7}, {60, 37}, {P, E});
    const Grid h = Grid::create(2, {-0.5, -1}, {0.7, 1}, {37, 60}, {E, P});
    auto shape = [](double x, double y) { return std::hypot(std::sin(M_PI * x) / M_PI, y - 0.1) - 0.15 + 0.05 * y; };
    const ArrayND v = sample(g, [&](const double* x) { return shape(x[0], x[1]); });
    const ArrayND w = sample(h, [&](const double* x) { return shape(x[1], x[0]); });
    for (const Level& l : kLevels) {
        const SolveResult a = solveGPU_HolonomicL2(g, v, options(0.4, l.a), 0.9);
        const SolveResult b = solveGPU_HolonomicL2(h, w, options(0.4, l.a), 0.9);
        double worst = 0;
        for (int i = 0; i < 60; ++i)
            for (int j = 0; j < 37; ++j) keepLargest(worst, std::fabs(a.final_data[i * 37 + j] - b.final_data[j * 60 + i]));
        CHECK(worst < 1e-13, "%s: largest difference %.2g", l.name, worst);
    }
}

// A target on the seam of a periodic axis is the same problem as one in the
// middle. On the other axis nothing may wrap.
HJB_TEST(holonomic_wraps_periodic_axes) {
    const double u = 0.7;
    const hjb::BoundaryType rules[][2] = {{P, P}, {P, E}, {E, P}};
    for (const Level& l : kLevels) {
        for (const auto& rule : rules) {
            const bool wrap0 = rule[0] == P, wrap1 = rule[1] == P;
            const Grid g = Grid::create(2, {0, 0}, {2, 1}, {80, 50}, {rule[0], rule[1]});
            auto distance = [&](const double* x, double c0, double c1) {
                const double d0 = x[0] - c0, d1 = x[1] - c1;
                return std::hypot(wrap0 ? std::remainder(d0, 2.0) : d0, wrap1 ? std::remainder(d1, 1.0) : d1);
            };
            // Half a period away on the periodic axes; at the edge on the other.
            const double c0 = wrap0 ? 1 : 0, c1 = wrap1 ? 0.5 : 0;
            const ArrayND mid = sample(g, [&](const double* x) { return distance(x, c0, c1) - 0.1; });
            const ArrayND seam = sample(g, [&](const double* x) { return distance(x, 0, 0) - 0.1; });
            const SolveResult a = solveGPU_HolonomicL2(g, mid, options(1.0, l.a), u);
            const SolveResult b = solveGPU_HolonomicL2(g, seam, options(1.0, l.a), u);
            double worst = 0;
            for (int i = 0; i < 80; ++i)
                for (int j = 0; j < 50; ++j)
                    keepLargest(worst, std::fabs(a.final_data[i * 50 + j] -
                                                      b.final_data[(i + 40 * wrap0) % 80 * 50 + (j + 25 * wrap1) % 50]));
            CHECK(worst < 1e-11, "%s, periodic %d %d: seam and middle differ by %.2g in V", l.name, wrap0, wrap1, worst);
            const double e = maxTtrError(g, b, 0.05, 0.9, [&](const double* x) { return (distance(x, 0, 0) - 0.1) / u; });
            const double tol = l.a == AccuracyLevel::Low ? 0.1 : l.a == AccuracyLevel::Medium ? 0.028 : 0.018;
            CHECK(e < tol, "%s, periodic %d %d: max TTR error %.5f (limit %g)", l.name, wrap0, wrap1, e, tol);
        }
    }
}

// The smallest grids: the stencil is wider than the axis. Nothing varies along
// the narrow axis, so every width must give the answer of a wide one.
HJB_TEST(holonomic_on_narrow_grids) {
    const double h = 0.05;
    for (const Level& l : kLevels) {
        for (hjb::BoundaryType b : {E, P, C}) {
            double worst = 0;
            ArrayND wide;
            for (int n : {20, 2, 3, 4, 5, 6, 7}) {
                const double span = h * (b == P ? n : n - 1);   // the same spacing for every n
                const Grid g = Grid::create(2, {-1, 0}, {1, span}, {50, n}, {E, b});
                const ArrayND v0 = sample(g, [](const double* x) { return std::fabs(x[0]) - 0.2 + 0.1 * std::sin(4 * x[0]); });
                const SolveResult r = solveGPU_HolonomicL2(g, v0, options(0.5, l.a), 1.0);
                if (n == 20) wide = r.final_data;
                for (int i = 0; i < 50; ++i)
                    for (int j = 0; j < n; ++j) keepLargest(worst, std::fabs(r.final_data[i * n + j] - wide[i * 20]));
            }
            CHECK(worst < 1e-12, "%s, boundary type %d: largest difference %.2g", l.name, int(b), worst);
        }
    }
}

/// The same obstacle as two values.
static std::vector<double> asMask(std::vector<double> v, double inside, double outside) {
    for (double& x : v) x = x > 0 ? inside : outside;
    return v;
}

static std::vector<double> scaled(std::vector<double> v, double factor) {
    for (double& x : v) x *= factor;
    return v;
}

// Walls five cells thick with doorways two and three cells wide, in all the forms
// in which obstacles are likely to be given, right or wrong. Within T nothing beyond r + T can be reached.
HJB_TEST(narrow_doorways_are_no_targets) {
    const Grid g = square(201, 1.0, C);
    const ArrayND v0 = hjb::shapeSphere(g, {-0.6, -0.6}, 0.1);
    const double T = 0.3, h = g.dx[0];
    for (int width : {2, 3}) {
        std::vector<double> wall(g.total_points, -kInf);
        // Doors at the cells 50, 51 (, 52) and 150, 151 (, 152) of each wall.
        const double ends[] = {-2, -0.5 - h / 2, -0.5 + (width - 0.5) * h, 0.5 - h / 2, 0.5 + (width - 0.5) * h, 2};
        for (int k = 0; k < 6; k += 2) {
            const double w = 2.5 * h, lo = ends[k], hi = ends[k + 1];
            const ArrayND upright = hjb::shapeRectangle(g, {-w, lo}, {w, hi}), level = hjb::shapeRectangle(g, {lo, -w}, {hi, w});
            for (std::size_t i = 0; i < wall.size(); ++i) wall[i] = std::max({wall[i], -upright[int(i)], -level[int(i)]});
        }
        std::vector<double> blurred = wall;
        for (double& x : blurred) x = std::tanh(x / h);
        const hjb::ObstacleDistance computed = hjb::obstacleDistance(g, maskOf(wall));
        struct { const char* name; std::vector<double> sdf; bool in_v0; } forms[] = {
            {"distance", wall, false}, {"distance, V0 raised inside", wall, true},
            {"ObstacleMask", computed.values(), false}, {"ObstacleMask, V0 raised inside", computed.values(), true},
            {"obstacleDistance()", computed.values(), false}, {"obstacleDistance(), V0 raised inside", computed.values(), true},
            // Not distances, but given as such.
            {"mask +-1", asMask(wall, 1, -1), false}, {"mask +-1e6", asMask(wall, 1e6, -1e6), false},
            {"mask 1, -inf", asMask(wall, 1, -kInf), false}, {"mask +-1e6 also in V0", asMask(wall, 1e6, -1e6), true},
            {"distance in cells", scaled(wall, 1 / h), false}, {"distance x 0.001", scaled(wall, 1e-3), false}, {"blurred mask", blurred, false}};
        for (const auto& form : forms) {
            SolveOptions o = options(T);
            if (std::strstr(form.name, "ObstacleMask")) o.obstacles = maskOf(wall);
            else if (std::strstr(form.name, "obstacleDistance")) o.obstacles = computed;
            else o.obstacles = hjb::ObstacleDistance(form.sdf);
            ArrayND start = v0;
            if (form.in_v0) for (int i = 0; i < v0.size(); ++i) if (form.sdf[i] > 0) start[i] = 1e6;
            for (int solver = 0; solver < 4; ++solver) {
                o.accuracy = solver < 3 ? kLevels[solver].a : AccuracyLevel::VeryHigh;
                const SolveResult r = solver < 3 ? solveGPU_HolonomicL2(g, start, o, 1.0) : solveGPU_DoubleIntegrator2D(g, start, o, 1.0);
                // The double integrator moves at up to |(x2, u)| <= sqrt(2) here.
                const double reach = solver < 3 ? T : std::sqrt(2.0) * T;
                int wrong = 0, below = 0;
                for (int i = 0; i < v0.size(); ++i) {
                    wrong += r.final_data[i] <= 0 && v0[i] > reach + 2 * h;
                    below += r.final_data[i] < form.sdf[i];
                }
                CHECK(wrong == 0 && below == 0 && cellsInside(r.final_data) > cellsInside(v0),
                      "%s, doors of %d cells, %s: %d cells reached, %d out of reach, V below the distance in %d",
                      solver < 3 ? kLevels[solver].name : "double integrator", width, form.name, cellsInside(r.final_data), wrong, below);
            }
        }
    }
}

// Along a corridor between masks the front must not outrun the vehicle, also
// where the corridor runs at an angle to the grid.
HJB_TEST(corridors_between_masks_keep_the_speed) {
    const Grid g = square(201, 1.0, C);
    const double T = 0.8;
    for (int width : {2, 3, 4}) {
        for (double degrees : {0.0, 27.0}) {
            const double c = std::cos(degrees * M_PI / 180), s = std::sin(degrees * M_PI / 180);
            const ArrayND v0 = hjb::shapeSphere(g, {-0.85 * c, -0.85 * s}, 0.08);
            SolveOptions o = options(T);
            std::vector<bool> blocked(g.total_points);
            forEachPoint(g, [&](int i, const double* x) {
                const double along = c * x[0] + s * x[1], across = c * x[1] - s * x[0];
                blocked[i] = along > -0.7 && std::fabs(across) > 0.5 * width * g.dx[0];
            });
            o.obstacles = hjb::ObstacleMask(blocked);
            const SolveResult r = solveGPU_HolonomicL2(g, v0, o, 1.0);
            int early = 0;
            double farthest = 0.0;
            for (int i = 0; i < v0.size(); ++i) {
                early += r.ttr[i] < v0[i] - 2 * g.dx[0];
                if (std::isfinite(r.ttr[i])) farthest = std::max(farthest, v0[i]);
            }
            CHECK(early == 0 && farthest > 0.3, "%d cells wide at %.0f degrees: %d cells reached too early, the front gets %.2f far in %.1f",
                  width, degrees, early, farthest, T);
        }
    }
}

// A dip in V that stays above zero keeps its depth: V(x, t) is the smallest V0
// within t of x. Without restrictUpdate the dissipation lifts its tip, by less
// than half a cell with WENO5, and nothing may lift it further.
HJB_TEST(positive_minimum_is_not_lifted) {
    const Grid g = square(81);
    const ArrayND v0 = sample(g, [](const double* x) { return 0.3 + std::hypot(x[0], x[1]); });
    const double lift[] = {0.0251, 0.0155, 0.0095};
    for (int k = 0; k < 3; ++k) {
        SolveOptions o = options(0.4, kLevels[k].a);
        o.restrictUpdate = false;
        const SolveResult r = solveGPU_HolonomicL2(g, v0, o, 1.0);
        const double lowest = *std::min_element(r.final_data.hostVec().begin(), r.final_data.hostVec().end());
        CHECK(lowest >= 0.3 && lowest < 0.3 + lift[k], "%s: lowest V %.6f (exact 0.3)", kLevels[k].name, lowest);
    }
}

// V0 far from the target is not touched: here it grows with the square of the
// distance, to more than a thousand times its change across the front.
HJB_TEST(holonomic_quadratic_v0) {
    const Grid g = square(201);
    const double r2 = 9 * g.dx[0] * g.dx[0], T = 0.2;
    const ArrayND v0 = sample(g, [&](const double* x) { return x[0] * x[0] + x[1] * x[1] - r2; });
    const SolveResult r = solveGPU_HolonomicL2(g, v0, options(T), 1.0);
    double worst = 0;
    forEachPoint(g, [&](int i, const double* x) {
        const double d = std::hypot(x[0], x[1]), exact = d > T ? (d - T) * (d - T) - r2 : -r2;
        if (std::fabs(d - T) > 5 * g.dx[0]) keepLargest(worst, std::fabs(r.final_data[i] - exact));
    });
    CHECK(worst < 1e-3, "max error in V %.1e", worst);
}

// V0 is positive everywhere and falls towards one of the four edges. Extrapolate
// continues the slope beyond the edge, so V = V0 - 0.5 u s reaches zero although
// the grid holds no target. ExtrapolateClamped keeps min V0 = 0.2.
HJB_TEST(holonomic_boundary_rules) {
    for (const Level& l : kLevels) {
        double error = 0, lowest = kInf, highest = -kInf;
        int reached = 0;
        for (int edge = 0; edge < 4; ++edge) {
            const int axis = edge / 2;
            const double side = edge % 2 ? 1 : -1;
            for (hjb::BoundaryType b : {E, C}) {
                const Grid g = Grid::create(2, {-1, -1}, {1, 1}, {41, 31}, {b, b});
                const ArrayND v0 = sample(g, [&](const double* x) { return 0.2 + 0.5 * (1 - side * x[axis]); });
                const SolveResult r = solveGPU_HolonomicL2(g, v0, options(0.8, l.a), 1.0);
                if (b == E) {
                    for (int i = 0; i < v0.size(); ++i) keepLargest(error, std::fabs(r.final_data[i] - (v0[i] - 0.4)));
                } else {
                    const double low = *std::min_element(r.final_data.hostVec().begin(), r.final_data.hostVec().end());
                    lowest = std::min(lowest, low);
                    highest = std::max(highest, low);
                    reached += cellsInside(r.final_data);
                }
            }
        }
        // A negative V that falls outwards goes on falling under both rules.
        double negative = 0;
        for (hjb::BoundaryType b : {E, C}) {
            const Grid g = Grid::create(2, {-1, -1}, {1, 1}, {41, 31}, {b, b});
            const ArrayND v0 = sample(g, [](const double* x) { return 0.2 - 0.5 * (1 + x[0]); });
            const SolveResult r = solveGPU_HolonomicL2(g, v0, options(0.8, l.a), 1.0);
            forEachPoint(g, [&](int i, const double* x) {
                if (x[0] > -0.1) keepLargest(negative, std::fabs(r.final_data[i] - (v0[i] - 0.4)));
            });
        }
        CHECK(negative < 1e-12, "%s, V < 0 at the edge: max error %.2g against V0 - 0.4", l.name, negative);
        // WENO5 undershoots a little at the kink that clamping makes at the edge.
        const double tol = l.a == AccuracyLevel::VeryHigh ? 1e-4 : 1e-12;
        CHECK(error < 1e-12, "%s, Extrapolate: max error %.2g against V0 - 0.4", l.name, error);
        CHECK(std::fabs(lowest - 0.2) < tol && std::fabs(highest - 0.2) < tol && reached == 0,
              "%s, ExtrapolateClamped: lowest V %.6f to %.6f, expected 0.2; %d cells reached", l.name, lowest, highest, reached);
    }
}

// ---- double integrator -----------------------------------------------------------

// Round target of radius 0.3 around the origin, off the centre of the grid.
HJB_TEST(double_integrator_time_to_disk) {
    const double U = 0.8, r0 = 0.3, T = 1.0;
    const Grid g = Grid::create(2, {-1.4, -1.5}, {1.6, 1.7}, {61, 65}, {E, E});
    const SolveResult r = solveGPU_DoubleIntegrator2D(g, hjb::shapeSphere(g, {0, 0}, r0), options(T), U);
    double worst = 0;
    int compared = 0, missed = 0, false_hits = 0;
    forEachPoint(g, [&](int i, const double* x) {
        if (i % 3 || std::fabs(x[0]) > 1 || std::fabs(x[1]) > 0.9) return;
        const double t = timeToDisk(x[0], x[1], r0, U, 1.2);
        if (t > T + 0.03) false_hits += r.final_data[i] <= 0;
        if (t > T - 0.03) return;
        ++compared;
        if (std::isfinite(r.ttr[i])) keepLargest(worst, std::fabs(r.ttr[i] - t));
        else ++missed;
    });
    CHECK(worst < 0.045, "max TTR error %.4f over %d cells", worst, compared);
    CHECK(compared > 200 && missed == 0 && false_hits == 0, "%d reachable cells missed, %d reached that are out of reach",
          missed, false_hits);
    CHECK(inconsistentCells(r) == 0, "%d cells with contradicting V and TTR", inconsistentCells(r));
}

// The target is the set of states that can be brought to rest at the origin
// within T0, {x : T(x) <= T0}, with T(x) = timeToOrigin(x). Along the optimal
// path T falls at rate 1 and no control makes it fall faster, so the time to
// reach this target is exactly T(x) - T0. T has a vertical tangent on the
// switching curve, where no grid method is accurate. States near it are left
// out, and so are those close enough to the edge of the grid to feel it.
HJB_TEST(double_integrator_time_to_origin) {
    const double U = 0.8, T0 = 1.5, T = 1.2;
    const Grid g = Grid::create(2, {-2, -2.4}, {1.8, 2.6}, {77, 101}, {E, E});
    const ArrayND v0 = sample(g, [&](const double* x) { return timeToOrigin(x[0], x[1], U) - T0; });
    const SolveResult r = solveGPU_DoubleIntegrator2D(g, v0, options(T), U);
    double worst = 0;
    int compared = 0, false_hits = 0;
    forEachPoint(g, [&](int i, const double* x) {
        const double turn = std::fabs(x[0] + x[1] * std::fabs(x[1]) / (2 * U));   // where the first arc turns round
        if (turn < 0.2 || turn > 1.5 || std::fabs(x[0]) > 1.2) return;
        if (v0[i] > T + 0.03) false_hits += r.final_data[i] <= 0;
        if (v0[i] < 0.03 || v0[i] > T - 0.03) return;
        ++compared;
        keepLargest(worst, std::fabs(r.ttr[i] - v0[i]));
    });
    CHECK(worst < 0.05 && compared > 800, "max TTR error %.4f over %d cells", worst, compared);
    CHECK(false_hits == 0, "%d cells reached that are out of reach", false_hits);
}

// Where V0 = f(x1) grows with x1 the control always brakes, u = -U, and
// V(x, s) = f(x1 + x2 s - U s^2 / 2). This solution is smooth, so the error must
// fall at the rate of the scheme: third order in time, fifth in space.
HJB_TEST(double_integrator_converges) {
    const double U = 0.8, T = 0.4;
    double e[3];
    for (int m = 0; m < 3; ++m) {
        const int n = 20 * (1 << m) + 1;
        const Grid g = Grid::create(2, {-1.5, -2}, {1.4, 1.8}, {n, n}, {E, E});
        const ArrayND v0 = sample(g, [&](const double* x) { return std::sin(x[0]); });
        SolveOptions o = options(T);
        o.restrictUpdate = false;
        const SolveResult r = solveGPU_DoubleIntegrator2D(g, v0, o, U);
        e[m] = 0;
        forEachPoint(g, [&](int i, const double* x) {   // away from the edges, where V is extrapolated
            if (std::fabs(x[0]) < 0.5 && std::fabs(x[1]) < 1)
                keepLargest(e[m], std::fabs(r.final_data[i] - std::sin(x[0] + x[1] * T - 0.5 * U * T * T)));
        });
    }
    CHECK(std::log2(e[1] / e[2]) > 3 && e[2] < 3e-7, "max error of V %.3g, %.3g, %.3g for N = 21, 41, 81, order %.2f, %.2f",
          e[0], e[1], e[2], std::log2(e[0] / e[1]), std::log2(e[1] / e[2]));
}

// Target |x1| <= r at any velocity: full thrust towards it is optimal.
HJB_TEST(double_integrator_time_to_strip) {
    const double U = 0.8, r0 = 0.21;
    const Grid g = Grid::create(2, {-1.5, -2}, {1.5, 2}, {81, 81}, {E, E});
    const ArrayND v0 = sample(g, [&](const double* x) { return std::fabs(x[0]) - r0; });
    const SolveResult r = solveGPU_DoubleIntegrator2D(g, v0, options(0.8), U);
    const double e = maxTtrError(g, r, 0.05, 0.7, [&](const double* x) {
        return std::fabs(x[1]) < 1.2 ? timeToStrip(x[0], x[1], r0, U) : -1; });
    CHECK(e < 0.005, "max TTR error %.5f", e);
}

// Position on a ring of length 2, with the target in the middle or on the seam.
HJB_TEST(double_integrator_on_a_ring) {
    const double U = 0.5, r0 = 0.11;
    const Grid g = Grid::create(2, {-1, -2}, {1, 2}, {80, 121}, {P, E});
    auto solve = [&](double centre) {
        const ArrayND v0 = sample(g, [&](const double* x) { return std::fabs(std::remainder(x[0] - centre, 2.0)) - r0; });
        return solveGPU_DoubleIntegrator2D(g, v0, options(1.2), U);
    };
    const SolveResult mid = solve(0), seam = solve(-1);
    double worst = 0;
    for (int i = 0; i < 80; ++i)
        for (int j = 0; j < 121; ++j)
            keepLargest(worst, std::fabs(mid.final_data[i * 121 + j] - seam.final_data[(i + 40) % 80 * 121 + j]));
    CHECK(worst < 1e-12, "target on the seam and in the middle differ by %.2g in V", worst);
    // The nearest of the target's images in either direction.
    const double e = maxTtrError(g, seam, 0.05, 1.1, [&](const double* x) {
        double t = kInf;
        for (int k = -2; k <= 2; ++k) t = std::min(t, timeToStrip(x[0] + 1 + 2 * k, x[1], r0, U));
        return std::fabs(x[1]) <= 1.2 ? t : -1; });
    CHECK(e < 0.01, "max TTR error %.5f", e);
}

// Without control the state only drifts, x1(s) = x1 + x2 s.
HJB_TEST(double_integrator_without_control_drifts) {
    const double r0 = 0.21;
    const Grid g = Grid::create(2, {-1.5, -0.5}, {1.5, 1.5}, {121, 41}, {E, E});
    const ArrayND v0 = sample(g, [&](const double* x) { return std::fabs(x[0]) - r0; });
    const SolveResult r = solveGPU_DoubleIntegrator2D(g, v0, options(1.0), 0.0);
    double worst = 0;
    int false_hits = 0;
    forEachPoint(g, [&](int i, const double* x) {
        const double distance = std::fabs(x[0]) - r0, closing = x[0] > 0 ? -x[1] : x[1];
        const double t = distance <= 0 ? 0 : closing > 0 ? distance / closing : kInf;
        if (t > 1.03) false_hits += std::isfinite(r.ttr[i]);
        if (t < 0.97) keepLargest(worst, std::fabs(r.ttr[i] - t));
    });
    CHECK(worst < 0.01, "max TTR error %.5f", worst);
    CHECK(false_hits == 0, "%d cells reached that drift past or away", false_hits);
}

// restrictUpdate = false gives the states that can be in the target at exactly
// time s. For the target |x1| <= r these are |x1 + x2 s| <= r + U s^2 / 2, and
// target_sdf = V0 turns the set back into the tube.
HJB_TEST(double_integrator_set_at_exact_time) {
    const double U = 0.5, r0 = 0.2, T = 0.8;
    const Grid g = Grid::create(2, {-2, -1.5}, {2, 1.5}, {161, 121}, {E, E});
    const ArrayND v0 = sample(g, [&](const double* x) { return std::fabs(x[0]) - r0; });
    SolveOptions o = options(T);
    const SolveResult tube = solveGPU_DoubleIntegrator2D(g, v0, o, U);
    o.restrictUpdate = false;
    const SolveResult set = solveGPU_DoubleIntegrator2D(g, v0, o, U);
    o.target_sdf = v0.hostVec();
    const SolveResult with_target = solveGPU_DoubleIntegrator2D(g, v0, o, U);
    double worst = 0;
    int left = 0;
    forEachPoint(g, [&](int i, const double* x) {
        const double centre = std::fabs(x[0] + x[1] * T), reach = 0.5 * U * T * T;
        if (std::fabs(x[1]) < 1 && centre > reach + 0.1 && centre < 1)
            keepLargest(worst, std::fabs(set.final_data[i] - (centre - reach - r0)));
        left += v0[i] <= 0 && set.final_data[i] > 0;
    });
    CHECK(worst < 1e-3, "max error of V %.2g", worst);
    CHECK(left > 100, "%d cells of the target have left the set", left);
    CHECK(cellsInside(tube.final_data) > cellsInside(set.final_data), "tube %d cells, set %d cells",
          cellsInside(tube.final_data), cellsInside(set.final_data));
    CHECK(cellsThatDiffer(tube.final_data, with_target.final_data) <= 10, "with a target term %d cells, %d not as in the tube",
          cellsInside(with_target.final_data), cellsThatDiffer(tube.final_data, with_target.final_data));
}

// ---- obstacle and target terms -----------------------------------------------------

// Target at the lower left, a wall that rises from the bottom edge to y = 0.3,
// and starts at the lower right: the shortest way leads over both top corners.
HJB_TEST(holonomic_detour_around_a_wall) {
    const Grid g = square(101);
    const double half = 0.06, top = 0.3, cx = -0.5, cy = -0.5, r0 = 0.1;
    const ArrayND v0 = hjb::shapeSphere(g, {cx, cy}, r0);
    SolveOptions o = options(2.6);
    const std::vector<double> wall = sample(g, [&](const double* x) {   // positive inside
        const double dx = std::fabs(x[0]) - half, dy = x[1] - top;
        return -(dx > 0 && dy > 0 ? std::hypot(dx, dy) : std::max(dx, dy));
    }).hostVec();
    o.obstacles = hjb::ObstacleDistance(wall);
    const double behind = 2 * half + std::hypot(-half - cx, top - cy) - r0;   // from the right corner on
    const double tol[] = {0.4, 0.15, 0.09};
    for (int k = 0; k < 3; ++k) {
        o.accuracy = kLevels[k].a;
        const SolveResult r = solveGPU_HolonomicL2(g, v0, o, 1.0);
        int in_wall = 0;
        for (int i = 0; i < v0.size(); ++i) in_wall += wall[i] > 0 && (r.final_data[i] <= 0 || std::isfinite(r.ttr[i]));
        const double e = maxTtrError(g, r, 0, 2.4, [&](const double* x) {
            return x[0] > half + 0.05 && x[1] < top ? std::hypot(x[0] - half, x[1] - top) + behind : -1; });
        CHECK(in_wall == 0, "%s: %d cells reached inside the wall", kLevels[k].name, in_wall);
        CHECK(e < tol[k], "%s: max TTR error %.4f behind the wall (limit %g)", kLevels[k].name, e, tol[k]);
        CHECK(inconsistentCells(r) == 0, "%s: %d cells with contradicting V and TTR", kLevels[k].name, inconsistentCells(r));
    }
}

// An obstacle that covers the whole target leaves nothing to reach. Its edge is
// half a cell or more outside that of the target.
HJB_TEST(covered_target_is_never_reached) {
    const Grid g = square(101);
    const ArrayND v0 = hjb::shapeSphere(g, {0, 0}, 0.1);
    int reached = 0, solves = 0;
    for (double q : {0.11, 0.115, 0.12, 0.125, 0.13, 0.2}) {
        for (bool with_target : {false, true}) {
            SolveOptions o = options(1.0);
            o.obstacles = hjb::ObstacleDistance(negated(hjb::shapeSphere(g, {0, 0}, q).hostVec()));
            if (with_target) o.target_sdf = v0.hostVec();
            auto count = [&](const SolveResult& r) {
                for (int i = 0; i < v0.size(); ++i) reached += r.final_data[i] <= 0 || std::isfinite(r.ttr[i]);
                ++solves;
            };
            for (const Level& l : kLevels) { o.accuracy = l.a; count(solveGPU_HolonomicL2(g, v0, o, 1.0)); }
            count(solveGPU_DoubleIntegrator2D(g, v0, o, 1.0));
        }
    }
    CHECK(reached == 0, "%d cells reached in %d solves", reached, solves);
}

// Where the two overlap the obstacle wins, in V and in TTR.
HJB_TEST(obstacle_wins_over_target) {
    const Grid g = square(101);
    const ArrayND v0 = hjb::shapeSphere(g, {0, 0}, 0.2), wall = hjb::shapeSphere(g, {0.2, 0}, 0.2);
    SolveOptions o = options(0.5);
    o.obstacles = hjb::ObstacleDistance(negated(wall.hostVec()));
    for (bool with_target : {false, true}) {
        if (with_target) o.target_sdf = v0.hostVec();
        const SolveResult r[] = {solveGPU_HolonomicL2(g, v0, o, 1.0), solveGPU_DoubleIntegrator2D(g, v0, o, 1.0)};
        for (const SolveResult& s : r) {
            int inside = 0, start = 0;
            for (int i = 0; i < v0.size(); ++i) {
                inside += wall[i] < 0 && (s.final_data[i] <= 0 || std::isfinite(s.ttr[i]));
                start += v0[i] <= 0 && wall[i] > 0 && s.ttr[i] != 0;
            }
            CHECK(inside == 0 && start == 0 && inconsistentCells(s) == 0,
                  "%d obstacle cells reached, %d free target cells without TTR 0, %d contradictions", inside, start, inconsistentCells(s));
        }
    }
}

// target_sdf adds a second target. Unused entries may be infinite.
HJB_TEST(target_term_adds_a_target) {
    const Grid g = square(101);
    const ArrayND v0 = hjb::shapeSphere(g, {-0.5, 0}, 0.1), second = hjb::shapeSphere(g, {0.5, 0.2}, 0.15);
    SolveOptions o = options(1.0);
    const SolveResult plain = solveGPU_HolonomicL2(g, v0, o, 1.0);
    o.target_sdf = second.hostVec();
    const SolveResult r = solveGPU_HolonomicL2(g, v0, o, 1.0);
    const double e = maxTtrError(g, r, 0.05, 0.9, [&](const double* x) {
        return std::min(std::hypot(x[0] + 0.5, x[1]) - 0.1, std::hypot(x[0] - 0.5, x[1] - 0.2) - 0.15); });
    CHECK(e < 0.0085, "max TTR error %.5f against the nearer of two targets", e);
    int late = 0;
    for (int i = 0; i < v0.size(); ++i) late += second[i] <= 0 && r.ttr[i] != 0;
    CHECK(late == 0, "%d cells of the second target without TTR 0", late);

    o.target_sdf.assign(g.total_points, kInf);
    const hjb::ObstacleMask nothing(std::vector<bool>(g.total_points));
    for (int form = 0; form < 4; ++form) {
        if (form == 0) o.obstacles = hjb::ObstacleDistance(std::vector<double>(g.total_points, -kInf));
        else if (form == 1) o.obstacles = nothing;
        else if (form == 2) o.obstacles = hjb::obstacleDistance(g, nothing);
        else o.obstacles = hjb::ObstacleMask();
        const SolveResult unused = solveGPU_HolonomicL2(g, v0, o, 1.0);
        CHECK(maxDifference(unused.final_data, plain.final_data) == 0 && maxDifference(unused.ttr, plain.ttr) == 0,
              "infinite entries and obstacles without a blocked point change nothing (%d)", form);
    }
}

// ---- options ---------------------------------------------------------------------

namespace {
struct Scheme {
    const char* name;
    SolveResult (*solve)(const Grid&, const ArrayND&, const SolveOptions&, double);
    AccuracyLevel accuracy;
    double scale_tol;   // see solvers_2d_do_not_depend_on_the_scale_of_v0
    int scale_cells;
};
const Scheme kSchemes[] = {
    {"holonomic, first order", solveGPU_HolonomicL2, AccuracyLevel::Low, 1e-12, 0},
    {"holonomic, ENO2", solveGPU_HolonomicL2, AccuracyLevel::Medium, 1e-12, 0},
    {"holonomic, WENO5", solveGPU_HolonomicL2, AccuracyLevel::VeryHigh, 0.01, 8},
    {"double integrator", solveGPU_DoubleIntegrator2D, AccuracyLevel::VeryHigh, 0.026, 16}};
} // namespace

HJB_TEST(solvers_2d_without_ttr) {
    const Grid g = square(61);
    const ArrayND v0 = hjb::shapeSphere(g, {0, 0}, 0.2);
    for (const Scheme& s : kSchemes) {
        SolveOptions o = options(0.4, s.accuracy);
        const SolveResult with = s.solve(g, v0, o, 1.0);
        o.computeTTR = false;
        const SolveResult without = s.solve(g, v0, o, 1.0);
        CHECK(without.ttr.size() == 0 && with.ttr.size() == g.total_points, "%s: ttr has %d and %d entries",
              s.name, without.ttr.size(), with.ttr.size());
        CHECK(maxDifference(with.final_data, without.final_data) == 0, "%s: V does not depend on computeTTR", s.name);
    }
}

HJB_TEST(solvers_2d_at_zero_horizon) {
    const Grid g = square(41);
    const ArrayND v0 = hjb::shapeSphere(g, {0, 0}, 0.2);
    for (const Scheme& s : kSchemes) {
        const SolveResult r = s.solve(g, v0, options(0.0, s.accuracy), 1.0);
        int wrong = 0;
        for (int i = 0; i < v0.size(); ++i) wrong += r.ttr[i] != (v0[i] <= 0 ? 0.0 : kInf);
        CHECK(maxDifference(r.final_data, v0) == 0 && wrong == 0 && r.final_time == 0,
              "%s: V is V0, %d wrong TTR entries, final time %g", s.name, wrong, r.final_time);
    }
}

// The equation is homogeneous in V, so the units of V0 must not matter. The
// fixed epsilon of the WENO5 weights breaks this slightly for small gradients.
HJB_TEST(solvers_2d_do_not_depend_on_the_scale_of_v0) {
    const Grid g = square(101);
    const ArrayND v0 = hjb::shapeSphere(g, {0, 0}, 0.2);
    for (const Scheme& s : kSchemes) {
        const SolveResult one = s.solve(g, v0, options(0.6, s.accuracy), 1.0);
        for (double c : {1e-3, 1e6}) {
            ArrayND scaled = v0;
            for (double& x : scaled.hostVec()) x *= c;
            SolveResult r = s.solve(g, scaled, options(0.6, s.accuracy), 1.0);
            for (double& x : r.final_data.hostVec()) x /= c;
            const double d = maxDifference(r.final_data, one.final_data);
            const int cells = cellsThatDiffer(r.final_data, one.final_data);
            CHECK(d < (c < 1 ? s.scale_tol : 1e-4) && cells <= (c < 1 ? s.scale_cells : 0),
                  "%s, V0 x %g: V / scale changes by %.2g, the set by %d of %d cells", s.name, c, d, cells, cellsInside(one.final_data));
        }
    }
}

// A system that cannot move, and horizons far from 1.
HJB_TEST(solvers_2d_at_extreme_speeds_and_horizons) {
    const Grid g = square(41);
    const ArrayND v0 = hjb::shapeSphere(g, {0, 0}, 0.2);
    const SolveResult still = solveGPU_HolonomicL2(g, v0, options(1e300), 0.0);
    CHECK(maxDifference(still.final_data, v0) < 1e-15 && still.final_time == 1e300, "speed 0: V is V0 at final time %g", still.final_time);
    const SolveResult one = solveGPU_HolonomicL2(g, v0, options(0.5), 1.0);
    for (double c : {1e-250, 1e-6, 1e9, 1e250}) {   // speed c for time 0.5 / c is the same motion
        const SolveResult r = solveGPU_HolonomicL2(g, v0, options(0.5 / c), c);
        CHECK(maxDifference(r.final_data, one.final_data) < 1e-12 && near(r.final_time, 0.5 / c, 1e-12),
              "speed %g: V differs by %.2g, final time %g", c, maxDifference(r.final_data, one.final_data), r.final_time);
    }
}

// ---- rejected input and failed solves ------------------------------------------------

HJB_TEST(solvers_2d_reject_unusable_arguments) {
    const Grid g = square(21);
    const ArrayND v0 = hjb::shapeSphere(g, {0, 0}, 0.3);
    for (const Scheme& s : {kSchemes[2], kSchemes[3]}) {
        const std::string solver = s.solve == solveGPU_HolonomicL2 ? "solveGPU_HolonomicL2: " : "solveGPU_DoubleIntegrator2D: ";
        auto bad = [&](const char* what, const char* message, const Grid& grid, const ArrayND& v, const SolveOptions& o, double u = 1.0) {
            CHECK(rejects([&] { s.solve(grid, v, o, u); }, solver + message), "%s rejects %s: \"%s\"", s.name, what, message);
        };
        const SolveOptions ok = options(0.2);

        const Grid g3 = Grid::create(3, {-1, -1, -1}, {1, 1, 1}, {21, 21, 3}, {E, E, E});
        bad("a 3D grid", "needs a 2D grid, got 3D", g3, ArrayND(g3), ok);
        bad("an empty grid", "needs a 2D grid, got 0D", Grid(), v0, ok);
        Grid broken = g;
        broken.N[0] = 1;
        bad("a grid changed by hand", "the grid is not valid", broken, v0, ok);
        broken = g;
        broken.total_points = 20 * 21;
        bad("a grid with the wrong number of points", "the grid is not valid", broken, v0, ok);

        bad("empty initial data", "initial_data has 0 entries, expected 441", g, ArrayND(), ok);
        bad("short initial data", "initial_data has 440 entries, expected 441", g, ArrayND(440), ok);
        bad("long initial data", "initial_data has 442 entries, expected 441", g, ArrayND(442), ok);
        for (double x : {kNaN, kInf, -kInf})
            for (int i : {0, 200, 440}) {
                ArrayND v = v0;
                v[i] = x;
                bad("non-finite initial data", ("initial_data[" + std::to_string(i) + "] = ").c_str(), g, v, ok);
            }

        for (double t : {-1.0, -1e-300, kNaN, kInf}) bad("a bad tMax", "tMax must be finite and not negative", g, v0, options(t));
        for (double c : {0.0, -0.5, 1.0001, kNaN, kInf}) {
            SolveOptions o = ok;
            o.factorCFL = c;
            bad("a bad CFL number", "factorCFL must be in (0, 1]", g, v0, o);
        }
        for (double u : {-1.0, -1e-300, kNaN, kInf}) bad("a bad speed", "inputBound must be finite and not negative", g, v0, ok, u);
        bad("a horizon of more than 1e8 steps", "tMax = 1e+08 needs more than 1e+08 time steps", g, v0, options(1e8));

        for (std::size_t n : {std::size_t(1), std::size_t(440), std::size_t(442)}) {
            SolveOptions o = ok;
            o.obstacles = hjb::ObstacleDistance(std::vector<double>(n, -1.0));
            bad("a distance of the wrong length", "obstacles has ", g, v0, o);
            o.obstacles = hjb::ObstacleMask(std::vector<bool>(n));
            bad("a mask of the wrong length", "obstacles has ", g, v0, o);
            o = ok;
            o.target_sdf.assign(n, 1.0);
            bad("a target of the wrong length", "target_sdf has ", g, v0, o);
        }
        for (double x : {kNaN, kInf}) {
            SolveOptions o = ok;
            std::vector<double> wall(441, -1.0);
            wall[440] = x;
            o.obstacles = hjb::ObstacleDistance(wall);
            bad("NaN or +inf in the distance", "obstacles[440] = ", g, v0, o);
            o = ok;
            o.target_sdf.assign(441, 1.0);
            o.target_sdf[0] = -x;
            bad("NaN or -inf in the target", "target_sdf[0] = ", g, v0, o);
        }
    }
    const Grid ring = Grid::create(2, {-1, -1}, {1, 1}, {21, 21}, {E, P});
    CHECK(rejects([&] { solveGPU_DoubleIntegrator2D(ring, v0, options(0.2), 1.0); }, "dimension 1 is the velocity and cannot be periodic"),
          "double integrator rejects a periodic velocity");
}

// Values this large overflow in the scheme. The result would read as "not
// reached" (NaN) or, behind an obstacle term, as "reached": it must not be
// returned. The next solve works.
HJB_TEST(solvers_2d_report_overflow) {
    const Grid g = square(41);
    const ArrayND v0 = hjb::shapeSphere(g, {0, 0}, 0.2);
    ArrayND huge = v0;
    for (double& x : huge.hostVec()) x *= 1e200;
    for (const Scheme& s : kSchemes) {
        const SolveResult before = s.solve(g, v0, options(0.3, s.accuracy), 1.0);
        for (bool with_obstacle : {false, true}) {
            SolveOptions o = options(0.3, s.accuracy);
            if (with_obstacle) o.obstacles = hjb::ObstacleDistance(std::vector<double>(g.total_points, -1.0));
            CHECK(throws<hjb::SolveError>([&] { s.solve(g, huge, o, 1.0); }), "%s, %s obstacle: V0 x 1e200 throws SolveError",
                  s.name, with_obstacle ? "with" : "without");
        }
        const SolveResult after = s.solve(g, v0, options(0.3, s.accuracy), 1.0);
        CHECK(maxDifference(before.final_data, after.final_data) == 0, "%s: the next solve is not affected", s.name);
    }
}
