// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Mirror AI, Corp.

// 4D pursuit-evasion game, against closed-form capture times where they exist.
//
// In free space the evader does best by running straight away, so with pursuer
// speed ve, evader speed vo and capture radius r the capture time is
// (distance - r) / (ve - vo). On a finite grid that holds only for states whose
// best runs stay inside the domain; the tests check exactly those.

#include "harness.hpp"

#include <algorithm>
#include <limits>
#include <string>

using namespace test;
using hjb::Precision;
using hjb::gpu::solveGPU_PursuitEvasion4D;

namespace {

constexpr double kInf = std::numeric_limits<double>::infinity();
constexpr Precision F32 = Precision::FP32, F64 = Precision::FP64;
const char* name(Precision p) { return p == F32 ? "FP32" : "FP64"; }

/// Factor on the accuracy limits. They are set for the default Godunov flux;
/// global Lax-Friedrichs smears more.
#ifdef HJB_PE4D_GLOBAL_LF
constexpr double kFlux = 3.0;
#else
constexpr double kFlux = 1.0;
#endif

/// Grid over [-half, half]^4 with n points per axis.
hjb::Grid cube(int n, double half = 1.0, hjb::BoundaryType b = E) {
    return hjb::Grid::create(4, {-half, -half, -half, -half}, {half, half, half, half}, {n, n, n, n}, {b, b, b, b});
}
hjb::SolveOptions options4(double tMax, Precision p = F32) { return options(tMax, hjb::AccuracyLevel::VeryHigh, p); }

double separation(const double* x) { return std::hypot(x[0] - x[2], x[1] - x[3]); }

/// Signed distance to the capture set "agents closer than r".
hjb::ArrayND captureSet(const hjb::Grid& g, double r) {
    hjb::ArrayND v0(g);
    forEachPoint(g, [&](int i, const double* x) { v0[i] = separation(x) - r; });
    return v0;
}

/// 1 where fn(coordinates) is true, otherwise 0.
template <typename Fn>
std::vector<double> maskWhere(const hjb::Grid& g, Fn&& fn) {
    std::vector<double> m(g.total_points);
    forEachPoint(g, [&](int i, const double* x) { m[i] = fn(x) ? 1.0 : 0.0; });
    return m;
}

int at(const hjb::Grid& g, int i0, int i1, int i2, int i3) {
    const int idx[4] = {i0, i1, i2, i3};
    return g.flatIndex(idx);
}

/// Comparison with exact capture times. A state is `due` if it must be captured
/// more than `margin` before the horizon, `missed` if it is due but was never
/// captured, and `early` if it was captured more than `margin` too soon.
struct TtrCheck {
    int due = 0, missed = 0, early = 0;
    double max_error = 0.0, sum_error = 0.0;
    double mean() const { return sum_error / std::max(1, due - missed); }
    std::string text() const {
        char b[160];
        std::snprintf(b, sizeof b, "%d states due, %d missed, %d early, TTR error max %.4f mean %.5f",
                      due, missed, early, max_error, mean());
        return b;
    }
};
/// exact(x) returns NaN for states to leave out.
template <typename Fn>
TtrCheck compareTtr(const hjb::Grid& g, const hjb::SolveResult& r, double tMax, double margin, Fn&& exact) {
    TtrCheck c;
    forEachPoint(g, [&](int i, const double* x) {
        const double t = exact(x);
        if (std::isnan(t)) return;
        c.early += r.ttr[i] < t - margin;
        if (t > tMax - margin) return;
        ++c.due;
        if (!std::isfinite(r.ttr[i])) { ++c.missed; return; }
        const double e = std::fabs(r.ttr[i] - t);
        c.max_error = std::max(c.max_error, e);
        c.sum_error += e;
    });
    return c;
}

double maxDifference(const hjb::ArrayND& a, const hjb::ArrayND& b) {
    double m = 0.0;
    for (int i = 0; i < a.size(); ++i) m = std::max(m, std::fabs(a[i] - b[i]));
    return m;
}
bool identical(const hjb::SolveResult& a, const hjb::SolveResult& b) {
    return a.final_data.hostVec() == b.final_data.hostVec() && a.ttr.hostVec() == b.ttr.hostVec();
}

/// Open rectangle, as an obstacle for one agent.
struct Box {
    double x0, x1, y0, y1;
    bool contains(double x, double y) const { return x > x0 && x < x1 && y > y0 && y < y1; }
    /// True if the segment between two points passes through the box.
    bool blocks(double ax, double ay, double bx, double by) const {
        double lo = 0.0, hi = 1.0;
        const double p[2] = {ax, ay}, d[2] = {bx - ax, by - ay}, min[2] = {x0, y0}, max[2] = {x1, y1};
        for (int k = 0; k < 2; ++k) {
            if (std::fabs(d[k]) < 1e-14) {
                if (p[k] <= min[k] + 1e-9 || p[k] >= max[k] - 1e-9) return false;
                continue;
            }
            const double a = (min[k] - p[k]) / d[k], b = (max[k] - p[k]) / d[k];
            lo = std::max(lo, std::min(a, b));
            hi = std::min(hi, std::max(a, b));
        }
        return hi - lo > 1e-9;
    }
    /// Length of the shortest path between two points outside the box.
    double path(double ax, double ay, double bx, double by) const {
        if (!blocks(ax, ay, bx, by)) return std::hypot(bx - ax, by - ay);
        // Round the box over one corner, or along one side over two.
        const double cx[4] = {x0, x0, x1, x1}, cy[4] = {y0, y1, y1, y0};
        double best = kInf;
        for (int i = 0; i < 4; ++i) {
            if (blocks(ax, ay, cx[i], cy[i])) continue;
            const double first = std::hypot(cx[i] - ax, cy[i] - ay);
            if (!blocks(cx[i], cy[i], bx, by)) best = std::min(best, first + std::hypot(bx - cx[i], by - cy[i]));
            for (int j : {(i + 1) % 4, (i + 3) % 4})
                if (!blocks(cx[j], cy[j], bx, by))
                    best = std::min(best, first + std::hypot(cx[j] - cx[i], cy[j] - cy[i])
                                                + std::hypot(bx - cx[j], by - cy[j]));
        }
        return best;
    }
};

} // namespace

// Free space, for the states whose evader can run straight away for the whole
// horizon without leaving the grid.
HJB_TEST(pe4d_capture_time_matches_closed_form) {
    const double ve = 1.0, vo = 0.7, r = 0.2, T = 0.8;
    const hjb::Grid g = cube(31);
    const hjb::ArrayND v0 = captureSet(g, r);
    auto exact = [&](const double* x) {
        const double d = separation(x);
        if (d < 1e-9) return 0.0;
        const double t = std::max(0.0, d - r) / (ve - vo), run = vo * std::min(t, T) / d;
        const bool inside = std::fabs(x[2] + run * (x[2] - x[0])) <= 1 && std::fabs(x[3] + run * (x[3] - x[1])) <= 1;
        return inside ? t : double(NAN);
    };
    for (Precision p : {F32, F64}) {
        const hjb::SolveResult s = solveGPU_PursuitEvasion4D(g, v0, options4(T, p), ve, vo);
        const TtrCheck c = compareTtr(g, s, T, 0.05 * kFlux, exact);
        CHECK(c.due > 50000 && c.missed == 0 && c.early == 0 && c.max_error < 0.05 * kFlux && c.mean() < 0.004 * kFlux,
              "%s: %s", name(p), c.text().c_str());
        CHECK(std::fabs(s.final_time - T) < 1e-12, "final time %.15g", s.final_time);
    }
}

// Two capture discs around the relative positions (+-0.35, 0). The states half
// way between them lie on a ridge of V that coincides with grid planes: the
// central difference is zero there, but the capture time is not infinite.
HJB_TEST(pe4d_ridge_states_are_captured) {
    const double ve = 1.0, vo = 0.5, r = 0.1, L = 0.35, T = 0.7;
    const hjb::Grid g = cube(31);
    auto distance = [&](const double* x) {
        const double dx = x[0] - x[2], dy = x[1] - x[3];
        return std::min(std::hypot(dx - L, dy), std::hypot(dx + L, dy)) - r;
    };
    hjb::ArrayND v0(g);
    forEachPoint(g, [&](int i, const double* x) { v0[i] = distance(x); });
    auto exact = [&](const double* x) {
        for (int d = 0; d < 4; ++d) if (std::fabs(x[d]) > 0.6) return double(NAN);
        return std::max(0.0, distance(x)) / (ve - vo);
    };
    for (Precision p : {F32, F64}) {
        const hjb::SolveResult s = solveGPU_PursuitEvasion4D(g, v0, options4(T, p), ve, vo);
        const TtrCheck c = compareTtr(g, s, T, g.dx[0] / (ve - vo), exact);
        CHECK(c.due > 10000 && c.missed == 0 && c.early == 0, "%s: %s",
              name(p), c.text().c_str());
        // First order in h at the ridge: 0.035, 0.031 and 0.024 early at N = 31, 41 and 51.
        const double centre = s.ttr[at(g, 15, 15, 15, 15)];
        CHECK(std::fabs(centre - 0.5) < 0.05, "centre state: TTR %.4f, exact 0.5", centre);
    }
}

// A wall between the pursuer and an evader that stands still: the capture time
// is the length of the shortest path round the wall, minus r. The free grid
// points next to a wall are the last ones an agent can stand on, so for the
// shortest path the faces of the wall pass through them. The evader's row crosses
// the middle of the wall, where both ways round are equal.
HJB_TEST(pe4d_pursuer_goes_round_a_wall) {
    const int N = 31, m = N / 2;
    const double r = 0.2, T = 1.6;
    const hjb::Grid g = cube(N);
    const double h = g.dx[0];
    // Masked points: one column of nine.
    const Box wall{-h, h, -5 * h, 5 * h};
    const std::vector<double> mask = maskWhere(g, [&](const double* x) {
        return std::fabs(x[0]) < 0.5 * h && std::fabs(x[1]) < 4.5 * h; });
    const hjb::SolveResult s = solveGPU_PursuitEvasion4D(g, captureSet(g, r), options4(T), 1.0, 0.0, mask);
    // Capture is by distance, also through the wall. Leave out the evader
    // positions from which that is possible.
    const TtrCheck c = compareTtr(g, s, T, h, [&](const double* x) {
        const bool in_wall = std::fabs(x[0]) < 0.5 * h && std::fabs(x[1]) < 4.5 * h;
        if (in_wall || std::fabs(x[2]) < h + r) return double(NAN);
        return std::max(0.0, wall.path(x[0], x[1], x[2], x[3]) - r);
    });
    CHECK(c.due > 100000 && c.missed == 0 && c.early == 0 && c.mean() < 0.004 * kFlux,
          "%s", c.text().c_str());
    const double exact = wall.path(g.coord(0, m - 12), 0, g.coord(2, m + 12), 0) - r;
    const double got = s.ttr[at(g, m - 12, m, m + 12, m)];
    CHECK(std::fabs(got - exact) < 0.2 * h * kFlux, "straight across the wall: TTR %.3f, exact %.3f", got, exact);
}

// Evader locked in a small square room. Walls that limit only the evader can
// only help the pursuer, so the free-space chase time is an upper bound on the
// capture time. So is the time to the middle of the room, from where every
// corner is within r.
HJB_TEST(pe4d_evader_cannot_hide_in_walls) {
    const double ve = 1.0, vo = 0.7, r = 0.2, T = 1.5;
    const hjb::Grid g = cube(31);
    const double corner = std::hypot(2 * g.dx[0], 2 * g.dx[0]);   // the room is 5 x 5 points
    const std::vector<double> mask = maskWhere(g, [&](const double* x) {
        return std::max(std::fabs(x[2]), std::fabs(x[3])) > 2.5 * g.dx[0]; });
    const hjb::SolveResult s = solveGPU_PursuitEvasion4D(g, captureSet(g, r), options4(T), ve, vo, mask);
    int due = 0, never = 0;
    double worst = -kInf;
    forEachPoint(g, [&](int i, const double* x) {
        const double chase = std::max(0.0, separation(x) - r) / (ve - vo);
        const double bound = std::min(chase, std::max(0.0, std::hypot(x[0], x[1]) - (r - corner)) / ve);
        if (mask[i] != 0 || bound > T - g.dx[0] / (ve - vo)) return;
        ++due;
        if (std::isfinite(s.ttr[i])) worst = std::max(worst, s.ttr[i] - bound);
        else ++never;
    });
    CHECK(due > 20000 && never == 0 && worst < 0.02 * kFlux,
          "%d states with a sure capture, %d never captured, TTR minus bound at most %.4f", due, never, worst);
}

// Evader in a one-cell-wide dead-end corridor along x, pursuer behind it in the
// same row: the evader runs to the end of the corridor and waits there, so
//     T = min((d - r) / (ve - vo), (distance from the pursuer to the end - r) / ve).
HJB_TEST(pe4d_dead_end_corridor_matches_closed_form) {
    const int N = 31, m = N / 2;
    const double ve = 1.0, vo = 0.6, r = 0.2, T = 1.6;
    const hjb::Grid g = cube(N);
    const double h = g.dx[0], end = g.coord(2, m + 6);   // last free cell
    const std::vector<double> mask = maskWhere(g, [&](const double* x) {
        return std::fabs(x[3]) > 0.5 * h || x[2] > end + 0.5 * h; });
    const hjb::SolveResult s = solveGPU_PursuitEvasion4D(g, captureSet(g, r), options4(T), ve, vo, mask);
    double worst = 0.0, sum = 0.0;
    int n = 0;
    for (int i = 0; i < N; ++i) {
        for (int k = i + 4; k <= m + 6; ++k) {
            const double xe = g.coord(0, i), xo = g.coord(2, k);
            const double exact = std::min((xo - xe - r) / (ve - vo), (end - xe - r) / ve);
            if (exact > T - h) continue;
            const double e = std::fabs(s.ttr[at(g, i, m, k, m)] - exact);
            worst = std::max(worst, e); sum += e; ++n;
        }
    }
    CHECK(n > 100 && worst < 0.08 && sum / n < 0.008, "%d states, TTR error max %.4f, mean %.4f", n, worst, sum / n);
}

// The value in a masked state is returned unchanged and has no influence on any
// other state, even where it is negative.
HJB_TEST(pe4d_masked_states_are_no_targets) {
    const int N = 31, m = N / 2;
    const double r = 0.2;
    const hjb::Grid g = cube(N);
    const double h = g.dx[0];
    const Box wall{-2 * h, 2 * h, -7 * h, 7 * h};   // masked points: 3 x 13, see pe4d_pursuer_goes_round_a_wall
    auto inWall = [&](double x, double y) { return std::fabs(x) < 1.5 * h && std::fabs(y) < 6.5 * h; };
    const std::vector<double> mask = maskWhere(g, [&](const double* x) {
        return inWall(x[0], x[1]) || inWall(x[2], x[3]); });
    const hjb::ArrayND v0 = captureSet(g, r);
    hjb::ArrayND other = v0;
    for (int i = 0; i < g.total_points; ++i) if (mask[i] != 0) other[i] = (i % 3 - 1) * 75.0;

    const hjb::SolveResult a = solveGPU_PursuitEvasion4D(g, v0, options4(1.2), 1.0, 0.0, mask);
    const hjb::SolveResult b = solveGPU_PursuitEvasion4D(g, other, options4(1.2), 1.0, 0.0, mask);
    int changed = 0, not_kept = 0, inconsistent = 0;
    for (int i = 0; i < g.total_points; ++i) {
        if (mask[i] != 0) not_kept += b.final_data[i] != other[i] || a.final_data[i] != double(float(v0[i]));
        else changed += a.final_data[i] != b.final_data[i] || a.ttr[i] != b.ttr[i];
        inconsistent += (b.final_data[i] <= 0) != std::isfinite(b.ttr[i]);
    }
    CHECK(changed == 0, "%d free states depend on V0 inside the wall", changed);
    CHECK(not_kept == 0, "%d masked states lost their V0", not_kept);
    CHECK(inconsistent == 0, "%d states with V <= 0 but no capture time, or the reverse", inconsistent);

    // Pursuer and evader on opposite sides of the wall, 4 cells apart. The
    // distance falls below r inside the wall, where the pursuer cannot go.
    const double exact = wall.path(-2 * h, 0, 2 * h, 0) - r, got = a.ttr[at(g, m - 2, m, m + 2, m)];
    CHECK(std::fabs(got - exact) < 0.4 * h * kFlux, "opposite sides of the wall: TTR %.3f, exact %.3f", got, exact);
}

// One free row between a wall and the edge of the domain. The values beyond the
// edge must not be extrapolated from the wall cells.
HJB_TEST(pe4d_free_row_between_wall_and_edge) {
    const int N = 21;
    const hjb::Grid g = cube(N);
    const double h = g.dx[0], r = 0.2;
    // The pursuer has to reach |x| <= r; the evader does not matter.
    const std::vector<double> mask = maskWhere(g, [&](const double* x) {
        return std::fabs(x[1] - (-1 + 1.5 * h)) < h; });
    hjb::ArrayND v0(g);
    forEachPoint(g, [&](int i, const double* x) { v0[i] = mask[i] != 0 ? 30.0 : std::fabs(x[0]) - r; });
    const hjb::SolveResult s = solveGPU_PursuitEvasion4D(g, v0, options4(0.6), 1.0, 0.3, mask);
    double worst = 0.0;
    for (int i = 0; i < N; ++i) {
        const double exact = std::max(0.0, std::fabs(g.coord(0, i)) - r);
        if (exact < 0.5) worst = std::max(worst, std::fabs(s.ttr[at(g, i, 0, 10, 10)] - exact));
    }
    CHECK(worst < 0.005, "free row: max TTR error %.4f", worst);
}

HJB_TEST(pe4d_mask_without_walls_changes_nothing) {
    const hjb::Grid g = cube(15);
    const hjb::ArrayND v0 = captureSet(g, 0.3);
    const std::vector<double> zeros(g.total_points, 0.0), ones(g.total_points, 1.0);
    for (Precision p : {F32, F64}) {
        const hjb::SolveResult a = solveGPU_PursuitEvasion4D(g, v0, options4(0.8, p), 1.0, 0.7);
        const hjb::SolveResult b = solveGPU_PursuitEvasion4D(g, v0, options4(0.8, p), 1.0, 0.7, zeros);
        // The kernels with and without walls are compiled apart, so round-off may differ.
        double worst = 0.0;
        int flipped = 0;
        for (int i = 0; i < v0.size(); ++i) {
            worst = std::max(worst, std::fabs(a.final_data[i] - b.final_data[i]));
            flipped += std::isfinite(a.ttr[i]) != std::isfinite(b.ttr[i]);
        }
        CHECK(worst <= (p == F64 ? 1e-12 : 1e-5) && flipped == 0, "%s: an all-zero mask gives the result without a mask, "
              "max difference %.1e", name(p), worst);
    }
    const hjb::SolveResult c = solveGPU_PursuitEvasion4D(g, v0, options4(0.8, F64), 1.0, 0.7, ones);
    CHECK(c.final_data.hostVec() == v0.hostVec(), "an all-ones mask returns V0");
}

// Pursuer speed 1 for x < 0 and 1/2 for x > 0. Straight across the border, the
// time is the sum over the two halves. The axes have different lengths, so a
// swapped index in the map shows.
HJB_TEST(pe4d_ego_speed_map) {
    const int Nx = 32, Ny = 21, m = Ny / 2;
    const hjb::Grid g = hjb::Grid::create(4, {-1, -0.6, -1, -0.6}, {1, 0.6, 1, 0.6}, {Nx, Ny, Nx, Ny}, {E, E, E, E});
    const double r = 0.2, T = 1.6;
    std::vector<double> map(Nx * Ny);
    for (int i = 0; i < Nx; ++i)
        for (int j = 0; j < Ny; ++j) map[i * Ny + j] = g.coord(0, i) < 0 ? 1.0 : 0.5;
    const hjb::ArrayND v0 = captureSet(g, r);
    const hjb::SolveResult s = solveGPU_PursuitEvasion4D(g, v0, options4(T), 1.0, 0.0, {}, map);
    double worst = 0.0;
    int n = 0;
    for (int i = 0; i < Nx; ++i) {
        for (int k = 0; k < Nx; ++k) {
            const double xe = g.coord(0, i), goal = g.coord(2, k) - r;
            if (xe > goal || goal < 0) continue;
            const double exact = std::max(0.0, -xe) + (goal - std::max(0.0, xe)) / 0.5;
            if (exact > T - 0.1) continue;
            worst = std::max(worst, std::fabs(s.ttr[at(g, i, m, k, m)] - exact));
            ++n;
        }
    }
    CHECK(n > 50 && worst < 0.06, "two speeds: %d states, max TTR error %.4f", n, worst);

    auto uniform = [&](double speed) { return std::vector<double>(map.size(), speed); };
    // 1.1f is slightly larger than 1.1 and means the same.
    const hjb::SolveOptions o = options4(0.3, F64);
    const hjb::SolveResult plain = solveGPU_PursuitEvasion4D(g, v0, o, 1.1, 0.3);
    for (double speed : {1.1, double(1.1f)})
        CHECK(identical(plain, solveGPU_PursuitEvasion4D(g, v0, o, 1.1, 0.3, {}, uniform(speed))),
              "a map of %.9f with v_ego = 1.1 gives the result without a map", speed);
    const hjb::SolveResult stopped = solveGPU_PursuitEvasion4D(g, v0, o, 1.1, 0.0, {}, uniform(0.0));
    CHECK(maxDifference(stopped.final_data, v0) < 1e-12, "a map of zeros stops the pursuer");
}

// The game does not change when the plane is mirrored or x and y are swapped.
HJB_TEST(pe4d_symmetries) {
    const int N = 21, e = N - 1;
    const hjb::Grid g = cube(N);
    const hjb::ArrayND v0 = captureSet(g, 0.2);
    const double h = g.dx[0];
    // A square pillar in the middle blocks both agents.
    const Box pillar{-2.5 * h, 2.5 * h, -2.5 * h, 2.5 * h};
    const std::vector<double> mask = maskWhere(g, [&](const double* x) {
        return pillar.contains(x[0], x[1]) || pillar.contains(x[2], x[3]); });
    for (bool walls : {false, true}) {
        const hjb::SolveResult s = solveGPU_PursuitEvasion4D(g, v0, options4(0.8, F64), 1.0, 0.7,
                                                             walls ? mask : std::vector<double>());
        double mx = 0, my = 0, swapped = 0;
        for (int n = 0; n < g.total_points; ++n) {
            int i[4];
            g.unflatIndex(n, i);
            auto difference = [&](int i0, int i1, int i2, int i3) {
                return std::fabs(s.final_data[n] - s.final_data[at(g, i0, i1, i2, i3)]); };
            mx = std::max(mx, difference(e - i[0], i[1], e - i[2], i[3]));
            my = std::max(my, difference(i[0], e - i[1], i[2], e - i[3]));
            swapped = std::max(swapped, difference(i[1], i[0], i[3], i[2]));
        }
        CHECK(std::max({mx, my, swapped}) < 1e-12, "%s: max |dV| mirrored in x %.1e, in y %.1e, x and y swapped %.1e",
              walls ? "pillar" : "free space", mx, my, swapped);
    }
}

HJB_TEST(pe4d_fp32_and_fp64_agree) {
    const hjb::Grid g = cube(25);
    const hjb::ArrayND v0 = captureSet(g, 0.2);
    const std::vector<double> mask = maskWhere(g, [](const double* x) { return std::fabs(x[0]) < 0.1 && x[1] < 0.3; });
    for (bool walls : {false, true}) {
        const std::vector<double> w = walls ? mask : std::vector<double>();
        const hjb::SolveResult a = solveGPU_PursuitEvasion4D(g, v0, options4(0.8, F64), 1.0, 0.7, w);
        const hjb::SolveResult b = solveGPU_PursuitEvasion4D(g, v0, options4(0.8, F32), 1.0, 0.7, w);
        const int c64 = cellsInside(a.final_data), c32 = cellsInside(b.final_data);
        const double dv = maxDifference(a.final_data, b.final_data);
        CHECK(c64 > cellsInside(v0) && c64 == c32 && dv < 1.2e-4, "%s: cells FP64 %d, FP32 %d, max |dV| %.1e",
              walls ? "wall" : "no wall", c64, c32, dv);
    }
}

// Two agents on a torus with sides of length 2. V0 is cut off at 0.1, so it is
// flat across the seam and capture there depends on the front crossing it. The
// horizon is too short for the pursuer to gain by going round the other way.
HJB_TEST(pe4d_periodic_axes) {
    const int N = 24;
    const hjb::Grid g = cube(N, 1.0, P);
    const double ve = 1.0, vo = 0.5, r = 0.3, T = 0.8;
    auto wrap = [](double d) { return d - 2.0 * std::round(d / 2.0); };
    auto distance = [&](const double* x) { return std::hypot(wrap(x[0] - x[2]), wrap(x[1] - x[3])); };
    hjb::ArrayND v0(g);
    forEachPoint(g, [&](int i, const double* x) { v0[i] = std::min(distance(x) - r, 0.1); });
    const hjb::SolveResult s = solveGPU_PursuitEvasion4D(g, v0, options4(T), ve, vo);
    const TtrCheck c = compareTtr(g, s, T, g.dx[0] / (ve - vo), [&](const double* x) {
        return std::max(0.0, distance(x) - r) / (ve - vo); });
    CHECK(c.due > 50000 && c.missed == 0 && c.early == 0 && c.max_error < 0.01, "%s", c.text().c_str());

    // Moving the origin along the torus moves the solution with it, bit for
    // bit, whether or not a stencil crosses the seam. The moved pillar ends at the
    // seam along x and straddles it along y.
    auto pillar = [](int i, int j) { return i / 3 == 1 && j / 4 == 1; };   // blocks both agents
    hjb::ArrayND a0(g), b0(g);
    std::vector<double> a_mask(g.total_points), b_mask(g.total_points);
    std::vector<int> moved(g.total_points);
    for (int i = 0; i < g.total_points; ++i) {
        int x[4];
        g.unflatIndex(i, x);
        moved[i] = at(g, (x[0] + 18) % N, (x[1] + 17) % N, (x[2] + 18) % N, (x[3] + 17) % N);
        a_mask[i] = b_mask[moved[i]] = pillar(x[0], x[1]) || pillar(x[2], x[3]);
        a0[i] = b0[moved[i]] = v0[i];
    }
    for (bool walls : {false, true}) {
        const std::vector<double> none;
        const hjb::SolveResult a = solveGPU_PursuitEvasion4D(g, a0, options4(T), ve, vo, walls ? a_mask : none);
        const hjb::SolveResult b = solveGPU_PursuitEvasion4D(g, b0, options4(T), ve, vo, walls ? b_mask : none);
        int differ = 0;
        for (int i = 0; i < g.total_points; ++i)
            differ += a.final_data[i] != b.final_data[moved[i]] || a.ttr[i] != b.ttr[moved[i]];
        CHECK(differ == 0 && cellsInside(a.final_data) > cellsInside(a0), "%s: %d states differ after a shift",
              walls ? "pillar" : "free", differ);
    }
}

// |V0| = 1.5 - x along one agent's axis, so the goal lies outside the grid. The
// linear rule lets the agent run there. The clamped rule stops the pursuer at the
// edge, where V > 0 falls outwards, but not the evader, for whom V < 0 rises. A wall
// at x = 0.5 stops both at the last free point before. An agent that is stopped
// where |V0| = floor gives |V| = max(floor, |V0| - t).
HJB_TEST(pe4d_boundary_rules) {
    const int N = 13;
    const double t = 0.4, h = 2.0 / (N - 1);
    for (int axis = 0; axis < 4; ++axis) {
        const double sign = axis < 2 ? 1.0 : -1.0;   // the pursuer lowers V, the evader raises it
        for (bool walls : {false, true}) {
            double worst[2] = {0.0, 0.0};
            for (hjb::BoundaryType b : {E, C}) {
                const hjb::Grid g = cube(N, 1.0, b);
                hjb::ArrayND v0(g);
                forEachPoint(g, [&](int i, const double* x) { v0[i] = sign * (1.5 - x[axis]); });
                std::vector<double> mask;
                if (walls) mask = maskWhere(g, [&](const double* x) { return std::fabs(x[axis] - 0.5) < 0.5 * h; });
                hjb::SolveOptions o = options4(t, F64);
                o.restrictUpdate = false;
                const hjb::SolveResult s = solveGPU_PursuitEvasion4D(g, v0, o, 1.0, 1.0, mask);
                forEachPoint(g, [&](int i, const double* x) {
                    if (walls && mask[i] != 0) return;
                    double floor = b == C && axis < 2 ? 0.5 : -kInf;
                    if (walls && x[axis] < 0.5) floor = 1.5 - (0.5 - h);
                    const double exact = std::max(floor, 1.5 - x[axis] - t);
                    worst[b == C] = std::max(worst[b == C], std::fabs(sign * s.final_data[i] - exact));
                });
            }
            CHECK(worst[0] < (walls ? 0.05 : 1e-12) && worst[1] < (walls ? 0.1 : 0.05),
                  "axis %d%s: max error linear %.1e, clamped %.1e",
                  axis, walls ? " with a wall" : "", worst[0], worst[1]);
        }
    }
}

// V0 may be cut off at any positive value.
HJB_TEST(pe4d_v0_with_a_ceiling) {
    const hjb::Grid g = cube(21);
    const hjb::ArrayND v0 = captureSet(g, 0.2);
    hjb::ArrayND capped = v0;
    for (int i = 0; i < v0.size(); ++i) capped[i] = std::min(v0[i], 0.6);
    for (Precision p : {F32, F64}) {
        const hjb::SolveResult a = solveGPU_PursuitEvasion4D(g, v0, options4(0.8, p), 1.0, 0.7);
        const hjb::SolveResult b = solveGPU_PursuitEvasion4D(g, capped, options4(0.8, p), 1.0, 0.7);
        int differ = 0;
        for (int i = 0; i < v0.size(); ++i) differ += (a.final_data[i] <= 0) != (b.final_data[i] <= 0);
        CHECK(differ <= 0.005 * cellsInside(a.final_data), "%s: %d of %d captured states differ", name(p), differ, cellsInside(a.final_data));
    }
}

// The result must not depend on the unit of length, whatever the size of V0
// relative to the value clip.
HJB_TEST(pe4d_value_clip_keeps_captured_states) {
    const double scale = 1000.0;
    const hjb::Grid g = cube(21), big = cube(21, scale);
    const hjb::ArrayND v0 = captureSet(g, 0.2);
    hjb::ArrayND v0_big(big);
    for (int i = 0; i < g.total_points; ++i) v0_big[i] = scale * v0[i];
    const hjb::SolveResult a = solveGPU_PursuitEvasion4D(g, v0, options4(0.8), 1.0, 0.7);
    const hjb::SolveResult b = solveGPU_PursuitEvasion4D(big, v0_big, options4(0.8), scale, 0.7 * scale);
    double worst = 0.0;
    for (int i = 0; i < g.total_points; ++i)
        worst = std::max(worst, std::fabs(b.final_data[i] / scale - a.final_data[i]));
    const int cells = cellsInside(a.final_data), cells_big = cellsInside(b.final_data);
    CHECK(cells == cells_big && worst < 1e-3, "cells %d, in units 1000 times smaller %d, max |dV| %.1e",
          cells, cells_big, worst);

    hjb::SolveOptions narrow = options4(0.8), off = options4(0.8);
    narrow.value_clip_lo = -0.01; narrow.value_clip_hi = 0.01;
    off.value_clip_lo = -kInf; off.value_clip_hi = kInf;
    const int cells_narrow = cellsInside(solveGPU_PursuitEvasion4D(g, v0, narrow, 1.0, 0.7).final_data);
    const int cells_off = cellsInside(solveGPU_PursuitEvasion4D(g, v0, off, 1.0, 0.7).final_data);
    CHECK(cells_narrow == cells && cells_off == cells, "cells with a clip of +-0.01: %d, without a clip: %d",
          cells_narrow, cells_off);
}

// States that turn into NaN or infinity during the solve must not come back as
// "not captured", whatever the tube restriction and the value clip make of them.
HJB_TEST(pe4d_overflow_is_reported) {
    const hjb::Grid g = cube(13);
    hjb::ArrayND steep(g);
    forEachPoint(g, [&](int i, const double* x) { steep[i] = 1e20 * (x[2] - 0.5); });
    // The values fit in FP32, but the squares of their gradients do not.
    CHECK(throws<hjb::SolveError>([&] { solveGPU_PursuitEvasion4D(g, steep, options4(0.5), 1.0, 0.7); }), "slope of 1e20");
}

HJB_TEST(pe4d_rejects_unusable_arguments) {
    const hjb::Grid g = cube(5);
    const hjb::ArrayND v0 = captureSet(g, 0.3);
    const int np = g.total_points;
    const std::vector<double> none, free_mask(np, 0.0), map(25, 1.0);
    const hjb::SolveOptions o = options4(0.1);
    auto rejected = [&](const char* what, const char* part, const hjb::SolveOptions& opts, double ve, double vo,
                        const std::vector<double>& mask, const std::vector<double>& speed) {
        CHECK(rejects([&] { solveGPU_PursuitEvasion4D(g, v0, opts, ve, vo, mask, speed); }, part), "%s", what);
    };
    auto with = [](std::vector<double> v, double x) { v[7] = x; return v; };

    solveGPU_PursuitEvasion4D(g, v0, o, 1.0, 0.7, free_mask, map);   // nothing wrong with these
    rejected("negative v_ego", "v_ego", o, -1.0, 0.7, none, none);
    rejected("v_obs is NaN", "v_obs", o, 1.0, NAN, none, none);
    rejected("wall_mask one entry short", "wall_mask", o, 1.0, 0.7, std::vector<double>(np - 1, 0.0), none);
    rejected("wall_mask as an N0 x N1 map", "wall_mask", o, 1.0, 0.7, std::vector<double>(25, 0.0), none);
    for (double x : {0.5, -1.0, 255.0, double(NAN), kInf})
        rejected("wall_mask value other than 0 and 1", "wall_mask", o, 1.0, 0.7, with(free_mask, x), none);
    rejected("ego_speed_map one entry long", "ego_speed_map", o, 1.0, 0.7, none, std::vector<double>(26, 1.0));
    for (double x : {-0.1, 1.001, double(NAN), kInf})
        rejected("ego_speed_map value outside [0, v_ego]", "ego_speed_map", o, 1.0, 0.7, none, with(map, x));

    hjb::SolveOptions bad = o;
    bad.obstacles = hjb::ObstacleDistance(std::vector<double>(np, -1.0));
    rejected("a distance to obstacles", "obstacles and target_sdf are not supported", bad, 1.0, 0.7, none, none);
    bad.obstacles = hjb::ObstacleMask(std::vector<bool>(np));
    rejected("a mask of obstacles", "obstacles and target_sdf are not supported", bad, 1.0, 0.7, none, none);
    bad = o; bad.target_sdf.assign(np, 1.0);
    rejected("target_sdf", "target_sdf", bad, 1.0, 0.7, none, none);
    bad = o; bad.value_clip_lo = 50; bad.value_clip_hi = -50;
    rejected("value clip bounds swapped", "value_clip", bad, 1.0, 0.7, none, none);
    bad = o; bad.value_clip_lo = bad.value_clip_hi = 1;
    rejected("empty value clip range", "value_clip", bad, 1.0, 0.7, none, none);
    bad = o; bad.value_clip_hi = NAN;
    rejected("value clip is NaN", "value_clip", bad, 1.0, 0.7, none, none);

    hjb::ArrayND v0_nan = v0;
    v0_nan[3] = NAN;
    CHECK(rejects([&] { solveGPU_PursuitEvasion4D(g, v0_nan, o, 1.0, 0.7); }, "initial_data"), "NaN in initial_data");
    const hjb::Grid flat = square(9);
    CHECK(rejects([&] { solveGPU_PursuitEvasion4D(flat, hjb::ArrayND(flat), o, 1.0, 0.7); }, "4D grid"), "2D grid");
}
