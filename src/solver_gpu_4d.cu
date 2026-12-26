// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Mirror AI, Corp.

/// 4D pursuit-evasion game on the state (x_ego, y_ego, x_obs, y_obs), in single
/// or double precision:
///     dV/dt = H = -v_ego |(p0, p1)| + v_obs |(p2, p3)|
///
/// |dH/dp| is bounded by the two speeds, so the time step is computed once on the
/// host.
///
/// Walls: the stencil of an axis stops at a masked state and repeats the last
/// free value, so V has zero slope there and the agent that owns the axis gains
/// nothing by moving into the wall. No free state ever reads a masked one.

#include "hjb/solver_gpu_4d.hpp"
#include "detail/engine.cuh"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <sstream>
#include <string>
#include <vector>

namespace hjb {
namespace gpu {

namespace {

#ifdef HJB_PE4D_GLOBAL_LF
constexpr bool kGlobalLaxFriedrichs = true;
#else
constexpr bool kGlobalLaxFriedrichs = false;
#endif

/// Bits of the per-state wall byte: kWall for a masked state, and
/// kNearWall << d if a masked state lies within three steps along axis d.
enum WallBits : unsigned char { kWall = 1, kNearWall = 2 };

/// Index p of a periodic axis with N points; p is at most three points outside.
HJB_HD int wrapIndex(int p, int N) {
    if (N < 3) return ((p % N) + N) % N;
    return p < 0 ? p + N : (p >= N ? p - N : p);
}

/// Sets the kNearWall bits. Works in place: other threads read only the kWall
/// bit of this byte, which does not change.
template <typename T>
__global__ void mark_near_walls_kernel(GridView<T, 4> g, unsigned char* wall) {
    Cell<4> c;
    if (!threadCell(g, c)) return;
    const int idx = c.idx, *i = c.i;
    int bits = wall[idx] & kWall;
    for (int d = 0; d < 4; ++d) {
        for (int k = -3; k <= 3; ++k) {
            int p = i[d] + k;
            if (g.bdry[d] == kPeriodic) p = wrapIndex(p, g.N[d]);
            if (k == 0 || p < 0 || p >= g.N[d]) continue;
            if (wall[idx + (p - i[d]) * g.stride[d]] & kWall) bits |= kNearWall << d;
        }
    }
    wall[idx] = (unsigned char)bits;
}

/// fetch7 for an axis with walls. On each side the stencil runs until it meets a
/// masked state, beyond which it repeats the last free value, or the edge of the
/// grid, beyond which it follows the boundary rule of the axis.
template <typename T>
HJB_HD void fetch7_walled(const T* __restrict__ V, const unsigned char* __restrict__ wall,
                          int idxc, int N, int base, int stride, int bdry, T f[7]) {
    f[3] = V[base + idxc * stride];
    for (int side = -1; side <= 1; side += 2) {
        T last = f[3], slope = T(0);
        int beyond = 0;   // steps past the last value read, once the stencil has stopped
        for (int k = 1; k <= 3; ++k) {
            if (beyond == 0) {
                int p = idxc + side * k;
                if (bdry == kPeriodic) p = wrapIndex(p, N);
                const int at = base + p * stride;
                if (p < 0 || p >= N) {
                    // `last` is the outermost value. The slope towards it comes
                    // from the point before, unless that is inside a wall.
                    const int inner = at - 2 * side * stride;
                    if (!(wall[inner] & kWall)) slope = ghost_slope<T, kContinued>(last, V[inner], bdry);
                    beyond = 1;
                } else if (wall[at] & kWall) {
                    beyond = 1;
                } else {
                    last = V[at];
                }
            } else {
                ++beyond;
            }
            f[3 + side * k] = last + T(beyond) * slope;
        }
    }
}

/// The game as a system. Masked states keep V0; the buffers of stages 1 and 2 stay
/// unset there, which is safe because nothing reads them.
template <typename T, bool WALLS>
struct PursuitEvasion : SystemDefaults<T, 4, kContinued> {
    T v_ego, v_obs;
    T clip_lo, clip_hi;
    const unsigned char* wall;
    const T* ego_speed;

    HJB_HD bool active(const Cell<4>& c) const { return !WALLS || !(wall[c.idx] & kWall); }

    template <int d>
    HJB_HD void fetch(const GridView<T, 4>& g, const Cell<4>& c, const T* __restrict__ V, T f[7]) const {
        const int stride = g.template step<d>(), base = c.idx - c.i[d] * stride;
        if (WALLS && (wall[c.idx] & (kNearWall << d)))
            fetch7_walled<T>(V, wall, c.i[d], g.N[d], base, stride, g.bdry[d], f);
        else
            fetch7<T, kContinued>(V, c.i[d], g.N[d], base, stride, g.bdry[d], f);
    }

    HJB_HD T rhs(const GridView<T, 4>& g, const Cell<4>& c, T, const T dc[4], const T hj[4]) const {
        const T v = ego_speed ? ego_speed[c.i[0] * g.N[1] + c.i[1]] : v_ego;
        if (kGlobalLaxFriedrichs)
            return -v * sqrt(dc[0] * dc[0] + dc[1] * dc[1]) + v_obs * sqrt(dc[2] * dc[2] + dc[3] * dc[3])
                 + v * (hj[0] + hj[1]) + v_obs * (hj[2] + hj[3]);
        // Godunov flux: the exact Riemann solution for this Hamiltonian, so it
        // needs no dissipation coefficient. The pursuer uses only slopes that
        // lead down from this state and the evader only those that lead up:
        //     p_ego = max(dL, -dR, 0) = max(|dc| - hj, 0)
        //     p_obs = max(-dL, dR, 0) = max(|dc| + hj, 0)
        // Written with comparisons because fmax(NaN, 0) is 0, which would hide
        // an overflow in the stencil.
        T p[4];
        HJB_UNROLL
        for (int d = 0; d < 4; ++d) {
            p[d] = d < 2 ? fabs(dc[d]) - hj[d] : fabs(dc[d]) + hj[d];
            if (p[d] < T(0)) p[d] = T(0);
        }
        return -v * sqrt(p[0] * p[0] + p[1] * p[1]) + v_obs * sqrt(p[2] * p[2] + p[3] * p[3]);
    }

    HJB_HD T limit(T v) const {
        if (isfinite(v)) {   // NaN and infinity stay visible in the result
            if (v < clip_lo) v = clip_lo;
            if (v > clip_hi) v = clip_hi;
        }
        return v;
    }
};

/// wall_mask as bytes, 1 for a wall. Empty if there is no mask.
std::vector<unsigned char> wallBytes(const detail::Validator& check, const std::vector<double>& mask, int cells) {
    std::vector<unsigned char> bytes(mask.size());
    if (mask.empty()) return bytes;
    if (mask.size() != std::size_t(cells))
        check.fail("wall_mask has " + std::to_string(mask.size()) + " entries, expected one per grid point (" +
                   std::to_string(cells) + ") or none");
    for (std::size_t i = 0; i < mask.size(); ++i) {
        if (mask[i] != 0.0 && mask[i] != 1.0) {
            std::ostringstream m;
            m << "wall_mask[" << i << "] = " << mask[i] << "; use 1 for walls and 0 elsewhere";
            check.fail(m.str());
        }
        bytes[i] = mask[i] != 0.0 ? kWall : 0;
    }
    return bytes;
}

/// Checks ego_speed_map and limits it to v_ego. Values up to 1e-6 (relative)
/// above v_ego are taken for v_ego rounded to single precision.
std::vector<double> speedMap(const detail::Validator& check, std::vector<double> map, int N0, int N1, double v_ego) {
    if (map.empty()) return map;
    if (map.size() != std::size_t(N0) * std::size_t(N1))
        check.fail("ego_speed_map has " + std::to_string(map.size()) + " entries, expected N0 * N1 = " +
                   std::to_string((long long)N0 * N1) + " or none");
    for (std::size_t i = 0; i < map.size(); ++i) {
        if (!(map[i] >= 0.0) || !(map[i] <= v_ego * (1.0 + 1e-6))) {
            std::ostringstream m;
            m << "ego_speed_map[" << i << "] = " << map[i] << " is outside [0, v_ego = " << v_ego << "]";
            check.fail(m.str());
        }
        map[i] = std::min(map[i], v_ego);
    }
    return map;
}

template <typename T>
SolveResult solve(const Grid& grid, const ArrayND& initial_data, const SolveOptions& opts, double v_ego, double v_obs,
                  const std::vector<double>& wall_mask, const std::vector<double>& ego_speed_map) {
    const detail::Validator check("solveGPU_PursuitEvasion4D", grid, sizeof(T) == sizeof(float));
    check.problem(4, initial_data, opts, /*constraints_supported=*/false);
    check.speed("v_ego", v_ego);
    check.speed("v_obs", v_obs);
    if (!(opts.value_clip_lo < opts.value_clip_hi))
        check.fail("value_clip_lo must be less than value_clip_hi, got " + std::to_string(opts.value_clip_lo) +
                   " and " + std::to_string(opts.value_clip_hi));
    const int cells = grid.total_points;
    const std::vector<unsigned char> walls = wallBytes(check, wall_mask, cells);
    const std::vector<double> speeds = speedMap(check, ego_speed_map, grid.N[0], grid.N[1], v_ego);

    // The clip is a guard against runaway values only and must not decide what
    // counts as captured. One that cuts into the range of V0 would flatten V next
    // to the front, or, if it does not span 0, reclassify whole regions. So it is
    // widened to the range of V0, with the length of that range as a margin on
    // both sides because extrapolation at the grid edge moves V slightly beyond.
    double v0_min = initial_data[0], v0_max = initial_data[0];
    for (const double v : initial_data.hostVec()) {
        if (v < v0_min) v0_min = v;
        if (v > v0_max) v0_max = v;
    }
    const double margin = v0_max - v0_min;

    double wavespeed = 0.0;
    for (int d = 3; d >= 0; --d) wavespeed += (d < 2 ? v_ego : v_obs) / grid.dx[d];
    const double dt_max = check.timeStep(opts, wavespeed);
    const GridView<T, 4> g = gridView<T, 4>(grid);

    Session s;
    T* v = s.upload<T>(initial_data.data(), cells);
    T* y1 = s.alloc<T>(cells);
    T* y2 = s.alloc<T>(cells);
    const T* ego_speed = s.uploadOptional<T>(speeds);
    double* ttr = opts.computeTTR ? s.alloc<double>(cells) : nullptr;
    s.initState<T>(v, ttr, nullptr, nullptr, cells);
    unsigned char* wall = nullptr;
    if (!walls.empty()) {
        wall = s.uploadRaw(walls.data(), walls.size());
        const LaunchShape shape = launchShape(g);
        mark_near_walls_kernel<T><<<shape.blocks, shape.block, 0, s.stream()>>>(g, wall);
        s.launched("mark_near_walls_kernel");
    }

    if (opts.verbose) {
        std::printf("  4D pursuit-evasion (%s): %d x %d x %d x %d = %d states, dt = %.3g\n",
                    sizeof(T) == sizeof(float) ? "FP32" : "FP64", g.N[0], g.N[1], g.N[2], g.N[3], cells, dt_max);
        if (wall) std::printf("  walls: %lld states\n", (long long)std::count(walls.begin(), walls.end(), kWall));
    }

    int steps = 0;
    SolveResult r;
    const auto run = [&](auto system) {
        system.v_ego = T(v_ego);
        system.v_obs = T(v_obs);
        system.clip_lo = T(std::min(opts.value_clip_lo, v0_min - margin));
        system.clip_hi = T(std::max(opts.value_clip_hi, v0_max + margin));
        system.wall = wall;
        system.ego_speed = ego_speed;
        const T* none = nullptr;
        r.final_time = timeLoop(s, g, system, 5, opts, dt_max, v, y1, y2, none, none, ttr, false, [&](double t, double dt) {
            if (++steps % 50 == 0 && opts.verbose)
                std::printf("  step %d, t = %.3f of %.3f\n", steps, t + dt, opts.tMax);
        });
    };
    if (wall) run(PursuitEvasion<T, true>());
    else      run(PursuitEvasion<T, false>());
    s.downloadValue<T>(r.final_data.hostVec(), v, cells);
    if (ttr) s.download<double>(r.ttr.hostVec(), ttr, cells);
    if (opts.verbose) std::printf("  done: %d steps\n", steps);
    return r;
}

} // namespace

SolveResult solveGPU_PursuitEvasion4D(const Grid& grid, const ArrayND& initial_data, const SolveOptions& opts,
                                      double v_ego, double v_obs,
                                      const std::vector<double>& wall_mask,
                                      const std::vector<double>& ego_speed_map) {
    return opts.precision == Precision::FP32
        ? solve<float>(grid, initial_data, opts, v_ego, v_obs, wall_mask, ego_speed_map)
        : solve<double>(grid, initial_data, opts, v_ego, v_obs, wall_mask, ego_speed_map);
}

} // namespace gpu
} // namespace hjb
