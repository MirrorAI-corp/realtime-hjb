// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Mirror AI, Corp.

/// 4D pursuit-evasion game on the state (x_ego, y_ego, x_obs, y_obs), in single
/// or double precision:
///     dV/dt = H = -v_ego |(p0, p1)| + v_obs |(p2, p3)|
///
/// One kernel per Runge-Kutta stage: WENO5 stencil, Hamiltonian and stage
/// combine in one launch, with stage 3 writing V in place. |dH/dp| is bounded by
/// the two speeds, so the time step is computed once on the host.
///
/// Walls: the stencil of an axis stops at a masked state and repeats the last
/// free value, so V has zero slope there and the agent that owns the axis gains
/// nothing by moving into the wall. No free state ever reads a masked one.

#include "hjb/solver_gpu_4d.hpp"
#include "detail/runtime.cuh"
#include "detail/validate.hpp"
#include "detail/weno5.cuh"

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

constexpr int kBlock4D = 256;

#ifdef HJB_PE4D_GLOBAL_LF
constexpr bool kGlobalLaxFriedrichs = true;
#else
constexpr bool kGlobalLaxFriedrichs = false;
#endif

/// Constants of one solve, passed to the kernels by value.
template <typename T>
struct Game {
    int N[4], stride[4], bdry[4];
    int cells;
    T half_inv_dx[4];
    T v_ego, v_obs;
    T clip_lo, clip_hi;
    int restrict_update;
};

/// Bits of the per-state wall byte: kWall for a masked state, and
/// kNearWall << d if a masked state lies within three steps along axis d.
enum WallBits : unsigned char { kWall = 1, kNearWall = 2 };

/// Index p of a periodic axis with N points; p is at most three points outside.
__device__ __forceinline__ int wrapIndex(int p, int N) {
    if (N < 3) return ((p % N) + N) % N;
    return p < 0 ? p + N : (p >= N ? p - N : p);
}

template <typename T>
__device__ __forceinline__ void unflatten(const Game<T>& g, int idx, int i[4]) {
    i[0] = idx / g.stride[0]; idx -= i[0] * g.stride[0];
    i[1] = idx / g.stride[1]; idx -= i[1] * g.stride[1];
    i[2] = idx / g.stride[2];
    i[3] = idx - i[2] * g.stride[2];
}

/// Sets the kNearWall bits. Works in place: other threads read only the kWall
/// bit of this byte, which does not change.
template <typename T>
__global__ void mark_near_walls_kernel(Game<T> g, unsigned char* wall) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= g.cells) return;
    int i[4];
    unflatten(g, idx, i);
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
__device__ __forceinline__ void fetch7_walled(const T* __restrict__ V, const unsigned char* __restrict__ wall,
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
                    if (!(wall[inner] & kWall)) slope = ghost_slope(last, V[inner], bdry);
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

template <typename T, int STAGE, bool WALLS>
__global__ void pursuit_evasion_stage_kernel(
    Game<T> g, const T* __restrict__ src, const T* vold, T* out,
    const unsigned char* __restrict__ wall, const T* __restrict__ ego_speed,
    double* ttr, T dt, double t_now)
{
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= g.cells) return;
    // Masked states keep V0. The buffers of stages 1 and 2 stay unset there,
    // which is safe because nothing reads them.
    const int bits = WALLS ? wall[idx] : 0;
    if (bits & kWall) return;

    int i[4];
    unflatten(g, idx, i);
    T dc[4], hj[4];   // central average and half jump of the one-sided derivatives
#pragma unroll
    for (int d = 0; d < 4; ++d) {
        const int base = idx - i[d] * g.stride[d];
        T f[7];
        if (WALLS && (bits & (kNearWall << d)))
            fetch7_walled<T>(src, wall, i[d], g.N[d], base, g.stride[d], g.bdry[d], f);
        else
            fetch7<T>(src, i[d], g.N[d], base, g.stride[d], g.bdry[d], f);
        weno5_pair<T>(f, g.half_inv_dx[d], dc[d], hj[d]);
    }

    const T v_ego = ego_speed ? ego_speed[i[0] * g.N[1] + i[1]] : g.v_ego;
    T rhs;
    if (kGlobalLaxFriedrichs) {
        rhs = -v_ego * sqrt(dc[0] * dc[0] + dc[1] * dc[1]) + g.v_obs * sqrt(dc[2] * dc[2] + dc[3] * dc[3])
            + v_ego * (hj[0] + hj[1]) + g.v_obs * (hj[2] + hj[3]);
    } else {
        // Godunov flux: the exact Riemann solution for this Hamiltonian, so it
        // needs no dissipation coefficient. The pursuer uses only slopes that
        // lead down from this state and the evader only those that lead up:
        //     p_ego = max(dL, -dR, 0) = max(|dc| - hj, 0)
        //     p_obs = max(-dL, dR, 0) = max(|dc| + hj, 0)
        // Written with comparisons because fmax(NaN, 0) is 0, which would hide
        // an overflow in the stencil.
        T p[4];
#pragma unroll
        for (int d = 0; d < 4; ++d) {
            p[d] = d < 2 ? fabs(dc[d]) - hj[d] : fabs(dc[d]) + hj[d];
            if (p[d] < T(0)) p[d] = T(0);
        }
        rhs = -v_ego * sqrt(p[0] * p[0] + p[1] * p[1]) + g.v_obs * sqrt(p[2] * p[2] + p[3] * p[3]);
    }

    T v = src[idx] + dt * rhs;
    if (STAGE == 2) v = T(0.75) * vold[idx] + T(0.25) * v;
    if (STAGE == 3) v = T(1.0 / 3.0) * vold[idx] + T(2.0 / 3.0) * v;
    if (isfinite(v)) {   // NaN and infinity stay visible in the result
        if (v < g.clip_lo) v = g.clip_lo;
        if (v > g.clip_hi) v = g.clip_hi;
    }
    if (STAGE == 3)
        v = finish_step<T>(idx, v, vold[idx], double(dt), nullptr, nullptr, ttr, g.restrict_update, t_now);
    out[idx] = v;
}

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

    Game<T> g;
    g.cells = cells;
    double wavespeed = 0.0;
    for (int d = 3; d >= 0; --d) {
        g.N[d] = grid.N[d];
        g.stride[d] = d == 3 ? 1 : g.stride[d + 1] * g.N[d + 1];
        g.bdry[d] = boundaryCode(grid.bdry[d]);
        g.half_inv_dx[d] = T(0.5 / grid.dx[d]);
        wavespeed += (d < 2 ? v_ego : v_obs) / grid.dx[d];
    }
    g.v_ego = T(v_ego);
    g.v_obs = T(v_obs);
    g.clip_lo = T(std::min(opts.value_clip_lo, v0_min - margin));
    g.clip_hi = T(std::max(opts.value_clip_hi, v0_max + margin));
    g.restrict_update = opts.restrictUpdate ? 1 : 0;
    const double dt_max = check.timeStep(opts, wavespeed);

    Session s;
    T* v  = s.upload<T>(initial_data.data(), cells);
    T* y1 = s.alloc<T>(cells);
    T* y2 = s.alloc<T>(cells);
    const T* ego_speed = s.uploadOptional<T>(speeds);
    double* ttr = opts.computeTTR ? s.alloc<double>(cells) : nullptr;
    s.initState<T>(v, ttr, nullptr, nullptr, cells);
    const int blocks = blocksFor(cells, kBlock4D);
    unsigned char* wall = nullptr;
    if (!walls.empty()) {
        wall = s.uploadRaw(walls.data(), walls.size());
        mark_near_walls_kernel<T><<<blocks, kBlock4D, 0, s.stream()>>>(g, wall);
        s.launched("mark_near_walls_kernel");
    }

    if (opts.verbose) {
        std::printf("  4D pursuit-evasion (%s): %d x %d x %d x %d = %d states, dt = %.3g\n",
                    sizeof(T) == sizeof(float) ? "FP32" : "FP64", g.N[0], g.N[1], g.N[2], g.N[3], cells, dt_max);
        if (wall) std::printf("  walls: %lld states\n", (long long)std::count(walls.begin(), walls.end(), kWall));
    }

    auto launch = [&](auto kernel, const T* src, T* out, double t, double dt) {
        kernel<<<blocks, kBlock4D, 0, s.stream()>>>(g, src, v, out, wall, ego_speed, ttr, T(dt), t);
    };
    int steps = 0;
    SolveResult r;
    r.final_time = integrate(s, opts.tMax, dt_max, "pursuit_evasion_stage_kernel", [&](double t, double dt) {
        if (wall) {
            launch(pursuit_evasion_stage_kernel<T, 1, true>, v, y1, t, dt);
            launch(pursuit_evasion_stage_kernel<T, 2, true>, y1, y2, t, dt);
            launch(pursuit_evasion_stage_kernel<T, 3, true>, y2, v, t, dt);
        } else {
            launch(pursuit_evasion_stage_kernel<T, 1, false>, v, y1, t, dt);
            launch(pursuit_evasion_stage_kernel<T, 2, false>, y1, y2, t, dt);
            launch(pursuit_evasion_stage_kernel<T, 3, false>, y2, v, t, dt);
        }
        if (++steps % 50 == 0 && opts.verbose) std::printf("  step %d, t = %.3f of %.3f\n", steps, t + dt, opts.tMax);
    });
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
