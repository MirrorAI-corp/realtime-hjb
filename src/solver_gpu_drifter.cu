// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Mirror AI, Corp.

/// 2D drifter solver with agent labels, in single or double precision.
///
///     dV/dt = H = w(x) . p - c |p|,   c = a_max - b_max,
///
/// with |dH/dp_i| <= |w_i(x)| + |c|. The dissipation uses this bound at each
/// cell, the time step its maximum over the grid.
///
/// Labels do not touch the time loop. One pass after it follows the optimal
/// trajectory from every reached cell back to an initial set, using the
/// time-to-reach field, and copies the label found there.

#include "hjb/solver_gpu_drifter.hpp"
#include "detail/runtime.cuh"
#include "detail/validate.hpp"
#include "detail/obstacle_height.hpp"
#include "detail/weno5.cuh"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <string>
#include <vector>

namespace hjb {
namespace gpu {

namespace {

// ------------------------------------------------------------------
// Launch shape
// ------------------------------------------------------------------

struct Launch2D {
    dim3 grid, block;
};

/// Blocks of 8 x 16 cells: a block then shares most of its stencil, and its
/// traces run side by side.
inline Launch2D tiles(int Nx, int Ny) {
    // gridDim.y is limited to 65535. Longer axes use rows of cells.
    if (blocksFor(Nx, 8) > 65535) return {dim3(blocksFor(Nx * Ny, 128)), dim3(128)};
    return {dim3(blocksFor(Ny, 16), blocksFor(Nx, 8)), dim3(16, 8)};
}

/// Blocks of 128 consecutive cells, the faster shape when FP64 arithmetic
/// rather than memory limits the kernel: no thread is idle at the grid edges.
inline Launch2D rows(int Nx, int Ny) { return {dim3(blocksFor(Nx * Ny, 128)), dim3(128)}; }

/// Cell (i, j) of the calling thread for either shape; false if it has none.
__device__ __forceinline__ bool threadCell(int Nx, int Ny, int& i, int& j) {
    if (blockDim.y > 1) {
        i = blockIdx.y * blockDim.y + threadIdx.y;
        j = blockIdx.x * blockDim.x + threadIdx.x;
        return i < Nx && j < Ny;
    }
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    i = idx / Ny;
    j = idx - i * Ny;
    return idx < Nx * Ny;
}

// ------------------------------------------------------------------
// Value function
// ------------------------------------------------------------------

/// Everything a stage needs that does not change during the solve.
template <typename T>
struct Drifter {
    int Nx, Ny, bdry0, bdry1;
    T inv_dx0, inv_dx1;
    T c;                          // a_max - b_max
    const T *flow_x, *flow_y;
    const T *obstacle, *target;   // null if unused
    double* ttr;                  // null if unused
    int restrict_update;
};

/// One stage. ORDER 5: WENO5 with SSP-RK3 (stages 1 to 3), stage 3 may write
/// in place. ORDER 1: first-order upwind with forward Euler (stage 1), which
/// needs out != src.
template <typename T, int ORDER, int STAGE>
__global__ void drifter_stage_kernel(Drifter<T> d, const T* __restrict__ src, const T* vold, T* out,
                                     T dt, double t_now) {
    int i, j;
    if (!threadCell(d.Nx, d.Ny, i, j)) return;
    const int idx = i * d.Ny + j;
    const T center = src[idx];

    T dc0, hj0, dc1, hj1;   // central derivative and half jump of each axis
    if (ORDER == 5) {
        weno5_axis_cj<T>(src, i, d.Nx, j,        d.Ny, d.bdry0, d.inv_dx0, dc0, hj0);
        weno5_axis_cj<T>(src, j, d.Ny, i * d.Ny, 1,    d.bdry1, d.inv_dx1, dc1, hj1);
    } else {
        const T xm = fetchB<T>(src, i - 1, d.Nx, j,        d.Ny, d.bdry0);
        const T xp = fetchB<T>(src, i + 1, d.Nx, j,        d.Ny, d.bdry0);
        const T ym = fetchB<T>(src, j - 1, d.Ny, i * d.Ny, 1,    d.bdry1);
        const T yp = fetchB<T>(src, j + 1, d.Ny, i * d.Ny, 1,    d.bdry1);
        dc0 = T(0.5) * d.inv_dx0 * (xp - xm);
        dc1 = T(0.5) * d.inv_dx1 * (yp - ym);
        hj0 = T(0.5) * d.inv_dx0 * ((xp - center) - (center - xm));
        hj1 = T(0.5) * d.inv_dx1 * ((yp - center) - (center - ym));
    }

    const T wx = d.flow_x[idx], wy = d.flow_y[idx];
    const T rhs = wx * dc0 + wy * dc1 - d.c * sqrt(dc0 * dc0 + dc1 * dc1)
                + (fabs(wx) + fabs(d.c)) * hj0 + (fabs(wy) + fabs(d.c)) * hj1;

    if (ORDER == 5) {
        rk3_stage_write<T, STAGE>(idx, center, rhs, dt, vold, out,
                                  d.obstacle, d.target, d.ttr, d.restrict_update, t_now);
    } else {
        out[idx] = finish_step<T>(idx, center + dt * rhs, center, double(dt),
                                  d.obstacle, d.target, d.ttr, d.restrict_update, t_now);
    }
}

// ------------------------------------------------------------------
// Labels
//
// Where it is smooth, the time-to-reach field t obeys c |p| - w . p = 1 with
// p = grad t. The optimal trajectory from x moves with
//     v = w - c p / |p|,
// t falls along it at unit rate, and it ends in the initial set that x is
// reached from. In wind v is not parallel to p, which is why the label must not
// come from the neighbour with the smallest t or V.
//
// t has a crease where the fronts of two agents meet and, in wind faster than
// c, a jump where one agent's reach ends. Trajectories lead away from creases
// and never cross a jump upwards.
// ------------------------------------------------------------------

/// Time-to-reach at any cell position: wraps on periodic axes, +inf at cells
/// that are not reached and outside the grid.
struct Arrival {
    const double* t;
    int Nx, Ny;
    bool per0, per1;

    template <typename T>
    __device__ explicit Arrival(const Drifter<T>& d)
        : t(d.ttr), Nx(d.Nx), Ny(d.Ny), per0(d.bdry0 == kPeriodic), per1(d.bdry1 == kPeriodic) {}

    /// Maps (i, j) onto the grid; false if it lies outside.
    __device__ __forceinline__ bool wrap(int& i, int& j) const {
        if (per0) i = ((i % Nx) + Nx) % Nx;
        if (per1) j = ((j % Ny) + Ny) % Ny;
        return i >= 0 && i < Nx && j >= 0 && j < Ny;
    }
    __device__ __forceinline__ double operator()(int i, int j) const {
        return wrap(i, j) ? t[i * Ny + j] : double(INFINITY);
    }
};

/// Slope per cell from t(0) towards t(1), second order: the difference
/// corrected with the smaller of the two neighbouring second differences
/// (ENO2). NaN if t(1) is not reached.
__device__ __forceinline__ double slope_towards(double tm1, double t0, double t1, double t2) {
    if (isinf(t1)) return double(NAN);
    const double slope = t1 - t0;
    if (isinf(tm1) || isinf(t2)) return slope;
    const double s0 = t1 - 2 * t0 + tm1, s1 = t2 - 2 * t1 + t0;
    return slope - 0.5 * (fabs(s0) < fabs(s1) ? s0 : s1);
}

/// Where the optimal trajectory through a cell leads. (x, y) is its direction,
/// scaled so that the longer component is one cell, or (0, 0) if unknown. `rise`
/// is the largest increase of t over a move by up to one cell along each axis.
struct Heading {
    float x, y, rise;
};

/// Heading of every reached cell outside the initial sets.
///
/// Each quadrant gives one candidate, from the slopes on its two sides. The
/// right one satisfies c |p| - w . p = 1 and points into its own quadrant, away
/// from any crease. Slopes taken across a crease or a jump satisfy neither.
template <typename T>
__global__ void heading_kernel(Drifter<T> d, Heading* heading) {
    int i, j;
    if (!threadCell(d.Nx, d.Ny, i, j)) return;
    const int idx = i * d.Ny + j;
    const double t0 = d.ttr[idx];
    Heading best{0.0f, 0.0f, 0.0f};
    if (t0 > 0.0 && !isinf(t0)) {
        const Arrival t(d);
        const double l = t(i - 1, j), r = t(i + 1, j), b = t(i, j - 1), u = t(i, j + 1);
        double s0[2] = {-slope_towards(r, t0, l, t(i - 2, j)), slope_towards(l, t0, r, t(i + 2, j))};
        double s1[2] = {-slope_towards(u, t0, b, t(i, j - 2)), slope_towards(b, t0, u, t(i, j + 2))};
        // An axis without any reached neighbour says nothing about its slope.
        if (isinf(l) && isinf(r)) s0[0] = s0[1] = 0.0;
        if (isinf(b) && isinf(u)) s1[0] = s1[1] = 0.0;

        const float inv_dx0 = float(d.inv_dx0), inv_dx1 = float(d.inv_dx1);
        const float wx = float(d.flow_x[idx]), wy = float(d.flow_y[idx]), c = float(d.c);
        float best_error = INFINITY;
        for (int q = 0; q < 4; ++q) {
            const float dt0 = float(s0[q & 1]), dt1 = float(s1[q >> 1]);
            const float px = dt0 * inv_dx0, py = dt1 * inv_dx1;
            const float norm = sqrtf(px * px + py * py);
            const float rate = c * norm - (wx * px + wy * py);
            if (!(norm > 0.0f && rate > 0.0f && rate < 2.0f)) continue;   // NaN too
            const float vx = (wx - c * px / norm) * inv_dx0, vy = (wy - c * py / norm) * inv_dx1;
            const float len = fmaxf(fabsf(vx), fabsf(vy));
            if (!(len > 0.0f)) continue;
            const float inwards = fminf(q & 1 ? vx : -vx, q >> 1 ? vy : -vy) / len;
            const float error = fabsf(rate - 1.0f) + fmaxf(-inwards, 0.0f);
            if (error < best_error) {
                best_error = error;
                best = Heading{vx / len, vy / len, fabsf(dt0) + fabsf(dt1)};
            }
        }
    }
    heading[idx] = best;
}

/// True if the straight line of cells from (i, j) to (i + a, j + b), `length`
/// moves long, stays on reached cells and does not slip diagonally between two
/// that are not. Keeps traces from crossing obstacles, where t is +inf.
__device__ __forceinline__ bool connected(const Arrival& t, int i, int j, int a, int b, int length) {
    int pa = 0, pb = 0;
    for (int n = 1; n <= length; ++n) {
        const int qa = int(rintf(float(a * n) / float(length))), qb = int(rintf(float(b * n) / float(length)));
        if (isinf(t(i + qa, j + qb))) return false;
        if (qa != pa && qb != pb && isinf(t(i + qa, j + pb)) && isinf(t(i + pa, j + qb))) return false;
        pa = qa;
        pb = qb;
    }
    return true;
}

/// Moves (i, j) to the neighbour with the smallest t. If none is below its own,
/// which happens next to obstacles, to the lowest cell of the nearest ring that
/// holds one. Returns false if there is none within kMaxRing cells: the front
/// then started here, not in an initial set.
__device__ __noinline__ bool descend(const Arrival& t, int& i, int& j) {
    constexpr int kMaxRing = 4;
    double best = t(i, j);
    for (int ring = 1; ring <= kMaxRing; ++ring) {
        int da = 0, db = 0;
        for (int a = -ring; a <= ring; ++a) {
            const int step = (a == -ring || a == ring) ? 1 : 2 * ring;
            for (int b = -ring; b <= ring; b += step) {
                const double tt = t(i + a, j + b);
                if (tt < best && connected(t, i, j, a, b, ring)) { best = tt; da = a; db = b; }
            }
        }
        if (da != 0 || db != 0) {
            i += da;
            j += db;
            t.wrap(i, j);
            return true;
        }
    }
    return false;
}

/// Follows the headings from each reached cell to an initial set (t = 0) and
/// copies the label there. If the heading is unknown or leads off the reached
/// cells or across a jump, the trace goes to the lowest neighbour instead.
///
/// Every trace ends: a trajectory of duration t covers at most
/// t * cells_per_time cells, the loop allows twice that, and what is left after
/// it descends strictly.
template <typename T>
__global__ void trace_labels_kernel(Drifter<T> d, const Heading* heading, const std::uint16_t* initial,
                                    std::uint16_t* labels, double cells_per_time) {
    constexpr float kStep = 0.75f;   // cells along the longer axis
    int i, j;
    if (!threadCell(d.Nx, d.Ny, i, j)) return;
    const int idx = i * d.Ny + j;
    double now = d.ttr[idx];
    std::uint16_t label = kVoronoiLabelInvalid;
    if (!isinf(now)) {
        const Arrival t(d);
        // Position = nearest cell plus an offset, which stays exact in FP32 on
        // grids of any size.
        float ox = 0.0f, oy = 0.0f;
        const int max_moves = int(2.0 * now * cells_per_time / kStep) + 16;
        for (int n = 0; n < max_moves && now > 0.0; ++n) {
            const Heading h = heading[i * d.Ny + j];
            const float x = ox + kStep * h.x, y = oy + kStep * h.y;
            int ni = i + int(rintf(x)), nj = j + int(rintf(y));
            if ((h.x != 0.0f || h.y != 0.0f) && t(ni, nj) <= now + double(h.rise)
                && connected(t, i, j, ni - i, nj - j, 1)) {
                t.wrap(ni, nj);
                ox = x - rintf(x);
                oy = y - rintf(y);
            } else {
                ni = i;
                nj = j;
                ox = oy = 0.0f;
                if (!descend(t, ni, nj)) break;
            }
            i = ni;
            j = nj;
            now = t(i, j);
        }
        while (now > 0.0 && descend(t, i, j)) now = t(i, j);
        if (now == 0.0) label = initial[i * d.Ny + j];
    }
    labels[idx] = label;
}

// ------------------------------------------------------------------
// Host side
// ------------------------------------------------------------------

/// Rejects labels that would silently give a wrong partition: a wrong length, a
/// cell with V0 <= 0 and no label (a target that belongs to no agent goes into
/// target_sdf), and an agent without any cell where V0 <= 0. Other labels on
/// cells with V0 > 0 have no effect and are accepted.
void checkLabels(const detail::Validator& check, const std::vector<std::uint16_t>& labels,
                 const ArrayND& initial_data) {
    if (labels.empty()) return;
    const std::size_t n = std::size_t(initial_data.size());
    if (labels.size() != n)
        check.fail("initial_labels has " + std::to_string(labels.size()) + " entries, the grid has " +
                   std::to_string(n) + " points");
    std::vector<char> named(65536, 0), starts(65536, 0);
    for (std::size_t i = 0; i < n; ++i) {
        const bool start = initial_data[int(i)] <= 0.0;
        if (start && labels[i] == kVoronoiLabelInvalid)
            check.fail("initial_labels[" + std::to_string(i) + "] is kVoronoiLabelInvalid, but initial_data is "
                       "<= 0 there. Give the cell its agent's label, or move a target that belongs to no "
                       "agent to target_sdf");
        named[labels[i]] = 1;
        if (start) starts[labels[i]] = 1;
    }
    for (int k = 0; k < int(kVoronoiLabelInvalid); ++k)
        if (named[k] && !starts[k])
            check.fail("initial_labels: agent " + std::to_string(k) + " has no cell with initial_data <= 0; "
                       "its initial set must contain at least one grid point");
}

template <typename T>
SolveResult solve(const Grid& grid, const ArrayND& initial_data, const SolveOptions& opts,
                  const ArrayND& flow_x, const ArrayND& flow_y, double c, double wavespeed, double dt_max) {
    const int Nx = grid.N[0], Ny = grid.N[1], np = grid.total_points;
    const bool labelled = !opts.initial_labels.empty();

    Session s;
    T* v = s.upload<T>(initial_data.data(), np);
    T* y1 = s.alloc<T>(np);
    Drifter<T> d;
    d.Nx = Nx;
    d.Ny = Ny;
    d.bdry0 = boundaryCode(grid.bdry[0]);
    d.bdry1 = boundaryCode(grid.bdry[1]);
    d.inv_dx0 = T(1.0 / grid.dx[0]);
    d.inv_dx1 = T(1.0 / grid.dx[1]);
    d.c = T(c);
    d.flow_x = s.upload<T>(flow_x.data(), np);
    d.flow_y = s.upload<T>(flow_y.data(), np);
    T* obstacle = s.uploadOptional<T>(opts.obstacle_sdf);
    d.obstacle = obstacle;
    d.target = s.uploadOptional<T>(opts.target_sdf);
    d.ttr = (opts.computeTTR || labelled) ? s.alloc<double>(np) : nullptr;
    d.restrict_update = opts.restrictUpdate ? 1 : 0;
    const detail::ObstacleHeight height(initial_data.hostVec(), opts);
    s.initState<T>(v, d.ttr, obstacle, d.target, np, height.value());

    const Launch2D shape = sizeof(T) == sizeof(float) ? tiles(Nx, Ny) : rows(Nx, Ny);
    auto launch = [&](auto kernel, const T* src, const T* vold, T* out, double t, double dt) {
        kernel<<<shape.grid, shape.block, 0, s.stream()>>>(d, src, vold, out, T(dt), t);
    };

    SolveResult r;
    if (opts.accuracy == AccuracyLevel::High || opts.accuracy == AccuracyLevel::VeryHigh) {
        T* y2 = s.alloc<T>(np);
        r.final_time = integrate(s, opts.tMax, dt_max, "drifter_stage_kernel", [&](double t, double dt) {
            launch(drifter_stage_kernel<T, 5, 1>, v, v, y1, t, dt);
            launch(drifter_stage_kernel<T, 5, 2>, y1, v, y2, t, dt);
            launch(drifter_stage_kernel<T, 5, 3>, y2, v, v, t, dt);
        });
    } else {
        r.final_time = integrate(s, opts.tMax, dt_max, "drifter_stage_kernel", [&](double t, double dt) {
            launch(drifter_stage_kernel<T, 1, 1>, v, v, y1, t, dt);
            std::swap(v, y1);
        });
    }

    std::uint16_t* labels = nullptr;
    if (labelled) {
        const std::uint16_t* initial = s.uploadRaw(opts.initial_labels.data(), np);
        labels = s.alloc<std::uint16_t>(np);
        Heading* heading = s.alloc<Heading>(np);
        const Launch2D tile = tiles(Nx, Ny);
        heading_kernel<T><<<tile.grid, tile.block, 0, s.stream()>>>(d, heading);
        trace_labels_kernel<T><<<tile.grid, tile.block, 0, s.stream()>>>(d, heading, initial, labels, wavespeed);
        s.launched("trace_labels_kernel");
    }
    s.downloadValue<T>(r.final_data.hostVec(), v, np);
    height.restore<T>(r.final_data.hostVec());
    if (opts.computeTTR) s.download<double>(r.ttr.hostVec(), d.ttr, np);
    if (labelled) {
        r.labels.resize(np);
        s.downloadRaw(r.labels.data(), labels, np);
    }
    return r;
}

double maxAbs(const ArrayND& a) {
    double m = 0.0;
    for (int i = 0; i < a.size(); ++i) m = std::max(m, std::fabs(a[i]));
    return m;
}

} // namespace

SolveResult solveGPU_Drifter(const Grid& grid, const ArrayND& initial_data, const SolveOptions& opts,
                             const ArrayND& flow_x, const ArrayND& flow_y, double a_max, double b_max) {
    const bool fp32 = opts.precision == Precision::FP32;
    const detail::Validator check("solveGPU_Drifter", grid, fp32);
    check.problem(2, initial_data, opts);
    check.field("flow_x", flow_x.data(), std::size_t(flow_x.size()), std::size_t(grid.total_points));
    check.field("flow_y", flow_y.data(), std::size_t(flow_y.size()), std::size_t(grid.total_points));
    check.speed("a_max", a_max);
    check.speed("b_max", b_max);
    checkLabels(check, opts.initial_labels, initial_data);

    const double c = a_max - b_max;
    const double wavespeed = (maxAbs(flow_x) + std::fabs(c)) / grid.dx[0]
                           + (maxAbs(flow_y) + std::fabs(c)) / grid.dx[1];
    const double dt_max = check.timeStep(opts, wavespeed);
    return fp32 ? solve<float>(grid, initial_data, opts, flow_x, flow_y, c, wavespeed, dt_max)
                : solve<double>(grid, initial_data, opts, flow_x, flow_y, c, wavespeed, dt_max);
}

SolveResult solveGPU_DrifterLow(const Grid& grid, const ArrayND& initial_data, const SolveOptions& opts,
                                const ArrayND& flow_x, const ArrayND& flow_y, double a_max, double b_max) {
    SolveOptions o = opts;
    o.accuracy = AccuracyLevel::Low;
    return solveGPU_Drifter(grid, initial_data, o, flow_x, flow_y, a_max, b_max);
}

} // namespace gpu
} // namespace hjb
