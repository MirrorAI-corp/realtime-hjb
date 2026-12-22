// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Mirror AI, Corp.

/// Air3D collision-avoidance game on a 3D grid (x, y, psi), in single or
/// double precision.
///
/// One kernel per Runge-Kutta stage: WENO5 stencil, Hamiltonian, Lax-Friedrichs
/// dissipation and stage combine in one launch, with stage 3 writing V in place.
/// The bounds on |dH/dp| do not change over time, so the time step is computed
/// once on the host. The heading varies fastest in memory, which keeps the
/// accesses of neighbouring threads together.

#include "hjb/solver_gpu_3d.hpp"
#include "detail/runtime.cuh"
#include "detail/validate.hpp"
#include "detail/obstacle_height.hpp"
#include "detail/weno5.cuh"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

namespace hjb {
namespace gpu {

namespace {

/// Blocks of one stage launch: either 256 consecutive cells each, or compact
/// bricks of 8 x 4 x 4 cells (psi, y, x), which need no division to find a cell
/// and share more of the stencil between threads. On an RTX 4000 Ada, bricks
/// are up to 13 % faster in FP32 and 6 to 10 % slower in FP64. They are slower
/// in FP32 too where many of their threads would fall outside the grid.
struct LaunchShape {
    bool bricks = false;
    dim3 blocks, block;

    LaunchShape(bool single_precision, int N0, int N1, int N2) {
        const int np = N0 * N1 * N2;
        block = dim3(256);
        blocks = dim3(blocksFor(np, 256));

        const dim3 brick(8, 4, 4);
        const dim3 cover(blocksFor(N2, 8), blocksFor(N1, 4), blocksFor(N0, 4));
        const double threads = 128.0 * cover.x * cover.y * cover.z;
        const bool launchable = cover.y <= 65535 && cover.z <= 65535;   // CUDA's limits
        if (single_precision && launchable && np >= 0.85 * threads) {
            bricks = true;
            block = brick;
            blocks = cover;
        }
    }
};

/// dV/dt = H = f0 p0 + f1 p1 + w |y p0 - x p1 - p2| - w |p2|, where
/// (f0, f1) = (-v_a + v_b cos psi, v_b sin psi) is tabulated over psi, and
/// |dH/dp| <= (|f0| + w |y|, |f1| + w |x|, 2 w) at each cell.
template <typename T, int STAGE>
__global__ void air3d_stage_kernel(
    const T* __restrict__ src, const T* vold, T* out,
    const T* __restrict__ f0_table, const T* __restrict__ f1_table,
    const T* __restrict__ obstacle, const T* __restrict__ target, double* ttr,
    int N0, int N1, int N2, int bdry0, int bdry1, int bdry2,
    T x_lo, T y_lo, T dx0, T dx1, T inv_dx0, T inv_dx1, T inv_dx2, T w,
    bool bricks, T dt, int restrict_update, double t_now)
{
    int i, j, k, idx;
    if (bricks) {
        k = blockIdx.x * blockDim.x + threadIdx.x;
        j = blockIdx.y * blockDim.y + threadIdx.y;
        i = blockIdx.z * blockDim.z + threadIdx.z;
        if (k >= N2 || j >= N1 || i >= N0) return;
        idx = (i * N1 + j) * N2 + k;
    } else {
        idx = blockIdx.x * blockDim.x + threadIdx.x;
        if (idx >= N0 * N1 * N2) return;
        const int ij = idx / N2;
        k = idx - ij * N2;
        i = ij / N1;
        j = ij - i * N1;
    }

    const int s0 = N1 * N2, s1 = N2;
    T dc0, hj0, dc1, hj1, dc2, hj2;
    weno5_axis_cj<T>(src, i, N0, idx - i * s0, s0, bdry0, inv_dx0, dc0, hj0);
    weno5_axis_cj<T>(src, j, N1, idx - j * s1, s1, bdry1, inv_dx1, dc1, hj1);
    weno5_axis_cj<T>(src, k, N2, idx - k,      1,  bdry2, inv_dx2, dc2, hj2);

    const T x = x_lo + T(i) * dx0, y = y_lo + T(j) * dx1;
    const T f0 = f0_table[k], f1 = f1_table[k];
    const T H = f0 * dc0 + f1 * dc1 + w * (fabs(y * dc0 - x * dc1 - dc2) - fabs(dc2));
    const T diss = (fabs(f0) + w * fabs(y)) * hj0 + (fabs(f1) + w * fabs(x)) * hj1 + T(2) * w * hj2;

    rk3_stage_write<T, STAGE>(idx, src[idx], H + diss, dt, vold, out,
                              obstacle, target, ttr, restrict_update, t_now);
}

template <typename T>
SolveResult solveAir3D(const detail::Validator& check, const Grid& grid, const ArrayND& initial_data,
                       const SolveOptions& opts, double v_a, double v_b, double omega_max) {
    const int N0 = grid.N[0], N1 = grid.N[1], N2 = grid.N[2], np = grid.total_points;
    const double inv_dx0 = 1.0 / grid.dx[0], inv_dx1 = 1.0 / grid.dx[1], inv_dx2 = 1.0 / grid.dx[2];
    const int bdry0 = boundaryCode(grid.bdry[0]), bdry1 = boundaryCode(grid.bdry[1]);
    const int bdry2 = boundaryCode(grid.bdry[2]);

    // The bound on |dH/dp| is a sum of terms in psi, |y| and |x|, so its
    // maximum over the grid is the sum of their maxima.
    std::vector<T> f0(N2), f1(N2);
    double drift = 0.0;
    for (int k = 0; k < N2; ++k) {
        const double psi = grid.coord(2, k);
        const double a = -v_a + v_b * std::cos(psi), b = v_b * std::sin(psi);
        f0[k] = T(a);
        f1[k] = T(b);
        drift = std::max(drift, std::fabs(a) * inv_dx0 + std::fabs(b) * inv_dx1);
    }
    const double max_abs_x = std::max(std::fabs(grid.min[0]), std::fabs(grid.coord(0, N0 - 1)));
    const double max_abs_y = std::max(std::fabs(grid.min[1]), std::fabs(grid.coord(1, N1 - 1)));
    const double dt_max = check.timeStep(
        opts, drift + omega_max * (max_abs_y * inv_dx0 + max_abs_x * inv_dx1 + 2.0 * inv_dx2));

    const char* precision = sizeof(T) == sizeof(float) ? "FP32" : "FP64";
    if (opts.verbose)
        std::printf("  Air3D, WENO5 + RK3, %s: %d x %d x %d = %d cells, dt %.4g\n",
                    precision, N0, N1, N2, np, dt_max);

    Session s;
    T* v = s.upload<T>(initial_data.data(), np);
    T* y1 = s.alloc<T>(np);
    T* y2 = s.alloc<T>(np);
    const T* f0_table = s.uploadRaw<T>(f0.data(), N2);
    const T* f1_table = s.uploadRaw<T>(f1.data(), N2);
    T* obstacle = s.uploadOptional<T>(opts.obstacle_sdf);
    const T* target = s.uploadOptional<T>(opts.target_sdf);
    double* ttr = opts.computeTTR ? s.alloc<double>(np) : nullptr;
    const detail::ObstacleHeight height(initial_data.hostVec(), opts);
    s.initState<T>(v, ttr, obstacle, target, np, height.value());

    const LaunchShape shape(sizeof(T) == sizeof(float), N0, N1, N2);
    auto launch = [&](auto kernel, const T* src, T* out, double t, double dt) {
        kernel<<<shape.blocks, shape.block, 0, s.stream()>>>(
            src, v, out, f0_table, f1_table, obstacle, target, ttr,
            N0, N1, N2, bdry0, bdry1, bdry2,
            T(grid.min[0]), T(grid.min[1]), T(grid.dx[0]), T(grid.dx[1]),
            T(inv_dx0), T(inv_dx1), T(inv_dx2), T(omega_max),
            shape.bricks, T(dt), opts.restrictUpdate ? 1 : 0, t);
    };
    int steps = 0;
    const double t_end = integrate(s, opts.tMax, dt_max, "air3d_stage_kernel", [&](double t, double dt) {
        launch(air3d_stage_kernel<T, 1>, v, y1, t, dt);
        launch(air3d_stage_kernel<T, 2>, y1, y2, t, dt);
        launch(air3d_stage_kernel<T, 3>, y2, v, t, dt);
        ++steps;
    });

    SolveResult r;
    s.downloadValue<T>(r.final_data.hostVec(), v, np);
    height.restore<T>(r.final_data.hostVec());
    if (ttr) s.download<double>(r.ttr.hostVec(), ttr, np);
    r.final_time = t_end;
    if (opts.verbose)
        std::printf("  Air3D, %s: reached t = %g after %d steps\n", precision, r.final_time, steps);
    return r;
}

} // namespace

SolveResult solveGPU_Air3D(const Grid& grid, const ArrayND& initial_data,
                           const SolveOptions& opts,
                           double v_a, double v_b, double omega_max) {
    const bool single = opts.precision == Precision::FP32;
    const detail::Validator check("solveGPU_Air3D", grid, single);
    check.problem(3, initial_data, opts);
    check.speed("v_a", v_a);
    check.speed("v_b", v_b);
    check.speed("omega_max", omega_max);
    if (grid.bdry[2] != BoundaryType::Periodic)
        check.fail("dimension 2 is the relative heading psi and must use BoundaryType::Periodic");
    // Any start is fine, and so is a span typed as 6.2832.
    const double span = grid.N[2] * grid.dx[2];
    if (!(std::fabs(span - 2.0 * M_PI) <= 1e-3 * 2.0 * M_PI))
        check.fail("dimension 2 is the relative heading psi in radians and must span one turn, 2 pi "
                   "(for example min 0, max 2 * M_PI); this grid spans " + std::to_string(span));

    return single ? solveAir3D<float>(check, grid, initial_data, opts, v_a, v_b, omega_max)
                  : solveAir3D<double>(check, grid, initial_data, opts, v_a, v_b, omega_max);
}

} // namespace gpu
} // namespace hjb
