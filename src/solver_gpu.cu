// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Mirror AI, Corp.

/// 2D solvers: holonomic vehicle and double integrator, in double precision.
///
/// The WENO5 schemes run one kernel per Runge-Kutta stage: stencil, Hamiltonian,
/// Lax-Friedrichs dissipation and stage combine in one launch, with stage 3
/// writing V in place. Both systems have a constant bound on |dH/dp|, so the
/// time step is computed once on the host.

#include "hjb/solver_gpu.hpp"
#include "detail/runtime.cuh"
#include "detail/validate.hpp"
#include "detail/obstacle_height.hpp"
#include "detail/weno5.cuh"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>

namespace hjb {
namespace gpu {

namespace {

// Smaller blocks than in 3D: a 200 x 200 grid in blocks of 256 is only 157
// blocks, which spreads unevenly over the multiprocessors.
constexpr int kBlock2D = 128;

// ------------------------------------------------------------------
// Holonomic vehicle: dV/dt = H = -u |p|, |dH/dp_i| <= u.
// ------------------------------------------------------------------

/// First-order upwind and second-order ENO derivatives of one axis, as
/// (central average, half jump).
template <int ORDER>
__device__ __forceinline__ void low_order_axis_cj(const double* __restrict__ V, int idxc, int N,
                                                  int base, int stride, int bdry,
                                                  double inv_dx, double& dc, double& hj) {
    const double c  = V[base + idxc * stride];
    const double m1 = fetchB<double>(V, idxc - 1, N, base, stride, bdry);
    const double p1 = fetchB<double>(V, idxc + 1, N, base, stride, bdry);
    double dL = c - m1, dR = p1 - c;
    if (ORDER == 2) {
        const double m2 = fetchB<double>(V, idxc - 2, N, base, stride, bdry);
        const double p2 = fetchB<double>(V, idxc + 2, N, base, stride, bdry);
        // Correct each side with the smaller of its two second differences.
        const double sm = dL - (m1 - m2), s0 = dR - dL, sp = (p2 - p1) - dR;
        dL += 0.5 * (fabs(sm) <= fabs(s0) ? sm : s0);
        dR -= 0.5 * (fabs(s0) <= fabs(sp) ? s0 : sp);
    }
    dc = 0.5 * (dL + dR) * inv_dx;
    hj = 0.5 * (dR - dL) * inv_dx;
}

/// One stage of the holonomic scheme. ORDER 5: WENO5 with SSP-RK3 (stages 1 to
/// 3). ORDER 2: ENO2 with SSP-RK2 (stages 1 and 2). ORDER 1: first-order upwind
/// with forward Euler (stage 1). Only the last stage finishes the time step;
/// ORDER 5 may write it in place, the others need out != src.
template <int ORDER, int STAGE>
__global__ void holonomic_stage_kernel(
    const double* __restrict__ src, const double* vold, double* out,
    const double* __restrict__ obstacle, const double* __restrict__ target, double* ttr,
    int Nx, int Ny, int bdry0, int bdry1, double inv_dx0, double inv_dx1, double u,
    double dt, int restrict_update, double t_now)
{
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= Nx * Ny) return;
    const int i = idx / Ny, j = idx - i * Ny;

    double dc0, hj0, dc1, hj1;
    if (ORDER == 5) {
        weno5_axis_cj<double>(src, i, Nx, j,      Ny, bdry0, inv_dx0, dc0, hj0);
        weno5_axis_cj<double>(src, j, Ny, i * Ny, 1,  bdry1, inv_dx1, dc1, hj1);
    } else {
        low_order_axis_cj<ORDER>(src, i, Nx, j,      Ny, bdry0, inv_dx0, dc0, hj0);
        low_order_axis_cj<ORDER>(src, j, Ny, i * Ny, 1,  bdry1, inv_dx1, dc1, hj1);
    }
    const double rhs = -u * sqrt(dc0 * dc0 + dc1 * dc1) + u * (hj0 + hj1);

    if (ORDER == 5) {
        rk3_stage_write<double, STAGE>(idx, src[idx], rhs, dt, vold, out,
                                       obstacle, target, ttr, restrict_update, t_now);
        return;
    }
    double v = src[idx] + dt * rhs;
    if (ORDER == 2 && STAGE == 2) v = 0.5 * (vold[idx] + v);
    if (STAGE == ORDER)
        v = finish_step<double>(idx, v, vold[idx], dt, obstacle, target, ttr, restrict_update, t_now);
    out[idx] = v;
}

// ------------------------------------------------------------------
// Double integrator: dV/dt = H = x2 p1 - u |p2|, with |dH/dp1| = |x2| at the
// cell and |dH/dp2| <= u.
// ------------------------------------------------------------------
template <int STAGE>
__global__ void double_integrator_stage_kernel(
    const double* __restrict__ src, const double* vold, double* out,
    const double* __restrict__ obstacle, const double* __restrict__ target, double* ttr,
    int Nx, int Ny, int bdry0, int bdry1, double x2_lo, double dx1,
    double inv_dx0, double inv_dx1, double u,
    double dt, int restrict_update, double t_now)
{
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= Nx * Ny) return;
    const int i = idx / Ny, j = idx - i * Ny;
    const double x2 = x2_lo + j * dx1;

    double dc0, hj0, dc1, hj1;
    weno5_axis_cj<double>(src, i, Nx, j,      Ny, bdry0, inv_dx0, dc0, hj0);
    weno5_axis_cj<double>(src, j, Ny, i * Ny, 1,  bdry1, inv_dx1, dc1, hj1);
    const double rhs = x2 * dc0 - u * fabs(dc1) + fabs(x2) * hj0 + u * hj1;

    rk3_stage_write<double, STAGE>(idx, src[idx], rhs, dt, vold, out,
                                   obstacle, target, ttr, restrict_update, t_now);
}

/// Inputs and buffers both solvers share.
struct Problem2D {
    Session s;
    const detail::ObstacleHeight height;
    int np, blocks, restrict_update;
    double *v, *ttr, *obstacle, *target;

    Problem2D(const Grid& grid, const ArrayND& initial_data, const SolveOptions& opts)
        : height(initial_data.hostVec(), opts), np(grid.total_points), blocks(blocksFor(np, kBlock2D)), restrict_update(opts.restrictUpdate ? 1 : 0),
          v(s.upload<double>(initial_data.data(), np)),
          ttr(opts.computeTTR ? s.alloc<double>(np) : nullptr),
          obstacle(s.uploadOptional<double>(opts.obstacle_sdf)),
          target(s.uploadOptional<double>(opts.target_sdf)) {
        s.initState<double>(v, ttr, obstacle, target, np, height.value());
    }

    SolveResult result(const double* v_final, double t) {
        SolveResult r;
        s.downloadValue<double>(r.final_data.hostVec(), v_final, np);
        height.restore<double>(r.final_data.hostVec());
        if (ttr) s.download<double>(r.ttr.hostVec(), ttr, np);
        r.final_time = t;
        return r;
    }
};

} // namespace

SolveResult solveGPU_HolonomicL2(const Grid& grid, const ArrayND& initial_data,
                                 const SolveOptions& opts, double inputBound) {
    const detail::Validator check("solveGPU_HolonomicL2", grid, /*single_precision=*/false);
    check.problem(2, initial_data, opts);
    check.speed("inputBound", inputBound);

    const int Nx = grid.N[0], Ny = grid.N[1];
    const double inv_dx0 = 1.0 / grid.dx[0], inv_dx1 = 1.0 / grid.dx[1];
    const int bdry0 = boundaryCode(grid.bdry[0]), bdry1 = boundaryCode(grid.bdry[1]);
    const double dt_max = check.timeStep(opts, inputBound * inv_dx0 + inputBound * inv_dx1);

    Problem2D p(grid, initial_data, opts);
    double* v = p.v;
    double* y1 = p.s.alloc<double>(p.np);

    auto launch = [&](auto kernel, const double* src, const double* vold, double* out, double t, double dt) {
        kernel<<<p.blocks, kBlock2D, 0, p.s.stream()>>>(
            src, vold, out, p.obstacle, p.target, p.ttr,
            Nx, Ny, bdry0, bdry1, inv_dx0, inv_dx1, inputBound, dt, p.restrict_update, t);
    };

    double t = 0.0;
    if (opts.accuracy == AccuracyLevel::Low) {
        t = integrate(p.s, opts.tMax, dt_max, "holonomic_stage_kernel", [&](double t0, double dt) {
            launch(holonomic_stage_kernel<1, 1>, v, v, y1, t0, dt);
            std::swap(v, y1);
        });
    } else if (opts.accuracy == AccuracyLevel::Medium) {
        double* y2 = p.s.alloc<double>(p.np);
        t = integrate(p.s, opts.tMax, dt_max, "holonomic_stage_kernel", [&](double t0, double dt) {
            launch(holonomic_stage_kernel<2, 1>, v, v, y1, t0, dt);
            launch(holonomic_stage_kernel<2, 2>, y1, v, y2, t0, dt);
            std::swap(v, y2);
        });
    } else {
        double* y2 = p.s.alloc<double>(p.np);
        t = integrate(p.s, opts.tMax, dt_max, "holonomic_stage_kernel", [&](double t0, double dt) {
            launch(holonomic_stage_kernel<5, 1>, v, v, y1, t0, dt);
            launch(holonomic_stage_kernel<5, 2>, y1, v, y2, t0, dt);
            launch(holonomic_stage_kernel<5, 3>, y2, v, v, t0, dt);
        });
    }
    return p.result(v, t);
}

SolveResult solveGPU_DoubleIntegrator2D(const Grid& grid, const ArrayND& initial_data,
                                        const SolveOptions& opts, double inputBound) {
    const detail::Validator check("solveGPU_DoubleIntegrator2D", grid, /*single_precision=*/false);
    check.problem(2, initial_data, opts);
    check.speed("inputBound", inputBound);
    if (grid.bdry[1] == BoundaryType::Periodic)
        check.fail("dimension 1 is the velocity and cannot be periodic");

    const int Nx = grid.N[0], Ny = grid.N[1];
    const double inv_dx0 = 1.0 / grid.dx[0], inv_dx1 = 1.0 / grid.dx[1];
    const int bdry0 = boundaryCode(grid.bdry[0]), bdry1 = boundaryCode(grid.bdry[1]);
    // |x2| is largest at one end of the velocity axis.
    const double max_abs_x2 = std::max(std::fabs(grid.min[1]), std::fabs(grid.coord(1, Ny - 1)));
    const double dt_max = check.timeStep(opts, max_abs_x2 * inv_dx0 + inputBound * inv_dx1);

    Problem2D p(grid, initial_data, opts);
    double* y1 = p.s.alloc<double>(p.np);
    double* y2 = p.s.alloc<double>(p.np);

    auto launch = [&](auto kernel, const double* src, double* out, double t, double dt) {
        kernel<<<p.blocks, kBlock2D, 0, p.s.stream()>>>(
            src, p.v, out, p.obstacle, p.target, p.ttr,
            Nx, Ny, bdry0, bdry1, grid.min[1], grid.dx[1], inv_dx0, inv_dx1, inputBound,
            dt, p.restrict_update, t);
    };
    const double t = integrate(p.s, opts.tMax, dt_max, "double_integrator_stage_kernel",
                               [&](double t0, double dt) {
        launch(double_integrator_stage_kernel<1>, p.v, y1, t0, dt);
        launch(double_integrator_stage_kernel<2>, y1, y2, t0, dt);
        launch(double_integrator_stage_kernel<3>, y2, p.v, t0, dt);
    });
    return p.result(p.v, t);
}

} // namespace gpu
} // namespace hjb
