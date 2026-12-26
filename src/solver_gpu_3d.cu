// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Mirror AI, Corp.

/// Air3D collision-avoidance game on a 3D grid (x, y, psi), in single or
/// double precision.
///
/// The bounds on |dH/dp| do not change over time, so the time step is computed
/// once on the host. The heading varies fastest in memory, which keeps the
/// accesses of neighbouring threads together.

#include "hjb/solver_gpu_3d.hpp"
#include "detail/engine.cuh"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

namespace hjb {
namespace gpu {

namespace {

/// dV/dt = H = f0 p0 + f1 p1 + w |y p0 - x p1 - p2| - w |p2|, where
/// (f0, f1) = (-v_a + v_b cos psi, v_b sin psi) is tabulated over psi, and
/// |dH/dp| <= (|f0| + w |y|, |f1| + w |x|, 2 w) at each cell.
template <typename T>
struct Air3D : SystemDefaults<T, 3, kContinued> {
    const T *f0_table, *f1_table;
    T w;
    HJB_HD T rhs(const GridView<T, 3>& g, const Cell<3>& c, T, const T dc[3], const T hj[3]) const {
        const T x = g.coord(0, c.i[0]), y = g.coord(1, c.i[1]);
        const T f0 = f0_table[c.i[2]], f1 = f1_table[c.i[2]];
        const T H = f0 * dc[0] + f1 * dc[1] + w * (fabs(y * dc[0] - x * dc[1] - dc[2]) - fabs(dc[2]));
        const T diss = (fabs(f0) + w * fabs(y)) * hj[0] + (fabs(f1) + w * fabs(x)) * hj[1] + T(2) * w * hj[2];
        return H + diss;
    }
};

template <typename T>
SolveResult solveAir3D(const detail::Validator& check, const Grid& grid, const ArrayND& initial_data,
                       const SolveOptions& opts, double v_a, double v_b, double omega_max) {
    const int N0 = grid.N[0], N1 = grid.N[1], N2 = grid.N[2], np = grid.total_points;
    const double inv_dx0 = 1.0 / grid.dx[0], inv_dx1 = 1.0 / grid.dx[1], inv_dx2 = 1.0 / grid.dx[2];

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
    const detail::ObstacleTerm term(grid, initial_data, opts);
    T* v = s.upload<T>(term.initialData().data(), np);
    T* y1 = s.alloc<T>(np);
    T* y2 = s.alloc<T>(np);
    Air3D<T> system;
    system.f0_table = s.uploadRaw<T>(f0.data(), N2);
    system.f1_table = s.uploadRaw<T>(f1.data(), N2);
    system.w = T(omega_max);
    T* obstacle = s.uploadOptional<T>(term.values());
    const T* target = s.uploadOptional<T>(opts.target_sdf);
    double* ttr = opts.computeTTR ? s.alloc<double>(np) : nullptr;
    s.initState<T>(v, ttr, obstacle, target, np, term.height());

    int steps = 0;
    const double t_end = timeLoop(s, gridView<T, 3>(grid), system, 5, opts, dt_max, v, y1, y2, obstacle, target, ttr, term.blocks(),
                                  [&](double, double) { ++steps; });

    SolveResult r;
    s.downloadValue<T>(r.final_data.hostVec(), v, np);
    term.restore<T>(r.final_data.hostVec());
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
