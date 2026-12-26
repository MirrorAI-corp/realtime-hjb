// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Mirror AI, Corp.

/// 2D solvers: holonomic vehicle and double integrator, in double precision. Both
/// systems have a constant bound on |dH/dp|, so the time step is computed once.

#include "hjb/solver_gpu.hpp"
#include "detail/engine.cuh"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>

namespace hjb {
namespace gpu {

namespace {

/// Holonomic vehicle: dV/dt = H = -u |p|, |dH/dp_i| <= u.
struct Holonomic : SystemDefaults<double, 2, kContinued> {
    double u;
    HJB_HD double rhs(const GridView<double, 2>&, const Cell<2>&, double, const double dc[2],
                      const double hj[2]) const {
        return -u * sqrt(dc[0] * dc[0] + dc[1] * dc[1]) + u * (hj[0] + hj[1]);
    }
};

/// Double integrator: dV/dt = H = x2 p1 - u |p2|, with |dH/dp1| = |x2| at the cell
/// and |dH/dp2| <= u.
struct DoubleIntegrator : SystemDefaults<double, 2, kContinued> {
    double u;
    HJB_HD double rhs(const GridView<double, 2>& g, const Cell<2>& c, double, const double dc[2],
                      const double hj[2]) const {
        const double x2 = g.coord(1, c.i[1]);
        return x2 * dc[0] - u * fabs(dc[1]) + fabs(x2) * hj[0] + u * hj[1];
    }
};

template <class System>
SolveResult solve(const Grid& grid, const ArrayND& initial_data, const SolveOptions& opts, const System& system,
                  int order, double dt_max) {
    Session s;
    const detail::ObstacleTerm term(grid, initial_data, opts);
    const GridView<double, 2> g = gridView<double, 2>(grid);
    double* v = s.upload<double>(term.initialData().data(), g.cells);
    double* y1 = s.alloc<double>(g.cells);
    double* y2 = order == 5 ? s.alloc<double>(g.cells) : nullptr;
    double* ttr = opts.computeTTR ? s.alloc<double>(g.cells) : nullptr;
    double* obstacle = s.uploadOptional<double>(term.values());
    const double* target = s.uploadOptional<double>(opts.target_sdf);
    s.initState<double>(v, ttr, obstacle, target, g.cells, term.height());
    SolveResult r;
    r.final_time = timeLoop(s, g, system, order, opts, dt_max, v, y1, y2, obstacle, target, ttr, term.blocks(), [](double, double) {});
    s.downloadValue<double>(r.final_data.hostVec(), v, g.cells);
    term.restore<double>(r.final_data.hostVec());
    if (ttr) s.download<double>(r.ttr.hostVec(), ttr, g.cells);
    return r;
}

} // namespace

SolveResult solveGPU_HolonomicL2(const Grid& grid, const ArrayND& initial_data,
                                 const SolveOptions& opts, double inputBound) {
    const detail::Validator check("solveGPU_HolonomicL2", grid, /*single_precision=*/false);
    check.problem(2, initial_data, opts);
    check.speed("inputBound", inputBound);

    const double dt_max = check.timeStep(opts, inputBound * (1.0 / grid.dx[0]) + inputBound * (1.0 / grid.dx[1]));
    const int order = opts.accuracy == AccuracyLevel::Low ? 1 : opts.accuracy == AccuracyLevel::Medium ? 2 : 5;
    Holonomic system;
    system.u = inputBound;
    return solve(grid, initial_data, opts, system, order, dt_max);
}

SolveResult solveGPU_DoubleIntegrator2D(const Grid& grid, const ArrayND& initial_data,
                                        const SolveOptions& opts, double inputBound) {
    const detail::Validator check("solveGPU_DoubleIntegrator2D", grid, /*single_precision=*/false);
    check.problem(2, initial_data, opts);
    check.speed("inputBound", inputBound);
    if (grid.bdry[1] == BoundaryType::Periodic)
        check.fail("dimension 1 is the velocity and cannot be periodic");

    // |x2| is largest at one end of the velocity axis.
    const double max_abs_x2 = std::max(std::fabs(grid.min[1]), std::fabs(grid.coord(1, grid.N[1] - 1)));
    const double dt_max = check.timeStep(opts, max_abs_x2 * (1.0 / grid.dx[0]) + inputBound * (1.0 / grid.dx[1]));
    DoubleIntegrator system;
    system.u = inputBound;
    return solve(grid, initial_data, opts, system, 5, dt_max);
}

} // namespace gpu
} // namespace hjb
