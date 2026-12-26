// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Mirror AI, Corp.

#pragma once

/// The CUDA driver of the solvers in solver_gpu*.hpp: one kernel per Runge-Kutta stage
/// and one time loop, for grids of any dimension. stage.hpp describes a system; besides
/// it, the driver needs the time step, which the solver takes from a bound of
/// sum_i alpha_i / dx_i over the grid.

#include "detail/launch.hpp"
#include "detail/march.hpp"
#include "detail/obstacle_term.hpp"
#include "detail/runtime.cuh"
#include "detail/stage.hpp"
#include "detail/validate.hpp"

#include <cuda_runtime.h>

namespace hjb {
namespace gpu {

using namespace detail;

/// With WALLS, the two rules for walls of generalStage(): V stays above the obstacle in every
/// stage, and no value above 0 falls below all of those around it.
template <class System, int ORDER, int STAGE, bool WALLS, typename T = typename System::Real, int D = System::kDim>
__global__ void stage_kernel(GridView<T, D> g, System system, const T* __restrict__ src, const T* vold, T* out,
                             const T* __restrict__ obstacle, const T* __restrict__ target, double* ttr,
                             int restrict_update, T dt, double elapsed, T t) {
    Cell<D> c;
    if (!threadCell<T, D>(g, c)) return;
    if (!system.active(c)) return;

    constexpr bool last = STAGE == stagesOf(ORDER);
    T least = T(0);
    T v = system.limit(stageValue<ORDER, STAGE, WALLS>(g, system, c, src, vold, t, dt, &least));
    if (WALLS && isfinite(v)) {   // a failed value stays visible
        if (least > T(0) && v < least) v = least;
        if (!last && obstacle && v < obstacle[c.idx]) v = obstacle[c.idx];
    }
    if (last)
        // Stage 1 starts from the old values. Read there, the compiler loads the cell only once.
        v = finish_step<T>(c.idx, v, STAGE == 1 ? src[c.idx] : vold[c.idx], double(dt), obstacle, target, ttr, restrict_update, elapsed);
    out[c.idx] = v;
}

/// The time loop with the scheme of the given order. Returns the final time; `v`
/// ends on the buffer that holds the result. y2 is needed for order 5 only. rhs() gets the
/// physical time opts.tMax - time to go, but the obstacle and the target stay as they are.
/// `walls`: something keeps states out, see stage_kernel(). First order needs no rule for
/// that: it has one stage, and its values never fall below all of those around them.
template <class System, class OnStep, typename T = typename System::Real, int D = System::kDim>
double timeLoop(Session& s, const GridView<T, D>& g, const System& system, int order, const SolveOptions& opts,
                double dt_max, T*& v, T* y1, T* y2, const T* obstacle, const T* target, double* ttr, bool walls,
                OnStep&& on_step) {
    const LaunchShape shape = launchShape(g);
    march({order, opts.tMax, dt_max}, 0.0, opts.tMax, v, y1, y2,
          [&](int stage, const T* src, const T* vold, T* out, const StageNumbers<T>& numbers) {
        const auto launch = [&](auto kernel) {
            kernel<<<shape.blocks, shape.block, 0, s.stream()>>>(g, system, src, vold, out, obstacle, target, ttr,
                                                                 opts.restrictUpdate ? 1 : 0, numbers.dt, numbers.elapsed,
                                                                 numbers.t_from);
        };
        const auto both = [&](auto open, auto walled) { walls ? launch(walled) : launch(open); };
        switch (10 * order + stage) {
            case 11: launch(stage_kernel<System, 1, 1, false>); break;
            case 21: both(stage_kernel<System, 2, 1, false>, stage_kernel<System, 2, 1, true>); break;
            case 22: both(stage_kernel<System, 2, 2, false>, stage_kernel<System, 2, 2, true>); break;
            case 51: both(stage_kernel<System, 5, 1, false>, stage_kernel<System, 5, 1, true>); break;
            case 52: both(stage_kernel<System, 5, 2, false>, stage_kernel<System, 5, 2, true>); break;
            case 53: both(stage_kernel<System, 5, 3, false>, stage_kernel<System, 5, 3, true>); break;
        }
        s.launched("stage_kernel");
        if (stage == stagesOf(order)) on_step(numbers.elapsed, numbers.step);
    });
    return opts.tMax;
}

} // namespace gpu
} // namespace hjb
