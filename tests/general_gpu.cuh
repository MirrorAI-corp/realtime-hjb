// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Mirror AI, Corp.

// Runs a system written by hand on the general solver's kernels, compiled by nvcc: to
// compare with the host loop and with kernels that are generated from formulas.

#pragma once

#include "detail/engine.cuh"
#include "detail/march.hpp"

#include <vector>

namespace test {

/// One solve on the GPU, kept there. A is the type of the arrival times.
template <class System, typename A = typename System::Real>
class GpuLoop {
public:
    using T = typename System::Real;
    static constexpr int D = System::kDim;

    GpuLoop(const hjb::Grid& grid, const System& system, const hjb::detail::Schedule& schedule, bool arrivals = true)
        : grid_(hjb::detail::gridView<T, D>(grid)), shape_(hjb::detail::launchShape(grid_)), system_(system), schedule_(schedule),
          v_(s_.alloc<T>(grid_.cells)), y1_(s_.alloc<T>(grid_.cells)), y2_(schedule.order == 5 ? s_.alloc<T>(grid_.cells) : nullptr),
          arrival_(arrivals ? s_.alloc<A>(grid_.cells) : nullptr) {
        hjb::detail::checkCoordinates<T>(grid);
        start();
    }
    void start() {
        hjb::detail::general_start_kernel<System, A><<<shape_.blocks, shape_.block, 0, s_.stream()>>>(
            grid_, system_, v_, arrival_, hjb::detail::startNumbers<T>(schedule_));
        s_.launched("general_start_kernel");
        now_ = 0.0;
    }
    int advance(double to) {
        const int steps = hjb::detail::march(schedule_, now_, to, v_, y1_, y2_,
            [&](int stage, const T* src, const T* vold, T* out, const hjb::detail::StageNumbers<T>& numbers) {
                const auto launch = [&](auto kernel) {
                    kernel<<<shape_.blocks, shape_.block, 0, s_.stream()>>>(grid_, system_, src, vold, out, arrival_, numbers);
                };
                switch (10 * schedule_.order + stage) {
                    case 11: launch(hjb::detail::general_stage_kernel<System, 1, 1, A>); break;
                    case 21: launch(hjb::detail::general_stage_kernel<System, 2, 1, A>); break;
                    case 22: launch(hjb::detail::general_stage_kernel<System, 2, 2, A>); break;
                    case 51: launch(hjb::detail::general_stage_kernel<System, 5, 1, A>); break;
                    case 52: launch(hjb::detail::general_stage_kernel<System, 5, 2, A>); break;
                    case 53: launch(hjb::detail::general_stage_kernel<System, 5, 3, A>); break;
                }
                s_.launched("general_stage_kernel");
            });
        now_ = to;
        return steps;
    }
    void synchronize() { s_.synchronize(); }
    std::vector<double> values() {
        std::vector<double> v;
        s_.download<T>(v, v_, grid_.cells);
        return v;
    }
    std::vector<double> arrivals() {
        std::vector<double> t;
        s_.download<A>(t, arrival_, grid_.cells);
        return t;
    }

private:
    hjb::gpu::Session s_;
    const hjb::detail::GridView<T, D> grid_;
    const hjb::detail::LaunchShape shape_;
    const System system_;
    const hjb::detail::Schedule schedule_;
    T *v_, *y1_, *y2_;
    A* arrival_;
    double now_ = 0.0;
};

} // namespace test
