// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Mirror AI, Corp.

#pragma once

/// Runs a system on the CPU with the same stage function as on the GPU. Much slower, but
/// needs no GPU: for tests, and to check a result in double precision.

#include "detail/march.hpp"
#include "detail/stage.hpp"
#include "detail/thread_team.hpp"
#include "hjb/core/grid.hpp"

#include <vector>

namespace hjb {
namespace detail {

/// A solve of the general solver on the host. The result is the same, bit for bit, for
/// any number of threads.
template <class System>
class HostLoop {
public:
    using T = typename System::Real;
    static constexpr int D = System::kDim;

    /// Starts at time to go 0. `threads` as in ThreadTeam.
    HostLoop(const Grid& grid, const System& system, const Schedule& schedule, unsigned threads = 0)
        : grid_(gridView<T, D>(grid)), system_(system), schedule_(schedule), team_(threads),
          buffers_{std::vector<T>(grid_.cells), std::vector<T>(grid_.cells),
                   std::vector<T>(schedule.order == 5 ? grid_.cells : 0)},
          v_(buffers_[0].data()), y1_(buffers_[1].data()), arrival_(grid_.cells) {
        checkCoordinates<T>(grid);
        const StageNumbers<T> numbers = startNumbers<T>(schedule_);
        forEachCell([&](const Cell<D>& c) {
            v_[c.idx] = startValue(grid_, system_, c, numbers);
            arrival_[c.idx] = v_[c.idx] <= T(0) ? 0.0 : double(INFINITY);
        });
    }

    /// Continues to the time to go `to`.
    void advance(double to) {
        steps_ += march(schedule_, now_, to, v_, y1_, buffers_[2].data(),
                        [&](int stage, const T* src, const T* vold, T* out, const StageNumbers<T>& numbers) {
            switch (10 * schedule_.order + stage) {
                case 11: return sweep<1, 1>(src, vold, out, numbers);
                case 21: return sweep<2, 1>(src, vold, out, numbers);
                case 22: return sweep<2, 2>(src, vold, out, numbers);
                case 51: return sweep<5, 1>(src, vold, out, numbers);
                case 52: return sweep<5, 2>(src, vold, out, numbers);
                case 53: return sweep<5, 3>(src, vold, out, numbers);
            }
        });
        now_ = to;
    }

    /// One value per grid point.
    const T* values() const { return v_; }
    /// The time to go at which V first became <= 0, INFINITY where it has not.
    const std::vector<double>& arrivals() const { return arrival_; }
    int steps() const { return steps_; }

private:
    template <class Fn>
    void forEachCell(const Fn& fn) {
        team_.run(grid_.cells, [&](int begin, int end) {
            Cell<D> c;
            for (int idx = begin; idx < end; ++idx) {
                cellAt(grid_, idx, c);
                fn(c);
            }
        });
    }
    template <int ORDER, int STAGE>
    void sweep(const T* src, const T* vold, T* out, const StageNumbers<T>& numbers) {
        forEachCell([&](const Cell<D>& c) {
            generalStage<ORDER, STAGE>(grid_, system_, c, src, vold, out, arrival_.data(), numbers);
        });
    }

    const GridView<T, D> grid_;
    const System system_;
    const Schedule schedule_;
    ThreadTeam team_;
    std::vector<T> buffers_[3];
    T *v_, *y1_;
    std::vector<double> arrival_;
    double now_ = 0.0;
    int steps_ = 0;
};

} // namespace detail
} // namespace hjb
