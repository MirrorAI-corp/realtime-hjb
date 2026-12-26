# Getting started

## Requirements

- Linux (tested on Ubuntu 22.04 and 24.04)
- An NVIDIA GPU and a driver that supports your CUDA toolkit
- CUDA toolkit 12.8 or later (tested with 12.8, 13.0 and 13.2)
- CMake 3.18 or later and a C++17 compiler (tested with GCC 11 and 13)
- For systems written as formulas, NVIDIA's run-time compiler `libnvrtc.so` where the
  program runs. It is a part of the CUDA toolkit. See [Using RealtimeHJB in your
  project](using-in-your-project.md#the-run-time-compiler) for computers without the
  toolkit

The library has no other dependencies.

## Build

```bash
git clone https://github.com/MirrorAI-corp/realtime-hjb.git
cd realtime-hjb
cmake -S . -B build -DCMAKE_CUDA_ARCHITECTURES=89-real
cmake --build build -j
```

`CMAKE_CUDA_ARCHITECTURES` selects the GPU the code is compiled for. Use your
GPU's compute capability without the dot, which
`nvidia-smi --query-gpu=compute_cap --format=csv,noheader` prints: `89-real` for
RTX 40 series and RTX Ada (the default), `86-real` for RTX 30, `90-real` for
H100, `110-real` for Jetson AGX Thor. With CMake 3.24 or later, `native` picks
the GPU in your machine.

Build options:

| Option | Default | Effect |
|---|---|---|
| `HJB_BUILD_EXAMPLES` | ON | build `examples/` |
| `HJB_BUILD_TESTS` | ON | build `tests/` |
| `HJB_BUILD_BENCHMARKS` | OFF | build `benchmarks/hjb_benchmark`, which times the problems of [Performance](performance.md) |
| `HJB_INSTALL` | ON | add RealtimeHJB to the install step |
| `HJB_PE4D_GLOBAL_LF` | OFF | 4D solver: global Lax-Friedrichs instead of the Godunov flux |

The examples, the tests and the install step default to OFF when the library is
added to another project.

Without `CMAKE_BUILD_TYPE`, the build is optimized (`Release`). `Debug` builds are
not optimized; to debug inside kernels as well, add `-DCMAKE_CUDA_FLAGS=-G`.

## Check the build

```bash
ctest --test-dir build --output-on-failure
```

The tests take five to ten minutes. They compare the solvers with closed-form answers
wherever one exists, and check the Air3D tube against the value verified against
hj_reachability. On a machine without a GPU, run the tests of the host code only. They
solve systems of formulas on the CPU:

```bash
ctest --test-dir build -L host --output-on-failure
```

"no kernel image is available for execution on the device" means the library was
built for another GPU: set `CMAKE_CUDA_ARCHITECTURES` as above.

## Run the examples

```bash
cd build/examples
./air3d_brt                 # Air3D tube on a 51^3 grid, FP32
./air3d_brt 101 fp64        # finer grid, double precision
./time_to_reach_2d          # time-to-reach for a vehicle in wind
./pursuit_evasion_4d        # 4D pursuit-evasion on a 31^4 grid
./floor_plan                # a way through a building, written as formulas
```

The first three use the [functions for five systems](solvers.md) and print the number of
reached cells, the solve time and a value at one state. The last one is one of [eight
programs](systems.md#examples) that write their own system as formulas. They check their
answers against known ones, and with `--host` they run without a GPU.

`air3d_brt` writes `air3d_V.npy` and `time_to_reach_2d` writes `ttr.npy`; both
explain their arguments with `--help`. To plot the files (needs numpy and
matplotlib):

```bash
python ../../examples/plot_slice.py air3d_V.npy
python ../../examples/plot_slice.py ttr.npy
```

The files do not store the grid, so the script assumes the domain of the example.
For your own arrays, give the corners with `--lower` and `--upper`.

The examples are short and commented; they are the best starting point for your
own code.

## Write your first solve

A vehicle flies in any direction at up to 1 m/s, in a wind of 0.4 m/s along x with gusts
of up to 0.25 m/s. From where does it reach a disc of radius 0.1 within 1.5 s, and how
soon?

<!-- cpp -->
```cpp
#include <hjb/hjb.hpp>

hjb::Model m;
const hjb::Expr x = m.state("x"), y = m.state("y");
const std::vector<hjb::Expr> u = m.control("u", hjb::Ball{2, 1.0});
const std::vector<hjb::Expr> gust = m.disturbance("gust", hjb::Ball{2, 0.25});
m.rate(x, 0.4 + u[0] + gust[0]);
m.rate(y, u[1] + gust[1]);

hjb::Solver solver(reach(m, hypot(x, y) - 0.1), hjb::gridFor(m, {{-1, 1, 201}, {-1, 1, 201}}));
const auto answer = solver.solve(1.5);

const std::vector<double> state = {0.6, 0.0};   // it has to fly against the wind
if (answer->verdict(state) == hjb::Verdict::Guaranteed)
    std::printf("reached within %.2f s\n", answer->arrival(state));   // 1.43 s
```
<!-- cpp more
check(answer->verdict(state) == hjb::Verdict::Guaranteed && std::fabs(answer->arrival(state) - 0.5 / 0.35) < 0.005);
-->

The exact time is 0.5 m / (1 - 0.25 - 0.4) m/s = 1.429 s. [Your own system](systems.md)
goes on from here: other questions, moving targets, obstacles, safety filters, and what
limits an answer.

## Use one of the five functions

Five systems have a function of their own, which takes arrays instead of formulas. Use
them if your data are arrays on the grid, if you want labels for several agents, or if
nothing may be compiled at run time; see [Solvers](solvers.md#which-one-to-use). Every
solve follows the same four steps.

**1. Make a grid.** Give the number of dimensions, the lower and upper corners,
the number of points per dimension and the boundary condition of each
dimension:

<!-- cpp -->
```cpp
#include <hjb/hjb.hpp>
using hjb::BoundaryType;

hjb::Grid grid = hjb::Grid::create(
    2, {-1.0, -1.0}, {1.0, 1.0}, {200, 200},
    {BoundaryType::Extrapolate, BoundaryType::Extrapolate});
```

Use `Periodic` for angles, and `ExtrapolateClamped` instead of `Extrapolate` when
parts of the domain should stay unreached ([Concepts](concepts.md#grid-and-boundaries)
explains why). Grid values are stored row-major (the last dimension
varies fastest); `grid.flatIndex2D(i, j)` and `grid.unflatIndex(flat, idx)`
convert between flat and multi-indices.

**2. Describe the target.** The initial value function must be negative exactly on the
target set. A signed distance works best, with a slope of about 1. Use the helpers in
`shapes.hpp`, or fill an `ArrayND` yourself:

```cpp
hjb::ArrayND target = hjb::shapeSphere(grid, {0.0, 0.0}, 0.1);   // disk of radius 0.1

hjb::ArrayND custom(grid);
int idx[hjb::kMaxDim];
for (int i = 0; i < grid.total_points; ++i) {
    grid.unflatIndex(i, idx);
    double x = grid.coord(0, idx[0]), y = grid.coord(1, idx[1]);
    custom[i] = std::max(std::fabs(x), std::fabs(y)) - 0.1;  // square of half-width 0.1
}
```

**3. Set the options.**

```cpp
hjb::SolveOptions opts;
opts.accuracy = hjb::AccuracyLevel::VeryHigh;  // WENO5 + TVD-RK3 (default: Low, first order)
opts.precision = hjb::Precision::FP32;         // FP64, the default, for verification
opts.tMax = 1.5;                               // horizon
opts.computeTTR = true;                        // also return time-to-reach
```

Always set `accuracy` and `precision`. The defaults are `Low` and `FP64`. `Low` is
only first-order accurate: it leaves out 3 to 4 % of the reachable cells of 2D
test problems at 200^2 and 13 to 19 % at 51^2, where `VeryHigh` leaves out less
than 1 %. `VeryHigh` in FP32 takes about as long as the defaults.

**4. Solve and read the result.**

```cpp
hjb::ArrayND wind_x(grid), wind_y(grid);
wind_x.fill(0.4);
wind_y.fill(0.0);
hjb::SolveResult r = hjb::gpu::solveGPU_Drifter(grid, target, opts, wind_x, wind_y,
                                               /*a_max=*/1.0, /*b_max=*/0.25);

// r.final_data[i] <= 0: cell i can reach the target within tMax.
// r.ttr[i]: the guaranteed time to reach it (+inf if not within tMax).
hjb::writeNpy("ttr.npy", r.ttr.data(), {200, 200});

// At a state between the grid points, for example a measured one:
const std::array<double, hjb::kMaxDim> state{0.3, 0.4};
const double ttr = hjb::valueAt(grid, r.ttr, state);
if (std::isfinite(ttr)) {
    // The fastest way to the target is to steer against the gradient of the TTR.
    const std::array<double, hjb::kMaxDim> p = hjb::gradientAt(grid, r.ttr, state);
    std::printf("reached after %.3f, steering along (%.2f, %.2f)\n", ttr, -p[0], -p[1]);
}
```

A solve throws if an argument is unusable (`std::invalid_argument`) or if it fails
(`hjb::SolveError`); it never returns a partial result. See
[Errors](using-in-your-project.md#errors) for how to handle this in a control
loop.

The solvers copy the inputs to the GPU, run the whole horizon there and copy
the result back; there is no device state to manage between calls. The first
call in a process also creates the CUDA context, which takes longer than the
solve itself, so time the second call when you benchmark.

## Next steps

- [Your own system](systems.md) and [Fewer states](reductions.md) cover systems of
  formulas from the equations to the control loop.
- [Concepts](concepts.md) explains what the value function, the tube and the
  time-to-reach mean, the sign conventions, and the limits of the method:
  obstacles, boundaries and accuracy.
- [Solvers](solvers.md) gives the dynamics and options of the five functions.
- [Using RealtimeHJB in your project](using-in-your-project.md) shows how to
  link the library from another CMake project, and covers errors, threads and
  memory.
