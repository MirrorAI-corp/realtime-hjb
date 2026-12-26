# Using RealtimeHJB in your project

Link against the CMake target `RealtimeHJB::hjb` and include `<hjb/hjb.hpp>`. Your
project does not need to enable CUDA as a language; the target brings the include paths,
the `HJB_USE_CUDA` definition and the CUDA runtime with it. You do need the CUDA
toolkit, 12.8 or later, installed, because the library links against `libcudart`.

## Installed package

Build and install once:

```bash
cmake -S . -B build -DCMAKE_CUDA_ARCHITECTURES=89-real   # your GPU
cmake --build build -j
cmake --install build --prefix /opt/realtime-hjb
```

Then, in your project:

```cmake
cmake_minimum_required(VERSION 3.18)
project(my_planner LANGUAGES CXX)

find_package(RealtimeHJB 0.1 REQUIRED)
add_executable(my_planner main.cpp)
target_link_libraries(my_planner PRIVATE RealtimeHJB::hjb)
```

```bash
cmake -S . -B build -DCMAKE_PREFIX_PATH=/opt/realtime-hjb
```

## Source in your tree

Add the repository as a subdirectory (for example a git submodule). Examples,
tests and the install step are off by default in this mode, and the build type of
your project is left alone.

```cmake
add_subdirectory(third_party/realtime-hjb)
target_link_libraries(my_planner PRIVATE RealtimeHJB::hjb)
```

If your project installs and exports a static library of its own that links to
`RealtimeHJB::hjb`, set `HJB_INSTALL` to `ON` before `add_subdirectory`, so that
RealtimeHJB is installed and exported with it.

## FetchContent

```cmake
include(FetchContent)
FetchContent_Declare(realtime_hjb
    GIT_REPOSITORY https://github.com/MirrorAI-corp/realtime-hjb.git
    GIT_TAG v0.1.2)
FetchContent_MakeAvailable(realtime_hjb)
target_link_libraries(my_planner PRIVATE RealtimeHJB::hjb)
```

## GPU architecture

The [five functions](solvers.md) are compiled with the library, for one GPU
architecture, `89-real` unless you set `CMAKE_CUDA_ARCHITECTURES` when configuring
RealtimeHJB (for example `86-real`, a list such as `"86-real;89-real"`, or `native`
with CMake 3.24 or later). With a library built for the wrong architecture, each of them
throws `hjb::CudaError` with code 209, "no kernel image is available for execution on
the device". `hjb::Solver` compiles its kernels for the GPU that it finds.

## The run-time compiler

`hjb::Solver` and `hjb::PlanSolver` compile their kernels with NVIDIA's library NVRTC.
The library opens it when the first `Solver` is made and not before, so a program that
uses only the five functions runs without it.

- It must have the major CUDA version that RealtimeHJB was built with: `libnvrtc.so.12`
  or `libnvrtc.so.13`, with `libnvrtc-builtins` beside it.
- It is a part of the CUDA toolkit. Without the toolkit, install the package
  `cuda-nvrtc-12-8`, `cuda-nvrtc-13-0` and so on from NVIDIA's package repository.
- The loader must find it, through `ldconfig` or `LD_LIBRARY_PATH`.
- If it is missing, making a `Solver` throws `std::runtime_error`, which says all
  this. Nothing is solved on the CPU instead.
- A robot without it can use a [saved kernel](systems.md#robots-without-the-compiler).
  Kernel files are programs; take them only from a source that you trust.

Compiling takes 0.2 to 0.7 s on a Jetson AGX Thor, so make every `Solver` before the
control loop.

## Errors

The library reports every failure as an exception. It never ends the process, and prints
only what `SolveOptions::verbose` asks for, and one hint about obstacles given as a
mask.

| Exception | When | What to do |
|---|---|---|
| `std::invalid_argument` | an argument cannot be used, for example an array of the wrong length, NaN, a negative speed, or an option the solver does not support. Thrown before any GPU work; the message names the solver and the argument | fix the call, or treat the input as invalid |
| the same, from a `Model`, `Problem`, `Solver` or `Plan` | the problem cannot be solved correctly as it is stated, for example an obstacle that is too thin for the grid; see [When something is refused](systems.md#when-something-is-refused). `solve()` can throw it too, if new values of parameters or tables cause it | the message says what to change |
| `hjb::CudaError` | a CUDA call or kernel launch failed: no GPU, no device memory left, wrong GPU architecture. `code()` is the `cudaError_t` | retry or fall back |
| `hjb::SolveError` (base class of `CudaError`) | the value function overflowed, see [Concepts](concepts.md#value-function-and-target) | check the scale of `initial_data` and the constraints |
| `std::out_of_range` | `valueAt`, `gradientAt`, or `gradient()` and `inputs()` of an answer, for a state outside the grid or NaN | treat the state as not covered. Ask `verdict()` first, which returns `OutsideGrid` |
| `std::logic_error` | an answer was asked what it cannot know, for example for best inputs without the time that is left | the message says what is missing |
| `std::runtime_error` | the run-time compiler is missing, or `writeNpy()`, `saveKernel()` or `saveKernels()` could not write the file | |

A failed solve never returns a result. This matters because "not reached" is V > 0,
which a safety filter reads as "safe". So decide what your program does without a
result, for example:

<!-- cpp
const hjb::BoundaryType E = hjb::BoundaryType::Extrapolate;
const hjb::Grid grid = hjb::Grid::create(3, {-20, -20, 0}, {20, 20, 2 * M_PI}, {51, 51, 51}, {E, E, hjb::BoundaryType::Periodic});
const hjb::ArrayND collision = hjb::shapeCylinder(grid, {false, false, true}, {0, 0, 0}, 5.0);
hjb::SolveOptions opts;
opts.precision = hjb::Precision::FP32;
opts.tMax = 2;
const double v_a = 5, v_b = 5, omega_max = 1, margin = 0.4;
const std::array<double, hjb::kMaxDim> state{12, 4, M_PI};
-->
```cpp
bool unsafe = true;   // without an answer, assume the worst
try {
    const hjb::SolveResult r = hjb::gpu::solveGPU_Air3D(grid, collision, opts, v_a, v_b, omega_max);
    unsafe = hjb::valueAt(grid, r.final_data, state) <= margin;
} catch (const std::exception& e) {   // also covers std::bad_alloc
    std::fprintf(stderr, "reachability: %s\n", e.what());
}
```
<!-- cpp more
check(unsafe);
-->

After an exception, the five functions have freed all their device memory. A `Solver`
keeps its memory until it is destroyed: destroy it before you make a smaller one, if the
GPU has no room for both. Every solve can be repeated, and a `Solver` that refused new
values of a parameter works again after `set()` with other ones.

A solve clears an error that is pending in the calling thread's
`cudaGetLastError()`. If your program launches kernels itself, check that function
before you call a solver.

## Threads, memory and other CUDA work

Solves can run from several host threads at the same time, also next to other CUDA
work in the process. Every solve has its own stream, uses neither the default
stream nor global state, and gives the same result bit for bit as when it runs
alone. The solves share the GPU, so each takes longer. A call returns when its
solve is finished. The arguments must not be changed by another thread meanwhile.

Each of the five functions allocates its device buffers, runs the horizon and frees them
before it returns, so no GPU state other than the CUDA context survives between calls.
[Solvers](solvers.md#solvegpu_pursuitevasion4d) gives the memory for a 4D grid.

A `Solver` or `PlanSolver` keeps its kernels, stream and device memory as long as it
lives. It works on the GPU that is current when it is made (`cudaSetDevice()`); make the
same one current in every thread that calls it. It is for one thread at a time, but several of them can work at once, and any
number of threads can read an answer. An answer holds V on the host, 8 bytes per grid
point, and as much again for the arrival times of a reach problem and for every time in
`SolverOptions::keep`: 330 MB for 40 kept times at 101^3.

`Grid` holds the coordinates of every point in up to four dimensions, 216 MB for 51^4:
pass grids by reference, or release them with `grid.xs = {}` if you do not read them.
With more dimensions, and in a grid from `gridFor()`, `xs` is empty; use
`grid.unflatIndex()` and `grid.coord()`.
