# Using RealtimeHJB in your project

Link against the CMake target `RealtimeHJB::hjb` and include `<hjb/hjb.hpp>`.
Your project does not need to enable CUDA as a language; the target brings the
include paths, the `HJB_USE_CUDA` definition and the CUDA runtime with it. You
do need the CUDA toolkit installed, because the library links against
`libcudart`.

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

The library is compiled for one GPU architecture, `89-real` unless you set
`CMAKE_CUDA_ARCHITECTURES` when configuring RealtimeHJB (for example
`86-real`, a list such as `"86-real;89-real"`, or `native` with CMake 3.24 or
later). With a library built for the wrong architecture, every solve throws
`hjb::CudaError` with code 209, "no kernel image is available for execution on the
device".

## Errors

The library reports every failure as an exception. It never ends the process, and
prints only what `SolveOptions::verbose` asks for.

| Exception | When | What to do |
|---|---|---|
| `std::invalid_argument` | an argument cannot be used, for example an array of the wrong length, NaN, a negative speed, or an option the solver does not support. Thrown before any GPU work; the message names the solver and the argument | fix the call, or treat the input as invalid |
| `hjb::CudaError` | a CUDA call or kernel launch failed: no GPU, no device memory left, wrong GPU architecture. `code()` is the `cudaError_t` | retry or fall back |
| `hjb::SolveError` (base class of `CudaError`) | the value function overflowed, see [Concepts](concepts.md#value-function-and-target) | check the scale of `initial_data` and the constraints |
| `std::out_of_range` | `valueAt` or `gradientAt` for a state outside the grid or NaN | treat the state as not covered |
| `std::runtime_error` | `writeNpy` could not write the whole file | |

A failed solve never returns a result. This matters because "not reached" is V > 0,
which a safety filter reads as "safe". So decide what your program does without a
result, for example:

```cpp
bool unsafe = true;   // without an answer, assume the worst
try {
    const hjb::SolveResult r = hjb::gpu::solveGPU_Air3D(grid, collision, opts, v_a, v_b, omega_max);
    unsafe = hjb::valueAt(grid, r.final_data, state) <= margin;
} catch (const std::exception& e) {   // also covers std::bad_alloc
    std::fprintf(stderr, "reachability: %s\n", e.what());
}
```

After an exception all device memory of the solve is free again, and the solve can
be repeated.

A solve clears an error that is pending in the calling thread's
`cudaGetLastError()`. If your program launches kernels itself, check that function
before you call a solver.

## Threads, memory and other CUDA work

Solves can run from several host threads at the same time, also next to other CUDA
work in the process. Every solve has its own stream, uses neither the default
stream nor global state, and gives the same result bit for bit as when it runs
alone. The solves share the GPU, so each takes longer. A call returns when its
solve is finished. The arguments must not be changed by another thread meanwhile.

Each solve allocates its device buffers, runs the horizon and frees them before
it returns, so no GPU state other than the CUDA context survives between calls.
[Solvers](solvers.md#solvegpu_pursuitevasion4d) gives the memory for a 4D grid. On
the host, `Grid` holds the coordinates of every point, 216 MB for 51^4: pass grids
by reference, or release them with `grid.xs = {}` if you do not read them.
