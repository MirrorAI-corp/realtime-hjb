# Changelog

Versions follow [Semantic Versioning](https://semver.org/). Until 1.0 the API
can change between minor versions.

## [Unreleased]

This version solves systems that you write as formulas, with one to six states. It also
corrects results of the five existing functions. If you update a program, read
"Migrating from 0.1.2" and "Results that change".

### Systems of formulas (new)

- `hjb::Model`: the rates of change of any system that is linear in its control and
  disturbance, as formulas in plain C++. Inputs are limited to intervals or balls, and
  the limits may depend on states, time and parameters. `Field` adds measured data,
  `saturate()` a state that cannot leave its range. What cannot be solved correctly is
  refused with a message that names the term or the place.
- Four questions: `reach()`, also around obstacles with `keepOut()`, `avoid()`,
  `stay()` and `worst()`. Sets, rates and limits may change over time.
- `hjb::Solver` derives the Hamiltonian, the dissipation and the time step, generates a
  GPU kernel and compiles it at run time with NVIDIA's libnvrtc. It runs as fast as a
  kernel written by hand for the same rules, within 2 % for Air3D on a Jetson AGX Thor.
  `solveUntilSettled()` gives answers without a time limit. `set()`
  changes parameters and tables without compiling, `saveKernel()` takes a kernel to a
  robot without the compiler, and `Backend::Host` solves on the CPU. `distanceMap()`
  turns a map of blocked points into an obstacle.
- Beside a ridge of V and at the edge of the grid, the control gains no more than a scheme of
  first order gives, because errors of a higher order add up there and would call lost states
  safe. That costs up to 9 % of the time with three to five states, and up to 14 % with six.
- Answers in words: `verdict()` with a margin for the error of the grid, `value()` as
  bounds, `arrival()`, `inputs()` with the best inputs of both players, and
  `report()`.
- `reduce()` finds relative states and common motions, proves them from the formulas
  and solves the smaller problem, for example two vehicles in a wind with three states
  instead of six. It also takes your own coordinates and proves that they are enough.
  `decompose()` splits sets into parts and says whether the result is exact or a bound.
  `PlanSolver` solves such a problem again and again.
- `SafetyFilter` changes the input of another controller only where that is needed to
  stay safe, for one or several answers. `audit()` tests an answer by simulating the
  original system.
- Eight [examples](docs/systems.md#examples) on the ground, in the air, at sea, in space
  and in a power network. Each checks itself against known answers.
- New pages: [Your own system](docs/systems.md) and [Fewer
  states](docs/reductions.md). A test compiles and runs all code in the documentation.

### Migrating from 0.1.2

1. **Recompile everything** that includes the headers. The layouts of `ArrayND`,
   `Grid` and `SolveOptions` are different.
2. **CUDA 12.8 or later** is needed to build the library and to link a prebuilt one.
   Programs that use `hjb::Solver` need `libnvrtc.so` where they run, or a saved
   kernel. The five functions do not.
3. **`kMaxDim` is 6** and was 4. Write `std::array<double, hjb::kMaxDim>` instead of
   `std::array<double, 4>`, in calls of `Grid::create()`, the shapes, `unflatIndex()`
   and the like. An `int idx[4]` that is passed to `unflatIndex()` still works for up
   to four dimensions.
4. **`Grid::xs` is empty beyond four dimensions**, where it would take more memory than
   the solve. Use `grid.unflatIndex(i, idx)` and `grid.coord(d, idx[d])`.
5. **`SolveOptions::obstacle_sdf` is now `obstacles`** and wants a type that says
   whether the values are a mask or a distance; see below. The compiler finds these
   places.
6. **Catch exceptions.** Failures and unusable arguments throw, where 0.1.2 ended the
   process, ignored the argument or returned V0.
7. **Behaviour that changes without a message from the compiler:**
   - results, as listed in the next section, among them the 4D tubes, walls in 4D and
     drifter labels;
   - where a target and an obstacle overlap, the obstacle wins;
   - `SolveResult::ttr` is empty when `computeTTR` is false, for all solvers;
   - `Debug` builds are not optimized any more.
8. The macros `HJB_HD` and `HJB_D` are gone from the headers.

### Results that change

Counts are reached cells, 0.1.2 against this version, and the exact number where a
closed form gives one.

- **4D pursuit-evasion.** States with two equally good ways to the target, for
  example between two capture sets or straight behind a wall, were never reported
  as captured. The flux is now Godunov. The benchmark tube at 31^4 grows from 119625
  to 120861 states, at 51^4 from 888465 to 900805. With `HJB_PE4D_GLOBAL_LF` the
  flux is global Lax-Friedrichs, as before.
- **4D `wall_mask`.** Masked states now block both agents. They used to be frozen at
  their initial value, which gave the evader a place to hide and made a capture set
  inside a wall a target. They no longer influence any free state.
- **Drifter, first-order scheme (the default) with `b_max > 0`.** The dissipation
  was larger than needed. At 101^2 with a_max = 1, b_max = 0.25 in wind, 6748 cells
  become 7022 of 7458; with b_max = 0.8, 1144 become 1984 of 2088. WENO5 changes by
  a few cells.
- **Drifter labels.** In wind, 1.5 to 4.4 % of the cells got the wrong agent at
  201^2, and a finer grid hardly helped. Now 0.1 to 0.3 % do with WENO5, and the
  share halves when the resolution doubles. Labels also cross periodic axes and do
  not cross obstacles.
- **Steep V0 in FP32 with WENO5.** From |grad V| of about 9000 the front froze and
  the solve returned V0 as its result. The drifter tube for V0 = +-1000 (inside,
  outside) at 200^2 had 316 cells, as many as V0; now 29254. The Air3D tube for V0
  times 1e4 had 7341 cells, now 11195.
- **Obstacles given as masks, cost maps or distances in other units.** Beside an
  obstacle much steeper than V0, such as +1 inside and -1 outside, WENO5 reported cells
  as reached that are too far away or sealed off: in 63 of 150 test problems with masks
  of 1e6 (in FP32, 0.1.2 instead froze its front beside masks of 1000 and more). Masks
  now have a type of their own and are converted to a distance, which gave none in
  those problems; see `SolveOptions::obstacles` below. A distance about as steep as V0
  is used as before.
- **Obstacles with WENO5.** They hold now. The scheme let the front through walls: of 60
  small closed rooms at an angle, with walls 4 cells thick, 41 counted as reached after six
  crossings of the domain, now none. Of 2000 targets inside a closed ring in a varying
  flow, 500 were reached from outside, now none. Behind a wall, arrival times are 10 to
  16 % less exact than before, on the late side. Solves with obstacles take longer, see
  [Performance](docs/performance.md#single-precision-real-time-mode). Results without
  obstacles and with `AccuracyLevel::Low` do not change.
- **Obstacles that cover part of a target.** The obstacle now wins, also at time 0.
  The order is max(obstacles, min(target_sdf, V)); it was min(target_sdf, max(V,
  obstacles)). A target covered by an obstacle one cell larger let 7123 cells be
  reached, now 0. Covered cells have a TTR of +infinity instead of 0.
- **Periodic position of the double integrator.** It was treated as open. A target
  at the seam of a ring reached 1454 cells, the same target elsewhere 1215; now
  both reach 1215.
- **Shapes on periodic axes.** `shapeSphere`, `shapeCylinder` and `shapeRectangle`
  measure the short way round, so a set that crosses the seam keeps its other half.
- **`final_time`** equals `tMax` exactly.

The Air3D tube of the benchmark (11197 cells at 51^3) and the holonomic results do
not change.

### Changed

- **`SolveOptions::obstacles` replaces `obstacle_sdf`** and takes one of two types, so
  that a mask and a distance cannot be mixed up. Code that sets `obstacle_sdf` no longer
  compiles:

  ```cpp
  opts.obstacle_sdf = values;                                          // 0.1.2
  opts.obstacles = hjb::ObstacleDistance(values);                      // values are a distance
  opts.obstacles = hjb::obstacleDistance(grid, hjb::ObstacleMask(blocked));   // from a mask
  ```

  `obstacleDistance` takes 1 ms on a 200^2 grid and 50 ms on 101^3. Call it once per
  map and keep the result. An `ObstacleMask` can be assigned too; every solve then
  converts it again, and the first one prints a message.
- **Failures throw.** A solve that fails never returns a result. CUDA errors throw
  `hjb::CudaError`, where 0.1.2 ended the process, or in four of the five solvers
  returned V0 when the library had been built for another GPU. A value function
  that overflows throws `hjb::SolveError`.
- **Arguments are checked** before any GPU work, and unusable ones throw
  `std::invalid_argument`: arrays of the wrong length (0.1.2 ignored a wrong
  `obstacle_sdf`, `target_sdf`, `wall_mask`, `ego_speed_map` or `initial_labels`),
  NaN and infinity, an obstacle that covers the whole grid, negative speeds,
  `factorCFL` outside (0, 1], labels that would give a wrong partition, and
  obstacles or `target_sdf` for the 4D solver, which never read them.
- The heading axis of Air3D must be periodic and span 2 pi. Other axes gave a wrong
  tube.
- `SolveResult::ttr` is empty when `computeTTR` is false, for all solvers.
- The 4D value clip is widened where it would cut into the range of V0.
- `ArrayND` lives on the host only. The device methods that were declared but never
  defined are gone, and its layout no longer depends on `HJB_USE_CUDA`.
- `HJB_AIR3D_STEP_MODE` is gone. Air3D launches its kernels directly.
- As a subproject, RealtimeHJB no longer sets the build type of the parent project,
  and adds its install rules only with `HJB_INSTALL`. `Debug` builds are not
  optimized any more.
- The examples reject arguments they do not understand.
- Grids, shapes, queries, obstacles and `writeNpy` take up to six dimensions.

### Added

- `hjb/query.hpp`: `contains()`, `valueAt()` and `gradientAt()` read a result at a
  continuous state.
- `BoundaryType::ExtrapolateClamped`, for problems where parts of the domain must
  stay unreached. `Extrapolate`, still the default, can report them as reached; see
  "Grid and boundaries" in docs/concepts.md.
- Solves can run from several host threads and next to other CUDA work. Each has its
  own stream. In 0.1.2, Air3D ended the process when another thread used CUDA.
- Periodic axes in the 4D solver.
- `benchmarks/hjb_benchmark` (`HJB_BUILD_BENCHMARKS`), also for systems of formulas,
  tests of every solver against closed-form solutions, and host tests that CI runs
  without a GPU.
- The docs state the limits of the method: accuracy of the default scheme, thin
  obstacles, masks, boundaries, the slope of V0 and the domain margin of the 4D solver.

### Performance

Median times on an RTX 4000 Ada, 0.1.2 against this version:

| Problem | FP32 | FP64 |
|---|---|---|
| Air3D 51^3 | 8.92 to 5.88 ms | 208 to 140 ms |
| Air3D 101^3 | 103 to 71.2 ms | 3.10 to 2.04 s |
| Drifter 200^2, constant wind | 6.74 to 3.77 ms | 140 to 57.4 ms |
| Drifter 200^2, varying wind | 13.4 to 8.88 ms | 282 to 144 ms |
| Drifter 200^2, labels, first order | 3.91 to 1.64 ms | |
| Pursuit-evasion 31^4 | 16.2 to 14.5 ms | |
| Pursuit-evasion 51^4 | 221 to 183 ms | 6.29 to 4.07 s |
| Holonomic 200^2 | | 64.4 to 41.1 ms |
| Double integrator 200^2 | | 128 to 75.6 ms |

On a Jetson AGX Thor in FP32, measured in the same way for both versions:

| Problem | 0.1.2 to this version |
|---|---|
| Air3D 51^3 | 30.5 to 19.9 ms |
| Air3D 101^3 | 359 to 231 ms |
| Drifter 200^2, constant wind | 19.2 to 10.5 ms |
| Drifter 200^2, varying wind | 37.4 to 25.1 ms |
| Pursuit-evasion 31^4 | 55.6 to 50.5 ms |
| Pursuit-evasion 51^4 | 618 to 516 ms |

## [0.1.2] - 2026-11-04

- The paper is on arXiv: [arXiv:2611.04096](https://arxiv.org/abs/2611.04096).
  The README has the citation and BibTeX; `CITATION.cff` enables GitHub's
  "Cite this repository".
- The library builds without compiler warnings: `Grid`'s methods are host-only
  and no longer marked `__host__ __device__`.
- `fleet_sim` computes frame sizes in `size_t`, so very large grids cannot
  overflow `int` (its output is unchanged).

## [0.1.1] - 2026-10-27

- `examples/wildfire/plot_frame.py` draws `fleet_sim` frames; the frame layout
  is documented in `fleet_sim.cpp`.
- The container image's working directory is writable by any user, so the
  examples run with `docker run --user`.
- Docs: mount and `--user` for the container examples; the FetchContent
  example pins a release tag instead of `main`.

## [0.1.0] - 2026-10-27

First public release.

- GPU solvers for five problem classes: holonomic and double-integrator reach
  problems (FP64), the Air3D collision-avoidance game, a 4D pursuit-evasion
  game, and a 2D drifter in a wind field with agent labels for capture-basin
  partitioning (FP32 or FP64).
- Time-to-reach maps, reach-avoid terms (obstacle_sdf, target_sdf) and
  backward reachable tubes or sets.
- CMake package `RealtimeHJB::hjb` for `find_package`, `add_subdirectory` and
  `FetchContent`.
- Examples: Air3D tube, 2D time-to-reach, 4D pursuit-evasion, and a closed-loop
  wildfire-response simulation with six drones.
- Prebuilt static libraries for Linux x86_64 (CUDA 12 and 13) and aarch64
  (CUDA 13, including Jetson AGX Thor).
- Container image `ghcr.io/mirrorai-corp/realtime-hjb` with the examples and
  tests, for x86_64 and arm64.
- `Grid::create` and `writeNpy` reject invalid arguments with
  `std::invalid_argument`.
