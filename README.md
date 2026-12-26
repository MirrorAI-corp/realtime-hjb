<p align="center">
  <img src="docs/images/hero.jpg" alt="A firefighting quadcopter, dispatched by RealtimeHJB, sprays water on a spot fire in dry grassland" width="100%">
</p>

# RealtimeHJB

[![CI](https://github.com/MirrorAI-corp/realtime-hjb/actions/workflows/ci.yml/badge.svg)](https://github.com/MirrorAI-corp/realtime-hjb/actions/workflows/ci.yml)
[![CodeQL](https://github.com/MirrorAI-corp/realtime-hjb/actions/workflows/codeql.yml/badge.svg)](https://github.com/MirrorAI-corp/realtime-hjb/actions/workflows/codeql.yml)
[![OpenSSF Scorecard](https://api.scorecard.dev/projects/github.com/MirrorAI-corp/realtime-hjb/badge)](https://scorecard.dev/viewer/?uri=github.com/MirrorAI-corp/realtime-hjb)
[![Release](https://img.shields.io/github/v/release/MirrorAI-corp/realtime-hjb)](https://github.com/MirrorAI-corp/realtime-hjb/releases/latest)
[![License](https://img.shields.io/badge/license-Apache--2.0-blue)](LICENSE)
[![arXiv](https://img.shields.io/badge/arXiv-2611.04096-b31b1b)](https://arxiv.org/abs/2611.04096)

RealtimeHJB is a CUDA library for Hamilton-Jacobi reachability on a grid. You write the
equations of a system with one to six states as formulas in C++. The library solves the
game between your control and the worst disturbance on one GPU and says from which
states a goal is guaranteed, how long it takes, and which input to apply now. Small
problems take milliseconds, fast enough to solve them again inside a robot's control
loop.

## What it solves

### In practice

A robot often needs to know, right now, what can happen over the next few seconds or
minutes, given how it moves and what the wind, the terrain or another agent might do.
RealtimeHJB answers four questions, for the worst that the disturbance can do:

- **Reach.** From where can we get into a target, around obstacles, and how soon? For
  example docking in a current or catching a target that moves.
- **Avoid.** From where can we stay out of an unsafe set, for the next T seconds or for
  ever? For example two aircraft that must not come too close. A safety filter uses the
  answer to change the input of another controller only when that is needed.
- **Stay.** From where can we remain within limits? For example a machine that must not
  leave its working range after a fault.
- **Worst.** How large can an error become, such as the distance to a planned path?

One of the [functions for five systems](#functions-for-five-systems) answers a fifth:

- **Dispatch.** With several vehicles in a wind or current, which one gets to each
  point first? In a strong wind it is often not the nearest one.

Wind, obstacles and limits can change for every solve without compiling again, so the
answers follow what the robot measures instead of one fixed scenario.

### Mathematically

The system has a control $u$ and a disturbance $d$, both bounded, and is linear in
both:

```math
\dot x = b(x, t) + \sum_k B_k(x, t)\, w_k, \qquad |w_k|_2 \le r_k(x, t),
```

where every $w_k$ is a part of $u$ or of $d$. For a target set
$\mathcal T = \lbrace x : l(x) \le 0 \rbrace$, and if nothing changes over time,
RealtimeHJB solves the Hamilton-Jacobi-Isaacs equation in the time to go
$t \in [0, T]$:

```math
\frac{\partial V}{\partial t} = \min\bigl\{0,\ H(x, \nabla V)\bigr\},
\qquad
H(x, p) = \min_{u} \max_{d}\ p \cdot f(x, u, d),
\qquad
V(x, 0) = l(x).
```

For avoid problems the control and the disturbance swap roles. The result is

- the **backward reachable tube** $\lbrace x : V(x, T) \le 0 \rbrace$: every state
  from which the target can be reached within $T$ against the worst disturbance (for
  avoid problems, from which the disturbance can force entry into the unsafe set);
- the **minimum time-to-reach**
  $T^\ast(x) = \min\lbrace t \le T : V(x, t) \le 0 \rbrace$;
- the **best inputs** of both players at every state;
- the same with obstacles that must not be entered, and with rates and sets that change
  over time, for which [Concepts](docs/concepts.md#tubes-and-sets) has the equation;
- for $K$ agents, the **capture-basin partition**
  $\ell(x) = \arg\min_k T_k^\ast(x)$, from a single solve rather than $K$.

Problems with more states can often be made smaller. The library finds relative states
and common motions from the formulas, proves that the answer stays the same, and splits
sets into parts where that is exact or gives a safe bound. See [Fewer
states](docs/reductions.md).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/problems-dark.png">
  <img src="docs/images/problems-light.png" alt="Three solver outputs: the Air3D unsafe set for a head-on intruder, a time-to-reach map in a wind field, and a six-drone capture-basin partition in a gusty wind">
</picture>

<sub>Output of three of the examples, drawn by
[docs/images/make_readme_figure.py](docs/images/make_readme_figure.py). Left:
relative positions from which a head-on intruder can force a collision within
2 s. Middle: time to reach a target with the wind blowing to the right; starting
upwind is faster. Right: six drones in a 20 km gusty wind field, each colour the
area that drone reaches first. Times are for one solve on an RTX 4000 Ada: left
and middle with WENO5 in FP32, right with the first-order scheme in FP64.</sub>

## A complete example

Two vehicles drive at 5 m/s in the same unknown wind. We steer the first one. Its
autopilot wants to go straight on. Is that safe, whatever the other vehicle does, and if
not, how should we steer?

```cpp
#include <hjb/hjb.hpp>
#include <cmath>
#include <cstdio>

int main() {
    hjb::Model m;
    const hjb::Expr x1 = m.state("x1"), y1 = m.state("y1"), heading1 = m.angle("heading1");
    const hjb::Expr x2 = m.state("x2"), y2 = m.state("y2"), heading2 = m.angle("heading2");
    const hjb::Expr wind = m.disturbance("wind", hjb::Interval{-3, 3});              // m/s
    m.rate(x1, 5 * cos(heading1) + wind);
    m.rate(y1, 5 * sin(heading1));
    m.rate(heading1, m.control("our turn", hjb::Interval{-1, 1}));                   // rad/s
    m.rate(x2, 5 * cos(heading2) + wind);
    m.rate(y2, 5 * sin(heading2));
    m.rate(heading2, m.disturbance("their turn", hjb::Interval{-1, 1}));

    // Can we always stay 5 m apart? Six states, but the library proves that three are enough:
    // the relative position and heading. The wind cancels.
    const hjb::Plan plan = reduce(avoid(m, hypot(x1 - x2, y1 - y2) - 5));
    const hjb::Grid grid = hjb::gridFor(plan.leaves()[0].problem().model(),
                                        {{-20, 20, 101}, {-20, 20, 101}, {0, 2 * M_PI, 72}});
    hjb::PlanSolver solver(plan, {grid});                    // compiles the GPU kernel
    const auto answer = solver.solveUntilSettled(20);        // holds without a time limit

    // In the control loop: change the input of the autopilot as little as possible.
    const hjb::SafetyFilter filter({answer}, /*rate=*/1.0);
    const std::vector<double> state = {100, 50, 0, 115, 54, M_PI};   // the other one comes towards us
    const hjb::FilterResult r = filter(state, {{"our turn", {0.0}}});
    std::printf("%s, turn at %.2f rad/s\n",
                answer->verdict(state) == hjb::Verdict::Guaranteed ? "safe" : "not safe",
                r.control.at("our turn")[0]);                // safe, turn at -0.93 rad/s
}
```

On a Jetson AGX Thor, the plan takes 10 ms, making the solver 0.3 s, the solve 0.45 s
and one call of the filter some microseconds. [Your own system](docs/systems.md)
explains every step.

## Scope and limits

- One to six states on a grid that fits into the memory of the GPU: up to 20 bytes per
  grid point in single precision. In practice, problems with up to three states can be
  solved again in a control loop, four with a coarse grid, and five or six once, when the
  program starts. An answer cannot be stored in a file yet.
- The rates must be linear in the inputs. Limits of the inputs may depend on the state
  and on time.
- The answers are numerical solutions and not certificates. A verdict has a margin for
  the error of the grid, and `audit()` tests an answer by simulation.
- Sets and obstacles must be several grid steps across. The library refuses obstacles
  that are too thin and says where.
- One GPU per solve. No Python package.

[Limits and pitfalls](docs/systems.md#limits-and-pitfalls) has the details, with
numbers.

## Performance

A system written as formulas runs as fast as a kernel written by hand for the same rules:
within 2 % for Air3D on a Jetson AGX Thor in FP32. Median times there, for one solve:

| Problem | Grid | Own function | As formulas |
|---|---|---|---|
| Air3D collision avoidance (3 states) | 51 x 51 x 51 | 19.8 ms | 20.7 ms |
| Air3D collision avoidance (3 states) | 101 x 101 x 101 | 227 ms | 241 ms |
| Vehicle in a wind field (2 states) | 200 x 200 | 25.2 ms | 23.7 ms |
| Pursuit-evasion (4 states) | 31^4 | 50.2 ms | 47.5 ms |
| Car with speed and steering angle (5 states) | 21^5 | | 240 ms |
| Hovering body (6 states) | 15^6 | | 840 ms |

The own functions on an RTX 4000 Ada, medians for the development version after 0.1.2,
measured on 2026-12-22:

| Problem | Grid | Time (FP32) |
|---|---|---|
| Air3D collision avoidance | 51 x 51 x 51 | 5.8 ms |
| Air3D collision avoidance | 101 x 101 x 101 | 69 ms |
| Vehicle in a wind field | 200 x 200 | 3.6 to 8.6 ms |
| Pursuit-evasion | 31^4 | 14.4 ms |

They are 9 to 24 times faster than the hj_reachability times published with 0.1.2, on
the same GPU. Systems written as formulas were 8 to 20 times faster than hj_reachability
on the two problems that we compared. See [Performance](docs/performance.md).

## How it works

The solvers use the standard level-set scheme of Mitchell's ToolboxLS and the JAX library
[hj_reachability](https://github.com/StanfordASL/hj_reachability): fifth-order WENO in
space, third-order TVD Runge-Kutta in time and a Lax-Friedrichs flux (Godunov in the 4D
function). For formulas, the library derives the Hamiltonian, the dissipation and the
time step, generates a kernel and compiles it at run time. Results agree with
hj_reachability to within the discretization error (see
[docs/performance.md](docs/performance.md)). The design of the five functions and its
evaluation are described in [arXiv:2611.04096](https://arxiv.org/abs/2611.04096), which
reports on version 0.1.2.

## Functions for five systems

Five systems also have a function of their own, which takes arrays instead of formulas
and compiles nothing at run time:

| Function | System | State |
|---|---|---|
| `solveGPU_HolonomicL2` | point robot, speed bound | 2D |
| `solveGPU_DoubleIntegrator2D` | position and velocity, acceleration bound | 2D |
| `solveGPU_Drifter` | vehicle in a spatially varying flow field, with a bounded disturbance | 2D |
| `solveGPU_Air3D` | two-aircraft collision avoidance game | 3D |
| `solveGPU_PursuitEvasion4D` | two agents in the plane, optional walls and speed maps | 4D |

Each takes a grid, an initial value function whose zero sublevel set is the target, and
options. It returns the value function at the horizon and, optionally, the time-to-reach
of every cell. The drifter function can also split the reachable region between several
agents (a capture-basin Voronoi partition) in one solve. [Solvers](docs/solvers.md)
says when to use which.

A solve that fails, or gets arguments it cannot use, throws an exception instead of
returning a result. Solves can run from several host threads at once.

## Build

Requirements: Linux, an NVIDIA GPU, CUDA 12.8 or later, CMake 3.18 or later and a C++17
compiler. Systems of formulas also need NVIDIA's run-time compiler, `libnvrtc.so`, when
the program runs. It is a part of the CUDA toolkit; a [saved
kernel](docs/systems.md#robots-without-the-compiler) works without it.

```bash
git clone https://github.com/MirrorAI-corp/realtime-hjb.git
cd realtime-hjb
cmake -S . -B build -DCMAKE_CUDA_ARCHITECTURES=89-real   # your GPU, see below
cmake --build build -j
ctest --test-dir build --output-on-failure
./build/examples/air3d_brt
```

Set `CMAKE_CUDA_ARCHITECTURES` to your GPU's compute capability without the dot
(`nvidia-smi --query-gpu=compute_cap --format=csv,noheader` prints it): `89-real`
for RTX 40 series and RTX Ada, `86-real` for RTX 30, `90-real` for H100,
`110-real` for Jetson AGX Thor. With CMake 3.24 or later, `native` also works.

## Prebuilt libraries and container image

The latest release is 0.1.2. It does not have the changes listed under
"Unreleased" in [CHANGELOG.md](CHANGELOG.md), some of which correct results.

Each [release](https://github.com/MirrorAI-corp/realtime-hjb/releases) has the static
library, headers and CMake config for Linux x86_64 (CUDA 12, from 12.8 on, and CUDA 13)
and aarch64 (CUDA 13, including Jetson AGX Thor). Unpack one and point
`CMAKE_PREFIX_PATH` at it; `BUILD_INFO.txt` lists the GPU architectures it contains.
Every archive carries a build provenance attestation:

```bash
gh attestation verify realtime-hjb-0.1.2-linux-x86_64-cuda13.tar.gz --repo MirrorAI-corp/realtime-hjb
```

The container image has the library, the examples and the tests on the CUDA
13.2 runtime, for x86_64 and arm64:

```bash
docker run --rm --gpus all ghcr.io/mirrorai-corp/realtime-hjb            # runs the GPU tests, a few minutes
docker run --rm --gpus all --user "$(id -u):$(id -g)" -v "$PWD":/work \
    ghcr.io/mirrorai-corp/realtime-hjb air3d_brt                         # writes ./air3d_V.npy
```

The examples write into the working directory, `/work`. Mount a directory
there and pass `--user` so the files belong to you rather than root.

## Documentation

These pages describe the `main` branch. For a release, read them at its tag.

- [Getting started](docs/getting-started.md): build, run the examples, write your first solve.
- [Your own system](docs/systems.md): write a system as formulas, ask a question, use
  the answer in a control loop, and know its limits.
- [Fewer states](docs/reductions.md): solve large problems as smaller ones, with what
  is proved and what is assumed.
- [Concepts](docs/concepts.md): value functions, questions, reachable tubes,
  time-to-reach, sign conventions, obstacles, boundaries and accuracy. Read it before
  you rely on a result.
- [Solvers](docs/solvers.md): which interface to use, and dynamics, parameters and
  options of the five functions.
- [Using RealtimeHJB in your project](docs/using-in-your-project.md): CMake
  `find_package`, `add_subdirectory` and `FetchContent`; the run-time compiler,
  errors, threads and memory.
- [Performance](docs/performance.md): timings, FP32 versus FP64, comparison with hj_reachability.
- [Changelog](CHANGELOG.md): what changed, and which results move.

## Repository layout

| Path | Contents |
|---|---|
| `include/hjb/`, `src/` | the library |
| `examples/` | small programs that each solve one problem, see the [list](docs/systems.md#examples), plus a closed-loop wildfire-fleet simulation |
| `tests/` | tests of the solvers against closed-form solutions, and of the host code (`ctest`) |
| `benchmarks/` | the timing program behind the performance tables |
| `fuzz/` | libFuzzer targets for the host-side code, run by ClusterFuzzLite |

## Citing

If you use RealtimeHJB in your research, please cite the paper:

K. Weekly and A. M. Bayen, "Online Hamilton-Jacobi Reachability Onboard the
Robot Control Loop: A Real-Time GPU Solver for Safety-Critical Autonomy,"
arXiv:2611.04096, 2026. <https://arxiv.org/abs/2611.04096>

```bibtex
@misc{weekly2026realtimehjb,
  title         = {Online Hamilton-Jacobi Reachability Onboard the Robot Control Loop:
                   A Real-Time GPU Solver for Safety-Critical Autonomy},
  author        = {Kevin Weekly and Alexandre M. Bayen},
  year          = {2026},
  eprint        = {2611.04096},
  archivePrefix = {arXiv},
  primaryClass  = {cs.RO},
  url           = {https://arxiv.org/abs/2611.04096}
}
```

[CITATION.cff](CITATION.cff) has the same information, and GitHub's "Cite this
repository" button uses it.

## Contributing and security

Issues are welcome; see [CONTRIBUTING.md](CONTRIBUTING.md) for how changes are
made. Report security problems privately as described in
[SECURITY.md](SECURITY.md).

## License

Copyright 2026 Mirror AI, Corp. Licensed under the Apache License, Version 2.0;
see [LICENSE](LICENSE) and [NOTICE](NOTICE).
