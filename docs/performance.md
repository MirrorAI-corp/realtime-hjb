# Performance

All timings are for one solve of the full horizon, measured on the host
around the library call (including the argument checks and the copies to and from
the GPU), after untimed warm-up solves in the same process. Each number is the
median of repeated runs, with `computeTTR` off. The benchmark problems, the
comparison with hj_reachability and the measurement procedure are described in the
paper, [arXiv:2611.04096](https://arxiv.org/abs/2611.04096).

The first four sections are about the [five functions](solvers.md), and
[one](#systems-of-formulas) about systems of formulas. The numbers come from these
versions:

- **RealtimeHJB**: the development version after 0.1.2, measured on 2026-12-26 on the
  desktop (driver 580.178.04, CUDA 13.2, 5 to 20 repeats) and on 2026-12-22 on the Jetson.
  Systems of formulas were measured on 2026-12-26 on both.
- **hj_reachability and torch.compile, and the paper**: measured for version 0.1.2.
  The paper therefore gives longer RealtimeHJB times than the tables here.

Desktop: NVIDIA RTX 4000 Ada Generation (20 GB), CUDA 13.2.
Embedded: NVIDIA Jetson AGX Thor developer kit, 120 W mode.

## Single precision (real-time mode)

| Problem | Grid | RealtimeHJB | Rate | hj_reachability (JAX) | torch.compile |
|---|---|---|---|---|---|
| Air3D | 51^3 | 5.82 ms | 172 Hz | 52.3 ms | 50.0 ms |
| Air3D | 101^3 | 68.5 ms | 15 Hz | 804 ms | 178 ms |
| Drifter, constant wind | 200^2 | 3.58 ms | 279 Hz | 86.4 ms | 107 ms |
| Drifter, spatially varying wind | 200^2 | 8.60 ms | 116 Hz | 159 ms | 223 ms |
| Pursuit-evasion 4D | 31^4 | 14.4 ms | 69 Hz | 150 ms | 27.6 ms |
| Pursuit-evasion 4D | 51^4 | 176 ms | 5.7 Hz | 3885 ms | 573 ms |

hj_reachability 0.7.0 ran on the same GPU. The torch.compile column is a
PyTorch implementation of the same scheme.

Two of the comparisons are not between identical schemes. The drifter solver uses
the bound |a_max - b_max| for the dissipation and the time step, the reference
a_max + b_max, so RealtimeHJB takes 34 % fewer time steps in constant wind and
18 % fewer in varying wind. The 4D solver uses a Godunov flux, the reference
global Lax-Friedrichs; the number of steps is the same.

With an obstacle, WENO5 needs a rule that keeps walls closed (see
[Obstacles and reach-avoid](concepts.md#obstacles-and-reach-avoid)). Compared with the
same solve without the rule, that takes 3 % more time for a drifter at 200^2, 6 % at 500^2
and 8 % at 1000^2, 3 % for Air3D, and 4 % in FP64. On a Jetson AGX Thor it is -2 to +9 %,
and 10 to 12 % at 1600^2. `AccuracyLevel::Low` takes no longer than before.

`computeTTR` adds 0.1 ms to the drifter, 0.3 ms to Air3D at 51^3 and 3 ms to the
4D problem at 31^4.

## Double precision

| Problem | Grid | RealtimeHJB | hj_reachability | torch.compile |
|---|---|---|---|---|
| Holonomic | 200^2 | 40.9 ms | 280 ms | 96 ms |
| Double integrator | 200^2 | 74.9 ms | 271 ms | 185 ms |
| Drifter, constant wind | 200^2 | 56.3 ms | 561 ms | 206 ms |
| Drifter, spatially varying wind | 200^2 | 141 ms | 1128 ms | 400 ms |
| Air3D | 101^3 | 1.99 s | 7.04 s | 4.37 s |
| Pursuit-evasion 4D | 51^4 | 4.04 s | 28.5 s | 8.41 s |

FP64 is 16 to 29 times slower than FP32 on this GPU, which, like other
workstation and consumer GPUs, runs FP64 at 1/64 of the FP32 rate.

## Jetson AGX Thor (FP32)

| Problem | Grid | RealtimeHJB | Rate | RealtimeHJB 0.1.2 | hj_reachability |
|---|---|---|---|---|---|
| Air3D | 41^3 | 10.6 ms | 95 Hz | 16.4 ms | 68.5 ms |
| Air3D | 51^3 | 19.9 ms | 50 Hz | 30.5 ms | 110 ms |
| Air3D | 101^3 | 231 ms | 4.3 Hz | 359 ms | 1848 ms |
| Drifter, constant wind | 200^2 | 10.5 ms | 95 Hz | 19.2 ms | 167 ms |
| Drifter, spatially varying wind | 200^2 | 25.1 ms | 40 Hz | 37.4 ms | 289 ms |
| Pursuit-evasion 4D | 31^4 | 50.5 ms | 20 Hz | 55.6 ms | 392 ms |
| Pursuit-evasion 4D | 51^4 | 516 ms | 1.9 Hz | 618 ms | not measured |

L4T R38.4, CUDA 13.0. Both versions ran `hjb_benchmark` alternately in seven rounds
on the idle board; each number is the median of the seven medians. The clocks were
not pinned with `jetson_clocks`. They were for hj_reachability and for the times of
0.1.2 in the paper, which are up to 8 % shorter than the ones here.

The board and the desktop reach the same cells: of 84 problems over all solvers, with
the same input, none had a cell that only one of them reached. V differed by 2e-5 at
most in FP32 and 4e-12 in FP64.

## Systems of formulas

All times are for a Jetson AGX Thor (120 W mode, CUDA 13.0) in FP32, unless the text says
otherwise.

**Against kernels written by hand.** The same system was written twice for the same
scheme: as formulas, and as a C++ kernel by hand, compiled with the library. The time is
that of the time steps alone, median of alternating runs. A stage is one of the three
Runge-Kutta stages of a step at one grid point. The kernels by hand do without the
[limits at ridges and edges](systems.md#limits-and-pitfalls) that keep V from getting too
good. These cost what the last but one column says:

| System | Grid | Steps | By hand | Formulas | | Grid points x stages per second |
|---|---|---|---|---|---|---|
| Air3D, 3 states | 41^3 | 174 | 9.71 ms | 10.2 ms | +5.1 % | 3.5 x 10^9 |
| Air3D | 51^3 | 217 | 18.8 ms | 20.4 ms | +8.8 % | 4.2 x 10^9 |
| Air3D | 101^3 | 434 | 222 ms | 242 ms | +9.3 % | 5.5 x 10^9 |
| Car with speed, 4 states | 31^4 | 34 | 24.7 ms | 24.9 ms | +0.7 % | 3.8 x 10^9 |
| Car with speed | 51^4 | 56 | 279 ms | 296 ms | +6.1 % | 3.8 x 10^9 |
| Car with speed and steering angle, 5 states | 21^5 | 49 | 209 ms | 213 ms | +2.1 % | 2.8 x 10^9 |
| Hovering body with a tilting thrust, 6 states | 15^6 | 51 | 755 ms | 822 ms | +8.9 % | 2.1 x 10^9 |
| Arm with three links, 6 states | 15^6 | 192 | 3067 ms | 3504 ms | +14 % | 1.9 x 10^9 |

With the limits in the kernel by hand as well, the formulas of Air3D are 1.2 to 1.7 %
slower than it on the three grids, and 2.5 % faster in FP64. In FP64 the limits cost 12
to 20 %. The control of a drifter moves the state in every direction by itself; there
they count only at the edge and cost nothing.

**Against the five functions.** Whole calls with the median of five rounds of
`hjb_benchmark`. The last column is the time to set up a problem once: the formulas,
the generated kernels and the memory on the GPU.

| Problem | Grid | Function | Formulas | | Set-up |
|---|---|---|---|---|---|
| Air3D | 41^3 | 10.7 ms | 10.9 ms | +2 % | 0.31 s |
| Air3D | 51^3 | 19.8 ms | 20.7 ms | +4 % | 0.26 s |
| Air3D | 101^3 | 227 ms | 241 ms | +6 % | 0.27 s |
| Drifter, spatially varying wind | 200^2 | 25.2 ms | 23.7 ms | -6 % | 0.22 s |
| Pursuit-evasion 4D | 31^4 | 50.2 ms | 47.5 ms | -5 % | 0.34 s |
| Pursuit-evasion 4D | 51^4 | 514 ms | 511 ms | -0.6 % | 0.38 s |
| Car with speed and steering angle, 5 states | 21^5 | | 240 ms | | 0.37 s |
| Hovering body, 6 states | 15^6 | | 840 ms | | 0.46 s |

A reach problem as formulas always includes the arrival times, the functions ran without
them. On top of the time steps, an answer with millions of grid points has to be copied
to the host and looked at, number by number: about 20 ms for V and the arrival times of the 4.1
million points of the 5D problem. The reached cells are
the same in the drifter and differ by 22 of 11197 in Air3D at 51^3 and by 1.1 % in the
4D problem at 31^4. All of the latter lie where the evader can run out of the grid.
Elsewhere both have exactly the 23153 states of the closed form.

**Against hj_reachability.** Desktop GPU, both measured on the same day on the idle
machine, the same grids, horizons and CFL number, WENO5 with RK3 in FP32. The time is that
of a whole solve with its result on the host, after a first call that compiles:

| Problem | Grid | Formulas | hj_reachability 0.7.0 | | First call |
|---|---|---|---|---|---|
| Air3D | 51^3 | 6.16 ms | 50.1 ms | 8.1 times | 0.16 s and 2.3 s |
| Air3D | 101^3 | 74.8 ms | 760 ms | 10 times | 0.14 s and 3.0 s |
| Pursuit-evasion 4D | 31^4 | 14.1 ms | 147 ms | 10 times | 0.17 s and 3.0 s |
| Pursuit-evasion 4D | 51^4 | 183 ms | 3679 ms | 20 times | 0.19 s and 6.3 s |

JAX 0.6.2 makes 53 GPU kernels out of one time step of Air3D, with 6 MB of memory for
values in between on a grid of 0.5 MB. Here one step is three kernels. The
tubes differ as [below](#accuracy-against-hj_reachability).

**Obstacles.** V must not fall below the obstacle in any stage, nor below all of the
values around a point, or states would get through thin walls. In FP64 that costs time:
a drifter with three discs in its way took 9 % longer as formulas than with
`solveGPU_Drifter()` and `ObstacleDistance`, on 51^2 to 200^2 points, and 4 to 7 %
longer without the discs. In FP32 it took between 7 % less time and the same.

**Solving again.** A `Solver` or `PlanSolver` that is kept does not compile again:

| Problem | `Plan::solve()`, compiles every time | `PlanSolver`, made once | then per solve |
|---|---|---|---|
| Two vehicles in a wind, 6 states as 3, 51^3, horizon 2.8 s | 381 ms | 313 ms | 32 ms |
| A room with three axes, 6 states as 2 + 2 + 2, 101^2, horizon 2 s | 434 ms | 462 ms | 6.8 ms |
| A vehicle and a box, 3 states as 2 + 2 with both bounds, horizon 1 s | 862 ms | 863 ms | 14 ms |

New values of parameters in the rates cost time on the CPU, because the library computes
the time step and the tables of the kernel again. It is little for a parameter in terms of
one state, and more for one in coefficients of several states, which are looked at on many
points of the grid:

| New value | Grid | Costs |
|---|---|---|
| the speed in Air3D | 51^3, 101^3 | 1.2 and 1.5 ms |
| a lift coefficient, 3 states | 51^3, 101^3 | 5 and 20 ms |
| a mass in a cart with a pole, 4 states | 31^4 | 3 ms |
| the payload of an arm with two links, in every coefficient, 4 states | 31^4 | 68 ms |
| a table with 101^2 points | 101^2 | 4 ms |

If a set or an obstacle changes, the library has to look again for thin parts. That took 3
ms for Air3D at 51^3, 4 ms for a wall on 201^2, 7 ms for a disc that moves, 7 ms for a square
target and a square obstacle that both move, and 20 ms for obstacles made of a moving disc and a
wall, the last three on 101^2. For the distance of two points in 4 states on 31^4 it was 18 ms.

**Asking.** On one CPU core, with 3D answers of 132651 to 239112 grid points:
`verdict()` 0.4 to 0.7 µs, `inputs()` 1.0 to 1.2 µs for `reach()` and 1.9 µs for
`avoid()`, a `SafetyFilter` 1.9 µs where it has nothing to do and 3.4 to 4.8 µs where it
has. A filter that holds a state at two or three limits at once takes 50 to 90 µs.
`audit()` with 2000 starting states took 0.25 s. `reduce()` took 10 ms for two vehicles.

## Accuracy against hj_reachability

In FP64 on the same grids (200^2, and 51^3 and 101^3 for Air3D), the 2D and 3D
results match hj_reachability to within 0.002 to 0.038 in V. The reachable cells
are the same in uniform flow. Air3D has 11197 cells in the tube at 51^3 against
11201, and the drifter in varying wind 24535 against 24509.

In 4D, the tube has 6 % fewer states than hj_reachability's with its default
boundary rule, which extrapolates away from zero. The capture set touches the
edge of the domain, so that rule matters. With linear extrapolation on both sides
the tubes agree to within 0.6 % at 31^4 (120861 states against 121505); the
remaining difference is the flux.

## Choosing grid and precision

- Use FP32 for anything inside a control loop. Use FP64 to check convergence
  or to compare with another library.
- Cost grows with the number of cells times the number of time steps, and the
  number of steps grows with the grid resolution: doubling N in 3D costs up to
  16 times more (measured: 12 times for Air3D from 51^3 to 101^3).
- Fewer states help more than anything else: see [Fewer states](reductions.md).
- For systems of formulas, `report()` names the state that shortens the time step most.
  A coarser axis there makes the solve faster.
- On the desktop GPU in FP32, Air3D up to 81^3 (5.3 x 10^5 cells), the 4D
  problem up to 35^4 (1.5 x 10^6 cells) and the 2D drifter up to 350^2 in varying
  wind and 500^2 in constant wind solve at 30 Hz or faster.
- Do not use the first-order scheme to save time without checking its error, see
  [Concepts](concepts.md#accuracy-and-precision).

## Measuring on your hardware

`hjb_benchmark` times the problems of these tables:

```bash
cmake -S . -B build -DCMAKE_CUDA_ARCHITECTURES=89-real -DHJB_BUILD_BENCHMARKS=ON
cmake --build build -j
./build/benchmarks/hjb_benchmark          # all of them, one to two minutes
./build/benchmarks/hjb_benchmark FP32     # only names that contain "FP32"
./build/benchmarks/hjb_benchmark formulas # only systems of formulas
```

The examples also print the time of one solve after a warm-up call.
