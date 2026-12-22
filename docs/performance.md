# Performance

All timings are for one solve of the full horizon, measured on the host
around the library call (including the argument checks and the copies to and from
the GPU), after untimed warm-up solves in the same process. Each number is the
median of repeated runs, with `computeTTR` off. The benchmark problems, the
comparison with hj_reachability and the measurement procedure are described in the
paper, [arXiv:2611.04096](https://arxiv.org/abs/2611.04096).

The numbers come from two versions:

- **RealtimeHJB**: the development version after 0.1.2, measured on 2026-12-22 on
  the desktop (driver 580.178.04, CUDA 13.2, 16 to 32 repeats) and on the Jetson.
- **hj_reachability and torch.compile, and the paper**: measured for version 0.1.2.
  The paper therefore gives longer RealtimeHJB times than the tables here.

Desktop: NVIDIA RTX 4000 Ada Generation (20 GB), CUDA 13.2.
Embedded: NVIDIA Jetson AGX Thor developer kit, 120 W mode.

## Single precision (real-time mode)

| Problem | Grid | RealtimeHJB | Rate | hj_reachability (JAX) | torch.compile |
|---|---|---|---|---|---|
| Air3D | 51^3 | 5.88 ms | 170 Hz | 52.3 ms | 50.0 ms |
| Air3D | 101^3 | 71.2 ms | 14 Hz | 804 ms | 178 ms |
| Drifter, constant wind | 200^2 | 3.77 ms | 265 Hz | 86.4 ms | 107 ms |
| Drifter, spatially varying wind | 200^2 | 8.88 ms | 113 Hz | 159 ms | 223 ms |
| Pursuit-evasion 4D | 31^4 | 14.5 ms | 69 Hz | 150 ms | 27.6 ms |
| Pursuit-evasion 4D | 51^4 | 183 ms | 5.5 Hz | 3885 ms | 573 ms |

hj_reachability 0.7.0 ran on the same GPU. The torch.compile column is a
PyTorch implementation of the same scheme.

Two of the comparisons are not between identical schemes. The drifter solver uses
the bound |a_max - b_max| for the dissipation and the time step, the reference
a_max + b_max, so RealtimeHJB takes 34 % fewer time steps in constant wind and
18 % fewer in varying wind. The 4D solver uses a Godunov flux, the reference
global Lax-Friedrichs; the number of steps is the same.

`computeTTR` adds 0.1 ms to the drifter, 0.3 ms to Air3D at 51^3 and 3 ms to the
4D problem at 31^4.

## Double precision

| Problem | Grid | RealtimeHJB | hj_reachability | torch.compile |
|---|---|---|---|---|
| Holonomic | 200^2 | 41.1 ms | 280 ms | 96 ms |
| Double integrator | 200^2 | 75.6 ms | 271 ms | 185 ms |
| Drifter, constant wind | 200^2 | 57.4 ms | 561 ms | 206 ms |
| Drifter, spatially varying wind | 200^2 | 144 ms | 1128 ms | 400 ms |
| Air3D | 101^3 | 2.04 s | 7.04 s | 4.37 s |
| Pursuit-evasion 4D | 51^4 | 4.07 s | 28.5 s | 8.41 s |

FP64 is 15 to 29 times slower than FP32 on this GPU, which, like other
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
./build/benchmarks/hjb_benchmark          # all of them, about a minute
./build/benchmarks/hjb_benchmark FP32     # only names that contain "FP32"
```

The examples also print the time of one solve after a warm-up call.
