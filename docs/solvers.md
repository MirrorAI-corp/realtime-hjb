# Solvers

All solvers are in namespace `hjb::gpu`, take `(grid, initial_data, opts, ...)`
and return a `SolveResult`. The Hamiltonians below use the sign convention of
[Concepts](concepts.md): V evolves as dV/dt = H(x, grad V) in time-to-go, with
H = min or max over the inputs of grad V . f. p is grad V.

Options every solver reads: `tMax`, `factorCFL`, `computeTTR`,
`restrictUpdate`. The table lists the others.

| Solver | Scheme | Precision | Other options |
|---|---|---|---|
| `solveGPU_HolonomicL2` | WENO5 + RK3, ENO2 or first order (`accuracy`) | FP64 | `obstacles`, `target_sdf` |
| `solveGPU_DoubleIntegrator2D` | WENO5 + RK3 | FP64 | `obstacles`, `target_sdf` |
| `solveGPU_Drifter` | WENO5 + RK3 or first order (`accuracy`) | FP32, FP64 | `obstacles`, `target_sdf`, `initial_labels` |
| `solveGPU_Air3D` | WENO5 + RK3 | FP32, FP64 | `obstacles`, `target_sdf`, `verbose` |
| `solveGPU_PursuitEvasion4D` | WENO5 + RK3 | FP32, FP64 | `value_clip_lo`, `value_clip_hi`, `verbose` |

The default `accuracy` is `Low`, the first-order scheme, and the default
`precision` is `FP64`; see [Concepts](concepts.md) for what they cost.

## Boundaries and rejected arguments

Every axis takes `Extrapolate`, `ExtrapolateClamped` or `Periodic`, with two
exceptions: the velocity of the double integrator cannot be periodic, and the
heading of Air3D must be.

A solver throws `std::invalid_argument`, before any GPU work, for

- a grid of the wrong dimension or one not made by `Grid::create`;
- an array of the wrong length: `initial_data`, the flow fields, and any optional
  array that is not empty;
- NaN or infinity in the inputs, also a number too large for FP32 in an FP32
  solve. An `ObstacleDistance` may be -infinity and `target_sdf` +infinity where
  they have no effect;
- `obstacles` that block every cell, or that `obstacleDistance` computed for another
  grid;
- a negative speed, input bound or `tMax`, a `factorCFL` outside (0, 1], or a
  horizon that needs more than 1e8 time steps.

The sections below list what each solver checks in addition. Options a solver
does not read are ignored, except that the 4D solver rejects `obstacles` and
`target_sdf`. [Using RealtimeHJB in your project](using-in-your-project.md#errors)
describes the errors during a solve.

## solveGPU_HolonomicL2

```cpp
SolveResult solveGPU_HolonomicL2(const Grid& grid, const ArrayND& initial_data,
                                 const SolveOptions& opts, double inputBound);
```

A point that moves in any direction at speed up to `inputBound` (2D).

- Dynamics: x' = u, |u| <= inputBound.
- Hamiltonian: H = -inputBound |p|. The target grows at speed inputBound.
- Optimal control: u = -inputBound p / |p|.
- Result: `ttr` is distance to the target divided by inputBound.
- Flux: Lax-Friedrichs with the bound inputBound in both dimensions.

## solveGPU_DoubleIntegrator2D

```cpp
SolveResult solveGPU_DoubleIntegrator2D(const Grid& grid, const ArrayND& initial_data,
                                        const SolveOptions& opts, double inputBound);
```

A mass on a line with bounded acceleration. Dimension 0 is position, 1 is
velocity.

- Dynamics: x1' = x2, x2' = u, |u| <= inputBound.
- Hamiltonian: H = x2 p1 - inputBound |p2| (the control steers into the target).
- Optimal control: u = -inputBound sign(p2).
- The position may be periodic, for a rotary joint or a circular track. A
  periodic velocity is rejected.
- `accuracy` is not read: the scheme is always WENO5 + RK3.
- Flux: Lax-Friedrichs with per-cell bounds |x2| and inputBound.

## solveGPU_Drifter

```cpp
SolveResult solveGPU_Drifter(const Grid& grid, const ArrayND& initial_data,
                             const SolveOptions& opts,
                             const ArrayND& flow_x, const ArrayND& flow_y,
                             double a_max, double b_max);
```

A vehicle in a spatially varying flow field (wind, current), with a bounded
disturbance (2D). `flow_x` and `flow_y` give the flow at every cell.

- Dynamics: x' = w(x) + a_max u + b_max d, |u| <= 1, |d| <= 1.
- Hamiltonian: H = w(x) . p - (a_max - b_max) |p|.
- Optimal control: u = -p / |p|, times a_max.
- Both speeds are nonnegative numbers in the units of the flow. a_max is the
  vehicle's speed and b_max that of the disturbance; mind the order.
- Result: `ttr` is the guaranteed time for a vehicle starting at each cell to
  reach the target, with the flow and against the worst disturbance.
- Forward reachability: to get the cells a vehicle starting in the target can
  reach, and how soon, pass the negated flow (-w).
- Labels: set `initial_labels` to partition the domain between several agents
  in one solve. "Which agent gets here first" is forward reachability and needs
  the negated flow; all agents share one a_max and b_max; and each agent's set
  must contain a grid point. [Concepts](concepts.md#several-agents-capture-basin-partition)
  has an example. A cell with initial_data <= 0 and no label is rejected, and so
  is an agent whose labelled cells all have initial_data > 0.
- Flux: Lax-Friedrichs with the exact bound |w_i(x)| + |a_max - b_max| at each
  cell. The time step uses its maximum over the grid.
- Long horizons, and areas behind obstacles: use
  `BoundaryType::ExtrapolateClamped`, see
  [Concepts](concepts.md#grid-and-boundaries).
- `solveGPU_DrifterLow` is the same solver with `accuracy` forced to `Low`.

## solveGPU_Air3D

```cpp
SolveResult solveGPU_Air3D(const Grid& grid, const ArrayND& initial_data,
                           const SolveOptions& opts,
                           double v_a, double v_b, double omega_max);
```

The two-aircraft collision-avoidance game of Mitchell, Bayen and Tomlin
(IEEE TAC 2005). The state (x, y, psi) is the pursuer's position and heading
relative to the evader. Dimension 2 is psi in radians. It must be periodic and
span one turn, 2 pi to within 0.1 %, from any start: [0, 2 pi) or [-pi, pi).
Anything else is rejected.

- Inputs: the evader (control) turns at |omega_e| <= omega_max to avoid; the
  pursuer (disturbance) turns at |omega_p| <= omega_max to collide. Speeds are
  v_a (evader) and v_b (pursuer).
- Dynamics: x' = -v_a + v_b cos psi + omega_e y, y' = v_b sin psi - omega_e x,
  psi' = omega_p - omega_e.
- Hamiltonian: H = (-v_a + v_b cos psi) p0 + v_b sin(psi) p1
  + omega_max |y p0 - x p1 - p2| - omega_max |p2|.
- Optimal inputs: omega_e = omega_max sign(y p0 - x p1 - p2),
  omega_p = -omega_max sign(p2).
- Result: with the collision set as target, {V <= 0} is the set of relative
  states from which the pursuer can force a collision within tMax.
- No-go regions: a further unsafe region in relative coordinates belongs in
  `initial_data`, through `std::min(collision[i], region[i])`. Do not pass it as
  `obstacles`: that keeps states out of the tube, which here means "safe".
- `v_a`, `v_b` and `omega_max` are three plain numbers and easy to swap without any
  error: v_a is the evader's speed, v_b the pursuer's.
- Flux: Lax-Friedrichs with per-cell bounds.
- Implementation: one fused kernel per Runge-Kutta stage, with the time step
  computed on the host and no host synchronization inside the horizon.

## solveGPU_PursuitEvasion4D

```cpp
SolveResult solveGPU_PursuitEvasion4D(const Grid& grid, const ArrayND& initial_data,
                                      const SolveOptions& opts,
                                      double v_ego, double v_obs,
                                      const std::vector<double>& wall_mask = {},
                                      const std::vector<double>& ego_speed_map = {});
```

Two agents in the plane. The state is (x_ego, y_ego, x_obs, y_obs). The ego
agent is the pursuer (control, speed up to v_ego); the other agent evades
(disturbance, speed up to v_obs).

- Hamiltonian: H = -v_ego |(p0, p1)| + v_obs |(p2, p3)|.
- Optimal inputs: the ego agent moves along -(p0, p1), the other along (p2, p3).
- Result: with the capture set (for example, the agents closer than r) as
  target, {V <= 0} is the set of joint states from which the ego agent can
  capture the other within tMax.
- **Domain margin**: a state is right only if the best runs from it stay inside
  the grid. Extend the domain at least v_obs * tMax beyond the region you care
  about, on every side. Nearer to the edge, states whose evader could run out of
  the grid are often reported as captured: on the benchmark problem at 31^4 that
  is about a tenth of the tube (11944 of 120861 states), and every wrong state is
  of this kind. If the arena is closed, mask its outermost points as walls
  instead.
- `wall_mask`: one value per grid point, 1 for a state in which either agent would
  be inside a wall and 0 for a free state; other values are rejected. Walls
  block: from a free state, neither agent can move into a masked one. A wall
  reaches up to the free grid points next to it. Masked states are not part of
  the game. They keep their initial value, whatever it is, and influence no free
  state, so do not mask the capture set. Give them a positive value to keep them
  out of counts of {V <= 0}. Capture itself is by `initial_data` alone, also
  through a wall.
- `ego_speed_map`: the ego agent's speed limit as a function of its own
  position, N0 x N1 values in [0, v_ego]; others are rejected.
- `obstacles` and `target_sdf` are rejected.
- `value_clip_lo`, `value_clip_hi`: V is clamped to this range after every
  stage, as a guard against runaway values (default -50 to 50). There is no need
  to tune it: where it would cut into the range of `initial_data`, the solver
  widens it.
- Flux: Godunov, which is exact for this Hamiltonian and needs no dissipation
  coefficient. To compare with a library that uses global Lax-Friedrichs, build
  with `-DHJB_PE4D_GLOBAL_LF=ON`.
- Memory and time: a solve on a 51^4 grid (6.8 million cells) takes 0.18 s in FP32
  or 4.1 s in FP64 on an RTX 4000 Ada. The process then uses 240 MiB of GPU memory
  in FP32 or 320 MiB in FP64, of which the CUDA context takes 160 MiB.
  `computeTTR` adds 52 MiB and `wall_mask` 8 MiB.

## Writing a new solver

A new system needs its Hamiltonian H(x, p) and, for each dimension, a bound on
|dH/dp_i| for the dissipation and the time step. The parts all solvers share are
in `src/detail/`:

- `validate.hpp`: `Validator` checks the arguments. `problem()` covers the grid,
  `initial_data` and the options, `field()` and `speed()` your own inputs, and
  `timeStep()` turns the sum of the bounds divided by dx_i into the largest
  stable dt.
- `obstacle_term.hpp`: `ObstacleTerm` turns `opts.obstacles` into what the scheme
  needs. Upload its
  `initialData()` and `values()`, pass its `height()` to `initState()` and call its
  `restore()` after `downloadValue()`.
- `runtime.cuh`: `Session` owns the stream and the device memory of one solve.
  `upload()`, `alloc()` and `download()` move arrays, `initState()` applies the
  constraints to V0 and starts the TTR, and `downloadValue()` throws if V is not
  finite. `integrate()` runs the time loop and checks the kernel launches of
  every step.
- `weno5.cuh`: `weno5_axis_cj()` returns the derivative along one axis as the
  average dc of its left and right value and half their difference hj.
  `rk3_stage_write()` combines a Runge-Kutta stage and, in the last one, applies
  the tube restriction and the constraints and records the TTR.

The kernel of one stage then evaluates

dV/dt = H(x, dc) + sum over i of alpha_i hj_i, with alpha_i >= |dH/dp_i|,

which is the Lax-Friedrichs flux. `double_integrator_stage_kernel` in
`src/solver_gpu.cu` is the shortest complete example, `src/solver_gpu_3d.cu`
adds FP32, and `src/solver_gpu_4d.cu` shows a Godunov flux.

Three rules keep a failed solve from looking like a result:

- Launch every kernel on `session.stream()` and call `session.launched()` after
  launches outside `integrate()`.
- Do not pass V through `fmin` or `fmax` in a kernel. They drop NaN, and a cell
  that failed would read as "not reached". Use comparisons.
- Test against a closed-form solution. `tests/test_solver_2d.cpp` has examples and
  `tests/harness.hpp` the helpers.
