# Concepts

## Value function and target

A solve starts from a function V0 on the grid that is negative exactly on the
target set and positive outside it. The signed distance to the target is the
usual choice, because the scheme is most accurate when |grad V| is close to 1.
Keep V0 near that, in the units of the grid:

- A V0 with the right sign but another scale moves the result slightly. On Air3D
  at 51^3, V0 divided by 1000 gives 11267 cells in the tube instead of 11197.
- V0 must not jump. The scheme undershoots beside a jump, and where that makes V
  negative the cell acts as a target. A distance joined to a mark such as 1e6 for
  "far away" added 1731 cells to a tube of 3841 in one problem at 101^2, without any
  error. To limit V0, cut it off instead, `std::min(distance, c)` with any c > 0.
- The slope at the target must be the same on both sides. A mask has that only if it
  is symmetric, -M inside and +M outside, and then it loses a few cells, 5 % of the
  tube in one problem at 101^2. A distance outside the target joined to a constant
  -M inside it moves the front outwards: 13 % too many cells with M = 1 and 43 % with
  M = 1000 in the same problem. This holds for `target_sdf` too.
- Beyond |grad V| of about 1e17 in FP32 or 1e33 in FP64 the scheme overflows, and
  the solve throws `hjb::SolveError`.

The solver evolves V under the Hamilton-Jacobi-Isaacs equation of the chosen
system. After a horizon T, the set {V <= 0} has grown (or, in an avoidance
game, the unsafe set has grown) to contain every state from which the target
can be reached within T. Only the sign of V and its zero level set have a
direct meaning; the magnitude is a distance-like quantity that the scheme
needs.

## Time convention

The solvers integrate in time-to-go: they start at 0 and stop at
`SolveOptions::tMax`, and V at the end describes what can happen within tMax
seconds from now. This is the same as integrating the backward HJI equation
from 0 to -tMax in the convention of Mitchell's ToolboxLS and hj_reachability;
the sign of time is the only difference. In time-to-go the equation is
dV/dt = H(x, grad V), with H = min over the control and max over the disturbance
of grad V . f for a reach problem, and with min and max exchanged for an avoid
problem. The Hamiltonians in the headers and in [Solvers](solvers.md) use this
sign.

## Tube or set: restrictUpdate

With `restrictUpdate = true` (the default) the solver applies
V <- min(V_new, V_old) after every time step, so V never increases. The result
is the backward reachable tube: states that reach the target at any time up to
tMax. With `restrictUpdate = false` the result is the backward reachable set:
states that are in the target at exactly tMax.

For safety, use the tube. A state outside the tube of the unsafe set is safe
for the whole horizon, up to the error of the grid. Allow for that error with a
margin: treat V <= margin as unsafe, not V <= 0, for example with half a grid
spacing when V0 is a distance.

## Control and disturbance

Each solver's Hamiltonian fixes which input is the control and which is the
disturbance, and what each one wants:

- **Reach problems** (holonomic, double integrator, drifter, 4D pursuer): the
  control drives the state into the target and the disturbance resists. The
  tube is where the control can guarantee arrival.
- **Avoid problems** (Air3D): the target is the unsafe set, the control tries to
  stay out and the disturbance tries to push in. The tube is where the
  disturbance can force entry, so the complement of the tube is the safe set.

[Solvers](solvers.md) lists the roles for every solver.

## Time-to-reach

With `computeTTR = true`, `SolveResult::ttr` holds, for every cell, the first
time V becomes non-positive there: the minimum time to reach the target from
that state under the worst-case disturbance. Cells that are not reached within
tMax hold +infinity (`hjb::kInfinity`). Cells inside the target hold 0, unless an
obstacle covers them: those hold +infinity. A cell has a finite time exactly
where V <= 0 at the end of a tube solve.

The TTR map answers "how long until..." questions directly. For example,
`examples/time_to_reach_2d.cpp` gives 0.435 time units to reach a target 0.5
units away with the wind behind the vehicle, and 1.429 against it (exact: 0.4348
and 1.4286).

## Reading a result at a state

The result arrays hold one value per grid point. `hjb/query.hpp` reads them at
any state, by linear interpolation:

```cpp
const std::array<double, hjb::kMaxDim> state{0.3, 0.4};   // measured state
if (hjb::contains(grid, state)) {
    const double V = hjb::valueAt(grid, result.final_data, state);
    const std::array<double, hjb::kMaxDim> p = hjb::gradientAt(grid, result.final_data, state);
    // V <= margin: inside the set. p: grad V, which gives the optimal inputs.
}
```

[Solvers](solvers.md) gives the optimal inputs as functions of p = grad V. In an
avoid problem, take p from `final_data`. In a reach problem, take it from `ttr`:
where the target can be reached with time to spare, the V of a tube is flat and
its gradient is zero, while the TTR keeps its slope.

Interpolate rather than round to the nearest cell. In a problem with a known
solution on a 51^2 grid, the nearest cell put 1445 of 56389 states inside the set
outside it, `valueAt` 185, and `valueAt` with a margin of half a cell none. A
query takes well under a microsecond and allocates no memory.

Both functions throw `std::out_of_range` for a state outside the grid or NaN;
they never return NaN. Decide membership with `final_data`, not with `ttr`: next
to cells that are not reached, an interpolated TTR is +infinity, and
`gradientAt` throws `std::invalid_argument` there because the TTR has no gradient.

## Several agents: capture-basin partition

The drifter solver can tell which of several agents reaches each cell first.
Start from the union of the agents' initial sets, give each cell of agent k's set
label k, and set `SolveOptions::initial_labels`. One solve then returns the
agent of every cell in `SolveResult::labels`. This is the Voronoi partition of
the agents under the system's dynamics (for a uniform flow, a set of
Apollonius-like curves; for a varying flow, curved boundaries that no closed
form gives). The cost is one solve, whatever the number of agents.
`examples/wildfire/` uses it to dispatch a drone fleet.

The solver computes the time *from* each cell *to* the initial sets. "Which agent
gets here first" asks for the opposite direction, so it needs the **negated
flow**:

```cpp
// K agents at (x[k], y[k]), all with the same speed, in the wind (wind_x, wind_y).
const double r = std::max(grid.dx[0], grid.dx[1]);   // each start disk holds a grid point
hjb::ArrayND v0(grid), flow_x(grid), flow_y(grid);
hjb::SolveOptions opts;
opts.accuracy = hjb::AccuracyLevel::VeryHigh;
opts.precision = hjb::Precision::FP32;
opts.tMax = horizon;
opts.initial_labels.assign(grid.total_points, hjb::kVoronoiLabelInvalid);

int idx[hjb::kMaxDim];
for (int i = 0; i < grid.total_points; ++i) {
    grid.unflatIndex(i, idx);
    int nearest = 0;
    v0[i] = hjb::kInfinity;
    for (int k = 0; k < K; ++k) {
        const double d = std::hypot(grid.coord(0, idx[0]) - x[k], grid.coord(1, idx[1]) - y[k]) - r;
        if (d < v0[i]) { v0[i] = d; nearest = k; }
    }
    if (v0[i] <= 0) opts.initial_labels[i] = nearest;
    flow_x[i] = -wind_x[i];
    flow_y[i] = -wind_y[i];
}
const hjb::SolveResult result = hjb::gpu::solveGPU_Drifter(
    grid, v0, opts, flow_x, flow_y, /*a_max=*/speed, /*b_max=*/0.0);
// result.labels[i]: the agent that reaches cell i first, after result.ttr[i].
```

The sign matters: for six drones at 20 m/s in a wind of 12 m/s, this code gives
0.2 % of the cells to the wrong drone, and 59 % without the minus.

- All agents share the solve's `a_max` and `b_max`. For agents with different
  speeds, solve once per agent and compare the arrival times.
- Each agent's set must contain at least one grid point. Otherwise the agent does
  not take part, and the solver can notice this only if its label appears on
  another cell.
- A cell with V0 <= 0 and no label is rejected. Put a target that belongs to no
  agent into `target_sdf`.
- A cell can have a finite TTR and no label. Then it was reached from something
  else than an agent's set, for example from `target_sdf`.

The labels are computed after the solve: from every reached cell, the solver
follows the optimal trajectory through the TTR map to the set where it ends. They
are therefore as good as the arrival times. Against a closed form, in winds up to
0.95 of the agents' speed, WENO5 gave the wrong agent in 0.1 to 0.3 % of the cells
at 201^2, and the share halves when the resolution doubles. The first-order scheme
gave 0.1 to 3.3 %.

## Obstacles and reach-avoid

`opts.obstacles` and `opts.target_sdf` constrain V cell by cell. The solver applies
them to V0, to the starting values of the TTR and after every time step, in this
order:

V <- max(obstacles, min(target_sdf, V))

This is the reach-avoid value function. The obstacle comes last, so where a target
and an obstacle overlap the state does not count as reached.

The scheme needs the distance to the edge of the obstacle, positive inside. Most maps
are masks, which only say whether a cell is blocked. The two have different types, so
that one cannot be passed for the other by accident. Convert a map once and keep the
result:

```cpp
const hjb::ArrayND wall = hjb::shapeRectangle(grid, {-0.1, -0.5}, {0.1, 0.5});
std::vector<bool> blocked(grid.total_points);
for (int i = 0; i < grid.total_points; ++i) blocked[i] = wall[i] < 0;

const hjb::ObstacleDistance map = hjb::obstacleDistance(grid, hjb::ObstacleMask(blocked));
opts.obstacles = map;   // for every solve on this grid
```

The result fits every V0 on the same grid, also one in other units. For another grid
the solvers reject it.

| `opts.obstacles =` | Use it for | Time per solve at 200^2, 500^2, 51^3, 101^3 |
|---|---|---|
| `obstacleDistance(grid, mask)`, computed before | a fixed map | 0.2, 1.1, 0.6, 4.6 ms |
| `ObstacleMask(blocked)` | trying things out | 1.1, 7.4, 6.0, 52 ms |
| `ObstacleDistance(values)` | a distance that you already have | 0.1, 0.9, 0.4, 3.1 ms |

These are times of the desktop CPU, in addition to the solve. On a Jetson AGX Thor the
first row takes 0.3, 1.4, 0.7 and 6.9 ms and the second 1.7, 11, 9.9 and 87 ms.

- **A mask** gives the same result as the distance computed before. Because every
  solve computes it again, the first one says so on stderr, once per process. If your
  map changes for every solve, call `obstacleDistance` each time; then there is no
  message.
- **A distance of your own** keeps the edge to a fraction of a cell; one from a mask
  knows it to half a cell. It is the *negated* signed distance of the shapes in
  `shapes.hpp`, in the units of V0. For several obstacles, take the largest value at
  each cell. -infinity means that there is no obstacle nearby.
- **Do not put anything else into an `ObstacleDistance`.** If the values are more than
  6 times as steep as V0 where they cross zero, or less than a quarter as steep, or if
  V0 jumps at the obstacle, the solver uses only their sign, as if they were a mask,
  and says so once. That catches high masks, cost maps and distances in pixels. A low
  mask looks like a distance to it. It creates no false targets, but in the problems
  below it cost up to 4 % of the reached cells.

The table counts the runs in which cells were reported as reached although they are
too far away or sealed off, on a 201^2 grid. "Others" are eight more forms of the same
obstacles given as an `ObstacleDistance`, from distances in pixels to noisy and blurred
masks:

| Obstacles | High mask, used as it is | Mask, converted | Signed distance | Others |
|---|---|---|---|---|
| 10 to 40 discs at random positions | 52 of 60 | 0 of 60 | 0 of 60 | 0 of 480 |
| Corridors 2 to 5 cells wide | 5 of 8 | 0 of 8 | 0 of 8 | 0 of 64 |
| 5-cell walls with doorways 2 and 3 cells wide | 2 of 2 | 0 of 2 | 0 of 2 | 0 of 16 |
| Sealed room, walls 2 to 6 cells thick | 4 of 80 | 0 of 80 | 0 of 80 | 0 of 640 |

On 367 random maps with random targets, a mask lost less than 0.1 % of the cells that
the true distance reached.

Inside an obstacle the returned V is at least the distance. Behind one, only its sign
and the TTR mean something: V there can be as low as the obstacle is high in the solve,
which for a thin wall is a fraction of a cell. A margin such as V <= half a cell then
counts everything behind the wall as inside the set.

WENO5 can let the front through an obstacle, and then cells that cannot reach the
target are reported as reached. The table counts the runs in which this happened,
with a target sealed off by a wall on a 101^2 grid, random flows that vary in
space, and a horizon of one and a half crossings of the domain:

| Wall thickness | Flow components up to 0.8 of the vehicle's speed | Up to 3 times the vehicle's speed |
|---|---|---|
| 1 cell | 762 of 800 | 366 of 400 |
| 2 cells | 33 of 800 | 73 of 400 |
| 3 cells | 6 of 800 | 51 of 400 |
| 4 cells | 3 of 800 | 45 of 400 |
| 8 cells | 4 of 800 | 25 of 400 |

- Make obstacles at least 4 cells thick.
- In strong, non-uniform flow thickness is not enough. The leak is a property of
  the scheme: hj_reachability's WENO5 leaks in the same way in the case we
  compared. The first-order scheme (`AccuracyLevel::Low`) did not leak in any
  of 5600 such runs, not even through one-cell walls. Where it matters that an
  area stays unreachable, solve with `Low` as well and compare.
- An obstacle that covers a target must extend beyond it, by a margin that grows
  with the resolution. For the double integrator, one cell was enough at 101^2;
  401^2 needed two and 801^2 three. If the obstacle covers the whole target, leave
  that target out of V0 instead.

Use `BoundaryType::ExtrapolateClamped` together with obstacles, as the next section
explains.

## Grid and boundaries

`Grid::create` places N points on [min, max] in each dimension. For a periodic
dimension the spacing is (max - min) / N and the point at max is omitted, so a
heading on [0, 2 pi) with N = 51 has spacing 2 pi / 51. For the other dimensions
the spacing is (max - min) / (N - 1). The functions in `shapes.hpp` measure
distances around a periodic dimension the short way, so a set may cross the seam.

Make the domain large enough that the tube does not touch a non-periodic
boundary within the horizon, or check that it does not matter for your
question: values near the boundary depend on what the solver assumes beyond it.
There are two choices.

`BoundaryType::Extrapolate` continues V linearly. This is exact for a front that
moves straight out of the domain. But where V is positive and falls towards the
edge, the line reaches zero outside the grid, and that acts like a target there.
Cells that nothing can reach are then reported as reached, starting from the edge.
We saw this in two situations:

- Behind obstacles in a non-uniform flow. With an area sealed off by a wall 8
  cells thick and flow components up to 0.8 of the vehicle's speed, it happened in
  9 of 40 random problems within half a crossing of the domain and in 24 of 40
  within one crossing. The first-order scheme does the same. In uniform flow it
  did not happen within one and a half crossings.
- On long horizons with WENO5, where round-off at the edge grows. In solves
  without any target, the first cells were reported as reached after 3 to 8
  crossings in 9 of 27 cases.

`BoundaryType::ExtrapolateClamped` does the same, except that a positive V that
falls towards the edge stays constant beyond it. None of these problems occurred
with it. Use it whenever there are obstacles, and on long horizons. Its limit is
the opposite error: it can miss states near the edge whose best route leaves the
grid. In 40 random problems without obstacles it missed 8 of 7600 reached cells on
average, `Extrapolate` 2, but `Extrapolate` also reported 42 cells too many, the
clamped rule 0.1. In an avoid problem a missed state is an unsafe one, so there
keep the tube away from the edge and do not rely on either rule.

Neither rule helps when the flow carries vehicles out of the grid through a target
that lies across the edge. V is negative at the edge then, and both rules continue
the target beyond it. Keep targets inside the grid.

## Accuracy and precision

**Set `accuracy` and `precision` yourself.** The defaults are `Low` and `FP64`, a
pair that is rarely what you want. `VeryHigh` with `FP32` costs about the same
(3.9 ms against 4.9 ms for the constant-wind drifter at 200^2 on an RTX 4000 Ada)
and is far more accurate.

`AccuracyLevel::VeryHigh` selects fifth-order WENO with third-order TVD
Runge-Kutta, the scheme used for all verification results. `Low` selects
first-order upwind with forward Euler: one stage per time step instead of
three, and a smaller stencil, at the cost of more smearing of the front. The
smearing makes the reachable set too small and the times to reach too long. On
four 2D problems with a known solution, the share of reachable cells that is
missing was:

| Grid | `Low` | `VeryHigh` |
|---|---|---|
| 51^2 | 13 to 19 % | at most 0.8 % |
| 101^2 | 6 to 9 % | at most 0.3 % |
| 200^2 | 3 to 4 % | none |

That errs on the safe side when you ask whether a vehicle can reach its goal, and
on the unsafe side when the set describes where a hazard can spread. The option
applies to the holonomic and drifter solvers; the others always use the
high-order scheme.

`Precision::FP32` runs the whole solve in single precision. On consumer and
workstation GPUs, where FP64 throughput is 1/64 of FP32, it is 15 to 30 times
faster with WENO5. On the benchmark problems the FP32 and FP64 tubes contain
exactly the same cells, in 2D, 3D and 4D. Use FP64 when you compare against
another library or study convergence. The holonomic and double-integrator solvers
always run in FP64.

## Time step

The solvers choose dt from the CFL condition with
`SolveOptions::factorCFL` (default 0.75, at most 1), using a bound on |dH/dp| for
each dimension. The bound depends only on the system parameters, the flow field
and the grid, so dt is computed once per solve, and the time loop needs no
per-step reduction or host synchronization. The last step is shortened to end at
tMax exactly.
