# Your own system

`hjb::Solver` answers reachability questions about any system

x' = f(x, u, d, t), linear in the control u and the disturbance d,

with one to six states. You write the rates of change as formulas in plain C++. The
library derives everything else from them: the Hamiltonian, the best inputs of both
players, the numerical dissipation and the time step. It generates a GPU kernel and
compiles it when the `Solver` is made.

If your system has more than about four states, read [Fewer states](reductions.md) too:
the library can often prove that a smaller problem has the same answer.

This page follows one system from its equations to a control loop. [When something is
refused](#when-something-is-refused) and [Limits and pitfalls](#limits-and-pitfalls)
are the parts to read before you rely on an answer.

## Write the system

A vehicle drives at a constant 5 m/s and steers. The wind blows along x, with gusts from
any direction:

```cpp
#include <hjb/hjb.hpp>

hjb::Model m;
const hjb::Expr x = m.state("x"), y = m.state("y"), heading = m.angle("heading");
const hjb::Expr turn = m.control("turn", hjb::Interval{-1, 1});                 // rad/s
const std::vector<hjb::Expr> gust = m.disturbance("gust", hjb::Ball{2, 0.5});   // m/s, 2 components
const hjb::Expr wind = m.parameter("wind", 1.0);                                // m/s

m.rate(x, 5 * cos(heading) + wind + gust[0]);
m.rate(y, 5 * sin(heading) + gust[1]);
m.rate(heading, turn);

std::puts(m.describe().c_str());   // the equations, as the library read them
```

| Part | Meaning |
|---|---|
| `state(name)` | a state on a line. The order of the calls is the order of the grid axes |
| `angle(name)` | a state in radians that repeats after 2 pi |
| `control(name, limits)` | an input that you choose |
| `disturbance(name, limits)` | an input that may do its worst: wind, another vehicle, an error of the model |
| `Interval{lo, hi}` | limits of a number |
| `Ball{n, radius}` | n components with a common limit, sqrt(w1^2 + ... + wn^2) <= radius |
| `parameter(name, value)` | a number that `Solver::set()` changes between solves |
| `time()` | seconds since the start of the horizon |
| `saturate(state, lo, hi)` | the state cannot leave [lo, hi], such as a speed at its limit |
| `Field(name, axes, values)` | measured data on a grid, such as a current or a map; see [below](#measured-data) |

Formulas use `+ - * /`, `sin`, `cos`, `tan`, `atan2`, `exp`, `log`, `sqrt`,
`abs`, `min`, `max`, `hypot`, `pow` with a whole exponent, and
`select(x > 0, a, b)`. Limits may depend on the states, on time and on parameters. The
names of states and inputs are free, but must differ.

### The rates must be linear in the inputs

Then the best inputs have a closed form, and it does not matter which player moves
first. Products such as `u * d` and terms such as `cos(u)` are refused, with a message
that names the term. Usually another choice of the input helps:

| The input enters as | Write |
|---|---|
| `tan(steer)`, and nothing else uses `steer` | the whole term as the input: `m.control("tan steer", hjb::Interval{-tan_max, tan_max})` |
| `v * cos(u)` and `v * sin(u)`, a free direction | `m.control("velocity", hjb::Ball{2, v})` |
| `u` in several different terms | `u` as a state, and its rate of change as the input |
| `(1 + d) * u`, an uncertain gain, with `u` between -a and a | `u` at its weakest: `(1 - d_max) * u` |
| `u1 * u2`, such as speed times curvature | one of them as a state, whose rate of change is the input, or as a constant |

### Limits of a state

A grid ends somewhere, and beyond its edge the solver assumes that the motion can go on.
For a speed that has a limit, that is wrong. `saturate()` says that the state stops
there. The grid must end exactly at these limits:

<!-- cpp -->
```cpp
hjb::Model cars;   // two cars in one lane, the first one brakes as it likes
const hjb::Expr gap = cars.state("gap"), v = cars.state("v"), lead = cars.state("lead");
cars.rate(gap, lead - v);
cars.rate(v, cars.control("a", hjb::Interval{-6, 3}));
cars.rate(lead, cars.disturbance("b", hjb::Interval{-8, 3}));
cars.saturate(v, 0, 20);
cars.saturate(lead, 0, 20);

hjb::Solver following(avoid(cars, gap - 2), hjb::gridFor(cars, {{0, 60, 121}, {0, 20, 41}, {0, 20, 41}}));
const auto keeps_off = following.solve(10);
```
<!-- cpp more
check(keeps_off->value({10.4, 20, 20}).lower > 0 && keeps_off->value({10.2, 20, 20}).upper < 0);
-->

At 20 m/s, the smallest gap that keeps 2 m is 10.34 m here, and 10.33 m exactly. Without
the two calls of `saturate()` it is 16.8 m, because the solver then assumes that the
cars can brake into negative speeds. `saturate()` is only for a state that a single
number of its own drives, and that input must be strong enough to stop it at the limit.
If another state drives it, such as an acceleration that builds up, write the limit into
the rate: `select(v <= 0.002, max(a, 0.0), select(v >= 19.998, min(a, 0.0), a))`. The
message of `saturate()` shows this form for your limits. It has to act only right at the
limit: written as `v <= 0.5`, the speed would never quite reach 0.

A part of a `Ball`, or an input together with a disturbance, cannot be limited like
this. For the depth z of a vessel, which ends at the surface, no call is necessary: a
move of the control over the edge of the grid gains nothing. With a current that grows
with the depth and 1 m/s in any direction, no state further than 3700 m from the target
can arrive, and with grid steps of 25 m the first guaranteed ones were 3626 m away. If a
disturbance or the drift leads over the edge too, end the limits of the inputs there:
`hjb::Interval{select(z <= 0.01, 0.0, -0.2), select(z >= 99.99, 0.0, 0.2)}`.

### Measured data

A `Field` is a table on a rectangular grid of one to six axes, interpolated linearly.
Beyond its ends the last value holds. One of the axes may be time:

<!-- cpp -->
```cpp
// A current along x: over time (0, 5, 10 s) and across the river (y = 0 to 8 m in steps of 2 m).
// The last axis varies fastest.
const hjb::Field current("current", {{0, 10, 3}, {0, 8, 5}},
                         {0.0, 0.2, 0.3, 0.2, 0.0,
                          0.0, 0.4, 0.6, 0.4, 0.0,
                          0.0, 0.5, 0.8, 0.5, 0.0});
hjb::Model boat;
const hjb::Expr x = boat.state("x"), y = boat.state("y");
const std::vector<hjb::Expr> u = boat.control("u", hjb::Ball{2, 1.0});
boat.rate(x, current({boat.time(), y}) + u[0]);
boat.rate(y, u[1]);
```
<!-- cpp more
hjb::Solver solver(reach(boat, hypot(x - 8, y - 4) - 1), hjb::gridFor(boat, {{0, 10, 101}, {0, 8, 81}}));
const auto late = solver.solve(8);
check(late->arrivalKind() == hjb::ArrivalKind::LatestDeparture && late->verdict({2, 4}) == hjb::Verdict::Guaranteed);
solver.set(current, std::vector<double>(15, 0.0));
check(std::fabs(solver.solve(8)->arrival({2, 4}) - 5.0) < 0.05);
-->

`Solver::set(current, values)` replaces the values before the next solve. The table is
interpolated by the solver at every step, so its grid does not have to be that of the
solve.

**One forecast for many solves.** `time()` begins at 0 in every solve. If the table goes by
a clock, and you solve again every few minutes, the solve has to know the time on the clock,
or each of them takes the data of the first minutes. Make it a parameter, and add it to
`time()` in every table and every set that moves:

<!-- cpp
hjb::Model boat;
const hjb::Expr x = boat.state("x");
std::vector<double> stream;   // against the boat at first
for (int k = 0; k <= 120; ++k) stream.push_back(-1.5 * std::cos(M_PI * 0.1 * k / 3));
const hjb::Field tide("tide", {{0, 12, 121}}, stream);
const std::vector<double> state = {0};
-->
```cpp
const hjb::Expr clock = boat.parameter("clock", 0.0);                  // when the solve begins, in s
boat.rate(x, tide({clock + boat.time()}) + boat.control("u", hjb::Interval{-1, 1}));
hjb::Solver solver(reach(boat, 4 - x), hjb::gridFor(boat, {{-15, 15, 601}}));

solver.set(clock, 2.0);                                                // before the solve at 2 s
const auto from_now = solver.solve(6);
```
<!-- cpp more
check(from_now->verdict(state) == hjb::Verdict::Guaranteed && solver.solve(1.8)->verdict(state) == hjb::Verdict::Guaranteed && solver.solve(1.7)->verdict(state) != hjb::Verdict::Guaranteed);
-->

Beyond the end of a table its last value holds, which is seldom right for a forecast.
`report()` says for how much of the horizon that was so.

## Ask a question

A set is a formula that is negative inside, zero at the edge and positive outside, like
the distance to the edge with a sign. `min(a, b)` is the union of two sets,
`max(a, b)` what they have in common, and `-a` what lies outside. Give a set a
distance if you can. A map of 0 and 1 works as an obstacle too, as `0.5 - map({x, y})`,
but is less exact: in 40 random floor plans on an 81 x 81 grid it missed 283 of 212114
reachable states and the distance 217, against a grid four times finer. Neither reported
a state as reached that is not. `distanceMap()` makes the distance from a map of blocked
points:

<!-- cpp
hjb::Model m;
const hjb::Expr x = m.state("x"), y = m.state("y");
const std::vector<hjb::Expr> u = m.control("u", hjb::Ball{2, 1.0});
m.rate(x, u[0]);
m.rate(y, u[1]);
std::vector<bool> blocked(81 * 61);
for (int j = 0; j < 40; ++j) blocked[40 * 61 + j] = true;
-->
```cpp
const std::vector<hjb::Field::Axis> axes = {{0, 8, 81}, {0, 6, 61}};   // a point every 0.1 m
const hjb::Field walls("walls", axes, hjb::distanceMap(axes, hjb::ObstacleMask(blocked)));   // blocked: std::vector<bool>
const hjb::Problem around = reach(m, hypot(x - 7, y - 1) - 0.3).keepOut(walls({x, y}) - 0.25);

hjb::Solver solver(around, hjb::gridFor(m, {{0, 8, 81}, {0, 6, 61}}));
solver.set(walls, hjb::distanceMap(axes, hjb::ObstacleMask(blocked)));   // a new map, without compiling
```
<!-- cpp more
const auto answer = solver.solve(15);
check(answer->arrival({1, 1}) > 8 && answer->arrival({1, 1}) < 10 && answer->verdict({4, 1}) == hjb::Verdict::NotGuaranteed);
-->

| Question | The control wants to | V | `Guaranteed` means |
|---|---|---|---|
| `reach(m, target)` | get into the target | negative is good | it gets there within the horizon |
| `avoid(m, unsafe)` | stay out of the unsafe set | positive is good | it never enters within the horizon |
| `stay(m, allowed)` | remain in the allowed set | negative is good | it never leaves within the horizon |
| `worst(m, error)` | keep the largest error over time small | the largest error to expect | (no verdict, see `value()`) |

All of this holds whatever the disturbance does within its limits. Two additions:

- `reach(...).keepOut(obstacle)`: the way to the target may not enter the obstacle. In
  the other questions, an obstacle belongs into the unsafe set.
- `.atTheEndOnly()`: only the state at the end of the horizon counts, not the way
  there.

Sets may move: `hypot(x - 2 * m.time(), y) - 1` is a disc that drives along x at 2 m/s.

Here are two questions about the vehicle. Can it always stay 2 m away from a pillar? And
from where does it reach a dock within 15 s, around a wall?

<!-- cpp
hjb::Model m;
const hjb::Expr x = m.state("x"), y = m.state("y"), heading = m.angle("heading");
const hjb::Expr turn = m.control("turn", hjb::Interval{-1, 1});
const std::vector<hjb::Expr> gust = m.disturbance("gust", hjb::Ball{2, 0.5});
const hjb::Expr wind = m.parameter("wind", 1.0);
m.rate(x, 5 * cos(heading) + wind + gust[0]);
m.rate(y, 5 * sin(heading) + gust[1]);
m.rate(heading, turn);
-->
```cpp
const hjb::Problem clear = avoid(m, hypot(x - 20, y - 10) - 2);

const hjb::Expr dock = hypot(x - 34, y - 14) - 2;
const hjb::Expr wall = max(abs(x - 20) - 1.5, abs(y - 10) - 5);
const hjb::Problem docking = reach(m, dock).keepOut(wall);
```

## Solve

```cpp
const hjb::Grid grid = hjb::gridFor(m, {{0, 40, 81}, {0, 20, 41}, {0, 2 * M_PI, 72}});

hjb::Solver clear_solver(clear, grid);
const auto safe = clear_solver.solveUntilSettled(60);   // an answer without a time limit

hjb::Solver docking_solver(docking, grid);
const auto way = docking_solver.solve(15);              // for the next 15 s
```

- **The grid** has one axis for each state, in their order: first value, last value,
  number of points. An angle spans 2 pi. Make the grid larger than the part you care
  about, because nothing is known beyond its edge, and so fine that every set is several
  grid steps across. Start coarse; twice the points on every axis of a 3D grid take up
  to 16 times as long.
- **`solve(horizon)`** answers for the next `horizon` seconds.
- **`solveUntilSettled(max_horizon)`** goes on until the edge of the answer stands
  still. Then the answer holds without a time limit. The edge has to stand still for as
  long as it took to get there, and for as long as the state needs to cross the grid, so
  allow more than twice the time that you expect. If `settled()` is false, the answer
  is only for `horizon()` seconds.
- **Making a `Solver`** compiles the kernel and takes the memory on the GPU. Do it
  once, before the control loop. After that, `solve()` neither compiles nor allocates
  on the GPU. `set()` changes parameters and tables without compiling.

On a Jetson AGX Thor, each of the two solvers takes 0.3 to 0.5 s to make. The first
solve then takes 45 ms and the second 90 ms, also with a new wind every time.

`SolverOptions` has the rest. The defaults are the fifth-order scheme in single
precision on the GPU. `Backend::Host` takes the same steps in double precision on the
CPU, with the formulas themselves instead of a generated kernel. It is much slower, but
needs no GPU and is a good check of a small problem.

## Read the answer

An answer belongs to the states of the model, in their order:

```cpp
const std::vector<double> state = {4, 10, 0};   // x, y, heading

if (way->verdict(state) == hjb::Verdict::Guaranteed)
    std::printf("at the dock within %.1f s\n", way->arrival(state));          // prints 5.4

const hjb::Bounds V = safe->value(state);   // V lies between V.lower and V.upper
std::puts(way->report().c_str());           // what was solved, and what limits the answer
```
<!-- cpp more
check(std::fabs(way->arrival(state) - 5.45) < 0.05 && V.lower > 2 && V.upper > V.lower);
-->

| `verdict(state)` | |
|---|---|
| `Guaranteed` | the goal is met, whatever the disturbance does |
| `NotGuaranteed` | the disturbance can prevent it |
| `Undecided` | too close to call on this grid. Treat it like `NotGuaranteed` |
| `OutsideGrid` | nothing is known |

- **The verdict has a margin.** V is not more exact than the grid. By default, a state
  is `Undecided` if V is closer to 0 than half a grid step times the slope of V there,
  and more if the unsafe set is thin for the grid. `verdict(state, margin)` takes your
  own.
- **`value(state)`** is V in the units of the set's formula. Far from the edge of the
  answer the solver cuts V off, five grid steps from 0 in a settled solve or beside an
  obstacle, and then one of the two bounds is infinite. In a solve by
  [bounds](reductions.md#splitting-a-set-decompose) they differ too, and with an obstacle
  by a factor, mostly 3, because the solver makes it steeper than the target.
- **`arrival(state)`** exists for `reach()`. If nothing changes over time, it is the
  time until the target is reached (`ArrivalKind::TravelTime`), for the best control
  against the worst disturbance. If something does, it is
  `ArrivalKind::LatestDeparture`: how long before the end of the horizon one has to
  leave at the latest. It is infinity where the target is not reached. Ask `verdict()`
  first: a state that a moving obstacle is about to hit has a time too, for somebody who
  is there only a little before the end. For "when do I arrive if I leave now?", see
  [below](#when-do-i-arrive-if-i-leave-now).
- **`verdictOverBox(lo, hi)`** gives the least certain verdict in a box of states. Use
  it if the state is measured with an error.
- **`inputs(state)`** gives the best inputs of both players; see below.
- **`report()`** says how long the solve was, how much of the grid is guaranteed, where
  the edge of the grid can matter, which sets are thin, and along which axes V is too
  steep for the grid. Read it once for every new problem.

Answers do not change after a solve. One thread can read an answer while another one
solves again.

## Use it in a control loop

### Towards a target

Apply the best input at every step. In a reach problem it follows the arrival time,
because V is flat wherever there is time to spare:

<!-- cpp more
const auto dock_distance = [](const std::vector<double>& z) { return std::hypot(z[0] - 34, z[1] - 14) - 2; };
const auto step = [&](std::vector<double> z, const hjb::InputValues& inputs, double dt) {
    const std::vector<double> rate = m.rates(z, inputs);
    for (int i = 0; i < 3; ++i) z[i] += dt * rate[i];
    check(std::max(std::fabs(z[0] - 20) - 1.5, std::fabs(z[1] - 10) - 5) > 0);
    return z;
};
-->
```cpp
std::vector<double> now = state;
hjb::InputValues apply = {{"turn", {0.0}}};
double t = 0;
for (; dock_distance(now) > 0 && t < 15; t += 0.02) {
    const hjb::BestInputs best = way->inputs(now);
    for (const auto& input : best.control)                          // one after the other, by name
        if (best.clear.at(input.first)) apply[input.first] = input.second;   // otherwise keep the last one
    now = step(now, apply, 0.02);   // your vehicle, or a simulation with m.rates(now, inputs)
}
```
<!-- cpp more
check(t > 4.5 && t < 5.45);
-->

`clear` is false for an input that is not clearly the best, as straight ahead of an
obstacle that can be passed on both sides, or where the target cannot be reached. In the
first case the input is the best one for one of the sides, and the same goes for the
disturbance. Look at every input on its own: beside an obstacle, one that keeps the state
away from it can be clear while another one is not, and keeping the last value of both would
lead into the obstacle. `clear` is also false for all inputs of the control where the slope of
the arrival time says nothing useful, see [An arrival time that jumps](#limits-and-pitfalls).

### Staying safe

`SafetyFilter` passes on what another controller wants, as long as it is safe, and
otherwise the closest input that is:

```cpp
const hjb::SafetyFilter filter({safe}, /*rate=*/1.0);

const hjb::FilterResult r = filter(state, {{"turn", {0.0}}});   // the other controller goes straight on
const double steer_safely = r.control.at("turn")[0];            // the input to apply
if (!r.feasible) std::puts(r.message.c_str());                  // no input keeps the state safe
```
<!-- cpp more
check(!r.changed && r.feasible && steer_safely == 0);
for (const double y0 : {8.0, 9.0, 10.5, 12.0}) {
    std::vector<double> z = {2, y0, 0};
    double closest = 1e9;
    while (safe->verdict(z) != hjb::Verdict::OutsideGrid) {
        hjb::InputValues in = filter(z, {{"turn", {0.0}}}).control;
        in["gust"] = safe->inputs(z).disturbance.at("gust");
        const std::vector<double> rate = m.rates(z, in);
        for (int i = 0; i < 3; ++i) z[i] += 0.05 * rate[i];
        closest = std::min(closest, std::hypot(z[0] - 20, z[1] - 10));
    }
    check(closest > 2);
}
-->

V may fall towards its limit by at most `rate * (V - margin)` per second. A small rate
interferes early and gently, a large one late and hard. The margin is half of what V
changes over a grid cell around the state, as in `verdict()`, unless you give a larger
one as a third argument. A system that is not stable needs it: on a grid of 201 x 201,
the filter lost an inverted pendulum from all of 900 guaranteed starts with a margin of
0, and from none with this one, also on grids with 101 and 401 points and with rates
from 1 to 10. Call the filter often, many times within 1 / rate seconds, and before the
state has moved by two or three grid steps; a call takes up to 4.8 µs here on a Jetson
AGX Thor. The filter acts only where V is known, within five grid steps of its limit,
however small the rate is. `SolverOptions::cut` makes this part wider: in the example of
a car that follows another one, a rate of 0.5 kept 14 m more than needed, and with a cut
of 60 m the 50 m that this rate asks for. Several answers can share one filter. It then
looks for one input that satisfies all of them now, which does not promise that there
will be one later.

Take a small rate if a state can only stay safe at rest. For x' = v and v' = u, held in a disc
around the speed 0.2 or 0.4, the filter with a rate of 1 lost none of 900 runs on four grids
from 41 x 41 to 321 x 321. With rates of 5 and 10 it lost up to 402 on 161 x 161 and up to 365 on
321 x 321: the state came to the limit with a speed of a small part of a grid step, and went on
slowly.

**Which flag is an alarm?** `lost` is true if V is beyond its limit, or the state outside
the grid: nothing promises any more that the state can be kept safe. `feasible` is not an
alarm. It is false if no input keeps the distance that the rate and the margin ask for. That
happens inside the margin while the state stays safe: for a cart with a pole, in 217 of 1063
runs that all stayed within their limits, and `lost` in none of them. `message` says which of
the two it is, and the input is the one that helps most. Where V was cut off, deep in the
unsafe states, nothing is known about that, and the input is the one that the other controller
wanted. A larger `SolverOptions::cut` helps here, too.

**A delay between measuring and acting** is not a part of the model, and every robot has one.
Give the filter the state in which its input will arrive. `Model::rates()` takes the measured
state there, with the inputs that are already on their way:

<!-- cpp more
const std::vector<double> measured = {4, 10, 0};
const double period = 0.02;
const std::vector<hjb::InputValues> on_their_way = {{{"turn", {0.5}}}, {{"turn", {0.2}}}};
-->
```cpp
std::vector<double> soon = measured;
for (const hjb::InputValues& sent : on_their_way) {          // one for each control step, the oldest first
    const std::vector<double> rate = m.rates(soon, sent);    // a disturbance is at the middle of its limits
    for (std::size_t i = 0; i < soon.size(); ++i) soon[i] += period * rate[i];
}
const hjb::FilterResult now_sent = filter(soon, {{"turn", {0.0}}});
```
<!-- cpp more
check(std::fabs(soon[0] - 4.24) < 0.01 && now_sent.feasible && !now_sent.lost);
-->

For the cart with the pole, on 61 points for each of 4 states, with a control step of 20 ms
and a delay of one step, 740 of 1063 safe starts left the limits if the filter got the measured
state, and 30 with this one. With steps of 10 ms it was 2 and none. What the model does not
know has to be a disturbance in the model, too: with masses and a length that were off by up to
10 %, 57 and 49 starts were lost with steps of 10 ms.

**A system that falls over needs a fine grid, or the scheme of second order.** The filter
follows the slopes of V, and `AccuracyLevel::VeryHigh`, the default, has less exact ones
where V has a kink than `AccuracyLevel::Medium`. On 41 points for each state, the filter lost the
cart and its pole from 267 of 488 guaranteed starts with the default, and from none of 422 with
`Medium`. On 61 points, it was none with both.

**Test the closed loop.** The filter looks at one state and at the slope of V there.
That is not enough where two limits have to be kept at the same time and the way between
them is narrow. A robot that balances on two wheels, with limits for its tilt and for
its speed, can only slow down by first leaning back. V has a kink where "the speed is at
its worst now" meets "it will be at its worst later". The input jumped from one side to
the other there, while V rose slowly through its limit. From all of 900 guaranteed
starts, the robot broke a limit within 4 s with the margin of the grid. With a margin of 3.4
grid steps it did from 4 to 5 % of them with `AccuracyLevel::Medium`, and from 11 to 12 % with the
default. `feasible` was false before that every time.
`audit()` shows such a system, because `inputs()` has the same difficulty. A controller
of your own is the better choice for it, with `verdict()` to watch it.

**A safe set for a fixed horizon is not enough.** "Safe for the next second", asked
again every step, says yes until it is too late to brake. A vehicle that can brake and
speed up with 2 m/s², 20 m before a wall and at full throttle, hits the wall at 4.5 m/s
with a filter of rate 5 that uses the exact V for a horizon of 1 s again and again. With
a horizon of 4 s, which covers its braking time, it stops. So `SafetyFilter` refuses an
answer that has not settled, unless it knows how much time is left.

### A deadline, or data that change over time

Then the best input depends on the time that is left. Keep V at several times to go, and
say how much is left:

<!-- cpp -->
```cpp
hjb::Model m;   // a point that moves in any direction, and a target that drives away along x
const hjb::Expr x = m.state("x"), y = m.state("y");
const std::vector<hjb::Expr> u = m.control("u", hjb::Ball{2, 1.0});
m.rate(x, u[0]);
m.rate(y, u[1]);
const hjb::Expr target = hypot(x - 0.5 * m.time(), y) - 0.5;

const double horizon = 10;
hjb::SolverOptions options;
for (int k = 0; k <= 40; ++k) options.keep.push_back(horizon * k / 40);
hjb::Solver solver(reach(m, target), hjb::gridFor(m, {{-5, 10, 151}, {-5, 5, 101}}), options);
const auto answer = solver.solve(horizon);

const double t = 2.0;   // seconds since the start of the horizon
const hjb::BestInputs best = answer->inputs({9, 3}, /*remaining=*/horizon - t);
```
<!-- cpp more
check(best.clear.at("u"));
std::vector<double> z = {9, 3};
double s = 0;
for (; s < horizon && std::hypot(z[0] - 0.5 * s, z[1]) > 0.5; s += 0.05) {
    const std::vector<double> rate = m.rates(z, answer->inputs(z, horizon - s).control, s);
    z[0] += 0.05 * rate[0];
    z[1] += 0.05 * rate[1];
}
check(s < horizon);
-->

Keep the times close: between two of them, the target or the best input should not
change much. A filter compares them and refuses times that are too far apart. Every kept
time takes 8 bytes of host memory per grid point.

### When do I arrive if I leave now?

With data that change over time, `arrival()` answers another question, the latest departure.
The earliest arrival is the shortest horizon for which the state is `Guaranteed`. Find it by
halving, with one solve for each step and the same `Solver`:

<!-- cpp
hjb::Model boat;
const hjb::Expr x = boat.state("x");
std::vector<double> stream;
for (int k = 0; k <= 120; ++k) stream.push_back(-1.5 * std::cos(M_PI * 0.1 * k / 3));
const hjb::Field tide("tide", {{0, 12, 121}}, stream);
boat.rate(x, tide({boat.time()}) + boat.control("u", hjb::Interval{-1, 1}));
hjb::Solver solver(reach(boat, 4 - x), hjb::gridFor(boat, {{-15, 15, 601}}));
const std::vector<double> state = {0};
-->
```cpp
double too_short = 0, enough = 12;   // enough: Guaranteed for this horizon
while (enough - too_short > 0.02) {
    const double middle = 0.5 * (too_short + enough);
    (solver.solve(middle)->verdict(state) == hjb::Verdict::Guaranteed ? enough : too_short) = middle;
}
```
<!-- cpp more
check(enough > 3.40 && enough < 3.46 && solver.solve(12)->arrival(state) < 3.35 && solver.solve(8)->arrival(state) > 5);
-->

For a boat in a tide that arrives after 3.41 s at the earliest, `arrival()` gave 1.75 s for a
horizon of 4 s, 5.10 s for 8 s and 3.30 s for 12 s.

## Check an answer

`audit()` starts from random states, simulates the formulas of your model with the
inputs that the answer recommends, against the best and against random disturbances, and
counts broken promises:

<!-- cpp
hjb::Model m;
const hjb::Expr x = m.state("x"), v = m.state("v");
m.rate(x, v);
m.rate(v, m.control("a", hjb::Interval{-1, 1}) + m.disturbance("d", hjb::Interval{-0.3, 0.3}));
hjb::Solver solver(stay(m, abs(x) - 1), hjb::gridFor(m, {{-2, 2, 101}, {-2, 2, 101}}));
const auto answer = solver.solveUntilSettled(30);
-->
```cpp
const hjb::AuditResult result = audit(*answer);
std::puts(result.text().c_str());
if (!result.passed()) return 1;
```

It shares only the formulas with the solver, so it finds mistakes in everything between
them and the answer. It cannot find a mistake in the formulas, and it cannot prove an
answer. Run it for every new model, on a computer and not in the control loop.

Read the text, too. A promise may be missed by what V changes over a grid cell, and then
the audit still passes. If V promises more than half a grid step too much at more than
2 % of the states, the text says so. The usual reason is an axis with too few points,
which can be another one than those of the set: for a hovering body with 11 points for its
tilt and its rate, the largest error of `worst()` came out 0.12 m too small, almost two
steps of the position, and with 21 points 0.02 m.

In a time step of the simulation, no state moves by more than a quarter of a grid step.
`AuditOptions::time_step` sets the one of your control loop.

## When something is refused

The library does not guess. What it cannot solve correctly, it refuses with an exception
whose message names the place and says what to do. These are the cases that surprise
most often:

| Refused | Why | What to do |
|---|---|---|
| `cos(u)`, `abs(u)`, `u * d` | not linear in the inputs | [another input](#the-rates-must-be-linear-in-the-inputs) |
| a rate that uses an angle outside `sin` and `cos` | it would jump when the angle has turned once | `atan2(sin(h), cos(h))` is the angle between -pi and pi |
| `saturate()` of a state that two inputs drive | it is not clear which one stops at the limit | make it one input, or leave the state without a limit and the grid larger |
| an axis of a distance r that begins at 0, with `1 / r` in the rates | the rate is not finite there | begin the axis half a cell above 0 |
| an obstacle less than two grid steps across, or more in a drift | states behind it would count as arriving | `keepOut(obstacle - margin)`, or a finer grid |
| `solveUntilSettled()` with formulas that use `time()` | they never settle | `solve(horizon)` |
| `inputs()` or `SafetyFilter` for an answer that has not settled | they depend on the time that is left | settle, or [keep V](#a-deadline-or-data-that-change-over-time) |
| `verdict()` of `worst()` | the largest error is a number and has no limit | compare `value(state).upper` with yours, or ask `stay(m, error - limit)` |
| numbers beyond the range of FP32 | they would become 0 or infinity | other units, or `Precision::FP64` |

Mistakes in arguments throw `std::invalid_argument`, questions that an answer cannot
serve `std::logic_error`, and states outside the grid `std::out_of_range` from
`inputs()` and `gradient()`. `verdict()` returns `OutsideGrid` instead. For failures
during a solve see [Errors](using-in-your-project.md#errors).

## Limits and pitfalls

**An answer is as good as its grid.** It is a numerical solution and not a certificate.
The margin of `verdict()` covers the errors that we measured on problems with known
answers, not every error that is possible. Solve on a finer grid too, and look at what
changes. A cheap second opinion is `AccuracyLevel::Low`. It misses states, but its errors are
mostly on the careful side: in 100 random systems of three states that carry states past a
small unsafe set, the default promised 26 lost states among 14 million, a grid with twice the
points on every axis 18, and `Low` none. Look at the places where one answer says `Guaranteed`
and the other `NotGuaranteed`.

**Thin unsafe sets.** A drift carries states into an unsafe set, and the scheme slowly
fills the trail that such a set leaves in V, the sooner the thinner the set is. In a
pure wind, over 40 grid steps, a margin of half a grid step would call 203 of 289 lost
states safe behind a disc with a radius of 0.3 grid steps, 8 of 997 with a radius of 1,
and none from 1.5 on. The solver notices sets that are too thin for the length of the
way and widens the margin of `verdict()`, here to 2.2 grid steps for the smallest disc.
Then none of these states was `Guaranteed`. After more than 1000 time steps in three or
more states, that concerns even sets of 25 grid steps. Time steps in which V stands
still do not count, and those that are short only because of another state, such as one that a
strong motor drives, count less: what fills the trail is the motion along the axes of the set.
`report()` says so; a thicker set or a finer grid gives a sharper
answer. One case is left: where a system spreads states apart, what is lost behind the
set gets narrower with the distance, and a part of less than about 0.4 grid steps
between the grid points is not found.

**Thin obstacles** are refused, because no margin helps there: V jumps behind an
obstacle. Two grid steps are always needed. Where the state is carried along faster than
the control can steer around the obstacle, it takes more, such as four grid steps for a
way of 150. States up to half a grid step inside the edge of what an obstacle shields
can still count as arriving, and up to 0.7 where a weak control narrows the shielded
part to a tip.

**V steeper than the set.** A settled solve keeps V exact up to five grid steps of the
set's formula. That is not enough where V changes much faster along another axis. For a
body that brakes with 2 m/s², the distance that it needs grows by 8 m from 15 to 16 m/s.
With steps of 1 m and 1 m/s, V then goes from one cut to the other between two speeds,
and the distance came out up to 2.0 m too long. `report()` names such axes. More points
on them help, or a larger height, `SolverOptions::cut`: with 40 m instead of 5 m, the
error was 0.4 m. The errors that we saw from this made the answer too careful. Where V
really jumps, as at the edge of a basin of attraction, a larger height does not help and
makes the answer more careful than necessary: leave it as it is there.

**Units.** The formula of a set can have any unit. With the set's formula multiplied by factors
from 1e-6 to 1e6, no cell of an Air3D solve changed its side, in FP32 and FP64. The parts of one
formula must fit together, see the next paragraph. Time can have any unit too, such as hours, if
the rates, the horizon and the tables have the same one; `report()` and the messages call it s all
the same.

**Sets with uneven slopes.** The errors of V follow the axis along which the formula of
the set is steepest. If it is much flatter along another axis, they move the edge there
by several grid steps. With `max(abs(x) - h, k * (abs(y) - h))` and equal grid steps,
states up to 1.6 grid steps inside an unsafe box would count as safe for k = 0.01, and
up to 0.4 for k = 0.1. The same happens if the formula hardly changes inside the unsafe
set, like a distance that is 0 there. The solver notices both. `verdict()` then promises
nothing closer to 0 than 0.65 times the largest change per grid step, or 0.25 times for
a target that is less than six grid steps thick, and `report()` names the axis. Divide
each part of the formula by the grid step of its axis, and use a distance with a sign. A
formula that jumps, such as `select(r < 1, -1, 1)`, says nothing about where its edge is
between two grid points: states up to 0.6 grid steps inside counted as safe.

**Ridges.** Where the control can keep a state on top of a ridge of V, while a drift
carries it along, the errors of a scheme of high order add up over time and make V too
good. So beside a ridge the solver limits what the control gains to what a scheme of
first order gives. That makes V a little too careful there: the arrival times of a car
came out up to 0.07 grid steps too late, and the largest error of a hovering body in a
gust 0.63 m instead of 0.61 m with 21 points for the position.

**The edge of the grid.** The solver continues V beyond the edge in a way that creates
no targets there, and it sees no dangers that would come from outside. The control gains
nothing from a move over the edge, but a drift can carry states out and back in. A
guaranteed way can lead over the edge, where nothing is known: in front of a wall with a
door on a grid of 80 x 80 steps, 156 of 458 guaranteed starts of a vehicle with a
turning radius of 13 grid steps left the grid. Make the grid larger, or make the edge an
obstacle. With `keepOut(1.85 - max(abs(x), abs(y)))`, a frame of three grid steps, all
241 guaranteed starts arrived and none left. `report()` says along which axes states can
leave the grid, and names those that an input drives without a limit. For these, ask
yourself whether they need `saturate()`.

In `avoid()` and `stay()`, a state that escapes over the edge counts as safe, and a
finer grid does not show it. A car with the turning radius 1 catches a pedestrian with
0.7 times its speed at a distance of 0.334 from every start. On a grid of +-4, 84 % of
the starts at a distance of 1.8 to 2.5 were `Guaranteed`, on one of +-8 none. To see at
once what counts on the edge, make it a part of the unsafe set: with
`avoid(m, min(r - 0.334, 3.8 - max(abs(x), abs(y))))` on the small grid, none was
`Guaranteed` either.

With `atTheEndOnly()`, errors come in over the edge with a drift that leads out. On a
grid that the control crosses in 4 s, the edge of the answer was right after 6 s, 1.3
grid steps off after 8 s and 2.8 after 10 s. On a grid twice as wide it was right after
10 s.

**Unstable systems and long horizons.** Prefer `solveUntilSettled()`. It cuts V off
five grid steps from 0, so that errors far away do not grow.

**Safe sets that shrink.** Against a disturbance, V gets a little too careful again and
again, and a solve until settled goes on for long. For a vehicle that follows a planned
point against wind, the exact largest error is 0.36 m. With grid steps of 0.05 m,
`worst()` gives 0.40 m after 5 s, 0.44 m after 10 s and 0.49 m after 40 s, and with
0.025 m 0.38, 0.40 and 0.43 m. A safe set that is only one or two grid steps wide in V
can vanish like this. `report()` then says how close V came, and `verdict()` answers
`Undecided` where V is within two grid steps of its limit. Use a finer grid, or a
horizon that is not longer than necessary.

**Solves that do not settle.** An answer counts as settled when its edge has moved by less
than half a grid step for as long as it took to get there. It trembles a little for ever where V
jumps: by up to 0.4 grid steps for a cart with a pole. If yours does not settle, `report()` says
by how much the edge still moved at the end and until when it would have to stand still. Give
it the time if that is what is missing. If the edge only trembles, use a finer grid or
`AccuracyLevel::Medium`. In a reach problem, `solve(T)` with a horizon that is long enough does
as well, because no way takes longer. A `SafetyFilter` needs an answer that has settled, or
the time that is left. `worst()` settles only when V stands still at every state, also at
those that nobody can save. If that takes too long, ask for a limit with
`stay(m, error - limit)`.

**Narrow doors.** The inputs are less exact between obstacles that are a few grid steps
apart. With a door of 3 grid steps, 4 of 456 guaranteed starts of the same vehicle went
round again and had not arrived 12 s after the promised time. With 4 to 8 grid steps
there was no such start. None touched the wall by more than 0.12 grid steps. The arrival
time of a vehicle that drives straight through a gap of 3 or 4 grid steps came out 1.0 to
1.2 grid steps of the way too short, and 2 in a floor plan. From 5 grid steps on, the error
was below 0.3.

**A little room.** Where a shorter way just fits and just misses, the inputs can touch an
obstacle although the start is `Guaranteed`: from 12 to 20 of 40000 starts in floor plans
with a grid step of 0.125 m, and from 1 with 0.05 m more in `keepOut()`. For the same
reason some guaranteed starts, up to 9 % in one case, arrive one round later than
`arrival()` says.

**Along an obstacle** the answer is as careful as if the state had to keep about a grid
step away from it. Where the best way follows an obstacle for long, `NotGuaranteed`
states can arrive after all, and `arrival()` is too late. For a vessel that hides from a
current close to the sea bed, 1 m above it at best, the edge was 5.6 grid steps too
careful along the way after 3000 s, and 11.7 with twice as many points along the way.
What helps is more points on the axis across the obstacle: 1.8 steps with twice as many,
and 0.6 with four times.

**An arrival time that jumps.** Beside the last way that still meets a target, the
arrival time jumps to that of the next chance. The slopes of both sides mix there, and
the inputs can hold the state at one place for good, although the start is `Guaranteed`
and the verdict is right. The sign is that `arrival()` no longer falls while time
passes. This happens if the control has to be at a small place with the right speed, or
if a drift is as strong as the control somewhere. For x' = v and v' = u, with a target
of 2 to 6 grid steps around a speed that is not 0, 1242 of 3600 guaranteed starts never
arrived if the inputs were applied as they came. `clear` is false where the
arrival time does not fall as it should. With the loop [above](#towards-a-target), which
keeps the last input then, 394 never arrived. If every input was held until the state
had moved by two grid steps, 2 did. Do not do that close to an obstacle: it held a
vehicle at the corner of a wall from 33 of 800 starts that arrive otherwise. `audit()`
applies the inputs as they come, and counts such starts as failed or mistimed.

**Small targets.** A vehicle with a turning radius of 2.5 grid steps drove in circles
around a target with a radius of 1.5 from 368 of 40000 guaranteed starts. With a turning
radius of 4 and a target of 2.4 grid steps there was none in 120000.

Beside an obstacle, a target that is only a few grid steps deep makes the answer too
careful where V is steep. To stop before a wall from up to 32 m/s with 6 m/s², with a target
of `v <= 1` and steps of 1 m/s, states up to 6 m beyond the distance needed, at most 85 m,
were `NotGuaranteed`. With `v <= 5` there was no such state, and none either for the same
question without a target, `avoid(m, distance)`. A note in `report()` says so.

**Moving data** use one time step for the whole horizon, the one that the fastest
moment needs. New values for a set that moves cost some milliseconds more than the solve,
see [Performance](performance.md#systems-of-formulas).

**Memory and time.** A solve takes up to 16 bytes of GPU memory per grid point in FP32,
20 for `reach()`, and twice that in FP64: 85 million points (21 on each of six axes)
need 1.4 to 1.7 GB. An answer takes 8 bytes of host memory per grid point, 16 for
`reach()`. [Performance](performance.md#systems-of-formulas) has the times. A
`Solver` is for one thread at a time; several can work at once.

## Robots without the compiler

The kernel is compiled at run time by NVIDIA's library libnvrtc, which is part of the
CUDA toolkit. If the robot does not have it, compile once on a computer with the same
GPU architecture and take the kernel along:

<!-- cpp
hjb::Model m;
const hjb::Expr x = m.state("x");
m.rate(x, m.control("u", hjb::Interval{-1, 1}));
const hjb::Problem problem = avoid(m, abs(x) - 1);
const hjb::Grid grid = hjb::gridFor(m, {{-5, 5, 101}});
-->
```cpp
hjb::Solver(problem, grid).saveKernel("problem.kernel");   // on the computer with the compiler

hjb::SolverOptions options;                                // on the robot
options.kernel_file = "problem.kernel";
hjb::Solver solver(problem, grid, options);
```
<!-- cpp more
std::remove("problem.kernel");
-->

- The file fits one problem, precision and accuracy, one GPU architecture and one
  version of RealtimeHJB. For anything else it is refused. Other grids of the same
  dimension, and other values of parameters and tables, are fine.
- `PlanSolver::saveKernels(file)` does the same for a problem that `reduce()` or
  `decompose()` made smaller. If the plan needs several kernels, it writes `file.1`,
  `file.2` and so on. `options.kernel_file = file` finds them all.
- The file holds the program, not an answer. An answer cannot be stored and loaded: a robot
  solves when its program starts, with the memory on the GPU for that, and keeps the answer.
- **A kernel file is a program that runs on your GPU.** Its checksum finds damage, not
  forgery. Take kernel files only from a source that you trust, as you would do with a
  library.

## Examples

Each of these programs solves one problem, says what its model leaves out, and checks the
answer against known ones:

| Program | Question | Shows |
|---|---|---|
| [floor_plan.cpp](../examples/floor_plan.cpp) | the way of a turning vehicle through a building | a map as a `Field`, new maps without compiling |
| [following.cpp](../examples/following.cpp) | a safe distance to the car ahead | `saturate()`, `reduce()`, `SafetyFilter` |
| [two_aircraft.cpp](../examples/two_aircraft.cpp) | when to turn away from another aircraft | 6 states as 3, one solver for two questions |
| [ship_encounter.cpp](../examples/ship_encounter.cpp) | an evasive turn to starboard only | parameters, V kept at many times |
| [close_approach.cpp](../examples/close_approach.cpp) | two spacecraft that must not touch | 12 states as 3 with coordinates of one's own |
| [hover.cpp](../examples/hover.cpp) | how far a quadrotor gets from its plan in a wind | 13 states as 4 + 4 + 2 with `decompose()`, `worst()` |
| [generator.cpp](../examples/generator.cpp) | how fast a fault in the power network must be cleared | a system without inputs, a basin of attraction |
| [moving_target.cpp](../examples/moving_target.cpp) | catching a target that moves past an obstacle | sets that move, the latest departure |

With `--host` they solve on the CPU. For floor_plan and ship_encounter that takes half a
minute or more.
