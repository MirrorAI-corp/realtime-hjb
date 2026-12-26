# Fewer states

Every state multiplies the size of the grid. With 51 points per axis, three states take
0.13 million points and six states 18 thousand million, which no GPU can hold. But many
questions do not depend on every state by itself. Whether two vehicles collide depends
on where one is relative to the other, and not on where both are.

The library finds such reductions from the formulas of a [model](systems.md), proves
them, and solves the smaller problem. The answer is asked in the original states.

- `reduce(problem)` looks for one smaller problem with the same answer. If it finds
  none, the plan is the problem itself.
- `reduce(problem, coordinates, inverse)` uses your own coordinates, after proving that
  they are enough.
- `decompose(problem)` splits a set that has several parts, solves each part in its own
  states and combines the answers. The result is exact or a bound, and it says which.

All three return a `Plan`. Nothing is solved until you give it grids.

## reduce(): relative states and common motions

<!-- cpp -->
```cpp
#include <hjb/hjb.hpp>

hjb::Model m;   // two vehicles in the same unknown wind
const hjb::Expr x1 = m.state("x1"), y1 = m.state("y1"), h1 = m.angle("h1");
const hjb::Expr x2 = m.state("x2"), y2 = m.state("y2"), h2 = m.angle("h2");
const hjb::Expr wind = m.disturbance("wind", hjb::Interval{-3, 3});
const hjb::Expr radius = m.parameter("radius", 5);
m.rate(x1, 5 * cos(h1) + wind);
m.rate(y1, 5 * sin(h1));
m.rate(h1, m.control("our turn", hjb::Interval{-1, 1}));
m.rate(x2, 5 * cos(h2) + wind);
m.rate(y2, 5 * sin(h2));
m.rate(h2, m.disturbance("their turn", hjb::Interval{-1, 1}));

const hjb::Plan plan = reduce(avoid(m, hypot(x1 - x2, y1 - y2) - radius));
std::puts(plan.describe().c_str());
```

`describe()` prints the original question, every step with its reason, the new states
as formulas in the old ones, and the smaller question. Here the steps and the states
are:

```text
6 -> 4 states: only '(x1 - x2)', '(y1 - y2)', 'h1' and 'h2' matter; proved from the formulas
4 -> 3 states: nothing changes with the motion (x1 - x2)' = -(y1 - y2), (y1 - y2)' = (x1 - x2),
               h1' = 1, h2' = 1, so 'h1' can be 0; proved from the formulas

with the states
    (x1 - x2 | h1 = 0) = cos(h1) * (x1 - x2) + sin(h1) * (y1 - y2)
    (y1 - y2 | h1 = 0) = cos(h1) * (y1 - y2) - (x1 - x2) * sin(h1)
    (h2 - h1) = h2 - h1
```

The library repeats two searches until neither finds anything:

1. **States that do not matter.** The smallest set of sums and differences of states
   that the question depends on.
2. **Motions that change nothing**: shifts, rotations and other motions x' = A x + a
   along which V stays the same. One coordinate can then be fixed, here the heading of
   the first vehicle.

The wind acts on both vehicles alike and is gone from the smaller problem. Time step and
dissipation are computed after the reduction, so it costs nothing any more.

Make the grid for the states of the smaller problem, in the order that `describe()`
prints, and ask in the six original states. The new states can run the other way than you
expect: `x1 - x2` is negative if the second vehicle is ahead. If the box is not the same
on both sides, let `plan.gridFor(0, lo, hi, points)` find the axes from a box of original
states.

```cpp
const hjb::Model& small = plan.leaves()[0].problem().model();
hjb::PlanSolver solver(plan, {hjb::gridFor(small, {{-20, 20, 51}, {-20, 20, 51}, {0, 2 * M_PI, 51}})});

const auto answer = solver.solveUntilSettled(20);
const std::vector<double> state = {100, 50, 0, 112, 54, M_PI};   // x1, y1, h1, x2, y2, h2
std::printf("%s\n", answer->verdict(state) == hjb::Verdict::Guaranteed ? "safe" : "act now");   // act now

solver.set(radius, 4);   // the parameters and tables of the original model
const auto smaller = solver.solveUntilSettled(20);
```
<!-- cpp more
check(small.dim() == 3 && answer->verdict(state) != hjb::Verdict::Guaranteed && smaller->value(state).lower > answer->value(state).lower + 0.9);
-->

A `PlanSolver` works like a `Solver`: it compiles when it is made, and then solves
again and again without compiling. `Plan::solve()` is shorter for a single solve. All
that an answer offers works in the original states: verdicts, values, arrival times,
best inputs, the safety filter and `audit()`. `audit()` needs the box of starting
states then, because the grid does not have the original states.

## Your own coordinates

Some reductions are found but not applied, because their coordinates have no slope
somewhere, as the distance to a point has none at the point. `describe()` lists them
under "Not applied" and says what they would bring. If you know good coordinates, give
them as formulas, together with one original state for given coordinates:

<!-- cpp -->
```cpp
hjb::Model m;   // a point that accelerates in any direction, and a disc in its way
const hjb::Expr x = m.state("x"), y = m.state("y"), vx = m.state("vx"), vy = m.state("vy");
const std::vector<hjb::Expr> a = m.control("a", hjb::Ball{2, 1.0});
m.rate(x, vx);
m.rate(y, vy);
m.rate(vx, a[0]);
m.rate(vy, a[1]);

const hjb::Expr r = hypot(x, y);
const hjb::Plan plan = reduce(avoid(m, r - 1),
    {{"r", r}, {"out", (x * vx + y * vy) / r}, {"across", (x * vy - y * vx) / r}},
    [](const std::vector<hjb::Expr>& z) {   // x, y, vx, vy for r, out, across
        return std::vector<hjb::Expr>{z[0], 0.0, z[1], z[2]};
    });

const hjb::Grid grid = hjb::gridFor(plan.leaves()[0].problem().model(), {{0.5, 10, 101}, {-3, 3, 61}, {-3, 3, 61}});
const auto answer = plan.solveUntilSettled({grid}, 60);
```
<!-- cpp more
check(plan.leaves()[0].problem().model().dim() == 3 && std::fabs(answer->value({3, 0, -2, 0}).lower - 0.157) < 0.01);
-->

The library writes the rates in the new coordinates itself and proves that nothing else
matters. If something does, it throws `std::invalid_argument` and names it. With a wind
along x in a similar problem, it says that the rate of the distance "can differ by 'x /
sqrt(x^2 + y^2) - 1', depending on 'x' and 'y'". As many coordinates as states are
allowed too: that is a change of variables.

### Coordinates that end somewhere

A distance is never below 0, and its rates often contain 1 / r. The grid can begin

- **half a grid step above 0**: from 0.05 with a step of 0.1. It cannot begin at 0
  itself if 1 / r is in the rates;
- **inside the set**, if all states there are lost or have arrived anyway. This is
  better, because the rates near 0 are large and make the time step small. In the
  example, the unsafe set is r <= 1. From 0.05 on, the solve takes 23480 steps, from 0.5
  on 2586, with the same answer.

A grid that leaves out states through which others can pass is refused. For states below
the beginning of the axis, the sets answer: they have arrived, or they are lost. Take
the distance and not its square. V changes too fast for the grid beside the centre of a
squared distance, and was off by up to 2.3 there in random problems.

## Splitting a set: decompose()

A set is often made of parts, with `min()` and `max()`, and each part needs fewer
states than the whole. A body that moves along two axes and has to stay in a room has
four states, but each axis is a problem of its own:

<!-- cpp -->
```cpp
hjb::Model m;
const hjb::Expr x = m.state("x"), vx = m.state("vx"), y = m.state("y"), vy = m.state("vy");
m.rate(x, vx);
m.rate(vx, m.control("ax", hjb::Interval{-1, 1}));
m.rate(y, vy);
m.rate(vy, m.control("ay", hjb::Interval{-1, 1}));

const hjb::Plan plan = decompose(stay(m, max(abs(x) - 2, abs(y) - 1)));   // 2 + 2 states, exact

std::vector<hjb::Grid> grids;   // one for each part
for (const hjb::Leaf& leaf : plan.leaves())
    grids.push_back(hjb::gridFor(leaf.problem().model(), {{-3, 3, 121}, {-2.5, 2.5, 101}}));
hjb::PlanSolver solver(plan, grids);
const auto answer = solver.solveUntilSettled(60);
```
<!-- cpp more
check(plan.leaves().size() == 2 && plan.relation() == hjb::Relation::Exact && answer->verdict({0, 1, 0, -1}) == hjb::Verdict::Guaranteed);
-->

Whether the parts can be combined depends on who has to do what:

- **The control has to win on every part**: avoid a union, stay in an intersection, keep
  the largest of several errors small. That is exact if no control acts on two parts.
  Parts that share a control are solved together, because what is best for one can be
  wrong for the other. If only one part is left then, `decompose()` refuses, and
  `reduce()` solves the whole.
- **One part is enough for the control**: reach a union, avoid an intersection, stay in
  a union. The parts can always be combined. The result can be a bound that promises
  less than is possible, but nothing wrong.

| Question | `max(a, b)`, both | `min(a, b)`, one of them |
|---|---|---|
| `reach` | refused, see below | exact, or upper bound if a disturbance acts on both |
| `avoid` | lower bound | exact, or solved together if a control acts on both |
| `stay`, `worst` | exact, or solved together if a control acts on both | upper bound |

An intersection that has to be reached on the way is refused, because the parts can be
reached at different times: a vehicle that drives along x and then along y has been at
the right x and at the right y, but perhaps never at both. With `atTheEndOnly()` it can
be split if no control acts on both parts. Then avoiding an intersection and staying in
a union are exact too, unless a disturbance acts on both.

A lower bound for `avoid` and an upper bound for the others are on the safe side:
`Guaranteed` is right, and states that the bound leaves open are `Undecided`.
`value()` then returns a lower and an upper end. `plan.relation()` and `describe()`
say what you have.

For `avoid(max(a, b))`, keep V at several times (`SolverOptions::keep`) to get an
upper bound as well. A vehicle that turns with radius 1 and has to avoid a box of 1 x 1
for 1 s, 20000 random states:

| | Guaranteed | Not guaranteed | Undecided |
|---|---|---|---|
| two parts with two states | 87.1 % | 6.8 % | 6.0 % |
| two parts, V kept every 0.05 s | 87.1 % | 9.7 % | 3.2 % |
| the whole, three states | 88.4 % | 9.7 % | 1.9 % |

No state was `Guaranteed` in one row and `NotGuaranteed` in another.

The library reduces each part by itself. You cannot give coordinates for one part; for
that, state each part as a problem of its own and give the answers to one
`SafetyFilter`. Sets with more than 1000 parts, or more than 40 `min()` and `max()`
inside each other, are refused.

## What is proved and what is assumed

A reduction to coordinates z = phi(x) is exact if the sets, and the Hamiltonian with the
slope D phi^T q, depend on x only through z. Then V(x) = W(phi(x)) with W the value of
the smaller problem.

- **Proved.** The library checks this on the formulas and not at sample points. It
  writes every coefficient of the drift, of what the inputs do, and of the sets, as a
  polynomial in the states, their sines and cosines, and all other functions, and looks
  whether everything cancels. A function that it cannot expand counts as unknown. That
  can hide a reduction, but never prove a wrong one.
- **Tested as well.** Every reduction is then compared with the original problem at
  random states. If the two disagree, the library throws instead of using it.
- **Assumed.** Some conditions cannot be seen in the formulas. `describe()` prints
  them after "provided that": that states where the coordinates have no slope are of no
  interest or left out of the grid, and that states which the smaller problem no longer
  has stay finite.
- **Not proved: the solve.** The smaller problem is still solved on a grid, see [Limits
  and pitfalls](systems.md#limits-and-pitfalls). Run `audit()`. It simulates the
  original system and knows nothing about the reduction.

If a reduction that you expect is not found, one small term is usually in the way: a
speed limit on one body only, a wind that depends on the place, limits as a box where
the motion is a rotation. That is not a weakness of the search. The answer does depend
on more states then.

## A published shortcut that is not used

To avoid a set for a while, one has to be out of it at every moment. It is tempting to
solve for each single moment, take the states from which the set cannot be left at that
moment, and join them. These solves split into parts exactly, where the solve for the
whole way gives only a bound. Theorem 3 of [Chen et
al.](https://arxiv.org/abs/1611.00122) (IEEE Transactions on Automatic Control, 2018)
says that the result is exact if none of the sets for single moments is empty. This is
not so, and the error is on the unsafe side:

> x' = 1 + y w with 0 <= w <= 1, y' = 0. Unsafe: 0 <= x <= 1. Start: x = -1.5, y = 1.
>
> x grows by at least 1 per second, so it crosses [0, 1] whatever w does. But w = 0 is in it only from 1.5
> to 2.5 s and w = 1 only from 0.75 to 1.25 s, so at every single moment one of them is outside.

With y = 1, this is a vehicle that drives at 1 to 2 m/s and cannot stop, 1.5 m before a
road that is 1 m wide:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/moments-dark.png">
  <img src="images/moments-light.png" alt="Position over time for the slowest and the fastest drive. Both cross the road, but at no moment are both on it" width="680">
</picture>

None of the sets is empty, because the states with y = 0 and -t <= x <= 1 - t are on the
road after t seconds. For a horizon of 3 s on a 161 x 21 grid, the library finds 1700
grid points from which the road is entered. The sets for single moments have 1272 of
them. At the start above, V is -0.48 for the whole way (exact: -0.5) and never below
0.19 for a single moment (exact: 0.17).

So the library uses single moments only for the side where they are right: as an upper
bound of V. The safe answer always comes from the solve for the whole way.
