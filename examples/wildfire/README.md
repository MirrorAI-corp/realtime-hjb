# Wildfire response with a drone fleet

Two programs that use the drifter solver's agent labels to split a region
between several drones in a wind field.

`wildfire_voronoi` computes, for six drones in a 20 km x 20 km region, which
drone can reach each cell first under two wind scenarios. It does this twice:
once as a single labelled solve and once as six separate solves followed by an
argmin, and reports the time of each and how many cells agree.

```bash
./build/examples/wildfire/wildfire_voronoi out_dir
```

On an RTX 4000 Ada the labelled solve takes 10 to 12 ms and the six separate
solves 61 to 68 ms; 99.9 % of the cells get the same drone in both scenarios.
The conditions: first-order scheme in FP64, 200 x 200 cells, drones at 50 m/s,
wind up to 16 m/s.

`fleet_sim` runs a 15-minute closed-loop simulation. Six drones patrol from
home stations; three fires start at different times; the wind turns and gusts.
At every 10 Hz tick the program recomputes the partition from the drones'
current positions and sends each new fire to the drone that can reach it first
within a 10-minute horizon.

```bash
./build/examples/wildfire/fleet_sim out_dir
```

It writes one frame per simulated second (about 310 MB) and `run_summary.json`
with the mean solve time per tick (2.4 ms on an RTX 4000 Ada; 9.7 ms on a
Jetson AGX Thor, measured with version 0.1.2) and the number of fires
suppressed. To draw frames (needs numpy and matplotlib):

```bash
python examples/wildfire/plot_frame.py out_dir/frame_00300.bin
```

Each frame holds the time, the drone label of every grid cell, the wind field,
and the position and state of every drone and fire. The layout is documented
above `writeFrame` in `fleet_sim.cpp`.

## How good is the partition?

`fleet_sim` is a harder case than `wildfire_voronoi`: the drones fly at 20 m/s
in wind that peaks at 17 to 38 m/s. This table compares labels computed under
its conditions at t = 0, 60, 360, 500 and 660 s, with the drones at their home
stations, with two references:

| Labels from | Differ from six separate solves, same grid and scheme | Wrong against six WENO5 solves on a grid 3 times finer |
|---|---|---|
| first order (used by `fleet_sim`), 2.5 ms | 0.5 to 1.0 % | 4.4 to 5.6 % |
| WENO5 (`AccuracyLevel::VeryHigh`), 6.5 ms | 0.2 % | 0.1 to 0.2 % |

The labels follow the solver's arrival times closely; the error of the
first-order scheme is in the arrival times themselves, and six separate
first-order solves are no better (4.7 to 6.0 % wrong). Where the first-order
labels are wrong, the chosen drone arrives 16 to 32 s after the best one in the
median, and much later in a few cells. With WENO5 the median is about 1 s and,
except in 0.05 % of the cells at the edge of a drone's reach, the largest delay
is 10 s. Use WENO5 when the choice of the drone matters more than 4 ms.
