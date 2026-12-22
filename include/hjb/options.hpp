// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Mirror AI, Corp.

#pragma once

#include "core/types.hpp"
#include "core/array_nd.hpp"

#include <cstdint>
#include <vector>

namespace hjb {

/// Label value for cells that no agent reaches (see SolveOptions::initial_labels).
constexpr std::uint16_t kVoronoiLabelInvalid = 0xFFFF;

/// Options for one solve. Every solver reads tMax, factorCFL, computeTTR and
/// restrictUpdate; docs/solvers.md lists which of the other fields each
/// solver uses. Values a solver cannot use throw std::invalid_argument, see
/// error.hpp.
///
/// The defaults are the first-order scheme in double precision. For most uses
/// VeryHigh with FP32 is the better pair: it is about as fast and far more
/// accurate.
struct SolveOptions {
    /// Spatial and temporal scheme of the holonomic and drifter solvers. The
    /// other solvers always use WENO5 with TVD-RK3.
    ///
    /// The default, Low, is first-order upwind with forward Euler. It makes the
    /// reachable set too small and the times to reach too long: on 2D problems
    /// with a known solution it leaves out 13 to 19 % of the reachable cells on
    /// a 51 x 51 grid, 6 to 9 % at 101 x 101 and 3 to 4 % at 200 x 200. VeryHigh
    /// (and High) select WENO5 with TVD-RK3, which leaves out less than 1 % at
    /// all three sizes. Medium is second-order ENO in the holonomic solver and
    /// the same as Low in the drifter solver.
    AccuracyLevel accuracy = AccuracyLevel::Low;

    /// Reserved, has no effect. docs/solvers.md gives the numerical flux of each
    /// solver.
    DissipationType dissipation = DissipationType::Global;

    /// Arithmetic precision on the GPU (Air3D, 4D and drifter solvers; the
    /// holonomic and double-integrator solvers always use FP64). With WENO5, FP32
    /// is 15 to 30 times faster than the default, FP64, on consumer GPUs.
    Precision precision = Precision::FP64;

    /// CFL number: dt = factorCFL / (sum over dimensions of max |dH/dp_i| / dx_i).
    /// Must be in (0, 1].
    double factorCFL = 0.75;

    /// Horizon: the solver integrates from time 0 to tMax. Must be finite and
    /// not negative, and need no more than 1e8 time steps.
    double tMax = 1.0;

    /// Record, for every cell, the first time V becomes <= 0 (SolveResult::ttr).
    /// If false, SolveResult::ttr is empty. Labels are the same either way.
    bool computeTTR = true;

    /// Keep V non-increasing over time, V <- min(V_new, V_old) after each
    /// step. With it the result is the backward reachable tube (all states
    /// that reach the target at any time up to tMax); without it, the
    /// backward reachable set at exactly tMax.
    bool restrictUpdate = true;

    /// Print the grid size and the number of time steps to stdout (Air3D and 4D
    /// solvers; the 4D solver also reports every 50th step).
    bool verbose = false;

    /// Optional per-cell obstacle term, V <- max(V, obstacle_sdf). Pass the
    /// negated signed distance to the obstacle (positive inside it) to keep
    /// states inside the obstacle out of the reachable set. It is applied to
    /// initial_data, to the starting values of the time-to-reach and after every
    /// time step.
    ///
    /// Pass a signed distance in the units of initial_data if you have one. If
    /// obstacle_sdf is much steeper or flatter than initial_data where it crosses
    /// zero, as a mask or a cost map is, the solve uses only its sign: it takes the
    /// signed distance to the same cells instead. On the host the comparison costs
    /// 0.7 ms on a 200 x 200 grid and 9 ms on 101^3, with the distance 1.1 and 53 ms.
    /// final_data is still at least obstacle_sdf.
    ///
    /// Empty means unused; otherwise the length must equal grid.total_points.
    /// -infinity is allowed where there is no obstacle; NaN and +infinity are
    /// not, and neither is a term that is positive everywhere. The 4D solver
    /// rejects this option and takes wall_mask instead.
    ///
    /// A cell with obstacle_sdf > 0 is never in the set {V <= 0}. Where that set
    /// is the unsafe one, as in Air3D, this reports the cell as safe. See
    /// "Obstacles and reach-avoid" in docs/concepts.md. Make obstacles at least
    /// 4 cells thick and use BoundaryType::ExtrapolateClamped with them.
    std::vector<double> obstacle_sdf;

    /// Optional per-cell target term, V <- min(V, target_sdf), applied at the
    /// same times and before the obstacle term. The two together constrain V to
    /// max(obstacle_sdf, min(target_sdf, V)), the reach-avoid value function:
    /// where a target and an obstacle overlap, the obstacle wins. The same rules
    /// for length and values apply, with +infinity where there is no target.
    std::vector<double> target_sdf;

    /// Value clamp for the 4D pursuit-evasion solver, applied after each RK3
    /// stage as a guard against runaway values far from the front. It needs no
    /// tuning: where it would cut into the range of initial_data, the solver
    /// widens it. It does not apply to states masked by wall_mask.
    /// value_clip_lo must be less than value_clip_hi.
    double value_clip_lo = -50.0;
    double value_clip_hi = 50.0;

    /// Optional agent labels for capture-basin (Voronoi) partitioning, drifter
    /// solver only. One solve from the union of all agents' initial sets then
    /// returns which agent each cell belongs to (SolveResult::labels). Empty
    /// disables labelling; otherwise one entry per grid cell:
    /// - every cell with initial_data <= 0: the id of the agent it belongs to;
    /// - every other cell: kVoronoiLabelInvalid.
    ///
    /// The partition follows the time-to-reach, so its direction matters. With
    /// the flow w as given, agent k gets the cells from which a vehicle reaches
    /// k's set first. For "which agent gets here first", starting from the
    /// agents' positions, pass the negated flow (-w), as examples/wildfire
    /// does. In wind the two partitions are very different.
    ///
    /// All agents share the solve's a_max and b_max. Each agent's set must
    /// contain at least one grid point, so make it a disk with a radius of at
    /// least 0.71 of the grid spacing (0.71 is half the diagonal of a cell).
    ///
    /// Throws std::invalid_argument for a wrong length, for a cell with
    /// initial_data <= 0 without a label (put a target that belongs to no agent
    /// into target_sdf), and for an agent whose cells all have
    /// initial_data > 0. The solver cannot notice an agent that owns no cell at
    /// all.
    std::vector<std::uint16_t> initial_labels;
};

/// Output of one solve. hjb/query.hpp reads the fields at a continuous state.
struct SolveResult {
    /// Time-to-reach per cell: the first time V <= 0 there, +inf if never
    /// within tMax. Empty unless SolveOptions::computeTTR is set.
    ArrayND ttr;
    /// Value function at the final time; the reachable set is {V <= 0}. Always
    /// finite: a solve that would return NaN or infinity throws SolveError.
    ArrayND final_data;
    /// Equal to SolveOptions::tMax. A solve covers the whole horizon or throws.
    double final_time = 0.0;
    /// Agent label per cell (drifter solver with initial_labels only): the
    /// agent whose initial set the optimal trajectory from the cell ends in,
    /// which is the agent with the shortest time-to-reach (for a_max >= b_max).
    /// Close to the border between two agents, where both need nearly the same
    /// time, either may be returned.
    ///
    /// kVoronoiLabelInvalid where no agent is reached: the cell is not reached
    /// within tMax (ttr is +inf), or is reached from something else than an
    /// agent's set (ttr is finite). That can be a target_sdf without a label,
    /// linear extrapolation at the edge of the grid (see BoundaryType), or a
    /// front that seeped through an obstacle a few cells thick.
    std::vector<std::uint16_t> labels;
};

} // namespace hjb
