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
/// solver uses.
struct SolveOptions {
    /// Spatial and temporal scheme. VeryHigh (and High) select WENO5 with
    /// TVD-RK3; Low selects first-order upwind with forward Euler. Air3D and
    /// the 4D solver always use WENO5 with TVD-RK3.
    AccuracyLevel accuracy = AccuracyLevel::Low;

    /// Reserved. Each solver uses the Lax-Friedrichs variant documented in
    /// docs/solvers.md, whatever this is set to.
    DissipationType dissipation = DissipationType::Global;

    /// Arithmetic precision on the GPU (Air3D, 4D and drifter solvers).
    /// FP32 is 20 to 30 times faster than FP64 on consumer GPUs.
    Precision precision = Precision::FP64;

    /// CFL number: dt = factorCFL / (sum over dimensions of max |dH/dp_i| / dx_i).
    double factorCFL = 0.75;

    /// Horizon: the solver integrates from time 0 to tMax.
    double tMax = 1.0;

    /// Record, for every cell, the first time V becomes <= 0 (SolveResult::ttr).
    /// Labels do not need it: they are the same without.
    bool computeTTR = true;

    /// Keep V non-increasing over time, V <- min(V_new, V_old) after each
    /// step. With it the result is the backward reachable tube (all states
    /// that reach the target at any time up to tMax); without it, the
    /// backward reachable set at exactly tMax.
    bool restrictUpdate = true;

    /// Print the grid size and step progress to stdout.
    bool verbose = false;

    /// Optional per-cell obstacle term, applied after each step as
    /// V <- max(V, obstacle_sdf). Pass the negated signed distance to the
    /// obstacle (positive inside it) to keep states inside the obstacle out of
    /// the reachable set. Empty means unused; otherwise the length must equal
    /// grid.total_points.
    std::vector<double> obstacle_sdf;

    /// Optional per-cell target term, applied after each step as
    /// V <- min(V, target_sdf). Together with obstacle_sdf this gives the
    /// reach-avoid value function min(target_sdf, max(V, obstacle_sdf)).
    std::vector<double> target_sdf;

    /// Value clamp for the 4D pursuit-evasion solver, applied after each RK3
    /// stage as a guard against runaway values far from the front. The
    /// default suits domains a few units across; widen it for larger domains
    /// where V legitimately exceeds +-50.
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

/// Output of one solve.
struct SolveResult {
    /// Time-to-reach per cell: the first time V <= 0 there, +inf if never
    /// within tMax. Filled when SolveOptions::computeTTR is set.
    ArrayND ttr;
    /// Value function at the final time; the reachable set is {V <= 0}.
    ArrayND final_data;
    /// Time actually reached (equals tMax unless the solve stopped early).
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
