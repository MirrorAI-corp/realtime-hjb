// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Mirror AI, Corp.

#pragma once

/// Single include for the library: grid and array types, solve options,
/// initial-value shapes, queries at continuous states, .npy output, the GPU
/// solvers, and systems written as formulas.

#include "core/types.hpp"
#include "core/grid.hpp"
#include "core/array_nd.hpp"
#include "obstacles.hpp"
#include "options.hpp"
#include "error.hpp"
#include "query.hpp"
#include "expr.hpp"
#include "model.hpp"
#include "problem.hpp"
#include "solver.hpp"
#include "reduction.hpp"
#include "filter.hpp"
#include "audit.hpp"
#include "level_set/shapes.hpp"
#include "io/npy_writer.hpp"
#include "solver_gpu.hpp"
#include "solver_gpu_3d.hpp"
#include "solver_gpu_4d.hpp"
#include "solver_gpu_drifter.hpp"
#include <hjb/version.hpp>
