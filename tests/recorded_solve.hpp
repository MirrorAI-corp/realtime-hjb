// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Mirror AI, Corp.

// For tests of the Solver alone: what it hands over to makeSolution(), instead of an answer.
// recorded_solve.cpp takes the place of the library's makeSolution().

#pragma once

#include "detail/solution_data.hpp"

namespace test {

const hjb::detail::SolutionData& recorded(const hjb::Solution& s);

} // namespace test
