// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Mirror AI, Corp.

// Grid, shapes, .npy output and argument checks. No GPU needed.

#include "harness.hpp"

using namespace test;

HJB_TEST(grid_indexing_and_spacing) {
    hjb::Grid g = hjb::Grid::create(3, {-1, -2, 0}, {1, 2, 2 * M_PI}, {11, 21, 16}, {E, E, P});
    CHECK(g.total_points == 11 * 21 * 16, "%d points", g.total_points);
    int idx[hjb::kMaxDim], mismatches = 0;
    for (int f = 0; f < g.total_points; ++f) {
        g.unflatIndex(f, idx);
        mismatches += g.flatIndex(idx) != f;
    }
    CHECK(mismatches == 0, "%d flat indices do not survive a round trip", mismatches);
    CHECK(std::fabs(g.coord(0, 10) - 1.0) < 1e-12, "non-periodic axis ends at max: %g", g.coord(0, 10));
    CHECK(std::fabs(g.dx[2] - 2 * M_PI / 16) < 1e-12, "periodic spacing is span / N: %g", g.dx[2]);
}

HJB_TEST(grid_rejects_invalid_arguments) {
    auto make = [](int dim, double lo, double hi, int n) {
        return [=] { hjb::Grid::create(dim, {lo, lo, lo, lo}, {hi, hi, hi, hi}, {n, n, n, n}, {E, E, E, E}); };
    };
    CHECK(throws<std::invalid_argument>(make(0, -1, 1, 11)), "dim 0");
    CHECK(throws<std::invalid_argument>(make(5, -1, 1, 11)), "dim 5");
    CHECK(throws<std::invalid_argument>(make(2, 1, -1, 11)), "min > max");
    CHECK(throws<std::invalid_argument>(make(2, -1, 1, 1)), "one point");
    CHECK(throws<std::invalid_argument>(make(4, -1, 1, 300)), "300^4 points");
    CHECK(throws<std::invalid_argument>(make(2, -1, INFINITY, 11)), "infinite domain");
}
