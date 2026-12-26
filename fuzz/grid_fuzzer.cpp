// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Mirror AI, Corp.

// libFuzzer target for the host-side code: grid construction and indexing,
// the level-set shapes, queries at continuous states, the .npy writer, the
// distance to obstacles and the solvers' argument checks. Invalid input must be rejected with the documented
// exception; valid input must give consistent results.

#include "detail/validate.hpp"
#include "hjb/core/array_nd.hpp"
#include "hjb/core/grid.hpp"
#include "hjb/io/npy_writer.hpp"
#include "hjb/level_set/shapes.hpp"
#include "hjb/options.hpp"
#include "hjb/query.hpp"

#include <fuzzer/FuzzedDataProvider.h>

#include <algorithm>
#include <array>
#include <cfloat>
#include <climits>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>

namespace {

using hjb::kMaxDim;
using State = std::array<double, kMaxDim>;

void require(bool ok) {
    if (!ok) __builtin_trap();
}

// Grids above this size are valid but only cost time, so they are skipped.
constexpr long long kMaxFuzzPoints = 1 << 15;

/// Any double, but often one of the values that matter to the checks.
double anyDouble(FuzzedDataProvider& in) {
    const double special[] = {0.0, -0.0, 1.0, -1.0, 0.5, 1e39, -1e39, FLT_MAX, DBL_MAX, -DBL_MAX, DBL_TRUE_MIN,
                              std::numeric_limits<double>::infinity(), -std::numeric_limits<double>::infinity(),
                              std::numeric_limits<double>::quiet_NaN()};
    return in.ConsumeBool() ? in.PickValueInArray(special) : in.ConsumeFloatingPoint<double>();
}

bool isFinite(const State& x, int dim) {
    return std::all_of(x.begin(), x.begin() + dim, [](double v) { return std::isfinite(v); });
}

void checkShapes(const hjb::Grid& g, const State& center, const State& upper, const std::array<bool, kMaxDim>& ignore,
                 double radius) {
    bool used_finite = std::isfinite(radius);
    for (int d = 0; d < g.dim; ++d) used_finite = used_finite && (ignore[d] || std::isfinite(center[d]));
    try {
        require(hjb::shapeCylinder(g, ignore, center, radius).size() == g.total_points);
        require(used_finite);
    } catch (const std::invalid_argument&) {
        require(!used_finite);
    }
    try {
        require(hjb::shapeSphere(g, center, radius).size() == g.total_points);
    } catch (const std::invalid_argument&) {
        require(!std::isfinite(radius) || !isFinite(center, g.dim));
    }
    try {
        require(hjb::shapeRectangle(g, center, upper).size() == g.total_points);
    } catch (const std::invalid_argument&) {
        require(!isFinite(center, g.dim) || !isFinite(upper, g.dim));
    }
}

void checkWriter(FuzzedDataProvider& in, const hjb::Grid& g, const hjb::ArrayND& field) {
    std::vector<int> shape(g.N.begin(), g.N.begin() + g.dim);
    hjb::writeNpy("/dev/null", field.data(), shape);

    // The writer must reject negative dimensions before touching the data.
    std::vector<int> bad = shape;
    bad[in.ConsumeIntegralInRange<int>(0, g.dim - 1)] = -in.ConsumeIntegralInRange<int>(1, INT_MAX);
    try {
        hjb::writeNpy("/dev/null", nullptr, bad);
        require(false);
    } catch (const std::invalid_argument&) {
    }
}

/// `field` is a random field with some infinite or NaN entries.
void checkQueries(FuzzedDataProvider& in, const hjb::Grid& g, const hjb::ArrayND& field) {
    double lowest = std::numeric_limits<double>::infinity(), highest = -lowest;
    double largest_finite = 0;
    for (double v : field.hostVec()) {
        if (std::isnan(v)) continue;
        lowest = std::min(lowest, v);
        highest = std::max(highest, v);
        if (std::isfinite(v)) largest_finite = std::max(largest_finite, std::fabs(v));
    }
    const double slack = 2e-5 * largest_finite;   // round-off, and the points valueAt leaves out

    // Every grid point belongs to the grid and gives back its own value, even
    // next to infinite or NaN entries, if the coordinates are precise enough.
    bool precise = true;
    for (int d = 0; d < g.dim; ++d)
        precise = precise && g.dx[d] > 1e-8 * std::max(std::fabs(g.min[d]), std::fabs(g.max[d]));
    int idx[kMaxDim];
    for (int k = 0; k < 4; ++k) {
        const int i = in.ConsumeIntegralInRange<int>(0, g.total_points - 1);
        g.unflatIndex(i, idx);
        State x{};
        for (int d = 0; d < g.dim; ++d) x[d] = g.coord(d, idx[d]);
        require(hjb::contains(g, x));
        if (precise && std::isfinite(field[i])) require(std::fabs(hjb::valueAt(g, field, x) - field[i]) <= slack);
    }
    for (int k = 0; k < 4; ++k) {
        State x{};
        for (int d = 0; d < g.dim; ++d)
            x[d] = in.ConsumeBool() ? anyDouble(in)
                                    : g.min[d] + in.ConsumeProbability<double>() * (g.max[d] - g.min[d]);
        const bool inside = hjb::contains(g, x);
        if (inside) require(isFinite(x, g.dim));
        bool has_value = false;
        try {
            const double v = hjb::valueAt(g, field, x);
            require(inside && !std::isnan(v));
            // An interpolated value stays between the extremes.
            require(std::isinf(v) || (v >= lowest - slack && v <= highest + slack));
            has_value = std::isfinite(v);
        } catch (const std::out_of_range&) {
            require(!inside);
        } catch (const std::invalid_argument&) {
            require(inside);
        }
        try {
            const State p = hjb::gradientAt(g, field, x);
            require(inside && has_value && isFinite(p, kMaxDim));
        } catch (const std::out_of_range&) {
            require(!inside);
        } catch (const std::invalid_argument&) {
            require(inside);
        }
    }
    hjb::Grid changed = g;
    changed.N[in.ConsumeIntegralInRange<int>(0, kMaxDim - 1)] = in.ConsumeIntegral<int>();
    changed.dim = in.ConsumeIntegralInRange<int>(-1, kMaxDim + 1);
    try {
        hjb::valueAt(changed, field, changed.min);
    } catch (const std::invalid_argument&) {
    } catch (const std::out_of_range&) {
    }
}

/// The distance must have the sign of the mask, on every valid grid.
void checkObstacleDistance(FuzzedDataProvider& in, const hjb::Grid& g) {
    std::vector<bool> blocked(g.total_points, in.ConsumeBool());
    for (int k = in.ConsumeIntegralInRange<int>(0, 8); k > 0; --k)
        blocked[in.ConsumeIntegralInRange<int>(0, g.total_points - 1)] = in.ConsumeBool();
    const bool any_free = std::count(blocked.begin(), blocked.end(), false) > 0;
    try {
        const hjb::ObstacleDistance distance = hjb::obstacleDistance(g, hjb::ObstacleMask(blocked));
        require(any_free && distance.fits(g) && distance.values().size() == blocked.size());
        for (std::size_t i = 0; i < blocked.size(); ++i)
            require(blocked[i] ? distance.values()[i] > 0 : distance.values()[i] < 0);
    } catch (const std::invalid_argument&) {
        require(!any_free);
    }
    hjb::Grid changed = g;
    changed.N[in.ConsumeIntegralInRange<int>(0, kMaxDim - 1)] = in.ConsumeIntegral<int>();
    changed.dim = in.ConsumeIntegralInRange<int>(-1, kMaxDim + 1);
    try {
        hjb::obstacleDistance(changed, hjb::ObstacleMask(blocked));
    } catch (const std::invalid_argument&) {
    }
}

/// Random arguments of a solve. The Validator must accept them exactly if they
/// pass the rules restated here.
void checkValidator(FuzzedDataProvider& in, hjb::Grid g, const hjb::ArrayND& field) {
    const bool single = in.ConsumeBool(), constraints_supported = in.ConsumeBool();
    const double limit = single ? double(FLT_MAX) : DBL_MAX;
    const std::size_t points = std::size_t(g.total_points);
    const int dim = in.ConsumeBool() ? g.dim : in.ConsumeIntegralInRange<int>(1, kMaxDim);

    hjb::ArrayND v0 = field;
    if (in.ConsumeBool()) v0.fill(anyDouble(in));
    if (in.ConsumeBool()) v0.resize(in.ConsumeIntegralInRange<int>(0, 2 * g.total_points));
    hjb::SolveOptions opts;
    opts.tMax = anyDouble(in);
    opts.factorCFL = in.ConsumeBool() ? 0.75 : anyDouble(in);
    std::vector<double> distance;
    for (std::vector<double>* v : {&distance, &opts.target_sdf}) {
        if (in.ConsumeBool()) continue;
        v->assign(in.ConsumeBool() ? points : in.ConsumeIntegralInRange<std::size_t>(0, 2 * points), in.ConsumeBool() ? 1.0 : -1.0);
        if (!v->empty()) (*v)[in.ConsumeIntegralInRange<std::size_t>(0, v->size() - 1)] = anyDouble(in);
    }

    std::vector<bool> blocked;
    if (in.ConsumeBool()) {
        opts.obstacles = hjb::ObstacleDistance(distance);
    } else {   // a mask with the sign of these values
        for (double v : distance) blocked.push_back(v > 0);
        opts.obstacles = hjb::ObstacleMask(blocked);
        distance.assign(blocked.size(), -1.0);
        for (std::size_t i = 0; i < blocked.size(); ++i) if (blocked[i]) distance[i] = 1.0;
    }

    bool valid = dim == g.dim && std::size_t(v0.size()) == points && opts.tMax >= 0 && opts.tMax <= DBL_MAX &&
                 opts.factorCFL > 0 && opts.factorCFL <= 1;
    if (in.ConsumeBool()) {
        const int d = in.ConsumeIntegralInRange<int>(0, g.dim - 1);
        switch (in.ConsumeIntegralInRange<int>(0, 3)) {
        case 0: g.N[d] = in.ConsumeIntegral<int>(); break;
        case 1: g.dx[d] = anyDouble(in); break;
        case 2: g.min[d] = anyDouble(in); break;
        case 3: g.total_points = in.ConsumeIntegral<int>(); break;
        }
        long long product = 1;
        for (int i = 0; i < g.dim; ++i) {
            valid = valid && g.N[i] >= 2 && g.dx[i] > 0 && g.dx[i] <= DBL_MAX && std::fabs(g.min[i]) <= DBL_MAX;
            product = valid && product <= INT_MAX ? product * g.N[i] : product;
        }
        valid = valid && product == (long long)points && g.total_points == int(points);
    }
    for (double v : v0.hostVec()) valid = valid && std::fabs(v) <= limit;
    for (double v : distance) valid = valid && v <= limit;     // -infinity: no obstacle here
    for (double v : opts.target_sdf) valid = valid && v >= -limit;      // +infinity: no target here
    valid = valid && (distance.empty() || *std::min_element(distance.begin(), distance.end()) <= 0);   // a free cell somewhere
    for (const std::vector<double>* v : {&distance, &opts.target_sdf})
        valid = valid && (v->empty() || (constraints_supported && v->size() == points));

    const hjb::detail::Validator check("fuzz", g, single);
    try {
        check.problem(dim, v0, opts, constraints_supported);
        require(valid);
    } catch (const std::invalid_argument&) {
        require(!valid);
    }

    const double speed = anyDouble(in);
    try {
        check.speed("speed", speed);
        require(speed >= 0 && speed <= limit);
    } catch (const std::invalid_argument&) {
        require(!(speed >= 0 && speed <= limit));
        return;
    }
    if (!valid) return;
    double wavespeed = 0;
    for (int d = 0; d < g.dim; ++d) wavespeed += speed / g.dx[d];
    try {
        const double dt = check.timeStep(opts, wavespeed);
        require(dt >= 0 && dt * hjb::detail::Validator::kMaxSteps >= opts.tMax);
        // The time loop takes steps of min(dt, remaining time).
        require(opts.tMax == 0 || std::min(dt, opts.tMax) * wavespeed <= 1.0 + 1e-9);
    } catch (const std::invalid_argument&) {
        require(wavespeed > 0 && opts.tMax > 0);
    }
}

}  // namespace

extern "C" int LLVMFuzzerTestOneInput(const std::uint8_t* data, std::size_t size) {
    FuzzedDataProvider in(data, size);

    const int dim = in.ConsumeIntegralInRange<int>(-1, kMaxDim + 2);
    State lo{}, hi{}, center{}, upper{};
    std::array<int, kMaxDim> n{};
    std::array<hjb::BoundaryType, kMaxDim> bdry{};
    std::array<bool, kMaxDim> ignore{};
    long double points = 1;
    for (int d = 0; d < kMaxDim; ++d) {
        lo[d] = anyDouble(in);
        hi[d] = in.ConsumeBool() ? lo[d] + in.ConsumeFloatingPointInRange<double>(0.0, 100.0)
                                 : in.ConsumeFloatingPoint<double>();
        n[d] = in.ConsumeBool() ? in.ConsumeIntegralInRange<int>(-2, dim > 4 ? 5 : 40)
                                : in.ConsumeIntegral<int>();
        bdry[d] = in.PickValueInArray({hjb::BoundaryType::Extrapolate, hjb::BoundaryType::Periodic,
                                       hjb::BoundaryType::ExtrapolateClamped});
        center[d] = anyDouble(in);
        upper[d] = anyDouble(in);
        ignore[d] = in.ConsumeBool();
        if (d < dim) points *= n[d];
    }
    const double radius = anyDouble(in);
    // Valid but large grids are skipped; grids over INT_MAX points must throw.
    if (points > kMaxFuzzPoints && points <= INT_MAX) return 0;

    hjb::Grid g;
    try {
        g = hjb::Grid::create(dim, lo, hi, n, bdry);
    } catch (const std::invalid_argument&) {
        return 0;
    }
    require(g.dim == dim && g.total_points >= 2 && g.total_points <= kMaxFuzzPoints);

    int idx[kMaxDim];
    for (int f = 0; f < g.total_points; f += 1 + g.total_points / 64) {
        g.unflatIndex(f, idx);
        for (int d = 0; d < dim; ++d) {
            require(idx[d] >= 0 && idx[d] < g.N[d]);
            require(dim > 4 ? g.xs.empty() : g.xs[d][f] == g.coord(d, idx[d]));
            if (idx[d] > 0) require(g.coord(d, idx[d]) > g.coord(d, idx[d] - 1));
        }
        require(g.flatIndex(idx) == f);
    }

    hjb::ArrayND field(g);
    for (int i = 0; i < g.total_points; ++i) field[i] = 0.1 * (i % 23) - 1.0;
    for (int k = in.ConsumeIntegralInRange<int>(0, 8); k > 0; --k)
        field[in.ConsumeIntegralInRange<int>(0, g.total_points - 1)] = anyDouble(in);

    checkShapes(g, center, upper, ignore, radius);
    checkWriter(in, g, field);
    checkQueries(in, g, field);
    checkObstacleDistance(in, g);
    checkValidator(in, g, field);
    return 0;
}
