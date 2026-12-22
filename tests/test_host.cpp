// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Mirror AI, Corp.

// Grid, shapes, .npy output and argument checks. No GPU needed: this program
// makes no CUDA call.

#include "harness.hpp"

#include "../src/detail/validate.hpp"

#include <array>
#include <cfloat>
#include <climits>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <limits>
#include <random>

using namespace test;

namespace {

using State = std::array<double, hjb::kMaxDim>;
constexpr double kInf = std::numeric_limits<double>::infinity();
constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();

double uniform(double lo, double hi) {
    static std::mt19937 rng(20260101);
    return std::uniform_real_distribution<double>(lo, hi)(rng);
}

hjb::Grid line(double lo, double hi, int n, hjb::BoundaryType b = E) {
    return hjb::Grid::create(1, {lo}, {hi}, {n}, {b});
}

/// Array with fn(coordinates) at every grid point.
template <typename Fn>
hjb::ArrayND sample(const hjb::Grid& g, Fn&& fn) {
    hjb::ArrayND a(g);
    forEachPoint(g, [&](int i, const double* x) { a[i] = fn(x); });
    return a;
}

} // namespace

// ---- grid and array ----------------------------------------------------------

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

HJB_TEST(grid_xs_holds_the_coordinates) {
    for (int dim = 1; dim <= hjb::kMaxDim; ++dim) {
        hjb::Grid g = hjb::Grid::create(dim, {-1, 0.3, 2, -7}, {1, 1.1, 2.5, 9}, {5, 2, 7, 3}, {E, P, C, E});
        int idx[hjb::kMaxDim], wrong = 0;
        bool sizes = int(g.xs.size()) == dim;
        for (int d = 0; d < dim && sizes; ++d) sizes = int(g.xs[d].size()) == g.total_points;
        for (int f = 0; f < g.total_points && sizes; ++f) {
            g.unflatIndex(f, idx);
            for (int d = 0; d < dim; ++d) wrong += g.xs[d][f] != g.coord(d, idx[d]);
        }
        CHECK(sizes && wrong == 0, "%dD: %d entries of xs differ from coord()", dim, wrong);
    }
}

HJB_TEST(grid_rejects_invalid_arguments) {
    auto make = [](int dim, double lo, double hi, int n, hjb::BoundaryType b = E) {
        return [=] { hjb::Grid::create(dim, {lo, lo, lo, lo}, {hi, hi, hi, hi}, {n, n, n, n}, {b, b, b, b}); };
    };
    CHECK(throws<std::invalid_argument>(make(0, -1, 1, 11)), "dim 0");
    CHECK(throws<std::invalid_argument>(make(5, -1, 1, 11)), "dim 5");
    CHECK(throws<std::invalid_argument>(make(2, 1, -1, 11)), "min > max");
    CHECK(throws<std::invalid_argument>(make(2, -1, 1, 1)), "one point");
    CHECK(throws<std::invalid_argument>(make(4, -1, 1, 300)), "300^4 points");
    CHECK(throws<std::invalid_argument>(make(2, -1, INFINITY, 11)), "infinite domain");
    // Near 1e6 doubles are 1.2e-10 apart, so 11 points do not fit into 1e-9.
    CHECK(rejects(make(1, 1e6, 1e6 + 1e-9, 11), "distinct"), "points closer than the double spacing");
    CHECK(rejects(make(1, 1e6, 1e6 + 1e-9, 11, P), "distinct"), "the same on a periodic dimension");
    CHECK(rejects(make(1, 0, DBL_TRUE_MIN, 11), "distinct"), "spacing that underflows to zero");
    CHECK(rejects(make(1, 0, DBL_MAX, 4), "finite"), "last point that overflows");
}

// Programs may include the headers without the library's compile definitions,
// so the layout must not depend on HJB_USE_CUDA (this file is compiled with it).
static_assert(sizeof(hjb::ArrayND) == sizeof(std::vector<double>), "ArrayND holds host data only");

HJB_TEST(array_resize_fill_copy) {
    hjb::ArrayND a(3), b;
    a.fill(2.0);
    a.resize(5, 7.0);
    b.copyFrom(a);
    b[0] = -1.0;
    CHECK(a.size() == 5 && a[0] == 2.0 && a[4] == 7.0, "resize keeps old entries and sets the value of new ones");
    CHECK(b.size() == 5 && b[0] == -1.0 && b[4] == 7.0, "copyFrom makes an independent copy");
}

// ---- shapes ------------------------------------------------------------------

HJB_TEST(shapes_match_the_distance_formulas) {
    hjb::Grid g = hjb::Grid::create(3, {-2, -1, 0}, {2, 3, 1}, {17, 13, 5}, {E, C, E});
    hjb::ArrayND ball = hjb::shapeSphere(g, {0.3, 1.1, 0.4}, 0.7);
    hjb::ArrayND tube = hjb::shapeCylinder(g, {false, false, true}, {0.3, 1.1, 1e9}, 0.7);
    hjb::ArrayND box = hjb::shapeRectangle(g, {-1, 0, 0.2}, {1, 0.5, kInf});
    double e_ball = 0, e_tube = 0, e_box = 0;
    forEachPoint(g, [&](int i, const double* x) {
        const double r2 = (x[0] - 0.3) * (x[0] - 0.3) + (x[1] - 1.1) * (x[1] - 1.1);
        e_ball = std::fmax(e_ball, std::fabs(ball[i] - (std::sqrt(r2 + (x[2] - 0.4) * (x[2] - 0.4)) - 0.7)));
        e_tube = std::fmax(e_tube, std::fabs(tube[i] - (std::sqrt(r2) - 0.7)));
        const double exact = std::fmax(std::fmax(std::fabs(x[0]) - 1, std::fabs(x[1] - 0.25) - 0.25), 0.2 - x[2]);
        e_box = std::fmax(e_box, std::fabs(box[i] - exact));
    });
    CHECK(e_ball < 1e-14, "ball: largest error %.1e", e_ball);
    CHECK(e_tube < 1e-14, "cylinder: largest error %.1e", e_tube);
    CHECK(e_box < 1e-14, "box open towards +infinity: largest error %.1e", e_box);
}

// On a periodic dimension the distance is the one to the nearest image.
HJB_TEST(shapes_wrap_periodic_dimensions) {
    hjb::Grid psi = line(0, 2 * M_PI, 64, P);
    hjb::ArrayND arc = hjb::shapeSphere(psi, {0.0}, 0.5);
    // |psi| <= 0.5 with spacing 2 pi / 64 = 0.0982 holds for 5 points on each side of 0.
    CHECK(cellsInside(arc) == 11, "arc across the seam: %d of 64 points inside, exact 11", cellsInside(arc));
    CHECK(near(arc[63], psi.dx[0] - 0.5, 1e-12), "V one point below 2 pi: %.4f, exact %.4f", arc[63], psi.dx[0] - 0.5);

    hjb::Grid g = hjb::Grid::create(3, {-1, 0, -3}, {1, 1, -1}, {9, 20, 16}, {E, P, P});
    double e_ball = 0, e_box = 0;
    for (int k = 0; k < 20; ++k) {
        // Centres up to several periods away are the same set.
        const State c{uniform(-1, 1), uniform(-3, 3), uniform(-9, 9)};
        const State half{uniform(0.1, 1), uniform(0.05, 0.45), uniform(0.1, 0.9)};
        hjb::ArrayND ball = hjb::shapeSphere(g, c, 0.4);
        hjb::ArrayND box = hjb::shapeRectangle(g, {c[0] - half[0], c[1] - half[1], c[2] - half[2]},
                                               {c[0] + half[0], c[1] + half[1], c[2] + half[2]});
        forEachPoint(g, [&](int i, const double* x) {
            // Exact: the smallest distance over a range of images.
            const double period[3] = {1e6, 1, 2};
            double sq = 0, face = -kInf;
            for (int d = 0; d < 3; ++d) {
                double best = kInf;
                for (int image = -12; image <= 12; ++image)
                    best = std::fmin(best, std::fabs(x[d] - c[d] + image * period[d]));
                sq += best * best;
                face = std::fmax(face, best - half[d]);
            }
            e_ball = std::fmax(e_ball, std::fabs(ball[i] - (std::sqrt(sq) - 0.4)));
            e_box = std::fmax(e_box, std::fabs(box[i] - face));
        });
    }
    CHECK(e_ball < 1e-13, "ball against the nearest of 25 images: largest error %.1e", e_ball);
    CHECK(e_box < 1e-13, "box against the nearest of 25 images: largest error %.1e", e_box);
}

// A box that covers a whole period has no face in that dimension.
HJB_TEST(shape_rectangle_over_a_full_period) {
    hjb::Grid g = hjb::Grid::create(2, {-1, 0}, {1, 2 * M_PI}, {21, 12}, {E, P});
    hjb::ArrayND full = hjb::shapeRectangle(g, {-0.5, 0}, {0.5, 2 * M_PI});
    hjb::ArrayND open = hjb::shapeRectangle(g, {-0.5, -kInf}, {0.5, 1.0});
    hjb::ArrayND empty = hjb::shapeRectangle(g, {-0.5, 2.0}, {0.5, 1.0});
    double err = 0, lowest = kInf;
    forEachPoint(g, [&](int i, const double* x) {
        const double exact = std::fabs(x[0]) - 0.5;
        err = std::fmax(err, std::fmax(std::fabs(full[i] - exact), std::fabs(open[i] - exact)));
        lowest = std::fmin(lowest, empty[i]);
    });
    CHECK(err < 1e-14, "V = |x| - 0.5 for every heading: largest error %.1e", err);
    CHECK(lowest > 0, "lower > upper is the empty set: smallest V %.3f", lowest);
}

HJB_TEST(shapes_reject_nan) {
    hjb::Grid g = square(5);
    CHECK(rejects([&] { hjb::shapeSphere(g, {0, kNaN}, 0.5); }, "center"), "NaN centre");
    CHECK(rejects([&] { hjb::shapeSphere(g, {kInf, 0}, 0.5); }, "center"), "infinite centre");
    CHECK(rejects([&] { hjb::shapeSphere(g, {0, 0}, kNaN); }, "radius"), "NaN radius");
    CHECK(rejects([&] { hjb::shapeRectangle(g, {0, kNaN}, {1, 1}); }, "corner"), "NaN lower corner");
    CHECK(rejects([&] { hjb::shapeRectangle(g, {0, 0}, {kNaN, 1}); }, "corner"), "NaN upper corner");
    CHECK(rejects([&] { hjb::shapeRectangle(g, {kInf, 0}, {kInf, 1}); }, "corner"), "box that starts at +infinity");
    CHECK(!throws<std::exception>([&] { hjb::shapeCylinder(g, {false, true}, {0, kNaN}, 0.5); }),
          "the centre is not read in an ignored dimension");
}

// ---- .npy output -------------------------------------------------------------

HJB_TEST(npy_file_contents) {
    const auto path = std::filesystem::temp_directory_path() /
                      ("hjb_test_host_" + std::to_string(std::random_device{}()) + ".npy");
    auto written = [&](const std::vector<double>& data, const std::vector<int>& shape, const std::string& header) {
        hjb::writeNpy(path.string(), data.data(), shape);
        std::ifstream f(path, std::ios::binary);
        const std::string s((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
        if (s.size() < 10 || s.compare(0, 8, std::string("\x93NUMPY\x01\x00", 8)) != 0) return false;
        const std::size_t start = 10 + (unsigned char)s[8] + 256 * (unsigned char)s[9];
        return start % 64 == 0 && s[start - 1] == '\n' && s.compare(10, header.size(), header) == 0 &&
               s.size() == start + 8 * data.size() &&
               (data.empty() || std::memcmp(s.data() + start, data.data(), 8 * data.size()) == 0);
    };
    const std::string type = "{'descr': '<f8', 'fortran_order': False, 'shape': ";
    CHECK(written({1, -2.5, kInf, 4, 5, 6}, {2, 3}, type + "(2, 3), }"), "2 x 3 array");
    CHECK(written({1, 2}, {2}, type + "(2, ), }"), "1D array");
    CHECK(written({}, {0, 4}, type + "(0, 4), }"), "empty array");
    std::filesystem::remove(path);
}

HJB_TEST(npy_reports_failures) {
    const std::vector<double> v(65536, 1.0);
    if (std::ifstream("/dev/full")) {
        // Every write to /dev/full fails with "no space left on device". A small
        // array fits into the stream buffer, so the error appears only on flush.
        CHECK(throws<std::runtime_error>([&] { hjb::writeNpy("/dev/full", v.data(), {8}); }), "full disk, 8 values");
        CHECK(throws<std::runtime_error>([&] { hjb::writeNpy("/dev/full", v.data(), {65536}); }),
              "full disk, 65536 values");
    }
    CHECK(throws<std::runtime_error>([&] { hjb::writeNpy("/nonexistent/x.npy", v.data(), {8}); }), "no such directory");
    // The products are 2^64 (0 in 64 bits), 2^61 (2^64 bytes) and 2^60 (more than a stream can take).
    CHECK(rejects([&] { hjb::writeNpy("/dev/null", v.data(), {65536, 65536, 65536, 65536}); }, "large"), "2^64 values");
    CHECK(rejects([&] { hjb::writeNpy("/dev/null", v.data(), {1 << 30, 1 << 30, 2}); }, "large"), "2^61 values");
    CHECK(rejects([&] { hjb::writeNpy("/dev/null", v.data(), {1 << 30, 1 << 30}); }, "large"), "2^60 values");
    CHECK(rejects([&] { hjb::writeNpy("/dev/null", v.data(), {2, -1}); }, "negative"), "negative dimension");
    CHECK(rejects([&] { hjb::writeNpy("/dev/null", nullptr, {2, 1}); }, "null"), "null data");
}

// ---- argument checks of the solvers ------------------------------------------

using hjb::detail::Validator;

namespace {

/// A valid 2D problem on 11 x 11 points, to be spoiled one argument at a time.
struct Problem {
    hjb::Grid grid = square(11);
    hjb::ArrayND v0 = hjb::shapeSphere(grid, {0, 0}, 0.3);
    hjb::SolveOptions opts;
    bool single = false;
    bool constraints = true;

    void check() const { Validator("solveX", grid, single).problem(2, v0, opts, constraints); }
    bool rejected(const std::string& message) const { return rejects([&] { check(); }, "solveX: " + message); }
    bool accepted() const { return !throws<std::exception>([&] { check(); }); }
};

template <typename Fn>
Problem with(Fn&& change) {
    Problem p;
    change(p);
    return p;
}

} // namespace

HJB_TEST(validator_grid) {
    CHECK(Problem().accepted(), "a valid problem");
    CHECK(with([](Problem& p) { p.grid = line(-1, 1, 11); }).rejected("needs a 2D grid, got 1D"), "1D grid");
    const std::string hint = "the grid is not valid; build it with Grid::create";
    CHECK(with([](Problem& p) { p.grid.N[1] = 1; }).rejected(hint), "one point");
    CHECK(with([](Problem& p) { p.grid.N[1] = -11; }).rejected(hint), "negative N");
    CHECK(with([](Problem& p) { p.grid.N[1] = 12; }).rejected(hint), "N does not match total_points");
    CHECK(with([](Problem& p) { p.grid.dx[0] = 0; }).rejected(hint), "no spacing");
    CHECK(with([](Problem& p) { p.grid.dx[0] = kNaN; }).rejected(hint), "NaN spacing");
    CHECK(with([](Problem& p) { p.grid.min[0] = -kInf; }).rejected(hint), "infinite lower bound");
    // Close to 2^31 points the kernels' int indices would overflow. Only the
    // header of such a grid is made here, not its coordinates.
    hjb::Grid huge;
    huge.dim = 1;
    huge.N[0] = huge.total_points = INT_MAX - 100;
    huge.dx[0] = 1;
    CHECK(rejects([&] { Validator("solveX", huge, false).problem(1, hjb::ArrayND(), {}); }, "too many points"),
          "2^31 - 101 points");
}

HJB_TEST(validator_initial_data) {
    CHECK(with([](Problem& p) { p.v0.resize(120); }).rejected("initial_data has 120 entries, expected 121"), "too short");
    CHECK(with([](Problem& p) { p.v0.resize(122); }).rejected("initial_data has 122 entries, expected 121"), "too long");
    CHECK(with([](Problem& p) { p.v0[7] = kNaN; }).rejected("initial_data[7] = "), "NaN");
    CHECK(with([](Problem& p) { p.v0[120] = kInf; }).rejected("initial_data[120] = inf is not finite"), "+infinity");
    CHECK(with([](Problem& p) { p.v0[0] = -kInf; }).rejected("initial_data[0] = -inf is not finite"), "-infinity");
    CHECK(with([](Problem& p) { p.v0[3] = 1e39; }).accepted(), "1e39 in double precision");
    CHECK(with([](Problem& p) { p.v0[3] = 1e39; p.single = true; })
              .rejected("initial_data[3] = 1e+39 is not finite in single precision"), "1e39 in single precision");
    CHECK(with([](Problem& p) { p.v0[3] = FLT_MAX; p.single = true; }).accepted(), "the largest float");
}

HJB_TEST(validator_horizon_and_cfl) {
    for (double t : {-1.0, kNaN, kInf})
        CHECK(with([&](Problem& p) { p.opts.tMax = t; }).rejected("tMax must be finite and not negative"), "tMax = %g", t);
    CHECK(with([](Problem& p) { p.opts.tMax = 0; }).accepted(), "tMax = 0 returns V0");
    for (double c : {0.0, -0.5, 1.001, kNaN, kInf})
        CHECK(with([&](Problem& p) { p.opts.factorCFL = c; }).rejected("factorCFL must be in (0, 1]"), "factorCFL = %g", c);
    CHECK(with([](Problem& p) { p.opts.factorCFL = 1; }).accepted(), "factorCFL = 1");
}

// The constraints may be infinite where they never take effect: -inf means "no
// obstacle here", +inf "no target here". The other infinity and NaN would act.
HJB_TEST(validator_obstacle_and_target) {
    for (bool obstacle : {true, false}) {
        const char* name = obstacle ? "obstacle_sdf" : "target_sdf";
        const double unused = obstacle ? -kInf : kInf;
        auto entry = [&](double value, bool single = false, std::size_t size = 121) {
            return with([&](Problem& p) {
                std::vector<double>& v = obstacle ? p.opts.obstacle_sdf : p.opts.target_sdf;
                v.assign(size, unused);
                v.back() = value;
                p.single = single;
            });
        };
        const std::string at = std::string(name) + "[120] = ";
        CHECK(entry(0.5).accepted(), "%s: %g with one finite entry", name, unused);
        CHECK(entry(unused).accepted(), "%s: %g everywhere", name, unused);
        CHECK(entry(-unused).rejected(at), "%s: %g", name, -unused);
        CHECK(entry(kNaN).rejected(at), "%s: NaN", name);
        CHECK(entry(0.5, false, 120).rejected(std::string(name) + " has 120 entries, the grid has 121 points"),
              "%s: too short", name);
        CHECK(entry(0.5, false, 1).rejected(std::string(name) + " has 1 entries"), "%s: one entry", name);
        const double large = obstacle ? 1e39 : -1e39;   // infinite as a float
        CHECK(entry(large).accepted() && entry(large, true).rejected(at), "%s: %g only in double precision", name, large);
        CHECK(entry(-large, true).accepted(), "%s: %g has no effect, so it is allowed in single precision", name, -large);
        CHECK(with([&](Problem& p) { p = entry(0.5); p.constraints = false; })
                  .rejected("obstacle_sdf and target_sdf are not supported by this solver"),
              "%s: solver without constraints", name);
    }
}

HJB_TEST(validator_speeds_and_fields) {
    const hjb::Grid g = square(11);
    const Validator fp64("solveX", g, false), fp32("solveX", g, true);
    for (double v : {-1.0, kNaN, kInf})
        CHECK(rejects([&] { fp64.speed("a_max", v); }, "solveX: a_max must be finite and not negative"), "speed %g", v);
    CHECK(!throws<std::exception>([&] { fp64.speed("a_max", 0); fp64.speed("a_max", 1e39); }), "speeds 0 and 1e39");
    CHECK(rejects([&] { fp32.speed("a_max", 1e39); }, "a_max"), "speed 1e39 in single precision");
    const double flow[3] = {1, -1e39, kNaN};
    CHECK(!throws<std::exception>([&] { fp64.field("flow_x", flow, 2, 2); }), "finite field");
    CHECK(rejects([&] { fp64.field("flow_x", flow, 3, 3); }, "flow_x[2] = "), "NaN in a field");
    CHECK(rejects([&] { fp32.field("flow_x", flow, 2, 2); }, "flow_x[1] = -1e+39 is not finite in single"),
          "float overflow in a field");
    CHECK(rejects([&] { fp64.field("flow_x", flow, 2, 121); }, "flow_x has 2 entries, expected 121"), "short field");
}

HJB_TEST(validator_time_step) {
    const hjb::Grid g = square(11);
    const Validator check("solveX", g, false);
    hjb::SolveOptions o;
    o.factorCFL = 0.5;
    o.tMax = 2;
    CHECK(check.timeStep(o, 10) == 0.05, "factorCFL / wavespeed = %g", check.timeStep(o, 10));
    CHECK(check.timeStep(o, 0) == 2, "nothing moves: one step of tMax");
    // 1e8 steps are allowed: 2 / (0.5 / 2.5e7).
    CHECK(check.timeStep(o, 2.49e7) > 0, "just under 1e8 steps");
    CHECK(rejects([&] { check.timeStep(o, 2.51e7); }, "time steps"), "just over 1e8 steps");
    CHECK(rejects([&] { check.timeStep(o, kInf); }, "time steps"), "infinite wave speed");
}
