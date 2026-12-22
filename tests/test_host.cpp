// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Mirror AI, Corp.

// Grid, shapes, .npy output, queries at continuous states and argument checks.
// No GPU needed: this program makes no CUDA call.

#include "harness.hpp"

#include "../src/detail/obstacle_height.hpp"
#include "../src/detail/validate.hpp"

#include <algorithm>
#include <array>
#include <cfloat>
#include <climits>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <limits>
#include <new>
#include <random>

using namespace test;

// Counts heap allocations, for the functions that promise to make none. Not
// inlined, because GCC then warns about free() on memory from operator new.
static long g_allocations = 0;
__attribute__((noinline)) void* operator new(std::size_t n) {
    ++g_allocations;
    if (void* p = std::malloc(n ? n : 1)) return p;
    throw std::bad_alloc();
}
__attribute__((noinline)) void operator delete(void* p) noexcept { std::free(p); }
__attribute__((noinline)) void operator delete(void* p, std::size_t) noexcept { std::free(p); }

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

// ---- queries at a continuous state -------------------------------------------

HJB_TEST(query_contains) {
    hjb::Grid g = hjb::Grid::create(2, {-1, 0}, {1, 2 * M_PI}, {21, 16}, {E, P});
    CHECK(hjb::contains(g, {-1, 0}) && hjb::contains(g, {1, 0}), "both ends of a non-periodic dimension");
    CHECK(!hjb::contains(g, {1.0001, 0}) && !hjb::contains(g, {-1.0001, 0}), "just outside");
    CHECK(hjb::contains(g, {0, -100}) && hjb::contains(g, {0, 1e9}), "any finite value of a periodic dimension");
    CHECK(!hjb::contains(g, {kNaN, 0}) && !hjb::contains(g, {0, kNaN}), "NaN");
    CHECK(!hjb::contains(g, {kInf, 0}) && !hjb::contains(g, {0, -kInf}), "infinity");
    CHECK(hjb::contains(g, {0, 0, kNaN, kNaN}), "entries beyond grid.dim are ignored");
    int outside = 0;
    for (int n = 2; n < 400; ++n) {
        hjb::Grid h = line(-0.7, 0.1, n);
        for (int i = 0; i < n; ++i) outside += !hjb::contains(h, {h.coord(0, i)});
    }
    CHECK(outside == 0, "%d of the points of 398 grids are outside their own grid", outside);
}

// Multilinear interpolation and central differences are exact for V linear in x.
HJB_TEST(query_is_exact_for_linear_fields) {
    const double slope[4] = {2, -3, 0.5, 4};
    for (int dim = 1; dim <= 4; ++dim) {
        hjb::Grid g = hjb::Grid::create(dim, {-1, -2, 0, 5}, {1, 2, 0.5, 6}, {7, 2, 9, 6}, {E, E, C, E});
        auto exact = [&](const double* x) {
            double v = 1;
            for (int d = 0; d < dim; ++d) v += slope[d] * x[d];
            return v;
        };
        hjb::ArrayND f = sample(g, exact);
        double e_value = 0, e_gradient = 0;
        for (int k = 0; k < 2000; ++k) {
            State x{};
            // Every fourth coordinate is an end of the axis.
            for (int d = 0; d < dim; ++d)
                x[d] = k % 4 ? uniform(g.min[d], g.max[d]) : (k >> d & 4 ? g.min[d] : g.max[d]);
            e_value = std::fmax(e_value, std::fabs(hjb::valueAt(g, f, x) - exact(x.data())));
            const State p = hjb::gradientAt(g, f, x);
            for (int d = 0; d < 4; ++d) e_gradient = std::fmax(e_gradient, std::fabs(p[d] - (d < dim ? slope[d] : 0)));
        }
        CHECK(e_value < 1e-13 && e_gradient < 1e-12, "%dD: largest error of the value %.1e, of the gradient %.1e",
              dim, e_value, e_gradient);
    }
}

// V = sin(psi). Linear interpolation errs by at most h^2 / 8, the interpolated
// central difference by at most h^2 / 6 + h^2 / 8.
HJB_TEST(query_wraps_periodic_dimensions) {
    hjb::Grid g = line(0, 2 * M_PI, 64, P);
    const double h2 = g.dx[0] * g.dx[0];
    hjb::ArrayND f = sample(g, [](const double* x) { return std::sin(x[0]); });
    double e_value = 0, e_gradient = 0;
    for (int k = 0; k < 5000; ++k) {
        const double x = uniform(-20, 20);
        e_value = std::fmax(e_value, std::fabs(hjb::valueAt(g, f, {x}) - std::sin(x)));
        e_gradient = std::fmax(e_gradient, std::fabs(hjb::gradientAt(g, f, {x})[0] - std::cos(x)));
    }
    CHECK(e_value < 1.01 * h2 / 8, "value: largest error %.2e, bound %.2e", e_value, h2 / 8);
    CHECK(e_gradient < 1.01 * h2 * 7 / 24, "gradient: largest error %.2e, bound %.2e", e_gradient, h2 * 7 / 24);
    // Between the last point and the first one a period later.
    const double seam = 2 * M_PI - 0.25 * g.dx[0], expect = 0.25 * f[63] + 0.75 * f[0];
    CHECK(std::fabs(hjb::valueAt(g, f, {seam}) - expect) < 1e-14, "across the seam: %.6f, exact %.6f",
          hjb::valueAt(g, f, {seam}), expect);
    CHECK(std::fabs(hjb::valueAt(g, f, {-1e-17}) - f[0]) < 1e-15, "a rounding error below the seam");
    CHECK(std::isfinite(hjb::valueAt(g, f, {1e300})), "a huge angle still gives a value");
}

// Signed distance to a disk of radius 0.5: closed form for value and gradient.
HJB_TEST(query_error_near_the_zero_level) {
    double previous = 0;
    for (int n : {51, 101}) {
        hjb::Grid g = square(n);
        const double h2 = g.dx[0] * g.dx[0];
        hjb::ArrayND f = hjb::shapeSphere(g, {0, 0}, 0.5);
        double low = 0, high = 0, e_gradient = 0;
        for (int k = 0; k < 20000; ++k) {
            const double r = uniform(0.4, 0.6), a = uniform(0, 2 * M_PI), x = r * std::cos(a), y = r * std::sin(a);
            const double e = hjb::valueAt(g, f, {x, y}) - (r - 0.5);
            low = std::fmin(low, e);
            high = std::fmax(high, e);
            const State p = hjb::gradientAt(g, f, {x, y});
            e_gradient = std::fmax(e_gradient, std::hypot(p[0] - std::cos(a), p[1] - std::sin(a)));
        }
        // V is convex, so the interpolant lies above it, by at most
        // h^2 / 8 * laplacian(V) = h^2 / (8 r), with r >= 0.36 in the cells used.
        CHECK(low > -1e-14 && high < h2 / (8 * 0.36), "N = %d: error between %.1e and %.2e, bound %.2e", n, low, high,
              h2 / (8 * 0.36));
        // The third derivatives of V are of the order 1 / r^2.
        CHECK(e_gradient < 2.5 * h2, "N = %d: largest gradient error %.2e = %.2f h^2", n, e_gradient, e_gradient / h2);
        if (previous > 0) CHECK(near(previous / high, 4.0, 0.1), "second order: error ratio %.2f", previous / high);
        previous = high;
    }
}

// V = |x| has a kink at 0 where the gradient jumps from -1 to 1.
HJB_TEST(query_gradient_at_a_kink) {
    hjb::Grid g = line(-1, 1, 21);   // spacing 0.1
    hjb::ArrayND f = sample(g, [](const double* x) { return std::fabs(x[0]); });
    CHECK(std::fabs(hjb::gradientAt(g, f, {0.0})[0]) < 1e-12, "on the kink both sides average to 0");
    CHECK(std::fabs(hjb::gradientAt(g, f, {0.05})[0] - 0.5) < 1e-12, "half a cell away: %.3f, exact 1",
          hjb::gradientAt(g, f, {0.05})[0]);
    CHECK(std::fabs(hjb::gradientAt(g, f, {0.1})[0] - 1) < 1e-12, "one cell away the gradient is exact in 1D");
}

// Time-to-reach at unit speed: |x| where reached (|x| <= 0.5), +inf elsewhere.
HJB_TEST(query_in_a_time_to_reach_map) {
    hjb::Grid g = line(-1, 1, 21);
    hjb::ArrayND ttr = sample(g, [](const double* x) { return std::fabs(x[0]) < 0.51 ? std::fabs(x[0]) : kInf; });
    CHECK(std::fabs(hjb::valueAt(g, ttr, {0.43}) - 0.43) < 1e-12, "inside the reached region");
    CHECK(std::fabs(hjb::valueAt(g, ttr, {0.5}) - 0.5) < 1e-12, "at the last reached point, next to +inf");
    CHECK(hjb::valueAt(g, ttr, {0.51}) == kInf, "between a reached and an unreached point");
    CHECK(hjb::valueAt(g, ttr, {0.9}) == kInf, "outside the reached region");
    CHECK(std::fabs(hjb::gradientAt(g, ttr, {-0.45})[0] + 1) < 1e-12 &&
          std::fabs(hjb::gradientAt(g, ttr, {0.45})[0] - 1) < 1e-12, "one-sided gradient next to +inf");
    CHECK(rejects([&] { hjb::gradientAt(g, ttr, {0.51}); }, "gradientAt"), "no gradient at the edge");
    CHECK(rejects([&] { hjb::gradientAt(g, ttr, {0.9}); }, "gradientAt"), "no gradient outside");

    // Coordinates far from the origin, where (x - min) / dx is only good to
    // 1e-8: a point must not pick up the +inf stored next to it.
    hjb::Grid far = line(5e6, 5e6 + 100, 1001);
    hjb::ArrayND comb(far);
    int wrong = 0;
    for (int i = 0; i < far.total_points; ++i) comb[i] = i % 2 ? kInf : 1.0;
    for (int i = 0; i < far.total_points; i += 2) wrong += !near(hjb::valueAt(far, comb, {far.coord(0, i)}), 1.0, 1e-6);
    CHECK(wrong == 0, "%d of 501 grid points do not give their own value", wrong);
}

HJB_TEST(query_rejects_what_it_cannot_answer) {
    hjb::Grid g = square(11);
    hjb::ArrayND f = hjb::shapeSphere(g, {0, 0}, 0.5);
    for (const State& x : {State{1.01, 0}, State{0, -1.01}, State{kNaN, 0}, State{0, kInf}, State{0, -kInf}})
        CHECK(throws<std::out_of_range>([&] { hjb::valueAt(g, f, x); }) &&
              throws<std::out_of_range>([&] { hjb::gradientAt(g, f, x); }), "state (%g, %g)", x[0], x[1]);
    for (int size : {0, 120, 122}) {
        const hjb::ArrayND wrong(size);
        CHECK(rejects([&] { hjb::valueAt(g, wrong, {0, 0}); }, "121 points") &&
              rejects([&] { hjb::gradientAt(g, wrong, {0, 0}); }, "121 points"), "field with %d entries", size);
    }
    f[g.flatIndex2D(5, 5)] = kNaN;
    CHECK(rejects([&] { hjb::valueAt(g, f, {0.05, 0.05}); }, "NaN"), "NaN in the field is not returned");
    CHECK(rejects([&] { hjb::gradientAt(g, f, {0.25, 0.0}); }, "NaN"), "nor used in a difference");
    CHECK(std::isfinite(hjb::valueAt(g, f, {0.7, 0.7})), "and does not matter elsewhere");
    const hjb::Grid none;
    CHECK(rejects([&] { hjb::valueAt(none, hjb::ArrayND(), {}); }, "Grid::create"), "default-constructed grid");
    CHECK(!hjb::contains(none, {}), "a default-constructed grid contains nothing");
    hjb::Grid changed = g;
    changed.N[1] = 1000;
    CHECK(rejects([&] { hjb::valueAt(changed, hjb::ArrayND(g), {0, 0}); }, "entries"), "N changed after create");
}

HJB_TEST(query_allocates_nothing) {
    hjb::Grid g = hjb::Grid::create(4, {-1, -1, -1, 0}, {1, 1, 1, 6}, {7, 8, 9, 6}, {E, E, E, P});
    hjb::ArrayND f(g);
    f.fill(1.0);
    double sum = 0;
    const long before = g_allocations;
    for (int k = 0; k < 1000; ++k) {
        const State x{0.1, 0.2, -0.3, 0.01 * k};
        if (hjb::contains(g, x)) sum += hjb::valueAt(g, f, x) + hjb::gradientAt(g, f, x)[3];
    }
    CHECK(g_allocations == before && near(sum, 1000.0, 1e-9), "%ld heap allocations in 3000 queries",
          g_allocations - before);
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

// ---- height of obstacles --------------------------------------------------------

// Obstacles count as no higher than the largest |V0| outside them.
HJB_TEST(obstacle_height_is_the_largest_value_outside) {
    using hjb::detail::ObstacleHeight;
    const hjb::Grid g = square(41);
    const hjb::ArrayND distance = hjb::shapeSphere(g, {0, 0}, 0.2);
    hjb::SolveOptions o;
    CHECK(ObstacleHeight(distance.hostVec(), o).value() == kInf, "no obstacle");

    o.obstacle_sdf.assign(g.total_points, -1e6);
    double largest = 0.0;
    hjb::ArrayND v0 = distance;
    forEachPoint(g, [&](int i, const double* x) {
        if (x[0] > 0.5) { o.obstacle_sdf[i] = 1e6; v0[i] = 1e9; }   // V0 is higher still
        else largest = std::max(largest, distance[i]);
    });
    const ObstacleHeight height(v0.hostVec(), o);
    CHECK(height.value() == largest, "%.4f, the largest V0 outside is %.4f", height.value(), largest);

    // Only obstacle cells at the limit get their start value back.
    std::vector<double> v = distance.hostVec();
    const int inside = g.flatIndex2D(40, 20), low = g.flatIndex2D(40, 0), corner = g.flatIndex2D(0, 0);
    v[inside] = largest * (1 - 1e-9);
    v[low] = 0.5 * largest;
    v[corner] = 2 * largest;
    height.restore<double>(v);
    CHECK(v[inside] == 1e9 && v[low] == 0.5 * largest && v[corner] == 2 * largest, "restored to %g; %g and %g stay",
          v[inside], v[low], v[corner]);
    v[inside] = 2e9;
    height.restore<double>(v);
    CHECK(v[inside] == 2e9, "a value above its start stays");

    // target_sdf takes part in V at time 0, and values below zero count too.
    o.target_sdf.assign(g.total_points, -7.0);
    CHECK(ObstacleHeight(v0.hostVec(), o).value() == 7.0, "V = -7 outside the obstacle");
    o.target_sdf.clear();
    o.obstacle_sdf.assign(g.total_points, 1.0);
    CHECK(ObstacleHeight(v0.hostVec(), o).value() == kInf, "obstacle everywhere");
}
