// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Mirror AI, Corp.

// Grid, shapes, .npy output, queries at continuous states and argument checks.
// No GPU needed: this program makes no CUDA call.

#include "harness.hpp"

#include "../src/detail/obstacle_term.hpp"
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
#include <thread>
#include <type_traits>
#include <variant>

#include <unistd.h>

using namespace test;

// Counts heap allocations, for the functions that promise to make none. Not
// inlined, because GCC then warns about free() on memory from operator new. Each thread has
// its own number: sharing one makes code with several threads ten times slower.
static thread_local long g_allocations = 0;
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
    for (int dim = 1; dim <= 4; ++dim) {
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

// Beyond four dimensions the coordinates of all points would take more memory than a solve.
HJB_TEST(grid_of_five_and_six_dimensions) {
    for (int dim = 5; dim <= 6; ++dim) {
        const hjb::Grid g = hjb::Grid::create(dim, {-1, 0, 2, -7, 0, 1}, {1, 1, 3, 9, 6, 2}, {3, 4, 2, 5, 6, 3}, {E, E, E, E, P, E});
        CHECK(g.xs.empty(), "%dD: xs is empty", dim);
        const hjb::ArrayND ball = hjb::shapeSphere(g, {0.1, 0.2, 2.5, 1, 5.5, 1.5}, 0.7);
        const hjb::ArrayND tube = hjb::shapeCylinder(g, {false, true, false, true, false, true}, {0.1, 0, 2.5, 0, 5.5, 0}, 0.7);
        const hjb::ArrayND box = hjb::shapeRectangle(g, {-1, 0.5, 2, -kInf, -1, 1.2}, {0, kInf, 2.5, 3, 1, 1.8});
        const double c[6] = {0.1, 0.2, 2.5, 1, 5.5, 1.5}, lo[6] = {-1, 0.5, 2, -kInf, -1, 1.2}, hi[6] = {0, kInf, 2.5, 3, 1, 1.8};
        int points = 0;
        double worst = 0;
        forEachPoint(g, [&](int i, const double* x) {
            double all = 0, some = 0, face = -kInf;
            for (int d = 0; d < dim; ++d) {
                double r = std::fabs(x[d] - c[d]);
                if (d == 4) r = std::fmin(r, 6 - r);
                all += r * r;
                if (d % 2 == 0) some += r * r;
                face = std::fmax(face, d == 4 ? std::fmin(x[d], 6 - x[d]) - 1 : std::fmax(lo[d] - x[d], x[d] - hi[d]));
            }
            worst = std::fmax(worst, std::fabs(ball[i] - (std::sqrt(all) - 0.7)));
            worst = std::fmax(worst, std::fabs(tube[i] - (std::sqrt(some) - 0.7)));
            worst = std::fmax(worst, std::fabs(box[i] - face));
            ++points;
        });
        CHECK(points == (dim == 5 ? 720 : 2160) && worst < 1e-14, "%dD: %d points, largest error of the shapes %.1e", dim, points, worst);
    }
}

HJB_TEST(grid_rejects_invalid_arguments) {
    auto make = [](int dim, double lo, double hi, int n, hjb::BoundaryType b = E) {
        return [=] { hjb::Grid::create(dim, {lo, lo, lo, lo}, {hi, hi, hi, hi}, {n, n, n, n}, {b, b, b, b}); };
    };
    CHECK(throws<std::invalid_argument>(make(0, -1, 1, 11)), "dim 0");
    CHECK(rejects([] { hjb::Grid::create(7, {}, {1, 1, 1, 1, 1, 1}, {3, 3, 3, 3, 3, 3}, {}); }, "between 1 and 6"), "dim 7");
    CHECK(throws<std::invalid_argument>(make(2, 1, -1, 11)), "min > max");
    CHECK(throws<std::invalid_argument>(make(2, -1, 1, 1)), "one point");
    CHECK(throws<std::invalid_argument>(make(4, -1, 1, 300)), "300^4 points");
    CHECK(rejects([] { hjb::Grid::create(6, {}, {1, 1, 1, 1, 1, 1}, {64, 64, 64, 64, 64, 64}, {}); }, "2^31 - 1"),
          "2^36 points, which is 0 in 32 bits");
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
    CHECK(written({1, 2, 3, 4}, {1, 2, 1, 1, 2, 1}, type + "(1, 2, 1, 1, 2, 1), }"), "6D array");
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
        for (int i = 0; i < n; ++i)   // a program may compute them with or without fused multiply-add
            outside += !hjb::contains(h, {h.coord(0, i)}) + !hjb::contains(h, {std::fma(double(i), h.dx[0], h.min[0])});
    }
    CHECK(outside == 0, "%d of the points of 398 grids are outside their own grid", outside);
    const double above = std::nextafter(1.0, 2.0), below = std::nextafter(-1.0, -2.0);
    hjb::ArrayND f = sample(g, [](const double* x) { return x[0]; });
    CHECK(hjb::contains(g, {above, 0}) && hjb::contains(g, {below, 0}) && hjb::valueAt(g, f, {above, 0}) == g.coord(0, 20) &&
          hjb::valueAt(g, f, {below, 0}) == -1, "round-off beyond an end gives the value at the end");
}

// Multilinear interpolation and central differences are exact for V linear in x.
HJB_TEST(query_is_exact_for_linear_fields) {
    const double slope[6] = {2, -3, 0.5, 4, -1, 7};
    for (int dim = 1; dim <= 6; ++dim) {
        hjb::Grid g = hjb::Grid::create(dim, {-1, -2, 0, 5, -3, 1}, {1, 2, 0.5, 6, 3, 1.5}, {7, 2, 9, 6, 4, 3},
                                        {E, E, C, E, E, C});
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
            for (int d = 0; d < 6; ++d) e_gradient = std::fmax(e_gradient, std::fabs(p[d] - (d < dim ? slope[d] : 0)));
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
        const char* name = obstacle ? "obstacles" : "target_sdf";
        const double unused = obstacle ? -kInf : kInf;
        auto entry = [&](double value, bool single = false, std::size_t size = 121) {
            return with([&](Problem& p) {
                std::vector<double> v(size, unused);
                v.back() = value;
                if (obstacle) p.opts.obstacles = hjb::ObstacleDistance(v);
                else p.opts.target_sdf = v;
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
                  .rejected("obstacles and target_sdf are not supported by this solver"),
              "%s: solver without constraints", name);
    }
}

HJB_TEST(validator_obstacle_types) {
    const auto obstacles = [](auto value) { return with([&](Problem& p) { p.opts.obstacles = std::move(value); }); };
    using Mask = hjb::ObstacleMask;
    using Distance = hjb::ObstacleDistance;
    std::vector<bool> some(121), all(121, true);
    some[60] = true;
    CHECK(obstacles(Mask()).accepted() && obstacles(Distance()).accepted(), "empty: no obstacles");
    CHECK(obstacles(Mask(some)).accepted() && obstacles(Mask(std::vector<bool>(121))).accepted(), "a mask, also without a blocked point");
    CHECK(obstacles(Mask(all)).rejected("obstacles block every point") &&
              obstacles(Distance(std::vector<double>(121, 0.05))).rejected("obstacles block every point"), "no free point");
    CHECK(obstacles(Mask(std::vector<bool>(120))).rejected("obstacles has 120 entries, the grid has 121 points"), "a mask of the wrong length");
    Problem without = obstacles(Mask(some));
    without.constraints = false;
    CHECK(without.rejected("obstacles and target_sdf are not supported by this solver"), "a mask for a solver without constraints");

    // A distance that was computed for another grid, with as many points.
    const hjb::Grid g = obstacles(Mask()).grid;
    CHECK(obstacles(hjb::obstacleDistance(g, Mask(some))).accepted(), "the distance for this grid");
    CHECK(obstacles(hjb::obstacleDistance(hjb::Grid::create(g.dim, g.min, g.max, g.N, g.bdry), Mask(some))).accepted(), "for an equal grid");
    auto lo = g.min, hi = g.max;
    auto b = g.bdry;
    hi[0] += 1;
    const auto other = [&](const char* what) {
        const Distance d = hjb::obstacleDistance(hjb::Grid::create(g.dim, lo, hi, g.N, b), Mask(some));
        CHECK(obstacles(d).rejected("obstacles is the distance for another grid"), "%s", what);
    };
    other("another spacing");
    lo[0] += 1;
    other("moved by 1");
    lo = g.min, hi = g.max, b[1] = P;
    other("another boundary type");
    const Distance line = hjb::obstacleDistance(hjb::Grid::create(1, {-1}, {1}, {121}, {E}), Mask(some));
    CHECK(obstacles(line).rejected("obstacles is the distance for another grid"), "one dimension");
    CHECK(obstacles(Distance(std::vector<double>(121, -1.0))).accepted(), "the caller's own values carry no grid");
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
    hjb::SolveOptions now = o;
    now.tMax = 0;
    CHECK(check.timeStep(now, kInf) == 0, "tMax = 0 needs no step, however fast");
}

// ---- obstacle term -------------------------------------------------------------

using hjb::detail::ObstacleTerm;

// Against the distances to all cells, on random grids of 1 to 6 dimensions with
// unequal spacing and periodic axes.
HJB_TEST(signed_distance_matches_brute_force) {
    double worst = 0.0;
    int grids = 0;
    for (int k = 0; k < 360; ++k) {
        const int dim = k < 300 ? 1 + k % 3 : 4 + k % 3, most = dim == 1 ? 40 : dim == 2 ? 14 : dim == 3 ? 7 : dim == 4 ? 5 : 3;
        std::array<double, hjb::kMaxDim> lo{}, hi{};
        std::array<int, hjb::kMaxDim> n{};
        std::array<hjb::BoundaryType, hjb::kMaxDim> b{};
        for (int d = 0; d < dim; ++d) {
            hi[d] = uniform(0.5, 5);
            n[d] = 2 + int(uniform(0, most - 1));
            b[d] = uniform(0, 1) < 0.5 ? P : E;
        }
        const hjb::Grid g = hjb::Grid::create(dim, lo, hi, n, b);
        std::vector<char> inside(g.total_points);
        const double share = uniform(0.05, 0.95);
        for (char& c : inside) c = uniform(0, 1) < share;
        inside[0] = 1;
        inside.back() = 0;
        std::vector<int> free_cell;
        const std::vector<double> got = hjb::detail::signedDistance(g, inside, &free_cell);
        const double half = 0.5 * *std::min_element(g.dx.begin(), g.dx.begin() + dim);
        std::vector<double> at(std::size_t(dim) * g.total_points);
        forEachPoint(g, [&](int i, const double* x) { std::copy(x, x + dim, &at[std::size_t(dim) * i]); });
        auto distance = [&](int i, int j) {
            double sum = 0.0;
            for (int d = 0; d < dim; ++d) {
                double x = std::fabs(at[std::size_t(dim) * i + d] - at[std::size_t(dim) * j + d]);
                if (b[d] == P) x = std::min(x, hi[d] - lo[d] - x);
                sum += x * x;
            }
            return std::sqrt(sum);
        };
        for (int i = 0; i < g.total_points; ++i) {
            double nearest = kInf;
            for (int j = 0; j < g.total_points; ++j) if (inside[i] != inside[j]) nearest = std::min(nearest, distance(i, j));
            worst = std::max(worst, std::fabs(got[i] - (inside[i] ? nearest - half : half - nearest)));
            const int k = free_cell[i];
            if (inside[k] || std::fabs(distance(i, k) - (inside[i] ? nearest : 0.0)) > 1e-12) worst = kInf;
        }
        ++grids;
    }
    CHECK(worst < 1e-12, "largest difference %.1e on %d random grids", worst, grids);
}

/// A solve with the caller's own distance.
hjb::SolveOptions ownDistance(std::vector<double> values) {
    hjb::SolveOptions o;
    o.obstacles = hjb::ObstacleDistance(std::move(values));
    return o;
}

// The caller's own distance is used as it is if it is about as steep as V0, whatever
// else it looks like, and only by its sign otherwise.
HJB_TEST(obstacle_terms_are_converted_by_steepness) {
    const hjb::Grid g = square(101);
    const hjb::ArrayND v0 = hjb::shapeSphere(g, {-0.6, -0.6}, 0.1);
    const hjb::ArrayND disc = hjb::shapeSphere(g, {0.2, 0.1}, 0.3), slab = hjb::shapeRectangle(g, {-0.3, -2}, {-0.27, 2});
    const auto converted = [&](auto&& value, double unit = 1.0) {
        std::vector<double> wall;
        for (int i = 0; i < g.total_points; ++i) wall.push_back(value(-std::min(disc[i], slab[i])));
        hjb::ArrayND v = v0;
        for (double& x : v.hostVec()) x *= unit;
        const hjb::SolveOptions o = ownDistance(wall);
        return ObstacleTerm(g, v, o).converted();
    };
    const auto distance = [](double d) { return d; };
    CHECK(!converted(distance), "signed distance");
    CHECK(!converted([](double d) { return 3 * d; }) && !converted([](double d) { return 0.4 * d; }), "scaled by 3 and 0.4");
    CHECK(!converted([](double d) { return std::min(std::max(d, -0.05), 0.05); }), "clipped at 2.5 cells");
    CHECK(converted([](double d) { return d / 0.02; }), "distance in cells");
    CHECK(converted([](double d) { return 1e-3 * d; }), "scaled by 1e-3");
    CHECK(converted(distance, 1e3) && converted(distance, 1e-3), "V0 scaled by 1e3 and 1e-3");
    CHECK(converted([](double d) { return std::tanh(d / 0.02); }), "a blurred mask");
    CHECK(converted([](double d) { return d > 0 ? 1.0 : -1.0; }), "+-1");
    CHECK(converted([](double d) { return d > 0 ? 1e-9 : -1e6; }), "1e-9 inside, -1e6 outside");
    CHECK(converted([](double d) { return d > 0 ? 1e-9 : -1e-9; }), "+-1e-9");
    CHECK(converted([](double d) { return d > 0 ? 1.0 : 0.0; }), "1 inside, 0 outside");
    CHECK(converted([](double d) { return d > 0 ? d : -kInf; }), "a distance inside, -infinity outside");
    CHECK(converted([](double d) { return d > 0.25 ? 1.0 : d; }) == false, "a jump away from the boundary does not matter");

    // One mask among distances is enough, on any axis and across a seam.
    for (bool seam : {false, true}) {
        const hjb::Grid h = hjb::Grid::create(2, {-1, -1}, {1, 1}, {100, 100}, {seam ? P : E, E});
        std::vector<double> wall = negated(hjb::shapeRectangle(h, {-0.5, 0.2}, {0.5, 0.6}).hostVec());
        const hjb::ArrayND start = hjb::shapeSphere(h, {0, -0.6}, 0.1);
        hjb::SolveOptions o = ownDistance(wall);
        CHECK(!ObstacleTerm(h, start, o).converted(), "distance");
        if (seam) for (int j = 40; j < 50; ++j) wall[h.flatIndex2D(99, j)] = 1.0;   // free on both sides
        else wall[h.flatIndex2D(10, 10)] = 1.0;
        o = ownDistance(wall);
        CHECK(ObstacleTerm(h, start, o).converted(), "with a masked %s", seam ? "strip at the seam" : "cell");
    }

    hjb::SolveOptions o;
    CHECK(!ObstacleTerm(g, v0, o).converted() && ObstacleTerm(g, v0, o).values().empty() && ObstacleTerm(g, v0, o).height() == kInf, "no obstacle");
    std::vector<double> wall(g.total_points, -1.0);
    o = ownDistance(wall);
    CHECK(!ObstacleTerm(g, v0, o).converted(), "obstacle nowhere");
    for (int i = 0; i < g.total_points; ++i) if (i / 101 == 50) wall[i] = 1.0;
    o = ownDistance(wall);
    CHECK(ObstacleTerm(g, v0, o).converted(), "a wall one cell thick");
    // Slats and gaps of one cell, as distances.
    for (int i = 0; i < g.total_points; ++i) wall[i] = (i / 101 > 60 && i / 101 % 2 ? 0.5 : -0.5) * g.dx[0];
    o = ownDistance(wall);
    CHECK(!ObstacleTerm(g, v0, o).converted(), "slats one cell wide");
}

// The parts of the comparison one by one.
HJB_TEST(obstacle_steepness_in_special_places) {
    const hjb::Grid g = hjb::Grid::create(2, {-1, -1}, {1, 1}, {100, 100}, {P, E});
    const double h = g.dx[0];
    const hjb::ArrayND v0 = hjb::shapeSphere(g, {0, 0}, 0.1);
    // A wall in the last column: as a distance towards column 98, a jump across the seam to column 0.
    std::vector<double> wall(g.total_points, -h);
    for (int j = 0; j < 100; ++j) {
        wall[g.flatIndex2D(99, j)] = 0.5 * h;
        wall[g.flatIndex2D(98, j)] = -0.5 * h;
    }
    hjb::SolveOptions o = ownDistance(wall);
    CHECK(!ObstacleTerm(g, v0, o).converted(), "a distance at the seam");
    for (int j = 0; j < 100; ++j) wall[g.flatIndex2D(0, j)] = -1.0;
    o = ownDistance(wall);
    CHECK(ObstacleTerm(g, v0, o).converted(), "a jump across the seam");

    // V0 inside an obstacle says nothing about the front.
    wall = negated(hjb::shapeSphere(g, {0.6, 0.6}, 0.2).hostVec());
    o = ownDistance(wall);
    hjb::ArrayND holes = v0;
    holes[g.flatIndex2D(80, 80)] = -0.5;
    CHECK(!ObstacleTerm(g, holes, o).converted(), "V0 < 0 at one cell deep inside an obstacle");

    // Everything free is in the target: there is no front, but the distance needs a slope.
    hjb::ArrayND full(g);
    full.fill(-0.5);
    o.obstacles = maskOf(wall);
    const ObstacleTerm term(g, full, o);
    CHECK(term.converted() && term.values()[g.flatIndex2D(80, 80)] > 0.1, "V0 < 0 everywhere: %.3f in the middle of the obstacle",
          term.values()[g.flatIndex2D(80, 80)]);

    // V0 = 1e6 with the target in target_sdf, which has no value inside the obstacle.
    hjb::ArrayND high(g);
    high.fill(1e6);
    o.target_sdf = v0.hostVec();
    for (int i = 0; i < g.total_points; ++i) if (wall[i] > 0) o.target_sdf[i] = kInf;
    const ObstacleTerm filled(g, high, o);
    double largest = 0.0;
    for (int i = 0; i < g.total_points; ++i) if (wall[i] > 0) largest = std::max(largest, filled.initialData()[i]);
    CHECK(filled.converted() && largest < 2.0, "V0 = 1e6 inside the obstacle becomes %.2f at most", largest);
}

// Targets of other steepness, constant targets and a missing front must not make
// the solver replace a correct distance.
HJB_TEST(obstacle_distances_survive_odd_targets) {
    const hjb::Grid g = square(101);
    const hjb::ArrayND first = hjb::shapeSphere(g, {-0.6, -0.6}, 0.1), second = hjb::shapeSphere(g, {-0.5, 0.5}, 0.1);
    const hjb::ArrayND disc = hjb::shapeSphere(g, {0.4, 0.1}, 0.3);
    std::vector<double> distance = disc.hostVec();
    for (double& x : distance) x = -x;
    const auto with_mask = [&](const hjb::ArrayND& v0, hjb::SolveOptions o, const std::vector<double>& obstacle, double unit = 1.0) {
        const auto converted = [&](std::vector<double> v) { o.obstacles = hjb::ObstacleDistance(std::move(v)); return ObstacleTerm(g, v0, o).converted(); };
        std::vector<double> mask = obstacle, cells = obstacle;
        for (double& x : mask) x = x > 0 ? unit : -unit;
        for (double& x : cells) x /= g.dx[0];
        return !converted(obstacle) && converted(mask) && converted(cells);
    };
    CHECK(with_mask(first, {}, distance), "one target");
    hjb::SolveOptions o;
    o.target_sdf.resize(g.total_points);
    for (int i = 0; i < g.total_points; ++i) o.target_sdf[i] = second[i] <= 0 ? -1.0 : kInf;
    CHECK(with_mask(first, o, distance), "a second one in target_sdf, -1 inside and +infinity outside");
    hjb::ArrayND v0 = first;
    for (int i = 0; i < g.total_points; ++i) v0[i] = std::min(first[i], 20 * second[i]);
    CHECK(with_mask(v0, {}, distance), "a second one 20 times steeper");
    for (int i = 0; i < g.total_points; ++i) v0[i] = first[i] <= 0 ? -1.0 : first[i];
    CHECK(with_mask(v0, {}, distance), "-1 inside, a distance outside");

    // The target fills a round room up to its wall, V0 is cut off just above zero.
    std::vector<double> wall(g.total_points);
    forEachPoint(g, [&](int i, const double* x) {
        const double q = std::hypot(x[0], x[1]);
        wall[i] = std::min(q - 0.4, 0.48 - q);
        v0[i] = std::min(q - 0.4, 0.02);
    });
    CHECK(with_mask(v0, {}, wall), "a room filled by the target");
    for (double unit : {1e-3, 1e3}) {
        hjb::ArrayND v = v0;
        std::vector<double> w = wall;
        for (double& x : v.hostVec()) x *= unit;
        for (double& x : w) x *= unit;
        CHECK(with_mask(v, {}, w, unit), "the same in units of %g", 1 / unit);
    }

    // V0 is a mask too: its only slope is the step across the front.
    hjb::SolveOptions both;
    for (int i = 0; i < g.total_points; ++i) {
        v0[i] = first[i] <= 0 ? -1.0 : 1.0;
    }
    both.obstacles = maskOf(distance);
    const ObstacleTerm masks(g, v0, both);
    const double middle = *std::max_element(masks.values().begin(), masks.values().end());
    CHECK(masks.values()[g.flatIndex2D(70, 55)] > 0 && middle >= 1.0 && middle < 100, "masks for V0 and obstacle: height %.2f", middle);

    // Air3D: a bar that turns with the heading is steep per radian, not per metre.
    const hjb::Grid h = hjb::Grid::create(3, {-10, -10, 0}, {10, 10, 2 * M_PI}, {41, 41, 24}, {E, E, P});
    std::vector<double> bar(h.total_points);
    hjb::ArrayND collision(h);
    forEachPoint(h, [&](int i, const double* x) {
        collision[i] = std::hypot(x[0] + 5, x[1] + 5) - 2;
        bar[i] = 1.0 - std::fabs(std::cos(x[2]) * x[1] - std::sin(x[2]) * x[0]);
    });
    const hjb::SolveOptions turning = ownDistance(bar);
    CHECK(!ObstacleTerm(h, collision, turning).converted(), "a bar that turns with the heading");
}

// The distance is 1 to 2 times as steep as V0 at the front, in the units of V0,
// and has the sign of the mask in every cell.
HJB_TEST(obstacle_masks_become_distances) {
    const hjb::Grid g = square(101);
    for (double unit : {1.0, 1e4}) {
        hjb::ArrayND v0 = hjb::shapeSphere(g, {-0.6, 0}, 0.1);
        for (double& x : v0.hostVec()) x *= unit;
        hjb::SolveOptions o;
        std::vector<bool> blocked(g.total_points);
        forEachPoint(g, [&](int i, const double* x) { blocked[i] = x[0] > 0.21; });
        o.obstacles = hjb::ObstacleMask(blocked);
        const ObstacleTerm term(g, v0, o);
        double worst = 0.0;
        int flipped = 0;
        const double slope = (term.values()[g.flatIndex2D(100, 50)] - term.values()[g.flatIndex2D(99, 50)]) / g.dx[0];
        forEachPoint(g, [&](int i, const double* x) {
            flipped += (term.values()[i] > 0) != blocked[i];
            worst = std::max(worst, std::fabs(term.values()[i] / slope - (x[0] - 0.21)));
        });
        CHECK(term.converted() && flipped == 0 && worst < 0.002 && slope > unit && slope < 2.01 * unit,
              "V0 in units of %g: slope %.3g, max difference %.4f from the distance to x = 0.21, %d signs changed", unit, slope, worst, flipped);
    }
}

// V0 is used as it is unless it jumps at the obstacle, whatever the obstacle.
HJB_TEST(obstacle_masks_in_v0_are_smoothed) {
    const hjb::Grid g = square(101);
    const hjb::ArrayND v0 = hjb::shapeSphere(g, {-0.6, 0}, 0.1);
    hjb::SolveOptions o;
    std::vector<double> wall(g.total_points);
    hjb::ArrayND raised = v0;
    forEachPoint(g, [&](int i, const double* x) { wall[i] = x[0] - 0.21; if (wall[i] > 0) raised[i] = 1e6; });
    o.obstacles = maskOf(wall);
    const ObstacleTerm plain(g, v0, o), term(g, raised, o);
    CHECK(plain.converted() && &plain.initialData() == &v0.hostVec(), "a distance stays");
    double steepest = 0.0;
    int changed = 0, lowered = 0;
    forEachPoint(g, [&](int i, const double* x) {
        changed += x[0] < 0.21 && term.initialData()[i] != v0[i];
        lowered += term.initialData()[i] < v0[i];
        if (i >= 101) steepest = std::max(steepest, std::fabs(term.initialData()[i] - term.initialData()[i - 101]) / g.dx[0]);
    });
    CHECK(changed == 0 && lowered == 0 && steepest < 4.01, "a mask in V0: %d free cells changed, %d below the distance, slope at most %.2f",
          changed, lowered, steepest);
    CHECK(term.height() == plain.height(), "the same cut");
    const hjb::SolveOptions own = ownDistance(wall);
    CHECK(!ObstacleTerm(g, v0, own).converted(), "a distance as the obstacle, V0 a distance");
    const ObstacleTerm both(g, raised, own);
    CHECK(both.converted() && both.initialData() == term.initialData(), "a distance as the obstacle, a mask in V0: the same smooth V0");

    // The slope follows the largest V0, not the depth of the target.
    hjb::ArrayND low(g);
    low.fill(0.1);
    o.target_sdf.resize(g.total_points);
    for (int i = 0; i < g.total_points; ++i) o.target_sdf[i] = v0[i] <= 0 ? -1.0 : 1.0;
    const ObstacleTerm flat(g, low, o);
    const double rise = flat.values()[g.flatIndex2D(62, 50)] - flat.values()[g.flatIndex2D(61, 50)];
    CHECK(flat.converted() && rise < 0.6 * 0.1, "V0 = 0.1, target -1 deep: the obstacle rises by %.4f per cell", rise);
}

// A mask, its distance computed before, and values without a unit all lead to the
// same solve, whatever the scale of V0.
HJB_TEST(obstacle_forms_agree) {
    const hjb::Grid g = square(101);
    const std::vector<double> wall = negated(hjb::shapeSphere(g, {0.3, 0.1}, 0.25).hostVec());
    const hjb::ObstacleDistance once = hjb::obstacleDistance(g, maskOf(wall));
    std::vector<double> high = wall;
    for (double& x : high) x = x > 0 ? 1e6 : -1e6;
    for (double unit : {1e-3, 1.0, 1e4}) for (bool raised : {false, true}) {
        hjb::ArrayND v0 = hjb::shapeSphere(g, {-0.6, 0}, 0.1);
        for (int i = 0; i < g.total_points; ++i) v0[i] = raised && wall[i] > 0 ? 1e6 : unit * v0[i];
        hjb::SolveOptions mask, computed, signs = ownDistance(high);
        mask.obstacles = maskOf(wall);
        computed.obstacles = once;
        const ObstacleTerm a(g, v0, mask), b(g, v0, computed), c(g, v0, signs);
        CHECK(a.converted() && a.values() == b.values() && a.values() == c.values() && a.height() == b.height() && a.height() == c.height() &&
                  a.initialData() == b.initialData() && a.initialData() == c.initialData(),
              "V0 in units of %g%s: the same obstacle and V0 from all forms", unit, raised ? ", raised inside" : "");
        std::vector<double> v = v0.hostVec(), w = v;
        a.restore<double>(v);
        b.restore<double>(w);
        CHECK(v == w, "and the same result");
    }
}

// The types keep masks, distances and plain numbers apart at compile time.
HJB_TEST(obstacle_types_do_not_mix) {
    using Field = decltype(hjb::SolveOptions::obstacles);
    using hjb::ObstacleDistance;
    using hjb::ObstacleMask;
    static_assert(std::is_assignable_v<Field&, ObstacleDistance> && std::is_assignable_v<Field&, ObstacleMask>);
    static_assert(!std::is_assignable_v<Field&, std::vector<double>> && !std::is_assignable_v<Field&, std::vector<bool>>);
    static_assert(!std::is_assignable_v<Field&, hjb::ArrayND>);
    static_assert(!std::is_convertible_v<ObstacleMask, ObstacleDistance> && !std::is_convertible_v<ObstacleDistance, ObstacleMask>);
    static_assert(!std::is_constructible_v<ObstacleMask, std::vector<double>> && !std::is_constructible_v<ObstacleDistance, std::vector<bool>>);
    static_assert(!std::is_constructible_v<ObstacleMask, ObstacleDistance> && !std::is_constructible_v<ObstacleDistance, ObstacleMask>);
    CHECK(std::holds_alternative<ObstacleDistance>(hjb::SolveOptions().obstacles), "checked by the compiler; the default is no obstacles");
}

// The same distance for a Field: with the other sign, and finite.
HJB_TEST(distance_map_for_a_field) {
    const std::vector<hjb::Field::Axis> axes = {{0, 4, 5}, {0, 6, 6, true}};   // steps of 1, the second axis goes round
    std::vector<bool> blocked(30);
    const std::vector<double> empty = hjb::distanceMap(axes, hjb::ObstacleMask(blocked));
    CHECK(empty.size() == 30 && std::all_of(empty.begin(), empty.end(), [](double v) { return near(v, std::hypot(4, 6), 1e-12); }), "nothing is blocked: %.3f everywhere", empty[0]);
    blocked[2 * 6] = true;   // (2, 0)
    const hjb::Field walls("walls", axes, hjb::distanceMap(axes, hjb::ObstacleMask(blocked)));
    const auto at = [&](int i, int j) { return walls.values()[std::size_t(i * 6 + j)]; };
    CHECK(near(at(2, 0), -0.5, 1e-12) && near(at(2, 1), 0.5, 1e-12) && near(at(2, 5), 0.5, 1e-12) && near(at(4, 0), 1.5, 1e-12) && near(at(3, 3), std::sqrt(10.0) - 0.5, 1e-12),
          "%.2f inside, %.2f and %.2f beside it, %.2f and %.2f away", at(2, 0), at(2, 1), at(2, 5), at(4, 0), at(3, 3));
    CHECK(rejects([&] { hjb::distanceMap({}, hjb::ObstacleMask(blocked)); }, "1 to 6 axes") && rejects([&] { hjb::distanceMap(axes, hjb::ObstacleMask(std::vector<bool>(7))); }, "mask has 7 entries"), "a map that does not fit");
}

HJB_TEST(obstacle_distance_function) {
    const hjb::Grid g = square(21);
    std::vector<bool> blocked(g.total_points);
    const hjb::ObstacleDistance nothing = hjb::obstacleDistance(g, hjb::ObstacleMask(blocked));
    const std::vector<double>& d = nothing.values();
    CHECK(int(d.size()) == g.total_points && std::count(d.begin(), d.end(), -kInf) == g.total_points, "no blocked point: -infinity everywhere");
    // Spacing 1 in all of these grids.
    const auto grid = [](hjb::BoundaryType b, int dim = 2) {
        const double end = b == P ? 11 : 10;
        return hjb::Grid::create(dim, {0, 0, 0}, {10, end, 10}, {11, 11, 11}, {E, b, E});
    };
    const hjb::ObstacleDistance flat = hjb::obstacleDistance(grid(E), hjb::ObstacleMask(std::vector<bool>(121)));
    CHECK(flat.fits(grid(E)) && flat.fits(grid(C)) && !flat.fits(grid(P)) && !flat.fits(grid(E, 3)) && !flat.fits(hjb::Grid()),
          "fits the same grid with either open boundary, but no periodic, 3D or empty grid");
    CHECK(hjb::ObstacleDistance(d).fits(grid(P)), "values of one's own fit any grid");
    CHECK(rejects([&] { hjb::obstacleDistance(g, hjb::ObstacleMask(std::vector<bool>(g.total_points, true))); }, "blocks every point"), "all blocked");
    CHECK(rejects([&] { hjb::obstacleDistance(g, hjb::ObstacleMask(std::vector<bool>(5))); }, "hjb::obstacleDistance: mask has 5 entries"), "wrong length");
    CHECK(rejects([&] { hjb::obstacleDistance(g, {}); }, "mask has 0 entries"), "an empty mask");
    CHECK(rejects([&] { hjb::obstacleDistance(hjb::Grid(), {}); }, "the grid is not valid"), "an empty grid");
    hjb::Grid broken = g;
    broken.N[0] = 1000;
    CHECK(rejects([&] { hjb::obstacleDistance(broken, hjb::ObstacleMask(blocked)); }, "the grid is not valid"), "a grid whose size does not fit");
    broken = g;
    broken.dim = 5;
    CHECK(rejects([&] { hjb::obstacleDistance(broken, hjb::ObstacleMask(blocked)); }, "the grid is not valid"), "five dimensions");
}

// The squares of these spacings overflow or vanish.
HJB_TEST(obstacle_distance_on_extreme_grids) {
    for (double x : {1e-300, 1e-170, 1e170, 1e300}) for (double y : {x, 1.0}) {
        const hjb::Grid g = hjb::Grid::create(2, {0, 0}, {10 * x, 10 * y}, {11, 11}, {E, E});
        std::vector<bool> blocked(121);
        for (int i : {24, 60, 61, 62, 120}) blocked[i] = true;
        const std::vector<double> d = hjb::obstacleDistance(g, hjb::ObstacleMask(blocked)).values();
        int wrong = 0;
        for (int i = 0; i < 121; ++i) wrong += !(blocked[i] ? d[i] > 0 : d[i] < 0);
        CHECK(wrong == 0 && near(d[0], -(std::hypot(2 * x, 2 * y) - 0.5 * std::min(x, y)), 1e-12), "spacings %g and %g: %d wrong signs, %g at the corner",
              x, y, wrong, d[0]);
    }
}

/// What fn prints on stderr.
template <typename Fn>
std::string standardError(Fn&& fn) {
    std::fflush(stderr);
    std::FILE* file = std::tmpfile();
    const int saved = dup(2);
    dup2(fileno(file), 2);
    fn();
    std::fflush(stderr);
    dup2(saved, 2);
    close(saved);
    std::string text(std::size_t(std::ftell(file)), ' ');
    std::rewind(file);
    text.resize(std::fread(&text[0], 1, text.size(), file));
    std::fclose(file);
    return text;
}

// Each message comes once per process, also from several threads, and none for a
// distance that was computed before.
HJB_TEST(obstacle_warnings_come_once) {
    const hjb::Grid g = square(41);
    const hjb::ArrayND v0 = hjb::shapeSphere(g, {-0.6, 0}, 0.1);
    const std::vector<double> wall = negated(hjb::shapeSphere(g, {0.3, 0.1}, 0.25).hostVec());
    std::vector<double> high = wall;
    for (double& x : high) x *= 1e6;
    hjb::SolveOptions mask, computed;
    mask.obstacles = maskOf(wall);
    computed.obstacles = hjb::obstacleDistance(g, maskOf(wall));
    const hjb::SolveOptions own = ownDistance(wall), steep = ownDistance(high);
    hjb::detail::mask_warning.given = false;
    hjb::detail::misfit_warning.given = false;
    const auto solves = [&](const hjb::SolveOptions& o) {
        return standardError([&] {
            std::vector<std::thread> threads;
            for (int t = 0; t < 8; ++t) threads.emplace_back([&] { for (int k = 0; k < 5; ++k) ObstacleTerm(g, v0, o); });
            for (std::thread& t : threads) t.join();
        });
    };
    CHECK(solves(computed).empty() && solves(own).empty(), "nothing for distances");
    const std::string first = solves(mask), second = solves(mask);
    CHECK(std::count(first.begin(), first.end(), '\n') == 1 && first.find("obstacleDistance(grid, mask)") != std::string::npos && second.empty(),
          "one line for 80 solves with a mask: %s", first.c_str());
    const std::string misfit = solves(steep), again = solves(steep);
    CHECK(std::count(misfit.begin(), misfit.end(), '\n') == 1 && misfit.find("steeper") != std::string::npos && again.empty(),
          "one line for a distance in another unit: %s", misfit.c_str());
}

// restore() gives V in terms of the caller's distance, here one that is none.
HJB_TEST(obstacle_term_restores_the_result) {
    const hjb::Grid g = square(41);
    const hjb::ArrayND v0 = hjb::shapeSphere(g, {0, 0}, 0.4);
    hjb::SolveOptions o;
    std::vector<double> wall(g.total_points, -0.2);
    forEachPoint(g, [&](int i, const double* x) { if (x[0] > 0.3) wall[i] = 7.0; });
    o.obstacles = hjb::ObstacleDistance(wall);
    const int inside = g.flatIndex2D(40, 20), centre = g.flatIndex2D(20, 20), beside = g.flatIndex2D(25, 20), corner = g.flatIndex2D(0, 0);
    for (bool tube : {true, false}) {
        o.restrictUpdate = tube;
        const ObstacleTerm term(g, v0, o);
        std::vector<double> v(g.total_points, -0.5);
        v[inside] = 0.1;              // the obstacle is 7 there
        v[beside] = -0.01;            // V0 = -0.15: the distance to the obstacle lifted it
        v[corner] = 0.5;
        term.restore<double>(v);
        CHECK(v[inside] == 7.0 && v[corner] == 0.5, "restrictUpdate %d: %g inside the obstacle, %g far away stays", int(tube), v[inside], v[corner]);
        CHECK(v[centre] == -0.2, "V is at least the distance: %g", v[centre]);
        CHECK(std::fabs(v[beside] - (tube ? v0[beside] : -0.01)) < 1e-15, "beside the obstacle %g, V0 is %g", v[beside], v0[beside]);
    }

    // target_sdf bounds V too, whatever the distance to the obstacle made of it.
    o.restrictUpdate = false;
    o.target_sdf.assign(g.total_points, -0.05);
    std::vector<double> t(g.total_points, -0.01);
    ObstacleTerm(g, v0, o).restore<double>(t);
    CHECK(t[beside] == -0.05 && t[inside] == 7.0, "V is at most target_sdf outside the obstacle: %g, inside it is %g", t[beside], t[inside]);
    o.target_sdf.clear();

    // At time 0 the result is V0 with its constraints, also where V0 is above the mask.
    o.tMax = 0.0;
    hjb::ArrayND high = v0;
    high[inside] = 9.0;
    const ObstacleTerm zero(g, high, o);
    std::vector<double> w(g.total_points, 0.123);
    zero.restore<double>(w);
    int wrong = 0;
    for (int i = 0; i < g.total_points; ++i) wrong += w[i] != std::max(high[i], wall[i]);
    CHECK(zero.converted() && wrong == 0 && w[inside] == 9.0, "tMax = 0: %d cells differ from V0 with the obstacle", wrong);
    o.tMax = 1.0;

    // A signed distance is not converted, but cut at the largest |V0| outside. The
    // factor 3 makes it higher than that.
    o.restrictUpdate = true;
    double largest = 0.0;
    forEachPoint(g, [&](int i, const double* x) {
        wall[i] = 3 * (x[0] - 0.31);
        if (x[0] < 0.31) largest = std::max(largest, std::fabs(std::max(v0[i], wall[i])));
    });
    o.obstacles = hjb::ObstacleDistance(wall);
    const ObstacleTerm steep(g, v0, o);
    CHECK(!steep.converted() && steep.height() == largest, "steep distance: cut at %.4f, the largest V0 outside is %.4f", steep.height(), largest);
    std::vector<double> v = v0.hostVec();
    const int low = g.flatIndex2D(40, 0);
    v[inside] = largest * (1 - 1e-9);
    v[low] = 0.5 * largest;
    v[corner] = 2 * largest;
    steep.restore<double>(v);
    CHECK(v[inside] == wall[inside] && v[low] == 0.5 * largest && v[corner] == 2 * largest, "restored to %g; %g and %g stay",
          v[inside], v[low], v[corner]);
}
