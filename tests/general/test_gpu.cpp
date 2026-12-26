// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Mirror AI, Corp.

// Generated kernels against the solvers written by hand and against the host. The other
// files of this program run the cases of hjb_general_tests on the GPU in FP32.

#include "systems.hpp"

#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <random>

using namespace test;
using hjb::ArrayND;
using hjb::Backend;
using hjb::Grid;
using hjb::Precision;

namespace {

const char* name(Precision p) { return p == Precision::FP32 ? "FP32" : "FP64"; }

hjb::SolverOptions on(Backend backend, Precision precision) {
    hjb::SolverOptions o;
    o.backend = backend;
    o.precision = precision;
    return o;
}

/// A file name of its own for every run, removed at the end.
struct TemporaryFile {
    std::string path = (std::filesystem::temp_directory_path() / ("hjb_kernel_" + std::to_string(std::random_device{}()))).string();
    ~TemporaryFile() { std::filesystem::remove(path); }
};

/// A pole on a cart, both within limits: the usual system that has to be balanced.
struct CartAndPole {
    Model m;
    Expr x = m.state("x"), v = m.state("v"), tilt = m.state("tilt"), w = m.state("w");
    CartAndPole() {
        const double cart = 1, pole = 0.2, length = 0.5, g = 9.81;
        const Expr force = m.control("force", Interval{-10, 10}), push = m.disturbance("push", Interval{-0.1, 0.1});
        const Expr s = sin(tilt), c = cos(tilt), inertia = cart + pole * s * s;
        m.rate(x, v);
        m.rate(v, (force + pole * s * (length * w * w - g * c) + push * s * s) / inertia);
        m.rate(tilt, w);
        m.rate(w, (-force * c - pole * length * w * w * s * c + (cart + pole) * g * s + push * c * cart / pole) / (length * inertia));
    }
    std::shared_ptr<const hjb::Solution> solve(hjb::AccuracyLevel level) const {
        hjb::SolverOptions o = solverOptions();
        o.accuracy = level;
        return withoutNaN(hjb::Solver(stay(m, max(abs(tilt) / 0.35, abs(x)) - 1), hjb::gridFor(m, {{-1.2, 1.2, 41}, {-4.5, 4.5, 41}, {-0.45, 0.45, 41}, {-6.5, 6.5, 41}}), o).solveUntilSettled(15));
    }
};

/// Compares the cells with V <= 0. Where they differ V must be nearly 0.
void compare(const char* what, const ArrayND& by_hand, const ArrayND& general, int cells, double value) {
    double largest = by_hand.size() == general.size() ? 0 : INFINITY;
    for (int i = 0; i < by_hand.size() && i < general.size(); ++i)
        if ((by_hand[i] <= 0) != (general[i] <= 0) || std::isnan(general[i])) {
            keepLargest(largest, std::fabs(by_hand[i]));
            keepLargest(largest, std::fabs(general[i]));
        }
    const int n = cellsThatDiffer(by_hand, general);
    CHECK(n <= cells && largest <= value, "%s: %d of %d cells differ (allowed %d), |V| there at most %.4f", what, n, cellsInside(by_hand), cells, largest);
}

} // namespace

// The five systems from formulas against their own solvers. Those keep V below its last value,
// the general solver keeps it below V0, which moves V by a small part of a cell. An
// independent program with the general rule differs from them in 0, 0, 0, 32 and 8 cells, and
// with their rule in none of the first four. The general solver also limits what the control gains
// at the bottom of a valley and at the edge of the grid, see ridgeExcess(). In four states most cells are close to one of the two.
HJB_TEST(formulas_equal_the_solvers_written_by_hand) {
    const Grid g = Grid::create(2, {-1, -1.2}, {1.2, 1}, {111, 101}, {C, C});
    const ArrayND disc = hjb::shapeSphere(g, {-0.2, 0.1}, 0.3);
    for (const Precision p : {Precision::FP64, Precision::FP32}) {
        const hjb::SolverOptions o = on(Backend::Gpu, p);
        const std::string suffix = std::string(", ") + name(p);
        {
            const Holonomic s(1);
            hjb::SolverOptions low = o;
            low.accuracy = hjb::AccuracyLevel::Low;
            const hjb::Problem q = reach(s.m, hypot(s.x + 0.2, s.y - 0.1) - 0.3);
            compare(("holonomic" + suffix).c_str(), hjb::gpu::solveGPU_HolonomicL2(g, disc, options(0.5), 1.0).final_data,
                    hjb::Solver(q, g, o).solve(0.5)->values(), p == Precision::FP64 ? 0 : 2, 1e-3);
            compare(("holonomic, first order" + suffix).c_str(),
                    hjb::gpu::solveGPU_HolonomicL2(g, disc, options(0.5, hjb::AccuracyLevel::Low), 1.0).final_data,
                    hjb::Solver(q, g, low).solve(0.5)->values(), p == Precision::FP64 ? 0 : 2, 1e-3);
        }
        {
            const DoubleIntegrator s(1);
            compare(("double integrator" + suffix).c_str(), hjb::gpu::solveGPU_DoubleIntegrator2D(g, disc, options(1.0), 1.0).final_data,
                    hjb::Solver(reach(s.m, hypot(s.x + 0.2, s.v - 0.1) - 0.3), g, o).solve(1.0)->values(), 2, 1e-3);
        }
        {
            ArrayND fx(g), fy(g);
            forEachPoint(g, [&](int i, const double* x) { fx[i] = 0.4 - 0.3 * x[1]; fy[i] = 0.3 * x[0]; });
            const Drifter s(g, fx, fy, 1.0, 0.25);
            compare(("drifter" + suffix).c_str(),
                    hjb::gpu::solveGPU_Drifter(g, disc, options(0.5, hjb::AccuracyLevel::VeryHigh, p), fx, fy, 1.0, 0.25).final_data,
                    hjb::Solver(reach(s.m, hypot(s.x + 0.2, s.y - 0.1) - 0.3), g, o).solve(0.5)->values(), 2, 1e-3);
        }
        {
            const Grid a = Grid::create(3, {-20, -20, 0}, {20, 20, 2 * M_PI}, {51, 51, 51}, {C, C, P});
            const Air3D s(5, 4, 1);
            compare(("Air3D" + suffix).c_str(),
                    hjb::gpu::solveGPU_Air3D(a, hjb::shapeCylinder(a, {false, false, true}, {0, 0, 0}, 5.0),
                                             options(2.0, hjb::AccuracyLevel::VeryHigh, p), 5, 4, 1).final_data,
                    hjb::Solver(avoid(s.m, hypot(s.x, s.y) - 5), a, o).solve(2.0)->values(), 45, 0.04);   // a cell is 0.8
        }
        {
            const Grid a = Grid::create(4, {-1, -1, -1, -1}, {1, 1, 1, 1}, {21, 21, 21, 21}, {C, C, C, C});
            ArrayND capture(a);
            forEachPoint(a, [&](int i, const double* x) { capture[i] = std::hypot(x[0] - x[2], x[1] - x[3]) - 0.4; });
            const Pursuit s(1.0, 0.4);
            compare(("pursuit" + suffix).c_str(),
                    hjb::gpu::solveGPU_PursuitEvasion4D(a, capture, options(0.6, hjb::AccuracyLevel::VeryHigh, p), 1.0, 0.4).final_data,
                    hjb::Solver(reach(s.m, s.distance() - 0.4), a, o).solve(0.6)->values(), 100, 0.005);   // a cell is 0.1
        }
    }
}

// The same steps on the host and on the GPU: equal in FP64 up to round-off, also with moving
// data, an obstacle, a table and a limited speed. No edge of a set lies on grid points, where
// round-off would decide the sign of V.
HJB_TEST(host_and_gpu_agree) {
    Model m;
    const Expr x = m.state("x"), v = m.state("v"), h = m.angle("h");
    const hjb::Field wind("wind", {{-2, 2, 9}, {0, 1, 3}}, [] {
        std::vector<double> w;
        for (int i = 0; i < 27; ++i) w.push_back(0.3 * std::sin(i));
        return w;
    }());
    m.rate(x, v * cos(h) + wind({x, m.time()}));
    m.rate(v, m.control("push", Interval{-1, 0.5}));
    m.rate(h, m.control("turn", Interval{-1, 1}) + m.disturbance("slip", Interval{-0.2, 0.2 + 0.1 * v}));
    m.saturate(v, 0, 1.5);
    hjb::Problem p = reach(m, max(abs(x - 1 + 0.5 * m.time()) - 0.43, v - 1.03));
    p.keepOut(max(abs(x + 0.2) - 0.27, 0.43 - v));
    const Grid g = hjb::gridFor(m, {{-2, 2, 41}, {0, 1.5, 16}, {0, 2 * M_PI, 24}});
    const auto host = hjb::Solver(p, g, on(Backend::Host, Precision::FP64)).solve(0.8);
    for (const Precision precision : {Precision::FP64, Precision::FP32}) {
        const auto gpu = hjb::Solver(p, g, on(Backend::Gpu, precision)).solve(0.8);
        double value = 0, arrival = 0;
        int reached = 0;
        for (int i = 0; i < host->values().size(); ++i) {
            keepLargest(value, std::fabs(host->values()[i] - gpu->values()[i]));
            const double a = host->arrivals()[i], b = gpu->arrivals()[i];
            reached += std::isfinite(a) != std::isfinite(b) || std::isnan(b);
            if (std::isfinite(a) && std::isfinite(b)) keepLargest(arrival, std::fabs(a - b));
        }
        const bool fp64 = precision == Precision::FP64;
        CHECK(value < (fp64 ? 1e-9 : 2e-3), "%s: V differs by at most %.1e", name(precision), value);
        CHECK(reached <= (fp64 ? 0 : 10) && arrival < (fp64 ? 1e-7 : 0.05), "%s: %d cells reached in one only, arrival differs by %.1e",
              name(precision), reached, arrival);
        CHECK(cellsThatDiffer(host->values(), gpu->values()) <= (fp64 ? 0 : 5), "%s: %d cells differ", name(precision),
              cellsThatDiffer(host->values(), gpu->values()));
    }
}

// A kernel written to a file gives the same numbers as a compiled one, and only for the
// problem, the grid dimension and the precision it was made for.
HJB_TEST(saved_kernels_are_used_or_refused) {
    const DoubleIntegrator s(1);
    const hjb::Problem p = avoid(s.m, s.x);
    const Grid g = hjb::gridFor(s.m, {{-1, 2, 61}, {-2, 1, 61}});
    const hjb::SolverOptions o = on(Backend::Gpu, Precision::FP32);
    hjb::Solver compiled(p, g, o);
    CHECK(compiled.kernelSource().size() > 100, "the source can be read (%d characters)", int(compiled.kernelSource().size()));
    const TemporaryFile file, garbage;
    compiled.saveKernel(file.path);
    hjb::SolverOptions loaded = o;
    loaded.kernel_file = file.path;
    const auto a = compiled.solve(0.5), b = hjb::Solver(p, g, loaded).solve(0.5);
    CHECK(a->values().hostVec() == b->values().hostVec(), "the same numbers from the file");
    CHECK(throws<std::exception>([&] { hjb::Solver q(avoid(s.m, s.x + s.v), g, loaded); }), "another set");
    const DoubleIntegrator stronger(2);
    CHECK(throws<std::exception>([&] { hjb::Solver q(avoid(stronger.m, stronger.x), g, loaded); }), "another system");
    CHECK(throws<std::exception>([&] { hjb::Solver q(reach(s.m, s.x), g, loaded); }), "another goal");
    hjb::SolverOptions precise = loaded;
    precise.precision = Precision::FP64;
    CHECK(throws<std::exception>([&] { hjb::Solver q(p, g, precise); }), "another precision");
    std::ofstream(garbage.path) << "no kernel";
    loaded.kernel_file = garbage.path;
    CHECK(throws<std::exception>([&] { hjb::Solver q(p, g, loaded); }), "a file that is no kernel");
    loaded.kernel_file = file.path + ".missing";
    CHECK(throws<std::exception>([&] { hjb::Solver q(p, g, loaded); }), "a file that does not exist");
}

// The kernels of a plan: one file for one kernel, and numbered ones for two parts that are solved for the way and for the end.
HJB_TEST(saved_kernels_of_a_plan) {
    Model m;
    const Expr x = m.state("x"), y = m.state("y");
    m.rate(x, -1.0 + 0.2 * m.control("ux", Interval{-1, 1}));
    m.rate(y, -1.5 + 0.2 * m.control("uy", Interval{-1, 1}));
    hjb::SolverOptions options = on(Backend::Gpu, Precision::FP32);
    const auto roundTrip = [&](const hjb::Plan& plan, const std::vector<Grid>& grids, int files) {
        const TemporaryFile file;
        hjb::SolverOptions loaded = options;
        loaded.kernel_file = file.path;
        hjb::PlanSolver compiled(plan, grids, options);
        compiled.saveKernels(file.path);
        for (int k = 1; k <= files; ++k) CHECK(std::ifstream(file.path + "." + std::to_string(k)).good(), "file %d of %d", k, files);
        CHECK(!std::ifstream(file.path + "." + std::to_string(files + 1)).good(), "and no more");
        const auto a = compiled.solve(1.0), b = hjb::PlanSolver(plan, grids, loaded).solve(1.0);
        bool same = true;
        for (double p = -3.9; p < 4; p += 0.37) same = same && a->value({p, 0.3}).lower == b->value({p, 0.3}).lower && a->value({0.2, p}).upper == b->value({0.2, p}).upper;
        CHECK(same, "the same values from %d files", std::max(files, 1));
        for (int k = 1; k <= files; ++k) std::remove((file.path + "." + std::to_string(k)).c_str());
    };
    const auto grids = [](const hjb::Plan& plan) {
        std::vector<Grid> out;
        for (const hjb::Leaf& l : plan.leaves()) out.push_back(hjb::gridFor(l.problem().model(), std::vector<hjb::GridAxis>(std::size_t(l.problem().model().dim()), {-4, 4, 81})));
        return out;
    };
    const hjb::Plan parts = hjb::decompose(avoid(m, max(abs(x) - 1, abs(y) - 1))), whole = hjb::reduce(avoid(m, abs(x) - 1));
    roundTrip(whole, grids(whole), 0);
    roundTrip(parts, grids(parts), 2);
    options.keep = {0, 0.5, 1};   // and V at single moments, for an upper bound
    roundTrip(parts, grids(parts), 4);
}

// One body may only turn to one side, so that a full turn and going straight on are equally good in many states: V has valleys there
// that are steep on one side. The slope between grid points is that of the steep side, and following it alone loses up to
// eight cells of V from 114 of these starts.
HJB_TEST(beside_a_valley_of_v_the_better_way_counts) {
    Model m;
    const Expr x1 = m.state("x1"), y1 = m.state("y1"), h1 = m.angle("h1"), x2 = m.state("x2"), y2 = m.state("y2"), h2 = m.angle("h2");
    m.rate(x1, cos(h1));
    m.rate(y1, sin(h1));
    m.rate(h1, m.control("turn1", Interval{-3.0 / 19, 0}));
    m.rate(x2, cos(h2));
    m.rate(y2, sin(h2));
    m.rate(h2, m.disturbance("turn2", Interval{-0.3 / 19, 0.3 / 19}));
    const hjb::Plan plan = hjb::reduce(avoid(m, hypot(x1 - x2, y1 - y2) - 5));   // the unit of length is 100 m
    hjb::SolverOptions options = on(Backend::Gpu, Precision::FP32);
    for (int k = 0; k <= 40; ++k) options.keep.push_back(k);
    const auto answer = plan.solve({hjb::gridFor(plan.leaves()[0].problem().model(), {{-30, 30, 81}, {-30, 30, 81}, {0, 2 * M_PI, 60}})}, 40, options);
    hjb::AuditOptions starts;
    starts.states = 20000;
    starts.time_step = 0.1;
    starts.lo = {0, 0, 0, -20, -20, 0};
    starts.hi = {0, 0, 2 * M_PI, 20, 20, 2 * M_PI};
    const hjb::AuditResult r = hjb::audit(*answer, starts);
    CHECK(r.guaranteed > 17000 && r.broken < 60, "%d of %d promises broken, by up to %.2f (a cell is 0.75)", r.broken, r.guaranteed, r.worst_break);
}

// The edge of this answer trembles by up to 0.4 grid steps for ever. It must count as settled all the same, and a filter that follows its slopes must
// hold the cart and the pole, although another controller pushes with all its force. With peaks of V where the speed or the rate of the tilt is 0,
// see ridgeExcess(), it lost half of these starts.
HJB_TEST(a_cart_with_a_pole) {
    const CartAndPole s;
    CHECK(s.solve(hjb::AccuracyLevel::VeryHigh)->settled(), "with the default scheme");
    const auto answer = s.solve(hjb::AccuracyLevel::Medium);
    CHECK(answer->settled(), "and that of second order");
    const hjb::SafetyFilter filter({answer}, 5.0);
    Random random(4);
    int starts = 0, left = 0, short_of_rate = 0, lost = 0;
    for (int k = 0; k < 20000 && starts < 60; ++k) {
        Vector z = {random(-1, 1), random(-4, 4), random(-0.35, 0.35), random(-6, 6)};
        if (answer->verdict(z) != Verdict::Guaranteed) continue;
        ++starts;
        bool was_short = false, was_lost = false, out = false;
        const double dt = 0.002, wanted = starts % 2 ? 10 : -10;
        for (double t = 0; t < 6 && !out; t += dt) {
            const hjb::FilterResult r = filter(z, {{"force", {wanted}}});
            was_short = was_short || !r.feasible;
            was_lost = was_lost || r.lost;
            hjb::InputValues inputs = r.control;
            inputs["push"] = answer->inputs(z).disturbance.at("push");
            const Vector first = s.m.rates(z, inputs);
            Vector middle = z;
            for (int i = 0; i < 4; ++i) middle[i] += 0.5 * dt * first[i];
            const Vector second = s.m.rates(middle, inputs);
            for (int i = 0; i < 4; ++i) z[i] += dt * second[i];
            out = std::fabs(z[0]) > 1 || std::fabs(z[2]) > 0.35;
        }
        left += out;
        lost += was_lost;
        short_of_rate += was_short;
    }
    CHECK(starts == 60 && left == 0 && lost == 0, "%d of %d starts leave the limits, %d are lost at some time, and %d fall short of the rate, which is no alarm", left, starts, lost, short_of_rate);
}
