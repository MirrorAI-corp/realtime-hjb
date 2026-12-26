// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Mirror AI, Corp.

// The generated kernels against the host, and how a Solver uses the GPU: nothing is
// compiled or allocated in a solve, and no error of CUDA goes unnoticed.

#include "cuda_calls.hpp"
#include "harness.hpp"
#include "random_problem.hpp"
#include "recorded_solve.hpp"

#include "detail/backend.hpp"
#include "detail/kernel_source.hpp"
#include "detail/rtc.hpp"

#include <algorithm>
#include <chrono>
#include <thread>

using namespace test;
using hjb::Backend;
using hjb::Expr;
using hjb::Interval;
using hjb::Model;
using hjb::Precision;
using hjb::Solver;
using hjb::SolverOptions;

namespace {

SolverOptions on(Backend backend, Precision precision = Precision::FP32) {
    SolverOptions o;
    o.backend = backend;
    o.precision = precision;
    return o;
}

struct Pendulum {
    Model m;
    Expr q = m.angle("q"), w = m.state("w"), push = m.parameter("push", 0.6);
    hjb::Problem problem = hjb::reach(init(), max(1 - cos(q), abs(w)) - 0.21);
    hjb::Grid grid(int n) const { return hjb::gridFor(m, {{-M_PI, M_PI, n}, {-2, 2, n + 1}}); }

private:
    const Model& init() {
        m.rate(q, w);
        m.rate(w, sin(q) + m.control("u", Interval{-push, push}));
        return m;
    }
};

} // namespace

// Random formulas in one to four dimensions. The host does not use the generated program.
HJB_TEST(solver_gpu_equals_the_host) {
    double worst[2] = {}, arrival = 0;
    int steps = 0, only = 0, warnings = 0;
    for (unsigned seed = 1000; seed < 1024; ++seed) {
        RandomProblem random(seed);
        const hjb::Problem p = random.problem();
        const hjb::Grid g = hjb::gridFor(random.model(), random.axes());
        SolverOptions host = on(Backend::Host);
        host.accuracy = seed % 4 == 0 ? hjb::AccuracyLevel::Low : seed % 4 == 1 ? hjb::AccuracyLevel::Medium : hjb::AccuracyLevel::VeryHigh;
        host.keep = {0.07};
        const auto a = Solver(p, g, host).solve(random.horizon());
        double largest = 1;
        for (const double v : a->values().hostVec()) largest = std::max(largest, std::fabs(v));
        for (const Precision precision : {Precision::FP64, Precision::FP32}) {
            SolverOptions gpu = host;
            gpu.backend = Backend::Gpu;
            gpu.precision = precision;
            const auto b = Solver(p, g, gpu).solve(random.horizon());
            double& most = worst[precision == Precision::FP32];
            const auto compare = [&](const hjb::ArrayND& x, const hjb::ArrayND& y) {
                for (int i = 0; i < x.size(); ++i)
                    if (!(std::fabs(x[i] - y[i]) <= most * largest)) most = std::fabs(x[i] - y[i]) / largest;
            };
            compare(a->values(), b->values());
            compare(recorded(*a).kept[0], recorded(*b).kept[0]);
            steps += recorded(*a).steps != recorded(*b).steps;
            for (int i = 0; i < a->arrivals().size() && precision == Precision::FP64; ++i) {
                const double s = a->arrivals()[i], t = b->arrivals()[i];
                only += std::isfinite(s) != std::isfinite(t);
                if (std::isfinite(s) && std::isfinite(t)) arrival = std::max(arrival, std::fabs(s - t));
            }
        }
        const hjb::detail::KernelSource source(hjb::detail::Question(p), Precision::FP32, 5);
        const hjb::rtc::Binary binary = hjb::rtc::compile({source.text, source.kernels}, hjb::rtc::currentArchitecture());
        warnings += !binary.log.empty();
        if (!binary.log.empty()) std::printf("%.400s\n", binary.log.c_str());
    }
    CHECK(worst[0] < 1e-11 && worst[1] < 1e-4 && steps == 0, "V, relative: FP64 %.1e, FP32 %.1e", worst[0], worst[1]);
    CHECK(only == 0 && arrival < 1e-9, "arrival times differ by %.1e, %d reached in one only", arrival, only);
    CHECK(warnings == 0, "%d programs with a message from the compiler", warnings);
}

// x <= y on the diagonal of the grid, where lo + i * dx gives other last digits for the two
// axes, on the GPU perhaps not those of the host.
HJB_TEST(solver_gpu_decides_conditions_like_the_host) {
    Model m;
    const Expr x = m.state("x"), y = m.state("y");
    m.rate(x, select(x <= y, 1.0, -0.5) + select(x < 1 - 0.3 * m.time(), 0.0, 0.4));
    m.rate(y, m.control("u", Interval{-1, 1}));
    const hjb::Grid g = hjb::gridFor(m, {{-0.7, 1.7, 73}, {-1.3, 1.1, 49}});
    const hjb::Problem p = avoid(m, select(x <= y, 1.0, 0.7) * (hypot(x - 0.2, y) - 0.313));
    const auto a = Solver(p, g, on(Backend::Host)).solve(0.5), b = Solver(p, g, on(Backend::Gpu, Precision::FP64)).solve(0.5);
    double worst = 0;
    for (int i = 0; i < g.total_points; ++i) worst = std::max(worst, std::fabs(a->values()[i] - b->values()[i]));
    CHECK(worst < 1e-12, "V differs by at most %.1e", worst);
}

// With the time in every argument, nothing can be computed on the host.
HJB_TEST(solver_gpu_computes_every_operation_like_the_host) {
    Model m;
    const Expr x = m.state("x"), y = m.state("y"), a = x + 0.31 * m.time(), b = y - 0.17 * m.time();
    const Expr one[] = {sin(a), cos(b), tan(a / 4), atan2(b, a + 3), exp(a / 3), log(3 + b), sqrt(3 + a), abs(b), min(a, b), max(a, 0.2), -b * 0.7};
    const Expr other[] = {select(a < b + 0.013, a, 0.4), select(b <= 0.3, 0.2, b), a / (3 + b), b / (3 + b), 0.8 / (3 + a), pow(b, 2), pow(3 + a, -3), pow(b, 5), pow(3 + b, -1)};
    Expr sum = 0.0, rest = 0.0;
    double factor = 0.11;
    for (const Expr& e : one) sum += (factor += 0.013) * e;
    for (const Expr& e : other) rest += (factor += 0.013) * e;
    m.rate(x, sum);
    m.rate(y, rest + m.control("u", Interval{-1, 1}));
    CHECK(hjb::detail::KernelSource(hjb::detail::Question(avoid(m, x)), Precision::FP64, 5).tables.size() <= 2, "at most the coordinates of the condition are tables");
    const hjb::Grid g = hjb::gridFor(m, {{-1, 1, 33}, {-1, 1, 30}});
    const auto p = avoid(m, hypot(x, y) - 0.3717);
    const auto s = Solver(p, g, on(Backend::Host)).solve(0.4), t = Solver(p, g, on(Backend::Gpu, Precision::FP64)).solve(0.4);
    double worst = 0;
    for (int i = 0; i < g.total_points; ++i) worst = std::max(worst, std::fabs(s->values()[i] - t->values()[i]));
    CHECK(worst < 1e-12, "V differs by at most %.1e", worst);
}

// Tables that depend on time are looked up in the kernel: over an angle, whose axis begins
// elsewhere than that of the table, and with the slope of a table, which reductions need.
HJB_TEST(solver_gpu_reads_tables_like_the_host) {
    Model m;
    const Expr h = m.angle("h"), x = m.state("x"), t = m.time();
    std::vector<double> values(8 * 3);
    for (int i = 0; i < 24; ++i) values[std::size_t(i)] = std::sin(1.7 * i);
    const hjb::Field ring("ring", {{0, 2 * M_PI, 8, true}, {0, 0.7, 3}}, values), line("line", {{-1.03, 0.98, 8}, {0, 0.7, 3}}, values);
    m.rate(h, ring({h, t}) + m.control("u", Interval{-1, 1}));
    m.rate(x, 0.2 * hjb::detail::derivative(line({x, t}), x).value);
    const hjb::Grid g = hjb::gridFor(m, {{-1, -1 + 2 * M_PI, 40}, {-1.2, 1.2, 41}});
    const hjb::Problem p = avoid(m, hypot(x, 2 * sin((h - 2.51) / 2)) - 0.613);
    const auto a = Solver(p, g, on(Backend::Host)).solve(0.7), b = Solver(p, g, on(Backend::Gpu, Precision::FP64)).solve(0.7);
    double worst = 0;
    for (int i = 0; i < g.total_points; ++i) worst = std::max(worst, std::fabs(a->values()[i] - b->values()[i]));
    CHECK(worst < 1e-12, "V differs by at most %.1e", worst);
}

// The front goes over the seam of the angle, and the two back ends stop at the same time.
HJB_TEST(solver_gpu_settles_like_the_host) {
    const Pendulum s;
    SolverOptions o = on(Backend::Host);
    const auto a = Solver(s.problem, s.grid(30), o).solveUntilSettled(60);
    o = on(Backend::Gpu, Precision::FP64);
    const auto b = Solver(s.problem, s.grid(30), o).solveUntilSettled(60);
    CHECK(a->settled() && b->settled() && a->horizon() == b->horizon() && recorded(*a).steps == recorded(*b).steps, "after %.4f and %.4f s", a->horizon(), b->horizon());
    double worst = 0;
    int reached = 0;
    for (int i = 0; i < a->values().size(); ++i) worst = std::max(worst, std::fabs(a->values()[i] - b->values()[i])), reached += a->values()[i] <= 0;
    CHECK(worst < 1e-10 && reached > 300, "V differs by at most %.1e, %d states reached", worst, reached);
    const auto c = Solver(s.problem, s.grid(30), on(Backend::Gpu)).solveUntilSettled(60);
    CHECK(c->settled() && near(c->horizon(), a->horizon(), 0.1), "in FP32 after %.4f s", c->horizon());
}

// The largest movement of 40000 cells, which many threads look for at the same time.
HJB_TEST(solver_gpu_measures_movement_like_the_host) {
    const Pendulum s;
    const hjb::Grid g = s.grid(200);
    const hjb::detail::Question question(s.problem);
    const double push = 0.6;
    const hjb::detail::NodeSearch nodes(g, &push, nullptr);
    const std::unique_ptr<hjb::detail::SolverBackend> backends[] = {hjb::detail::makeHostBackend(question, g),
                                                                    hjb::detail::makeGpuBackend(question, g, 5, on(Backend::Gpu, Precision::FP64))};
    double edge[2], everywhere[2], upwards[2];
    for (int k = 0; k < 2; ++k) {
        backends[k]->load(nodes, 1, true);
        backends[k]->start({5, 1.0, 0.005}, {});
        backends[k]->advance(0.1);
        backends[k]->remember();
        backends[k]->advance(0.15);
        edge[k] = backends[k]->movement(0.001, hjb::detail::kOfEdge);
        everywhere[k] = backends[k]->movement(0.001, hjb::detail::kOfValues);
        upwards[k] = backends[k]->movement(0.001, hjb::detail::kUpwards);
    }
    CHECK(edge[0] > 0.5 && near(edge[1], edge[0], 1e-6), "the edge has moved by %.6f and %.6f grid steps", edge[0], edge[1]);
    CHECK(everywhere[0] > 2 * edge[0] && near(everywhere[1], everywhere[0], 1e-6), "V has changed by %.6f and %.6f", everywhere[0], everywhere[1]);
    CHECK(upwards[0] < 0.5 * everywhere[0] && near(upwards[1], upwards[0], 1e-6), "and grown by %.6f and %.6f", upwards[0], upwards[1]);
}

// Also after new values, and for a solve until settled. The CUDA calls are the same every time.
HJB_TEST(solver_allocates_and_compiles_only_when_it_is_made) {
    const Pendulum s;
    const long before = liveAllocations(), streams = liveStreams(), libraries = liveLibraries(), uses = defaultStreamUses();
    {
        Solver solver(s.problem, s.grid(60), on(Backend::Gpu));
        const long made = allocationsEver(), live = liveAllocations();
        CHECK(made > 0 && live > before && liveLibraries() > libraries, "the constructor allocates and compiles");
        long calls[4];
        for (int k = 0; k < 4; ++k) {
            const long first = cudaCalls();
            solver.solve(0.8);
            calls[k] = cudaCalls() - first;
        }
        CHECK(calls[1] == calls[0] && calls[3] == calls[0], "the same %ld calls in every solve", calls[0]);
        solver.set(s.push, 0.9);
        solver.solve(0.8);
        solver.solveUntilSettled(3.0);
        CHECK(allocationsEver() == made && liveAllocations() == live, "%ld allocations and libraries in the solves", allocationsEver() - made);
    }
    CHECK(liveAllocations() == before && liveStreams() == streams && liveLibraries() == libraries, "nothing is left behind");
    CHECK(defaultStreamUses() == uses, "nothing on the default stream");
}

HJB_TEST(solver_failed_cuda_calls_throw) {
    const Pendulum s;
    Solver solver(s.problem, s.grid(24), on(Backend::Gpu));
    const auto good = solver.solve(0.3);
    const long first = cudaCalls();
    solver.solve(0.3);
    const long calls = cudaCalls() - first;
    int silent = 0, wrong = 0, tested = 0;
    for (long n = 1; n <= calls; ++n) {
        failCudaCall(n);
        bool threw = false;
        try { solver.solve(0.3); } catch (const hjb::CudaError&) { threw = true; }
        const std::string which = failedCudaCall();
        failCudaCall(0);
        if (which != "cudaGetLastError") {   // that one only clears old errors here
            ++tested;
            if (!threw) std::printf("  call %ld, %s, failed without an exception\n", n, which.c_str());
            silent += !threw;
        }
        wrong += solver.solve(0.3)->values().hostVec() != good->values().hostVec();
    }
    CHECK(silent == 0 && tested > 20, "%d of %d failing calls are not reported", silent, tested);
    CHECK(wrong == 0, "the next solve is wrong %d times", wrong);

    // New values that did not reach the GPU are sent again.
    solver.set(s.push, 0.9);
    failCudaCall(1);
    CHECK(throws<hjb::CudaError>([&] { solver.solve(0.3); }) || std::string(failedCudaCall()) == "cudaGetLastError", "a failure while new values are sent");
    failCudaCall(0);
    Solver fresh(s.problem, s.grid(24), on(Backend::Gpu));
    fresh.set(s.push, 0.9);
    CHECK(solver.solve(0.3)->values().hostVec() == fresh.solve(0.3)->values().hostVec(), "and the solve after that has them");
}

HJB_TEST(solver_in_two_threads) {
    const Pendulum s;
    const auto alone = [&](double push) {
        Solver solver(s.problem, s.grid(50), on(Backend::Gpu));
        solver.set(s.push, push);
        return solver.solve(0.5)->values().hostVec();
    };
    const std::vector<double> expected[2] = {alone(0.6), alone(1.1)};
    int wrong[2] = {};
    std::vector<std::thread> threads;
    for (int k = 0; k < 2; ++k)
        threads.emplace_back([&, k] {
            try {
                Solver solver(s.problem, s.grid(50), on(Backend::Gpu));
                for (int n = 0; n < 20; ++n) {
                    solver.set(s.push, 2.0);
                    solver.solve(0.1);
                    solver.set(s.push, k ? 1.1 : 0.6);
                    wrong[k] += solver.solve(0.5)->values().hostVec() != expected[k];
                }
            } catch (const std::exception& e) {
                std::printf("  %s\n", e.what());
                wrong[k] = 1000;
            }
        });
    for (std::thread& t : threads) t.join();
    CHECK(wrong[0] == 0 && wrong[1] == 0, "two Solvers at the same time: %d and %d of 20 answers differ", wrong[0], wrong[1]);
}

HJB_TEST(solver_answers_outlive_it) {
    std::shared_ptr<const hjb::Solution> answer;
    std::vector<double> values;
    {
        const Pendulum s;
        Solver first(s.problem, s.grid(40), on(Backend::Gpu)), solver = std::move(first);
        answer = solver.solve(0.5);
        values = answer->values().hostVec();
        solver.solve(1.0);
    }
    CHECK(answer->values().hostVec() == values && answer->grid().N[1] == 41 && recorded(*answer).problem.describe().size() > 50, "after the Solver, the problem and the model are gone");
}

HJB_TEST(solver_too_large_for_the_gpu) {
    Model m;
    std::vector<Expr> x;
    for (int d = 0; d < 6; ++d) x.push_back(m.state("x" + std::to_string(d)));
    for (const Expr& e : x) m.rate(e, m.control("u" + e.text(), Interval{-1, 1}));
    const hjb::Grid g = hjb::gridFor(m, std::vector<hjb::GridAxis>(6, {-1, 1, 35}));   // 1.8e9 points
    std::size_t free = 0, total = 0;
    cudaMemGetInfo(&free, &total);
    if (double(free) > 5.0 * 8 * g.total_points) {
        std::printf("  skipped: this GPU has room for the largest grid\n");
        return;
    }
    const long before = allocationsEver();
    std::string message = "nothing thrown";
    try { Solver solver(reach(m, x[0]), g, on(Backend::Gpu, Precision::FP64)); } catch (const hjb::CudaError& e) { message = e.what(); }
    CHECK(message.find("35 x 35") != std::string::npos && message.find("% of the points") != std::string::npos && message.find("FP32") != std::string::npos, "%s", message.c_str());
    CHECK(allocationsEver() == before, "nothing was allocated or compiled");
}

HJB_TEST(solver_coordinates_too_fine_for_fp32) {
    Model m;
    const Expr x = m.state("x");
    m.rate(x, m.control("u", Interval{-1, 1}));
    const hjb::Grid far = hjb::gridFor(m, {{1e6, 1e6 + 100, 101}});
    CHECK(rejects([&] { Solver s(avoid(m, x - 1e6 - 50.5), far, on(Backend::Gpu)); }, "Precision::FP64"), "steps of 1 at 1e6 are refused in FP32");
    const auto r = Solver(avoid(m, x - 1e6 - 50.5), far, on(Backend::Gpu, Precision::FP64)).solve(10);
    CHECK(near(r->values()[70], 19.5, 1e-6), "and solved in FP64: %.4f, exact 19.5", r->values()[70]);
}

// The seventh power of the distance from the centre of the earth in metres. In single precision it is
// infinite, and what is divided by it would be gone without a word.
HJB_TEST(solver_refuses_numbers_too_large_for_fp32) {
    Model m;
    const Expr z = m.state("z"), w = m.state("w"), height = z + 3000 * m.time();
    m.rate(z, 0.0);
    m.rate(w, 9e34 * height * height / pow(hypot(6.9e6, height), 7));
    const hjb::Problem p = reach(m, -w);
    const hjb::Grid g = hjb::gridFor(m, {{-3e5, 3e5, 31}, {-2, 2, 41}});
    Solver single(p, g, on(Backend::Gpu));
    std::string message = "nothing thrown";
    try { single.solve(300); } catch (const std::invalid_argument& e) { message = e.what(); }
    CHECK(message.find("the rates have an intermediate result of 7.") != std::string::npos && message.find("e+47") != std::string::npos && message.find("Precision::FP64") != std::string::npos, "%s", message.c_str());
    const auto a = Solver(p, g, on(Backend::Host)).solve(300), b = Solver(p, g, on(Backend::Gpu, Precision::FP64)).solve(300);
    double worst = 0, moved = 0;
    for (int i = 0; i < g.total_points; ++i) {
        worst = std::max(worst, std::fabs(a->values()[i] - b->values()[i]));
        moved = std::max(moved, 2 - 0.1 * (i % 41) - a->values()[i]);
    }
    CHECK(worst < 1e-10 && moved > 0.1, "FP64 equals the host, %.1e, and the term matters: %.2f", worst, moved);
    Model n;   // the same in a table for the host, which has double precision
    const Expr x = n.state("x"), v = n.state("v");
    n.rate(x, 0.0);
    n.rate(v, 9e34 * x * x / pow(hypot(6.9e6, x), 7));
    CHECK(Solver(reach(n, -v), g, on(Backend::Gpu)).solve(1)->values().size() == g.total_points, "a formula of one state");
}

// The smooth minimum of two distances. In single precision, exp(-4 d) is 0 from 26 on, and the logarithm of 0 is infinite: 47 of 200 states
// inside the unsafe set were guaranteed. The sets move, or the host would fill a table.
HJB_TEST(solver_refuses_logarithms_of_too_small_numbers) {
    Model m;
    const Expr x = m.state("x"), y = m.state("y");
    const auto u = m.control("u", hjb::Ball{2, 1});
    m.rate(x, u[0]);
    m.rate(y, u[1]);
    const Expr a = hypot(x - 0.5 * m.time(), y), b = hypot(x + 0.5 * m.time(), y);
    const hjb::Grid wide = hjb::gridFor(m, {{-50, 50, 51}, {-50, 50, 51}}), small = hjb::gridFor(m, {{-14, 14, 51}, {-14, 14, 51}});
    // The root is large enough for single precision, but what it is taken from is not.
    const struct { const char* name; hjb::Problem p; const hjb::Grid& g; int point; } cases[] = {
        {"far away", avoid(m, -log(exp(-4 * a) + exp(-4 * b)) / 4 - 30), wide, 25 * 51 + 38},   // 26 from both
        {"a root", avoid(m, -log(sqrt(exp(-8 * a) + exp(-8 * b))) / 4 - 17), small, 25 * 51 + 49}};   // 13.4
    for (const auto& c : cases) {
        std::string message = "nothing thrown";
        try {
            Solver(c.p, c.g, on(Backend::Gpu)).solve(0.5);
        } catch (const std::exception& e) { message = e.what(); }
        CHECK(message.find("Precision::FP64") != std::string::npos, "%s: %s", c.name, message.c_str());
        CHECK(Solver(c.p, c.g, on(Backend::Gpu, Precision::FP64)).solve(0.5)->values()[c.point] < -2, "FP64 finds the state in the unsafe set");
    }
}

// Limits c - r and c + r: that they never cross is clear without a look at every point and time.
HJB_TEST(solver_limits_around_a_centre) {
    double fastest[2];
    for (const bool around : {false, true}) {
        Model m;
        const Expr x = m.state("x"), y = m.state("y"), h = m.angle("h"), centre = 2 * sin(0.5 * x + h) * cos(0.5 * y + m.time());
        m.rate(x, 5 * cos(h) + (around ? m.disturbance("wind", Interval{centre - 0.05, centre + 0.05}) : centre + m.disturbance("error", Interval{-0.05, 0.05})));
        m.rate(y, 5 * sin(h));
        m.rate(h, m.control("turn", Interval{-1, 1}));
        Solver solver(avoid(m, hypot(x, y) - 2), hjb::gridFor(m, {{-10, 10, 81}, {-10, 10, 81}, {0, 2 * M_PI, 36}}), on(Backend::Gpu));
        fastest[around] = 1e9;
        for (const double horizon : {1.0, 1.01, 1.02, 1.03}) {   // another one is checked again
            const auto start = std::chrono::steady_clock::now();
            solver.solve(horizon);
            fastest[around] = std::min(fastest[around], std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count());
        }
    }
    CHECK(fastest[1] < 0.05 + 3 * fastest[0], "%.3f s, and %.3f s for the centre plus an error", fastest[1], fastest[0]);
}

// A kernel file fits other numbers and grids of the same problem, which are arguments.
HJB_TEST(solver_kernel_files) {
    const Pendulum s;
    const std::string file = "/tmp/hjb_solver_test_" + std::to_string(std::hash<std::thread::id>()(std::this_thread::get_id()) ^ std::size_t(&s)) + ".kernel";
    Solver(s.problem, s.grid(20), on(Backend::Gpu)).saveKernel(file);
    SolverOptions loaded = on(Backend::Gpu);
    loaded.kernel_file = file;
    CHECK(Solver(s.problem, s.grid(30), loaded).solve(0.2)->values().hostVec() == Solver(s.problem, s.grid(30), on(Backend::Gpu)).solve(0.2)->values().hostVec(),
          "a grid with other points");
    loaded.accuracy = hjb::AccuracyLevel::Low;
    CHECK(throws<std::invalid_argument>([&] { Solver q(s.problem, s.grid(20), loaded); }), "another order of accuracy is refused");
    std::remove(file.c_str());
    CHECK(throws<std::logic_error>([&] { Solver(s.problem, s.grid(20), on(Backend::Host)).saveKernel(file); }), "the host has no kernel to save");
}
