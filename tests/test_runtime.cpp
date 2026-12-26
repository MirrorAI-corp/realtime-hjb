// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Mirror AI, Corp.

// Behaviour every solver shares, checked for each one on the small problems of
// problems.hpp: errors as exceptions, nothing left behind on the GPU, solves
// from several threads next to other CUDA work.

#include "cuda_calls.hpp"
#include "problems.hpp"

#include <array>
#include <atomic>
#include <limits>
#include <map>
#include <thread>

using namespace test;
using hjb::ArrayND;
using hjb::CudaError;
using hjb::SolveError;
using hjb::SolveResult;

namespace {

constexpr double kInf = std::numeric_limits<double>::infinity();
constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();

/// Joins the threads when the scope ends, also after an exception.
struct Threads {
    std::vector<std::thread> all;
    void join() { for (std::thread& t : all) if (t.joinable()) t.join(); }
    ~Threads() { join(); }
};

std::vector<SolveResult> solveAll(const std::vector<Problem>& problems) {
    std::vector<SolveResult> results;
    for (const Problem& p : problems) results.push_back(p.solve());
    return results;
}

/// An allocation that the driver refuses. Leaves its error for the next
/// cudaGetLastError() of this thread, as a careless application would.
void leaveStaleError() {
    void* p = nullptr;
    cudaMalloc(&p, std::size_t(1) << 50);
}

/// Allocates, writes and frees device memory until `stop`. Counts failures.
void allocateUntil(const std::atomic<bool>& stop, std::atomic<int>& rounds, std::atomic<int>& failures) {
    for (int n = 0; !stop; ++n, ++rounds) {
        void* p = nullptr;
        const std::size_t bytes = std::size_t(1000) << (n % 14);   // up to 8 MB
        bool ok = cudaMalloc(&p, bytes) == cudaSuccess;
        ok = ok && cudaMemset(p, 0xff, bytes) == cudaSuccess;
        ok = cudaFree(p) == cudaSuccess && ok;
        failures += !ok;
    }
}

/// Captures a graph of three operations until `stop` and runs it each time. A
/// solve must not add its own work to the graph. Counts failures.
void captureUntil(const std::atomic<bool>& stop, std::atomic<int>& rounds, std::atomic<int>& failures) {
    constexpr std::size_t kBytes = 1 << 16;
    char *a = nullptr, *b = nullptr;
    cudaStream_t stream = nullptr;
    cudaMalloc(&a, kBytes);
    cudaMalloc(&b, kBytes);
    cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking);
    std::vector<char> host(kBytes);
    for (int n = 1; !stop; ++n, ++rounds) {
        const char value = char(n % 100 + 1);
        cudaGraph_t graph = nullptr;
        cudaGraphExec_t exec = nullptr;
        std::size_t nodes = 0;
        bool ok = cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal) == cudaSuccess;
        cudaMemsetAsync(a, value, kBytes, stream);
        std::this_thread::yield();
        cudaMemcpyAsync(b, a, kBytes, cudaMemcpyDeviceToDevice, stream);
        std::this_thread::yield();
        cudaMemsetAsync(a, 0, kBytes, stream);
        ok = cudaStreamEndCapture(stream, &graph) == cudaSuccess && ok;
        ok = ok && cudaGraphGetNodes(graph, nullptr, &nodes) == cudaSuccess && nodes == 3;
        ok = ok && cudaGraphInstantiate(&exec, graph, 0) == cudaSuccess;
        ok = ok && cudaGraphLaunch(exec, stream) == cudaSuccess;
        ok = ok && cudaMemcpyAsync(host.data(), b, kBytes, cudaMemcpyDeviceToHost, stream) == cudaSuccess;
        ok = cudaStreamSynchronize(stream) == cudaSuccess && ok;
        ok = ok && host.front() == value && host.back() == value;
        if (exec) cudaGraphExecDestroy(exec);
        if (graph) cudaGraphDestroy(graph);
        failures += !ok;
    }
    cudaStreamDestroy(stream);
    cudaFree(a);
    cudaFree(b);
}

} // namespace

// ---- threads and other CUDA work ----------------------------------------------

HJB_TEST(runtime_solves_from_several_threads) {
    const std::vector<Problem> all = problems();
    const std::vector<SolveResult> alone = solveAll(all);
    constexpr int kSolving = 4, kRounds = 3;

    std::atomic<bool> stop{false};
    std::atomic<int> allocations{0}, allocation_failures{0}, captures{0}, capture_failures{0};
    std::vector<std::atomic<int>> different(all.size()), threw(all.size());
    {
        Threads other, solving;
        struct Stop { std::atomic<bool>& flag; ~Stop() { flag = true; } } stop_others{stop};
        other.all.emplace_back([&] { allocateUntil(stop, allocations, allocation_failures); });
        other.all.emplace_back([&] { captureUntil(stop, captures, capture_failures); });
        for (int k = 0; k < kSolving; ++k)
            solving.all.emplace_back([&, k] {
                for (std::size_t n = 0; n < kRounds * all.size(); ++n) {
                    const std::size_t i = (n + 3 * std::size_t(k)) % all.size();
                    try {
                        different[i] += !same(all[i].solve(), alone[i]);
                    } catch (const std::exception&) {
                        ++threw[i];
                    }
                }
            });
        solving.join();
    }
    for (std::size_t i = 0; i < all.size(); ++i)
        CHECK(different[i] == 0 && threw[i] == 0, "%s: of %d solves in %d threads, %d differ from a solve on its own, %d threw",
              all[i].name.c_str(), kSolving * kRounds, kSolving, different[i].load(), threw[i].load());
    CHECK(allocations > 0 && allocation_failures == 0, "another thread allocated memory %d times, %d failures",
          allocations.load(), allocation_failures.load());
    CHECK(captures > 0 && capture_failures == 0, "another thread captured and ran %d graphs, %d wrong",
          captures.load(), capture_failures.load());
}

// CUDA refuses allocations in the whole process while any thread captures a
// graph in the default, global mode. A solve cannot run then, and must say so.
HJB_TEST(runtime_during_a_global_graph_capture) {
    const std::vector<Problem> all = problems();
    int threw = 0, wrong = 0;
    cudaStream_t stream = nullptr;
    cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking);
    for (const Problem& p : all) {
        const SolveResult before = p.solve();
        cudaGraph_t graph = nullptr;
        cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal);
        std::thread([&] {
            try { wrong += !same(p.solve(), before); } catch (const CudaError&) { ++threw; }
        }).join();
        cudaStreamEndCapture(stream, &graph);   // fails, because the solve broke the capture
        if (graph) cudaGraphDestroy(graph);
        cudaGetLastError();
        wrong += !same(p.solve(), before);
    }
    cudaStreamDestroy(stream);
    CHECK(wrong == 0, "%d of %d solves threw CudaError, %d wrong results during or after the capture", threw, int(all.size()), wrong);
}

HJB_TEST(runtime_ignores_a_stale_error) {
    for (const Problem& p : problems()) {
        const SolveResult clean = p.solve();
        leaveStaleError();
        const bool stale = cudaPeekAtLastError() != cudaSuccess;
        bool equal = false;
        try { equal = same(p.solve(), clean); } catch (const std::exception& e) { std::printf("  threw: %s\n", e.what()); }
        CHECK(stale && equal, "%s: a solve after a failed CUDA call of the application", p.name.c_str());
        cudaGetLastError();
    }
}

// ---- failures ------------------------------------------------------------------

// Fails every CUDA call of a solve in turn. Two failures are ignored on
// purpose: of the cudaGetLastError() that clears an old error, and of the
// cudaStreamSynchronize() before the memory is freed.
HJB_TEST(runtime_failed_cuda_calls_throw) {
    for (Problem p : problems()) {
        p.options.tMax *= 0.2;
        const SolveResult healthy = p.solve();
        const long before = cudaCalls(), memory = liveAllocations(), streams = liveStreams();
        p.solve();
        const long calls = cudaCalls() - before;
        std::map<std::string, int> thrown, ignored;
        int left_behind = 0, stale = 0, bad_retry = 0, without_hint = 0;
        for (long n = 1; n <= calls; ++n) {
            failCudaCall(n);
            bool threw = false;
            try {
                p.solve();
            } catch (const CudaError& e) {
                threw = e.code() != cudaSuccess && std::strstr(e.what(), "CUDA error in ");
                without_hint += e.code() == cudaErrorNoKernelImageForDevice && !std::strstr(e.what(), "CMAKE_CUDA_ARCHITECTURES");
            }
            ++(threw ? thrown : ignored)[failedCudaCall()];
            failCudaCall(0);
            left_behind += liveAllocations() != memory || liveStreams() != streams;
            stale += cudaPeekAtLastError() != cudaSuccess;
            bad_retry += !same(p.solve(), healthy);
        }
        const auto throwing = [&](const char* call) {   // "failures that threw / failures"
            return std::to_string(thrown[call]) + "/" + std::to_string(thrown[call] + ignored[call]);
        };
        CHECK(thrown["cudaMalloc"] >= 4 && ignored["cudaMalloc"] == 0 && thrown["cudaStreamCreateWithFlags"] == 1,
              "%s: failures that throw: %s allocations, %s streams", p.name.c_str(), throwing("cudaMalloc").c_str(),
              throwing("cudaStreamCreateWithFlags").c_str());
        CHECK(thrown["cudaMemcpyAsync"] >= 3 && ignored["cudaMemcpyAsync"] == 0 && ignored["cudaStreamSynchronize"] <= 1,
              "%s: %s copies, %s waits", p.name.c_str(), throwing("cudaMemcpyAsync").c_str(), throwing("cudaStreamSynchronize").c_str());
        CHECK(thrown["kernel launch"] >= 3 && ignored["kernel launch"] == 0 && ignored["cudaGetLastError"] <= 1 && without_hint == 0,
              "%s: %s kernel launches, %s error queries", p.name.c_str(), throwing("kernel launch").c_str(), throwing("cudaGetLastError").c_str());
        CHECK(ignored[""] == 0, "%s: every solve makes the same calls", p.name.c_str());
        CHECK(left_behind == 0 && stale == 0 && bad_retry == 0,
              "%s: after %ld failures, %d left memory or a stream, %d an error, %d a different result of the retry",
              p.name.c_str(), calls, left_behind, stale, bad_retry);
    }
}

HJB_TEST(runtime_memory_does_not_grow) {
    const std::vector<Problem> all = problems();
    solveAll(all);   // loads the kernels
    const long memory = liveAllocations(), streams = liveStreams(), default_stream = defaultStreamUses();
    constexpr int kSolves = 25;
    constexpr long long kMegabyte = 1 << 20;
    long long shrunk = 0;
    // Other programs use the GPU too, so a drop has to show in every attempt.
    for (int attempt = 0; attempt < 3; ++attempt) {
        std::size_t free_before = 0, free_after = 0, total = 0;
        cudaMemGetInfo(&free_before, &total);
        for (int n = 0; n < kSolves; ++n) solveAll(all);
        cudaMemGetInfo(&free_after, &total);
        shrunk = (long long)free_before - (long long)free_after;
        if (shrunk < kMegabyte) break;
    }
    // One forgotten array per solve would be at least 15 kB each, 7 MB in all.
    CHECK(shrunk < kMegabyte, "free device memory shrank by %lld bytes over %d solves", shrunk, kSolves * int(all.size()));
    CHECK(liveAllocations() == memory && liveStreams() == streams, "%ld allocations and %ld streams left behind",
          liveAllocations() - memory, liveStreams() - streams);
    CHECK(defaultStreamUses() == default_stream, "%ld copies or launches on the default stream", defaultStreamUses() - default_stream);
}

// V0 fits the precision and the solve can start (tMax = 0 returns V0), but the
// squares of the gradients overflow in the time loop. NaN fails the test V <= 0,
// so returning it would read as "not reached", and an obstacle or target term
// could turn infinity into a plausible value. A short horizon makes the overflow
// happen in the last step, where the first-order schemes give infinity, not NaN.
HJB_TEST(runtime_overflow_during_the_solve_throws) {
    for (const Problem& p : problems()) {
        const SolveResult before = p.solve();
        const double scale = p.singlePrecision() ? 1e30 : 1e200;
        int starts = 0, threw = 0;
        // One term at a time: both together would keep V0 between them.
        for (bool drop_target : {true, false}) {
            Problem huge = p;
            for (double& v : huge.v0.hostVec()) v *= scale;
            if (drop_target) huge.options.target_sdf.clear();
            else huge.options.obstacles = {};
            huge.options.tMax = 0;
            starts += same(huge.solve().final_data.hostVec(), constrainedV0(huge));
            for (double tMax : {1e-3 * p.options.tMax, p.options.tMax}) {
                huge.options.tMax = tMax;
                try {
                    huge.solve();
                } catch (const CudaError&) {
                } catch (const SolveError& e) {
                    threw += std::strstr(e.what(), "non-finite") != nullptr;
                }
            }
        }
        CHECK(starts == 2 && threw == 4 && same(p.solve(), before), "%s: V0 x %g: %d of 4 solves throw SolveError, "
              "the next solve works", p.name.c_str(), scale, threw);
    }
}

// The same with V0 > 0 everywhere. No cell is near a target, and the bound that
// keeps a positive V above its neighbours must not hide the infinity.
HJB_TEST(runtime_overflow_without_a_target_throws) {
    for (const Problem& p : problems()) {
        Problem huge = p;
        huge.options.obstacles = {};
        huge.options.target_sdf.clear();
        huge.options.initial_labels.clear();
        const double scale = p.singlePrecision() ? 1e30 : 1e200;
        for (double& v : huge.v0.hostVec()) v = scale * (10 + v);
        bool threw = false;
        for (double tMax : {1e-3 * p.options.tMax, p.options.tMax}) {
            huge.options.tMax = tMax;
            threw = throws<SolveError>([&] { huge.solve(); });
            if (!threw) break;
        }
        CHECK(threw, "%s: V0 of about %g throws SolveError", p.name.c_str(), 10 * scale);
    }
}

// ---- arguments ------------------------------------------------------------------

// Every array of the wrong length and every number that is not one must be
// rejected on the host, before the solve touches the GPU.
HJB_TEST(runtime_rejects_bad_input_before_any_cuda_call) {
    for (const Problem& p : problems()) {
        int tried = 0, accepted = 0, unnamed = 0;
        const long before = cudaCalls();
        const auto bad = [&](auto&& change) {
            Problem q = p;
            change(q);
            ++tried;
            const char* solver = std::strstr(p.name.c_str(), "holonomic") ? "solveGPU_HolonomicL2: "
                : p.name == "double integrator" ? "solveGPU_DoubleIntegrator2D: "
                : p.name.compare(0, 5, "Air3D") == 0 ? "solveGPU_Air3D: "
                : p.name.compare(0, 7, "drifter") == 0 ? "solveGPU_Drifter: " : "solveGPU_PursuitEvasion4D: ";
            if (!throws<std::invalid_argument>([&] { q.solve(); })) ++accepted;
            else if (!rejects([&] { q.solve(); }, solver)) ++unnamed;
        };
        const int n = p.grid.total_points;
        const auto badArray = [&](auto&& array) {   // array(problem) is the vector to spoil
            const std::size_t size = array(const_cast<Problem&>(p)).size();
            if (size == 0) return;
            for (std::size_t i : {std::size_t(0), size / 2, size - 1})
                bad([&](Problem& q) { array(q)[i] = kNaN; });
            for (std::size_t m : {std::size_t(1), size - 1, size + 1, 2 * size})
                bad([&](Problem& q) { array(q).resize(m, 0.0); });
        };
        badArray([](Problem& q) -> std::vector<double>& { return q.v0.hostVec(); });
        const std::vector<double> obstacle = obstacleValues(p.options);
        if (const std::size_t size = obstacle.size()) {
            for (std::size_t i : {std::size_t(0), size / 2, size - 1}) {
                std::vector<double> v = obstacle;
                v[i] = kNaN;
                bad([&](Problem& q) { q.options.obstacles = hjb::ObstacleDistance(v); });
            }
            for (std::size_t m : {std::size_t(1), size - 1, size + 1, 2 * size}) {
                bad([&](Problem& q) { q.options.obstacles = hjb::ObstacleDistance(std::vector<double>(m, 0.0)); });
                bad([&](Problem& q) { q.options.obstacles = hjb::ObstacleMask(std::vector<bool>(m)); });
            }
            bad([&](Problem& q) { q.options.obstacles = hjb::ObstacleMask(std::vector<bool>(size, true)); });
        }
        badArray([](Problem& q) -> std::vector<double>& { return q.options.target_sdf; });
        for (std::size_t f = 0; f < p.fields.size(); ++f)
            badArray([f](Problem& q) -> std::vector<double>& { return q.fields[f].hostVec(); });
        for (std::size_t s = 0; s < p.speeds.size(); ++s)
            for (double v : {kNaN, kInf, -kInf, -1.0}) bad([&](Problem& q) { q.speeds[s] = v; });
        for (double v : {kNaN, kInf, -1.0}) bad([&](Problem& q) { q.options.tMax = v; });
        for (double v : {kNaN, kInf, 0.0, -0.5, 1.01}) bad([&](Problem& q) { q.options.factorCFL = v; });
        bad([](Problem& q) { q.v0 = ArrayND(); });
        for (double v : {kInf, -kInf}) bad([&](Problem& q) { q.v0[n / 3] = v; });
        if (p.singlePrecision()) bad([&](Problem& q) { q.v0[n / 3] = 1e39; });
        if (!p.options.initial_labels.empty())
            for (int m : {1, n - 1, n + 1})
                bad([&](Problem& q) { q.options.initial_labels.resize(m, hjb::kVoronoiLabelInvalid); });
        bad([](Problem& q) { q.grid = hjb::Grid(); });
        bad([](Problem& q) { --q.grid.N[1]; });
        const int other = p.grid.dim == 2 ? 3 : 2;   // a valid grid with the wrong number of dimensions
        bad([&](Problem& q) {
            q.grid = hjb::Grid::create(other, {-1, -1, 0}, {1, 1, 2 * M_PI}, {8, 8, 8}, {E, E, P});
            q.v0 = ArrayND(q.grid);
            q.options.obstacles = {};
            q.options.target_sdf.clear();
        });
        CHECK(accepted == 0 && unnamed == 0 && cudaCalls() == before,
              "%s: %d bad inputs, %d accepted, %d messages without the function name, %ld CUDA calls",
              p.name.c_str(), tried, accepted, unnamed, cudaCalls() - before);
    }
}

HJB_TEST(runtime_does_not_modify_its_inputs) {
    for (const Problem& p : problems()) {
        const Problem copy = p;
        p.solve();
        bool equal = same(p.v0.hostVec(), copy.v0.hostVec()) && same(obstacleValues(p.options), obstacleValues(copy.options)) &&
                     same(p.options.target_sdf, copy.options.target_sdf) && same(p.options.initial_labels, copy.options.initial_labels) &&
                     same(p.speeds, copy.speeds);
        for (std::size_t f = 0; f < p.fields.size(); ++f) equal = equal && same(p.fields[f].hostVec(), copy.fields[f].hostVec());
        CHECK(equal, "%s", p.name.c_str());
    }
}

// ---- horizon --------------------------------------------------------------------

// A caller may test final_time < tMax to find a solve that stopped early.
HJB_TEST(runtime_final_time_is_the_horizon) {
    for (Problem p : problems()) {
        const double full = p.options.tMax;
        int runs = 0, wrong = 0;
        for (double cfl : {0.75, 0.3})
            for (double tMax : {0.0, 1e-12, full / 3, 0.7 * full, full}) {
                p.options.factorCFL = cfl;
                p.options.tMax = tMax;
                ++runs;
                wrong += p.solve().final_time != tMax;
            }
        CHECK(wrong == 0, "%s: final_time differs from tMax in %d of %d solves", p.name.c_str(), wrong, runs);
    }
}

// With no time to move, V is V0 with the obstacle and target terms applied, a
// cell is reached at time 0 or never, and a label is the one that was given.
HJB_TEST(runtime_zero_horizon_returns_constrained_v0) {
    for (Problem p : problems()) {
        p.options.tMax = 0;
        const std::vector<double> v = constrainedV0(p);
        const SolveResult r = p.solve();
        int wrong_ttr = 0, wrong_labels = 0, inside = 0;
        for (std::size_t i = 0; i < v.size(); ++i) {
            const bool reached = v[i] <= 0;
            inside += reached;
            wrong_ttr += r.ttr[int(i)] != (reached ? 0.0 : kInf);
            if (!r.labels.empty()) wrong_labels += r.labels[i] != (reached ? p.options.initial_labels[i] : hjb::kVoronoiLabelInvalid);
        }
        CHECK(same(r.final_data.hostVec(), v) && inside > 0, "%s: V is V0 with its constraints, %d cells inside", p.name.c_str(), inside);
        CHECK(wrong_ttr == 0 && wrong_labels == 0 && r.labels.size() == p.options.initial_labels.size(),
              "%s: %d wrong TTR entries, %d wrong labels", p.name.c_str(), wrong_ttr, wrong_labels);
    }
}

// Leaving out the time-to-reach changes neither V nor the labels.
HJB_TEST(runtime_without_ttr) {
    for (Problem p : problems()) {
        for (double tMax : {0.0, p.options.tMax}) {
            p.options.tMax = tMax;
            p.options.computeTTR = true;
            SolveResult with = p.solve();
            p.options.computeTTR = false;
            const SolveResult without = p.solve();
            with.ttr = ArrayND();
            CHECK(same(without, with), "%s, tMax %g: V and labels are the same, ttr has %d entries", p.name.c_str(), tMax, without.ttr.size());
        }
    }
}

// A plan with two parts that are solved twice each, the second time for an upper bound: nothing is compiled or allocated
// in a solve, also after new values.
HJB_TEST(plan_solver_allocates_and_compiles_only_when_it_is_made) {
    hjb::Model m;
    const hjb::Expr x = m.state("x"), y = m.state("y"), half = m.parameter("half", 1.0);
    m.rate(x, m.control("ux", hjb::Interval{-1, 1}) - 0.5);
    m.rate(y, m.control("uy", hjb::Interval{-1, 1}) - 0.7);
    const hjb::Plan plan = hjb::decompose(avoid(m, max(abs(x) - half, abs(y) - 0.5)));
    std::vector<hjb::Grid> grids;
    for (const hjb::Leaf& l : plan.leaves()) grids.push_back(hjb::gridFor(l.problem().model(), {{-3, 3, 61}}));
    const long before = liveAllocations(), libraries = liveLibraries();
    {
        hjb::SolverOptions o;
        o.keep = {0.0, 0.4};
        hjb::PlanSolver solver(plan, grids, o);
        const long made = allocationsEver(), live = liveAllocations(), kernels = liveLibraries();
        CHECK(plan.leaves().size() == 2 && kernels > libraries && live > before, "%ld libraries for two parts", kernels - libraries);
        for (int k = 0; k < 3; ++k) {
            solver.set(half, 1.0 + 0.1 * k);
            solver.solve(0.8);
        }
        CHECK(allocationsEver() == made && liveAllocations() == live && liveLibraries() == kernels, "%ld allocations and libraries in the solves", allocationsEver() - made);
    }
    CHECK(liveAllocations() == before && liveLibraries() == libraries, "nothing is left behind");
}
