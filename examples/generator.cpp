// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Mirror AI, Corp.

// Does a power generator stay in step with the network after a short circuit, and how fast must
// the fault be cleared? Nobody steers here: the system has no inputs. The question is only from
// which states it returns to its equilibrium by itself, its basin of attraction.
//
//     angle' = speed                                   how far the rotor is ahead of the network
//     speed' = P - b sin(angle) - k speed              P = 0.2, b = 0.7, k = 0.05
//
// P is the power of the turbine, b sin(angle) what the network takes, and k the damping. While the
// fault lasts, the network takes nothing (b = 0) and the rotor speeds up. Past the saddle at
// angle = pi - asin(P / b) = 2.85 it is not pulled back any more and slips by a whole turn, and
// in the other direction past the same saddle one turn back. The unsafe set begins 0.35 beyond
// both of them. The states that stay out of it for ever are the basin.
//
// Source of the model and its numbers, which are in relative units: Koo, Qin, Yang and Susuki,
// "Reachability Computation for Power System Transient Stability", NOLTA 2009, section 2.1.
//
// Known answers, from simulations that do not use this library: 0.2056 of the points of the
// 81 x 81 grid below and 0.2077 of those of the 161 x 161 grid are in the basin, and a fault can
// last for 4.1340. Then the state during the fault crosses the edge of the basin, which is the
// path that ends in the saddle.
//
// The model leaves out: other generators, the voltage control and the governor, the resistance of
// the line, and the time in which the power falls and comes back.
//
// Usage: generator [--host]        --host solves on the CPU

#include <hjb/hjb.hpp>

#include <chrono>
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

using hjb::Expr;
using hjb::Verdict;

constexpr double P = 0.2, b = 0.7, k = 0.05;
static const double kEquilibrium = std::asin(P / b), kSaddle = M_PI - kEquilibrium;

/// The state after a fault of this length that began at the equilibrium, in closed form.
static std::vector<double> afterFault(double t) {
    const double speed = P / k * (1 - std::exp(-k * t));
    return {kEquilibrium + (P * t - speed) / k, speed};
}

/// Simulates the generator from the end of the fault on. True if it is still in step after 100.
static bool staysInStep(const hjb::Model& m, std::vector<double> state) {
    const double dt = 0.001;
    for (int i = 0; i < 100000 && std::fabs(state[0]) < kSaddle + 1; ++i) {
        const std::vector<double> rates = m.rates(state, {});
        for (int j = 0; j < 2; ++j) state[j] += dt * rates[j];
    }
    return std::fabs(state[0]) < kSaddle;
}

static bool run(bool host) {
    hjb::Model m;
    const Expr angle = m.state("angle"), speed = m.state("speed");
    m.rate(angle, speed);
    m.rate(speed, P - b * sin(angle) - k * speed);
    const Expr out_of_step = min(kSaddle + 0.35 - angle, angle - (kSaddle - 2 * M_PI - 0.35));
    const hjb::Problem question = hjb::avoid(m, out_of_step);
    std::printf("%s\n", question.describe().c_str());

    hjb::SolverOptions options;
    if (host) {
        options.backend = hjb::Backend::Host;
        options.precision = hjb::Precision::FP64;
    }
    // The grid of points ends 0.4 beyond the edges of the unsafe set.
    const double known_time = 4.1340, known_share[2] = {0.2056, 0.2077};
    bool ok = true;
    double coarser = 0;
    for (int i = 0; i < 2; ++i) {
        const int n = i ? 161 : 81;
        hjb::Solver solver(question, hjb::gridFor(m, {{-4.2, 3.6, n}, {-3, 3, n}}), options);
        const auto start = std::chrono::steady_clock::now();
        const auto answer = solver.solveUntilSettled(200);
        const std::chrono::duration<double> time = std::chrono::steady_clock::now() - start;
        std::printf("---- %d x %d points, solved in %.3f s\n%s", n, n, time.count(), answer->report().c_str());

        int inside = 0;
        for (const double V : answer->values().hostVec()) inside += V > 0;
        const double share = double(inside) / (n * n);
        std::printf("In the basin: %.4f of the points, known: %.4f\n", share, known_share[i]);

        // The longest fault for which something holds, if it holds for all shorter ones.
        const auto longest = [](const auto& holds) {
            double yes = 0, no = 5;
            while (no - yes > 1e-6) (holds(afterFault((yes + no) / 2)) ? yes : no) = (yes + no) / 2;
            return yes;
        };
        const double harmless = longest([&](const auto& x) { return answer->verdict(x) == Verdict::Guaranteed; });
        const double edge = longest([&](const auto& x) { return answer->value(x).lower > 0; });
        const double harmful = longest([&](const auto& x) { return answer->verdict(x) != Verdict::NotGuaranteed; });
        std::printf("A fault of up to %.3f is harmless, one of %.3f or more is not. V is 0 at %.4f, known: %.4f\n",
                    harmless, harmful, edge, known_time);
        const bool stays = staysInStep(m, afterFault(harmless)), slips = !staysInStep(m, afterFault(harmful));
        std::printf("Simulated: after %.3f the generator %s, after %.3f it %s.\n", harmless,
                    stays ? "stays in step" : "SLIPS", harmful, slips ? "slips" : "STAYS IN STEP");
        const hjb::AuditResult audit = hjb::audit(*answer);
        std::printf("Audit: %s\n", audit.text().c_str());

        // The computed basin is a little too small, which is the safe side. More points help.
        ok = ok && answer->settled() && stays && slips && audit.passed();
        ok = ok && share <= known_share[i] && share > known_share[i] - 0.6 / n;
        ok = ok && harmless < known_time && known_time < harmful && edge <= known_time && edge > coarser;
        coarser = edge;
    }
    std::puts(ok ? "All checks passed." : "FAILED: not the known answer.");
    return ok;
}

int main(int argc, char** argv) {
    const std::string option = argc > 1 ? argv[1] : "";
    if (argc > 2 || (argc == 2 && option != "--host")) {
        std::puts("Usage: generator [--host]\n  --host  solve on the CPU");
        return option == "--help" ? 0 : 1;
    }
    try {
        return run(option == "--host") ? 0 : 1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "generator: %s\n", e.what());
        return 1;
    }
}
