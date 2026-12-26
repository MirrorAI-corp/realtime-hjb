// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Mirror AI, Corp.

// How far behind another car is safe, and a cruise control that keeps this distance.
//
//     x1' = v1,  v1' = a1       the car ahead brakes and accelerates as it likes, a1 in [-8, 2] m/s^2
//     x2' = v2,  v2' = a2       our car, a2 in [-6, 2] m/s^2
//     both speeds stay between 0 and 36 m/s: a car that has stopped does not go backwards
//
// Question: from which states can our car always avoid x1 - x2 <= 0, without a time limit?
//
// Of the four states only the gap and the two speeds matter. reduce() finds and proves this.
//
// Known answer: the worst that the car ahead can do is an emergency stop. If our car then is
// the last to stop, it needs the gap v2^2 / (2 * 6) - v1^2 / (2 * 8): 18.75 m at 30 m/s behind
// 30 m/s, 33.94 m at 24 behind 15, and 36.75 m at 21 m/s behind a car that stands still.
// This needs saturate(): without it, the car ahead would brake into reverse, and the gaps would
// come out much too long.
//
// The numbers are made up, of the size of an emergency stop on a dry road. Left out: the time
// to react, which adds v2 times this delay to the gap, the time until the brakes grip, slopes,
// and errors of the sensors. The gap is from bumper to bumper.
//
// Usage: following [--host]      --host solves on the CPU

#include <hjb/hjb.hpp>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>

using namespace hjb;

const double kTop = 36.0;

double safeGap(double v1, double v2) { return std::max(v2 * v2 / 12 - v1 * v1 / 16, 0.0); }

int main(int argc, char** argv) try {
    const std::string option = argc > 1 ? argv[1] : "";
    if (argc > 2 || (argc == 2 && option != "--host")) {
        std::puts("Usage: following [--host]\n  --host  solve on the CPU");
        return option == "--help" ? 0 : 1;
    }
    SolverOptions options;
    if (option == "--host") options.backend = Backend::Host;

    Model m;
    const Expr x1 = m.state("x1"), v1 = m.state("v1"), x2 = m.state("x2"), v2 = m.state("v2");
    m.rate(x1, v1);
    m.rate(v1, m.disturbance("a1", Interval{-8, 2}));
    m.rate(x2, v2);
    m.rate(v2, m.control("a2", Interval{-6, 2}));
    m.saturate(v1, 0, kTop);
    m.saturate(v2, 0, kTop);

    const Plan plan = reduce(avoid(m, x1 - x2));
    std::printf("%s\n", plan.describe().c_str());

    // The states of the smaller problem are x1 - x2, v1 and v2, as describe() lists them. The box is in the original ones: our
    // car at 0 and the other one from 10 m behind to 120 m ahead. V falls by 6 m for each m/s of our car at top speed,
    // so the steps in speed are finer than those in distance.
    const Grid grid = plan.gridFor(0, {-10, 0, 0, 0}, {120, kTop, 0, kTop}, {66, 49, 49});
    const auto answer = plan.solveUntilSettled({grid}, 60.0, options);
    std::printf("%s\n", answer->report().c_str());

    bool good = answer->settled();
    const double cases[][2] = {{30, 30}, {15, 24}, {0, 21}};   // v1, v2
    for (const auto& v : cases) {
        double zero = 0, sure = 0;   // V rises with the gap
        while (zero < 110 && answer->value({zero, v[0], 0, v[1]}).upper <= 0) zero += 0.01;
        while (sure < 110 && answer->verdict({sure, v[0], 0, v[1]}) != Verdict::Guaranteed) sure += 0.01;
        const double exact = safeGap(v[0], v[1]);
        std::printf("%2.0f m/s behind %2.0f m/s: V = 0 at a gap of %.2f m, exact %.2f m. Guaranteed from %.2f m on.\n", v[1], v[0], zero, exact, sure);
        good = good && std::fabs(zero - exact) < 0.1 && sure > exact && sure < exact + 4;
    }

    // A cruise control wants 33 m/s behind a car that goes 25 m/s, stops hard after 20 s, drives on
    // and stops again. The filter passes on what is safe, and the closest safe value otherwise. It
    // keeps 1 m to spare and lets V - 1 m fall by at most 5 times its size per second. An emergency
    // stop at 25 m/s makes V fall by 25 m/s until we brake, so V stays at about 1 + 25 / 5 = 6 m.
    const SafetyFilter filter({answer}, 5.0, 1.0);
    const auto drive = [&](bool filtered) {
        std::vector<double> s = {80, 25, 0, 30};
        double least = 1e9;
        bool safe = true;
        for (int k = 0; k <= 3000 && s[0] > s[2]; ++k) {
            const double t = 0.02 * k, ahead = t < 20 ? 0 : t < 30 ? -8 : t < 45 ? 2 : -8, wanted = std::min(33 - s[3], 2.0);
            const FilterResult r = filter(s, {{"a2", {wanted}}});
            const double a = filtered ? r.control.at("a2")[0] : wanted, gap = s[0] - s[2];
            if (filtered && k % 200 == 0)
                std::printf("%4.0f s: gap %5.1f m (%4.1f needed), speeds %4.1f and %4.1f m/s, wants %+.1f, gets %+.1f m/s^2\n",
                            t, gap, safeGap(s[1], s[3]), s[1], s[3], wanted, a);
            least = std::min(least, gap - safeGap(s[1], s[3]));
            safe = safe && r.feasible;
            const std::vector<double> rate = m.rates(s, {{"a1", {ahead}}, {"a2", {a}}});
            for (int i = 0; i < 4; ++i) s[i] += 0.02 * rate[i];
            for (const int i : {1, 3}) s[i] = std::min(std::max(s[i], 0.0), kTop);   // the last step before a stop
        }
        if (s[0] <= s[2]) std::printf("Without the filter: a collision at %.1f m/s\n", s[3] - s[1]);
        else std::printf("No collision, and the gap was always at least %.2f m longer than needed\n", least);
        return s[0] > s[2] && safe && least > 0.9;
    };
    std::printf("\nWith the filter:\n");
    good = drive(true) && good;
    good = !drive(false) && good;

    AuditOptions from;   // starting states in the four original ones
    from.lo = {0, 0, 0, 0};
    from.hi = {110, kTop, 0, kTop};
    const AuditResult audited = audit(*answer, from);
    std::printf("\nAudit: %s\n", audited.text().c_str());
    good = good && audited.passed();

    if (!good) std::printf("WRONG: a known answer was missed.\n");
    return good ? 0 : 1;
} catch (const std::exception& e) {
    std::fprintf(stderr, "following: %s\n", e.what());
    return 1;
}
