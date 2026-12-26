// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Mirror AI, Corp.

// The audit, on answers from closed forms: the right ones pass, and wrong ones are found. No solver and
// no GPU needed.

#include "hand_made.hpp"

#include <hjb/audit.hpp>

#include <array>
#include <chrono>
#include <thread>

using namespace test;
using hjb::audit;
using hjb::AuditOptions;
using hjb::AuditResult;

namespace {

/// An answer that is a claim about V and the inputs to use, of a class that the library does not know.
struct Claim : hjb::ValueFunction {
    using Value = std::function<double(const Vector&)>;
    using Inputs = std::function<BestInputs(const Vector&, double left)>;
    Claim(Problem p, double time, Value v, Inputs in, double error = 0.05)
        : p_(std::move(p)), time_(time), v_(std::move(v)), in_(std::move(in)), error_(error) {}
    const Problem& problem() const override { return p_; }
    double horizon() const override { return time_; }
    bool settled() const override { return std::isinf(time_); }
    Bounds value(const Vector& x) const override {
        return std::isinf(width_) ? Bounds{} : p_.goal() == Goal::Avoid ? Bounds{v_(x), v_(x) + width_} : Bounds{v_(x) - width_, v_(x)};
    }
    Verdict verdict(const Vector& x, double margin) const override {
        const double good = p_.goal() == Goal::Avoid ? v_(x) : -v_(x), better = std::isinf(width_) ? good : good + width_, least = margin < 0 ? error_ : margin;
        return std::isnan(good) ? Verdict::OutsideGrid : good > least ? Verdict::Guaranteed : better < -least ? Verdict::NotGuaranteed : Verdict::Undecided;
    }
    Verdict verdictOverBox(const Vector&, const Vector&, double) const override { return Verdict::Undecided; }
    Vector gradient(const Vector& x) const override {
        Vector p;
        for (std::size_t i = 0; i < x.size(); ++i) {
            Vector a = x, b = x;
            a[i] -= 1e-4;
            b[i] += 1e-4;
            p.push_back((v_(b) - v_(a)) / 2e-4);
        }
        return p;
    }
    BestInputs inputs(const Vector& x, double left) const override { return in_(x, left); }
    ArrivalKind arrivalKind() const override { return arrival_ ? ArrivalKind::TravelTime : ArrivalKind::None; }
    double arrival(const Vector& x) const override { return arrival_ ? arrival_(x) : kInf; }
    std::string report() const override { return ""; }

    Problem p_;
    double time_;
    Value v_;
    Inputs in_;
    double error_;
    double width_ = 0;   // between the bounds; if it is infinite, there is a verdict but no number
    Value arrival_;
};

double sign(double x) { return x > 0 ? 1 : x < 0 ? -1 : 0; }

/// x' = u + d on a line, |u| <= 1, |d| <= gust. Both know where to go: the control towards 0, or away from it.
struct Shore {
    Model m;
    Expr x = m.state("x");
    explicit Shore(double gust = 0.5) { m.rate(x, m.control("u", Interval{-1, 1}) + m.disturbance("d", Interval{-gust, gust})); }
    static Claim::Inputs towards(double side, double gust = 0.5) {
        return [=](const Vector& z, double) { return BestInputs{{{"u", {-side * sign(z[0])}}}, {{"d", {side * gust * sign(z[0])}}}}; };
    }
};

AuditOptions box(const Vector& lo, const Vector& hi, int states = 400) {
    AuditOptions o;
    o.lo = lo;
    o.hi = hi;
    o.states = states;
    return o;
}

bool same(const AuditResult& a, const AuditResult& b) {
    return a.states == b.states && a.guaranteed == b.guaranteed && a.broken == b.broken && a.worst_break == b.worst_break && a.not_guaranteed == b.not_guaranteed &&
           a.too_pessimistic == b.too_pessimistic && a.mistimed == b.mistimed && a.left_grid == b.left_grid && a.examples == b.examples;
}

} // namespace

// A settled answer in closed form, with every option left out: right, half a unit too good, half a unit too
// careful, and right but with the inputs of the opponent.
HJB_TEST(audit_looks_both_ways) {
    const Braking s;
    const auto shifted = [&](double by) { return audit(*makeSolution(settled(s.p, s.g, [=](const double* z) { return Braking::value(z) + by; }))); };
    const AuditResult right = shifted(0), good = shifted(0.5), careful = shifted(-0.5);
    std::printf("  %s\n", right.text().c_str());
    CHECK(right.passed() && right.states == 2000 && right.guaranteed > 1000 && right.not_guaranteed > 200 && right.too_pessimistic == 0 && right.worst_break < 0.03, "missed by at most %.4f", right.worst_break);
    CHECK(!good.passed() && good.broken > 0.3 * good.guaranteed && std::fabs(good.worst_break - 0.5) < 0.05 && good.examples.size() == 10, "%s", good.text().c_str());
    CHECK(!careful.passed() && careful.broken == 0 && careful.too_pessimistic > 0.3 * careful.not_guaranteed && contains(careful.text(), "not only too careful"), "%s", careful.text().c_str());
    CHECK(contains(right.text(), "Nothing contradicts") && !contains(careful.text(), "Nothing contradicts") && !contains(good.text(), "Nothing contradicts") && contains(good.text(), "wrong there, for example at (") && contains(good.text(), "If a shorter AuditOptions::time_step helps"), "in words");
    const AuditResult mixed = audit(Claim(s.p, kInf, [](const Vector& z) { return Braking::value(z.data()); },
                                          [&](const Vector& z, double) { return BestInputs{{{"u", {z[1] < 0 ? -2.0 : 0}}}, {}}; }), box({0, -3}, {9, 2}));
    CHECK(!mixed.passed() && mixed.worst_break > 1, "accelerates instead of braking: %s", mixed.text().c_str());
}

// Two bodies in space with accelerations of at most 1.5 (the control) and 0.5, that should stay more than 1
// apart for 2 s, in twelve states. Straight away from where they would come closest is best for the
// first one, and the opposite for the second: V = min over t of |r + v t| + (1.5 - 0.5) t^2 / 2 - 1.
HJB_TEST(audit_in_twelve_states) {
    Model m;
    std::array<Expr, 12> x;
    for (int i = 0; i < 12; ++i) x[std::size_t(i)] = m.state("x" + std::to_string(i));
    const auto u = m.control("u", Ball{3, 1.5}), d = m.disturbance("d", Ball{3, 0.5});
    for (std::size_t i = 0; i < 3; ++i) {
        m.rate(x[i], x[3 + i]);
        m.rate(x[3 + i], u[i]);
        m.rate(x[6 + i], x[9 + i]);
        m.rate(x[9 + i], d[i]);
    }
    const Problem p = avoid(m, hypot(x[0] - x[6], x[1] - x[7], x[2] - x[8]) - 1);
    const auto closest = [](const Vector& z, double left, double advantage, double* direction) {
        double best = kInf;
        for (int k = 0; k <= 100; ++k) {
            const double t = left * k / 100;
            double r[3];
            for (std::size_t i = 0; i < 3; ++i) r[i] = z[i] - z[6 + i] + (z[3 + i] - z[9 + i]) * t;
            const double length = std::hypot(std::hypot(r[0], r[1]), r[2]), distance = length + advantage * t * t / 2;
            if (distance >= best) continue;
            best = distance;
            for (std::size_t i = 0; i < 3; ++i) direction[i] = r[i] / length;
        }
        return best - 1;
    };
    const auto claim = [&](double advantage) {
        return Claim(p, 2, [=](const Vector& z) { double n[3]; return closest(z, 2, advantage, n); },
                     [=](const Vector& z, double left) {
                         double n[3] = {};
                         closest(z, left, advantage, n);
                         return BestInputs{{{"u", {1.5 * n[0], 1.5 * n[1], 1.5 * n[2]}}}, {{"d", {0.5 * n[0], 0.5 * n[1], 0.5 * n[2]}}}};
                     });
    };
    AuditOptions o = box({-0.2, -0.2, -0.2, 0.0, -0.3, -0.3, 1.4, -1.0, -1.0, -2.5, -1.5, -0.5}, {0.2, 0.2, 0.2, 1.0, 0.3, 0.3, 4.0, 1.0, 1.0, -0.5, 1.5, 0.5}, 1000);
    o.time_step = 0.02;
    o.tolerance = 0.1;
    const AuditResult right = audit(claim(1), o), forgotten = audit(claim(1.5), o), exchanged = audit(claim(-1), o);
    CHECK(right.passed() && right.guaranteed > 700 && right.not_guaranteed > 30 && right.too_pessimistic == 0, "right: %s", right.text().c_str());
    CHECK(!forgotten.passed() && forgotten.broken > 0.1 * forgotten.guaranteed && forgotten.examples[0].size() == 12, "without the second body: %s", forgotten.text().c_str());
    CHECK(!exchanged.passed() && exchanged.broken == 0 && exchanged.too_pessimistic > 0.3 * exchanged.not_guaranteed, "players exchanged, which only the states that do better show: %s", exchanged.text().c_str());
}

// Every kind of question on the line: V in closed form for T = 1, and the V of an opponent without a gust, or of
// more time, which promise too much.
HJB_TEST(audit_of_every_goal) {
    const Shore s;
    const double T = 1;
    const auto away = [](double least) { return [=](const Vector& z) { return std::fabs(z[0]) - least; }; };
    const struct { const char* what; Problem p; Claim::Value right, wrong; double side; } cases[] = {
        // The control gets 0.5 closer in a second.
        {"reach", reach(s.m, abs(s.x) - 0.5), [](const Vector& z) { return std::fmax(std::fabs(z[0]) - 0.5, 0) - 0.5; }, [](const Vector& z) { return std::fmax(std::fabs(z[0]) - 1, 0) - 0.5; }, 1},
        {"stay", stay(s.m, abs(s.x) - 1), away(1), away(1.3), 1},
        {"avoid", avoid(s.m, abs(s.x) - 1), away(1), away(0.7), -1},
        {"worst", worst(s.m, abs(s.x)), away(0), away(0.3), 1},
        {"at the end", stay(s.m, abs(s.x) - 1).atTheEndOnly(), [](const Vector& z) { return std::fmax(std::fabs(z[0]) - 0.5, 0) - 1; }, [](const Vector& z) { return std::fmax(std::fabs(z[0]) - 1, 0) - 1; }, 1}};
    for (const auto& c : cases) {
        const AuditResult right = audit(Claim(c.p, T, c.right, Shore::towards(c.side)), box({-3}, {3})), wrong = audit(Claim(c.p, T, c.wrong, Shore::towards(c.side)), box({-3}, {3}));
        CHECK(right.passed() && right.guaranteed > 50 && right.not_guaranteed > 100 && right.too_pessimistic == 0 && right.left_grid == 0, "%s: %s", c.what, right.text().c_str());
        CHECK(!wrong.passed() && wrong.broken > 10 && wrong.worst_break > 0.2 && wrong.worst_break < 0.55, "    promises too much: %s", wrong.text().c_str());
    }
    // Where only bounds are known, each side has to keep to its own: V is off by 0.3 to the careful side.
    for (const auto& c : cases) {
        const double off = c.p.goal() == Goal::Avoid ? -0.3 : 0.3;
        Claim loose(c.p, T, [&](const Vector& z) { return c.right(z) + off; }, Shore::towards(c.side)), tight = loose;
        loose.width_ = 0.3;
        CHECK(audit(loose, box({-3}, {3})).passed() && audit(loose, box({-3}, {3})).too_pessimistic == 0 && audit(tight, box({-3}, {3})).too_pessimistic > 30, "%s: %d better than the wrong V, none than the bounds", c.what, audit(tight, box({-3}, {3})).too_pessimistic);
    }
    Claim open(avoid(s.m, abs(s.x) - 1), T, away(1.4), Shore::towards(-1));
    open.width_ = kInf;
    CHECK(audit(open, box({-3}, {3})).too_pessimistic > 20, "without a number, the verdict is still a promise: %d", audit(open, box({-3}, {3})).too_pessimistic);
    Claim blind(stay(s.m, abs(s.x) - 1), T, away(1.4), Shore::towards(1));
    blind.width_ = kInf;
    CHECK(audit(blind, box({-3}, {3})).broken > 20, "and the other one: %d", audit(blind, box({-3}, {3})).broken);
    // A gust of 1.5 drives the error up by 0.5 against the best control. Random ones do not, which says nothing.
    const Shore stormy(1.5);
    const AuditResult storm = audit(Claim(worst(stormy.m, abs(stormy.x)), T, [](const Vector& z) { return std::fabs(z[0]) + 0.5; }, Shore::towards(1, 1.5)), box({-3}, {3}));
    CHECK(storm.passed() && storm.too_pessimistic == 0, "an error that grows: %s", storm.text().c_str());
    // The largest error is promised from both sides.
    const AuditResult high = audit(Claim(worst(s.m, abs(s.x)), T, away(-0.3), Shore::towards(1)), box({-3}, {3}));
    CHECK(!high.passed() && high.broken == 0 && high.too_pessimistic > 0.9 * high.states && high.states == 400, "an error that is not as large as promised: %s", high.text().c_str());
    CHECK(contains(high.text(), "and from 0 of them by more than the tolerance. From 400, it stayed smaller against the best disturbance") && !contains(high.text(), "guaranteed, of which"),
          "nothing is or is not guaranteed: %s", high.text().c_str());
}

// Where the target is out of reach nobody has a recommendation, but both sides try. A control that is stronger than
// the answer believes then arrives.
HJB_TEST(audit_finds_targets_that_can_be_reached) {
    const Shore s;
    const auto claim = [&](double closer) {
        return Claim(reach(s.m, abs(s.x) - 0.5), 1, [=](const Vector& z) { return std::fmax(std::fabs(z[0]) - closer, 0) - 0.5; },
                     [=](const Vector& z, double) {
                         const bool reached = std::fabs(z[0]) - closer < 0.5;
                         return BestInputs{{{"u", {reached ? -sign(z[0]) : 0}}}, {{"d", {reached ? 0.5 * sign(z[0]) : 0}}}, {{"u", reached}, {"d", reached}}};
                     });
    };
    const AuditResult right = audit(claim(0.5), box({-3}, {3})), careful = audit(claim(0.1), box({-3}, {3}));
    CHECK(right.passed() && right.too_pessimistic == 0 && !careful.passed() && careful.broken == 0 && careful.too_pessimistic > 0.9 * careful.not_guaranteed, "%s", careful.text().c_str());
}

// An answer of a class that the library does not know has to be asked how exact it is: about half a cell is too close
// to call. Where V is steep, that can be a lot, which must not hide what is wrong elsewhere.
HJB_TEST(audit_of_an_unknown_answer) {
    const Shore s;
    const auto claim = [&](double off, bool steep) {
        struct Steep : Claim {
            using Claim::Claim;
            bool steep = false;
            Verdict verdict(const Vector& x, double margin) const override { return steep && x[0] < 0 ? Verdict::Undecided : Claim::verdict(x, margin); }
            Bounds value(const Vector& x) const override { return steep && x[0] < 0 ? Bounds{-1e6, -1e6} : Claim::value(x); }
        } c(avoid(s.m, abs(s.x) - 1), 1, [=](const Vector& z) { return std::fabs(z[0]) - 1 + off; }, Shore::towards(-1), 0.1);
        c.steep = steep;
        return audit(c, box({-3}, {3}));
    };
    CHECK(claim(0.15, false).passed() && !claim(0.3, false).passed(), "off by less than 0.2, twice what is too close to call, and by more");
    const AuditResult half = claim(0.3, true);
    CHECK(!half.passed() && half.guaranteed + half.not_guaranteed < 210 && contains(half.text(), "too close to call"), "%s", half.text().c_str());
    AuditResult vague;
    vague.states = 100;
    vague.guaranteed = 10;
    CHECK(contains(vague.text(), "90 too close to call") && contains(vague.text(), "Most states were too close"), "%s", vague.text().c_str());
}

HJB_TEST(audit_minds_the_obstacle) {
    // The target is on the other side of |x - 1| <= 0.2, but the answer does not say so.
    const Shore s;
    const AuditResult r = audit(Claim(reach(s.m, s.x).keepOut(abs(s.x - 1) - 0.2), 3, [](const Vector& z) { return std::fmax(z[0] - 1.5, -0.1); }, Shore::towards(1)), box({0.1}, {1.5}));
    int beyond = 0;
    for (const Vector& z : r.examples) beyond += z[0] > 0.8;
    CHECK(!r.passed() && beyond == 10 && r.broken > 100 && r.broken < 250 && std::fabs(r.worst_break - 0.2) < 0.02, "%s", r.text().c_str());

    // The answer that knows of the obstacle: nobody gets through, although the inputs lead there.
    const AuditResult right = audit(Claim(reach(s.m, s.x).keepOut(abs(s.x - 1) - 0.2), 3, [](const Vector& z) { return z[0] > 1 ? 0.2 : z[0] > 0.8 ? z[0] - 0.8 : -0.1; }, Shore::towards(1)), box({0.1}, {1.5}));
    CHECK(right.passed() && right.guaranteed > 100 && right.not_guaranteed > 100 && right.too_pessimistic == 0, "%s", right.text().c_str());

    // Who came close enough to the target has arrived, even if an obstacle is behind it.
    Model past;
    const Expr p = past.state("p"), side = past.state("side");
    past.rate(p, 1);
    past.rate(side, 0);
    AuditOptions close = box({0, 0.21}, {0.5, 0.24});
    close.tolerance = 0.05;
    const AuditResult grazes = audit(Claim(reach(past, hypot(p - 1, side) - 0.2).keepOut(1.5 - p), 3, [](const Vector&) { return -0.1; }, [](const Vector&, double) { return BestInputs{}; }), close);
    CHECK(grazes.broken == 0 && grazes.guaranteed == 400, "%s", grazes.text().c_str());

    // Touches an obstacle by 0.02, a fifth of a cell. That is within the default tolerance also if the
    // formula of the obstacle is a hundred times as steep as the target's, and the other way round.
    Model m;
    const Expr x = m.state("x");
    m.rate(x, m.control("u", Interval{-1, 1}));
    const hjb::Grid g = hjb::Grid::create(1, {-1}, {3}, {41}, {C});
    const auto touches = [&](double depth, double steep_target, double steep_obstacle, double time_step = 0.01) {
        const Problem q = reach(m, steep_target * (x - 0.5)).keepOut(steep_obstacle * (abs(x - 1) - depth));
        SolutionData d = settled(q, g, [&](const double*) { return -0.5 * steep_target; });
        d.arrivals = sample(g, [](const double* z) { return std::fmax(z[0] - 0.5, 0); });
        AuditOptions o = box({1.5}, {2.5});
        o.duration = 5;
        o.time_step = time_step;
        return audit(*makeSolution(d), o);
    };
    CHECK(touches(0.02, 1, 100).passed() && touches(0.02, 1, 100).worst_break > 1.9 && touches(0.02, 100, 1).passed(), "a fifth of a cell deep: missed by %.2f", touches(0.02, 1, 100).worst_break);
    CHECK(!touches(0.3, 1, 100).passed() && !touches(0.3, 100, 1).passed(), "three cells deep");
    CHECK(!touches(0.17, 1, 1).passed() && touches(0.17, 1, 1, 0.1).passed(), "less than two cells deep, but no more than a cell and a long time step");
}

// The end is what counts, but on the way there the obstacle is in the way.
HJB_TEST(audit_minds_the_obstacle_on_the_way_to_the_end) {
    Model m;
    const Expr x = m.state("x");
    m.rate(x, 1.0);
    const auto claim = [&](double side) { return audit(Claim(reach(m, abs(x - 2) - 0.5).keepOut(abs(x - side) - 0.2).atTheEndOnly(), 2, [](const Vector&) { return -0.1; }, [](const Vector&, double) { return BestInputs{}; }), box({-0.3}, {0.3})); };
    const AuditResult through = claim(1), beside = claim(9);
    CHECK(through.broken == 400 && std::fabs(through.worst_break - 0.3) < 0.01 && beside.passed(), "%s", through.text().c_str());
}

// x^2 + y^2 - 1 is steep far away, where a time step changes it by more than it is deep in the middle. That is no
// excuse for going through the middle. x' = 8, and the answer knows nothing of the disc.
HJB_TEST(audit_of_a_formula_that_is_steep_elsewhere) {
    Model m;
    const Expr x = m.state("x"), y = m.state("y");
    m.rate(x, 8.0);
    m.rate(y, m.control("u", Interval{-1, 1}));
    const hjb::Grid g = hjb::Grid::create(2, {-21, -5}, {21, 5}, {169, 41}, {C, C});
    AuditOptions o = box({-20, -0.5}, {-15, 0.5});
    for (const Expr& disc : {hypot(x, y) - 1, x * x + y * y - 1}) {
        SolutionData way = settled(reach(m, 20 - x).keepOut(disc), g, [](const double*) { return -1; }), past = settled(avoid(m, disc), g, [](const double*) { return 1; });
        way.arrivals = sample(g, [](const double* z) { return std::fmax((20 - z[0]) / 8, 0); });
        for (SolutionData* d : {&way, &past}) {
            d->steepness = 1;
            const AuditResult r = audit(*makeSolution(*d), o);
            CHECK(r.guaranteed == 400 && r.broken == 400 && r.worst_break > 0.98, "%s", r.text().c_str());
        }
    }
}

// The time of the arrival is a promise too, against any disturbance. x' = u with |u| <= 1 takes |x| - 0.5 to |x| <= 0.5.
HJB_TEST(audit_of_arrival_times) {
    Model m;
    const Expr x = m.state("x");
    m.rate(x, m.control("u", Interval{-1, 1}));
    const auto off = [&](double factor, double shift = 0) {
        SolutionData d = settled(reach(m, abs(x) - 0.5), hjb::Grid::create(1, {-10}, {10}, {201}, {C}), [](const double*) { return -0.5; });
        d.settled = false;   // without kept times, which the arrival time makes unnecessary
        d.arrivals = sample(d.grid, [=](const double* z) { return std::fmax(factor * std::fmax(std::fabs(z[0]) - 0.5, 0) + shift, 0); });
        return audit(*makeSolution(d));
    };
    const AuditResult right = off(1), fast = off(0.5), slow = off(2);
    CHECK(right.passed() && right.guaranteed == 2000 && right.mistimed == 0, "%s", right.text().c_str());
    CHECK(!fast.passed() && fast.broken == 0 && fast.mistimed > 1000 && contains(fast.text(), "another time than arrival() says") && contains(fast.text(), "arrival times, or a reduction behind them, are probably wrong"), "half the time: %s", fast.text().c_str());
    CHECK(!slow.passed() && slow.broken == 0 && slow.mistimed > 1000, "twice the time: %s", slow.text().c_str());
    CHECK(!off(1.2).passed() && !off(0.8).passed() && off(1.03).mistimed == 0 && off(0.97).mistimed == 0 && off(1, 0.05).mistimed == 0 && off(1, -0.05).mistimed == 0,
          "off by a fifth is found, and neither 3 %% nor half a cell is a mistake: %d, %d, %d, %d", off(1.03).mistimed, off(0.97).mistimed, off(1, 0.05).mistimed, off(1, -0.05).mistimed);

    // Against a gust that the answer does not know, the arrival can take longer, and only the random disturbances show it.
    const Shore s;
    Claim calm(reach(s.m, abs(s.x) - 0.5), kInf, [](const Vector&) { return -0.1; }, [](const Vector& z, double) { return BestInputs{{{"u", {-sign(z[0])}}}, {{"d", {0}}}}; });
    calm.arrival_ = [](const Vector& z) { return std::fmax(std::fabs(z[0]) - 0.5, 0); };
    AuditOptions o = box({-3}, {3});
    const AuditResult gusty = audit(calm, o);
    o.random_disturbances = 0;
    CHECK(gusty.broken == 0 && gusty.mistimed > 0.2 * gusty.guaranteed && audit(calm, o).mistimed == 0, "%s", gusty.text().c_str());
    calm.arrival_ = [](const Vector&) { return kNaN; };
    CHECK(audit(calm, o).mistimed == audit(calm, o).guaranteed, "a time that is not a number");
    // A gust that helps is no reason to call it wrong.
    o.random_disturbances = 2;
    calm.in_ = Shore::towards(1);
    calm.arrival_ = [](const Vector& z) { return std::fmax(std::fabs(z[0]) - 0.5, 0) / 0.5; };
    CHECK(audit(calm, o).passed() && audit(calm, o).mistimed == 0, "%s", audit(calm, o).text().c_str());
}

// Inputs that hold the state just before the target. That is within the tolerance of a cell, but the promise is to arrive.
HJB_TEST(audit_of_a_state_that_stops_before_the_target) {
    const Shore s(0.0);
    Claim almost(reach(s.m, abs(s.x) - 0.5), 4, [](const Vector&) { return -0.1; }, [](const Vector& z, double) { return BestInputs{{{"u", {std::fabs(z[0]) > 0.55 ? -sign(z[0]) : 0}}}, {{"d", {0}}}}; });
    almost.arrival_ = [](const Vector& z) { return std::fmax(std::fabs(z[0]) - 0.5, 0); };
    AuditOptions o = box({-3}, {3});
    o.tolerance = 0.1;
    const AuditResult r = audit(almost, o);
    CHECK(!r.passed() && r.broken == 0 && r.mistimed > 0.7 * r.guaranteed && contains(r.text(), "or stopped just short of it"), "%s", r.text().c_str());
}

// The time step of the simulation follows from that of the solve: a third of it. With 0.01 s for every problem, one that lasts for hours took
// minutes. If it is not known, a state may move by a thousandth of the box.
HJB_TEST(audit_chooses_its_time_step) {
    for (const double speed : {1.0, 0.001}) {
        Model m;
        const Expr x = m.state("x");
        m.rate(x, m.control("u", Interval{-speed, speed}));
        SolutionData d = settled(stay(m, abs(x) - 1), hjb::Grid::create(1, {-2}, {2}, {41}, {C}), [](const double* z) { return std::fabs(z[0]) - 1; });
        d.horizon = 10 / speed;
        d.steps = 100;
        const AuditResult r = audit(*makeSolution(d));
        CHECK(r.passed() && std::fabs(r.time_step * speed - 0.1 / 3) < 1e-4 && contains(r.text(), "in time steps of " + std::string(speed == 1 ? "0.033 s" : "33 s")), "%g m/s: %s", speed, r.text().c_str());
        d.steps = 0;
        CHECK(std::fabs(audit(*makeSolution(d)).time_step * speed - 0.004) < 1e-5, "%g s", audit(*makeSolution(d)).time_step);
    }
}

// The best disturbance is the answer's own. If it does not know that there is one, the random ones are left.
HJB_TEST(audit_tries_random_disturbances) {
    const Shore s;
    const Claim calm(avoid(s.m, 1 - abs(s.x)), 1, [](const Vector& z) { return 1 - std::fabs(z[0]); }, [](const Vector&, double) { return BestInputs{{{"u", {0}}}, {{"d", {0}}}, {{"u", false}, {"d", false}}}; });
    AuditOptions o = box({-1}, {1});
    o.time_step = 0.01;
    const AuditResult two = audit(calm, o);
    o.random_disturbances = 0;
    const AuditResult none = audit(calm, o);
    CHECK(none.passed() && none.worst_break == 0 && two.broken > 0.5 * two.guaranteed && two.worst_break > 0.4, "without: %d broken; with two: %d of %d, by up to %.2f", none.broken, two.broken, two.guaranteed, two.worst_break);
}

// The limits of the model hold, also where they depend on the state, whatever an answer recommends.
HJB_TEST(audit_keeps_the_limits) {
    Model m;
    const Expr x = m.state("x"), y = m.state("y");
    const auto u = m.control("u", Ball{2, 0.5 + 0.1 * abs(x)});
    m.rate(x, u[0]);
    m.rate(y, u[1] + m.disturbance("d", Interval{-0.1 * abs(y), 0.2 * abs(y)}));
    // Gets nearer to y = 0 at 0.8 |u| - 0.2 |y| >= 0.8 * 0.5 - 0.2 * 1 = 0.2, but not at once.
    const Problem p = reach(m, abs(y) - 0.2);
    const auto strong = [&](double size, double time) {
        return Claim(p, time, [](const Vector&) { return -0.1; }, [=](const Vector& z, double) { return BestInputs{{{"u", {0, -size * sign(z[1])}}}, {{"d", {9 * sign(z[1])}}}}; });
    };
    const AuditOptions o = box({-1, -1}, {1, 1});
    // y' = -0.5 + 0.2 y from 1: at 0.2 after 5 ln(0.46 / 0.3) = 2.14 s for x = 0.
    CHECK(audit(strong(0.7, 2.2), o).passed() && !audit(strong(0.7, 1.5), o).passed(), "in 2.2 s, but not in 1.5");
    CHECK(audit(strong(100, 1.5), o).broken == audit(strong(0.7, 1.5), o).broken, "asking for more than the limits does not help");
}

// Limits that open over time: with |u| <= t the way to 0 is t^2 / 2. And ones that end: with |u| <= sqrt(x), nobody knows what
// happens below 0.
HJB_TEST(audit_uses_the_limits_of_the_moment) {
    const auto down = [](const Vector&, double) { return BestInputs{{{"u", {-1}}}, {}}; };
    Model m;
    const Expr x = m.state("x");
    m.rate(x, m.control("u", Interval{-m.time(), m.time()}));
    const auto reaches = [&](double way) { return audit(Claim(reach(m, x), 1, [=](const Vector& z) { return z[0] - way; }, down), box({0}, {1})); };
    CHECK(reaches(0.5).passed() && !reaches(0.7).passed(), "within a second it gets 0.5 far: %s", reaches(0.5).text().c_str());
    Model n;
    const Expr y = n.state("y");
    n.rate(y, n.control("u", Interval{-sqrt(y), sqrt(y)}) - 0.1);
    const AuditResult ends = audit(Claim(avoid(n, y + 1), 5, [](const Vector&) { return 0.5; }, down), box({0.1}, {1}));
    CHECK(ends.passed() && ends.left_grid == 400, "%s", ends.text().c_str());
}

HJB_TEST(audit_keeps_states_within_their_limits) {
    // A follower at speed 1.5 gains on a vehicle whose speed v ends at 1.
    Model m;
    const Expr gap = m.state("gap"), v = m.state("v");
    m.rate(gap, v - 1.5);
    m.rate(v, m.control("u", Interval{-1, 1}));
    m.saturate(v, 0, 1);
    const auto claim = [&](bool limited) {
        return Claim(avoid(m, gap), 2, [=](const Vector& z) {
            const double to_top = 1 - z[1];
            return limited ? z[0] - to_top * to_top / 2 - 0.5 * 2 : z[0] - std::pow(1.5 - z[1], 2) / 2;
        }, [](const Vector&, double) { return BestInputs{{{"u", {1}}}, {}}; });
    };
    const AuditResult right = audit(claim(true), box({0, 0}, {3, 1})), wrong = audit(claim(false), box({0, 0}, {3, 1}));
    CHECK(right.passed() && right.guaranteed > 100 && right.not_guaranteed > 100 && right.too_pessimistic == 0 && right.worst_break < 1e-4, "with the top speed: %s", right.text().c_str());
    CHECK(!wrong.passed() && wrong.worst_break > 0.8, "without: %s", wrong.text().c_str());
}

// After Solver::set(), an answer counts on other numbers than those in the model: also in a table that
// only the set uses.
HJB_TEST(audit_uses_the_data_of_the_solve) {
    Model m;
    const Expr x = m.state("x"), speed = m.parameter("speed", 1.0);
    const hjb::Field wind("wind", {{-9, 9, 2}}, {0, 0}), edge("edge", {{-9, 9, 2}}, {0, 0});
    m.rate(x, wind({x}) - speed + m.time());
    const Problem p = avoid(m, x - edge({x}));
    const hjb::Grid g = hjb::Grid::create(1, {-1}, {9}, {101}, {C});
    // x' = 1 - 3 + t for 1 s: loses 1.5. The edge is at 2.
    SolutionData d = blank(p, g);
    d.values = sample(g, [](const double* z) { return z[0] - 2 - 1.5; });
    d.kept_times = {0};
    d.kept = {sample(g, [](const double* z) { return z[0] - 2; })};
    d.horizon = 1;
    d.time_varying = true;
    d.parameters = {3};
    d.fields = {{1, 1}, {2, 2}};
    const AuditResult right = audit(*makeSolution(d));
    CHECK(right.passed() && right.guaranteed > 800 && right.not_guaranteed > 400 && right.too_pessimistic == 0 && right.worst_break < 1e-9, "%s", right.text().c_str());
    const auto broken = [&](double parameter, double blow, double place) {
        d.parameters = {parameter};
        d.fields = {{blow, blow}, {place, place}};
        return audit(*makeSolution(d)).broken;
    };
    CHECK(broken(4, 1, 2) > 0 && broken(3, 0, 2) > 0 && broken(3, 1, 3) > 0, "each of the three matters");
}

HJB_TEST(audit_does_not_depend_on_threads) {
    const Shore s;
    const auto run = [&](int slow, std::uint64_t seed) {
        const Claim c(avoid(s.m, 1 - abs(s.x)), 1, [](const Vector& z) { return 1 - std::fabs(z[0]) + 0.2 * std::fmax(-z[0], 0); }, [=](const Vector& z, double) {
            if (slow && int(1e6 * std::fabs(z[0])) % slow == 0) std::this_thread::sleep_for(std::chrono::microseconds(300));
            return Shore::towards(1)(z, 0);
        });
        AuditOptions o = box({-1}, {1}, 200);
        o.seed = seed;
        o.time_step = 0.05;
        o.tolerance = 0.03;
        return audit(c, o);
    };
    const AuditResult a = run(0, 1);
    CHECK(a.broken > 50 && a.broken < 150 && same(a, run(7, 1)) && same(a, run(3, 1)), "threads that take their time change nothing: %d broken", a.broken);
    CHECK(run(0, 2).examples != a.examples, "another seed does");
    // If something throws, that is what the first of the starts throws, also if others were faster.
    const auto thrown = [&](int states) {
        const Claim c(avoid(s.m, 1 - abs(s.x)), 1, [](const Vector&) { return 0.5; }, [=](const Vector& z, double) -> BestInputs {
            if (states > 1) std::this_thread::sleep_for(std::chrono::microseconds(int(3000 * std::fabs(z[0]))));
            throw std::runtime_error(std::to_string(z[0]));
        });
        return message<std::runtime_error>([&] { audit(c, box({-1}, {1}, states)); });
    };
    int others = 0;
    for (int n = 0; n < 5; ++n) others += thrown(100) != thrown(1);
    CHECK(others == 0, "%d of 5 times another start: %s", others, thrown(1).c_str());
    bool sorted = a.examples.size() == 10;   // the claim is off by 0.2 |x| for x < 0
    for (std::size_t i = 1; i < a.examples.size(); ++i) sorted = sorted && a.examples[i - 1][0] <= a.examples[i][0];
    CHECK(sorted && a.examples[0][0] < -0.9, "ten examples, the worst first: %.3f", a.examples[0][0]);
}

// Outside the grid nothing is promised: a way to a target that leads there proves nothing.
HJB_TEST(audit_stops_at_the_edge_of_the_grid) {
    Model m;
    const Expr x = m.state("x");
    m.rate(x, 1.0);
    const hjb::Grid g = hjb::Grid::create(1, {-2}, {1}, {61}, {C});
    const auto answer = [&](const Problem& p, const std::function<double(const double*)>& v) {
        SolutionData d = settled(p, g, v);
        if (p.goal() == Goal::Reach) d.arrivals = sample(g, [&](const double* z) { return v(z) <= 0 ? std::fmax(3 - z[0], 0) : kInf; });
        return makeSolution(d);
    };
    const AuditResult way = audit(*answer(reach(m, 3 - x), [](const double*) { return -0.5; }));
    CHECK(way.passed() && way.guaranteed == 2000 && way.left_grid == 2000 && contains(way.text(), "left the grid before the end") && contains(way.text(), "was not tested"), "%s", way.text().c_str());
    // But what went wrong before stays wrong.
    const AuditResult hit = audit(*answer(avoid(m, abs(x) - 0.3), [](const double*) { return 0.5; }));
    CHECK(hit.broken > 1000 && hit.left_grid == 2000 && hit.worst_break > 0.75, "%s", hit.text().c_str());
    // Who gets out of danger mostly leaves the grid. That it got to a state that is safe for ever still counts.
    Model line;
    const Expr y = line.state("y");
    line.rate(y, line.control("u", Interval{-1, 1}));
    const auto kept_away = [&](double by) { return audit(*makeSolution(settled(avoid(line, abs(y) - 1), hjb::Grid::create(1, {-3}, {3}, {121}, {C}), [=](const double* q) { return std::fabs(q[0]) - by; }))); };
    const AuditResult right = kept_away(1), careful = kept_away(1.5);
    CHECK(right.too_pessimistic == 0 && right.left_grid > 1900 && careful.too_pessimistic > 200, "%d and %d did better, %d left", right.too_pessimistic, careful.too_pessimistic, right.left_grid);
    // V where it leaves is all that it is promised from there on. That is 0.03 here, and not more than a state from which -0.03 was promised.
    struct Room : Claim {
        using Claim::Claim;
        BestInputs inputs(const Vector& x, double left) const override { return std::fabs(x[0]) > 3 ? throw std::out_of_range("outside") : Claim::inputs(x, left); }
    };
    const auto leaves = [&](double promise, double sign = 1, double time = kInf) {
        AuditOptions o = box({-2}, {2});
        o.tolerance = 0.1;
        return audit(Room(sign > 0 ? avoid(line, abs(y) - 1) : stay(line, 1 - abs(y)), time, [=](const Vector& z) { return sign * (std::fabs(z[0]) > 2.5 ? promise : -0.03); }, Shore::towards(-1), 0.02), o).too_pessimistic;
    };
    CHECK(leaves(0.03) == 0 && leaves(1) > 100 && leaves(0.03, -1) == 0 && leaves(1, -1) == leaves(1), "%d and %d did better, and %d and %d if that is where to stay", leaves(0.03), leaves(1), leaves(0.03, -1), leaves(1, -1));
    CHECK(leaves(1, 1, 5) == 0, "an answer for 5 s says nothing about V later: %d", leaves(1, 1, 5));
    // A guaranteed state that leaves where V is lower has not broken a promise: V may be too careful there.
    AuditOptions near_edge = box({1.6}, {2});
    const AuditResult lower = audit(Room(avoid(line, abs(y) - 1), kInf, [](const Vector& z) { return std::fabs(z[0]) > 2.5 ? 0.03 : 0.5; }, Shore::towards(-1), 0.02), near_edge);
    CHECK(lower.passed() && lower.guaranteed == 400 && lower.left_grid > 100, "%s", lower.text().c_str());
    const AuditResult error = audit(*makeSolution(settled(worst(line, y), hjb::Grid::create(1, {-3}, {3}, {121}, {C}), [](const double* q) { return q[0]; })));
    CHECK(error.passed() && error.left_grid > 1000, "a largest error has no verdict: %s", error.text().c_str());
    // The formulas can end as well.
    Model root;
    const Expr z = root.state("z");
    root.rate(z, -0.5 - sqrt(z));
    const AuditResult undefined = audit(Claim(avoid(root, z + 1), 3, [](const Vector&) { return 1.0; }, [](const Vector&, double) { return BestInputs{}; }), box({0}, {1}));
    CHECK(undefined.passed() && undefined.left_grid == 400, "where the rates are not defined: %s", undefined.text().c_str());
    const AuditResult nowhere = audit(*answer(avoid(m, 3 - x), [](const double* z) { return 3 - z[0]; }), box({5}, {6}));
    CHECK(!nowhere.passed() && nowhere.states == 0 && contains(nowhere.text(), "nothing was tested"), "%s", nowhere.text().c_str());
}

// Settled means for ever, so it runs three times as long as the solve did. Within that time the drift is too
// slow to show.
HJB_TEST(audit_runs_long_enough) {
    Model m;
    const Expr x = m.state("x");
    m.rate(x, -0.1);
    SolutionData d = settled(avoid(m, x), hjb::Grid::create(1, {-1}, {9}, {101}, {C}), [](const double* z) { return z[0] - 0.4; });
    d.horizon = 4;
    const Answer a = makeSolution(d);
    AuditOptions o = box({0}, {5});
    const AuditResult whole = audit(*a, o);
    o.duration = 4;
    CHECK(!whole.passed() && std::fabs(whole.worst_break - 0.8) < 1e-6 && audit(*a, o).passed(), "12 s: missed by %.3f, 4 s: by nothing", whole.worst_break);
    // In a shorter run than the solve, what has not gone wrong yet still can, and who has not arrived is only late.
    d.values = sample(d.grid, [](const double* z) { return z[0] - 0.4; });
    o.duration = 1;
    const AuditResult brief = audit(*makeSolution(d), o);
    CHECK(brief.passed() && brief.not_guaranteed > 20 && brief.too_pessimistic == 0, "1 s of 4 s: %s", brief.text().c_str());
    SolutionData way = settled(reach(m, x), d.grid, [](const double* z) { return std::fmax(z[0] - 1, -0.1); });
    way.arrivals = sample(d.grid, [](const double* z) { return z[0] <= 1 ? std::fmax(10 * z[0], 0) : kInf; });
    const AuditResult late = audit(*makeSolution(way), o);
    CHECK(late.passed() && late.guaranteed > 20, "1 s of 10 s: %s", late.text().c_str());
    // An answer that does not say how long it took: the slowest state needs 50 s to cross the box.
    const Claim c(avoid(m, x), kInf, [](const Vector& z) { return z[0] - 0.4; }, [](const Vector&, double) { return BestInputs{}; });
    AuditOptions coarse = box({0}, {5});
    coarse.time_step = 0.5;
    CHECK(std::fabs(audit(c, coarse).worst_break - 14.6) < 1e-6, "150 s: missed by %.3f", audit(c, coarse).worst_break);
    // The same with an input that can also stand still, and a state so slow that ten thousand steps have to do.
    for (const double speed : {0.1, 0.001}) {
        Model n;
        const Expr y = n.state("y");
        n.rate(y, n.control("u", Interval{-speed, 0}));
        const AuditResult r = audit(Claim(avoid(n, y), kInf, [](const Vector& z) { return z[0] + 9; }, [=](const Vector&, double) { return BestInputs{{{"u", {-speed}}}, {}}; }), coarse);
        CHECK(std::fabs(r.worst_break - 9 - (speed == 0.1 ? 15 : 5)) < 1e-6, "%g m/s: missed by %.3f", speed, r.worst_break);
    }
}

// The inputs stay constant for a time step. With 20 per second, a state overshoots by up to 0.2 in that time, which is
// not the fault of the answer.
HJB_TEST(audit_tolerance) {
    Model m;
    const Expr x = m.state("x");
    m.rate(x, m.control("u", Interval{-20, 20}));
    const Answer a = makeSolution(settled(stay(m, abs(x) - 1), hjb::Grid::create(1, {-2}, {2}, {161}, {C}), [](const double* z) { return std::fabs(z[0]) - 1; }));
    AuditOptions o = box({-1.5}, {1.5});
    o.duration = 1;
    o.time_step = 0.01;
    const AuditResult usual = audit(*a, o);
    o.tolerance = 0.05;
    const AuditResult strict = audit(*a, o);
    CHECK(usual.passed() && usual.worst_break > 0.1 && !strict.passed() && strict.worst_break == usual.worst_break, "missed by %.3f, more than 0.05 but less than a step", usual.worst_break);
    o.tolerance = 0.001;
    CHECK(audit(*a, o).guaranteed > usual.guaranteed, "%d states are guaranteed with a margin of 0.001, %d with half a cell", audit(*a, o).guaranteed, usual.guaranteed);
    o.tolerance = 0.5;
    CHECK(audit(*a, o).guaranteed == usual.guaranteed, "a large tolerance does not hide states");

    // x' = x for a second makes V three times as steep as the set. It is off by 0.2, and a cell changes the set by 0.1.
    Model grows;
    const Expr y = grows.state("y");
    grows.rate(y, y);
    SolutionData e = settled(avoid(grows, 5 - y), hjb::Grid::create(1, {0}, {10}, {101}, {C}), [](const double* q) { return 5.2 - std::exp(1.0) * q[0]; });
    e.horizon = 1.0 / 3;   // of which three times are run
    AuditOptions small = box({0}, {2.5});
    small.time_step = 0.001;
    CHECK(audit(*makeSolution(e), small).passed() && audit(*makeSolution(e), small).worst_break > 0.19, "V is off by %.3f, less than its change over a cell", audit(*makeSolution(e), small).worst_break);

    // Off by 0.1, that is more than half a step of the set, 0.05, and less than half of what V changes over a cell, 0.14.
    e.values = settled(avoid(grows, 5 - y), e.grid, [](const double* q) { return 5.1 - std::exp(1.0) * q[0]; }).values;
    const AuditResult little = audit(*makeSolution(e), small);
    CHECK(little.passed() && little.short_by_half > 0.9 * little.guaranteed, "%d of %d promise more than half a step of the set too much", little.short_by_half, little.guaranteed);

    // One cell: V is off by 0.04 everywhere, and a cell is 0.1 or 0.025.
    Model still;
    const Expr z = still.state("z");
    still.rate(z, 0);
    for (const int points : {21, 81}) {
        const Answer off = makeSolution(settled(avoid(still, z), hjb::Grid::create(1, {-1}, {1}, {points}, {C}), [](const double* q) { return q[0] + 0.04; }));
        CHECK(audit(*off).passed() == (points == 21), "%d points: %d broken", points, audit(*off).broken);
    }
    // Half a cell: an answer that is off by more from most states is within the tolerance, but the text says so.
    for (const double error : {0.04, 0.06}) {
        const AuditResult r = audit(*makeSolution(settled(avoid(still, z), hjb::Grid::create(1, {-1}, {1}, {21}, {C}), [&](const double* q) { return q[0] + error; })));
        const std::string text = r.text();
        const bool much = error > 0.05;
        CHECK(r.passed() && (r.short_by_half > 0.9 * r.guaranteed) == much && contains(text, "half a grid step too much") == much && contains(text, "too few points") == much, "off by %.2f: %d of %d, '%s'", error, r.short_by_half, r.guaranteed, text.c_str());
    }
}

HJB_TEST(audit_refuses_bad_options) {
    const Braking s;
    SolutionData d = settled(s.p, s.g, Braking::value);
    const Answer settled_one = makeSolution(d);
    d.settled = false;
    d.kept = {d.values};
    d.kept_times = {0};
    d.horizon = 1;
    const Answer timed = makeSolution(d);
    d.kept.clear();
    d.kept_times.clear();
    const Answer bare = makeSolution(d);
    const struct { const char* part; Answer a; std::function<void(AuditOptions&)> change; } cases[] = {
        {"states must be positive", settled_one, [](AuditOptions& o) { o.states = 0; }},
        {"random_disturbances", settled_one, [](AuditOptions& o) { o.random_disturbances = -1; }},
        {"time_step must be positive", settled_one, [](AuditOptions& o) { o.time_step = 0; }},
        {"time_step must be positive", settled_one, [](AuditOptions& o) { o.time_step = kNaN; }},
        {"too long for 1 s", timed, [](AuditOptions& o) { o.time_step = 0.3; }},
        {"too short", settled_one, [](AuditOptions& o) { o.time_step = 1e-12; }},
        {"tolerance", settled_one, [](AuditOptions& o) { o.tolerance = kNaN; }},
        {"duration must be positive", settled_one, [](AuditOptions& o) { o.duration = 0; }},
        {"duration must be positive", settled_one, [](AuditOptions& o) { o.duration = kInf; }},
        {"for 1 s, so a duration of 2 s", timed, [](AuditOptions& o) { o.duration = 2; }},
        {"2 entries, got 1 and 2", settled_one, [](AuditOptions& o) { o.lo = {0}; o.hi = {1, 1}; }},
        {"2 entries, got 2 and 0", settled_one, [](AuditOptions& o) { o.lo = {0, 0}; }},
        {"from 1 to 0 in 'v'", settled_one, [](AuditOptions& o) { o.lo = {0, 1}; o.hi = {1, 0}; }},
        {"in 'x'", settled_one, [](AuditOptions& o) { o.lo = {kNaN, 0}; o.hi = {1, 1}; }}};
    for (const auto& c : cases) {
        AuditOptions o;
        c.change(o);
        const std::string text = message<std::invalid_argument>([&] { audit(*c.a, o); });
        CHECK(contains(text, c.part) && contains(text, "audit(): "), "%s", text.c_str());
    }
    const std::string keep = message<std::logic_error>([&] { audit(*bare); });
    CHECK(contains(keep, "audit(): the answer is for 1 s and has not settled") && contains(keep, "SolverOptions::keep") && contains(keep, "solveUntilSettled()"), "%s", keep.c_str());
    d.kept = {d.values};
    d.kept_times = {0.5};
    AuditOptions half;
    CHECK(throws<std::invalid_argument>([&] { audit(*makeSolution(d), half); }) && (half.duration = 0.4, !throws<std::exception>([&] { audit(*makeSolution(d), half); })), "V from 0.5 s to go on is enough for the first 0.4 s");
    const Claim elsewhere(s.p, 1, [](const Vector&) { return 1.0; }, [](const Vector&, double) { return BestInputs{}; });
    CHECK(contains(message<std::invalid_argument>([&] { audit(elsewhere); }), "AuditOptions::lo and hi"), "no grid, no box");
    CHECK(contains(message<std::invalid_argument>([&] { audit(elsewhere, box({0, 0}, {1, 1})); }), "no value for 'u'"), "an input without a recommendation");
    const Claim lost(s.p, 1, [](const Vector&) { return 1.0; }, [](const Vector&, double) { return BestInputs{{{"u", {kNaN}}}, {}}; });
    CHECK(contains(message<std::invalid_argument>([&] { audit(lost, box({0, 0}, {1, 1})); }), "'u' that is not a finite number"), "NaN as a recommendation");
    CHECK(contains(message<std::invalid_argument>([&] { audit(Claim(s.p, 1, [](const Vector&) { return kNaN; }, [](const Vector&, double) { return BestInputs{}; }), box({0, 0}, {1, 1})); }), "V that is not a number"), "NaN as V");
    Claim half_known(s.p, 1, [](const Vector&) { return 1.0; }, [](const Vector&, double) { return BestInputs{}; });
    half_known.width_ = kNaN;
    CHECK(contains(message<std::invalid_argument>([&] { audit(half_known, box({0, 0}, {1, 1})); }), "V that is not a number"), "NaN as one of its bounds");
    AuditResult r;
    CHECK(!r.passed(), "an audit without states has not passed");
    r.states = r.not_guaranteed = 100;
    CHECK(!r.passed() && contains(r.text(), "no promise was tested") && !contains(r.text(), "Nothing contradicts"), "nor has one in which nothing was promised");
    // A reach problem has to run to its end.
    Shore shore;
    const Claim target(reach(shore.m, shore.x), 1, [](const Vector& z) { return z[0] - 0.5; }, Shore::towards(1));
    AuditOptions o = box({0}, {1});
    o.duration = 0.5;
    CHECK(contains(message<std::invalid_argument>([&] { audit(target, o); }), "0.5 s does not test it"), "half of the time");
}
