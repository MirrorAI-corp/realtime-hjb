// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Mirror AI, Corp.

// The safety filter and the optimisation problem in it, against closed forms and against random
// inputs. The values are given by formulas, so no solver and no GPU are needed.

#include "hand_made.hpp"

#include "../src/detail/closest_input.hpp"

#include <hjb/filter.hpp>

#include <chrono>

using namespace test;
using hjb::FilterResult;
using hjb::InputValues;
using hjb::SafetyFilter;
using hjb::detail::ClosestInput;
using hjb::detail::closestInput;
using hjb::detail::HalfSpace;

namespace {

using Values = std::vector<std::shared_ptr<const hjb::ValueFunction>>;

double dot(const Vector& a, const Vector& b) {
    double sum = 0;
    for (std::size_t i = 0; i < a.size(); ++i) sum += a[i] * b[i];
    return sum;
}

/// Where w is, for balls of the given sizes: the length of its longest part.
double longest(const std::vector<int>& sizes, const Vector& w) {
    double most = 0;
    std::size_t i = 0;
    for (const int size : sizes) {
        double squares = 0;
        for (const std::size_t end = i + std::size_t(size); i < end; ++i) squares += w[i] * w[i];
        most = std::fmax(most, std::sqrt(squares));
    }
    return most;
}
/// The most that a . w can be.
double reach(const std::vector<int>& sizes, const Vector& a) {
    double sum = 0;
    std::size_t i = 0;
    for (const int size : sizes) {
        const Vector part(a.begin() + std::ptrdiff_t(i), a.begin() + std::ptrdiff_t(i + std::size_t(size)));
        sum += std::sqrt(dot(part, part));
        i += std::size_t(size);
    }
    return sum;
}
Vector inBalls(Random& random, const std::vector<int>& sizes) {
    Vector w;
    for (const int size : sizes) {
        Vector part;
        for (int i = 0; i < size; ++i) part.push_back(random(-1, 1));
        const double length = std::sqrt(dot(part, part)), scale = random.below(2) || length > 1 ? 1 / length : 1;
        for (const double x : part) w.push_back(x * scale);
    }
    return w;
}
/// The least left side, each as a part of what w can change.
double least(const std::vector<int>& sizes, const std::vector<HalfSpace>& list, const Vector& w) {
    double least = kInf;
    for (const HalfSpace& c : list) least = std::fmin(least, (c.offset + dot(c.normal, w)) / reach(sizes, c.normal));
    return least;
}

/// A plane without rates.
struct Plane {
    Model m;
    Expr x = m.state("x"), y = m.state("y");
    hjb::Grid g = hjb::Grid::create(2, {-5, -5}, {5, 5}, {21, 21}, {C, C});
};

FilterResult apply(const Values& answers, const Vector& x, const InputValues& nominal, double rate = 1, double margin = 0) {
    return SafetyFilter(answers, rate, margin)(x, nominal);
}

/// Another class of answers, which offers only what ValueFunction asks for.
class Plain : public hjb::ValueFunction {
public:
    explicit Plain(Answer a) : a_(std::move(a)) {}
    const Problem& problem() const override { return a_->problem(); }
    double horizon() const override { return a_->horizon(); }
    bool settled() const override { return a_->settled(); }
    Bounds value(const Vector& x) const override { return a_->value(x); }
    Verdict verdict(const Vector& x, double margin) const override { return a_->verdict(x, margin); }
    Verdict verdictOverBox(const Vector& lo, const Vector& hi, double margin) const override { return a_->verdictOverBox(lo, hi, margin); }
    Vector gradient(const Vector& x) const override { return a_->gradient(x); }
    BestInputs inputs(const Vector& x, double remaining) const override { return a_->inputs(x, remaining); }
    ArrivalKind arrivalKind() const override { return a_->arrivalKind(); }
    double arrival(const Vector& x) const override { return a_->arrival(x); }
    std::string report() const override { return a_->report(); }

private:
    Answer a_;
};

} // namespace

// ---- the closest input ---------------------------------------------------------

// One constraint and one ball: go straight to the plane, and if that leaves the ball, to the circle
// in which the two meet.
HJB_TEST(closest_input_for_one_ball) {
    Random random(1);
    double worst = 0;
    int on_the_edge = 0, unchanged = 0;
    for (int n = 0; n < 5000; ++n) {
        const int size = 1 + random.below(3);
        const Vector wanted = inBalls(random, {size});
        Vector a;
        for (int i = 0; i < size; ++i) a.push_back(random(-1, 1));
        const double length = std::sqrt(dot(a, a)), offset = random(-1, 1) * length, left = offset + dot(a, wanted);
        Vector exact = wanted;
        if (left < 0) for (std::size_t i = 0; i < a.size(); ++i) exact[i] -= left / (length * length) * a[i];
        if (left < 0 && size > 1 && dot(exact, exact) > 1) {
            ++on_the_edge;
            const Vector plane = exact;
            Vector foot, along;
            for (const double x : a) foot.push_back(-offset / (length * length) * x);
            for (std::size_t i = 0; i < a.size(); ++i) along.push_back(plane[i] - foot[i]);
            const double rest = std::sqrt((1 - dot(foot, foot)) / dot(along, along));
            for (std::size_t i = 0; i < a.size(); ++i) exact[i] = foot[i] + rest * along[i];
        }
        const ClosestInput c = closestInput({size}, wanted, {{offset, a}});
        unchanged += left >= 0 && c.w == wanted;
        double error = c.feasible() && c.error == 0 ? 0 : 1;
        for (std::size_t i = 0; i < a.size(); ++i) error = std::fmax(error, std::fabs(c.w[i] - exact[i]));
        worst = std::fmax(worst, error);
    }
    CHECK(worst < 1e-8 && on_the_edge > 500 && unchanged > 1000, "largest error %.1e, %d on the edge of the ball, %d unchanged", worst, on_the_edge, unchanged);
}

// w is the closest point of a convex set if no point z of it has (wanted - w) . (z - w) > 0. Intervals and
// balls, one to five constraints, some of which only just leave room or contradict each other.
HJB_TEST(closest_input_for_several_constraints) {
    Random random(2);
    double violated = 0, outside = 0, better = 0, better_help = 0, error = 0, given_up = 0;
    int feasible = 0, impossible = 0, contradiction = 0, wrong = 0, several = 0;
    double searching = 0;
    for (int n = 0; n < 4000; ++n) {
        std::vector<int> sizes;
        for (int k = 1 + random.below(3); k > 0; --k) sizes.push_back(1 + random.below(3));
        const Vector wanted = inBalls(random, sizes), inside = inBalls(random, sizes);
        std::vector<HalfSpace> list;
        const double scale = std::pow(10, random(-6, 6));
        for (int j = 1 + random.below(5); j > 0; --j) {
            HalfSpace c{0, Vector(wanted.size())};
            for (double& x : c.normal) x = random.below(4) ? random(-scale, scale) : 0;
            const double most = reach(sizes, c.normal);
            c.offset = random.below(3) ? random(0, 0.3) * most - dot(c.normal, inside) : random(-1.2, 1) * most;
            if (!list.empty() && random.below(8) == 0) {   // the opposite of another one, with or without some room
                c = list.back();
                for (double& x : c.normal) x = -x;
                c.offset = -c.offset + (random.below(2) ? 1e-3 : 0) * most;
            }
            list.push_back(c);
        }
        const auto before = std::chrono::steady_clock::now();
        const ClosestInput c = closestInput(sizes, wanted, list);
        searching += std::chrono::duration<double>(std::chrono::steady_clock::now() - before).count();
        outside = std::fmax(outside, longest(sizes, c.w) - 1);
        for (const double x : c.w) wrong += !std::isfinite(x);
        impossible += c.impossible;
        contradiction += c.contradiction;

        // Those that some w satisfies, and the others.
        std::vector<HalfSpace> possible, others;
        bool no_influence = false;
        for (const HalfSpace& h : list) {
            const double most = reach(sizes, h.normal);
            if (most > 0) (h.offset >= -most * (1 + 1e-7) ? possible : others).push_back(h);
            else no_influence = no_influence || h.offset < 0;
        }
        wrong += c.impossible != (!others.empty() || no_influence);
        const double left = possible.empty() ? kInf : least(sizes, possible, c.w);
        if (c.feasible()) {
            ++feasible;
            several += c.error > 0;
            error = std::fmax(error, c.error);
        }
        if (!c.contradiction) violated = std::fmax(violated, -left);
        for (int k = 0; k < 300; ++k) {
            // Anywhere, or close to the result.
            Vector z = inBalls(random, sizes);
            const double share = random.below(2) ? 1 : std::pow(10, random(-4, 0));
            for (std::size_t i = 0; i < z.size(); ++i) z[i] = c.w[i] + share * (z[i] - c.w[i]);
            const double now = possible.empty() ? kInf : least(sizes, possible, z);
            if (c.contradiction) given_up = std::fmax(given_up, now - left);
            else if (now >= 0 && c.impossible && !others.empty()) better_help = std::fmax(better_help, least(sizes, others, z) - least(sizes, others, c.w));
            else if (now >= 0 && c.feasible()) {
                double gain = 0;
                for (std::size_t i = 0; i < z.size(); ++i) gain += (wanted[i] - c.w[i]) * (z[i] - c.w[i]);
                better = std::fmax(better, gain);
            }
        }
    }
    CHECK(wrong == 0 && outside < 1e-12 && violated < 1e-6, "%d wrong; at most %.1e outside a ball and %.1e short of a constraint", wrong, outside, violated);
    CHECK(better < 1e-6 && error < 0.1 && several > 200, "%d feasible, %d of them with more than one active constraint: no input is closer by %.1e, claimed error up to %.1e", feasible, several, better, error);
    CHECK(given_up < 1e-5 && better_help < 1e-5 && impossible > 300 && contradiction > 100, "%d impossible, %d contradict each other: no input helps more by %.1e and %.1e", impossible, contradiction, better_help, given_up);
    CHECK(searching / 4000 < 1e-3, "%.1f us each", 1e6 * searching / 4000);
}

HJB_TEST(closest_input_at_a_corner) {
    // w_0 >= 0.3 and w_1 >= 0.4 from (-1, 0) in a disc, and the same with a third input that has nothing to do with it.
    const std::vector<HalfSpace> corner = {{-0.3, {1, 0}}, {-0.4, {0, 1}}};
    const ClosestInput a = closestInput({2}, {-1, 0}, corner);
    CHECK(a.feasible() && std::fabs(a.w[0] - 0.3) < 1e-6 && std::fabs(a.w[1] - 0.4) < 1e-6 && a.error < 1e-4, "(%.7f, %.7f)", a.w[0], a.w[1]);
    const ClosestInput b = closestInput({2, 1}, {-1, 0, 1}, {{-0.3, {1, 0, 0}}, {-0.4, {0, 1, 0}}});
    CHECK(b.w[2] == 1, "an input that does not matter stays exactly as wanted: %.17g", b.w[2]);
    // w_0 >= 0.8 and w_1 >= 0.8 leave no room in a disc: the best is in the middle between them.
    const ClosestInput c = closestInput({2}, {-1, 0}, {{-0.8, {1, 0}}, {-0.8, {0, 1}}});
    CHECK(c.contradiction && !c.impossible && std::fabs(c.w[0] - std::sqrt(0.5)) < 1e-4 && std::fabs(c.w[1] - std::sqrt(0.5)) < 1e-4, "(%.4f, %.4f)", c.w[0], c.w[1]);
    // One that is lost does not take the input from one that can be saved.
    const ClosestInput d = closestInput({1}, {0}, {{-5, {1}}, {-0.5, {-1}}});
    CHECK(d.impossible && !d.contradiction && std::fabs(d.w[0] + 0.5) < 1e-6, "w = %.7f, limited to -0.5 by the second one", d.w[0]);
    const ClosestInput e = closestInput({2, 1}, {0.1, 0.2, 0.3}, {{-6, {3, 4, 0}}});
    CHECK(e.impossible && std::fabs(e.w[0] - 0.6) < 1e-12 && std::fabs(e.w[1] - 0.8) < 1e-12 && e.w[2] == 0.3, "a single one that is lost gets all that helps: (%.3f, %.3f), %.3f", e.w[0], e.w[1], e.w[2]);
    CHECK(closestInput({1}, {0.5}, {{-1, {0}}}).impossible && closestInput({1}, {0.5}, {{-1, {0}}}).w[0] == 0.5 && closestInput({1}, {0.5}, {{0, {0}}}).feasible() && closestInput({1}, {0.5}, {}).feasible(),
          "constraints without influence, and none");
    const ClosestInput f = closestInput({1}, {0}, {{-1, {0}}, {-0.2, {1}}}), g = closestInput({1}, {0}, {{-1e11, {1}}, {-1e11 - 0.5, {-1}}});
    CHECK(f.impossible && std::fabs(f.w[0] - 0.2) < 1e-6 && g.impossible && std::fabs(g.w[0] + 0.25) < 1e-6, "beside one without influence %.7f, and between two that are far from possible %.5f", f.w[0], g.w[0]);

    // Exact if one constraint is enough, whichever it is, and for the inputs without influence.
    Random random(4);
    int inexact = 0;
    for (int n = 0; n < 1000; ++n) {
        const Vector wanted = inBalls(random, {2, 3});
        const ClosestInput h = closestInput({2, 3}, wanted, {{0.4, {0.3, 0.4, 0, 0, 0}}, {-0.5 - wanted[0], {1, 0, 0, 0, 0}}});
        inexact += !std::equal(wanted.begin() + 2, wanted.end(), h.w.begin() + 2) || (h.feasible() && h.error != 0);
    }
    CHECK(inexact == 0, "%d of 1000 inexact", inexact);
}

// ---- one answer ----------------------------------------------------------------

// Braking: dV/dt = v - v u / 2 for v < 0, so u >= 2 - 2 rate (V - margin) / |v|. In a stay problem with the
// opposite formula, V has the other sign and the filter must do the same.
HJB_TEST(filter_brakes_as_much_as_needed) {
    const Braking s;
    const Problem same = stay(s.m, -s.x);
    const Answer v = makeSolution(settled(s.p, s.g, Braking::value)),
                 w = makeSolution(settled(same, s.g, [](const double* z) { return -Braking::value(z); }));
    const auto plain = std::make_shared<Plain>(v);
    const auto followed = std::dynamic_pointer_cast<const hjb::detail::Details>(v);
    Random random(3);
    int limited = 0, free = 0, lost = 0, differ = 0;
    double worst = 0;
    for (int n = 0; n < 3000; ++n) {
        const Vector z = {random(-0.9, 5), random(-2.9, -0.1)};
        const double rate = random(0.2, 3), margin = random(0, 0.5), wish = random(-2, 2);
        const double needed = 2 - 2 * rate * (Braking::value(z.data()) - margin) / -z[1];
        const FilterResult r = apply({v}, z, {{"u", {wish}}}, rate, margin), q = apply({w}, z, {{"u", {wish}}}, rate, margin), p = apply({plain}, z, {{"u", {wish}}}, rate, margin);
        const double u = r.control.at("u")[0];
        differ += u != q.control.at("u")[0] || r.feasible != q.feasible || r.changed != q.changed;
        differ += u != p.control.at("u")[0] && followed->slopeToFollow(z) == v->gradient(z);   // the other one does not know the flatter side of a kink
        differ += r.changed != (u != wish);
        if (std::fabs(needed - 2) < 0.03 * rate) continue;   // too close to call
        if (needed > 2) {
            ++lost;
            worst = std::fmax(worst, r.feasible || r.message.empty() ? 9 : std::fabs(u - 2));
        } else {
            wish >= needed ? ++free : ++limited;
            worst = std::fmax(worst, !r.feasible || !r.message.empty() ? 9 : std::fabs(u - std::fmax(needed, wish)) * -z[1]);
        }
    }
    CHECK(worst < 0.02 && limited > 300 && free > 300 && lost > 300, "at most %.4f from the exact input: %d limited, %d left alone, %d too late", worst, limited, free, lost);
    CHECK(differ == 0, "%d differences between avoid and stay, or with an answer that is no Solution", differ);
    const FilterResult far = apply({v}, {8, -1}, {{"u", {-2}}});
    CHECK(!far.changed && far.feasible && far.control.at("u")[0] == -2 && far.message.empty(), "far away the nominal input passes");
}

// Random systems with two inputs of the control and two disturbances, each an interval or a ball, one or two answers
// with linear V, and random questions. Everything is checked with Model::rates() alone: under the result, V falls no faster
// than allowed against any of the disturbances that are tried, and no input that is tried is as good and closer.
HJB_TEST(filter_on_random_systems) {
    Random random(6);
    double worst = 0, closer = 0, better = -kInf, beyond = 0;
    int infeasible = 0, changed = 0, tried = 0;
    for (int n = 0; n < 400; ++n) {
        const int dim = 1 + random.below(3);
        Model m;
        std::vector<Expr> x, rates;
        for (int i = 0; i < dim; ++i) {
            x.push_back(m.state("x" + std::to_string(i)));
            rates.push_back(random(-1, 1) + random(-0.3, 0.3) * x[0]);
        }
        struct Input { std::string name; bool control; int size; double centre, radius; };
        std::vector<Input> inputs;
        for (int k = 0; k < 4; ++k) {
            Input in{"w" + std::to_string(k), k < 2, 1 + random.below(3), 0, std::pow(10, random(-1, 1))};
            if (in.size == 1) in.centre = random(-1, 1) * in.radius;
            std::vector<Expr> w;
            const Interval limits{in.centre - in.radius, in.centre + in.radius};
            const Ball ball{in.size, in.radius};
            if (in.size == 1) w = {in.control ? m.control(in.name, limits) : m.disturbance(in.name, limits)};
            else w = in.control ? m.control(in.name, ball) : m.disturbance(in.name, ball);
            for (const Expr& component : w) for (Expr& r : rates) r += random(-1, 1) * (in.control ? 1 : 0.5) / in.radius * component;
            inputs.push_back(in);
        }
        for (int i = 0; i < dim; ++i) m.rate(x[std::size_t(i)], rates[std::size_t(i)]);
        std::array<double, hjb::kMaxDim> lo{}, hi{};
        std::array<int, hjb::kMaxDim> N{};
        std::array<hjb::BoundaryType, hjb::kMaxDim> edges{};
        lo.fill(-1);
        hi.fill(1);
        N.fill(21);
        edges.fill(C);
        const hjb::Grid g = hjb::Grid::create(dim, lo, hi, N, edges);
        struct Known { Vector slope; double height, sign; };
        std::vector<Known> known;
        Values answers;
        for (int k = random.below(2); k >= 0; --k) {
            Known a{{}, random(0, 1.5), random.below(2) ? 1.0 : -1.0};
            Expr set = a.sign * a.height;
            for (int i = 0; i < dim; ++i) {
                a.slope.push_back(random(-1, 1));
                set += a.slope.back() * x[std::size_t(i)];
            }
            const auto v = [&](const double* z) { double sum = a.sign * a.height; for (int i = 0; i < dim; ++i) sum += a.slope[std::size_t(i)] * z[i]; return sum; };
            answers.push_back(makeSolution(settled(a.sign > 0 ? avoid(m, set) : stay(m, set), g, v)));
            known.push_back(a);
        }
        Vector z;
        for (int i = 0; i < dim; ++i) z.push_back(random(-1, 1));
        const double rate = random(0.2, 3), margin = random(0, 0.3);
        const auto pick = [&](bool control) {
            InputValues out;
            for (const Input& in : inputs) if (in.control == control) for (const double w : inBalls(random, {in.size})) out[in.name].push_back(in.centre + in.radius * w);
            return out;
        };
        const auto distance = [&](const InputValues& a, const InputValues& b) {
            double sum = 0;
            for (const Input& in : inputs) if (in.control) for (std::size_t i = 0; i < std::size_t(in.size); ++i) sum += std::pow((a.at(in.name)[i] - b.at(in.name)[i]) / in.radius, 2);
            return std::sqrt(sum);
        };
        // The least of dV/dt + rate (V - margin) over the answers and over disturbances that include the worst one of each.
        std::vector<InputValues> gusts;
        for (const Known& a : known) {
            InputValues out;
            for (const Input& in : inputs) if (!in.control) {
                Vector pull;
                InputValues still;
                for (int i = 0; i < in.size; ++i) {
                    still[in.name] = Vector(std::size_t(in.size), in.centre);
                    const Vector before = m.rates(z, still);
                    still[in.name][std::size_t(i)] += in.radius;
                    pull.push_back(-a.sign * (dot(a.slope, m.rates(z, still)) - dot(a.slope, before)));
                }
                const double length = std::sqrt(dot(pull, pull));
                for (const double p : pull) out[in.name].push_back(in.centre + in.radius * p / length);
            }
            gusts.push_back(out);
        }
        for (int k = 0; k < 5; ++k) gusts.push_back(pick(false));
        const auto room = [&](const InputValues& u) {
            double least = kInf;
            for (const InputValues& gust : gusts) {
                InputValues all = u;
                all.insert(gust.begin(), gust.end());
                const Vector f = m.rates(z, all);
                for (const Known& a : known) least = std::fmin(least, a.sign * dot(a.slope, f) + rate * (a.height + a.sign * dot(a.slope, z) - margin));
            }
            return least;
        };
        const InputValues nominal = pick(true);
        const FilterResult r = SafetyFilter(answers, rate, margin)(z, nominal);
        const double left = room(r.control);
        for (const Input& in : inputs) if (in.control) {
            double squares = 0;
            for (const double u : r.control.at(in.name)) squares += std::pow((u - in.centre) / in.radius, 2);
            beyond = std::fmax(beyond, squares - 1);
        }
        changed += r.changed;
        infeasible += !r.feasible;
        if (r.feasible) worst = std::fmax(worst, -left);
        for (int k = 0; k < 200; ++k) {
            const InputValues u = pick(true);
            const double other = room(u);
            tried += other >= 0;
            if (r.feasible && other >= 0) closer = std::fmax(closer, distance(r.control, nominal) - distance(u, nominal));
            if (!r.feasible) better = std::fmax(better, other);   // some input would have been good enough
        }
    }
    CHECK(worst < 0.03 && beyond < 1e-9, "at most %.1e short of what is allowed, which is a twentieth of a cell, and %.1e beyond the limits", worst, beyond);
    CHECK(closer < 1e-6 && better < 0 && changed > 100 && infeasible > 50 && tried > 10000, "%d changed, %d infeasible: another input is closer by %.1e, or would have done by %.1e", changed, infeasible, closer, better);
}

// The disturbance does its worst: 0.5 of the 2 are needed against it.
HJB_TEST(filter_counts_on_the_worst_disturbance) {
    Model m;
    const Expr x = m.state("x"), v = m.state("v");
    m.rate(x, v);
    m.rate(v, m.control("u", Interval{-2, 2}) + m.disturbance("push", Interval{-0.5, 0.5}));
    const auto value = [](const double* z) { return z[0] - (z[1] < 0 ? z[1] * z[1] / 3 : 0); };
    const Answer a = makeSolution(settled(avoid(m, x), Braking().g, value));
    // V' = v - (2 v / 3) (u - 0.5) >= -(x - v^2 / 3) at (2, -2): u >= 0.5 + 1.5 - 1.5 (2 - 4 / 3) / 2.
    const double u = apply({a}, {2, -2}, {{"u", {-1}}}).control.at("u")[0];
    CHECK(std::fabs(u - 1.5) < 1e-3, "u = %.4f, exact 1.5", u);
}

// Two inputs with ranges of 1 and 10 that both raise V by their value: x' = a, y' = b, V = x + y. Each changes by
// the same multiple of (range)^2, so b does a hundred times as much. With the changes in their own units, both
// would do the same.
HJB_TEST(filter_measures_changes_in_ranges) {
    Plane s;
    s.m.rate(s.x, s.m.control("a", Interval{-1, 1}));
    s.m.rate(s.y, s.m.control("b", Interval{-10, 10}));
    const Answer v = makeSolution(settled(avoid(s.m, s.x + s.y), s.g, [](const double* z) { return z[0] + z[1]; }));
    const FilterResult r = apply({v}, {0.5, 0.5}, {{"a", {-0.5}}, {"b", {-2.51}}});   // a + b >= -1
    CHECK(r.feasible && r.changed && std::fabs(r.control.at("a")[0] + 0.5 - 2.01 / 101) < 1e-9 && std::fabs(r.control.at("b")[0] + 2.51 - 201.0 / 101) < 1e-9, "a = %.4f, b = %.4f",
          r.control.at("a")[0], r.control.at("b")[0]);
    // An input that is exactly at its limit and does not matter comes back as it was.
    Plane t;
    t.m.rate(t.x, t.m.control("a", Interval{0.1, 0.7}));
    t.m.rate(t.y, t.m.control("b", Ball{1, 0.3}).at(0));
    const Answer w = makeSolution(settled(avoid(t.m, t.y), t.g, [](const double* z) { return z[1]; }));
    const FilterResult q = apply({w}, {0, 0.1}, {{"a", {0.7}}, {"b", {-0.3}}});
    CHECK(q.changed && q.control.at("a")[0] == 0.7 && std::fabs(q.control.at("b")[0] + 0.1) < 1e-12 && q.message.empty(), "a = %.17g, b = %.4f", q.control.at("a")[0], q.control.at("b")[0]);
}

// At its top speed a system cannot go faster, whatever the input. v' = u with 0 <= v <= 1 and V = x -+ v.
HJB_TEST(filter_at_a_limit_of_a_state) {
    Model m;
    const Expr x = m.state("x"), v = m.state("v");
    m.rate(x, 0);
    m.rate(v, m.control("u", Interval{-2, 1}));
    m.saturate(v, 0, 1);
    const hjb::Grid g = hjb::Grid::create(2, {0, 0}, {5, 1}, {51, 11}, {C, C});
    const auto answer = [&](double sign) { return makeSolution(settled(avoid(m, x), g, [=](const double* z) { return z[0] + sign * z[1]; })); };
    // V = x - v: speeding up is bad, but at the top it does not happen.
    const FilterResult top = apply({answer(-1)}, {1.5, 1}, {{"u", {1}}}), below = apply({answer(-1)}, {1.5, 0.99}, {{"u", {1}}});
    CHECK(!top.changed && top.feasible, "at the top speed full throttle does no harm: %.2f", top.control.at("u")[0]);
    CHECK(std::fabs(below.control.at("u")[0] - 0.51) < 1e-9, "a little below it does: %.4f, exact 0.51", below.control.at("u")[0]);
    // V = x + v - 2: to speed up would help, but at the top it is not possible. V may fall by x + v - 2 at rate 1.
    const auto lower = [&](double speed, double u) {
        return apply({makeSolution(settled(avoid(m, x), g, [](const double* z) { return z[0] + z[1] - 2; }))}, {0.5, speed}, {{"u", {u}}});
    };
    CHECK(!lower(1, 1).feasible && lower(0.9, 0).feasible && std::fabs(lower(0.9, 0).control.at("u")[0] - 0.6) < 1e-9, "V = -0.5 cannot rise at the top speed, and has to rise by 0.6 below it: u = %.3f",
          lower(0.9, 0).control.at("u")[0]);
    const FilterResult still = apply({answer(1)}, {1.5, 0}, {{"u", {-2}}});
    CHECK(!still.changed && still.feasible, "V = x + v: braking harder does no harm at standstill");
    CHECK(!lower(0, -2).control.at("u").empty() && std::fabs(lower(0, -2).control.at("u")[0] - 1) < 1e-9 && !lower(0, -2).feasible, "standing still");
    // An input that does nothing at some states, such as an engine without grip, leaves the state at its limit.
    Model ice;
    const Expr w = ice.state("w"), top_speed = ice.state("v");
    ice.rate(w, 0);
    ice.rate(top_speed, w * ice.control("u", Interval{-1, 1}));
    ice.saturate(top_speed, 0, 1);
    const FilterResult slides = apply({makeSolution(settled(avoid(ice, w + 1), g, [](const double* z) { return z[0] + 1; }))}, {0, 1}, {{"u", {0.3}}});
    CHECK(slides.feasible && !slides.changed, "no effect: u = %.3f", slides.control.at("u")[0]);
    // The same system with an input that brakes.
    Model n;
    const Expr z = n.state("x"), w2 = n.state("v");
    n.rate(z, 0);
    n.rate(w2, -n.control("u", Interval{-1, 2}));
    n.saturate(w2, 0, 1);
    int differ = 0;
    for (const double at_x : {0.3, 0.8, 1.5}) for (const double speed : {0.0, 0.5, 1.0}) for (const double u : {-2.0, -0.4, 0.0, 1.0}) for (const double sign : {-1.0, 1.0}) {
        const Answer mirror = makeSolution(settled(avoid(n, z), g, [=](const double* q) { return q[0] + sign * q[1]; }));
        differ += std::fabs(apply({answer(sign)}, {at_x, speed}, {{"u", {u}}}).control.at("u")[0] + apply({mirror}, {at_x, speed}, {{"u", {-u}}}).control.at("u")[0]) > 1e-9;
    }
    CHECK(differ == 0, "an input with the opposite effect gets the opposite value: %d of 72 differ", differ);
    // At the upper limit u = 0 and u = 1 are the same, so an input that has to slow down starts from 0.
    const FilterResult slow = apply({answer(-1)}, {0.8, 1}, {{"u", {1}}});
    CHECK(slow.feasible && std::fabs(slow.control.at("u")[0] + 0.2) < 1e-9, "u = %.4f, exact -0.2", slow.control.at("u")[0]);
}

// The grid ends at the top speed. A sensor that reads a little more must not end the protection there.
HJB_TEST(filter_beyond_a_limit_of_a_state) {
    // x' = v, v' = u with |u| <= 1 and |v| <= 2 before a wall at x = 0: V = x - v^2 / 2 for v < 0.
    Model m;
    const Expr x = m.state("x"), v = m.state("v");
    m.rate(x, v);
    m.rate(v, m.control("u", Interval{-1, 1}) + m.control("trim", Interval{-(1 - v * v / 4), 1 - v * v / 4}) * 0);
    m.saturate(v, -2, 2);
    const SafetyFilter f({makeSolution(settled(avoid(m, x), hjb::Grid::create(2, {-1, -2}, {20, 2}, {211, 41}, {C, C}),
                                               [](const double* z) { return z[0] - (z[1] < 0 ? z[1] * z[1] / 2 : 0); }))}, 2, 0.1);
    for (const double reads : {1.0, 1.001, 1.01}) {
        double z = 15, speed = 0, least = z;
        int infeasible = 0;
        for (int k = 0; k < 1500; ++k) {
            const FilterResult r = f({z, reads * speed}, {{"u", {-1}}, {"trim", {0}}});
            const double next = std::fmax(speed + 0.01 * r.control.at("u")[0], -2);
            infeasible += !r.feasible;
            z += 0.005 * (speed + next);
            speed = next;
            least = std::fmin(least, z);
        }
        CHECK(least > 0 && least < 0.2 && infeasible == 0, "reads %.3f of the speed: stops at %.3f, %d calls infeasible", reads, least, infeasible);
    }
    // More than a hundredth of the range is no error of a sensor. Then the model is wrong, and what helps at the limit is the best guess.
    const FilterResult r = f({2.3, -2.5}, {{"u", {-1}}, {"trim", {0}}}), slow = f({2.3, -2}, {{"u", {-1}}, {"trim", {0}}});
    CHECK(!r.feasible && r.control == slow.control && slow.feasible && slow.control.at("u")[0] > 0.7 && contains(r.message, "'v' is -2.5, which the model excludes: it stays between -2 and 2"), "%s", r.message.c_str());
}

// Limits that depend on the state and on a parameter, with the value of the solve and not that of the model, and a table.
HJB_TEST(filter_uses_the_data_of_the_solve) {
    Model m;
    const Expr x = m.state("x"), top = m.parameter("top", 9.0);
    const hjb::Field wind("wind", {{0, 4, 2}}, {0, 0});
    m.rate(x, wind({x}) + m.control("u", Interval{-top * x, top * x}));
    const auto solved = [&](double with, double blow) {
        SolutionData d = settled(avoid(m, x), hjb::Grid::create(1, {0}, {4}, {41}, {C}), [](const double* z) { return z[0] - 1; });
        d.parameters = {with};
        d.fields = {{blow, blow}};
        return makeSolution(d);
    };
    const FilterResult a = apply({solved(0.5, 0)}, {2}, {{"u", {-1}}}), b = apply({solved(0.5, -0.4)}, {2}, {{"u", {-1}}}), c = apply({solved(0.25, -4)}, {2}, {{"u", {-1}}});
    CHECK(!a.changed && std::fabs(b.control.at("u")[0] + 0.6) < 1e-9, "u >= -1 without wind, >= -0.6 with 0.4 against it: %.3f", b.control.at("u")[0]);
    CHECK(!c.feasible && std::fabs(c.control.at("u")[0] - 0.5) < 1e-9 && contains(c.message, "'u' is -1, its limits are -0.5 and 0.5"), "%s", c.message.c_str());
    const std::string two = message<std::invalid_argument>([&] { SafetyFilter({solved(0.5, 0), solved(0.25, 0)}, 1); }), winds = message<std::invalid_argument>([&] { SafetyFilter({solved(0.5, 0), solved(0.5, 1)}, 1); });
    CHECK(contains(two, "top = 0.5 and 0.25") && contains(winds, "different tables 'wind'"), "%s", two.c_str());
    const auto placed = [](double end) {   // the same values over another range
        Model n;
        const Expr y = n.state("y");
        n.rate(y, hjb::Field("wind", {{0, end, 2}}, {0, 1})({y}) + n.control("u", Interval{-1, 1}));
        SolutionData d = settled(avoid(n, y), hjb::Grid::create(1, {0}, {4}, {41}, {C}), [](const double* z) { return z[0]; });
        d.fields = {{0, 1}};
        return makeSolution(d);
    };
    CHECK(throws<std::invalid_argument>([&] { SafetyFilter({placed(4), placed(5)}, 1); }) && !throws<std::exception>([&] { SafetyFilter({placed(4), placed(4)}, 1); }), "tables on other axes");

    // Formulas that are too long to be shown differ at the end only.
    const auto written = [](double last, bool in_the_limits = false) {
        Model n;
        const Expr y = n.state("y");
        Expr sum = 0.0;
        for (int i = 1; i < 200; ++i) sum += 0.001 * i * sin((1 + 0.1 * i) * y);
        sum += last * y;
        n.rate(y, (in_the_limits ? Expr(0.0) : sum) + n.control("u", Interval{-1, in_the_limits ? 100 + sum : Expr(1.0)}));
        return makeSolution(settled(avoid(n, y), hjb::Grid::create(1, {-1}, {4}, {51}, {C}), [](const double* z) { return z[0]; }));
    };
    CHECK(contains(message<std::invalid_argument>([&] { SafetyFilter({written(0.23456), written(0.34567)}, 1); }), "different models") && !throws<std::exception>([&] { SafetyFilter({written(0.23456), written(0.23456)}, 1); }), "long formulas");
    CHECK(contains(message<std::invalid_argument>([&] { SafetyFilter({written(0.23456, true), written(0.34567, true)}, 1); }), "different models"), "long limits");

    // What only the sets use can differ: the same system and two obstacles.
    Model n;
    const Expr y = n.state("y"), place = n.parameter("place", 0.0);
    n.rate(y, n.control("u", Interval{-1, 1}));
    const auto behind = [&](double at, double side) {
        SolutionData d = settled(avoid(n, side * (y - place)), hjb::Grid::create(1, {-4}, {4}, {81}, {C}), [=](const double* z) { return side * (z[0] - at); });
        d.parameters = {at};
        return makeSolution(d);
    };
    const FilterResult between = apply({behind(-1, 1), behind(1, -1)}, {0.5}, {{"u", {1}}});
    CHECK(between.feasible && std::fabs(between.control.at("u")[0] - 0.5) < 1e-9, "between two walls: %.3f", between.control.at("u")[0]);
}

// ---- several answers -----------------------------------------------------------

HJB_TEST(filter_for_several_answers) {
    Plane s;
    const auto u = s.m.control("u", Ball{2, 1.0});
    s.m.rate(s.x, u[0]);
    s.m.rate(s.y, u[1]);
    const auto wall = [&](bool stays, double a, double b, double c) {   // V = a x + b y + c
        return makeSolution(settled(stays ? stay(s.m, -(a * s.x + b * s.y + c)) : avoid(s.m, a * s.x + b * s.y + c), s.g, [=](const double* z) { return (stays ? -1 : 1) * (a * z[0] + b * z[1] + c); }));
    };
    // At the origin: u_0 >= -0.2 and u_1 >= -0.1, one of them as a stay problem.
    const FilterResult corner = apply({wall(false, 1, 0, 0.2), wall(true, 0, 1, 0.1)}, {0, 0}, {{"u", {-0.6, -0.8}}});
    CHECK(corner.feasible && corner.changed && std::fabs(corner.control.at("u")[0] + 0.2) < 1e-6 && std::fabs(corner.control.at("u")[1] + 0.1) < 1e-6 && corner.message.empty(), "into a corner: (%.4f, %.4f)",
          corner.control.at("u")[0], corner.control.at("u")[1]);
    // The units of V do not matter, also where no input does.
    const FilterResult between = apply({wall(false, 1, 0, -0.5), wall(false, -1000, 0, -500)}, {0, 0}, {{"u", {0.9, 0.1}}});
    CHECK(!between.feasible && contains(between.message, "satisfies all answers at the same time") && !contains(between.message, "answer 1") && std::fabs(between.control.at("u")[0]) < 1e-3, "between two that contradict each other: %.4f, %s",
          between.control.at("u")[0], between.message.c_str());
    // A shortfall of 0.002 is too small to report, but not what is left if the other answer needs the opposite.
    const FilterResult nearly = apply({wall(false, 1, 0, -1.002), wall(false, -1, 0, 0.3)}, {0, 0}, {{"u", {0, 0}}}), alone = apply({wall(false, 1, 0, -1.002)}, {0, 0}, {{"u", {0, 0}}});
    CHECK(!nearly.feasible && contains(nearly.message, "at the same time") && alone.feasible && std::fabs(alone.control.at("u")[0] - 1) < 1e-9 && alone.message.empty(), "%.3f, %s", nearly.control.at("u")[0], nearly.message.c_str());
    // One is lost, the other one can be kept, and is.
    const FilterResult lost = apply({wall(false, 1, 0, -3), wall(false, -1, 0, 0.3)}, {0, 0}, {{"u", {0, 0}}});
    CHECK(!lost.feasible && contains(lost.message, "not safe for answer 1: V = -3") && std::fabs(lost.control.at("u")[0] - 0.3) < 1e-6, "%.4f, %s", lost.control.at("u")[0], lost.message.c_str());

    // Outside the grid of one of them: said, and the other one still counts.
    const Answer small = makeSolution(settled(avoid(s.m, s.x + 9), hjb::Grid::create(2, {-1, -1}, {1, 1}, {11, 11}, {C, C}), [](const double* z) { return z[0] + 9; }));
    const FilterResult out = apply({small, wall(false, 0, 1, 0.1)}, {3, 0}, {{"u", {0, -1}}});
    CHECK(!out.feasible && contains(out.message, "outside the grid of answer 1") && std::fabs(out.control.at("u")[1] + 0.1) < 1e-6, "%s u = %.3f", out.message.c_str(), out.control.at("u")[1]);
}

// Four walls that leave a single input u_0. Round-off then decides how well the closest one can be known. The filter has to say
// so, and where it does not, the input has to be u_0.
HJB_TEST(filter_says_when_a_closer_input_may_exist) {
    Model m;
    const std::vector<Expr> x = {m.state("x"), m.state("y"), m.state("z")};
    const auto u = m.control("u", Ball{3, 1.0});
    for (std::size_t i = 0; i < 3; ++i) m.rate(x[i], u[i]);
    const hjb::Grid g = hjb::Grid::create(3, {-1, -1, -1}, {1, 1, 1}, {5, 5, 5}, {C, C, C});
    Random random(5);
    int unsure = 0;
    double worst = 0;
    for (int n = 0; n < 200; ++n) {
        Vector only, nominal, last(3);
        for (int i = 0; i < 3; ++i) {
            only.push_back(random(-0.5, 0.5));
            nominal.push_back(random(-0.5, 0.5));
        }
        Values walls;
        for (int k = 0; k < 4; ++k) {   // the normals add up to 0
            Vector a;
            for (std::size_t i = 0; i < 3; ++i) {
                a.push_back(k < 3 ? random(-1, 1) : -last[i]);
                last[i] += a[i];
            }
            const double c = -dot(a, only);
            walls.push_back(makeSolution(settled(avoid(m, a[0] * x[0] + a[1] * x[1] + a[2] * x[2] + c), g, [=](const double* z) { return a[0] * z[0] + a[1] * z[1] + a[2] * z[2] + c; })));
        }
        const FilterResult r = apply(walls, {0, 0, 0}, {{"u", nominal}});
        const bool says = contains(r.message, "perhaps not the closest one");
        unsure += says;
        if (!says && r.feasible) for (std::size_t i = 0; i < 3; ++i) worst = std::fmax(worst, std::fabs(r.control.at("u")[i] - only[i]));
    }
    CHECK(unsure > 0 && unsure < 40 && worst < 2e-3, "%d of 200 are not sure, the others are off by at most %.1e", unsure, worst);
}

// ---- where V has no slope ------------------------------------------------------

HJB_TEST(filter_where_nothing_is_known) {
    const Braking s;
    SolutionData d = settled(s.p, s.g, [](const double* z) { return std::fmin(std::fmax(Braking::value(z), -0.5), 0.5); });
    d.cut = 0.5;
    const Answer v = makeSolution(d);
    const FilterResult far = apply({v}, {8, -1}, {{"u", {-2}}}), lost = apply({v}, {0.2, -2.9}, {{"u", {1.5}}}), outside = apply({v}, {12, 0}, {{"u", {3}}});
    CHECK(far.feasible && !far.changed, "V is cut off above: all is well");
    CHECK(!lost.feasible && !lost.changed && contains(lost.message, "far from safe") && contains(lost.message, "nominal input is passed on"), "V is cut off below: %s", lost.message.c_str());
    CHECK(!outside.feasible && contains(outside.message, "outside the grid, where nothing is known") && outside.control.at("u")[0] == 2 && outside.changed, "%s", outside.message.c_str());

    // An answer in other coordinates, such as a distance, has no slope where those have none. That is not the same as being lost.
    struct Kinked : Plain {
        using Plain::Plain;
        Vector gradient(const Vector&) const override { throw std::out_of_range("no slope"); }
    };
    const FilterResult top = apply({std::make_shared<Kinked>(makeSolution(settled(s.p, s.g, Braking::value)))}, {3, 0}, {{"u", {1}}});
    CHECK(!top.feasible && !top.changed && contains(top.message, "V has no slope at this state. The nominal input is passed on"), "%s", top.message.c_str());

    // Straight ahead of a wall both ways round are equally good. The filter has to take one of them.
    const Turning t;
    const Answer w = makeSolution(settled(t.p, t.g, Turning::value));
    const FilterResult ahead = apply({w}, {1.05, 0, kPi}, {{"turn", {0}}}, 1, 0.05);
    CHECK(std::fabs(ahead.control.at("turn")[0]) == 1 && ahead.changed, "turns at full rate: %+.0f", ahead.control.at("turn")[0]);
    double x = 1.5, h = kPi, nearest = x;
    const SafetyFilter filter({w}, 1.0, 0.05);
    for (int k = 0; k < 400 && x < 3.5; ++k) {
        h += 0.01 * filter({x, 0, h}, {{"turn", {0}}}).control.at("turn")[0];
        x += 0.01 * std::cos(h);
        nearest = std::fmin(nearest, x);
    }
    CHECK(nearest > 0, "does not hit the wall: %.3f", nearest);
    // The same beside another answer that does not matter here.
    const Answer other = makeSolution(settled(avoid(t.m, 9 - t.y), t.g, [](const double* z) { return 9 - z[1]; }));
    const FilterResult both = apply({other, w}, {1.05, 0, kPi}, {{"turn", {0}}}, 1, 0.05);
    CHECK(both.control == ahead.control && both.feasible == ahead.feasible, "with two answers: %+.0f", both.control.at("turn")[0]);
    // Nothing that the control can do changes V.
    Plane idle;
    idle.m.rate(idle.x, -1);
    idle.m.rate(idle.y, idle.m.control("u", Interval{-1, 1}));
    const FilterResult helpless = apply({makeSolution(settled(avoid(idle.m, idle.x), idle.g, [](const double* z) { return z[0]; }))}, {0.5, 0}, {{"u", {0.3}}});
    CHECK(!helpless.feasible && !helpless.changed && contains(helpless.message, "on the safe side, but no input within the limits keeps the distance that the rate and the margin ask for: V = 0.5. The nominal input is passed on"), "%s", helpless.message.c_str());
    CHECK(!far.lost && lost.lost && outside.lost && !top.lost && !ahead.lost && !helpless.lost, "lost is only what is beyond the limit of V, or outside the grid");
    // The nominal input can be the one that helps most.
    const FilterResult brakes = apply({makeSolution(settled(s.p, s.g, Braking::value))}, {0.2, -2.5}, {{"u", {2}}});
    CHECK(!brakes.feasible && brakes.lost && !brakes.changed && contains(brakes.message, "helps most is applied"), "%s", brakes.message.c_str());
}

// V is cut off at 0.5, and a cell is 0.1. A margin above 0.4 asks for more than is known, and the filter would call every state infeasible.
HJB_TEST(filter_refuses_margins_that_cannot_work) {
    const Braking s;
    for (const bool stays : {false, true}) {
        SolutionData d = settled(stays ? stay(s.m, -s.x) : s.p, s.g, [=](const double* z) { return (stays ? -1 : 1) * std::fmin(std::fmax(Braking::value(z), -0.5), 0.5); });
        d.cut = 0.5;
        const Answer a = makeSolution(d);
        const std::string text = message<std::invalid_argument>([&] { SafetyFilter({a}, 1, 1.2); });
        CHECK(contains(text, "the margin is 1.2, but V of the answer is known only up to 0.4") && contains(text, stays ? "stay(model, set + 1.2)" : "avoid(model, set - 1.2)"), "%s", text.c_str());
        CHECK(throws<std::invalid_argument>([&] { SafetyFilter({a}, 1, 0.45); }) && apply({a}, {8, 0}, {{"u", {-2}}}, 1, 0.35).feasible, "0.45 is too much, 0.35 is not");
        // The other way round: V can be too good by 0.2, which stands for numbers that are a little larger.
        d.least_margin = 0.20004;
        const Answer thin = makeSolution(d);
        CHECK(contains(message<std::invalid_argument>([&] { SafetyFilter({thin}, 1, 0.1); }), "too good by up to 0.2") && !throws<std::exception>([&] { SafetyFilter({thin}, 1, 0.2); }), "a set that is thin for the grid");
    }
}

// A state that rests at its limit has V = margin up to round-off and the errors of the grid. That is no failure.
HJB_TEST(filter_does_not_cry_wolf) {
    const Braking s;
    const Answer v = makeSolution(settled(s.p, s.g, Braking::value));
    const auto feasible = [&](double x, double margin) { return apply({v}, {x, 0}, {{"u", {-2}}}, 5, margin).feasible; };
    CHECK(feasible(0.296, 0.3) && feasible(0, 0) && !feasible(0.27, 0.3) && !feasible(-0.05, 0), "0.04 cells short are fine, 0.3 are not");
    CHECK(!apply({v}, {0.27, 0}, {{"u", {-2}}}, 5, 0.3).lost && apply({v}, {-0.05, 0}, {{"u", {-2}}}, 5, 0).lost, "inside the margin, nothing is lost yet");
    // An answer that does not know its cells gets no more than round-off. V = 0.3 x is at its limit where full thrust is just enough.
    Model m;
    const Expr x = m.state("x");
    m.rate(x, m.control("u", Interval{-1, 1}) - 1);
    const auto plain = std::make_shared<Plain>(makeSolution(settled(avoid(m, x), hjb::Grid::create(1, {-1}, {9}, {101}, {C}), [](const double* z) { return 0.3 * z[0]; })));
    int refused = 0;
    for (int i = 1; i < 80; ++i) refused += !apply({plain}, {0.1 * i}, {{"u", {0}}}, 1, 0.03 * i).feasible;
    CHECK(refused == 0 && !apply({plain}, {1}, {{"u", {0}}}, 1, 0.31).feasible, "%d of 79 infeasible by round-off", refused);
}

// ---- answers for a time --------------------------------------------------------

// Known at 0, 1 and 2 s to go: V = x + c(r) with c = 0, -1, -2.5, and V = k(r) x for the slope. Between two of them it is
// interpolated, and grows with the time to go by their difference.
HJB_TEST(filter_interpolates_between_kept_times) {
    Model m;
    const Expr x = m.state("x");
    m.rate(x, m.time() + m.control("u", Interval{-9, 9}));
    const hjb::Grid g = hjb::Grid::create(1, {-10}, {10}, {41}, {C});
    const auto data = [&](const Problem& p, bool slopes, double sign) {
        SolutionData d = blank(p, g);
        const double c[3] = {0, -1, -2.5}, k[3] = {1, 2, 3.5};
        const auto v = [&](int i) { return sample(g, [=](const double* z) { return sign * (slopes ? k[i] * z[0] : z[0] + c[i]); }); };
        d.kept = {v(0), v(1)};
        d.kept_times = {0, 1};
        d.values = v(2);
        d.horizon = 2;
        d.time_varying = true;
        return d;
    };
    const auto needed = [&](const Answer& a, double z, double left) { return SafetyFilter({a}, 1, 0)({z}, {{"u", {-9}}}, left).control.at("u")[0]; };
    const Answer shifted = makeSolution(data(avoid(m, x), false, 1)), steeper = makeSolution(data(avoid(m, x), true, 1)), inside = makeSolution(data(stay(m, -x), true, -1));
    // V' = -c' + t + u >= -(x + c).
    const struct { double z, left, exact; } cases[] = {{5, 0.5, -1 - 1.5 - 4.5}, {5, 1.5, -1.5 - 0.5 - 3.25}, {5, 1, -1 - 1 - 4}, {5, 2, -1.5 - 0 - 2.5}, {5, 2 + 1e-12, -1.5 - 0 - 2.5}, {5, 0, -1 - 2 - 5}, {5, -1e-12, -1 - 2 - 5}};
    for (const auto& c : cases) {
        const double u = needed(shifted, c.z, c.left);
        CHECK(std::fabs(u - c.exact) < 1e-6, "%g s to go: u >= %.4f, exact %.4f", c.left, u, c.exact);
    }
    // V = 2.75 x at 1.5 s: -1.5 x + 2.75 (0.5 + u) >= -2.75 x.
    CHECK(std::fabs(needed(steeper, 1.5, 1.5) - (-1.25 * 1.5 / 2.75 - 0.5)) < 1e-6 && std::fabs(needed(inside, 1.5, 1.5) - needed(steeper, 1.5, 1.5)) < 1e-9, "the slope too: %.4f, exact -1.1818; for stay %.4f", needed(steeper, 1.5, 1.5),
          needed(inside, 1.5, 1.5));

    const SafetyFilter f({shifted}, 1);
    const FilterResult outside = f({11}, {{"u", {3}}}, 1);
    CHECK(!outside.feasible && !outside.changed && contains(outside.message, "outside the grid"), "%s", outside.message.c_str());
    const std::string none = message<std::invalid_argument>([&] { f({5}, {{"u", {0}}}); }), late = message<std::invalid_argument>([&] { f({5}, {{"u", {0}}}, 2.5); });
    CHECK(contains(none, "answer is for 2 s") && contains(none, "how much of that is left") && !contains(none, "got") && contains(late, "got 2.5"), "%s", none.c_str());

    const auto refusal = [&](const std::function<void(SolutionData&)>& change) {
        SolutionData d = data(avoid(m, x), false, 1);
        change(d);
        return message<std::invalid_argument>([&] { SafetyFilter({makeSolution(d)}, 1); });
    };
    const std::string nothing = refusal([](SolutionData& d) { d.kept.clear(); d.kept_times.clear(); }), once = refusal([](SolutionData& d) { d.kept.pop_back(); d.kept_times = {2}; }),
                      no_end = refusal([](SolutionData& d) { d.kept_times = {0.25, 1}; });
    CHECK(contains(nothing, "for 2 s and has not settled") && contains(nothing, "several times") && contains(nothing, "solveUntilSettled()") && contains(nothing, "SolverOptions::keep") && contains(once, "SolverOptions::keep"), "%s", nothing.c_str());
    CHECK(contains(no_end, "put 0 into SolverOptions::keep") && contains(no_end, "from 0.25 s"), "%s", no_end.c_str());
    SolutionData longer = data(avoid(m, x), false, 1);
    longer.horizon = 3;
    const std::string two = message<std::invalid_argument>([&] { SafetyFilter({shifted, makeSolution(longer)}, 1); });
    CHECK(contains(two, "for 2 s and for 3 s") && !throws<std::exception>([&] { SafetyFilter({shifted, inside}, 1); }), "%s", two.c_str());
    CHECK(throws<std::invalid_argument>([&] { SafetyFilter({std::make_shared<Plain>(shifted)}, 1); }), "an answer that does not say what V is later");
}

// What helps a state that is lost depends on the time that is left. V = (r - 1) x - 1 with r seconds to go.
HJB_TEST(filter_helps_for_the_time_that_is_left) {
    Model m;
    const Expr x = m.state("x");
    m.rate(x, m.control("u", Interval{-1, 1}));
    SolutionData d = blank(avoid(m, x), hjb::Grid::create(1, {-1}, {1}, {21}, {C}));
    const auto v = [&](double left) { return sample(d.grid, [=](const double* z) { return (left - 1) * z[0] - 1; }); };
    d.horizon = 2;
    d.values = v(2);
    for (int i = 0; i < 8; ++i) {
        d.kept_times.push_back(0.25 * i);
        d.kept.push_back(v(0.25 * i));
    }
    const SafetyFilter f({makeSolution(d)}, 1);
    const auto help = [&](double left) { return f({0}, {{"u", {0}}}, left).control.at("u")[0]; };
    CHECK(std::fabs(help(0.5) + 1) < 1e-9 && std::fabs(help(2) - 1) < 1e-9 && !f({0}, {{"u", {0}}}, 0.5).feasible, "%+.3f with 0.5 s to go, %+.3f with 2 s: %s", help(0.5), help(2), f({0}, {{"u", {0}}}, 0.5).message.c_str());
}

// With r seconds to go, braking takes V = x - (|v| t - t^2) with t = min(|v| / 2, r). Between two kept times it is less than
// what interpolation says: by up to a quarter of the square of their distance.
HJB_TEST(filter_refuses_times_that_are_too_far_apart) {
    const Braking s;
    const auto kept = [&](double every) {
        const auto v = [&](double left) {
            return sample(s.g, [=](const double* z) { const double speed = std::fmax(-z[1], 0), t = std::fmin(speed / 2, left); return z[0] - speed * t + t * t; });
        };
        SolutionData d = blank(s.p, s.g);
        d.horizon = 2;
        d.values = v(2);
        for (double t = 0; t < 2 - 1e-9; t += every) {
            d.kept_times.push_back(t);
            d.kept.push_back(v(t));
        }
        return makeSolution(d);
    };
    // From starts with V above two cells, and with full speed ahead wanted: how close to the wall does it get?
    const auto nearest = [&](const SafetyFilter& f) {
        Random random(8);
        double least = kInf;
        for (int n = 0; n < 200; ++n) {
            double x = random(0, 4), v = random(-2.9, 1);
            const double start[2] = {x, v};
            if (Braking::value(start) < 0.2) continue;
            for (int k = 0; k < 200; ++k) {
                const double u = f({x, v}, {{"u", {v > -2.8 ? -2.0 : 0.0}}}, 2 - 0.01 * k).control.at("u")[0];
                x += 0.01 * v + 0.5 * 1e-4 * u;
                v += 0.01 * u;
                least = std::fmin(least, x);
            }
        }
        return least;
    };
    // Every 0.5 s: off by 0.25 where one of them is left out, and by 0.06 with all of them.
    const std::string text = message<std::invalid_argument>([&] { SafetyFilter({kept(0.5)}, 3, 0.1); }), two = message<std::invalid_argument>([&] { SafetyFilter({kept(2)}, 3, 9); });
    CHECK(contains(text, "too far apart") && contains(text, "off by up to 0.25 there") && contains(text, "a grid cell, 0.1") && contains(text, "SolverOptions::keep"), "%s", text.c_str());
    CHECK(contains(two, "with 2 of them, nothing shows how it changes in between"), "%s", two.c_str());
    const double wide = nearest(SafetyFilter({kept(0.5)}, 3, 0.26)), often = nearest(SafetyFilter({kept(0.25)}, 3, 0.05));
    CHECK(wide > 0.1 && often > 0 && often < 0.1, "with a margin that covers it %.3f from the wall, with more times %.3f", wide, often);
}

// ---- in a loop -----------------------------------------------------------------

// At 100 calls per second, with a nominal input that always wants to go where it is not safe.
HJB_TEST(filter_in_a_loop) {
    // Braking before the wall: from every start with V above one cell, the vehicle gets close to it and never there.
    const Braking s;
    const SafetyFilter brake({makeSolution(settled(s.p, s.g, Braking::value))}, 2);
    Random random(7);
    double nearest = kInf, furthest = 0;
    int starts = 0;
    for (int n = 0; n < 300; ++n) {
        double x = random(0, 5), v = random(-3, 2);
        const double start[2] = {x, v};
        if (Braking::value(start) < 0.1) continue;
        ++starts;
        double least = x;
        for (int k = 0; k < 800; ++k) {
            const double u = brake({x, std::fmax(v, -3)}, {{"u", {v > -2.8 ? -2.0 : 0.0}}}).control.at("u")[0];
            x += 0.01 * v + 0.5 * 1e-4 * u;
            v += 0.01 * u;
            least = std::fmin(least, x);
        }
        nearest = std::fmin(nearest, least);
        furthest = std::fmax(furthest, least);
    }
    CHECK(nearest > 0 && furthest < 0.1 && starts > 200, "%d starts get to between %.4f and %.4f of the wall", starts, nearest, furthest);

    // A solve until settled cuts V off at 5 cells, so that the filter sees nothing before. That is early enough for a state that
    // moves by a third of a cell between two calls, but not for ten cells.
    SolutionData flat = settled(s.p, s.g, [](const double* z) { return std::fmin(std::fmax(Braking::value(z), -0.5), 0.5); });
    flat.cut = 0.5;
    const SafetyFilter late({makeSolution(flat)}, 1, 0.1);
    double closest = kInf;
    for (double start = 3; start < 5; start += 0.03) {
        double x = start, v = 0;
        for (int k = 0; k < 800; ++k) {
            const double u = late({x, v}, {{"u", {v > -2.8 ? -2.0 : 0.0}}}).control.at("u")[0];
            x += 0.01 * v + 0.5 * 1e-4 * u;
            v += 0.01 * u;
            closest = std::fmin(closest, x);
        }
    }
    CHECK(closest > 0 && closest < 0.2, "with V cut off: %.4f from the wall", closest);

    // x' = x + u, |u| <= 1, has to stay within |x| < 2 for 2 s. Outside of 1 the input is too weak, so with r seconds to go
    // V = 2 - |x| inside and 1 - (|x| - 1) exp(r) outside. To use V for 2 s again and again leads to 4.2.
    Model m;
    const Expr x = m.state("x");
    m.rate(x, x + m.control("u", Interval{-1, 1}));
    const hjb::Grid g = hjb::Grid::create(1, {-3}, {3}, {241}, {C});
    const auto v = [&](double left) { return sample(g, [=](const double* z) { const double r = std::fabs(z[0]); return r < 1 ? 2 - r : 1 - (r - 1) * std::exp(left); }); };
    SolutionData d = blank(avoid(m, 2 - abs(x)), g);
    d.horizon = 2;
    d.values = v(2);
    for (int i = 0; i < 40; ++i) {
        d.kept_times.push_back(0.05 * i);
        d.kept.push_back(v(0.05 * i));
    }
    const SafetyFilter stay({makeSolution(d)}, 5, 0.02);
    for (const double start : {0.5, -0.5, 1.1}) {
        double z = start, most = 0;
        for (int k = 0; k < 200; ++k) {
            const double u = stay({z}, {{"u", {z > 0 ? 1.0 : -1.0}}}, 2 - 0.01 * k).control.at("u")[0];
            z = (z + u) * std::exp(0.01) - u;
            most = std::fmax(most, std::fabs(z));
        }
        CHECK(most < 2 && most > 1.9, "from %.1f: at most %.4f of 2 within the 2 s", start, most);
    }
}

// ---- refusals ------------------------------------------------------------------

HJB_TEST(filter_refuses_bad_input) {
    const Braking s;
    const Answer v = makeSolution(settled(s.p, s.g, Braking::value));
    Model free, other;
    const Expr z = free.state("z"), q = other.state("x"), p = other.state("v");
    free.rate(z, free.disturbance("d", Interval{-1, 1}));
    other.rate(q, p);
    other.rate(p, other.control("u", Interval{-2, 2.5}));
    Problem end = avoid(s.m, s.x);
    end.atTheEndOnly();
    const auto made = [&](const Problem& problem) { return makeSolution(settled(problem, s.g, Braking::value)); };
    const struct { const char* part; Values answers; double rate, margin; } cases[] = {
        {"no answer", {}, 1, 0}, {"null", {nullptr}, 1, 0}, {"answer 2 is a null", {v, nullptr}, 1, 0},
        {"rate", {v}, 0, 0}, {"rate", {v}, -1, 0}, {"rate", {v}, kNaN, 0}, {"rate", {v}, kInf, 0},
        {"margin", {v}, 1, -0.1}, {"margin", {v}, 1, kNaN}, {"margin", {v}, 1, kInf},
        {"reach problem", {made(reach(s.m, s.x))}, 1, 0}, {"answer 2 is about a worst problem", {v, made(worst(s.m, s.x))}, 1, 0},
        {"end of the horizon only", {made(end)}, 1, 0}, {"different models", {v, made(avoid(other, q))}, 1, 0},
        {"no input of the control", {makeSolution(settled(avoid(free, z), hjb::Grid::create(1, {-1}, {1}, {5}, {C}), [](const double* x) { return x[0]; }))}, 1, 0}};
    for (const auto& c : cases) {
        const std::string text = message<std::invalid_argument>([&] { SafetyFilter(c.answers, c.rate, c.margin); });
        CHECK(contains(text, c.part) && contains(text, "SafetyFilter: "), "%s", text.c_str());
    }
    // The same model, written twice.
    const Braking again;
    CHECK(!throws<std::exception>([&] { SafetyFilter({v, makeSolution(settled(again.p, again.g, Braking::value))}, 1); }), "equal models are one system");

    const SafetyFilter f({v}, 1);
    const struct { const char* part; Vector x; InputValues nominal; } calls[] = {
        {"2 entries, this one has 1", {1}, {{"u", {0}}}}, {"the state v is not a finite number", {1, kNaN}, {{"u", {0}}}}, {"the state x", {kInf, 1}, {{"u", {0}}}},
        {"lacks 'u'", {1, 0}, {}}, {"'throttle' is not an input of the control", {1, 0}, {{"u", {0}}, {"throttle", {1}}}},
        {"1 components, got 2", {1, 0}, {{"u", {0, 0}}}}, {"nominal input 'u' is not a finite number", {1, 0}, {{"u", {kNaN}}}}, {"not a finite", {1, 0}, {{"u", {-kInf}}}}};
    for (const auto& c : calls) {
        const std::string text = message<std::invalid_argument>([&] { f(c.x, c.nominal); });
        CHECK(contains(text, c.part), "%s", text.c_str());
    }
    Model gusty;
    const Expr w = gusty.state("w");
    gusty.rate(w, gusty.control("u", Interval{-1, 1}) + gusty.disturbance("gust", Interval{-0.1, 0.1}));
    const Answer g = makeSolution(settled(avoid(gusty, w), hjb::Grid::create(1, {-1}, {1}, {5}, {C}), [](const double* x) { return x[0]; }));
    CHECK(contains(message<std::invalid_argument>([&] { apply({g}, {0.5}, {{"u", {0}}, {"gust", {0}}}); }), "'gust' is not an input of the control"), "a disturbance is not for the caller to choose");
}

// Between two grid points, where no solve looked, the formulas may have no value. Off the grid that is not worth an exception.
HJB_TEST(filter_where_the_formulas_end) {
    Model m;
    const Expr x = m.state("x");
    m.rate(x, m.control("u", Interval{-x, x}));
    const auto line = [](const Model& n, const Expr& set, double lo) { return makeSolution(settled(avoid(n, set), hjb::Grid::create(1, {lo}, {4}, {41}, {C}), [](const double* z) { return z[0]; })); };
    const FilterResult off = apply({line(m, x, 0)}, {-0.5}, {{"u", {0.2}}});
    CHECK(!off.feasible && !off.changed && contains(off.message, "limits of 'u' are not valid at this state, which is outside the grid. The nominal input is passed on"), "%s", off.message.c_str());
    CHECK(contains(message<std::invalid_argument>([&] { apply({line(m, x, -1)}, {-0.5}, {{"u", {0.2}}}); }), "limits of 'u' are not valid at this state"), "negative limits on the grid");
    // Where the limits of one input leave no room, the other one still has to help.
    Model two;
    const Expr p = two.state("p");
    two.rate(p, two.control("u", Interval{-p, p}) + two.control("w", Interval{-1, 1}) - 3);
    const FilterResult stuck = apply({line(two, p, 0)}, {0}, {{"u", {0}}, {"w", {0}}});
    CHECK(!stuck.feasible && stuck.control.at("u")[0] == 0 && std::fabs(stuck.control.at("w")[0] - 1) < 1e-9 && contains(stuck.message, "helps most"), "u = %g, w = %g: %s", stuck.control.at("u")[0], stuck.control.at("w")[0], stuck.message.c_str());
    Model root;
    const Expr y = root.state("y");
    root.rate(y, sqrt(y) + root.control("u", Interval{-1, 1}));
    CHECK(contains(message<std::invalid_argument>([&] { apply({line(root, y, -1)}, {-0.5}, {{"u", {0}}}); }), "rates are not finite at this state"), "a root of a negative number");
    Model open;
    const Expr q = open.state("q");
    open.rate(q, open.control("u", Interval{-sqrt(q), sqrt(q)}));
    const FilterResult no_limits = apply({line(open, q, 0)}, {-0.5}, {{"u", {0.2}}});
    CHECK(!no_limits.feasible && no_limits.control.at("u")[0] == 0.2 && contains(no_limits.message, "limits of 'u' are not valid"), "and as a limit: u = %g", no_limits.control.at("u")[0]);
    // Limits that meet at the top speed, but for round-off: 0.3 - 0.1 * 3 is less than 0.
    Model top;
    const Expr z = top.state("z");
    top.rate(z, top.control("u", Interval{-1, 1}) + 0 * z);
    const Expr w = top.state("w");
    top.rate(w, top.control("push", Interval{0, 0.3 - 0.1 * z}));
    top.saturate(z, 0, 3);
    const Answer free = makeSolution(settled(avoid(top, w), hjb::Grid::create(2, {0, 0}, {3, 4}, {31, 41}, {C, C}), [](const double* q) { return q[1]; }));
    CHECK(0.3 - 0.1 * 3 < 0 && !throws<std::exception>([&] { apply({free}, {3, 1}, {{"u", {0}}, {"push", {0}}}); }), "at the top speed");
}

// Beyond the limits: the closest input within them counts as the wanted one.
HJB_TEST(filter_cuts_the_nominal_input) {
    Plane s;
    const auto u = s.m.control("u", Ball{2, 1.0});
    const Expr w = s.m.control("w", Interval{-2, 1});
    s.m.rate(s.x, u[0] + w);
    s.m.rate(s.y, u[1]);
    const Answer v = makeSolution(settled(avoid(s.m, s.x), s.g, [](const double* z) { return z[0]; }));
    const FilterResult r = apply({v}, {4, 0}, {{"u", {30, 40}}, {"w", {-5}}});
    CHECK(r.changed && r.feasible && std::fabs(r.control.at("u")[0] - 0.6) < 1e-12 && std::fabs(r.control.at("u")[1] - 0.8) < 1e-12 && std::fabs(r.control.at("w")[0] + 2) < 1e-12, "(%.3f, %.3f) and %.3f", r.control.at("u")[0],
          r.control.at("u")[1], r.control.at("w")[0]);
    CHECK(contains(r.message, "'u' has the length 50, its limit is 1.") && contains(r.message, "'w' is -5, its limits are -2 and 1."), "%s", r.message.c_str());
    const FilterResult nearly = apply({v}, {4, 0}, {{"u", {0.6 * (1 + 1e-12), 0.8}}, {"w", {1 + 1e-12}}});
    CHECK(nearly.message.empty() && !nearly.changed, "round-off is not beyond the limits");
    CHECK(apply({v}, {4, 0}, {{"u", {0.6, 0.8}}, {"w", {1}}}).message.empty() && !apply({v}, {4, 0}, {{"u", {0.6, 0.8}}, {"w", {-2}}}).changed, "at the limits nothing is cut");
}
