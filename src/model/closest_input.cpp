// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Mirror AI, Corp.

#include "detail/closest_input.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>

namespace hjb {
namespace detail {

namespace {

using Vector = std::vector<double>;
using Constraints = std::vector<HalfSpace>;

constexpr double kInf = std::numeric_limits<double>::infinity();
/// What counts as satisfied where several constraints meet, for ones that w can change by at most 1.
constexpr double kTolerance = 1e-7;

double dot(const Vector& a, const Vector& b) {   // over the entries of a
    double sum = 0.0;
    for (std::size_t i = 0; i < a.size(); ++i) sum += a[i] * b[i];
    return sum;
}
double leftSide(const HalfSpace& c, const Vector& w) { return c.offset + dot(c.normal, w); }

double least(const Constraints& constraints, const Vector& w) {
    double least = kInf;
    for (const HalfSpace& c : constraints) least = std::min(least, leftSide(c, w));
    return least;
}

/// Calls fn(first, end, length of v there) for every ball.
template <typename Fn>
void forEachBall(const std::vector<int>& sizes, const Vector& v, Fn&& fn) {
    std::size_t first = 0;
    for (const int size : sizes) {
        const std::size_t end = first + std::size_t(size);
        double squares = 0.0;
        for (std::size_t i = first; i < end; ++i) squares += v[i] * v[i];
        fn(first, end, std::sqrt(squares));
        first = end;
    }
}

/// The most that v . w can be.
double reach(const std::vector<int>& sizes, const Vector& v) {
    double sum = 0.0;
    forEachBall(sizes, v, [&](std::size_t, std::size_t, double length) { sum += length; });
    return sum;
}

/// (1 - s) wanted + s direction, divided by 1 - s, or by its length in a ball where that would leave
/// it. Balls in which the direction is 0 keep the wanted values.
Vector along(const std::vector<int>& sizes, const Vector& wanted, const Vector& direction, double s) {
    Vector mixed = wanted, w = wanted;
    for (std::size_t i = 0; i < w.size(); ++i) mixed[i] = (1 - s) * wanted[i] + s * direction[i];
    std::vector<bool> moves;
    forEachBall(sizes, direction, [&](std::size_t, std::size_t, double length) { moves.push_back(length > 0); });
    std::size_t ball = 0;
    forEachBall(sizes, mixed, [&](std::size_t first, std::size_t end, double length) {
        const double scale = std::max(length, 1 - s);
        if (moves[ball++] && scale > 0) for (std::size_t i = first; i < end; ++i) w[i] = mixed[i] / scale;
    });
    return w;
}

/// The closest w for one constraint, which `wanted` violates and some w satisfies. It is wanted + m normal,
/// cut to its ball, with the least m >= 0 that is enough: the left side can only grow with m. So
/// halving an interval of m = s / (1 - s) until no number lies between its ends always finds it.
/// With several balls there is no closed form.
Vector forOne(const std::vector<int>& sizes, const Vector& wanted, const HalfSpace& c) {
    double low = 0.0, high = 1.0;
    while (true) {
        const double s = 0.5 * (low + high);
        if (s <= low || s >= high) return along(sizes, wanted, c.normal, high);
        (leftSide(c, along(sizes, wanted, c.normal, s)) >= 0 ? high : low) = s;
    }
}

/// Solves H d = -g for a positive definite matrix, by rows. False if round-off made it something else.
bool newtonStep(Vector& H, const Vector& g, Vector& d) {
    const std::size_t n = g.size();
    for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t j = 0; j <= i; ++j) {
            double sum = H[i * n + j];
            for (std::size_t k = 0; k < j; ++k) sum -= H[i * n + k] * H[j * n + k];
            if (i == j && !(sum > 0)) return false;
            H[i * n + j] = i == j ? std::sqrt(sum) : sum / H[j * n + j];
        }
        d[i] = -g[i];
        for (std::size_t k = 0; k < i; ++k) d[i] -= H[i * n + k] * d[k];
        d[i] /= H[i * n + i];
    }
    for (std::size_t i = n; i-- > 0;) {
        for (std::size_t k = i + 1; k < n; ++k) d[i] -= H[k * n + i] * d[k];
        d[i] /= H[i * n + i];
    }
    return true;
}

/// An interior-point method. With `wanted`: the w closest to it that satisfies `hard`. Without: the w that
/// satisfies `hard` and makes the least left side of `soft` as large as possible.
///
/// It minimises t objective - sum log(left sides) - sum log(1 - |w_k|^2) for growing t. This function is
/// self-concordant: with d for the square root of -gradient . step, a Newton step lowers it by more than 0.02 if
/// d > 1/4, and leaves (d / (1 - d))^2 < d otherwise. So the number of steps is bounded, and it cannot stall.
/// No step leaves the inside of the constraints, so w is valid at any time. At the end the objective is off by
/// at most the number of logarithms / t.
struct Interior {
    const std::vector<int>& sizes;
    const Constraints &hard, &soft;
    const Vector* wanted;
    double t = 1.0;

    /// `w` starts strictly inside of `hard` and of the balls.
    Vector solve(Vector w) {
        const std::size_t n = w.size();
        const double logarithms = double(hard.size() + soft.size() + sizes.size());
        w.push_back(wanted ? 0.0 : least(soft, w) - 1);   // the last entry is a bound for the left sides of `soft`
        for (const double last = (wanted ? 1e10 : 1e8) * logarithms;; t = std::min(10 * t, last)) {
            double decrement = 1, before = 1;
            for (int step = 0; decrement > (t < last ? 0.1 : 1e-4); ++step, before = decrement) {
                const std::size_t m = n + 1;
                Vector g(m), H(m * m), d(m);
                if (wanted) {
                    for (std::size_t i = 0; i < n; ++i) {
                        g[i] = t * (w[i] - (*wanted)[i]);
                        H[i * m + i] = t;
                    }
                    H[n * m + n] = 1;   // nothing depends on it
                } else {
                    g[n] = -t;
                }
                for (const Constraints* list : {&hard, &soft})
                    for (const HalfSpace& c : *list) {
                        Vector normal = c.normal;
                        normal.push_back(list == &soft ? -1.0 : 0.0);
                        const double left = c.offset + dot(normal, w);
                        for (std::size_t i = 0; i < m; ++i) {
                            g[i] -= normal[i] / left;
                            for (std::size_t j = 0; j < m; ++j) H[i * m + j] += normal[i] * normal[j] / (left * left);
                        }
                    }
                forEachBall(sizes, w, [&](std::size_t first, std::size_t end, double length) {
                    const double left = (1 - length) * (1 + length);
                    for (std::size_t i = first; i < end; ++i) {
                        g[i] += 2 * w[i] / left;
                        H[i * m + i] += 2 / left;
                        for (std::size_t j = first; j < end; ++j) H[i * m + j] += 4 * w[i] * w[j] / (left * left);
                    }
                });
                if (!newtonStep(H, g, d)) return finish(w);
                decrement = std::sqrt(-dot(g, d));
                Vector next = w;
                for (std::size_t i = 0; i < m; ++i) next[i] += d[i] / (decrement > 0.25 ? 1 + decrement : 1);
                // Round-off has become as large as the steps. The last test ends a cycle; other cases need fewer than 100.
                if (!isInside(next) || (before < 0.25 && decrement >= before) || step > 200) return finish(w);
                w = next;
            }
            if (t >= last) return finish(w);
        }
    }

    Vector finish(Vector w) const {
        w.pop_back();
        return w;
    }
    bool isInside(const Vector& w) const {
        bool inside = least(hard, w) > 0 && (soft.empty() || least(soft, w) > w.back());
        forEachBall(sizes, w, [&](std::size_t, std::size_t, double length) { inside = inside && length < 1; });
        return inside;
    }
};

/// The closest w for several constraints that all hold with some room at `inside`, and how far it can be from
/// the exact one: for any weights l >= 0 of the constraints, the least of |w - wanted|^2 / 2 - l . left sides
/// over the balls is not above the objective that is possible, and each w that is not the closest is worse by
/// at least half of its squared distance from that.
Vector forSeveral(const std::vector<int>& sizes, const Vector& wanted, const Constraints& constraints, const Vector& inside, double& error) {
    Interior method{sizes, constraints, {}, &wanted};
    Vector w = method.solve(inside), pull(w.size());
    for (const HalfSpace& c : constraints)
        for (std::size_t i = 0; i < w.size(); ++i) pull[i] += c.normal[i] / (method.t * leftSide(c, w));
    const auto objective = [&](const Vector& v) {
        double squares = 0.0;
        for (std::size_t i = 0; i < v.size(); ++i) squares += (v[i] - wanted[i]) * (v[i] - wanted[i]);
        return 0.5 * squares;
    };
    const Vector other = along(sizes, wanted, pull, 0.5);
    double bound = objective(other);
    for (const HalfSpace& c : constraints) bound -= leftSide(c, other) / (method.t * leftSide(c, w));
    error = std::sqrt(2 * std::max(objective(w) - bound, 0.0));
    forEachBall(sizes, pull, [&](std::size_t first, std::size_t end, double length) {
        if (length == 0) std::copy(wanted.begin() + std::ptrdiff_t(first), wanted.begin() + std::ptrdiff_t(end), w.begin() + std::ptrdiff_t(first));
    });
    return w;
}

} // namespace

ClosestInput closestInput(const std::vector<int>& sizes, const Vector& wanted, const Constraints& constraints) {
    ClosestInput out{wanted, false, false, 0.0};
    // Measured in what w can change, and without those that hold for every w. For the ones that none can
    // satisfy, only the largest shortfall counts.
    Constraints possible, impossible;
    for (HalfSpace c : constraints) {
        const double most = reach(sizes, c.normal);
        if (c.offset >= most) continue;
        const bool can = c.offset >= -most * (1 + kTolerance);
        out.impossible = out.impossible || !can;
        if (!(most > 1e-12 * std::fabs(c.offset))) continue;   // w does not matter
        c.offset /= most;
        for (double& x : c.normal) x /= most;
        (can ? possible : impossible).push_back(c);
    }
    double shortest = kInf;
    for (const HalfSpace& c : impossible) shortest = std::min(shortest, c.offset);
    for (HalfSpace& c : impossible) c.offset -= shortest;
    impossible.erase(std::remove_if(impossible.begin(), impossible.end(), [](const HalfSpace& c) { return c.offset > 2; }), impossible.end());

    // If one constraint alone limits w, the closest w for it satisfies the others too.
    const auto isGood = [&](const Vector& w) { return least(possible, w) >= -1e-12; };
    bool found = isGood(wanted);
    for (std::size_t k = 0; k < possible.size() && !found; ++k) {
        if (leftSide(possible[k], wanted) >= 0) continue;
        out.w = forOne(sizes, wanted, possible[k]);
        found = isGood(out.w);
    }
    if (found && impossible.empty()) return out;
    if (possible.empty() && impossible.size() == 1) {
        out.w = along(sizes, wanted, impossible[0].normal, 1.0);
        return out;
    }

    // Constraints that cannot hold together are moved until the best w that there is just satisfies them.
    const auto move = [](Constraints& list, double left) {
        for (HalfSpace& c : list) c.offset += 2 * kTolerance - left;
    };
    Vector inside(wanted.size());
    if (!possible.empty()) {
        inside = Interior{sizes, {}, possible, nullptr}.solve(inside);
        const double left = least(possible, inside);
        out.contradiction = !(left >= -kTolerance);
        if (left <= kTolerance) move(possible, left);
    }
    if (!impossible.empty() && !out.contradiction) {
        inside = Interior{sizes, possible, impossible, nullptr}.solve(inside);
        move(impossible, least(impossible, inside));
        possible.insert(possible.end(), impossible.begin(), impossible.end());
    }
    out.w = forSeveral(sizes, wanted, possible, inside, out.error);
    return out;
}

} // namespace detail
} // namespace hjb
