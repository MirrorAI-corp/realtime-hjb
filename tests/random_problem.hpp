// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Mirror AI, Corp.

// Problems with random formulas, which use every operation, tables, parameters, time, speed
// limits and obstacles: to compare two ways of solving them.

#pragma once

#include <hjb/problem.hpp>
#include <hjb/solver.hpp>

#include <cmath>
#include <random>
#include <string>
#include <vector>

namespace test {

// Random numbers are drawn one per statement: compilers evaluate the operands of an
// expression in different orders, and the problems must be the same on every computer.
class RandomProblem {
public:
    explicit RandomProblem(unsigned seed) : rng_(seed) {
        const int dim = 1 + below(4);
        moving_ = below(3) == 0;
        for (int d = 0; d < dim; ++d) {
            const std::string name = "x" + std::to_string(d);
            angle_.push_back(dim > 1 && below(4) == 0);
            x_.push_back(angle_.back() ? model_.angle(name) : model_.state(name));
        }
        gain_ = model_.parameter("gain", number(0.5, 1.5));

        // One state may have limits, and then an input of its own.
        const int limited = below(3) == 0 && !angle_[0] ? 0 : -1;
        std::vector<hjb::Expr> rate;
        for (int d = 0; d < dim; ++d) {
            if (d == limited) {
                rate.push_back(0.2 * sin(x_[0]));
                continue;
            }
            rate.push_back(term());
            if (below(2)) rate.back() += term();
        }
        if (limited >= 0) rate[0] += (1 + 0.3 * smooth()) * model_.control("push", hjb::Interval{-1.5, 1});
        const int inputs = 1 + below(3);
        for (int k = 0; k < inputs; ++k) {
            const bool control = below(2), interval = below(2);
            const std::string name = "w" + std::to_string(k);
            const hjb::Expr size = 0.3 + 0.2 * smooth() + 0.3 * gain_;
            std::vector<hjb::Expr> w;
            if (interval) {
                const hjb::Interval limits{-size, 0.7 * size + 0.1};
                w = {control ? model_.control(name, limits) : model_.disturbance(name, limits)};
            } else {
                const hjb::Ball limits{2, size};
                w = control ? model_.control(name, limits) : model_.disturbance(name, limits);
            }
            for (const hjb::Expr& c : w) {
                const int d = below(dim);
                const hjb::Expr gain = below(2) ? smooth() : hjb::Expr(number(0.5, 1.5));
                if (d != limited) rate[std::size_t(d)] += gain * c;
            }
        }
        for (int d = 0; d < dim; ++d) model_.rate(x_[std::size_t(d)], rate[std::size_t(d)]);
        if (limited >= 0) model_.saturate(x_[0], -1.5, 1.5);

        static const int kPoints[4] = {61, 25, 15, 9};
        for (int d = 0; d < dim; ++d) {
            const int n = kPoints[dim - 1] + below(4);
            axes_.push_back(angle_[std::size_t(d)] ? hjb::GridAxis{-1, -1 + 2 * M_PI, n} : hjb::GridAxis{-1.5, 1.5, n});
        }
        horizon_ = number(0.1, 0.4);
    }

    /// No edge of a set goes through grid points, where round-off would decide the sign.
    hjb::Problem problem() {
        const hjb::Expr one = distance(), other = distance(), bump = smooth();
        const hjb::Expr set = min(one - 0.437, other + 0.3 * bump - 0.213);
        const int goal = below(4);
        const bool obstacle = below(2), end_only = below(3) == 0;
        hjb::Problem p = goal == 0 ? avoid(model_, set) : goal == 1 ? stay(model_, set - 0.4) : goal == 2 ? worst(model_, set) : reach(model_, set);
        if (goal == 3 && obstacle) p.keepOut(distance() - 0.6171);   // a smaller one is too thin for some of the grids
        return end_only ? p.atTheEndOnly() : p;
    }
    const hjb::Model& model() const { return model_; }
    const std::vector<hjb::GridAxis>& axes() const { return axes_; }
    double horizon() const { return horizon_; }

private:
    int below(int n) { return int(rng_() % unsigned(n)); }
    double number(double lo, double hi) { return lo + (hi - lo) * double(rng_()) / 4294967296.0; }

    /// A state, or for an angle something that repeats.
    hjb::Expr any() {
        const std::size_t d = std::size_t(below(int(x_.size())));
        const int turns = 1 + below(2);
        const double shift = number(0, 3);
        return !angle_[d] ? x_[d] : turns == 1 ? sin(x_[d] + shift) : cos(turns * x_[d]);
    }
    hjb::Expr time() {
        const bool constant = below(2);
        const double speed = number(1, 9), value = number(-1, 1);
        return moving_ && !constant ? sin(speed * model_.time()) : hjb::Expr(value);
    }

    /// Between about -1 and 1.
    hjb::Expr smooth() {
        const hjb::Expr a = any(), b = any(), t = time();
        const double limit = number(-1, 1);
        switch (below(12)) {
            case 0: return sin(a + 2 * b);
            case 1: return a / sqrt(1 + a * a + b * b);
            case 2: return exp(-a * a) * cos(b);
            case 3: return max(-1, min(a * b, 1));
            case 4: return select(a < limit, sin(b), 0.3) * t;
            case 5: return table(1)({a});
            case 6: return table(2)({a, b});
            case 7: return moving_ ? table(2)({a, model_.time()}) : 1 / (1 + pow(a, 2));
            case 8: return pow(2 + a, -2) + pow(sin(b), 3);
            case 9: return tan(0.4 * a) - 0.3 * log(2 + b * b);
            case 10: return atan2(a, 2 + abs(b));
            default: return select(a >= b + 0.0137, gain_, t) / 2;   // never a tie at a grid point
        }
    }
    hjb::Expr term() {
        const double factor = number(-1, 1);
        const hjb::Expr what = below(3) ? smooth() : any(), t = time();
        return factor * (below(3) ? what : what * t);
    }
    hjb::Expr distance() {
        hjb::Expr squares = 0.01;
        for (std::size_t d = 0; d < x_.size(); ++d) {
            const double c = number(-0.6, 0.6);
            squares += pow(angle_[d] ? 2 * sin((x_[d] - c) / 2) : x_[d] - c - (moving_ ? 0.5 * model_.time() : hjb::Expr(0.0)), 2);
        }
        return sqrt(squares);
    }
    hjb::Field table(int dim) {
        std::vector<hjb::Field::Axis> axes = {{-1.5, 1.2, 5}, {0, 1, 4, below(2) == 1}};
        axes.resize(std::size_t(dim));
        std::vector<double> values(dim == 1 ? 5 : 20);
        for (double& v : values) v = number(-1, 1);
        return hjb::Field("table" + std::to_string(tables_++), axes, values);
    }

    std::mt19937 rng_;
    hjb::Model model_;
    std::vector<hjb::Expr> x_;
    std::vector<bool> angle_;
    hjb::Expr gain_;
    bool moving_;
    int tables_ = 0;
    std::vector<hjb::GridAxis> axes_;
    double horizon_;
};

} // namespace test
